/// @file hexagon_common.cpp
/// @brief Host-side Hexagon session, shared-memory buffers, and wire helpers.
///
/// One Session owns a FastRPC handle (the generated nnops_htp stub) and a
/// dspqueue. Operator kernels encode a POD request, call Session::submit, and
/// wait for the DSP response.

#include "nnops/hexagon.hpp"
#include "hexagon_common.hpp"

#include <AEEStdErr.h>
#include <dspqueue.h>
#include <remote.h>
#include <rpcmem.h>

#include <nnops_htp.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <semaphore.h>
#include <string>
#include <time.h>

namespace nnops::hexagon {

struct Session::Impl {
    remote_handle64 handle = 0;
    dspqueue_t queue = nullptr;
    int domain = 3;
    int arch = 0;
    bool handle_open = false;
    bool queue_created = false;
    bool started = false;
    std::string error;

    std::mutex submit_mutex;
    sem_t rsp_sem;
    uint32_t rsp_magic = 0;
    uint32_t rsp_opcode = 0;
    int32_t rsp_status = NNOPS_HEX_STATUS_INTERNAL;
    uint64_t rsp_cycles = 0;
    uint64_t last_cycles = 0;
    bool rsp_valid = false;

    Impl() { sem_init(&rsp_sem, 0, 0); }
    ~Impl() { sem_destroy(&rsp_sem); }

    static void packet_cb(dspqueue_t q, AEEResult error, void* context)
    {
        auto* self = static_cast<Impl*>(context);
        (void)error;
        for (;;) {
            nnops_hex_rsp rsp{};
            uint32_t flags = 0, msg_len = 0, n_bufs = 0;
            dspqueue_buffer bufs[NNOPS_HEX_MAX_BUFS];
            std::memset(bufs, 0, sizeof(bufs));
            int err = dspqueue_read_noblock(q, &flags, NNOPS_HEX_MAX_BUFS, &n_bufs, bufs,
                                            sizeof(rsp), &msg_len,
                                            reinterpret_cast<uint8_t*>(&rsp));
            if (err == AEE_EWOULDBLOCK) {
                return;
            }
            if (err != 0) {
                self->error = "dspqueue_read_noblock failed";
                self->rsp_status = NNOPS_HEX_STATUS_INTERNAL;
                self->rsp_valid = true;
                sem_post(&self->rsp_sem);
                return;
            }
            self->rsp_magic = rsp.magic;
            self->rsp_opcode = rsp.opcode;
            self->rsp_status = rsp.status;
            self->rsp_cycles = rsp.cycles;
            self->rsp_valid = true;
            sem_post(&self->rsp_sem);
        }
    }

    static void error_cb(dspqueue_t q, AEEResult error, void* context)
    {
        (void)q;
        auto* self = static_cast<Impl*>(context);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "dspqueue error 0x%08x", (unsigned)error);
        self->error = buf;
        self->rsp_status = NNOPS_HEX_STATUS_INTERNAL;
        sem_post(&self->rsp_sem);
    }
};

Session::Session() : impl_(new Impl()) {}
Session::~Session() { close(); delete impl_; }

bool Session::is_open() const noexcept { return impl_ != nullptr && impl_->started; }
int Session::arch() const noexcept { return impl_ != nullptr ? impl_->arch : 0; }
int Session::domain() const noexcept { return impl_ != nullptr ? impl_->domain : 3; }
const char* Session::last_error() const noexcept
{
    return impl_ != nullptr ? impl_->error.c_str() : "";
}
uint64_t Session::last_cycles() const noexcept { return impl_ != nullptr ? impl_->last_cycles : 0; }

Status Session::open(int arch, int domain)
{
    if (impl_->started) {
        return Status::ok;
    }
    impl_->error.clear();
    impl_->domain = domain;

    // Resolve the DSP architecture version if the caller did not pin one.
    if (arch == 0) {
        const char* env = std::getenv("NNOPS_HEXAGON_ARCH");
        if (env != nullptr && env[0] != '\0') {
            int v = std::atoi(env);
            if (v > 0) {
                arch = v;
            }
        }
    }
    if (arch == 0) {
        remote_dsp_capability cap{};
        cap.domain = static_cast<uint32_t>(domain);
        cap.attribute_ID = ARCH_VER;
        int err = remote_handle_control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap));
        if (err == 0) {
            uint32_t val = cap.capability & 0xffu;
            arch = static_cast<int>((val >> 4) * 10 + (val & 0x0f));
        }
    }
    if (arch == 0) {
        impl_->error = "failed to query Hexagon DSP architecture";
        return Status::unsupported;
    }
    impl_->arch = arch;

    // Unsigned PD module loading (required for user-signed DSP .so files).
    remote_rpc_control_unsigned_module um{};
    um.domain = domain;
    um.enable = 1;
    (void)remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));

    char uri[256];
    if (domain == 3) {
        std::snprintf(uri, sizeof(uri),
                      "file:///libnnops-htp-v%d.so?nnops_htp_skel_handle_invoke&_modver=1.0"
                      "&_dom=cdsp",
                      arch);
    } else {
        std::snprintf(uri, sizeof(uri),
                      "file:///libnnops-htp-v%d.so?nnops_htp_skel_handle_invoke&_modver=1.0", arch);
    }

    int err = nnops_htp_open(uri, &impl_->handle);
    if (err != 0) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "nnops_htp_open failed: 0x%08x (%s)", (unsigned)err, uri);
        impl_->error = buf;
        return Status::unsupported;
    }
    impl_->handle_open = true;

    // Ask FastRPC for low-latency QoS.
    remote_rpc_control_latency lat{};
    lat.enable = 1;
    (void)remote_handle64_control(impl_->handle, DSPRPC_CONTROL_LATENCY, &lat, sizeof(lat));

    err = dspqueue_create(domain, 0, 4096, 4096, &Impl::packet_cb, &Impl::error_cb,
                          impl_, &impl_->queue);
    if (err != 0) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "dspqueue_create failed: 0x%08x", (unsigned)err);
        impl_->error = buf;
        close();
        return Status::internal;
    }
    impl_->queue_created = true;

    uint64_t queue_id = 0;
    err = dspqueue_export(impl_->queue, &queue_id);
    if (err != 0) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "dspqueue_export failed: 0x%08x", (unsigned)err);
        impl_->error = buf;
        close();
        return Status::internal;
    }

    err = nnops_htp_start(impl_->handle, queue_id);
    if (err != 0) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "nnops_htp_start failed: 0x%08x", (unsigned)err);
        impl_->error = buf;
        close();
        return Status::internal;
    }
    impl_->started = true;
    return Status::ok;
}

void Session::close()
{
    if (impl_ == nullptr) {
        return;
    }
    if (impl_->handle_open) {
        if (impl_->started) {
            // Ask the DSP to release VTCM from its dspqueue thread (the VTCM
            // mapping is thread-local, so stop() on the FastRPC thread cannot).
            nnops_hex_req req{};
            req.magic = NNOPS_HEX_MAGIC;
            req.version = NNOPS_HEX_VERSION;
            req.opcode = NNOPS_HEX_OP_SHUTDOWN;
            nnops_hex_rsp rsp{};
            (void)submit(&req, sizeof(req), nullptr, 0, &rsp, sizeof(rsp));
            (void)nnops_htp_stop(impl_->handle);
            impl_->started = false;
        }
    }
    if (impl_->queue_created) {
        (void)dspqueue_close(impl_->queue);
        impl_->queue = nullptr;
        impl_->queue_created = false;
    }
    if (impl_->handle_open) {
        (void)nnops_htp_close(impl_->handle);
        impl_->handle = 0;
        impl_->handle_open = false;
    }
}

Status Session::submit(const void* req, size_t req_size, const HexagonBuffer* bufs, int n_bufs,
                       void* rsp, size_t rsp_size, uint64_t* cycles)
{
    if (!impl_->started || impl_->queue == nullptr) {
        impl_->error = "session is not open";
        return Status::invalid_argument;
    }
    if (req == nullptr || rsp == nullptr || rsp_size < sizeof(nnops_hex_rsp)) {
        return Status::invalid_argument;
    }
    if (n_bufs < 0 || n_bufs > NNOPS_HEX_MAX_BUFS) {
        return Status::invalid_argument;
    }
    if (n_bufs > 0 && bufs == nullptr) {
        return Status::invalid_argument;
    }

    std::lock_guard<std::mutex> lock(impl_->submit_mutex);

    // Drain a stale response left by a timed-out earlier call.
    while (sem_trywait(&impl_->rsp_sem) == 0) {
    }
    impl_->rsp_valid = false;
    impl_->rsp_magic = 0;
    impl_->rsp_status = NNOPS_HEX_STATUS_INTERNAL;

    dspqueue_buffer dbs[NNOPS_HEX_MAX_BUFS];
    std::memset(dbs, 0, sizeof(dbs));
    for (int i = 0; i < n_bufs; ++i) {
        if (bufs[i].fd < 0) {
            return Status::invalid_argument;
        }
        dbs[i].fd = static_cast<uint32_t>(bufs[i].fd);
        dbs[i].size = bufs[i].size <= 0xffffffffull
                          ? static_cast<uint32_t>(bufs[i].size)
                          : 0u;
        dbs[i].offset = 0;
        dbs[i].flags = DSPQUEUE_BUFFER_FLAG_REF;
        if ((bufs[i].flags & HexagonBuffer::kOutputOnly) == 0) {
            dbs[i].flags |= DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER |
                            DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
        }
        dbs[i].ptr = nullptr;
    }

    int err = dspqueue_write(impl_->queue, 0, static_cast<uint32_t>(n_bufs),
                             n_bufs > 0 ? dbs : nullptr,
                             static_cast<uint32_t>(req_size),
                             static_cast<const uint8_t*>(req), 1000000);
    if (err != 0) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "dspqueue_write failed: 0x%08x", (unsigned)err);
        impl_->error = buf;
        return Status::internal;
    }

    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += 5;
    int w = sem_timedwait(&impl_->rsp_sem, &ts);
    if (w != 0) {
        impl_->error = (errno == ETIMEDOUT) ? "timed out waiting for DSP response"
                                            : "failed waiting for DSP response";
        return Status::internal;
    }
    if (!impl_->rsp_valid) {
        return Status::internal;
    }

    auto* out = static_cast<nnops_hex_rsp*>(rsp);
    out->magic = impl_->rsp_magic;
    out->opcode = impl_->rsp_opcode;
    out->status = impl_->rsp_status;
    out->reserved = 0;
    out->cycles = impl_->rsp_cycles;
    impl_->last_cycles = impl_->rsp_cycles;
    if (cycles != nullptr) {
        *cycles = impl_->rsp_cycles;
    }
    return Status::ok;
}

// ---- Buffer ----

struct Buffer::Impl {
    void* ptr = nullptr;
    size_t size = 0;
    int fd = -1;
    int domain = 3;
    bool mapped = false;
};

Buffer::Buffer() : impl_(new Impl()) {}
Buffer::~Buffer()
{
    release();
    delete impl_;
}

void* Buffer::data() noexcept { return impl_->ptr; }
const void* Buffer::data() const noexcept { return impl_->ptr; }
size_t Buffer::size() const noexcept { return impl_->size; }
int Buffer::fd() const noexcept { return impl_->fd; }

HexagonBuffer Buffer::handle() const noexcept
{
    HexagonBuffer h;
    h.fd = impl_->fd;
    h.flags = 0;
    h.ptr = impl_->ptr;
    h.dsp_va = 0;
    h.size = static_cast<uint64_t>(impl_->size);
    return h;
}

Status Buffer::allocate(Session& session, size_t bytes)
{
    if (!session.is_open()) {
        return Status::invalid_argument;
    }
    if (bytes == 0) {
        return Status::invalid_argument;
    }
    release();

    // HVX vector loads/stores want 128-byte alignment; pad the allocation too.
    const size_t alloc_size = ((bytes + 127u) / 128u) * 128u;
    void* ptr = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, alloc_size);
    if (ptr == nullptr) {
        return Status::out_of_memory;
    }
    int fd = rpcmem_to_fd(ptr);
    if (fd < 0) {
        rpcmem_free(ptr);
        return Status::internal;
    }
    int err = fastrpc_mmap(session.domain(), fd, ptr, 0, alloc_size, FASTRPC_MAP_FD);
    if (err != 0) {
        rpcmem_free(ptr);
        return Status::internal;
    }

    impl_->ptr = ptr;
    impl_->size = alloc_size;
    impl_->fd = fd;
    impl_->domain = session.domain();
    impl_->mapped = true;
    return Status::ok;
}

void Buffer::release()
{
    if (impl_ == nullptr || impl_->ptr == nullptr) {
        return;
    }
    if (impl_->mapped) {
        (void)fastrpc_munmap(impl_->domain, impl_->fd, impl_->ptr, impl_->size);
        impl_->mapped = false;
    }
    rpcmem_free(impl_->ptr);
    impl_->ptr = nullptr;
    impl_->size = 0;
    impl_->fd = -1;
}

}  // namespace nnops::hexagon

namespace nnops::backend::hexagon {

bool to_wire_dtype(DataType dt, uint32_t& out) noexcept
{
    switch (dt) {
    case DataType::f32:     out = NNOPS_HEX_DTYPE_F32; return true;
    case DataType::f16:     out = NNOPS_HEX_DTYPE_F16; return true;
    case DataType::bf16:    out = NNOPS_HEX_DTYPE_BF16; return true;
    case DataType::s8:      out = NNOPS_HEX_DTYPE_S8; return true;
    case DataType::u8:      out = NNOPS_HEX_DTYPE_U8; return true;
    case DataType::s32:     out = NNOPS_HEX_DTYPE_S32; return true;
    case DataType::s64:     out = NNOPS_HEX_DTYPE_S64; return true;
    case DataType::f8_e4m3: out = NNOPS_HEX_DTYPE_F8_E4M3; return true;
    case DataType::f8_e5m2: out = NNOPS_HEX_DTYPE_F8_E5M2; return true;
    case DataType::s4:      out = NNOPS_HEX_DTYPE_S4; return true;
    case DataType::u4:      out = NNOPS_HEX_DTYPE_U4; return true;
    case DataType::q4_1:    out = NNOPS_HEX_DTYPE_Q4_1; return true;
    case DataType::q4_0:    out = NNOPS_HEX_DTYPE_Q4_0; return true;
    case DataType::q8_0:    out = NNOPS_HEX_DTYPE_Q8_0; return true;
    }
    return false;
}

bool to_wire_layout(TensorLayout layout, uint32_t& out) noexcept
{
    switch (layout) {
    case TensorLayout::Dense: out = NNOPS_HEX_LAYOUT_DENSE; return true;
    case TensorLayout::NHWC:  out = NNOPS_HEX_LAYOUT_NHWC; return true;
    case TensorLayout::NDHWC: out = NNOPS_HEX_LAYOUT_NDHWC; return true;
    default: return false;
    }
}

Status map_hex_status(int32_t status) noexcept
{
    switch (status) {
    case NNOPS_HEX_STATUS_OK:               return Status::ok;
    case NNOPS_HEX_STATUS_UNSUPPORTED:      return Status::unsupported;
    case NNOPS_HEX_STATUS_INVALID_ARGUMENT: return Status::invalid_argument;
    case NNOPS_HEX_STATUS_OUT_OF_MEMORY:    return Status::out_of_memory;
    default:                                return Status::internal;
    }
}

bool flat_compact(const TensorView& v) noexcept
{
    const int64_t rank = v.rank();
    if (rank <= 1) {
        return true;
    }
    const int64_t cols = v.shape(rank - 1);
    int64_t row_elems = cols;
    if (is_channel_last(v.layout()) && rank >= 3) {
        row_elems = v.shape(rank - 2) * cols;
    }
    const size_t row_bytes = data_type_row_bytes(v.data_type(), row_elems);
    return v.pitch() == static_cast<int64_t>(row_bytes);
}

bool fill_tensor(const TensorView& v, uint32_t buf_index, nnops_hex_tensor& out) noexcept
{
    std::memset(&out, 0, sizeof(out));
    if (v.rank() > NNOPS_HEX_MAX_RANK) {
        return false;
    }
    if (!to_wire_dtype(v.data_type(), out.dtype)) {
        return false;
    }
    if (!to_wire_layout(v.layout(), out.layout)) {
        return false;
    }
    out.rank = static_cast<uint32_t>(v.rank());
    out.buf_index = buf_index;
    for (int64_t i = 0; i < v.rank(); ++i) {
        out.dims[i] = v.shape(i);
    }
    out.pitch_bytes = v.pitch();
    out.numel = v.numel();
    return true;
}

}  // namespace nnops::backend::hexagon
