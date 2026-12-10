/// @file cuda_test_helper.hpp
/// @brief Device buffers, error checks and the host-oracle runner the CUDA
///        operator tests share.
///
/// A TensorView is only a pointer plus strides, so a device tensor is an
/// ordinary view over a cudaMalloc'd block: the tests build the host tensors,
/// upload them, run the op with a ComputeContext whose stream is the default
/// one, then synchronise and download before comparing. Every launch is checked
/// after the synchronise, so a kernel that faults fails the test that caused it
/// rather than the next one.
///
/// The oracle is the CPU backend running the same attributes on the same input
/// values — the contract is identical, so a difference is a CUDA bug. Rows are
/// built with make_packed (a 32 B pitch) for dense tensors so the padded-stride
/// path is the one under test; NHWC tensors must be dense, because their
/// strides never consult the pitch.
///
/// Only compiled under NNOPS_HAS_CUDA.

#pragma once

#ifdef NNOPS_HAS_CUDA

#include "nnops/core/compute_context.hpp"
#include "nnops/core/data_type.hpp"
#include "nnops/core/quant_params.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/detail/q4.hpp"
#include "nnops/ops/attention.hpp"
#include "nnops/ops/gru.hpp"
#include "nnops/ops/linear_attention.hpp"
#include "nnops/ops/lstm.hpp"
#include "nnops/ops/multi_latent_attention.hpp"
#include "nnops/ops/rnn.hpp"
#include "nnops/ops/rope.hpp"

#include "random_tensor.hpp"
#include "test_helpers.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nnops::test {

/// Throws with the failing call and the runtime's message.
inline void cuda_check_impl(cudaError_t err, const char* call, const char* file,
                            int line)
{
    if (err == cudaSuccess) { return; }
    char msg[512];
    std::snprintf(msg, sizeof(msg), "%s:%d: %s failed: %s", file, line, call,
                  cudaGetErrorString(err));
    throw std::runtime_error(msg);
}

#define NNOPS_CUDA_CHECK(call) \
    ::nnops::test::cuda_check_impl((call), #call, __FILE__, __LINE__)

/// A device allocation with host-staging copies. Movable, not copyable.
class CudaBuffer {
public:
    CudaBuffer() = default;

    explicit CudaBuffer(size_t bytes) : bytes_(bytes)
    {
        NNOPS_CUDA_CHECK(cudaMalloc(&ptr_, bytes_ > 0 ? bytes_ : 1));
    }

    ~CudaBuffer() { release(); }

    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    CudaBuffer(CudaBuffer&& o) noexcept : ptr_(o.ptr_), bytes_(o.bytes_)
    {
        o.ptr_ = nullptr;
        o.bytes_ = 0;
    }
    CudaBuffer& operator=(CudaBuffer&& o) noexcept
    {
        if (this != &o) {
            release();
            ptr_ = o.ptr_;
            bytes_ = o.bytes_;
            o.ptr_ = nullptr;
            o.bytes_ = 0;
        }
        return *this;
    }

    void* data() const { return ptr_; }
    size_t bytes() const { return bytes_; }

    void upload(const void* host, size_t n)
    {
        NNOPS_CUDA_CHECK(cudaMemcpy(ptr_, host, n, cudaMemcpyHostToDevice));
    }

    /// Blocking download; also catches a fault left behind by the launch.
    void download(void* host, size_t n) const
    {
        sync();
        NNOPS_CUDA_CHECK(cudaMemcpy(host, ptr_, n, cudaMemcpyDeviceToHost));
    }

    void zero()
    {
        NNOPS_CUDA_CHECK(cudaMemset(ptr_, 0, bytes_));
    }

    static void sync()
    {
        NNOPS_CUDA_CHECK(cudaDeviceSynchronize());
        NNOPS_CUDA_CHECK(cudaGetLastError());
    }

private:
    void release()
    {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
            ptr_ = nullptr;
        }
    }

    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

/// ComputeContext on the default stream, routed at the CUDA backend; the tests
/// synchronise themselves. `backend` is what the operator functions dispatch
/// on, so a device call must say so here.
inline ComputeContext cuda_context()
{
    ComputeContext ctx;
    ctx.backend = Backend::CUDA;
    ctx.cuda_stream = nullptr;
    return ctx;
}

/// ComputeContext for the CPU oracle: the library's default worker count.
inline ComputeContext cpu_context()
{
    ComputeContext ctx;
    return ctx;
}

/// Run an op on the device and wait for it. Any launch error throws here.
template <class Op>
void cuda_run(Op& op, TensorView& out, std::span<const TensorView> ins)
{
    const Status st = op.compute({&out, 1}, ins, cuda_context());
    if (st != Status::ok) {
        throw std::runtime_error(std::string("cuda compute: ") + to_string(st));
    }
    CudaBuffer::sync();
}

/// Run the same op on the CPU as the ground truth.
template <class Op>
void cpu_run(Op& op, TensorView& out, std::span<const TensorView> ins)
{
    const Status st = op.compute({&out, 1}, ins, cpu_context());
    if (st != Status::ok) {
        const int code = static_cast<int>(st);
        throw std::runtime_error("cpu compute returned status " +
                                 std::to_string(code));
    }
}

/// The functional-API twins of cuda_run/cpu_run: `fn(out, ins, ctx)` is the
/// call, with the context the arm runs on.
template <class Fn>
void cuda_run_fn(Fn&& fn, TensorView& out, std::span<const TensorView> ins)
{
    const Status st = fn(out, ins, cuda_context());
    if (st != Status::ok) {
        throw std::runtime_error(std::string("cuda compute: ") + to_string(st));
    }
    CudaBuffer::sync();
}

template <class Fn>
void cpu_run_fn(Fn&& fn, TensorView& out, std::span<const TensorView> ins)
{
    const Status st = fn(out, ins, cpu_context());
    if (st != Status::ok) {
        throw std::runtime_error("cpu compute returned status " +
                                 std::to_string(static_cast<int>(st)));
    }
}

/// One output descriptor as the vector the call sites index.
template <class Attrs, class DescFn>
std::vector<TensorDesc> desc_one(const Attrs& attrs, DescFn desc,
                                 std::span<const TensorDesc> d)
{
    TensorDesc o;
    if (!is_ok(desc(attrs, d, o))) {
        return {};
    }
    return {o};
}

/// A backend-parameterized operator: output inference and the call.
struct BackendOp {
    std::function<std::vector<TensorDesc>(std::span<const TensorDesc>, Backend)> out_desc;
    std::function<Status(Backend, std::span<TensorView>, std::span<const TensorView>)> compute;
};

/// A free operator as a BackendOp: `call(attrs, out, ins, ctx)` runs it, and the
/// caller picks the context's backend.
template <class Attrs, class DescFn, class Call>
BackendOp free_op(const Attrs& attrs, DescFn desc, Call call)
{
    return {[attrs, desc](std::span<const TensorDesc> d, Backend) {
                TensorDesc o;
                return is_ok(desc(attrs, d, o)) ? std::vector<TensorDesc>{o}
                                                : std::vector<TensorDesc>{};
            },
            [attrs, call](Backend be, std::span<TensorView> o,
                          std::span<const TensorView> i) {
                ComputeContext ctx = be == Backend::CUDA ? cuda_context() : cpu_context();
                return call(attrs, o, i, ctx);
            }};
}

/// A free operator with a caller-supplied descriptor query, for the one
/// variadic-output case (Split). `desc(attrs, d) -> vector<TensorDesc>` and
/// `call(attrs, o, i, ctx)`, matching free_op()'s shape.
template <class Attrs, class DescFn, class Call>
BackendOp free_op_variadic(const Attrs& attrs, DescFn desc, Call call)
{
    return {[attrs, desc](std::span<const TensorDesc> d, Backend) { return desc(attrs, d); },
            [attrs, call](Backend be, std::span<TensorView> o,
                          std::span<const TensorView> i) {
                ComputeContext ctx = be == Backend::CUDA ? cuda_context() : cpu_context();
                return call(attrs, o, i, ctx);
            }};
}

/// Widen a raw buffer of `count` elements to float for comparison.
inline std::vector<float> to_floats(const void* data, DataType dt, size_t count)
{
    std::vector<float> out(count);
    if (dt == DataType::f16) {
        const uint16_t* src = static_cast<const uint16_t*>(data);
        for (size_t i = 0; i < count; ++i) {
            float f;
            // half -> float through the CUDA conversion, so the test's notion of
            // the value matches what the device wrote.
            const uint16_t h = src[i];
            uint32_t sign = uint32_t(h & 0x8000) << 16;
            uint32_t exp = (h >> 10) & 0x1F;
            uint32_t man = h & 0x3FF;
            uint32_t bits;
            if (exp == 0) {
                bits = sign;
            } else if (exp == 31) {
                bits = sign | 0x7F800000 | (man << 13);
            } else {
                bits = sign | ((exp + 112) << 23) | (man << 13);
            }
            std::memcpy(&f, &bits, 4);
            out[i] = f;
        }
    } else if (dt == DataType::bf16) {
        // bf16 is the upper half of the f32 pattern, so widening is a shift.
        const uint16_t* src = static_cast<const uint16_t*>(data);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t bits = uint32_t(src[i]) << 16;
            float f;
            std::memcpy(&f, &bits, 4);
            out[i] = f;
        }
    } else if (dt == DataType::s8) {
        const int8_t* src = static_cast<const int8_t*>(data);
        for (size_t i = 0; i < count; ++i) { out[i] = static_cast<float>(src[i]); }
    } else if (dt == DataType::u8) {
        const uint8_t* src = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < count; ++i) { out[i] = static_cast<float>(src[i]); }
    } else {
        const float* src = static_cast<const float*>(data);
        for (size_t i = 0; i < count; ++i) { out[i] = src[i]; }
    }
    return out;
}

/// Elementwise comparison with a per-element budget of `tol_abs + tol_rel·|ref|`.
inline void expect_close(const std::vector<float>& got,
                         const std::vector<float>& want, float tol_abs,
                         float tol_rel, const char* what)
{
    if (got.size() != want.size()) {
        throw std::runtime_error(std::string(what) + ": size mismatch");
    }
    double worst_abs = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float a = got[i];
        const float b = want[i];
        if (std::isnan(a) != std::isnan(b)) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "%s: nan mismatch at %zu (%g vs %g)",
                          what, i, double(a), double(b));
            throw std::runtime_error(msg);
        }
        const double diff = std::abs(double(a) - double(b));
        const double limit = double(tol_abs) + double(tol_rel) * std::abs(double(b));
        if (diff > limit) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "%s: at %zu got %g want %g (|d|=%g > %g)", what, i,
                          double(a), double(b), diff, limit);
            throw std::runtime_error(msg);
        }
        const double scale = std::abs(double(b)) > 1.0 ? std::abs(double(b)) : 1.0;
        if (diff / scale > worst_abs) {
            worst_abs = diff / scale;
            worst_i = i;
        }
    }
    (void)worst_i;
}

// ============================================================
// Host and device tensors
// ============================================================

/// Storage plus the view over it; the view points into `bytes`, so a HostTensor
/// must not move once its view has been taken.
struct HostTensor {
    std::vector<std::byte> bytes;
    TensorView view;
};

/// Random host tensor over `shape`. `padded` gives it the 32 B row pitch the
/// operators see in a graph; NHWC views must stay dense because their
/// strides ignore the pitch.
inline HostTensor make_host_random(std::span<const int64_t> shape, DataType dt,
                                   bool padded, uint64_t seed,
                                   float lo = -0.5f, float hi = 0.5f,
                                   TensorLayout layout = TensorLayout::Dense)
{
    HostTensor t;
    const TensorView probe(shape, dt, nullptr, layout);
    // The padded view steps rows by row_pitch(32), so the buffer has to be
    // allocated for that pitch — allocating the dense size and then handing the
    // view a wider pitch overruns the allocation on both sides of the copy.
    const int64_t pitch = probe.desc().row_pitch(32);
    t.bytes.assign(padded ? probe.desc().storage_bytes(32) : probe.storage_bytes(),
                   std::byte{0});

    XorShift128 rng(seed);
    if (dt == DataType::f16) {
        auto* p = reinterpret_cast<nnops::backend::cpu::half*>(t.bytes.data());
        for (size_t i = 0; i < t.bytes.size() / sizeof(*p); ++i) {
            simd::s_store(&p[i], rng.next_float(lo, hi));
        }
    } else if (dt == DataType::bf16) {
        auto* p = reinterpret_cast<nnops::backend::cpu::bfloat16*>(t.bytes.data());
        for (size_t i = 0; i < t.bytes.size() / sizeof(*p); ++i) {
            simd::s_store(&p[i], rng.next_float(lo, hi));
        }
    } else {
        auto* p = reinterpret_cast<float*>(t.bytes.data());
        for (size_t i = 0; i < t.bytes.size() / sizeof(*p); ++i) {
            p[i] = rng.next_float(lo, hi);
        }
    }

    t.view = padded ? TensorView(shape, dt, t.bytes.data(), pitch, layout)
                    : TensorView(shape, dt, t.bytes.data(), layout);
    return t;
}

/// A zeroed host tensor of the given shape (the output before a run).
inline HostTensor make_host_zeroed(std::span<const int64_t> shape, DataType dt,
                                   bool padded,
                                   TensorLayout layout = TensorLayout::Dense)
{
    HostTensor t;
    const TensorView probe(shape, dt, nullptr, layout);
    const int64_t pitch = probe.desc().row_pitch(32);
    t.bytes.assign(padded ? probe.desc().storage_bytes(32) : probe.storage_bytes(),
                   std::byte{0});
    t.view = padded ? TensorView(shape, dt, t.bytes.data(), pitch, layout)
                    : TensorView(shape, dt, t.bytes.data(), layout);
    return t;
}

/// A dense host tensor of an integer dtype (make_host_random fills floats).
inline HostTensor make_host_int(std::span<const int64_t> shape, DataType dt, uint64_t seed,
                                int64_t lo, int64_t hi)
{
    HostTensor t;
    const TensorView probe(shape, dt, nullptr);
    t.bytes.assign(probe.storage_bytes(), std::byte{0});
    XorShift128 rng(seed);
    const int64_t n = probe.numel();
    const uint64_t span = static_cast<uint64_t>(hi - lo + 1);
    if (dt == DataType::s8) {
        auto* p = reinterpret_cast<int8_t*>(t.bytes.data());
        for (int64_t i = 0; i < n; ++i) {
            p[i] = static_cast<int8_t>(lo + int64_t(rng.next_u64() % span));
        }
    } else {
        auto* p = reinterpret_cast<uint8_t*>(t.bytes.data());
        for (int64_t i = 0; i < n; ++i) {
            p[i] = static_cast<uint8_t>(lo + int64_t(rng.next_u64() % span));
        }
    }
    t.view = TensorView(shape, dt, t.bytes.data());
    return t;
}

/// The same storage with quantization metadata attached (the view is a handle;
/// the parameters must outlive every run that reads them).
inline TensorView with_quant_params(const TensorView& v, const QuantParams& qp)
{
    return TensorView(v.shape_span(), v.data_type(), const_cast<void*>(v.ptr<void>()),
                      v.pitch(), v.layout(), qp);
}

/// A llama.cpp block-packed host tensor: the last dim is the row, earlier dims
/// are whole rows, and each row is encoded on its own because a row owns its
/// block group (the row length need not be a multiple of 32).
inline HostTensor make_host_q4(std::span<const int64_t> shape, DataType fmt, uint64_t seed)
{
    const int64_t cols = shape.back();
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < shape.size(); ++i) {
        rows *= shape[i];
    }
    const int64_t blocks = (cols + q4_block_elems - 1) / q4_block_elems;
    const size_t bb = data_type_block_bytes(fmt);

    HostTensor dense = make_host_random(shape, DataType::f32, false, seed, -1.0f, 1.0f);
    HostTensor t;
    t.bytes.assign(static_cast<size_t>(rows * blocks) * bb, std::byte{0});
    const float* src = reinterpret_cast<const float*>(dense.bytes.data());
    for (int64_t r = 0; r < rows; ++r) {
        quantize_q4(src + r * cols, cols,
                    t.bytes.data() + static_cast<size_t>(r * blocks) * bb, fmt);
    }
    t.view = TensorView(shape, fmt, t.bytes.data());
    return t;
}

/// A device tensor: the allocation and a view over it with the source's pitch.
struct DeviceTensor {
    CudaBuffer buf;
    TensorView view;
};

inline DeviceTensor to_device(const HostTensor& h)
{
    // An omitted optional input is a default HostTensor: no storage, no view.
    // It must stay an empty device view too — uploading a zero-byte block would
    // hand the kernel a non-null pointer and make the slot look present.
    if (h.bytes.empty()) {
        DeviceTensor d;
        d.view = TensorView{};
        return d;
    }
    DeviceTensor d{CudaBuffer(h.bytes.size())};
    d.buf.upload(h.bytes.data(), h.bytes.size());
    d.view = TensorView(h.view.shape_span(), h.view.data_type(), d.buf.data(),
                        h.view.pitch(), h.view.layout());
    return d;
}

/// A device output, laid out like `model` (same shape, dtype, pitch, layout).
inline DeviceTensor alloc_like(const TensorView& model, const HostTensor& init)
{
    // The allocation follows the view's pitch, which is what the kernel writes
    // through; `init` is only the seed.
    const TensorView probe(model.shape_span(), model.data_type(), nullptr,
                           model.pitch(), model.layout());
    const size_t bytes = std::max(init.bytes.size(), probe.storage_bytes());
    DeviceTensor d{CudaBuffer(bytes)};
    d.buf.upload(init.bytes.data(), init.bytes.size());
    d.view = TensorView(model.shape_span(), model.data_type(), d.buf.data(),
                        model.pitch(), model.layout());
    return d;
}

/// Copy a device tensor back into its host twin.
inline void from_device(const DeviceTensor& d, HostTensor& h)
{
    d.buf.download(h.bytes.data(), h.bytes.size());
}

/// Compare two host tensors element-wise after widening to float, skipping the
/// row padding. Both views must carry the same shape.
inline void expect_same(const HostTensor& got, const HostTensor& want,
                        float tol_abs, float tol_rel, const char* what)
{
    const TensorView& g = got.view;
    const TensorView& w = want.view;
    const DataType dt = g.data_type();
    const int64_t esz = data_type_size(dt);
    const int64_t cols = g.numel() / (g.rank() >= 2 ? g.total_rows() : 1);
    const int64_t rows = g.rank() >= 2 ? g.total_rows() : 1;

    std::vector<float> flat_g(static_cast<size_t>(g.numel()));
    std::vector<float> flat_w(static_cast<size_t>(w.numel()));
    size_t k = 0;
    for (int64_t r = 0; r < rows; ++r) {
        const std::byte* gp = got.bytes.data() + static_cast<size_t>(r * g.pitch());
        const std::byte* wp = want.bytes.data() + static_cast<size_t>(r * w.pitch());
        auto gf = to_floats(gp, dt, static_cast<size_t>(cols));
        auto wf = to_floats(wp, dt, static_cast<size_t>(cols));
        for (int64_t c = 0; c < cols; ++c) {
            flat_g[k] = gf[static_cast<size_t>(c)];
            flat_w[k] = wf[static_cast<size_t>(c)];
            ++k;
        }
    }
    (void)esz;
    expect_close(flat_g, flat_w, tol_abs, tol_rel, what);
}

/// Byte-wise comparison of the live elements, skipping the row padding (which
/// neither backend writes). The movement and index operators never touch a
/// value, so they are held to identity rather than to a tolerance — which also
/// covers f16 and the integer dtypes without widening them to float.
inline void expect_same_bytes(const HostTensor& got, const HostTensor& want,
                              const char* what)
{
    const TensorView& g = got.view;
    const TensorView& w = want.view;
    const int64_t esz = data_type_size(g.data_type());
    const int64_t rows = g.rank() >= 2 ? g.total_rows() : 1;
    const int64_t cols = rows > 0 ? g.numel() / rows : 0;
    for (int64_t r = 0; r < rows; ++r) {
        const std::byte* gp = got.bytes.data() + static_cast<size_t>(r * g.pitch());
        const std::byte* wp = want.bytes.data() + static_cast<size_t>(r * w.pitch());
        if (std::memcmp(gp, wp, static_cast<size_t>(cols * esz)) == 0) { continue; }
        int64_t c = 0;
        for (; c < cols; ++c) {
            if (std::memcmp(gp + c * esz, wp + c * esz, static_cast<size_t>(esz)) != 0) {
                break;
            }
        }
        char msg[320];
        if (esz == 4) {
            float gv, wv;
            std::memcpy(&gv, gp + c * esz, 4);
            std::memcpy(&wv, wp + c * esz, 4);
            std::snprintf(msg, sizeof(msg),
                          "%s: row %lld of %lld, element %lld differs (%g vs %g)",
                          what, static_cast<long long>(r), static_cast<long long>(rows),
                          static_cast<long long>(c), double(gv), double(wv));
        } else {
            std::snprintf(msg, sizeof(msg),
                          "%s: row %lld of %lld, element %lld differs (%d vs %d)",
                          what, static_cast<long long>(r), static_cast<long long>(rows),
                          static_cast<long long>(c),
                          int(reinterpret_cast<const unsigned char*>(gp)[c * esz]),
                          int(reinterpret_cast<const unsigned char*>(wp)[c * esz]));
        }
        throw std::runtime_error(msg);
    }
}

/// The body of `run_op_both`. `exact` compares every output byte, which a kernel
/// that reproduces the CPU's arithmetic bit for bit earns; a reduction whose
/// summation order differs — softmax's block tree against the CPU's row loop —
/// takes the tolerance form instead.
template <class Factory>
void run_op_both_impl(Factory make, std::span<const HostTensor> ins,
                      const char* what, bool exact, float tol_abs, float tol_rel,
                      bool padded_out = false);

inline void run_op_both_impl(const BackendOp& op, std::span<const HostTensor> ins,
                             const char* what, bool exact, float tol_abs,
                             float tol_rel, bool padded_out = false)
{
    std::vector<TensorDesc> descs;
    std::vector<TensorView> views;
    descs.reserve(ins.size());
    views.reserve(ins.size());
    for (const HostTensor& t : ins) {
        descs.push_back(t.view.desc());
        views.push_back(t.view);
    }

    const std::vector<TensorDesc> odescs = op.out_desc(descs, Backend::CPU);
    if (odescs.empty()) {
        throw std::runtime_error(std::string(what) + ": no output desc");
    }

    std::vector<HostTensor> ref;
    std::vector<HostTensor> got;
    ref.reserve(odescs.size());
    got.reserve(odescs.size());
    for (const TensorDesc& d : odescs) {
        ref.push_back(make_host_zeroed(d.dims, d.dtype, padded_out, d.layout));
        got.push_back(make_host_zeroed(d.dims, d.dtype, padded_out, d.layout));
    }

    std::vector<TensorView> rv, gv;
    for (HostTensor& t : ref) { rv.push_back(t.view); }
    for (HostTensor& t : got) { gv.push_back(t.view); }

    const Status cpu_st = op.compute(Backend::CPU, rv, views);
    if (cpu_st != Status::ok) {
        throw std::runtime_error(std::string(what) + ": cpu compute returned " +
                                 to_string(cpu_st));
    }

    std::vector<DeviceTensor> dins;
    dins.reserve(ins.size());
    for (const HostTensor& t : ins) { dins.push_back(to_device(t)); }
    std::vector<TensorView> dviews;
    dviews.reserve(dins.size());
    for (DeviceTensor& d : dins) { dviews.push_back(d.view); }

    std::vector<DeviceTensor> douts;
    douts.reserve(odescs.size());
    for (size_t i = 0; i < odescs.size(); ++i) {
        douts.push_back(alloc_like(gv[i], got[i]));
    }
    std::vector<TensorView> dv;
    dv.reserve(douts.size());
    for (DeviceTensor& d : douts) { dv.push_back(d.view); }

    const Status st = op.compute(Backend::CUDA, dv, dviews);
    if (st != Status::ok) {
        throw std::runtime_error(std::string(what) + ": cuda compute returned " +
                                 to_string(st));
    }
    CudaBuffer::sync();

    for (size_t i = 0; i < douts.size(); ++i) {
        from_device(douts[i], got[i]);
        if (exact) {
            expect_same_bytes(got[i], ref[i], what);
        } else {
            expect_same(got[i], ref[i], tol_abs, tol_rel, what);
        }
    }
}

inline void run_op_both(const BackendOp& op, std::span<const HostTensor> ins,
                        const char* what)
{
    run_op_both_impl(op, ins, what, true, 0.0f, 0.0f);
}

inline void run_op_close(const BackendOp& op, std::span<const HostTensor> ins,
                         float tol_abs, float tol_rel, const char* what,
                         bool padded_out = false)
{
    run_op_both_impl(op, ins, what, false, tol_abs, tol_rel, padded_out);
}

/// The quantized twin of `run_op_both_impl`: the views carry their quantization
/// metadata on both backends, the output is allocated from the CPU's descriptor
/// (its dtype is the caller's choice for Norm) and seeded with `out_qp`, and the
/// result is compared to the CPU's within `tol_abs`. One integer step of slack is
/// the realistic budget — the CPU evaluates the transcendentals with its own SIMD
/// approximations and dequantizes a row's tail without the vector path's FMA.
void run_quant_op(const BackendOp& op, std::span<const TensorView> in_views,
                  std::span<const HostTensor* const> owners, const QuantParams& out_qp,
                  float tol_abs, const char* what);

inline void run_quant_op(const BackendOp& op, std::span<const TensorView> in_views,
                         std::span<const HostTensor* const> owners,
                         const QuantParams& out_qp, float tol_abs, const char* what)
{
    std::vector<TensorDesc> descs;
    descs.reserve(in_views.size());
    for (const TensorView& v : in_views) { descs.push_back(v.desc()); }

    const std::vector<TensorDesc> odescs = op.out_desc(descs, Backend::CPU);
    if (odescs.empty()) {
        throw std::runtime_error(std::string(what) + ": no output desc");
    }
    const TensorDesc& od = odescs.front();

    HostTensor ref = make_host_zeroed(od.dims, od.dtype, false, od.layout);
    HostTensor got = make_host_zeroed(od.dims, od.dtype, false, od.layout);
    TensorView ref_view = with_quant_params(ref.view, out_qp);
    TensorView got_view = with_quant_params(got.view, out_qp);

    std::vector<TensorView> views(in_views.begin(), in_views.end());
    if (op.compute(Backend::CPU, std::span<TensorView>(&ref_view, 1), views) !=
        Status::ok) {
        throw std::runtime_error(std::string(what) + ": cpu compute failed");
    }

    std::vector<DeviceTensor> dins;
    dins.reserve(owners.size());
    for (size_t i = 0; i < owners.size(); ++i) {
        dins.push_back(to_device(*owners[i]));
        // `to_device` drops the metadata; the host arrays stay where they are
        // and the backend stages them.
        dins.back().view = with_quant_params(dins.back().view, in_views[i].quant_params());
    }
    std::vector<TensorView> dviews;
    dviews.reserve(dins.size());
    for (DeviceTensor& d : dins) { dviews.push_back(d.view); }

    DeviceTensor dout = alloc_like(got_view, got);
    dout.view = with_quant_params(dout.view, out_qp);

    std::vector<TensorView> dv = {dout.view};
    const Status st = op.compute(Backend::CUDA, dv, dviews);
    if (st != Status::ok) {
        throw std::runtime_error(std::string(what) + ": cuda compute returned " +
                                 to_string(st));
    }
    CudaBuffer::sync();
    from_device(dout, got);
    expect_same(got, ref, tol_abs, 0.0f, what);
}

// ============================================================
// bf16
// ============================================================

/// Every element of an f32 tensor rounded to bf16 and kept in f32 storage: the
/// CPU oracle's input, so it sees exactly the numbers the device holds.
inline HostTensor bf16_rounded_host(const HostTensor& src)
{
    HostTensor t = src;
    auto* p = reinterpret_cast<float*>(t.bytes.data());
    for (size_t i = 0; i < t.bytes.size() / sizeof(float); ++i) {
        const nnops::backend::cpu::bfloat16 b(p[i]);
        p[i] = static_cast<float>(b);
    }
    // A HostTensor's view points into its own `bytes`, and the copy above left it
    // pointing at `src`'s storage — which `t` has just rounded a *copy* of. Re-aim
    // it, or the oracle reads the unrounded values.
    t.view = TensorView(t.view.shape_span(), t.view.data_type(), t.bytes.data(),
                        t.view.pitch(), t.view.layout());
    return t;
}

/// The same values in bf16 storage. A pitched source keeps the 32 B row rule
/// for the new width; an NHWC one stays dense.
inline HostTensor to_bf16_host(const HostTensor& src, bool padded)
{
    const TensorView& s = src.view;
    const int64_t rows = s.rank() >= 2 ? s.total_rows() : 1;
    const int64_t cols = rows > 0 ? s.numel() / rows : 0;

    HostTensor t;
    const TensorView probe(s.shape_span(), DataType::bf16, nullptr, s.layout());
    t.bytes.assign(padded ? probe.desc().storage_bytes(32) : probe.storage_bytes(),
                   std::byte{0});
    t.view = padded ? TensorView(s.shape_span(), DataType::bf16, t.bytes.data(),
                                 probe.desc().row_pitch(32), s.layout())
                    : TensorView(s.shape_span(), DataType::bf16, t.bytes.data(),
                                 s.layout());

    for (int64_t r = 0; r < rows; ++r) {
        const auto* sp =
            reinterpret_cast<const float*>(src.bytes.data() + r * s.pitch());
        auto* dp = reinterpret_cast<nnops::backend::cpu::bfloat16*>(
            t.bytes.data() + r * t.view.pitch());
        for (int64_t c = 0; c < cols; ++c) { dp[c] = nnops::backend::cpu::bfloat16(sp[c]); }
    }
    return t;
}

/// True when the caller gave the view a row pitch beyond its dense width.
inline bool is_pitched(const HostTensor& t)
{
    const TensorView dense(t.view.shape_span(), t.view.data_type(), nullptr,
                           t.view.layout());
    return t.view.rank() >= 2 && t.view.pitch() != dense.pitch();
}

/// True when `d` describes the same shape and layout as `in`.
inline bool same_shape(const TensorDesc& d, const TensorDesc& in)
{
    if (d.rank != in.rank || d.layout != in.layout) { return false; }
    for (int64_t i = 0; i < d.rank; ++i) {
        if (d.dims[static_cast<size_t>(i)] != in.dims[static_cast<size_t>(i)]) {
            return false;
        }
    }
    return true;
}

/// Run `make` on the CPU over bf16-rounded f32 inputs and on the device over the
/// same values as bf16, then compare every output.
///
/// Off AArch64 the CPU has no bf16 route, so it cannot be the oracle over a bf16
/// tensor: rounding the inputs on the host first makes the values identical on
/// both sides — the CPU runs f32, the device runs bf16 — and comparing the
/// outputs as bf16 (the device rounds its accumulator at the store, the oracle is
/// rounded the same way) leaves accumulation order as the only difference.
/// Non-f32 inputs are indices and pass through untouched, so an index-driven
/// operator sees the same indices on both sides. Every input keeps the pitch it
/// was built with; a same-shape output takes that pitch and any other output is
/// dense.
/// The bf16 runner takes the same descriptor/call pair as BackendOp.
using Bf16Op = BackendOp;

void run_op_bf16(const Bf16Op& op, std::span<const HostTensor> ins, float tol_abs,
                 float tol_rel, const char* what)
{
    std::vector<HostTensor> cpu_src;
    std::vector<HostTensor> dev_src;
    cpu_src.reserve(ins.size());
    dev_src.reserve(ins.size());

    std::vector<TensorDesc> cpu_descs;
    std::vector<TensorDesc> dev_descs;
    cpu_descs.reserve(ins.size());
    dev_descs.reserve(ins.size());
    for (const HostTensor& t : ins) {
        if (t.view.data_type() == DataType::f32) {
            cpu_src.push_back(bf16_rounded_host(t));
            dev_src.push_back(to_bf16_host(t, is_pitched(t)));
        } else {
            cpu_src.push_back(t);
            dev_src.push_back(t);
        }
        cpu_descs.push_back(cpu_src.back().view.desc());
        dev_descs.push_back(dev_src.back().view.desc());
    }

    std::vector<TensorView> cpu_views;
    cpu_views.reserve(cpu_src.size());
    for (HostTensor& t : cpu_src) { cpu_views.push_back(t.view); }

    const std::vector<TensorDesc> odescs = op.out_desc(cpu_descs, Backend::CPU);
    if (odescs.empty()) {
        throw std::runtime_error(std::string(what) + ": no output desc");
    }

    // A same-shape output inherits its input's row pitch. The shape-preserving
    // kernels (softmax, the norm family, cumsum) walk the output with the input's
    // stride, and their descriptors carry no stride of their own, so the pitch
    // the caller allocated for the input is the one they assume for the output.
    // A shape-changing output has no such twin and is dense.
    std::vector<HostTensor> ref;
    ref.reserve(odescs.size());
    for (const TensorDesc& d : odescs) {
        const bool pitched = is_pitched(cpu_src[0]) && same_shape(d, cpu_descs[0]);
        ref.push_back(make_host_zeroed(d.dims, d.dtype, pitched, d.layout));
    }
    std::vector<TensorView> rv;
    for (HostTensor& t : ref) { rv.push_back(t.view); }
    if (op.compute(Backend::CPU, rv, cpu_views) != Status::ok) {
        throw std::runtime_error(std::string(what) + ": cpu compute failed");
    }

    std::vector<DeviceTensor> dins;
    dins.reserve(dev_src.size());
    for (const HostTensor& t : dev_src) { dins.push_back(to_device(t)); }
    std::vector<TensorView> dviews;
    dviews.reserve(dins.size());
    for (DeviceTensor& d : dins) { dviews.push_back(d.view); }

    const std::vector<TensorDesc> dodescs = op.out_desc(dev_descs, Backend::CUDA);
    if (dodescs.size() != odescs.size()) {
        throw std::runtime_error(std::string(what) + ": output count mismatch");
    }

    std::vector<HostTensor> got;
    std::vector<DeviceTensor> douts;
    got.reserve(dodescs.size());
    douts.reserve(dodescs.size());
    for (const TensorDesc& d : dodescs) {
        const bool pitched = is_pitched(dev_src[0]) && same_shape(d, dev_descs[0]);
        got.push_back(make_host_zeroed(d.dims, d.dtype, pitched, d.layout));
    }
    for (size_t i = 0; i < dodescs.size(); ++i) {
        douts.push_back(alloc_like(got[i].view, got[i]));
    }
    std::vector<TensorView> dv;
    dv.reserve(douts.size());
    for (DeviceTensor& d : douts) { dv.push_back(d.view); }

    const Status st = op.compute(Backend::CUDA, dv, dviews);
    if (st != Status::ok) {
        throw std::runtime_error(std::string(what) + ": cuda compute returned " +
                                 to_string(st));
    }
    CudaBuffer::sync();

    for (size_t i = 0; i < douts.size(); ++i) {
        from_device(douts[i], got[i]);
        const DataType dt = got[i].view.data_type();
        if (dt == DataType::f32) {
            expect_same(got[i], ref[i], tol_abs, tol_rel, what);
        } else if (dt == DataType::bf16) {
            expect_same(got[i], to_bf16_host(ref[i], is_pitched(got[i])), tol_abs,
                        tol_rel, what);
        } else {
            expect_same_bytes(got[i], ref[i], what);
        }
    }
}


// ---- the attention / recurrent free functions over positional slot lists ----

inline AttentionInputs attention_slots(std::span<const TensorView> in)
{
    AttentionInputs a;
    const auto at = [in](size_t i) { return i < in.size() ? in[i] : TensorView{}; };
    a.query = at(0);
    a.key = at(1);
    a.value = at(2);
    a.attention_bias = at(3);
    a.key_padding_mask = at(4);
    a.head_sink = at(5);
    a.cu_seqlens_q = at(6);
    a.cu_seqlens_k = at(7);
    a.output_gate = at(8);
    return a;
}

inline CausalAttentionInputs causal_attention_slots(std::span<const TensorView> in)
{
    CausalAttentionInputs c;
    const auto at = [in](size_t i) { return i < in.size() ? in[i] : TensorView{}; };
    c.query = at(0);
    c.k_cache = at(1);
    c.v_cache = at(2);
    c.kv_seqlens = at(3);
    c.position_ids = at(4);
    c.k_scale = at(5);
    c.v_scale = at(6);
    c.head_sink = at(7);
    c.output_gate = at(8);
    return c;
}

inline MultiLatentAttentionInputs mla_slots(const MultiLatentAttentionAttributes& attrs,
                                            std::span<const TensorView> in)
{
    MultiLatentAttentionInputs m;
    size_t i = 0;
    const auto take = [&](TensorView& dst) {
        if (i < in.size()) { dst = in[i]; }
        ++i;
    };
    take(m.query);
    take(m.key);
    if (!attrs.absorbed) { take(m.value); }
    take(m.attention_bias);
    take(m.past_key);
    if (!attrs.absorbed) { take(m.past_value); }
    take(m.seqlens_k);
    take(m.position_ids);
    take(m.cu_seqlens_q);
    take(m.cu_seqlens_k);
    return m;
}

inline LinearAttentionInputs linear_attention_slots(std::span<const TensorView> in)
{
    LinearAttentionInputs l;
    const auto at = [in](size_t i) { return i < in.size() ? in[i] : TensorView{}; };
    l.query = at(0);
    l.key = at(1);
    l.value = at(2);
    l.gate = at(3);
    l.conv_weight = at(4);
    l.beta = at(5);
    return l;
}

inline RecurrentInputs recurrent_slots(std::span<const TensorView> in)
{
    RecurrentInputs r;
    const auto at = [in](size_t i) { return i < in.size() ? in[i] : TensorView{}; };
    r.x = at(0);
    r.w = at(1);
    r.r = at(2);
    r.b = at(3);
    r.sequence_lens = at(4);
    r.initial_h = at(5);
    r.initial_c = at(6);
    r.p = at(7);
    return r;
}

inline RoPEInputs rope_slots(std::span<const TensorView> in)
{
    RoPEInputs r;
    const auto at = [in](size_t i) { return i < in.size() ? in[i] : TensorView{}; };
    r.input = at(0);
    r.scale = at(1);
    r.bias = at(2);
    r.cos = at(3);
    r.sin = at(4);
    r.position_ids = at(5);
    return r;
}

/// attention() and causal_attention(), one BackendOp over both contracts.
inline BackendOp attention_op(const AttentionAttributes& attrs, bool causal)
{
    return {[attrs](std::span<const TensorDesc> d, Backend) {
                TensorDesc o;
                return is_ok(attention_output_desc(d, o, attrs)) ? std::vector<TensorDesc>{o}
                                                          : std::vector<TensorDesc>{};
            },
            [attrs, causal](Backend be, std::span<TensorView> o,
                            std::span<const TensorView> i) {
                const ComputeContext& c = be == Backend::CUDA ? cuda_context() : cpu_context();
                return causal ? causal_attention(attrs, o[0], causal_attention_slots(i), c)
                              : attention(attrs, o[0], attention_slots(i), c);
            }};
}

inline BackendOp mla_op(const MultiLatentAttentionAttributes& attrs)
{
    return {[attrs](std::span<const TensorDesc> d, Backend) {
                TensorDesc o;
                return is_ok(multi_latent_attention_output_desc(attrs, d, o))
                           ? std::vector<TensorDesc>{o}
                           : std::vector<TensorDesc>{};
            },
            [attrs](Backend be, std::span<TensorView> o,
                    std::span<const TensorView> i) {
                return multi_latent_attention(attrs, o[0], mla_slots(attrs, i),
                                              be == Backend::CUDA ? cuda_context()
                                                                  : cpu_context());
            }};
}

inline BackendOp linear_attention_op(const LinearAttentionAttributes& attrs)
{
    return {[attrs](std::span<const TensorDesc> d, Backend) {
                TensorDesc o, st;
                return is_ok(linear_attention_output_desc(attrs, d, o, st))
                           ? std::vector<TensorDesc>{o, st}
                           : std::vector<TensorDesc>{};
            },
            [attrs](Backend be, std::span<TensorView> o,
                    std::span<const TensorView> i) {
                return linear_attention(attrs, o[0], o[1], linear_attention_slots(i),
                                        be == Backend::CUDA ? cuda_context()
                                                            : cpu_context());
            }};
}

inline BackendOp rope_op(const RoPEAttributes& attrs)
{
    return {[](std::span<const TensorDesc> d, Backend) {
                TensorDesc o;
                return is_ok(rope_output_desc(d, o)) ? std::vector<TensorDesc>{o}
                                                     : std::vector<TensorDesc>{};
            },
            [attrs](Backend be, std::span<TensorView> o,
                    std::span<const TensorView> i) {
                ComputeContext ctx = be == Backend::CUDA ? cuda_context() : cpu_context();
                return rope(attrs, o[0], rope_slots(i), ctx);
            }};
}

/// The recurrent family: one BackendOp per attribute type. Y_c may be absent.
inline BackendOp recurrent_op(const RnnAttributes& attrs)
{
    return {[attrs](std::span<const TensorDesc> d, Backend) {
                TensorDesc y, yh;
                return is_ok(rnn_output_desc(attrs, d, y, yh))
                           ? std::vector<TensorDesc>{y, yh}
                           : std::vector<TensorDesc>{};
            },
            [attrs](Backend be, std::span<TensorView> o,
                    std::span<const TensorView> i) {
                ComputeContext ctx = be == Backend::CUDA ? cuda_context() : cpu_context();
                return rnn(attrs, o[0], o[1], recurrent_slots(i), ctx);
            }};
}

inline BackendOp recurrent_op(const GruAttributes& attrs)
{
    return {[attrs](std::span<const TensorDesc> d, Backend) {
                TensorDesc y, yh;
                return is_ok(gru_output_desc(attrs, d, y, yh))
                           ? std::vector<TensorDesc>{y, yh}
                           : std::vector<TensorDesc>{};
            },
            [attrs](Backend be, std::span<TensorView> o,
                    std::span<const TensorView> i) {
                ComputeContext ctx = be == Backend::CUDA ? cuda_context() : cpu_context();
                return gru(attrs, o[0], o[1], recurrent_slots(i), ctx);
            }};
}

inline BackendOp recurrent_op(const LstmAttributes& attrs)
{
    return {[attrs](std::span<const TensorDesc> d, Backend) {
                TensorDesc y, yh, yc;
                return is_ok(lstm_output_desc(attrs, d, y, yh, yc))
                           ? std::vector<TensorDesc>{y, yh, yc}
                           : std::vector<TensorDesc>{};
            },
            [attrs](Backend be, std::span<TensorView> o,
                    std::span<const TensorView> i) {
                TensorView no_out{};
                TensorView& yc = o.size() > 2 ? o[2] : no_out;
                ComputeContext ctx = be == Backend::CUDA ? cuda_context() : cpu_context();
                return lstm(attrs, o[0], o[1], yc, recurrent_slots(i), ctx);
            }};
}

}  // namespace nnops::test

#endif  // NNOPS_HAS_CUDA
