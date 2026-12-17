/*
 * nnops_htp_dsp.c -- Hexagon DSP side of the nnops backend.
 *
 * Implements the FastRPC lifecycle (open/close/start/stop), the dspqueue
 * message loop, and the operator dispatch. Operator kernels are HVX-vectorized
 * (see hvx_eltwise.h).
 */

#define FARF_ERROR 1
#define FARF_HIGH  1

#include <HAP_farf.h>
#include <HAP_power.h>
#include <HAP_perf.h>
#include <HAP_compute_res.h>
#include <AEEStdErr.h>
#include <dspqueue.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "nnops_htp.h"
#include "hexagon_protocol.h"
#include "hvx_eltwise.h"

#define NNOPS_DMA_CHUNK_BYTES (256u * 1024u)
#define NNOPS_DMA_MAX_DESC    4

struct nnops_dsp_ctx {
    dspqueue_t queue;
    uint64_t total_us;
    uint64_t n_ops;

    uint8_t* vtcm_base;
    uint32_t vtcm_size;
    uint32_t vtcm_rctx;
    int      vtcm_state;  /* 0 = not acquired, 1 = acquired, -1 = failed */
};

static hexagon_udma_descriptor_type0_t g_dma_desc[NNOPS_DMA_MAX_DESC]
    __attribute__((aligned(64)));

static int power_ctx;

static void power_on(void)
{
    HAP_power_request_t req;

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_apptype;
    req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    (void)HAP_power_set((void*)&power_ctx, &req);

    /* Lock DSP to the performance corner; otherwise HVX runs at ~1/3 clock. */
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = 1;
    req.dcvs_v3.dcvs_enable = 1;
    req.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    req.dcvs_v3.set_bus_params = 1;
    req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params = 1;
    req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable = 1;
    req.dcvs_v3.sleep_disable = 1;
    (void)HAP_power_set((void*)&power_ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = 1;
    (void)HAP_power_set((void*)&power_ctx, &req);
}

/* ---------- VTCM + UDMA helpers ---------- */

/* Acquire VTCM lazily on the dspqueue callback thread (the VTCM mapping is
 * thread-local; FastRPC open runs on a different thread). */
static int ensure_vtcm(struct nnops_dsp_ctx* ctx)
{
    if (ctx->vtcm_state == 1) {
        return 1;
    }
    if (ctx->vtcm_state == -1) {
        return 0;
    }
    unsigned total = 0;
    HAP_compute_res_query_VTCM(0, &total, NULL, NULL, NULL);
    /* Two double-buffered slots need 6 * chunk bytes; request 2 MB so several
     * sessions can coexist in the 8 MB VTCM instead of one taking all of it. */
    unsigned want = 2u * 1024u * 1024u;
    if (total < want) {
        want = total;
    }
    if (want < 6u * NNOPS_DMA_CHUNK_BYTES) {
        ctx->vtcm_state = -1;
        return 0;
    }
    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_vtcm_param(&attr, want, 0);
    /* Short timeout: if VTCM is busy, fall back to the direct HVX path rather
     * than stalling the first op. */
    unsigned rctx = HAP_compute_res_acquire(&attr, 1000);
    if (rctx == 0) {
        FARF(ERROR, "nnops: HAP_compute_res_acquire failed");
        ctx->vtcm_state = -1;
        return 0;
    }
    void* p = HAP_compute_res_attr_get_vtcm_ptr(&attr);
    if (p == NULL) {
        HAP_compute_res_release(rctx);
        ctx->vtcm_state = -1;
        return 0;
    }
    uintptr_t base = ((uintptr_t)p + 127u) & ~(uintptr_t)127u;
    ctx->vtcm_base = (uint8_t*)base;
    ctx->vtcm_size = want - (uint32_t)(base - (uintptr_t)p);
    ctx->vtcm_rctx = rctx;
    ctx->vtcm_state = 1;
    FARF(HIGH, "nnops: VTCM acquired %u bytes at %p",
         (unsigned)ctx->vtcm_size, (void*)ctx->vtcm_base);
    return 1;
}

static void release_vtcm(struct nnops_dsp_ctx* ctx)
{
    if (ctx->vtcm_state == 1 && ctx->vtcm_rctx != 0) {
        HAP_compute_res_release(ctx->vtcm_rctx);
        FARF(HIGH, "nnops: VTCM released");
    }
    ctx->vtcm_state = 0;
    ctx->vtcm_base = NULL;
    ctx->vtcm_size = 0;
    ctx->vtcm_rctx = 0;
}

static int dma_chain_push(int* nd, void* dst, const void* src, uint32_t bytes)
{
    if (bytes == 0 || *nd >= NNOPS_DMA_MAX_DESC) {
        return -1;
    }
    hexagon_udma_descriptor_type0_t* d = &g_dma_desc[*nd];
    memset(d, 0, sizeof(*d));
    d->length = bytes;
    d->desctype = HEXAGON_UDMA_DESC_DESCTYPE_TYPE0;
    d->dstcomp = HEXAGON_UDMA_DESC_COMP_NONE;
    d->srccomp = HEXAGON_UDMA_DESC_COMP_NONE;
    d->dstbypass = 1;
    d->srcbypass = 1;
    d->order = 0;
    d->dstate = 0;
    d->src = (void*)src;
    d->dst = dst;
    d->next = NULL;
    if (*nd > 0) {
        g_dma_desc[*nd - 1].next = (void*)d;
    }
    ++(*nd);
    return 0;
}

static void dma_chain_start(int nd)
{
    if (nd > 0) {
        Q6_dmstart_A((void*)&g_dma_desc[0]);
    }
}

static void dma_chain_wait(int nd)
{
    if (nd > 0) {
        (void)Q6_R_dmwait();
    }
}

static void dma_push_load(int* nd, uint8_t* slot, uint32_t bytes, int64_t offset,
                          const void* pa, const void* pb, void* po,
                          int add_to, int a_scalar, int b_scalar)
{
    const uint8_t* a = (const uint8_t*)pa + offset;
    const uint8_t* b = (const uint8_t*)pb + offset;
    uint8_t* o = (uint8_t*)po + offset;
    if (!a_scalar) {
        dma_chain_push(nd, slot, a, bytes);
    }
    if (!b_scalar) {
        dma_chain_push(nd, slot + NNOPS_DMA_CHUNK_BYTES, b, bytes);
    }
    if (add_to) {
        dma_chain_push(nd, slot + 2u * NNOPS_DMA_CHUNK_BYTES, o, bytes);
    }
}

/* Double-buffered VTCM pipeline: while HVX computes chunk i in one VTCM slot,
 * UDMA stores chunk i-1's output and prefetches chunk i+1 into the other slot. */
static int eltwise_vtcm(struct nnops_dsp_ctx* ctx, int32_t dtype, int32_t op,
                        int add_to, int a_scalar, int b_scalar,
                        const void* pa, const void* pb, void* po, int64_t n)
{
    if (!ensure_vtcm(ctx)) {
        return 0;
    }
    const uint32_t elem = (dtype == NNOPS_HEX_DTYPE_F32) ? 4u : 2u;
    const uint32_t chunk = NNOPS_DMA_CHUNK_BYTES;
    if (ctx->vtcm_size < 6u * chunk) {
        return 0;
    }
    const int64_t total_bytes = n * (int64_t)elem;
    const int64_t n_chunks = (total_bytes + chunk - 1) / chunk;
    if (n_chunks < 2) {
        return 0;  /* one chunk: direct HVX path is cheaper */
    }

    uint8_t* slot[2];
    slot[0] = ctx->vtcm_base;
    slot[1] = ctx->vtcm_base + 3u * chunk;

    float a_sf = 0.0f, b_sf = 0.0f;
    _Float16 a_sh = (_Float16)0.0f, b_sh = (_Float16)0.0f;
    if (dtype == NNOPS_HEX_DTYPE_F32) {
        if (a_scalar) { a_sf = *(const float*)pa; }
        if (b_scalar) { b_sf = *(const float*)pb; }
    } else {
        if (a_scalar) { a_sh = *(const _Float16*)pa; }
        if (b_scalar) { b_sh = *(const _Float16*)pb; }
    }

    /* Preload chunk 0 into slot 0. */
    uint32_t first_bytes = (uint32_t)(total_bytes < (int64_t)chunk ? total_bytes : chunk);
    int nd = 0;
    dma_push_load(&nd, slot[0], first_bytes, 0, pa, pb, po, add_to, a_scalar, b_scalar);
    dma_chain_start(nd);
    dma_chain_wait(nd);

    for (int64_t i = 0; i < n_chunks; ++i) {
        const int cur = (int)(i & 1);
        const int nxt = cur ^ 1;
        const int64_t cur_off = i * chunk;
        const int64_t last_off = total_bytes - cur_off;
        const uint32_t cur_bytes =
            (uint32_t)(last_off < (int64_t)chunk ? last_off : (int64_t)chunk);

        /* Chain: store previous output from nxt slot, then load chunk i+1. */
        nd = 0;
        if (i >= 1) {
            const int64_t prev_off = (i - 1) * chunk;
            dma_chain_push(&nd, (uint8_t*)po + prev_off,
                           slot[nxt] + 2u * chunk, chunk);
        }
        const int64_t next_idx = i + 1;
        if (next_idx < n_chunks) {
            const int64_t next_off = next_idx * chunk;
            const int64_t rem = total_bytes - next_off;
            const uint32_t next_bytes =
                (uint32_t)(rem < (int64_t)chunk ? rem : (int64_t)chunk);
            dma_push_load(&nd, slot[nxt], next_bytes, next_off, pa, pb, po,
                          add_to, a_scalar, b_scalar);
        }
        dma_chain_start(nd);

        /* Compute chunk i in the current slot while DMA runs. */
        const int64_t cur_elems = cur_bytes / elem;
        const uint8_t* va = slot[cur];
        const uint8_t* vb = slot[cur] + chunk;
        uint8_t* vo = slot[cur] + 2u * chunk;
        if (dtype == NNOPS_HEX_DTYPE_F32) {
            if (a_scalar || b_scalar) {
                hx_eltwise_f32_scalar(op, add_to, a_scalar, a_sf,
                                      (const float*)va, b_sf, (const float*)vb,
                                      (float*)vo, cur_elems);
            } else {
                hx_eltwise_f32(op, add_to, (const float*)va, (const float*)vb,
                               (float*)vo, cur_elems);
            }
        } else {
            if (a_scalar || b_scalar) {
                hx_eltwise_f16_scalar(op, add_to, a_scalar, a_sh,
                                      (const _Float16*)va, b_sh, (const _Float16*)vb,
                                      (_Float16*)vo, cur_elems);
            } else {
                hx_eltwise_f16(op, add_to, (const _Float16*)va, (const _Float16*)vb,
                               (_Float16*)vo, cur_elems);
            }
        }

        dma_chain_wait(nd);
    }

    /* Store the last chunk. */
    const int last_slot = (int)((n_chunks - 1) & 1);
    const int64_t last_off = (n_chunks - 1) * chunk;
    const uint32_t last_bytes = (uint32_t)(total_bytes - last_off);
    nd = 0;
    dma_chain_push(&nd, (uint8_t*)po + last_off, slot[last_slot] + 2u * chunk, last_bytes);
    dma_chain_start(nd);
    dma_chain_wait(nd);
    return 1;
}

/* ---------- operator handlers ---------- */

static int32_t proc_eltwise_full(const struct nnops_hex_req* req,
                                 const struct dspqueue_buffer* bufs, uint32_t n_bufs,
                                 struct nnops_dsp_ctx* ctx)
{
    if (req->n_inputs != 2 || req->n_tensors != 3) {
        return NNOPS_HEX_STATUS_INVALID_ARGUMENT;
    }
    if (req->n_bufs > n_bufs) {
        return NNOPS_HEX_STATUS_INVALID_ARGUMENT;
    }
    const struct nnops_hex_tensor* ta = &req->tensors[0];
    const struct nnops_hex_tensor* tb = &req->tensors[1];
    const struct nnops_hex_tensor* to = &req->tensors[2];

    if (ta->buf_index >= n_bufs || tb->buf_index >= n_bufs || to->buf_index >= n_bufs) {
        return NNOPS_HEX_STATUS_INVALID_ARGUMENT;
    }
    if (ta->dtype != tb->dtype || ta->dtype != to->dtype) {
        return NNOPS_HEX_STATUS_INVALID_ARGUMENT;
    }
    if (ta->rank > NNOPS_HEX_MAX_RANK || tb->rank > NNOPS_HEX_MAX_RANK ||
        to->rank > NNOPS_HEX_MAX_RANK) {
        return NNOPS_HEX_STATUS_INVALID_ARGUMENT;
    }
    const void* pa = bufs[ta->buf_index].ptr;
    const void* pb = bufs[tb->buf_index].ptr;
    void* po = bufs[to->buf_index].ptr;
    if (pa == NULL || pb == NULL || po == NULL) {
        return NNOPS_HEX_STATUS_INVALID_ARGUMENT;
    }

    const int64_t n = to->numel;
    const int64_t an = ta->numel;
    const int64_t bn = tb->numel;
    if (n < 0 || an < 0 || bn < 0) {
        return NNOPS_HEX_STATUS_INVALID_ARGUMENT;
    }
    if (!(an == n || an == 1) || !(bn == n || bn == 1)) {
        return NNOPS_HEX_STATUS_UNSUPPORTED;
    }
    if (n == 0) {
        return NNOPS_HEX_STATUS_OK;
    }

    const int32_t op = req->attrs[0];
    if (op < NNOPS_HEX_ELTWISE_ADD || op > NNOPS_HEX_ELTWISE_POW) {
        return NNOPS_HEX_STATUS_INVALID_ARGUMENT;
    }
    const int add_to = (req->flags & NNOPS_HEX_REQ_F_ADD_TO) ? 1 : 0;
    const int a_scalar = (req->flags & NNOPS_HEX_REQ_F_A_SCALAR) ? 1 : 0;
    const int b_scalar = (req->flags & NNOPS_HEX_REQ_F_B_SCALAR) ? 1 : 0;

    if (ta->dtype == NNOPS_HEX_DTYPE_F32) {
        if (eltwise_vtcm(ctx, ta->dtype, op, add_to, a_scalar, b_scalar,
                         pa, pb, po, n)) {
            return NNOPS_HEX_STATUS_OK;
        }
        const float* a = (const float*)pa;
        const float* b = (const float*)pb;
        float* out = (float*)po;
        if (a_scalar || b_scalar) {
            hx_eltwise_f32_scalar(op, add_to, a_scalar, a_scalar ? a[0] : 0.0f, a,
                                  b_scalar ? b[0] : 0.0f, b, out, n);
        } else {
            hx_eltwise_f32(op, add_to, a, b, out, n);
        }
        return NNOPS_HEX_STATUS_OK;
    }
    if (ta->dtype == NNOPS_HEX_DTYPE_F16) {
        if (eltwise_vtcm(ctx, ta->dtype, op, add_to, a_scalar, b_scalar,
                         pa, pb, po, n)) {
            return NNOPS_HEX_STATUS_OK;
        }
        const _Float16* a = (const _Float16*)pa;
        const _Float16* b = (const _Float16*)pb;
        _Float16* out = (_Float16*)po;
        if (a_scalar || b_scalar) {
            hx_eltwise_f16_scalar(op, add_to, a_scalar,
                                  a_scalar ? a[0] : (_Float16)0.0f, a,
                                  b_scalar ? b[0] : (_Float16)0.0f, b, out, n);
        } else {
            hx_eltwise_f16(op, add_to, a, b, out, n);
        }
        return NNOPS_HEX_STATUS_OK;
    }
    return NNOPS_HEX_STATUS_UNSUPPORTED;
}

/* ---------- dspqueue message loop ---------- */

static void send_rsp(dspqueue_t queue, uint32_t opcode, int32_t status, uint64_t cycles,
                     const struct dspqueue_buffer* req_bufs, uint32_t n_req_bufs,
                     int32_t flush_buf_index)
{
    struct nnops_hex_rsp rsp;
    memset(&rsp, 0, sizeof(rsp));
    rsp.magic = NNOPS_HEX_MAGIC;
    rsp.opcode = opcode;
    rsp.status = status;
    rsp.cycles = cycles;

    /* Return the request buffers: drop our reference on each, and flush +
     * invalidate the output buffer so the host sees the DSP's writes. */
    struct dspqueue_buffer rsp_bufs[NNOPS_HEX_MAX_BUFS];
    memset(rsp_bufs, 0, sizeof(rsp_bufs));
    uint32_t n_rsp_bufs = 0;
    for (uint32_t i = 0; i < n_req_bufs && i < NNOPS_HEX_MAX_BUFS; ++i) {
        rsp_bufs[n_rsp_bufs].fd = req_bufs[i].fd;
        rsp_bufs[n_rsp_bufs].flags = DSPQUEUE_BUFFER_FLAG_DEREF;
        if ((int32_t)i == flush_buf_index) {
            rsp_bufs[n_rsp_bufs].flags |= DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER |
                                          DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
        }
        ++n_rsp_bufs;
    }

    int err = dspqueue_write(queue, 0, n_rsp_bufs, n_rsp_bufs ? rsp_bufs : NULL,
                             sizeof(rsp), (const uint8_t*)&rsp, DSPQUEUE_TIMEOUT_NONE);
    if (err != 0) {
        FARF(ERROR, "nnops: dspqueue_write failed 0x%08x", (unsigned)err);
    }
}

static void packet_callback(dspqueue_t queue, int error, void* context)
{
    struct nnops_dsp_ctx* ctx = (struct nnops_dsp_ctx*)context;
    (void)error;

    for (;;) {
        struct nnops_hex_req req;
        struct dspqueue_buffer bufs[NNOPS_HEX_MAX_BUFS];
        uint32_t flags = 0, msg_len = 0, n_bufs = 0;
        memset(&req, 0, sizeof(req));
        memset(bufs, 0, sizeof(bufs));

        int err = dspqueue_read_noblock(queue, &flags, NNOPS_HEX_MAX_BUFS, &n_bufs,
                                        bufs, sizeof(req), &msg_len, (uint8_t*)&req);
        if (err == AEE_EWOULDBLOCK) {
            return;
        }
        if (err != 0) {
            FARF(ERROR, "nnops: dspqueue_read failed 0x%08x", (unsigned)err);
            return;
        }
        if (msg_len != sizeof(req) || req.magic != NNOPS_HEX_MAGIC ||
            req.version != NNOPS_HEX_VERSION) {
            FARF(ERROR, "nnops: malformed request len=%u magic=0x%08x ver=%u",
                 (unsigned)msg_len, (unsigned)req.magic, (unsigned)req.version);
            send_rsp(queue, req.opcode, NNOPS_HEX_STATUS_INVALID_ARGUMENT, 0, bufs, n_bufs, -1);
            continue;
        }

        uint64_t t1 = HAP_perf_get_time_us();
        int32_t status;
        int32_t out_idx = -1;
        switch (req.opcode) {
        case NNOPS_HEX_OP_ELTWISE:
            status = proc_eltwise_full(&req, bufs, n_bufs, ctx);
            if (req.n_tensors >= 1) {
                out_idx = (int32_t)req.tensors[req.n_tensors - 1].buf_index;
            }
            break;
        case NNOPS_HEX_OP_SHUTDOWN:
            release_vtcm(ctx);
            status = NNOPS_HEX_STATUS_OK;
            break;
        default:
            status = NNOPS_HEX_STATUS_UNSUPPORTED;
            break;
        }
        uint64_t t2 = HAP_perf_get_time_us();
        ctx->total_us += (t2 - t1);
        ctx->n_ops += 1;
        send_rsp(queue, req.opcode, status, (uint64_t)(t2 - t1), bufs, n_bufs, out_idx);
    }
}

static void error_callback(dspqueue_t queue, int error, void* context)
{
    (void)queue;
    (void)context;
    FARF(ERROR, "nnops: dspqueue error 0x%08x", (unsigned)error);
}

/* ---------- FastRPC lifecycle ---------- */

AEEResult nnops_htp_open(const char* uri, remote_handle64* handle)
{
    (void)uri;
    struct nnops_dsp_ctx* ctx = (struct nnops_dsp_ctx*)calloc(1, sizeof(*ctx));
    if (ctx == NULL) {
        return AEE_ENOMEMORY;
    }
    *handle = (remote_handle64)ctx;
    power_on();
    FARF(HIGH, "nnops: session opened");
    return AEE_SUCCESS;
}

AEEResult nnops_htp_close(remote_handle64 handle)
{
    struct nnops_dsp_ctx* ctx = (struct nnops_dsp_ctx*)handle;
    if (ctx == NULL) {
        return AEE_EBADPARM;
    }
    if (ctx->queue != NULL) {
        return AEE_EITEMBUSY;
    }
    FARF(HIGH, "nnops: session closed (ops=%llu us=%llu)",
         (unsigned long long)ctx->n_ops, (unsigned long long)ctx->total_us);
    free(ctx);
    return AEE_SUCCESS;
}

AEEResult nnops_htp_start(remote_handle64 handle, uint64_t dsp_queue_id)
{
    struct nnops_dsp_ctx* ctx = (struct nnops_dsp_ctx*)handle;
    if (ctx == NULL) {
        return AEE_EBADPARM;
    }
    if (ctx->queue != NULL) {
        return AEE_EITEMBUSY;
    }
    int err = dspqueue_import(dsp_queue_id, packet_callback, error_callback, ctx, &ctx->queue);
    if (err != 0) {
        FARF(ERROR, "nnops: dspqueue_import failed 0x%08x", (unsigned)err);
        return err;
    }
    FARF(HIGH, "nnops: dspqueue imported");
    return AEE_SUCCESS;
}

AEEResult nnops_htp_stop(remote_handle64 handle)
{
    struct nnops_dsp_ctx* ctx = (struct nnops_dsp_ctx*)handle;
    if (ctx == NULL) {
        return AEE_EBADPARM;
    }
    if (ctx->queue == NULL) {
        return AEE_EBADSTATE;
    }
    int err = dspqueue_close(ctx->queue);
    ctx->queue = NULL;
    if (err != 0) {
        return err;
    }
    return AEE_SUCCESS;
}
