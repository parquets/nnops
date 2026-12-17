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
#include <AEEStdErr.h>
#include <dspqueue.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "nnops_htp.h"
#include "hexagon_protocol.h"
#include "hvx_eltwise.h"

struct nnops_dsp_ctx {
    dspqueue_t queue;
    uint64_t total_us;
    uint64_t n_ops;
};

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

/* ---------- operator handlers ---------- */

static int32_t proc_eltwise(const struct nnops_hex_req* req,
                            const struct dspqueue_buffer* bufs, uint32_t n_bufs)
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
            status = proc_eltwise(&req, bufs, n_bufs);
            if (req.n_tensors >= 1) {
                out_idx = (int32_t)req.tensors[req.n_tensors - 1].buf_index;
            }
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
