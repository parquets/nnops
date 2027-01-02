/*
 * hvx_eltwise.h -- HVX-vectorized element-wise binary kernels (f32 / f16).
 *
 * 128-byte HVX vectors: 32 f32 or 64 f16 lanes per vector. The aligned path
 * uses HVX_Vector (vmem) at full DDR bandwidth; when any pointer is not
 * 128-byte aligned it falls back to HVX_UVector (vmemu). Tails (< one vector)
 * run scalar. f32 arithmetic uses qf32 on arch < 79 (no native IEEE f32 HVX
 * ops there); f16 uses native HVX fp16 ops on arch >= 79.
 */
#ifndef NNOPS_HVX_ELTWISE_H
#define NNOPS_HVX_ELTWISE_H

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#include "hexagon_protocol.h"

#define HX_VLEN       128
#define HX_F32_LANES  (HX_VLEN / 4)
#define HX_F16_LANES  (HX_VLEN / 2)

static inline int hx_is_aligned(const void* p)
{
    return (((uintptr_t)p) & (HX_VLEN - 1)) == 0;
}

static inline HVX_Vector hx_splat_f32(float v)
{
    union { float f; uint32_t u; } u;
    u.f = v;
    return Q6_V_vsplat_R(u.u);
}

static inline HVX_Vector hx_splat_f16(_Float16 v)
{
    union { _Float16 h; uint16_t u; } u;
    u.h = v;
    return Q6_Vh_vsplat_R(u.u);
}

/* ---------- f32 vector arithmetic ---------- */

#if __HVX_ARCH__ >= 79
static inline HVX_Vector hx_vf_add(HVX_Vector a, HVX_Vector b)
{
    return Q6_Vsf_vadd_VsfVsf(a, b);
}
static inline HVX_Vector hx_vf_sub(HVX_Vector a, HVX_Vector b)
{
    return Q6_Vsf_vsub_VsfVsf(a, b);
}
static inline HVX_Vector hx_vf_mul(HVX_Vector a, HVX_Vector b)
{
    return Q6_Vsf_vmpy_VsfVsf(a, b);
}
#else
static inline HVX_Vector hx_vf_add(HVX_Vector a, HVX_Vector b)
{
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}
static inline HVX_Vector hx_vf_sub(HVX_Vector a, HVX_Vector b)
{
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}
static inline HVX_Vector hx_vf_mul(HVX_Vector a, HVX_Vector b)
{
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}
#endif

static inline HVX_Vector hx_vf_min(HVX_Vector a, HVX_Vector b)
{
    HVX_VectorPred p = Q6_Q_vcmp_gt_VsfVsf(b, a); /* a < b */
    return Q6_V_vmux_QVV(p, a, b);
}

static inline HVX_Vector hx_vf_max(HVX_Vector a, HVX_Vector b)
{
    HVX_VectorPred p = Q6_Q_vcmp_gt_VsfVsf(a, b);
    return Q6_V_vmux_QVV(p, a, b);
}

/* Newton-refined reciprocal; NaN/Inf divisors map to 0 (matches llama.cpp). */
static inline HVX_Vector hx_inv_f32(HVX_Vector v)
{
    HVX_Vector inv_approx = Q6_V_vsplat_R(0x7EEEEBB3);
    HVX_Vector two = hx_splat_f32(2.0f);
    HVX_Vector i = Q6_Vw_vsub_VwVw(inv_approx, v);

    HVX_Vector r = Q6_Vqf32_vmpy_VsfVsf(
        i, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(
               two, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(i, v)))));
    r = Q6_Vqf32_vmpy_Vqf32Vqf32(
        r, Q6_Vqf32_vsub_VsfVsf(
               two, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r), v))));
    r = Q6_Vqf32_vmpy_Vqf32Vqf32(
        r, Q6_Vqf32_vsub_VsfVsf(
               two, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r), v))));

    HVX_Vector out = Q6_Vsf_equals_Vqf32(r);
    HVX_Vector mask = Q6_V_vsplat_R(0x7f800000);
    HVX_VectorPred p = Q6_Q_vcmp_eq_VwVw(mask, Q6_V_vand_VV(out, mask));
    return Q6_V_vmux_QVV(p, Q6_V_vzero(), out);
}

static inline HVX_Vector hx_vf_div(HVX_Vector a, HVX_Vector b)
{
    return hx_vf_mul(a, hx_inv_f32(b));
}

/* ---------- f16 vector arithmetic ---------- */

#if __HVX_ARCH__ >= 79
static inline HVX_Vector hx_vh_add(HVX_Vector a, HVX_Vector b)
{
    return Q6_Vhf_vadd_VhfVhf(a, b);
}
static inline HVX_Vector hx_vh_sub(HVX_Vector a, HVX_Vector b)
{
    return Q6_Vhf_vsub_VhfVhf(a, b);
}
static inline HVX_Vector hx_vh_mul(HVX_Vector a, HVX_Vector b)
{
    return Q6_Vhf_vmpy_VhfVhf(a, b);
}
#else
static inline HVX_Vector hx_vh_add(HVX_Vector a, HVX_Vector b)
{
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector negone = Q6_Vh_vsplat_R(0xBC00);
    HVX_VectorPair ap = Q6_Wqf32_vmpy_VhfVhf(a, one);
    HVX_VectorPair bp = Q6_Wqf32_vmpy_VhfVhf(b, negone);
    HVX_Vector a0 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(ap), Q6_V_lo_W(bp));
    HVX_Vector a1 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_hi_W(ap), Q6_V_hi_W(bp));
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a1, a0));
}
static inline HVX_Vector hx_vh_sub(HVX_Vector a, HVX_Vector b)
{
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector negone = Q6_Vh_vsplat_R(0xBC00);
    HVX_VectorPair ap = Q6_Wqf32_vmpy_VhfVhf(a, one);
    HVX_VectorPair bp = Q6_Wqf32_vmpy_VhfVhf(b, negone);
    HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(ap), Q6_V_lo_W(bp));
    HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(ap), Q6_V_hi_W(bp));
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a1, a0));
}
static inline HVX_Vector hx_vh_mul(HVX_Vector a, HVX_Vector b)
{
    return Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(a, b));
}
#endif

static inline HVX_Vector hx_vh_min(HVX_Vector a, HVX_Vector b)
{
    HVX_VectorPred p = Q6_Q_vcmp_gt_VhfVhf(b, a); /* a < b */
    return Q6_V_vmux_QVV(p, a, b);
}

static inline HVX_Vector hx_vh_max(HVX_Vector a, HVX_Vector b)
{
    HVX_VectorPred p = Q6_Q_vcmp_gt_VhfVhf(a, b);
    return Q6_V_vmux_QVV(p, a, b);
}

#if __HVX_ARCH__ >= 79
static inline HVX_Vector hx_vh_div(HVX_Vector a, HVX_Vector b)
{
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3C00);
    HVX_VectorPair pa = Q6_Wsf_vmpy_VhfVhf(a, one);
    HVX_VectorPair pb = Q6_Wsf_vmpy_VhfVhf(b, one);
    HVX_Vector inv0 = hx_inv_f32(Q6_V_lo_W(pb));
    HVX_Vector inv1 = hx_inv_f32(Q6_V_hi_W(pb));
    HVX_Vector r0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pa), inv0);
    HVX_Vector r1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pa), inv1);
    return Q6_Vhf_vcvt_VsfVsf(r0, r1);
}
#endif

/* ---------- scalar helpers (tails, pow, and pre-v79 f16 div) ---------- */

static inline float hx_sf_op(int32_t op, float x, float y)
{
    switch (op) {
    case NNOPS_HEX_ELTWISE_ADD: return x + y;
    case NNOPS_HEX_ELTWISE_SUB: return x - y;
    case NNOPS_HEX_ELTWISE_MUL: return x * y;
    case NNOPS_HEX_ELTWISE_DIV: return x / y;
    case NNOPS_HEX_ELTWISE_MIN: return x < y ? x : y;
    case NNOPS_HEX_ELTWISE_MAX: return x > y ? x : y;
    case NNOPS_HEX_ELTWISE_POW: return powf(x, y);
    default: return x;
    }
}

static inline _Float16 hx_sh_op(int32_t op, _Float16 x, _Float16 y)
{
    return (_Float16)hx_sf_op(op, (float)x, (float)y);
}

/* Per-vector op dispatch used only by the scalar-broadcast path. */
static inline HVX_Vector hx_vf_apply(int32_t op, HVX_Vector a, HVX_Vector b)
{
    switch (op) {
    case NNOPS_HEX_ELTWISE_ADD: return hx_vf_add(a, b);
    case NNOPS_HEX_ELTWISE_SUB: return hx_vf_sub(a, b);
    case NNOPS_HEX_ELTWISE_MUL: return hx_vf_mul(a, b);
    case NNOPS_HEX_ELTWISE_DIV: return hx_vf_div(a, b);
    case NNOPS_HEX_ELTWISE_MIN: return hx_vf_min(a, b);
    case NNOPS_HEX_ELTWISE_MAX: return hx_vf_max(a, b);
    default: return a;
    }
}

static inline HVX_Vector hx_vh_apply(int32_t op, HVX_Vector a, HVX_Vector b)
{
    switch (op) {
    case NNOPS_HEX_ELTWISE_ADD: return hx_vh_add(a, b);
    case NNOPS_HEX_ELTWISE_SUB: return hx_vh_sub(a, b);
    case NNOPS_HEX_ELTWISE_MUL: return hx_vh_mul(a, b);
#if __HVX_ARCH__ >= 79
    case NNOPS_HEX_ELTWISE_DIV: return hx_vh_div(a, b);
#endif
    case NNOPS_HEX_ELTWISE_MIN: return hx_vh_min(a, b);
    case NNOPS_HEX_ELTWISE_MAX: return hx_vh_max(a, b);
    default: return a;
    }
}

/* ---------- f32 kernels ---------- */

#define HX_F32_VEC_LOOP_A(OPFN)                                             \
    _Pragma("unroll(4)")                                                    \
    for (int64_t k = 0; k < nvec; ++k) {                                    \
        HVX_Vector r = OPFN(va_a[k], va_b[k]);                              \
        if (add_to) r = hx_vf_add(r, va_o[k]);                              \
        va_o[k] = r;                                                        \
    }

#define HX_F32_VEC_LOOP_U(OPFN)                                             \
    _Pragma("unroll(4)")                                                    \
    for (int64_t k = 0; k < nvec; ++k) {                                    \
        HVX_Vector r = OPFN(va_a[k], va_b[k]);                              \
        if (add_to) r = hx_vf_add(r, va_o[k]);                              \
        va_o[k] = r;                                                        \
    }

static inline void hx_eltwise_f32(int32_t op, int add_to, const float* a, const float* b,
                                  float* out, int64_t n)
{
    if (n <= 0) {
        return;
    }
    if (op == NNOPS_HEX_ELTWISE_POW) {
        for (int64_t i = 0; i < n; ++i) {
            float r = hx_sf_op(op, a[i], b[i]);
            out[i] = add_to ? out[i] + r : r;
        }
        return;
    }

    const int64_t nvec = n / HX_F32_LANES;
    const int aligned = hx_is_aligned(a) && hx_is_aligned(b) && hx_is_aligned(out);

    if (aligned) {
        const HVX_Vector* va_a = (const HVX_Vector*)a;
        const HVX_Vector* va_b = (const HVX_Vector*)b;
        HVX_Vector* va_o = (HVX_Vector*)out;
        switch (op) {
        case NNOPS_HEX_ELTWISE_ADD: HX_F32_VEC_LOOP_A(hx_vf_add) break;
        case NNOPS_HEX_ELTWISE_SUB: HX_F32_VEC_LOOP_A(hx_vf_sub) break;
        case NNOPS_HEX_ELTWISE_MUL: HX_F32_VEC_LOOP_A(hx_vf_mul) break;
        case NNOPS_HEX_ELTWISE_DIV: HX_F32_VEC_LOOP_A(hx_vf_div) break;
        case NNOPS_HEX_ELTWISE_MIN: HX_F32_VEC_LOOP_A(hx_vf_min) break;
        case NNOPS_HEX_ELTWISE_MAX: HX_F32_VEC_LOOP_A(hx_vf_max) break;
        default: break;
        }
    } else {
        const HVX_UVector* va_a = (const HVX_UVector*)a;
        const HVX_UVector* va_b = (const HVX_UVector*)b;
        HVX_UVector* va_o = (HVX_UVector*)out;
        switch (op) {
        case NNOPS_HEX_ELTWISE_ADD: HX_F32_VEC_LOOP_U(hx_vf_add) break;
        case NNOPS_HEX_ELTWISE_SUB: HX_F32_VEC_LOOP_U(hx_vf_sub) break;
        case NNOPS_HEX_ELTWISE_MUL: HX_F32_VEC_LOOP_U(hx_vf_mul) break;
        case NNOPS_HEX_ELTWISE_DIV: HX_F32_VEC_LOOP_U(hx_vf_div) break;
        case NNOPS_HEX_ELTWISE_MIN: HX_F32_VEC_LOOP_U(hx_vf_min) break;
        case NNOPS_HEX_ELTWISE_MAX: HX_F32_VEC_LOOP_U(hx_vf_max) break;
        default: break;
        }
    }

    for (int64_t i = nvec * HX_F32_LANES; i < n; ++i) {
        float r = hx_sf_op(op, a[i], b[i]);
        out[i] = add_to ? out[i] + r : r;
    }
}

static inline void hx_eltwise_f32_scalar(int32_t op, int add_to, int a_scalar, float a_s,
                                         const float* a, float b_s, const float* b,
                                         float* out, int64_t n)
{
    if (n <= 0) {
        return;
    }
    const float scalar = a_scalar ? a_s : b_s;
    const float* src = a_scalar ? b : a;
    if (op == NNOPS_HEX_ELTWISE_POW) {
        for (int64_t i = 0; i < n; ++i) {
            float r = a_scalar ? hx_sf_op(op, a_s, src[i]) : hx_sf_op(op, src[i], b_s);
            out[i] = add_to ? out[i] + r : r;
        }
        return;
    }

    const int64_t nvec = n / HX_F32_LANES;
    const int aligned = hx_is_aligned(src) && hx_is_aligned(out);
    HVX_Vector vs = hx_splat_f32(scalar);

    if (aligned) {
        const HVX_Vector* va_src = (const HVX_Vector*)src;
        HVX_Vector* va_o = (HVX_Vector*)out;
        _Pragma("unroll(4)")
        for (int64_t k = 0; k < nvec; ++k) {
            HVX_Vector r = a_scalar ? hx_vf_apply(op, vs, va_src[k])
                                    : hx_vf_apply(op, va_src[k], vs);
            if (add_to) r = hx_vf_add(r, va_o[k]);
            va_o[k] = r;
        }
    } else {
        const HVX_UVector* va_src = (const HVX_UVector*)src;
        HVX_UVector* va_o = (HVX_UVector*)out;
        _Pragma("unroll(4)")
        for (int64_t k = 0; k < nvec; ++k) {
            HVX_Vector r = a_scalar ? hx_vf_apply(op, vs, va_src[k])
                                    : hx_vf_apply(op, va_src[k], vs);
            if (add_to) r = hx_vf_add(r, va_o[k]);
            va_o[k] = r;
        }
    }

    for (int64_t i = nvec * HX_F32_LANES; i < n; ++i) {
        float r = a_scalar ? hx_sf_op(op, a_s, src[i]) : hx_sf_op(op, src[i], b_s);
        out[i] = add_to ? out[i] + r : r;
    }
}

/* ---------- f16 kernels ---------- */

#define HX_F16_VEC_LOOP_A(OPFN)                                             \
    _Pragma("unroll(4)")                                                    \
    for (int64_t k = 0; k < nvec; ++k) {                                    \
        HVX_Vector r = OPFN(va_a[k], va_b[k]);                              \
        if (add_to) r = hx_vh_add(r, va_o[k]);                              \
        va_o[k] = r;                                                        \
    }

#define HX_F16_VEC_LOOP_U(OPFN)                                             \
    _Pragma("unroll(4)")                                                    \
    for (int64_t k = 0; k < nvec; ++k) {                                    \
        HVX_Vector r = OPFN(va_a[k], va_b[k]);                              \
        if (add_to) r = hx_vh_add(r, va_o[k]);                              \
        va_o[k] = r;                                                        \
    }

static inline void hx_eltwise_f16(int32_t op, int add_to, const _Float16* a,
                                  const _Float16* b, _Float16* out, int64_t n)
{
    if (n <= 0) {
        return;
    }
    if (op == NNOPS_HEX_ELTWISE_POW) {
        for (int64_t i = 0; i < n; ++i) {
            _Float16 r = hx_sh_op(op, a[i], b[i]);
            out[i] = add_to ? (_Float16)(out[i] + r) : r;
        }
        return;
    }
#if __HVX_ARCH__ < 79
    if (op == NNOPS_HEX_ELTWISE_DIV) {
        for (int64_t i = 0; i < n; ++i) {
            _Float16 r = hx_sh_op(op, a[i], b[i]);
            out[i] = add_to ? (_Float16)(out[i] + r) : r;
        }
        return;
    }
#endif

    const int64_t nvec = n / HX_F16_LANES;
    const int aligned = hx_is_aligned(a) && hx_is_aligned(b) && hx_is_aligned(out);

    if (aligned) {
        const HVX_Vector* va_a = (const HVX_Vector*)a;
        const HVX_Vector* va_b = (const HVX_Vector*)b;
        HVX_Vector* va_o = (HVX_Vector*)out;
        switch (op) {
        case NNOPS_HEX_ELTWISE_ADD: HX_F16_VEC_LOOP_A(hx_vh_add) break;
        case NNOPS_HEX_ELTWISE_SUB: HX_F16_VEC_LOOP_A(hx_vh_sub) break;
        case NNOPS_HEX_ELTWISE_MUL: HX_F16_VEC_LOOP_A(hx_vh_mul) break;
#if __HVX_ARCH__ >= 79
        case NNOPS_HEX_ELTWISE_DIV: HX_F16_VEC_LOOP_A(hx_vh_div) break;
#endif
        case NNOPS_HEX_ELTWISE_MIN: HX_F16_VEC_LOOP_A(hx_vh_min) break;
        case NNOPS_HEX_ELTWISE_MAX: HX_F16_VEC_LOOP_A(hx_vh_max) break;
        default: break;
        }
    } else {
        const HVX_UVector* va_a = (const HVX_UVector*)a;
        const HVX_UVector* va_b = (const HVX_UVector*)b;
        HVX_UVector* va_o = (HVX_UVector*)out;
        switch (op) {
        case NNOPS_HEX_ELTWISE_ADD: HX_F16_VEC_LOOP_U(hx_vh_add) break;
        case NNOPS_HEX_ELTWISE_SUB: HX_F16_VEC_LOOP_U(hx_vh_sub) break;
        case NNOPS_HEX_ELTWISE_MUL: HX_F16_VEC_LOOP_U(hx_vh_mul) break;
#if __HVX_ARCH__ >= 79
        case NNOPS_HEX_ELTWISE_DIV: HX_F16_VEC_LOOP_U(hx_vh_div) break;
#endif
        case NNOPS_HEX_ELTWISE_MIN: HX_F16_VEC_LOOP_U(hx_vh_min) break;
        case NNOPS_HEX_ELTWISE_MAX: HX_F16_VEC_LOOP_U(hx_vh_max) break;
        default: break;
        }
    }

    for (int64_t i = nvec * HX_F16_LANES; i < n; ++i) {
        _Float16 r = hx_sh_op(op, a[i], b[i]);
        out[i] = add_to ? (_Float16)(out[i] + r) : r;
    }
}

static inline void hx_eltwise_f16_scalar(int32_t op, int add_to, int a_scalar, _Float16 a_s,
                                         const _Float16* a, _Float16 b_s, const _Float16* b,
                                         _Float16* out, int64_t n)
{
    if (n <= 0) {
        return;
    }
    const _Float16 scalar = a_scalar ? a_s : b_s;
    const _Float16* src = a_scalar ? b : a;
    if (op == NNOPS_HEX_ELTWISE_POW
#if __HVX_ARCH__ < 79
        || op == NNOPS_HEX_ELTWISE_DIV
#endif
    ) {
        for (int64_t i = 0; i < n; ++i) {
            _Float16 r = a_scalar ? hx_sh_op(op, a_s, src[i]) : hx_sh_op(op, src[i], b_s);
            out[i] = add_to ? (_Float16)(out[i] + r) : r;
        }
        return;
    }

    const int64_t nvec = n / HX_F16_LANES;
    const int aligned = hx_is_aligned(src) && hx_is_aligned(out);
    HVX_Vector vs = hx_splat_f16(scalar);

    if (aligned) {
        const HVX_Vector* va_src = (const HVX_Vector*)src;
        HVX_Vector* va_o = (HVX_Vector*)out;
        _Pragma("unroll(4)")
        for (int64_t k = 0; k < nvec; ++k) {
            HVX_Vector r = a_scalar ? hx_vh_apply(op, vs, va_src[k])
                                    : hx_vh_apply(op, va_src[k], vs);
            if (add_to) r = hx_vh_add(r, va_o[k]);
            va_o[k] = r;
        }
    } else {
        const HVX_UVector* va_src = (const HVX_UVector*)src;
        HVX_UVector* va_o = (HVX_UVector*)out;
        _Pragma("unroll(4)")
        for (int64_t k = 0; k < nvec; ++k) {
            HVX_Vector r = a_scalar ? hx_vh_apply(op, vs, va_src[k])
                                    : hx_vh_apply(op, va_src[k], vs);
            if (add_to) r = hx_vh_add(r, va_o[k]);
            va_o[k] = r;
        }
    }

    for (int64_t i = nvec * HX_F16_LANES; i < n; ++i) {
        _Float16 r = a_scalar ? hx_sh_op(op, a_s, src[i]) : hx_sh_op(op, src[i], b_s);
        out[i] = add_to ? (_Float16)(out[i] + r) : r;
    }
}

#undef HX_F32_VEC_LOOP_A
#undef HX_F32_VEC_LOOP_U
#undef HX_F16_VEC_LOOP_A
#undef HX_F16_VEC_LOOP_U

#endif /* NNOPS_HVX_ELTWISE_H */
