/// @file matmul_epilogue.cuh
/// @brief The operator-level GEMM epilogue, one element at a time, over plain
///        pointers and strides.
///
/// Order is the operator contract: scale the product, add the bias, add beta
/// times the old destination, clamp, activate, then add the residual after the
/// activation (Linear's add_to and Conv2D's residual both ask for that order).

#pragma once

#include "matmul_dense_host.hpp"

#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace nnops::backend::cuda {

/// A flat batch index resolved against up to four (size, stride) axes. Both
/// hand-written GEMMs fold the batch into blockIdx.z beside the k splits, so
/// they resolve the operand offsets with the same helper.
__device__ inline int64_t dense_batch_offset(const int64_t* size, const int64_t* stride, int rank,
                                              int64_t idx)
{
    int64_t off = 0;
    for (int d = rank - 1; d >= 0; --d) {
        const int64_t n = size[d] > 0 ? size[d] : 1;
        off += (idx % n) * stride[d];
        idx /= n;
    }
    return off;
}

/// Phi(x) from a 1024-node table over [-6, 6] with linear interpolation.
///
/// The nodes hold intervals of 12/1023, so the interpolation error is under
/// 4e-6 for Phi and under 2.5e-5 for x·Phi at the ends -- two orders below the
/// f16 these kernels write (one ulp at 6 is 3.9e-3). Past the ends Phi is 0 or
/// 1 to within 1e-9, which the clamp delivers exactly.
///
/// A plain load rather than `__ldg`: the f16 drain copies the table into the
/// panel buffer and gathers it from shared memory, where the read-only path
/// does not reach. Measured, a divergent index costs half of what the exact
/// GELU costs on the f16 writeback (+12.9% down to +7.7% on 1370x3072x768 with
/// the gather replaced by a constant node), and the address space of a generic
/// load is resolved by the hardware at full speed either way.
__device__ inline float gelu_phi_at(const float2* lut, float x)
{
    constexpr float kScale = 1023.0f / 12.0f;
    const float u = fminf(fmaxf(x * kScale + 6.0f * kScale, 0.0f), 1023.0f);
    const int i = int(u);
    const float2 p = lut[i];
    return p.x + (u - float(i)) * (p.y - p.x);
}

/// tanh from one exponential, which is two instructions against libdevice
/// `tanhf`'s polynomial and range reduction. Written as (e^2x − 1)/(e^2x + 1)
/// rather than 1 − 2/(e^2x + 1): the latter cancels near zero, where tanh is the
/// identity and a 1e-8 absolute error becomes a 1e-8/x relative one. The
/// saturating ends exit before e^2x overflows, and a f32 epilogue's own
/// tolerance (1e-4 relative here) is four orders above what this costs.
__device__ __forceinline__ float gemm_fast_tanh(float x)
{
    if (x > 15.0f) {
        return 1.0f;
    }
    if (x < -15.0f) {
        return -1.0f;
    }
    const float e = __expf(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

__device__ __forceinline__ float gemm_apply_activation(EpilogueActivateType ep, float a,
                                                       float b, float x)
{
    switch (ep) {
    case EpilogueActivateType::None:
        return x;
    case EpilogueActivateType::Relu:
        return fmaxf(x, 0.0f);
    case EpilogueActivateType::Relu6:
        return fminf(fmaxf(x, 0.0f), 6.0f);
    case EpilogueActivateType::LeakyRelu:
        return (x > 0.0f) ? x : a * x;
    case EpilogueActivateType::Sigmoid:
        return __fdividef(1.0f, 1.0f + __expf(-x));
    case EpilogueActivateType::Tanh:
        return gemm_fast_tanh(x);
    case EpilogueActivateType::Gelu: {
        constexpr float c = 0.7978845608028654f;
        return 0.5f * x * (1.0f + gemm_fast_tanh(c * (x + 0.044715f * x * x * x)));
    }
    case EpilogueActivateType::Silu:
        return __fdividef(x, 1.0f + __expf(-x));
    case EpilogueActivateType::HardSwish: {
        const float r = fminf(fmaxf(x + 3.0f, 0.0f), 6.0f);
        return x * r * (b / 6.0f);
    }
    case EpilogueActivateType::Elu:
        return (x > 0.0f) ? x : a * (__expf(x) - 1.0f);
    case EpilogueActivateType::GeluExact:
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
    }
    return x;
}

template <class Elem> __device__ __forceinline__ float gemm_epilogue_load(const Elem* p, int64_t i)
{
    return static_cast<float>(p[i]);
}

template <> __device__ __forceinline__ float gemm_epilogue_load<__half>(const __half* p, int64_t i)
{
    return __half2float(p[i]);
}

/// The epilogue with its residual moved to this batch slice. `add_to`'s old
/// value is the one C is about to overwrite, so it takes C's batch offset --
/// without it every slice would fold batch 0's. A broadcast axis (stride 0)
/// leaves the pointer alone.
template <class Elem>
__device__ __forceinline__ GemmEpilogue gemm_epilogue_for_batch(const GemmEpilogue& e,
                                                               const int64_t* size,
                                                               const int64_t* r_bstr, int rank,
                                                               int64_t batch)
{
    GemmEpilogue out = e;
    if (out.residual != nullptr) {
        out.residual = static_cast<const Elem*>(out.residual) +
                       dense_batch_offset(size, r_bstr, rank, batch);
    }
    return out;
}

/// The activation half of the epilogue, with the type picked at compile time.
///
/// `gemm_apply_activation`'s switch runs per element and is loop-invariant, so
/// a writeback that calls it pays a branch it could have hoisted once per
/// block: on 1370x3072x768 f16 the plain (None) product ran 0.365 ms through
/// the switch against 0.267 for the table path beside it, which is ~0.1 ms of
/// dispatch over 4.2M elements. A kernel therefore dispatches on the type once
/// and enters the writeback with the tag below; everything not named here
/// keeps the switch.
enum class EpilogueTag {
    Generic,
    None,
    Relu,
    Relu6,
    Gelu,
    GeluExact,
    HardSwish,
    Silu,
    Sigmoid,
    Tanh,
    LeakyRelu,
    Elu
};

template <EpilogueTag Tag>
__device__ __forceinline__ float gemm_activate(const GemmEpilogue& e, float x)
{
    if constexpr (Tag == EpilogueTag::None) {
        return x;
    } else if constexpr (Tag == EpilogueTag::Relu) {
        return fmaxf(x, 0.0f);
    } else if constexpr (Tag == EpilogueTag::Relu6) {
        return fminf(fmaxf(x, 0.0f), 6.0f);
    } else if constexpr (Tag == EpilogueTag::Tanh) {
        return e.fast_math ? __tanhf(x) : gemm_fast_tanh(x);
    } else if constexpr (Tag == EpilogueTag::LeakyRelu) {
        return x > 0.0f ? x : e.ep_alpha * x;
    } else if constexpr (Tag == EpilogueTag::Elu) {
        return x > 0.0f ? x : e.ep_alpha * (__expf(x) - 1.0f);
    } else if constexpr (Tag == EpilogueTag::Gelu) {
        constexpr float c = 0.7978845608028654f;
        const float t = c * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + (e.fast_math ? __tanhf(t) : gemm_fast_tanh(t)));
    } else if constexpr (Tag == EpilogueTag::HardSwish) {
        const float r = fminf(fmaxf(x + 3.0f, 0.0f), 6.0f);
        return x * r * (e.ep_beta / 6.0f);
    } else if constexpr (Tag == EpilogueTag::Silu) {
        // sigma(x) = 0.5 + 0.5·tanh(x/2): one approx-tanh instead of ex2 + rcp.
        return e.fast_math ? x * (0.5f + 0.5f * __tanhf(0.5f * x))
                           : __fdividef(x, 1.0f + __expf(-x));
    } else if constexpr (Tag == EpilogueTag::Sigmoid) {
        return e.fast_math ? 0.5f + 0.5f * __tanhf(0.5f * x)
                           : __fdividef(1.0f, 1.0f + __expf(-x));
    } else if constexpr (Tag == EpilogueTag::GeluExact) {
        return e.act_lut != nullptr
                   ? x * gelu_phi_at(e.act_lut, x)
                   : 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
    } else {
        if (e.act_lut != nullptr && e.type == EpilogueActivateType::GeluExact) {
            return x * gelu_phi_at(e.act_lut, x);
        }
        return gemm_apply_activation(e.type, e.ep_alpha, e.ep_beta, x);
    }
}

/// One destination element with its two optional addends handed in. A drain
/// that owns eight adjacent elements hands them in, having read them as one
/// 16 B vector each. Only the f16 drain uses this form: hoisting the two loads
/// ahead of the expression is what made the f32 engine's gelu-tanh body spill
/// when the same function served every caller (+12.5% against +4.1% on
/// 197x3072x768), so the loading form below stays as it was for the other
/// paths, and this one takes its addends already read.
template <class Elem, EpilogueTag Tag = EpilogueTag::Generic>
__device__ __forceinline__ float gemm_epilogue_value(const GemmEpilogue& e, float acc, int64_t m,
                                                     int64_t n, float old_c, float resid)
{
    float x = e.alpha * acc;
    if (e.bias != nullptr) {
        const auto* b = static_cast<const Elem*>(e.bias);
        x += gemm_epilogue_load<Elem>(b, e.bias_row ? m : n);
    }
    if (e.beta != 0.0f) {
        x += e.beta * old_c;
    }
    x = gemm_apply_qdq(e.qdq, x);
    x = fminf(fmaxf(x, e.min_clip), e.max_clip);
    x = gemm_activate<Tag>(e, x);
    if (e.residual != nullptr) {
        x += resid;
    }
    return x;
}

/// One destination element: `dst` points at C[m][n] and `dst[n]` is its old
/// value for the beta term. `Tag` names the activation when the caller knows
/// it; `Generic` reads it from the epilogue.
template <class Elem, EpilogueTag Tag = EpilogueTag::Generic>
__device__ __forceinline__ float gemm_epilogue_element(const GemmEpilogue& e, float acc, int64_t m,
                                                 int64_t n, const Elem* dst)
{
    float x = e.alpha * acc;
    if (e.bias != nullptr) {
        const auto* b = static_cast<const Elem*>(e.bias);
        x += gemm_epilogue_load<Elem>(b, e.bias_row ? m : n);
    }
    if (e.beta != 0.0f) {
        x += e.beta * gemm_epilogue_load<Elem>(dst, n);
    }
    x = gemm_apply_qdq(e.qdq, x);
    x = fminf(fmaxf(x, e.min_clip), e.max_clip);
    x = gemm_activate<Tag>(e, x);
    if (e.residual != nullptr) {
        const auto* r = static_cast<const Elem*>(e.residual);
        x += gemm_epilogue_load<Elem>(r, m * e.ldr + n);
    }
    return x;
}

/// Expand the epilogue dispatch switch over every tag. `BODY(name)` is invoked
/// once per arm with an `EpilogueTag::name` literal (and `Generic` as the
/// default), so each engine names only the call it makes rather than repeating
/// the twelve-arm switch.
#define NNOPS_EPILOGUE_SWITCH(type_expr, BODY)                       \
    switch (type_expr) {                                             \
    case EpilogueActivateType::None: BODY(None); break;              \
    case EpilogueActivateType::Relu: BODY(Relu); break;              \
    case EpilogueActivateType::Relu6: BODY(Relu6); break;            \
    case EpilogueActivateType::Gelu: BODY(Gelu); break;              \
    case EpilogueActivateType::GeluExact: BODY(GeluExact); break;    \
    case EpilogueActivateType::HardSwish: BODY(HardSwish); break;    \
    case EpilogueActivateType::Silu: BODY(Silu); break;              \
    case EpilogueActivateType::Sigmoid: BODY(Sigmoid); break;        \
    case EpilogueActivateType::Tanh: BODY(Tanh); break;              \
    case EpilogueActivateType::LeakyRelu: BODY(LeakyRelu); break;    \
    case EpilogueActivateType::Elu: BODY(Elu); break;                \
    default: BODY(Generic); break;                                   \
    }

} // namespace nnops::backend::cuda
