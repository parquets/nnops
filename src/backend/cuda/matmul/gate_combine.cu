/// @file gate_combine.cu
/// @brief The gated-FFN combine kernels — the runtime activation switch over the
///        two layouts declared in gate_combine.cuh.

#include "gate_combine.cuh"

#include "../cuda_common.cuh"
#include "gemm_common.cuh"

#include <cmath>
#include <limits>

namespace nnops::backend::cuda {
namespace {

/// The combine's own epilogue, in kernel-argument form.
struct GateEpilogue {
    QdqStage qdq;
    EpilogueActivateType type = EpilogueActivateType::None;
    float alpha = 0.0f;
    float beta = 1.0f;
    float min_clip = -std::numeric_limits<float>::infinity();
    float max_clip = std::numeric_limits<float>::infinity();
    bool add_to = false;
};

inline GateEpilogue gate_epilogue(const Epilogue& ep, bool add_to)
{
    GateEpilogue e;
    e.qdq = make_qdq_stage(ep);
    e.type = ep.type;
    e.alpha = ep.alpha;
    e.beta = ep.beta;
    e.min_clip = ep.min_clip;
    e.max_clip = ep.max_clip;
    e.add_to = add_to;
    return e;
}

__device__ inline float gate_finish(const GateEpilogue& e, float x)
{
    return gemm_finish_epilogue(e.qdq, e.type, e.alpha, e.beta, e.min_clip, e.max_clip, x);
}

template <class T> __device__ inline T gate_from_float(float v);
template <> __device__ inline float gate_from_float<float>(float v) { return v; }
template <> __device__ inline __half gate_from_float<__half>(float v) { return __float2half(v); }
template <> __device__ inline __nv_bfloat16 gate_from_float<__nv_bfloat16>(float v)
{
    return __float2bfloat16(v);
}

/// The gate half's activation; alpha enters Silu only.
template <EpilogueActivateType Act> __device__ inline float gate_act_value(float g, float alpha)
{
    if constexpr (Act == EpilogueActivateType::Silu) {
        return act_quick_gelu(g, alpha);
    } else if constexpr (Act == EpilogueActivateType::Gelu) {
        return act_gelu(g);
    } else if constexpr (Act == EpilogueActivateType::Relu) {
        return act_relu(g);
    } else if constexpr (Act == EpilogueActivateType::Sigmoid) {
        return act_sigmoid(g);
    } else if constexpr (Act == EpilogueActivateType::Tanh) {
        return act_tanh(g);
    } else {
        return g;
    }
}

constexpr int kCombineThreads = 256;

/// One row per block. `GStride`/`VStride` select the layout: 1 reads two
/// separately stored rows, 2 reads interleaved (gate, value) pairs.
template <class T, EpilogueActivateType Act, int GStride, int VStride>
__global__ void gate_combine_kernel(const T* gate, int64_t gpitch, const T* value,
                                    int64_t vpitch, T* out, int64_t opitch, int64_t n,
                                    float alpha, float beta, float limit, GateEpilogue ep)
{
    const int64_t r = blockIdx.x;
    const T* g = gate + r * gpitch;
    const T* v = value + r * vpitch;
    T* o = out + r * opitch;
    const bool clamp = isfinite(limit);
    if constexpr (GStride == 1 && VStride == 1) {
        constexpr int VEC = sizeof(T) == 2 ? 8 : 4;
        constexpr int VBYTES = VEC * int(sizeof(T));
        const bool vec_ok =
            (reinterpret_cast<uintptr_t>(g) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(v) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(o) & 15) == 0 &&
            (gpitch * int64_t(sizeof(T))) % VBYTES == 0 &&
            (vpitch * int64_t(sizeof(T))) % VBYTES == 0 &&
            (opitch * int64_t(sizeof(T))) % VBYTES == 0 && (n % VEC) == 0;
        if (vec_ok) {
            const int64_t total_vec = n / VEC;
            const int64_t vb = total_vec * int64_t(blockIdx.y) / int64_t(gridDim.y);
            const int64_t ve = total_vec * int64_t(blockIdx.y + 1) / int64_t(gridDim.y);
            for (int64_t vi = vb + int64_t(threadIdx.x); vi < ve;
                 vi += int64_t(blockDim.x)) {
                const int64_t c = vi * VEC;
                float y[VEC];
                if constexpr (sizeof(T) == 2) {
                    union { uint4 v; T e[VEC]; } gu, vu, ou;
                    gu.v = *reinterpret_cast<const uint4*>(g + c);
                    vu.v = *reinterpret_cast<const uint4*>(v + c);
                    if (ep.add_to) {
                        ou.v = *reinterpret_cast<const uint4*>(o + c);
                    }
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        float gv = gemm_to_float(gu.e[k]);
                        float vv = gemm_to_float(vu.e[k]);
                        if (clamp) {
                            gv = fminf(fmaxf(gv, -limit), limit);
                            vv = fminf(fmaxf(vv, -limit), limit);
                        }
                        float val = gate_act_value<Act>(gv, alpha) * (vv + beta);
                        val = gate_finish(ep, val);
                        if (ep.add_to) {
                            val += gemm_to_float(ou.e[k]);
                        }
                        y[k] = val;
                    }
                    union { uint4 v; T e[VEC]; } out;
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        out.e[k] = gate_from_float<T>(y[k]);
                    }
                    *reinterpret_cast<uint4*>(o + c) = out.v;
                } else {
                    union { float4 v; T e[VEC]; } gu, vu, ou;
                    gu.v = *reinterpret_cast<const float4*>(g + c);
                    vu.v = *reinterpret_cast<const float4*>(v + c);
                    if (ep.add_to) {
                        ou.v = *reinterpret_cast<const float4*>(o + c);
                    }
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        float gv = gu.e[k];
                        float vv = vu.e[k];
                        if (clamp) {
                            gv = fminf(fmaxf(gv, -limit), limit);
                            vv = fminf(fmaxf(vv, -limit), limit);
                        }
                        float val = gate_act_value<Act>(gv, alpha) * (vv + beta);
                        val = gate_finish(ep, val);
                        if (ep.add_to) {
                            val += ou.e[k];
                        }
                        y[k] = val;
                    }
                    *reinterpret_cast<float4*>(o + c) = make_float4(y[0], y[1], y[2], y[3]);
                }
            }
            return;
        }
    }
    const int64_t sb = n * int64_t(blockIdx.y) / int64_t(gridDim.y);
    const int64_t se = n * int64_t(blockIdx.y + 1) / int64_t(gridDim.y);
    for (int64_t c = sb + threadIdx.x; c < se; c += blockDim.x) {
        float gv = s_load(g + GStride * c);
        float vv = s_load(v + VStride * c);
        if (clamp) {
            gv = fminf(fmaxf(gv, -limit), limit);
            vv = fminf(fmaxf(vv, -limit), limit);
        }
        float y = gate_act_value<Act>(gv, alpha) * (vv + beta);
        y = gate_finish(ep, y);
        if (ep.add_to) {
            y += s_load(o + c);
        }
        s_store(o + c, y);
    }
}

template <class T, int GStride, int VStride>
Status gate_combine_typed(EpilogueActivateType act, const T* g, int64_t gpitch, const T* v,
                          int64_t vpitch, T* o, int64_t opitch, int64_t rows, int64_t n,
                          float alpha, float beta, float limit, const GateEpilogue& e,
                          cudaStream_t stream)
{
    unsigned gy = 1;
    if constexpr (GStride == 1 && VStride == 1) {
        if (rows < 8) {
            constexpr int VEC = sizeof(T) == 2 ? 8 : 4;
            const int64_t per_block = int64_t(kCombineThreads) * VEC;
            const unsigned chunks = static_cast<unsigned>((n + per_block - 1) / per_block);
            gy = chunks < 1 ? 1u : (chunks > 16 ? 16u : chunks);
        }
    }
    const dim3 grid(static_cast<unsigned>(rows), gy, 1);
#define NNOPS_GATE_CASE(name)                                                                      \
    case EpilogueActivateType::name:                                                               \
        gate_combine_kernel<T, EpilogueActivateType::name, GStride, VStride>                       \
            <<<grid, kCombineThreads, 0, stream>>>(g, gpitch, v, vpitch, o, opitch, n, alpha,      \
                                                   beta, limit, e);                                \
        return cuda_launch_status()
    switch (act) {
        NNOPS_GATE_CASE(Silu);
        NNOPS_GATE_CASE(Gelu);
        NNOPS_GATE_CASE(Relu);
        NNOPS_GATE_CASE(Sigmoid);
        NNOPS_GATE_CASE(Tanh);
    case EpilogueActivateType::None:
    default:
        gate_combine_kernel<T, EpilogueActivateType::None, GStride, VStride>
            <<<grid, kCombineThreads, 0, stream>>>(g, gpitch, v, vpitch, o, opitch, n, alpha, beta,
                                                   limit, e);
        return cuda_launch_status();
    }
#undef NNOPS_GATE_CASE
}

template <int GStride, int VStride>
Status gate_combine_launch(DataType dt, EpilogueActivateType act, const void* gate,
                           int64_t gpitch, const void* value, int64_t vpitch, void* out,
                           int64_t opitch, int64_t rows, int64_t n, float alpha, float beta,
                           float limit, const Epilogue& ep, bool add_to, cudaStream_t stream)
{
    if (rows <= 0 || n <= 0) {
        return Status::ok;
    }
    const GateEpilogue e = gate_epilogue(ep, add_to);
    switch (dt) {
    case DataType::f32:
        return gate_combine_typed<float, GStride, VStride>(
            act, static_cast<const float*>(gate), gpitch, static_cast<const float*>(value),
            vpitch, static_cast<float*>(out), opitch, rows, n, alpha, beta, limit, e, stream);
    case DataType::f16:
        return gate_combine_typed<__half, GStride, VStride>(
            act, static_cast<const __half*>(gate), gpitch, static_cast<const __half*>(value),
            vpitch, static_cast<__half*>(out), opitch, rows, n, alpha, beta, limit, e, stream);
    case DataType::bf16:
        return gate_combine_typed<__nv_bfloat16, GStride, VStride>(
            act, static_cast<const __nv_bfloat16*>(gate), gpitch,
            static_cast<const __nv_bfloat16*>(value), vpitch,
            static_cast<__nv_bfloat16*>(out), opitch, rows, n, alpha, beta, limit, e, stream);
    default:
        return Status::unsupported;
    }
}

} // anonymous namespace

Status gate_combine(DataType dt, EpilogueActivateType act, const void* gate, int64_t gpitch,
                    const void* value, int64_t vpitch, void* out, int64_t opitch, int64_t rows,
                    int64_t n, float alpha, float beta, float limit, const Epilogue& ep,
                    bool add_to, cudaStream_t stream)
{
    return gate_combine_launch<1, 1>(dt, act, gate, gpitch, value, vpitch, out, opitch, rows, n,
                                     alpha, beta, limit, ep, add_to, stream);
}

Status gate_combine_pairs(DataType dt, EpilogueActivateType act, const void* pairs, int64_t ppitch,
                          void* out, int64_t opitch, int64_t rows, int64_t n, float alpha,
                          float beta, float limit, const Epilogue& ep, bool add_to,
                          cudaStream_t stream)
{
    if (rows <= 0 || n <= 0) {
        return Status::ok;
    }
    // The interleaved layout is the same kernel reading stride-2 columns; the
    // value half starts one element into each row.
    const auto* base = static_cast<const uint8_t*>(pairs);
    const int64_t esz = static_cast<int64_t>(data_type_size(dt));
    return gate_combine_launch<2, 2>(dt, act, pairs, ppitch, base + esz, ppitch, out, opitch, rows,
                                     n, alpha, beta, limit, ep, add_to, stream);
}

} // namespace nnops::backend::cuda
