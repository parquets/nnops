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

/// The gate half's activation; alpha enters Silu only.
template <EpilogueActivateType Act> __device__ inline float gate_act_value(float g, float alpha)
{
    if constexpr (Act == EpilogueActivateType::Silu) {
        return g / (1.0f + expf(-alpha * g));
    } else if constexpr (Act == EpilogueActivateType::Gelu) {
        constexpr float c = 0.7978845608028654f;
        return 0.5f * g * (1.0f + tanhf(c * (g + 0.044715f * g * g * g)));
    } else if constexpr (Act == EpilogueActivateType::Relu) {
        return fmaxf(g, 0.0f);
    } else if constexpr (Act == EpilogueActivateType::Sigmoid) {
        return 1.0f / (1.0f + expf(-g));
    } else if constexpr (Act == EpilogueActivateType::Tanh) {
        return tanhf(g);
    } else {
        return g;
    }
}

constexpr int kCombineThreads = 256;

template <class T, EpilogueActivateType Act>
__global__ void gate_combine_tile_kernel(const T* gate, int64_t gpitch, const T* value,
                                         int64_t vpitch, T* out, int64_t opitch, int64_t n,
                                         float alpha, float beta, float limit, GateEpilogue ep)
{
    const int64_t r = blockIdx.x;
    const T* g = gate + r * gpitch;
    const T* v = value + r * vpitch;
    T* o = out + r * opitch;
    const bool clamp = isfinite(limit);
    for (int64_t c = threadIdx.x; c < n; c += blockDim.x) {
        float gv = s_load(g + c);
        float vv = s_load(v + c);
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

template <class T, EpilogueActivateType Act>
__global__ void gate_combine_pairs_kernel(const T* pairs, int64_t ppitch, T* out, int64_t opitch,
                                          int64_t n, float alpha, float beta, float limit,
                                          GateEpilogue ep)
{
    const int64_t r = blockIdx.x;
    const T* p = pairs + r * ppitch;
    T* o = out + r * opitch;
    const bool clamp = isfinite(limit);
    for (int64_t c = threadIdx.x; c < n; c += blockDim.x) {
        float gv = s_load(p + 2 * c);
        float vv = s_load(p + 2 * c + 1);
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

template <class T>
Status gate_combine_typed(EpilogueActivateType act, const void* gate, int64_t gpitch,
                          const void* value, int64_t vpitch, void* out, int64_t opitch,
                          int64_t rows, int64_t n, float alpha, float beta, float limit,
                          const Epilogue& ep, bool add_to, cudaStream_t stream)
{
    const GateEpilogue e = gate_epilogue(ep, add_to);
    const auto* g = static_cast<const T*>(gate);
    const auto* v = static_cast<const T*>(value);
    auto* o = static_cast<T*>(out);
    const unsigned grid = static_cast<unsigned>(rows);
#define NNOPS_GATE_CASE(name)                                                                      \
    case EpilogueActivateType::name:                                                               \
        gate_combine_tile_kernel<T, EpilogueActivateType::name>                                    \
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
        gate_combine_tile_kernel<T, EpilogueActivateType::None>
            <<<grid, kCombineThreads, 0, stream>>>(g, gpitch, v, vpitch, o, opitch, n, alpha, beta,
                                                   limit, e);
        return cuda_launch_status();
    }
#undef NNOPS_GATE_CASE
}

template <class T>
Status gate_combine_pairs_typed(EpilogueActivateType act, const void* pairs, int64_t ppitch,
                                void* out, int64_t opitch, int64_t rows, int64_t n, float alpha,
                                float beta, float limit, const Epilogue& ep, bool add_to,
                                cudaStream_t stream)
{
    const GateEpilogue e = gate_epilogue(ep, add_to);
    const auto* p = static_cast<const T*>(pairs);
    auto* o = static_cast<T*>(out);
    const unsigned grid = static_cast<unsigned>(rows);
#define NNOPS_GATE_CASE(name)                                                                      \
    case EpilogueActivateType::name:                                                               \
        gate_combine_pairs_kernel<T, EpilogueActivateType::name>                                   \
            <<<grid, kCombineThreads, 0, stream>>>(p, ppitch, o, opitch, n, alpha, beta, limit, e); \
        return cuda_launch_status()
    switch (act) {
        NNOPS_GATE_CASE(Silu);
        NNOPS_GATE_CASE(Gelu);
        NNOPS_GATE_CASE(Relu);
        NNOPS_GATE_CASE(Sigmoid);
        NNOPS_GATE_CASE(Tanh);
    case EpilogueActivateType::None:
    default:
        gate_combine_pairs_kernel<T, EpilogueActivateType::None>
            <<<grid, kCombineThreads, 0, stream>>>(p, ppitch, o, opitch, n, alpha, beta, limit, e);
        return cuda_launch_status();
    }
#undef NNOPS_GATE_CASE
}

} // anonymous namespace

Status gate_combine(DataType dt, EpilogueActivateType act, const void* gate, int64_t gpitch,
                    const void* value, int64_t vpitch, void* out, int64_t opitch, int64_t rows,
                    int64_t n, float alpha, float beta, float limit, const Epilogue& ep,
                    bool add_to, cudaStream_t stream)
{
    if (rows <= 0 || n <= 0) {
        return Status::ok;
    }
    if (dt == DataType::f32) {
        return gate_combine_typed<float>(act, gate, gpitch, value, vpitch, out, opitch, rows, n,
                                         alpha, beta, limit, ep, add_to, stream);
    }
    if (dt == DataType::f16) {
        return gate_combine_typed<__half>(act, gate, gpitch, value, vpitch, out, opitch, rows, n,
                                          alpha, beta, limit, ep, add_to, stream);
    }
    if (dt == DataType::bf16) {
        return gate_combine_typed<__nv_bfloat16>(act, gate, gpitch, value, vpitch, out, opitch, rows,
                                                 n, alpha, beta, limit, ep, add_to, stream);
    }
    return Status::unsupported;
}

Status gate_combine_pairs(DataType dt, EpilogueActivateType act, const void* pairs, int64_t ppitch,
                          void* out, int64_t opitch, int64_t rows, int64_t n, float alpha,
                          float beta, float limit, const Epilogue& ep, bool add_to,
                          cudaStream_t stream)
{
    if (rows <= 0 || n <= 0) {
        return Status::ok;
    }
    if (dt == DataType::f32) {
        return gate_combine_pairs_typed<float>(act, pairs, ppitch, out, opitch, rows, n, alpha, beta,
                                               limit, ep, add_to, stream);
    }
    if (dt == DataType::f16) {
        return gate_combine_pairs_typed<__half>(act, pairs, ppitch, out, opitch, rows, n, alpha,
                                                beta, limit, ep, add_to, stream);
    }
    if (dt == DataType::bf16) {
        return gate_combine_pairs_typed<__nv_bfloat16>(act, pairs, ppitch, out, opitch, rows, n,
                                                       alpha, beta, limit, ep, add_to, stream);
    }
    return Status::unsupported;
}

} // namespace nnops::backend::cuda
