/// @file norm.cu
/// @brief CUDA normalization — BatchNorm, LayerNorm, RMSNorm, GroupNorm, L2Norm.
///
/// One entry point dispatches on NormAttributes::type, as the CPU route does,
/// and every kernel reads the view's strides (see axis_walk.hpp) rather than
/// assuming a dense tail: a padded pitch and an NHWC view are the same
/// walk with different groups, so neither needs a kernel of its own.
///
/// LayerNorm / RMSNorm / L2Norm run one block per normalization row: the block
/// folds sum and sum-of-squares over the row, then applies the affine pass with
/// the row's own element offsets. The row is the dims from `axis` on, so an axis
/// short of the last one is the same kernel with a decoded offset group; a
/// pre-added residual rides the same walk, one row at a time. A row that
/// `row_resident_worth` keeps resident — it fits the shared-memory budget and
/// is large enough that the affine pass would have missed L1 — is left in
/// shared memory by the folding pass, so the affine pass re-reads it from smem
/// instead of global memory.
///
/// Every walk here is a scalar `s_load`/`s_store` unless its group flattens
/// dense and lands on the 16 B bound, in which case a 128-bit lane covers 4
/// elements of an f32 row or 8 of a 2-byte one. The tail of such a row, and a row
/// that does not qualify, keep the scalar form.
///
/// BatchNorm is one block per (sample, channel) plane — or one thread per plane
/// when the plane is a handful of elements — with the per-channel factors folded
/// once per block. GroupNorm is one block per (sample, group); the channel step
/// and the spatial walk come from the view, which covers NHWC and dense
/// in the same kernel.
///
/// f32, f16 and bf16 in, f32 compute. The quantized route takes an s8/u8 X for
/// LayerNorm / RMSNorm / L2Norm over the trailing axis: each row is dequantized
/// with its own parameters, reduced, normalized, and written back either
/// dequantized (f32/f16/bf16) or requantized with the output's parameters
/// (s8/u8). It is the CPU row route's shape — one row per unit, so a PerToken
/// pair addresses exactly the row it belongs to — and refuses add_to, a
/// residual, a gate, modulation and an inner axis, all as the CPU does.
///
/// Workspace: not used.

#include "cuda_common.cuh"
#include "backend/cuda/common/device.hpp"
#include "quant_elementwise.cuh"
#include "matmul/matmul_epilogue.cuh"
#include "matmul/gemm_common.cuh"
#include "nnops/ops/norm.hpp"
#include "nnops/detail/axis_walk.hpp"

#include <algorithm>

namespace nnops::backend::cuda {
namespace {

using nnops::detail::AxisGroup;
using nnops::detail::axis_group_offset;

// ============================================================
// Epilogue — the same chain as the CPU's apply_epilogue()
// ============================================================

/// The norm write-back epilogue, by value in every kernel. The per-channel
/// quantization table is staged to the device when it has more than one entry;
/// the per-tensor form rides in the scalar fields.
struct NormEpilogue {
    QdqStage qdq;
    EpilogueActivateType type = EpilogueActivateType::None;
    float alpha = 0.0f;
    float beta = 1.0f;
    float min_clip = -std::numeric_limits<float>::infinity();
    float max_clip = std::numeric_limits<float>::infinity();
    EpilogueQuantType quant = EpilogueQuantType::None;
    float quant_scale = 1.0f;
    int32_t quant_zero = 0;
    const float* quant_scale_rows = nullptr;
    const int32_t* quant_zero_rows = nullptr;
};

/// activate(clamp(qdq(x), min_clip, max_clip)) followed by the per-channel
/// quantization stage. `idx` is the channel / normalized-row position.
__device__ __forceinline__ float norm_epilogue_apply(const NormEpilogue& e, float x, int64_t idx)
{
    x = gemm_apply_qdq(e.qdq, x);
    x = fminf(fmaxf(x, e.min_clip), e.max_clip);
    x = gemm_apply_epilogue(e.type, e.alpha, e.beta, x);
    switch (e.quant) {
    case EpilogueQuantType::None:
        return x;
    case EpilogueQuantType::Requantize: {
        const float scale = e.quant_scale_rows != nullptr ? e.quant_scale_rows[idx] : e.quant_scale;
        const int32_t zero = e.quant_zero_rows != nullptr ? e.quant_zero_rows[idx] : e.quant_zero;
        return roundf(x / scale) + static_cast<float>(zero);
    }
    case EpilogueQuantType::Dequantize: {
        const float scale = e.quant_scale_rows != nullptr ? e.quant_scale_rows[idx] : e.quant_scale;
        const int32_t zero = e.quant_zero_rows != nullptr ? e.quant_zero_rows[idx] : e.quant_zero;
        return (x - static_cast<float>(zero)) * scale;
    }
    }
    return x;
}

/// Build the device-side epilogue, staging a multi-entry quantization table.
inline Status stage_norm_epilogue(const Epilogue& ep, cudaStream_t stream,
                                  DeviceScratch& scale_stage, DeviceScratch& zp_stage,
                                  NormEpilogue& out)
{
    out = NormEpilogue{};
    out.qdq = make_qdq_stage(ep);
    out.type = ep.type;
    out.alpha = ep.alpha;
    out.beta = ep.beta;
    out.min_clip = ep.min_clip;
    out.max_clip = ep.max_clip;
    out.quant = ep.quant;
    if (ep.quant == EpilogueQuantType::None) {
        return Status::ok;
    }
    const int64_t count = ep.quant_param_count;
    if (ep.quant_scales != nullptr && count > 1) {
        if (!scale_stage.stage(ep.quant_scales, count * static_cast<int64_t>(sizeof(float)),
                               stream)) {
            const Status stage_status = cuda_launch_status();
            return is_ok(stage_status) ? Status::out_of_memory : stage_status;
        }
        out.quant_scale_rows = static_cast<const float*>(scale_stage.ptr);
    } else {
        out.quant_scale = ep.quant_scales != nullptr ? ep.quant_scales[0] : 1.0f;
    }
    if (ep.quant_zero_points != nullptr && count > 1) {
        if (!zp_stage.stage(ep.quant_zero_points, count * static_cast<int64_t>(sizeof(int32_t)),
                            stream)) {
            const Status stage_status = cuda_launch_status();
            return is_ok(stage_status) ? Status::out_of_memory : stage_status;
        }
        out.quant_zero_rows = static_cast<const int32_t*>(zp_stage.ptr);
    } else {
        out.quant_zero = ep.quant_zero_points != nullptr ? ep.quant_zero_points[0] : 0;
    }
    return Status::ok;
}

// ============================================================
// Geometry
// ============================================================

/// One normalization row: where it starts, how long it is, how its elements and
/// its output land. `rows` is the product of the dims before the axis.
struct RowWalk {
    int64_t rows = 0;
    int64_t size = 0;
    AxisGroup pre;
    AxisGroup post;
    AxisGroup out_pre;
    AxisGroup out_post;
    AxisGroup res_pre;
    AxisGroup res_post;
};

/// The per-channel norms walk (sample, channel, spatial) directly.
struct SpatWalk {
    int64_t n_step = 0;
    int64_t c_step = 0;
    int64_t out_n_step = 0;
    int64_t out_c_step = 0;
    AxisGroup sp;
    AxisGroup out_sp;
};

inline AxisGroup make_head_group(const TensorView& v, int64_t ax)
{
    AxisGroup g;
    if (ax > 0) {
        nnops::detail::axis_fill_group(g, v, 0, ax, v.stride_elems(ax - 1));
    } else {
        nnops::detail::axis_fill_group(g, v, 0, 0, 0);
    }
    return g;
}

inline RowWalk make_row_walk(const TensorView& x, const TensorView& y, int64_t ax,
                             const TensorView* res)
{
    RowWalk w;
    const int64_t rank = x.rank();
    w.rows = 1;
    for (int64_t d = 0; d < ax; ++d) {
        w.rows *= x.shape(d);
    }
    w.size = 1;
    for (int64_t d = ax; d < rank; ++d) {
        w.size *= x.shape(d);
    }

    w.pre = make_head_group(x, ax);
    w.out_pre = make_head_group(y, ax);
    nnops::detail::axis_fill_group_unit(w.post, x, ax, rank);
    nnops::detail::axis_fill_group_unit(w.out_post, y, ax, y.rank());
    if (res != nullptr) {
        w.res_pre = make_head_group(*res, ax);
        nnops::detail::axis_fill_group_unit(w.res_post, *res, ax, res->rank());
    }
    return w;
}

inline SpatWalk make_spat_walk(const TensorView& x, const TensorView& y)
{
    SpatWalk w;
    const int64_t rank = x.rank();
    w.n_step = x.stride_elems(0);
    w.c_step = (rank >= 2) ? x.stride_elems(rank - 1) : 0;
    w.out_n_step = y.stride_elems(0);
    w.out_c_step = (rank >= 2) ? y.stride_elems(rank - 1) : 0;
    nnops::detail::axis_fill_group_unit(w.sp, x, 1, rank - 1);
    nnops::detail::axis_fill_group_unit(w.out_sp, y, 1, y.rank() - 1);
    return w;
}

// ============================================================
// Block reduction: two sums, broadcast to every thread
// ============================================================

/// Sums `a` and `b` across the block and hands the totals back to all threads
/// through `smem` (2 × the warp count floats), which is what a two-pass row
/// kernel needs — a shuffle tree alone leaves the value in the leaders only.
__device__ inline void block_sums2(float& a, float& b, float* smem) noexcept
{
    constexpr int kWarpCap = kCudaBlockSize / kCudaWarpSize;
    const int lane = int(threadIdx.x) % kCudaWarpSize;
    const int wid = int(threadIdx.x) / kCudaWarpSize;
    const int warps = int(ceil_div(int(blockDim.x), kCudaWarpSize));

    a = warp_reduce_sum(a);
    b = warp_reduce_sum(b);
    if (lane == 0) {
        smem[wid] = a;
        smem[kWarpCap + wid] = b;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float ta = 0.0f;
        float tb = 0.0f;
        for (int i = 0; i < warps; ++i) {
            ta += smem[i];
            tb += smem[kWarpCap + i];
        }
        smem[0] = ta;
        smem[kWarpCap] = tb;
    }
    __syncthreads();

    a = smem[0];
    b = smem[kWarpCap];
}

// ============================================================
// Row norms — LayerNorm / RMSNorm / L2Norm
// ============================================================


/// HasMean: subtract the row mean (LayerNorm). HasScale: scale, and RMS's
/// epsilon placement. Without either it is L2Norm, whose epsilon sits under the
/// root of the plain sum.
///
/// The row is read once when it fits in shared memory (row_resident): pass 1
/// leaves it there, so the affine pass reads smem instead of the input and the
/// residual a second time. A row past the budget is read twice, as before.
///
/// Both passes move a 128-bit lane per step whenever every side of the row
/// flattens dense and lands on the 16 B bound — the tail and a row that does not
/// (a stranded axis, a pitched row, or an NHWC tail) keep the scalar walk.
template <class T, bool HasMean, bool HasScale, bool HasBias, bool HasRes>
__global__ void norm_row_kernel(const T* __restrict__ x, const T* __restrict__ scale,
                                const T* __restrict__ bias, const T* __restrict__ res,
                                const T* __restrict__ gate, T* __restrict__ y, RowWalk w, float eps,
                                EpilogueActivateType gate_act, bool scale_scalar, bool one_plus,
                                bool add_to, bool row_resident, NormEpilogue ep)
{
    constexpr int VEC = sizeof(T) == 2 ? 8 : 4;
    /// Gemma's 1-centered norm: the stored weight is the offset from one, so
    /// the effective scale is `w + 1`. Applied at the load, as the CPU does,
    /// rather than folded into the weight -- an f16/bf16 weight keeps its
    /// small-|w| correction that way.
    const float one = one_plus ? 1.0f : 0.0f;

    extern __shared__ float shared_buf[];
    float* row = row_resident ? shared_buf : nullptr;
    float* smem = shared_buf + (row_resident ? w.size : 0);

    // A dense post group puts element i at base + i; anything else is decoded.
    const bool x_flat = w.post.n == 0 && w.post.flat_step == 1;
    const bool y_flat = w.out_post.n == 0 && w.out_post.flat_step == 1;
    const bool r_flat = !HasRes || (w.res_post.n == 0 && w.res_post.flat_step == 1);
    // The factors are one per element of the row, so the same lane covers them
    // off their own base unless that base is off the bound (a scalar scale
    // broadcasts instead).
    const bool s_lane = HasScale && !scale_scalar && aligned16(scale);
    const bool b_lane = HasBias && !scale_scalar && aligned16(bias);

    for (int64_t ri = blockIdx.x; ri < w.rows; ri += gridDim.x) {
        const int64_t xb = axis_group_offset(ri, w.pre);
        const int64_t rb = HasRes ? axis_group_offset(ri, w.res_pre) : 0;
        const int64_t yb = axis_group_offset(ri, w.out_pre);

        const T* x_row = x + xb;
        const T* r_row = HasRes ? res + rb : nullptr;
        /// The gate mirrors X (`RMSNormGated`), so it rides x's walk; its own
        /// pointer is null for every other form.
        const T* gate_row = gate != nullptr ? gate + xb : nullptr;
        T* y_row = y + yb;

        const int64_t vec_end = (x_flat && y_flat && r_flat && aligned16(x_row, y_row) &&
                                 (!HasRes || aligned16(r_row)) && (gate == nullptr || x_flat)) ?
                                    (w.size / VEC) * VEC :
                                    0;

        float sum = 0.0f;
        float sum_sq = 0.0f;
        for (int64_t i = int64_t(threadIdx.x) * VEC; i < vec_end; i += int64_t(blockDim.x) * VEC) {
            float v[VEC];
            load_channels<T, VEC>(&x_row[i], v);
            if (HasRes) {
                float r[VEC];
                load_channels<T, VEC>(&r_row[i], r);
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    v[k] += r[k];
                }
            }
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                sum += v[k];
                sum_sq += v[k] * v[k];
            }
            if (row != nullptr) {
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    row[i + k] = v[k];
                }
            }
        }
        for (int64_t i = vec_end + threadIdx.x; i < w.size; i += blockDim.x) {
            float v = s_load(&x[xb + axis_group_offset(i, w.post)]);
            if (HasRes) {
                v += s_load(&res[rb + axis_group_offset(i, w.res_post)]);
            }
            sum += v;
            sum_sq += v * v;
            if (row != nullptr) {
                row[i] = v;
            }
        }
        block_sums2(sum, sum_sq, smem);

        const float inv_n = 1.0f / static_cast<float>(w.size);
        float mean = 0.0f;
        float inv_std;
        if (HasMean) {
            mean = sum * inv_n;
            float var = sum_sq * inv_n - mean * mean;
            if (var < 0.0f) {
                var = 0.0f;
            }
            inv_std = rsqrtf(var + eps);
        } else if (HasScale) {
            inv_std = rsqrtf(sum_sq * inv_n + eps);
        } else {
            inv_std = rsqrtf(sum_sq + eps);
        }

        for (int64_t i = int64_t(threadIdx.x) * VEC; i < vec_end; i += int64_t(blockDim.x) * VEC) {
            float v[VEC];
            if (row != nullptr) {
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    v[k] = row[i + k];
                }
            } else {
                load_channels<T, VEC>(&x_row[i], v);
                if (HasRes) {
                    float r[VEC];
                    load_channels<T, VEC>(&r_row[i], r);
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        v[k] += r[k];
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                v[k] = (v[k] - mean) * inv_std;
            }

            if (HasScale) {
                if (scale_scalar) {
                    const float s = s_load(scale) + one;
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        v[k] *= s;
                    }
                } else if (s_lane) {
                    float s[VEC];
                    load_channels<T, VEC>(&scale[i], s);
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        v[k] *= s[k] + one;
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        v[k] *= s_load(&scale[i + k]) + one;
                    }
                }
            }
            if (HasBias) {
                if (scale_scalar) {
                    const float b = s_load(bias);
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        v[k] += b;
                    }
                } else if (b_lane) {
                    float b[VEC];
                    load_channels<T, VEC>(&bias[i], b);
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        v[k] += b[k];
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        v[k] += s_load(&bias[i + k]);
                    }
                }
            }

            if (gate_row != nullptr) {
                float g[VEC];
                load_channels<T, VEC>(&gate_row[i], g);
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    v[k] *= gemm_apply_activation(gate_act, 1.0f, 1.0f, g[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                v[k] = norm_epilogue_apply(ep, v[k], i + k);
            }
            if (add_to) {
                float o[VEC];
                load_channels<T, VEC>(&y_row[i], o);
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    v[k] += o[k];
                }
            }
            store_channels<T, VEC>(&y_row[i], v);
        }

        for (int64_t i = vec_end + threadIdx.x; i < w.size; i += blockDim.x) {
            float v = (row != nullptr) ? row[i] : s_load(&x[xb + axis_group_offset(i, w.post)]);
            if (row == nullptr && HasRes) {
                v += s_load(&res[rb + axis_group_offset(i, w.res_post)]);
            }
            float val = (v - mean) * inv_std;
            const int64_t si = scale_scalar ? 0 : i;
            if (HasScale) {
                val *= s_load(&scale[si]) + one;
            }
            if (HasBias) {
                val += s_load(&bias[si]);
            }

            if (gate != nullptr) {
                val *= gemm_apply_activation(
                    gate_act, 1.0f, 1.0f, s_load(&gate[xb + axis_group_offset(i, w.post)]));
            }
            val = norm_epilogue_apply(ep, val, i);

            const int64_t oe = yb + axis_group_offset(i, w.out_post);
            if (add_to) {
                s_store(&y[oe], s_load(&y[oe]) + val);
            } else {
                s_store(&y[oe], val);
            }
        }
    }
}

// ============================================================
// The warp row — one warp a row, several rows a block
// ============================================================

/// A transformer row is a handful of 16 B vectors: 384 halves are 48 of them,
/// one and a half warps' worth. The block-per-row kernel above spreads that
/// over 256 threads — 48 carry the row, the other 208 wait at two barriers —
/// and a row that small never passes `row_resident_worth`, so it reads the
/// activation twice. On DepthAnything's [1369, 384] that moved 89 GB/s of this
/// device's 448.
///
/// Here a warp owns the row: a lane takes the 16 B vectors `lane`,
/// `lane + 32`, … (the loop stretches to any depth), the reduction is five
/// `__shfl_xor` rounds, and the row staged in shared is what the affine pass
/// reads. No barrier is crossed, and `kRowsPerBlock` rows share the block so a
/// plane of 197 rows still fills the machine.
///
/// What it gives up: the gate operand and a row whose walk is not dense (a
/// strided or pitched row keeps the general kernel), and — for now — the
/// per-element decode, which is why the flat walk is required here.
template <class T, bool HasMean, bool HasScale, bool HasBias, bool HasRes>
__global__ void norm_warp_kernel(const T* __restrict__ x, const T* __restrict__ scale,
                                 const T* __restrict__ bias, const T* __restrict__ res,
                                 T* __restrict__ y, RowWalk w, float eps, bool scale_scalar,
                                 bool one_plus, bool add_to, int rows_per_block, NormEpilogue ep)
{
    constexpr int VEC = sizeof(T) == 2 ? 8 : 4;
    const float one = one_plus ? 1.0f : 0.0f;

    extern __shared__ float shared_buf[];
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int64_t ri = int64_t(blockIdx.x) * rows_per_block + warp;
    if (ri >= w.rows) {
        return;
    }
    float* const row = shared_buf + int64_t(warp) * w.size;

    const int64_t xb = axis_group_offset(ri, w.pre);
    const int64_t rb = HasRes ? axis_group_offset(ri, w.res_pre) : 0;
    const int64_t yb = axis_group_offset(ri, w.out_pre);
    const T* const x_row = x + xb;
    const T* const r_row = HasRes ? res + rb : nullptr;
    T* const y_row = y + yb;

    const bool s_lane = HasScale && !scale_scalar && aligned16(scale);
    const bool b_lane = HasBias && !scale_scalar && aligned16(bias);

    const int64_t vec_end = (aligned16(x_row, y_row) && (!HasRes || aligned16(r_row)))
                                ? (w.size / VEC) * VEC
                                : 0;

    // ---- pass 1: stage the row and reduce it ----
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int64_t i = int64_t(lane) * VEC; i < vec_end; i += 32 * VEC) {
        float v[VEC];
        load_channels<T, VEC>(&x_row[i], v);
        if (HasRes) {
            float r[VEC];
            load_channels<T, VEC>(&r_row[i], r);
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                v[k] += r[k];
            }
        }
#pragma unroll
        for (int k = 0; k < VEC; ++k) {
            sum += v[k];
            sum_sq += v[k] * v[k];
            row[i + k] = v[k];
        }
    }
    for (int64_t i = vec_end + lane; i < w.size; i += 32) {
        float v = s_load(&x_row[i]);
        if (HasRes) {
            v += s_load(&r_row[i]);
        }
        sum += v;
        sum_sq += v * v;
        row[i] = v;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }

    const float inv_n = 1.0f / static_cast<float>(w.size);
    float mean = 0.0f;
    float inv_std;
    if (HasMean) {
        mean = sum * inv_n;
        float var = sum_sq * inv_n - mean * mean;
        if (var < 0.0f) {
            var = 0.0f;
        }
        inv_std = rsqrtf(var + eps);
    } else if (HasScale) {
        inv_std = rsqrtf(sum_sq * inv_n + eps);
    } else {
        inv_std = rsqrtf(sum_sq + eps);
    }

    // ---- pass 2: the affine, from the staged row ----
    for (int64_t i = int64_t(lane) * VEC; i < vec_end; i += 32 * VEC) {
        float v[VEC];
#pragma unroll
        for (int k = 0; k < VEC; ++k) {
            v[k] = (row[i + k] - mean) * inv_std;
        }
        if (HasScale) {
            if (scale_scalar) {
                const float s = s_load(scale) + one;
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    v[k] *= s;
                }
            } else if (s_lane) {
                float s[VEC];
                load_channels<T, VEC>(&scale[i], s);
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    v[k] *= s[k] + one;
                }
            } else {
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    v[k] *= s_load(&scale[i + k]) + one;
                }
            }
        }
        if (HasBias) {
            if (scale_scalar) {
                const float b = s_load(bias);
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    v[k] += b;
                }
            } else if (b_lane) {
                float b[VEC];
                load_channels<T, VEC>(&bias[i], b);
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    v[k] += b[k];
                }
            } else {
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    v[k] += s_load(&bias[i + k]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < VEC; ++k) {
            v[k] = norm_epilogue_apply(ep, v[k], i + k);
        }
        if (add_to) {
            float o[VEC];
            load_channels<T, VEC>(&y_row[i], o);
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                v[k] += o[k];
            }
        }
        store_channels<T, VEC>(&y_row[i], v);
    }
    for (int64_t i = vec_end + lane; i < w.size; i += 32) {
        float val = (row[i] - mean) * inv_std;
        const int64_t si = scale_scalar ? 0 : i;
        if (HasScale) {
            val *= s_load(&scale[si]) + one;
        }
        if (HasBias) {
            val += s_load(&bias[si]);
        }
        val = norm_epilogue_apply(ep, val, i);
        if (add_to) {
            s_store(&y_row[i], s_load(&y_row[i]) + val);
        } else {
            s_store(&y_row[i], val);
        }
    }
}

// ============================================================
// BatchNorm — per channel, pre-computed statistics
// ============================================================

/// A block per (sample, channel) plane. The factors are folded once per block;
/// rank above two means the plane has an interior to walk, and a dense one of
/// those moves a 128-bit lane per step.
template <class T>
__global__ void batch_norm_plane_block_kernel(const T* __restrict__ x, const T* __restrict__ scale,
                                              const T* __restrict__ bias,
                                              const T* __restrict__ mean, const T* __restrict__ var,
                                              T* __restrict__ y, int64_t rows, int64_t channels,
                                              int64_t plane, SpatWalk w, float eps, bool add_to,
                                              NormEpilogue ep)
{
    constexpr int VEC = sizeof(T) == 2 ? 8 : 4;
    const bool flat =
        w.sp.n == 0 && w.sp.flat_step == 1 && w.out_sp.n == 0 && w.out_sp.flat_step == 1;

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t n = row / channels;
        const int64_t c = row - n * channels;
        const float ns = s_load(&scale[c]) * rsqrtf(s_load(&var[c]) + eps);
        const float nb = s_load(&bias[c]) - s_load(&mean[c]) * ns;
        const int64_t xb = n * w.n_step + c * w.c_step;
        const int64_t yb = n * w.out_n_step + c * w.out_c_step;

        const T* x_plane = x + xb;
        T* y_plane = y + yb;
        const int64_t vec_end = (flat && aligned16(x_plane, y_plane)) ? (plane / VEC) * VEC : 0;

        for (int64_t p = int64_t(threadIdx.x) * VEC; p < vec_end; p += int64_t(blockDim.x) * VEC) {
            float v[VEC];
            load_channels<T, VEC>(&x_plane[p], v);
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                v[k] = norm_epilogue_apply(ep, v[k] * ns + nb, c);
            }
            if (add_to) {
                float o[VEC];
                load_channels<T, VEC>(&y_plane[p], o);
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    v[k] += o[k];
                }
            }
            store_channels<T, VEC>(&y_plane[p], v);
        }

        for (int64_t p = vec_end + threadIdx.x; p < plane; p += blockDim.x) {
            float v = s_load(&x[xb + axis_group_offset(p, w.sp)]) * ns + nb;
            v = norm_epilogue_apply(ep, v, c);
            const int64_t oe = yb + axis_group_offset(p, w.out_sp);
            s_store(&y[oe], add_to ? s_load(&y[oe]) + v : v);
        }
    }
}

/// A thread per plane, for the shapes whose plane is one element or a few — the
/// block-per-plane kernel would spend a block on them.
template <class T>
__global__ void
batch_norm_plane_thread_kernel(const T* __restrict__ x, const T* __restrict__ scale,
                               const T* __restrict__ bias, const T* __restrict__ mean,
                               const T* __restrict__ var, T* __restrict__ y, int64_t rows,
                               int64_t channels, int64_t plane, SpatWalk w, float eps, bool add_to,
                               NormEpilogue ep)
{
    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    for (int64_t row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows; row += step) {
        const int64_t n = row / channels;
        const int64_t c = row - n * channels;
        const float ns = s_load(&scale[c]) * rsqrtf(s_load(&var[c]) + eps);
        const float nb = s_load(&bias[c]) - s_load(&mean[c]) * ns;
        const int64_t xb = n * w.n_step + c * w.c_step;
        const int64_t yb = n * w.out_n_step + c * w.out_c_step;

        for (int64_t p = 0; p < plane; ++p) {
            float v = s_load(&x[xb + axis_group_offset(p, w.sp)]) * ns + nb;
            v = norm_epilogue_apply(ep, v, c);
            const int64_t oe = yb + axis_group_offset(p, w.out_sp);
            s_store(&y[oe], add_to ? s_load(&y[oe]) + v : v);
        }
    }
}

/// Non-spatial: scale / bias / mean / var are per element, so the pass is a flat
/// elementwise map (the CPU route walks the same linear range).
template <class T>
__global__ void batch_norm_element_kernel(const T* __restrict__ x, const T* __restrict__ scale,
                                          const T* __restrict__ bias, const T* __restrict__ mean,
                                          const T* __restrict__ var, T* __restrict__ y, int64_t n,
                                          float eps, bool add_to, NormEpilogue ep,
                                          int64_t channel_mod)
{
    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
        const float ns = s_load(&scale[i]) * rsqrtf(s_load(&var[i]) + eps);
        const float nb = s_load(&bias[i]) - s_load(&mean[i]) * ns;
        float v = s_load(&x[i]) * ns + nb;
        v = norm_epilogue_apply(ep, v, channel_mod > 0 ? (i % channel_mod) : i);
        s_store(&y[i], add_to ? s_load(&y[i]) + v : v);
    }
}

// ============================================================
// GroupNorm — one block per (sample, group)
// ============================================================

template <class T, bool HasAffine, bool HasBias>
__global__ void group_norm_kernel(const T* __restrict__ x, const T* __restrict__ scale,
                                  const T* __restrict__ bias, T* __restrict__ y, int64_t ng,
                                  int64_t groups, int64_t cpg, int64_t spatial, SpatWalk w,
                                  float eps, bool add_to, NormEpilogue ep)
{
    __shared__ float smem[2 * (kCudaBlockSize / kCudaWarpSize)];

    const int64_t per_group = cpg * spatial;
    const float inv_n = 1.0f / static_cast<float>(per_group);

    for (int64_t t = blockIdx.x; t < ng; t += gridDim.x) {
        const int64_t n = t / groups;
        const int64_t gi = t - n * groups;
        const int64_t c_start = gi * cpg;
        const int64_t xb = n * w.n_step + c_start * w.c_step;
        const int64_t yb = n * w.out_n_step + c_start * w.out_c_step;

        // A group is channels_per_group channel planes: the channel step and the
        // spatial walk keep NHWC and Dense on the same two offsets. The loop
        // walks channel-within-group fastest so a NHWC group's channel entries
        // (cpg contiguous elements per pixel) are coalesced across adjacent
        // threads instead of striding by the full channel count.
        const int64_t step = int64_t(blockDim.x);
        const int64_t step_p = step / cpg;
        const int64_t step_k = step - step_p * cpg;
        int64_t p0 = int64_t(threadIdx.x) / cpg;
        int64_t k0 = int64_t(threadIdx.x) - p0 * cpg;

        float sum = 0.0f;
        float sum_sq = 0.0f;
        {
            int64_t p = p0;
            int64_t k = k0;
            for (int64_t e = threadIdx.x; e < per_group; e += step) {
                const float v =
                    s_load(&x[xb + k * w.c_step + axis_group_offset(p, w.sp)]);
                sum += v;
                sum_sq += v * v;
                p += step_p;
                k += step_k;
                if (k >= cpg) {
                    k -= cpg;
                    ++p;
                }
            }
        }
        block_sums2(sum, sum_sq, smem);

        const float mean = sum * inv_n;
        float var = sum_sq * inv_n - mean * mean;
        if (var < 0.0f) {
            var = 0.0f;
        }
        const float inv_std = rsqrtf(var + eps);

        {
            int64_t p = p0;
            int64_t k = k0;
            for (int64_t e = threadIdx.x; e < per_group; e += step) {
                const int64_t c = c_start + k;
                float scale_c = 1.0f;
                float bias_c = 0.0f;
                if constexpr (HasAffine) {
                    scale_c = s_load(&scale[c]);
                }
                if constexpr (HasBias) {
                    bias_c = s_load(&bias[c]);
                }

                const int64_t xe = xb + k * w.c_step + axis_group_offset(p, w.sp);
                float v = (s_load(&x[xe]) - mean) * inv_std * scale_c + bias_c;
                v = norm_epilogue_apply(ep, v, c);
                const int64_t oe =
                    yb + k * w.out_c_step + axis_group_offset(p, w.out_sp);
                s_store(&y[oe], add_to ? s_load(&y[oe]) + v : v);
                p += step_p;
                k += step_k;
                if (k >= cpg) {
                    k -= cpg;
                    ++p;
                }
            }
        }
    }
}

// ============================================================
// Launch
// ============================================================

inline int block_for(int64_t size)
{
    int b = 32;
    while (b < kCudaBlockSize && b < size) {
        b <<= 1;
    }
    return b;
}

template <class T>
__global__ void norm_rms_1row_kernel(const T* __restrict__ x,
                                     const T* __restrict__ scale,
                                     T* __restrict__ y, int n, float eps,
                                     bool one_plus)
{
    constexpr int VEC = sizeof(T) == 2 ? 8 : 4;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int base = tid * VEC;
    float v[VEC];
    load_channels<T, VEC>(x + base, v);
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
        ss += v[k] * v[k];
    }
    ss = warp_reduce_sum(ss);
    __shared__ float red[32];
    if (lane == 0) {
        red[warp] = ss;
    }
    __syncthreads();
    const int nwarps = (int(blockDim.x) + 31) / 32;
    float total = 0.0f;
    for (int w = 0; w < nwarps; ++w) {
        total += red[w];
    }
    const float inv = rsqrtf(total / static_cast<float>(n) + eps);
    const float one = one_plus ? 1.0f : 0.0f;
    float sv[VEC];
    load_channels<T, VEC>(scale + base, sv);
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
        v[k] = v[k] * inv * (sv[k] + one);
    }
    store_channels<T, VEC>(y + base, v);
}

template <class T, bool HasMean, bool HasScale, bool HasBias, bool HasRes>
void launch_rows(const T* x, const T* scale, const T* bias, const T* res, const T* gate, T* y,
                 const RowWalk& w, float eps, EpilogueActivateType gate_act, bool scale_scalar,
                 bool one_plus, bool add_to, const NormEpilogue& ep, cudaStream_t stream)
{
    // The warp row first: a dense row with no gate is one warp's work, and the
    // block-per-row kernel below is what a strided row or the gated form needs.
    const bool flat = w.post.n == 0 && w.post.flat_step == 1 && w.out_post.n == 0 &&
                      w.out_post.flat_step == 1 &&
                      (!HasRes || (w.res_post.n == 0 && w.res_post.flat_step == 1));
    if constexpr (HasScale && !HasMean) {
        constexpr int VEC = sizeof(T) == 2 ? 8 : 4;
        const auto align16 = [](const void* p) {
            return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
        };
        const bool ep_plain = ep.type == EpilogueActivateType::None &&
                              ep.quant == EpilogueQuantType::None &&
                              ep.min_clip == -std::numeric_limits<float>::infinity() &&
                              ep.max_clip == std::numeric_limits<float>::infinity() &&
                              !(ep.qdq.scale > 0.0f);
        if (w.rows == 1 && flat && gate == nullptr && !HasBias && !HasRes &&
            !add_to && ep_plain && scale != nullptr && !scale_scalar &&
            align16(x) && align16(scale) && align16(y) &&
            (w.size % VEC) == 0) {
            const int64_t threads = w.size / VEC;
            if (threads >= 32 && threads <= 1024 && (threads % 32) == 0) {
                norm_rms_1row_kernel<T><<<1, static_cast<int>(threads), 0, stream>>>(
                    x, scale, y, static_cast<int>(w.size), eps, one_plus);
                return;
            }
        }
    }
    const int64_t warp_row_bytes = w.size * static_cast<int64_t>(sizeof(float));
    // Four staged rows have to fit the block's shared budget: with fewer the
    // block is too small to fill the machine, and the block-per-row kernel (a
    // warp a lane) is already at bandwidth on the rows that deep.
    if (gate == nullptr && flat && warp_row_bytes * 4 <= kCudaSmemBudget &&
        w.rows >= int64_t(device_sm_count_or_one())) {
        // Rows a block: as many as the staged rows allow, but never so many
        // that the grid stops filling the device -- a 197-row plane at eight
        // rows a block is 25 blocks on 38 multiprocessors.
        const int64_t fit = kCudaSmemBudget / (warp_row_bytes + 128);
        const int64_t spread = w.rows / int64_t(device_sm_count_or_one());
        const int64_t per_block = std::max<int64_t>(1, std::min({int64_t(8), fit, spread}));
        const unsigned wgrid = static_cast<unsigned>(
            std::min<int64_t>(ceil_div(w.rows, per_block), 65535));
        norm_warp_kernel<T, HasMean, HasScale, HasBias, HasRes>
            <<<wgrid, static_cast<int>(per_block) * 32,
               static_cast<size_t>(per_block * warp_row_bytes), stream>>>(
                x, scale, bias, res, y, w, eps, scale_scalar, one_plus, add_to,
                static_cast<int>(per_block), ep);
        return;
    }

    const unsigned grid =
        static_cast<unsigned>(std::min<int64_t>(std::max<int64_t>(w.rows, 1), 65535));
    const int block_size = block_for(w.size);

    // The row is held in shared memory when it fits beside the reduction
    // scratch, which trades a second global read for occupancy.
    const int64_t row_bytes = w.size * static_cast<int64_t>(sizeof(float));
    const bool row_resident = row_resident_worth(w.size, static_cast<int64_t>(sizeof(T)),
                                                 block_size * static_cast<int64_t>(sizeof(float)));
    const int shared_bytes =
        static_cast<int>(block_size * sizeof(float) + (row_resident ? row_bytes : 0));

    norm_row_kernel<T, HasMean, HasScale, HasBias, HasRes>
        <<<grid, block_size, shared_bytes, stream>>>(x, scale, bias, res, gate, y, w, eps, gate_act,
                                                     scale_scalar, one_plus, add_to,
                                                     row_resident, ep);
}

template <class T, bool HasMean, bool HasScale>
void launch_rows_bias(const T* x, const T* scale, const T* bias, const T* res, const T* gate,
                      T* y, const RowWalk& w, float eps, EpilogueActivateType gate_act,
                      bool scale_scalar, bool one_plus, bool add_to, bool has_bias, bool has_res,
                      const NormEpilogue& ep, cudaStream_t stream)
{
    if (has_bias) {
        if (has_res) {
            launch_rows<T, HasMean, HasScale, true, true>(x, scale, bias, res, gate, y, w, eps,
                                                          gate_act, scale_scalar, one_plus, add_to,
                                                          ep, stream);
        } else {
            launch_rows<T, HasMean, HasScale, true, false>(x, scale, bias, nullptr, gate, y, w, eps,
                                                           gate_act, scale_scalar, one_plus, add_to,
                                                           ep, stream);
        }
    } else {
        if (has_res) {
            launch_rows<T, HasMean, HasScale, false, true>(x, scale, nullptr, res, gate, y, w, eps,
                                                           gate_act, scale_scalar, one_plus, add_to,
                                                           ep, stream);
        } else {
            launch_rows<T, HasMean, HasScale, false, false>(x, scale, nullptr, nullptr, gate, y, w,
                                                            eps, gate_act, scale_scalar, one_plus,
                                                            add_to, ep, stream);
        }
    }
}

template <class T, bool HasMean, bool HasScale>
Status run_row_norm(const NormAttributes& attrs, TensorView& output,
                    std::span<const TensorView> inputs, int64_t scale_slot, int64_t bias_slot,
                    int64_t res_slot, int64_t gate_slot, cudaStream_t stream)
{
    const auto& x = inputs[0];
    auto& y = output;

    const TensorView* scale = (scale_slot >= 0) ? &inputs[scale_slot] : nullptr;
    // A slot past the end of the call is absent, not empty: LayerNorm and
    // RMSNorm drop the bias entirely unless a residual holds the slot.
    const auto present = [&](int64_t slot) {
        return slot >= 0 && slot < static_cast<int64_t>(inputs.size()) && !inputs[slot].is_empty();
    };
    const bool has_bias = present(bias_slot);
    const bool has_res = present(res_slot);
    const bool has_gate = present(gate_slot);
    const bool scale_scalar = scale != nullptr && scale->numel() == 1;

    const int64_t ax = attrs.axis < 0 ? attrs.axis + x.rank() : attrs.axis;
    const RowWalk w = make_row_walk(x, y, ax, has_res ? &inputs[res_slot] : nullptr);
    if (w.rows == 0 || w.size == 0) {
        return Status::ok;
    }

    DeviceScratch scale_s, zp_s;
    NormEpilogue ep;
    Status st = stage_norm_epilogue(attrs.epilogue, stream, scale_s, zp_s, ep);
    if (!is_ok(st)) {
        return st;
    }
    launch_rows_bias<T, HasMean, HasScale>(x.ptr<T>(), scale ? scale->ptr<T>() : nullptr,
                                           has_bias ? inputs[bias_slot].ptr<T>() : nullptr,
                                           has_res ? inputs[res_slot].ptr<T>() : nullptr,
                                           has_gate ? inputs[gate_slot].ptr<T>() : nullptr,
                                           y.ptr<T>(), w, attrs.epsilon, attrs.gate_activation,
                                           scale_scalar, attrs.one_plus_weight, attrs.add_to,
                                           has_bias, has_res, ep, stream);
    st = cuda_launch_status();
    scale_s.release(stream);
    zp_s.release(stream);
    return st;
}

template <class T>
Status batch_norm_launch(const NormAttributes& attrs, TensorView& output,
                         std::span<const TensorView> inputs, cudaStream_t stream)
{
    const auto& x = inputs[0];
    auto& y = output;
    const int64_t rank = x.rank();
    if (rank == 0) {
        return Status::invalid_argument;
    }

    const T* s_ptr = inputs[1].ptr<T>();
    const T* b_ptr = inputs[2].ptr<T>();
    const T* m_ptr = inputs[3].ptr<T>();
    const T* v_ptr = inputs[4].ptr<T>();

    DeviceScratch scale_s, zp_s;
    NormEpilogue ep;
    Status st = stage_norm_epilogue(attrs.epilogue, stream, scale_s, zp_s, ep);
    if (!is_ok(st)) {
        return st;
    }

    if (!attrs.spatial) {
        const int64_t total = x.numel();
        if (total == 0) {
            return Status::ok;
        }
        const unsigned grid = static_cast<unsigned>(
            std::min<int64_t>(ceil_div(total, int64_t(kCudaBlockSize)), 65535));
        batch_norm_element_kernel<T><<<grid, kCudaBlockSize, 0, stream>>>(
            x.ptr<T>(), s_ptr, b_ptr, m_ptr, v_ptr, y.ptr<T>(), total, attrs.epsilon, attrs.add_to,
            ep, x.shape(rank - 1));
        st = cuda_launch_status();
        scale_s.release(stream);
        zp_s.release(stream);
        return st;
    }

    const int64_t N = x.shape(0);
    const int64_t C = (rank >= 2) ? x.shape(rank - 1) : 1;
    int64_t plane = 1;
    for (int64_t d = 1; d < rank - 1; ++d) {
        plane *= x.shape(d);
    }
    // Rank one has no channel axis of its own, and rank two's channel is the
    // last dim: both leave one element per (sample, channel) plane.
    const int64_t rows = N * C;
    if (rows == 0 || plane == 0) {
        scale_s.release(stream);
        zp_s.release(stream);
        return Status::ok;
    }

    const SpatWalk w = make_spat_walk(x, y);
    if (plane <= 32) {
        const unsigned grid = static_cast<unsigned>(
            std::min<int64_t>(ceil_div(rows, int64_t(kCudaBlockSize)), 65535));
        batch_norm_plane_thread_kernel<T><<<grid, kCudaBlockSize, 0, stream>>>(
            x.ptr<T>(), s_ptr, b_ptr, m_ptr, v_ptr, y.ptr<T>(), rows, C, plane, w, attrs.epsilon,
            attrs.add_to, ep);
    } else {
        const unsigned grid = static_cast<unsigned>(std::min<int64_t>(rows, 65535));
        batch_norm_plane_block_kernel<T><<<grid, kCudaBlockSize, 0, stream>>>(
            x.ptr<T>(), s_ptr, b_ptr, m_ptr, v_ptr, y.ptr<T>(), rows, C, plane, w, attrs.epsilon,
            attrs.add_to, ep);
    }
    st = cuda_launch_status();
    scale_s.release(stream);
    zp_s.release(stream);
    return st;
}

template <class T>
Status group_norm_launch(const NormAttributes& attrs, TensorView& output,
                         std::span<const TensorView> inputs, cudaStream_t stream)
{
    const auto& x = inputs[0];
    auto& y = output;
    const int64_t rank = x.rank();
    if (rank < 2) {
        return Status::invalid_argument;
    }

    const int64_t N = x.shape(0);
    const int64_t C = x.shape(rank - 1);
    const int64_t G = attrs.num_groups > 0 ? attrs.num_groups : 1;
    if (G <= 0 || C % G != 0) {
        return Status::invalid_argument;
    }
    const int64_t cpg = C / G;

    int64_t spatial = 1;
    for (int64_t d = 1; d < rank - 1; ++d) {
        spatial *= x.shape(d);
    }
    if (N == 0 || spatial == 0 || cpg == 0) {
        return Status::ok;
    }

    DeviceScratch scale_s, zp_s;
    NormEpilogue ep;
    Status st = stage_norm_epilogue(attrs.epilogue, stream, scale_s, zp_s, ep);
    if (!is_ok(st)) {
        return st;
    }

    const bool has_bias = inputs.size() >= 3 && !inputs[2].is_empty();
    const SpatWalk w = make_spat_walk(x, y);
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>(N * G, 65535));

    if (has_bias) {
        group_norm_kernel<T, true, true><<<grid, kCudaBlockSize, 0, stream>>>(
            x.ptr<T>(), inputs[1].ptr<T>(), inputs[2].ptr<T>(), y.ptr<T>(), N * G, G, cpg, spatial,
            w, attrs.epsilon, attrs.add_to, ep);
    } else {
        group_norm_kernel<T, true, false><<<grid, kCudaBlockSize, 0, stream>>>(
            x.ptr<T>(), inputs[1].ptr<T>(), nullptr, y.ptr<T>(), N * G, G, cpg, spatial, w,
            attrs.epsilon, attrs.add_to, ep);
    }
    st = cuda_launch_status();
    scale_s.release(stream);
    zp_s.release(stream);
    return st;
}

template <class T>
Status instance_norm_launch(const NormAttributes& attrs, TensorView& output,
                            std::span<const TensorView> inputs, cudaStream_t stream)
{
    const auto& x = inputs[0];
    auto& y = output;
    const int64_t rank = x.rank();
    if (rank < 2) {
        return Status::invalid_argument;
    }
    const int64_t N = x.shape(0);
    const int64_t C = x.shape(rank - 1);
    int64_t spatial = 1;
    for (int64_t d = 1; d < rank - 1; ++d) {
        spatial *= x.shape(d);
    }
    if (N == 0 || C == 0 || spatial == 0) {
        return Status::ok;
    }

    const bool has_scale = inputs.size() >= 2 && !inputs[1].is_empty();
    const bool has_bias = inputs.size() >= 3 && !inputs[2].is_empty();

    DeviceScratch scale_s, zp_s;
    NormEpilogue ep;
    Status st = stage_norm_epilogue(attrs.epilogue, stream, scale_s, zp_s, ep);
    if (!is_ok(st)) {
        return st;
    }

    const SpatWalk w = make_spat_walk(x, y);
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>(N * C, 65535));
    if (has_scale) {
        if (has_bias) {
            group_norm_kernel<T, true, true><<<grid, kCudaBlockSize, 0, stream>>>(
                x.ptr<T>(), inputs[1].ptr<T>(), inputs[2].ptr<T>(), y.ptr<T>(), N * C, C, 1,
                spatial, w, attrs.epsilon, attrs.add_to, ep);
        } else {
            group_norm_kernel<T, true, false><<<grid, kCudaBlockSize, 0, stream>>>(
                x.ptr<T>(), inputs[1].ptr<T>(), nullptr, y.ptr<T>(), N * C, C, 1, spatial, w,
                attrs.epsilon, attrs.add_to, ep);
        }
    } else {
        group_norm_kernel<T, false, false><<<grid, kCudaBlockSize, 0, stream>>>(
            x.ptr<T>(), nullptr, nullptr, y.ptr<T>(), N * C, C, 1, spatial, w, attrs.epsilon,
            attrs.add_to, ep);
    }
    st = cuda_launch_status();
    scale_s.release(stream);
    zp_s.release(stream);
    return st;
}

template <class T>
Status norm_entry(const NormAttributes& attrs, TensorView& output,
                  std::span<const TensorView> inputs, cudaStream_t stream)
{
    switch (attrs.type) {
    case NormType::BatchNorm:
        return batch_norm_launch<T>(attrs, output, inputs, stream);
    case NormType::LayerNorm:
        // [X, scale, bias?, residual?]
        return run_row_norm<T, true, true>(attrs, output, inputs, 1, 2, attrs.add_residual ? 3 : -1,
                                           -1, stream);
    case NormType::RMSNorm:
        // [X, scale, residual?]
        // Gated RMSNorm appends the gate after the residual: [X, scale, gate]
        // or [X, scale, residual, gate].
        return run_row_norm<T, false, true>(
            attrs, output, inputs, 1, -1, attrs.add_residual ? 2 : -1,
            attrs.gate_activation == EpilogueActivateType::None ? -1
                                                               : (attrs.add_residual ? 3 : 2),
            stream);
    case NormType::GroupNorm:
        return group_norm_launch<T>(attrs, output, inputs, stream);
    case NormType::InstanceNorm:
        return instance_norm_launch<T>(attrs, output, inputs, stream);
    case NormType::L2Norm:
        // [X, residual?]
        return run_row_norm<T, false, false>(attrs, output, inputs, -1, -1,
                                             attrs.add_residual ? 1 : -1, -1, stream);
    }
    return Status::invalid_argument;
}

// ============================================================
// Quantized input — LayerNorm / RMSNorm / L2Norm over the trailing axis
// ============================================================

/// One block per row: dequantize while folding sum and sum-of-squares, then
/// walk the row again to apply, as the CPU's row route does. The second read is
/// the storage's int8 bytes, so the row staying out of shared memory costs a
/// quarter of what the f32 route pays.
template <class InT, class OutT, bool HasMean, bool HasScale, bool HasBias>
__global__ void norm_quant_kernel(const InT* __restrict__ x, const float* __restrict__ scale,
                                  const float* __restrict__ bias, OutT* __restrict__ y,
                                  int64_t rows, int64_t n, int64_t x_row_stride,
                                  int64_t y_row_stride, qelem::ParamRef qin,
                                  qelem::ParamRef qout, float eps, bool scale_scalar,
                                  bool one_plus, NormEpilogue ep)
{
    extern __shared__ float smem[];
    const float one = one_plus ? 1.0f : 0.0f;

    for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const qelem::RowParam pin = qelem::row_param(qin, r);
        const InT* x_row = x + r * x_row_stride;

        float sum = 0.0f;
        float sum_sq = 0.0f;
        for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = qelem::dequant(x_row[i], pin);
            sum += v;
            sum_sq += v * v;
        }
        block_sums2(sum, sum_sq, smem);

        const float inv_n = 1.0f / static_cast<float>(n);
        float mean = 0.0f;
        float inv_std;
        if (HasMean) {
            mean = sum * inv_n;
            float var = sum_sq * inv_n - mean * mean;
            if (var < 0.0f) {
                var = 0.0f;
            }
            inv_std = rsqrtf(var + eps);
        } else if (HasScale) {
            inv_std = rsqrtf(sum_sq * inv_n + eps);
        } else {
            inv_std = rsqrtf(sum_sq + eps);
        }

        const qelem::RowParam pout = qelem::row_param(qout, r);
        OutT* y_row = y + r * y_row_stride;
        for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
            float v = (qelem::dequant(x_row[i], pin) - mean) * inv_std;
            const int64_t si = scale_scalar ? 0 : i;
            if (HasScale) {
                v *= s_load(&scale[si]) + one;
            }
            if (HasBias) {
                v += s_load(&bias[si]);
            }
            v = norm_epilogue_apply(ep, v, i);
            qelem::store_elem(&y_row[i], v, pout);
        }
    }
}

template <class InT, class OutT, bool HasMean, bool HasScale>
Status launch_norm_quant(const NormAttributes& attrs, TensorView& output,
                         std::span<const TensorView> inputs, const TensorView* scale,
                         const TensorView* bias, int64_t rows, int64_t n, bool scale_scalar,
                         qelem::ParamRef qin, qelem::ParamRef qout, const NormEpilogue& ep,
                         cudaStream_t stream)
{
    constexpr int kScratch = 2 * (kCudaBlockSize / kCudaWarpSize) * int(sizeof(float));
    // The same floor the float row route uses: a warp is the reduction's unit,
    // so a one-element row still fills one.
    const int block_size = block_for(n);
    if (block_size <= 0) {
        return Status::ok;
    }
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>(rows, 65535));
    const int64_t x_stride = inputs[0].row_stride_elems();
    const int64_t y_stride = output.row_stride_elems();
    const float* s_ptr = scale != nullptr ? scale->ptr<float>() : nullptr;
    const float* b_ptr = bias != nullptr ? bias->ptr<float>() : nullptr;

    if (b_ptr != nullptr) {
        norm_quant_kernel<InT, OutT, HasMean, HasScale, true><<<grid, block_size, kScratch, stream>>>(
            inputs[0].ptr<InT>(), s_ptr, b_ptr, output.ptr<OutT>(), rows, n, x_stride, y_stride,
            qin, qout, attrs.epsilon, scale_scalar, attrs.one_plus_weight, ep);
    } else {
        norm_quant_kernel<InT, OutT, HasMean, HasScale, false>
            <<<grid, block_size, kScratch, stream>>>(inputs[0].ptr<InT>(), s_ptr, nullptr,
                                                     output.ptr<OutT>(), rows, n, x_stride,
                                                     y_stride, qin, qout, attrs.epsilon,
                                                     scale_scalar, attrs.one_plus_weight, ep);
    }
    return cuda_launch_status();
}

template <class InT, class OutT, bool HasMean, bool HasScale>
Status dispatch_norm_quant(const NormAttributes& attrs, TensorView& output,
                           std::span<const TensorView> inputs, qelem::ParamRef qin,
                           qelem::ParamRef qout, const NormEpilogue& ep, cudaStream_t stream)
{
    const auto& x = inputs[0];
    const int64_t rank = x.rank();
    const int64_t n = x.shape(rank - 1);
    int64_t rows = 1;
    for (int64_t d = 0; d < rank - 1; ++d) {
        rows *= x.shape(d);
    }
    if (rows == 0 || n == 0) {
        return Status::ok;
    }

    const TensorView* scale =
        (HasScale && inputs.size() >= 2 && !inputs[1].is_empty()) ? &inputs[1] : nullptr;
    const TensorView* bias =
        (HasMean && inputs.size() >= 3 && !inputs[2].is_empty()) ? &inputs[2] : nullptr;
    if (scale != nullptr && scale->data_type() != DataType::f32) {
        return Status::invalid_argument;
    }
    if (bias != nullptr && bias->data_type() != DataType::f32) {
        return Status::invalid_argument;
    }
    const bool scale_scalar = scale != nullptr && scale->numel() == 1;
    return launch_norm_quant<InT, OutT, HasMean, HasScale>(attrs, output, inputs, scale, bias,
                                                           rows, n, scale_scalar, qin, qout, ep,
                                                           stream);
}

template <class InT, class OutT>
Status norm_quant_out(const NormAttributes& attrs, TensorView& output,
                      std::span<const TensorView> inputs, qelem::ParamRef qin,
                      qelem::ParamRef qout, const NormEpilogue& ep, cudaStream_t stream)
{
    switch (attrs.type) {
    case NormType::LayerNorm:
        return dispatch_norm_quant<InT, OutT, true, true>(attrs, output, inputs, qin, qout, ep,
                                                          stream);
    case NormType::RMSNorm:
        return dispatch_norm_quant<InT, OutT, false, true>(attrs, output, inputs, qin, qout, ep,
                                                           stream);
    case NormType::L2Norm:
        return dispatch_norm_quant<InT, OutT, false, false>(attrs, output, inputs, qin, qout, ep,
                                                            stream);
    default:
        return Status::unsupported;
    }
}

template <class InT>
Status norm_quant_in(const NormAttributes& attrs, TensorView& output,
                     std::span<const TensorView> inputs, qelem::ParamRef qin,
                     qelem::ParamRef qout, const NormEpilogue& ep, cudaStream_t stream)
{
    switch (output.data_type()) {
    case DataType::f32:
        return norm_quant_out<InT, float>(attrs, output, inputs, qin, qout, ep, stream);
    case DataType::f16:
        return norm_quant_out<InT, __half>(attrs, output, inputs, qin, qout, ep, stream);
    case DataType::bf16:
        return norm_quant_out<InT, __nv_bfloat16>(attrs, output, inputs, qin, qout, ep, stream);
    case DataType::s8:
        return norm_quant_out<InT, int8_t>(attrs, output, inputs, qin, qout, ep, stream);
    case DataType::u8:
        return norm_quant_out<InT, uint8_t>(attrs, output, inputs, qin, qout, ep, stream);
    default:
        return Status::unsupported;
    }
}

/// Validate the quantized call before anything is dereferenced, mirroring
/// `norm_quant_impl` on the CPU.
Status norm_quant_cuda(const NormAttributes& attrs, TensorView& output,
                       std::span<const TensorView> inputs, cudaStream_t stream)
{
    const auto& X = inputs[0];

    // add_to would mean accumulating into a pre-existing quantized output.
    if (attrs.add_to) {
        return Status::unsupported;
    }
    if (!X.is_quantized()) {
        return Status::invalid_argument;
    }

    const auto& x_qp = X.quant_params();
    if (x_qp.granularity != QuantGranularity::PerTensor &&
        x_qp.granularity != QuantGranularity::PerToken) {
        return Status::unsupported;
    }
    const int64_t rank = X.rank();
    const int64_t ax = attrs.axis < 0 ? attrs.axis + rank : attrs.axis;
    if (ax != rank - 1 || is_channel_last(X.layout())) {
        return Status::unsupported;
    }
    if (attrs.type != NormType::LayerNorm && attrs.type != NormType::RMSNorm &&
        attrs.type != NormType::L2Norm) {
        return Status::unsupported;
    }

    const int64_t n = X.shape(rank - 1);
    int64_t rows = 1;
    for (int64_t d = 0; d < rank - 1; ++d) {
        rows *= X.shape(d);
    }
    if (rows == 0 || n == 0) {
        return Status::ok;
    }
    if (x_qp.granularity == QuantGranularity::PerToken &&
        (x_qp.scale_data == nullptr || x_qp.num_scales < rows)) {
        return Status::invalid_argument;
    }

    const DataType y_dtype = output.data_type();
    const bool y_int = y_dtype == DataType::s8 || y_dtype == DataType::u8;
    if (!y_int && y_dtype != DataType::f32 && y_dtype != DataType::f16 &&
        y_dtype != DataType::bf16) {
        return Status::unsupported;
    }
    if (y_int) {
        if (!output.is_quantized()) {
            return Status::invalid_argument;
        }
        const auto& y_qp = output.quant_params();
        if (y_qp.granularity != QuantGranularity::PerTensor &&
            y_qp.granularity != QuantGranularity::PerToken) {
            return Status::unsupported;
        }
        if (y_qp.granularity == QuantGranularity::PerToken &&
            (y_qp.scale_data == nullptr || y_qp.num_scales < rows)) {
            return Status::invalid_argument;
        }
    }
    if (inputs.size() >= 2 && !inputs[1].is_empty() && inputs[1].data_type() != DataType::f32) {
        return Status::invalid_argument;
    }
    if (inputs.size() >= 3 && !inputs[2].is_empty() && inputs[2].data_type() != DataType::f32) {
        return Status::invalid_argument;
    }

    qelem::Stage in_scale_s, in_zp_s, out_scale_s, out_zp_s;
    DeviceScratch ep_scale_s, ep_zp_s;
    NormEpilogue ep;
    qelem::ParamRef qin, qout;
    Status st = stage_norm_epilogue(attrs.epilogue, stream, ep_scale_s, ep_zp_s, ep);
    if (is_ok(st)) {
        st = qelem::stage_qparams(x_qp, rows, stream, in_scale_s, in_zp_s, qin);
    }
    if (is_ok(st)) {
        // A float destination has no output parameters to read.
        st = y_int ? qelem::stage_qparams(output.quant_params(), rows, stream, out_scale_s,
                                          out_zp_s, qout)
                   : Status::ok;
    }
    if (is_ok(st)) {
        if (X.data_type() == DataType::s8) {
            st = norm_quant_in<int8_t>(attrs, output, inputs, qin, qout, ep, stream);
        } else {
            st = norm_quant_in<uint8_t>(attrs, output, inputs, qin, qout, ep, stream);
        }
    }
    in_scale_s.release(stream);
    in_zp_s.release(stream);
    out_scale_s.release(stream);
    out_zp_s.release(stream);
    ep_scale_s.release(stream);
    ep_zp_s.release(stream);
    return st;
}

} // anonymous namespace

// ============================================================
// Entry point
// ============================================================

Status norm_cuda(const NormAttributes& attrs, TensorView& output,
                 std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const auto& x = inputs[0];
    const auto stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    if (is_quantized_dtype(x.data_type())) {
        if (x.data_type() != DataType::s8 && x.data_type() != DataType::u8) {
            return Status::unsupported;
        }
        return norm_quant_cuda(attrs, output, inputs, stream);
    }

    return dispatch_float_dtype(x.data_type(), [&](auto tag) {
        return norm_entry<typename decltype(tag)::type>(attrs, output, inputs, stream);
    });
}

} // namespace nnops::backend::cuda
