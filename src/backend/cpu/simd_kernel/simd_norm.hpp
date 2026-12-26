#pragma once
/// @file simd_norm.hpp
/// @brief Row kernels shared by the normalization operators (BatchNorm,
/// LayerNorm, GroupNorm, RMSNorm, L2Norm).
///
/// Two shapes of work:
///  - Normalize from statistics: norm_reduce_sum_sq (the shared reduction,
///    re-exported) and one element-wise pass, either with a broadcast
///    scale/bias (norm_apply_affine_row, the GroupNorm shape) or with
///    mean/scale/bias terms gated at compile time by HasMean/HasScale/HasBias
///    (norm_apply_row, L2/RMS/Layer; scale/bias broadcast or per-element).
///  - BatchNorm's fused fmadd, one ns*x + nb per block with ns/nb pre-folding
///    scale/bias/mean/var (the non-spatial kernel folds them itself), written
///    per storage: a per-pixel channel vector or a per-element block.
///
/// Every writer folds `add_to` into the store, so a residual costs no extra
/// pass. The affine row kernels compute in f32 lanes for every storage dtype
/// (f16 widens once on load and rounds once on store), matching the CUDA
/// kernels and avoiding a convert round trip per vector op; the BatchNorm
/// non-spatial map does the same.

#include "nnops/detail/simd/simd.hpp"
#include "simd_reduce_primitive.hpp"
#include "simd_epilogue.hpp"

#include <cmath>
#include <type_traits>
#include <utility>

namespace nnops::kernel {

using namespace simd;

/// Re-export of row_reduce_sum_sq (simd_reduce_primitive.hpp).
template <typename T> inline std::pair<float, float> norm_reduce_sum_sq(const T* x, int64_t n)
{
    return row_reduce_sum_sq<T>(x, n);
}

/// The same reduction over a pre-added row: Σ(x+r) and Σ(x+r)². The residual
/// is added here rather than in a separate pass, so a fused `norm(x + r)` reads
/// both operands twice and writes one output instead of writing and re-reading
/// a sum tensor.
template <typename T>
inline std::pair<float, float> norm_reduce_sum_sq_add(const T* x, const T* r, int64_t n)
{
    constexpr int L = simd_lane_for<T>;
    int64_t i = 0;
    float sum = 0.0f;
    float sum_sq = 0.0f;
    if constexpr (std::is_same_v<T, half>) {
        // f16 storage, f32 accumulation: on x86 every f16 vector op is a
        // convert round trip, so the pair is widened once here.
        v_f32x8 v_sum = v_set1_f32x8(0.0f);
        v_f32x8 v_sq = v_set1_f32x8(0.0f);
        for (; i + L <= n; i += L) {
            const v_f32x8 v =
                v_add(v_cvt_f16_to_f32(v_load(x + i)), v_cvt_f16_to_f32(v_load(r + i)));
            v_sum = v_add(v_sum, v);
            v_sq = v_fmadd(v, v, v_sq);
        }
        sum = v_reduce_sum(v_sum);
        sum_sq = v_reduce_sum(v_sq);
    } else {
        v_f32x8 v_sum = v_set1_f32x8(0.0f);
        v_f32x8 v_sq = v_set1_f32x8(0.0f);
        for (; i + L <= n; i += L) {
            const v_f32x8 v = v_add(v_load(x + i), v_load(r + i));
            v_sum = v_add(v_sum, v);
            v_sq = v_fmadd(v, v, v_sq);
        }
        sum = v_reduce_sum(v_sum);
        sum_sq = v_reduce_sum(v_sq);
    }
    for (; i < n; ++i) {
        const float v = s_load(&x[i]) + s_load(&r[i]);
        sum += v;
        sum_sq += v * v;
    }
    return {sum, sum_sq};
}

/// (x - mean) * inv_std * scale + bias with broadcast scale/bias — GroupNorm,
/// where a row within a channel shares one scale/bias pair.
template <typename T>
inline void norm_apply_affine_row(const T* x, T* y, int64_t n, float mean, float inv_std,
                                  float scale_val, float bias_val, bool add_to)
{
    constexpr int L = simd_lane_for<T>;
    int64_t i = 0;

    const auto v_mean = v_set1(x, mean);
    const auto v_inv_std = v_set1(x, inv_std);
    const auto v_scale = v_set1(x, scale_val);
    const auto v_bias = v_set1(x, bias_val);

    for (; i + L <= n; i += L) {
        auto xv = v_load(x + i);
        auto rv = v_fmadd(v_mul(v_sub(xv, v_mean), v_inv_std), v_scale, v_bias);
        v_store_add(y + i, rv, add_to);
    }
    for (; i < n; ++i) {
        float xv = s_load(&x[i]);
        float rv = (xv - mean) * inv_std * scale_val + bias_val;
        s_store_add(&y[i], rv, add_to);
    }
}

/// The post step a row kernel applies to the finished value before its store.
/// Identity for the plain forms; RMSNormGated passes one that multiplies by
/// act(gate), which folds the gate into the same pass that writes the row.
struct IdentityPost {
    static constexpr bool kVectorPost = true;
    template <class V> V vec(const V& v, int64_t) const noexcept { return v; }
    float scalar(float v, int64_t) const noexcept { return v; }
};

/// norm_apply_row over the pre-added row (x + r) — the write side of the fused
/// `norm(x + r)`. `post` runs after the norm's scale/bias and before the store.
template <typename T, bool HasMean, bool HasScale, bool HasBias, bool ScaleOnePlus = false,
          class Post = IdentityPost>
inline void norm_apply_row_add(const T* x, const T* r, T* y, int64_t n, float mean_val,
                               float inv_std, const T* scale, const T* bias, bool scale_is_scalar,
                               bool add_to, Post post = Post{})
{
    constexpr int L = simd_lane_for<T>;
    int64_t i = 0;

    // The row arithmetic stays in f32 lanes for every storage dtype: for f16 a
    // f16 vector operation widens and narrows per step, so the affine chain
    // paid several convert round trips per vector. Widening the loads once and
    // rounding once on the store is both faster and closer to the f32
    // reference (CUDA computes in f32 too).
    const auto v_mean = v_set1_f32x8(mean_val);
    const auto v_inv_std = v_set1_f32x8(inv_std);
    const auto v_one = v_set1_f32x8(1.0f);

    if constexpr (Post::kVectorPost) {
        for (; i + L <= n; i += L) {
            auto rv = v_add(v_load_f32(x + i), v_load_f32(r + i));
            if constexpr (HasMean) {
                rv = v_sub(rv, v_mean);
            }
            rv = v_mul(rv, v_inv_std);
            if constexpr (HasScale) {
                // A scalar scale is one element of storage: broadcast it instead
                // of loading a full lane from past the end of the buffer.
                auto vs = scale_is_scalar ? v_set1_f32x8(s_load(scale))
                                          : v_load_f32(scale + i);
                if constexpr (ScaleOnePlus) {
                    vs = v_add(vs, v_one);
                }
                rv = v_mul(rv, vs);
            }
            if constexpr (HasBias) {
                auto vb = scale_is_scalar ? v_set1_f32x8(s_load(bias))
                                          : v_load_f32(bias + i);
                rv = v_add(rv, vb);
            }
            const auto out = post.vec(rv, i);
            if (add_to) {
                v_store_f32(y + i, v_add(v_load_f32(y + i), out));
            } else {
                v_store_f32(y + i, out);
            }
        }
    }
    for (; i < n; ++i) {
        float rv = s_load(&x[i]) + s_load(&r[i]);
        if constexpr (HasMean) {
            rv -= mean_val;
        }
        rv *= inv_std;
        if constexpr (HasScale) {
            int64_t s_idx = scale_is_scalar ? 0 : i;
            rv *= s_load(&scale[s_idx]) + (ScaleOnePlus ? 1.0f : 0.0f);
        }
        if constexpr (HasBias) {
            int64_t b_idx = scale_is_scalar ? 0 : i;
            rv += s_load(&bias[b_idx]);
        }
        s_store_add(&y[i], post.scalar(rv, i), add_to);
    }
}

/// ((x - mean?) * inv_std) * scale? + bias? — the HasMean/HasScale/HasBias
/// bools compile out the missing terms. ScaleOnePlus makes the stored weight
/// 1-centered: the effective scale is (1 + w), as Gemma's zero-centered norms
/// and Qwen3-Next/4's need. Folding the +1 in here keeps it out of the stored
/// weight, which in bf16 would otherwise lose the small-|w| correction.
template <typename T, bool HasMean, bool HasScale, bool HasBias, bool ScaleOnePlus = false,
          class Post = IdentityPost>
inline void norm_apply_row(const T* x, T* y, int64_t n, float mean_val, float inv_std,
                           const T* scale, const T* bias, bool scale_is_scalar, bool add_to,
                           Post post = Post{})
{
    constexpr int L = simd_lane_for<T>;
    int64_t i = 0;

    // f32 lanes for every storage dtype (the f16 twin of the affine chain
    // widened and narrowed on every vector op; see norm_apply_row_add).
    const auto v_mean = v_set1_f32x8(mean_val);
    const auto v_inv_std = v_set1_f32x8(inv_std);
    const auto v_one = v_set1_f32x8(1.0f);

    if constexpr (Post::kVectorPost) {
        for (; i + L <= n; i += L) {
            auto rv = v_load_f32(x + i);
            if constexpr (HasMean) {
                rv = v_sub(rv, v_mean);
            }
            rv = v_mul(rv, v_inv_std);
            if constexpr (HasScale) {
                // A scalar scale is one element of storage: broadcast it instead
                // of loading a full lane from past the end of the buffer.
                auto vs = scale_is_scalar ? v_set1_f32x8(s_load(scale))
                                          : v_load_f32(scale + i);
                if constexpr (ScaleOnePlus) {
                    vs = v_add(vs, v_one);
                }
                rv = v_mul(rv, vs);
            }
            if constexpr (HasBias) {
                auto vb = scale_is_scalar ? v_set1_f32x8(s_load(bias))
                                          : v_load_f32(bias + i);
                rv = v_add(rv, vb);
            }
            const auto out = post.vec(rv, i);
            if (add_to) {
                v_store_f32(y + i, v_add(v_load_f32(y + i), out));
            } else {
                v_store_f32(y + i, out);
            }
        }
    }
    for (; i < n; ++i) {
        float xv = s_load(&x[i]);
        float rv = xv;
        if constexpr (HasMean) {
            rv -= mean_val;
        }
        rv *= inv_std;
        if constexpr (HasScale) {
            int64_t s_idx = scale_is_scalar ? 0 : i;
            rv *= s_load(&scale[s_idx]) + (ScaleOnePlus ? 1.0f : 0.0f);
        }
        if constexpr (HasBias) {
            int64_t b_idx = scale_is_scalar ? 0 : i;
            rv += s_load(&bias[b_idx]);
        }
        s_store_add(&y[i], post.scalar(rv, i), add_to);
    }
}

/// Runtime dispatch over ScaleOnePlus for norm_apply_row, so the operators keep
/// one call per (HasMean, HasScale, HasBias) shape.
template <typename T, bool HasMean, bool HasScale, bool HasBias>
inline void norm_apply_row_dispatch(const T* x, T* y, int64_t n, float mean_val, float inv_std,
                                    const T* scale, const T* bias, bool scale_is_scalar,
                                    bool add_to, bool one_plus_weight)
{
    if constexpr (HasScale) {
        if (one_plus_weight) {
            norm_apply_row<T, HasMean, HasScale, HasBias, true>(x, y, n, mean_val, inv_std, scale,
                                                                bias, scale_is_scalar, add_to);
            return;
        }
    }
    norm_apply_row<T, HasMean, HasScale, HasBias, false>(x, y, n, mean_val, inv_std, scale, bias,
                                                         scale_is_scalar, add_to);
}

/// Runtime dispatch over ScaleOnePlus for norm_apply_row_add.
template <typename T, bool HasMean, bool HasScale, bool HasBias>
inline void norm_apply_row_add_dispatch(const T* x, const T* r, T* y, int64_t n, float mean_val,
                                        float inv_std, const T* scale, const T* bias,
                                        bool scale_is_scalar, bool add_to, bool one_plus_weight)
{
    if constexpr (HasScale) {
        if (one_plus_weight) {
            norm_apply_row_add<T, HasMean, HasScale, HasBias, true>(
                x, r, y, n, mean_val, inv_std, scale, bias, scale_is_scalar, add_to);
            return;
        }
    }
    norm_apply_row_add<T, HasMean, HasScale, HasBias, false>(x, r, y, n, mean_val, inv_std, scale,
                                                             bias, scale_is_scalar, add_to);
}

/// ScaleOnePlus dispatch with a post step (the gated forms).
template <typename T, bool HasMean, bool HasScale, bool HasBias, class Post>
inline void norm_apply_row_post_dispatch(const T* x, T* y, int64_t n, float mean_val, float inv_std,
                                         const T* scale, const T* bias, bool scale_is_scalar,
                                         bool add_to, bool one_plus_weight, Post post)
{
    if constexpr (HasScale) {
        if (one_plus_weight) {
            norm_apply_row<T, HasMean, HasScale, HasBias, true>(
                x, y, n, mean_val, inv_std, scale, bias, scale_is_scalar, add_to, post);
            return;
        }
    }
    norm_apply_row<T, HasMean, HasScale, HasBias, false>(x, y, n, mean_val, inv_std, scale, bias,
                                                         scale_is_scalar, add_to, post);
}

template <typename T, bool HasMean, bool HasScale, bool HasBias, class Post>
inline void norm_apply_row_add_post_dispatch(const T* x, const T* r, T* y, int64_t n,
                                             float mean_val, float inv_std, const T* scale,
                                             const T* bias, bool scale_is_scalar, bool add_to,
                                             bool one_plus_weight, Post post)
{
    if constexpr (HasScale) {
        if (one_plus_weight) {
            norm_apply_row_add<T, HasMean, HasScale, HasBias, true>(
                x, r, y, n, mean_val, inv_std, scale, bias, scale_is_scalar, add_to, post);
            return;
        }
    }
    norm_apply_row_add<T, HasMean, HasScale, HasBias, false>(x, r, y, n, mean_val, inv_std, scale,
                                                             bias, scale_is_scalar, add_to, post);
}

/// Non-spatial mode: full per-element scale/bias/mean/var arrays.
template <typename T>
inline void batch_norm_process_nonspatial_block(const T* x, T* y, const T* scale, const T* bias,
                                                const T* mean, const T* var, int64_t i_begin,
                                                int64_t i_end, float epsilon, bool add_to,
                                                const Epilogue& ep = Epilogue{},
                                                int64_t channel_mod = 0)
{
    constexpr int L = simd_lane_for<T>;
    int64_t i = i_begin;
    const auto eps8 = v_set1_f32x8(epsilon);
    const auto one8 = v_set1_f32x8(1.0f);
    const bool has_epi = epilogue_is_active(ep);
    const auto channel_at = [&](int64_t idx) {
        return channel_mod > 0 ? (idx % channel_mod) : idx;
    };

    // The quantization stage is indexed by channel; the vector epilogue only
    // covers the fp stages (round trip, clip, activation), so a quantizing
    // epilogue takes the scalar lane path.
    if (ep.quant != EpilogueQuantType::None) {
        for (; i < i_end; ++i) {
            float inv_std_val = 1.0f / std::sqrt(s_load(&var[i]) + epsilon);
            float ns = inv_std_val * s_load(&scale[i]);
            float nb_val = s_load(&bias[i]) - s_load(&mean[i]) * ns;
            float rv = nnops::apply_epilogue(ep, s_load(&x[i]) * ns + nb_val, channel_at(i));
            s_store_add(&y[i], rv, add_to);
        }
        return;
    }

    for (; i + 4 * L <= i_end; i += 4 * L) {
        for (int k = 0; k < 4; ++k) {
            int64_t off = i + k * L;
            auto xv = v_load_f32(x + off);
            auto sv = v_load_f32(scale + off);
            auto bv = v_load_f32(bias + off);
            auto mv = v_load_f32(mean + off);
            auto vv = v_load_f32(var + off);
            auto inv = v_div(one8, v_sqrt(v_add(vv, eps8)));
            auto ns = v_mul(inv, sv);
            auto nb = v_sub(bv, v_mul(mv, ns));
            auto rv = v_fmadd(ns, xv, nb);
            if (has_epi) {
                rv = backend::cpu::apply_epilogue_vec<float>(
                    ep, static_cast<const float*>(nullptr), rv);
            }
            if (add_to) {
                v_store_f32(y + off, v_add(v_load_f32(y + off), rv));
            } else {
                v_store_f32(y + off, rv);
            }
        }
    }
    for (; i + L <= i_end; i += L) {
        const auto x8 = v_load_f32(x + i);
        const auto s8 = v_load_f32(scale + i);
        const auto b8 = v_load_f32(bias + i);
        const auto m8 = v_load_f32(mean + i);
        const auto v8 = v_load_f32(var + i);
        const auto inv_std = v_div(one8, v_sqrt(v_add(v8, eps8)));
        const auto ns = v_mul(inv_std, s8);
        const auto nb = v_sub(b8, v_mul(m8, ns));
        auto rv = v_fmadd(ns, x8, nb);
        if (has_epi) {
            rv = backend::cpu::apply_epilogue_vec<float>(
                ep, static_cast<const float*>(nullptr), rv);
        }
        if (add_to) {
            v_store_f32(y + i, v_add(v_load_f32(y + i), rv));
        } else {
            v_store_f32(y + i, rv);
        }
    }
    for (; i < i_end; ++i) {
        float inv_std_val = 1.0f / std::sqrt(s_load(&var[i]) + epsilon);
        float ns = inv_std_val * s_load(&scale[i]);
        float nb_val = s_load(&bias[i]) - s_load(&mean[i]) * ns;
        float rv = s_load(&x[i]) * ns + nb_val;
        if (has_epi) {
            rv = nnops::apply_epilogue(ep, rv, channel_at(i));
        }
        s_store_add(&y[i], rv, add_to);
    }
}

} // namespace nnops::kernel
