/// @file deformable_conv2d.cpp
/// @brief CPU DeformableConv2D (DCN v1/v2) on NHWC activations, f32/f16.
///
/// Follows Conv2D's implicit-GEMM route: per K block the deformed activation
/// block A [M][kb] is gathered by bilinear sampling (channels are contiguous in
/// NHWC; each out-of-image corner contributes zero), and the multiply runs on
/// the shared MatMul micro-kernels (`tile_mma_direct`): B is the group's weight
/// matrix read in place (rows `ldb` apart — the raw HWIO's full-OC row or the
/// prepacked per-group dense row), A is row-major through lda, and the M side
/// is walked by the arch's MR cascade with the packed-B panels' 16-wide N
/// blocks, FMA prefetch and partial-panel staging.
///
/// Work is split into row tiles of M output pixels for one (batch, conv group);
/// K is blocked in 256 (f32) / 128 (f16) columns so the A tile stays small and
/// consecutive K blocks accumulate into the per-task C tile [M][OC/G]. The
/// first K block overwrites C (zero_mode), later blocks accumulate; a 24-pixel
/// tile gives four MR=6 panels per weight block, and wide thread teams take
/// 8-pixel tiles to keep enough tasks in flight. Write-back applies bias,
/// epilogue and add_to/residual_pre_activation in f32 lanes.
///
/// Scratch per live task is C (M*OC/G) + A (M*kb) + stage (nr*kb when OC/G is
/// not a multiple of the panel width), all in the compute element type.
/// Output pixels are independent and keep the same k order, so parallel/serial
/// and raw/prepacked runs are bit-identical.

#include "nnops/ops/deformable_conv2d.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/detail/padding.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "simd_kernel/simd_epilogue.hpp"
#include "backend/cpu/matmul/matmul_helper.h"
#include "common/dtype_dispatch.hpp"
#include "common/scratch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

namespace nnops::backend::cpu {

namespace {

using namespace nnops::simd;

template <typename T>
inline void zero_t_seg(T* p, int64_t len)
{
    int64_t k = 0;
    for (; k + 8 <= len; k += 8) {
        v_store_f32(p + k, v_zero_f32x8());
    }
    for (; k < len; ++k) {
        s_store(&p[k], 0.0f);
    }
}

/// Floor to int64 with the floored float value out, using a truncating cast
/// plus a one-step correction (most coordinates are non-negative, so the
/// correction branch is rarely taken) instead of a libm floor call.
inline int64_t floor_f32(float v, float& fv) noexcept
{
    int64_t i = static_cast<int64_t>(v);
    float fi = static_cast<float>(i);
    if (fi > v) {
        fi -= 1.0f;
        --i;
    }
    fv = fi;
    return i;
}

/// Sample the deformed activation columns for flat-K range [k0, k1) of one
/// output pixel into @p out (length k1 - k0). The flat K order is
/// tap-major, channel-minor (k = tap * ICG + icl).
template <typename T>
void sample_kblock(T* out, const T* x_img, const T* off_img, const T* mask_img,
                   int64_t oh, int64_t ow, int64_t IH, int64_t IW, int64_t IC,
                   int64_t ICG, int64_t KW, int64_t karea, int64_t IC_per_og,
                   int64_t x_row, int64_t off_h, int64_t off_w, int64_t mask_h,
                   int64_t mask_w, int64_t g_c0, int64_t k0, int64_t k1,
                   int64_t SH, int64_t SW, int64_t DH, int64_t DW, int64_t PH, int64_t PW,
                   bool has_mask)
{
    const int64_t t_first = k0 / ICG;
    const int64_t t_last = (k1 - 1) / ICG;
    const T* off_p = off_img + oh * off_h + ow * off_w;
    const T* mask_p = has_mask ? mask_img + oh * mask_h + ow * mask_w : nullptr;
    const float oy0 = static_cast<float>(oh * SH - PH);
    const float ox0 = static_cast<float>(ow * SW - PW);
    const float dhf = static_cast<float>(DH);
    const float dwf = static_cast<float>(DW);
    int64_t kh = t_first / KW;
    int64_t kw = t_first % KW;

    for (int64_t t = t_first; t <= t_last; ++t, ++kw) {
        if (kw == KW) {
            kw = 0;
            ++kh;
        }
        const float base_y = oy0 + static_cast<float>(kh) * dhf;
        const float base_x = ox0 + static_cast<float>(kw) * dwf;

        const int64_t tap_base = t * ICG;
        const int64_t local_k0 = std::max(k0, tap_base);
        const int64_t local_k1 = std::min(k1, tap_base + ICG);
        const int64_t icl_lo = local_k0 - tap_base;
        const int64_t icl_hi = local_k1 - tap_base;
        const int64_t glob_lo = g_c0 + icl_lo;
        const int64_t glob_hi = g_c0 + icl_hi;
        const int64_t og_first = glob_lo / IC_per_og;
        const int64_t og_last = (glob_hi - 1) / IC_per_og;

        for (int64_t og = og_first; og <= og_last; ++og) {
            const int64_t lo = std::max(glob_lo, og * IC_per_og);
            const int64_t hi = std::min(glob_hi, (og + 1) * IC_per_og);
            const int64_t seg_len = hi - lo;
            T* seg_out = out + (tap_base + (lo - g_c0) - k0);

            const int64_t ch = og * karea + t;
            const float dy = s_load(&off_p[ch * 2]);
            const float dx = s_load(&off_p[ch * 2 + 1]);
            const float mask_v = has_mask ? s_load(&mask_p[ch]) : 1.0f;
            const float yf = base_y + dy;
            const float xf = base_x + dx;

            if (!(yf >= -1.0e8f && yf <= 1.0e8f && xf >= -1.0e8f && xf <= 1.0e8f) ||
                mask_v == 0.0f) {
                zero_t_seg<T>(seg_out, seg_len);
                continue;
            }

            float fy;
            float fx;
            const int64_t y0 = floor_f32(yf, fy);
            const int64_t x0 = floor_f32(xf, fx);
            const int64_t y1 = y0 + 1;
            const int64_t x1 = x0 + 1;
            const float ly = yf - fy;
            const float lx = xf - fx;
            const float hy = 1.0f - ly;
            const float hx = 1.0f - lx;
            const bool v00 = y0 >= 0 && y0 < IH && x0 >= 0 && x0 < IW;
            const bool v01 = y0 >= 0 && y0 < IH && x1 >= 0 && x1 < IW;
            const bool v10 = y1 >= 0 && y1 < IH && x0 >= 0 && x0 < IW;
            const bool v11 = y1 >= 0 && y1 < IH && x1 >= 0 && x1 < IW;
            if (!(v00 || v01 || v10 || v11)) {
                zero_t_seg<T>(seg_out, seg_len);
                continue;
            }

            const float w00 = hy * hx * mask_v;
            const float w01 = hy * lx * mask_v;
            const float w10 = ly * hx * mask_v;
            const float w11 = ly * lx * mask_v;
            const v_f32x8 vw00 = v_set1_f32x8(w00);
            const v_f32x8 vw01 = v_set1_f32x8(w01);
            const v_f32x8 vw10 = v_set1_f32x8(w10);
            const v_f32x8 vw11 = v_set1_f32x8(w11);

            if (v00 && v01 && v10 && v11) {
                // Interior taps (the common case): all four corners live, so
                // the channel loop is branchless and two vector chunks run
                // interleaved to break the 4-FMA chain.
                const T* p00 = x_img + y0 * x_row + x0 * IC;
                const T* p01 = x_img + y0 * x_row + x1 * IC;
                const T* p10 = x_img + y1 * x_row + x0 * IC;
                const T* p11 = x_img + y1 * x_row + x1 * IC;
                auto tap1 = [&](int64_t c) {
                    const v_f32x8 r0 = v_fmadd(vw00, v_load_f32(p00 + c),
                                               v_mul(vw01, v_load_f32(p01 + c)));
                    const v_f32x8 r1 = v_fmadd(vw10, v_load_f32(p10 + c),
                                               v_mul(vw11, v_load_f32(p11 + c)));
                    return v_add(r0, r1);
                };
                int64_t k = 0;
                for (; k + 16 <= seg_len; k += 16) {
                    const v_f32x8 r0 = tap1(lo + k);
                    const v_f32x8 r1 = tap1(lo + k + 8);
                    v_store_f32(seg_out + k, r0);
                    v_store_f32(seg_out + k + 8, r1);
                }
                for (; k + 8 <= seg_len; k += 8) {
                    v_store_f32(seg_out + k, tap1(lo + k));
                }
                for (; k < seg_len; ++k) {
                    const int64_t c = lo + k;
                    const float a = w00 * s_load(&p00[c]) + w01 * s_load(&p01[c]);
                    const float b = w10 * s_load(&p10[c]) + w11 * s_load(&p11[c]);
                    s_store(&seg_out[k], a + b);
                }
                continue;
            }

            const T* p00 = v00 ? x_img + y0 * x_row + x0 * IC : nullptr;
            const T* p01 = v01 ? x_img + y0 * x_row + x1 * IC : nullptr;
            const T* p10 = v10 ? x_img + y1 * x_row + x0 * IC : nullptr;
            const T* p11 = v11 ? x_img + y1 * x_row + x1 * IC : nullptr;
            int64_t k = 0;
            for (; k + 8 <= seg_len; k += 8) {
                const int64_t c = lo + k;
                auto acc = v_zero_f32x8();
                if (v00) { acc = v_fmadd(vw00, v_load_f32(p00 + c), acc); }
                if (v01) { acc = v_fmadd(vw01, v_load_f32(p01 + c), acc); }
                if (v10) { acc = v_fmadd(vw10, v_load_f32(p10 + c), acc); }
                if (v11) { acc = v_fmadd(vw11, v_load_f32(p11 + c), acc); }
                v_store_f32(seg_out + k, acc);
            }
            for (; k < seg_len; ++k) {
                const int64_t c = lo + k;
                float val = 0.0f;
                if (v00) { val += w00 * s_load(&p00[c]); }
                if (v01) { val += w01 * s_load(&p01[c]); }
                if (v10) { val += w10 * s_load(&p10[c]); }
                if (v11) { val += w11 * s_load(&p11[c]); }
                s_store(&seg_out[k], val);
            }
        }
    }
}

template <typename T>
void deformable_conv2d_impl(const DeformableConv2DAttributes& attrs, TensorView& output,
                            std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto& X = inputs[0];
    const auto& W = inputs[1];
    const auto& off = inputs[2];
    const bool has_bias = !inputs[3].is_empty();
    const bool has_mask = !inputs[4].is_empty();

    const int64_t N = X.shape(0);
    const int64_t IH = X.shape(1);
    const int64_t IW = X.shape(2);
    const int64_t IC = X.shape(3);
    const int64_t OH = output.shape(1);
    const int64_t OW = output.shape(2);
    if (N == 0 || OH == 0 || OW == 0 || IC == 0) {
        return;
    }

    const int64_t G = attrs.groups;
    const int64_t OG = attrs.offset_groups;
    const bool packed_w = W.layout() == TensorLayout::PackedDeformHWIO;
    const int64_t KH = packed_w ? attrs.kernel_size[0] : W.shape(0);
    const int64_t KW = packed_w ? attrs.kernel_size[1] : W.shape(1);
    const int64_t karea = KH * KW;
    const int64_t ICG = packed_w ? W.shape(1) / karea : W.shape(2);
    const int64_t OC_per_group = packed_w ? W.shape(2) : W.shape(3) / G;
    const int64_t OC = packed_w ? G * OC_per_group : W.shape(3);
    if (OC == 0) {
        return;
    }
    const int64_t IC_per_og = IC / OG;
    const int64_t SH = attrs.stride[0];
    const int64_t SW = attrs.stride[1];
    const int64_t DH = attrs.dilation[0];
    const int64_t DW = attrs.dilation[1];
    const int64_t PH = pad_begin(attrs, 0);
    const int64_t PW = pad_begin(attrs, 1);
    const bool add_to = attrs.add_to;
    const bool pre_act = attrs.add_to && attrs.residual_pre_activation;
    const bool vec_epilogue = attrs.epilogue.quant == EpilogueQuantType::None;

    const T* x_ptr = X.ptr<T>();
    const T* w_ptr = W.ptr<T>();
    const T* off_ptr = off.ptr<T>();
    const T* bias_ptr = has_bias ? inputs[3].ptr<T>() : nullptr;
    const T* mask_ptr = has_mask ? inputs[4].ptr<T>() : nullptr;
    T* out_ptr = output.ptr<T>();

    const int64_t x_n = X.stride_elems(0);
    const int64_t x_row = X.row_stride_elems();
    const int64_t off_n = off.stride_elems(0);
    const int64_t off_h = off.stride_elems(1);
    const int64_t off_w = off.stride_elems(2);
    const int64_t mask_n = has_mask ? inputs[4].stride_elems(0) : 0;
    const int64_t mask_h = has_mask ? inputs[4].stride_elems(1) : 0;
    const int64_t mask_w = has_mask ? inputs[4].stride_elems(2) : 0;
    const int64_t out_n = output.stride_elems(0);
    const int64_t out_row = output.row_stride_elems();

    const int64_t K_total = karea * ICG;
    constexpr int64_t kChunkMax = std::is_same_v<T, float> ? 256 : 128;
    const int64_t chunk = std::min<int64_t>(kChunkMax, K_total);
    const int nr = nr_max_flt<T>();
    const int64_t task_m = ctx.cpu.worker_count() > 4 ? 8 : 24;
    const int64_t tiles_per_row = (OW + task_m - 1) / task_m;
    const int64_t tasks = N * G * OH * tiles_per_row;
    const int64_t c_elems = task_m * OC_per_group;
    const int64_t a_elems = task_m * chunk;
    const int64_t stage_elems = (OC_per_group % nr != 0) ? nr * chunk : 0;
    const int64_t task_elems = c_elems + a_elems + stage_elems;
    const int slots = ctx.cpu.thread_slot_count();
    const bool per_worker = slots > 0 && slots < tasks;

    ScratchArray<T> shared_scratch(ctx);
    ScratchArray<T> worker_scratch(ctx);
    if (!ctx.cpu.parallel_for) {
        if (!shared_scratch.reset(static_cast<size_t>(task_elems))) {
            return;
        }
    } else if (per_worker) {
        if (!worker_scratch.reset(static_cast<size_t>(slots * task_elems))) {
            return;
        }
    }

    ctx.cpu.run_with_work(output.numel() * K_total, kMinParallelMacsPerThread, 0, tasks,
                          [&](int64_t task) {
        const int64_t ow_tile = task % tiles_per_row;
        const int64_t rem = task / tiles_per_row;
        const int64_t oh = rem % OH;
        const int64_t tg = rem / OH;
        const int64_t g = tg % G;
        const int64_t n = tg / G;
        const int64_t ow0 = ow_tile * task_m;
        const int64_t m_valid = std::min<int64_t>(task_m, OW - ow0);

        T* scratch = nullptr;
        ScratchArray<T> task_scratch(ctx);
        if (!ctx.cpu.parallel_for) {
            scratch = shared_scratch.data();
        } else if (per_worker) {
            scratch = worker_scratch.data() +
                      static_cast<int64_t>(ctx.cpu.current_thread_id()) * task_elems;
        } else {
            if (!task_scratch.reset(static_cast<size_t>(task_elems))) {
                return;
            }
            scratch = task_scratch.data();
        }
        T* C = scratch;
        T* A = C + c_elems;
        T* stage = stage_elems > 0 ? A + a_elems : nullptr;

        const int64_t g_c0 = g * ICG;
        const T* x_img = x_ptr + n * x_n;
        const T* off_img = off_ptr + n * off_n;
        const T* mask_img = has_mask ? mask_ptr + n * mask_n : nullptr;
        T* out_img = out_ptr + n * out_n;
        const int64_t oc_base = g * OC_per_group;
        const T* w_group = packed_w ? (w_ptr + g * W.stride_elems(0)) : (w_ptr + oc_base);
        const int64_t w_ld = packed_w ? W.stride_elems(1) : OC;
        T* out_row_base = out_img + oh * out_row + ow0 * OC + oc_base;

        constexpr float kInf = std::numeric_limits<float>::infinity();
        for (int64_t k0 = 0; k0 < K_total; k0 += chunk) {
            const int64_t kb = std::min(chunk, K_total - k0);
            for (int64_t m = 0; m < m_valid; ++m) {
                sample_kblock<T>(A + m * chunk, x_img, off_img, mask_img, oh, ow0 + m, IH,
                                 IW, IC, ICG, KW, karea, IC_per_og, x_row, off_h, off_w,
                                 mask_h, mask_w, g_c0, k0, k0 + kb, SH, SW, DH, DW, PH, PW,
                                 has_mask);
            }
            tile_mma_direct(static_cast<int>(m_valid), static_cast<int>(OC_per_group),
                            static_cast<int>(kb), C, static_cast<int>(OC_per_group), A,
                            static_cast<int>(chunk), w_group + k0 * w_ld, w_ld, stage,
                            -kInf, kInf, /*zero_mode=*/k0 == 0);
        }

        auto store8 = [&](T* dst, int64_t oc, v_f32x8 acc) {
            if (vec_epilogue) {
                if (has_bias) {
                    acc = v_add(acc, v_load_f32(bias_ptr + oc));
                }
                if (add_to && pre_act) {
                    acc = v_add(acc, v_load_f32(dst));
                }
                acc = apply_epilogue_vec(attrs.epilogue, static_cast<const float*>(nullptr), acc);
                if (add_to && !pre_act) {
                    acc = v_add(acc, v_load_f32(dst));
                }
                v_store_f32(dst, acc);
            } else {
                float tmp[8];
                v_store(tmp, acc);
                for (int j = 0; j < 8; ++j) {
                    const int64_t ocj = oc + j;
                    float sum = tmp[j];
                    if (has_bias) {
                        sum += s_load(&bias_ptr[ocj]);
                    }
                    apply_epilogue_store<T>(&dst[j], sum, attrs.epilogue, ocj, add_to, pre_act);
                }
            }
        };

        auto store_scalar = [&](T* dst, int64_t oc, float sum) {
            if (has_bias) {
                sum += s_load(&bias_ptr[oc]);
            }
            apply_epilogue_store<T>(dst, sum, attrs.epilogue, oc, add_to, pre_act);
        };

        for (int64_t m = 0; m < m_valid; ++m) {
            const T* crow = C + m * OC_per_group;
            T* ob = out_row_base + m * OC;
            int64_t ocl = 0;
            for (; ocl + 8 <= OC_per_group; ocl += 8) {
                store8(ob + ocl, oc_base + ocl, v_load_f32(crow + ocl));
            }
            for (; ocl < OC_per_group; ++ocl) {
                store_scalar(ob + ocl, oc_base + ocl, s_load(&crow[ocl]));
            }
        }
    });
}

}  // namespace

Status deformable_conv2d_cpu(const DeformableConv2DAttributes& attrs, TensorView& output,
                             std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const DataType dt = inputs[0].data_type();
    if (dt == DataType::f32) {
        deformable_conv2d_impl<float>(attrs, output, inputs, ctx);
        return Status::ok;
    }
    if (dt == DataType::f16) {
        deformable_conv2d_impl<half>(attrs, output, inputs, ctx);
        return Status::ok;
    }
    return Status::unsupported;
}

}  // namespace nnops::backend::cpu
