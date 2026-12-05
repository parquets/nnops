/// @file resize_ref.cpp
/// @brief Naive CPU reference for 2D/3D resize, in dense order.
///
/// One template covers f32 and f16: arithmetic is fp32, and the dtype-specific
/// load/store goes through s_load/s_store. Nearest reads a single tap; linear
/// interpolates bilinearly (2D) or trilinearly (3D); cubic is the 2D bicubic
/// with four clamped taps per axis.
///
/// A crop (crop_end[d] > 0 on axis d) only narrows the read window: physical
/// strides stay on the raw dims, so the window start is folded into one flat
/// element offset. add_to accumulates into the output. One task per (sample,
/// channel), so a batch of 1 still fills the pool.

#include "nnops/ops/resize.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/core/parallel_for.hpp"
#include "nnops/detail/simd/simd.hpp"

#include <cmath>
#include <algorithm>

namespace nnops::backend::cpu::reference {

using nnops::simd::s_load;
using nnops::simd::s_store;

namespace {

inline int64_t clamp_idx(int64_t idx, int64_t src_size) {
    return std::max<int64_t>(0, std::min(idx, src_size - 1));
}

/// Keys cubic kernel; the four taps are base-1 .. base+2 and each index clamps
/// to the image edge.
inline float cubic_weight(float x, float a) {
    const float ax = std::fabs(x);
    if (ax <= 1.0f) {
        return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
    }
    if (ax < 2.0f) {
        return ((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a;
    }
    return 0.0f;
}

inline void cubic_taps(float src, int64_t src_size, float a,
                       int64_t idx[4], float w[4]) {
    const int64_t base = static_cast<int64_t>(std::floor(src));
    const float   frac = src - static_cast<float>(base);
    for (int j = 0; j < 4; ++j) {
        idx[j] = clamp_idx(base + j - 1, src_size);
    }
    w[0] = cubic_weight(frac + 1.0f, a);
    w[1] = cubic_weight(frac, a);
    w[2] = cubic_weight(1.0f - frac, a);
    w[3] = cubic_weight(2.0f - frac, a);
}

inline float compute_src_coord(int64_t dst_idx, int64_t src_size, int64_t dst_size,
                               CoordinateTransformMode mode) {
    if (dst_size == src_size) {
        return static_cast<float>(dst_idx);
    }
    switch (mode) {
    case CoordinateTransformMode::HalfPixel: {
        float scale = static_cast<float>(src_size) / static_cast<float>(dst_size);
        return (static_cast<float>(dst_idx) + 0.5f) * scale - 0.5f;
    }
    case CoordinateTransformMode::AlignCorners: {
        if (dst_size <= 1) { return 0.0f; }
        return static_cast<float>(dst_idx) *
               static_cast<float>(src_size - 1) /
               static_cast<float>(dst_size - 1);
    }
    case CoordinateTransformMode::Asymmetric:
    default: {
        float scale = static_cast<float>(src_size) / static_cast<float>(dst_size);
        return static_cast<float>(dst_idx) * scale;
    }
    }
}

}  // namespace

template <typename T>
void resize_impl_ref(const ResizeAttributes& attrs,
                     TensorView& output,
                     std::span<const TensorView> inputs,
                     const ComputeContext& ctx)
{
    const auto& input = inputs[0];
    const int64_t rank = input.rank();
    const int64_t srank = ResizeAttributes::spatial_rank(rank);  // 2 or 3

    const int64_t N = input.shape(0);
    const int64_t C = input.shape(1);

    const int64_t raw_ID = (srank == 3) ? input.shape(2) : 1;
    const int64_t raw_IH = input.shape(srank);
    const int64_t raw_IW = input.shape(srank + 1);

    const bool has_crop = attrs.has_crop();

    int64_t eff_ID = raw_ID, eff_IH = raw_IH, eff_IW = raw_IW;
    int64_t crop_off = 0;  // flat element offset into the channel

    if (has_crop) {
        if (srank == 3 && attrs.crop_end[0] > 0) {
            NNOPS_ASSERT(attrs.crop_start[0] >= 0 && attrs.crop_start[0] < raw_ID);
            NNOPS_ASSERT(attrs.crop_end[0] > attrs.crop_start[0] && attrs.crop_end[0] <= raw_ID);
            eff_ID = attrs.crop_end[0] - attrs.crop_start[0];
            crop_off += attrs.crop_start[0] * raw_IH * input.row_stride_elems();
        }
        if (attrs.crop_end[1] > 0) {
            NNOPS_ASSERT(attrs.crop_start[1] >= 0 && attrs.crop_start[1] < raw_IH);
            NNOPS_ASSERT(attrs.crop_end[1] > attrs.crop_start[1] && attrs.crop_end[1] <= raw_IH);
            eff_IH = attrs.crop_end[1] - attrs.crop_start[1];
            crop_off += attrs.crop_start[1] * input.row_stride_elems();
        }
        if (attrs.crop_end[2] > 0) {
            NNOPS_ASSERT(attrs.crop_start[2] >= 0 && attrs.crop_start[2] < raw_IW);
            NNOPS_ASSERT(attrs.crop_end[2] > attrs.crop_start[2] && attrs.crop_end[2] <= raw_IW);
            eff_IW = attrs.crop_end[2] - attrs.crop_start[2];
            crop_off += attrs.crop_start[2];
        }
    }

    const int64_t OD = (srank == 3) ? output.shape(2) : 1;
    const int64_t OH = output.shape(srank);
    const int64_t OW = output.shape(srank + 1);

    const auto* in_ptr  = input.ptr<T>();
    auto* out_ptr = output.ptr<T>();

    const int64_t in_row_stride  = input.row_stride_elems();
    const int64_t in_d_stride    = raw_IH * in_row_stride;
    const int64_t in_ch_stride   = raw_ID * in_d_stride;
    const int64_t out_row_stride = output.row_stride_elems();
    const int64_t out_d_stride   = OH * out_row_stride;
    const int64_t out_ch_stride  = OD * out_d_stride;

    const auto coord_mode = attrs.coord_mode;
    const auto mode = attrs.mode;
    const bool add_to = attrs.add_to;

    const auto compute_channel = [&](int64_t n, int64_t c) {
        const T* in_ch  = in_ptr + n * C * in_ch_stride + c * in_ch_stride + crop_off;
        T* out_ch = out_ptr + n * C * out_ch_stride + c * out_ch_stride;

        for (int64_t od = 0; od < OD; ++od) {
            for (int64_t oh = 0; oh < OH; ++oh) {
                for (int64_t ow = 0; ow < OW; ++ow) {
                    float result;

                    if (mode == ResizeMode::Nearest) {
                        if (srank == 3) {
                            float src_d = compute_src_coord(od, eff_ID, OD, coord_mode);
                            float src_h = compute_src_coord(oh, eff_IH, OH, coord_mode);
                            float src_w = compute_src_coord(ow, eff_IW, OW, coord_mode);
                            int64_t id = clamp_idx(
                                resize_nearest_index(src_d, attrs.nearest_mode), eff_ID);
                            int64_t ih = clamp_idx(
                                resize_nearest_index(src_h, attrs.nearest_mode), eff_IH);
                            int64_t iw = clamp_idx(
                                resize_nearest_index(src_w, attrs.nearest_mode), eff_IW);
                            result = s_load(&in_ch[id * in_d_stride + ih * in_row_stride + iw]);
                        } else {
                            float src_h = compute_src_coord(oh, eff_IH, OH, coord_mode);
                            float src_w = compute_src_coord(ow, eff_IW, OW, coord_mode);
                            int64_t ih = clamp_idx(
                                resize_nearest_index(src_h, attrs.nearest_mode), eff_IH);
                            int64_t iw = clamp_idx(
                                resize_nearest_index(src_w, attrs.nearest_mode), eff_IW);
                            result = s_load(&in_ch[ih * in_row_stride + iw]);
                        }
                    } else if (mode == ResizeMode::Cubic) {
                        NNOPS_ASSERT(srank == 2);
                        const float src_h = compute_src_coord(oh, eff_IH, OH, coord_mode);
                        const float src_w = compute_src_coord(ow, eff_IW, OW, coord_mode);

                        int64_t yi[4], xi[4];
                        float   yw[4], xw[4];
                        cubic_taps(src_h, eff_IH, attrs.cubic_coeff_a, yi, yw);
                        cubic_taps(src_w, eff_IW, attrs.cubic_coeff_a, xi, xw);

                        float sum = 0.0f;
                        for (int j = 0; j < 4; ++j) {
                            for (int k = 0; k < 4; ++k) {
                                sum += yw[j] * xw[k] *
                                       s_load(&in_ch[yi[j] * in_row_stride + xi[k]]);
                            }
                        }
                        result = sum;
                    } else {
                        if (srank == 3) {
                            float src_d = compute_src_coord(od, eff_ID, OD, coord_mode);
                            float src_h = compute_src_coord(oh, eff_IH, OH, coord_mode);
                            float src_w = compute_src_coord(ow, eff_IW, OW, coord_mode);

                            const int64_t zd = static_cast<int64_t>(std::floor(src_d));
                            const int64_t yh = static_cast<int64_t>(std::floor(src_h));
                            const int64_t xw = static_cast<int64_t>(std::floor(src_w));
                            int64_t z0 = clamp_idx(zd, eff_ID);
                            int64_t y0 = clamp_idx(yh, eff_IH);
                            int64_t x0 = clamp_idx(xw, eff_IW);
                            int64_t z1 = clamp_idx(zd + 1, eff_ID);
                            int64_t y1 = clamp_idx(yh + 1, eff_IH);
                            int64_t x1 = clamp_idx(xw + 1, eff_IW);

                            float wz = src_d - std::floor(src_d);
                            float wy = src_h - std::floor(src_h);
                            float wx = src_w - std::floor(src_w);
                            float wz0 = 1.0f - wz;
                            float wy0 = 1.0f - wy;
                            float wx0 = 1.0f - wx;

                            float v000 = s_load(&in_ch[z0 * in_d_stride + y0 * in_row_stride + x0]);
                            float v100 = s_load(&in_ch[z0 * in_d_stride + y0 * in_row_stride + x1]);
                            float v010 = s_load(&in_ch[z0 * in_d_stride + y1 * in_row_stride + x0]);
                            float v110 = s_load(&in_ch[z0 * in_d_stride + y1 * in_row_stride + x1]);
                            float v001 = s_load(&in_ch[z1 * in_d_stride + y0 * in_row_stride + x0]);
                            float v101 = s_load(&in_ch[z1 * in_d_stride + y0 * in_row_stride + x1]);
                            float v011 = s_load(&in_ch[z1 * in_d_stride + y1 * in_row_stride + x0]);
                            float v111 = s_load(&in_ch[z1 * in_d_stride + y1 * in_row_stride + x1]);

                            // Blend: 8 → 4 → 2 → 1
                            float r00 = wx0 * v000 + wx * v100;
                            float r01 = wx0 * v001 + wx * v101;
                            float r10 = wx0 * v010 + wx * v110;
                            float r11 = wx0 * v011 + wx * v111;
                            float r0 = wy0 * r00 + wy * r10;
                            float r1 = wy0 * r01 + wy * r11;
                            result = wz0 * r0 + wz * r1;
                        } else {
                            float src_h = compute_src_coord(oh, eff_IH, OH, coord_mode);
                            float src_w = compute_src_coord(ow, eff_IW, OW, coord_mode);

                            const int64_t yh = static_cast<int64_t>(std::floor(src_h));
                            const int64_t xw = static_cast<int64_t>(std::floor(src_w));
                            int64_t y0 = clamp_idx(yh, eff_IH);
                            int64_t x0 = clamp_idx(xw, eff_IW);
                            int64_t y1 = clamp_idx(yh + 1, eff_IH);
                            int64_t x1 = clamp_idx(xw + 1, eff_IW);

                            float wy = src_h - std::floor(src_h);
                            float wx = src_w - std::floor(src_w);
                            float wy0 = 1.0f - wy;
                            float wx0 = 1.0f - wx;

                            float v00 = s_load(&in_ch[y0 * in_row_stride + x0]);
                            float v10 = s_load(&in_ch[y0 * in_row_stride + x1]);
                            float v01 = s_load(&in_ch[y1 * in_row_stride + x0]);
                            float v11 = s_load(&in_ch[y1 * in_row_stride + x1]);

                            result = wy0 * (wx0 * v00 + wx * v10)
                                   + wy  * (wx0 * v01 + wx * v11);
                        }
                    }

                    const int64_t out_idx = od * out_d_stride + oh * out_row_stride + ow;
                    if (add_to) {
                        s_store(&out_ch[out_idx],
                                s_load(&out_ch[out_idx]) + result);
                    } else {
                        s_store(&out_ch[out_idx], result);
                    }
                }
            }
        }
    };

    const int64_t NC = N * C;
    ctx.cpu.run(0, NC,
            [&](int64_t tid) {
                int64_t n = tid / C;
                int64_t c = tid % C;
                compute_channel(n, c);
            });
}

void resize_ref(const ResizeAttributes& attrs,
                TensorView& output,
                std::span<const TensorView> inputs,
                const ComputeContext& ctx)
{
    const auto dtype = inputs[0].data_type();
    switch (dtype) {
    case DataType::f32:
        resize_impl_ref<float>(attrs, output, inputs, ctx);
        return;
    case DataType::f16:
        resize_impl_ref<half>(attrs, output, inputs, ctx);
        return;
    default:
        NNOPS_ASSERT(!"resize_ref: unsupported data type (only f32 and f16)");
    }
}

}  // namespace nnops::backend::cpu::reference
