/// @file pooling_ref.cpp
/// @brief Naive CPU reference for 2D/3D spatial pooling, in dense order.
///
/// f32 and f16 pool in fp32, loading and storing through the dtype-overloaded
/// s_load/s_store. s8/u8 dequantize on load, pool in float and requantize on
/// store, both with the scalar (PerTensor) params only.
///
/// The window walk mirrors the kernel: taps are spaced by the dilation, padding
/// is leading-only, and K_total stays the kernel volume (a dilated tap reads a
/// gap, it does not add taps).
///
/// Parallelism is over N*C tasks (sample x channel) rather than over samples,
/// so small-batch inference (N=1) still fills the thread pool.

#include "nnops/ops/pooling.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/core/parallel_for.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "nnops/detail/padding.hpp"

#include <cmath>
#include <algorithm>
#include <limits>
#include <cstdint>
#include <type_traits>

namespace nnops::backend::cpu::reference {

using nnops::simd::s_load;
using nnops::simd::s_store;

namespace {

/// Channel-first (n, c, d, h, w) -> flat offset; row_stride is the padded row pitch.
inline int64_t channel_first_offset(int64_t n, int64_t c,
                           int64_t d, int64_t h, int64_t w,
                           int64_t C, int64_t D, int64_t H,
                           int64_t row_stride) {
    return (((n * C + c) * D + d) * H + h) * row_stride + w;
}

/// Round-to-nearest-even and saturate, matching the arch `requantize_8`.
template <typename OutT>
inline OutT quantize_float(float val, float out_scale, float out_zero) {
    constexpr bool Q_U8 = std::is_same_v<OutT, uint8_t>;
    constexpr int32_t qmin = Q_U8 ? 0 : -128;
    constexpr int32_t qmax = Q_U8 ? 255 : 127;
    int32_t qi = static_cast<int32_t>(
        std::nearbyintf(val / out_scale + out_zero));
    qi = std::min(std::max(qi, qmin), qmax);
    return static_cast<OutT>(qi);
}

}  // namespace

template <typename T>
void pooling_impl_ref(const PoolingAttributes& attrs,
                      TensorView& output,
                      std::span<const TensorView> inputs,
                      const ComputeContext& ctx)
{
    const auto& input = inputs[0];
    const int64_t rank = input.rank();
    const int64_t srank = PoolingAttributes::spatial_rank(rank);  // 2 or 3

    const int64_t N = input.shape(0);
    const int64_t C = input.shape(1);

    const int64_t ID = (srank == 3) ? input.shape(2) : 1;
    const int64_t IH = input.shape(srank);
    const int64_t IW = input.shape(srank + 1);

    const int64_t OD = (srank == 3) ? output.shape(2) : 1;
    const int64_t OH = output.shape(srank);
    const int64_t OW = output.shape(srank + 1);

    // A global window is the full extent, unpadded and undilated, so the same
    // walk covers it; the backend's whole-plane path is not mirrored here.
    const bool glb = attrs.global;
    const int64_t KD = glb ? ID : ((srank == 3) ? attrs.kernel_shape[0] : 1);
    const int64_t KH = glb ? IH : attrs.kernel_shape[1];
    const int64_t KW = glb ? IW : attrs.kernel_shape[2];

    const int64_t SD = glb ? 1 : ((srank == 3) ? attrs.stride[0] : 1);
    const int64_t SH = glb ? 1 : attrs.stride[1];
    const int64_t SW = glb ? 1 : attrs.stride[2];

    const int64_t PD = glb ? 0 : ((srank == 3) ? pad_begin(attrs, 0) : 0);
    const int64_t PH = glb ? 0 : pad_begin(attrs, 1);
    const int64_t PW = glb ? 0 : pad_begin(attrs, 2);

    // Dilation stretches the window without changing its tap count, so K_total
    // stays the kernel volume.
    const int64_t DIL_D = glb ? 1 : ((srank == 3) ? attrs.dilation[0] : 1);
    const int64_t DIL_H = glb ? 1 : attrs.dilation[1];
    const int64_t DIL_W = glb ? 1 : attrs.dilation[2];

    const auto* in_ptr  = input.ptr<T>();
    auto* out_ptr = output.ptr<T>();

    const int64_t in_row_stride  = input.row_stride_elems();
    const int64_t out_row_stride = output.row_stride_elems();

    const int64_t K_total = KD * KH * KW;

    const auto compute_channel = [&](int64_t n, int64_t c) {
        // Adaptive: the window bounds move with the output index, so the fixed
        // kernel/stride walk below does not apply.
        if (attrs.adaptive()) {
            const auto ob = [](int64_t o, int64_t in, int64_t out) {
                return (o * in) / out;
            };
            const auto oe = [](int64_t o, int64_t in, int64_t out) {
                return ((o + 1) * in + out - 1) / out;
            };
            for (int64_t od = 0; od < OD; ++od) {
            const int64_t d0 = ob(od, ID, OD), d1 = oe(od, ID, OD);
            for (int64_t oh = 0; oh < OH; ++oh) {
            const int64_t h0 = ob(oh, IH, OH), h1 = oe(oh, IH, OH);
            for (int64_t ow = 0; ow < OW; ++ow) {
            const int64_t w0 = ob(ow, IW, OW), w1 = oe(ow, IW, OW);
                float result;
                if (attrs.type == PoolingType::Max) {
                    float max_val = -std::numeric_limits<float>::infinity();
                    for (int64_t id = d0; id < d1; ++id) {
                    for (int64_t ih = h0; ih < h1; ++ih) {
                    for (int64_t iw = w0; iw < w1; ++iw) {
                        const int64_t in_idx = channel_first_offset(
                            n, c, id, ih, iw, C, ID, IH, in_row_stride);
                        max_val = std::max(max_val, s_load(&in_ptr[in_idx]));
                    }}}
                    result = max_val;
                } else {
                    float sum = 0.0f;
                    for (int64_t id = d0; id < d1; ++id) {
                    for (int64_t ih = h0; ih < h1; ++ih) {
                    for (int64_t iw = w0; iw < w1; ++iw) {
                        const int64_t in_idx = channel_first_offset(
                            n, c, id, ih, iw, C, ID, IH, in_row_stride);
                        sum += s_load(&in_ptr[in_idx]);
                    }}}
                    result = sum / static_cast<float>((d1 - d0) * (h1 - h0) *
                                                      (w1 - w0));
                }
                const int64_t out_idx = channel_first_offset(
                    n, c, od, oh, ow, C, OD, OH, out_row_stride);
                if (attrs.add_to) {
                    s_store(&out_ptr[out_idx],
                            s_load(&out_ptr[out_idx]) + result);
                } else {
                    s_store(&out_ptr[out_idx], result);
                }
            }}}
            return;
        }

        for (int64_t od = 0; od < OD; ++od) {
        for (int64_t oh = 0; oh < OH; ++oh) {
        for (int64_t ow = 0; ow < OW; ++ow) {
            float result = 0.0f;

            switch (attrs.type) {
            case PoolingType::Max: {
                float max_val = -std::numeric_limits<float>::infinity();
                bool any = false;
                for (int64_t kd = 0; kd < KD; ++kd) {
                const int64_t id = od * SD + kd * DIL_D - PD;
                if (id < 0 || id >= ID) { continue; }
                for (int64_t kh = 0; kh < KH; ++kh) {
                const int64_t ih = oh * SH + kh * DIL_H - PH;
                if (ih < 0 || ih >= IH) { continue; }
                for (int64_t kw = 0; kw < KW; ++kw) {
                    const int64_t iw = ow * SW + kw * DIL_W - PW;
                    if (iw < 0 || iw >= IW) { continue; }
                    const int64_t in_idx =
                        channel_first_offset(n, c, id, ih, iw, C, ID, IH, in_row_stride);
                    max_val = std::max(max_val, s_load(&in_ptr[in_idx]));
                    any = true;
                }}}
                result = any ? max_val : 0.0f;
                break;
            }
            case PoolingType::Average: {
                float sum = 0.0f;
                int64_t pad_count = 0;
                for (int64_t kd = 0; kd < KD; ++kd) {
                const int64_t id = od * SD + kd * DIL_D - PD;
                for (int64_t kh = 0; kh < KH; ++kh) {
                const int64_t ih = oh * SH + kh * DIL_H - PH;
                for (int64_t kw = 0; kw < KW; ++kw) {
                    const int64_t iw = ow * SW + kw * DIL_W - PW;
                    if (id < 0 || id >= ID || ih < 0 || ih >= IH ||
                        iw < 0 || iw >= IW) {
                        ++pad_count;
                        continue;
                    }
                    const int64_t in_idx =
                        channel_first_offset(n, c, id, ih, iw, C, ID, IH, in_row_stride);
                    sum += s_load(&in_ptr[in_idx]);
                }}}
                if (attrs.exclude_pad) {
                    const int64_t valid = K_total - pad_count;
                    result = valid > 0 ? sum / static_cast<float>(valid) : 0.0f;
                } else {
                    result = sum / static_cast<float>(K_total);
                }
                break;
            }
            }

            const int64_t out_idx =
                channel_first_offset(n, c, od, oh, ow, C, OD, OH, out_row_stride);
            if (attrs.add_to) {
                s_store(&out_ptr[out_idx], s_load(&out_ptr[out_idx]) + result);
            } else {
                s_store(&out_ptr[out_idx], result);
            }
        }}}
    };

    const int64_t NC = N * C;
    ctx.cpu.run(0, NC,
            [&](int64_t tid) {
                int64_t n = tid / C;
                int64_t c = tid % C;
                compute_channel(n, c);
            });
}

// ============================================================
// Quantized reference (s8/u8 input/output)
// ============================================================

template <typename InT, typename OutT>
void pooling_impl_ref_quant(const PoolingAttributes& attrs,
                        TensorView& output,
                        std::span<const TensorView> inputs,
                        const ComputeContext& ctx)
{
    const auto& input = inputs[0];
    const int64_t rank = input.rank();
    const int64_t srank = PoolingAttributes::spatial_rank(rank);

    const int64_t N = input.shape(0);
    const int64_t C = input.shape(1);

    const int64_t ID = (srank == 3) ? input.shape(2) : 1;
    const int64_t IH = input.shape(srank);
    const int64_t IW = input.shape(srank + 1);

    const int64_t OD = (srank == 3) ? output.shape(2) : 1;
    const int64_t OH = output.shape(srank);
    const int64_t OW = output.shape(srank + 1);

    const bool glb = attrs.global;
    const int64_t KD = glb ? ID : ((srank == 3) ? attrs.kernel_shape[0] : 1);
    const int64_t KH = glb ? IH : attrs.kernel_shape[1];
    const int64_t KW = glb ? IW : attrs.kernel_shape[2];

    const int64_t SD = glb ? 1 : ((srank == 3) ? attrs.stride[0] : 1);
    const int64_t SH = glb ? 1 : attrs.stride[1];
    const int64_t SW = glb ? 1 : attrs.stride[2];

    const int64_t PD = glb ? 0 : ((srank == 3) ? pad_begin(attrs, 0) : 0);
    const int64_t PH = glb ? 0 : pad_begin(attrs, 1);
    const int64_t PW = glb ? 0 : pad_begin(attrs, 2);

    const int64_t DIL_D = glb ? 1 : ((srank == 3) ? attrs.dilation[0] : 1);
    const int64_t DIL_H = glb ? 1 : attrs.dilation[1];
    const int64_t DIL_W = glb ? 1 : attrs.dilation[2];

    const auto& in_qp  = input.quant_params();
    const auto& out_qp = output.quant_params();
    const float in_scale  = in_qp.scale;
    const float in_zero   = static_cast<float>(in_qp.zero_point);
    const float out_scale = out_qp.scale;
    const float out_zero  = static_cast<float>(out_qp.zero_point);

    const auto* in_ptr  = input.ptr<InT>();
    auto* out_ptr = output.ptr<OutT>();

    const int64_t in_row_stride  = input.row_stride_elems();
    const int64_t out_row_stride = output.row_stride_elems();

    const int64_t K_total = KD * KH * KW;

    const auto compute_channel = [&](int64_t n, int64_t c) {
        for (int64_t od = 0; od < OD; ++od) {
        for (int64_t oh = 0; oh < OH; ++oh) {
        for (int64_t ow = 0; ow < OW; ++ow) {
            float result = 0.0f;

            switch (attrs.type) {
            case PoolingType::Max: {
                float max_val = -std::numeric_limits<float>::infinity();
                bool any = false;
                for (int64_t kd = 0; kd < KD; ++kd) {
                const int64_t id = od * SD + kd * DIL_D - PD;
                if (id < 0 || id >= ID) { continue; }
                for (int64_t kh = 0; kh < KH; ++kh) {
                const int64_t ih = oh * SH + kh * DIL_H - PH;
                if (ih < 0 || ih >= IH) { continue; }
                for (int64_t kw = 0; kw < KW; ++kw) {
                    const int64_t iw = ow * SW + kw * DIL_W - PW;
                    if (iw < 0 || iw >= IW) { continue; }
                    const int64_t in_idx =
                        channel_first_offset(n, c, id, ih, iw, C, ID, IH, in_row_stride);
                    const float x =
                        (static_cast<float>(in_ptr[in_idx]) - in_zero) * in_scale;
                    max_val = std::max(max_val, x);
                    any = true;
                }}}
                result = any ? max_val : 0.0f;
                break;
            }
            case PoolingType::Average: {
                float sum = 0.0f;
                int64_t pad_count = 0;
                for (int64_t kd = 0; kd < KD; ++kd) {
                const int64_t id = od * SD + kd * DIL_D - PD;
                for (int64_t kh = 0; kh < KH; ++kh) {
                const int64_t ih = oh * SH + kh * DIL_H - PH;
                for (int64_t kw = 0; kw < KW; ++kw) {
                    const int64_t iw = ow * SW + kw * DIL_W - PW;
                    if (id < 0 || id >= ID || ih < 0 || ih >= IH ||
                        iw < 0 || iw >= IW) {
                        ++pad_count;
                        continue;
                    }
                    const int64_t in_idx =
                        channel_first_offset(n, c, id, ih, iw, C, ID, IH, in_row_stride);
                    sum += (static_cast<float>(in_ptr[in_idx]) - in_zero) * in_scale;
                }}}
                if (attrs.exclude_pad) {
                    const int64_t valid = K_total - pad_count;
                    result = valid > 0 ? sum / static_cast<float>(valid) : 0.0f;
                } else {
                    result = sum / static_cast<float>(K_total);
                }
                break;
            }
            }

            const int64_t out_idx =
                channel_first_offset(n, c, od, oh, ow, C, OD, OH, out_row_stride);
            if (attrs.add_to) {
                const float existing =
                    (static_cast<float>(out_ptr[out_idx]) - out_zero) * out_scale;
                result += existing;
            }
            out_ptr[out_idx] = quantize_float<OutT>(result, out_scale, out_zero);
        }}}
    };

    const int64_t NC = N * C;
    ctx.cpu.run(0, NC,
            [&](int64_t tid) {
                int64_t n = tid / C;
                int64_t c = tid % C;
                compute_channel(n, c);
            });
}

void pooling_ref(const PoolingAttributes& attrs,
                 TensorView& output,
                 std::span<const TensorView> inputs,
                 const ComputeContext& ctx)
{
    const auto dtype  = inputs[0].data_type();
    const auto odtype = output.data_type();
    switch (dtype) {
    case DataType::f32:
        pooling_impl_ref<float>(attrs, output, inputs, ctx);
        return;
    case DataType::f16:
        pooling_impl_ref<half>(attrs, output, inputs, ctx);
        return;
    case DataType::s8:
        if (odtype == DataType::s8) {
            pooling_impl_ref_quant<int8_t, int8_t>(attrs, output, inputs, ctx);
        } else if (odtype == DataType::u8) {
            pooling_impl_ref_quant<int8_t, uint8_t>(attrs, output, inputs, ctx);
        } else {
            NNOPS_ASSERT(!"pooling_ref: s8 input requires s8/u8 output");
        }
        return;
    case DataType::u8:
        if (odtype == DataType::s8) {
            pooling_impl_ref_quant<uint8_t, int8_t>(attrs, output, inputs, ctx);
        } else if (odtype == DataType::u8) {
            pooling_impl_ref_quant<uint8_t, uint8_t>(attrs, output, inputs, ctx);
        } else {
            NNOPS_ASSERT(!"pooling_ref: u8 input requires s8/u8 output");
        }
        return;
    default:
        NNOPS_ASSERT(!"pooling_ref: unsupported data type (only f32, f16, s8, u8)");
    }
}

}  // namespace nnops::backend::cpu::reference
