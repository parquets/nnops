/// @file activation.cpp
/// @brief SIMD-optimized CPU implementation of activation functions.
///
/// All 8 activation types are vectorized with the nnops SIMD abstraction layer.
/// Supports both f32 (v_f32x8) and f16 (v_f16x8) via a single templated implementation.
/// Processing is tiled in groups of TILE_M rows and dispatched via
/// ComputeContext::cpu.run.
///
/// Quantized input/output (s8/u8 → s8/u8) is supported through a fused path: the
/// input is dequantized (int → f32), the activation is applied in f32, and the
/// result is re-quantized (f32 → int). Both input and output must be quantized
/// (no float↔int mixing). Only PerTensor / PerToken granularity is supported
/// (activation quantization); the quant/dequant work is delegated to the
/// raw-intrinsic arch kernels in `x86_64/quant.hpp` / `aarch64/quant.hpp` (NOT
/// `simd_kernel/simd_quant.hpp`).

#include "nnops/ops/activation.hpp"
#include "nnops/detail/assert.hpp"
#include "simd_kernel/simd_activation.hpp"
#include "common/elementwise.hpp"
#include "common/dtype_dispatch.hpp"

#include <algorithm>
#include <cstdint>

#if defined(NNOPS_ARCH_X86_64)
#include <immintrin.h>
#elif defined(NNOPS_ARCH_AARCH64)
#include <arm_neon.h>
#endif

namespace nnops::backend::cpu {

namespace {

/// Apply a floating-point activation to an M×N tile, dispatching on the type.
/// Shared by the f32/f16 paths (in/out strides may differ) and the quantized
/// path (in == out, stride == N, add_to == false).
template <typename T>
void apply_activation_flt(ActivationType type, const T* in, T* out, int64_t M, int64_t N,
                          int64_t in_stride, int64_t out_stride, bool add_to, float alpha,
                          float beta)
{
    switch (type) {
    case ActivationType::Relu:
        kernel::relu<T>(in, out, M, N, in_stride, out_stride, add_to);
        break;
    case ActivationType::LeakyRelu:
        kernel::leaky_relu<T>(in, out, M, N, in_stride, out_stride, add_to, alpha);
        break;
    case ActivationType::Sigmoid:
        kernel::sigmoid<T>(in, out, M, N, in_stride, out_stride, add_to);
        break;
    case ActivationType::Tanh:
        kernel::tanh<T>(in, out, M, N, in_stride, out_stride, add_to);
        break;
    case ActivationType::Gelu:
        kernel::gelu<T>(in, out, M, N, in_stride, out_stride, add_to);
        break;
    case ActivationType::Silu:
        kernel::silu<T>(in, out, M, N, in_stride, out_stride, add_to);
        break;
    case ActivationType::HardSwish:
        kernel::hard_swish<T>(in, out, M, N, in_stride, out_stride, add_to, beta);
        break;
    case ActivationType::Elu:
        kernel::elu<T>(in, out, M, N, in_stride, out_stride, add_to, alpha);
        break;
    case ActivationType::HardSigmoid:
        kernel::hard_sigmoid<T>(in, out, M, N, in_stride, out_stride, add_to, alpha, beta);
        break;
    case ActivationType::Softplus:
        kernel::softplus<T>(in, out, M, N, in_stride, out_stride, add_to, beta);
        break;
    case ActivationType::Selu:
        kernel::selu<T>(in, out, M, N, in_stride, out_stride, add_to, alpha, beta);
        break;
    case ActivationType::Mish:
        kernel::mish<T>(in, out, M, N, in_stride, out_stride, add_to);
        break;
    case ActivationType::QuickGelu:
        kernel::quick_gelu<T>(in, out, M, N, in_stride, out_stride, add_to, alpha);
        break;
    case ActivationType::GeluExact:
        kernel::gelu_exact<T>(in, out, M, N, in_stride, out_stride, add_to);
        break;
    case ActivationType::CELU:
        kernel::celu<T>(in, out, M, N, in_stride, out_stride, add_to, alpha);
        break;
    case ActivationType::Shrink:
        kernel::shrink<T>(in, out, M, N, in_stride, out_stride, add_to, alpha, beta);
        break;
    case ActivationType::Threshold:
        kernel::threshold<T>(in, out, M, N, in_stride, out_stride, add_to, alpha);
        break;
    case ActivationType::BNLL:
        kernel::bnll<T>(in, out, M, N, in_stride, out_stride, add_to);
        break;
    case ActivationType::PRelu:
        break; // channel-mixing; see prelu_impl
    }
}

} // anonymous namespace

/// PRelu: one slope per logical channel (the last dim). Channel-last packs C
/// inside every pixel, so the slope vector loads alongside the pixel vector.
template <typename T>
void prelu_impl(const ActivationAttributes& attrs, TensorView& output,
                std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    using namespace simd;
    const auto& x = inputs[0];
    const auto& slope = inputs[1];
    const int64_t C = x.shape(x.rank() - 1);
    const int64_t slope_n = slope.numel();
    const T* sp = slope.ptr<T>();
    const T* in = x.ptr<T>();
    T* out = output.ptr<T>();
    const int64_t in_stride = x.row_stride_elems();
    const int64_t out_stride = output.row_stride_elems();
    const bool add_to = attrs.add_to;

    const int64_t rows_total = x.total_rows();
    if (rows_total == 0) {
        return;
    }

    // Pixel-major: channel = column % C. An NHWC row is W pixels of C
    // channels; a rank-2 row is the channel vector itself.
    constexpr int L = simd_lane_for<T>;
    constexpr int64_t kTileRows = 32;
    const int64_t num_tiles = (rows_total + kTileRows - 1) / kTileRows;
    // A row is one spatial line: W * C in channel-last, the innermost dim
    // otherwise. row_stride_elems() also carries any pitch padding.
    const int64_t cols = (C > 0 && is_channel_last(x.layout()))
        ? x.row_stride_elems()
        : x.shape(x.rank() - 1);
    const bool c_aligned = (C % L) == 0;

    // The slope vector for the L lanes starting at column @p c0. The pixel
    // arithmetic runs in f32 lanes, like the tiled element-wise kernels.
    const auto slope_vec = [&](int64_t c0) {
        if (slope_n == 1) {
            return v_set1_f32x8(s_load(sp));
        }
        if (c_aligned) {
            return v_load_f32(&sp[c0 % C]);
        }
        // The channel repeats every C, so one vector can straddle two pixels;
        // gather its lanes.
        float lane_alpha[L];
        for (int l = 0; l < L; ++l) {
            lane_alpha[l] = s_load(&sp[(c0 + l) % C]);
        }
        return v_load(lane_alpha);
    };

    ctx.cpu.run_with_work(x.numel(), kMinParallelElemsPerThread, 0, num_tiles,
                          [&](int64_t ti) {
        const int64_t r0 = ti * kTileRows;
        const int64_t m = std::min(kTileRows, rows_total - r0);
        for (int64_t j = 0; j < m; ++j) {
            const int64_t r = r0 + j;
            const T* src = in + r * in_stride;
            T* dst = out + r * out_stride;
            int64_t c0 = 0;
            for (; c0 + L <= cols; c0 += L) {
                const auto xv = v_load_f32(src + c0);
                const auto av = slope_vec(c0);
                const auto y = kernel::v_leaky_relu(xv, v_zero_f32x8(), av);
                if (add_to) {
                    v_store_f32(dst + c0, v_add(v_load_f32(dst + c0), y));
                } else {
                    v_store_f32(dst + c0, y);
                }
            }
            for (; c0 < cols; ++c0) {
                const float a = (slope_n == 1) ? s_load(sp) : s_load(&sp[c0 % C]);
                const float v = s_load(&src[c0]);
                const float y = v > 0.0f ? v : a * v;
                s_store_add(&dst[c0], y, add_to);
            }
        }
    });
}

template <typename T>
void activation_impl(const ActivationAttributes& attrs, TensorView& output,
                     std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    tiled_float_transform<T>(
        inputs[0], output, ctx,
        [&](const T* in, T* out, int64_t m, int64_t n, int64_t in_stride, int64_t out_stride) {
            apply_activation_flt<T>(attrs.type, in, out, m, n, in_stride, out_stride, attrs.add_to,
                                    attrs.alpha, attrs.beta);
        });
}

Status activation_quant_impl(const ActivationAttributes& attrs, TensorView& output,
                             std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    // add_to is only meaningful on the float (non-quantized) path.
    if (attrs.add_to) {
        return Status::unsupported;
    }

    // QDQ Relu keeps the tensor's quantization parameters, so the whole
    // dequantize -> relu -> requantize round trip is the identity above the
    // zero point and clamps to the zero point below it: y = max(q, zp). Skip
    // the f32 staging (and its two extra passes) for that overwhelmingly common
    // case. Signed and unsigned storage share the integer compare.
    const TensorView& x = inputs[0];
    const DataType dt = x.data_type();
    const DataType odt = output.data_type();
    const QuantParams& xq = x.quant_params();
    const QuantParams& oq = output.quant_params();
    if (attrs.type == ActivationType::Relu && dt == odt &&
        (dt == DataType::s8 || dt == DataType::u8) &&
        xq.granularity == QuantGranularity::PerTensor &&
        oq.granularity == QuantGranularity::PerTensor &&
        xq.scale_data == nullptr && oq.scale_data == nullptr &&
        xq.scale == oq.scale && xq.scale > 0.0f &&
        xq.zero_point == oq.zero_point) {
        const int64_t numel = x.numel();
        if (numel == 0) {
            return Status::ok;
        }
        const int32_t zp = xq.zero_point;
        const int64_t workers = std::max<int64_t>(1, ctx.cpu.thread_count());
        const int64_t tasks =
            std::min<int64_t>({numel, std::max<int64_t>(1, numel / 16384), workers * 4});
        if (dt == DataType::u8) {
            const uint8_t* src = x.ptr<uint8_t>();
            uint8_t* dst = output.ptr<uint8_t>();
            const int32_t lo = zp < 0 ? 0 : (zp > 255 ? 255 : zp);
            ctx.cpu.run_with_work(numel, kMinParallelElemsPerThread, 0, tasks,
                                  [&](int64_t ti) {
                const int64_t b = ti * numel / tasks;
                const int64_t e = (ti + 1) * numel / tasks;
                const uint8_t lo8 = static_cast<uint8_t>(lo);
                int64_t i = b;
#if defined(NNOPS_ARCH_X86_64)
                const __m256i vlo = _mm256_set1_epi8(static_cast<char>(lo8));
                for (; i + 32 <= e; i += 32) {
                    const __m256i v = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(src + i));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                        _mm256_max_epu8(v, vlo));
                }
#elif defined(NNOPS_ARCH_AARCH64)
                const uint8x16_t vlo = vdupq_n_u8(lo8);
                for (; i + 16 <= e; i += 16) {
                    const uint8x16_t v = vld1q_u8(src + i);
                    vst1q_u8(dst + i, vmaxq_u8(v, vlo));
                }
#endif
                for (; i < e; ++i) {
                    dst[i] = src[i] < lo8 ? lo8 : src[i];
                }
            });
        } else {
            const int8_t* src = x.ptr<int8_t>();
            int8_t* dst = output.ptr<int8_t>();
            const int32_t lo = zp < -128 ? -128 : (zp > 127 ? 127 : zp);
            ctx.cpu.run_with_work(numel, kMinParallelElemsPerThread, 0, tasks,
                                  [&](int64_t ti) {
                const int64_t b = ti * numel / tasks;
                const int64_t e = (ti + 1) * numel / tasks;
                const int8_t lo8 = static_cast<int8_t>(lo);
                int64_t i = b;
#if defined(NNOPS_ARCH_X86_64)
                const __m256i vlo = _mm256_set1_epi8(static_cast<char>(lo8));
                for (; i + 32 <= e; i += 32) {
                    const __m256i v = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(src + i));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                        _mm256_max_epi8(v, vlo));
                }
#elif defined(NNOPS_ARCH_AARCH64)
                const int8x16_t vlo = vdupq_n_s8(lo8);
                for (; i + 16 <= e; i += 16) {
                    const int8x16_t v = vld1q_s8(src + i);
                    vst1q_s8(dst + i, vmaxq_s8(v, vlo));
                }
#endif
                for (; i < e; ++i) {
                    dst[i] = src[i] < lo8 ? lo8 : src[i];
                }
            });
        }
        return Status::ok;
    }

    quantized_unary_transform(x, output, ctx, [&](float* scratch, int h, int w) {
        apply_activation_flt<float>(attrs.type, scratch, scratch, h, w, w, w, false, attrs.alpha,
                                    attrs.beta);
    });
    return Status::ok;
}

Status activation_cpu(const ActivationAttributes& attrs, TensorView& output,
                      std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto dtype = inputs[0].data_type();
    const bool in_is_int = is_quantized_dtype(dtype);
    const bool out_is_int = is_quantized_dtype(output.data_type());

    if (!in_is_int && !out_is_int) {
        if (!dispatch_f32_f16(dtype, "activation_cpu", [&](auto tag) {
                using T = typename decltype(tag)::type;
                if (attrs.type == ActivationType::PRelu) {
                    prelu_impl<T>(attrs, output, inputs, ctx);
                } else {
                    activation_impl<T>(attrs, output, inputs, ctx);
                }
            })) {
            return Status::unsupported;
        }
        return Status::ok;
    }

    // Quantized path: both input and output must be s8/u8 (no float↔int mixing).
    NNOPS_ASSERT(in_is_int && out_is_int);

    // A per-channel slope crossing channels would need the fused dequant to
    // carry the channel index; keep the float route as the only one.
    if (attrs.type == ActivationType::PRelu) {
        return Status::unsupported;
    }

    return activation_quant_impl(attrs, output, inputs, ctx);
}

} // namespace nnops::backend::cpu
