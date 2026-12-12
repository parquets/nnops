/// @file depthwise_conv_i8.cpp
/// @brief CPU depthwise 2D/3D convolution on NHWC/NDHWC — the quantized route.
///
/// s8/u8 activation against an s8/u8 per-channel weight. The destination picks
/// what happens at the store: s8/u8 requantizes with the output QuantParams, an
/// fp type takes the f32 accumulate directly (the dequantizing store the
/// quantized Conv2D needs when the layer's output is float). The task grid is
/// the fp route's — a strip of four rows cut to fit L2, the weight axis
/// splitting a strip into channel chunks when the grid cannot fill the pool —
/// and the raw HWCM weight is dequantized per row per block into a staging
/// vector (see kernel::dwconv_block_quant).
///
/// The fp route and the entry point's dtype dispatch are depthwise_conv.cpp.

#include "depthwise_conv_internal.h"
#include "backend/cpu/common/scratch.hpp"
#include "conv_util.h"
#include "nnops/detail/assert.hpp"
#include "nnops/core/parallel_for.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "backend/cpu/simd_kernel/simd_depthwise_conv.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <atomic>
#include <cstdlib>
#include <type_traits>

namespace nnops::backend::cpu {

using namespace nnops::simd;
namespace k = nnops::kernel;

namespace {

// ============================================================
// Spatial depthwise, quantized (s8/u8 activation, s8/u8 weight)
// ============================================================
//
// Same task grid as the fp route; the HWCM weight is dequantized per row per
// block into a staging vector (see dwconv_block_quant). The activation is
// PerTensor and the weight PerChannel.

/// The destination's current value in the epilogue's (float) domain: a residual
/// and the pre-activation order both read it, through the output's own
/// quantization on an integer destination.
template <typename OutT>
inline float old_value(const OutT* p, float out_scale, float out_zero) noexcept
{
    if constexpr (std::is_same_v<OutT, float> || std::is_same_v<OutT, half>) {
        return s_load(p);
    } else {
        return (static_cast<float>(*p) - out_zero) * out_scale;
    }
}

template <typename InT, typename WT, typename OutT>
Status dwconv_quant_impl(const DepthwiseConvAttributes& attrs, TensorView& output,
                                      std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto& input = inputs[0];
    const auto& weight = inputs[1];
    const bool has_bias = inputs.size() > 2;
    // An fp destination takes the bias in its own fp type (the Conv2D bias
    // contract); the integer one keeps the standalone op's f32 bias. The
    // operator's validation accepts a wider set (an f16 bias for an fp16 load,
    // an fp bias on an integer destination), so a pose this route has no
    // reader for declines as unsupported rather than as a caller error.
    constexpr bool kFpOut = std::is_same_v<OutT, float> || std::is_same_v<OutT, half>;
    using BiasT = std::conditional_t<kFpOut, OutT, float>;
    constexpr DataType kBiasDt = kFpOut ? (std::is_same_v<OutT, float> ? DataType::f32
                                                                     : DataType::f16)
                                        : DataType::f32;
    if (has_bias && inputs[2].data_type() != kBiasDt) {
        return Status::unsupported;
    }
    // At most one of the two: the pre-activation order folds the destination
    // into the accumulator, so nothing is left for the post-epilogue add.
    const bool pre_act = attrs.add_to && attrs.residual_pre_activation;
    const bool add_to = attrs.add_to && !pre_act;

    const int64_t srank = DepthwiseConvAttributes::spatial_rank(input.rank());

    const int64_t N = input.shape(0);
    const int64_t C = input.shape(input.rank() - 1);
    constexpr int64_t kBlk = 2 * kChannelLanes; // sixteen lanes, like the fp route
    const int64_t nblocks = (C + kBlk - 1) / kBlk;

    const int64_t OD = (srank == 3) ? output.shape(1) : 1;
    const int64_t OH = output.shape(srank - 1);
    const int64_t OW = output.shape(srank);

    if (attrs.kernel_size[0] * attrs.kernel_size[1] * attrs.kernel_size[2] > k::kMaxQuantTaps) {
        return Status::unsupported; // the staging buffer is sized for 9x9x9
    }

    const auto& in_qp = input.quant_params();
    const auto& out_qp = output.quant_params();
    const auto& w_qp = weight.quant_params();
    if (w_qp.granularity != QuantGranularity::PerChannel || w_qp.scale_data == nullptr) {
        return Status::invalid_argument;
    }
    const float in_scale = in_qp.scale;
    const float in_zero = static_cast<float>(in_qp.zero_point);
    const float out_scale = out_qp.scale;
    const float out_zero = static_cast<float>(out_qp.zero_point);

    const k::DwConvParams p = dwconv_params(attrs, input, output);

    auto* out_ptr = output.ptr<OutT>();
    const auto* in_ptr = input.ptr<InT>();
    const auto* w_ptr = weight.ptr<WT>();
    const auto* b_ptr = has_bias ? inputs[2].ptr<BiasT>() : nullptr;

    // A 3x3 whose channels are whole sixteen-lane blocks reads the plane as raw
    // codes: the input scale folds into the weight block and the input zero
    // point into the bias, so a tap is one conversion and one FMA and the
    // activation is never copied. Every other shape stages the plane to f32
    // once, because converting at each of the nine tap reads cost more than the
    // FMA it fed.
    // Measured crossover at 1T: at stride two the staged plane is four times
    // the output and reading the tensor raw wins (1.7x at 112x112, 1.1x at
    // 56x56, a tie below); at stride one the per-tap conversion costs more than
    // the staged plane saves, so those shapes keep the staging.
    const bool direct = !kFpOut && (C % kBlk) == 0 && k::dwconv_3x3_ok(p) && p.SH == 2 &&
                        p.IH * p.IW >= 48 * 48;

    const int64_t plane_rows = N * p.ID * p.IH;
    const int64_t plane_row = p.IW * C;
    ScratchArray<float> staged(ctx);
    float* stage_ptr = nullptr;
    if (!direct) {
        if (!staged.reset(static_cast<size_t>(plane_rows * plane_row))) {
            return Status::out_of_memory;
        }
        stage_ptr = staged.data();
        for (int64_t r = 0; r < plane_rows; ++r) {
            const InT* src_row = in_ptr + r * p.in_row_stride;
            float* dst_row = stage_ptr + r * plane_row;
            int64_t i = 0;
            for (; i + kChannelLanes <= plane_row; i += kChannelLanes) {
                v_store(dst_row + i, dequantize_tensor(src_row + i, in_scale, in_zero));
            }
            for (; i < plane_row; ++i) {
                dst_row[i] = (static_cast<float>(src_row[i]) - in_zero) * in_scale;
            }
        }
    }

    k::DwConvParams ps = p;
    ps.in_row_stride = plane_row;
    ps.in_d_stride = p.IH * plane_row;

    // A per-thread f32 tile the block kernels write their four rows into. With
    // the activation already float the 3x3 shapes reach the straight-line
    // kernels the fp route runs; the quantized epilogue then runs once over the
    // tile, which is one extra sweep of L2 rather than a conversion per tap.
    const int64_t tile_stride = 4 * plane_row;
    const int64_t slots = std::max<int64_t>(ctx.cpu.thread_slot_count(), 1);
    ScratchArray<float> tiles(ctx);
    if (!tiles.reset(static_cast<size_t>(tile_stride * slots))) {
        return Status::out_of_memory;
    }
    float* const tile_base = tiles.data();

    const int64_t out_d_stride = OH * p.out_row_stride;

    const int64_t hgroups = (OH + 3) / 4;
    const int64_t in_rows = 4 * p.SH + (p.KH - 1) * p.DH; // rows a group reads
    const int64_t strip = conv_strip_cols(in_rows, C, static_cast<int64_t>(sizeof(OutT)), OW,
                                          p.KW, p.DW, p.SW);
    const int64_t strips = (OW + strip - 1) / strip;
    const int64_t groups = N * OD * hgroups * strips;
    const int64_t cchunks = conv_channel_chunks(groups, nblocks, ctx.cpu.thread_count());
    const int64_t blocks_per = (nblocks + cchunks - 1) / cchunks;

    ctx.cpu.run(0, groups * cchunks, [&](int64_t tid) {
        const ConvGridPos gp = conv_grid_pos(tid, strips, hgroups, OD, cchunks);

        k::DwConvParams pc = ps;
        pc.od = gp.od;
        pc.oh = gp.hg * 4;
        pc.ow0 = gp.st * strip;
        pc.ow_end = std::min(pc.ow0 + strip, OW);

        const float* in_img =
            direct ? nullptr : stage_ptr + gp.n * p.ID * ps.in_d_stride;
        const InT* const in_src = in_ptr + gp.n * p.ID * p.in_d_stride;
        OutT* out_rows = out_ptr + gp.n * OD * out_d_stride + gp.od * out_d_stride +
                         pc.oh * p.out_row_stride;

        const int64_t rows_here = std::min<int64_t>(4, OH - pc.oh);
        const int64_t blk0 = gp.cc * blocks_per;
        const int64_t blk1 = std::min(blk0 + blocks_per, nblocks);
        const int64_t slot =
            ctx.cpu.thread_slot_count() > 0 ? ctx.cpu.current_thread_id() % slots : 0;
        float* const tile = tile_base + slot * tile_stride;
        k::DwConvParams pt = pc;
        pt.out_row_stride = plane_row;
        pt.w_tap_stride = kBlk;
        // The direct path reads the tensor itself: its own row strides and a
        // one-code pixel, not the staged plane's.
        k::DwConvParams pd = pt;
        pd.in_row_stride = p.in_row_stride;
        pd.in_d_stride = p.in_d_stride;
        pd.src_scale = in_scale;
        pd.src_zero = in_zero;
        const bool vec_epi = epilogue_vector_exact(attrs.epilogue);
        for (int64_t blk = blk0; blk < blk1; ++blk) {
            const int64_t c0 = blk * kBlk;
            const int64_t lanes = std::min<int64_t>(kBlk, C - c0);
            const WT* w_blk = w_ptr + c0;
            const BiasT* b_blk = b_ptr ? b_ptr + c0 : nullptr;
            const float* ws = w_qp.scale_data + c0;
            const int32_t* wz = w_qp.zero_point_data ? w_qp.zero_point_data + c0 : nullptr;
            // This block's taps, dense sixteen-lane rows: the kernel walks them
            // at one constant tap stride, and the pad lanes dequantize to zero
            // so a live lane's FMA is all that reads them.
            alignas(32) float wq[k::kMaxQuantTaps * kBlk];
            const int64_t taps = p.KD * p.KH * p.KW;
            for (int64_t t = 0; t < taps; ++t) {
                for (int64_t l = 0; l < lanes; ++l) {
                    const float wv = static_cast<float>(w_blk[t * C + l]);
                    wq[t * kBlk + l] =
                        wz ? (wv - static_cast<float>(wz[l])) * ws[l] : wv * ws[l];
                }
                for (int64_t l = lanes; l < kBlk; ++l) {
                    wq[t * kBlk + l] = 0.0f;
                }
            }
            alignas(32) float bias32[kBlk] = {};
            if (b_blk != nullptr) {
                if constexpr (std::is_same_v<BiasT, float>) {
                    std::memcpy(bias32, b_blk, static_cast<size_t>(lanes) * sizeof(float));
                } else {
                    // An f16 bias widens once per block; the tile is f32.
                    for (int64_t i = 0; i < lanes; i += kChannelLanes) {
                        const int64_t n = std::min<int64_t>(kChannelLanes, lanes - i);
                        alignas(32) half tmp[kChannelLanes] = {};
                        std::memcpy(tmp, b_blk + i, static_cast<size_t>(n) * sizeof(half));
                        v_store(bias32 + i, v_load_f32(tmp));
                    }
                }
            }
            // The epilogue runs in the store below, over the plain f32 tile.
            const Epilogue none{};
            if (direct) {
                if (rows_here == 4) {
                    k::dwconv_block_src<4, InT, float>(tile + c0, in_src + c0, wq, bias32, pd,
                                                       none, false, false, lanes);
                } else if (rows_here == 3) {
                    k::dwconv_block_src<3, InT, float>(tile + c0, in_src + c0, wq, bias32, pd,
                                                       none, false, false, lanes);
                } else if (rows_here == 2) {
                    k::dwconv_block_src<2, InT, float>(tile + c0, in_src + c0, wq, bias32, pd,
                                                       none, false, false, lanes);
                } else {
                    k::dwconv_block_src<1, InT, float>(tile + c0, in_src + c0, wq, bias32, pd,
                                                       none, false, false, lanes);
                }
            } else if (rows_here == 4) {
                k::dwconv_block<4, float>(tile + c0, in_img + c0, wq, bias32, pt, none,
                                          false, false, lanes);
            } else if (rows_here == 3) {
                k::dwconv_block<3, float>(tile + c0, in_img + c0, wq, bias32, pt, none,
                                          false, false, lanes);
            } else if (rows_here == 2) {
                k::dwconv_block<2, float>(tile + c0, in_img + c0, wq, bias32, pt, none,
                                          false, false, lanes);
            } else {
                k::dwconv_block<1, float>(tile + c0, in_img + c0, wq, bias32, pt, none,
                                          false, false, lanes);
            }

            // The epilogue and the destination, immediately over this block's
            // sixteen-channel slice: round trip, clip and activation in the
            // graph's order, then the requantize (or the fp store). Run here
            // rather than in a second sweep, the slice is still in L1 — the
            // whole-tile sweep re-read it from L2. A residual joins on the
            // destination's side of the epilogue, exactly where the block
            // kernels used to place it.
            for (int64_t r = 0; r < rows_here; ++r) {
                const float* trow = tile + r * plane_row;
                OutT* orow = out_rows + r * p.out_row_stride;
                for (int64_t ow = pc.ow0; ow < pc.ow_end; ++ow) {
                    const float* src = trow + ow * C + c0;
                    OutT* dst = orow + ow * C + c0;
                    const int64_t n = lanes;
                    int64_t c = 0;
                    for (; c + kChannelLanes <= n; c += kChannelLanes) {
                        alignas(32) float buf[kChannelLanes];
                        v_store(buf, v_load_f32(src + c));
                        if (pre_act) {
                            for (int64_t l = 0; l < kChannelLanes; ++l) {
                                buf[l] += old_value(dst + c + l, out_scale, out_zero);
                            }
                        }
                        if (vec_epi) {
                            v_store(buf, apply_epilogue_vec(
                                             attrs.epilogue, static_cast<const float*>(nullptr),
                                             v_load_f32(buf)));
                        } else {
                            for (int64_t l = 0; l < kChannelLanes; ++l) {
                                buf[l] = nnops::apply_epilogue(attrs.epilogue, buf[l]);
                            }
                        }
                        if (add_to) {
                            for (int64_t l = 0; l < kChannelLanes; ++l) {
                                buf[l] += old_value(dst + c + l, out_scale, out_zero);
                            }
                        }
                        if constexpr (kFpOut) {
                            v_store_f32(dst + c, v_load_f32(buf));
                        } else {
                            k::quant_kernel::requantize_8<OutT>(dst + c, buf, 1.0f / out_scale,
                                                                out_zero);
                        }
                    }
                    for (; c < n; ++c) {
                        float v = src[c];
                        if (pre_act) {
                            v += old_value(dst + c, out_scale, out_zero);
                        }
                        v = nnops::apply_epilogue(attrs.epilogue, v);
                        if (add_to) {
                            v += old_value(dst + c, out_scale, out_zero);
                        }
                        if constexpr (kFpOut) {
                            s_store(dst + c, v);
                        } else {
                            const int32_t q =
                                static_cast<int32_t>(std::nearbyintf(v * (1.0f / out_scale))) +
                                static_cast<int32_t>(out_zero);
                            constexpr int32_t kLo = std::is_same_v<OutT, uint8_t> ? 0 : -128;
                            constexpr int32_t kHi = std::is_same_v<OutT, uint8_t> ? 255 : 127;
                            const int32_t qi = std::min(std::max(q, kLo), kHi);
                            dst[c] = static_cast<OutT>(qi);
                        }
                    }
                }
            }
        }
    });
    return Status::ok;
}

/// The destination half of the ladder: an integer one requantizes, an fp one
/// takes the dequantized store.
template <typename InT, typename WT>
Status dwconv_quant_out(const DepthwiseConvAttributes& attrs, TensorView& output,
                        std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    switch (output.data_type()) {
    case DataType::s8:
        return dwconv_quant_impl<InT, WT, int8_t>(attrs, output, inputs, ctx);
    case DataType::u8:
        return dwconv_quant_impl<InT, WT, uint8_t>(attrs, output, inputs, ctx);
    case DataType::f32:
        return dwconv_quant_impl<InT, WT, float>(attrs, output, inputs, ctx);
    case DataType::f16:
        return dwconv_quant_impl<InT, WT, half>(attrs, output, inputs, ctx);
    default:
        return Status::unsupported;
    }
}

template <typename InT>
Status dwconv_quant_by_weight(const DepthwiseConvAttributes& attrs, TensorView& output,
                              std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    switch (inputs[1].data_type()) {
    case DataType::s8:
        return dwconv_quant_out<InT, int8_t>(attrs, output, inputs, ctx);
    case DataType::u8:
        return dwconv_quant_out<InT, uint8_t>(attrs, output, inputs, ctx);
    default:
        return Status::unsupported;
    }
}

} // anonymous namespace

/// The quantized ladder: the activation's dtype, the weight's, then the
/// destination's. Activation and weight carry their own integer types — an ONNX
/// QDQ graph pairs a u8 activation with an s8 weight — and each dequantizes
/// through its own scale and zero point.
Status dwconv_quant_run(const DepthwiseConvAttributes& attrs, TensorView& output,
                        std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    switch (inputs[0].data_type()) {
    case DataType::s8:
        return dwconv_quant_by_weight<int8_t>(attrs, output, inputs, ctx);
    case DataType::u8:
        return dwconv_quant_by_weight<uint8_t>(attrs, output, inputs, ctx);
    default:
        return Status::unsupported;
    }
}

} // namespace nnops::backend::cpu
