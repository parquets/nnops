/// @file depthwise_conv_i8.cpp
/// @brief CPU depthwise 2D/3D convolution on NHWC/NDHWC — the quantized route.
///
/// s8/u8 activation against an s8/u8 per-channel weight. Both operands stay in
/// the integer domain: the activation and each tap's weight are centered and
/// accumulated into int32 lanes (kernel::dw_i8_tile_3x3 /
/// kernel::dw_i8_tile_generic), and the float domain is entered once per output
/// value at the store, to multiply by the per-channel scale, add the bias, run
/// the epilogue and either requantize (s8/u8 destination) or write the
/// dequantized value (fp destination — the form Conv2D's fused QDQ boundary
/// consumes).
///
/// The task grid is the fp route's — a strip of four output rows cut to fit L2,
/// the weight axis splitting a strip into channel chunks when the grid cannot
/// fill the pool — with an 8-channel block (kernel::kDwI8Lanes) and a compact
/// int32 tile per worker slot. There is no staged activation plane: the raw
/// activation is read at each tap, which is four times less traffic than the
/// f32 staging it replaced.
///
/// The fp route and the entry point's dtype dispatch are depthwise_conv.cpp.

#include "depthwise_conv_internal.h"
#include "backend/cpu/common/scratch.hpp"
#include "conv_util.h"
#include "nnops/detail/assert.hpp"
#include "nnops/core/parallel_for.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "backend/cpu/simd_kernel/simd_depthwise_conv_i8.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace nnops::backend::cpu {

using namespace nnops::simd;
namespace k = nnops::kernel;

namespace {

// ============================================================
// Spatial depthwise, quantized (s8/u8 activation, s8/u8 weight)
// ============================================================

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

/// The per-block store inputs for the specialized vector epilogue loop.
template <typename OutT> struct DwI8StoreRowArgs {
    int64_t rows_here = 0;
    int64_t ow0 = 0;
    int64_t ow_end = 0;
    OutT* out_rows = nullptr;
    int64_t out_row_stride = 0;
    int64_t C = 0;
    int64_t c0 = 0;
    const int32_t* tile = nullptr;
    int64_t tile_cols = 0;
    v_f32x8 vscale{};
    v_f32x8 vbias{};
    const nnops::Epilogue* ep = nullptr;
    float inv_out_scale = 0.0f;
    float out_zero = 0.0f;
};

/// Full-block vector store with the epilogue stages fixed at compile time.
/// The generic loop branched on every stage and reloaded its constants per
/// pixel; this path hoists the scale/bias vectors and every epilogue constant
/// out of the row and column loops. Arithmetic is operation-for-operation
/// identical to apply_epilogue_vec + dw_i8_requant_store8.
template <typename OutT, bool kFpOut, bool kQdq, bool kClip,
          nnops::EpilogueActivateType kAct>
inline void dw_i8_store_full_rows(const DwI8StoreRowArgs<OutT>& a) noexcept
{
    const nnops::Epilogue& ep = *a.ep;
    const v_f32x8 vzero = v_set1_f32x8(0.0f);
    v_f32x8 vqinv{}, vqz{}, vqmin{}, vqmax{}, vqscale{};
    if constexpr (kQdq) {
        vqinv = v_set1_f32x8(1.0f / ep.qdq_scale);
        vqz = v_set1_f32x8(static_cast<float>(ep.qdq_zero_point));
        vqmin = v_set1_f32x8(static_cast<float>(ep.qdq_min));
        vqmax = v_set1_f32x8(static_cast<float>(ep.qdq_max));
        vqscale = v_set1_f32x8(ep.qdq_scale);
    }
    v_f32x8 vlo{}, vhi{};
    if constexpr (kClip) {
        vlo = v_set1_f32x8(ep.min_clip);
        vhi = v_set1_f32x8(ep.max_clip);
    }
    const v_f32x8 vsix = v_set1_f32x8(6.0f);
    const v_f32x8 vthree = v_set1_f32x8(3.0f);
    const v_f32x8 vhs_scale = v_set1_f32x8(ep.beta / 6.0f);
    for (int64_t r = 0; r < a.rows_here; ++r) {
        OutT* const orow = a.out_rows + r * a.out_row_stride;
        const int32_t* const trow = a.tile + r * a.tile_cols * k::kDwI8Lanes;
        for (int64_t ow = a.ow0; ow < a.ow_end; ++ow) {
            const int32_t* const tptr = trow + (ow - a.ow0) * k::kDwI8Lanes;
            OutT* const dst = orow + ow * a.C + a.c0;
            v_f32x8 v = k::dw_i8_dequant8_v(tptr, a.vscale, a.vbias);
            if constexpr (kQdq) {
                v = v_add(v_round_even(v_mul(v, vqinv)), vqz);
                v = v_min(v_max(v, vqmin), vqmax);
                v = v_mul(v_sub(v, vqz), vqscale);
            }
            if constexpr (kClip) {
                v = v_min(v_max(v, vlo), vhi);
            }
            if constexpr (kAct == nnops::EpilogueActivateType::Relu) {
                v = v_relu(v, vzero);
            } else if constexpr (kAct == nnops::EpilogueActivateType::Relu6) {
                v = v_min(v_max(v, vzero), vsix);
            } else if constexpr (kAct == nnops::EpilogueActivateType::HardSwish) {
                v = v_hard_swish(v, vzero, vthree, vsix, vhs_scale);
            }
            if constexpr (kFpOut) {
                v_store_f32(dst, v);
            } else {
                k::dw_i8_requant_store8<OutT>(dst, v, a.inv_out_scale, a.out_zero);
            }
        }
    }
}

template <typename OutT, bool kFpOut, bool kQdq, bool kClip>
inline bool dw_i8_store_by_act(nnops::EpilogueActivateType act,
                               const DwI8StoreRowArgs<OutT>& a) noexcept
{
    switch (act) {
    case nnops::EpilogueActivateType::None:
        dw_i8_store_full_rows<OutT, kFpOut, kQdq, kClip,
                              nnops::EpilogueActivateType::None>(a);
        return true;
    case nnops::EpilogueActivateType::Relu:
        dw_i8_store_full_rows<OutT, kFpOut, kQdq, kClip,
                              nnops::EpilogueActivateType::Relu>(a);
        return true;
    case nnops::EpilogueActivateType::Relu6:
        dw_i8_store_full_rows<OutT, kFpOut, kQdq, kClip,
                              nnops::EpilogueActivateType::Relu6>(a);
        return true;
    case nnops::EpilogueActivateType::HardSwish:
        dw_i8_store_full_rows<OutT, kFpOut, kQdq, kClip,
                              nnops::EpilogueActivateType::HardSwish>(a);
        return true;
    default:
        return false;
    }
}

/// Dispatch to the compile-time-epilogue store; false leaves the generic loop.
template <typename OutT, bool kFpOut>
inline bool dw_i8_store_specialized(const DwI8StoreRowArgs<OutT>& a) noexcept
{
    const nnops::Epilogue& ep = *a.ep;
    constexpr float kInf = std::numeric_limits<float>::infinity();
    const bool qdq = ep.qdq_scale > 0.0f;
    const bool clip = ep.min_clip > -kInf || ep.max_clip < kInf;
    if (qdq) {
        return clip ? dw_i8_store_by_act<OutT, kFpOut, true, true>(ep.type, a)
                    : dw_i8_store_by_act<OutT, kFpOut, true, false>(ep.type, a);
    }
    return clip ? dw_i8_store_by_act<OutT, kFpOut, false, true>(ep.type, a)
                : dw_i8_store_by_act<OutT, kFpOut, false, false>(ep.type, a);
}

/// The fused direct-store path's inputs for one task strip and channel block.
/// Both x86 AVX-VNNI (16 channels) and AArch64 NEON (8 channels) share the
/// epilogue template: the per-pixel store is specialized at compile time so it
/// carries no runtime stage branches.
struct DwI8FusedArgs {
    const uint8_t* in_c = nullptr;
    nnops::kernel::DwConvParams pc{};
    int64_t rows_here = 0;
    const int8_t* wc8 = nullptr;
    const int32_t* corr = nullptr;
    int32_t in_zp = 0;
    uint8_t* out_base = nullptr;
    int64_t out_row_stride = 0;
    int64_t C = 0;
    int64_t c0 = 0;
    const float* fscale = nullptr;
    const float* fbias = nullptr;
    float inv_out_scale = 0.0f;
    float out_zero = 0.0f;
    const nnops::Epilogue* ep = nullptr;
    bool wide16 = false;
};

template <bool kQdq, bool kClip, nnops::EpilogueActivateType kAct>
struct DwI8FusedEpi {
    const DwI8FusedArgs& a;
    v_f32x8 scale0{}, bias0{}, scale1{}, bias1{};
    v_f32x8 vzero = v_set1_f32x8(0.0f);
    v_f32x8 vqinv{}, vqz{}, vqmin{}, vqmax{}, vqscale{};
    v_f32x8 vlo{}, vhi{};
    v_f32x8 vthree = v_set1_f32x8(3.0f);
    v_f32x8 vsix = v_set1_f32x8(6.0f);
    v_f32x8 vhs_scale{};

    explicit DwI8FusedEpi(const DwI8FusedArgs& args) noexcept : a(args) {
        scale0 = v_load(a.fscale);
        bias0 = v_load(a.fbias);
        if (a.wide16) {
            scale1 = v_load(a.fscale + 8);
            bias1 = v_load(a.fbias + 8);
        } else {
            scale1 = scale0;
            bias1 = bias0;
        }
        const nnops::Epilogue& ep = *a.ep;
        if constexpr (kQdq) {
            vqinv = v_set1_f32x8(1.0f / ep.qdq_scale);
            vqz = v_set1_f32x8(static_cast<float>(ep.qdq_zero_point));
            vqmin = v_set1_f32x8(static_cast<float>(ep.qdq_min));
            vqmax = v_set1_f32x8(static_cast<float>(ep.qdq_max));
            vqscale = v_set1_f32x8(ep.qdq_scale);
        }
        if constexpr (kClip) {
            vlo = v_set1_f32x8(ep.min_clip);
            vhi = v_set1_f32x8(ep.max_clip);
        }
        if constexpr (kAct == nnops::EpilogueActivateType::HardSwish) {
            vhs_scale = v_set1_f32x8(ep.beta / 6.0f);
        }
    }

    inline v_f32x8 apply(v_f32x8 f, const v_f32x8& sc, const v_f32x8& bi) const noexcept
    {
        v_f32x8 v = v_fmadd(f, sc, bi);
        if constexpr (kQdq) {
            v = v_add(v_round_even(v_mul(v, vqinv)), vqz);
            v = v_min(v_max(v, vqmin), vqmax);
            v = v_mul(v_sub(v, vqz), vqscale);
        }
        if constexpr (kClip) {
            v = v_min(v_max(v, vlo), vhi);
        }
        if constexpr (kAct == nnops::EpilogueActivateType::Relu) {
            v = v_relu(v, vzero);
        } else if constexpr (kAct == nnops::EpilogueActivateType::Relu6) {
            v = v_min(v_max(v, vzero), vsix);
        } else if constexpr (kAct == nnops::EpilogueActivateType::HardSwish) {
            v = v_hard_swish(v, vzero, vthree, vsix, vhs_scale);
        }
        return v;
    }

    /// Store 8 channels (one half of a channel block).
    inline void store8(int64_t r, int64_t ow, v_f32x8 f0) const noexcept
    {
        uint8_t* const dst = a.out_base + r * a.out_row_stride + ow * a.C + a.c0;
        const v_f32x8 v0 = apply(f0, scale0, bias0);
        k::dw_i8_requant_store8<uint8_t>(dst, v0, a.inv_out_scale, a.out_zero);
    }

    /// Store 16 channels (two halves).
    inline void store(int64_t r, int64_t ow, v_f32x8 f0, v_f32x8 f1) const noexcept
    {
        uint8_t* const dst = a.out_base + r * a.out_row_stride + ow * a.C + a.c0;
        const v_f32x8 v0 = apply(f0, scale0, bias0);
        k::dw_i8_requant_store8<uint8_t>(dst, v0, a.inv_out_scale, a.out_zero);
        const v_f32x8 v1 = apply(f1, scale1, bias1);
        k::dw_i8_requant_store8<uint8_t>(dst + 8, v1, a.inv_out_scale, a.out_zero);
    }
};

template <bool kQdq, bool kClip, nnops::EpilogueActivateType kAct>
inline void dw_i8_run_fused_x86(const DwI8FusedArgs& a) noexcept
{
#if defined(NNOPS_ARCH_X86_64) && defined(__AVX2__) && defined(__AVXVNNI__)
    const DwI8FusedEpi<kQdq, kClip, kAct> epi(a);
    k::dw_i8_3x3_vnni16<uint8_t>(a.in_c, a.pc, a.rows_here, a.wc8, a.corr, a.in_zp, epi);
#else
    (void)a;
#endif
}

template <bool kQdq, bool kClip, nnops::EpilogueActivateType kAct>
inline void dw_i8_run_fused_arm(const DwI8FusedArgs& a) noexcept
{
#if defined(NNOPS_ARCH_AARCH64)
    const DwI8FusedEpi<kQdq, kClip, kAct> epi(a);
    k::dw_i8_3x3_neon8_fused<uint8_t>(a.in_c, a.pc, a.rows_here, a.wc8, a.corr, a.in_zp,
                                      epi);
#else
    (void)a;
#endif
}

template <bool kQdq, bool kClip, bool kArm>
inline bool dw_i8_run_fused_act(const DwI8FusedArgs& a) noexcept
{
    switch (a.ep->type) {
    case nnops::EpilogueActivateType::None:
        if constexpr (kArm) {
            dw_i8_run_fused_arm<kQdq, kClip, nnops::EpilogueActivateType::None>(a);
        } else {
            dw_i8_run_fused_x86<kQdq, kClip, nnops::EpilogueActivateType::None>(a);
        }
        return true;
    case nnops::EpilogueActivateType::Relu:
        if constexpr (kArm) {
            dw_i8_run_fused_arm<kQdq, kClip, nnops::EpilogueActivateType::Relu>(a);
        } else {
            dw_i8_run_fused_x86<kQdq, kClip, nnops::EpilogueActivateType::Relu>(a);
        }
        return true;
    case nnops::EpilogueActivateType::Relu6:
        if constexpr (kArm) {
            dw_i8_run_fused_arm<kQdq, kClip, nnops::EpilogueActivateType::Relu6>(a);
        } else {
            dw_i8_run_fused_x86<kQdq, kClip, nnops::EpilogueActivateType::Relu6>(a);
        }
        return true;
    case nnops::EpilogueActivateType::HardSwish:
        if constexpr (kArm) {
            dw_i8_run_fused_arm<kQdq, kClip, nnops::EpilogueActivateType::HardSwish>(a);
        } else {
            dw_i8_run_fused_x86<kQdq, kClip, nnops::EpilogueActivateType::HardSwish>(a);
        }
        return true;
    default:
        return false;
    }
}

template <bool kArm>
inline bool dw_i8_fused_dispatch(const DwI8FusedArgs& a) noexcept
{
    const nnops::Epilogue& ep = *a.ep;
    constexpr float kInf = std::numeric_limits<float>::infinity();
    const bool qdq = ep.qdq_scale > 0.0f;
    const bool clip = ep.min_clip > -kInf || ep.max_clip < kInf;
    if (qdq) {
        return clip ? dw_i8_run_fused_act<true, true, kArm>(a)
                    : dw_i8_run_fused_act<true, false, kArm>(a);
    }
    return clip ? dw_i8_run_fused_act<false, true, kArm>(a)
                : dw_i8_run_fused_act<false, false, kArm>(a);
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
    constexpr int64_t kBlk = k::kDwI8Lanes;
    const int64_t nblocks = (C + kBlk - 1) / kBlk;

    const int64_t OD = (srank == 3) ? output.shape(1) : 1;
    const int64_t OH = output.shape(srank - 1);
    const int64_t OW = output.shape(srank);

    const int64_t taps = attrs.kernel_size[0] * attrs.kernel_size[1] * attrs.kernel_size[2];
    if (taps > k::kMaxQuantTaps) {
        return Status::unsupported; // the centered-weight buffer is sized for 9x9x9
    }

    const auto& in_qp = input.quant_params();
    const auto& out_qp = output.quant_params();
    const auto& w_qp = weight.quant_params();
    if (w_qp.granularity != QuantGranularity::PerChannel || w_qp.scale_data == nullptr) {
        return Status::invalid_argument;
    }
    const float in_scale = in_qp.scale;
    const int32_t in_zp = in_qp.zero_point;
    const float out_scale = out_qp.scale;
    const float out_zero = static_cast<float>(out_qp.zero_point);
    const float inv_out_scale = 1.0f / out_scale;

    const k::DwConvParams p = dwconv_params(attrs, input, output);

    auto* out_ptr = output.ptr<OutT>();
    const auto* in_ptr = input.ptr<InT>();
    const auto* w_ptr = weight.ptr<WT>();
    const auto* b_ptr = has_bias ? inputs[2].ptr<BiasT>() : nullptr;

    const int64_t out_d_stride = OH * p.out_row_stride;
    const int64_t hgroups = (OH + 3) / 4;
    const int64_t in_rows = 4 * p.SH + (p.KH - 1) * p.DH; // rows a group reads
    const int64_t strip = conv_strip_cols(in_rows, C, static_cast<int64_t>(sizeof(InT)), OW,
                                          p.KW, p.DW, p.SW);
    const int64_t strips = (OW + strip - 1) / strip;
    const int64_t groups = N * OD * hgroups * strips;
    const int64_t cchunks = conv_channel_chunks(groups, nblocks, ctx.cpu.thread_count());
    const int64_t blocks_per = (nblocks + cchunks - 1) / cchunks;

    // Per-worker int32 tile: [4 rows][strip columns][8 lanes]. A task owns its
    // strip and channel block, so the tile is private to the thread slot.
    const int64_t slots = std::max<int64_t>(ctx.cpu.thread_slot_count(), 1);
    ScratchArray<int32_t> tiles(ctx);
    if (!tiles.reset(static_cast<size_t>(slots * 4 * strip * kBlk))) {
        return Status::out_of_memory;
    }
    int32_t* const tile_base = tiles.data();

    // The straight-line 3x3 needs one depth plane, no dilation and stride 1/2.
    const bool tile_3x3 = p.KD == 1 && p.KH == 3 && p.KW == 3 && p.DH == 1 && p.DW == 1 &&
                          (p.SH == 1 || p.SH == 2) && p.ID == 1 && p.PD == 0;

    ctx.cpu.run(0, groups * cchunks, [&](int64_t tid) {
        const ConvGridPos gp = conv_grid_pos(tid, strips, hgroups, OD, cchunks);

        k::DwConvParams pc = p;
        pc.od = gp.od;
        pc.oh = gp.hg * 4;
        pc.ow0 = gp.st * strip;
        pc.ow_end = std::min(pc.ow0 + strip, OW);

        const InT* const in_img = in_ptr + gp.n * p.ID * p.in_d_stride;
        OutT* const out_rows = out_ptr + gp.n * OD * out_d_stride + gp.od * out_d_stride +
                               pc.oh * p.out_row_stride;

        const int64_t rows_here = std::min<int64_t>(4, OH - pc.oh);
        const int64_t slot =
            ctx.cpu.thread_slot_count() > 0 ? ctx.cpu.current_thread_id() % slots : 0;
        int32_t* const tile = tile_base + slot * (4 * strip * kBlk);
        const int64_t tile_cols = strip;

        const int64_t blk0 = gp.cc * blocks_per;
        const int64_t blk1 = std::min(blk0 + blocks_per, nblocks);
        for (int64_t blk = blk0; blk < blk1; ++blk) {
            const int64_t c0 = blk * kBlk;
            const int64_t lanes = std::min<int64_t>(kBlk, C - c0);
            const WT* const w_blk = w_ptr + c0;
            const BiasT* const b_blk = b_ptr ? b_ptr + c0 : nullptr;
            const int32_t* const w_zp =
                w_qp.zero_point_data ? w_qp.zero_point_data + c0 : nullptr;
#if defined(NNOPS_ARCH_X86_64) && defined(__AVX2__) && defined(__AVXVNNI__)
            if constexpr (std::is_same_v<InT, uint8_t> && std::is_same_v<WT, int8_t> &&
                          std::is_same_v<OutT, uint8_t>) {
                const bool vec_epi = epilogue_vector_exact(attrs.epilogue);
                const auto act = attrs.epilogue.type;
                const bool act_ok =
                    act == nnops::EpilogueActivateType::None ||
                    act == nnops::EpilogueActivateType::Relu ||
                    act == nnops::EpilogueActivateType::Relu6 ||
                    act == nnops::EpilogueActivateType::HardSwish;
                if (tile_3x3 && blk + 1 < blk1 && c0 + 16 <= C && !pre_act && !add_to &&
                    vec_epi && act_ok) {
                    alignas(32) int8_t wc8_16[k::kMaxQuantTaps * 16];
                    int32_t wsum16[16] = {};
                    bool fits_s8 = true;
                    for (int64_t t = 0; t < taps && fits_s8; ++t) {
                        for (int64_t l = 0; l < 16; ++l) {
                            const int32_t wz = w_zp ? w_zp[l] : 0;
                            const int32_t v =
                                static_cast<int32_t>(w_blk[t * C + l]) - wz;
                            if (v < -128 || v > 127) {
                                fits_s8 = false;
                                break;
                            }
                            wc8_16[t * 16 + l] = static_cast<int8_t>(v);
                            wsum16[l] += v;
                        }
                    }
                    if (fits_s8) {
                        alignas(32) int32_t corr16[16];
                        for (int l = 0; l < 16; ++l) {
                            corr16[l] = -in_zp * wsum16[l];
                        }
                        alignas(32) float fscale16[16];
                        alignas(32) float fbias16[16];
                        for (int l = 0; l < 16; ++l) {
                            fscale16[l] = in_scale * w_qp.scale_data[c0 + l];
                            fbias16[l] = b_ptr ? s_load(b_ptr + c0 + l) : 0.0f;
                        }
                        DwI8FusedArgs fa{};
                        fa.in_c = in_img + c0;
                        fa.pc = pc;
                        fa.rows_here = rows_here;
                        fa.wc8 = wc8_16;
                        fa.corr = corr16;
                        fa.in_zp = in_zp;
                        fa.out_base = out_rows;
                        fa.out_row_stride = p.out_row_stride;
                        fa.C = C;
                        fa.c0 = c0;
                        fa.fscale = fscale16;
                        fa.fbias = fbias16;
                        fa.inv_out_scale = inv_out_scale;
                        fa.out_zero = out_zero;
                        fa.ep = &attrs.epilogue;
                        fa.wide16 = true;
                        if (dw_i8_fused_dispatch<false>(fa)) {
                            ++blk; // skip the paired block
                            continue;
                        }
                    }
                }
            }
#endif

            // Center this block's taps into dense eight-lane rows. The int16
            // copy is the general-mode weight; on AArch64 an s8 copy is built
            // alongside it and the fast mode is taken only if every live
            // centered value fits s8.
            alignas(32) int16_t wc16[k::kMaxQuantTaps * kBlk];
#if defined(NNOPS_ARCH_AARCH64) || (defined(NNOPS_ARCH_X86_64) && defined(__AVX2__))
            bool fast_ok = true;
            bool paired = true;
            int32_t wsum[kBlk] = {};
#endif
#if defined(NNOPS_ARCH_AARCH64)
            alignas(32) int8_t wc8[k::kMaxQuantTaps * kBlk];
#endif
            for (int64_t t = 0; t < taps; ++t) {
                for (int64_t l = 0; l < kBlk; ++l) {
                    int16_t cw = 0;
                    if (l < lanes) {
                        const int32_t wz = w_zp ? w_zp[l] : 0;
                        const int32_t v =
                            static_cast<int32_t>(w_blk[t * C + l]) - wz;
                        cw = static_cast<int16_t>(v);
#if defined(NNOPS_ARCH_AARCH64) || (defined(NNOPS_ARCH_X86_64) && defined(__AVX2__))
                        wsum[l] += v;
#endif
#if defined(NNOPS_ARCH_AARCH64)
                        if (v < -128 || v > 127) {
                            fast_ok = false;
                        }
                        if (v == -128) {
                            paired = false; // a pair of 16384 products overflows int16
                        }
                        wc8[t * kBlk + l] = static_cast<int8_t>(v);
#endif
                    }
#if defined(NNOPS_ARCH_AARCH64)
                    else {
                        wc8[t * kBlk + l] = 0;
                    }
#endif
                    wc16[t * kBlk + l] = cw;
                }
            }

            int32_t corr[kBlk] = {};
#if defined(NNOPS_ARCH_AARCH64) || (defined(NNOPS_ARCH_X86_64) && defined(__AVX2__))
            // Fast mode centers a u8 activation by 128 (XOR 0x80) and an s8
            // activation by 0; move the remaining zero-point difference into a
            // per-channel integer correction seeded into the accumulator.
            constexpr int32_t kInputOffset = std::is_same_v<InT, uint8_t> ? 128 : 0;
            for (int64_t l = 0; l < kBlk; ++l) {
                corr[l] = (l < lanes) ? (kInputOffset - in_zp) * wsum[l] : 0;
            }
#endif

            const InT* const in_blk = in_img + c0;
            const bool full = lanes == kBlk;
#if defined(NNOPS_ARCH_AARCH64)
            if constexpr (std::is_same_v<InT, uint8_t> && std::is_same_v<WT, int8_t> &&
                          std::is_same_v<OutT, uint8_t>) {
                const bool vec_epi = epilogue_vector_exact(attrs.epilogue);
                const auto act = attrs.epilogue.type;
                const bool act_ok =
                    act == nnops::EpilogueActivateType::None ||
                    act == nnops::EpilogueActivateType::Relu ||
                    act == nnops::EpilogueActivateType::Relu6 ||
                    act == nnops::EpilogueActivateType::HardSwish;
                if (tile_3x3 && fast_ok && paired && full && !pre_act && !add_to &&
                    vec_epi && act_ok) {
                    alignas(32) float fscale8[8];
                    alignas(32) float fbias8[8];
                    for (int l = 0; l < 8; ++l) {
                        fscale8[l] = in_scale * w_qp.scale_data[c0 + l];
                        fbias8[l] = b_ptr ? s_load(b_ptr + c0 + l) : 0.0f;
                    }
                    DwI8FusedArgs fa{};
                    fa.in_c = in_img + c0;
                    fa.pc = pc;
                    fa.rows_here = rows_here;
                    fa.wc8 = wc8;
                    fa.corr = corr;
                    fa.in_zp = in_zp;
                    fa.out_base = out_rows;
                    fa.out_row_stride = p.out_row_stride;
                    fa.C = C;
                    fa.c0 = c0;
                    fa.fscale = fscale8;
                    fa.fbias = fbias8;
                    fa.inv_out_scale = inv_out_scale;
                    fa.out_zero = out_zero;
                    fa.ep = &attrs.epilogue;
                    fa.wide16 = false;
                    if (dw_i8_fused_dispatch<true>(fa)) {
                        continue;
                    }
                }
            }
            if (fast_ok) {
                if (full) {
                    if (tile_3x3) {
                        k::dw_i8_tile_3x3<true, true>(in_blk, wc8, corr, pc, tile,
                                                       tile_cols, rows_here, lanes, in_zp,
                                                       paired);
                    } else {
                        k::dw_i8_tile_generic<true, true>(in_blk, wc8, corr, pc, tile,
                                                          tile_cols, rows_here, lanes, in_zp,
                                                          paired);
                    }
                } else {
                    if (tile_3x3) {
                        k::dw_i8_tile_3x3<true, false>(in_blk, wc8, corr, pc, tile,
                                                        tile_cols, rows_here, lanes, in_zp,
                                                        paired);
                    } else {
                        k::dw_i8_tile_generic<true, false>(in_blk, wc8, corr, pc, tile,
                                                           tile_cols, rows_here, lanes, in_zp,
                                                           paired);
                    }
                }
            } else
#endif
            {
                if (full) {
                    if (tile_3x3) {
                        k::dw_i8_tile_3x3<false, true>(in_blk, wc16, corr, pc, tile,
                                                        tile_cols, rows_here, lanes, in_zp,
                                                        false);
                    } else {
                        k::dw_i8_tile_generic<false, true>(in_blk, wc16, corr, pc, tile,
                                                           tile_cols, rows_here, lanes, in_zp,
                                                           false);
                    }
                } else {
                    if (tile_3x3) {
                        k::dw_i8_tile_3x3<false, false>(in_blk, wc16, corr, pc, tile,
                                                         tile_cols, rows_here, lanes, in_zp,
                                                         false);
                    } else {
                        k::dw_i8_tile_generic<false, false>(in_blk, wc16, corr, pc, tile,
                                                            tile_cols, rows_here, lanes, in_zp,
                                                            false);
                    }
                }
            }

            // Per-lane value-domain constants: the combined input × weight
            // scale and the bias.
            alignas(32) float fscale[kBlk];
            alignas(32) float fbias[kBlk];
            for (int64_t l = 0; l < kBlk; ++l) {
                if (l < lanes) {
                    fscale[l] = in_scale * w_qp.scale_data[c0 + l];
                    fbias[l] = b_blk ? s_load(b_blk + l) : 0.0f;
                } else {
                    fscale[l] = 0.0f;
                    fbias[l] = 0.0f;
                }
            }

            const bool vec_epi = epilogue_vector_exact(attrs.epilogue);
            if (full && !pre_act && !add_to && vec_epi) {
                DwI8StoreRowArgs<OutT> sa{};
                sa.rows_here = rows_here;
                sa.ow0 = pc.ow0;
                sa.ow_end = pc.ow_end;
                sa.out_rows = out_rows;
                sa.out_row_stride = p.out_row_stride;
                sa.C = C;
                sa.c0 = c0;
                sa.tile = tile;
                sa.tile_cols = tile_cols;
                sa.vscale = v_load(fscale);
                sa.vbias = v_load(fbias);
                sa.ep = &attrs.epilogue;
                sa.inv_out_scale = inv_out_scale;
                sa.out_zero = out_zero;
                if (dw_i8_store_specialized<OutT, kFpOut>(sa)) {
                    continue;
                }
            }
            for (int64_t r = 0; r < rows_here; ++r) {
                OutT* const orow = out_rows + r * p.out_row_stride;
                const int32_t* const trow = tile + r * tile_cols * kBlk;
                for (int64_t ow = pc.ow0; ow < pc.ow_end; ++ow) {
                    const int32_t* const tptr = trow + (ow - pc.ow0) * kBlk;
                    OutT* const dst = orow + ow * C + c0;
                    if (lanes == kBlk) {
                        const v_f32x8 val = k::dw_i8_dequant8(tptr, fscale, fbias);
                        if (!pre_act && !add_to && vec_epi) {
                            const v_f32x8 e =
                                nnops::backend::cpu::apply_epilogue_vec(
                                    attrs.epilogue, static_cast<const float*>(nullptr), val);
                            if constexpr (kFpOut) {
                                v_store_f32(dst, e);
                            } else {
                                k::dw_i8_requant_store8<OutT>(dst, e, inv_out_scale,
                                                              out_zero);
                            }
                        } else {
                            alignas(32) float buf[kBlk];
                            v_store(buf, val);
                            if (pre_act) {
                                for (int64_t l = 0; l < kBlk; ++l) {
                                    buf[l] += old_value(dst + l, out_scale, out_zero);
                                }
                            }
                            if (vec_epi) {
                                v_store(buf, nnops::backend::cpu::apply_epilogue_vec(
                                                 attrs.epilogue,
                                                 static_cast<const float*>(nullptr),
                                                 v_load(buf)));
                            } else {
                                for (int64_t l = 0; l < kBlk; ++l) {
                                    buf[l] = nnops::apply_epilogue(attrs.epilogue, buf[l]);
                                }
                            }
                            if (add_to) {
                                for (int64_t l = 0; l < kBlk; ++l) {
                                    buf[l] += old_value(dst + l, out_scale, out_zero);
                                }
                            }
                            if constexpr (kFpOut) {
                                v_store_f32(dst, v_load(buf));
                            } else {
                                k::quant_kernel::requantize_8<OutT>(dst, buf, inv_out_scale,
                                                                    out_zero);
                            }
                        }
                    } else {
                        for (int64_t l = 0; l < lanes; ++l) {
                            float v = static_cast<float>(tptr[l]) * fscale[l] + fbias[l];
                            if (pre_act) {
                                v += old_value(dst + l, out_scale, out_zero);
                            }
                            v = nnops::apply_epilogue(attrs.epilogue, v);
                            if (add_to) {
                                v += old_value(dst + l, out_scale, out_zero);
                            }
                            if constexpr (kFpOut) {
                                s_store(dst + l, v);
                            } else {
                                const int32_t q = static_cast<int32_t>(
                                                      std::nearbyintf(v * inv_out_scale)) +
                                                  static_cast<int32_t>(out_zero);
                                constexpr int32_t kLo = std::is_same_v<OutT, uint8_t> ? 0 : -128;
                                constexpr int32_t kHi = std::is_same_v<OutT, uint8_t> ? 255 : 127;
                                const int32_t qi = std::min(std::max(q, kLo), kHi);
                                dst[l] = static_cast<OutT>(qi);
                            }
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
/// QDQ graph pairs a u8 activation with an s8 weight — and each is centered
/// with its own zero point.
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
