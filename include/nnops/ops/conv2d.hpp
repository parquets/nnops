#pragma once
/// @file conv2d.hpp
/// @brief 2D convolution over NHWC activations.
///
/// Input [N, IH, IW, IC] (channel-last), weight HWIO [KH, KW, IC/G, OC] — there
/// the tensor's *shape* is the weight itself — output [N, OH, OW, OC], bias
/// [OC]. The activation and the weight order must pair (see validate()). Groups
/// and dilation are supported. The prepack pair also accepts the ONNX/PyTorch
/// OIHW [OC, IC/G, KH, KW] raw filter directly; both orders fill the same
/// PackedHWIO / Winograd U blob, which is what compute() then consumes.
///
/// Data types: f32/f16 (and bf16 where the backend carries it) on every input
/// and output (the floating-point route), or the quantized route — an s8
/// weight with per-channel QuantParams against a u8/s8/f16/f32 activation with
/// per-tensor QuantParams, producing fp or s8/u8 output (see output_dtype and
/// is_quantized_conv2d()). The bias dtype follows the output: [OC] in the
/// output's fp dtype on an fp destination, [OC] int32 (the raw accumulate,
/// added before the activation, never scaled) or f32 (which routes the
/// write-back through the float path) on s8/u8.
///
/// Routes are explicit. ImplicitGemm is the general tiled im2col + GEMM path and
/// handles any geometry, with a raw weight or its packed panels. Winograd is
/// the F(2x2, 3x3) or F(4x4, 3x3) fast path, valid only for k3s1 at any
/// dilation and only when conv2d() is handed the transform-domain U from
/// conv2d_prepack_weight(), not the raw weight. Depthwise is the groups == OC
/// and IC/G == 1 case (groups > 1) and reads the raw [KH][KW][1][OC] weight;
/// it serves the fp pair and the quantized pair on both backends: an s8/u8
/// weight against a pre-quantized u8/s8 activation, with an fp or integer
/// destination on the CPU (and an fp or integer destination, but no residual
/// stage, on CUDA's s8-filter twin). A weight that does not belong to the named
/// route is refused at the call's entry, never silently rerouted. Shape
/// inference is unaffected: conv2d_output_desc reads the raw weight, so the
/// caller passes the raw weight there and U only to compute.
///
/// winograd_applicable() is the library's recommendation, not a validity gate:
/// a caller that wants Winograd anyway sets algorithm = Winograd. It requires
/// k3s1, at least 32 input channels per group, and a 7x7 plane floor — for a
/// dilated kernel, the floor applies to the input plane decimated by the
/// dilation (floor(IH/d) × floor(IW/d), integer division), because the d×d
/// phases are each an ordinary 3×3 convolution on their own subgrid. The
/// transforms cost a fixed amount per tile per channel, so the 2.25x multiply
/// saving needs wide K to pay for them (a wash at 8 channels, ~1.2x at 32,
/// 1.5-1.6x at 128-256). The spatial pose has
/// no deinterleaving load, no strided column store and no 8-lane tile packing
/// (its tiles are flattened, so a 7x7 plane's 16 tiles are exactly 16), and
/// beats the implicit GEMM at every IC >= 32 shape down to 7x7: 0.50-0.59x of
/// its time at 1 thread, and 2.2 ms of ResNet-18's 21.3 ms (7x7, 512->512) once
/// the floor lets it in.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/core/epilogue.hpp"
#include "nnops/detail/padding.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>

namespace nnops {

/// Convolution route the caller asks for. There is no inference from the weight
/// shape: the caller names the route, and validate() refuses a weight that does
/// not belong to it.
enum class ConvAlgorithm : uint8_t {
    ImplicitGemm = 0,  ///< Tiled im2col + GEMM (any geometry, raw or packed weight)
    Winograd,          ///< F(2×2, 3×3) / F(4×4, 3×3), k3s1 (any dilation), requires prepacked U
    Depthwise,         ///< groups == OC and IC/G == 1 (groups > 1), raw [KH][KW][1][OC] weight
};

/// Winograd transform order (the output tile side). Recommend lets the prepack
/// query choose from the activation plane and the team size.
enum class WinogradOrder : uint8_t {
    Recommend = 0,  ///< wino_pick_order() decides at prepack time
    F23 = 2,        ///< F(2×2, 3×3): 16 transform positions, 4×4 window
    F43 = 4,        ///< F(4×4, 3×3): 36 transform positions, 6×6 window
};

/// True when the weight dtype selects the quantized route; the CPU backend
/// dispatches on this predicate.
inline constexpr bool is_quantized_conv2d(DataType weight_dtype) noexcept {
    return weight_dtype == DataType::s8;
}

/// Attributes describing a 2D convolution.
struct Conv2DAttributes {
    std::array<int64_t, 2> kernel_size = {1, 1};
    std::array<int64_t, 2> stride = {1, 1};
    std::array<int64_t, 2> dilation = {1, 1};
    /// Symmetric zero-padding [PH, PW], the shorthand for both ends.
    std::array<int64_t, 2> padding = {0, 0};

    /// ONNX's explicit `pads = [top, left, bottom, right]`, split by end.
    /// Setting any entry of either array switches the operator to this explicit
    /// form (a zero then means no pad on that side); see detail/padding.hpp.
    /// The implicit-GEMM and depthwise routes support it. Winograd keeps its
    /// k3s1 symmetric-padding-only restriction and rejects any explicit
    /// padding form.
    std::array<int64_t, 2> padding_begin = {0, 0};
    std::array<int64_t, 2> padding_end = {0, 0};

    int64_t groups = 1;

    enum class AutoPad : uint8_t {
        NOTSET = 0,
        SAME_UPPER,
        SAME_LOWER,
        VALID,
    };
    AutoPad auto_pad = AutoPad::NOTSET;

    /// Write-back post-processing: the Q→DQ round trip when the caller folded
    /// one, the clip, the activation, then the requantize.
    ///
    /// On an s8/u8 destination a *plain* epilogue (None, or Relu alone) runs on
    /// the int32 accumulate before the requant, which is the cheapest form.
    /// Anything else — a round trip, a clip bound, another activation — needs
    /// the value as a float, so the write-back dequantizes, applies the
    /// epilogue and requantizes through the destination's QuantParams; a bias
    /// may be f32 as well as int32 (an f32 bias also takes the float path; see
    /// the bias rules under output_dtype). It is the same sequence the fp
    /// destination applies, and the route stays the same one.
    Epilogue epilogue{};

    /// Accumulate into the existing output instead of overwriting (residual
    /// connections without a separate add kernel).
    bool add_to = false;

    /// Order of the add_to term relative to the epilogue:
    ///   false: y = epilogue(conv) + residual
    ///   true:  y = epilogue(conv + residual)
    /// The pre-activation form is the ResNet block's `relu(conv + shortcut)`,
    /// which otherwise needs a separate add and activation. Only meaningful with
    /// add_to. The routes that hold a float at that point implement it — the fp
    /// routes on CPU and CUDA, Winograd's dynamic-quant route and the CPU
    /// depthwise quantized store (either destination) — while the quantized
    /// implicit GEMM and the CUDA quantized routes refuse add_to altogether.
    bool residual_pre_activation = false;

    // ---- quantized route (is_quantized_conv2d(weight): s8 weights) ----------
    // Mirror MatMul's two attributes: same names, same meaning; ignored on the
    // floating-point route.

    /// Quantized-route output dtype.
    ///   f32 (default) / f16: dequantize the int32 accumulate. With an fp
    ///                        activation the output follows the activation's
    ///                        dtype and this value is ignored — the two must be
    ///                        one float type, so an f16 activation against an
    ///                        f32 output (or the reverse) is unsupported, not
    ///                        converted. With a pre-quantized (u8/s8) activation
    ///                        this value is honoured.
    ///   s8 / u8:             requantize with the output's QuantParams (scale
    ///                        s_w·s_x/out_scale, rounded to nearest-even,
    ///                        clamped to the storage range; the product is f32).
    ///                        Honoured for every activation dtype. The bias is
    ///                        int32 (the raw accumulate) or f32; an f32 bias or
    ///                        an epilogue that needs a float (a round trip, a
    ///                        clip bound, another activation) routes the
    ///                        write-back through the float path, where the
    ///                        bias is added to the dequantized value.
    /// Any other value is refused by the kernel plan (s32 included: the raw
    /// MatMulInteger destination exists on MatMul, not on Conv2D).
    DataType output_dtype = DataType::f32;

    /// Integer storage an fp activation is quantized to inside the kernel, per
    /// im2col tile: s8 (default) or u8, selecting the clamp range and zero-point
    /// convention. Only read when the activation is f32/f16.
    DataType act_quant_dtype = DataType::s8;

    /// Route. The caller picks it; `ImplicitGemm` is the universal route and is
    /// the default. `Winograd` requires a k3s1 fp weight (any dilation) and the
    /// U blob from conv2d_prepack_weight(); `Depthwise` requires groups == OC
    /// and IC/G == 1 (groups > 1) and the raw [KH][KW][1][OC] weight. A weight
    /// that does not belong to the named route is refused at validate(), never
    /// silently rerouted.
    ConvAlgorithm algorithm = ConvAlgorithm::ImplicitGemm;

    /// Winograd transform order. Recommend (the default) lets the prepack query
    /// choose from the activation plane and the team size — F(4,3) from a 28x28
    /// plane up at any team size, and from 14x14 on four workers or fewer. The
    /// pinned values are the caller's override: F(4,3) rounds an f16 GEMM ~8x
    /// the output, so a layer that needs the accuracy pins F23; small planes or
    /// a benchmark may pin either. Only read when algorithm is Winograd; the
    /// order is baked into the U blob, so the call cannot disagree with it.
    WinogradOrder winograd_order = WinogradOrder::Recommend;

    /// Winograd's dynamically quantized activation route (k3s1, NHWC). Opt-in,
    /// and only with algorithm == Winograd. The prepack transforms the filter in
    /// f32 and requantizes it per (position, output channel) to s8, so the U blob
    /// is a quarter of the f32 one; compute() fuses each tile position's absmax
    /// into the input transform, quantizes V to s8 per row, runs the int8 MMA and
    /// dequantizes before the output transform. The activation must be f32/f16
    /// and the output follows the activation's dtype (the fp epilogue, bias and
    /// residual forms apply). The transform order is still baked into the U, so
    /// winograd_order is read as usual. Refused for a pre-quantized activation
    /// and for an s8/u8 destination.
    ///
    /// This route is F(2,3) only and prices against both the int8 implicit GEMM
    /// and the fp Winograd. Measured on an i5-13600KF (uniform-random data,
    /// sums over the 20 k3s1 shapes; 1 skipped because IC=3 has no kc%4
    /// divisor), with the packed-A MMA:
    ///   - vs the int8 implicit route on the same s8 filter: f32 0.68x / 0.74x /
    ///     0.68x at 1/4/20 threads (at 20 threads: 18 win, 0 lose, 2 tie), f16
    ///     0.71x / 0.77x / 0.69x.
    ///   - vs the fp Winograd route on the same fp weights: f32 0.48x / 0.50x /
    ///     0.47x and f16 0.30x / 0.31x / 0.33x.
    /// The activation absmax is fused into the input transform, the dequant into
    /// the output transform (no fp M copy), and V is packed into the MMA's A
    /// panels per (position, k block). Accuracy against the dequantized-filter
    /// direct convolution (relative L1, per-row V scales): ~1.2%. F(4,3)
    /// measured ~5.9% and is refused — its output combines 36 positions, so
    /// per-position quantization noise stands out more than its extra multiply
    /// saving repays.
    bool winograd_dynamic_quant = false;
};

/// Recommendation, not a validity gate: true when Winograd is expected to pay
/// on this geometry. A caller that wants it anyway sets algorithm = Winograd.
///
/// This is the fp route's fence. The dynamic-quant route prices against the
/// int8 implicit GEMM instead and has its own crossover; use
/// winograd_dynamic_quant_applicable() (or conv2d_recommend_attrs(), which
/// resolves the flag with it) rather than this function when that route is on
/// the table.
inline bool winograd_applicable(const Conv2DAttributes& attrs,
                                int64_t ic_per_group, int64_t ih, int64_t iw)
{
    constexpr int64_t floor = 7;
    // A dilated 3×3 is decomposed into d_h×d_w phases, each an ordinary 3×3
    // conv on a decimated subgrid, so the transforms and the multiply saving
    // are unchanged — but the tile grid is now per phase, and what must pay for
    // the per-tile transforms is that *subgrid*. So the plane floor applies to
    // ceil(IH/d_h) × ceil(IW/d_w): at dilation 1 it is the old fence, and heavy
    // dilation (an ASPP 3×3 over a 75×100 plane) correctly falls out — its
    // phases are a few outputs wide and a Winograd tile would be mostly empty.
    const int64_t dil_h = std::max<int64_t>(attrs.dilation[0], 1);
    const int64_t dil_w = std::max<int64_t>(attrs.dilation[1], 1);
    return attrs.kernel_size[0] == 3 && attrs.kernel_size[1] == 3 &&
           attrs.stride[0] == 1 && attrs.stride[1] == 1 &&
           // Winograd's tile walk is symmetric-pad only.
           !has_explicit_padding(attrs) &&
           ic_per_group >= 32 && ih / dil_h >= floor && iw / dil_w >= floor;
}

/// Recommendation, not a validity gate: true when the dynamically quantized
/// Winograd route (Conv2DAttributes::winograd_dynamic_quant) is expected to beat
/// the int8 implicit GEMM on this geometry. Prices the same s8 filter through
/// both routes; a caller comparing it with an fp route should expect more,
/// since the route also takes the activation to s8 (0.47x of fp Winograd).
///
/// The fence is channel- and plane-shaped, and moves with the team: the
/// per-tile transform costs ~1/OC and the output dequant ~1/IC, so a wide pair
/// amortizes both, while the im2col GEMM's gather amortizes on the big planes.
/// Measured on an i5-13600KF and an SM8845 (uniform data, the k3s1 sweep):
///   - a pair with both sides >= 128 wins at every plane and team size
///     measured, 0.38-0.78x of the implicit route;
///   - a 64-wide pair wins on 14x14-and-under planes at one worker, on the
///     28x28-56x56 planes at one worker on x86 (eight on aarch64, where one
///     worker measures 1.12-1.25x), and on 112x112-and-up planes from eight
///     workers on both;
///   - a 32-wide pair only pays on 28x28-and-under planes with a full team
///     (at one worker it ties at 14x14 and loses above it).
/// The losing shapes are 56x56-and-up at 32 wide (1.06-1.25x) and 112x112-and-up
/// at 64 wide below eight workers (1.12-1.39x). Dilation is not recommended: the
/// fence above was measured at dilation 1 and the phase grid a dilated kernel
/// tiles has its own economics. The kernel itself handles any dilation.
bool winograd_dynamic_quant_applicable(const Conv2DAttributes& attrs,
                                       int64_t ic_per_group, int64_t oc_per_group,
                                       int64_t ih, int64_t iw, int num_workers);

/// Recommendation, not a validity gate: true when the weight geometry is the
/// depthwise one (groups == OC and IC/G == 1, channel-last).
bool depthwise_applicable(const Conv2DAttributes& attrs, const TensorDesc& weight);

/// The order a prepack would build for this plane and team size. Pure:
/// it depends on nothing else, and the chosen order is observable in the U
/// descriptor's leading dimension (16 for F23, 36 for F43).
///
/// An unknown extent is -1 (the shape-inference convention). The order needs
/// both halves of the plane, so either one being unknown picks F(2,3).
WinogradOrder wino_pick_order(int64_t out_h, int64_t out_w, int num_workers) noexcept;

/// The route the library would recommend: depthwise geometry first, then the
/// dynamic-quant fence when Conv2DAttributes::winograd_dynamic_quant is set,
/// then Winograd where winograd_applicable(), else ImplicitGemm. Assigning the
/// result keeps the decision in the caller's code while the policy stays in one
/// place. This form cannot clear the flag — a caller that sets it should use
/// conv2d_recommend_attrs() so the attributes stay a valid pair.
ConvAlgorithm conv2d_recommend(const Conv2DAttributes& attrs, const TensorDesc& input,
                               const TensorDesc& weight, const ComputeContext& ctx);

/// The same recommendation applied to @p attrs in one step, and the form that
/// owns the winograd_dynamic_quant pair: when the flag is set and
/// winograd_dynamic_quant_applicable() agrees, the route is Winograd with the
/// flag kept; otherwise the flag is cleared (the dq route was not chosen) and
/// the fallback decides — the fp policy for an fp filter, ImplicitGemm for an
/// s8 one (a quantized filter has no fp Winograd, so its im2col GEMM is the
/// route that reads it). The result is always a route/flag pair the call
/// accepts: the depthwise and Winograd branches read the dtypes the kernels
/// run, and @p ctx's backend (only the CPU has Winograd, and only it runs the
/// quantized depthwise). `input` and `weight` are the raw, channel-last
/// descriptors the call itself uses, and @p ctx's worker count is the team the
/// fence is priced for.
void conv2d_recommend_attrs(Conv2DAttributes& attrs, const TensorDesc& input,
                            const TensorDesc& weight, const ComputeContext& ctx);

/// ---- functional API -------------------------------------------------------

/// Output descriptor; descriptor-only, no allocation, no data read.
Status conv2d_output_desc(const Conv2DAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& weight, const TensorDesc& bias, TensorDesc& out);

/// Execute: every buffer is the caller's; bias may be an empty view.
Status conv2d(const Conv2DAttributes& attrs, TensorView& out, TensorView input,
              TensorView weight, TensorView bias, const ComputeContext& ctx = {});

/// Prepack query: the blob to allocate for this route, or unsupported when the
/// route has no packed form (Depthwise, and on CUDA every non-quantized route).
/// `activation` is optional and is read only to pick the Winograd order under
/// WinogradOrder::Recommend; the query reads metadata only. An extent unknown
/// at prepack time is -1 in its dimension (an absent activation is both
/// unknown), and either unknown half resolves the order to F(2,3) — a blob
/// every plane can still use.
Status conv2d_prepack_weight_desc(const Conv2DAttributes& attrs, const TensorView& weight,
                                  std::optional<TensorDesc> activation,
                                  const ComputeContext& ctx, TensorDesc& out);

/// Fill the caller's buffer from the raw weight (HWIO or OIHW). The Winograd
/// order is read back from `dst`'s leading dimension, so the query and the fill
/// cannot disagree. For a quantized ImplicitGemm weight the blob holds the panels and
/// the R_b sums only, so `dst` must carry the source weight's QuantParams —
/// compute() reads the scales back off the blob's view, and a default-built one
/// would dequantize with scale 1.
Status conv2d_prepack_weight(const Conv2DAttributes& attrs, const TensorView& weight,
                             TensorView& dst, const ComputeContext& ctx);

}  // namespace nnops
