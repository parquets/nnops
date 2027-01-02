#pragma once
/// @file depthwise_conv.hpp
/// @brief DepthwiseConv operator — per-channel 2D/3D convolution on NHWC/NDHWC.
///
/// One weight per input channel and no cross-channel mixing — the first half of
/// a depthwise-separable convolution. The output has the input's channel count
/// and layout; the optional bias is [C].
///
/// The spatial rank comes from the input rank: rank 4 is 2D
/// (Input [N, IH, IW, C], Weight HWCM [KH][KW][C]), rank 5 is 3D
/// (Input [N, ID, IH, IW, C], Weight [KD][KH][KW][C]).
///
/// The route reads the raw HWCM weight: every tap is a contiguous run of C
/// channels, the pattern the channel-lane kernel loads as one vector. It covers
/// f32/f16 (and bf16 where the backend carries it) and the quantized s8/u8 pairs
/// (PerTensor activation, PerChannel weight), whose destination is either
/// integer (requantized with the output QuantParams) or fp (the dequantizing
/// store, which keeps the f32 accumulate and converts once).
///
/// The bias, the epilogue and the add_to residual all run in the output's domain,
/// and `residual_pre_activation` folds the destination's old contents into the
/// sum before the clamp and the activation on the CPU routes and the CUDA fp
/// route. The quantized pair's bias is f32 on an integer destination and the
/// destination's own fp type on an fp one.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/core/epilogue.hpp"
#include <array>
#include <cstdint>
#include <span>

namespace nnops {

/// The spatial arrays are size 3, [KD, KH, KW]; for a 2D input KD must be 1 and
/// PD 0 (invalid_argument otherwise), while SD and DD are ignored.
struct DepthwiseConvAttributes {
    std::array<int64_t, 3> kernel_size = {1, 1, 1};

    std::array<int64_t, 3> stride = {1, 1, 1};

    std::array<int64_t, 3> dilation = {1, 1, 1};

    std::array<int64_t, 3> padding = {0, 0, 0};

    Epilogue epilogue{};

    /// Accumulate into the existing output instead of overwriting (residual).
    bool add_to = false;

    /// Order of the add_to term relative to the epilogue:
    ///   false: y = epilogue(conv) + residual
    ///   true:  y = epilogue(conv + residual)
    /// The pre-activation form is the ResNet block's `relu(dwconv + shortcut)`,
    /// which otherwise needs a separate add and activation. Only meaningful with
    /// add_to. The CPU routes implement it — fp and the quantized s8/u8 pair —
    /// as does the CUDA fp kernel; the CUDA quantized kernel refuses add_to
    /// altogether rather than adding the residual on the wrong side.
    bool residual_pre_activation = false;

    static constexpr int64_t spatial_rank(int64_t input_rank) noexcept {
        return input_rank - 2;  // 4→2, 5→3
    }
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor; descriptor-only, no allocation, no data read. The spatial
/// rank follows the input rank (4→2D, 5→3D).
Status depthwise_conv_output_desc(const DepthwiseConvAttributes& attrs,
                                  const TensorDesc& input, const TensorDesc& weight,
                                  const TensorDesc& bias, TensorDesc& out);

/// Execute: every buffer is the caller's; bias may be an empty view. The weight
/// is read raw — the HWCM [KH][KW][C] order has no packed form.
Status depthwise_conv(const DepthwiseConvAttributes& attrs, TensorView& out,
                      TensorView input, TensorView weight, TensorView bias,
                      const ComputeContext& ctx = {});

}  // namespace nnops
