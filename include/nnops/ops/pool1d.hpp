#pragma once
/// @file pool1d.hpp
/// @brief Pool1D — max/average pooling over one spatial axis (NWC).
///
/// The 2D pooling kernel with a 1-wide second spatial axis: [N, L, C] is lifted
/// to [N, 1, L, C] and Pooling is called with a window of {1, K}. The lift keeps
/// the caller's pitch and layout, so the window walk, the auto-pad resolution
/// and the strip split are the 2D ones.
///
/// The output's layout follows the input's (NWC). f32/f16 (and bf16 where
/// carried) and the quantized s8/u8 pairs are supported (adaptive pooling is
/// float-only); the lane is the channel.
///
/// global pools the whole signal to [N, 1, C]. Adaptive (`output_size > 0`)
/// walks PyTorch's floor/ceil windows over the L axis, splitting over output
/// rows, which for a 1-wide width is one task per batch item — so adaptive
/// pooling stays sequential at N = 1.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

enum class Pool1DType : uint8_t {
    Max,
    Average,
};

struct Pool1DAttributes {
    Pool1DType type = Pool1DType::Max;

    int64_t kernel_shape = 2;
    int64_t stride = 1;
    /// Symmetric padding, the shorthand for both ends.
    int64_t padding = 0;

    /// Explicit leading/trailing pad; setting either nonzero switches to this
    /// form (see detail/padding.hpp).
    int64_t padding_begin = 0;
    int64_t padding_end = 0;

    int64_t dilation = 1;

    /// If true, exclude padded positions from the average (Average only).
    bool exclude_pad = false;

    /// Round the output length up instead of down (ONNX ceil_mode); a window
    /// that would start in the trailing padding is dropped. Only read with
    /// auto_pad NOTSET.
    bool ceil_mode = false;

    enum class AutoPad : uint8_t {
        NOTSET = 0,
        SAME_UPPER,
        SAME_LOWER,
        VALID,
    };
    AutoPad auto_pad = AutoPad::NOTSET;

    /// If true, add into the existing output buffer instead of overwriting.
    bool add_to = false;

    /// Global pooling: the output length is 1; the window fields are not
    /// consulted. `type` still selects max vs mean.
    bool global = false;

    /// Adaptive pooling: the output length, 0 means the fixed window fields
    /// decide. The window of output index o spans input
    /// [floor(o·I/O), ceil((o+1)·I/O)).
    int64_t output_size = 0;

    bool adaptive() const noexcept { return output_size > 0; }
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor; [N, IL, C] -> [N, OL, C], global -> [N, 1, C].
Status pool1d_output_desc(const Pool1DAttributes& attrs, const TensorDesc& input,
                          TensorDesc& out);

/// Execute. The rank-3 call lifts to the 2D pooling kernel with a 1-wide
/// second spatial axis.
Status pool1d(const Pool1DAttributes& attrs, TensorView& out, TensorView input,
              const ComputeContext& ctx = {});

}  // namespace nnops
