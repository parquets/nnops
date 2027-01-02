#pragma once
/// @file pooling.hpp
/// @brief Pooling operator — 2D/3D spatial pooling over NHWC/NDHWC.
///
/// The output's layout follows the input's (NHWC/NDHWC). f32/f16 (and bf16
/// where carried) and the quantized s8/u8 pairs are supported; adaptive
/// pooling is float-only; the kernel lanes the channel. Per-axis arrays are
/// [D, H, W]; a rank-4 (2D) input reads only the H/W entries, a rank-5 (3D)
/// input all three.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <array>
#include <cstdint>
#include <span>

namespace nnops {

enum class PoolingType : uint8_t {
    Max,
    Average,
};

struct PoolingAttributes {
    PoolingType type = PoolingType::Max;

    /// [KD, KH, KW]
    std::array<int64_t, 3> kernel_shape = {2, 2, 2};

    /// [SD, SH, SW]
    std::array<int64_t, 3> stride = {1, 1, 1};

    /// [PD, PH, PW] symmetric padding, the shorthand for both ends.
    std::array<int64_t, 3> padding = {0, 0, 0};

    /// Explicit leading/trailing pad per axis; setting any nonzero entry
    /// switches to this form (see detail/padding.hpp).
    std::array<int64_t, 3> padding_begin = {0, 0, 0};
    std::array<int64_t, 3> padding_end = {0, 0, 0};

    /// [DD, DH, DW]
    std::array<int64_t, 3> dilation = {1, 1, 1};

    /// If true, exclude padded positions from the average (Average only).
    bool exclude_pad = false;

    /// Round the output size up instead of down (ONNX MaxPool/AveragePool
    /// ceil_mode). The last window may then extend past the input's trailing
    /// edge; a window that would *start* in the trailing padding is dropped.
    /// Only read with auto_pad NOTSET. AveragePool keeps its divisor rule:
    /// count_include_pad (exclude_pad false) divides by the full kernel area,
    /// so the phantom positions beyond the image contribute zeros.
    bool ceil_mode = false;

    /// Auto-padding mode.
    enum class AutoPad : uint8_t {
        NOTSET = 0,
        SAME_UPPER,
        SAME_LOWER,
        VALID,
    };
    AutoPad auto_pad = AutoPad::NOTSET;

    /// If true, add into the existing output buffer instead of overwriting.
    bool add_to = false;

    /// Global pooling: every output spatial axis is 1; the window fields
    /// (kernel_shape/stride/padding/dilation/auto_pad) are not consulted.
    /// `type` still selects max vs mean.
    bool global = false;

    /// Adaptive pooling: the output's spatial size, [OD, OH, OW] with a 2D
    /// input reading the last two slots. All zero means the fixed window fields
    /// decide. The window of output index o spans input
    /// [floor(o·I/O), ceil((o+1)·I/O)) — PyTorch's AdaptiveAvgPool, which also
    /// covers the I % O != 0 sizes a fixed kernel/stride cannot express. The
    /// kernel, stride, padding and dilation fields are not consulted.
    std::array<int64_t, 3> output_size = {0, 0, 0};

    bool adaptive() const noexcept { return output_size[2] > 0; }

    /// 2 for a rank-4 input, 3 for rank-5.
    static constexpr int64_t spatial_rank(int64_t input_rank) noexcept {
        return input_rank - 2;  // N, C + spatial dims
    }
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor for the fixed window / global / adaptive forms; 2D:
/// [N, IH, IW, C] -> [N, OH, OW, C], 3D adds a D axis, global -> [N, 1, ..., C].
Status pooling_output_desc(const PoolingAttributes& attrs, const TensorDesc& input,
                           TensorDesc& out);

/// Execute. auto_pad is resolved into explicit leading padding here, before the
/// kernel sees the attributes.
Status pooling(const PoolingAttributes& attrs, TensorView& out, TensorView input,
               const ComputeContext& ctx = {});

}  // namespace nnops
