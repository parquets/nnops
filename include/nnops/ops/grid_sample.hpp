#pragma once
/// @file grid_sample.hpp
/// @brief GridSample operator — 2D/3D sampling at grid points.
///
/// The image tensor is NHWC/NDHWC; the output carries its layout.
/// The grid is a dense f32 tensor of normalized coordinates in [-1, 1]: -1 is
/// the outer left/top/front border and 1 the right/bottom/back one. f32/f16
/// images (bf16 on AArch64 CPU) only.
///
/// 2D: Input [N, IH, IW, C], Grid [N, OH, OW, 2] → Output [N, OH, OW, C]
/// 3D: Input [N, ID, IH, IW, C], Grid [N, OD, OH, OW, 3] → Output [N, OD, OH, OW, C]
///
/// Cubic sampling is 2D-only (ONNX's 4-D case), with the Keys cubic kernel
/// a = -0.75 and per-tap border/reflection/zeros mapping like ONNX Runtime.
///
/// Reference: ONNX GridSample operator (since opset 16).

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

enum class GridSampleMode : uint8_t {
    Bilinear,   ///< Bilinear (2D) / trilinear (3D) interpolation
    Nearest,    ///< Nearest-neighbor interpolation
    Cubic,      ///< Bicubic (2D only), Keys kernel with a = -0.75 (ONNX "cubic")
};

enum class GridSamplePaddingMode : uint8_t {
    Zeros,      ///< Fill with zero for out-of-bounds locations
    Border,     ///< Clamp to the nearest border pixel
    Reflection, ///< Reflect coordinates at the boundaries
};

struct GridSampleAttributes {
    GridSampleMode mode = GridSampleMode::Bilinear;
    GridSamplePaddingMode padding_mode = GridSamplePaddingMode::Zeros;

    /// If true, -1 and 1 in the grid map to the centers of the corner pixels;
    /// if false (default), to their outer edges.
    bool align_corners = false;

    /// Accumulate into the existing output instead of overwriting (residual).
    bool add_to = false;

    static constexpr int64_t spatial_rank(int64_t input_rank) noexcept {
        return input_rank - 2;  // N, C + spatial dims
    }
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor: the input's shape with the grid's spatial axes.
Status grid_sample_output_desc(const GridSampleAttributes& attrs, const TensorDesc& input,
                               const TensorDesc& grid, TensorDesc& out);

/// Execute; inputs are {image, grid}.
Status grid_sample(const GridSampleAttributes& attrs, TensorView& out, TensorView input,
                   TensorView grid, const ComputeContext& ctx = {});

}  // namespace nnops
