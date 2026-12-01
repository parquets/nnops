#pragma once
/// @file resize.hpp
/// @brief Resize operator — 2D/3D spatial interpolation over NHWC/NDHWC.
///
/// Per-axis arrays are [D, H, W]; a rank-4 (2D) input reads only H/W (index 0
/// is ignored), a rank-5 input all three. The output carries the input's layout
/// (NHWC/NDHWC).
///
/// Nearest and linear are 2D/3D; cubic is the 2D bicubic only (a rank-5 input
/// reports unsupported), the same split PyTorch and ONNX Runtime draw. Taps
/// outside the image clamp to the edge, so their weight folds into the border
/// pixel.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <array>
#include <cstdint>
#include <span>

namespace nnops {

enum class ResizeMode : uint8_t {
    Nearest,  ///< Nearest-neighbor
    Linear,   ///< Bilinear (2D) / trilinear (3D)
    Cubic,    ///< Bicubic (2D), Keys kernel
};

/// Coordinate transformation mode for mapping output coords to source coords.
enum class CoordinateTransformMode : uint8_t {
    HalfPixel,    ///< src = (dst + 0.5) * scale - 0.5
    AlignCorners, ///< src = dst * (src_size - 1) / (dst_size - 1)
    Asymmetric,   ///< src = dst * scale
};

struct ResizeAttributes {
    ResizeMode mode = ResizeMode::Nearest;
    CoordinateTransformMode coord_mode = CoordinateTransformMode::HalfPixel;

    /// Output spatial size [OD, OH, OW]; 2D uses OH/OW.
    std::array<int64_t, 3> output_size = {0, 0, 0};

    /// If true, add into the existing output buffer instead of overwriting.
    bool add_to = false;

    /// Cubic kernel parameter (ONNX cubic_coeff_a). -0.75 is what ONNX and
    /// PyTorch bicubic use; PIL's BICUBIC is -0.5. Only read for Cubic.
    float cubic_coeff_a = -0.75f;

    /// Crop region in input pixel coords: start inclusive, end exclusive;
    /// crop_end[d] == 0 leaves that dimension uncropped. 2D uses H/W only.
    std::array<int64_t, 3> crop_start = {0, 0, 0};
    std::array<int64_t, 3> crop_end   = {0, 0, 0};

    /// True if any crop dimension is active (crop_end > 0).
    bool has_crop() const noexcept {
        return crop_end[0] > 0 || crop_end[1] > 0 || crop_end[2] > 0;
    }

    /// 2 for a rank-4 input, 3 for rank-5.
    static constexpr int64_t spatial_rank(int64_t input_rank) noexcept {
        return input_rank - 2;  // N, C + spatial dims
    }
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor; 2D [N, IH, IW, C] -> [N, OH, OW, C], 3D adds a D axis.
Status resize_output_desc(const ResizeAttributes& attrs,
                          std::span<const TensorDesc> inputs, TensorDesc& out);

/// Execute.
Status resize(const ResizeAttributes& attrs, TensorView& out, TensorView input,
              const ComputeContext& ctx = {});

}  // namespace nnops
