#pragma once
/// @file image_preprocess.hpp
/// @brief Raw image/video preprocess: decode -> bilinear resize -> normalize
///        -> temporal patchify.
///
/// Input is a dense u8 byte buffer holding one or more raw frames (RGB8,
/// RGBA8, GRAY8, GRAY_ALPHA8, NV12 or YUV420P). PatchTensor mode (the default)
/// writes a dense [patch_rows, patch_dim] f32/f16 tensor in Qwen2-VL patch
/// layout: patch_rows ordered by (temporal_chunk, grid_y, grid_x), patch_dim
/// ordered by [channel][temporal_slot][patch_y][patch_x]. Tensor mode writes
/// [1, C, H, W] (Dense) or [1, H, W, C] (NHWC) for classification/detection.

#include "nnops/core/compute_context.hpp"
#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace nnops {

enum class RawImageFormat : uint8_t {
    RGB8 = 0,
    RGBA8 = 1,
    GRAY8 = 2,
    NV12 = 3,
    YUV420P = 4,
    GRAY_ALPHA8 = 5,  ///< interleaved gray/alpha bytes
};

enum class ImagePreprocessMode : uint8_t {
    PatchTensor = 0,  ///< VLM patches [num_patches, 3*T*P*P]
    Tensor = 1,       ///< classification/detection tensor [1,C,H,W] / [1,H,W,C]
};

enum class ImageResizeMode : uint8_t {
    Stretch = 0,      ///< resize the whole (cropped) frame to out size
    Letterbox = 1,    ///< preserve aspect ratio, pad to out size
    CenterCrop = 2,   ///< center-crop to output aspect, then resize
};

struct ImageLetterboxGeometry {
    int64_t resized_width = 0;
    int64_t resized_height = 0;
    int64_t pad_left = 0;
    int64_t pad_top = 0;
};

struct ImageCenterCropGeometry {
    int64_t x = 0;
    int64_t y = 0;
    int64_t width = 0;
    int64_t height = 0;
};

struct ImagePreprocessAttributes {
    RawImageFormat format = RawImageFormat::RGBA8;
    int64_t width = 0;
    int64_t height = 0;
    int64_t row_stride = 0;  ///< bytes per row; 0 = tightly packed

    int64_t frame_count = 1;
    /// Bytes between consecutive frames; 0 = tightly packed single-frame size.
    int64_t frame_stride_bytes = 0;

    /// smart-resize target; PatchTensor mode requires a positive extent
    /// divisible by patch_size (Tensor mode only requires positive).
    int64_t out_height = 0;
    int64_t out_width = 0;
    int64_t patch_size = 0;
    int64_t temporal_patch_size = 1;
    int64_t temporal_chunks = 0;

    std::array<float, 3> mean = {0.0f, 0.0f, 0.0f};
    std::array<float, 3> std = {1.0f, 1.0f, 1.0f};
    /// Output channel count for Tensor mode: 1 (luma), 2 (luma+alpha),
    /// 3 (RGB) or 4 (RGBA). Patch mode requires 3.
    int64_t output_channels = 3;
    /// Normalization for output channel 3 (alpha) when output_channels == 4.
    float alpha_mean = 0.0f;
    float alpha_std = 1.0f;
    DataType output_dtype = DataType::f32;

    // ---- Tensor mode (image classification / detection) ----
    ImagePreprocessMode mode = ImagePreprocessMode::PatchTensor;
    /// Tensor mode storage layout: Dense = channel-first [1,C,H,W],
    /// NHWC = [1,H,W,C], with C = output_channels.
    TensorLayout output_layout = TensorLayout::Dense;
    ImageResizeMode resize_mode = ImageResizeMode::Stretch;
    /// Letterbox pad value in raw pixel units (0..255), normalized with
    /// mean/std.
    float pad_value = 0.0f;
    /// CenterCrop: fraction of the source short side kept, e.g. 0.875 for
    /// Resize(256)+CenterCrop(224).
    float center_crop_fraction = 1.0f;
    /// Swap R/B on output (RGB source -> BGR tensor or vice versa).
    bool swap_rb = false;
};

/// Geometry helpers shared by preprocessing callers.
ImageLetterboxGeometry image_letterbox_geometry(
    const ImagePreprocessAttributes& attrs) noexcept;
ImageCenterCropGeometry image_center_crop_geometry(
    const ImagePreprocessAttributes& attrs) noexcept;

/// Output desc. PatchTensor mode: [temporal_chunks * (out_height/patch) *
/// (out_width/patch), 3 * temporal_patch_size * patch * patch]. Tensor mode:
/// [1, C, out_height, out_width] (Dense) or [1, out_height, out_width, C]
/// (NHWC), C = output_channels.
Status image_preprocess_output_desc(const ImagePreprocessAttributes& attrs,
                                    const TensorDesc& input, TensorDesc& out);

Status image_preprocess(const ImagePreprocessAttributes& attrs, TensorView& out,
                        TensorView input, const ComputeContext& ctx = {});

}  // namespace nnops
