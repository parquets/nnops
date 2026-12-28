#pragma once
/// @file deformable_conv2d_cuda.h
/// @brief CUDA DeformableConv2D's prepacked-weight entry, driven by the
///        operator's prepack pair.
///
/// The blob is the CPU's PackedDeformHWIO: the raw HWIO filter with each
/// group's column slice concatenated into [G, KH*KW*IC/G, OC/G], built on the
/// device by a copy kernel. compute() accepts either form with the same strides.

#include "nnops/core/compute_context.hpp"
#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/ops/deformable_conv2d.hpp"

namespace nnops::backend::cuda {

/// Fill `dst` (a PackedDeformHWIO blob) from the raw HWIO `weight` on the
/// device. Both views hold device pointers; the launch is ordered on ctx's
/// stream.
Status deformable_conv2d_prepack_weight_cuda(const DeformableConv2DAttributes& attrs,
                                             const TensorView& weight, TensorView& dst,
                                             const ComputeContext& ctx);

} // namespace nnops::backend::cuda
