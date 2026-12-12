/// @file matmul_pack_cuda.h
/// @brief The CUDA int8 GEMM's constant-B blob: its descriptor query and pack
///        pass, the pair matmul_prepack_weight drives.
///
/// A raw s8 B costs every call a column-sum sweep over N·K bytes and a host
/// staging copy of its per-channel arrays. A constant weight pays both once
/// here and then reads the blob in place: `[N·K s8][int32 r_b[N]][int32 zp[N]]
/// [float scale[N]]`, each section 16 B aligned, B stored k-contiguous `[N][K]`
/// whatever orientation the source had (the engine then takes the NT pose).
///
/// Two calls, as the operator's contract wants — an empty output is the query,
/// and the descriptor's numel is the allocation. A geometry this route cannot
/// take answers a rank-0 descriptor.

#pragma once

#include "nnops/core/compute_context.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/ops/matmul.hpp"

namespace nnops::backend::cuda {

/// The blob's descriptor for this weight, or a rank-0 one when the weight is
/// not an s8 matrix (the caller keeps the raw operand).
TensorDesc matmul_packed_b_quant_desc(const MatMulAttributes& attrs, const TensorDesc& weight);

/// Fill `out`, a buffer from the query above, from the raw weight: the
/// k-contiguous copy, its column sums, and the per-channel arrays.
Status matmul_packed_b_quant_pack(const MatMulAttributes& attrs, const TensorView& weight,
                                  TensorView& out, const ComputeContext& ctx);

} // namespace nnops::backend::cuda
