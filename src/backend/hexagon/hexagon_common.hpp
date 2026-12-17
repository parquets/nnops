#pragma once
/// @file hexagon_common.hpp
/// @brief Internal helpers shared by the host-side Hexagon operator kernels.

#include "nnops/core/compute_context.hpp"
#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "hexagon_protocol.h"

namespace nnops::backend::hexagon {

/// Map an nnops DataType to the wire enum. Returns false for types the wire
/// protocol does not define (currently every nnops type is covered).
bool to_wire_dtype(DataType dt, uint32_t& out) noexcept;

/// Map an nnops TensorLayout to the wire enum.
bool to_wire_layout(TensorLayout layout, uint32_t& out) noexcept;

/// Map a DSP status code back to an nnops Status.
Status map_hex_status(int32_t status) noexcept;

/// True when the view's rows are stored without padding (the flat element
/// sequence is contiguous). Required by the first Hexagon kernels.
bool flat_compact(const TensorView& v) noexcept;

/// Fill a wire tensor descriptor from a view and its buffer index.
bool fill_tensor(const TensorView& v, uint32_t buf_index, nnops_hex_tensor& out) noexcept;

}  // namespace nnops::backend::hexagon
