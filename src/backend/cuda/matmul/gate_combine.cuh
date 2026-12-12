/// @file gate_combine.cuh
/// @brief The gated-FFN combine shared by Linear's gated form and MoE's experts:
///        `out = epilogue(act(gate) · (value + beta))`, both halves clamped to
///        ±limit when it is finite.
///
/// The CUDA twin of backend/cpu/common/gate_combine.hpp. `act` is a runtime
/// argument expanded over the same six types the CPU helper covers, so the hot
/// loop has no branch on it. Two layouts: two separately stored halves with
/// their own pitches (Linear's [gate | value] column split, and MoE's Separate
/// and Block forms, where Block's two halves are one row at offsets 0 and I),
/// and the Interleaved pairs form, whose row holds (gate_0, value_0, ...).
/// `out` may alias `gate`: every element is loaded before it is stored.
///
/// The epilogue is Linear's, applied after the combine: the Q→DQ round trip,
/// the clip, then the activation. MoE passes an empty one. `add_to` adds the
/// destination's old value after the epilogue — the post-activation residual
/// order Linear documents.

#pragma once

#include <nnops/core/data_type.hpp>
#include <nnops/core/epilogue.hpp>
#include <nnops/core/status.hpp>

#include <cuda_runtime.h>
#include <cstdint>

namespace nnops::backend::cuda {

/// Two separately stored halves. `gate`, `value` and `out` are in elements;
/// `rows` × `n` cells. Defined in gate_combine.cu.
Status gate_combine(DataType dt, EpilogueActivateType act, const void* gate, int64_t gpitch,
                    const void* value, int64_t vpitch, void* out, int64_t opitch, int64_t rows,
                    int64_t n, float alpha, float beta, float limit, const Epilogue& ep,
                    bool add_to, cudaStream_t stream);

/// The interleaved form: `pairs` holds (gate_c, value_c) at 2c and 2c+1 of every
/// row, and the result is written compact over `n` columns.
Status gate_combine_pairs(DataType dt, EpilogueActivateType act, const void* pairs,
                          int64_t ppitch, void* out, int64_t opitch, int64_t rows, int64_t n,
                          float alpha, float beta, float limit, const Epilogue& ep, bool add_to,
                          cudaStream_t stream);

} // namespace nnops::backend::cuda
