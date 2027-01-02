#pragma once
/// @file validate.hpp
/// @brief Argument-check helpers shared by the operator dispatch layer.
///
/// These replace the NNOPS_ASSERT calls that used to guard caller input: an
/// assert is compiled out under NDEBUG, which turns a malformed call into an
/// out-of-bounds access. A returned Status stays live in every build.
///
/// Two levels, matching the two entry points:
///   check_counts / check_views — tensor counts (and, for views, that each one
///     holds data). validate() and compute() both run these.
///   everything else — descriptor-level rules that validate() owns.

#include "nnops/core/backend.hpp"
#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/detail/bf16.hpp"  // bf16_{cpu,cuda}_enabled (per-backend gate)

#include <cstddef>
#include <type_traits>
#include <span>

namespace nnops::detail {

/// Evaluate `expr` (returning Status); on error, return it from the caller.
#define NNOPS_TRY(expr)                                \
    do {                                               \
        const ::nnops::Status nnops_st_ = (expr);      \
        if (!::nnops::is_ok(nnops_st_)) {              \
            return nnops_st_;                          \
        }                                              \
    } while (0)

constexpr Status require(bool cond,
                         Status code = Status::invalid_argument) noexcept
{
    return cond ? Status::ok : code;
}

/// Tensor-count check. n_in_max == size_t(-1) means "at least n_in_min".
constexpr Status check_counts(size_t n_in, size_t n_out,
                              size_t n_in_min, size_t n_in_max = size_t(-1),
                              size_t n_out_min = 1) noexcept
{
    if (n_in < n_in_min) { return Status::invalid_argument; }
    if (n_in_max != size_t(-1) && n_in > n_in_max) {
        return Status::invalid_argument;
    }
    if (n_out < n_out_min) { return Status::invalid_argument; }
    return Status::ok;
}

/// Whether `be` carries bf16 kernels: the CPU on AArch64, CUDA wherever the
/// backend is built. Every other backend, and every other build, says no.
///
/// Both operands are compile-time constants, so a build that carries neither
/// folds this to `false` and a build with one drops the other comparison; the
/// switch form this replaced survived as a jump table either way.
constexpr bool backend_has_bf16(Backend be) noexcept
{
    return (bf16_cpu_enabled && be == Backend::CPU) ||
           (bf16_cuda_enabled && be == Backend::CUDA);
}

/// Counts, plus every participating view must hold data and carry a dtype the
/// *selected backend* implements. bf16 is the only dtype whose availability is
/// per backend, so a bf16 view is refused here — the one call every operator's
/// compute() makes — and the call returns Status::unsupported instead of
/// reaching a dispatch that has no bf16 case. An operator that lists no dtype in
/// validate() (the movement ops) is covered by the same gate.
inline Status check_views(Backend be,
                          std::span<TensorView> outputs,
                          std::span<const TensorView> inputs,
                          size_t n_in_min, size_t n_in_max = size_t(-1),
                          size_t n_out = 1) noexcept
{
    NNOPS_TRY(check_counts(inputs.size(), outputs.size(), n_in_min, n_in_max, n_out));
    // The scan is unconditional even when the build carries bf16 on no backend
    // at all: a bf16 view is still a bf16 view, and dispatching one into a
    // kernel that has no bf16 case mis-runs the bytes. `backend_has_bf16` folds
    // to a constant per backend, so the check is one dtype compare on every
    // other build.
    const bool bf16_ok = backend_has_bf16(be);
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].is_empty()) { return Status::invalid_argument; }
        if (!bf16_ok && inputs[i].data_type() == DataType::bf16) {
            return Status::unsupported;
        }
    }
    for (size_t i = 0; i < n_out; ++i) {
        if (outputs[i].is_empty()) { return Status::invalid_argument; }
        if (!bf16_ok && outputs[i].data_type() == DataType::bf16) {
            return Status::unsupported;
        }
    }
    return Status::ok;
}

/// bf16 is a float type: it is admitted wherever f16 is admitted, on a backend
/// that carries bf16. The backend is what decides the last part — an x86-64 CPU
/// has no bf16 kernel in any build — so the gate is a property of the call and
/// takes the operator's backend alongside the dtype.
template <DataType... Ds>
constexpr bool dtype_in(Backend be, DataType d) noexcept
{
    if constexpr (bf16_enabled) {
        if (d == DataType::bf16) {
            return backend_has_bf16(be) && ((Ds == DataType::f16) || ...);
        }
    }
    return ((d == Ds) || ...);
}

/// Backend-free dtype admission, the descriptor-only twin of dtype_in() for a
/// free <op>_validate(): the dtype set the operator's kernels cover, with bf16
/// admitted whenever some backend in this build carries it. The per-backend
/// half — a bf16 view on a backend without bf16 kernels — belongs to
/// check_views(), which every operator's compute entry runs with the selected
/// backend.
template <DataType... Ds>
constexpr bool dtype_admitted(DataType d) noexcept
{
    if constexpr (bf16_enabled) {
        if (d == DataType::bf16) {
            return ((Ds == DataType::f16) || ...);
        }
    }
    return ((d == Ds) || ...);
}

/// True when the descriptor's rows are packed (row stride == one row's logical
/// size, or unstated). A kernel that walks flat rows — one stride for the whole
/// matrix — needs this; it is the descriptor-side twin of is_compact_view.
inline bool desc_rows_compact(const TensorDesc& d) noexcept
{
    if (d.rank < 2 || d.row_stride_elems == 0) {
        return true;
    }
    const int64_t row_elems = (is_channel_last(d.layout) && d.rank >= 3) ?
                                  d.dims[static_cast<size_t>(d.rank - 2)] *
                                      d.dims[static_cast<size_t>(d.rank - 1)] :
                                  d.dims[static_cast<size_t>(d.rank - 1)];
    return d.row_stride_elems == row_elems;
}

/// True for the element types that have a whole-element storage unit, i.e. the
/// set the data-movement kernels instantiate (`for_each_data_type` on the CPU).
/// The packed formats (f8, s4/u4, the block-packed types) have no per-element
/// copy and are rejected by the operators that move elements.
constexpr bool is_movement_dtype(DataType d) noexcept
{
    return d == DataType::f32 || d == DataType::f16 || d == DataType::bf16 ||
           d == DataType::s8 || d == DataType::u8 || d == DataType::s32 ||
           d == DataType::s64;
}

/// Whether a slot is absent: a view with no storage, or a rank-0 descriptor.
/// The shape queries and the kernels agree on this one test, whether the caller
/// built the operator's named inputs out of views or out of descriptors.
template <class T>
constexpr bool absent(const T& v) noexcept
{
    if constexpr (std::is_same_v<T, TensorDesc>) {
        return v.rank == 0;
    } else {
        return v.is_empty();
    }
}

/// Rank must lie in [lo, hi]; hi < 0 means unbounded.
constexpr Status check_rank(int64_t rank, int64_t lo, int64_t hi = -1) noexcept
{
    return (rank >= lo && (hi < 0 || rank <= hi)) ? Status::ok
                                                  : Status::invalid_argument;
}

}  // namespace nnops::detail
