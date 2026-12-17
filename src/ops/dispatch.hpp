#pragma once
/// @file dispatch.hpp
/// @brief The shared prologue and the per-op kernel declarations.
///
/// A free operator's compute entry has the same shape everywhere: count and
/// dtype-gate the call's views, run the operator's own descriptor rules through
/// its `<op>_validate()`, then switch on `ctx.backend` to the kernel. This
/// header carries the first half — `detail::validate_views` — and the macros
/// that declare a backend entry point with the canonical signature.
///
/// An op declares only the backends it has kernels for and reports `unsupported`
/// from every other case.

#include <memory>
#include <span>
#include <vector>

#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/detail/small_vector.hpp"
#include "nnops/detail/validate.hpp"

namespace nnops::detail {

/// The compute entry's shared prologue: the count / backend dtype gate over the
/// views, then the operator's own descriptor rules through its free
/// <op>_validate(). N is the inline descriptor capacity; a wider call (a very
/// wide Concat) falls back to one heap allocation instead of rejecting.
template <size_t N, class ValidateFn>
inline Status validate_views(Backend be, std::span<TensorView> outputs,
                             std::span<const TensorView> inputs, size_t n_in_min,
                             size_t n_in_max, size_t n_out, ValidateFn&& validate)
{
    NNOPS_TRY(check_views(be, outputs, inputs, n_in_min, n_in_max, n_out));
    if (inputs.size() <= N && outputs.size() <= N) {
        SmallVector<TensorDesc, N> in_d;
        SmallVector<TensorDesc, N> out_d;
        for (const auto& v : inputs) { in_d.push_back(v.desc()); }
        for (const auto& v : outputs) { out_d.push_back(v.desc()); }
        return validate(std::span<const TensorDesc>(in_d.data(), in_d.size()),
                        std::span<const TensorDesc>(out_d.data(), out_d.size()));
    }
    std::vector<TensorDesc> in_d;
    std::vector<TensorDesc> out_d;
    in_d.reserve(inputs.size());
    out_d.reserve(outputs.size());
    for (const auto& v : inputs) { in_d.push_back(v.desc()); }
    for (const auto& v : outputs) { out_d.push_back(v.desc()); }
    return validate(std::span<const TensorDesc>(in_d.data(), in_d.size()),
                    std::span<const TensorDesc>(out_d.data(), out_d.size()));
}

} // namespace nnops::detail

/// Default kernel signature: one output view, N input views.
#define NNOPS_KERNEL_ARGS(Attrs) \
    (const Attrs&, TensorView&, std::span<const TensorView>, const ComputeContext&)

#define NNOPS_DECLARE_CPU(Attrs, fn)    \
    namespace backend::cpu {            \
    Status fn NNOPS_KERNEL_ARGS(Attrs); \
    }
#define NNOPS_DECLARE_CUDA(Attrs, fn)   \
    namespace backend::cuda {           \
    Status fn NNOPS_KERNEL_ARGS(Attrs); \
    }
#define NNOPS_DECLARE_VULKAN(Attrs, fn) \
    namespace backend::vulkan {         \
    Status fn NNOPS_KERNEL_ARGS(Attrs); \
    }
#define NNOPS_DECLARE_METAL(Attrs, fn)  \
    namespace backend::metal {          \
    Status fn NNOPS_KERNEL_ARGS(Attrs); \
    }
#define NNOPS_DECLARE_HEXAGON(Attrs, fn) \
    namespace backend::hexagon {         \
    Status fn NNOPS_KERNEL_ARGS(Attrs);  \
    }
