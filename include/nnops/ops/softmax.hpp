#pragma once
/// @file softmax.hpp
/// @brief Softmax operator — softmax / log-softmax along an axis.
///
/// softmax(x_i) = exp(x_i - max) / sum(exp(x_j - max)); log-softmax subtracts
/// log(sum) instead. A temperature T divides the max-shifted logits by T
/// (equivalently softmax(x/T)). f32/f16 input only; NHWC/NDHWC.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

struct SoftmaxAttributes {
    /// Axis to normalize over (negative values count from the end; default last).
    int64_t axis = -1;

    /// If true, compute log-softmax instead of softmax.
    bool log_softmax = false;

    /// Temperature T > 0: logits are divided by T (T=1 standard; T>1 flatter,
    /// T<1 sharper). Must be > 0. Default 1.0.
    float temperature = 1.0f;
};

/// ---- functional API -------------------------------------------------------

/// Output descriptor; descriptor-only, no allocation, no data read. Softmax
/// preserves the input's shape.
Status softmax_output_desc(const SoftmaxAttributes& attrs,
                           std::span<const TensorDesc> inputs, TensorDesc& out);

/// Execute. The walk is stride-driven, so Dense and channel-last both work;
/// the output must carry the input's dtype.
Status softmax(const SoftmaxAttributes& attrs, TensorView& out, TensorView input,
               const ComputeContext& ctx = {});

/// In-place contract: the CPU kernel reads before it stores, so `out` may take
/// the storage of an input with the same element geometry.
bool softmax_supports_inplace(std::span<const TensorDesc> inputs,
                              std::span<const TensorDesc> outputs) noexcept;

}  // namespace nnops
