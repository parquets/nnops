#pragma once
/// @file pad.hpp
/// @brief Pad — pad every axis with a constant or a border/reflection/wrap.
///
/// `pads` is [begin_0 … begin_{R-1}, end_0 … end_{R-1}] in elements, one pair
/// per axis; a negative value crops. Modes follow ONNX: Constant fills with
/// `constant_value`, Edge repeats the border, Reflect mirrors without repeating
/// the border (each pad must stay below its axis length), Wrap tiles the axis.
///
/// Pads ride as an attribute, not an input: pad_output_desc() reads
/// descriptors only, so a pads *tensor* could not size the output. A graph
/// front-end resolves a constant pads input into the attribute. Logical order.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>
#include <vector>

namespace nnops {

struct PadAttributes {
    enum class Mode : uint8_t {
        Constant,
        Edge,
        Reflect,
        Wrap,
    };

    /// [b0..b(R-1), e0..e(R-1)]; negative crops.
    std::vector<int64_t> pads;

    Mode mode = Mode::Constant;

    /// Fill for Constant mode; int dtypes round it.
    float constant_value = 0.0f;
};

Status pad_output_desc(const PadAttributes& attrs, std::span<const TensorDesc> inputs,
                       TensorDesc& out);
Status pad(const PadAttributes& attrs, TensorView& out, TensorView input,
           const ComputeContext& ctx = {});

}  // namespace nnops
