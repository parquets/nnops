#pragma once
/// @file compare.hpp
/// @brief Compare (Equal/Greater/Less/…) and Logical (And/Or/Xor/Not).
///
/// Both broadcast their operands under the NumPy rules and emit u8, the
/// library's bool: 0 or 1 per element. Compare takes two operands of one dtype
/// (f32/f16, bf16 where carried, s32/s64); a NaN compares equal to nothing and
/// greater/less to nothing, so a NaN input yields 0 for every relation.
/// Logical takes one operand (Not) or two, treats a nonzero value as true, and
/// accepts s8/u8/s32/s64.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include <cstdint>
#include <span>

namespace nnops {

enum class CompareType : uint8_t {
    Equal,
    Greater,
    Less,
    GreaterOrEqual,
    LessOrEqual,
};

struct CompareAttributes {
    CompareType type = CompareType::Equal;
};

/// Output descriptor: the broadcast shape, u8 (0 or 1 per element).
Status compare_output_desc(const CompareAttributes& attrs, const TensorDesc& a,
                           const TensorDesc& b, TensorDesc& out);
Status compare(const CompareAttributes& attrs, TensorView& out, TensorView a, TensorView b,
               const ComputeContext& ctx = {});

enum class LogicalType : uint8_t {
    And,
    Or,
    Xor,
    Not,  ///< one operand
};

struct LogicalAttributes {
    LogicalType type = LogicalType::And;
};

/// Output descriptor: identity for Not, the broadcast shape otherwise; u8.
Status logical_output_desc(const LogicalAttributes& attrs, const TensorDesc& a,
                           const TensorDesc& b, TensorDesc& out);
/// `b` is read only when type != Not; pass an empty view for Not.
Status logical(const LogicalAttributes& attrs, TensorView& out, TensorView a, TensorView b,
               const ComputeContext& ctx = {});

}  // namespace nnops
