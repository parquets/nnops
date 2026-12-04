#pragma once
/// @file padding.hpp
/// @brief Read the per-axis padding of a convolution or pooling attribute set.
///
/// Every spatial operator keeps the original symmetric `padding[d]` as the
/// shorthand for "the same pad on both ends", and adds `padding_begin[d]` /
/// `padding_end[d]` for ONNX's explicit `pads = [top, left, bottom, right]`.
/// Setting any entry of either array switches the whole operator to the
/// explicit form: an entry left at zero then means "no pad on that side", and
/// `padding[]` is not consulted. With both arrays all-zero the symmetric
/// shorthand applies (which makes an explicit all-zero pad indistinguishable —
/// and numerically identical — to it).
///
/// The kernels only need the leading pad: an output position maps to input
/// `o·stride - pad_begin + k·dilation`, and the trailing pad only shrinks the
/// output extent, which shape inference has already applied. Convenience
/// accessors still expose both ends for the shape queries and validators.

#include <cstddef>
#include <cstdint>

namespace nnops {

/// True when the explicit `padding_begin`/`padding_end` arrays describe the
/// padding. False means the symmetric `padding[]` shorthand does.
namespace detail {

/// The per-axis attribute fields are arrays for the spatial operators and
/// scalars for the 1-D ones; this reads either with one axis index.
template <class T>
constexpr int64_t pad_at(const T& v, std::size_t d) noexcept
{
    if constexpr (requires { v.size(); }) {
        return v[d];
    } else {
        (void)d;
        return v;
    }
}

}  // namespace detail

template <class Attrs>
constexpr bool has_explicit_padding(const Attrs& a) noexcept
{
    if constexpr (requires { a.padding_begin; }) {
        if constexpr (requires { a.padding_begin.size(); }) {
            for (std::size_t i = 0; i < a.padding_begin.size(); ++i) {
                if (a.padding_begin[i] != 0 || a.padding_end[i] != 0) {
                    return true;
                }
            }
        } else {
            return a.padding_begin != 0 || a.padding_end != 0;
        }
    }
    return false;
}

/// Leading pad on axis @p d (the amount the window reaches before the input).
template <class Attrs>
constexpr int64_t pad_begin(const Attrs& a, std::size_t d) noexcept
{
    if constexpr (requires { a.padding_begin; }) {
        if (has_explicit_padding(a)) {
            return detail::pad_at(a.padding_begin, d);
        }
    }
    return detail::pad_at(a.padding, d);
}

/// Trailing pad on axis @p d (past the input's last element).
template <class Attrs>
constexpr int64_t pad_end(const Attrs& a, std::size_t d) noexcept
{
    if constexpr (requires { a.padding_end; }) {
        if (has_explicit_padding(a)) {
            return detail::pad_at(a.padding_end, d);
        }
    }
    return detail::pad_at(a.padding, d);
}

}  // namespace nnops
