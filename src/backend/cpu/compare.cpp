/// @file compare.cpp
/// @brief CPU Compare and Logical — one broadcast walk, u8 results.
///
/// Compare runs the relation on the float value, never on the bit pattern: f16
/// is widened on the scalar path and compared in native f16 lanes (or widened)
/// on the vector path. A NaN compares false against everything, including
/// itself, which is what IEEE does and what every relation here inherits.
/// Logical treats a nonzero word as true; the byte types are read as raw bytes.
///
/// The relation is a compile-time template, and a contiguous run whose operand
/// steps are 0/1 (the common broadcast shapes) is compared eight lanes at a
/// time through the portable SIMD layer (AVX2 / NEON / scalar), packing the
/// lane masks straight into eight u8 bytes.

#include "nnops/ops/compare.hpp"
#include "nnops/detail/assert.hpp"
#include "common/broadcast_walk.hpp"
#include "common/dtype_dispatch.hpp"
#include "nnops/detail/simd/simd.hpp"

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace nnops::backend::cpu {

namespace {

/// Logical accepts only the integer types; keeping them in their own dispatch
/// stops the f16 branch from being instantiated, where `half != 0` has no
/// meaning.
template <class F> void for_each_int_type(DataType t, F&& f)
{
    switch (t) {
    case DataType::s8:
        f(std::type_identity<int8_t>{});
        break;
    case DataType::u8:
        f(std::type_identity<uint8_t>{});
        break;
    case DataType::s32:
        f(std::type_identity<int32_t>{});
        break;
    case DataType::s64:
        f(std::type_identity<int64_t>{});
        break;
    default:
        break;
    }
}

/// Element read that turns f16 into float (the relation is on values) while
/// keeping every other type exact.
template <typename T> struct ValueAt {
    using type = T;
    static type get(const T* p, int64_t off) { return p[off]; }
};
template <> struct ValueAt<half> {
    using type = float;
    static float get(const half* p, int64_t off) { return simd::s_load(p + off); }
};

template <typename T> inline typename ValueAt<T>::type value_at(const T* p, int64_t off)
{
    return ValueAt<T>::get(p, off);
}

/// The relation as a compile-time template: picked once per call rather than
/// switched on for every element. The operands keep their own type so an s64
/// compare stays exact.
template <CompareType Type> struct Relation {
    template <typename V> static bool apply(V a, V b)
    {
        if constexpr (Type == CompareType::Equal) {
            return a == b;
        } else if constexpr (Type == CompareType::Greater) {
            return a > b;
        } else if constexpr (Type == CompareType::Less) {
            return a < b;
        } else if constexpr (Type == CompareType::GreaterOrEqual) {
            return a >= b;
        } else if constexpr (Type == CompareType::LessOrEqual) {
            return a <= b;
        }
        return false;
    }
};

template <CompareType Type, typename T, bool AS, bool BS>
void compare_run_scalar(const T* a, const T* b, uint8_t* o, int64_t run)
{
    for (int64_t i = 0; i < run; ++i) {
        const auto av = value_at(a, AS ? i : 0);
        const auto bv = value_at(b, BS ? i : 0);
        o[i] = Relation<Type>::apply(av, bv) ? uint8_t{1} : uint8_t{0};
    }
}

template <CompareType Type, typename T>
void compare_run_general(const T* a, const T* b, uint8_t* o, int64_t run, int64_t sa,
                         int64_t sb)
{
    for (int64_t i = 0; i < run; ++i) {
        const auto av = value_at(a, i * sa);
        const auto bv = value_at(b, i * sb);
        o[i] = Relation<Type>::apply(av, bv) ? uint8_t{1} : uint8_t{0};
    }
}

/// Wide operand vector for the compare body: f16 goes through v_f16x8 (NEON
/// FCMP on 8 lanes, no f32 widening; x86 F16C converts); f32 and bf16 widen
/// to f32.
template <typename T> struct CompareVec {
    using V = simd::v_f32x8;
    static V load(const T* p) { return simd::v_load_f32(p); }
    static V broadcast(const T* p) { return simd::v_set1_f32x8(simd::s_load(p)); }
};
template <> struct CompareVec<half> {
    using V = simd::v_f16x8;
    static V load(const half* p) { return simd::v_load(p); }
    static V broadcast(const half* p)
    {
        return simd::v_set1(static_cast<const half*>(nullptr), simd::s_load(p));
    }
};

template <CompareType Type, typename V>
inline V compare_mask(const V& a, const V& b)
{
    if constexpr (Type == CompareType::Equal) {
        return simd::v_ceq(a, b);
    } else if constexpr (Type == CompareType::Greater) {
        return simd::v_cmpgt(a, b);
    } else if constexpr (Type == CompareType::Less) {
        return simd::v_cmplt(a, b);
    } else if constexpr (Type == CompareType::GreaterOrEqual) {
        return simd::v_cmpge(a, b);
    } else if constexpr (Type == CompareType::LessOrEqual) {
        return simd::v_cmple(a, b);
    } else {
        return V{};
    }
}

template <CompareType Type, bool AS, bool BS, typename T>
void compare_run_vec(const T* a, const T* b, uint8_t* o, int64_t run)
{
    using Tr = CompareVec<T>;
    using V = typename Tr::V;
    const V av = Tr::broadcast(a);
    const V bv = Tr::broadcast(b);
    int64_t i = 0;
    for (; i + 16 <= run; i += 16) {
        const V va0 = AS ? Tr::load(a + i) : av;
        const V vb0 = BS ? Tr::load(b + i) : bv;
        const V va1 = AS ? Tr::load(a + i + 8) : av;
        const V vb1 = BS ? Tr::load(b + i + 8) : bv;
        simd::v_store_mask_u8(o + i, compare_mask<Type>(va0, vb0));
        simd::v_store_mask_u8(o + i + 8, compare_mask<Type>(va1, vb1));
    }
    for (; i + 8 <= run; i += 8) {
        const V va = AS ? Tr::load(a + i) : av;
        const V vb = BS ? Tr::load(b + i) : bv;
        simd::v_store_mask_u8(o + i, compare_mask<Type>(va, vb));
    }
    for (; i < run; ++i) {
        const auto aval = value_at(a, AS ? i : 0);
        const auto bval = value_at(b, BS ? i : 0);
        o[i] = Relation<Type>::apply(aval, bval) ? uint8_t{1} : uint8_t{0};
    }
}

template <CompareType Type, typename T>
void compare_run_dispatch(const T* a, const T* b, uint8_t* o, int64_t run, int64_t sa,
                          int64_t sb)
{
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half> ||
                  std::is_same_v<T, bfloat16>) {
        if (sa <= 1 && sb <= 1) {
            if (sa == 1) {
                if (sb == 1) {
                    compare_run_vec<Type, true, true>(a, b, o, run);
                } else {
                    compare_run_vec<Type, true, false>(a, b, o, run);
                }
            } else {
                if (sb == 1) {
                    compare_run_vec<Type, false, true>(a, b, o, run);
                } else {
                    compare_run_vec<Type, false, false>(a, b, o, run);
                }
            }
            return;
        }
    }
    if (sa <= 1 && sb <= 1) {
        if (sa == 1) {
            if (sb == 1) {
                compare_run_scalar<Type, T, true, true>(a, b, o, run);
            } else {
                compare_run_scalar<Type, T, true, false>(a, b, o, run);
            }
        } else {
            if (sb == 1) {
                compare_run_scalar<Type, T, false, true>(a, b, o, run);
            } else {
                compare_run_scalar<Type, T, false, false>(a, b, o, run);
            }
        }
        return;
    }
    compare_run_general<Type, T>(a, b, o, run, sa, sb);
}

/// `dst = op(a, b)` over contiguous output runs.
template <typename T, CompareType Type>
void compare_typed(TensorView& out, const TensorView* ins, const ComputeContext& ctx)
{
    const auto* ap = ins[0].template ptr<T>();
    const auto* bp = ins[1].template ptr<T>();
    auto* dst = out.ptr<uint8_t>();

    broadcast_walk_run<2>(out, ins, ctx,
                          [&](int64_t oo, const int64_t* off, const int64_t* step, int64_t run) {
                              compare_run_dispatch<Type, T>(ap + off[0], bp + off[1], dst + oo,
                                                            run, step[0], step[1]);
                          });
}

template <typename T>
void compare_impl(TensorView& out, std::span<const TensorView> inputs, CompareType type,
                  const ComputeContext& ctx)
{
    switch (type) {
    case CompareType::Equal:
        compare_typed<T, CompareType::Equal>(out, inputs.data(), ctx);
        return;
    case CompareType::Greater:
        compare_typed<T, CompareType::Greater>(out, inputs.data(), ctx);
        return;
    case CompareType::Less:
        compare_typed<T, CompareType::Less>(out, inputs.data(), ctx);
        return;
    case CompareType::GreaterOrEqual:
        compare_typed<T, CompareType::GreaterOrEqual>(out, inputs.data(), ctx);
        return;
    case CompareType::LessOrEqual:
        compare_typed<T, CompareType::LessOrEqual>(out, inputs.data(), ctx);
        return;
    }
}

template <typename T, typename Op>
void logical_loop(TensorView& out, const TensorView* ins, const ComputeContext& ctx, Op&& op)
{
    const auto* ap = ins[0].template ptr<T>();
    const auto* bp = ins[1].template ptr<T>();
    auto* dst = out.ptr<uint8_t>();

    broadcast_walk_run<2>(out, ins, ctx,
                          [&](int64_t oo, const int64_t* off, const int64_t* step, int64_t run) {
                              const T* a_row = ap + off[0];
                              const T* b_row = bp + off[1];
                              uint8_t* o_row = dst + oo;
                              for (int64_t i = 0; i < run; ++i) {
                                  o_row[i] = op(a_row[i * step[0]], b_row[i * step[1]]) ? 1 : 0;
                              }
                          });
}

struct LogicalAnd {
    bool operator()(auto a, auto b) const { return a != 0 && b != 0; }
};
struct LogicalOr {
    bool operator()(auto a, auto b) const { return a != 0 || b != 0; }
};
struct LogicalXor {
    bool operator()(auto a, auto b) const { return (a != 0) != (b != 0); }
};

template <typename T>
void logical_binary_impl(TensorView& out, std::span<const TensorView> inputs, LogicalType type,
                         const ComputeContext& ctx)
{
    switch (type) {
    case LogicalType::And:
        logical_loop<T>(out, inputs.data(), ctx, LogicalAnd{});
        return;
    case LogicalType::Or:
        logical_loop<T>(out, inputs.data(), ctx, LogicalOr{});
        return;
    case LogicalType::Xor:
        logical_loop<T>(out, inputs.data(), ctx, LogicalXor{});
        return;
    default:
        std::fill_n(out.ptr<uint8_t>(), static_cast<size_t>(out.numel()), uint8_t{0});
        return;
    }
}

template <typename T>
void logical_not_impl(TensorView& out, std::span<const TensorView> inputs,
                      const ComputeContext& ctx)
{
    const auto* ap = inputs[0].ptr<T>();
    auto* dst = out.ptr<uint8_t>();

    broadcast_walk_run<1>(out, inputs.data(), ctx,
                          [&](int64_t oo, const int64_t* off, const int64_t* step, int64_t run) {
                              const T* a_row = ap + off[0];
                              uint8_t* o_row = dst + oo;
                              for (int64_t i = 0; i < run; ++i) {
                                  o_row[i] = (a_row[i * step[0]] == 0) ? 1 : 0;
                              }
                          });
}

} // anonymous namespace

Status compare_cpu(const CompareAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    if (!for_each_data_type(inputs[0].data_type(), [&](auto tag) {
            using T = typename decltype(tag)::type;
            compare_impl<T>(output, inputs, attrs.type, ctx);
        })) {
        return Status::unsupported;
    }
    return Status::ok;
}

Status logical_cpu(const LogicalAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    if (attrs.type == LogicalType::Not) {
        for_each_int_type(inputs[0].data_type(), [&](auto tag) {
            using T = typename decltype(tag)::type;
            logical_not_impl<T>(output, inputs, ctx);
        });
    } else {
        for_each_int_type(inputs[0].data_type(), [&](auto tag) {
            using T = typename decltype(tag)::type;
            logical_binary_impl<T>(output, inputs, attrs.type, ctx);
        });
    }
    return Status::ok;
}

} // namespace nnops::backend::cpu
