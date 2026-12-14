/// @file compare.cpp
/// @brief CPU Compare and Logical — one broadcast walk, u8 results.
///
/// Compare reads f16 through s_load so the relation runs on the float value,
/// never on the bit pattern. A NaN compares false against everything, including
/// itself, which is what IEEE does and what every relation here inherits.
/// Logical treats a nonzero word as true; the byte types are read as raw bytes.
///
/// The relation is a compile-time template, and a contiguous run whose operand
/// steps are 0/1 (the common broadcast shapes) is compared eight lanes at a
/// time on x86-64 AVX2, packing the lane masks straight into eight u8 bytes.

#include "nnops/ops/compare.hpp"
#include "nnops/detail/assert.hpp"
#include "common/broadcast_walk.hpp"
#include "common/dtype_dispatch.hpp"
#include "nnops/detail/simd/simd.hpp"

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>

#if defined(NNOPS_ARCH_X86_64) && defined(__AVX__)
#include <immintrin.h>
#endif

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

#if defined(NNOPS_ARCH_X86_64) && defined(__AVX__)
template <CompareType Type> inline __m256 compare_mask(__m256 a, __m256 b)
{
    if constexpr (Type == CompareType::Equal) {
        return _mm256_cmp_ps(a, b, _CMP_EQ_OQ);
    } else if constexpr (Type == CompareType::Greater) {
        return _mm256_cmp_ps(a, b, _CMP_GT_OQ);
    } else if constexpr (Type == CompareType::Less) {
        return _mm256_cmp_ps(a, b, _CMP_LT_OQ);
    } else if constexpr (Type == CompareType::GreaterOrEqual) {
        return _mm256_cmp_ps(a, b, _CMP_GE_OQ);
    } else if constexpr (Type == CompareType::LessOrEqual) {
        return _mm256_cmp_ps(a, b, _CMP_LE_OQ);
    }
    return _mm256_setzero_ps();
}

/// Eight lanes compared in f32, the mask packed to eight 0/1 bytes.
inline void store_mask_bytes(uint8_t* o, __m256 m)
{
    __m256i one = _mm256_and_si256(_mm256_castps_si256(m), _mm256_set1_epi32(1));
    const __m128i lo = _mm256_castsi256_si128(one);
    const __m128i hi = _mm256_extracti128_si256(one, 1);
    const __m128i p16 = _mm_packs_epi32(lo, hi);
    const __m128i p8 = _mm_packs_epi16(p16, p16);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(o), p8);
}

template <CompareType Type, bool AS, bool BS, typename T>
void compare_run_vec(const T* a, const T* b, uint8_t* o, int64_t run)
{
    int64_t i = 0;
    for (; i + 8 <= run; i += 8) {
        const simd::v_f32x8 va =
            AS ? simd::v_load_f32(a + i) : simd::v_set1_f32x8(simd::s_load(a));
        const simd::v_f32x8 vb =
            BS ? simd::v_load_f32(b + i) : simd::v_set1_f32x8(simd::s_load(b));
        store_mask_bytes(o + i, compare_mask<Type>(va.val, vb.val));
    }
    for (; i < run; ++i) {
        const auto av = value_at(a, AS ? i : 0);
        const auto bv = value_at(b, BS ? i : 0);
        o[i] = Relation<Type>::apply(av, bv) ? uint8_t{1} : uint8_t{0};
    }
}

#endif

template <CompareType Type, typename T>
void compare_run_dispatch(const T* a, const T* b, uint8_t* o, int64_t run, int64_t sa,
                          int64_t sb)
{
#if defined(NNOPS_ARCH_X86_64) && defined(__AVX__)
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
#endif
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
