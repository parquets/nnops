/// @file where.cpp
/// @brief CPU Where — a three-operand broadcast select.
///
/// The condition is read as raw bytes: a signed byte is nonzero exactly when
/// its bits are, so s8 and u8 share one test. Only the two branches are typed.
///
/// The walk hands out one contiguous output run at a time, so a broadcast
/// condition (a mask row) or a broadcast branch is one load per run instead of
/// one per element. A float run (f32, f16, bf16) whose operand steps are 0/1
/// is selected eight lanes at a time through the portable SIMD layer: the
/// condition bytes widen to f32 lanes and become a comparison mask, and
/// v_select blends the two branches.

#include "nnops/ops/where.hpp"
#include "nnops/detail/assert.hpp"
#include "common/broadcast_walk.hpp"
#include "common/dtype_dispatch.hpp"
#include "nnops/detail/simd/simd.hpp"

#include <cstdint>
#include <type_traits>
#include <utility>

namespace nnops::backend::cpu {

namespace {

template <typename T, bool CS, bool XS, bool YS>
void where_run_scalar(const uint8_t* c, const T* x, const T* y, T* o, int64_t run)
{
    for (int64_t i = 0; i < run; ++i) {
        o[i] = (CS ? c[i] : c[0]) ? (XS ? x[i] : x[0]) : (YS ? y[i] : y[0]);
    }
}

template <bool CS, bool XS, bool YS, typename T>
void where_run_vec(const uint8_t* c, const T* x, const T* y, T* o, int64_t run)
{
    const simd::v_f32x8 zero = simd::v_zero_f32x8();
    const simd::v_f32x8 xv_const = simd::v_set1_f32x8(simd::s_load(x));
    const simd::v_f32x8 yv_const = simd::v_set1_f32x8(simd::s_load(y));
    const simd::v_f32x8 cv_const = simd::v_set1_f32x8(c[0] != 0 ? 1.0f : 0.0f);
    int64_t i = 0;
    for (; i + 8 <= run; i += 8) {
        const simd::v_f32x8 ci = CS ? simd::v_cvt_u8_to_f32(c + i) : cv_const;
        const simd::v_f32x8 mask = simd::v_cmpgt(ci, zero);
        const simd::v_f32x8 xv = XS ? simd::v_load_f32(x + i) : xv_const;
        const simd::v_f32x8 yv = YS ? simd::v_load_f32(y + i) : yv_const;
        simd::v_store_f32(o + i, simd::v_select(mask, xv, yv));
    }
    for (; i < run; ++i) {
        const uint8_t cv = CS ? c[i] : c[0];
        o[i] = cv ? (XS ? x[i] : x[0]) : (YS ? y[i] : y[0]);
    }
}

template <typename T>
void where_run_dispatch(const uint8_t* c, const T* x, const T* y, T* o, int64_t run, int64_t cs,
                        int64_t xs, int64_t ys)
{
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half> ||
                  std::is_same_v<T, bfloat16>) {
        if (cs <= 1 && xs <= 1 && ys <= 1) {
#define NNOPS_WHERE_CASE(CS, XS, YS)                                        \
    if (cs == (CS ? 1 : 0) && xs == (XS ? 1 : 0) && ys == (YS ? 1 : 0)) {   \
        where_run_vec<CS, XS, YS, T>(c, x, y, o, run);                      \
        return;                                                             \
    }
            NNOPS_WHERE_CASE(true, true, true)
            NNOPS_WHERE_CASE(true, true, false)
            NNOPS_WHERE_CASE(true, false, true)
            NNOPS_WHERE_CASE(true, false, false)
            NNOPS_WHERE_CASE(false, true, true)
            NNOPS_WHERE_CASE(false, true, false)
            NNOPS_WHERE_CASE(false, false, true)
            NNOPS_WHERE_CASE(false, false, false)
#undef NNOPS_WHERE_CASE
        }
    }
    if (cs <= 1 && xs <= 1 && ys <= 1) {
        if (cs == 1) {
            if (xs == 1) {
                if (ys == 1) {
                    where_run_scalar<T, true, true, true>(c, x, y, o, run);
                } else {
                    where_run_scalar<T, true, true, false>(c, x, y, o, run);
                }
            } else {
                if (ys == 1) {
                    where_run_scalar<T, true, false, true>(c, x, y, o, run);
                } else {
                    where_run_scalar<T, true, false, false>(c, x, y, o, run);
                }
            }
        } else {
            if (xs == 1) {
                if (ys == 1) {
                    where_run_scalar<T, false, true, true>(c, x, y, o, run);
                } else {
                    where_run_scalar<T, false, true, false>(c, x, y, o, run);
                }
            } else {
                if (ys == 1) {
                    where_run_scalar<T, false, false, true>(c, x, y, o, run);
                } else {
                    where_run_scalar<T, false, false, false>(c, x, y, o, run);
                }
            }
        }
        return;
    }

    for (int64_t i = 0; i < run; ++i) {
        o[i] = c[i * cs] ? x[i * xs] : y[i * ys];
    }
}

template <typename T>
void where_impl(TensorView& out, std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto* cond = inputs[0].ptr<uint8_t>();
    const auto* xp = inputs[1].ptr<T>();
    const auto* yp = inputs[2].ptr<T>();
    auto* dst = out.ptr<T>();

    // One contiguous run per body call: the per-element odometer is gone and
    // the branch operands are read at a stride the compiler can see; float
    // runs with 0/1 steps take the SIMD select path in where_run_dispatch.
    broadcast_walk_run<3>(out, inputs.data(), ctx,
                          [&](int64_t oo, const int64_t* off, const int64_t* step, int64_t run) {
                              where_run_dispatch<T>(cond + off[0], xp + off[1], yp + off[2],
                                                    dst + oo, run, step[0], step[1], step[2]);
                          });
}

} // anonymous namespace

Status where_cpu(const WhereAttributes&, TensorView& output, std::span<const TensorView> inputs,
                 const ComputeContext& ctx)
{
    if (!for_each_data_type(inputs[1].data_type(), [&](auto tag) {
            using T = typename decltype(tag)::type;
            where_impl<T>(output, inputs, ctx);
        })) {
        return Status::unsupported;
    }
    return Status::ok;
}

} // namespace nnops::backend::cpu
