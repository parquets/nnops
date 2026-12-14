/// @file where.cpp
/// @brief CPU Where — a three-operand broadcast select.
///
/// The condition is read as raw bytes: a signed byte is nonzero exactly when
/// its bits are, so s8 and u8 share one test. Only the two branches are typed.
///
/// The walk hands out one contiguous output run at a time, so a broadcast
/// condition (a mask row) or a broadcast branch is one load per run instead of
/// one per element. On x86-64 AVX2 an f32 run whose operand steps are 0/1 is
/// selected eight lanes at a time with a byte-mask blend.

#include "nnops/ops/where.hpp"
#include "nnops/detail/assert.hpp"
#include "common/broadcast_walk.hpp"
#include "common/dtype_dispatch.hpp"
#include "nnops/detail/simd/simd.hpp"

#include <cstdint>
#include <type_traits>
#include <utility>

#if defined(NNOPS_ARCH_X86_64) && defined(__AVX__)
#include <immintrin.h>
#endif

namespace nnops::backend::cpu {

namespace {

template <typename T, bool CS, bool XS, bool YS>
void where_run_scalar(const uint8_t* c, const T* x, const T* y, T* o, int64_t run)
{
    for (int64_t i = 0; i < run; ++i) {
        o[i] = (CS ? c[i] : c[0]) ? (XS ? x[i] : x[0]) : (YS ? y[i] : y[0]);
    }
}

#if defined(NNOPS_ARCH_X86_64) && defined(__AVX__)
template <bool CS, bool XS, bool YS>
void where_run_f32_vec(const uint8_t* c, const float* x, const float* y, float* o, int64_t run)
{
    int64_t i = 0;
    for (; i + 8 <= run; i += 8) {
        __m256i ci;
        if constexpr (CS) {
            const __m128i eight = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c + i));
            ci = _mm256_cvtepu8_epi32(eight);
        } else {
            ci = _mm256_set1_epi32(static_cast<int>(c[0]));
        }
        const __m256 mask =
            _mm256_castsi256_ps(_mm256_cmpgt_epi32(ci, _mm256_setzero_si256()));
        const __m256 xv = XS ? _mm256_loadu_ps(x + i) : _mm256_set1_ps(x[0]);
        const __m256 yv = YS ? _mm256_loadu_ps(y + i) : _mm256_set1_ps(y[0]);
        _mm256_storeu_ps(o + i, _mm256_blendv_ps(yv, xv, mask));
    }
    for (; i < run; ++i) {
        const uint8_t cv = CS ? c[i] : c[0];
        const float xv = XS ? x[i] : x[0];
        const float yv = YS ? y[i] : y[0];
        o[i] = cv ? xv : yv;
    }
}
#endif

template <typename T>
void where_run_dispatch(const uint8_t* c, const T* x, const T* y, T* o, int64_t run, int64_t cs,
                        int64_t xs, int64_t ys)
{
    if (cs <= 1 && xs <= 1 && ys <= 1) {
#if defined(NNOPS_ARCH_X86_64) && defined(__AVX__)
        if constexpr (std::is_same_v<T, float>) {
#define NNOPS_WHERE_CASE(CS, XS, YS)                                        \
    if (cs == (CS ? 1 : 0) && xs == (XS ? 1 : 0) && ys == (YS ? 1 : 0)) {   \
        where_run_f32_vec<CS, XS, YS>(c, x, y, o, run);                     \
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
#endif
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
    // the branch operands are read at a stride the compiler can see; f32 runs
    // with 0/1 steps take the AVX2 blend path in where_run_dispatch.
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
