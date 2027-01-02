#pragma once
/// @file i8_requant_store.hpp
/// @brief The 8-bit requantizing store the int8 MMA kernels share: s8×s8
/// accumulators written as the destination's bytes.
///
///     out = sat(round_even((acc + bias[n]) * (s_a/s_out * s_b[n])) + zp_out)
///
/// Relu is a floor of zero before the scale — the compensated accumulate is the
/// true product, so its sign is the activation's. `vqmovn`/`vqmovun` saturate at
/// the destination's range, which is exactly the clamp the generic int8 row
/// pass applies, so no separate min/max is needed; the zero point is added with
/// a saturating add, so a product past int32 still lands on an end byte.
///
/// A live `Int8EpiTail` switches the store to the fp row pass's arithmetic in
/// the value domain: the bias, then the QuantizeLinear round trip (fma into its
/// grid, nearest-even, back out), then the destination's fma, also nearest-even.
/// The epilogue's clip and relu are not fp ops there — both are folded into the
/// tail's `out_lo`/`out_hi`, the trap on the final code, because the map from
/// value to code is monotone. The int32 relu floor is skipped when tailed: it
/// would floor the raw accumulate, which the reference does not.
///
/// The kernels take the per-column int32 bias already folded with the A-side
/// shift ((a_bias_offset + zp_a) * r_b[n], see the callers), so one vector add
/// is the whole per-element correction. Everything here is baseline NEON: the
/// SDOT and SMMLA routes share it.
///
/// Every index into the column blocks is a literal — the three-group wider
/// forms are written out instead of looping to a template bound. A loop costs
/// nothing on a compiler that unrolls it and everything on one that does not:
/// the arrays would be indexed at run time and stay in memory.

#include <arm_neon.h>
#include <cstdint>
#include <type_traits>

#include "backend/cpu/common/common_utils.hpp"

namespace nnops::backend::cpu::aarch64 {

/// The kernel signature the requantizing rungs are dispatched through.
template <class TOut>
using MmaI8EpiFn = void (*)(int, int, int, TOut*, int64_t, const int8_t*, const int8_t*, int,
                            const float*, float, float, float, const int32_t*, int32_t, bool,
                            const Int8EpiTail*);

/// One four-column group's scale and bias. Hoisted out of the row pairs: without
/// it a panel reloads and re-multiplies them once per row.
template <int NG>
__attribute__((always_inline)) inline void
i8_col_q(float32x4_t (&sc)[NG], int32x4_t (&bi)[NG], float32x4_t (&tb)[NG], float32x4_t vk,
         float32x4_t vout, float32x4_t vreq, const float* s_b, const int32_t* col_bias,
         const float* tail_bias) noexcept
{
    static_assert(NG >= 1 && NG <= 3, "a panel is one to three column groups");
    const int32x4_t vz = vdupq_n_s32(0);
    const float32x4_t vzf = vdupq_n_f32(0.0f);
    // (s_a * s_w) / s_out, ORT's QLinearConv association.
    sc[0] = s_b ? vdivq_f32(vmulq_f32(vk, vld1q_f32(s_b + 0)), vout) : vreq;
    bi[0] = col_bias ? vld1q_s32(col_bias + 0) : vz;
    tb[0] = tail_bias ? vld1q_f32(tail_bias + 0) : vzf;
    if constexpr (NG > 1) {
        sc[1] = s_b ? vdivq_f32(vmulq_f32(vk, vld1q_f32(s_b + 4)), vout) : vreq;
        bi[1] = col_bias ? vld1q_s32(col_bias + 4) : vz;
        tb[1] = tail_bias ? vld1q_f32(tail_bias + 4) : vzf;
    }
    if constexpr (NG > 2) {
        sc[2] = s_b ? vdivq_f32(vmulq_f32(vk, vld1q_f32(s_b + 8)), vout) : vreq;
        bi[2] = col_bias ? vld1q_s32(col_bias + 8) : vz;
        tb[2] = tail_bias ? vld1q_f32(tail_bias + 8) : vzf;
    }
}

/// One group at `BASE` columns of a tail, where the last group can be narrower
/// than four columns: only the live lanes are read, and the dead ones stay zero
/// rather than reading past the table's end. Only live lanes are ever stored,
/// so their values do not matter. No local buffer: the lanes are assembled with
/// vector lane inserts, so nothing here is a stack object.
template <int BASE>
__attribute__((always_inline)) inline void
i8_col_group_live(float32x4_t& sc, int32x4_t& bi, float32x4_t& tb, float32x4_t vk,
                  float32x4_t vout, float32x4_t vreq, const float* s_b,
                  const int32_t* col_bias, const float* tail_bias, int live) noexcept
{
    const int32x4_t vz = vdupq_n_s32(0);
    if (live >= BASE + 4) {
        sc = s_b ? vdivq_f32(vmulq_f32(vk, vld1q_f32(s_b + BASE)), vout) : vreq;
        bi = col_bias ? vld1q_s32(col_bias + BASE) : vz;
        tb = tail_bias ? vld1q_f32(tail_bias + BASE) : vdupq_n_f32(0.0f);
        return;
    }
    const int lanes = live - BASE;
    float32x4_t s4 = vdupq_n_f32(0.0f);
    int32x4_t b4 = vz;
    float32x4_t t4 = vdupq_n_f32(0.0f);
    if (lanes > 0) {
        if (s_b) {
            s4 = vsetq_lane_f32(s_b[BASE + 0], s4, 0);
        }
        if (col_bias) {
            b4 = vsetq_lane_s32(col_bias[BASE + 0], b4, 0);
        }
        if (tail_bias) {
            t4 = vsetq_lane_f32(tail_bias[BASE + 0], t4, 0);
        }
    }
    if (lanes > 1) {
        if (s_b) {
            s4 = vsetq_lane_f32(s_b[BASE + 1], s4, 1);
        }
        if (col_bias) {
            b4 = vsetq_lane_s32(col_bias[BASE + 1], b4, 1);
        }
        if (tail_bias) {
            t4 = vsetq_lane_f32(tail_bias[BASE + 1], t4, 1);
        }
    }
    if (lanes > 2) {
        if (s_b) {
            s4 = vsetq_lane_f32(s_b[BASE + 2], s4, 2);
        }
        if (col_bias) {
            b4 = vsetq_lane_s32(col_bias[BASE + 2], b4, 2);
        }
        if (tail_bias) {
            t4 = vsetq_lane_f32(tail_bias[BASE + 2], t4, 2);
        }
    }
    sc = s_b ? vdivq_f32(vmulq_f32(vk, s4), vout) : vreq;
    bi = col_bias ? b4 : vz;
    tb = tail_bias ? t4 : vdupq_n_f32(0.0f);
}

/// The tail's per-column scale and bias: one call per group, literals only.
template <int NG>
__attribute__((always_inline)) inline void
i8_col_q_live(float32x4_t (&sc)[NG], int32x4_t (&bi)[NG], float32x4_t (&tb)[NG],
              float32x4_t vk, float32x4_t vout, float32x4_t vreq, const float* s_b,
              const int32_t* col_bias, const float* tail_bias, int live) noexcept
{
    static_assert(NG >= 1 && NG <= 3, "a panel is one to three column groups");
    i8_col_group_live<0>(sc[0], bi[0], tb[0], vk, vout, vreq, s_b, col_bias, tail_bias, live);
    if constexpr (NG > 1) {
        i8_col_group_live<4>(sc[1], bi[1], tb[1], vk, vout, vreq, s_b, col_bias, tail_bias,
                             live);
    }
    if constexpr (NG > 2) {
        i8_col_group_live<8>(sc[2], bi[2], tb[2], vk, vout, vreq, s_b, col_bias, tail_bias,
                             live);
    }
}

/// Four columns of one row: bias, Relu, scale, round, offset, narrow, store.
template <class TOut>
__attribute__((always_inline)) inline void
i8_store4q(TOut* dst, int32x4_t v, float32x4_t vscale, int32x4_t vbias, int32x4_t vlo,
           int32x4_t vzp, float32x4_t vtb, const Int8EpiTail* tail) noexcept
{
    const bool tailed = tail != nullptr && (tail->qdq_scale > 0.0f || tail->clip);
    v = vaddq_s32(v, vbias);
    if (!tailed) {
        v = vmaxq_s32(v, vlo);
    }
    float32x4_t f = vmulq_f32(vcvtq_f32_s32(v), vscale);
    int32x4_t q;
    if (tailed) {
        if (tail->bias != nullptr) {
            f = vaddq_f32(f, vtb);
        }
        if (tail->qdq_scale > 0.0f) {
            const int32x4_t z = vdupq_n_s32(tail->qdq_zp);
            // QuantizeLinear order: round the quotient, then add the zero
            // point; folding zp into the FMA loses the fraction it needs.
            int32x4_t k = vaddq_s32(
                vcvtnq_s32_f32(vmulq_f32(f, vdupq_n_f32(tail->inv_qdq_scale))), z);
            k = vmaxq_s32(k, vdupq_n_s32(tail->qdq_min));
            k = vminq_s32(k, vdupq_n_s32(tail->qdq_max));
            f = vmulq_f32(vcvtq_f32_s32(vsubq_s32(k, z)), vdupq_n_f32(tail->qdq_scale));
        }
        // The final code is an integer: round the scaled value, add the
        // destination zero point, then clamp to the folded clip/relu code
        // range (out_lo/out_hi are already within the storage range).
        q = vaddq_s32(
            vcvtnq_s32_f32(vmulq_f32(f, vdupq_n_f32(tail->inv_out_scale))),
            vdupq_n_s32(tail->out_zp));
        q = vminq_s32(vmaxq_s32(q, vdupq_n_s32(tail->out_lo)),
                      vdupq_n_s32(tail->out_hi));
    } else {
        q = vqaddq_s32(vcvtnq_s32_f32(f), vzp);
    }
    const int16x4_t i16 = vqmovn_s32(q);
    if constexpr (std::is_same_v<TOut, uint8_t>) {
        const uint8x8_t v8 = vqmovun_s16(vcombine_s16(i16, i16));
        vst1_lane_u32(reinterpret_cast<uint32_t*>(dst), vreinterpret_u32_u8(v8), 0);
    } else {
        const int8x8_t v8 = vqmovn_s16(vcombine_s16(i16, i16));
        vst1_lane_s32(reinterpret_cast<int32_t*>(dst), vreinterpret_s32_s8(v8), 0);
    }
}

/// The same for a ragged group: `live` (1-3) bytes are written, one lane at a
/// time — no buffer and no run-time loop, so the tail's accumulators stay in
/// registers on a compiler that would otherwise leave this block in memory.
template <class TOut>
__attribute__((always_inline)) inline void
i8_store4q_lanes(TOut* dst, int live, int32x4_t v, float32x4_t vscale, int32x4_t vbias,
                 int32x4_t vlo, int32x4_t vzp, float32x4_t vtb,
                 const Int8EpiTail* tail) noexcept
{
    const bool tailed = tail != nullptr && (tail->qdq_scale > 0.0f || tail->clip);
    v = vaddq_s32(v, vbias);
    if (!tailed) {
        v = vmaxq_s32(v, vlo);
    }
    float32x4_t f = vmulq_f32(vcvtq_f32_s32(v), vscale);
    int32x4_t q;
    if (tailed) {
        if (tail->bias != nullptr) {
            f = vaddq_f32(f, vtb);
        }
        if (tail->qdq_scale > 0.0f) {
            const int32x4_t z = vdupq_n_s32(tail->qdq_zp);
            // QuantizeLinear order: round the quotient, then add the zero
            // point; folding zp into the FMA loses the fraction it needs.
            int32x4_t k = vaddq_s32(
                vcvtnq_s32_f32(vmulq_f32(f, vdupq_n_f32(tail->inv_qdq_scale))), z);
            k = vmaxq_s32(k, vdupq_n_s32(tail->qdq_min));
            k = vminq_s32(k, vdupq_n_s32(tail->qdq_max));
            f = vmulq_f32(vcvtq_f32_s32(vsubq_s32(k, z)), vdupq_n_f32(tail->qdq_scale));
        }
        q = vaddq_s32(
            vcvtnq_s32_f32(vmulq_f32(f, vdupq_n_f32(tail->inv_out_scale))),
            vdupq_n_s32(tail->out_zp));
        q = vminq_s32(vmaxq_s32(q, vdupq_n_s32(tail->out_lo)),
                      vdupq_n_s32(tail->out_hi));
    } else {
        q = vqaddq_s32(vcvtnq_s32_f32(f), vzp);
    }
    const int16x4_t i16 = vqmovn_s32(q);
    uint8x8_t bytes;
    if constexpr (std::is_same_v<TOut, uint8_t>) {
        bytes = vqmovun_s16(vcombine_s16(i16, i16));
    } else {
        bytes = vreinterpret_u8_s8(vqmovn_s16(vcombine_s16(i16, i16)));
    }
    uint8_t* const p = reinterpret_cast<uint8_t*>(dst);
    vst1_lane_u8(p + 0, bytes, 0);
    if (live > 1) {
        vst1_lane_u8(p + 1, bytes, 1);
    }
    if (live > 2) {
        vst1_lane_u8(p + 2, bytes, 2);
    }
}

} // namespace nnops::backend::cpu::aarch64
