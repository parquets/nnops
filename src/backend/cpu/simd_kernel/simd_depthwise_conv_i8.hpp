#pragma once
/// @file simd_depthwise_conv_i8.hpp
/// @brief Integer depthwise convolution micro-kernels for 8-bit activations.
///
/// The quantized route no longer dequantizes the activation or the filter into
/// float lanes: both operands are centered in integer lanes and accumulated
/// into int32. The float domain is entered once, at the store, to apply the
/// per-channel scale/bias, the epilogue and the requantize.
///
/// Layout: a channel block is 8 lanes (kDwI8Lanes), small enough that all the
/// multipliers and the four-row accumulator set stay in registers on every
/// architecture. Two integer modes are compiled:
///
///   * fast (`FAST = true`, AArch64 only): the centered filter values fit s8,
///     so a tap is one `vmull_s8` plus two widening adds (`vaddw_s16`). The
///     activation is centered to s8 on load:
///       - s8 activation: raw bytes, offset = 0;
///       - u8 activation: XOR 0x80 (`x - 128`), offset = 128.
///     The input zero point is not subtracted per tap; it folds into a
///     per-channel int32 correction seeded into the accumulator:
///         Σ (x - zp)(w - wz) = Σ (x - offset)(w - wz)
///                              + (offset - zp) · Σ (w - wz)
///
///   * general (`FAST = false`): arbitrary zero points, so both operands are
///     centered into int16 and multiplied into int32 with `vmlal_s16`
///     (AArch64), `_mm256_mullo_epi32` on widened int32 lanes (x86_64 AVX2),
///     or a scalar loop elsewhere. The filter is always int16 here.
///
/// The kernel writes the int32 accumulator to a compact tile
/// `[4 rows][tile_cols][8 lanes]`; the driver's store pass converts and applies
/// the epilogue once per output value, so the integer tap loop stays
/// branch-light and the epilogue is not paid per tap.
///
/// Both the 2-D/3-D generic geometry (row table + window span, shared with the
/// fp route) and a straight-line 3x3 kernel are provided. The 3x3 kernel covers
/// the main cost of MobileNet-style networks: stride 1 or 2, any padding, no
/// dilation, one depth plane. On the fast path an interior column pairs its
/// taps into int16 partials (one `vmull_s8` + one `vmlal_s8` per pair) and
/// widens once into int32; a pair is exact for every s8 input because a weight
/// of -128 is excluded (`|-128 * w| <= 16256` for |w| <= 127, so two products
/// stay in int16). A block with a -128 centered weight falls back to the exact
/// per-tap path.
///
/// All of this uses baseline AArch64 NEON instructions (`vmull_s8`,
/// `vmlal_s8`, `vaddw_s16`), like ncnn's pack8 int8 depthwise kernel — no
/// FEAT_I8MM / FEAT_DotProd instruction is emitted, so there is no runtime ISA
/// gate here. A future SMMLA/SDOT depthwise variant would need the same gate
/// the int8 conv route uses (`i8mm_enabled()` in matmul_helper.h, which also
/// checks `simd::cpu_has_i8mm()` at runtime).

#include "nnops/core/epilogue.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "simd_depthwise_conv.hpp"
#include "simd_epilogue.hpp"
#include "simd_quant.hpp"
#include "simd_window.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(NNOPS_ARCH_AARCH64)
#include <arm_neon.h>
#elif defined(NNOPS_ARCH_X86_64) && defined(__AVX2__)
#include <immintrin.h>
#endif

namespace nnops::kernel {

/// Channels per integer block: one int8x8 NEON vector / one 32-bit AVX2 ymm.
constexpr int64_t kDwI8Lanes = 8;

/// Weight storage for one channel block, tap-major dense
/// `[taps][kDwI8Lanes]`.
///
/// The fast mode is compiled only on AArch64; everywhere else only
/// `FAST = false` is instantiated and the weights stay int16.
template <bool FAST>
using DwI8Weight = std::conditional_t<FAST, int8_t, int16_t>;

#if defined(NNOPS_ARCH_AARCH64)

/// Vector form of a tap's filter weights.
template <bool FAST>
using DwI8WVec = std::conditional_t<FAST, int8x8_t, int16x8_t>;

template <bool FAST>
inline DwI8WVec<FAST> dw_i8_wload(const DwI8Weight<FAST>* w) noexcept
{
    if constexpr (FAST) {
        return vld1_s8(w);
    } else {
        return vld1q_s16(w);
    }
}

/// Load eight centered-to-s8 activation codes.
template <typename InT, bool FULL>
inline int8x8_t dw_i8_load_s8(const InT* p, int64_t lanes) noexcept
{
    if constexpr (std::is_same_v<InT, int8_t>) {
        if constexpr (FULL) {
            return vld1_s8(p);
        } else {
            int8_t tmp[kDwI8Lanes] = {};
            std::memcpy(tmp, p, static_cast<size_t>(lanes));
            return vld1_s8(tmp);
        }
    } else {
        static_assert(std::is_same_v<InT, uint8_t>, "8-bit activation expected");
        uint8x8_t v;
        if constexpr (FULL) {
            v = vld1_u8(p);
        } else {
            uint8_t tmp[kDwI8Lanes] = {};
            std::memcpy(tmp, p, static_cast<size_t>(lanes));
            v = vld1_u8(tmp);
        }
        // u8 code x -> signed code x - 128.
        return vreinterpret_s8_u8(veor_u8(v, vdup_n_u8(0x80)));
    }
}

/// Load eight activation codes widened to int16 and centered by @p zp.
template <typename InT, bool FULL>
inline int16x8_t dw_i8_load_s16(const InT* p, int64_t lanes, int16x8_t zp) noexcept
{
    if constexpr (std::is_same_v<InT, int8_t>) {
        int8x8_t v;
        if constexpr (FULL) {
            v = vld1_s8(p);
        } else {
            int8_t tmp[kDwI8Lanes] = {};
            std::memcpy(tmp, p, static_cast<size_t>(lanes));
            v = vld1_s8(tmp);
        }
        return vsubq_s16(vmovl_s8(v), zp);
    } else {
        static_assert(std::is_same_v<InT, uint8_t>, "8-bit activation expected");
        uint8x8_t v;
        if constexpr (FULL) {
            v = vld1_u8(p);
        } else {
            uint8_t tmp[kDwI8Lanes] = {};
            std::memcpy(tmp, p, static_cast<size_t>(lanes));
            v = vld1_u8(tmp);
        }
        // Dead tail lanes are zero codes -> (0 - zp), multiplied by a zero
        // filter lane, so they contribute nothing.
        return vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(v)), zp);
    }
}

template <typename InT, bool FAST>
struct DwI8Acc {
    int32x4_t lo;
    int32x4_t hi;
    int16x8_t zp;

    /// Seed the accumulator. The fast mode starts from the whole-block
    /// correction when every tap of the window is valid (@p use_corr), and
    /// from zero on the border, where each valid tap folds its own share of
    /// the correction through tap_corr().
    inline void init(const int32_t* corr, int32_t in_zp, bool use_corr) noexcept
    {
        zp = vdupq_n_s16(static_cast<int16_t>(in_zp));
        if constexpr (FAST) {
            if (use_corr) {
                lo = vld1q_s32(corr);
                hi = vld1q_s32(corr + 4);
            } else {
                lo = vdupq_n_s32(0);
                hi = vdupq_n_s32(0);
            }
        } else {
            lo = vdupq_n_s32(0);
            hi = vdupq_n_s32(0);
        }
    }

    /// One valid tap with the activation centered by the fast-mode offset and
    /// the weight already centered. No zero-point correction is added here; the
    /// interior path seeds it once in init().
    template <bool FULL>
    inline void tap(const InT* p, DwI8WVec<FAST> w, int64_t lanes) noexcept
    {
        if constexpr (FAST) {
            const int8x8_t x = dw_i8_load_s8<InT, FULL>(p, lanes);
            const int16x8_t pr = vmull_s8(x, w);
            lo = vaddw_s16(lo, vget_low_s16(pr));
            hi = vaddw_s16(hi, vget_high_s16(pr));
        } else {
            const int16x8_t x = dw_i8_load_s16<InT, FULL>(p, lanes, zp);
            lo = vmlal_s16(lo, vget_low_s16(x), vget_low_s16(w));
            hi = vmlal_s16(hi, vget_high_s16(x), vget_high_s16(w));
        }
    }

    /// One valid tap on the border: (x - offset)·wc + coef·wc, so the sum over
    /// the valid taps is (x - in_zp)·wc without needing the whole-block sum.
    template <bool FULL>
    inline void tap_corr(const InT* p, DwI8WVec<FAST> w, int64_t lanes,
                         int32_t coef) noexcept
    {
        if constexpr (FAST) {
            const int8x8_t x = dw_i8_load_s8<InT, FULL>(p, lanes);
            const int16x8_t pr = vmull_s8(x, w);
            lo = vaddw_s16(lo, vget_low_s16(pr));
            hi = vaddw_s16(hi, vget_high_s16(pr));
            const int16x8_t w16 = vmovl_s8(w);
            const int16x4_t c16 = vdup_n_s16(static_cast<int16_t>(coef));
            lo = vmlal_s16(lo, vget_low_s16(w16), c16);
            hi = vmlal_s16(hi, vget_high_s16(w16), c16);
        } else {
            tap<FULL>(p, w, lanes);
        }
    }

    inline void store(int32_t* dst) const noexcept
    {
        vst1q_s32(dst, lo);
        vst1q_s32(dst + 4, hi);
    }
};

#elif defined(NNOPS_ARCH_X86_64) && defined(__AVX2__)

template <bool FAST>
using DwI8WVec = __m256i;

template <bool FAST>
inline DwI8WVec<FAST> dw_i8_wload(const DwI8Weight<FAST>* w) noexcept
{
    static_assert(!FAST, "the x86 integer route uses int16 weights");
    return _mm256_cvtepi16_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(w)));
}

/// Load eight codes, zero-extend/sign-extend to int32 and center by @p zp.
template <typename InT, bool FULL>
inline __m256i dw_i8_load_x86(const InT* p, int64_t lanes, __m256i zp) noexcept
{
    int64_t bits = 0;
    if constexpr (FULL) {
        std::memcpy(&bits, p, sizeof(InT) * kDwI8Lanes);
    } else {
        InT tmp[kDwI8Lanes] = {};
        std::memcpy(tmp, p, static_cast<size_t>(lanes) * sizeof(InT));
        std::memcpy(&bits, tmp, sizeof(tmp));
    }
    const __m128i raw = _mm_cvtsi64_si128(bits);
    __m256i v;
    if constexpr (std::is_same_v<InT, int8_t>) {
        v = _mm256_cvtepi8_epi32(raw);
    } else {
        static_assert(std::is_same_v<InT, uint8_t>, "8-bit activation expected");
        v = _mm256_cvtepu8_epi32(raw);
    }
    return _mm256_sub_epi32(v, zp);
}

template <typename InT, bool FAST>
struct DwI8Acc {
    static_assert(!FAST, "the x86 integer route uses the general mode");
    __m256i acc;
    __m256i zp;

    inline void init(const int32_t* /*corr*/, int32_t in_zp,
                     bool /*use_corr*/) noexcept
    {
        acc = _mm256_setzero_si256();
        zp = _mm256_set1_epi32(in_zp);
    }

    template <bool FULL>
    inline void tap(const InT* p, DwI8WVec<FAST> w, int64_t lanes) noexcept
    {
        const __m256i x = dw_i8_load_x86<InT, FULL>(p, lanes, zp);
        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(x, w));
    }

    template <bool FULL>
    inline void tap_corr(const InT* p, DwI8WVec<FAST> w, int64_t lanes,
                         int32_t /*coef*/) noexcept
    {
        tap<FULL>(p, w, lanes);
    }

    inline void store(int32_t* dst) const noexcept
    {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), acc);
    }
};

#else

template <bool FAST>
using DwI8WVec = const DwI8Weight<FAST>*;

template <bool FAST>
inline DwI8WVec<FAST> dw_i8_wload(const DwI8Weight<FAST>* w) noexcept
{
    return w;
}

template <typename InT, bool FAST>
struct DwI8Acc {
    int32_t acc[kDwI8Lanes];
    int32_t zp;

    inline void init(const int32_t* /*corr*/, int32_t in_zp,
                     bool /*use_corr*/) noexcept
    {
        for (int64_t l = 0; l < kDwI8Lanes; ++l) {
            acc[l] = 0;
        }
        zp = in_zp;
    }

    template <bool FULL>
    inline void tap(const InT* p, DwI8WVec<FAST> w, int64_t lanes) noexcept
    {
        const int64_t n = FULL ? kDwI8Lanes : lanes;
        for (int64_t l = 0; l < n; ++l) {
            acc[l] += (static_cast<int32_t>(p[l]) - zp) * static_cast<int32_t>(w[l]);
        }
    }

    template <bool FULL>
    inline void tap_corr(const InT* p, DwI8WVec<FAST> w, int64_t lanes,
                         int32_t /*coef*/) noexcept
    {
        tap<FULL>(p, w, lanes);
    }

    inline void store(int32_t* dst) const noexcept
    {
        std::memcpy(dst, acc, sizeof(acc));
    }
};

#endif

/// Convert one int32 accumulator vector to the float value domain with the
/// per-lane scale and bias already in vector registers.
inline v_f32x8 dw_i8_dequant8_v(const int32_t* acc, v_f32x8 scale,
                                v_f32x8 bias) noexcept
{
#if defined(NNOPS_ARCH_AARCH64)
    const v_f32x8 f(vcvtq_f32_s32(vld1q_s32(acc)),
                    vcvtq_f32_s32(vld1q_s32(acc + 4)));
    return v_fmadd(f, scale, bias);
#elif defined(NNOPS_ARCH_X86_64) && defined(__AVX__)
    const __m256 a = _mm256_cvtepi32_ps(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc)));
    return v_f32x8(_mm256_fmadd_ps(a, scale.val, bias.val));
#else
    alignas(32) float s[kDwI8Lanes];
    alignas(32) float b[kDwI8Lanes];
    v_store(s, scale);
    v_store(b, bias);
    float tmp[kDwI8Lanes];
    for (int64_t l = 0; l < kDwI8Lanes; ++l) {
        tmp[l] = static_cast<float>(acc[l]) * s[l] + b[l];
    }
    return v_load(tmp);
#endif
}

/// Convert one int32 accumulator vector to the float value domain:
/// `float(acc) * scale + bias`, per lane.
inline v_f32x8 dw_i8_dequant8(const int32_t* acc, const float* scale,
                              const float* bias) noexcept
{
    return dw_i8_dequant8_v(acc, v_load(scale), v_load(bias));
}

/// Requantize one eight-lane float vector directly into the destination
/// bytes. The x86 AVX2 path keeps the vector in registers instead of bouncing
/// through the stack buffer the generic `requantize_8` takes; the arithmetic
/// matches `requantize_8` operation for operation (multiply, round, add zero,
/// saturating packs).
template <typename OutT>
inline void dw_i8_requant_store8(OutT* dst, v_f32x8 v, float inv_scale, float zero) noexcept
{
#if defined(NNOPS_ARCH_X86_64) && defined(__AVX2__)
    const __m256 scaled = _mm256_mul_ps(v.val, _mm256_set1_ps(inv_scale));
    const __m256i q = _mm256_cvtps_epi32(scaled);
    const __m256i qz = _mm256_add_epi32(q, _mm256_set1_epi32(static_cast<int32_t>(zero)));
    const __m128i i16 =
        _mm_packs_epi32(_mm256_castsi256_si128(qz), _mm256_extracti128_si256(qz, 1));
    const __m128i i8 = std::is_same_v<OutT, uint8_t> ? _mm_packus_epi16(i16, i16)
                                                     : _mm_packs_epi16(i16, i16);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), i8);
#else
    alignas(32) float buf[kDwI8Lanes];
    v_store(buf, v);
    quant_kernel::requantize_8<OutT>(dst, buf, inv_scale, zero);
#endif
}

// =========================================================================
//  Accumulate into the int32 tile
// =========================================================================
//
// Tile layout: `tile[(r * tile_cols + (ow - p.ow0)) * kDwI8Lanes + lane]`.
// Dead tail lanes (< 8 live channels) get zero weights and a zero correction,
// so their accumulator lanes are zero and the store pass ignores them.

/// Straight-line 3x3 for one 8-channel block, four output rows per call (the
/// tail group masks its missing rows). Requires no dilation, one depth plane,
/// and stride 1 or 2.
template <bool FAST, bool FULL, typename InT>
inline void dw_i8_tile_3x3(const InT* in_blk, const DwI8Weight<FAST>* wc,
                           const int32_t* corr, const DwConvParams& p,
                           int32_t* tile, int64_t tile_cols, int64_t rows_here,
                           int64_t lanes, int32_t in_zp, bool paired) noexcept
{
    const int64_t C = p.pix_stride;
    const int64_t ow0 = p.ow0;
    const int64_t ow_end = (p.ow_end >= 0) ? p.ow_end : p.OW;

    const InT* row[4][3];
    bool row_ok[4][3];
    bool all_rows = true;
    for (int64_t r = 0; r < 4; ++r) {
        for (int64_t kh = 0; kh < 3; ++kh) {
            const int64_t ih = (p.oh + r) * p.SH + kh * p.DH - p.PH;
            const bool ok = (r < rows_here) && ih >= 0 && ih < p.IH;
            row_ok[r][kh] = ok;
            row[r][kh] = ok ? in_blk + ih * p.in_row_stride - p.PW * C : nullptr;
            all_rows = all_rows && ok;
        }
    }

    const WindowSpan span = window_span(p, 3, p.DW);
    const int64_t ow_lo = span.lo;
    const int64_t ow_hi = span.hi;
    const int64_t tap_lo = span.tap_lo;
    const int64_t tap_hi = span.tap_hi;

    // Fast-mode offset applied by dw_i8_load_s8 (u8: x - 128; s8: x).
    constexpr int32_t kInputOffset = std::is_same_v<InT, uint8_t> ? 128 : 0;
    const int32_t coef = kInputOffset - in_zp;

#if defined(NNOPS_ARCH_AARCH64)
    // Paired-interior state (fast mode only): each int16 partial sums two
    // taps, which is exact as long as no centered weight is -128 (a product
    // with |w| <= 127 is at most 16256, so a pair stays within int16). The
    // driver checks the weights once per block and sets `paired`.
    int8x8_t wv[9];
    int32x4_t corr_lo = vdupq_n_s32(0);
    int32x4_t corr_hi = vdupq_n_s32(0);
    const bool use_corr = coef != 0;
    if constexpr (FAST) {
        if (paired) {
            for (int64_t t = 0; t < 9; ++t) {
                wv[t] = vld1_s8(wc + t * kDwI8Lanes);
            }
            if (use_corr) {
                corr_lo = vld1q_s32(corr);
                corr_hi = vld1q_s32(corr + 4);
            }
        }
    }
#endif

#if defined(NNOPS_ARCH_X86_64) && defined(__AVX2__)
    // AVX2 fast path: pair two taps per vpmaddwd. Two signed 8-bit
    // activations are interleaved and sign-extended to 16-bit, one
    // vpmaddwd against the interleaved centered weights produces the
    // pair's eight int32 lane sums in one instruction. Weights are
    // pre-interleaved once per call; the nine taps become four pairs and
    // one single (paired with a zero lane).
    __m256i wpair[4];
    __m256i wsingle;
    if constexpr (!FAST && FULL) {
        const int16_t* const w16 = reinterpret_cast<const int16_t*>(wc);
        alignas(32) int16_t tmp[16];
        for (int p = 0; p < 4; ++p) {
            for (int l = 0; l < 8; ++l) {
                tmp[2 * l] = w16[(2 * p) * 8 + l];
                tmp[2 * l + 1] = w16[(2 * p + 1) * 8 + l];
            }
            wpair[p] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp));
        }
        for (int l = 0; l < 8; ++l) {
            tmp[2 * l] = w16[8 * 8 + l];
            tmp[2 * l + 1] = 0;
        }
        wsingle = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp));
    }
    const __m128i zbytes = _mm_setzero_si128();
    const __m128i xorsign = _mm_set1_epi8(static_cast<char>(0x80));
    const auto load_cent = [&](const InT* ptr) -> __m128i {
        __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
        if constexpr (std::is_same_v<InT, uint8_t>) {
            raw = _mm_xor_si128(raw, xorsign);
        }
        return raw;
    };
#endif
    using Acc = DwI8Acc<InT, FAST>;
    for (int64_t ow = ow0; ow < ow_end; ++ow) {
        const bool interior = all_rows && ow >= ow_lo && ow <= ow_hi;
#if defined(NNOPS_ARCH_X86_64) && defined(__AVX2__)
        if constexpr (!FAST && FULL) {
            if (interior) {
                const __m256i vcorr =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(corr));
                const int64_t base = ow * p.SW;
                __m256i acc[4] = {vcorr, vcorr, vcorr, vcorr};
                for (int r = 0; r < 4; ++r) {
                    const InT* const tap[3] = {row[r][0] + base * C, row[r][1] + base * C,
                                               row[r][2] + base * C};
                    const __m128i x0 = load_cent(tap[0]);
                    const __m128i x1 = load_cent(tap[0] + C);
                    acc[r] = _mm256_add_epi32(
                        acc[r], _mm256_madd_epi16(
                                    _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(x0, x1)), wpair[0]));
                    const __m128i x2 = load_cent(tap[0] + 2 * C);
                    const __m128i x3 = load_cent(tap[1]);
                    acc[r] = _mm256_add_epi32(
                        acc[r], _mm256_madd_epi16(
                                    _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(x2, x3)), wpair[1]));
                    const __m128i x4 = load_cent(tap[1] + C);
                    const __m128i x5 = load_cent(tap[1] + 2 * C);
                    acc[r] = _mm256_add_epi32(
                        acc[r], _mm256_madd_epi16(
                                    _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(x4, x5)), wpair[2]));
                    const __m128i x6 = load_cent(tap[2]);
                    const __m128i x7 = load_cent(tap[2] + C);
                    acc[r] = _mm256_add_epi32(
                        acc[r], _mm256_madd_epi16(
                                    _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(x6, x7)), wpair[3]));
                    const __m128i x8 = load_cent(tap[2] + 2 * C);
                    acc[r] = _mm256_add_epi32(
                        acc[r], _mm256_madd_epi16(
                                    _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(x8, zbytes)),
                                    wsingle));
                    int32_t* const dst = tile + ((r * tile_cols + (ow - ow0)) * kDwI8Lanes);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), acc[r]);
                }
                continue;
            }
        }
#endif
#if defined(NNOPS_ARCH_AARCH64)
        if constexpr (FAST) {
            if (interior && paired) {
                const int64_t o = ow * p.SW * C;
                for (int64_t r = 0; r < 4; ++r) {
                    const InT* const r0 = row[r][0] + o;
                    const InT* const r1 = row[r][1] + o;
                    const InT* const r2 = row[r][2] + o;
                    const int8x8_t x0 = dw_i8_load_s8<InT, FULL>(r0, lanes);
                    const int8x8_t x1 = dw_i8_load_s8<InT, FULL>(r0 + C, lanes);
                    const int8x8_t x2 = dw_i8_load_s8<InT, FULL>(r0 + 2 * C, lanes);
                    const int8x8_t x3 = dw_i8_load_s8<InT, FULL>(r1, lanes);
                    const int8x8_t x4 = dw_i8_load_s8<InT, FULL>(r1 + C, lanes);
                    const int8x8_t x5 = dw_i8_load_s8<InT, FULL>(r1 + 2 * C, lanes);
                    const int8x8_t x6 = dw_i8_load_s8<InT, FULL>(r2, lanes);
                    const int8x8_t x7 = dw_i8_load_s8<InT, FULL>(r2 + C, lanes);
                    const int8x8_t x8 = dw_i8_load_s8<InT, FULL>(r2 + 2 * C, lanes);

                    int16x8_t a0 = vmull_s8(x0, wv[0]);
                    a0 = vmlal_s8(a0, x1, wv[1]);
                    int16x8_t a1 = vmull_s8(x2, wv[2]);
                    a1 = vmlal_s8(a1, x3, wv[3]);
                    int16x8_t a2 = vmull_s8(x4, wv[4]);
                    a2 = vmlal_s8(a2, x5, wv[5]);
                    int16x8_t a3 = vmull_s8(x6, wv[6]);
                    a3 = vmlal_s8(a3, x7, wv[7]);
                    const int16x8_t a4 = vmull_s8(x8, wv[8]);

                    int32x4_t lo = vaddl_s16(vget_low_s16(a0), vget_low_s16(a1));
                    int32x4_t hi = vaddl_s16(vget_high_s16(a0), vget_high_s16(a1));
                    const int32x4_t lo2 = vaddl_s16(vget_low_s16(a2), vget_low_s16(a3));
                    const int32x4_t hi2 = vaddl_s16(vget_high_s16(a2), vget_high_s16(a3));
                    lo = vaddq_s32(lo, lo2);
                    hi = vaddq_s32(hi, hi2);
                    lo = vaddw_s16(lo, vget_low_s16(a4));
                    hi = vaddw_s16(hi, vget_high_s16(a4));
                    if (use_corr) {
                        lo = vaddq_s32(lo, corr_lo);
                        hi = vaddq_s32(hi, corr_hi);
                    }
                    int32_t* const dst =
                        tile + ((r * tile_cols + (ow - ow0)) * kDwI8Lanes);
                    vst1q_s32(dst, lo);
                    vst1q_s32(dst + 4, hi);
                }
                continue;
            }
        }
#endif
        Acc acc[4];
        for (int64_t r = 0; r < 4; ++r) {
            acc[r].init(corr, in_zp, interior);
        }

        if (interior) {
            const int64_t base = ow * p.SW;
            for (int64_t kh = 0; kh < 3; ++kh) {
                for (int64_t kw = 0; kw < 3; ++kw) {
                    const int64_t at = (base + kw) * C;
                    const DwI8WVec<FAST> w =
                        dw_i8_wload<FAST>(wc + (kh * 3 + kw) * kDwI8Lanes);
                    for (int64_t r = 0; r < 4; ++r) {
                        acc[r].template tap<FULL>(row[r][kh] + at, w, lanes);
                    }
                }
            }
        } else {
            const int64_t ow_off = ow * p.SW;
            for (int64_t kh = 0; kh < 3; ++kh) {
                for (int64_t kw = 0; kw < 3; ++kw) {
                    const int64_t off = ow_off + kw;
                    if (off < tap_lo || off >= tap_hi) {
                        continue;
                    }
                    const int64_t at = off * C;
                    const DwI8WVec<FAST> w =
                        dw_i8_wload<FAST>(wc + (kh * 3 + kw) * kDwI8Lanes);
                    for (int64_t r = 0; r < 4; ++r) {
                        if (row_ok[r][kh]) {
                            acc[r].template tap_corr<FULL>(row[r][kh] + at, w, lanes, coef);
                        }
                    }
                }
            }
        }

        for (int64_t r = 0; r < 4; ++r) {
            if (r < rows_here) {
                acc[r].store(tile + ((r * tile_cols + (ow - ow0)) * kDwI8Lanes));
            }
        }
    }
}

/// Generic geometry (any kernel, stride, dilation, padding, 2-D or 3-D): row
/// table + window span shared with the fp route, rolled over the tap loops.
template <bool FAST, bool FULL, typename InT>
inline void dw_i8_tile_generic(const InT* in_blk, const DwI8Weight<FAST>* wc,
                               const int32_t* corr, const DwConvParams& p,
                               int32_t* tile, int64_t tile_cols, int64_t rows_here,
                               int64_t lanes, int32_t in_zp, bool paired) noexcept
{
    const int64_t C = p.pix_stride;
    const int64_t ow0 = p.ow0;
    const int64_t ow_end = (p.ow_end >= 0) ? p.ow_end : p.OW;

    // The row table holds one pointer per (kd, kh, r). 512 entries cover
    // KD*KH <= 128; a larger kernel keeps the on-the-fly computation.
    constexpr int64_t kTableCap = 512;
    const InT* table[kTableCap];
    const RowTable rows = build_row_table(p, 4, in_blk, table, kTableCap);

    const WindowSpan span = window_span(p, p.KW, p.DW);
    const int64_t ow_lo = span.lo;
    const int64_t ow_hi = span.hi;
    const int64_t tap_lo = span.tap_lo;
    const int64_t tap_hi = span.tap_hi;

    const auto row_on_the_fly = [&](int64_t kd, int64_t kh, int64_t r) -> const InT* {
        const int64_t id = p.od * p.SD + kd * p.DD - p.PD;
        const int64_t ih = (p.oh + r) * p.SH + kh * p.DH - p.PH;
        if (id < 0 || id >= p.ID || ih < 0 || ih >= p.IH || p.oh + r >= p.OH) {
            return nullptr;
        }
        return in_blk + id * p.in_d_stride + ih * p.in_row_stride - p.PW * C;
    };

    constexpr int32_t kInputOffset = std::is_same_v<InT, uint8_t> ? 128 : 0;
    const int32_t coef = kInputOffset - in_zp;

#if defined(NNOPS_ARCH_AARCH64)
    int32x4_t corr_lo = vdupq_n_s32(0);
    int32x4_t corr_hi = vdupq_n_s32(0);
    const bool use_corr = coef != 0;
    if constexpr (FAST) {
        if (paired && use_corr) {
            corr_lo = vld1q_s32(corr);
            corr_hi = vld1q_s32(corr + 4);
        }
    }
    const int32x4_t zero4 = vdupq_n_s32(0);
    const int32x4_t seed_lo = use_corr ? corr_lo : zero4;
    const int32x4_t seed_hi = use_corr ? corr_hi : zero4;
#endif
#if defined(NNOPS_ARCH_X86_64) && defined(__AVX2__)
    // AVX2 paired-tap fast path for the generic geometry (5x5 depthwise is
    // MobileNetV3's largest remaining gap). Like the 3x3 body, two taps share
    // one vpmaddwd over interleaved centered weights. The lookup tables keep
    // this to the shapes a depthwise kernel actually sees; a larger kernel
    // keeps the rolled path.
    constexpr int64_t kGenFastTaps = 49;
    const int64_t gen_taps = p.KD * p.KH * p.KW;
    const bool gen_fast = rows.built && gen_taps <= kGenFastTaps && gen_taps > 0;
    const InT* tap_rows[kGenFastTaps * 4];
    alignas(32) int16_t wgen[((kGenFastTaps + 1) / 2) * 16];
    if constexpr (!FAST && FULL) {
        if (gen_fast) {
            const int64_t kdkh = p.KD * p.KH;
            for (int64_t t = 0; t < kdkh * 4; ++t) {
                tap_rows[t] = table[t];
            }
            const int16_t* const w16 = reinterpret_cast<const int16_t*>(wc);
            const int64_t npair = (gen_taps + 1) / 2;
            for (int64_t pi = 0; pi < npair; ++pi) {
                const int64_t t0 = 2 * pi;
                const int64_t t1 = t0 + 1;
                for (int64_t l = 0; l < kDwI8Lanes; ++l) {
                    wgen[pi * 16 + 2 * l] = w16[t0 * kDwI8Lanes + l];
                    wgen[pi * 16 + 2 * l + 1] =
                        t1 < gen_taps ? w16[t1 * kDwI8Lanes + l] : int16_t{0};
                }
            }
        }
    }
    const __m128i zbytes_gen = _mm_setzero_si128();
    const __m128i xorsign_gen = _mm_set1_epi8(static_cast<char>(0x80));
    const auto load_cent_gen = [&](const InT* ptr) -> __m128i {
        __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
        if constexpr (std::is_same_v<InT, uint8_t>) {
            raw = _mm_xor_si128(raw, xorsign_gen);
        }
        return raw;
    };
#endif

    using Acc = DwI8Acc<InT, FAST>;
    for (int64_t ow = ow0; ow < ow_end; ++ow) {
        const bool interior = rows.built && rows.all_valid && ow >= ow_lo && ow <= ow_hi;
#if defined(NNOPS_ARCH_X86_64) && defined(__AVX2__)
        if constexpr (!FAST && FULL) {
            if (gen_fast && interior) {
                const __m256i vcorr =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(corr));
                __m256i acc[4] = {vcorr, vcorr, vcorr, vcorr};
                const int64_t tap_kw_area = p.KH * p.KW;
                const int64_t npair = (gen_taps + 1) / 2;
                const int64_t base = ow * p.SW;
                for (int64_t pi = 0; pi < npair; ++pi) {
                    const int64_t t0 = 2 * pi;
                    const int64_t t1 = t0 + 1;
                    const int64_t kd0 = t0 / tap_kw_area;
                    const int64_t rem0 = t0 - kd0 * tap_kw_area;
                    const int64_t kh0 = rem0 / p.KW;
                    const int64_t kw0 = rem0 - kh0 * p.KW;
                    const int64_t at0 = (base + kw0 * p.DW) * C;
                    // Lanes for the rows all share the same (kd, kh) row pointer.
                    const InT* row0[4];
                    for (int r = 0; r < 4; ++r) {
                        row0[r] = tap_rows[(kd0 * p.KH + kh0) * 4 + r] + at0;
                    }
                    const bool has1 = t1 < gen_taps;
                    const InT* row1[4];
                    if (has1) {
                        const int64_t kd1 = t1 / tap_kw_area;
                        const int64_t rem1 = t1 - kd1 * tap_kw_area;
                        const int64_t kh1 = rem1 / p.KW;
                        const int64_t kw1 = rem1 - kh1 * p.KW;
                        const int64_t at1 = (base + kw1 * p.DW) * C;
                        for (int r = 0; r < 4; ++r) {
                            row1[r] = tap_rows[(kd1 * p.KH + kh1) * 4 + r] + at1;
                        }
                    }
                    const __m256i wp =
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(
                            wgen + pi * 16));
                    for (int r = 0; r < 4; ++r) {
                        const __m128i x0 = load_cent_gen(row0[r]);
                        const __m128i x1 = has1 ? load_cent_gen(row1[r]) : zbytes_gen;
                        acc[r] = _mm256_add_epi32(
                            acc[r],
                            _mm256_madd_epi16(
                                _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(x0, x1)), wp));
                    }
                }
                for (int r = 0; r < 4; ++r) {
                    int32_t* const dst =
                        tile + ((r * tile_cols + (ow - ow0)) * kDwI8Lanes);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), acc[r]);
                }
                continue;
            }
        }
#endif
#if defined(NNOPS_ARCH_AARCH64)
        if constexpr (FAST) {
            if (interior && paired) {
                // Interior column: every tap is valid and every row exists, so
                // taps pair into int16 partials (exact when no weight is -128)
                // and reduce into the int32 accumulator, four rows at a time.
                int32x4_t lo[4] = {seed_lo, seed_lo, seed_lo, seed_lo};
                int32x4_t hi[4] = {seed_hi, seed_hi, seed_hi, seed_hi};
                for (int64_t kd = 0; kd < p.KD; ++kd) {
                    for (int64_t kh = 0; kh < p.KH; ++kh) {
                        const InT* rows_p[4];
                        for (int64_t r = 0; r < 4; ++r) {
                            rows_p[r] = table[(kd * p.KH + kh) * 4 + r];
                        }
                        const int64_t tap_base = (kd * p.KH + kh) * p.KW;
                        for (int64_t kw = 0; kw < p.KW; kw += 2) {
                            const int64_t at0 = (ow * p.SW + kw * p.DW) * C;
                            if (kw + 1 < p.KW) {
                                const int64_t at1 = (ow * p.SW + (kw + 1) * p.DW) * C;
                                const int8x8_t w0 = vld1_s8(wc + (tap_base + kw) * kDwI8Lanes);
                                const int8x8_t w1 = vld1_s8(wc + (tap_base + kw + 1) * kDwI8Lanes);
                                for (int64_t r = 0; r < 4; ++r) {
                                    const int8x8_t x0 = dw_i8_load_s8<InT, FULL>(rows_p[r] + at0, lanes);
                                    const int8x8_t x1 = dw_i8_load_s8<InT, FULL>(rows_p[r] + at1, lanes);
                                    int16x8_t pr = vmull_s8(x0, w0);
                                    pr = vmlal_s8(pr, x1, w1);
                                    lo[r] = vaddw_s16(lo[r], vget_low_s16(pr));
                                    hi[r] = vaddw_s16(hi[r], vget_high_s16(pr));
                                }
                            } else {
                                const int8x8_t w0 = vld1_s8(wc + (tap_base + kw) * kDwI8Lanes);
                                for (int64_t r = 0; r < 4; ++r) {
                                    const int8x8_t x0 = dw_i8_load_s8<InT, FULL>(rows_p[r] + at0, lanes);
                                    const int16x8_t pr = vmull_s8(x0, w0);
                                    lo[r] = vaddw_s16(lo[r], vget_low_s16(pr));
                                    hi[r] = vaddw_s16(hi[r], vget_high_s16(pr));
                                }
                            }
                        }
                    }
                }
                for (int64_t r = 0; r < 4; ++r) {
                    int32_t* const dst =
                        tile + ((r * tile_cols + (ow - ow0)) * kDwI8Lanes);
                    vst1q_s32(dst, lo[r]);
                    vst1q_s32(dst + 4, hi[r]);
                }
                continue;
            }
        }
#endif
        Acc acc[4];
        for (int64_t r = 0; r < 4; ++r) {
            acc[r].init(corr, in_zp, interior);
        }

        for (int64_t kd = 0; kd < p.KD; ++kd) {
            for (int64_t kh = 0; kh < p.KH; ++kh) {
                const InT* rows_p[4];
                for (int64_t r = 0; r < 4; ++r) {
                    rows_p[r] = rows.built
                                     ? table[(kd * p.KH + kh) * 4 + r]
                                     : row_on_the_fly(kd, kh, r);
                }
                const int64_t tap_base = (kd * p.KH + kh) * p.KW;
                for (int64_t kw = 0; kw < p.KW; ++kw) {
                    const int64_t off = ow * p.SW + kw * p.DW;
                    if (!interior && (off < tap_lo || off >= tap_hi)) {
                        continue;
                    }
                    const int64_t at = off * C;
                    const DwI8WVec<FAST> w =
                        dw_i8_wload<FAST>(wc + (tap_base + kw) * kDwI8Lanes);
                    for (int64_t r = 0; r < 4; ++r) {
                        if (rows_p[r] != nullptr) {
                            if (interior) {
                                acc[r].template tap<FULL>(rows_p[r] + at, w, lanes);
                            } else {
                                acc[r].template tap_corr<FULL>(rows_p[r] + at, w, lanes, coef);
                            }
                        }
                    }
                }
            }
        }

        for (int64_t r = 0; r < 4; ++r) {
            if (r < rows_here) {
                acc[r].store(tile + ((r * tile_cols + (ow - ow0)) * kDwI8Lanes));
            }
        }
    }
}

} // namespace nnops::kernel
