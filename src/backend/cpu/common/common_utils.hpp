#pragma once

/// @file common_utils.hpp
/// @brief Small cross-platform helpers shared by the micro-kernel headers:
///        inlining controls, the restrict qualifier and align_up.
///
/// One header rather than one per knob, because every kernel needs
/// NNOPS_RESTRICT and most want the inlining controls too.
///
/// NNOPS_FORCEINLINE makes an always-inline function; NNOPS_NOINLINE refuses
/// inlining. On MSVC only __forceinline/__declspec(noinline) carry weight, on
/// GCC/Clang the attributes do.

#ifndef NNOPS_FORCEINLINE
#if defined(_MSC_VER)
#define NNOPS_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define NNOPS_FORCEINLINE inline __attribute__((always_inline))
#else
#define NNOPS_FORCEINLINE inline
#endif
#endif

/// Refuses inlining. Used to keep a rarely-taken variant of a micro-kernel out
/// of the hot function: MSVC allocates registers per function, and a second
/// unrolled k-loop inlined next to the first one makes it spill accumulators
/// that then round-trip through the stack on the FMA critical path.
#ifndef NNOPS_NOINLINE
#if defined(_MSC_VER)
#define NNOPS_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define NNOPS_NOINLINE __attribute__((noinline))
#else
#define NNOPS_NOINLINE
#endif
#endif

/// NNOPS_RESTRICT is the restrict qualifier for kernel pointer parameters.

#ifndef NNOPS_RESTRICT
#if defined(_MSC_VER)
#define NNOPS_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define NNOPS_RESTRICT __restrict__
#else
#define NNOPS_RESTRICT
#endif
#endif

namespace nnops::backend::cpu {

/// Round n up to a multiple of AlignBytes (a power of two).
template <size_t AlignBytes> constexpr size_t align_up(size_t n)
{
    return (n + AlignBytes - 1) & ~(AlignBytes - 1);
}

constexpr size_t mma_pack_align(size_t n)
{
    constexpr size_t PANEL_ALIGN_BYTES = 64;
    return align_up<PANEL_ALIGN_BYTES>(n);
}

/// The tail a requantizing int8 store applies after the per-column bias: the
/// quantize/dequantize round trip a folded QuantizeLinear pair leaves behind,
/// and the clip the graph wrote between them. Both are per-tensor, so every
/// bound is one scalar.
///
/// When either is live the store works in the *value* domain — the dequantized
/// value, not value/s_out — so its arithmetic is the fp row pass's, operation
/// for operation: fma into the round trip's grid, nearest-even, and the same
/// fma into the destination's grid. That keeps the folded and separate paths
/// bit-identical. A store with no tail keeps the cheaper f-domain form.
///
/// The clip and the relu are not fp ops: they compose into `out_lo`/`out_hi`,
/// the trap on the *final code*. The value -> code map is monotone and the
/// caller computes a bound's code with the same fma + nearest-even the store
/// uses, so clamping the code past a bound lands exactly where clamping the
/// value then quantizing does. Relu only raises `out_lo` to `out_zp`, the
/// code of zero — no fp floor is needed, whatever the zero point is.
struct Int8EpiTail {
    float qdq_scale = 0.0f; ///< > 0 enables the round trip
    float inv_qdq_scale = 0.0f;
    int32_t qdq_zp = 0;
    int32_t qdq_min = 0;
    int32_t qdq_max = 0;
    /// A clip is folded. With the round trip this selects the value domain,
    /// i.e. the fp row pass's rounding; it stays set even when the bounds are
    /// redundant to the type's, because round-away and nearest-even differ on
    /// ties, and the reference here is the fp path.
    bool clip = false;
    float inv_out_scale = 0.0f;
    int32_t out_zp = 0;
    int32_t out_lo = 0; ///< final-code trap: clip/relu folded, type-clamped
    int32_t out_hi = 0;
    /// x86 AVX-VNNI tailed store only: HardSwish(x) = x * relu6(x + 3) * scale,
    /// applied in the value domain after the round trip. Other arches keep
    /// their own epilogue kernels for this activation.
    bool hard_swish = false;
    float hard_swish_scale = 1.0f / 6.0f;
    /// The per-column bias pre-scaled into the value domain — the fp row
    /// pass's `float(b[n]) * (s_a*s_b[n])`, built by the caller. The plain
    /// store folds the int32 bias into the accumulate instead; null when none.
    const float* bias = nullptr;
};

} // namespace nnops::backend::cpu
