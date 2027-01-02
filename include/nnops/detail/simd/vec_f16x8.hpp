#pragma once
/// @file vec_f16x8.hpp
/// @brief Unified 128-bit float16 vector (8 lanes) and operations.
///
/// Backend selected at compile time: AArch64 native NEON (float16x8_t);
/// x86_64 + __F16C__ F16C/AVX2 stored as __m128i and run as convert → f32
/// compute → convert; otherwise scalar (uint16_t[8]). The public API takes
/// uint16_t for v_load_f16x8/v_store (raw binary16 bits) and float at the
/// scalar boundary.
///
/// On x86 the f16→f32 widen is defined in this layer, not arch::sse: it returns
/// this build's own v_f32x8 (arch::avx2's single __m256 on an AVX build, or
/// arch::sse's lo/hi __m128 pair otherwise). A same-named overload in arch::sse
/// with this parameter type would make ADL on a v_f16x8 argument see two viable
/// candidates — an ambiguity, not a shadow. See the matching note in
/// arch/x86/sse.hpp.

#if defined(NNOPS_ARCH_AARCH64)
  #include "nnops/detail/simd/arch/arm/neon.hpp"
  namespace nnops { namespace simd {
  using v_f16x8 = arch::neon::v_f16x8;
  using arch::neon::v_load_f16x8;
  using arch::neon::v_store;
  using arch::neon::v_set1_f16x8;
  using arch::neon::v_zero_f16x8;
  using arch::neon::v_cvt_f16_to_f32;
  using arch::neon::v_cvt_f32_to_f16;
  using arch::neon::v_add;
  using arch::neon::v_sub;
  using arch::neon::v_mul;
  using arch::neon::v_div;
  using arch::neon::v_fmadd;
  using arch::neon::v_min;
  using arch::neon::v_max;
  using arch::neon::v_abs;
  using arch::neon::v_neg;
  using arch::neon::v_cmplt;
  using arch::neon::v_cmple;
  using arch::neon::v_cmpgt;
  using arch::neon::v_cmpge;
  using arch::neon::v_ceq;
  using arch::neon::v_store_mask_u8;
  using arch::neon::v_sqrt;
  using arch::neon::v_rcp;
  using arch::neon::v_exp;
  using arch::neon::v_log;
  using arch::neon::v_sin;
  using arch::neon::v_cos;
  using arch::neon::v_tan;
  using arch::neon::v_tanh;
  using arch::neon::v_reduce_sum;
  using arch::neon::v_reduce_max;
  using arch::neon::v_reduce_min;
  using arch::neon::v_f16x8x2_t;
  using arch::neon::v_deinterleave_f16x8;
  using arch::neon::v_interleave_f16x8;
  using arch::neon::v_load_even_f16x8;
  using arch::neon::v_load_odd_f16x8;
  using arch::neon::v_load_stride2_even_f16x8;
  using arch::neon::v_load_stride2_odd_f16x8;
  using arch::neon::v_transpose_8x8;
  }} // namespace nnops::simd
#elif defined(NNOPS_ARCH_X86_64) && defined(__F16C__)
  #include "nnops/detail/simd/arch/x86/sse.hpp"
  #if defined(__AVX__)
    #include "nnops/detail/simd/arch/x86/avx2.hpp"
  #endif
  namespace nnops { namespace simd {
  using v_f16x8 = arch::sse::v_f16x8;
  using arch::sse::v_load_f16x8;
  using arch::sse::v_store;
  using arch::sse::v_set1_f16x8;
  using arch::sse::v_zero_f16x8;

  // ---- f16 → f32 widen (see the header for why it lives here) ----
  #if defined(__AVX__)
  inline arch::avx2::v_f32x8 v_cvt_f16_to_f32(const v_f16x8& a) {
      return arch::avx2::v_f32x8(_mm256_cvtph_ps(a.val));
  }
  #else
  inline arch::sse::v_f32x8 v_cvt_f16_to_f32(const v_f16x8& a) {
      __m256 f32 = _mm256_cvtph_ps(a.val);
      return arch::sse::v_f32x8(
          _mm256_castps256_ps128(f32),
          _mm256_extractf128_ps(f32, 1));
  }
  #endif

  using arch::sse::v_cvt_f32_to_f16;
  using arch::sse::v_add;
  using arch::sse::v_sub;
  using arch::sse::v_mul;
  using arch::sse::v_div;
  using arch::sse::v_fmadd;
  using arch::sse::v_min;
  using arch::sse::v_max;
  using arch::sse::v_abs;
  using arch::sse::v_neg;
  using arch::sse::v_cmplt;
  using arch::sse::v_cmple;
  using arch::sse::v_cmpgt;
  using arch::sse::v_cmpge;
  using arch::sse::v_ceq;
  using arch::sse::v_store_mask_u8;
  using arch::sse::v_sqrt;
  using arch::sse::v_rcp;
  using arch::sse::v_exp;
  using arch::sse::v_log;
  using arch::sse::v_sin;
  using arch::sse::v_cos;
  using arch::sse::v_tan;
  using arch::sse::v_tanh;
  using arch::sse::v_reduce_sum;
  using arch::sse::v_reduce_max;
  using arch::sse::v_reduce_min;
  using arch::sse::v_f16x8x2_t;
  using arch::sse::v_deinterleave_f16x8;
  using arch::sse::v_interleave_f16x8;
  using arch::sse::v_load_even_f16x8;
  using arch::sse::v_load_odd_f16x8;
  using arch::sse::v_load_stride2_even_f16x8;
  using arch::sse::v_load_stride2_odd_f16x8;
  using arch::sse::v_transpose_8x8;
  }} // namespace nnops::simd
#else
  // Scalar fallback
  #include "nnops/detail/simd/arch/scalar.hpp"
  namespace nnops { namespace simd {
  using v_f16x8 = arch::scalar::v_f16x8;
  using arch::scalar::v_load_f16x8;
  using arch::scalar::v_store;
  using arch::scalar::v_set1_f16x8;
  using arch::scalar::v_zero_f16x8;
  using arch::scalar::v_cvt_f16_to_f32;
  using arch::scalar::v_cvt_f32_to_f16;
  using arch::scalar::v_add;
  using arch::scalar::v_sub;
  using arch::scalar::v_mul;
  using arch::scalar::v_div;
  using arch::scalar::v_fmadd;
  using arch::scalar::v_min;
  using arch::scalar::v_max;
  using arch::scalar::v_abs;
  using arch::scalar::v_neg;
  using arch::scalar::v_cmplt;
  using arch::scalar::v_cmple;
  using arch::scalar::v_cmpgt;
  using arch::scalar::v_cmpge;
  using arch::scalar::v_ceq;
  using arch::scalar::v_store_mask_u8;
  using arch::scalar::v_sqrt;
  using arch::scalar::v_rcp;
  using arch::scalar::v_exp;
  using arch::scalar::v_log;
  using arch::scalar::v_sin;
  using arch::scalar::v_cos;
  using arch::scalar::v_tan;
  using arch::scalar::v_tanh;
  using arch::scalar::v_reduce_sum;
  using arch::scalar::v_reduce_max;
  using arch::scalar::v_reduce_min;
  using arch::scalar::v_f16x8x2_t;
  using arch::scalar::v_deinterleave_f16x8;
  using arch::scalar::v_interleave_f16x8;
  using arch::scalar::v_load_even_f16x8;
  using arch::scalar::v_load_odd_f16x8;
  using arch::scalar::v_load_stride2_even_f16x8;
  using arch::scalar::v_load_stride2_odd_f16x8;
  using arch::scalar::v_transpose_8x8;
  }} // namespace nnops::simd
#endif
