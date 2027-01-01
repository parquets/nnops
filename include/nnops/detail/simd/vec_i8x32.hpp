#pragma once
/// @file vec_i8x32.hpp
/// @brief Generic 32-byte int8 dot-product vectors and quantized-integer
///        helpers shared by the block-quantized CPU GEMMs.
///
/// v_u8x32 / v_s8x32 are 32 bytes (8 groups of 4 packed bytes); v_i32x8 is
/// eight int32 lanes, the accumulator of v_dpbusd (unsigned byte vector times
/// signed byte vector, 4 products per lane). x86 uses one AVX2/VNNI register;
/// AArch64 uses two NEON registers with SDOT (dotprod, falling back to a scalar
/// loop when the ISA is unavailable); other targets use portable loops. CPU kernel
/// code includes only this header and stays free of architecture switches.

#include "nnops/detail/simd/vec_f32x8.hpp"

#if defined(NNOPS_ARCH_X86_64) && defined(__AVX__)
  #include "nnops/detail/simd/arch/x86/avx2.hpp"
  namespace nnops { namespace simd {
  using v_u8x32 = arch::avx2::v_u8x32;
  using v_s8x32 = arch::avx2::v_s8x32;
  using v_i32x8 = arch::avx2::v_i32x8;
  using arch::avx2::v_load_u8x32;
  using arch::avx2::v_load_s8x32;
  using arch::avx2::v_store_s8x32;
  using arch::avx2::v_dup4_u8x32;
  using arch::avx2::v_zero_i32x8;
  using arch::avx2::v_dpbusd;
  using arch::avx2::v_dpbusd_lane;
  using arch::avx2::v_cvt_i32_f32x8;
  using arch::avx2::v_cvt_f32_i32x8_rne;
  using arch::avx2::v_pack_i32_to_s8x32;
  using arch::avx2::v_xor_sign_s8x32;
  using arch::avx2::v_unpack_q4_u8x32;
  using arch::avx2::v_unpack_q4_s8x32;
  using arch::avx2::v_sum_u8x32;
  using arch::avx2::v_sum_s8x32;
  using arch::avx2::v_broadcast_f16_f32x8;
  using arch::avx2::v_set4x2_f32;
  using arch::avx2::v_load_s16_f32x8;
  using arch::avx2::v_s8x32_as_i32x8;
  using arch::avx2::v_u8x32_as_i32x8;
  using arch::avx2::v_i32x8_as_s8x32;
  using arch::avx2::v_i32x8_as_u8x32;
  using arch::avx2::v_transpose_8x8_i32;
  using arch::avx2::v_unpack_q6_u8x32;
  }} // namespace nnops::simd
#elif defined(NNOPS_ARCH_AARCH64)
  #include "nnops/detail/simd/arch/arm/neon.hpp"
  namespace nnops { namespace simd {
  using v_u8x32 = arch::neon::v_u8x32;
  using v_s8x32 = arch::neon::v_s8x32;
  using v_i32x8 = arch::neon::v_i32x8;
  using arch::neon::v_load_u8x32;
  using arch::neon::v_load_s8x32;
  using arch::neon::v_store_s8x32;
  using arch::neon::v_dup4_u8x32;
  using arch::neon::v_zero_i32x8;
  using arch::neon::v_dpbusd;
  using arch::neon::v_dpbusd_lane;
  using arch::neon::v_cvt_i32_f32x8;
  using arch::neon::v_cvt_f32_i32x8_rne;
  using arch::neon::v_pack_i32_to_s8x32;
  using arch::neon::v_xor_sign_s8x32;
  using arch::neon::v_unpack_q4_u8x32;
  using arch::neon::v_unpack_q4_s8x32;
  using arch::neon::v_sum_u8x32;
  using arch::neon::v_sum_s8x32;
  using arch::neon::v_broadcast_f16_f32x8;
  using arch::neon::v_set4x2_f32;
  using arch::neon::v_load_s16_f32x8;
  using arch::neon::v_s8x32_as_i32x8;
  using arch::neon::v_u8x32_as_i32x8;
  using arch::neon::v_i32x8_as_s8x32;
  using arch::neon::v_i32x8_as_u8x32;
  using arch::neon::v_transpose_8x8_i32;
  using arch::neon::v_unpack_q6_u8x32;
  }} // namespace nnops::simd
#else
  #include "nnops/detail/simd/arch/scalar.hpp"
  namespace nnops { namespace simd {
  using v_u8x32 = arch::scalar::v_u8x32;
  using v_s8x32 = arch::scalar::v_s8x32;
  using v_i32x8 = arch::scalar::v_i32x8;
  using arch::scalar::v_load_u8x32;
  using arch::scalar::v_load_s8x32;
  using arch::scalar::v_store_s8x32;
  using arch::scalar::v_dup4_u8x32;
  using arch::scalar::v_zero_i32x8;
  using arch::scalar::v_dpbusd;
  using arch::scalar::v_dpbusd_lane;
  using arch::scalar::v_cvt_i32_f32x8;
  using arch::scalar::v_cvt_f32_i32x8_rne;
  using arch::scalar::v_pack_i32_to_s8x32;
  using arch::scalar::v_xor_sign_s8x32;
  using arch::scalar::v_unpack_q4_u8x32;
  using arch::scalar::v_unpack_q4_s8x32;
  using arch::scalar::v_sum_u8x32;
  using arch::scalar::v_sum_s8x32;
  using arch::scalar::v_broadcast_f16_f32x8;
  using arch::scalar::v_set4x2_f32;
  using arch::scalar::v_load_s16_f32x8;
  using arch::scalar::v_s8x32_as_i32x8;
  using arch::scalar::v_u8x32_as_i32x8;
  using arch::scalar::v_i32x8_as_s8x32;
  using arch::scalar::v_i32x8_as_u8x32;
  using arch::scalar::v_transpose_8x8_i32;
  using arch::scalar::v_unpack_q6_u8x32;
  }} // namespace nnops::simd
#endif
