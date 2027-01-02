---
name: simd-infrastructure
description: "SIMD abstraction layer design — cross-platform vector wrappers for SSE, AVX2, NEON with scalar fallback"
metadata:
  node_type: memory
  type: project
  originSessionId: 2c7fb42c-b26c-4d7e-a6dd-2de30d713ad8
  modified: 2027-01-02T00:00:00.000Z
---

# SIMD Abstraction Layer

Cross-platform SIMD intrinsic wrappers for x86_64 and AArch64, with automatic scalar fallback. Design informed by OpenCV's Universal Intrinsics and onnxruntime's MLAS.

**Why:** A zero-dependency operator library needs a uniform SIMD API across platforms. Raw intrinsics are ISA-specific and unportable. Thin type-safe wrappers let a kernel compile once for SSE, AVX2+FMA, NEON, or scalar C++.

**How to apply:** Include `"nnops/detail/simd/simd.hpp"`. Use `v_f32x4` / `v_f32x8` / `v_f16x8` / `v_s8x16` / `v_u8x16` and the generic helpers (`v_load`, `v_store`, `v_fmadd`, `v_reduce_sum`, `s_load`, `s_store`) overloaded on pointer type. x86 baseline is SSE4.1 + AVX2 + FMA3 + F16C + AVX-VNNI (compile with `/arch:AVX2` or `-mavx2 -mfma -mf16c -mavxvnni`); see [[x86-cpu-assumptions]]. AArch64 kernels branch on `CpuFeatures` for FEAT_BF16 / FEAT_I8MM / SME.

## Relationship to GEMM Micro-Kernels

The SIMD abstraction (`include/nnops/detail/simd/`) serves portable operator kernels (element-wise, norm, softmax, preprocess, ...). The hot GEMM/conv/attention micro-kernels in `src/backend/cpu/{x86_64,aarch64}/` use raw ISA intrinsics and their own pack/MMA headers (see [[gemm-micro-kernels]]), with `src/backend/cpu/common/common_utils.hpp` and `NNOPS_RESTRICT` shared between them.

## Naming Convention

- **Types:** `v_f32x4`, `v_f32x8`, `v_f16x8`, `v_s8x16`, `v_u8x16`
- **Overloaded ops:** `v_add`, `v_sub`, `v_mul`, `v_div`, `v_fmadd`, `v_min`, `v_max`, `v_abs`, `v_neg`, `v_sqrt`, `v_rcp`, `v_exp`, `v_log`, `v_tanh`, `v_reduce_sum`, `v_cmplt/v_cmple/v_cmpgt/v_cmpge/v_ceq`, `v_select`, `v_floor/ceil/trunc`, `v_store`, `v_cvt_f16_to_f32`, `v_cvt_f32_to_f16`, `v_deinterleave_f16x8`, `v_transpose_8x8`, ...
- **Generic ops (pointer-type overloaded):** `v_load(p)`, `v_store(p, v)`, `v_set1(p, s)`, `v_zero(p)`, `v_store_add(p, v, add_to)` dispatch on `float*`, `half*`, `bfloat16*`, `int8_t*`, `uint8_t*`. Scalar: `s_load(p)` → float, `s_store(p, v)` — all in `nnops::simd`.
- **Constants:** `simd_lane_f32x4` (=4), `simd_lane_f32x8` (=8), `simd_lane_f16x8` (=8), `simd_lane_i8x16` (=16), `simd_lane_u8x16` (=16), `simd_default_lane_f32` (=8), `simd_default_lane_f16` (=8), `simd_lane_for<T>` (8 for float and half)
- **bf16:** `v_cvt_bf16_to_f32` / `v_cvt_f32_to_bf16`; `v_load`/`v_store` on `bfloat16*` widen to `v_f32x8` and round once on store (RNE)

## File Layout

```
include/nnops/detail/
├── half.hpp              — IEEE 754 binary16 type + conversion
├── bf16.hpp              — bfloat16 conversion + per-backend bf16 enable flags
├── q4.hpp                — llama.cpp Q4_0/Q4_1/Q8_0 block helpers
└── simd/
    ├── simd.hpp          — entry point (features + vector types + generic helpers + bf16)
    ├── cpu_features.hpp  — runtime CpuFeatures (ISA bits, cache sizes, P-cores, SME SVL)
    ├── vec_f32x4.hpp     — 128-bit f32 (SSE / NEON / scalar)
    ├── vec_f32x8.hpp     — 256-bit f32 (AVX2 / NEON-emulated / SSE-emulated / scalar)
    ├── vec_f16x8.hpp     — 128-bit f16 (NEON FP16 / x86 F16C+AVX2 / scalar)
    ├── vec_s8x16.hpp     — 128-bit s8 (SSE / NEON / scalar)
    ├── vec_u8x16.hpp     — 128-bit u8 (SSE / NEON / scalar)
    └── arch/
        ├── scalar.hpp    — pure C++ fallback
        ├── x86/sse.hpp, sse_mathfunc.hpp, avx2.hpp, avx2_mathfunc.hpp
        └── arm/neon.hpp, neon_mathfunc.hpp

src/detail/cpu_features.cpp — CPU detection implementation (CPUID / getauxval / Win32 / sysfs)
```

## Compile-Time Selection Logic

```
vec_f32x4.hpp: x86_64 → sse.hpp; AArch64 → neon.hpp; else scalar.hpp
vec_f32x8.hpp: x86_64 + __AVX__ → avx2.hpp; x86_64 (no AVX) → sse.hpp (two __m128);
               AArch64 → neon.hpp (two float32x4_t); else scalar.hpp
vec_f16x8.hpp: AArch64 → neon.hpp (native FP16 when __ARM_FEATURE_FP16_VECTOR_ARITHMETIC);
               x86_64 + __F16C__ → sse.hpp (F16C+AVX2, __m128i storage);
               else scalar.hpp
vec_s8x16/vec_u8x16: x86_64 → sse.hpp; AArch64 → neon.hpp; else scalar.hpp
```

## Runtime Detection

`CpuFeatures::get()` probes hardware once at first access:

| Method | x86_64 | AArch64 |
|---|---|---|
| SSE4.1 / AVX / AVX2 / FMA / AVX-512F | CPUID (+ XGETBV for AVX/AVX2/AVX-512 state) | N/A |
| NEON | N/A | always on AArch64 |
| NEON_FP16 | N/A | HWCAP / OS query |
| NEON_DOT | N/A | getauxval(HWCAP_ASIMDDP) / IsProcessorFeaturePresent(43) |
| NEON_BF16 | N/A | HWCAP2_BF16 / OS query |
| NEON_I8MM | N/A | HWCAP2_I8MM |
| SME / SME2 | N/A | HWCAP2_SME / HWCAP2_SME2 + streaming SVL query |

Also `l1_cache_size()`, `l2_cache_size()`, `l2_shared_cache_size()`, `fast_core_count()` (P-cores; 0 when unknown), `sme_svl_bytes()`. Note: AVX-VNNI is not a `CpuIsa` bit — it is assumed baseline on x86_64 (`__AVXVNNI__` defined manually under MSVC).

## Generic Helpers and Patterns

- `v_load`/`v_store`/`v_set1`/`v_zero` overload on element-pointer type so templated kernels stay type-generic across f32/f16/bf16/s8/u8.
- `s_load(ptr)` always returns float (widening half/bf16); `s_store(ptr, v)` converts back.
- `v_store_add(ptr, val, add_to)` implements the `add_to` accumulation pattern.
- Comparison/select ops (`v_cmplt`, `v_select`, `v_mask_bits`, `v_store_mask_u8`) back the portable compare/where/clamp paths.
- Two-pass SIMD reductions (LayerNorm / RMSNorm / Softmax) accumulate typed vectors and `v_reduce_sum` / `v_reduce_max` / `v_reduce_min`.

## Reference Patterns

- **OpenCV:** `modules/core/include/opencv2/core/hal/intrin.hpp` + `intrin_sse.hpp` / `intrin_avx.hpp` / `intrin_neon.hpp` / `intrin_cpp.hpp`
- **onnxruntime:** `mlas/lib/mlasi.h`, `cpuid_info.h`

See [[reference-projects]] for more on these projects, [[project-architecture]] for overall design.
