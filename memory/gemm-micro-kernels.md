---
name: gemm-micro-kernels
description: "GEMM micro-kernel infrastructure — pack, MMA primitives and tiling for aarch64 and x86_64 (f32/f16/bf16/int8/q4)"
metadata: 
  node_type: memory
  type: project
  modified: 2027-01-02T00:00:00.000Z
  originSessionId: 5c3ed336-1c64-4cbc-aea8-a232e6df9151
---

# GEMM Micro-Kernels

Low-level CPU GEMM building blocks in `src/backend/cpu/{x86_64,aarch64}/`, exposed through `src/backend/cpu/matmul/matmul_helper.h` (namespace alias `arch`) to MatMul, Linear, Conv and Attention. Both ISAs use one templated rung per A presentation (`mma_pack_*` packed A, `mma_direct_*` row-major A through `lda`), with the height a template parameter `MR` and the live `mr` passed at call time.

**Why:** Optimized GEMM is the backbone of MatMul, Linear and Conv (im2col+GEMM). Raw intrinsics are used (not the SIMD abstraction layer) because these kernels are ISA-specific and hand-tuned.

**How to apply:** Include `backend/cpu/matmul/matmul_helper.h` and use `tile_mma_direct` / `tile_pack_rhs` / the `arch` dispatch tables rather than calling rungs by hand.

## File Layout

```
src/backend/cpu/common/
└── common_utils.hpp, dtype_dispatch.hpp, scratch.hpp, prepack_parallel.hpp ...

include/nnops/detail/
├── half.hpp             — half type + f16↔f32 conversion
├── bf16.hpp             — bfloat16 conversion + per-backend bf16 flags
└── q4.hpp               — llama.cpp Q4_0/Q4_1/Q8_0 block encode/decode

src/backend/cpu/x86_64/
├── transpose.hpp        — register transposes
├── pack_f32.hpp, pack_f16.hpp, pack_dp4a_i8.hpp, pack_q4.hpp
├── mma_f32.hpp          — templated rungs MR ∈ {6,4,2,1}, uniform 16-wide B panels; pack+direct, zero_mode, bias seeds
├── mma_f16.hpp          — same rungs, F16C+FMA fp32 accum, f16_a_bcast
├── mma_i8.hpp           — int8 VNNI kernels (pack/direct/requant/epilogue variants)
├── mma_qblock.hpp       — fused q4/q8 block-decode kernels
├── quant.hpp            — requantize_8 / quant_block16
└── matmul_naive.hpp     — scalar fallback

src/backend/cpu/aarch64/
├── transpose.hpp
├── pack_f32.hpp, pack_f16.hpp, pack_bf16.hpp, pack_dp4a_i8.hpp, pack_i8mm.hpp, pack_q4.hpp
├── mma_f32.hpp          — MR {8,4,1}, nr 12-wide panels
├── mma_f16.hpp          — MR {8,4,1}, nr 16-wide panels, native NEON fp16
├── mma_bf16.hpp         — BFMMLA bf16 MMA
├── mma_i8.hpp           — SDOT; mma_i8mm.hpp — SMMLA (FEAT_I8MM)
├── mma_qblock.hpp
├── i8_requant_store.hpp — shared 8-bit requantizing store
├── quant.hpp
├── matmul_naive.hpp
└── sme/                 — SME/SME2 ZA tiles (f32/f16/s8/bf16)
```

## Tile / Panel Sizes

| Arch | dtype | MR cascade | nr (B panel width) | kc cap |
|---|---|---|---|---|
| x86_64 | f32/f16 | {6, 4, 2, 1} | 16 (uniform, zero-padded, 8-wide tail loop) | 128 |
| x86_64 | int8 | {6, 4, 1} | NR_MAX_I8 (VNNI u8×s8) | 512 |
| AArch64 | f32 | {8, 4, 1} | 12 (uniform) | 128 |
| AArch64 | f16 | {8, 4, 1} | 16 (uniform) | 128 |
| AArch64 | bf16 | BFMMLA layout | NR_BF16 (16) | 128 |
| AArch64 | int8 | {8, 4, 1} | NR_MAX_I8 | 512 |

- `kc` cap for fp is 128 (precision on f16's f16 accumulate); int8's 512 is a measured tuning choice.
- B panels are uniform `nr_max` wide with zero fill, one `mma_pack_align` (64-byte) slot apart; A packs down the MR cascade (packed for int8 and bf16, transpose_a, or when K > PACK_A_K_THRESHOLD).
- `mma_pack_*` takes `(C, ldc, mr, nc, kc, A_packed, B_packed, ldb, ...)`; `mma_direct_*` reads A row-major via `lda` (no pack). `zero_mode` drops the C read-add; bias seeds 1 (per-row) / 2 (per-column).
- q4/q8 block RHS (`matmul_qblock_fused.cpp`, `matmul_q4_*.cpp`) decode directly from llama.cpp blocks (q8_0 included); q4_0/q4_1 also accept the prepacked compact decode blob (`PackedB`).

## Dispatch Tables

`matmul_helper.h` exposes `MR_F32`/`NR_F32`, `MR_F16`/`NR_F16`, `NR_MAX_*`, `arch::mma_i8_nr_max`, `arch::sme_*`; the per-arch files export `*_fns` arrays (pack/direct, per zero_mode) consumed by the planner routes in `src/backend/cpu/matmul/matmul*.cpp` and by Conv/Attention.

## Reference

Originally ported from `D:\vscode\nn_compute\src\cpu\kernel\`; see [[reference-projects]]. See [[project-architecture]] for overall layout, [[simd-infrastructure]] for the portable SIMD layer.
