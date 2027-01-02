---
name: reference-projects
description: "Key patterns and insights from onnxruntime, TensorRT, ComputeLibrary, and OpenCV used to inform nnops design"
metadata: 
  node_type: memory
  type: reference
  originSessionId: 2c7fb42c-b26c-4d7e-a6dd-2de30d713ad8
  modified: 2026-07-24T13:51:30.214Z
---

# Reference Project Insights

Four reference projects were studied before designing nnops. Their key patterns informed the architecture.

## onnxruntime

**Location:** `D:\git\onnxruntime`

Key patterns adopted:
- **OpKernel base class** → adopted early, then dropped: the operator surface is free functions now
- **Attributes struct** per operator (e.g. `ConvAttributes`, `PoolAttributes`) → our `Conv2DAttributes`, `PoolingAttributes`
- **Registration macros** at bottom of .cc files — not adopted; naming the function is the registration
- **Compute method** pattern: get inputs, validate, run kernel — the caller allocates
- **Element-wise ops** use functors with `operator()(first, last)` for parallelization

## TensorRT

**Location:** `D:\git\TensorRT`

Key patterns noted:
- **Plugin capability architecture** (IPluginV3: kCORE/kBUILD/kRUNTIME) — interesting but too complex for our needs; we use free functions plus plain attribute structs
- **PluginTensorDesc** (dims, type, format) → inspired our `TensorView` with shape + data_type + layout
- **REGISTER_TENSORRT_PLUGIN** macro + static `PluginRegistrar` — not adopted; operators are free functions with no registry
- **Integration points** (`addPluginV2`/`addPluginV3`) — our operators are designed to be wrappable as TensorRT plugins

## ARM ComputeLibrary

**Location:** `D:\git\ComputeLibrary`

Key patterns adopted:
- **ITensorInfo / ITensor separation** (metadata vs data) → our `TensorView` is non-owning (like ITensorInfo + buffer pointer)
- **IOperator → INEOperator → ICpuOperator** hierarchy → not adopted; the dispatch is a backend switch inside each free function
- **Strategy pattern** for Conv2d (Winograd/GEMM/Direct dispatch) → our `ConvAlgorithm` is the caller's explicit choice
- **ISA dispatch** (SVE2 > SVE > NEON) via heuristics → our `CpuFeatures` runtime feature bits and per-function `target("+sme2"/"i8mm")` dispatch follow this pattern
- **Workspace memory** returned via `workspace()` method → not adopted; scratch comes from `ComputeContext::scratch` (CPU) / `cuda_scratch` (CUDA)
- **ITensorPack** mapping slot IDs to tensors → kernels take `std::span<const TensorView>` internally; user-facing named-input ops use typed input structs (`AttentionInputs`, `NormInputs`, ...)

## OpenCV

**Location:** `D:\git\opencv` (modules/core/include/opencv2/core/hal/)

Key patterns adopted for SIMD abstraction:
- **Universal Intrinsics** (`intrin.hpp` + arch-specific backends) → our `include/nnops/detail/simd/` layer
- **Type-safe vector types**: `v_float32x4` (128-bit), `v_float32x8` (256-bit) → our `v_f32x4`, `v_f32x8` (plus `v_f16x8`, `v_s8x16`, `v_u8x16`)
- **Per-ISA backend files**: `intrin_sse.hpp`, `intrin_avx.hpp`, `intrin_neon.hpp` → our `arch/x86/sse.hpp`, `arch/x86/avx2.hpp`, `arch/arm/neon.hpp`
- **Scalar C++ fallback**: `intrin_cpp.hpp` → our `arch/scalar.hpp` — always available, correctness baseline
- **Compile-time dispatch**: `#if CV_SSE2 ... #elif CV_NEON ... #else #include "intrin_cpp.hpp"` → our `vec_f32x4.hpp` / `vec_f32x8.hpp` / `vec_f16x8.hpp` use `#if NNOPS_ARCH_X86_64 ... #elif NNOPS_ARCH_AARCH64`
- **128-bit operations**: `v_load`, `v_store`, `v_add`, `v_mul`, `v_fma`, `v_min`, `v_max`, `v_sqrt`, `v_abs`, `v_neg` → our `v_load_f32x4`, `v_store`, `v_add`, `v_mul`, `v_fmadd`, ...
- **256-bit operations**: `v256_load`, `v256_fma`, etc. → our `v_load_f32x8`, `v_fmadd`, ...
- **FMA priority**: SSE does mul+add, AVX2 uses `_mm256_fmadd_ps`, NEON uses `vfmaq_f32` — same pattern in our code
- **NEON reciprocal/sqrt via Newton-Raphson**: `vrecpeq_f32` + `vrecpsq_f32` refinement → same in our `v_rcp` / `v_sqrt` on NEON

Also referenced onnxruntime's approach for runtime CPU detection:
- **CPUIDInfo singleton** (cpu_features.h/cc) → our `CpuFeatures::get()` singleton
- **Cascade dispatch**: SSE4.1 → AVX → AVX2+FMA → AVX512F → our `CpuIsa` enum bits

## Key Differences from Reference Projects

| Aspect | onnxruntime | ComputeLibrary | nnops (our choice) |
|---|---|---|---|
| Memory ownership | Tensor owns data | Tensor owns data | User owns data; TensorView is non-owning |
| Thread pool | Internal | Internal | External `parallel_for` hook |
| Dependencies | Eigen, MLAS, etc. | None (self-contained) | None (self-contained) |
| Type dispatch | Runtime macros | Templates + heuristics | `switch` + functors (simple) |
| Backend model | ExecutionProvider plugins | CPU/GPU split in src | `switch(ctx.backend)` in the free function |

## nn_compute (GEMM Micro-Kernel Reference)

**Location:** `D:\vscode\nn_compute`

Key patterns adopted for GEMM micro-kernels:

- **Three-layer kernel hierarchy**: `transpose.hpp` (register-level transpose primitives) → `pack.hpp` (LHS transpose pack + RHS copy pack) → `mma.hpp` (matrix micro-accumulate inner loop)
- **Architecture-specific tile sizes**: AArch64 f32: mr={8,4,1}/nr={12,4,1}, AArch64 f16: mr={8,4,1}/nr={16,8,1}; x86_64 f32+f16: mr={6,4,1}/nr={16,8,1}
- **Panel constant naming**: `mr_<dtype>[3]` and `nr_<dtype>[3]` for LHS/RHS micro-panel sizes
- **K step tuning**: x86_64 pack uses K step of 8 (__m256 width), aarch64 uses K step of 4 (float32x4_t width)
- **Pack transforms**: `pack_trans_nN` (LHS: transpose + scale), `pack_copy_nN` (RHS: contiguous copy + scale)
- **MMA micro-kernel signature**: `C(mr,nr) += A(mr,K) × B_packed(nr,K)` then clamp to [clamp_min, clamp_max]
- **FP16 approach (x86_64)**: F16C intrinsics for fp16↔fp32 conversion, fp32 FMA accumulators, fp16 storage via `half` struct with `uint16_t` bits
- **FP16 approach (AArch64)**: Native NEON fp16 arithmetic (`float16_t`, `vfmaq_lane_f16`) on ARMv8.2-A+

The original micro-kernel files were ported from nn_compute with modern C++ improvements: `noexcept` on all functions, `constexpr` panel sizes, `NNOPS_RESTRICT` for pointer aliasing, lambda clamp helpers, Doxygen documentation. Bugs in the reference code were corrected during porting (unreachable scalar tails, pointer-offset typos, out-of-bounds broadcasts in f16 MMA). The ISA layer has since grown beyond that port (templated rungs, VNNI/SDOT/SMMLA/BFMMLA, SME, q4/q8 block kernels) — see [[gemm-micro-kernels]].
