---
name: cuda-infrastructure
description: "CUDA backend architecture, kernel design patterns, build integration, and operator coverage"
metadata:
  node_type: memory
  type: project
  modified: 2027-01-02
---

# CUDA Backend Infrastructure

The CUDA backend implements GPU kernels for essentially every operator family in the library (conv, GEMM/Linear/MoE, attention, recurrent, norm/elementwise/movement, resize/pooling, preprocess), hand-written with raw CUDA/PTX and no cuBLAS/cuDNN dependency (the only benchmark arm links cuBLAS for comparison). Requires `cuda_runtime.h` / `cuda_fp16.h` / `cuda_bf16.h`.

**Why:** Zero-dependency kernels keep the library self-contained and avoid version lock-in. One shared set of launch/status/workspace helpers keeps pitch-awareness, `add_to`, epilogue and error handling consistent.

**How to apply:**
- All CUDA sources live in `src/backend/cuda/` — one `.cu` per operator family, shared `.cuh` helpers, split tile files under `matmul/` and `conv/`
- Dispatch is wired via `#ifdef NNOPS_HAS_CUDA` in `src/ops/<name>.cpp` (or `NNOPS_DECLARE_CUDA`)
- Entry points follow the nnops Status contract: validate in `src/ops/`, then `Status <op>_cuda(...)` in the backend; launch errors return `cuda_launch_status()` → `cuda_error_status(cudaGetLastError())`
- Build is optional: `cmake -DNNOPS_BUILD_CUDA=ON` (default arch `CMAKE_CUDA_ARCHITECTURES 80`); no CUTLASS/CuTe dependency (the f16/bf16/f32/i8/q4 dense GEMMs are raw PTX tiles)
- Workspace comes from `ComputeContext::cuda_scratch` when installed, else the private stream-ordered pool; `CudaScratchScope` binds the context thread-locally for helpers

## Architecture Overview

### Common Headers

- `src/backend/cuda/cuda_common.cuh` — `kCudaBlockSize` (256), `kCudaWarpSize`, `ceil_div`, `cuda_launch_status()`, vector load/store, warp/block reductions, stream-capture check
- `src/backend/cuda/common/cuda_status.hpp` — `cuda_error_status(cudaError_t)` maps to `out_of_memory` / `invalid_argument` / `unsupported` / `not_initialized` / `device_error` (`internal` stays for library invariants)
- `src/backend/cuda/common/workspace.hpp` — `DeviceScratch` / `DeviceWorkspace` (`workspace_alloc` / `workspace_free`), private `workspace_pool()` with 128 MiB release threshold, graph-capture refusal without a caller arena, `trim_workspace_pool()`
- `src/backend/cuda/common/device.hpp` — per-device cached SM count, L2 size, max opt-in shared memory
- `src/backend/cuda/index_check.cuh` — device index-range pre-pass for Gather/Scatter when `ctx.cuda_validate_indices` is true (host synchronize; capture clamps instead)
- `src/backend/cuda/qdq_stage.hpp`, `epi_quant.h`, `quant_activation.cuh`, `quant_math.cuh`, `matmul/matmul_epilogue.cuh` — epilogue/QDQ/quant helpers
- `src/backend/cuda/move_common.cuh`, `matmul/matmul_dense_host.hpp`, `conv/conv_i8_common.cuh` — shared movement / GEMM / int8-conv plumbing

### Kernel Patterns

- Dense GEMM: raw PTX `mma.sync` tiles (`matmul_f16.cuh` / `matmul_f32.cuh` / `matmul_i8_*`), per-tile `.cu` files (plain/raster/deep/wide/narrow/mega/narrow-m) so ptxas optimizes one family per TU; bf16 rides the same register paths with different opcodes (`matmul_bf16_tile_*.cu`); w4a16 q4/q8 decode is fused into the B panel fill (`matmul_q4.cu`)
- Convolution: implicit-GEMM tiles (`conv2d.cu`, `conv3d.cu`, `transpose_conv2d.cu`, `transpose_conv3d.cu`), depthwise/pooling channel-vector kernels, deformable bilinear A fill; int8 twins share `conv_i8_common.cuh`
- Attention: one tiled online-softmax kernel behind `attention.cu` (FFMA / m16n8k16 / m16n8k32 / absorbed-MLA tiles, decode path, int8 cache, `quantize_query`/`quantize_pv`/`quantize_kv`); linear attention has a direct register kernel and a chunked-WY route (`linear_attention.cu`, `linear_attention_wy.cu`)
- Norm: `norm.cu` implements all Norm types with modulation, RMSNormGated, residual pre-add and the full epilogue; softmax/other elementwise kernels use a row-resident shared-memory fast path when it pays
- Errors: `cuda_launch_status()` after launches; allocation failure returns `out_of_memory`; capture-unsafe host round trips return `unsupported`

### Data Types

| Type | Native CUDA type | Notes |
|---|---|---|
| f32 | `float` | native |
| f16 | `__half` | native fp16 MMA / F16C-like conversion; f32 accumulate |
| bf16 | `__nv_bfloat16` | bf16 MMA (f32 accumulate); device paths on conv/attention/norm/elementwise |
| s8/u8 | `int8_t`/`uint8_t` | s8 MMA, fused quant/dequant routes |
| q4_0/q4_1/q8_0 | llama.cpp blocks | w4a16 MatMul/Linear (f16/bf16 activation) |

### Build Integration

- Top-level `CMakeLists.txt`: `option(NNOPS_BUILD_CUDA ... OFF)`, `NNOPS_CUDA_F16_MEGA` (OFF; compiles the 256x256 f16 megatile row)
- `src/CMakeLists.txt`: `enable_language(CUDA)`, `CMAKE_CUDA_STANDARD 20` (required), `CMAKE_CUDA_ARCHITECTURES 80` default, explicit `NNOPS_CUDA_SOURCES`, `--split-compile=4` global + `--split-compile=1` on small TUs, header object dependencies via `GLOB_RECURSE` (nvcc `-MD` issue), `target_compile_definitions(nnops_cpu PUBLIC NNOPS_HAS_CUDA)`, `nnops_cuda` linked into `nnops_cpu`
- Tests link `CUDA::cudart` when the backend is on; only `bench_cuda_matmul` links `CUDA::cublas`

### Operator Coverage

All three conv families (incl. transposed/depthwise/deformable/pooling), MatMul/Linear/MoE (dense f32/f16/bf16, int8, fp×s8 dq, w4a16, gated linear), Quantize/DequantizeLinear, attention/causal/MLA/linear attention, RNN/LSTM/GRU (fp + W8A8), all Norm types + softmax, activation/unary/eltwise/clamp/cast/compare/where/cumsum/reduce/argminmax/topk, gather/scatter/pad/split/tile/concat/permute/flatten/slice/pixel_shuffle/embed, resize/grid_sample/roi_align/NMS, rope, and image/audio preprocess.

Vulkan and Metal currently cover only elementwise/unary; Hexagon covers eltwise.

## Key Design Decisions

1. **No external CUDA math libraries** — kernels are hand-written; only CUDA runtime headers.
2. **Raw PTX dense GEMM** — the CuTe/CUTLASS based GEMM was replaced by hand-written PTX tiles (f16/bf16/f32/int8/q4); no CUTLASS checkout is needed.
3. **C++20 for CUDA** (vs C++23 for CPU) — avoids nvcc compatibility issues.
4. **Status-based error reporting** — `cuda_error_status` classifies runtime/launch errors; `device_error` is distinct from `internal`.
5. **Caller-arena scratch with pool fallback** — `CudaScratchAllocator` supports graph capture/replay; without it the private pool avoids per-call OS allocations.
6. **`nnops_cpu` owns the CUDA linkage** — consumers link one unified library.

## Commit History (early)

- `039384d` — first CUDA backend (8 operators)
- `fc49e15` — Unary CPU+CUDA
- later commits added conv/GEMM/attention/recurrent/preprocess, raw-PTX tiles, int8/bf16/w4a16, Status propagation

See also [[project-architecture]], [[pitch-design]], [[operators]].
