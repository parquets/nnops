---
name: project-architecture
description: Overall architecture and design decisions for the nnops multi-backend operator library
metadata: 
  node_type: memory
  type: project
  originSessionId: 2c7fb42c-b26c-4d7e-a6dd-2de30d713ad8
  modified: 2027-01-02T00:00:00.000Z
---

# nnops Project Architecture

nnops is a C++23 multi-backend neural network operator library. The CPU build has zero third-party dependencies; the optional CUDA/Vulkan/Metal/Hexagon backends require their SDK runtimes.

**Why:** The project aims to provide high-performance, self-contained compute operators that can be easily integrated into onnxruntime and TensorRT as custom ops, while supporting CPU (x86_64/aarch64), CUDA, Vulkan, Metal and Hexagon backends.

**How to apply:**
- Namespace: `nnops`
- All operator headers go in `include/nnops/ops/`
- All backend kernels go in `src/backend/<backend>/`; shared CPU/CUDA helpers in `src/backend/common/`
- Operator dispatch is in `src/ops/` — one .cpp per operator
- Operators never allocate outputs. Transient scratch comes from `ComputeContext::scratch` (CPU, caller `ScratchAllocator`, 64 B aligned; fallback aligned new/delete) or `ComputeContext::cuda_scratch` (CUDA, caller `CudaScratchAllocator`; fallback private stream-ordered workspace pool; graph capture needs an arena)
- No internal thread pool — uses external callables in `ComputeContext::cpu` (`CpuBackend`)
- SIMD abstraction layer (`include/nnops/detail/simd/`) for cross-platform vectorized kernels; hot GEMM/conv kernels use raw ISA intrinsics in `src/backend/cpu/{x86_64,aarch64}/`

## Key Design Decisions

| Decision | Choice |
|---|---|
| Operator surface | Free functions only: `<op>()`, `<op>_output_desc()`, optional `<op>_prepack_weight_desc()` / `<op>_prepack_weight()`, and `<op>_descs()` for named-input ops; no class, no handle |
| Error contract | Every fallible call returns `Status` (`ok`, `invalid_argument`, `unsupported`, `not_initialized`, `out_of_memory`, `internal`, `device_error`); no exceptions; rejected calls write nothing |
| TensorView storage | `SmallVector<int64_t, 8>` for shape (kMaxRank = 8; zero heap ≤ 8D); `int64_t pitch_` for row pitch in bytes |
| TensorView data access | `ptr<T>()` / `ptr<T>(row_id)`, `is_empty()`, `pitch()`, `row_stride_elems()`, `stride_elems(dim)`; `QuantParams` lives on the view |
| Layouts | Spatial activations channel-last only (`NHWC`/`NDHWC`); `Dense` row-major for flat/GEMM/scratch; weights `HWIO`, `OIHW` (Conv2D prepack), `DHWIO`, `HWCM`, opaque `Packed*` |
| Backend dispatch | `switch(ctx.backend)` at the top of each `<op>()`; unbuilt/unsupported kernels return `Status::unsupported` |
| CPU parallelism | `CpuBackend` holds `parallel_for`, optional `parallel_for_threads`, `num_threads`, `thread_id`, `thread_slots` (`FunctionRef` bodies) in `ComputeContext::cpu` |
| CUDA | `ctx.cuda_stream`, `ctx.cuda_scratch`, `ctx.cuda_validate_indices`; `CudaScratchScope` binds the context thread-locally; errors map through `cuda_error_status` |
| Validation | Done once, inside the `<op>()` entry; `<op>_output_desc()` is the descriptor-only query; shared helpers in `detail/validate.hpp` |
| Build | Modern CMake ≥ 3.21, C++23 (CUDA sources C++20), explicit source files, no `file(GLOB)` for sources |
| Tests | Self-contained harness, XorShift128 RNG, `allclose()` comparison |

## Directory Structure

```
include/nnops/
  core/     — DataType, TensorView, TensorLayout, Backend, ComputeContext, Epilogue, Status, QuantParams, ParallelFor
  ops/      — Operator headers, one per op (attributes + free functions)
  cuda/     — workspace_pool.hpp (CUDA private workspace pool)
  detail/   — SmallVector, SIMD abstraction, half/bf16/q4, validate, shape_inference, padding, aliasing
  hexagon.hpp, nnops.hpp
src/ops/    — Operator entries (one .cpp per op): contract check, prepack, backend switch
src/detail/ — CPU feature detection implementation
src/backend/common/ — shared attention/recurrent/rope config and helpers (CPU + CUDA)
src/backend/cpu/
  ├── common/, simd_kernel/ — shared utilities and portable SIMD kernels
  ├── x86_64/, aarch64/     — per-ISA GEMM/quant micro-kernels (aarch64 also sme/)
  ├── matmul/, conv/, attention/, rnn/, media_process/
  ├── <elementwise/movement ops>.cpp
  └── (CPU reference kernels used as ground truth live in tests/reference/)
src/backend/cuda/  — CUDA kernels: common, matmul, conv, attention, rnn, media_process + general ops
src/backend/vulkan/ — Vulkan kernels (optional; eltwise + unary)
src/backend/metal/  — Metal kernels (optional; unary + eltwise)
src/backend/hexagon/ — Hexagon DSP backend (optional; host FastRPC/dspqueue + dsp/ HVX)
tests/     — Unit tests (one standalone demo per test_*.cpp), common/, reference/, extras/, models/, bench_*.cpp
```
