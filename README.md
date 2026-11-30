# nnops

A self-contained, **zero-dependency** C++23 operator library for neural-network inference, with optimized backends for CPU (x86_64 / aarch64), CUDA, and Vulkan.

`nnops` is designed to be dropped into inference runtimes (onnxruntime custom ops, TensorRT plugins, lightweight embedded engines) as the compute layer. It gives you a small, explicit API over `TensorView` buffers with **no internal memory allocation and no internal thread pool** — the caller owns all buffers and injects its own `parallel_for` through `ComputeContext`.

## Highlights

- **Zero third-party dependencies** on the CPU path (only the C++ standard library).
- **Multi-backend dispatch** — `Backend::CPU` (x86_64 / aarch64), `Backend::CUDA`, `Backend::Vulkan` — selected per operator at creation.
- **SIMD kernels** for the hot path: AVX2 + FMA + F16C + AVX-VNNI on x86_64, NEON (with native fp16) on aarch64, with a scalar fallback and naive *reference* kernels kept as a correctness baseline.
- **Fusion-friendly** — an `Epilogue` (activation / quantization) fused into Conv/MatMul/Linear write-back, and an `add_to` flag that turns every elementwise-ish op into a residual accumulate.
- **Explicit memory model** — a non-owning `TensorView` with a pitch (row-stride) layout, so padded/aligned buffers are first-class.
- **~40 operators** covering convolution, GEMM, attention, normalization, element-wise math, reductions, indexing/scatter, and tensor layout ops.

## Backends and data types

| Backend | Status | Notes |
|---|---|---|
| CPU x86_64 | ✅ default | Requires SSE4.1 / AVX2 / FMA3 / F16C / AVX-VNNI |
| CPU aarch64 | ✅ | NEON; ARMv8.2+ for native fp16 kernels |
| CUDA | ⚙️ optional | `-DNNOPS_BUILD_CUDA=ON` |
| Vulkan | ⚙️ optional | `-DNNOPS_BUILD_VULKAN=ON` (eltwise + unary) |

`DataType` covers `f32`, `f16`, `bf16`, `s8`, `u8`, `s32`, `s64`, `f8_e4m3`, `f8_e5m2`, `s4`, `u4`. The optimized SIMD kernels target `f32` and `f16`; on aarch64 `bf16` is a first-class activation type across the GEMM/conv/attention/norm routes. `s8×s8 → s32/s8` integer GEMM is available for `MatMul` / `QuantLinear`, and a llama.cpp Q4_0, Q4_1 or Q8_0 weight decodes into an f32, f16 or (aarch64) bf16 GEMM.

## Requirements

- CMake ≥ 3.21
- A C++23 compiler (MSVC 2022, GCC ≥ 12, Clang ≥ 16)
- Optional: CUDA Toolkit (for the CUDA backend), Vulkan SDK (for the Vulkan backend)

## Building

```bash
# CPU-only (default)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release

# With CUDA (the GEMM kernels are built on CuTe, so a CUTLASS checkout is needed)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNNOPS_BUILD_CUDA=ON \
      -DNNOPS_CUTLASS_DIR=/path/to/cutlass

# With Vulkan (requires the Vulkan SDK's glslc)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNNOPS_BUILD_VULKAN=ON
```

| Option | Default | Meaning |
|---|---|---|
| `NNOPS_BUILD_TESTS` | `ON` | Build the unit-test demos |
| `NNOPS_BUILD_BENCHMARKS` | `ON` | Build the micro-benchmark demos |
| `NNOPS_BUILD_CUDA` | `OFF` | Build the CUDA backend |
| `NNOPS_CUTLASS_DIR` | auto-detected | CUTLASS checkout providing `include/cute`, required by the CUDA GEMM kernels (`D:/git/cutlass` and `$CUTLASS_DIR` are tried first) |
| `NNOPS_BUILD_VULKAN` | `OFF` | Build the Vulkan backend |
| `NNOPS_ENABLE_SME` | `ON` | Build the AArch64 SME kernels (AArch64 only, ignored elsewhere) |
| `NNOPS_ENABLE_I8MM` | `ON` | Build the AArch64 FEAT_I8MM (SMMLA) int8 kernels; `OFF` gives a pure-SDOT build (AArch64 only, ignored elsewhere) |

Install as a CMake package:

```bash
cmake --install build --config Release --prefix <prefix>
# targets: nnops::nnops (interface), nnops::cpu, nnops::cuda, nnops::vulkan
```

## Quick start

Operators use a class API: `Op::create(attrs, backend)` → `getOutputTensorDesc(...)` → `compute(...)`.

```cpp
#include "nnops/nnops.hpp"

using namespace nnops;

int main() {
    // C = A × B   (A: [2,3], B: [3,2] → C: [2,2])
    float a_data[6] = {1, 2, 3, 4, 5, 6};
    float b_data[6] = {1, 0, 0, 1, 1, 1};
    float c_data[4] = {0, 0, 0, 0};

    const int64_t ashape[] = {2, 3};
    const int64_t bshape[] = {3, 2};
    const int64_t cshape[] = {2, 2};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);
    TensorView c(cshape, DataType::f32, c_data);

    auto op = MatMul::create(/*attrs=*/{}, Backend::CPU);
    const TensorView inputs[] = {a, b};
    op->compute(c, inputs);

    // c_data = [[4, 5], [10, 11]]
}
```

Two patterns worth knowing:

- **Injected parallelism** — pass your own `parallel_for` (and optional `num_threads`/`thread_id` for per-worker scratch) via `ComputeContext::cpu`. If omitted, operators run single-threaded.
- **Workspace** — operators that need scratch report their requirement through `getWorkspaceSize(inputs, outputs)`; you allocate the buffer and pass it as `compute`'s `workspace` argument. Allocation never happens inside the library.

## Operators

| Category | Operators |
|---|---|
| Convolution | `Conv2D`, `Conv3D`, `DepthwiseConv2D`, `TransposeConv2D` |
| Matrix / linear | `MatMul` (f32 / f16 / s8×s8), `Linear`, `QuantLinear` |
| Attention | `GroupQueryAttention` (covers ordinary MHA at H_kv == H), `MultiLatentAttention`, `LinearAttention` |
| Normalization | `Norm` (`LayerNorm`, `RMSNorm`, `BatchNorm`, `GroupNorm`, `L2Norm`), with AdaLN / AdaLN-Zero / FiLM modulation, `Softmax` (softmax & log-softmax) |
| Element-wise | `Eltwise` (add/sub/mul/div, NumPy broadcast), `Unary` (exp/log family, trig, hyperbolic, erfc, …), `Activation` (relu/leaky_relu/sigmoid/tanh/gelu variants/silu/hard_swish/hard_sigmoid/elu/selu/softplus/mish/prelu/quick_gelu), `Clamp` |
| Selection / predicate | `Where`, `Compare` (equal/greater/less/…), `Logical` (and/or/xor/not) |
| Indexing | `Gather`, `GatherElements`, `GatherND`, `ScatterElements`, `ScatterND`, `Pad`, `Split`, `Tile`, `Expand` |
| Reduction | `Reduce` (sum/mean/max/min), `ArgMinMax`, `TopK`, `CumSum` |
| Shape / layout | `Concat`, `Slice`, `Permute`, `Flatten`, `Embed`, `Resize`, `GridSample`, `SpaceToDepth`, `PixelShuffle` (DepthToSpace, DCR/CRD) |
| Detection / ROI | `RoiAlign` (bilinear, 2D), `NonMaxSuppression` (greedy IoU with fused TopK) |
| Positional | `RoPE` (rotary position embeddings) |

### Fusion and accumulation

- **Epilogue** — Conv/MatMul/Linear accept an `Epilogue` (ReLU, GELU, SiLU, …) applied during output write-back, fusing the activation into the kernel with no extra launch.
- **`add_to`** — most operators take `add_to{false}`; when `true`, the result is *added* to the existing output buffer instead of overwriting it, so residual/skip connections need no separate add kernel.

## Error handling

`compute()` returns a `Status` — never throws, never aborts on a bad call. Ignoring
the result still compiles, so code written before the contract existed keeps
working unchanged.

```cpp
#include "nnops/core/status.hpp"

const Status st = op->compute(output, inputs, ctx, workspace);
if (is_error(st)) {
    // to_string(st) -> "invalid_argument", "unsupported", ...
    return st;
}
```

| Code | Meaning |
|---|---|
| `ok` | Success (the zero value). |
| `invalid_argument` | Malformed call: wrong tensor count, empty view, rank/dtype/layout, bad attribute. |
| `unsupported` | Well-formed but no kernel for it: dtype, layout, granularity, an `add_to` on a path without it, or a backend with no kernel for this op. |
| `not_initialized` | Missing workspace or unpacked weights. |
| `out_of_memory` | A scratch allocation failed. |
| `internal` | Library bug. |

The checks run at two levels:

- **`validate(inputs, outputs)`** takes `TensorDesc`s only — no data is read or
  written. Graph engines run it over every node before allocating buffers, so a
  malformed graph fails at plan time. `getOutputTensorDesc` plus `validate` is
  enough to accept or reject a graph without any tensor data.
- **`compute(...)`** runs the same descriptor rules (they live in one place) plus
  the view-level ones: whether there is data behind each descriptor, the quant
  parameters, and whether the resolved kernel exists. `create()` never fails —
  a backend with no kernel for an operator still constructs, and `compute()`
  reports `unsupported`.

A rejected call writes nothing to the outputs, so the caller can correct the call
and retry without re-initializing the destination. `NNOPS_ASSERT` remains for
internal invariants (a bug in the library, not in the caller), and is compiled
out under `NDEBUG`; caller-facing checks are the returned `Status`, live in every
build.

## Design overview

```
include/nnops/core/     DataType, TensorView, OpBase, Backend, ComputeContext, Epilogue, Status
include/nnops/ops/      Operator headers (one per op)
src/ops/                Dispatch layer — create() factory + backend switch
src/backend/cpu/        SIMD kernels, reference kernels, tiled GEMM/Conv/Attention
  ├── x86_64/           AVX2/FMA/F16C/VNNI micro-kernels (pack, transpose, MMA)
  ├── aarch64/          NEON micro-kernels
  └── simd_kernel/      cross-platform SIMD primitives
src/backend/cuda/       CUDA kernels (optional); gemm/ and conv/ build on CuTe only
src/backend/vulkan/     Vulkan kernels (optional)
tests/                  Standalone test demos (one executable per file)
```

Key design choices:

- `TensorView` is a **non-owning view** — shape stored inline (zero heap for rank ≤ 8), with a byte `pitch` between rows (OpenCV `cv::Mat::step` style). Activations are `NHWC`/`NDHWC` or dense row-major (`Dense`); padded rows are supported.
- Backend kernels keep a `TensorView&` and are dispatched through `switch (backend_)`.
- The CPU SIMD abstraction (`v_load` / `v_store` / `v_fmadd` / `v_reduce_sum` …) lets a single templated kernel target f32 and f16 across SSE/AVX2/NEON/scalar.

## Testing

Every `tests/test_*.cpp` builds into its own runnable demo (a `main()` returning its failed-test count) and is registered with CTest.

```bash
# Run all tests
ctest --test-dir build -C Release --output-on-failure

# or, via the aggregation script
scripts/run_tests.sh Release
```

Tests use a self-contained harness (XorShift128 RNG, `allclose` comparison) — no external test framework.

`tests/models/` holds end-to-end network tests — ResNet-18 and MobileNetV2 rebuilt
from nnops operators and compared layer by layer against PyTorch. They read
artifacts exported by `tests/models/export/export_model.py` and skip (exit 77) when
those are absent; see [tests/models/README.md](tests/models/README.md).

## Benchmarks

Each `tests/bench_*.cpp` builds into its own standalone benchmark executable, mirroring
the test layout. Run one family at a time:

```bash
# POSIX
./build/tests/bench_matmul
./build/tests/bench_conv2d
./build/tests/bench_attention
./build/tests/bench_pack_mma
# Windows (multi-config) — same names under tests/Release/, with a .exe suffix
./build/tests/Release/bench_matmul.exe
```

`bench_matmul` covers `MatMul` (pack decision + thread scaling), `bench_conv2d` the im2col
GEMM `Conv2D`, `bench_attention` the fused attention kernels (standard and flash), and
`bench_pack_mma` the pack/MMA micro-kernels in isolation.
