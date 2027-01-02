# nnops

A self-contained, **zero-dependency** C++23 operator library for neural-network inference, with optimized backends for CPU (x86_64 / aarch64), CUDA, Metal, Vulkan, and Hexagon DSP.

`nnops` is designed to be dropped into inference runtimes (onnxruntime custom ops, TensorRT plugins, lightweight embedded engines) as the compute layer. It gives you a small, explicit API over `TensorView` buffers with **no internal thread pool and no hidden allocator** — the caller owns all tensors and injects its own `parallel_for` and optional `ScratchAllocator` through `ComputeContext`. When no allocator is installed, an operator that needs temporary space falls back to 64-byte aligned `new`/`delete` (the CUDA backend falls back to a private per-device workspace pool).

## Highlights

- **Zero third-party dependencies** on the CPU path (only the C++ standard library).
- **Multi-backend dispatch** — `Backend::CPU` (x86_64 / aarch64), `Backend::CUDA`, `Backend::Vulkan`, `Backend::Metal`, `Backend::Hexagon` — selected per call through `ComputeContext::backend`.
- **SIMD kernels** for the hot path: AVX2 + FMA + F16C + AVX-VNNI on x86_64, NEON (with native fp16, plus optional FEAT_I8MM and SME) on aarch64, with a scalar fallback and naive *reference* kernels kept as a correctness baseline.
- **Fusion-friendly** — an `Epilogue` (activation / quantization) fused into Conv/MatMul/Linear/depthwise/Norm write-back, and an `add_to` flag that turns most elementwise-ish ops into a residual accumulate.
- **Explicit memory model** — a non-owning `TensorView` with a pitch (row-stride) layout, so padded/aligned buffers are first-class.
- **60+ operators** covering convolution, GEMM, attention, normalization, element-wise math, reductions, indexing/scatter, tensor layout ops, and image/audio preprocessing.

## Backends and data types

| Backend | Status | Notes |
|---|---|---|
| CPU x86_64 | ✅ default | Requires SSE4.1 / AVX2 / FMA3 / F16C / AVX-VNNI |
| CPU aarch64 | ✅ | NEON; ARMv8.2+ for native fp16 kernels; optional FEAT_I8MM (SMMLA) and SME kernels |
| CUDA | ⚙️ optional | `-DNNOPS_BUILD_CUDA=ON`; raw PTX kernels (no cuBLAS/CUTLASS) |
| Metal | ⚙️ optional | `-DNNOPS_BUILD_METAL=ON` (Apple only; unary + eltwise) |
| Vulkan | ⚙️ optional | `-DNNOPS_BUILD_VULKAN=ON` (unary + eltwise) |
| Hexagon DSP | ⚙️ optional | `-DNNOPS_BUILD_HEXAGON=ON` (Android aarch64 + Hexagon SDK); `eltwise` f32/f16 on CDSP via FastRPC + dspqueue |

`DataType` covers `f32`, `f16`, `bf16`, `s8`, `u8`, `s32`, `s64`, `f8_e4m3`, `f8_e5m2`, `s4`, `u4`, plus the llama.cpp block formats `q4_0`, `q4_1` and `q8_0`. The optimized SIMD kernels target `f32` and `f16`; on aarch64 `bf16` is a first-class activation type across the GEMM/conv/attention/norm routes, and CUDA has bf16 variants of its 16-bit routes. Integer kernels cover `s8` weights against `u8`/`s8` activations (and on-the-fly quantized fp activations) across `MatMul`, `Linear`, the convolution family and the recurrent family. Block weights decode into an f32/f16/aarch64-bf16 GEMM on CPU, and into an f16/bf16 w4a16 kernel on CUDA.

## Requirements

- CMake ≥ 3.21
- A C++23 compiler (MSVC 2022, GCC ≥ 12, Clang ≥ 16)
- Optional: CUDA Toolkit (for the CUDA backend), Vulkan SDK (for the Vulkan backend)

## Building

```bash
# CPU-only (default)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release

# With CUDA (CUDA Toolkit only; builds sm_80 by default, override with CMAKE_CUDA_ARCHITECTURES)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNNOPS_BUILD_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=80

# With Metal (Apple only)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNNOPS_BUILD_METAL=ON

# With Vulkan (requires the Vulkan SDK's glslc)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNNOPS_BUILD_VULKAN=ON

# With Hexagon (Android NDK aarch64 cross build + Hexagon SDK; see scripts/)
HEXAGON_SDK_ROOT=/path/to/hexagon-sdk \
    bash scripts/build_hexagon.sh
adb push build-hexagon/tests/test_eltwise_hexagon /data/local/tmp/nnops_hexagon/
# push libnnops-htp-v81.so alongside it, then:
#   adb shell "cd /data/local/tmp/nnops_hexagon && \
#              LD_LIBRARY_PATH=. ADSP_LIBRARY_PATH=. ./test_eltwise_hexagon"
```

| Option | Default | Meaning |
|---|---|---|
| `NNOPS_BUILD_TESTS` | `ON` | Build the unit-test demos |
| `NNOPS_BUILD_BENCHMARKS` | `ON` | Build the micro-benchmark demos |
| `NNOPS_BUILD_MODELS` | `ON` | Build the end-to-end model demos (they skip when exported artifacts are absent) |
| `NNOPS_BUILD_CUDA` | `OFF` | Build the CUDA backend |
| `CMAKE_CUDA_ARCHITECTURES` | `80` | CUDA target architecture(s) when unset |
| `NNOPS_CUDA_F16_MEGA` | `OFF` | Compile the 256×256 f16 megatile row (expensive; off by default) |
| `NNOPS_BUILD_VULKAN` | `OFF` | Build the Vulkan backend |
| `NNOPS_BUILD_METAL` | `OFF` | Build the Metal backend (Apple only) |
| `NNOPS_BUILD_HEXAGON` | `OFF` | Build the Hexagon DSP backend (Android aarch64 cross build; needs `HEXAGON_SDK_ROOT`) |
| `HEXAGON_ARCHS` | `v81` | Semicolon-separated Hexagon DSP architectures to build DSP `.so` files for |
| `HEXAGON_SDK_ROOT` | `$ENV{HEXAGON_SDK_ROOT}` | Hexagon SDK installation (provides `qaic`, `hexagon-clang`, FastRPC headers/libs) |
| `NNOPS_OPENMP` | `OFF` | Build the OpenMP `CpuBackend` adapter |
| `NNOPS_ENABLE_SME` | `ON` | Build the AArch64 SME kernels (AArch64 only, ignored elsewhere) |
| `NNOPS_ENABLE_I8MM` | `ON` | Build the AArch64 FEAT_I8MM (SMMLA) int8 kernels; `OFF` gives a pure-SDOT build (AArch64 only, ignored elsewhere) |

Install as a CMake package:

```bash
cmake --install build --config Release --prefix <prefix>
# targets: nnops::nnops (interface), nnops::cpu, plus nnops::cuda / nnops::vulkan /
# nnops::metal / nnops::hexagon for the optional backends that were built
```

## Quick start

Operators are **free functions**: one call per operator, every buffer the
caller's. Shape inference is a separate descriptor-only query.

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

    const Status st = matmul(MatMulAttributes{}, c, a, b, /*bias=*/{}, ComputeContext{});

    // c_data = [[4, 5], [10, 11]]
}
```

Every operator family follows the same three-part shape:

| Function | Purpose |
|---|---|
| `<op>(attrs, out, ins..., ctx)` | Execute. Returns a `Status`; writes nothing on failure. |
| `<op>_output_desc(attrs, <inputs as TensorDesc>, out)` | Shape inference from descriptors only — no data, no allocation. The inputs are the operator's own parameters, one descriptor each. |
| `<op>_prepack_weight_desc(...)` / `<op>_prepack_weight(...)` | Optional weight prepack, two-step: what to allocate, then fill it. |

Two patterns worth knowing:

- **Injected parallelism** — pass your own `parallel_for` (and optional `num_threads`/`thread_id` for per-worker scratch) via `ComputeContext::cpu`. If omitted, operators run single-threaded.
- **Scratch** — an operator that needs temporary space takes it from `ComputeContext::scratch` (a caller-supplied `ScratchAllocator`); with none installed it falls back to 64-byte aligned new/delete. The CUDA backend takes device scratch from `ComputeContext::cuda_scratch` (a `CudaScratchAllocator`, required for graph capture) and otherwise uses its private per-device stream-ordered pool. There is no workspace size to compute or pass.

## Operators

| Category | Operators |
|---|---|
| Convolution | `conv1d`, `conv2d`, `conv3d`, `depthwise_conv`, `deformable_conv2d`, `transpose_conv2d`, `transpose_conv3d`, `depthwise_transpose_conv2d`, `pooling`, `pool1d` |
| Matrix / linear | `matmul` (f32 / f16 / bf16 / integer / block weights), `linear`, `quantize_linear` / `dequantize_linear`, `moe` |
| Attention | `attention` (explicit key/value; covers MHA at H_kv == H, cross-attention), `causal_attention` (KV cache), `multi_latent_attention`, `linear_attention` |
| Recurrent | `rnn`, `lstm`, `gru` |
| Normalization | `norm` (`LayerNorm`, `RMSNorm`, `BatchNorm`, `GroupNorm`, `InstanceNorm`, `L2Norm`), with AdaLN / AdaLN-Zero / FiLM modulation, `softmax` (softmax & log-softmax) |
| Element-wise | `eltwise` (add/sub/mul/div, NumPy broadcast), `unary` (exp/log family, trig, hyperbolic, erfc, …), `activation` (relu/leaky_relu/sigmoid/tanh/gelu variants/silu/hard_swish/hard_sigmoid/elu/selu/softplus/mish/prelu/quick_gelu), `clamp`, `cast`, `cumsum` |
| Selection / predicate | `where`, `compare` (equal/greater/less/…), `logical` (and/or/xor/not) |
| Indexing | `gather`, `gather_elements`, `gather_nd`, `scatter_elements`, `scatter_nd`, `pad`, `split`, `tile`, `expand` |
| Reduction | `reduce` (sum/mean/max/min), `argmax` / `argmin`, `topk` |
| Shape / layout | `concat`, `slice`, `permute`, `flatten`, `embed`, `resize`, `grid_sample`, `space_to_depth`, `pixel_shuffle` (DepthToSpace, DCR/CRD), `channel_shuffle` |
| Media preprocess | `image_preprocess` (raw image/video decode → resize → normalize → patchify), `audio_resample`, `audio_log_mel` |
| Detection / ROI | `roi_align` (bilinear, 2D), `non_max_suppression` (greedy IoU with fused TopK) |
| Positional | `rope` (rotary position embeddings) |

The convolution, GEMM/linear and attention families have a detailed API reference
— shapes, attributes, routes, prepack and fusion seams — in
[docs/README.md](docs/README.md).

### Fusion and accumulation

- **Epilogue** — Conv/MatMul/Linear, the depthwise and transposed-conv routes, and every Norm type accept an `Epilogue` (clip, QDQ round trip, ReLU, GELU, SiLU, … and the quantization stage) applied during output write-back, fusing the activation into the kernel with no extra launch.
- **`add_to`** — many operators (the convolution and norm families, `linear`, elementwise/unary/activation, pooling, resize, …) take `add_to{false}`; when `true`, the result is *added* to the existing output buffer instead of overwriting it, so residual/skip connections need no separate add kernel.

## Error handling

The operator functions return a `Status` — never throw, never abort on a bad
call. Ignoring the result still compiles, so adopting the contract is opt-in.

```cpp
#include "nnops/core/status.hpp"

const Status st = matmul(attrs, output, a, b, /*bias=*/{}, ctx);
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
| `not_initialized` | A prerequisite the caller must supply is absent, or a backend runtime/device is not initialized (for example a CUDA initialization or driver-unavailable error). |
| `out_of_memory` | A scratch allocation failed. |
| `internal` | Library bug. |
| `device_error` | A backend device or driver call failed (for example a CUDA runtime/launch error that is not malformed input, unsupported, or out of memory). |

Every operator function runs its whole contract at the top of the call: the
tensor count, the descriptor rules (shape, dtype, layout, attributes), whether
each required view holds data, the quant parameters, and whether the selected
backend has a kernel. There is no separate check for a caller to invoke and no
call that can succeed half-validated — a malformed call returns a `Status` and
writes nothing.

Planning without data is `<op>_output_desc(attrs, <input descs>, out)`: it reads
descriptors only, so a graph engine can size every buffer before any tensor
exists.

A rejected call writes nothing to the outputs, so the caller can correct the call
and retry without re-initializing the destination. `NNOPS_ASSERT` remains for
internal invariants (a bug in the library, not in the caller), and is compiled
out under `NDEBUG`; caller-facing checks are the returned `Status`, live in every
build.

## Design overview

```
include/nnops/core/     DataType, TensorView, Backend, ComputeContext, Epilogue, Status
include/nnops/ops/      Operator headers (one per op): attributes + free functions
include/nnops/detail/   Shared internals: SIMD abstraction, half/bf16, block decode, validation
include/nnops/cuda/     CUDA-only public helper (workspace pool)
src/ops/                Per-operator entry — contract check, weight prepack, backend switch
src/backend/common/     Geometry/plan descriptors shared by CPU and CUDA (attention, recurrent, RoPE)
src/backend/cpu/        SIMD kernels, reference kernels, tiled GEMM/Conv/Attention
  ├── x86_64/           AVX2/FMA/F16C/VNNI micro-kernels (pack, transpose, MMA)
  ├── aarch64/          NEON / BFMMLA / SMMLA / SME micro-kernels
  ├── conv/ matmul/ attention/ rnn/ media_process/   route families
  └── simd_kernel/      cross-platform SIMD primitives
src/backend/cuda/       CUDA kernels (optional): raw-PTX tiles, elementwise/movement, media
src/backend/vulkan/     Vulkan kernels (optional): eltwise + unary
src/backend/metal/      Metal kernels (optional): eltwise + unary
src/backend/hexagon/    Hexagon DSP backend (optional): host session/dspqueue layer + dsp/ HVX kernels
tests/                  Standalone test demos (one executable per file)
```

Key design choices:

- `TensorView` is a **non-owning view** — shape stored inline (zero heap for rank ≤ 8), with a byte `pitch` between rows (OpenCV `cv::Mat::step` style). Spatial activations are `NHWC`/`NDHWC`; flat operands and buffers are dense row-major (`Dense`). Padded rows are supported.
- Backend kernels keep a `TensorView&` and are dispatched through `switch (ctx.backend)` in the operator's free function; an unbuilt backend reports `unsupported` instead of aborting.
- The CPU SIMD abstraction (`v_load` / `v_store` / `v_fmadd` / `v_select` / `v_mask_bits` …) lets a single templated kernel target f32, f16, bf16 and integer types across SSE/AVX2/NEON/scalar.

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
from nnops operators and compared layer by layer against PyTorch, plus a
fake-weight Qwen2/Qwen2.5 decoder built from the operator set. The vision tests
read artifacts exported by `tests/models/export/export_model.py` and skip (exit 77)
when those are absent; see [tests/models/README.md](tests/models/README.md) and
[tests/models/llm/README.md](tests/models/llm/README.md).

## Benchmarks

Each `tests/bench_*.cpp` builds into its own standalone benchmark executable, mirroring
the test layout (40 executables across CPU families, CUDA kernels and media
preprocessing). Run one family at a time:

```bash
# POSIX
./build/tests/bench_matmul
./build/tests/bench_conv2d
./build/tests/bench_attention
./build/tests/bench_mma_packed
./build/tests/bench_generic_ops
# Windows (multi-config) — same names under tests/Release/, with a .exe suffix
./build/tests/Release/bench_matmul.exe
```

`bench_matmul` covers `MatMul` (pack decision + thread scaling), `bench_conv2d` the im2col
GEMM `Conv2D`, `bench_attention` the fused attention kernels (standard and flash),
`bench_mma_packed` the pack/MMA micro-kernels in isolation, `bench_generic_ops` the
portable-SIMD/pool paths (compare, where, topk/argmax, unary, activation, BatchNorm,
Flatten, NMS, audio resample), and the `bench_cuda_*` set the CUDA routes.
