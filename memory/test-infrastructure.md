---
name: test-infrastructure
description: "Test framework design, random data generation, and benchmark approach for nnops"
metadata: 
  node_type: memory
  type: project
  originSessionId: 2c7fb42c-b26c-4d7e-a6dd-2de30d713ad8
  modified: 2027-01-02T00:00:00.000Z
---

# Test Infrastructure

Self-contained testing with zero external dependencies.

**Why:** The project must have no third-party deps, so we cannot use Google Test, Catch2, or similar. All test utilities are hand-rolled.

**How to apply:** Every new operator needs tests covering: (1) hand-verified small shapes, (2) random data sanity against a reference or independent implementation, (3) contract/error-code checks (bad shapes/dtypes => `Status`). The API is free-function only — there is no class API to compare against.

## Components

- `tests/common/test_harness.hpp/.cpp` — `NNOPS_TEST(name)` registry, `NNOPS_EXPECT_EQ` / `NNOPS_EXPECT_NEAR` / `NNOPS_EXPECT_TRUE`; `main()` runs all registered tests and returns the failure count
- `tests/common/random_tensor.hpp` — `XorShift128` PRNG, random-tensor helpers
- `tests/common/compare.hpp` — `allclose(a, b, rtol, atol)` tolerance comparison
- `tests/common/bench_harness.hpp/.cpp` — `benchmark()` and `report_bench()` timing helpers
- `tests/common/desc_span_api.hpp`, `test_helpers.hpp`, `channel_last.hpp`, `q4_exact_ref.hpp`, `cpu_pool.hpp`, `cuda_*_helpers.hpp`, `vulkan_test_helper.*`
- `tests/reference/` — naive CPU reference kernels linked into `nnops_test_reference` (conv2d/3d, depthwise, transpose convs, matmul variants, linear, attention variants, norm, pooling, moe, recurrent, resize, concat, flatten). Not every operator has a separate reference file (e.g. preprocess tests keep scalar references inline).

## Test Organization

Each operator/feature has a `tests/test_<name>.cpp` (78 files) with tests in categories:
1. **Hand-verified**: small fixed inputs with analytically computed expected outputs
2. **Random sanity / reference comparison**: larger random tensors compared against `tests/reference/` or an independent computation, and error-bound checks
3. **Contracts**: invalid arguments, unsupported routes, dtype/layout/backend gates, descriptor vs view agreement (see `test_dtype_contract.cpp`, `test_status.cpp`, `test_shape_inference.cpp`)

Feature areas also have dedicated suites: `test_conv2d_winograd`, `test_group_query_attention`, `test_multi_head_attention`, `test_multi_latent_attention`, `test_linear_attention`, `test_matmul_int8`, `test_matmul_dq`, `test_q4_1`, `test_matmul_q4_1`, `test_bf16`, `test_sme_mma`, `test_parallel_paths`, `test_inplace`, `test_row_pitch`, `test_scratch_allocator`, `test_image_preprocess`, `test_audio_preprocess`.

## Running Tests

Each `tests/test_*.cpp` builds into its own standalone demo executable (one per file, each linked against `common/test_harness.cpp`, `nnops_cpu` and `nnops_test_reference`). Run every demo with:

```bash
scripts/run_tests.sh Release      # prints [PASS]/[FAIL] per demo + final tally; exit 0 iff all pass
```

Demos live at `build/tests/<Config>/test_*.exe` (Visual Studio generator) and are also registered with CTest, so `ctest --test-dir build -C Release --output-on-failure` works too. End-to-end model tests live in `tests/models/` (`model_resnet18`, `model_mobilenetv2`, `_f16` variants, `llm_qwen2_selftest`) gated by `NNOPS_BUILD_MODELS`, and skip (exit 77) when their artifact is absent.

Benchmarks follow the same one-executable-per-file layout — each `tests/bench_*.cpp` builds into its own `bench_<family>` demo (linked against `common/bench_harness.cpp`), gated by `NNOPS_BUILD_BENCHMARKS`; CUDA benchmarks are added when `NNOPS_BUILD_CUDA=ON`. They are not registered with CTest, since benchmarks are not pass/fail.

## Benchmark Pattern

```cpp
#include "common/bench_harness.hpp"
auto result = test::benchmark("op_name", 100, [&]() { op_fn(...); });
test::report_bench(result);
```

See the user-level memory notes for benchmark caveats (interleaving, medians, host drift).
