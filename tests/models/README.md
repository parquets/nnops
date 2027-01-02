# End-to-end model tests

These are whole networks, not operator tests: `resnet18.cpp` and
`mobilenetv2.cpp` rebuild the torchvision graph out of nnops operators and
compare **every recorded checkpoint** (a layer or an inverted-residual block)
against the activations PyTorch recorded for the same input. A mismatch names
the checkpoint that drifted, so a precision or dispatch bug is localized
instead of showing up as "the logits are off".

The C++ side needs no Python at test time. Everything — weights, input, and
reference activations — comes from an artifact directory exported once by
`export/export_model.py`:

```
tests/models/data/<model>/manifest.txt    name dtype offset nbytes dims...
tests/models/data/<model>/data.bin        the tensors' raw f32 bytes, concatenated
```

`tests/models/data/` is generated and git-ignored; regenerate it (or delete it and
watch the tests skip). The runners require the fused graph (the default); unset
`NNOPS_MODEL_FUSE` (or set it to 0) makes them exit 2, because the graph they
build only exists with the BatchNorm fold.

## Exporting

Needs a Python environment with torch and torchvision — this repo was developed
against the conda env `pat_pytorch` (torch 2.1 / torchvision 0.16):

```bash
conda run -n pat_pytorch python tests/models/export/export_model.py --model resnet18
conda run -n pat_pytorch python tests/models/export/export_model.py --model mobilenetv2
```

Weights come from torchvision's download cache; `--random-weights` skips the
download and uses a seeded initialization instead (the comparison stays
meaningful, the logits just are not ImageNet). `--input-seed` picks another
input; `--out` writes somewhere other than `tests/models/data/<model>`.

The input is seeded N(0,1) noise rather than a real image: the test measures
numerical agreement with PyTorch, not accuracy, and noise exercises every
channel without dragging an image decoder into the build.

## Running

```bash
cmake --build build --config Release --target model_resnet18 model_mobilenetv2
./build/tests/models/Release/model_resnet18.exe
./build/tests/models/Release/model_mobilenetv2.exe
```

or through CTest (`ctest -R model_`). Both are registered as tests and return
**77** when the artifact is missing, which CTest reports as skipped, so a
checkout without the exported data still has a green test run.

Arguments (both runners): `model_resnet18|model_mobilenetv2 [artifact-dir]
[--atol X] [--rtol Y] [--f16]`.

`--f16` runs the graph with f16 activations and weights: the artifact stays f32
(its `ref.*` tensors are the PyTorch checkpoints) and the runner converts the
tensors the graph consumes, so the comparison still measures f16 against the
full-precision reference. It also swaps in a wider default tolerance
(ResNet-18 `atol 1.5e-1 / rtol 3e-2`, MobileNetV2 `atol 5e-1 / rtol 5e-2`),
because f16 rounds at every layer and the stack accumulates it — pass
`--atol/--rtol` to tighten or loosen it. Both dtypes are registered with CTest
(`model_resnet18`, `model_resnet18_f16`, and the `model_mobilenetv2*` pair).

The untimed verification pass prints the per-checkpoint rows. The timed pass
then prints `forward: ... ms` and a profile (`common/model_prof.hpp`): wall clock
**per layer** (the checkpoint names, so a slow one is named the way a failure
would be) and **per operator**, with the convolution rows split by route
(`conv2d/wino` vs `conv2d/im2col`) so the two can be priced against each other.
Both tables are off during the untimed warm-up, and the layer table's
`(other)` row is what the layers do not explain — the per-checkpoint comparison
and the frees. The final summary line closes the report.

## What is compared

| model | checkpoints |
| --- | --- |
| ResNet-18 | `relu` (`conv1`+`bn1`+`relu` folded into one layer `conv1_bn1_relu`), `maxpool`, `layer{1..4}.{0,1}`, `avgpool`, `logits` (the exporter also records `conv1`/`bn1` for an unfused graph) |
| MobileNetV2 | `features.0`, `features.1`..`features.17` (one per inverted-residual block), `features.18`, `logits` |

The tolerance is the usual scaled one, element by element:

```
|actual - expected| <= atol + rtol * |expected|
```

Each row prints `max|d|`, the same error relative to that tensor's peak
magnitude, and how many elements fell outside. Defaults are `atol = rtol =
1e-3`.

Measured on this machine (MSVC Release, `/arch:AVX2`), the worst checkpoint is
`1.4e-5` absolute for ResNet-18 (`layer4.1`) and `4.8e-5` for MobileNetV2
(`features.18`), with relative errors below `1e-5` — pure f32 accumulation-order
difference against PyTorch. A real bug lands orders of magnitude above the
default (a misplaced expansion ratio in an early block was `1e+2`), so the
tolerance is loose enough to survive a different SIMD path and still catch
anything structural.

## Layout notes

The artifacts record PyTorch's NCHW order. The runners convert the input to NHWC
once per forward (`model::to_channel_last`) and run the graph there; each
checkpoint is reordered back to NCHW for comparison.

- **Global average pooling** is the pooling operator's `global` mode
  (`attrs.global`, the `AdaptiveAvgPool2d(1)` / `GlobalAveragePool` form): the
  window is the whole plane and every spatial axis of the output is 1, so the
  kernel scans each channel plane instead of walking a window.

Pooling takes NHWC directly, so `max_pool()` in `common/net_ops.hpp` hands the
tensor through. The depthwise stage needs the exported `[C, 1, 3, 3]` weight in
HWCM [KH, KW, C], which `depthwise_conv()` reorders once at load time.

Convolutions take the Winograd route where `winograd_applicable` says it pays —
3×3, stride 1, at least 32 input channels and a 7×7 plane — with the weight
transformed (`common/net_ops.hpp`'s `winograd_weight`) and cached on first use;
everything else stays on im2col. Both runners do one untimed pass first, so the
weight transform and the first-touch allocation costs are paid before the clock
starts and the reported `forward` is the steady state.

BatchNorm statistics are folded from the exported `running_mean` /
`running_var`, so the networks run in eval mode exactly as exported.

## The LLM demo (`tests/models/llm/`)

The one runner here that is not a torchvision replay. `qwen2_model.cpp` builds
a Qwen2/Qwen2.5 decoder out of the operator set — q4_1 projections and a
q4_1 embedding table (rows decoded by the demo), a dense q8 KV cache, f32 or
f16 activations — from fake weights, so it needs no exported artifact.
Attention goes through `causal_attention`. `--selftest` replays the prompt one
token at a time and compares that against the prefill, which is what CTest runs
as `llm_qwen2_selftest`; `--bench` measures prefill at 64..512 rows and one
decoded token, and `--backend cuda` runs the same graph on the device (f16
only, the q4_1 route there is w4a16).

```bash
cmake --build build --config Release --target nnops_qwen2_llm
./build/tests/models/llm/Release/nnops_qwen2_llm.exe --preset qwen2.5-0.5b     --dtype f16 --bench --threads 6
```

The numbers, the phase breakdown and the CUDA comparison live in
`tests/models/llm/README.md`.

## Adding a model

1. Add a builder + checkpoint list to `MODELS` in
   `export/export_model.py` (the checkpoint list names the modules whose
   outputs the C++ runner will also produce).
2. Add the runner to `MODEL_SOURCES` in `CMakeLists.txt`, rewriting the graph
   with the helpers in `common/net_ops.hpp` and calling
   `check.compare("ref-name", ...)` at each checkpoint.
3. Export, build, run. A missing weight name aborts with the tensor name —
   that is the signal that the Python and C++ descriptions drifted apart.
