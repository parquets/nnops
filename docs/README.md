# Operator reference — convolution, GEMM/linear, attention

This is the detailed API reference for the three operator families that carry
most of an inference graph's compute. Every operator's authoritative contract is
its header under `include/nnops/ops/`; this document pulls those contracts
together, with the shapes, attributes, routes and cross-op rules in one place.

Scope:

| Family | Headers |
|---|---|
| Convolution | `conv1d.hpp`, `conv2d.hpp`, `conv3d.hpp`, `depthwise_conv.hpp`, `transpose_conv2d.hpp`, `transpose_conv3d.hpp`, `depthwise_transpose_conv.hpp` |
| GEMM / linear | `matmul.hpp`, `linear.hpp`, `quant_linear.hpp` |
| Attention | `attention.hpp`, `attention_common.hpp`, `multi_latent_attention.hpp`, `linear_attention.hpp`, `rope.hpp`, `softmax.hpp` |

For the project overview, build options and the full operator list see
[../README.md](../README.md).

---

## Contents

1. [Common contract](#1-common-contract)
2. [Convolution](#2-convolution)
3. [MatMul and linear](#3-matmul-and-linear)
4. [Attention](#4-attention)
5. [Backend and dtype coverage](#5-backend-and-dtype-coverage)
6. [Fusion seams](#6-fusion-seams)

---

## 1. Common contract

### 1.1 The three-part operator API

Every operator family follows the same shape:

| Function | Purpose |
|---|---|
| `<op>(attrs, out, ins..., ctx)` | Execute. Returns a `Status`; a rejected call writes nothing. |
| `<op>_output_desc(attrs, <input descs>, out)` | Shape inference from descriptors only — no data, no allocation. |
| `<op>_prepack_weight_desc(...)` / `<op>_prepack_weight(...)` | Optional weight prepack: what to allocate, then fill the caller's buffer. |

Operators that take named instead of positional inputs (`attention`,
`causal_attention`, `multi_latent_attention`, `linear_attention`, `rope`) also
expose `<op>_descs(inputs)` returning the matching `TensorDesc` bundle, so the
execute and shape-inference paths cannot drift apart.

Optional inputs are *named and default to empty*: an omitted tensor is a default
`TensorView`, never a positional hole. Bias, masks, scales, `past_key` and the
other optional slots are all of this form.

### 1.2 Views, layouts and pitch

`TensorView` is non-owning: a `dtype`, a `TensorLayout`, an inline shape, a
non-owning data pointer, a `QuantParams`, and a byte **pitch** between rows.

- Spatial activations are **channel-last only**: `NHWC` (`[N, H, W, C]`) and
  `NDHWC` (`[N, D, H, W, C]`). The dims are the *storage* order — there is no
  `width()`/`height()`/`channels()` accessor, and an axis index is a storage
  position.
- `Dense` is plain row-major by the logical dims. GEMM operands, scratch and
  artifact buffers use it.
- A pitch larger than the dense row is first-class: padded/aligned rows are
  supported and appear throughout the CPU routes.
- Weight layouts are fixed by the operator: `HWIO` (or `OIHW` for a 2-D conv
  filter, which `conv2d_prepack_weight` accepts and transforms into the same
  blob), `DHWIO`, `HWCM`, or the opaque `Packed*` tags produced by prepack. A
  packed tag is never accepted as an activation, and a packed blob is refused by
  any call it was not packed for.

### 1.3 Execution context

`ComputeContext` carries every backend handle:

| Field | Meaning |
|---|---|
| `backend` | `Backend::CPU` (default), `CUDA`, `Vulkan`, `Metal`, `Hexagon`. A backend with no kernel returns `Status::unsupported`. |
| `cpu` | The injected `parallel_for` (plus the optional capped `parallel_for_threads`), worker count, thread id and distinct slot count. With none installed, operators run serially. |
| `scratch` | Optional caller `ScratchAllocator` (64-byte aligned, thread-safe). None falls back to aligned new/delete. There is no workspace size to compute. |
| `cuda_scratch` | Optional caller `CudaScratchAllocator` for CUDA device scratch (stream-ordered, 256-byte aligned). None uses nnops' private stream-ordered workspace pool; graph capture requires an arena. |
| `cuda_stream` | Opaque `cudaStream_t`. |
| `cuda_validate_indices` | Default `true`: CUDA Gather/Scatter run a device index-range pre-pass and synchronize to return `invalid_argument` on an out-of-range index. `false` (or a capturing stream) skips the host round trip and takes the kernels' bounds-safe clamp. |
| Vulkan / Metal / Hexagon | Backend handles: Vulkan command buffer, device, descriptor pool and `VkBuffer` list; `MTLBuffer` list; Hexagon session pointer and `HexagonBuffer` list (inputs first, output last). |

Operators never allocate their outputs and never own a thread pool.

### 1.4 Epilogue and accumulation

`Epilogue` is applied during output write-back on Conv/MatMul/Linear, the
depthwise routes and every Norm type (BatchNorm, LayerNorm, RMSNorm, GroupNorm,
InstanceNorm,
L2Norm; CPU and CUDA share the same semantics):

```
y = quantize(activate(clamp(qdq(x), min_clip, max_clip)))
```

with `EpilogueActivateType` covering None, Relu, Gelu (tanh approximation),
Sigmoid, Tanh, LeakyRelu, Silu, HardSwish, Elu, Relu6 and GeluExact. The clamp
bounds are part of the contract for every operator — a pure Clip is
`Epilogue{min_clip, max_clip}`. For Norm the epilogue runs after the
normalization, modulation and gate, and before `add_to`; a quantized-input Norm
applies it in f32 before the output store or requantize.

The optional quantization stage (`EpilogueQuantType::Requantize` /
`Dequantize`, per output row) is read by the quantized int8 output passes and by
Norm (the CUDA conv/transpose routes also stage it through `epi_quant.h`): a
QDQ graph can carry `(scale, zero_point)` in the attributes instead of on the
tensor. The per-row table is `quant_scales` / `quant_zero_points` with
`quant_param_count` entries; count 0 or 1 is per-tensor. Norm indexes that table
by output channel for BatchNorm, GroupNorm and InstanceNorm, by position within the normalized
row for LayerNorm / RMSNorm / L2Norm, and by last-dimension position for
non-spatial BatchNorm.

A QDQ graph's QuantizeLinear→DequantizeLinear pair folds into the same
write-back: `qdq_scale` / `qdq_zero_point` / `qdq_min` / `qdq_max` carry the
round trip, which runs *before* the clip and the activation. The CPU attaches it
to every epilogue route (fp and quantized); the CUDA routes apply the identical
stage (a fused fma into the quantize grid, a nearest-even round, the storage
clamp, then back out), including the dequantize→epilogue→requantize write-back
an integer destination takes when the epilogue needs a float or the bias is
f32.

Accumulation into an existing destination has two spellings:

| Attribute | Semantics |
|---|---|
| `add_to = true` | `y = epilogue(op) + residual` — writes into the existing output buffer. |
| `add_to = true, residual_pre_activation = true` | `y = epilogue(op + residual)` — the residual joins the sum the clamp and activation see. This is the ResNet block's `relu(conv + shortcut)` order. |

`residual_pre_activation` is implemented by the fp CPU routes and by the
quantized CPU routes that dequantize before the epilogue (Linear's int8 and
block-packed routes, MatMul's dequantizing output, Conv2D's dynamic-quant
Winograd and depthwise store into an fp destination); `depthwise_conv` also
honours it on CUDA. On CUDA the other conv/GEMM routes refuse it, and a route
that requantizes straight from the integer accumulate cannot fold an fp residual
on the right side, so it refuses — the refusals are listed per operator below.
`conv1d` and `conv3d` have no such attribute.

MatMul has no `add_to`; it spells the residual with `beta = 1` and/or
`residual_pre_activation = true`.

### 1.5 Quantization parameters

`QuantParams` lives on the `TensorView` and is non-owning:

```
float_val = (int_val - zero_point) * scale
int_val   = clamp(round(float_val / scale) + zero_point, type_min, type_max)
```

| Granularity | Meaning |
|---|---|
| `PerTensor` | one `(scale, zero_point)` for the tensor; also the fallback when no buffer is set. |
| `PerToken` | one pair per row (the innermost row of `[..., H]`) — dynamic per-token activations. |
| `PerChannel` | one pair per channel along the operator's channel axis — weights. |

Integer routes dispatch on the operator's **dtype pair**, never on a separate
"quantized operator" type: an `s8` weight selects the quantized route (see the
`is_quantized_*()` predicates), and the activation dtype selects the sub-route.
A floating-point activation carrying active `QuantParams` against an `s8` weight
is the *offline-quantized-activation* route (`is_fp_quant_matmul()`): the kernel
quantizes the activation on the fly, runs the integer GEMM, and dequantizes back.

### 1.6 Prepack

Prepack is caller-driven because the caller owns the buffer:

1. `<op>_prepack_weight_desc(attrs, weight, ..., ctx)` describes the blob (or
   returns `unsupported` when this weight/route has no packed form).
2. `<op>_prepack_weight(attrs, weight, dst, ctx)` fills it from the raw weight.

A blob is opaque, immutable, and tied to the geometry it was packed for — the
compute call refuses a blob whose K/N no longer matches. Packing at load time is
what removes the per-call RHS pack; it also means `alpha` (which otherwise rides
the RHS pack) must be 1 on a prepacked fp or block-packed GEMM (the s8 blobs
ignore `alpha`).

### 1.7 Error handling

Every call validates its whole contract at the top: tensor count, rank, dtype,
layout, attributes, quant parameters, view/descriptor agreement and backend
availability. There is no half-validated call. The result is a `Status`
(`ok`, `invalid_argument`, `unsupported`, `not_initialized` — a prerequisite is
absent, including an uninitialized or unavailable CUDA runtime/device,
`out_of_memory`, `internal`, `device_error` — a CUDA runtime or launch failure
that is not one of the other codes); a rejected call writes nothing, so the
caller can fix the call and retry.

---

## 2. Convolution

### 2.1 At a glance

| Operator | Activation | Weight | Output | Bias |
|---|---|---|---|---|
| `conv1d` | `[N, L, IC]` NWC | `[K, IC/G, OC]` HWIO | `[N, OL, OC]` | `[OC]` |
| `conv2d` | `[N, IH, IW, IC]` NHWC | `[KH, KW, IC/G, OC]` HWIO | `[N, OH, OW, OC]` | `[OC]` |
| `conv3d` | `[N, ID, IH, IW, IC]` NDHWC | `[KD, KH, KW, IC/G, OC]` DHWIO | `[N, OD, OH, OW, OC]` | `[OC]` |
| `depthwise_conv` | rank 4 or 5, channel-last | `[KH][KW][C]` (2D) / `[KD][KH][KW][C]` (3D), HWCM | same rank | `[C]` |
| `transpose_conv2d` | `[N, IH, IW, IC]` NHWC | `[IC, OC/G, KH, KW]` | `[N, OH, OW, OC]` | `[OC]` |
| `transpose_conv3d` | `[N, ID, IH, IW, IC]` NDHWC | `[IC, OC/G, KD, KH, KW]` | `[N, OD, OH, OW, OC]` | `[OC]` |
| `depthwise_transpose_conv2d` | `[N, IH, IW, C]` NHWC | `[KH][KW][C]` or `[C][1][KH][KW]` | `[N, OH, OW, C]` | `[C]` |

Dtype summary:

| Operator | Floating point | Quantized |
|---|---|---|
| `conv1d`, `conv2d` | `f32` / `f16` | `s8` weight × `u8`/`s8`/`f16`/`f32` activation → fp or `s8`/`u8` |
| `conv3d` | `f32` / `f16` | `s8` weight × same activation menu → fp or `s8`/`u8` |
| `depthwise_conv` | `f32` / `f16` | `s8` weight, `s8`/`u8`/fp activation |
| `transpose_conv2d`, `depthwise_transpose_conv2d` | `f32` / `f16` | `s8` weight × same activation menu |
| `transpose_conv3d` | `f32` / `f16` | none |

`bf16` rides the fp routes where the backend carries it: on AArch64 across the
GEMM/conv/attention/norm routes, and on CUDA through dedicated bf16 16-bit
GEMM tiles and bf16 device paths (the validity gate is per backend, so a CUDA
build on x86-64 still refuses bf16 on `Backend::CPU`).

### 2.2 Shape formulas

Regular convolution (each spatial axis independently):

```
O = floor((I + 2·P - D·(K - 1) - 1) / S) + 1
```

`auto_pad` resolves the leading padding before the kernel sees it:

| `auto_pad` | Leading padding |
|---|---|
| `NOTSET` | the explicit `padding` array |
| `SAME_UPPER` | total `max(0, (ceil(I/S) - 1)·S + D·(K-1) + 1 - I)`, the extra one on the trailing edge |
| `SAME_LOWER` | the same total, the extra one on the leading edge |
| `VALID` | 0 |

Transposed convolution:

```
O = (I - 1)·S - 2·P + D·(K - 1) + output_padding + 1
```

`output_padding` (each `< stride`, per axis) disambiguates the output size when
`stride > 1`; it adds to the trailing edge only.

### 2.3 Conv2D

```cpp
Status conv2d_output_desc(const Conv2DAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& weight, const TensorDesc& bias, TensorDesc& out);

Status conv2d(const Conv2DAttributes& attrs, TensorView& out, TensorView input,
              TensorView weight, TensorView bias, const ComputeContext& ctx = {});

Status conv2d_prepack_weight_desc(const Conv2DAttributes& attrs, const TensorView& weight,
                                  std::optional<TensorDesc> activation,
                                  const ComputeContext& ctx, TensorDesc& out);

Status conv2d_prepack_weight(const Conv2DAttributes& attrs, const TensorView& weight,
                             TensorView& dst, const ComputeContext& ctx);
```

#### Attributes

| Field | Meaning |
|---|---|
| `kernel_size`, `stride`, `dilation`, `padding` | `std::array<int64_t,2>`, `{H, W}`. |
| `padding_begin`, `padding_end` | Explicit ONNX `pads` split by end; setting any entry switches to this form. ImplicitGemm and Depthwise support it; Winograd (symmetric-pad only) refuses it. |
| `groups` | Grouped convolution; `IC` and `OC` must divide by it. |
| `auto_pad` | `NOTSET`, `SAME_UPPER`, `SAME_LOWER`, `VALID`. |
| `epilogue` | Fused activation / clip / requantize. |
| `add_to` | Residual accumulate. |
| `residual_pre_activation` | `epilogue(conv + residual)` order. |
| `algorithm` | `ImplicitGemm` (default), `Winograd`, `Depthwise`. |
| `winograd_order` | `Recommend` (default), `F23`, `F43`. Baked into the U blob. |
| `winograd_dynamic_quant` | Opt-in s8-activation Winograd (F(2,3) only). |
| `output_dtype` | Quantized-route destination: `f32` (default), `f16`, `s8`, `u8`. |
| `act_quant_dtype` | Integer storage an fp activation is quantized to in-kernel: `s8` (default) or `u8`. |

#### Routes

| `algorithm` | Valid when | Weight | Backend |
|---|---|---|---|
| `ImplicitGemm` | any geometry | raw HWIO (or OIHW for prepack), or `PackedHWIO` / `PackedHWIOSme` (`PackedHWIOCuda` for the quantized CUDA route) | CPU, CUDA |
| `Winograd` | k3s1, any dilation, symmetric pad | the transform-domain **U** from `conv2d_prepack_weight`: fp for the fp route, s8 for the dynamic-quant route | CPU only |
| `Depthwise` | `groups == OC == IC/G == 1` | raw `[KH][KW][1][OC]` | CPU, CUDA |

The route is explicit: the caller names it and `validate()` refuses a weight
that does not belong to it. There is no silent rerouting. Shape inference is
route-independent — `conv2d_output_desc` always reads the **raw** weight, so pass
U only to `conv2d()`.

#### Winograd policy

Winograd is not always faster; the transforms cost a fixed amount per tile per
channel. The library exposes its recommendation as a pure decision, not a gate:

| Helper | Question |
|---|---|
| `winograd_applicable(attrs, ic_per_group, ih, iw)` | k3s1, symmetric pad, `ic_per_group >= 32`, per-phase plane `>= 7×7` (for a dilated kernel the floor applies to the decimated subgrid `ceil(I/d)`). |
| `winograd_dynamic_quant_applicable(attrs, ic_per_group, oc_per_group, ih, iw, num_workers)` | The dynamic-quant route's fence, priced against the int8 implicit GEMM. |
| `wino_pick_order(out_h, out_w, num_workers)` | Which order `Recommend` resolves to (`F43` from 28×28 up, or 14×14 on ≤ 4 workers; an unknown extent is `-1` and resolves to `F23`). |
| `depthwise_applicable(attrs, weight)` | Whether the weight has the depthwise geometry. |
| `conv2d_recommend(attrs, input, weight, ctx)` | The recommended `ConvAlgorithm`, without mutating `attrs`. |
| `conv2d_recommend_attrs(attrs, input, weight, ctx)` | The same recommendation applied in place; also owns the `winograd_dynamic_quant` pair so the attributes stay valid. |

The order is observable in the U descriptor's leading dimension: 16 for F(2,3),
36 for F(4,3). The prepack query cannot disagree with the fill.

#### Winograd's dynamically quantized activation

`winograd_dynamic_quant = true` (with `algorithm == Winograd`) selects the s8
activation route:

- The prepack dequantizes the filter if needed, transforms it in f32, and
  requantizes it per (position, output channel) to s8, so the U blob is a
  quarter of the f32 one.
- Compute fuses each tile position's absmax into the input transform, quantizes
  V to s8 per row, runs the int8 MMA, and dequantizes before the output
  transform.
- The activation must be `f32`/`f16` and the output follows the activation's
  dtype: the fp epilogue, bias and residual forms apply.
- Refused for a pre-quantized activation and for an `s8`/`u8` destination.
- **F(2,3) only**. F(4,3) is refused: its output combines 36 positions, so
  per-position quantization noise stands out more than the extra multiply
  saving repays.

#### Prepack and the quantized route

- `ImplicitGemm` prepack: the filter as k-major `PackedHWIO` panels over the
  whole k dimension (or `PackedHWIOSme` on an AArch64 SME machine). The
  tiny-weight stem geometry — a square 3×3/5×5/7×7 over at most four channels
  — answers `unsupported` on non-SME builds, because the direct plane kernel
  reads the raw weight in place. On CUDA the fp route has no blob (raw weight
  only); the quantized CUDA route packs into `PackedHWIOCuda`.
- `Winograd` prepack: the transform-domain U. `activation` in the query is
  optional and read only to pick the order under `WinogradOrder::Recommend`; the
  query reads metadata only. An extent unknown at prepack time is `-1` in its
  dimension (an absent activation is both unknown), and either unknown half
  resolves to the safe F(2,3).
- `Depthwise`: `unsupported` — the channel-lane kernel reads the raw weight.

Quantized route (`is_quantized_conv2d(weight.dtype)`):

- `s8` weight with PerChannel `QuantParams`, against a `u8`/`s8`/`f16`/`f32`
  activation with PerTensor `QuantParams`.
- `output_dtype = f32` / `f16` dequantizes the int32 accumulate. With an fp
  activation the output follows the activation's dtype and `output_dtype` is
  ignored; the two must be one float type.
- `output_dtype = s8` / `u8` requantizes with the output's `QuantParams`
  (scale `s_w·s_x/out_scale`, rounded to nearest even, clamped). The bias is
  **int32** (the raw accumulate, added before the activation, never scaled)
  for a plain epilogue; when the epilogue needs a float (a round trip, a clip
  bound, an activation other than Relu) the bias may be f32 as well.
- The bias on an fp destination is `[OC]` in the output's fp dtype.
- `add_to` is supported; `residual_pre_activation` is refused on the plain
  quantized GEMM (and on CUDA), while the fp CPU routes, Winograd's
  dynamically quantized route (it dequantizes before the epilogue, so it
  follows the fp rules) and the depthwise store into an fp destination
  implement it. `s32` output is refused — the raw MatMulInteger destination
  exists on MatMul, not on Conv2D.

### 2.4 Conv1D

```cpp
Status conv1d_output_desc(const Conv1DAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& weight, const TensorDesc& bias, TensorDesc& out);
Status conv1d(const Conv1DAttributes& attrs, TensorView& out, TensorView input,
              TensorView weight, TensorView bias, const ComputeContext& ctx = {});
```

1D is Conv2D with a 1-wide second spatial axis, and that is exactly how it runs:
the activation is lifted from `[N, L, C]` to `[N, 1, L, C]` and the Conv2D
implicit-GEMM kernel is called with a `{1, K}` kernel. The lift keeps the
caller's pitch and layout.

- Attributes: scalar `kernel_size`, `stride`, `dilation`, `padding`, plus
  `padding_begin` / `padding_end`, `groups`, `auto_pad`, `epilogue`, `add_to`,
  and the same `output_dtype` / `act_quant_dtype` quantized-route fields as
  Conv2D. There is no `residual_pre_activation` attribute. On an `s8`/`u8`
  destination only Relu applies to the int32 accumulate before the requant;
  the clip range and the other activations are fp-epilogue only and are
  ignored there.
- Reused from Conv2D: the im2col/GEMM tiling, the int8 route, and the fp
  depthwise hand-off (a group of one input and one output channel runs the
  depthwise kernels on the raw weight; int8 stays on the implicit-GEMM route).
- **Not offered**: Winograd (its square tile has no 1-wide analogue) and
  prepacked weights (the weight already is the `[OC][IC/G·K]` matrix the GEMM
  reads). There is no prepack query.
- Parallelism: the 2D plan splits over (batch, group, output-row chunk,
  weight chunk), and a 1D tensor has one output row. When the plan
  under-subscribes the pool, the CPU driver splits the L axis into contiguous
  chunks, each calling the same kernel on a sub-view. The chunks write disjoint
  output positions and read the same weight, so the split is bit-exact.

### 2.5 Conv3D

```cpp
Status conv3d_output_desc(const Conv3DAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& weight, const TensorDesc& bias, TensorDesc& out);
Status conv3d(const Conv3DAttributes& attrs, TensorView& out, TensorView input,
              TensorView weight, TensorView bias, const ComputeContext& ctx = {});
Status conv3d_prepack_weight_desc(const Conv3DAttributes& attrs, const TensorView& weight,
                                  const ComputeContext& ctx, TensorDesc& out);
Status conv3d_prepack_weight(const Conv3DAttributes& attrs, const TensorView& weight,
                             TensorView& dst, const ComputeContext& ctx);
```

Weight is `DHWIO` — TensorFlow's conv3d order `[KD][KH][KW][IC/G][OC]`, the
output channel contiguous. That is already the GEMM's B matrix in place
(element `(tap, ic, oc)` at `(tap·IC/G + ic)·OC + oc`), so the raw filter is a
pitched view and the prepack only removes the pack MatMul would otherwise
repeat.

Routes:

| `algorithm` | Valid when | Weight |
|---|---|---|
| `ImplicitGemm` (default) | any geometry | raw DHWIO, or `PackedDHWIO` / `PackedDHWIOSme` |
| `Depthwise` | `groups == OC == IC/G == 1` | raw `[KD][KH][KW][C]` |

`conv3d_recommend(attrs, weight)` chooses Depthwise for the depthwise geometry,
else ImplicitGemm.

Quantized route: the same `output_dtype` / `act_quant_dtype` fields and
semantics as Conv2D, with one difference — **`add_to` is refused** on the
integer path (there is no residual fold). Conv3D has no
`residual_pre_activation` attribute, and its Depthwise route reads fp weights
only. Prepack is CPU-only (`PackedDHWIO` / `PackedDHWIOSme`; Depthwise answers
`unsupported`). The s8 prepack blob is each group's dense k-major matrix,
because MatMul's segmented s8 panels fold one activation convention's shift
into the blob. Like Conv2D it also accepts explicit `padding_begin` /
`padding_end`.

### 2.6 DepthwiseConv

```cpp
Status depthwise_conv_output_desc(const DepthwiseConvAttributes& attrs,
                                  const TensorDesc& input, const TensorDesc& weight,
                                  const TensorDesc& bias, TensorDesc& out);
Status depthwise_conv(const DepthwiseConvAttributes& attrs, TensorView& out,
                      TensorView input, TensorView weight, TensorView bias,
                      const ComputeContext& ctx = {});
```

One weight per input channel, no cross-channel mixing; the output has the input's
channel count and layout. The spatial rank follows the input rank: rank 4 is 2D,
rank 5 is 3D.

- Weight is `HWCM`: `[KH][KW][C]` for 2D, `[KD][KH][KW][C]` for 3D — every tap is
  a contiguous run of C channels, which the channel-lane kernel loads as one
  vector.
- Attributes carry `kernel_size` / `stride` / `dilation` / `padding` as size-3
  arrays `[KD, KH, KW]`. For a rank-4 (2D) input `KD` must be 1 and `PD` 0
  (otherwise `invalid_argument`); the D stride/dilation entries are not read,
  plus `epilogue`, `add_to` and `residual_pre_activation`.
- Quantized route: `s8` or `u8` weight with PerChannel params against an
  `s8`/`u8`/fp activation with PerTensor params; fp or `s8`/`u8` destination.
  The quantized bias is f32 on an integer destination and the destination's fp
  type on an fp one.
- `residual_pre_activation` folds the destination's old contents into the sum
  before the clamp and activation on every CPU route and on the CUDA fp
  kernel; the CUDA quantized twin refuses `add_to` (and has no pre-activation
  order).

### 2.7 Transposed convolutions

**TransposeConv2D** — the backward of a regular convolution:

```cpp
Status transpose_conv2d_output_desc(const TransposeConv2DAttributes& attrs,
                                    const TensorDesc& input, const TensorDesc& weight,
                                    const TensorDesc& bias, TensorDesc& out);
Status transpose_conv2d(const TransposeConv2DAttributes& attrs, TensorView& out,
                        TensorView input, TensorView weight, TensorView bias,
                        const ComputeContext& ctx = {});
```

- Weight `[IC, OC/G, KH, KW]`; activation and output NHWC; `padding` is
  *subtracted* from the output (the opposite of regular conv) and
  `output_padding` disambiguates the size. Explicit asymmetric padding is
  refused; only the symmetric form is implemented.
- Routes: `ColGemm` (default, any geometry) and `Depthwise`
  (`groups == IC == OC`, raw `[C][1][KH][KW]` weight, fp only — the quantized
  route stays on ColGemm).
- `transpose_conv2d_recommend` / `depthwise_applicable` mirror Conv2D's policy
  helpers.
- Quantized route: `s8` weight; **`add_to` is refused**, so
  `residual_pre_activation` is too. The fp routes implement the pre-activation
  order on both backends.

**TransposeConv3D** — the 3-D form in ONNX's ConvTranspose convention:

- Weight `[IC, OC/G, KD, KH, KW]`; activation and output NDHWC.
- `f32`/`f16` only — there is no quantized 3-D route, and both kernels refuse
  any other dtype (bf16 passes the dtype gate but the kernel answers
  `unsupported`); the operator is also refused on any other layout.
- Grouped, dilated and strided, with `output_padding`, `add_to` and
  `residual_pre_activation` (both fp, CPU and CUDA).

**DepthwiseTransposeConv2D** — per-channel transposed convolution:

- Weight `[KH][KW][C]` (`HWCM`, TensorFlow's depthwise order with the
  multiplier dropped), or the `[C, 1, KH, KW]` form a grouped TransposeConv2D
  carries (fp only; the entry repacks it — the int8 route reads its scales off
  the per-channel weight in place).
- Bias `[C]`; output `[N, OH, OW, C]` with
  `OH = (IH - 1)·SH - 2·PH + DH·(KH - 1) + OP_h + 1` and likewise for W.
- Quantized route: `s8` weight with per-channel params, activation and output
  per-tensor; **`add_to` is refused**. The fp routes implement
  `residual_pre_activation` on CPU and CUDA.
- The CPU driver hoists the stride-residue facts out of the pixel loop — the
  `(kh, ih)` row pairs for one output row and the `(kw, shift)` column pairs for
  one residue class — then runs a boundary-free vector loop over the class steps.

### 2.8 Which convolution route supports what

| Capability | conv1d | conv2d | conv3d | depthwise_conv | transpose_* |
|---|---|---|---|---|---|
| `add_to` | ✅ | ✅ | ✅ (fp; refused on int8) | ✅ (CUDA int8 refuses) | ✅ (refused on int8) |
| `residual_pre_activation` | ❌ (no attribute) | ✅ (CPU fp routes, dynamic-quant Winograd, depthwise→fp; refused on plain int8 and CUDA) | ❌ (no attribute) | ✅ (CPU all routes; CUDA fp) | ✅ (fp CPU/CUDA; refused on int8) |
| Winograd | ❌ | ✅ (k3s1, any dilation, symmetric pad, prepacked U) | ❌ | ❌ | ❌ |
| Prepack | ❌ | ✅ (CPU; CUDA int8 only) | ✅ (CPU only) | ❌ | ❌ |
| int8 route | ✅ | ✅ | ✅ | ✅ | ✅ (except 3D) |

---

## 3. MatMul and linear

### 3.1 MatMul

```cpp
Status matmul_output_desc(const MatMulAttributes& attrs, const TensorDesc& a,
                          const TensorDesc& b, const TensorDesc& bias, TensorDesc& out);
Status matmul(const MatMulAttributes& attrs, TensorView& out, TensorView a,
              TensorView b, TensorView bias, const ComputeContext& ctx = {});
Status matmul_prepack_weight_desc(const MatMulAttributes& attrs, const TensorView& weight,
                                  const ComputeContext& ctx, TensorDesc& out);
Status matmul_prepack_weight(const MatMulAttributes& attrs, const TensorView& weight,
                             TensorView& dst, const ComputeContext& ctx);
```

Semantics:

```
C = epilogue(alpha · (A × B) + bias + beta · C_old)
```

- `bias` is a per-column `[N]` tensor between the product and the activation;
  it is never scaled by `alpha`.
- N-D batched with NumPy-style broadcasting on the leading dims.
- `residual_pre_activation` folds old C into the sum the epilogue sees; it is
  the ResNet pre-activation order. Only an fp output is supported (a requantized
  residual would need its own add).

| Attribute | Meaning |
|---|---|
| `transpose_a`, `transpose_b` | Operand transposes. |
| `alpha` | Scale for `A×B` only. Folded into the RHS pack on fp routes; **ignored on integer routes**, since requantization belongs in the output `QuantParams`. |
| `beta` | Scale for old C; 0 overwrites, 1 accumulates. |
| `residual_pre_activation` | Use the `beta = 1` order before the epilogue on every CPU route, the integer GEMM included when the output is f32/f16; `beta` is then unused. Integral outputs (s32/s8/u8) and CUDA refuse it. |
| `output_dtype` | Integer-path destination: `s32` (default, MatMulInteger semantics), `s8`/`u8` (requantize with the output's `QuantParams`), `f32`/`f16` (dequantize). Ignored for fp × fp. |
| `act_quant_dtype` | Integer storage for on-the-fly activation quantization (`f32`/`f16` × `s8` with active `QuantParams`): `s8` or `u8`. |
| `epilogue` | Fused activation / clip / requantize. |

Dtype routes:

| A | B | Output |
|---|---|---|
| `f32` / `f16` | `f32` / `f16` | A's dtype (block weights Q4_0/Q4_1/Q8_0 decode into the same routes; a f32 activation against a block weight stays on the CPU) |
| `bf16` | `bf16` | aarch64 float routes; CUDA bf16 GEMM tiles and device paths |
| `s8` / `u8` | `s8` | `s32` / `s8` / `u8` / `f32` / `f16` per `output_dtype` |
| `f32` / `f16` with active `QuantParams` | `s8` | A's dtype (quantize-activation, dequantize-output) |
| `f16` / `bf16` (CUDA) | block-packed q4_0/q4_1/q8_0 | w4a16: B decode fused into the panel fill (f32 activation is refused) |

Helpers: `is_int8_matmul(a, b)` and `is_fp_quant_matmul(a, b, a_qp)` are the
operator's and the backend's shared definition of the two integer routes.

Prepack:

- **CPU** supports f32, f16, s8 and (with `transpose_b`, N a multiple of 8 and
  K a multiple of 32) the block-packed q4_0/q4_1 weights; **CUDA** supports a
  rank-2 s8 B only (`PackedBCudaQuant`: the k-contiguous copy, its column sums
  and the per-channel arrays, packed once at plan time). Any other weight
  answers `unsupported`.
- A dense **f32/f16** weight takes segmented `PackedB` panels: a float blob is
  cut into k segments of a divisor of K (largest divisor at most 128, at least
  32; otherwise the whole K), and the plan pins kc to one segment. On an
  AArch64 SME machine a dense f32/f16 weight takes `PackedBSme` instead (the
  ZA kernels' whole-K layout). Because the pack runs once at load time,
  `alpha` must be 1.
- The segmented **s8** blob has its panel correction block read at the call's
  kc, so the plan pins kc to one segment (`seg = min(K, 512)`); only an `s8`
  activation can read it. On SME, an `s8` weight prepacked for an integral
  destination takes the ZA blob instead: raw B, whole K, `s8` and `u8`
  activations both (an fp output decodes it once).
- The **q4_0/q4_1** prepack blob is the compact decode blob: the same 4-bit
  size as the raw stream, nibble-transposed per 8-column group so the
  single-row kernel unpacks a group straight into its int8 dot vector. The
  query requires `transpose_b`, N % 8 == 0 and K % 32 == 0.
- A packed B carries N but no K: the check takes K from A, and the backend's
  numel check catches a blob packed against another K.

### 3.2 Linear

```cpp
Status linear_output_desc(const LinearAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& weight, const TensorDesc& bias, TensorDesc& out);
Status linear(const LinearAttributes& attrs, TensorView& out, TensorView input,
              TensorView weight, TensorView bias, const ComputeContext& ctx = {});
Status linear_prepack_weight_desc(const LinearAttributes& attrs, const TensorView& weight,
                                  const ComputeContext& ctx, TensorDesc& out);
Status linear_prepack_weight(const LinearAttributes& attrs, const TensorView& weight,
                             TensorView& dst, const ComputeContext& ctx);
```

`output = input × weightᵀ + bias`: the weight is `[N, K]`, the input `[..., K]`,
the output `[..., N]`, leading dims preserved. It is MatMul with `transpose_b`.

| Field | Meaning |
|---|---|
| `epilogue` | Fused activation / clip. |
| `add_to` | Residual accumulate. |
| `residual_pre_activation` | `epilogue(x·wᵀ + bias + residual)`; implemented on every CPU route — fp, block-packed and int8 (dequantizing fp output; an integral destination refuses, as on MatMul). The gated form and the CUDA kernel refuse it. |
| `output_dtype` | Quantized destination: `f32`/`f16` dequantize, `s32`/`s8`/`u8` stay integral. Ignored for fp operands. |
| `gated` + `gate_*` | SwiGLU / GeGLU form; see below. |

#### Gated form (SwiGLU / GeGLU)

With `gated = true` the weight is `[2N, K]` and the bias `[2N]`: rows `[0, N)`
are the gate, rows `[N, 2N)` the value, and the output is `[..., N]`:

```
y = epilogue( act(gate) · (value + gate_beta) )
```

with both halves clamped to `±gate_limit` when the limit is finite.
`gate_activation` is `Silu` (SwiGLU, default), `Gelu` (GeGLU), `Relu`, `Sigmoid`,
`Tanh` or `None`; `gate_alpha` applies to Silu only. Standard SwiGLU is
`alpha = 1, beta = 0, limit = +inf`; GPT-OSS uses 1.702 / 1.0 / 7.0. This is the
same combine the MoE operator applies inside an expert, so a dense FFN's
gate/up pair costs one GEMM and one output pass instead of a GEMM, a split and
two elementwise passes. The weight is a dense fp tensor matching the activation
dtype, or a block-packed q4_0/q4_1 weight decoded into an f16 activation (CPU;
CUDA also accepts q8_0).

#### Prepack

- **CPU** packs f32, f16, s8 and block-packed q4_0/q4_1 weights; **CUDA** packs
  a rank-2 s8 weight only (into `PackedBCudaQuant`, since Linear is MatMul with
  `transpose_b`). Every other weight — `u8` and q8_0 among them — has no packed
  form, and a non-CPU backend with such a dtype answers `unsupported` and reads
  the raw `[N, K]` weight in place.
- `f32`/`f16`: segmented `PackedB` panels (a divisor of K, at most 128 and at
  least 32, else whole-K), which removes the per-call RHS pack; the plan pins
  kc to one segment, and `alpha` must be 1 (Linear has no alpha). On an SME
  machine they take `PackedBSme` instead.
- `s8`: the same panels cut into k segments of at most 512 elements, read by an
  `s8` activation only. The buffer must carry the source weight's `QuantParams`.
  On SME, an `s8` weight prepacked for an integral `output_dtype` takes the
  `PackedBSme` ZA blob instead (an fp output decodes it once).
- `q4_0`/`q4_1`: the compact decode blob, available when N % 8 == 0 and
  K % 32 == 0.

### 3.3 QuantizeLinear / DequantizeLinear

```cpp
Status quantize_linear(const QuantLinearAttributes& attrs, TensorView& out, TensorView input,
                       TensorView scale, TensorView zero_point, const ComputeContext& ctx = {});
Status dequantize_linear(const QuantLinearAttributes& attrs, TensorView& out, TensorView input,
                         TensorView scale, TensorView zero_point, const ComputeContext& ctx = {});
```

```
QuantizeLinear:   y = clamp(round(x / scale) + zero_point, type_min, type_max)
DequantizeLinear: y = (x - zero_point) * scale
```

- Granularity is resolved from the scale shape and `axis` (ONNX conventions,
  `resolve_quant_granularity`): scalar scale → `PerTensor`; `axis < 0` →
  `PerToken` (one pair per innermost row); otherwise `PerChannel` along `axis`.
- `output_dtype` selects the integer type for QuantizeLinear (`s8`/`u8`) and the
  float type for DequantizeLinear (`f32`/`f16`; an integer value is read as
  `f32`).
- `scale` is f32 and `zero_point` is `s8`/`u8`.
- Layout-agnostic: the kernels treat the tensor as a flat row-major `numel()`
  array, so both operands must have compact rows (a padded pitch is refused
  with `unsupported`).

---

## 4. Attention

### 4.1 Head layout

Rank-3 input is the merged `[B, S, H·D]` form. At rank 4 the layout is named,
because the two orders have the same shape signature:

| `AttentionHeadLayout` | Order |
|---|---|
| `Auto` (default) | rank 3 merged `[B, S, H·D]`; rank 4 = `BHSD` |
| `BSHD` | `[B, S, H, D]` — HuggingFace's order, where heads sit between sequence and head dimension |

`BHSD` (`[B, H, S, D]`, onnxruntime's cache-major BNSH) is the implicit rank-4
order under `Auto`. The KV cache always uses BHSD regardless of `head_layout`.

`H_kv == H` is ordinary multi-head attention — there is no separate MHA
operator; `kv_num_heads` selects the degenerate case. `H_kv == 1` is
multi-query attention. DeepSeek's latent attention is
`multi_latent_attention()`.

### 4.2 `attention()` — explicit key/value

```cpp
Status attention_output_desc(const AttentionAttributes& attrs,
                             const AttentionInputsDesc& inputs, TensorDesc& out);
Status attention(const AttentionAttributes& attrs, TensorView& out,
                 const AttentionInputs& inputs, const ComputeContext& ctx = {});
```

```
scores = Q·Kᵀ·scale (+ bias);   output = softmax(scores, -1)·V
```

| Input slot | Shape | Notes |
|---|---|---|
| `query` | `[B, Sq, H·D]` or rank 4 per `head_layout`; with `fused_qkv`, `[B, Sq, 3, H, D]` | `fused_qkv = true` reads the three axis-2 slices of a fused qkv projection; key and value must be empty. |
| `key` | `[B, Sk, H_kv·D]` | `Sk` may differ from `Sq` (cross-attention). |
| `value` | `[B, Sk, H_kv·D]` | Same layout as key. |
| `attention_bias` | `[Sq, Sk]` or `[B|1, H|1, Sq, Sk]` | Float additive; extent-1 axes broadcast and are never expanded. |
| `key_padding_mask` | int32 `[B, Sk]` or `[B, Sq, Sk]` | Nonzero = keep. `[B]` is not a mask but each batch's valid key-run length. |
| `head_sink` | `[H]` in Q's dtype | One extra logit per query head in the softmax denominator (virtual key, value zero), so a row hidden everywhere reads zeros rather than NaN. |
| `cu_seqlens_q`, `cu_seqlens_k` | int32 `[segments + 1]` | Packed documents: segment `s` owns query rows `[cu_q[s], cu_q[s+1])` and key rows `[cu_k[s], cu_k[s+1])`. Exclusive with the masks. |
| `output_gate` | shaped like the output | Multiply the result by `act(gate)` in one in-place pass. |

Semantics:

- Whatever the model means to hide — padding, document isolation, ALiBi-style
  relative bias, fully-masked rows — it says so with the mask; the operator never
  derives one from a position. A decoder prefill passes a causal mask as its
  `attention_bias` like any other mask.
- The mask is added after the scale and before the softmax. `-inf` behaves as
  "hidden"; a finite large negative (`mask_filter_value`, default -10000) waits
  for the softmax numerator to underflow.
- A padded key takes `mask_filter_value`. A row whose valid range is empty reads
  zeros.
- Every query row sees the batch's whole valid run; the mask, and only the mask,
  narrows it.
- The output follows Q's shape in both head forms (and Q's dtype).

| Attribute | Meaning |
|---|---|
| `num_heads` | Query heads (H). |
| `kv_num_heads` | Key/value heads; 0 means `num_heads`, otherwise `H % H_kv == 0`. Query head `h` reads kv head `h / (H / H_kv)`. |
| `scale` | 0 means `1/sqrt(D)`. |
| `head_layout` | `Auto` (rank-4 = BHSD), `BSHD`. |
| `fused_qkv` | Read the query as a `[B, Sq, 3, H, D]` fused projection instead of three tensors. Explicit contract only. |
| `output_gate` | `EpilogueActivateType` for the output gate; `Sigmoid` is the Qwen3-Next form, `None` disables. |
| `mask_filter_value` | Value a padded key takes in an integer `key_padding_mask`. |
| `quantize_kv` | Dynamic int8 K/V for Q·Kᵀ on the explicit form (fp K/V, flash route, no past, separate K/V tensors, eligible head width). A hint, not a contract. Off by default. |

### 4.3 `causal_attention()` — KV cache

```cpp
Status causal_attention_output_desc(const AttentionAttributes& attrs,
                                    const CausalAttentionInputsDesc& inputs, TensorDesc& out);
Status causal_attention(const AttentionAttributes& attrs, TensorView& out,
                        const CausalAttentionInputs& inputs, const ComputeContext& ctx = {});
```

The current step's K/V is already in the cache: the caller appends (and
quantizes) it before the call, and the operator only reads. There is no mask
input, no past, and no present output — causality follows each batch's actual
position.

| Input slot | Shape | Notes |
|---|---|---|
| `query` | `[B, Sq, H·D]` or rank 4 | |
| `k_cache` | `[B, H_kv, Skv, D]` | Contiguous BNSH, always this order regardless of `head_layout`. |
| `v_cache` | `[B, H_kv, Skv, D]` | A separate tensor, same order. |
| `kv_seqlens` | int32 `[B]` | Valid rows in batch b's cache. Absent, every batch runs to `Skv`. |
| `position_ids` | int64 `[B]` | Absolute position of each batch's first query row; rows consecutive. Overrides the bottom-right default (`kv_seqlens[b] - Sq`). |
| `k_scale`, `v_scale` | f32 | Present exactly when the cache is int8. |
| `head_sink` | `[H]` in Q's dtype | As in `attention()`. |
| `output_gate` | shaped like the output | As in `attention()`. |

| Attribute | Meaning |
|---|---|
| `softcap` | Gemma2/3: `s = softcap·tanh(s/softcap)` on the scaled score, before the mask. 0 disables. |
| `local_window_size` | Sliding window: a causal row at position `i` also skips keys older than `i - window + 1`. -1 disables. |
| `sink_tokens` | StreamingLLM sinks: the first N positions stay visible to every row, so a row reads `[0, N) ∪ [i - window + 1, i]`. 0 disables; only meaningful with a window. |
| `quantize_query` | Dynamically quantize each query row for Q·Kᵀ on the integer MMA. Flash route only, and only for a query-key width the integer pack's k group divides and fits in one k block. A hint, not a contract. |
| `quantize_pv` | Round the probability tile to s8 (255 levels; the tile is already in `[0,1]` after the row-max subtraction). Lossier than `quantize_query`; independent of it. Same eligibility minus the head width. |

`fused_qkv` and `quantize_kv` belong to the explicit form and are not read by
`causal_attention()`.

**int8 cache.** The cache dtype is the query's (`f32`/`f16`) or `s8`. An `s8`
cache is symmetric — stored integer times its scale — with scales fixed by
whoever wrote the cache:

- per token: `[B, H_kv, Skv]`, one scale per cache row (default);
- per tensor: numel 1, one scale for the whole cache.

The operator dequantizes on the fly: the K scale folds into the score, the V
scale into the probabilities. The query stays fp.

### 4.4 `multi_latent_attention()` — DeepSeek MLA

```cpp
Status multi_latent_attention_output_desc(const MultiLatentAttentionAttributes& attrs,
                                          const MultiLatentAttentionInputsDesc& inputs,
                                          TensorDesc& out);
Status multi_latent_attention(const MultiLatentAttentionAttributes& attrs, TensorView& out,
                              const MultiLatentAttentionInputs& inputs,
                              const ComputeContext& ctx = {});
```

MLA compresses K and V into one latent row per token, `[c_KV | k_pe]`:

```
scores = Q·KVᵀ·scale (+ mask);   output = softmax(scores, -1)·KV[:, :v_head_dim]
```

| Attribute | Meaning |
|---|---|
| `absorbed` | true (default): two inputs, value read from the latent row's prefix. false: the un-absorbed three-input form. |
| `num_heads` | Query heads (H). DeepSeek-V2: 128. |
| `kv_num_heads` | Latent heads (H_kv); `H % H_kv == 0`. DeepSeek-V2: 1. |
| `kv_lora_rank` | Compressed KV width and default value width. DeepSeek-V2: 512. |
| `qk_rope_head_dim` | Decoupled RoPE width. DeepSeek-V2: 64. |
| `qk_nope_head_dim` | Pre-absorption query/key width, used only for the default scale. DeepSeek-V2: 128. |
| `v_head_dim` | Value width; 0 means `kv_lora_rank`. |
| `scale` | 0 means `1/sqrt(qk_nope_head_dim + qk_rope_head_dim)` — MLA keeps the non-absorbed scale. |
| `causal` | Default true: `j <= q0 + i`. |
| `position_offset` | Absolute position of query row 0; negative means bottom-right (`Sk - Sq`). |

Absorbed inputs (the layout onnxruntime's latent PagedAttention reads):
`query [B, Sq, H·Dkv]` or `[B, H, Sq, Dkv]`, `key [B, Sk, H_kv·Dkv]` or
`[B, H_kv, Sk, Dkv]`, with `Dkv = kv_lora_rank + qk_rope_head_dim`. The
per-head output projection (W_UV) stays outside the operator.

Un-absorbed inputs match `attention()`: `query [B, Sq, H·Dqk]`,
`key [B, Sk, H_kv·Dqk]`, `value [B, Sk, H_kv·vd]`, with
`Dqk = qk_nope_head_dim + qk_rope_head_dim`.

Optional inputs: `attention_bias` (`[Sq, Sk]` or per-head
`[B, H, Sq, Sk]`), `past_key` / `past_value` (chunked prefill: the operator
streams `[past | new]` in place, so a paged cache needs no per-step
concatenation; the mask stays `[Sq, Sk_past + Sk_new]`), `seqlens_k` (int32
`[B]`, per-batch valid prefix), `position_ids` (int64 `[B]`, overrides both the
bottom-right default and `position_offset`), and `cu_seqlens_q` /
`cu_seqlens_k` (packed varlen; exclusive with the mask, a past segment,
`seqlens_k`, `position_ids` and `position_offset`).

### 4.5 `linear_attention()` — gated linear attention

```cpp
Status linear_attention_output_desc(const LinearAttentionAttributes& attrs,
                                    const LinearAttentionInputsDesc& inputs, TensorDesc& out,
                                    TensorDesc& state);
Status linear_attention(const LinearAttentionAttributes& attrs, TensorView& out,
                        TensorView& state, const LinearAttentionInputs& inputs,
                        const ComputeContext& ctx = {});
```

O(n) linear attention (Gated Delta Net / KDA) instead of O(n²) softmax: no KV
cache, one fixed `[Dk, Dv]` state per value head. The operator is stateless — the
caller owns `state`, initializes it once and reuses it; the kernel reads the old
state and overwrites it in place (with `S == 1` this is incremental decoding).

Per (batch, value head) and token `t`:

```
1. gate_t[i] = exp(Gate[t, i]);   S[i][:] *= gate_t[i]         decay
2. r[j]      = sum_i S[i][j] * k_t[i]                         retrieve (decayed S)
3. d[j]      = beta_t * (v_t[j] - r[j])                       delta correction
4. S[i][j]  += k_t[i] * d[j]                                  rank-1 update
5. o_t[j]    = scale * sum_i q_t[i] * S[i][j]                 readout
```

Steps 1–4 are per value head, step 5 per query head (ORT's
`update_rule = "gated_delta"`).

| Input slot | Shape |
|---|---|
| `query` | `[B, H_q, S, Dk]` |
| `key` | `[B, H_k, S, Dk]` |
| `value` | `[B, H_v, S, Dv]` |
| `gate` | `[B, H_v, S, Dk]` log-space decay |
| `conv_weight` | optional `[C, 1, K]` |
| `beta` | optional `[B, H_v, S]`, default 1.0 |

| Attribute | Meaning |
|---|---|
| `head_dim` | Key/query width `Dk` (default 64): the state's rows and the gate width. `Dv` comes from V. |
| `num_heads` | Query heads `H_q` (default 8). |
| `num_kv_heads` | Key heads `H_k` (default 0 = `num_heads`). |
| `scale` | 0 means `1/sqrt(Dk)`. |
| `conv_kernel_size` | Expected tap count of `conv_weight` (default 4); checked against the blob, does not enable the conv — the conv runs iff `conv_weight` is present. |

`H_k = num_kv_heads` (or `num_heads` when 0); `H_v` and `Dv` come from V, with
`H_v % H_k == 0`; and `H_q % H_v == 0` (one or more query heads read one state).

- **Causal conv, packed channels**: `C = (H_q + H_k)·Dk + H_v·Dv`, with the conv
  channels packed `Q | K | V` and one tap set each (depthwise), shared across the
  batch. It is causal with zeros left of `t = 0`. The conv runs iff
  `conv_weight` is present; its tap count must equal `conv_kernel_size` (the
  attribute only checks). The Q block is laid out over the *expanded* query
  heads, so a blob produced before the key-head-to-value-head repeat must
  replicate its Q taps.
- **Beta without a conv**: beta is slot 5, so `{query, key, value, gate, {}, beta}`
  — leave `conv_weight` empty and populate `beta`.
- **Outputs**: `result [B, H_q, S, Dv]`, `state [B, H_v, Dk, Dv]` (read and
  overwritten).
- The CPU kernel runs the direct per-token loop, and above a chunk length the
  equivalent chunked (WY) form. On CUDA the chunked-WY route applies only to a
  narrow pose (f16, Dk = Dv = 128, one query head per state, a whole number of
  chunks). Both forms compute the same recurrence; they differ only in how the
  sum over a chunk is associated, so results agree to f32 rounding and never
  bitwise.

### 4.6 `rope()` — rotary position embedding

```cpp
Status rope_output_desc(const RoPEAttributes& attrs, const RoPEInputsDesc& inputs,
                        TensorDesc& out);
Status rope(const RoPEAttributes& attrs, TensorView& out, const RoPEInputs& inputs,
            const ComputeContext& ctx = {});
bool rope_supports_inplace(const RoPEInputsDesc& inputs, const TensorDesc& out,
                           Backend backend = Backend::CPU) noexcept;
```

Rotates pairs of the last dim (`head_dim`, even) by position-dependent angles:

```
x'[i0] = x[i0]·cos(theta_i) - x[i1]·sin(theta_i)
x'[i1] = x[i1]·cos(theta_i) + x[i0]·sin(theta_i)
```

| Input slot | Shape | Notes |
|---|---|---|
| `input` | `[..., S, D]` | Mandatory. |
| `scale`, `bias` | `[D]` | Fused RMSNorm's per-lane vectors; `scale` turns the norm on. |
| `cos`, `sin` | `[S, rotary_dim/2]` | Precomputed table pair; both or neither. |
| `position_ids` | int64 `[B]` | Absolute position of each batch's first row. |

| Attribute | Meaning |
|---|---|
| `base` | Rotary base (default 10000). |
| `interleaved` | true: adjacent pairs (LLaMA); false: split-half pairs (GPT-NeoX). |
| `rotary_dim` | Rotating lanes; 0 means the whole head. Lanes past it are copied through. |
| `active_rotary_pairs` | Cap on the rotating pairs (Gemma 4 proportional RoPE); 0 rotates every pair of `rotary_dim/2`. |
| `inv_freq_factors` | Optional LongRoPE per-pair frequency factors, length `rotary_dim/2`. |
| `mrope_section_dims`, `mrope_section_bases` | mRoPE: per-section dims (sum to `rotary_dim`) and per-section bases. |
| `bshd` | Rank-4 layout: false is `[B, H, S, D]` (BHSD, default), true is `[B, S, H, D]` (BSHD). Rank-4 only when true. |
| `position_offset` | Absolute position of row 0; ignored when `position_ids` is supplied. |
| `scaling_type` | `None`, `Linear`, `Dynamic` (NTK), `YaRN`, `Llama3`. |
| `scaling_factor`, `original_max_position` | Context-extension factor and the pivot for Dynamic/YaRN. |
| `yarn_beta_fast`, `yarn_beta_slow`, `attention_factor` | YaRN ramp bounds and magnitude (`0` derives `1 + 0.1·ln(factor)`). |
| `llama3_low_freq_factor`, `llama3_high_freq_factor` | Llama 3.1 wavelength bands. |
| `norm_epsilon` | Epsilon of the fused RMSNorm. |

- **Fused Q/K normalization**: when `scale` is present, the row is RMS-normalized
  over the whole head_dim before rotation, with a per-lane `scale` and optional
  `bias` — Qwen's q_norm / k_norm between projection and RoPE. This removes a
  full tensor pass and the intermediate write.
- **Precomputed cos/sin tables** replace the angle computation outright: rows are
  used as-is in row order, so `position_offset`, `base`, mRoPE sections and the
  scaling types are all ignored. This is the route for the axial 2D vision RoPE
  of Qwen2-VL, TMRoPE, and any caller-built frequency schedule. The tables are
  f32 or the activation dtype.
- **Partial rotary**: only the first `rotary_dim` lanes rotate; the frequency
  exponents keep `rotary_dim` in the denominator, as in HuggingFace's
  `inv_freq`.
- **Position**: row `s` of a batch sits at `pos0(batch) + s`, so a decode step
  rotates its new token where it really belongs. `position_ids` (absolute
  position of each batch's first row, rows consecutive) is the same tensor
  `causal_attention` takes; `position_offset` is the scalar fallback.
- **In place**: on CPU the kernel reads every element before storing it, so the
  output may take the storage of an input with the same geometry; the CUDA
  kernel marks its operands `__restrict__`, so the answer is no there.

### 4.7 `softmax()`

```cpp
Status softmax_output_desc(const SoftmaxAttributes& attrs, const TensorDesc& input,
                           TensorDesc& out);
Status softmax(const SoftmaxAttributes& attrs, TensorView& out, TensorView input,
               const ComputeContext& ctx = {});
bool softmax_supports_inplace(const TensorDesc& input, const TensorDesc& out) noexcept;
```

| Attribute | Meaning |
|---|---|
| `axis` | Normalization axis (negative counts from the end; default last). |
| `log_softmax` | Compute log-softmax instead of softmax. |
| `temperature` | Logits are divided by T (> 0; T > 1 flatter, T < 1 sharper). |

`f32`/`f16` input (bf16 is admitted where the backend carries it); `Dense`,
`NHWC` and `NDHWC` all work because the walk is stride-driven. On CPU, `out` may
take the storage of an input with the same element geometry.

---

## 5. Backend and dtype coverage

| Operator | CPU | CUDA | Notes |
|---|---|---|---|
| `conv1d` | ✅ | ✅ | Lift onto Conv2D. |
| `conv2d` | ✅ all routes | ✅ ImplicitGemm, Depthwise | Winograd is CPU-only; CUDA refuses `Winograd` and `residual_pre_activation`. |
| `conv3d` | ✅ | ✅ | |
| `depthwise_conv` | ✅ | ✅ | CPU and CUDA fp support `residual_pre_activation`; the CUDA quantized route refuses `add_to`. |
| `transpose_conv2d` | ✅ | ✅ | |
| `transpose_conv3d` | ✅ | ✅ | fp only (`f32`/`f16`). |
| `depthwise_transpose_conv2d` | ✅ | ✅ | |
| `matmul` | ✅ | ✅ | `residual_pre_activation` is CPU-only (and fp-output only); CUDA kernels carry at most four batch axes (rank ≤ 6). Prepack: CPU (f32/f16/s8 + q4_0/q4_1 decode) and CUDA s8 (`PackedBCudaQuant`). |
| `linear` | ✅ | ✅ | Gated form takes dense fp operands or a block-packed q4_0/q4_1 weight decoded into f16 (CUDA also q8_0); `residual_pre_activation` is refused by the gated form and by CUDA; CUDA kernels carry at most rank 6. Prepack: CPU (f32/f16/s8 + q4_0/q4_1 decode) and CUDA s8 (`PackedBCudaQuant`). |
| `quant_linear` | ✅ | ✅ | |
| `attention`, `causal_attention` | ✅ | ✅ | The int8 cache and the `quantize_query` / `quantize_pv` / `quantize_kv` hints have CPU and CUDA kernels. |
| `multi_latent_attention` | ✅ | ✅ | |
| `linear_attention` | ✅ | ✅ | Direct and chunked (WY) forms on both backends; CUDA has its own decode and chunked-prefill kernels. |
| `rope` | ✅ | ✅ | In-place only on CPU. |
| `softmax` | ✅ | ✅ | In-place only on CPU. |

Vulkan currently covers elementwise and unary operations, not these families.

Data types:

| Class | Types |
|---|---|
| fp activations | `f32`, `f16`; `bf16` where the backend carries it (AArch64 CPU, and CUDA through bf16 tiles/device paths) |
| integer activations | `s8`, `u8` |
| weights | `f32`, `f16`, `s8` (plus `u8` for depthwise); block-packed `q4_0` / `q4_1` / `q8_0` for MatMul/Linear and Embed |
| destinations | `f32`, `f16`, `s8`, `u8`; `s32` for the MatMul/Linear raw integer accumulate (Conv2D/Conv3D refuse it) |

A call whose dtype/route pair is not implemented returns `Status::unsupported`;
it is never converted silently.

---

## 6. Fusion seams

The library's philosophy is one kernel per operator with the adjacent
elementwise work folded into the write-back, so a graph needs neither a
separate activation pass nor a separate residual add.

| Seam | Where | Effect |
|---|---|---|
| `epilogue` | Conv / MatMul / Linear / depthwise / Norm | `activate(clamp(qdq(x)))` (+ optional quantize stage) during write-back. |
| `add_to` | Conv / Linear / depthwise / transpose | Residual without a separate add kernel. |
| `residual_pre_activation` | fp CPU routes, plus the quantized CPU routes that dequantize before the epilogue; CUDA fp `depthwise_conv` | `relu(conv + shortcut)` in one pass. |
| Epilogue quantization stage | int8 output pass | QDQ output parameters in the attributes or on the view. |
| `gated` Linear | `linear.hpp` | SwiGLU/GeGLU gate × value in one GEMM + one output pass. |
| `output_gate` | `attention`, `causal_attention` | Qwen-style `sigmoid(gate) · output` in place. |
| `head_sink` | `attention`, `causal_attention` | A virtual zero-value key in the softmax denominator. |
| Fused RMSNorm | `rope` | Qwen q_norm/k_norm before rotation, no intermediate tensor. |
| Fused softcap / window / sinks | `causal_attention` | Gemma 2/3, Mistral, StreamingLLM patterns. |
| Absorbed MLA | `multi_latent_attention` | No per-head K/V materialization. |

For the error contract, build options and the remaining operator families see
[../README.md](../README.md).
