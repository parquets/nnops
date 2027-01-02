---
name: operators
description: "Implemented operators, their attributes, shapes, and implementation patterns"
metadata:
  node_type: memory
  type: project
  originSessionId: 2c7fb42c-b26c-4d7e-a6dd-2de30d713ad8
  modified: 2027-01-02T00:00:00.000Z
---

# Implemented Operators

All operators are free functions: `<op>(attrs, out, ins..., ctx)`, `<op>_output_desc(...)`, optional `<op>_prepack_weight_desc` / `<op>_prepack_weight`, and named-input ops also provide `<op>_descs(inputs)`. There is no operator class. Every operator returns `Status`. Full API reference for conv/GEMM/attention: `docs/README.md`.

Spatial activations are channel-last only (`NHWC` / `NDHWC`); `Dense` is row-major for flat ops, GEMM operands, scratch and artifacts. `ComputeContext::backend` selects CPU/CUDA/Vulkan/Metal/Hexagon.

## Epilogue (Core Type)

- **File:** `include/nnops/core/epilogue.hpp` (+ `src/backend/cpu/simd_kernel/simd_epilogue.hpp`, `src/backend/cuda/matmul/matmul_epilogue.cuh`, `src/backend/cuda/qdq_stage.hpp`)
- **Types:** `EpilogueActivateType` — None, Relu, Gelu (tanh), Sigmoid, Tanh, LeakyRelu, Silu, HardSwish, Elu, Relu6, GeluExact
- **Struct `Epilogue`:** `type`, `alpha` (LeakyRelu/Elu), `beta` (HardSwish), `min_clip`/`max_clip`, Q→DQ fold (`qdq_scale > 0`, `qdq_zero_point`, `qdq_min`, `qdq_max`), quantization stage (`quant` = None/Requantize/Dequantize + per-row `quant_scales`/`quant_zero_points`/`quant_param_count`)
- **Order:** `quantize(activate(clamp(qdq(x), min_clip, max_clip)))`; clamp bounds apply to every operator (a pure Clip is `Epilogue{min_clip, max_clip}`)
- **Users:** Conv1D/2D/3D, depthwise, transpose convs, MatMul, Linear, MoE, Norm (all types), DeformableConv2D — applied during write-back
- **Residual order:** `add_to` adds after the epilogue; `add_to + residual_pre_activation` folds the old output into the sum before clip/activation
- **Q→DQ fold:** `qdq_*` runs before the clip/activation; CPU attaches it to every epilogue route (fp and quantized) and CUDA applies the same stage via `qdq_stage.hpp`

## Convolution family

- **Conv2D:** `include/nnops/ops/conv2d.hpp`, `src/ops/conv2d.cpp`, CPU `src/backend/cpu/conv/conv2d_{implicit_gemm,winograd}.cpp` (+ `_i8` twins), CUDA `src/backend/cuda/conv/conv2d.cu` (+ `conv2d_i8.cu`). Input `[N, IH, IW, IC]`, weight HWIO `[KH, KW, IC/G, OC]` (prepack also accepts OIHW), bias `[OC]`, output `[N, OH, OW, OC]`. Routes: `ImplicitGemm` (CPU/CUDA), `Winograd` F(2,3)/F(4,3) k3s1 any dilation, CPU-only, needs prepacked U; `Depthwise` (groups == OC == IC/G == 1). Attributes: kernel/stride/dilation/padding, padding_begin/end, groups, auto_pad, epilogue, add_to, residual_pre_activation, algorithm, winograd_order, winograd_dynamic_quant, output_dtype, act_quant_dtype. Quantized route: s8 weight PerChannel × u8/s8/f16/f32 activation PerTensor → fp or s8/u8.
- **Conv1D:** `conv1d.hpp` / `src/ops/conv1d.cpp` / `src/backend/cpu/conv/conv1d.cpp` / `src/backend/cuda/conv/conv1d.cu`. `[N, L, IC]` × `[K, IC/G, OC]` → `[N, OL, OC]`; lifted onto Conv2D with `{1, K}`. No Winograd, no prepack, no `residual_pre_activation`.
- **Conv3D:** `conv3d.hpp` / `src/ops/conv3d.cpp` / CPU `conv3d_implicit_gemm.cpp` (+ `_i8`) / CUDA `conv3d.cu`. NDHWC `[N, ID, IH, IW, IC]`, weight DHWIO `[KD, KH, KW, IC/G, OC]`; routes ImplicitGemm / Depthwise; prepack CPU-only (`PackedDHWIO`, `PackedDHWIOSme`); quantized `add_to` refused; no `residual_pre_activation`.
- **DepthwiseConv:** `depthwise_conv.hpp` / `src/ops/depthwise_conv.cpp` / CPU `conv/depthwise_conv.cpp` (+ `_i8`) / CUDA `depthwise_conv.cu` (+ `_i8`). Rank 4 (2D) or 5 (3D), weight HWCM `[KH][KW][C]` / `[KD][KH][KW][C]`, bias `[C]`; fp + quantized s8/u8 pairs; `residual_pre_activation` on CPU routes and CUDA fp; CUDA int8 refuses add_to.
- **TransposeConv2D:** `transpose_conv2d.hpp` / `src/ops/transpose_conv2d.cpp` / CPU `conv/transpose_conv2d.cpp` (+ `_i8`) / CUDA `transpose_conv2d.cu`. Weight `[IC, OC/G, KH, KW]`, symmetric pad only; routes ColGemm / Depthwise (fp only); quantized route refuses add_to.
- **TransposeConv3D:** `transpose_conv3d.hpp` / `src/ops/transpose_conv3d.cpp` / CPU `conv/transpose_conv3d.cpp` / CUDA `conv/transpose_conv3d.cu` (+ `depthwise_transpose_conv3d.cu`). Weight `[IC, OC/G, KD, KH, KW]`, NDHWC, f32/f16 only, add_to + residual_pre_activation.
- **DepthwiseTransposeConv2D:** `depthwise_transpose_conv.hpp` / `src/ops/depthwise_transpose_conv.cpp` / CPU `conv/depthwise_transpose_conv.cpp` (+ `_i8`) / CUDA `depthwise_transpose_conv.cu`. Weight HWCM `[KH][KW][C]` or fp `[C,1,KH,KW]`; fp + s8 quantized; quantized refuses add_to.
- **DeformableConv2D:** `deformable_conv2d.hpp`; NHWC, offset/mask inputs (DCN v1/v2), epilogue/add_to/residual_pre_activation, prepacked per-group filter (`PackedDeformHWIO`); f32/f16 only (no quantized route), CPU + CUDA.

## GEMM / Linear / MoE

- **MatMul:** `matmul.hpp`; N-D batched (NumPy broadcast), `alpha`/`beta`/`residual_pre_activation`/`output_dtype`/`act_quant_dtype`/`epilogue`. Routes: f32/f16 (plus q4_0/q4_1/q8_0 block weights), bf16 (aarch64, CUDA), s8/u8 × s8 integer, fp-with-QuantParams × s8, CUDA w4a16 (f16/bf16 × q4_0/q4_1/q8_0). Prepacks: CPU segmented f32/f16/s8 + q4_0/q4_1 compact decode blob (transpose_b, N%8==0, K%32==0), SME `PackedBSme`; CUDA s8 → `PackedBCudaQuant`.
- **Linear:** `linear.hpp`; `X × Wᵀ + bias`, weight `[N, K]`, supports epilogue/add_to/residual_pre_activation, gated SwiGLU/GeGLU form (`gated`, `gate_activation`, `gate_alpha`, `gate_beta`, `gate_limit`) for dense fp or block-packed q4_0/q4_1 (f16; CUDA also q8_0). Prepacks mirror MatMul with transpose_b fixed. CPU `src/backend/cpu/matmul/linear.cpp`, CUDA `matmul/linear.cu`.
- **MoE:** `moe.hpp`; routed FFN on the same GEMMs, dense fp experts and block-packed q4_1/Q4_0/Q4_1/Q8_0 (w4a16) on the CPU/CUDA routes; `moe_descs`.
- **QuantizeLinear / DequantizeLinear:** `quant_linear.hpp`; granularity from scale shape + `axis` (PerTensor/PerToken/PerChannel), flat compact rows only; CPU + CUDA.

## Attention family

- **Attention / CausalAttention:** `attention.hpp`, `attention_common.hpp`; `AttentionHeadLayout::{Auto, BSHD}` (rank-4 Auto = BHSD); named inputs via `attention_descs`/`causal_attention_descs`. Explicit form: query/key/value, attention_bias, key_padding_mask, head_sink, cu_seqlens, output_gate, fused_qkv, quantize_kv. Cache form: k_cache/v_cache `[B,H_kv,Skv,D]` BNSH, kv_seqlens, position_ids, k/v_scale, head_sink, output_gate; attributes softcap, local_window_size, sink_tokens, quantize_query, quantize_pv. CPU: `src/backend/cpu/attention/`; CUDA: `src/backend/cuda/attention/attention.cu`.
- **MultiLatentAttention:** `multi_latent_attention.hpp`; absorbed (2 inputs) and un-absorbed (3 inputs) forms, chunked past_key/past_value, causal/position_offset/seqlens_k/position_ids/cu_seqlens.
- **LinearAttention:** `linear_attention.hpp`; gated delta recurrence, state `[B,H_v,Dk,Dv]`, inputs query/key/value/gate/conv_weight/beta; attributes head_dim/num_heads/num_kv_heads/scale/conv_kernel_size; CPU `src/backend/cpu/attention/linear_attention.cpp`; CUDA direct + chunked-WY (`linear_attention.cu`, `linear_attention_wy.cu`).
- **RoPE:** `rope.hpp`; fused Q/K RMSNorm (`scale`/`bias`), precomputed cos/sin tables, partial rotary, mRoPE, `active_rotary_pairs`, `inv_freq_factors`, `bshd`, scaling None/Linear/Dynamic/YaRN/Llama3, position_ids/position_offset, in-place on CPU only.
- **Softmax:** `softmax.hpp`; axis/log_softmax/temperature; Dense + channel-last; f32/f16 (+bf16 where carried); in-place on CPU only.

## Recurrent family

- **RNN / LSTM / GRU:** `rnn.hpp`, `lstm.hpp`, `gru.hpp` (shared `recurrent.hpp`); one driver, caller-side prepacked weight blob (`PackedRecurrent`), gate-interleaved epilogue, fp + W8A8 int8; CPU `src/backend/cpu/rnn/`, CUDA `src/backend/cuda/rnn/recurrent.cu`.

## Norm

- **Norm:** `norm.hpp`; one `NormAttributes` + `norm()` with `NormType::{BatchNorm, LayerNorm, RMSNorm, GroupNorm, InstanceNorm, L2Norm}`; named inputs via `norm_descs`. AdaLN / AdaLN-Zero / FiLM modulation, `add_residual`, RMSNormGated (`gate_activation`), `one_plus_weight`, full epilogue incl. quant stage. Quantized input: CPU, LayerNorm/RMSNorm/L2Norm axis == rank-1 only. CPU `src/backend/cpu/norm.cpp` (+ `simd_kernel/simd_norm.hpp`), CUDA `src/backend/cuda/norm.cu`.

## Element-wise / selection / movement / reduction / detection

- **Eltwise:** `eltwise.hpp`; Add, Sub, Mul, Div, Min, Max, Pow plus graph-support ops (Atan2, Fmod, LogAddExp, ...), NumPy broadcast, add_to.
- **Unary:** `unary.hpp`; Exp, Log, Sin, Cos, Tan, Tanh, Abs, Neg, Sqrt, Erf, Round, Ceil, Floor, Recip, Sign plus graph-support ops (Exp2, Log2, Log10, Asin/Acos/Atan, Sinh/Cosh/Asinh/Acosh/Atanh, Erfc, Square, ...); add_to.
- **Activation:** `activation.hpp`; Relu, LeakyRelu, Sigmoid, Tanh, Gelu, Silu, HardSwish, Elu plus graph-support ops (PRelu, HardSigmoid, Softplus, Selu, Mish, GeluExact, QuickGelu, CELU, Shrink, Threshold, BNLL); add_to.
- **Clamp, Cast, CumSum, Reduce, ArgMinMax, TopK, Where, Compare/Logical:** `clamp.hpp`, `cast.hpp`, `cumsum.hpp` (exclusive/reverse/axis), `reduce.hpp` (Sum/Min/Max/Mean + graph-support Prod/L1/L2/SumSq/LogSum/LogSumExp, single axis), `argminmax.hpp`, `topk.hpp`, `where.hpp`, `compare.hpp`.
- **Indexing/movement:** `gather.hpp` (gather/gather_elements/gather_nd), `scatter.hpp` (scatter_elements/scatter_nd), `pad.hpp`, `split.hpp`, `tile.hpp`, `concat.hpp`, `channel_shuffle.hpp`, `permute.hpp`, `flatten.hpp`, `slice.hpp`, `pixel_shuffle.hpp`, `embed.hpp` (f32/f16/s8/u8 + block q4_0/q4_1/q8_0 tables).
- **Spatial front-end:** `resize.hpp` (NHWC; Nearest/Linear 2D/3D, Cubic 2D bicubic, f32/f16 and bf16 where carried), `grid_sample.hpp`, `roi_align.hpp`, `non_max_suppression.hpp` (greedy IoU + fused TopK; CPU packed-key lazy max-heap), `pooling.hpp` / `pool1d.hpp` (Max, Average; `exclude_pad`, `ceil_mode`, `global` and adaptive `output_size`; 2D/3D; add_to).
- **Preprocess:** `image_preprocess.hpp` (raw RGB8/RGBA8/GRAY8/GRAY_ALPHA8/NV12/YUV420P → patch tensor or 1-4 channel NCHW/NHWC tensor, f32/f16; CPU + CUDA), `audio_preprocess.hpp` (`audio_resample` PCM f32/f16/s16/s32 → mono f32; `audio_log_mel` f32 → [1, mel, frames], f32/f16; CPU + CUDA).

## Operator Implementation Pattern

1. **Header** (`include/nnops/ops/<name>.hpp`): attributes struct + free functions: `<op>_output_desc()`, `<op>()`, optional prepack pair / `_descs`.
2. **Entry** (`src/ops/<name>.cpp`): `<op>()` runs `detail::check_views` (counts, non-empty, per-backend bf16 gate) + validate lambda, backend capability checks, then `switch(ctx.backend)`.
3. **Kernels:** `src/backend/cpu/...` and `src/backend/cuda/...`.
4. **Reference** (where present): `tests/reference/<name>_ref.cpp` (linked into `nnops_test_reference`).
5. **Tests** (`tests/test_<name>.cpp`): registered in `tests/CMakeLists.txt`, also in CTest.

### Multi-Output Support

A fixed-arity operator lists its outputs as parameters (`topk(attrs, values, indices, input, ctx)`, `linear_attention(attrs, out, state, inputs, ctx)`); a variadic one takes a caller-sized `std::span<TensorView>` (Split, Concat). Output views are writable — only inputs are `const`.

## GEMM Micro-Kernels (Backend Infrastructure)

See [[gemm-micro-kernels]] for current file layout and conventions (unified templated rungs, x86 `{6,4,2,1}` MR, int8 VNNI/SDOT/SMMLA, bf16 BFMMLA, SME tiles, q4/qblock kernels).

## add_to (Output Accumulation)

Most operators support `bool add_to{false}` in their attributes: the result is added to the existing output instead of overwriting. Exceptions: Softmax, CumSum, MatMul (uses `beta`/`residual_pre_activation`), and some quantized routes (TransposeConv2D/DepthwiseTranspose int8, Conv3D int8, CUDA depthwise int8, CUDA Linear int8) return `unsupported`.
