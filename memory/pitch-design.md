---
name: pitch-design
description: Pitch-based row stride model for TensorView — replaces multi-dimensional strides (2026-07-22)
metadata: 
  node_type: memory
  type: project
  originSessionId: 5974f579-b7c9-444a-a957-4b2b9fe094ad
  modified: 2026-07-22T16:20:22.624Z
---

# Pitch Design

TensorView uses a pitch-based memory model (like OpenCV `cv::Mat::step[0]`) instead of per-dimension strides.

**Why:** Simpler, matches onnxruntime/nn_compute patterns, and only the innermost "row" dimension typically has alignment padding. Multi-dimensional strides are overkill for our use case.

**How to apply:** Use `TensorView::pitch()` (bytes) and `TensorView::row_stride_elems()` (elements) for row-to-row navigation. Use `TensorView::stride_elems(dim)` for arbitrary axis stride computation.

## Model

- `pitch`: byte distance between consecutive rows, where a "row" is the innermost dimension.
- Elements within a row are always contiguous (byte stride = `elem_size`).
- Higher dimensions (N, H, D, ...) are densely packed — stride = inner_dim_size × inner_stride.
- Layouts: spatial activations are **channel-last only** (`NHWC`/`NDHWC`, dims are storage order `[N,H,W,C]` / `[N,D,H,W,C]`); `Dense` is row-major by logical dims. A channel-last row is one spatial line (`W` pixels × `C` channels).

Examples: NHWC f32, W×C = 56×3: `pitch >= 168` bytes (the `TensorDesc` default aligns rows to 32 B: `align_up(168, 32) = 192`). Dense f32 `[M, K]`: `pitch >= K * 4`.
Block-packed dtypes (`q4_1`, `s4`/`u4`) have `data_type_size() == 0`: every row/stride computation goes through `data_type_row_bytes()` / `data_type_stride_unit()`, and strides step in 20-byte q4_1 blocks.

## API

| Method | Returns | Notes |
|---|---|---|
| `pitch()` | `int64_t` | Row pitch in bytes |
| `row_stride_elems()` | `int64_t` | `pitch / data_type_stride_unit()` (elements/blocks per row, ≥ last_dim) |
| `stride_elems(dim)` | `int64_t` | Element stride for any dimension (accounts for pitch) |
| `ptr<T>()` | `T*` / `const T*` | Typed pointer to first element (replaces `data_as<T>()`) |
| `ptr<T>(row_id)` | `T*` / `const T*` | Typed pointer to first element of given row, offset by `row_id * pitch_` bytes (like OpenCV `cv::Mat::ptr<T>(row)`). `is_empty()` replaces `data() != nullptr` checks. |
| `quant_params()` | `const QuantParams&` | Non-owning scale/zero-point metadata carried on the view |
| `layout()` | `TensorLayout` | `Dense`, `NHWC`, `NDHWC`, weight tags, `Packed*` |

## Construction

```cpp
// Dense (contiguous): pitch = last_dim * elem_size; layout defaults to Dense
TensorView tv(shape, dtype, data);

// Explicit pitch (for aligned/padded data), optional layout and QuantParams
TensorView tv(shape, dtype, data, pitch, TensorLayout::NHWC, qp);
```

## Reference

- nn_compute `TensorView::pitch` (`d:\vscode\nn_compute\include\nn_compute\common\data_info.hpp`)
- OpenCV `cv::Mat::step[0]`
