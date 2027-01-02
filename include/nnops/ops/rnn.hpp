#pragma once
/// @file rnn.hpp
/// @brief RNN operator (ONNX RNN): one vanilla recurrent layer, f32, f16 or
///        bf16 where the backend carries it.
///
///   H_t = activation(clip(X_t W^T + H_{t-1} R^T + Wb + Rb))
///
/// with X_t [B, I], W [G*H = H, I], R [H, H] and `clip` applied to the
/// pre-activation input of the activation (0 = no clipping). Both weights are
/// packed into the GEMM's uniform RHS panels once per compute() unless a
/// prepacked blob supplies them.
///
/// The layer is laid out to keep the matmul hot. The input projection
/// X[0..T] × W^T runs as ONE GEMM per chunk of timesteps — M = chunk·B, so its
/// arithmetic intensity is the GEMM's, not a GEMV's — and each timestep then
/// adds H_{t-1} × R^T straight into that buffer, with the activation, the
/// sequence-length mask and the Y write fused into the tile epilogue. So a
/// timestep costs one accumulate pass over [B, H] and never materializes a
/// separate gate buffer.
///
/// `direction = Bidirectional` runs the second direction over the timesteps in
/// reverse; Y still holds time t at index t.
///
/// Quantized weights (W8A8). An s8 W makes the layer quantized: R must be s8
/// too, and the gate arithmetic, the state and every output stay in the compute
/// dtype — X's floating type, f32 when X is itself s8. Both products then run on
/// the int8 MMA, with the activations dynamically quantized per row and the
/// weights symmetric s8 with one scale per gate row, dequantized before the
/// epilogue:
///
///   gates = C_w · s_x · s_w + C_r · s_h · s_r + bias
///
/// so activations, clip and the state update are untouched. X may arrive as s8
/// with its own symmetric per-row (or per-tensor) scale; a floating X is
/// quantized inside the kernel. Symmetric only — zero_point must be 0 and a
/// per-channel scale is refused, both with `unsupported`, since the kernel
/// carries none of the zero-point correction terms. Prepacking an s8 W and R
/// produces an s8 blob whose biases are stored f32 whatever the compute dtype.
///
/// Inputs (ONNX order, an absent optional is an empty view):
///   0 X [T,B,I]  1 W [D,H,I]  2 R [D,H,H]  3 B [D,2H]
///   4 sequence_lens [B] int32  5 initial_h [D,B,H]
/// Outputs: 0 Y [T,D,B,H]  1 Y_h [D,B,H]. Rows whose sequence_lens is 0 (or
/// shorter than t) keep their state and write Y = 0.

#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/backend.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/ops/recurrent.hpp"

#include <cstdint>
#include <span>

namespace nnops {

struct RnnAttributes {
    /// Hidden width; 0 infers it from R.
    int64_t hidden_size = 0;

    RnnDirection direction = RnnDirection::Forward;

    /// The single gate's activation.
    RnnActivation activation = RnnActivation::Tanh;
    float activation_alpha = 0.0f;
    float activation_beta = 0.0f;

    /// Clip the pre-activation to [-clip, +clip]; 0 disables it.
    float clip = 0.0f;

    /// 0 = [T, D, B, ·] (all the kernel implements); 1 is rejected.
    int64_t layout = 0;
};

/// ---- functional API -------------------------------------------------------

/// Output descriptors: Y [T, D, B, H] and Y_h [D, B, H].
Status rnn_output_desc(const RnnAttributes& attrs, const RecurrentInputsDesc& inputs,
                       TensorDesc& y, TensorDesc& y_h);

/// Execute; Y and Y_h are the caller's buffers.
Status rnn(const RnnAttributes& attrs, TensorView& y, TensorView& y_h,
           const RecurrentInputs& inputs, const ComputeContext& ctx = {});

/// The recurrent family's prepacked weights, two-step like Conv2D's and
/// MatMul's: the query answers the blob to allocate, the fill writes it. W and
/// R are interleaved and packed, plus this call's bias when inputs.b holds
/// one. The blob is then the whole weight — a prepacked call adds the bias it
/// was packed with, not the one in its own inputs. Weights a kernel cannot
/// pack leave the query unsupported.
Status rnn_prepack_weight_desc(const RnnAttributes& attrs, const RecurrentInputs& inputs,
                               const ComputeContext& ctx, TensorDesc& out);
Status rnn_prepack_weight(const RnnAttributes& attrs, const RecurrentInputs& inputs,
                          TensorView& dst, const ComputeContext& ctx);

}  // namespace nnops
