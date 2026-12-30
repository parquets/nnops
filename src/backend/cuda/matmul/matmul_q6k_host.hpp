/// @file matmul_q6k_host.hpp
/// @brief Host entry of the CUDA Q6_K x fp16 GEMV (token_embd / lm_head).

#pragma once

#include "nnops/core/compute_context.hpp"
#include "nnops/core/epilogue.hpp"
#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"

#include <cuda_runtime_api.h>
#include <cstdint>
#include <span>

namespace nnops::backend::cuda {

/// Q6_K weight [N, K] (K a multiple of 256) times a 16-bit/f32 activation
/// [rows, K]; the narrow-m vocabulary projection of a Q4/Q4_1 model.
Status q6k_gemm_route(const TensorView& a, const TensorView& b, TensorView& c,
                      const TensorView* bias, int64_t rows, int64_t N, int64_t K,
                      bool trans_a, bool trans_b, const Epilogue& epi,
                      const TensorView* residual, cudaStream_t stream);

} // namespace nnops::backend::cuda
