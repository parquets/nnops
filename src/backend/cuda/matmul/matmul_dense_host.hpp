/// @file matmul_dense_host.hpp
/// @brief The call struct the two hand-written dense engines share, minus the
///        pose flags each engine owns.
///
/// The f16 (and bf16) and the f32 engine ask a call the same questions -- the
/// operands and their pitches, the operator epilogue, up to four batch axes, the
/// fill widths -- and differ only in the element type and in which transposes
/// the tile supports, so those flags stay on the derived structs
/// (`matmul_f16_host.hpp`, `matmul_f32_host.hpp`) and everything else lives
/// here. Plain C++ on purpose: a host translation unit such as a benchmark
/// includes it without the kernel headers.
///
/// For the epilogue the element type is understood: `bias` and `residual` point
/// at arrays of the operand's type (f16/bf16 or f32), and `epilogue` is
/// EpilogueActivateType as an int, which keeps this header free of the
/// operator's includes.

#pragma once

#include "../qdq_stage.hpp"

#include <cstdint>

namespace nnops::backend::cuda {

struct DenseGemmCall {
    const void* a = nullptr;
    const void* b = nullptr;
    void* c = nullptr;
    int m = 0, n = 0, k = 0;
    int64_t lda = 0, ldb = 0, ldc = 0;
    float alpha = 1.0f;

    /// The operator epilogue: bias and residual arrays, beta times the old
    /// destination, the clip, the activation, the Q→DQ round trip.
    const void* bias = nullptr;
    bool bias_row = false;
    float beta = 0.0f;
    const void* residual = nullptr;
    int64_t ldr = 0;
    int epilogue = 0;
    float ep_alpha = 0.0f;
    float ep_beta = 1.0f;
    float min_clip = -3.402823466e+38f;
    float max_clip = 3.402823466e+38f;
    QdqStage qdq;

    /// Up to four leading batch axes as (size, stride) pairs; a broadcast axis
    /// carries stride 0.
    int batch_rank = 0;
    int64_t batch = 1;
    int64_t bsize[4] = {1, 1, 1, 1};
    int64_t a_bstr[4] = {0, 0, 0, 0};
    int64_t b_bstr[4] = {0, 0, 0, 0};
    int64_t c_bstr[4] = {0, 0, 0, 0};
    /// The residual's batch strides, when `residual` is set.
    int64_t r_bstr[4] = {0, 0, 0, 0};

    /// Tile index into the compiled candidate list (-1 = the automatic pick).
    /// A bench sweeps it; every production caller leaves it alone.
    int tile = -1;
    /// 1 when both operands take the 16 B fill. Kept for the q4 twin; the
    /// dense fill uses the per-operand widths below.
    int vec = 1;
    /// Bytes per panel copy, resolved per operand by the entry point (16/8/4).
    int avec = 16;
    int bvec = 16;
};

} // namespace nnops::backend::cuda
