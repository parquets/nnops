#pragma once
/// @file bench_knobs.hpp
/// @brief Experiment-only switches for the test and benchmark binaries.
///
/// A bench stores to these atomics directly and the decision point in the
/// backend does one relaxed load. Nothing here is an application-facing tuning
/// API: the values are process-wide, they default to the automatic route, and
/// the arms they select are only the ones a bench compares. The header lives
/// under src/ so it is not part of the installed interface.

#include <atomic>

namespace nnops::detail {

/// LinearAttention route: 0 automatic, -1 force the per-token loop, 1 force the
/// chunked (WY) route.
inline std::atomic<int> linear_attention_route{0};

/// Spatial pooling: 0 automatic (the straight-line 3x3 route when it is
/// eligible), 1 force the rolled window walk.
inline std::atomic<int> pooling_3x3_roll{0};

/// CUDA GEMM split-K: -1 automatic, 0 disable, N > 1 force N splits (still
/// clamped to the k-tile budget and the engine's cap: 16 for f16, 4 for f32).
inline std::atomic<int> cuda_splitk{-1};

/// CUDA f16 GEMM chunk: -1 automatic (one fold at K/2 when the pipelined row
/// runs a reduction of at least 768 k elements and the dtype is not bf16, else
/// one whole sum), N > 0 the number of k elements one f16 running sum covers
/// before it is flushed to the global f16 accumulator and zeroed, 0 for one
/// sum over the whole reduction. This is the CPU backend's k-block
/// accumulation, tunable for a bench; only the pipelined rows fold at all, so
/// a plain row that asks for a chunk runs whole-K.
inline std::atomic<int> cuda_f16_chunk{-1};

/// CUDA recurrent bidirectional: 0 runs the two directions concurrently on a
/// second stream, 1 keeps them on the caller's stream in sequence. A bench
/// compares the arms; production leaves the default.
inline std::atomic<int> cuda_rnn_serial{0};

/// CUDA f16 narrow-m preference: -1 automatic, 0 keeps the tiled engine, 1
/// hands an f16 product of at most sixteen rows to the FFMA streaming loop
/// before the tiled engine is tried (the `[k][n]` loop, and its transposed
/// `[n][k]` twin, whose automatic pick is only the one-row GEMV). The automatic
/// rule takes the `[k][n]` loop only when the tiled grid would leave the
/// machine part empty.
inline std::atomic<int> cuda_narrow_m{-1};

/// CUDA attention decode split-KV: -1 automatic, 0 keeps the whole run in one
/// block, N > 0 asks for N splits (still clamped to the run's key budget and
/// the kernel's split cap).
inline std::atomic<int> cuda_attn_split{-1};

/// CUDA attention decode head group: -1 automatic, N > 0 forces N query heads
/// per decode block (clamped by the same rules as the auto choice).
inline std::atomic<int> cuda_attn_headbatch{-1};

/// CUDA attention prefill tile: -1 automatic (the register-blocked tile when the
/// shape is eligible), 0 forces the older one-row-per-thread tiled kernel, 1
/// takes the blocked tile whenever it is eligible.
inline std::atomic<int> cuda_attn_blocked{-1};

/// CUDA attention 16-bit tensor-core tile: -1 automatic (a 16-bit cache takes
/// the m16n8k16 tile whenever the shape is eligible), 0 keeps it on the FFMA
/// tile. The blocked knob above then decides between the FFMA tile and the
/// older tiled kernel, so the bench can A/B all three.
inline std::atomic<int> cuda_attn_tc{-1};

/// CUDA attention int8 tensor-core tile: -1 automatic (an s8 cache with
/// cfg.quantize_q takes the m16n8k32 tile whenever the shape is eligible), 0
/// keeps it on the tiled kernel, 1 takes the tile whenever it is eligible.
inline std::atomic<int> cuda_attn_i8{-1};

/// CUDA MultiLatentAttention's absorbed tile: -1 automatic (an eligible
/// absorbed 16-bit call takes it), 0 keeps it on the general 16-bit tile, 1
/// takes it whenever the shape is eligible.
inline std::atomic<int> cuda_attn_mla{-1};

/// CUDA narrow-m loop variant: 0 is the production pick (f16 keeps 32 B rows in
/// flight, f32 16), 1 the 4-column / 16-row group, 2 the 2-column / 16-row one,
/// 3 the 2-column / 32-row one. A bench compares them.
inline std::atomic<int> cuda_narrow_var{0};

/// CUDA Conv2D's 1x1 route: -1 automatic, 0 keep the implicit-GEMM conv kernel,
/// any nonzero hands a unit-stride unpadded 1x1 to the dense GEMM (and falls
/// back to the conv kernel when that pose's gate declines it).
inline std::atomic<int> cuda_conv_pw{-1};

/// CUDA Conv2D's 3x3 route: -1 automatic (the band-staged kernel wherever its
/// shape gate holds), 0 keep the tap-by-tap gather, 1 force the staged band
/// (and fall back to the gather when the gate declines).
inline std::atomic<int> cuda_conv_direct{-1};

/// CUDA Conv2D's 1x1 filter pose, on the dense-GEMM route: -1 and any nonzero
/// take the transposed copy where the short-K window holds (the bench stores
/// 1), 0 keeps the HWIO filter as the engine's n-major B.
inline std::atomic<int> cuda_conv_pw_pose{-1};

/// CUDA w4a16 narrow-m route: -1 automatic (the staged read for a one-row q8_0
/// block stream or a one-row weight with N >= 16384, the per-column one
/// otherwise), 0 stages the block stream through shared memory (lanes of a warp
/// covering one column's run), 1 reads each column's blocks straight from
/// global memory, one lane a column. The bench compares them.
inline std::atomic<int> cuda_q4_narrow{-1};

/// CUDA w4a16 decode route for an M=1 Q4_0/Q4_1 weight: 0 automatic (the
/// coalesced tile kernel on the large-N short-K shapes, the direct kernel on
/// the rest), 1 forces the direct kernel, 2 forces the tile kernel whenever its
/// shape and alignment bounds hold. The bench compares them.
inline std::atomic<int> cuda_q4_tile{0};

/// CUDA w4a16 tile B fill: 0 has the four lanes of a block read it between them
/// (two payload words a lane, the header by shuffle), 1 keeps the per-vector
/// decode where each lane reads the whole block again. The bench compares them.
inline std::atomic<int> cuda_q4_fill{0};

/// CPU int8: 1 hides NEON i8mm (SMMLA) so the SDOT route is taken. The feature
/// scan runs once, so set this before the first CpuFeatures::get().
inline std::atomic<int> disable_i8mm{0};

/// CPU SME: 1 hides the SME GEMM route so the NEON routes are taken. Unlike the
/// feature scan this is read on every availability query, so a bench or a test
/// can flip it between calls to compare the two engines on one binary.
inline std::atomic<int> disable_sme{0};

}  // namespace nnops::detail
