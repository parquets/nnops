/// @file recurrent.cu
/// @brief CUDA recurrent layer — RNN, GRU and LSTM behind one timeline.
///
/// The CPU route's decomposition survives the move to the device, because it is
/// the decomposition the problem has:
///
///   1. The input projection X·W^T has all its rows up front, so a chunk of
///      timesteps runs as ONE dense GEMM (M = chunk·B) on the tensor-core
///      engine. W is [G·H, I] row-major, which is already that kernel's k-major
///      B pose, so the projection reads the caller's weight without a pack.
///   2. H_{t-1}·R^T is serial in t by definition: per timestep it is one more
///      dense GEMM of M = B rows, again reading R in place.
///   3. The gate arithmetic is one elementwise pass over [B, gates·H]: it reads
///      the projection row and the recurrent product, applies clip and each
///      gate's activation, updates the hidden (and cell) state and writes Y.
///
/// The state buffers are dense [B, H], double-buffered and swapped once per
/// timestep, which is also how the CPU driver walks the timeline. A GRU without
/// linear_before_reset needs two passes per step — h~'s operand r ⊙ H_{t-1} does
/// not exist until r does — so its first phase leaves z and r ⊙ H_{t-1} behind
/// for the second, exactly as on the CPU. A launch is on the caller's stream,
/// so the phase order is the stream's; a bidirectional layer outside a capture
/// and without a caller scratch arena runs its second direction on a
/// per-(thread, device) auxiliary stream joined by events.
///
/// Small non-quantized layers fuse the timeline instead: one persistent block
/// per batch row — or a cooperative grid over the hidden axis for a wide hidden
/// — walks the chunk with the state in shared memory and the per-step recurrent
/// product as warp dots. The dense GEMM + step route above serves the quantized
/// layers and the shapes the shared-memory state will not hold.
///
/// f32, f16 and bf16 on the fp engine, and the CPU's W8A8 form: an s8 W and R
/// put both products on the int8 MMA (matmul_i8_host.hpp), with the activation
/// quantized per row from its own max — or read from its QuantParams when X
/// arrives as s8 — and the int32 accumulate dequantized back into the compute
/// dtype before the same gate pass. The weight scales are per gate row, so a
/// phase reads the slice of the table its columns came from. A prepacked
/// PackedRecurrent weight is still Status::unsupported: it is a CPU-packer blob
/// this driver has no reader for.

#include "backend/cuda/rnn/recurrent.h"

#include "backend/common/row_scales.hpp"
#include "backend/cuda/cuda_common.cuh"
#include "backend/cuda/matmul/gemm_common.cuh"
#include "backend/cuda/matmul/matmul_i8_host.hpp"
#include "backend/cuda/matmul/matmul_op.cuh"
#include "backend/cuda/matmul/quant_rows.cuh"

#include <cooperative_groups.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <utility>

namespace nnops::backend::cuda {

namespace {

// =========================================================================
//  The elementwise epilogue
// =========================================================================

/// One phase's view of a timestep. All pointers are device-resident; `proj`
/// points at this timestep's first row of the chunk buffer, already advanced by
/// the caller.
template <class T> struct StepParams {
    int64_t batch = 0;
    int64_t hidden = 0;
    int64_t gate_row = 0; ///< G·H: the row stride of `proj` and `rec`
    int64_t col_base = 0; ///< this phase's first column in the gate row
    int64_t gates = 0;    ///< gates this phase covers

    const T* proj = nullptr; ///< X_t·W^T, [batch][gate_row]
    const T* rec = nullptr;  ///< H_{t-1}·R^T (or its phase's slice)
    const T* wb = nullptr;   ///< the direction's Wb, or null
    const T* rb = nullptr;   ///< the direction's Rb, or null

    T* h_prev = nullptr; ///< [batch][hidden]
    T* h_next = nullptr;
    T* c_prev = nullptr; ///< LSTM only
    T* c_next = nullptr;
    T* zb = nullptr;  ///< GRU (lbr = 0): z, the h~ phase's blend
    T* aux = nullptr; ///< GRU (lbr = 0): r ⊙ H_{t-1}, the h~ phase's operand

    T* y = nullptr; ///< Y's row for batch 0 at (t, d), or null
    int64_t y_ld = 0;
    const int32_t* seq_len = nullptr;

    int64_t t = 0;
    float clip = 0.0f;
    int act_f = 0, act_g = 1, act_h = 1;
    float alpha_f = 0.0f, alpha_g = 0.0f, alpha_h = 0.0f;
    int input_forget = 0;
    int lbr = 0;
};

/// The five ONNX activations with a kernel; the operator rejects the rest.
/// Sigmoid, LeakyRelu and Elu follow the CPU SIMD kernels' forms exactly so the
/// two routes agree on the special points (LeakyRelu at 0, Elu at 0).
__device__ inline float rnn_act(float x, int a, float alpha) noexcept
{
    switch (a) {
    case 0: // Sigmoid
        return act_sigmoid(x);
    case 1: // Tanh
        return act_tanh(x);
    case 2: // Relu
        return act_relu(x);
    case 3: // LeakyRelu
        return act_leaky_relu(x, alpha);
    case 4: // Elu
        return act_elu(x, alpha);
    default:
        return x;
    }
}

/// The pre-activation bound ONNX calls `clip`; 0 disables it.
__device__ inline float rnn_clip(float x, float clip) noexcept
{
    return clip > 0.0f ? fminf(fmaxf(x, -clip), clip) : x;
}

template <class T> __device__ inline float ld(const T* p, int64_t i) noexcept
{
    return s_load(p + i);
}

template <class T, PhaseKind Kind> __global__ void recurrent_step_kernel(StepParams<T> s)
{
    const int64_t total = s.batch * s.hidden;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t b = idx / s.hidden;
    const int64_t h = idx - b * s.hidden;
    T* const hn_row = s.h_next + b * s.hidden;
    T* const y_row = s.y != nullptr ? s.y + b * s.y_ld : nullptr;

    if (s.seq_len != nullptr && s.t >= s.seq_len[b]) {
        // Past its length a row holds its state and writes Y = 0; the state
        // buffers are swapped every step, so the copy is what preserves it.
        hn_row[h] = s.h_prev[b * s.hidden + h];
        if (s.c_next != nullptr) {
            s.c_next[b * s.hidden + h] = s.c_prev[b * s.hidden + h];
        }
        if (y_row != nullptr) {
            s_store(y_row + h, 0.0f);
        }
        return;
    }

    const int64_t row = b * s.gate_row;
    const int64_t c = s.col_base + h;
    const T* const proj = s.proj + row;
    const T* const rec = s.rec + row;

    // Gate g's pre-activation: projection + recurrent product + Wb. Rb is read
    // separately because a linear_before_reset GRU adds it to the recurrent
    // product instead.
    const auto pre = [&](int64_t g) {
        const int64_t at = c + g * s.hidden;
        return ld(proj, at) + ld(rec, g * s.hidden + h) +
               (s.wb != nullptr ? s_load(s.wb + at) : 0.0f);
    };
    const auto r_bias = [&](int64_t g) {
        return s.rb != nullptr ? s_load(s.rb + c + g * s.hidden) : 0.0f;
    };

    const float h_prev = ld(s.h_prev + b * s.hidden, h);

    if constexpr (Kind == PhaseKind::Rnn) {
        const float v =
            rnn_act(rnn_clip(pre(0) + r_bias(0), s.clip), s.act_g, s.alpha_g);
        s_store(hn_row + h, v);
        if (y_row != nullptr) {
            s_store(y_row + h, v);
        }

    } else if constexpr (Kind == PhaseKind::Lstm) {
        // ONNX gate order is i, o, f, c.
        const float vi = rnn_act(rnn_clip(pre(0) + r_bias(0), s.clip), s.act_f, s.alpha_f);
        const float vo = rnn_act(rnn_clip(pre(1) + r_bias(1), s.clip), s.act_f, s.alpha_f);
        const float vf =
            s.input_forget ? 1.0f - vi
                           : rnn_act(rnn_clip(pre(2) + r_bias(2), s.clip), s.act_f, s.alpha_f);
        const float vc = rnn_act(rnn_clip(pre(3) + r_bias(3), s.clip), s.act_g, s.alpha_g);
        const float c_prev = ld(s.c_prev + b * s.hidden, h);
        const float cell = vf * c_prev + vi * vc;
        s_store(s.c_next + b * s.hidden + h, cell);
        const float v = vo * rnn_act(cell, s.act_h, s.alpha_h);
        s_store(hn_row + h, v);
        if (y_row != nullptr) {
            s_store(y_row + h, v);
        }

    } else if constexpr (Kind == PhaseKind::GruAll) {
        // ONNX gate order is z, r, h. The h gate's recurrent term is the one r
        // scales, and linear_before_reset is why Rbh is added here rather than
        // folded into the projection.
        const float z =
            rnn_act(rnn_clip(pre(0) + r_bias(0), s.clip), s.act_f, s.alpha_f);
        const float r =
            rnn_act(rnn_clip(pre(1) + r_bias(1), s.clip), s.act_f, s.alpha_f);
        const int64_t at = c + 2 * s.hidden;
        const float ph = ld(proj, at) + (s.wb != nullptr ? s_load(s.wb + at) : 0.0f);
        const float rh = ld(rec, 2 * s.hidden + h) +
                         (s.rb != nullptr ? s_load(s.rb + at) : 0.0f);
        const float vh = rnn_act(rnn_clip(ph + r * rh, s.clip), s.act_g, s.alpha_g);
        const float v = z * h_prev + (1.0f - z) * vh;
        s_store(hn_row + h, v);
        if (y_row != nullptr) {
            s_store(y_row + h, v);
        }

    } else if constexpr (Kind == PhaseKind::GruZr) {
        // z and r, and the h~ phase's operand r ⊙ H_{t-1}. No state or Y write:
        // the step is only half finished.
        const float z =
            rnn_act(rnn_clip(pre(0) + r_bias(0), s.clip), s.act_f, s.alpha_f);
        const float r =
            rnn_act(rnn_clip(pre(1) + r_bias(1), s.clip), s.act_f, s.alpha_f);
        s_store(s.zb + b * s.hidden + h, z);
        s_store(s.aux + b * s.hidden + h, r * h_prev);

    } else { // GruH
        const float vh =
            rnn_act(rnn_clip(pre(0) + r_bias(0), s.clip), s.act_g, s.alpha_g);
        const float z = ld(s.zb + b * s.hidden, h);
        const float v = z * h_prev + (1.0f - z) * vh;
        s_store(hn_row + h, v);
        if (y_row != nullptr) {
            s_store(y_row + h, v);
        }
    }
}

// =========================================================================
//  Fused persistent timeline
// =========================================================================

/// One block owns one batch row's whole recurrent timeline. The hidden (and
/// cell) state lives in shared memory, every timestep's recurrent product is a
/// warp-dot over the shared state and the caller's R rows, and the gate math
/// updates the state in place. The old route launched a dense GEMM plus a step
/// kernel per timestep (and twice that for GRU without linear_before_reset);
/// for a 50-step bidirectional LSTM that is two hundred launches of tiny work.
/// A fused timeline is one launch per direction (per projection chunk), so the
/// sequential latency is the arithmetic and the R stream, not the launch floor.
enum class FusedKind : uint8_t { Rnn, Lstm, GruLbr, GruBase };

template <class T> struct FusedParams {
    const T* proj = nullptr; ///< chunk base: [nrows][batch][gate_row]
    const T* r = nullptr;    ///< this direction's [gate_row][r_ld]
    int64_t r_ld = 0;
    const T* wb = nullptr; ///< this direction's input bias, or null
    const T* rb = nullptr; ///< this direction's recurrent bias, or null
    const T* h_in = nullptr;
    int64_t h_in_ld = 0;
    const T* c_in = nullptr; ///< LSTM only
    int64_t c_in_ld = 0;
    T* h_out = nullptr; ///< dense [batch][hidden] scratch carrying state across chunks
    T* c_out = nullptr;
    const int32_t* seq_len = nullptr;
    T* y = nullptr;
    int64_t y_ld = 0;
    int64_t batch = 0, hidden = 0, gate_row = 0;
    int64_t directions = 1, dir = 0;
    int64_t t0 = 0, nrows = 0;
    int fwd = 1;
    float clip = 0.0f;
    int act_f = 0, act_g = 1, act_h = 1;
    float alpha_f = 0.0f, alpha_g = 0.0f, alpha_h = 0.0f;
    int input_forget = 0;
};

/// `rows` dot products of the shared vector `vec` against rows of `rbase`.
/// One warp owns one row, so the R loads are contiguous across lanes and the
/// shared vector is broadcast-free bank access; the result is rounded to T
/// into `rec`, matching the dense GEMM's T output before the gate pass.
template <class T>
__device__ inline void fused_warp_dot_rows(const T* __restrict__ vec,
                                           const T* __restrict__ rbase, int64_t r_ld,
                                           int64_t rows, int64_t hidden, T* __restrict__ rec)
{
    const int64_t warp = int64_t(threadIdx.x) >> 5;
    const int64_t lane = int64_t(threadIdx.x) & 31;
    const int64_t nwarps = int64_t(blockDim.x) >> 5;
    for (int64_t n = warp; n < rows; n += nwarps) {
        const T* const row = rbase + n * r_ld;
        float sum = 0.0f;
        for (int64_t k = lane; k < hidden; k += 32) {
            sum += s_load(vec + k) * s_load(row + k);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            s_store(rec + n, sum);
        }
    }
}

template <class T, FusedKind Kind>
__global__ void recurrent_fused_kernel(FusedParams<T> s)
{
    extern __shared__ unsigned char smem[];
    const int64_t b = int64_t(blockIdx.x);
    constexpr int64_t kGates = Kind == FusedKind::Rnn    ? 1
                               : Kind == FusedKind::Lstm ? 4
                                                         : 3;
    const int64_t H = s.hidden;
    T* const h_a = reinterpret_cast<T*>(smem);
    T* const h_b = h_a + H;
    int64_t off = 2 * H;
    T* c_a = nullptr;
    T* c_b = nullptr;
    if constexpr (Kind == FusedKind::Lstm) {
        c_a = reinterpret_cast<T*>(smem) + off;
        c_b = c_a + H;
        off += 2 * H;
    }
    T* const rec = reinterpret_cast<T*>(smem) + off;
    off += kGates * H;
    T* zb = nullptr;
    T* aux = nullptr;
    if constexpr (Kind == FusedKind::GruBase) {
        zb = reinterpret_cast<T*>(smem) + off;
        aux = zb + H;
        off += 2 * H;
    }
    (void)off;

    for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
        s_store(h_a + h, s.h_in != nullptr ? s_load(s.h_in + b * s.h_in_ld + h) : 0.0f);
        if constexpr (Kind == FusedKind::Lstm) {
            s_store(c_a + h, s.c_in != nullptr ? s_load(s.c_in + b * s.c_in_ld + h) : 0.0f);
        }
    }
    __syncthreads();

    T* hp = h_a;
    T* hn = h_b;
    T* cp = c_a;
    T* cn = c_b;

    for (int64_t i = 0; i < s.nrows; ++i) {
        const int64_t t = s.fwd ? (s.t0 + i) : (s.t0 + s.nrows - 1 - i);
        const bool active = s.seq_len == nullptr || t < s.seq_len[b];
        T* const yrow =
            s.y != nullptr ? s.y + ((t * s.directions + s.dir) * s.batch + b) * s.y_ld
                           : nullptr;
        if (!active) {
            if (yrow != nullptr) {
                for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
                    s_store(yrow + h, 0.0f);
                }
            }
            continue;
        }
        const int64_t local = t - s.t0;
        const T* const proj = s.proj + (local * s.batch + b) * s.gate_row;

        if constexpr (Kind == FusedKind::Rnn) {
            fused_warp_dot_rows<T>(hp, s.r, s.r_ld, H, H, rec);
            __syncthreads();
            for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
                const float pre =
                    s_load(proj + h) + s_load(rec + h) +
                    (s.wb != nullptr ? s_load(s.wb + h) : 0.0f) +
                    (s.rb != nullptr ? s_load(s.rb + h) : 0.0f);
                const float v =
                    rnn_act(rnn_clip(pre, s.clip), s.act_g, s.alpha_g);
                s_store(hn + h, v);
                if (yrow != nullptr) {
                    s_store(yrow + h, v);
                }
            }
        } else if constexpr (Kind == FusedKind::Lstm) {
            fused_warp_dot_rows<T>(hp, s.r, s.r_ld, 4 * H, H, rec);
            __syncthreads();
            for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
                const auto pre = [&](int64_t g) {
                    const int64_t at = g * H + h;
                    return s_load(proj + at) + s_load(rec + at) +
                           (s.wb != nullptr ? s_load(s.wb + at) : 0.0f) +
                           (s.rb != nullptr ? s_load(s.rb + at) : 0.0f);
                };
                const float vi =
                    rnn_act(rnn_clip(pre(0), s.clip), s.act_f, s.alpha_f);
                const float vo =
                    rnn_act(rnn_clip(pre(1), s.clip), s.act_f, s.alpha_f);
                const float vf =
                    s.input_forget
                        ? 1.0f - vi
                        : rnn_act(rnn_clip(pre(2), s.clip), s.act_f, s.alpha_f);
                const float vc =
                    rnn_act(rnn_clip(pre(3), s.clip), s.act_g, s.alpha_g);
                const float cell = vf * s_load(cp + h) + vi * vc;
                s_store(cn + h, cell);
                const float v = vo * rnn_act(cell, s.act_h, s.alpha_h);
                s_store(hn + h, v);
                if (yrow != nullptr) {
                    s_store(yrow + h, v);
                }
            }
        } else if constexpr (Kind == FusedKind::GruLbr) {
            fused_warp_dot_rows<T>(hp, s.r, s.r_ld, 3 * H, H, rec);
            __syncthreads();
            for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
                const auto pre = [&](int64_t g) {
                    const int64_t at = g * H + h;
                    return s_load(proj + at) + s_load(rec + at) +
                           (s.wb != nullptr ? s_load(s.wb + at) : 0.0f) +
                           (s.rb != nullptr ? s_load(s.rb + at) : 0.0f);
                };
                const float z =
                    rnn_act(rnn_clip(pre(0), s.clip), s.act_f, s.alpha_f);
                const float r =
                    rnn_act(rnn_clip(pre(1), s.clip), s.act_f, s.alpha_f);
                const int64_t at = 2 * H + h;
                const float ph =
                    s_load(proj + at) + (s.wb != nullptr ? s_load(s.wb + at) : 0.0f);
                const float rh =
                    s_load(rec + at) + (s.rb != nullptr ? s_load(s.rb + at) : 0.0f);
                const float vh =
                    rnn_act(rnn_clip(ph + r * rh, s.clip), s.act_g, s.alpha_g);
                const float v = z * s_load(hp + h) + (1.0f - z) * vh;
                s_store(hn + h, v);
                if (yrow != nullptr) {
                    s_store(yrow + h, v);
                }
            }
        } else {
            fused_warp_dot_rows<T>(hp, s.r, s.r_ld, 2 * H, H, rec);
            __syncthreads();
            for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
                const auto pre = [&](int64_t g) {
                    const int64_t at = g * H + h;
                    return s_load(proj + at) + s_load(rec + at) +
                           (s.wb != nullptr ? s_load(s.wb + at) : 0.0f) +
                           (s.rb != nullptr ? s_load(s.rb + at) : 0.0f);
                };
                const float z =
                    rnn_act(rnn_clip(pre(0), s.clip), s.act_f, s.alpha_f);
                const float r =
                    rnn_act(rnn_clip(pre(1), s.clip), s.act_f, s.alpha_f);
                s_store(zb + h, z);
                s_store(aux + h, r * s_load(hp + h));
            }
            __syncthreads();
            fused_warp_dot_rows<T>(aux, s.r + 2 * H * s.r_ld, s.r_ld, H, H, rec);
            __syncthreads();
            for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
                const int64_t at = 2 * H + h;
                const float pre =
                    s_load(proj + at) + s_load(rec + h) +
                    (s.wb != nullptr ? s_load(s.wb + at) : 0.0f) +
                    (s.rb != nullptr ? s_load(s.rb + at) : 0.0f);
                const float vh =
                    rnn_act(rnn_clip(pre, s.clip), s.act_g, s.alpha_g);
                const float z = s_load(zb + h);
                const float v = z * s_load(hp + h) + (1.0f - z) * vh;
                s_store(hn + h, v);
                if (yrow != nullptr) {
                    s_store(yrow + h, v);
                }
            }
        }
        __syncthreads();
        T* tmp = hp;
        hp = hn;
        hn = tmp;
        if constexpr (Kind == FusedKind::Lstm) {
            tmp = cp;
            cp = cn;
            cn = tmp;
        }
    }

    for (int64_t h = threadIdx.x; h < H; h += blockDim.x) {
        if (s.h_out != nullptr) {
            s_store(s.h_out + b * H + h, s_load(hp + h));
        }
        if constexpr (Kind == FusedKind::Lstm) {
            if (s.c_out != nullptr) {
                s_store(s.c_out + b * H + h, s_load(cp + h));
            }
        }
    }
}

// =========================================================================
//  Fused persistent timeline across several SMs
// =========================================================================

/// The one-block timeline is launch-bound for tiny hidden sizes, but a wide
/// gate row (a 256-unit bidirectional LSTM is 4·256 × 256 per timestep) wants
/// the whole card. This variant splits the hidden axis across a cooperative
/// grid: every block owns a slice of the hidden units, keeps its cell slice
/// resident, streams only its slice of R, and meets the other slices once per
/// timestep at a grid barrier through the shared hidden buffer. Only the
/// one-phase kinds use it; the reset-before GRU's second phase needs the whole
/// reset vector before its product.
template <class T> struct FusedGridParams {
    const T* proj = nullptr;
    const T* r = nullptr;
    int64_t r_ld = 0;
    const T* wb = nullptr;
    const T* rb = nullptr;
    const T* h_in = nullptr;
    int64_t h_in_ld = 0;
    const T* c_in = nullptr;
    int64_t c_in_ld = 0;
    T* h_out = nullptr; ///< dense [batch][hidden]: also the pong buffer and final state
    T* h_alt = nullptr; ///< dense [batch][hidden]: ping buffer
    T* c_out = nullptr;
    const int32_t* seq_len = nullptr;
    T* y = nullptr;
    int64_t y_ld = 0;
    int64_t batch = 0, hidden = 0, gate_row = 0, h_blocks = 1;
    int64_t directions = 1, dir = 0;
    int64_t t0 = 0, nrows = 0;
    int fwd = 1;
    float clip = 0.0f;
    int act_f = 0, act_g = 1, act_h = 1;
    float alpha_f = 0.0f, alpha_g = 0.0f, alpha_h = 0.0f;
    int input_forget = 0;
};

template <class T, FusedKind Kind>
__global__ void recurrent_grid_kernel(FusedGridParams<T> s)
{
    extern __shared__ unsigned char smem[];
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();

    constexpr int64_t kGates = Kind == FusedKind::Rnn    ? 1
                               : Kind == FusedKind::Lstm ? 4
                                                         : 3;
    const int64_t h_blocks = s.h_blocks;
    const int64_t b = int64_t(blockIdx.x) / h_blocks;
    const int64_t bi = int64_t(blockIdx.x) - b * h_blocks;
    const int64_t H = s.hidden;
    const int64_t h_begin = (bi * H) / h_blocks;
    const int64_t h_end = ((bi + 1) * H) / h_blocks;
    const int64_t h_count = h_end - h_begin;

    T* const h_shared = reinterpret_cast<T*>(smem);
    T* const rec = h_shared + H;
    T* c_shared = nullptr;
    if constexpr (Kind == FusedKind::Lstm) {
        c_shared = rec + kGates * h_count;
        for (int64_t lh = threadIdx.x; lh < h_count; lh += blockDim.x) {
            const int64_t h = h_begin + lh;
            s_store(c_shared + lh,
                    s.c_in != nullptr ? s_load(s.c_in + b * s.c_in_ld + h) : 0.0f);
        }
    }

    const int64_t warp = int64_t(threadIdx.x) >> 5;
    const int64_t lane = int64_t(threadIdx.x) & 31;
    const int64_t nwarps = int64_t(blockDim.x) >> 5;

    for (int64_t i = 0; i < s.nrows; ++i) {
        const int64_t t = s.fwd ? (s.t0 + i) : (s.t0 + s.nrows - 1 - i);
        const bool active = s.seq_len == nullptr || t < s.seq_len[b];
        const bool src_init = i == 0;
        const bool src_alt = !src_init && (((i - 1) & 1) == 0);
        const T* const h_src = src_init ? s.h_in : (src_alt ? s.h_alt : s.h_out);
        const int64_t h_src_ld = src_init ? s.h_in_ld : H;
        T* const h_dst = ((i & 1) == 0) ? s.h_alt : s.h_out;

        for (int64_t k = threadIdx.x; k < H; k += blockDim.x) {
            s_store(h_shared + k,
                    h_src != nullptr ? s_load(h_src + b * h_src_ld + k) : 0.0f);
        }
        __syncthreads();

        T* const yrow =
            s.y != nullptr ? s.y + ((t * s.directions + s.dir) * s.batch + b) * s.y_ld
                           : nullptr;
        if (!active) {
            for (int64_t lh = threadIdx.x; lh < h_count; lh += blockDim.x) {
                const int64_t h = h_begin + lh;
                if (yrow != nullptr) {
                    s_store(yrow + h, 0.0f);
                }
                s_store(h_dst + b * H + h,
                        h_src != nullptr ? s_load(h_src + b * h_src_ld + h) : 0.0f);
            }
            grid.sync();
            continue;
        }

        const int64_t local = t - s.t0;
        const T* const proj = s.proj + (local * s.batch + b) * s.gate_row;

        const int64_t rows = kGates * h_count;
        for (int64_t n = warp; n < rows; n += nwarps) {
            const int64_t g = n / h_count;
            const int64_t lh = n - g * h_count;
            const int64_t h = h_begin + lh;
            const T* const row = s.r + (g * H + h) * s.r_ld;
            float sum = 0.0f;
            for (int64_t k = lane; k < H; k += 32) {
                sum += s_load(h_shared + k) * s_load(row + k);
            }
            sum = warp_reduce_sum(sum);
            if (lane == 0) {
                s_store(rec + n, sum);
            }
        }
        __syncthreads();

        if constexpr (Kind == FusedKind::Rnn) {
            for (int64_t lh = threadIdx.x; lh < h_count; lh += blockDim.x) {
                const int64_t h = h_begin + lh;
                const float pre =
                    s_load(proj + h) + s_load(rec + lh) +
                    (s.wb != nullptr ? s_load(s.wb + h) : 0.0f) +
                    (s.rb != nullptr ? s_load(s.rb + h) : 0.0f);
                const float v =
                    rnn_act(rnn_clip(pre, s.clip), s.act_g, s.alpha_g);
                s_store(h_dst + b * H + h, v);
                if (yrow != nullptr) {
                    s_store(yrow + h, v);
                }
            }
        } else if constexpr (Kind == FusedKind::Lstm) {
            for (int64_t lh = threadIdx.x; lh < h_count; lh += blockDim.x) {
                const int64_t h = h_begin + lh;
                const auto pre = [&](int64_t g) {
                    const int64_t at = g * H + h;
                    return s_load(proj + at) + s_load(rec + g * h_count + lh) +
                           (s.wb != nullptr ? s_load(s.wb + at) : 0.0f) +
                           (s.rb != nullptr ? s_load(s.rb + at) : 0.0f);
                };
                const float vi =
                    rnn_act(rnn_clip(pre(0), s.clip), s.act_f, s.alpha_f);
                const float vo =
                    rnn_act(rnn_clip(pre(1), s.clip), s.act_f, s.alpha_f);
                const float vf =
                    s.input_forget
                        ? 1.0f - vi
                        : rnn_act(rnn_clip(pre(2), s.clip), s.act_f, s.alpha_f);
                const float vc =
                    rnn_act(rnn_clip(pre(3), s.clip), s.act_g, s.alpha_g);
                const float cell = vf * s_load(c_shared + lh) + vi * vc;
                s_store(c_shared + lh, cell);
                const float v = vo * rnn_act(cell, s.act_h, s.alpha_h);
                s_store(h_dst + b * H + h, v);
                if (yrow != nullptr) {
                    s_store(yrow + h, v);
                }
            }
        } else { // GruLbr
            for (int64_t lh = threadIdx.x; lh < h_count; lh += blockDim.x) {
                const int64_t h = h_begin + lh;
                const auto pre = [&](int64_t g) {
                    const int64_t at = g * H + h;
                    return s_load(proj + at) + s_load(rec + g * h_count + lh) +
                           (s.wb != nullptr ? s_load(s.wb + at) : 0.0f) +
                           (s.rb != nullptr ? s_load(s.rb + at) : 0.0f);
                };
                const float z =
                    rnn_act(rnn_clip(pre(0), s.clip), s.act_f, s.alpha_f);
                const float r =
                    rnn_act(rnn_clip(pre(1), s.clip), s.act_f, s.alpha_f);
                const int64_t at = 2 * H + h;
                const float ph =
                    s_load(proj + at) + (s.wb != nullptr ? s_load(s.wb + at) : 0.0f);
                const float rh =
                    s_load(rec + 2 * h_count + lh) +
                    (s.rb != nullptr ? s_load(s.rb + at) : 0.0f);
                const float vh =
                    rnn_act(rnn_clip(ph + r * rh, s.clip), s.act_g, s.alpha_g);
                const float v = z * s_load(h_shared + h) + (1.0f - z) * vh;
                s_store(h_dst + b * H + h, v);
                if (yrow != nullptr) {
                    s_store(yrow + h, v);
                }
            }
        }
        grid.sync();
    }

    // The host expects the final state in h_out (the pong buffer); after an
    // odd number of steps it sits in h_alt. The last loop iteration ended in a
    // grid barrier, so the copy is safe.
    T* const final_h = ((s.nrows - 1) & 1) == 0 ? s.h_alt : s.h_out;
    if (final_h != s.h_out) {
        for (int64_t lh = threadIdx.x; lh < h_count; lh += blockDim.x) {
            const int64_t h = h_begin + lh;
            s_store(s.h_out + b * H + h, s_load(final_h + b * H + h));
        }
    }
    if constexpr (Kind == FusedKind::Lstm) {
        for (int64_t lh = threadIdx.x; lh < h_count; lh += blockDim.x) {
            const int64_t h = h_begin + lh;
            s_store(s.c_out + b * H + h, s_load(c_shared + lh));
        }
    }
}

// =========================================================================
//  State staging
// =========================================================================

/// h or c for one direction, widened into the dense [batch, hidden] state
/// buffer. A null source is all zeros, which is what ONNX's absent initial state
/// means.
template <class T>
__global__ void init_state_kernel(T* dst, const T* src, int64_t src_ld, int64_t hidden,
                                  int64_t total)
{
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    if (src == nullptr) {
        dst[i] = float_to_elem<T>(0.0f);
        return;
    }
    const int64_t b = i / hidden;
    dst[i] = src[b * src_ld + (i - b * hidden)];
}

/// The reverse: the state buffer out to the caller's [.., batch, hidden] row,
/// zeroing a length-0 sequence per ONNX's null_state_default_value.
template <class T>
__global__ void store_state_kernel(T* dst, int64_t dst_ld, const T* src, const int32_t* seq_len,
                                   int64_t hidden, int64_t total)
{
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const int64_t b = i / hidden;
    if (seq_len != nullptr && seq_len[b] == 0) {
        s_store(dst + b * dst_ld + (i - b * hidden), 0.0f);
        return;
    }
    dst[b * dst_ld + (i - b * hidden)] = src[i];
}

// =========================================================================
//  Host side
// =========================================================================

constexpr int64_t kAlign = 256;
constexpr int64_t kProjectionBudget = int64_t{8} << 20;

inline int64_t align_up(int64_t bytes) noexcept { return (bytes + kAlign - 1) / kAlign * kAlign; }

/// The scalar launch geometry for the elementwise passes.
inline int launch_blocks(int64_t total) noexcept
{
    return static_cast<int>((total + kCudaBlockSize - 1) / kCudaBlockSize);
}

/// The narrow products' split count, 0 when the automatic ladder should decide.
///
/// The loop's own rule sizes a split by K and the L2 planes and never looks at
/// N. A step's N is the gate row — H, 2·H or 4·H — and at H ≤ 512 that is a
/// handful of 128-column blocks, so the machine runs a fraction full and the
/// step costs more than its bytes. The rule here is blocks first: a split per
/// 128-column block up to 64 blocks in f32 and 128 in f16 (the 2-byte loop's
/// staging is half the bytes, so it fills deeper), rounded to a power of two
/// and capped by the k tiles' depth (a split below 128 k has nothing to
/// stream). Measured on this host at M=8, K=1024, against the automatic route:
/// f32 N=256 2.6x, 512 2.1x, 768 1.8x, 1024 1.7x, 1536 1.35x, 2048 1.19x;
/// f16 N=256 2.3x, 512 2.0x, 768 1.9x, 1024 1.8x, 1536 1.3x, 2048 1.18x.
/// f16 keeps the tiled engine above N=2048, and for a K under 1024 there too:
/// its narrower rows win once the column grid is wide.
inline int narrow_split_hint(int64_t m, int64_t k, int64_t n, DataType dt) noexcept
{
    if (m < 1 || m > 16 || n < 1 || k < 256) {
        return 0;
    }
    int64_t target;
    if (dt == DataType::f32) {
        target = 8192;
    } else if (dt == DataType::f16) {
        if (n > 2048 || (n > 1536 && k < 1024)) {
            return 0;
        }
        target = 16384;
    } else {
        return 0;
    }
    int64_t splits = (target + n - 1) / n;
    int64_t pow2 = 1;
    while (pow2 < splits) {
        pow2 <<= 1;
    }
    splits = std::min<int64_t>(std::min<int64_t>(pow2, 16), std::max<int64_t>(k / 128, 1));
    return splits >= 2 ? static_cast<int>(splits) : 0;
}

/// The second stream a bidirectional layer runs its other timeline on. One per
/// (host thread, device), so two threads never share an event and a device
/// switch picks that device's handles; the stream is non-blocking because a
/// blocking one would implicitly order against the legacy default stream, and
/// the two directions are joined with explicit events instead. Destroyed when
/// the thread exits (errors ignored: at process exit the runtime may already
/// be unloading).
struct AuxChannel {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    cudaEvent_t done = nullptr;
};

struct AuxChannelSet {
    static constexpr int kMaxDevices = 64;
    AuxChannel ch[kMaxDevices];
    bool tried[kMaxDevices] = {};

    ~AuxChannelSet() {
        for (int d = 0; d < kMaxDevices; ++d) {
            AuxChannel& c = ch[d];
            if (c.ready != nullptr) { (void)cudaEventDestroy(c.ready); }
            if (c.done != nullptr) { (void)cudaEventDestroy(c.done); }
            if (c.stream != nullptr) { (void)cudaStreamDestroy(c.stream); }
        }
        (void)cudaGetLastError();
    }

    AuxChannel* get(int dev) {
        if (dev < 0 || dev >= kMaxDevices) {
            return nullptr;
        }
        if (!tried[dev]) {
            tried[dev] = true;
            AuxChannel& c = ch[dev];
            if (cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void)cudaGetLastError();
                c.stream = nullptr;
                return nullptr;
            }
            if (cudaEventCreateWithFlags(&c.ready, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&c.done, cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                if (c.ready != nullptr) { (void)cudaEventDestroy(c.ready); }
                if (c.done != nullptr) { (void)cudaEventDestroy(c.done); }
                (void)cudaStreamDestroy(c.stream);
                c.ready = nullptr;
                c.done = nullptr;
                c.stream = nullptr;
                return nullptr;
            }
        }
        return ch[dev].stream != nullptr ? &ch[dev] : nullptr;
    }
};

inline AuxChannel* aux_channel_for_current_device()
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    thread_local AuxChannelSet channels;
    return channels.get(dev);
}

// =========================================================================
//  W8A8 — the two products on the int8 MMA
// =========================================================================

/// One direction's slice of a weight's per-gate-row table: its own when the
/// table spans every direction, else the shared one.
inline RowScales weight_scales(const QuantParams& q, int64_t d, int64_t per_dir) noexcept
{
    RowScales r;
    if (q.scale_data == nullptr) {
        r.scalar = q.scale;
    } else {
        r.rows = (q.num_scales > per_dir) ? q.scale_data + d * per_dir : q.scale_data;
    }
    return r;
}

/// The quantized layer's operands, resolved once per call.
struct Q8Plan {
    const int8_t* w = nullptr;
    const int8_t* r = nullptr;
    int64_t w_ld = 0;
    int64_t r_ld = 0;
    QuantParams wq;
    QuantParams rq;
    bool x_s8 = false;
    const int8_t* x8 = nullptr;
    RowScales x_scales;
};

/// The dequantizing epilogue's kind and the storage its A is quantized to.
template <class T> constexpr I8OutKind q8_kind() noexcept
{
    if constexpr (std::is_same_v<T, float>) {
        return I8OutKind::F32;
    } else if constexpr (std::is_same_v<T, __half>) {
        return I8OutKind::F16;
    } else {
        return I8OutKind::BF16;
    }
}

template <class T> constexpr DataType q8_dtype() noexcept
{
    if constexpr (std::is_same_v<T, float>) {
        return DataType::f32;
    } else if constexpr (std::is_same_v<T, __half>) {
        return DataType::f16;
    } else {
        return DataType::bf16;
    }
}

/// One product: A is the s8 activation at `a8` (row stride `a_ld`) or fp rows
/// quantized here into `aq` with the dynamic per-row scales `as`; B is the
/// weight's k-major s8 rows at `b`; the int32 accumulate is dequantized into
/// `c`. Both parameter pairs are symmetric, as the operator requires.
template <class T>
Status q8_gemm(const int8_t* a8, const T* a_fp, int64_t rows, int64_t k, int64_t a_ld,
               int8_t* aq, float* as, const RowScales& a_scales, const int8_t* b, int64_t n,
               int64_t ldb, const RowScales& b_scales, T* c, int64_t ldc, cudaStream_t stream)
{
    GemmI8Params q;
    if (a8 != nullptr) {
        q.g.a = a8;
        q.g.lda = a_ld;
        // Host metadata: the engine stages it for the device.
        q.sc_a = a_scales.rows;
        q.sc_a_scalar = a_scales.scalar;
    } else {
        const Status st = qrows::quantize_dynamic(q8_dtype<T>(), a_fp, rows, k, a_ld, aq, as,
                                                  stream);
        if (!is_ok(st)) {
            return st;
        }
        q.g.a = aq;
        q.g.lda = k;
        q.sc_a = as;
        q.sc_a_scalar = 1.0f;
        q.sc_a_device = true;
    }
    q.g.b = b;
    q.g.c = c;
    q.g.m = static_cast<int>(rows);
    q.g.n = static_cast<int>(n);
    q.g.k = static_cast<int>(k);
    q.g.ldb = ldb;
    q.g.ldc = ldc;
    q.sc_b = b_scales.rows;
    q.sc_b_scalar = b_scales.scalar;
    q.out = q8_kind<T>();
    return dense_gemm_i8_status(q, DataType::s8, /*trans_a=*/false, /*trans_b=*/true, stream);
}

/// The input projection over one chunk: [nrows·B, I] × [G·H, I]ᵀ.
template <class T>
Status q8_project(const Q8Plan& q8, int64_t x_ld, const int8_t* x8, const T* x_fp, int64_t t0,
                  int64_t nrows, int64_t B, int64_t I, int64_t gate_row, int64_t d, T* proj,
                  int8_t* aq, float* as, cudaStream_t stream)
{
    const int64_t row0 = t0 * B;
    RowScales xs;
    if (x8 != nullptr) {
        xs = q8.x_scales;
        if (xs.rows != nullptr) {
            xs.rows += row0;
        }
    }
    const int8_t* w_dir = q8.w + d * gate_row * q8.w_ld;
    return q8_gemm<T>(x8 != nullptr ? x8 + row0 * x_ld : nullptr,
                      x_fp != nullptr ? x_fp + row0 * x_ld : nullptr, nrows * B, I, x_ld, aq,
                      as, xs, w_dir, gate_row, q8.w_ld, weight_scales(q8.wq, d, gate_row), proj,
                      gate_row, stream);
}

/// One phase's recurrent product: [B, H] × [gates·H, H]ᵀ into `rec`'s slice.
template <class T>
Status q8_rec(const Q8Plan& q8, const T* a, int64_t B, int64_t H, int64_t gate_row,
              int64_t col_base, int64_t gates, int64_t d, T* rec, int8_t* aq, float* as,
              cudaStream_t stream)
{
    RowScales rs = weight_scales(q8.rq, d, gate_row);
    if (rs.rows != nullptr) {
        rs.rows += col_base;
    }
    // The recurrent product lands at the phase's own first columns, not at its
    // slice of the gate row: the step kernel reads `rec[g*H + h]` phase-locally
    // (only the projection buffer is indexed by the global column).
    const int8_t* r_dir = q8.r + d * gate_row * q8.r_ld + col_base * q8.r_ld;
    return q8_gemm<T>(nullptr, a, B, H, H, aq, as, RowScales{}, r_dir, gates * H, q8.r_ld, rs,
                      rec, gate_row, stream);
}

/// One phase of one timestep: the recurrent product on the dense engine — fp,
/// or the int8 one when the layer is quantized — then the fused gate pass.
template <class T>
Status run_phase(const RecurrentParams& p, PhaseKind kind, int64_t gates, int64_t gate_row,
                 int64_t col_base, const T* a, const T* r_dir, int64_t r_ld, T* rec, int64_t batch,
                 int64_t hidden, StepParams<T> s, const Q8Plan* q8, int64_t d, int8_t* aq,
                 float* as, cudaStream_t stream)
{
    Status st = Status::ok;
    if (q8 != nullptr) {
        st = q8_rec<T>(*q8, a, batch, hidden, gate_row, col_base, gates, d, rec, aq, as, stream);
    } else {
        GemmParams g;
        g.a = a;
        g.b = r_dir + (col_base * r_ld);
        g.c = rec;
        g.m = static_cast<int>(batch);
        g.n = static_cast<int>(gates * hidden);
        g.k = static_cast<int>(hidden);
        g.lda = hidden;
        g.ldb = r_ld;
        g.ldc = gate_row;
        g.epi.alpha = 1.0f;
        g.epi.beta = 0.0f;
        g.splits_hint = narrow_split_hint(batch, hidden, gates * hidden, p.dtype);
        st = dense_gemm_status(g, p.dtype, /*transpose_a=*/false, /*transpose_b=*/true, stream);
    }
    if (!is_ok(st)) {
        return st;
    }

    s.col_base = col_base;
    s.gates = gates;
    s.rec = rec;

    const int64_t total = batch * hidden;
    const int blocks = launch_blocks(total);
    switch (kind) {
    case PhaseKind::Rnn:
        recurrent_step_kernel<T, PhaseKind::Rnn><<<blocks, kCudaBlockSize, 0, stream>>>(s);
        break;
    case PhaseKind::Lstm:
        recurrent_step_kernel<T, PhaseKind::Lstm><<<blocks, kCudaBlockSize, 0, stream>>>(s);
        break;
    case PhaseKind::GruAll:
        recurrent_step_kernel<T, PhaseKind::GruAll><<<blocks, kCudaBlockSize, 0, stream>>>(s);
        break;
    case PhaseKind::GruZr:
        recurrent_step_kernel<T, PhaseKind::GruZr><<<blocks, kCudaBlockSize, 0, stream>>>(s);
        break;
    case PhaseKind::GruH:
        recurrent_step_kernel<T, PhaseKind::GruH><<<blocks, kCudaBlockSize, 0, stream>>>(s);
        break;
    }
    return cuda_launch_status();
}

/// The whole layer for one element type: resolve the views, carve one scratch
/// block, and walk every direction's timeline.
template <class T>
Status recurrent_impl(const RecurrentParams& p, std::span<TensorView> outputs,
                      std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const int64_t B = p.batch;
    const int64_t H = p.hidden;
    const int64_t I = p.input;
    const int64_t D = p.directions;
    const int64_t Tn = p.seq;
    if (B <= 0 || H <= 0 || I <= 0 || D <= 0) {
        return Status::ok;
    }
    if (B > INT_MAX || H > INT_MAX || I > INT_MAX || Tn > INT_MAX) {
        return Status::unsupported;
    }

    const TensorView& x = inputs[0];
    const TensorView& w = inputs[1];
    const TensorView& r = inputs[2];
    if (x.rank() < 3 || w.rank() < 3 || r.rank() < 3) {
        return Status::invalid_argument;
    }
    if (x.shape(0) != Tn || x.shape(1) != B || x.shape(2) != I) {
        return Status::invalid_argument;
    }

    const int64_t G = recurrent_gates(p.mode);
    const int64_t gate_row = G * H;
    // The GEMM front end is 32-bit in its shapes; a state or gate row that does
    // not fit is refused rather than truncated at the cast below.
    if (B * H > INT_MAX || B * gate_row > INT_MAX) {
        return Status::unsupported;
    }
    const bool lstm = p.mode == RecurrentMode::Lstm;
    const bool gru = p.mode == RecurrentMode::Gru;
    const bool lbr = gru && p.linear_before_reset;

    if (w.shape(0) != D || w.shape(1) != gate_row || w.shape(2) != I ||
        r.shape(0) != D || r.shape(1) != gate_row || r.shape(2) != H) {
        return Status::invalid_argument;
    }

    const TensorView* bias =
        (inputs.size() > 3 && !inputs[3].is_empty()) ? &inputs[3] : nullptr;
    const TensorView* seqv = (inputs.size() > 4 && !inputs[4].is_empty()) ? &inputs[4] : nullptr;
    const TensorView* init_h = (inputs.size() > 5 && !inputs[5].is_empty()) ? &inputs[5] : nullptr;
    const TensorView* init_c = (inputs.size() > 6 && !inputs[6].is_empty()) ? &inputs[6] : nullptr;

    if ((bias != nullptr && bias->data_type() != p.dtype) ||
        (seqv != nullptr && seqv->data_type() != DataType::s32) ||
        (init_h != nullptr && init_h->data_type() != p.dtype) ||
        (init_c != nullptr && init_c->data_type() != p.dtype)) {
        return Status::invalid_argument;
    }

    // W8A8: the weights are s8 and both products run on the int8 MMA. X is
    // float (quantized from its own rows) or s8 with its own scale table.
    const bool quant = p.weight_dtype == DataType::s8;
    Q8Plan q8;
    if (quant) {
        q8.w = w.ptr<int8_t>();
        q8.r = r.ptr<int8_t>();
        q8.w_ld = w.row_stride_elems();
        q8.r_ld = r.row_stride_elems();
        q8.wq = w.quant_params();
        q8.rq = r.quant_params();
        q8.x_s8 = x.data_type() == DataType::s8;
        q8.x8 = q8.x_s8 ? x.ptr<int8_t>() : nullptr;
        q8.x_scales = row_scales_of(x.quant_params(), Tn * B);
    }

    const T* const xp = q8.x_s8 ? nullptr : x.ptr<T>();
    const T* const wp = quant ? nullptr : w.ptr<T>();
    const T* const rp = quant ? nullptr : r.ptr<T>();
    const int64_t x_ld = x.row_stride_elems();
    const int64_t w_ld = quant ? q8.w_ld : w.row_stride_elems();
    const int64_t r_ld = quant ? q8.r_ld : r.row_stride_elems();

    const T* const bias_base = bias != nullptr ? bias->ptr<T>() : nullptr;
    const int64_t bias_ld = bias != nullptr ? bias->row_stride_elems() : 0;
    const int32_t* const seq_len = seqv != nullptr ? seqv->ptr<int32_t>() : nullptr;
    const T* const init_h_ptr = init_h != nullptr ? init_h->ptr<T>() : nullptr;
    const int64_t init_h_ld = init_h != nullptr ? init_h->row_stride_elems() : 0;
    const T* const init_c_ptr = init_c != nullptr ? init_c->ptr<T>() : nullptr;
    const int64_t init_c_ld = init_c != nullptr ? init_c->row_stride_elems() : 0;

    T* const y_base = !outputs[0].is_empty() ? outputs[0].ptr<T>() : nullptr;
    const int64_t y_ld = !outputs[0].is_empty() ? outputs[0].row_stride_elems() : 0;
    T* const yh_base =
        outputs.size() > 1 && !outputs[1].is_empty() ? outputs[1].ptr<T>() : nullptr;
    const int64_t yh_ld =
        outputs.size() > 1 && !outputs[1].is_empty() ? outputs[1].row_stride_elems() : 0;
    T* const yc_base =
        outputs.size() > 2 && !outputs[2].is_empty() ? outputs[2].ptr<T>() : nullptr;
    const int64_t yc_ld =
        outputs.size() > 2 && !outputs[2].is_empty() ? outputs[2].row_stride_elems() : 0;

    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    const int64_t esz = static_cast<int64_t>(sizeof(T));

    const bool grn = gru && !lbr; // the two-phase GRU
    const bool concurrent =
        D == 2 && nnops::detail::cuda_rnn_serial.load(std::memory_order_relaxed) == 0;
    // One block keeps a batch row's state resident for the whole chunk; the
    // shared-state floor only leaves the dense per-step route for very small
    // batches and hidden widths that fit the shared-memory budget.
    const int64_t fused_shared_elems =
        H * (2 + (lstm ? 2 : 0) + G + (grn ? 2 : 0));
    const int64_t fused_shared_bytes = fused_shared_elems * esz;
    // Fusing is a launch-overhead win for a short timeline and a small batch.
    // A wide hidden with several batch rows is better left to the dense step
    // GEMM, which reads R once per step for every row of the batch instead of
    // once per batch block.
    const bool use_fused = !quant && Tn > 0 && B <= 16 &&
                           fused_shared_bytes <= kCudaSmemBudget &&
                           !(B > 1 && H >= 128);

    // A wide timeline can split its hidden axis over several SMs with a
    // cooperative grid barrier per timestep. Keep the grid within one block per
    // SM so every block is resident, and leave the reset-before GRU on the
    // single-block route (its second phase needs the whole reset vector).
    bool use_grid = false;
    int64_t grid_h_blocks = 1;
    int64_t grid_shared_bytes = 0;
    if (use_fused && !grn && H >= 128) {
        int dev = 0;
        int sm_count = 0;
        int coop = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) ==
                cudaSuccess &&
            coop != 0 &&
            cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) ==
                cudaSuccess &&
            sm_count > 0) {
            const int64_t desired =
                std::min<int64_t>(16, std::max<int64_t>(1, H / 16));
            const int64_t max_by_sm = sm_count / std::max<int64_t>(B, 1);
            grid_h_blocks = std::min(desired, max_by_sm);
            if (grid_h_blocks >= 2 && H / grid_h_blocks >= 16) {
                const int64_t max_h = (H + grid_h_blocks - 1) / grid_h_blocks;
                grid_shared_bytes =
                    (H + G * max_h + (lstm ? max_h : 0)) * esz;
                use_grid = grid_shared_bytes <= kCudaSmemBudget;
            }
        }
    }

    // The projection buffer follows the CPU's L3 budget: a chunk is however many
    // timesteps keep [chunk·B, G·H] under the cap, plus the quantized route's
    // staged A and its per-row scale table. A bidirectional layer splits the cap
    // between its two running timelines.
    const int64_t row_bytes = gate_row * esz + (quant ? I + 4 : 0);
    int64_t chunk = kProjectionBudget / std::max<int64_t>(B * row_bytes, 1);
    if (concurrent) {
        chunk /= 2;
    }
    chunk = std::max<int64_t>(1, std::min<int64_t>(chunk, std::max<int64_t>(Tn, 1)));

    /// One direction's live buffers. A direction is a self-contained timeline
    /// (its own weight rows, its own state and Y rows), so a bidirectional
    /// layer gives each a set and runs both at once.
    struct Bufs {
        T* proj = nullptr;
        T* rec = nullptr;
        T* h_a = nullptr;
        T* h_b = nullptr;
        T* c_a = nullptr; ///< LSTM only
        T* c_b = nullptr;
        T* zb = nullptr;  ///< GRU (lbr = 0) only
        T* aux = nullptr;
        int8_t* proj_a = nullptr; ///< W8A8: the chunk's quantized A
        float* proj_s = nullptr;  ///< W8A8: its per-row scales
        int8_t* step_a = nullptr; ///< W8A8: the step's quantized A
        float* step_s = nullptr;  ///< W8A8: its per-row scales
    };
    const int nsets = concurrent ? 2 : 1;

    // Every region starts on the same 256 B bound, so the size is the sum of the
    // aligned region sizes — exactly what the carve below consumes.
    int64_t bytes = 0;
    const auto region = [&](int64_t elems) { bytes = align_up(bytes) + elems * esz; };
    const auto region_bytes = [&](int64_t nbytes) { bytes = align_up(bytes) + nbytes; };
    for (int set = 0; set < nsets; ++set) {
        region(chunk * B * gate_row);
        region(B * gate_row);
        region(B * H);
        region(B * H);
        if (lstm) {
            region(B * H);
            region(B * H);
        }
        if (grn) {
            region(B * H);
            region(B * H);
        }
        if (quant) {
            region_bytes(chunk * B * I);
            region_bytes(chunk * B * 4);
            region_bytes(B * H);
            region_bytes(B * 4);
        }
    }

    detail::GemmWorkspace ws = detail::gemm_workspace_alloc(bytes, stream);
    if (ws.ptr == nullptr) {
        return Status::out_of_memory;
    }

    char* base = static_cast<char*>(ws.ptr);
    int64_t used = 0;
    const auto take = [&](int64_t elems) -> T* {
        used = align_up(used);
        T* q = reinterpret_cast<T*>(base + used);
        used += elems * esz;
        return q;
    };
    const auto take_bytes = [&](int64_t nbytes, auto* tag) {
        used = align_up(used);
        void* q = base + used;
        used += nbytes;
        return static_cast<decltype(tag)>(q);
    };

    Bufs bufs[2];
    for (int set = 0; set < nsets; ++set) {
        Bufs& bu = bufs[set];
        bu.proj = take(chunk * B * gate_row);
        bu.rec = take(B * gate_row);
        bu.h_a = take(B * H);
        bu.h_b = take(B * H);
        bu.c_a = lstm ? take(B * H) : nullptr;
        bu.c_b = lstm ? take(B * H) : nullptr;
        bu.zb = grn ? take(B * H) : nullptr;
        bu.aux = grn ? take(B * H) : nullptr;
        if (quant) {
            bu.proj_a = take_bytes(chunk * B * I, static_cast<int8_t*>(nullptr));
            bu.proj_s = take_bytes(chunk * B * 4, static_cast<float*>(nullptr));
            bu.step_a = take_bytes(B * H, static_cast<int8_t*>(nullptr));
            bu.step_s = take_bytes(B * 4, static_cast<float*>(nullptr));
        }
    }

    const int64_t state_total = B * H;
    const int state_blocks = launch_blocks(state_total);

    // One direction's whole timeline on `s`: initialise, project chunk by chunk,
    // walk the timesteps, store the final state. It touches only its own Bufs
    // and the d-th rows of every operand, so two of these can run concurrently.
    const auto run_direction = [&](int64_t d, const Bufs& bu, cudaStream_t s) -> Status {
        T* h_prev = bu.h_a;
        T* h_next = bu.h_b;
        T* c_prev = bu.c_a;
        T* c_next = bu.c_b;

        if (!use_fused) {
            init_state_kernel<T><<<state_blocks, kCudaBlockSize, 0, s>>>(
                h_prev, init_h_ptr != nullptr ? init_h_ptr + d * B * init_h_ld : nullptr,
                init_h_ld, H, state_total);
            if (lstm) {
                init_state_kernel<T><<<state_blocks, kCudaBlockSize, 0, s>>>(
                    c_prev, init_c_ptr != nullptr ? init_c_ptr + d * B * init_c_ld : nullptr,
                    init_c_ld, H, state_total);
            }
            const Status launch_status = cuda_launch_status();
            if (!is_ok(launch_status)) {
                return launch_status;
            }
        }

        const bool fwd = (D > 1) ? (d == 0) : (p.direction != RnnDirection::Reverse);
        const int64_t nchunks = (Tn + chunk - 1) / chunk;
        const T* const w_dir = quant ? nullptr : wp + d * gate_row * w_ld;
        const T* const r_dir = quant ? nullptr : rp + d * gate_row * r_ld;
        const T* const wb_dir = bias_base != nullptr ? bias_base + d * bias_ld : nullptr;
        const T* const rb_dir = wb_dir != nullptr ? wb_dir + gate_row : nullptr;

        for (int64_t ch = 0; ch < nchunks; ++ch) {
            const int64_t t0 =
                fwd ? ch * chunk : std::max<int64_t>(0, Tn - (ch + 1) * chunk);
            const int64_t nrows = std::min<int64_t>(chunk, Tn - t0);
            if (nrows <= 0) {
                continue;
            }

            // The projection over the chunk: [nrows·B, I] × [G·H, I]^T.
            if (quant) {
                const Status st = q8_project<T>(q8, x_ld, q8.x8, xp, t0, nrows, B, I, gate_row,
                                                d, bu.proj, bu.proj_a, bu.proj_s, s);
                if (!is_ok(st)) {
                    return st;
                }
            } else {
                GemmParams g;
                g.a = xp + (t0 * B) * x_ld;
                g.b = w_dir;
                g.c = bu.proj;
                g.m = static_cast<int>(nrows * B);
                g.n = static_cast<int>(gate_row);
                g.k = static_cast<int>(I);
                g.lda = x_ld;
                g.ldb = w_ld;
                g.ldc = gate_row;
                g.epi.alpha = 1.0f;
                g.epi.beta = 0.0f;
                // At T = 1 the projection is a short-M product too, and the same
                // block-fill rule applies (a decode step's projection is half of
                // the call).
                g.splits_hint = narrow_split_hint(nrows * B, I, gate_row, p.dtype);
                const Status st = dense_gemm_status(g, p.dtype, /*transpose_a=*/false,
                                                    /*transpose_b=*/true, s);
                if (!is_ok(st)) {
                    return st;
                }
            }

            if (use_fused) {
                FusedParams<T> fp;
                fp.proj = bu.proj;
                fp.r = r_dir;
                fp.r_ld = r_ld;
                fp.wb = wb_dir;
                fp.rb = rb_dir;
                if (ch == 0) {
                    fp.h_in = init_h_ptr != nullptr
                                  ? init_h_ptr + d * B * init_h_ld
                                  : nullptr;
                    fp.h_in_ld = init_h_ld;
                    fp.c_in = (lstm && init_c_ptr != nullptr)
                                  ? init_c_ptr + d * B * init_c_ld
                                  : nullptr;
                    fp.c_in_ld = init_c_ld;
                } else {
                    fp.h_in = bu.h_a;
                    fp.h_in_ld = H;
                    fp.c_in = lstm ? bu.c_a : nullptr;
                    fp.c_in_ld = H;
                }
                fp.h_out = bu.h_a;
                fp.c_out = lstm ? bu.c_a : nullptr;
                fp.seq_len = seq_len;
                fp.y = y_base;
                fp.y_ld = y_ld;
                fp.batch = B;
                fp.hidden = H;
                fp.gate_row = gate_row;
                fp.directions = D;
                fp.dir = d;
                fp.t0 = t0;
                fp.nrows = nrows;
                fp.fwd = fwd ? 1 : 0;
                fp.clip = p.clip;
                fp.act_f = static_cast<int>(p.act_f);
                fp.act_g = static_cast<int>(p.act_g);
                fp.act_h = static_cast<int>(p.act_h);
                fp.alpha_f = p.alpha_f;
                fp.alpha_g = p.alpha_g;
                fp.alpha_h = p.alpha_h;
                fp.input_forget = p.input_forget ? 1 : 0;
                if (use_grid) {
                    FusedGridParams<T> gp;
                    gp.proj = bu.proj;
                    gp.r = r_dir;
                    gp.r_ld = r_ld;
                    gp.wb = wb_dir;
                    gp.rb = rb_dir;
                    gp.h_in = fp.h_in;
                    gp.h_in_ld = fp.h_in_ld;
                    gp.c_in = fp.c_in;
                    gp.c_in_ld = fp.c_in_ld;
                    gp.h_out = bu.h_a;
                    gp.h_alt = bu.h_b;
                    gp.c_out = lstm ? bu.c_a : nullptr;
                    gp.seq_len = seq_len;
                    gp.y = y_base;
                    gp.y_ld = y_ld;
                    gp.batch = B;
                    gp.hidden = H;
                    gp.gate_row = gate_row;
                    gp.h_blocks = grid_h_blocks;
                    gp.directions = D;
                    gp.dir = d;
                    gp.t0 = t0;
                    gp.nrows = nrows;
                    gp.fwd = fwd ? 1 : 0;
                    gp.clip = p.clip;
                    gp.act_f = static_cast<int>(p.act_f);
                    gp.act_g = static_cast<int>(p.act_g);
                    gp.act_h = static_cast<int>(p.act_h);
                    gp.alpha_f = p.alpha_f;
                    gp.alpha_g = p.alpha_g;
                    gp.alpha_h = p.alpha_h;
                    gp.input_forget = p.input_forget ? 1 : 0;
                    const int64_t max_h =
                        (H + grid_h_blocks - 1) / grid_h_blocks;
                    int threads = (G * max_h >= 64) ? 512 : 256;
                    const dim3 grid(
                        static_cast<unsigned>(B * grid_h_blocks));
                    const dim3 block(static_cast<unsigned>(threads));
                    const size_t smem =
                        static_cast<size_t>(grid_shared_bytes);
                    void* args[] = { &gp };
                    cudaError_t err = cudaSuccess;
                    if (p.mode == RecurrentMode::Rnn) {
                        err = cudaLaunchCooperativeKernel(
                            reinterpret_cast<void*>(
                                recurrent_grid_kernel<T, FusedKind::Rnn>),
                            grid, block, args, smem, s);
                    } else if (lstm) {
                        err = cudaLaunchCooperativeKernel(
                            reinterpret_cast<void*>(
                                recurrent_grid_kernel<T, FusedKind::Lstm>),
                            grid, block, args, smem, s);
                    } else {
                        err = cudaLaunchCooperativeKernel(
                            reinterpret_cast<void*>(
                                recurrent_grid_kernel<T, FusedKind::GruLbr>),
                            grid, block, args, smem, s);
                    }
                    if (err == cudaSuccess) {
                        continue;
                    }
                    // A cooperative launch can be refused by the driver even
                    // when the attribute is set; clear the error and finish
                    // this chunk on the single-block timeline.
                    cudaGetLastError();
                }
                const dim3 grid(static_cast<unsigned>(B));
                const size_t smem = static_cast<size_t>(fused_shared_bytes);
                // One batch row is one block; widen the block toward the gate
                // row so the single-SM timeline has enough warps in flight to
                // stream R (a 1024-wide LSTM gate row gets 32 warps).
                int threads = kCudaBlockSize;
                while (threads < 1024 && threads < gate_row) {
                    threads <<= 1;
                }
                if (p.mode == RecurrentMode::Rnn) {
                    recurrent_fused_kernel<T, FusedKind::Rnn>
                        <<<grid, threads, smem, s>>>(fp);
                } else if (lstm) {
                    recurrent_fused_kernel<T, FusedKind::Lstm>
                        <<<grid, threads, smem, s>>>(fp);
                } else if (lbr) {
                    recurrent_fused_kernel<T, FusedKind::GruLbr>
                        <<<grid, threads, smem, s>>>(fp);
                } else {
                    recurrent_fused_kernel<T, FusedKind::GruBase>
                        <<<grid, threads, smem, s>>>(fp);
                }
                const Status launch_status = cuda_launch_status();
                if (!is_ok(launch_status)) {
                    return launch_status;
                }
                continue;
            }

            const int64_t t_step = fwd ? 1 : -1;
            const int64_t t_first = fwd ? t0 : t0 + nrows - 1;

            for (int64_t i = 0; i < nrows; ++i) {
                const int64_t t = t_first + i * t_step;
                const T* const ip = bu.proj + ((t - t0) * B) * gate_row;
                T* const y_row =
                    y_base != nullptr ? y_base + ((t * D + d) * B) * y_ld : nullptr;

                const int64_t nphases = num_phases(p.mode, lbr);
                for (int64_t ph = 0; ph < nphases; ++ph) {
                    const PhaseKind kind = phase_kind(p.mode, lbr, ph);
                    const int64_t gates = phase_gates(kind);
                    const int64_t col_base = phase_gate_offset(p.mode, lbr, ph) * H;

                    StepParams<T> step;
                    step.batch = B;
                    step.hidden = H;
                    step.gate_row = gate_row;
                    step.col_base = col_base;
                    step.gates = gates;
                    step.proj = ip;
                    step.rec = bu.rec;
                    step.wb = wb_dir;
                    step.rb = rb_dir;
                    step.h_prev = h_prev;
                    step.h_next = h_next;
                    step.c_prev = c_prev;
                    step.c_next = c_next;
                    step.zb = bu.zb;
                    step.aux = bu.aux;
                    step.y = y_row;
                    step.y_ld = y_ld;
                    step.seq_len = seq_len;
                    step.t = t;
                    step.clip = p.clip;
                    step.act_f = static_cast<int>(p.act_f);
                    step.act_g = static_cast<int>(p.act_g);
                    step.act_h = static_cast<int>(p.act_h);
                    step.alpha_f = p.alpha_f;
                    step.alpha_g = p.alpha_g;
                    step.alpha_h = p.alpha_h;
                    step.input_forget = p.input_forget ? 1 : 0;
                    step.lbr = lbr ? 1 : 0;

                    const T* const a = ph == 1 ? bu.aux : h_prev;
                    const Status st =
                        quant ? run_phase<T>(p, kind, gates, gate_row, col_base, a, nullptr, 0,
                                             bu.rec, B, H, step, &q8, d, bu.step_a, bu.step_s, s)
                              : run_phase<T>(p, kind, gates, gate_row, col_base, a, r_dir, r_ld,
                                             bu.rec, B, H, step, nullptr, 0, nullptr, nullptr,
                                             s);
                    if (!is_ok(st)) {
                        return st;
                    }
                }

                std::swap(h_prev, h_next);
                if (lstm) {
                    std::swap(c_prev, c_next);
                }
            }
        }

        if (yh_base != nullptr) {
            store_state_kernel<T><<<state_blocks, kCudaBlockSize, 0, s>>>(
                yh_base + (d * B) * yh_ld, yh_ld, h_prev, seq_len, H, state_total);
        }
        if (lstm && yc_base != nullptr) {
            store_state_kernel<T><<<state_blocks, kCudaBlockSize, 0, s>>>(
                yc_base + (d * B) * yc_ld, yc_ld, c_prev, seq_len, H, state_total);
        }
        return cuda_launch_status();
    };

    Status status = Status::ok;
    if (concurrent) {
        // The auxiliary stream is only usable outside a capture (creating or
        // forking a stream there is not part of the captured graph) and without
        // a caller scratch arena (its blocks are ordered on ctx.cuda_stream, not
        // on the auxiliary stream). Both fall back to running the two timelines
        // back to back on the caller's stream.
        AuxChannel* aux = (ctx.cuda_scratch == nullptr && !stream_is_capturing(stream))
                              ? aux_channel_for_current_device()
                              : nullptr;
        if (aux != nullptr && aux->stream != nullptr &&
            cudaEventRecord(aux->ready, stream) == cudaSuccess &&
            cudaStreamWaitEvent(aux->stream, aux->ready, 0) == cudaSuccess) {
            // Join the caller's stream first (the inputs may be produced by the
            // work ahead of this call), then give direction 1 its own stream and
            // make the caller's stream wait for it before returning.
            status = run_direction(0, bufs[0], stream);
            const Status st1 = run_direction(1, bufs[1], aux->stream);
            const cudaError_t done_err = cudaEventRecord(aux->done, aux->stream);
            const cudaError_t wait_err =
                done_err == cudaSuccess ? cudaStreamWaitEvent(stream, aux->done, 0)
                                        : done_err;
            if (done_err != cudaSuccess || wait_err != cudaSuccess) {
                (void)cudaGetLastError();
                if (is_ok(status)) {
                    status = cuda_error_status(done_err != cudaSuccess ? done_err : wait_err);
                }
            }
            if (is_ok(status) && !is_ok(st1)) {
                status = st1;
            }
        } else {
            (void)cudaGetLastError();
            for (int64_t d = 0; d < D && is_ok(status); ++d) {
                status = run_direction(d, bufs[d], stream);
            }
        }
    } else {
        for (int64_t d = 0; d < D && is_ok(status); ++d) {
            status = run_direction(d, bufs[0], stream);
        }
    }

    detail::gemm_workspace_free(ws, stream);
    return status;
}

} // namespace

Status recurrent_cuda(const RecurrentParams& params, std::span<TensorView> outputs,
                      std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    if (inputs.size() < 3 || outputs.empty()) {
        return Status::invalid_argument;
    }
    if (is_packed_recurrent(inputs[1].layout())) {
        return Status::unsupported;
    }

    const bool quant = params.weight_dtype == DataType::s8;
    if (quant) {
        // W8A8: both weights are s8, the activation is the compute dtype or s8
        // (whose compute dtype the operator resolves to f32), and the int8
        // engine's dequantize needs a 16-bit or f32 destination.
        if (params.dtype != DataType::f32 && params.dtype != DataType::f16 &&
            params.dtype != DataType::bf16) {
            return Status::unsupported;
        }
        if (inputs[1].data_type() != DataType::s8 || inputs[2].data_type() != DataType::s8) {
            return Status::unsupported;
        }
        const DataType xdt = inputs[0].data_type();
        if (xdt == DataType::s8 ? params.dtype != DataType::f32 : xdt != params.dtype) {
            return Status::unsupported;
        }
    } else {
        // The plain route: one dtype for the activation, the weights and the
        // compute.
        if (params.weight_dtype != params.dtype) {
            return Status::unsupported;
        }
        if (inputs[0].data_type() != params.dtype || inputs[1].data_type() != params.dtype ||
            inputs[2].data_type() != params.dtype) {
            return Status::unsupported;
        }
    }

    switch (params.dtype) {
    case DataType::f32:
        return recurrent_impl<float>(params, outputs, inputs, ctx);
    case DataType::f16:
        return recurrent_impl<__half>(params, outputs, inputs, ctx);
    case DataType::bf16:
        return recurrent_impl<__nv_bfloat16>(params, outputs, inputs, ctx);
    default:
        return Status::unsupported;
    }
}

} // namespace nnops::backend::cuda
