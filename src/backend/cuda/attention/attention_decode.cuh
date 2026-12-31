#pragma once
/// @file attention_decode.cuh
/// @brief Flash decoding — the single-query-row kernel, its split-KV form and
///        the merge pass that combines the partial softmaxes.
///
/// A decode step has one query row, so the tiled kernel would leave fifteen of
/// its sixteen row slots idle. Here the whole block works on that row, and it
/// reads K straight from global rather than staging it in shared.
///
/// Warp-local spans. Each warp owns its own interleaved slice of the block's
/// key span and runs the online softmax over it with no barrier at all: eight
/// keys a round, four lanes a key, and the value pass column-parallel over the
/// warp's own lanes. The block's only cross-warp step is the closing combine,
/// which folds `kWarps` partial states in shared memory. The earlier form ran
/// one block-wide round of sixty-four keys through shared P, and its recorded
/// cost is the reason for this one: a probe over the run length gave a slope of
/// 0.19 us a key against a 10 us launch intercept, and the value loop there
/// issued one dependent load per thread per key — about one load in flight per
/// warp, which leaves the part at ~170 GB/s whatever the cache hits. The
/// rewrite issues eight (K) and eight (V) per lane, vectorized, with every lane
/// of every warp busy.
///
/// One block per head *group*. The query heads that share a K/V head read the
/// same rows, so a block serves up to `kMaxHeadBatch` of them: the row reaches
/// `hb` dots before it is dropped, and the block's request count falls by `hb`.
/// That is the term the profile was left with — after the rewrite the GQA row
/// moves 719 GB/s of requests to an L2 that serves ~4x less of it — and the
/// measured sharing curve (H=8/Hkv=8 0.064 ms, H=32/Hkv=8 0.094, H=32/Hkv=1
/// 0.092 at the same run) is what says the redundancy, not the run, is the
/// remaining cost.
///
/// Split-KV. One block per (head, batch) is sixteen to thirty-two blocks on a
/// 38-SM part — a single wave whose per-block prologue and epilogue have
/// nothing to overlap. The run is cut into `splits` contiguous spans, one block
/// per (head, batch, split), each keeping its own online-softmax state:
///
///   m = max(max_s m_s, head sink)
///   l = Σ_s exp(m_s − m)  ·l_s + exp(sink − m)
///   o = (Σ_s exp(m_s − m)·o_s) / l · gate
///
/// A one-span call finishes in the kernel (the sink, the normalization and the
/// gate inline); more than one writes partials and a second block-per-(head,
/// batch) kernel merges them. The partials come from the GEMM's cudaMemPool
/// workspace (matmul/gemm_common.cuh), so a split decode allocates nothing.
///
/// The masks, additive bias, softcap, keep filter and int8 dequantization are
/// the ones attention_kernel.cuh applies.

#include "attention_common.cuh"
#include "detail/bench_knobs.hpp"
#include <algorithm>

namespace nnops::backend::cuda::attn {

/// Lanes that share one key's dot, the keys one warp covers in a round, the
/// warps a block runs, and the query heads a block serves at most. Fixed
/// rather than chosen per shape: the register dot makes a warp's footprint
/// independent of the round width, and the head bound is what keeps the
/// per-lane accumulators (heads × output groups × four columns) in registers.
constexpr int kLanesPerKey = 4;
constexpr int kWarps = kThreads / 32;
constexpr int kKeysPerWarp = 32 / kLanesPerKey;
constexpr int kKeysPerRound = kWarps * kKeysPerWarp;
constexpr int kMaxHeadBatch = 4;
constexpr int kMaxDecodeSplits = 32;
/// The automatic split choice stops here: on the two bench rows the fine sweep
/// reads 0.083 ms (GQA) and 0.030 (MLA) at eight splits, and worse at ten,
/// twelve and sixteen, so an automatic choice past eight is only prologue.
constexpr int kMaxAutoDecodeSplits = 8;
/// Output columns one lane owns are four; a warp therefore covers 128 and the
/// bound below is what a block's per-lane accumulator array holds.
constexpr int kMaxOutGroups = 4;

/// The per-split partial state. `m`/`l` are one float per (batch·head, split),
/// `o` is Dv floats per (split, batch, head). All null when the call fits in
/// one span.
struct DecodeSplits {
    int splits = 1;
    float* m = nullptr;
    float* l = nullptr;
    float* o = nullptr;
};

/// The merge pass needs the store geometry and the two per-head extras, not the
/// K/V description.
template <class T> struct DecodeMergeParams {
    int64_t B = 0, H = 0, Dv = 0;
    int64_t o_b = 0, o_h = 0;
    int64_t g_b = 0, g_h = 0;
    const void* sink = nullptr;
    const T* gate = nullptr;
    T* o = nullptr;
    int gate_act = 0;
    bool has_gate = false;
};

inline int64_t split_scratch_bytes(int64_t rows, int splits, int64_t dv)
{
    return rows * splits * 2 * static_cast<int64_t>(sizeof(float)) +
           rows * splits * dv * static_cast<int64_t>(sizeof(float));
}

/// Shared-memory bytes the decode kernel needs: `hb` staged query rows, the
/// per-(warp, head) value partials and the same shape of softmax state.
inline int64_t decode_smem_bytes(int64_t dqk, int64_t dv, int hb)
{
    const int64_t qs_stride = (dqk + 3) & ~static_cast<int64_t>(3);
    return static_cast<int64_t>(sizeof(float)) *
           (hb * qs_stride + static_cast<int64_t>(kWarps) * hb * dv + 2 * kWarps * hb);
}

/// Query heads one block serves: the block's K/V reads are shared by all of
/// them, so this is the traffic divisor, and it has to divide `group` (every
/// head of a block must sit under the same K/V head) while leaving room for the
/// partials in shared memory.
inline int decode_head_batch(int64_t group, int64_t dv)
{
    const int forced = ::nnops::detail::cuda_attn_headbatch.load(std::memory_order_relaxed);
    int hb = static_cast<int>(std::min<int64_t>(group, kMaxHeadBatch));
    if (forced > 0) {
        hb = std::min(forced, static_cast<int>(std::min<int64_t>(group, kMaxHeadBatch)));
    }
    hb = std::max(hb, 1);
    const int64_t budget = 24 * 1024 / static_cast<int64_t>(sizeof(float)); // 24 KB
    // Both conditions on every step: a width that does not divide the group
    // would put two K/V heads in one block, and the budget step must not walk
    // off the divisors.
    while (hb > 1 &&
           ((group % hb) != 0 ||
            (static_cast<int64_t>(kWarps) * hb * dv + 2 * kWarps * hb) > budget)) {
        --hb;
    }
    return hb;
}

// ============================================================
// Four elements of a K/V row, whatever their stored width
// ============================================================

/// The 4-wide row load behind the vector path. A lane's slice of a row is four
/// elements: a 16-byte load for f32 and an 8-byte one for the 2-byte types,
/// both of which the host only selects after checking the strides and the row
/// bases (`decode_vec_ok`).
template <class T> __device__ __forceinline__ float4 load_kv4(const T* p)
{
    if constexpr (std::is_same_v<T, float>) {
        return v4_load(p);
    } else if constexpr (std::is_same_v<T, __half>) {
        const uint2 raw = *reinterpret_cast<const uint2*>(p);
        const __half2 lo = *reinterpret_cast<const __half2*>(&raw.x);
        const __half2 hi = *reinterpret_cast<const __half2*>(&raw.y);
        const float2 a = __half22float2(lo);
        const float2 b = __half22float2(hi);
        return make_float4(a.x, a.y, b.x, b.y);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(p);
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        const float2 a = __bfloat1622float2(lo);
        const float2 b = __bfloat1622float2(hi);
        return make_float4(a.x, a.y, b.x, b.y);
    }
}

/// Whether a call may take the 4-wide loads: every row base has to be aligned
/// to the load's width and every sequence/head step has to keep it there. The
/// scalar path answers for the rest.
template <class P> inline bool decode_vec_ok(const P& p)
{
    if constexpr (P::kv8) {
        return false;
    } else {
        using KVT = typename P::KVT;
        constexpr int64_t units = 4; // elements per load, so strides in whole loads
        constexpr int64_t mask = static_cast<int64_t>(sizeof(KVT)) * 4 - 1;
        const auto ok = [](const void* ptr) {
            return (reinterpret_cast<uintptr_t>(ptr) & static_cast<uintptr_t>(mask)) == 0;
        };
        return p.k_s % units == 0 && p.k_h % units == 0 && p.k_b % units == 0 &&
               p.pk_s % units == 0 && p.pk_h % units == 0 && p.pk_b % units == 0 &&
               p.v_s % units == 0 && p.v_h % units == 0 && p.v_b % units == 0 &&
               p.pv_s % units == 0 && p.pv_h % units == 0 && p.pv_b % units == 0 &&
               (p.k == nullptr || ok(p.k)) && (p.v == nullptr || ok(p.v)) &&
               (p.pk == nullptr || ok(p.pk)) && (p.pv == nullptr || ok(p.pv));
    }
}

// ============================================================
// The kernel
// ============================================================

template <class T, bool KV8, bool VEC, int NQ, int HB>
__global__ void __launch_bounds__(kThreads) attention_decode_kernel(AttnParams<T, KV8> p,
                                                                  DecodeSplits s)
{
    using KVT = typename AttnParams<T, KV8>::KVT;
    extern __shared__ float smem[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane & (kLanesPerKey - 1); // this lane's quarter of a dot
    const int slot = lane / kLanesPerKey;    // key slot inside the warp
    const int64_t b = blockIdx.y;
    const int64_t sp = blockIdx.z;
    constexpr int hb = HB;                        // query heads this block serves
    const int64_t h0 = blockIdx.x * hb;
    const int64_t hkv = h0 / p.group;

    const int qs_stride = (static_cast<int>(p.Dqk) + 3) & ~3; // whole 4-cell loads
    float* Qs = smem;                          // hb x qs_stride
    float* Wo = Qs + hb * qs_stride;           // kWarps x hb x Dv
    float* wm = Wo + kWarps * hb * p.Dv;       // 2 x hb x kWarps: maxima, sums

    const int64_t run = run_length(p.run_ptr, b, p.Sk, p.run_plus_one);
    const int64_t pos0 = p.pos_ids != nullptr ? p.pos_ids[b] : p.position_offset;
    const int64_t q0 = attention_q0(pos0, run, p.Sq);
    const int64_t sink_n = attention_sink_prefix(p.window, p.sink_tokens, run);

    // The single query row is row 0 of the call; its absolute position fixes
    // the causal/window/sink bounds.
    const int64_t hi = attention_causal_limit(p.causal, q0, 0, run);
    const int64_t lo = attention_key_lo(p.causal, p.window, q0, 0, run);

    // This block's span of the visible run. A batch whose run ends before the
    // span contributes nothing (its m stays -FLT_MAX and the merge weights it
    // out), so a run shorter than the capacity costs a launch, not an answer.
    const int64_t span = (hi + s.splits - 1) / s.splits;
    const int64_t j_lo = sp * span;
    const int64_t j_end = std::min(hi, j_lo + span);

    // This lane's quarter of the head width, rounded to whole 4-cell loads.
    const int dq = ((static_cast<int>(p.Dqk) + kLanesPerKey - 1) / kLanesPerKey + 3) & ~3;
    const int d0 = std::min(g * dq, static_cast<int>(p.Dqk));
    const int d1 = std::min(d0 + dq, static_cast<int>(p.Dqk));

    for (int hh = 0; hh < hb; ++hh) {
        for (int64_t d = tid; d < p.Dqk; d += kThreads) {
            Qs[hh * qs_stride + d] = s_load(p.q + b * p.q_b + (h0 + hh) * p.q_h + d);
        }
    }
    __syncthreads();

    constexpr int nq = NQ; // four output columns a lane
    const int dv = static_cast<int>(p.Dv);
    float o[HB][NQ][4];
#pragma unroll
    for (int hh = 0; hh < HB; ++hh) {
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            o[hh][i][0] = 0.0f;
            o[hh][i][1] = 0.0f;
            o[hh][i][2] = 0.0f;
            o[hh][i][3] = 0.0f;
        }
    }
    float m_w[HB];
    float l_w[HB];
    float pv[HB];
#pragma unroll
    for (int hh = 0; hh < HB; ++hh) {
        m_w[hh] = kNegInf;
        l_w[hh] = 0.0f;
        pv[hh] = 0.0f;
    }

    // ---- this warp's slice of the span, one round of eight keys at a time ----
    for (int64_t jb = j_lo + warp * kKeysPerWarp; jb < j_end; jb += kWarps * kKeysPerWarp) {
        const int64_t j = jb + slot;

        // One key per lane group, read straight from global and dotted against
        // every head of the block. A lane reads its quarter as 4-wide loads, so
        // the round leaves eight of them in flight.
        float a0[HB];
        float a1[HB];
        float a2[HB];
        float a3[HB];
#pragma unroll
        for (int hh = 0; hh < HB; ++hh) {
            a0[hh] = 0.0f;
            a1[hh] = 0.0f;
            a2[hh] = 0.0f;
            a3[hh] = 0.0f;
        }
        if (j < j_end) {
            const KVT* row = k_row(p, b, hkv, j);
            if (row != nullptr) {
                if constexpr (VEC) {
                    if ((p.Dqk & 15) == 0) {
                        // The four lanes of one key cover sixteen consecutive
                        // halves (32 B) each round: one full sector per key row
                        // instead of four partial ones, and the four Q float4
                        // broadcasts land on four disjoint bank quads instead
                        // of the same four banks (the old d0 = g*32 mapping).
                        const int nch = static_cast<int>(p.Dqk) >> 2;
#pragma unroll 2
                        for (int ch = g; ch < nch; ch += kLanesPerKey) {
                            const int d = ch << 2;
                            const float4 k4 = load_kv4<KVT>(row + d);
#pragma unroll
                            for (int hh = 0; hh < HB; ++hh) {
                                if (hh >= hb) {
                                    continue;
                                }
                                const float4 q4 = *reinterpret_cast<const float4*>(
                                    Qs + hh * qs_stride + d);
                                a0[hh] += q4.x * k4.x;
                                a1[hh] += q4.y * k4.y;
                                a2[hh] += q4.z * k4.z;
                                a3[hh] += q4.w * k4.w;
                            }
                        }
                    } else {
                        int d = d0;
                        for (; d + 4 <= d1; d += 4) {
                            const float4 k4 = load_kv4<KVT>(row + d);
#pragma unroll
                            for (int hh = 0; hh < HB; ++hh) {
                                if (hh >= hb) {
                                    continue;
                                }
                                const float4 q4 = *reinterpret_cast<const float4*>(
                                    Qs + hh * qs_stride + d);
                                a0[hh] += q4.x * k4.x;
                                a1[hh] += q4.y * k4.y;
                                a2[hh] += q4.z * k4.z;
                                a3[hh] += q4.w * k4.w;
                            }
                        }
                        for (; d < d1; ++d) {
                            const float ke = kv_elem<AttnParams<T, KV8>>(row + d);
#pragma unroll
                            for (int hh = 0; hh < HB; ++hh) {
                                if (hh >= hb) {
                                    continue;
                                }
                                a0[hh] += Qs[hh * qs_stride + d] * ke;
                            }
                        }
                    }
                } else {
                    for (int d = d0; d < d1; ++d) {
                        const float ke = kv_elem<AttnParams<T, KV8>>(row + d);
#pragma unroll
                        for (int hh = 0; hh < HB; ++hh) {
                            if (hh >= hb) {
                                continue;
                            }
                            a0[hh] += Qs[hh * qs_stride + d] * ke;
                        }
                    }
                }
            }
        }

        // Fold the group, adjust each head's score, and run the round's online
        // softmax per head. Every lane runs the shuffles, so a partial round is
        // still a legal warp-wide exchange.
        float sc[HB];
#pragma unroll
        for (int hh = 0; hh < HB; ++hh) {
            sc[hh] = kNegInf;
            if (hh >= hb) {
                continue;
            }
            float acc = ((a0[hh] + a1[hh]) + (a2[hh] + a3[hh]));
            acc += __shfl_down_sync(0xffffffffu, acc, 1);
            acc += __shfl_down_sync(0xffffffffu, acc, 2);
            // The group's lane 0 owns the key's score from here on.
            if (j < j_end && g == 0) {
                const int64_t h = h0 + hh;
                float sv = acc * p.scale;
                if constexpr (KV8) {
                    sv *= kv_scale_at(p.kscale, p.scale_per_token, b, hkv, j, p.Hkv, p.Sk);
                }
                if (p.softcap_on) {
                    sv = p.softcap * tanhf(sv / p.softcap);
                }
                if (attention_key_visible(j, j_end, lo, sink_n)) {
                    if (p.has_keep) {
                        const int64_t koff = b * p.keep_b + j; // query row 0
                        if (p.keep[koff] == 0) {
                            sv = p.filter;
                        }
                    }
                    if (p.has_bias) {
                        sv += s_load(p.bias + b * p.bias_b + h * p.bias_h + j);
                    }
                    sc[hh] = sv;
                }
            }
            sc[hh] = __shfl_sync(0xffffffffu, sc[hh], lane & ~(kLanesPerKey - 1));
        }

#pragma unroll
        for (int hh = 0; hh < HB; ++hh) {
            if (hh >= hb) {
                continue;
            }
            float mt = sc[hh];
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 4));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 8));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 16));

            const float m_new = fmaxf(m_w[hh], mt);
            const float rs = (m_w[hh] == kNegInf) ? 0.0f : __expf(m_w[hh] - m_new);
            const float p_own = (m_new != kNegInf) ? __expf(sc[hh] - m_new) : 0.0f;
            float sum = p_own;
            sum += __shfl_xor_sync(0xffffffffu, sum, 4);
            sum += __shfl_xor_sync(0xffffffffu, sum, 8);
            sum += __shfl_xor_sync(0xffffffffu, sum, 16);
            m_w[hh] = m_new;
            l_w[hh] = l_w[hh] * rs + sum;
            pv[hh] = p_own;
#pragma unroll
            for (int i = 0; i < NQ; ++i) {
                o[hh][i][0] *= rs;
                o[hh][i][1] *= rs;
                o[hh][i][2] *= rs;
                o[hh][i][3] *= rs;
            }
        }

        // ---- P·V: four output columns a lane, the round's V rows read 4-wide ----
        if constexpr (VEC) {
            if (jb + kKeysPerWarp <= j_end) {
                const KVT* vp[kKeysPerWarp];
#pragma unroll
                for (int t = 0; t < kKeysPerWarp; ++t) {
                    vp[t] = v_row(p, b, hkv, jb + t);
                }
#pragma unroll
                for (int i = 0; i < NQ; ++i) {
                    const int d = 4 * lane + 128 * i;
                    const bool wide = (d + 4 <= dv);
                    const bool tail = (!wide && d < dv);
                    float4 a[HB];
#pragma unroll
                    for (int hh = 0; hh < HB; ++hh) {
                        a[hh] = make_float4(o[hh][i][0], o[hh][i][1], o[hh][i][2], o[hh][i][3]);
                    }
                    // The probability broadcasts stay outside the column test:
                    // a full-mask shuffle inside a lane-divergent branch hangs
                    // the warp whenever Dv does not cover all 32 lanes.
#pragma unroll
                    for (int t = 0; t < kKeysPerWarp; ++t) {
                        const int src = t * kLanesPerKey;
                        float pt[HB];
#pragma unroll
                        for (int hh = 0; hh < HB; ++hh) {
                            pt[hh] = __shfl_sync(0xffffffffu, pv[hh], src);
                        }
                        if (wide) {
                            const float4 v4 = load_kv4<KVT>(vp[t] + d);
#pragma unroll
                            for (int hh = 0; hh < HB; ++hh) {
                                if (hh < hb) {
                                    a[hh].x += pt[hh] * v4.x;
                                    a[hh].y += pt[hh] * v4.y;
                                    a[hh].z += pt[hh] * v4.z;
                                    a[hh].w += pt[hh] * v4.w;
                                }
                            }
                        } else if (tail) {
                            for (int e = 0; d + e < dv && e < 4; ++e) {
                                const float ve = kv_elem<AttnParams<T, KV8>>(vp[t] + d + e);
#pragma unroll
                                for (int hh = 0; hh < HB; ++hh) {
                                    if (hh < hb) {
                                        o[hh][i][e] += pt[hh] * ve;
                                    }
                                }
                            }
                        }
                    }
#pragma unroll
                    for (int hh = 0; hh < HB; ++hh) {
                        if (!wide) {
                            continue;
                        }
                        o[hh][i][0] = a[hh].x;
                        o[hh][i][1] = a[hh].y;
                        o[hh][i][2] = a[hh].z;
                        o[hh][i][3] = a[hh].w;
                    }
                }
                continue;
            }
        }
        // The scalar path: a partial round, or a call whose rows are not
        // aligned for a 4-wide load.
        for (int t = 0; t < kKeysPerWarp; ++t) {
            const int64_t jj = jb + t;
            float pt[HB];
            const int src = t * kLanesPerKey;
#pragma unroll
            for (int hh = 0; hh < HB; ++hh) {
                pt[hh] = __shfl_sync(0xffffffffu, pv[hh], src);
            }
            if (jj >= j_end) {
                continue;
            }
            const KVT* vrow = v_row(p, b, hkv, jj);
            if (vrow == nullptr) {
                continue;
            }
            if constexpr (KV8) {
                const float vs = kv_scale_at(p.vscale, p.vscale_per_token, b, hkv, jj, p.Hkv, p.Sk);
#pragma unroll
                for (int hh = 0; hh < HB; ++hh) {
                    pt[hh] *= vs;
                }
            }
#pragma unroll
            for (int i = 0; i < NQ; ++i) {
                const int d = 4 * lane + 128 * i;
                for (int e = 0; d + e < dv && e < 4; ++e) {
                    const float ve = kv_elem<AttnParams<T, KV8>>(vrow + d + e);
#pragma unroll
                    for (int hh = 0; hh < HB; ++hh) {
                        if (hh < hb) {
                            o[hh][i][e] += pt[hh] * ve;
                        }
                    }
                }
            }
        }
    }

    // ---- publish this warp's partials, then fold the block's ----
#pragma unroll
    for (int hh = 0; hh < HB; ++hh) {
        if (hh >= hb) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            const int d = 4 * lane + 128 * i;
            for (int e = 0; d + e < dv && e < 4; ++e) {
                Wo[(warp * hb + hh) * p.Dv + d + e] = o[hh][i][e];
            }
        }
        if (lane == 0) {
            wm[hh * kWarps + warp] = m_w[hh];
            wm[hb * kWarps + hh * kWarps + warp] = l_w[hh];
        }
    }
    __syncthreads();

    const bool single = (s.splits == 1);
#pragma unroll
    for (int hh = 0; hh < HB; ++hh) {
        if (hh >= hb) {
            continue;
        }
        float mg = kNegInf;
#pragma unroll
        for (int u = 0; u < kWarps; ++u) {
            mg = fmaxf(mg, wm[hh * kWarps + u]);
        }
        if (single && p.sink != nullptr) {
            mg = fmaxf(mg, s_load(static_cast<const T*>(p.sink) + h0 + hh));
        }
        float w[kWarps];
        float lsum = 0.0f;
#pragma unroll
        for (int u = 0; u < kWarps; ++u) {
            w[u] = (mg == kNegInf) ? 0.0f : __expf(wm[hh * kWarps + u] - mg);
            lsum += w[u] * wm[hb * kWarps + hh * kWarps + u];
        }
        if (single && p.sink != nullptr && mg != kNegInf) {
            lsum += __expf(s_load(static_cast<const T*>(p.sink) + h0 + hh) - mg);
        }

        const int64_t h = h0 + hh;
        T* orow = p.o + b * p.o_b + h * p.o_h; // query row 0
        const T* grow = p.has_gate ? p.gate + b * p.g_b + h * p.g_h : nullptr;

        if (single) {
            // ---- one span: head sink, normalization and gate close the call ----
            const float norm = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
#pragma unroll
            for (int i = 0; i < NQ; ++i) {
                const int d = 4 * lane + 128 * i;
                for (int e = 0; d + e < dv && e < 4; ++e) {
                    float val = 0.0f;
#pragma unroll
                    for (int u = 0; u < kWarps; ++u) {
                        val += w[u] * Wo[(u * hb + hh) * p.Dv + d + e];
                    }
                    val *= norm;
                    if (grow != nullptr) {
                        val *= gate_act_value(p.gate_act, s_load(grow + d + e));
                    }
                    s_store(orow + d + e, val);
                }
            }
            continue;
        }

        // ---- the partial state, in this split's own softmax scale ----
        if (tid == 0) {
            const int64_t idx = (b * p.H + h) * s.splits + sp;
            s.m[idx] = mg;
            s.l[idx] = lsum;
        }
        float* op = s.o + ((sp * p.B + b) * p.H + h) * p.Dv;
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            const int d = 4 * lane + 128 * i;
            for (int e = 0; d + e < dv && e < 4; ++e) {
                float val = 0.0f;
#pragma unroll
                for (int u = 0; u < kWarps; ++u) {
                    val += w[u] * Wo[(u * hb + hh) * p.Dv + d + e];
                }
                op[d + e] = val;
            }
        }
    }
}

// ============================================================
// GQA-8 specialized decode: one warp per query head, block stages K/V
// ============================================================
//
// Qwen-class decode shapes (G = H/H_kv == 8, head_dim 128, fp cache). Eight
// warps of a block each own one query head sharing the same KV head; the K/V
// rows of a key chunk are staged once in shared and every warp dots all its
// keys from there. Unlike the general kernel this avoids re-reading each KV
// row for every query-head subset and keeps the per-key work in a tight
// register loop: one float4 Q per lane, five shuffle steps per score, and a
// four-float output accumulator.

template <class T>
__global__ __launch_bounds__(1024) void attention_decode_gqa8_kernel(
    AttnParams<T, false> p, DecodeSplits s)
{
    constexpr int kParts = 4;          // warps per query head (split the block span)
    constexpr int kHeads = 8;          // query heads sharing one KV head
    constexpr int kThreads = 1024;
    constexpr int kWarps = kThreads / 32; // 32 = kHeads * kParts
    constexpr int kD = 128;
    constexpr int kChunk = 16;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = warp & (kHeads - 1);
    const int part = warp >> 3;        // 0..3
    const int64_t sp = blockIdx.x;
    const int64_t hkv = blockIdx.y;
    const int64_t b = blockIdx.z;

    const int64_t run = run_length(p.run_ptr, b, p.Sk, p.run_plus_one);
    const int64_t pos0 = p.pos_ids != nullptr ? p.pos_ids[b] : p.position_offset;
    const int64_t q0 = attention_q0(pos0, run, p.Sq);
    const int64_t hi = attention_causal_limit(true, q0, 0, run);
    const int64_t so = s.splits;
    const int64_t span = (hi + so - 1) / so;
    const int64_t j_lo = sp * span;
    const int64_t j_end = std::min(hi, j_lo + span);

    const int64_t h = hkv * kHeads + head;
    const T* const qrow = p.q + b * p.q_b + h * p.q_h;
    const float4 qv = load_kv4<T>(qrow + 4 * lane);
    const float scale = p.scale;

    // K/V staging (2 * 16 * 128 floats) is reused for the per-head partials
    // (4 parts * 8 heads * 128 floats + 2 * 4 * 8 m/l) after the key loop.
    __shared__ float sBuf[2 * kChunk * kD + kParts * kHeads * 2];
    float* const sK = sBuf;
    float* const sV = sBuf + kChunk * kD;
    constexpr int kOOffset = 0;
    float* const sO = sBuf + kOOffset;                 // [part][head][D]
    float* const sM = sBuf + kParts * kHeads * kD;     // [part][head]
    float* const sL = sM + kParts * kHeads;

    float4 ov = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m = kNegInf;
    float l = 0.0f;

    for (int64_t base = j_lo; base < j_end; base += kChunk) {
        const int cnt = static_cast<int>(std::min<int64_t>(kChunk, j_end - base));
        // Warps 0..15 stage the K rows, warps 16..31 the V rows.
        const int row = warp & (kChunk - 1);
        const bool is_v = warp >= kChunk;
        if (row < cnt) {
            const int64_t j = base + row;
            const T* const src = is_v ? v_row(p, b, hkv, j) : k_row(p, b, hkv, j);
            const float4 f = src != nullptr ? load_kv4<T>(src + 4 * lane)
                                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(&(is_v ? sV : sK)[row * kD + 4 * lane]) = f;
        }
        __syncthreads();
        const int r0 = part * (kChunk / kParts);
        const int r1 = std::min(cnt, r0 + kChunk / kParts);
        for (int r = r0; r < r1; ++r) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sK[r * kD + 4 * lane]);
            float dot = qv.x * k4.x + qv.y * k4.y + qv.z * k4.z + qv.w * k4.w;
            dot += __shfl_xor_sync(0xffffffffu, dot, 16);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            const float sc = dot * scale;
            const float4 v4 = *reinterpret_cast<const float4*>(&sV[r * kD + 4 * lane]);
            if (sc > m) {
                const float alpha = (m == kNegInf) ? 0.0f : __expf(m - sc);
                m = sc;
                l = l * alpha + 1.0f;
                ov.x = ov.x * alpha + v4.x;
                ov.y = ov.y * alpha + v4.y;
                ov.z = ov.z * alpha + v4.z;
                ov.w = ov.w * alpha + v4.w;
            } else {
                const float pv = __expf(sc - m);
                l += pv;
                ov.x = ov.x + pv * v4.x;
                ov.y = ov.y + pv * v4.y;
                ov.z = ov.z + pv * v4.z;
                ov.w = ov.w + pv * v4.w;
            }
        }
        __syncthreads();
    }

    // Publish this partition's partial state, then merge the four partitions
    // for each head in the first eight warps.
    *reinterpret_cast<float4*>(&sO[(part * kHeads + head) * kD + 4 * lane]) = ov;
    if (lane == 0) {
        sM[part * kHeads + head] = m;
        sL[part * kHeads + head] = l;
    }
    __syncthreads();
    if (head != warp || warp >= kHeads) {
        return;
    }
    // warp 0..7: one per head
    const int idx0 = head;
    float mm = kNegInf;
#pragma unroll
    for (int pt = 0; pt < kParts; ++pt) {
        mm = fmaxf(mm, sM[pt * kHeads + idx0]);
    }
    float wgt[kParts];
    float lsum = 0.0f;
#pragma unroll
    for (int pt = 0; pt < kParts; ++pt) {
        const float mp = sM[pt * kHeads + idx0];
        wgt[pt] = (mm == kNegInf) ? 0.0f : __expf(mp - mm);
        lsum += wgt[pt] * sL[pt * kHeads + idx0];
    }
    float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int pt = 0; pt < kParts; ++pt) {
        const float4 op = *reinterpret_cast<const float4*>(
            &sO[(pt * kHeads + idx0) * kD + 4 * lane]);
        const float w = wgt[pt];
        out.x += w * op.x;
        out.y += w * op.y;
        out.z += w * op.z;
        out.w += w * op.w;
    }

    if (so == 1) {
        const float inv = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
        const float4 res = make_float4(out.x * inv, out.y * inv, out.z * inv, out.w * inv);
        T* const orow = p.o + b * p.o_b + h * p.o_h;
        if constexpr (std::is_same_v<T, float>) {
            *reinterpret_cast<float4*>(orow + 4 * lane) = res;
        } else {
            const __half2 a = __floats2half2_rn(res.x, res.y);
            const __half2 c = __floats2half2_rn(res.z, res.w);
            uint2 packed;
            packed.x = *reinterpret_cast<const unsigned*>(&a);
            packed.y = *reinterpret_cast<const unsigned*>(&c);
            *reinterpret_cast<uint2*>(orow + 4 * lane) = packed;
        }
        return;
    }

    const int64_t ml_index = (b * p.H + h) * so + sp;
    if (lane == 0) {
        s.m[ml_index] = mm;
        s.l[ml_index] = lsum;
    }
    float* const op = s.o + ((sp * p.B + b) * p.H + h) * p.Dv;
    *reinterpret_cast<float4*>(op + 4 * lane) = out;
}

// ============================================================
// The merge pass: one block per (head, batch)
// ============================================================

template <class T>
__global__ void __launch_bounds__(kThreads) attention_decode_merge_kernel(
    DecodeMergeParams<T> p, DecodeSplits s)
{
    extern __shared__ float smem[];
    float* w = smem; // kMaxDecodeSplits weights
    const int tid = threadIdx.x;
    const int64_t b = blockIdx.y;
    const int64_t h = blockIdx.x;
    const int ns = s.splits;
    const int64_t base = (b * p.H + h) * ns;

    if (tid < ns) {
        w[tid] = s.m[base + tid];
    }
    __syncthreads();

    // The global max: every thread recomputes it over the few splits rather
    // than round-tripping through shared.
    float mg = kNegInf;
    for (int i = 0; i < ns; ++i) {
        mg = fmaxf(mg, w[i]);
    }
    if (p.sink != nullptr) {
        mg = fmaxf(mg, s_load(static_cast<const T*>(p.sink) + h));
    }
    __syncthreads(); // every thread has read the raw maxima

    if (tid < ns) {
        w[tid] = (mg == kNegInf) ? 0.0f : __expf(w[tid] - mg);
    }
    __syncthreads();

    float l = 0.0f;
    for (int i = 0; i < ns; ++i) {
        l += w[i] * s.l[base + i];
    }
    if (p.sink != nullptr && mg != kNegInf) {
        l += __expf(s_load(static_cast<const T*>(p.sink) + h) - mg);
    }
    const float inv = l > 0.0f ? (1.0f / l) : 0.0f;

    T* orow = p.o + b * p.o_b + h * p.o_h;
    const T* grow = p.has_gate ? p.gate + b * p.g_b + h * p.g_h : nullptr;
    for (int64_t d = tid; d < p.Dv; d += kThreads) {
        float acc = 0.0f;
        for (int i = 0; i < ns; ++i) {
            acc += w[i] * s.o[((static_cast<int64_t>(i) * p.B + b) * p.H + h) * p.Dv + d];
        }
        float val = acc * inv;
        if (grow != nullptr) {
            val *= gate_act_value(p.gate_act, s_load(grow + d));
        }
        s_store(orow + d, val);
    }
}

} // namespace nnops::backend::cuda::attn
