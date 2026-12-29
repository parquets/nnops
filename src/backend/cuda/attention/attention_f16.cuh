#pragma once
/// @file attention_f16.cuh
/// @brief 16-bit Tensor Core prefill — m16n8k16 HMMA over a 64 x 32 tile.
///
/// Why. The FFMA tile (attention_blocked.cuh) is bound by the vector FP32 pipe:
/// 16.2 TFLOPS on this device, of which it reaches a third. A 16-bit cache can
/// instead use the tensor cores, whose fp16 x fp16 -> fp32 rate is twice the
/// vector pipe, and the only way past it. This kernel is the blocked tile's
/// geometry re-cut for `mma.sync.aligned.m16n8k16`: a warp owns sixteen query
/// rows for the whole tile, so the score tile of a row never leaves the warp and
/// the online softmax needs no shared reduction at all.
///
/// Geometry. One block is 64 query rows x 32 keys, 128 threads as 4 warps along
/// the query axis: warp `w` owns rows [16w, 16w + 16), each lane the two rows
/// `lane / 4` and `lane / 4 + 8`, each with the columns `2 * (lane % 4)` and
/// `+1` of every 8-key group — the accumulator layout of the mma itself. The
/// whole score tile therefore lives in the warps that consume it, and the row
/// max/sum are a three-step `fmaxf`/add plus two `shfl_xor` over the four lanes
/// that share a row.
///
/// The tile is small on purpose: 26.1 KB of shared and 168 registers put *three*
/// blocks on a multiprocessor, and occupancy is what this kernel was short of.
/// Measured against the 128 x 64 / one-block tile it replaced, a counter profile
/// read 2 warps a scheduler, 18% issue-active cycles and a tensor pipe busy a
/// third of the time — the arithmetic was never the limit, the dependency chain
/// of one warp was. Three blocks buy three independent chains per scheduler for
/// +45% (f16 1024: 15.0 -> 21.2 TFLOPS), and the finer key tile is closer to the
/// causal triangle besides (6% over it at 64x32 against 11%).
///
/// Q stays in the A fragments (`4 * Dqk / 16` registers) for the whole block,
/// staged through shared once and read back with `ldmatrix.x4`; the staging
/// buffer is the K panel itself, which is what keeps the panel small. K arrives
/// as rows of 8-key groups and feeds the B operand straight out of shared layout
/// `[key][d]` (`ldmatrix.x4`, no transpose: the key is the n axis); V needs the
/// transposing form (`ldmatrix.x4.trans`) because there the key is the k axis.
///
/// P never round-trips through shared: the score accumulator layout and the PV
/// A-fragment layout are the same slots (n-tile 2k is the low half of k-step k),
/// so P is two `cvt.rn.f16x2.f32` per fragment, straight from the exp result.
///
/// Accumulation. Both products use the f16-accumulate opcode, twice the
/// f32-accumulate rate. The output's running sum is the one place a long f16
/// chain could drift, so it is two-level the way the f16 GEMM's is: P.V
/// accumulates one chunk (32 keys, two mma steps) in f16 and is folded into a
/// float sum at every chunk boundary, so the float sum carries the run and the
/// f16 rounding is bounded by a chunk. The alternative -- one f16 accumulator
/// for the whole run -- is 43 chunks on a 1369-key sequence, and measured 81%
/// more error on DepthAnything-vits. The per-row denominator is float too.
/// A 512-key segment (the GEMM's own `kAcc16FoldK`) was built on top of this:
/// it folds the f16 sum into the float carry once per 16 chunks, but the
/// persistent pair array it needs costs more registers than the 120 fold
/// instructions it saves (ncu: 498,709 -> 519,775 cycles at 1024, and 4e-3
/// precision either way), so the per-chunk fold is what ships.
///
/// Pipeline. K and V are on opposite schedules, which is what lets one of them
/// be single buffered: V is read after the softmax, so its next chunk is issued
/// at the top of the chunk and has the whole chunk to arrive, while K is read
/// the moment the chunk starts and is refilled after the Q.K nest's barrier.
/// Two `cp.async` groups and two barriers a chunk.
///
/// Scope. The 16-bit fast path: no keep mask and no softcap (both per-score
/// gathers), an additive bias that is read per score, and a head width and
/// value width that are multiples of 32 with the value width at most 128 — the
/// widest the accumulator bank holds at 64 registers a lane. Everything else
/// stays on the FFMA tile or the tiled kernel.

#include "attention_common.cuh"
#include "backend/cuda/matmul/ptx.h"

namespace nnops::backend::cuda::attn {
namespace f16 {

constexpr int kBlockM = 64;                    ///< query rows one block owns
constexpr int kBlockN = 32;                    ///< keys one chunk carries
constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;
constexpr int kRowsPerWarp = kBlockM / kWarps;
constexpr int kScoreNt = kBlockN / 8;          ///< 8-key score groups per warp
constexpr int kQkGroups = kScoreNt / 2;        ///< 16-key groups one ldmatrix feeds
constexpr int kKeySteps = kBlockN / 16;        ///< 16-key PV steps
/// Key stages and value stages differ on purpose. K is read the moment a chunk
/// starts, so its copy has to be issued a chunk early and it keeps the ring;
/// V is only read after the softmax, which is enough window for a single buffer
/// to be refilled at the tail of the chunk. That is what brings a block down
/// from 34.8 KB to 26.1 KB, i.e. three blocks a multiprocessor instead of two.
constexpr int kKStages = 1;
constexpr int kVStages = 2;

static_assert(kRowsPerWarp == 16, "one m16n8k16 tile a warp");
static_assert(kBlockN % 4 == 0, "four threads stage a row");

/// Row stride of a 16-bit panel. Eight halfs of skew put the eight rows one
/// ldmatrix reads at 16 B offsets of 16 mod 128 bytes, so they land on disjoint
/// bank quads; without it a 128-wide head has every row on the same banks.
__host__ __device__ constexpr int panel_stride(int64_t d) { return static_cast<int>(d) + 8; }

/// The layout is a union: the query panel is staged in the K/V region's head and
/// must fit inside it, so the request is the larger of the two.
constexpr int64_t smem_bytes(int64_t dqk, int64_t dv)
{
    const int64_t kv = static_cast<int64_t>(sizeof(half)) * kBlockN *
                       (kKStages * panel_stride(dqk) + kVStages * panel_stride(dv));
    const int64_t q = static_cast<int64_t>(sizeof(half)) * kBlockM * panel_stride(dqk);
    return kv > q ? kv : q;
}

/// Blocks a multiprocessor can hold. The 100 KiB carveout is shared between the
/// resident CTAs and the driver's per-block slab; a narrow head (32/64 wide)
/// leaves room for a fourth, and the register cap is set to match. A 128-wide
/// pair is 26.1 KB a block, which stops at three.
constexpr int blocks_per_sm(int64_t dqk, int64_t dv)
{
    constexpr int64_t kSmemPerSm = 100 * 1024;
    constexpr int64_t kDriverPerBlock = 1024;
    int b = 1;
    for (int n = 2; n <= 4; ++n) {
        if (static_cast<int64_t>(n) * (smem_bytes(dqk, dv) + kDriverPerBlock) <= kSmemPerSm) {
            b = n;
        }
    }
    return b;
}

/// Stage one panel of a chunk: kBlockN rows of K (or of V), D columns each.
/// Four threads copy a row, sixteen bytes at a time; a row past the run, or one
/// the global alignment does not allow an async copy of, is written zero-filled
/// (a zero times a masked probability keeps the output finite, garbage does
/// not).
template <class P, int D, bool KPanel>
__device__ __forceinline__ void stage_panel(const P& p, int64_t b, int64_t hkv, int64_t j0,
                                            half* dst0, int tid)
{
    using KVT = typename P::KVT;
    constexpr int kPer = (D / 8) / 4;
    const int r = tid >> 2;
    const int s0 = (tid & 3) * kPer;
    const KVT* const src = KPanel ? k_row(p, b, hkv, j0 + r) : v_row(p, b, hkv, j0 + r);
    half* const dst = dst0 + static_cast<int64_t>(r) * (D + 8) + s0 * 8;
    if (src != nullptr && (reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            cp_async_ca_16B(dst + i * 8, src + s0 * 8 + i * 8);
        }
    } else {
        const unsigned short* const sp =
            src != nullptr ? reinterpret_cast<const unsigned short*>(src + s0 * 8) : nullptr;
        unsigned short* const dp = reinterpret_cast<unsigned short*>(dst);
#pragma unroll
        for (int i = 0; i < kPer * 8; ++i) {
            dp[i] = sp != nullptr ? sp[i] : 0;
        }
    }
}

// ============================================================
// The kernel
// ============================================================

/// `kGate` is a contract property, not a per-element value, so it is a template
/// argument: without it the store pass carries no activation at all, which is
/// what keeps the common kernel small enough to stay out of the I-cache's way
/// (five activations x 32 elements x 2 values was three quarters of its code).
template <class T, int DQK, int DV, bool kGate, int kBlocks = blocks_per_sm(DQK, DV)>
__global__ void __launch_bounds__(kThreads, kBlocks) attention_kernel(AttnParams<T, false> p)
{
    using P = AttnParams<T, false>;
    using KVT = typename P::KVT;
    static_assert(std::is_same_v<KVT, T>, "the tensor-core tile reads a 16-bit cache");

    constexpr int kqs = DQK + 8;
    constexpr int kvs = DV + 8;
    constexpr int kNt = DV / 8;

    extern __shared__ half smem[];
    half* const Kb = smem;                                          // kKStages x kBlockN x kqs
    half* const Vb = smem + static_cast<int64_t>(kKStages) * kBlockN * kqs; // kBlockN x kvs
    half* const Qs = smem; ///< the query panel, over the K ring until it is read

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int64_t b = blockIdx.z;
    const int64_t h = blockIdx.x;
    const int64_t i0 = static_cast<int64_t>(gridDim.y - 1 - blockIdx.y) * kBlockM;
    const int64_t hkv = h / p.group;
    const int rows = static_cast<int>(std::min<int64_t>(kBlockM, p.Sq - i0));

    // ---- the run and this lane's two rows ----
    const int64_t run = run_length(p.run_ptr, b, p.Sk, p.run_plus_one);
    const int64_t pos0 = p.pos_ids != nullptr ? p.pos_ids[b] : p.position_offset;
    const int64_t q0 = attention_q0(pos0, run, p.Sq);
    const int sink_n = static_cast<int>(attention_sink_prefix(p.window, p.sink_tokens, run));

    const int r0 = lane >> 2;                        ///< this lane's first row
    const int r1 = r0 + 8;
    const int row0 = warp * kRowsPerWarp + r0;
    const int row1 = warp * kRowsPerWarp + r1;
    const bool live0 = row0 < rows;
    const bool live1 = row1 < rows;
    const int hi0 = static_cast<int>(attention_causal_limit(p.causal, q0, i0 + row0, run));
    const int hi1 = static_cast<int>(attention_causal_limit(p.causal, q0, i0 + row1, run));
    const int lo0 = static_cast<int>(attention_key_lo(p.causal, p.window, q0, i0 + row0, run));
    const int lo1 = static_cast<int>(attention_key_lo(p.causal, p.window, q0, i0 + row1, run));

    // ---- the query panel: staged once, then held in the A fragments ----
    {
        constexpr int kPer = (DQK / 8) / 2;    // two threads a row
        const int qr = tid >> 1;
        const int s0 = (tid & 1) * kPer;
        const T* const src =
            qr < rows ? p.q + b * p.q_b + h * p.q_h + (i0 + qr) * p.q_s : nullptr;
        half* const dst = Qs + static_cast<int64_t>(qr) * kqs + s0 * 8;
        if (src != nullptr && (reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
            const uint4* const s4 = reinterpret_cast<const uint4*>(src + s0 * 8);
            uint4* const d4 = reinterpret_cast<uint4*>(dst);
#pragma unroll
            for (int i = 0; i < kPer; ++i) {
                d4[i] = s4[i];
            }
        } else {
            const unsigned short* const sp =
                src != nullptr ? reinterpret_cast<const unsigned short*>(src + s0 * 8) : nullptr;
            unsigned short* const dp = reinterpret_cast<unsigned short*>(dst);
#pragma unroll
            for (int i = 0; i < kPer * 8; ++i) {
                dp[i] = sp != nullptr ? sp[i] : 0;
            }
        }
    }

    uint32_t qf[DQK / 16][4];
    {
        const uint32_t qb = smem_addr_u32(Qs) +
                            static_cast<uint32_t>(warp * kRowsPerWarp) * static_cast<uint32_t>(kqs) * 2u;
        const uint32_t loff = static_cast<uint32_t>((lane & 7) + ((lane >> 3) & 1) * 8) *
                                  static_cast<uint32_t>(kqs) * 2u +
                              static_cast<uint32_t>(lane >> 4) * 16u;
#pragma unroll
        for (int ks = 0; ks < DQK / 16; ++ks) {
            ldmatrix_x4_at(&qf[ks][0], &qf[ks][1], &qf[ks][2], &qf[ks][3],
                           qb + loff + static_cast<uint32_t>(ks * 16) * 2u);
        }
    }
    __syncthreads(); ///< the panel has been read; the K stages take the region

    // The running output. On the f16-accumulate path a 16-column pair of the
    // mma's own packed accumulator is opened, used for the chunk's 32 keys and
    // folded into the float `o` at once -- the two-level scheme the f16 GEMM
    // uses (`kAcc16FoldK`), with a 32-key segment instead of 512. Carried in
    // f16 the whole way, its rounding cost DepthAnything-vits 81% more error.
    // One pair at a time, not kNt of them: see the P.V nest. A 512-key segment
    // (the GEMM's own) was built and measured slower than this -- the persistent
    // pair array cost the register bank more than the fold saved instructions.
    constexpr bool kAcc16 = std::is_same_v<T, __half>;
    const uint32_t z2[2] = {0u, 0u}; ///< the mma's empty C operand
    float o[kNt][4];
#pragma unroll
    for (int t = 0; t < kNt; ++t) {
        o[t][0] = 0.0f;
        o[t][1] = 0.0f;
        o[t][2] = 0.0f;
        o[t][3] = 0.0f;
    }
    float m0 = kNegInf, m1 = kNegInf, l0 = 0.0f, l1 = 0.0f;

    // Where this block's keys end, and -- for a window with no sink -- where the
    // first chunk that can still see a key starts.
    const int64_t kv_end = attention_causal_limit(p.causal, q0, i0 + rows - 1, run);
    int64_t j_begin = 0;
    if (p.causal && p.window > 0 && sink_n == 0) {
        const int64_t lo_min = attention_key_lo(p.causal, p.window, q0, i0, run);
        if (lo_min > kBlockN) {
            j_begin = ((lo_min - 1) / kBlockN) * kBlockN;
        }
    }

    if (j_begin < kv_end) {
        stage_panel<P, DQK, true>(p, b, hkv, j_begin, Kb, tid);
        stage_panel<P, DV, false>(p, b, hkv, j_begin, Vb, tid);
    }
    cp_async_commit_group();

    // The lane's offset inside one 16-row (K) or 16-column (V) mma pair: eight
    // rows and the two 8-wide halves of the k step.
    const uint32_t k_loff = static_cast<uint32_t>((lane & 7) + ((lane >> 3) & 1) * 8) *
                                static_cast<uint32_t>(kqs) * 2u +
                            static_cast<uint32_t>(lane >> 4) * 16u;
    const uint32_t v_loff = static_cast<uint32_t>((lane & 7) + ((lane >> 3) & 1) * 8) *
                                static_cast<uint32_t>(kvs) * 2u +
                            static_cast<uint32_t>(lane >> 4) * 16u;

    const int64_t jhi_w = attention_causal_limit(
        p.causal, q0, i0 + warp * kRowsPerWarp + kRowsPerWarp - 1, run);
    // The window every row of this warp shares: a chunk whose keys all fall
    // inside it needs no per-score mask at all, which is every chunk but the
    // diagonal one. Both bounds are the binding row's: `jfull_w` is the first
    // key past the warp's *first* row (`hi` is the smallest of the sixteen) and
    // `lofull_w` the first key its *last* row can see (`lo` is the largest of
    // the sixteen) -- the first row's floor would let a chunk straddling the
    // floors through unmasked, which is any window of 32 keys or more.
    const int64_t jfull_w =
        attention_causal_limit(p.causal, q0, i0 + warp * kRowsPerWarp, run);
    const int64_t lofull_w = attention_key_lo(
        p.causal, p.window, q0, i0 + warp * kRowsPerWarp + kRowsPerWarp - 1, run);

    int stage = 0;
    for (int64_t j0 = j_begin; j0 < kv_end; j0 += kBlockN) {
        cp_async_wait_group<0>();
        __syncthreads();

        // The two panels are on opposite schedules. V is read late, so the next
        // one can be issued here into the alternate buffer and has the whole
        // chunk to arrive; K is read the moment the chunk starts, so its copy
        // waits for the barrier the Q.K nest leaves behind.
        const int64_t jn = j0 + kBlockN;
        const int ns = stage ^ 1;
        if (jn < kv_end) {
            stage_panel<P, DV, false>(p, b, hkv, jn, Vb + static_cast<int64_t>(ns) * kBlockN * kvs,
                                      tid);
        }
        cp_async_commit_group();

        const uint32_t kb = smem_addr_u32(Kb);
        const uint32_t vb = smem_addr_u32(Vb) +
                            static_cast<uint32_t>(stage) * static_cast<uint32_t>(kBlockN * kvs) * 2u;

        // ---- Q.K: 8x8 score groups, Dqk/16 mma steps over the head width ----
        // A 16-bit cache accumulates the score in the tensor core's f16 form:
        // twice the f32-accumulate opcode rate on GA10x and half the accumulator
        // registers. The softmax widens each score before the scale and the max,
        // and bf16 has only the f32 form, so it keeps the old path.
        float s[kScoreNt][4];
        uint32_t s16[kScoreNt][2];
        if constexpr (kAcc16) {
#pragma unroll
            for (int t = 0; t < kScoreNt; ++t) {
                s16[t][0] = 0u;
                s16[t][1] = 0u;
            }
        } else {
#pragma unroll
            for (int t = 0; t < kScoreNt; ++t) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s[t][c] = 0.0f;
                }
            }
        }
#pragma unroll
        for (int ks = 0; ks < DQK / 16; ++ks) {
            uint32_t kf[kQkGroups][4];
#pragma unroll
            for (int g = 0; g < kQkGroups; ++g) {
                ldmatrix_x4_at(&kf[g][0], &kf[g][1], &kf[g][2], &kf[g][3],
                               kb + k_loff + static_cast<uint32_t>(16 * g * kqs + ks * 16) * 2u);
            }
#pragma unroll
            for (int g = 0; g < kQkGroups; ++g) {
                // A group wholly past this warp's last visible key is masked
                // everywhere: skip its mma (half of a 32-key chunk, a quarter of
                // the 64-key one this tiling started as).
                if (j0 + 16 * g < jhi_w) {
                    if constexpr (kAcc16) {
                        hmma_acc16<T>(s16[2 * g], qf[ks], kf[g][0], kf[g][2]);
                    } else {
                        hmma<T>(s[2 * g], qf[ks], kf[g][0], kf[g][2]);
                    }
                }
                if (j0 + 16 * g + 8 < jhi_w) {
                    if constexpr (kAcc16) {
                        hmma_acc16<T>(s16[2 * g + 1], qf[ks], kf[g][1], kf[g][3]);
                    } else {
                        hmma<T>(s[2 * g + 1], qf[ks], kf[g][1], kf[g][3]);
                    }
                }
            }
        }
        if constexpr (kAcc16) {
            // The packed half pair maps to the two floats the f32 fragment
            // carries: low/high for the first row, then the second.
#pragma unroll
            for (int t = 0; t < kScoreNt; ++t) {
                const __half2 h0 = *reinterpret_cast<const __half2*>(&s16[t][0]);
                const __half2 h1 = *reinterpret_cast<const __half2*>(&s16[t][1]);
                s[t][0] = __low2float(h0);
                s[t][1] = __high2float(h0);
                s[t][2] = __low2float(h1);
                s[t][3] = __high2float(h1);
            }
        }

        __syncthreads(); ///< every warp has read the K panel; refill it
        if (jn < kv_end) {
            stage_panel<P, DQK, true>(p, b, hkv, jn, Kb, tid);
        }
        cp_async_commit_group();

        // ---- scale, visibility, online softmax ----
        constexpr float kLog2e = 1.4426950408889634f;
        const float sc = p.scale * kLog2e;  // log2(e): the exp is an ex2
        // A fully visible chunk masks nothing: its max is over the raw scores, and
        // since `sc > 0` the scaled max is the max scaled, one multiply a row
        // rather than one a score. The mask's compares and selects were the bulk
        // of this kernel's integer instructions (the ALU pipe is half rate here).
        // An additive bias breaks that shortcut: the bias is added to the scaled
        // score (the FFMA tile's softmax sees `acc*scale + bias`), so the scale
        // cannot be factored out of the max and every score takes the fma.
        const bool full = j0 + kBlockN <= jfull_w && j0 >= lofull_w;
        // The plain path (no keep mask, no softcap) keeps the shortcuts below;
        // softcap and keep need every score transformed and gathered, so they
        // take the general branch and carry scores in log2 units afterwards.
        const bool plain = !p.softcap_on && !p.has_keep;
        const bool log2_scores = p.has_bias || !plain;
        float mx0 = kNegInf, mx1 = kNegInf;
        const int jc0 = static_cast<int>(j0) + 2 * (lane & 3);
        if (!plain) {
            const int64_t qi0 = i0 + row0;
            const int64_t qi1 = i0 + row1;
            const T* const bb = p.bias + b * p.bias_b + h * p.bias_h;
            const int64_t br0 = qi0 * p.bias_row;
            const int64_t br1 = qi1 * p.bias_row;
            const int64_t kb0 = b * p.keep_b + qi0 * p.keep_row;
            const int64_t kb1 = b * p.keep_b + qi1 * p.keep_row;
            const float filter_l2 = p.filter * kLog2e;
            auto finish = [&](float v, bool live, int hi, int lo, int64_t qi, int64_t kb,
                              int64_t br, int jc) -> float {
                float nat = v * p.scale;
                if (p.softcap_on) {
                    nat = p.softcap * tanhf(nat / p.softcap);
                }
                float lv = nat * kLog2e;
                if (!(live && attention_key_visible(jc, hi, lo, sink_n))) {
                    return kNegInf;
                }
                if (p.has_keep && p.keep[kb + jc] == 0) {
                    lv = filter_l2;
                }
                if (p.has_bias) {
                    lv += s_load(bb + br + jc) * kLog2e;
                }
                return lv;
            };
#pragma unroll
            for (int t = 0; t < kScoreNt; ++t) {
                const int jc = jc0 + 8 * t;
                s[t][0] = finish(s[t][0], live0, hi0, lo0, qi0, kb0, br0, jc);
                s[t][1] = finish(s[t][1], live0, hi0, lo0, qi0, kb0, br0, jc + 1);
                s[t][2] = finish(s[t][2], live1, hi1, lo1, qi1, kb1, br1, jc);
                s[t][3] = finish(s[t][3], live1, hi1, lo1, qi1, kb1, br1, jc + 1);
                mx0 = fmaxf(mx0, fmaxf(s[t][0], s[t][1]));
                mx1 = fmaxf(mx1, fmaxf(s[t][2], s[t][3]));
            }
        } else if (p.has_bias) {
            const T* const bb = p.bias + b * p.bias_b + h * p.bias_h;
            const int64_t br0 = (i0 + row0) * p.bias_row;
            const int64_t br1 = (i0 + row1) * p.bias_row;
#pragma unroll
            for (int t = 0; t < kScoreNt; ++t) {
                const int jc = jc0 + 8 * t;
                s[t][0] = fmaf(s[t][0], sc, s_load(bb + br0 + jc) * kLog2e);
                s[t][1] = fmaf(s[t][1], sc, s_load(bb + br0 + jc + 1) * kLog2e);
                s[t][2] = fmaf(s[t][2], sc, s_load(bb + br1 + jc) * kLog2e);
                s[t][3] = fmaf(s[t][3], sc, s_load(bb + br1 + jc + 1) * kLog2e);
            }
            // The bias does not stop a whole chunk from being visible, and the
            // visibility test is the same per-score work the no-bias path skips:
            // it only has to be reached when this chunk straddles a bound.
            if (full) {
#pragma unroll
                for (int t = 0; t < kScoreNt; ++t) {
                    mx0 = fmaxf(mx0, fmaxf(s[t][0], s[t][1]));
                    mx1 = fmaxf(mx1, fmaxf(s[t][2], s[t][3]));
                }
            } else {
#pragma unroll
                for (int t = 0; t < kScoreNt; ++t) {
                    const int jc = jc0 + 8 * t;
                    s[t][0] = (live0 && attention_key_visible(jc, hi0, lo0, sink_n)) ? s[t][0]
                                                                                    : kNegInf;
                    s[t][1] = (live0 && attention_key_visible(jc + 1, hi0, lo0, sink_n))
                                  ? s[t][1]
                                  : kNegInf;
                    s[t][2] = (live1 && attention_key_visible(jc, hi1, lo1, sink_n)) ? s[t][2]
                                                                                    : kNegInf;
                    s[t][3] = (live1 && attention_key_visible(jc + 1, hi1, lo1, sink_n))
                                  ? s[t][3]
                                  : kNegInf;
                    mx0 = fmaxf(mx0, fmaxf(s[t][0], s[t][1]));
                    mx1 = fmaxf(mx1, fmaxf(s[t][2], s[t][3]));
                }
            }
        } else if (full) {
#pragma unroll
            for (int t = 0; t < kScoreNt; ++t) {
                mx0 = fmaxf(mx0, fmaxf(s[t][0], s[t][1]));
                mx1 = fmaxf(mx1, fmaxf(s[t][2], s[t][3]));
            }
            mx0 *= sc;
            mx1 *= sc;
        } else {
#pragma unroll
            for (int t = 0; t < kScoreNt; ++t) {
                const int jc = jc0 + 8 * t;
                s[t][0] = (live0 && attention_key_visible(jc, hi0, lo0, sink_n)) ? s[t][0]
                                                                                : kNegInf;
                s[t][1] = (live0 && attention_key_visible(jc + 1, hi0, lo0, sink_n)) ? s[t][1]
                                                                                    : kNegInf;
                s[t][2] = (live1 && attention_key_visible(jc, hi1, lo1, sink_n)) ? s[t][2]
                                                                                : kNegInf;
                s[t][3] = (live1 && attention_key_visible(jc + 1, hi1, lo1, sink_n)) ? s[t][3]
                                                                                    : kNegInf;
                mx0 = fmaxf(mx0, fmaxf(s[t][0], s[t][1]));
                mx1 = fmaxf(mx1, fmaxf(s[t][2], s[t][3]));
            }
            mx0 *= sc;
            mx1 *= sc;
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

        const float mn0 = fmaxf(m0, mx0);
        const float mn1 = fmaxf(m1, mx1);
        const float rs0 = (m0 == kNegInf) ? 0.0f : ex2(m0 - mn0);
        const float rs1 = (m1 == kNegInf) ? 0.0f : ex2(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        const bool ok0 = mn0 != kNegInf;
        const bool ok1 = mn1 != kNegInf;

        float sum0 = 0.0f, sum1 = 0.0f;
        if (log2_scores && full && plain) {
            // Every row of this warp has a finite max, so the empty-row guard
            // selects nothing: same shortcut as the no-bias full chunk.
#pragma unroll
            for (int t = 0; t < kScoreNt; ++t) {
                s[t][0] = ex2(s[t][0] - mn0);
                s[t][1] = ex2(s[t][1] - mn0);
                s[t][2] = ex2(s[t][2] - mn1);
                s[t][3] = ex2(s[t][3] - mn1);
                sum0 += s[t][0] + s[t][1];
                sum1 += s[t][2] + s[t][3];
            }
        } else if (log2_scores) {
            // The bias/general paths already hold the score in log2 units.
#pragma unroll
            for (int t = 0; t < kScoreNt; ++t) {
                s[t][0] = ok0 ? ex2(s[t][0] - mn0) : 0.0f;
                s[t][1] = ok0 ? ex2(s[t][1] - mn0) : 0.0f;
                s[t][2] = ok1 ? ex2(s[t][2] - mn1) : 0.0f;
                s[t][3] = ok1 ? ex2(s[t][3] - mn1) : 0.0f;
                sum0 += s[t][0] + s[t][1];
                sum1 += s[t][2] + s[t][3];
            }
        } else if (full) {
            // Every row of this warp has a finite max here, so the empty-row
            // guard has nothing to do.
#pragma unroll
            for (int t = 0; t < kScoreNt; ++t) {
                s[t][0] = ex2(fmaf(s[t][0], sc, -mn0));
                s[t][1] = ex2(fmaf(s[t][1], sc, -mn0));
                s[t][2] = ex2(fmaf(s[t][2], sc, -mn1));
                s[t][3] = ex2(fmaf(s[t][3], sc, -mn1));
                sum0 += s[t][0] + s[t][1];
                sum1 += s[t][2] + s[t][3];
            }
        } else {
#pragma unroll
            for (int t = 0; t < kScoreNt; ++t) {
                s[t][0] = ok0 ? ex2(fmaf(s[t][0], sc, -mn0)) : 0.0f;
                s[t][1] = ok0 ? ex2(fmaf(s[t][1], sc, -mn0)) : 0.0f;
                s[t][2] = ok1 ? ex2(fmaf(s[t][2], sc, -mn1)) : 0.0f;
                s[t][3] = ok1 ? ex2(fmaf(s[t][3], sc, -mn1)) : 0.0f;
                sum0 += s[t][0] + s[t][1];
                sum1 += s[t][2] + s[t][3];
            }
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 = l0 * rs0 + sum0;
        l1 = l1 * rs1 + sum1;

        // The float sum is what is rescaled: it carries every chunk so far. The
        // chunk's own f16 sum is built fresh below and folded in with it, so
        // only the float side is touched here.
        if constexpr (!kAcc16) {
#pragma unroll
            for (int t = 0; t < kNt; ++t) {
                o[t][0] *= rs0;
                o[t][1] *= rs0;
                o[t][2] *= rs1;
                o[t][3] *= rs1;
            }
        }

        // P as the A fragments of P.V: n-tile 2k is the low half of k-step k.
        uint32_t pa[kKeySteps][4];
#pragma unroll
        for (int kk = 0; kk < kKeySteps; ++kk) {
            pa[kk][0] = pack2<T>(s[2 * kk][0], s[2 * kk][1]);
            pa[kk][1] = pack2<T>(s[2 * kk][2], s[2 * kk][3]);
            pa[kk][2] = pack2<T>(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            pa[kk][3] = pack2<T>(s[2 * kk + 1][2], s[2 * kk + 1][3]);
        }

        // ---- P.V: one 16-column pair at a time, folded as it lands ----
        // Group-major. A value group's two key steps are the only mma in flight,
        // so the chunk's f16 accumulator is two packed pairs rather than kNt and
        // the V fragments are one group (16 columns) rather than kNt/2 groups --
        // at the register peak (Q fragments + the float output + P + V) that is
        // what used to spill `o`. The fold rides on the pair's result instead of
        // running as a separate pass over all of kNt. Both ldmatrix of a group
        // are issued together and one group ahead, so the shared read has the
        // previous group's four mma to land under.
        uint32_t vf[2][2][4];
        ldmatrix_x4_trans_at(&vf[0][0][0], &vf[0][0][1], &vf[0][0][2], &vf[0][0][3],
                             vb + v_loff);
        ldmatrix_x4_trans_at(&vf[0][1][0], &vf[0][1][1], &vf[0][1][2], &vf[0][1][3],
                             vb + v_loff + static_cast<uint32_t>(16 * kvs) * 2u);
#pragma unroll
        for (int g = 0; g < kNt / 2; ++g) {
            const int cur = g & 1;
            const int nxt = cur ^ 1;
            if (g + 1 < kNt / 2) {
                ldmatrix_x4_trans_at(&vf[nxt][0][0], &vf[nxt][0][1], &vf[nxt][0][2],
                                     &vf[nxt][0][3],
                                     vb + v_loff + static_cast<uint32_t>(16 * (g + 1)) * 2u);
                ldmatrix_x4_trans_at(&vf[nxt][1][0], &vf[nxt][1][1], &vf[nxt][1][2],
                                     &vf[nxt][1][3],
                                     vb + v_loff +
                                         static_cast<uint32_t>(16 * kvs + 16 * (g + 1)) * 2u);
            }
            if constexpr (kAcc16) {
                // The first key step opens the pair's accumulator with its C set
                // to zero; the second lands on it; the pair is folded into the
                // float sum at once, so no f16 partial outlives the group.
                uint32_t o16a[2], o16b[2];
                hmma_acc16_open<T>(o16a, pa[0], vf[cur][0][0], vf[cur][0][1], z2);
                hmma_acc16_open<T>(o16b, pa[0], vf[cur][0][2], vf[cur][0][3], z2);
                hmma_acc16<T>(o16a, pa[1], vf[cur][1][0], vf[cur][1][1]);
                hmma_acc16<T>(o16b, pa[1], vf[cur][1][2], vf[cur][1][3]);
                const __half2 h0 = *reinterpret_cast<const __half2*>(&o16a[0]);
                const __half2 h1 = *reinterpret_cast<const __half2*>(&o16a[1]);
                const __half2 h2 = *reinterpret_cast<const __half2*>(&o16b[0]);
                const __half2 h3 = *reinterpret_cast<const __half2*>(&o16b[1]);
                o[2 * g][0] = fmaf(o[2 * g][0], rs0, __low2float(h0));
                o[2 * g][1] = fmaf(o[2 * g][1], rs0, __high2float(h0));
                o[2 * g][2] = fmaf(o[2 * g][2], rs1, __low2float(h1));
                o[2 * g][3] = fmaf(o[2 * g][3], rs1, __high2float(h1));
                o[2 * g + 1][0] = fmaf(o[2 * g + 1][0], rs0, __low2float(h2));
                o[2 * g + 1][1] = fmaf(o[2 * g + 1][1], rs0, __high2float(h2));
                o[2 * g + 1][2] = fmaf(o[2 * g + 1][2], rs1, __low2float(h3));
                o[2 * g + 1][3] = fmaf(o[2 * g + 1][3], rs1, __high2float(h3));
            } else {
                hmma<T>(o[2 * g], pa[0], vf[cur][0][0], vf[cur][0][1]);
                hmma<T>(o[2 * g + 1], pa[0], vf[cur][0][2], vf[cur][0][3]);
                hmma<T>(o[2 * g], pa[1], vf[cur][1][0], vf[cur][1][1]);
                hmma<T>(o[2 * g + 1], pa[1], vf[cur][1][2], vf[cur][1][3]);
            }
        }

        stage ^= 1;
    }

    // ---- the head sink, normalization and the gate ----
    float scl0 = 1.0f, scl1 = 1.0f, norm0 = 0.0f, norm1 = 0.0f;
    if (p.sink != nullptr) {
        const float sv = sink_at(p, h) * 1.4426950408889634f;
        const float a0 = fmaxf(m0, sv);
        const float a1 = fmaxf(m1, sv);
        scl0 = (m0 == kNegInf) ? 0.0f : ex2(m0 - a0);
        scl1 = (m1 == kNegInf) ? 0.0f : ex2(m1 - a1);
        l0 = l0 * scl0 + ex2(sv - a0);
        l1 = l1 * scl1 + ex2(sv - a1);
    }
    norm0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
    norm1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;

    const int64_t obase = b * p.o_b + h * p.o_h;
    if constexpr (kGate) {
        store_output_dispatch<T, kNt>(p, o, obase, b * p.g_b + h * p.g_h, i0, 2 * (lane & 3),
                                      row0, row1, live0, live1, scl0, scl1, norm0, norm1);
    } else {
        store_output<T, kNt, -1>(p, o, obase, 0, i0, 2 * (lane & 3), row0, row1, live0, live1,
                                 scl0, scl1, norm0, norm1);
    }
}

} // namespace f16
} // namespace nnops::backend::cuda::attn
