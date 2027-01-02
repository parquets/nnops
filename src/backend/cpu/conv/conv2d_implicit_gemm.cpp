/// @file conv2d_implicit_gemm.cpp
/// @brief Conv2D as implicit GEMM over NHWC activations.
///
/// M = pixels, N = oc block, K tap-major. The gathered activation tile is A and
/// the packed HWIO weight is B, either prepacked once per call (shared arena
/// region) or per task.
///
/// One axis selects the family: the weight's dtype (fp or quantized, in
/// conv2d_gemm_run). Everything else — the plan prologue, the scratch arena, the
/// column split, the dtype ladders' shape — is written once; each family owns
/// its own leaf. The decomposition is (batch, group) × oh-chunks × oc-chunks.
/// Output tiles are disjoint, so the route is bit-identical to serial execution.
///
/// This file is the float route: f32/f16/bf16 tiles, the plan both families
/// share, the driver, and the float weight prepack. The quantized route (s8
/// weight against an s8/u8/f32/f16 activation, fp or requantized output) and
/// the s8 panels' prepack are conv2d_implicit_gemm_i8.cpp; the two family leaves
/// meet in conv2d_implicit_gemm_internal.h.
///
/// What not to "fix" later:
///
///  * The first icn block BUILDS the tile — zero_mode, or the bias as the
///    accumulator's initial value (tile_mma_direct's per-column col_bias, whose
///    lanes are output channels). Seeding the tile first costs a write plus a
///    read-back of the whole tile for one addend. Only the block that builds it
///    may be seeded: a later one would re-seed and drop the partial sum. add_to
///    is the exception — it folds the *original* output, which no accumulator
///    seed can express.
///  * A pure Relu/Relu6 folds into the MMA store's min/max, on the last icn
///    block only (partial sums accumulate unclamped). Measured 11% of the conv2d
///    row at one thread, bit-identical checkpoints. add_to adds the residual
///    *after* the activation, so it keeps the separate epilogue pass.
///  * The prepacked weight's geometry comes from conv_packed_weight, and
///    the plan ADOPTS its icn_block/ocn_block from there instead of choosing
///    again: prepackWeights built the panels against that function, with no
///    activation to resolve a plan from. A plan that picked its own block would
///    address panels the blob does not hold.
///  * An fp activation is quantized into a compact plane once per call, never
///    inside the gather: the gather repeats once per oc block, and only the
///    materialized plane lets a 1x1 conv take the pointwise route.
///  * On AArch64 SME a raw f32/f16/s8 weight with a wide enough oc block (at
///    least one ZA block wide: 32 columns for fp, 64 for s8) takes the MOPA
///    kernels: B is packed once per call into the ZA layout, per (group, task
///    oc start, ic block) — the task starts need not be ZA-block aligned — and
///    each pixel tile's A is packed into [m/16][k][16]. Below that width the
///    per-tile A pack and the half-empty blocks lose to the NEON panels, so the
///    route stays there. A caller's PackedHWIO blob is the NEON layout and
///    stays there too; its SME form (PackedHWIOSme) is produced by
///    prepackWeights for the same wide-OC weights, so the packed path needs no
///    per-call B pack either.
///
/// Plan heuristics, measured at one thread unless stated (this host, 6P+8E):
///
///  * ic-block ladder: kdim (= ic_block × karea) in ~144–200 is the cost knob;
///    past it the A tile the block multiplies costs more than the passes it
///    saves. Every ic block pays a full read-modify-write of its output tile and
///    restarts the gather. A 3x3 at the 8 rung (kdim 72) is 2.5–4.4% behind the
///    16 rung; the wider weights move much less.
///  * oc-chunks use the nearest whole number to nt/plane_tasks, not the ceiling:
///    a 9-block plane at 20 threads wants 2 chunks, ceil picks 3 and the barrier
///    waits on a 7-task second wave (152 vs 226 GFLOPS, 17x17). The weight axis
///    splits on fp and quantized alike, with the accumulator per pass.
///  * a rows-per-pass cap (ph_block, 128 KiB of accumulator): a 56x56 full-tile
///    set is 800 KB and every pass went to DRAM. Pixel tiles flatten across row
///    boundaries when rows are dense, so a narrow plane stops paying MR-row
///    granularity per row. The shared prepack cap is 8 MiB; past it each task
///    packs its own panels.
///  * The quantized route's R_b walk over the weight is deliberately serial: a
///    second pool dispatch costs more than the pass (1.18x at 2T → 1.9x at 20T
///    on a 3x3 whose zero points are not the packer's).

#include "conv2d_implicit_gemm_internal.h"
#include "backend/cpu/matmul/matmul_helper.h" // uniform pack/MMA + panel strides
#if defined(NNOPS_ARCH_SME)
#include "backend/cpu/aarch64/sme/mma_sme.hpp"     // available_sme + SME tile geometry
#include "backend/cpu/aarch64/sme/im2col_sme.hpp"  // the fused im2col + A pack
#endif
#include "backend/cpu/simd_kernel/simd_epilogue.hpp"  // epilogue pass
#include "backend/cpu/simd_kernel/simd_im2col.hpp"    // tiled im2col gathers
#include "backend/cpu/simd_kernel/simd_stem_conv.hpp" // the tiny weight's direct 3x3
#include "backend/cpu/common/scratch.hpp"         // context-bound scratch
#include "nnops/detail/simd/simd.hpp"
#include "nnops/detail/half.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/detail/padding.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace nnops::backend::cpu {

/// The activations the fp plan admits: f32 and f16 on every arch, bf16 only
/// where its kernels exist. The quantized route's (narrower) activation list
/// stays in the plan functions, since quantizing a bf16 activation is not wired.
constexpr bool is_fp_activation_dtype(DataType d) noexcept
{
    return d == DataType::f32 || d == DataType::f16
#ifdef NNOPS_ARCH_AARCH64
           || d == DataType::bf16
#endif
        ;
}

// =========================================================================
//  Im2col route — pixels on M, the packed HWIO weight on N
// =========================================================================

namespace impl {
namespace {

using nnops::simd::s_load;
using nnops::simd::s_store;

namespace k = nnops::kernel; // pure SIMD kernels: the stem's direct 3x3

// The plan's block heuristics (get_ic_block and the k* caps) are shared with
// the quantized route and live in conv2d_implicit_gemm_internal.h.

// ---- tile helpers ---------------------------------------------------------

/// Seed a tile with the per-column bias, or add it into what is there. add_to
/// only: a lone bias is the accumulator's initial value (tile_mma_direct's
/// col_bias), which costs no tile traffic.
template <class T>
void tile_seed(T* NNOPS_RESTRICT tile, int ld, int mc, int nc, const T* NNOPS_RESTRICT bias,
               bool add) noexcept
{
    for (int m = 0; m < mc; ++m) {
        T* row = tile + static_cast<int64_t>(m) * ld;
        if (add) {
            for (int i = 0; i < nc; ++i) {
                s_store(&row[i], s_load(&row[i]) + s_load(&bias[i]));
            }
        } else {
            std::memcpy(row, bias, static_cast<size_t>(nc) * sizeof(T));
        }
    }
}

/// Zero a strided tile [mc][nc] (row stride ld) — the accumulator seed when the
/// add_to route has no bias to start from.
template <class T> void tile_zero(T* NNOPS_RESTRICT tile, int ld, int mc, int nc) noexcept
{
    for (int m = 0; m < mc; ++m) {
        T* row = tile + static_cast<int64_t>(m) * ld;
        for (int i = 0; i < nc; ++i) {
            row[i] = T{};
        }
    }
}

/// Copy a strided tile (row stride ld) into a dense [M][N] scratch.
template <class T>
void tile_save(T* NNOPS_RESTRICT dst, const T* NNOPS_RESTRICT src, int ld, int M, int N) noexcept
{
    for (int m = 0; m < M; ++m) {
        const T* s = src + static_cast<int64_t>(m) * ld;
        T* d = dst + static_cast<int64_t>(m) * N;
        for (int i = 0; i < N; ++i) {
            d[i] = s[i];
        }
    }
}

// ---- the packed-B route ---------------------------------------------------
//
// HWIO hands the packer its own order: the output channel is contiguous, so one
// k row of a panel is one OC-length run — no transposing packer, no staging, and
// a 1x1 weight packs in one call. With karea > 1 the k slice is karea rectangles,
// so one panel's rows are restaged tap-major first; the MMA still makes one call
// over the whole kdim. Staging is per *panel* (nr_max × kdim, L1-sized).
template <class T>
void pack_block(T* dst, int64_t panel_slot, T* stage, const T* w, int64_t w_ic_stride,
                int64_t w_tap_stride, int64_t ocnc, int64_t icnc, int karea, int64_t nr_max,
                int kdim) noexcept
{
    (void)nr_max;
    if (karea == 1) {
        tile_pack_rhs(false, static_cast<int>(ocnc), static_cast<int>(icnc), dst,
                      static_cast<int>(panel_slot), w, static_cast<int>(w_ic_stride), 1.0f);
        return;
    }

    for (int64_t p0 = 0; p0 < ocnc; p0 += nr_max) {
        const int64_t np = std::min(nr_max, ocnc - p0);
        for (int t = 0; t < karea; ++t) {
            for (int64_t i = 0; i < icnc; ++i) {
                std::memcpy(stage + (static_cast<int64_t>(t) * icnc + i) * nr_max,
                            w + t * w_tap_stride + i * w_ic_stride + p0,
                            static_cast<size_t>(np) * sizeof(T));
            }
        }
        tile_pack_rhs(false, static_cast<int>(np), kdim, dst + (p0 / nr_max) * panel_slot,
                      static_cast<int>(panel_slot), stage, static_cast<int>(nr_max), 1.0f);
    }
}

// ---- the tiny weight ------------------------------------------------------
//
// The kernels live in simd_kernel/simd_stem_conv.hpp; this is the task grid over
// them, one task per output row: a row is ~27 multiply-adds per output element,
// wide enough that the pool's per-task cost is noise.

template <class T, int IC, int K>
void stem_conv_plane(T* NNOPS_RESTRICT out, const T* NNOPS_RESTRICT in, const T* NNOPS_RESTRICT w,
                     const T* NNOPS_RESTRICT bias, int64_t N, int64_t IH, int64_t IW, int64_t OW,
                     int64_t OC, int64_t in_rs, int64_t out_rs, int64_t ib_step, int64_t ob_step,
                     int64_t OH, int SH, int SW, int PH, int PW, int DH, int DW, bool clamp,
                     float lo, float hi, const Epilogue* epilogue, const ComputeContext& ctx)
{
    ctx.cpu.run(0, N * OH, [&](int64_t t) {
        const int64_t n = t / OH;
        T* const orow = out + n * ob_step;
        k::stem_conv_row<T, IC, K>(orow, in + n * ib_step, w, bias, IH, IW, OW, OC,
                                   in_rs, out_rs, t - n * OH, SH, SW, PH, PW, DH, DW, clamp, lo,
                                   hi);
        if (epilogue != nullptr) {
            T* const row = orow + (t - n * OH) * out_rs;
            if (out_rs == OW * OC) {
                epilogue_inplace<T>(1, static_cast<int>(OW * OC), row,
                                    static_cast<int>(OW * OC), nullptr, *epilogue, nullptr,
                                    false);
            } else {
                for (int64_t ow = 0; ow < OW; ++ow) {
                    epilogue_inplace<T>(1, static_cast<int>(OC), row + ow * OC,
                                        static_cast<int>(OC), nullptr, *epilogue, nullptr, false);
                }
            }
        }
    });
}

// ---- the per-call context -------------------------------------------------
//
// Everything the task grid reads, resolved once per call. The task and its
// tile helpers take this by reference; the alternative — a lambda capturing
// forty locals — is what made this kernel one function of six hundred lines.

/// The once-per-call SME B prepack: one ZA-layout copy per (group, task oc
/// start, ic block), so a task reads its weight in place. `start_prefix` maps
/// an oc chunk to its first start; blocks inside a region are `slot_max`
/// elements apart.
template <class T> struct SmeFpShared {
    std::vector<int64_t> start_prefix;
    ScratchArray<T> b;
    ScratchArray<T> stage;
    int64_t total_starts = 0;
    int64_t region_elems = 0;
    int64_t slot_max = 0;
    int64_t num_ic_blocks = 0;
};

template <class T> struct FpConvCtx {
    static constexpr int64_t nr_max = nr_max_flt<T>();

    const Conv2DAttributes* attrs = nullptr;
    const ComputeContext* ctx = nullptr;
    const T* in_ptr = nullptr;
    const T* w_ptr = nullptr;
    const T* b_ptr = nullptr;
    T* out_ptr = nullptr;
    bool has_bias = false;

    int64_t N = 0, IC = 0, IH = 0, IW = 0, OC = 0, OH = 0, OW = 0;
    int64_t in_row_stride = 0, out_row_stride = 0;
    int64_t G = 0, ic_per_group = 0, oc_per_group = 0;
    int KH = 0, KW = 0, SH = 0, SW = 0, DH = 0, DW = 0, PH = 0, PW = 0, karea = 0;

    int64_t icn_block = 0, ocn_block = 0, oh_chunks = 0, ph_block = 0, oc_chunks = 0;
    int m_block = 0;
    int64_t ib_step = 0, ob_step = 0;
    int64_t w_ic_stride = 0, w_tap_stride = 0;
    int64_t esz = 0;
    bool prepacked = false, sme_blob = false, use_sme = false, pointwise = false;

    float clamp_lo = 0.0f, clamp_hi = 0.0f;
    bool epi_folded = false, epi_pass = false;
    bool keep_orig = false, seed_bias = false, bias_seed = false, need_epi = false;

    ConvPackedWeight pg;
    int64_t num_ic_blocks = 0, kdim_max = 0;
    Conv2DGemmScratch sc;
    char* base = nullptr;
    T* shared_ptr = nullptr;
    bool shared = false;
    const T* panels = nullptr;
    int64_t total = 0;
    bool per_thread = false;
    ScratchArray<T> bias_pad;
    /// Inline bias padding for the common channel counts: per-call scratch
    /// allocation and deallocation touch the arena lock, which is measurable
    /// when every layer has a bias. Larger widths fall back to bias_pad.
    static constexpr int64_t kBiasInline = 2048;
    alignas(64) T bias_inline[kBiasInline];
    const T* bias_seed_ptr = nullptr;
    SmeFpShared<T> sme;
};

/// The finish decision: what folds into the MMA store and what needs a pass.
struct FpFinish {
    float clamp_lo = 0.0f;
    float clamp_hi = 0.0f;
    bool epi_folded = false;
    bool epi_pass = false;
    bool keep_orig = false;
    bool seed_bias = false;
    bool bias_seed = false;
    bool need_epi = false;
};

inline FpFinish fp_finish(const Conv2DAttributes& attrs, bool has_bias) noexcept
{
    constexpr float kInf = std::numeric_limits<float>::infinity();
    const bool pre_act = attrs.add_to && attrs.residual_pre_activation;
    // The descriptor's own bounds are half the epilogue contract — every backend
    // writes activate(clamp(x, min_clip, max_clip)) — so a bound that is set
    // keeps the activation out of the folded clamp. The fold's bounds are the
    // activation's, and folding over a clip would drop it.
    const bool clipped =
        attrs.epilogue.min_clip > -kInf || attrs.epilogue.max_clip < kInf;
    // A live Q→DQ round trip is epilogue work: it cannot ride the folded clamp,
    // and skipping it would drop the quantize boundary. epilogue_is_active()
    // counts it; this local gate has to as well.
    const bool qdq = attrs.epilogue.qdq_scale > 0.0f;

    FpFinish f;
    f.clamp_lo = -kInf;
    f.clamp_hi = kInf;
    if (!attrs.add_to || pre_act) {
        switch (attrs.epilogue.type) {
        case EpilogueActivateType::Relu:
            f.clamp_lo = 0.0f;
            f.epi_folded = !clipped && !qdq;
            break;
        case EpilogueActivateType::Relu6:
            f.clamp_lo = 0.0f;
            f.clamp_hi = 6.0f;
            f.epi_folded = !clipped && !qdq;
            break;
        default:
            break;
        }
    }
    // The identity epilogue is the identity only when no bound is set: a
    // clip-only epilogue still has work to do, and it is the pass that does it.
    // A round trip is work even with neither an activation nor a bound.
    const bool epi_active =
        attrs.epilogue.type != EpilogueActivateType::None || clipped || qdq;
    f.epi_pass = epi_active && !f.epi_folded;
    // add_to folds the pre-existing output into the accumulator seed when the
    // epilogue is the identity, and the pre-activation order always does; the
    // post-activation order with an activation preserves the original tile and
    // adds it after the epilogue instead.
    f.keep_orig = attrs.add_to && f.epi_pass && !pre_act;
    // The bias is per column, so it always seeds the tile; add_to's seed also
    // carries the residual. A seeded tile must never be zeroed by the MMA.
    f.seed_bias = attrs.add_to && has_bias;
    f.bias_seed = has_bias && !attrs.add_to;
    f.need_epi = f.epi_pass;
    return f;
}

/// The tiny weight: at most four input channels under a square 3x3/5x5/7x7
/// takes the direct plane kernel — no gather, no panel, no plan. It is aimed at
/// NEON-class cores: the kernel is already at the NEON FMA ceiling, and the
/// same shape on the SME GEMM runs 3-5x faster (a 3-channel 7x7 stem measured
/// 240 against 100 GFLOPS at one thread), so an SME machine keeps the GEMM. A
/// raw weight arrives here only when the machine has no SME; otherwise
/// prepackWeights has already handed compute() the ZA panels. Returns true when
/// the call was handled.
template <class T> bool try_stem(const FpConvCtx<T>& c)
{
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
        const bool oc_ok =
            (std::is_same_v<T, half> && k::kStemF16Native)
                ? (c.oc_per_group >= 16 && c.oc_per_group % 8 == 0)
                : (c.oc_per_group % 16 == 0);
        const bool ep_ok =
            c.attrs->epilogue.quant == EpilogueQuantType::None &&
            c.attrs->epilogue.qdq_scale <= 0.0f;
        if (!c.use_sme && c.G == 1 && !c.prepacked &&
            c.ic_per_group <= 4 && oc_ok &&
            c.KH == c.KW && c.KH >= 3 && c.KH <= 7 && (c.KH & 1) && !c.attrs->add_to &&
            ep_ok) {
            constexpr float kInf = std::numeric_limits<float>::infinity();
            const bool clamp = c.clamp_lo != -kInf || c.clamp_hi != kInf;
            const float lo = clamp ? c.clamp_lo : -kInf;
            const float hi = clamp ? c.clamp_hi : kInf;
            const Epilogue* const epilogue = c.epi_pass ? &c.attrs->epilogue : nullptr;
            const auto run = [&](auto kk) {
                constexpr int K = decltype(kk)::value;
                switch (c.ic_per_group) {
                case 1:
                    stem_conv_plane<T, 1, K>(c.out_ptr, c.in_ptr, c.w_ptr, c.b_ptr, c.N, c.IH,
                                             c.IW, c.OW, c.OC, c.in_row_stride, c.out_row_stride,
                                             c.ib_step, c.ob_step, c.OH, c.SH, c.SW, c.PH, c.PW,
                                             c.DH, c.DW, clamp, lo, hi, epilogue, *c.ctx);
                    return;
                case 2:
                    stem_conv_plane<T, 2, K>(c.out_ptr, c.in_ptr, c.w_ptr, c.b_ptr, c.N, c.IH,
                                             c.IW, c.OW, c.OC, c.in_row_stride, c.out_row_stride,
                                             c.ib_step, c.ob_step, c.OH, c.SH, c.SW, c.PH, c.PW,
                                             c.DH, c.DW, clamp, lo, hi, epilogue, *c.ctx);
                    return;
                case 3:
                    stem_conv_plane<T, 3, K>(c.out_ptr, c.in_ptr, c.w_ptr, c.b_ptr, c.N, c.IH,
                                             c.IW, c.OW, c.OC, c.in_row_stride, c.out_row_stride,
                                             c.ib_step, c.ob_step, c.OH, c.SH, c.SW, c.PH, c.PW,
                                             c.DH, c.DW, clamp, lo, hi, epilogue, *c.ctx);
                    return;
                default:
                    stem_conv_plane<T, 4, K>(c.out_ptr, c.in_ptr, c.w_ptr, c.b_ptr, c.N, c.IH,
                                             c.IW, c.OW, c.OC, c.in_row_stride, c.out_row_stride,
                                             c.ib_step, c.ob_step, c.OH, c.SH, c.SW, c.PH, c.PW,
                                             c.DH, c.DW, clamp, lo, hi, epilogue, *c.ctx);
                    return;
                }
            };
            switch (c.KH) {
            case 3:
                run(std::integral_constant<int, 3>{});
                return true;
            case 5:
                run(std::integral_constant<int, 5>{});
                return true;
            default:
                run(std::integral_constant<int, 7>{});
                return true;
            }
        }
    }
    return false;
}

/// The shared SME weight prepack (once per call). Blocks inside a region are
/// `slot_max` apart, and the start list is the tasks' own oc tiling —
/// `ocn_block` need not be a ZA-block multiple, so a per-chunk layout could
/// not be addressed.
template <class T> void pack_sme_weight_shared(FpConvCtx<T>& c, SmeFpShared<T>& s)
{
#if defined(NNOPS_ARCH_SME)
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
        if (!c.use_sme || c.sme_blob) {
            return;
        }
        constexpr DataType be_dt = std::is_same_v<T, float> ? DataType::f32 : DataType::f16;
        const int64_t nr = aarch64::sme_fp_nr;
        s.num_ic_blocks = (c.ic_per_group + c.icn_block - 1) / c.icn_block;
        s.start_prefix.assign(static_cast<size_t>(c.oc_chunks) + 1, 0);
        for (int64_t chunk = 0; chunk < c.oc_chunks; ++chunk) {
            const int64_t lo = chunk * c.pg.panels_oc / c.oc_chunks * c.pg.nr;
            const int64_t hi = std::min((chunk + 1) * c.pg.panels_oc / c.oc_chunks * c.pg.nr,
                                        c.oc_per_group);
            const int64_t starts = (hi - lo + c.ocn_block - 1) / c.ocn_block;
            s.start_prefix[static_cast<size_t>(chunk) + 1] =
                s.start_prefix[static_cast<size_t>(chunk)] + starts;
        }
        s.total_starts = s.start_prefix[static_cast<size_t>(c.oc_chunks)];
        s.slot_max = sme_b_panel_stride(be_dt, c.kdim_max);
        const int64_t max_blocks = (c.ocn_block + nr - 1) / nr;
        s.region_elems = max_blocks * s.slot_max;
        const int64_t slices = c.G * s.total_starts * s.num_ic_blocks;
        s.b.reset(static_cast<size_t>(slices * s.region_elems));
        if (c.karea > 1) {
            s.stage.reset(static_cast<size_t>(c.kdim_max * nr));
        }
        for (int64_t g = 0; g < c.G; ++g) {
            const T* const w_group = c.w_ptr + g * c.oc_per_group;
            for (int64_t chunk = 0; chunk < c.oc_chunks; ++chunk) {
                const int64_t oc_lo =
                    chunk * c.pg.panels_oc / c.oc_chunks * c.pg.nr;
                const int64_t oc_hi =
                    std::min((chunk + 1) * c.pg.panels_oc / c.oc_chunks * c.pg.nr,
                             c.oc_per_group);
                int64_t si = 0;
                for (int64_t ocn = oc_lo; ocn < oc_hi; ocn += c.ocn_block, ++si) {
                    const int64_t ocnc = std::min(c.ocn_block, oc_hi - ocn);
                    for (int64_t ib = 0; ib < s.num_ic_blocks; ++ib) {
                        const int64_t icn0 = ib * c.icn_block;
                        const int64_t icnc = std::min(c.icn_block, c.ic_per_group - icn0);
                        const int64_t kdim = icnc * c.karea;
                        T* const dst =
                            s.b.data() +
                            ((g * s.total_starts + s.start_prefix[static_cast<size_t>(chunk)] +
                              si) *
                                 s.num_ic_blocks +
                             ib) *
                                s.region_elems;
                        for (int64_t p0 = 0; p0 < ocnc; p0 += nr) {
                            const int64_t np = std::min(nr, ocnc - p0);
                            const T* const bsrc = w_group + ocn + p0 + icn0 * c.w_ic_stride;
                            T* const out = dst + (p0 / nr) * s.slot_max;
                            if (c.karea == 1) {
                                tile_pack_rhs_sme(false, static_cast<int>(np), kdim, out, bsrc,
                                                  static_cast<int>(c.w_ic_stride));
                            } else {
                                for (int t = 0; t < c.karea; ++t) {
                                    for (int64_t i = 0; i < icnc; ++i) {
                                        std::memcpy(
                                            s.stage.data() +
                                                (static_cast<int64_t>(t) * icnc + i) * nr,
                                            bsrc + t * c.w_tap_stride + i * c.w_ic_stride,
                                            static_cast<size_t>(np) * sizeof(T));
                                    }
                                }
                                tile_pack_rhs_sme(false, static_cast<int>(np), kdim, out,
                                                  s.stage.data(), static_cast<int>(nr));
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void)c;
    (void)s;
#endif
}

/// Resolve the context. Returns false when the stem kernel handled the call.
template <class T>
bool init_fp_ctx(FpConvCtx<T>& c, const Conv2DAttributes& attrs, TensorView& output,
                 std::span<const TensorView> inputs, const ComputeContext& ctx,
                 const Conv2DGemmPlan& plan, void* scratch)
{
    const auto& input = inputs[0];
    const auto& weight = inputs[1];
    c.attrs = &attrs;
    c.ctx = &ctx;
    c.bias_pad.bind(ctx);
    c.sme.b.bind(ctx);
    c.sme.stage.bind(ctx);
    c.has_bias = inputs.size() > 2;

    // Channel-last [N, H, W, C]: a "row" is one spatial line and a pixel's
    // channel vector is contiguous.
    c.N = input.shape(0);
    c.IC = input.shape(3);
    c.IH = input.shape(1);
    c.IW = input.shape(2);
    c.in_row_stride = input.row_stride_elems();

    // HWIO: the output channel is the last axis; a prepacked blob leads with it.
    c.sme_blob = weight.layout() == TensorLayout::PackedHWIOSme;
    c.prepacked = is_packed_conv_weight(weight.layout());
    c.OC = c.prepacked ? weight.shape(0) : weight.shape(3);

    c.OH = output.shape(1);
    c.OW = output.shape(2);
    c.out_row_stride = output.row_stride_elems();

    c.G = attrs.groups;
    c.ic_per_group = c.IC / c.G;
    c.oc_per_group = c.OC / c.G;

#if defined(NNOPS_ARCH_SME)
    // Only an oc block at least one ZA block wide (sme_fp_nr for fp) fills the
    // tiles; below that the per-tile A pack and the half-empty B blocks lose to
    // the NEON panels. A caller's prepacked HWIO blob is the NEON layout and
    // stays there too.
    constexpr bool sme_dtype = std::is_same_v<T, float> || std::is_same_v<T, half>;
    c.use_sme = sme_dtype && (c.sme_blob || (!c.prepacked && aarch64::available_sme() &&
                                             c.oc_per_group >= aarch64::sme_fp_nr));
#else
    c.use_sme = false;
#endif

    c.KH = static_cast<int>(attrs.kernel_size[0]);
    c.KW = static_cast<int>(attrs.kernel_size[1]);
    c.SH = static_cast<int>(attrs.stride[0]);
    c.SW = static_cast<int>(attrs.stride[1]);
    c.DH = static_cast<int>(attrs.dilation[0]);
    c.DW = static_cast<int>(attrs.dilation[1]);
    // The implicit GEMM gather only needs the leading pad; the trailing one has
    // already shaped the output view.
    c.PH = static_cast<int>(pad_begin(attrs, 0));
    c.PW = static_cast<int>(pad_begin(attrs, 1));
    c.karea = c.KH * c.KW;

    c.pointwise = plan.pointwise;
    c.icn_block = plan.icn_block;
    c.ocn_block = plan.ocn_block;
    c.m_block = static_cast<int>(plan.m_block);
    c.oh_chunks = plan.oh_chunks;
    c.ph_block = plan.ph_block;
    c.oc_chunks = plan.oc_chunks;

    c.ib_step = c.IH * c.in_row_stride;
    c.ob_step = c.OH * c.out_row_stride;

    // HWIO (TensorFlow's weight): [KH][KW][IC/G][OC]. The output channel is the
    // contiguous axis, so one (tap, input channel) is an OC-length run and the B
    // panel is a plain strided copy — no transpose. Dims, not pitch.
    c.w_ic_stride = c.prepacked ? 0 : weight.shape(3);
    c.w_tap_stride = c.prepacked ? 0 : weight.shape(2) * c.w_ic_stride;

    c.out_ptr = output.ptr<T>();
    c.in_ptr = input.ptr<T>();
    c.w_ptr = weight.ptr<T>();
    c.b_ptr = c.has_bias ? inputs[2].ptr<T>() : nullptr;
    c.esz = static_cast<int64_t>(sizeof(T));

    const FpFinish fin = fp_finish(attrs, c.has_bias);
    c.clamp_lo = fin.clamp_lo;
    c.clamp_hi = fin.clamp_hi;
    c.epi_folded = fin.epi_folded;
    c.epi_pass = fin.epi_pass;
    c.keep_orig = fin.keep_orig;
    c.seed_bias = fin.seed_bias;
    c.bias_seed = fin.bias_seed;
    c.need_epi = fin.need_epi;

    if (try_stem<T>(c)) {
        return false;
    }

    // ---- block geometry ----------------------------------------------------
    // Same function the plan read its blocks from; it must never disagree. The
    // choice tracks the engine, exactly as the plan's does.
    c.pg = c.use_sme ? conv_packed_weight_sme(attrs, c.ic_per_group, c.oc_per_group,
                                              weight.data_type()) :
                       conv_packed_weight(attrs, c.ic_per_group, c.oc_per_group,
                                          weight.data_type());
    if (!c.sme_blob) {
        NNOPS_ASSERT(c.pg.icn_block == c.icn_block && c.pg.ocn_block == c.ocn_block);
#if defined(NNOPS_ARCH_SME)
        NNOPS_ASSERT(c.pg.nr == (c.use_sme ? aarch64::sme_fp_nr : FpConvCtx<T>::nr_max));
#else
        NNOPS_ASSERT(c.pg.nr == FpConvCtx<T>::nr_max);
#endif
    }
    c.num_ic_blocks = c.pg.nfull_ic + (c.pg.tail_ic ? 1 : 0);
    c.kdim_max = c.pg.kdim_max;

    // ---- scratch -----------------------------------------------------------
    c.sc = gemm_scratch_layout(plan, c.esz);
    c.base = static_cast<char*>(scratch);
    c.shared_ptr = reinterpret_cast<T*>(c.base + c.sc.panel_off);
    c.shared = plan.shared_elems > 0;
    // The panels every task reads in place: the caller's blob, or this call's
    // prepack in the arena (null when the weight did not fit — each task then
    // packs its own into its slot).
    c.panels =
        (!c.use_sme && (c.prepacked || c.shared)) ? (c.prepacked ? c.w_ptr : c.shared_ptr) :
                                                    nullptr;

    // ---- the shared weight prepack (once per call) -------------------------
    if (c.shared && !c.use_sme) {
        const int64_t cols = (plan.shared_elems + c.OC - 1) / c.OC;
        const int64_t shape[] = {c.OC, cols};
        TensorView blob(std::span<const int64_t>(shape, 2), weight.data_type(), c.shared_ptr,
                        cols * c.esz, TensorLayout::PackedHWIO);
        conv_packed_weight_pack(attrs, weight, blob, ctx);
    }

    c.total = (c.N * c.G) * (c.oh_chunks * c.oc_chunks);
    const int nslots = ctx.cpu.thread_slot_count();
    c.per_thread = nslots > 0 && nslots < c.total;

    // The micro-kernel loads a bias panel at a time, so a group's bias must be
    // readable `nr_max` past its last channel. One padded copy covers every
    // group: lanes past a group are only read, and the store drops them.
    if (c.bias_seed) {
        const size_t need = static_cast<size_t>(c.OC + FpConvCtx<T>::nr_max);
        if (need <= static_cast<size_t>(FpConvCtx<T>::kBiasInline)) {
            std::memcpy(c.bias_inline, c.b_ptr,
                        static_cast<size_t>(c.OC) * sizeof(T));
            std::fill(c.bias_inline + c.OC, c.bias_inline + need, T{});
            c.bias_seed_ptr = c.bias_inline;
        } else {
            c.bias_pad.assign(need, T{});
            std::memcpy(c.bias_pad.data(), c.b_ptr,
                        static_cast<size_t>(c.OC) * sizeof(T));
            c.bias_seed_ptr = c.bias_pad.data();
        }
    }

    pack_sme_weight_shared(c, c.sme);
    return true;
}

/// The B panel a task reads: in place from a blob or a 1x1 weight, or packed
/// into its slot. The SME form carries a block stride instead of an ld.
template <class T> struct FpBPanel {
    const T* ptr = nullptr;
    int ld = 0;
    int64_t sme_stride = 0;
};

template <class T>
FpBPanel<T> fp_pick_b(const FpConvCtx<T>& c, int64_t g, int64_t icn, int64_t icnc,
                      int kdim, int64_t oc_chunk, int64_t ocn, int64_t ocnc, T* stage,
                      T* pack_buf)
{
    FpBPanel<T> b;
#if defined(NNOPS_ARCH_SME)
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
        if (c.use_sme) {
            if (c.sme_blob) {
                // The prepacked blob's block for (group, ic block, oc block);
                // consecutive oc blocks are one region apart.
                const int64_t slice =
                    (g * c.pg.num_ic_blocks + icn / c.icn_block) * c.pg.num_oc_blocks +
                    ocn / c.pg.nr;
                b.ptr = c.w_ptr + slice * c.pg.sme_region;
                b.sme_stride = c.pg.sme_region;
            } else {
                // The shared prepack's slice for this task's (group, oc start,
                // ic block); its first block is the task's own `ocn`.
                const int64_t oc_lo_chunk =
                    oc_chunk * c.pg.panels_oc / c.oc_chunks * c.pg.nr;
                const int64_t starts_before =
                    c.sme.start_prefix[static_cast<size_t>(oc_chunk)];
                const int64_t si_local = (ocn - oc_lo_chunk) / c.ocn_block;
                const int64_t slice =
                    (g * c.sme.total_starts + starts_before + si_local) *
                        c.sme.num_ic_blocks +
                    icn / c.icn_block;
                b.ptr = c.sme.b.data() + slice * c.sme.region_elems;
                b.sme_stride = c.sme.slot_max;
            }
            return b;
        }
    }
#endif
    const T* const w_g = c.w_ptr + g * c.oc_per_group;
    if (c.panels) {
        // The blob's own walk: this oc block's k block, in place.
        b.ptr = c.panels + c.pg.offset(g, icn / c.icn_block, ocn);
    } else if (c.karea == 1) {
        // A 1x1 weight is [ic][oc] with oc contiguous — a panel's k rows
        // already, `w_ic_stride` apart — so read it in place.
        b.ptr = w_g + ocn + icn * c.w_ic_stride;
        b.ld = static_cast<int>(c.w_ic_stride);
    } else {
        pack_block<T>(pack_buf,
                      gemm_panel_slot(kdim, FpConvCtx<T>::nr_max, c.esz, false,
                                      std::is_same_v<T, bfloat16>),
                      stage, w_g + ocn + icn * c.w_ic_stride, c.w_ic_stride, c.w_tap_stride,
                      ocnc, icnc, c.karea, FpConvCtx<T>::nr_max, kdim);
        b.ptr = pack_buf;
    }
    return b;
}

/// The A tile a pixel tile multiplies: the input run itself (pointwise), the
/// fused ZA gather on SME, or the dense im2col scratch.
template <class T> struct FpATile {
    const T* ptr = nullptr;
    int lda = 0;
    bool packed = false;
};

template <class T>
FpATile<T> fp_pick_a(const FpConvCtx<T>& c, const T* in_g, int64_t icn, int64_t icnc,
                     int64_t p, int64_t oh, int64_t ow0, int mc, bool flat, T* a_buf,
                     T* sme_a)
{
    FpATile<T> a;
    const int kdim = static_cast<int>(icnc * c.karea);
    if (c.pointwise) {
        a.ptr = in_g + oh * c.in_row_stride + ow0 * c.IC + icn;
        a.lda = static_cast<int>(c.IC);
        return a;
    }
    bool fused = false;
#if defined(NNOPS_ARCH_SME)
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
        // f16 pairs two K values in a word: an odd channel run would put a pair
        // across two taps.
        fused = c.use_sme && (c.IC % 2 == 0) && (c.in_row_stride % 2 == 0) &&
                (!std::is_same_v<T, half> || (icnc % 2) == 0);
    }
#endif
    if (fused) {
#if defined(NNOPS_ARCH_SME)
        // The ZA route's gather writes the packed A layout directly, so it needs
        // no separate transpose pass.
        aarch64::tile_im2col_pack_sme<T>(sme_a, in_g + icn, c.in_row_stride, c.IC, p,
                                static_cast<int>(c.OW), mc, static_cast<int>(c.IH),
                                static_cast<int>(c.IW), c.KH, c.KW, c.SH, c.SW, c.DH, c.DW,
                                c.PH, c.PW, static_cast<int>(icnc), c.karea);
        a.ptr = sme_a;
        a.lda = kdim;
        a.packed = true;
#endif
    } else {
        tiled_im2col<T>(a_buf, kdim, in_g + icn, c.in_row_stride, c.IC, T{}, p,
                        static_cast<int>(c.OW), flat, mc, static_cast<int>(c.IH),
                        static_cast<int>(c.IW), c.KH, c.KW, c.SH, c.SW, c.DH, c.DW, c.PH,
                        c.PW, static_cast<int>(icnc), c.karea);
        a.ptr = a_buf;
        a.lda = kdim;
    }
    return a;
}

/// One pixel tile: seed (add_to), multiply, and finish. The first icn block
/// builds the tile; later blocks accumulate.
template <class T>
void fp_mma_tile(const FpConvCtx<T>& c, int64_t g, int64_t icn, int64_t icnc, bool is_last_icn,
                 int mc, int64_t ocn, int64_t ocnc, T* tile, T* orig_tile,
                 const FpATile<T>& a, const FpBPanel<T>& b, T* sme_a, T* stage)
{
    const int kdim = static_cast<int>(icnc * c.karea);
    const int64_t ldc = c.OC;
    const T* const bias_g = c.b_ptr ? c.b_ptr + g * c.oc_per_group : nullptr;
    const T* const bias_col =
        c.bias_seed ? c.bias_seed_ptr + g * c.oc_per_group : nullptr;

    if (icn == 0 && c.attrs->add_to) {
        if (c.keep_orig) {
            tile_save<T>(orig_tile, tile, static_cast<int>(ldc), mc, static_cast<int>(ocnc));
        }
        if (c.seed_bias) {
            // The residual stays in the accumulator only on the identity
            // epilogue route; keep_orig saves it and the tile is the seed.
            tile_seed<T>(tile, static_cast<int>(ldc), mc, static_cast<int>(ocnc),
                         bias_g + ocn, /*add=*/!c.keep_orig);
        } else if (c.keep_orig) {
            // No bias: the tile holds the residual, which the epilogue adds
            // back itself.
            tile_zero<T>(tile, static_cast<int>(ldc), mc, static_cast<int>(ocnc));
        }
    }

    constexpr float kInf = std::numeric_limits<float>::infinity();
    const bool clamp_here = is_last_icn && c.epi_folded;
    const float c_lo = clamp_here ? c.clamp_lo : -kInf;
    const float c_hi = clamp_here ? c.clamp_hi : kInf;
    const bool zero_mode = icn == 0 && !c.attrs->add_to && !c.bias_seed;

    bool mma_sme = false;
#if defined(NNOPS_ARCH_SME)
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
        if (c.use_sme) {
            if (!a.packed) {
                tile_pack_lhs_sme(false, mc, kdim, sme_a, a.ptr, a.lda);
            }
            tile_mma_pack_sme(mc, static_cast<int>(ocnc), kdim, tile, static_cast<int>(ldc),
                              sme_a, b.ptr, b.sme_stride, c_lo, c_hi, zero_mode,
                              (icn == 0 && c.bias_seed) ? bias_col + ocn : nullptr);
            mma_sme = true;
        }
    }
#endif
    if (!mma_sme) {
        tile_mma_direct(mc, static_cast<int>(ocnc), kdim, tile, static_cast<int>(ldc), a.ptr,
                        a.lda, b.ptr, b.ld != 0 ? b.ld : -1, stage, c_lo, c_hi, zero_mode,
                        nullptr,
                        (icn == 0 && c.bias_seed) ? bias_col + ocn : nullptr);
    }

    if (is_last_icn && c.need_epi) {
        epilogue_inplace<T>(mc, static_cast<int>(ocnc), tile, static_cast<int>(ldc), nullptr,
                            c.attrs->epilogue, c.keep_orig ? orig_tile : nullptr, c.keep_orig);
    }
}

/// One task of the (batch, group) × oh-chunk × oc-chunk grid.
template <class T> void run_fp_task(const FpConvCtx<T>& c, int64_t t)
{
    const int64_t chunks_per_ng = c.oh_chunks * c.oc_chunks;
    const int64_t ng = t / chunks_per_ng;
    const int64_t rem = t % chunks_per_ng;
    // The oc-chunk varies fastest: neighbours in task order then cover
    // different weight rows, so their weight streams differ.
    const int64_t chunk = rem / c.oc_chunks;
    const int64_t oc_chunk = rem % c.oc_chunks;
    const int64_t n = ng / c.G;
    const int64_t g = ng % c.G;

    const int64_t slot =
        c.per_thread ? static_cast<int64_t>(c.ctx->cpu.current_thread_id()) : t;
    char* const slot_ptr = c.base + c.sc.head + slot * c.sc.slot_stride;
    T* const a_buf = reinterpret_cast<T*>(slot_ptr + c.sc.off_a);
    T* const orig_buf = reinterpret_cast<T*>(slot_ptr + c.sc.off_orig);
    T* const stage = reinterpret_cast<T*>(slot_ptr + c.sc.off_stage);
    T* const pack_buf = reinterpret_cast<T*>(slot_ptr + c.sc.off_pack);

    // The SME route's per-task A slab; B is the shared prepack.
    ScratchArray<T> sme_a(*c.ctx);
#if defined(NNOPS_ARCH_SME)
    if (c.use_sme) {
        constexpr int64_t kSmeARows = 2 * aarch64::sme_mr;
        const int64_t a_blocks = (c.m_block + kSmeARows - 1) / kSmeARows;
        sme_a.reset(static_cast<size_t>(a_blocks * sme_a_panel_stride(
                                             std::is_same_v<T, float> ? DataType::f32 :
                                                                        DataType::f16,
                                             c.kdim_max)));
    }
#endif

    T* const out_g = c.out_ptr + n * c.ob_step + g * c.oc_per_group;
    const T* const in_g = c.in_ptr + n * c.ib_step + g * c.ic_per_group;

    // This oh-chunk's contiguous row range, and its oc range. The oc split is
    // over *panels*, not channels: the blob holds panel p as channels
    // [p·nr, (p+1)·nr) of its k column, so a task starts where a panel does.
    const int64_t r0 = chunk * c.OH / c.oh_chunks;
    const int64_t r1 = (chunk + 1) * c.OH / c.oh_chunks;
    // An SME blob keeps the whole group on the weight axis (its plan sets
    // oc_chunks 1): starts and the ZA blocks then agree.
    const int64_t oc_lo =
        c.sme_blob ? 0 : oc_chunk * c.pg.panels_oc / c.oc_chunks * c.pg.nr;
    const int64_t oc_hi =
        c.sme_blob ? c.oc_per_group :
                     std::min((oc_chunk + 1) * c.pg.panels_oc / c.oc_chunks * c.pg.nr,
                              c.oc_per_group);

    // Dense rows make a pixel tile one contiguous run, so it may cross a row
    // boundary — which keeps a narrow plane's tiles at the full M. Pointwise
    // reads A the same way, so the input must be dense.
    const bool flat =
        c.out_row_stride == c.OW * c.OC && (!c.pointwise || c.in_row_stride == c.IW * c.IC);

    // A task may start mid-block (oc_chunks splits on panels), but the blob
    // holds one oc block at a time: end the tile where the block does, so its
    // panels keep the stride the kernel derives from kdim.
    const auto block_end = [&](int64_t ocn) {
        return c.panels ? std::min(oc_hi, (ocn / c.ocn_block + 1) * c.ocn_block) : oc_hi;
    };
    for (int64_t ocn = oc_lo; ocn < oc_hi;
         ocn = c.panels ? block_end(ocn) : ocn + c.ocn_block) {
        const int64_t oc_end = block_end(ocn);
        const int64_t ocnc = std::min(c.ocn_block, oc_end - ocn);
        T* const orig = c.keep_orig ? orig_buf : nullptr;

        for (int64_t pr = r0; pr < r1; pr += c.ph_block) {
            const int64_t pr1 = std::min(r1, pr + c.ph_block);
            const int64_t p_first = pr * c.OW;
            const int64_t p_last = pr1 * c.OW;
            // A short tail is re-split, keeping the step a multiple of MR.
            constexpr int64_t mr_step = mr_max_flt<T>();
            const int64_t p_span = std::max<int64_t>(p_last - p_first, 1);
            const int64_t p_tail = p_span % c.m_block;
            const int64_t p_step =
                (flat && p_tail != 0 && p_tail < mr_step && c.m_block >= 2 * mr_step) ?
                    (c.m_block / mr_step - 1) * mr_step :
                    c.m_block;

            for (int64_t icn = 0; icn < c.ic_per_group; icn += c.icn_block) {
                const int64_t icnc = std::min(c.icn_block, c.ic_per_group - icn);
                const bool is_last_icn = (icn + c.icn_block) >= c.ic_per_group;
                const int kdim = static_cast<int>(icnc * c.karea);

                const FpBPanel<T> b =
                    fp_pick_b(c, g, icn, icnc, kdim, oc_chunk, ocn, ocnc, stage, pack_buf);

                for (int64_t p = p_first; p < p_last;) {
                    const int64_t oh = p / c.OW;
                    const int64_t ow0 = p - oh * c.OW;
                    const int64_t left =
                        flat ? std::min(p_step, p_last - p) : (c.OW - ow0);
                    const int mc = static_cast<int>(std::min<int64_t>(c.m_block, left));

                    const FpATile<T> a = fp_pick_a(c, in_g, icn, icnc, p, oh, ow0, mc, flat,
                                                  a_buf, sme_a.data());
                    T* const tile = out_g + oh * c.out_row_stride + ow0 * c.OC + ocn;
                    T* const orig_tile =
                        orig ? orig + (p - p_first) * c.ocn_block : nullptr;

                    fp_mma_tile(c, g, icn, icnc, is_last_icn, mc, ocn, ocnc, tile, orig_tile,
                                a, b, sme_a.data(), stage);
                    p += flat ? p_step : mc;
                }
            }
        }
    }
}

// ---- grouped 3x3 direct path ----------------------------------------------
//
// A grouped convolution whose group is at most one SIMD width (regnet's 8->8
// groups, 3x3) has nothing to gain from writing the im2col tile to scratch and
// reading it straight back: the A tile's gather traffic is a large share of a
// K=72 GEMM, and ORT's NCHWc grouped route reads the NHWC pixels straight in.
// This path keeps the same prepacked B panels (row k = tap-major ic, the 8
// live output columns) and multiplies two/four pixels per weight load with the
// input read in place. Everything outside the narrow grouped shape falls back
// to the general implicit-GEMM grid above.

bool grouped_direct_ok(const Conv2DAttributes& attrs, const FpConvCtx<float>& c) noexcept
{
    if (c.karea != 9 || c.KH != 3 || c.KW != 3) {
        return false;
    }
    if (c.DH != 1 || c.DW != 1 || c.SH < 1 || c.SH > 2 || c.SW < 1 || c.SW > 2) {
        return false;
    }
    if (c.ic_per_group != 8 || c.oc_per_group < 1 || c.oc_per_group > 8) {
        return false;
    }
    if (c.panels == nullptr || c.oc_chunks != 1 || c.use_sme || c.sme_blob ||
        c.pointwise || c.keep_orig) {
        return false;
    }
    if (c.pg.nfull_ic != 1 || c.pg.tail_ic != 0 || c.pg.nr < 8) {
        return false;
    }
    if (attrs.add_to) {
        return false;
    }
    if (attrs.epilogue.quant != EpilogueQuantType::None ||
        attrs.epilogue.qdq_scale > 0.0f) {
        return false;
    }
    if (pad_begin(attrs, 0) != pad_end(attrs, 0) ||
        pad_begin(attrs, 1) != pad_end(attrs, 1)) {
        return false;
    }
    return true;
}

void grouped_direct_f32(const Conv2DAttributes& attrs, const FpConvCtx<float>& c,
                        const ComputeContext& ctx)
{
    using namespace nnops::simd;
    constexpr int MR = 8;
    const int64_t icg = c.ic_per_group;
    const int64_t ocg = c.oc_per_group;
    const int64_t w_row = c.pg.nr;
    const int64_t ow = c.OW, ohh = c.OH;
    const int64_t IH = c.IH, IW = c.IW, IC = c.IC, OC = c.OC;
    const int64_t in_rs = c.in_row_stride, out_rs = c.out_row_stride;
    const int64_t ib = c.ib_step, ob = c.ob_step;
    const int SH = c.SH, SW = c.SW, PH = c.PH, PW = c.PW;
    const Epilogue ep = attrs.epilogue;
    const bool has_epi = epilogue_is_active(ep);
    const float* const tag = nullptr;
    const float zeros[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool has_bias = c.b_ptr != nullptr;
    const float* const in_base = c.in_ptr;
    float* const out_base = c.out_ptr;
    const float* const panels = c.panels;
    const int64_t tasks = c.N * c.G * c.oh_chunks;

    ctx.cpu.run(0, tasks, [&](int64_t t) {
        const int64_t ng = t / c.oh_chunks;
        const int64_t chunk = t % c.oh_chunks;
        const int64_t n = ng / c.G;
        const int64_t g = ng % c.G;
        const int64_t r0 = chunk * ohh / c.oh_chunks;
        const int64_t r1 = (chunk + 1) * ohh / c.oh_chunks;
        const float* const in_g = in_base + n * ib + g * icg;
        float* const out_g = out_base + n * ob + g * ocg;
        const float* const wpanel = panels + c.pg.offset(g, 0, 0);

        float bias8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (has_bias) {
            const float* const bp = c.b_ptr + g * ocg;
            for (int64_t i = 0; i < ocg; ++i) {
                bias8[i] = bp[i];
            }
        }
        const v_f32x8 vbias = v_load(bias8);

        // Walk one output row at a time. A flat pixel index needed an integer
        // division per pixel and re-checked the row bounds for every tap; the
        // row loop hoists the three input row pointers once and keeps the
        // hot interior span free of per-pixel branches.
        for (int64_t oh = r0; oh < r1; ++oh) {
            const float* rowp[3];
            bool rowok[3];
            for (int kh = 0; kh < 3; ++kh) {
                const int64_t ih = oh * SH - PH + kh;
                rowok[kh] = ih >= 0 && ih < IH;
                rowp[kh] = rowok[kh] ? in_g + ih * in_rs : nullptr;
            }
            for (int64_t ow0 = 0; ow0 < ow; ow0 += MR) {
                const int M = static_cast<int>(std::min<int64_t>(MR, ow - ow0));
                v_f32x8 acc[MR];
                for (int m = 0; m < MR; ++m) {
                    acc[m] = vbias;
                }
                const bool x_interior =
                    M == MR && (ow0 * SW - PW) >= 0 &&
                    ((ow0 + M - 1) * SW + 2 - PW) < IW;
                const bool slide =
                    x_interior && SW == 1;
                if (slide) {
                    // Horizontal sliding window: for a fixed (kh, ic), the
                    // three tap weights are loaded once and each input pixel
                    // is broadcast once, feeding the up to three output
                    // pixels whose windows contain it. The old tap-major loop
                    // broadcast every pixel three times.
                    for (int kh = 0; kh < 3; ++kh) {
                        if (!rowok[kh]) {
                            continue;
                        }
                        const float* const rbase = rowp[kh];
                        for (int64_t ic = 0; ic < icg; ++ic) {
                            const int64_t w0 = ((kh * 3 + 0) * icg + ic) * w_row;
                            const int64_t w1 = ((kh * 3 + 1) * icg + ic) * w_row;
                            const int64_t w2 = ((kh * 3 + 2) * icg + ic) * w_row;
                            const v_f32x8 wv0 = v_load(wpanel + w0);
                            const v_f32x8 wv1 = v_load(wpanel + w1);
                            const v_f32x8 wv2 = v_load(wpanel + w2);
                            const float* const xp =
                                rbase + (ow0 - PW) * IC + ic;
                            {
                                const v_f32x8 x = v_set1(tag, xp[0]);
                                acc[0] = v_fmadd(wv0, x, acc[0]);
                            }
                            {
                                const v_f32x8 x = v_set1(tag, xp[IC]);
                                acc[1] = v_fmadd(wv0, x, acc[1]);
                                acc[0] = v_fmadd(wv1, x, acc[0]);
                            }
                            for (int j = 2; j < MR; ++j) {
                                const v_f32x8 x = v_set1(tag, xp[j * IC]);
                                acc[j] = v_fmadd(wv0, x, acc[j]);
                                acc[j - 1] = v_fmadd(wv1, x, acc[j - 1]);
                                acc[j - 2] = v_fmadd(wv2, x, acc[j - 2]);
                            }
                            {
                                const v_f32x8 x = v_set1(tag, xp[MR * IC]);
                                acc[MR - 1] = v_fmadd(wv1, x, acc[MR - 1]);
                                acc[MR - 2] = v_fmadd(wv2, x, acc[MR - 2]);
                            }
                            {
                                const v_f32x8 x = v_set1(tag, xp[(MR + 1) * IC]);
                                acc[MR - 1] = v_fmadd(wv2, x, acc[MR - 1]);
                            }
                        }
                    }
                } else {
                    for (int kh = 0; kh < 3; ++kh) {
                        if (!rowok[kh]) {
                            continue;
                        }
                        const float* const rbase = rowp[kh] - PW * IC;
                        for (int kw = 0; kw < 3; ++kw) {
                            const float* pin[MR];
                            if (x_interior) {
                                const float* const xbase = rbase + (ow0 * SW + kw) * IC;
                                for (int m = 0; m < MR; ++m) {
                                    pin[m] = xbase + static_cast<int64_t>(m) * SW * IC;
                                }
                            } else {
                                for (int m = 0; m < MR; ++m) {
                                    const int64_t x = (ow0 + m) * SW + kw;
                                    pin[m] = (x >= PW && x < IW + PW) ? rbase + x * IC : zeros;
                                }
                            }
                            const int64_t kbase = (kh * 3 + kw) * icg;
                            for (int64_t ic = 0; ic < icg; ++ic) {
                                const v_f32x8 wv = v_load(wpanel + (kbase + ic) * w_row);
                                for (int m = 0; m < MR; ++m) {
                                    const v_f32x8 av = v_set1(tag, pin[m][ic]);
                                    acc[m] = v_fmadd(wv, av, acc[m]);
                                }
                            }
                        }
                    }
                }
                for (int m = 0; m < M; ++m) {
                    if (has_epi) {
                        acc[m] = apply_epilogue_vec<float>(ep, tag, acc[m]);
                    }
                    float* const dst = out_g + oh * out_rs + (ow0 + m) * OC;
                    if (ocg == 8) {
                        v_store(dst, acc[m]);
                    } else {
                        alignas(32) float tmp[8];
                        v_store(tmp, acc[m]);
                        for (int64_t i = 0; i < ocg; ++i) {
                            dst[i] = tmp[i];
                        }
                    }
                }
            }
        }
    });
}

// ---- main kernel ----------------------------------------------------------

template <class T>
void conv2d_impl(const Conv2DAttributes& attrs, TensorView& output,
                 std::span<const TensorView> inputs, const ComputeContext& ctx,
                 const Conv2DGemmPlan& plan, void* scratch)
{
    FpConvCtx<T> c;
    if (!init_fp_ctx(c, attrs, output, inputs, ctx, plan, scratch)) {
        return;
    }
    if constexpr (std::is_same_v<T, float>) {
        if (grouped_direct_ok(attrs, c)) {
            grouped_direct_f32(attrs, c, ctx);
            return;
        }
    }
    ctx.cpu.run(0, c.total, [&](int64_t t) { run_fp_task(c, t); });
}


// =========================================================================
//  Plan
// =========================================================================

/// The dtype ladder this route admits; false leaves the caller's plan zeroed
/// (the unsupported answer).
bool conv_plan_dtypes_ok(const Conv2DAttributes& attrs, std::span<const TensorDesc> inputs,
                         std::span<const TensorDesc> outputs, bool quant) noexcept
{
    const DataType dt = inputs[0].dtype;
    const DataType wt_dt = inputs[1].dtype;
    const DataType out_dt = outputs[0].dtype;
    if (quant) {
        // Activation: pre-quantized (u8/s8), or fp (quantized per call).
        if (dt != DataType::u8 && dt != DataType::s8 && dt != DataType::f32 &&
            dt != DataType::f16) {
            return false;
        }
        const bool int_out = out_dt == DataType::s8 || out_dt == DataType::u8;
        if (!int_out && out_dt != DataType::f32 && out_dt != DataType::f16) {
            return false;
        }
        if (!int_out && (dt == DataType::f32 || dt == DataType::f16) && out_dt != dt) {
            return false;
        }
        if (inputs.size() > 2) {
            const DataType bias_dt = inputs[2].dtype;
            if (int_out) {
                // s32 is the accumulate-domain bias; f32 is the value the fp
                // write-back adds. Both reach the epilogue: the int32 one is
                // scaled into the float by the row's (s_a·s_b).
                if (bias_dt != DataType::s32 && bias_dt != DataType::f32) {
                    return false;
                }
            } else if (bias_dt != out_dt) {
                return false;
            }
        }
        // Only the reference implements add_to's fold on the quantized route.
        return !attrs.add_to;
    }
    if (!is_fp_activation_dtype(dt)) {
        return false;
    }
    if (wt_dt != dt || out_dt != dt) {
        return false;
    }
    return inputs.size() <= 2 || inputs[2].dtype == dt;
}

Conv2DGemmPlan make_plan(const Conv2DAttributes& attrs, std::span<const TensorDesc> inputs,
                         std::span<const TensorDesc> outputs, int num_threads,
                         bool use_thread_slots, int64_t num_slots)
{
    NNOPS_ASSERT(inputs.size() >= 2);
    NNOPS_ASSERT(outputs.size() >= 1);

    const auto& in = inputs[0];
    const auto& wt = inputs[1];
    const auto& out = outputs[0];

    Conv2DGemmPlan plan;

    const DataType dt = in.dtype;
    const bool quant = is_quantized_conv2d(wt.dtype);
    if (!conv_plan_dtypes_ok(attrs, inputs, outputs, quant)) {
        return plan;
    }

    const int64_t N = in.dims[0];
    const int64_t IC = in.dims[3];
    // The weight is TensorFlow's [KH, KW, IC/G, OC]; anything else
    // is not this route's — except the prepacked blob, whose shape leads with OC
    // (see conv_packed_weight_desc).
    const bool sme_blob = wt.layout == TensorLayout::PackedHWIOSme;
    const bool prepacked = is_packed_conv_weight(wt.layout);
    if (!is_channel_last_weight(wt.layout) && !prepacked) {
        return plan;
    }
    const int64_t OC = prepacked ? wt.dims[0] : wt.dims[3];
    const int64_t OH = out.dims[1];
    const int64_t OW = out.dims[2];

    const int64_t G = attrs.groups;
    const int64_t ic_per_group = IC / G;
    const int64_t oc_per_group = OC / G;
    const int64_t karea = attrs.kernel_size[0] * attrs.kernel_size[1];

    // A 1x1 kernel at unit stride with no padding reads the input row itself as
    // A — no gather. No pitch test needed: a pixel's channels are contiguous
    // whatever the row pitch, and a tile never leaves its output row.
    plan.pointwise = (karea == 1 && attrs.stride[0] == 1 && attrs.stride[1] == 1 &&
                      pad_begin(attrs, 0) == 0 && pad_end(attrs, 0) == 0 &&
                      pad_begin(attrs, 1) == 0 && pad_end(attrs, 1) == 0);

#if defined(NNOPS_ARCH_SME)
    // The SME route's tile is two 16-row ZA faces: 32 pixels. A 24-row kMBlock
    // would leave a quarter of every tile's rows dead and take the masked
    // fallback instead of the pair load.
    const bool sme_route = !quant &&
                           (sme_blob || (!prepacked && aarch64::available_sme() &&
                                         oc_per_group >= aarch64::sme_fp_nr));
#else
    constexpr bool sme_route = false;
#endif

    // The block sizes are the prepacked weight's geometry: conv_packed_weight
    // resolves them from the attributes and the weight's dims alone, and a plan
    // choosing again would size panels the blob does not hold. The geometry
    // follows the engine that will run it: an fp weight the ZA route takes gets
    // the ZA blocking whether it arrives as the blob or raw (the raw path packs
    // its own B into the same layout), and everything else keeps the NEON
    // panels.
    const ConvPackedWeight pg = (sme_blob || sme_route) ?
                                    conv_packed_weight_sme(attrs, ic_per_group, oc_per_group,
                                                           wt.dtype) :
                                    conv_packed_weight(attrs, ic_per_group, oc_per_group, wt.dtype);
    plan.icn_block = pg.icn_block;
    plan.ocn_block = pg.ocn_block;
    const int64_t nr_for_split = pg.nr;
#if defined(NNOPS_ARCH_SME)
    // The int8 route's A tile is 256 pixels whatever the row width. Width was
    // once the gate here, on the theory that a narrow row cannot fill the tile;
    // measured, the opposite holds — the tile is what the kernel wants, and a
    // 24-pixel one (the NEON kMBlock) re-walks the whole packed B every 24
    // pixels. 28x28 128->128 ran 128 us against 104 us at 128 pixels; 256
    // gives another 1-2% on top by halving the calls again.
    const bool sme_i8_route = quant &&
                              (sme_blob || (!prepacked && aarch64::available_sme() &&
                                            oc_per_group >= aarch64::sme_nr_max));
    static_assert(16 * aarch64::sme_mr <= kMaxMBlock, "kMaxMBlock must cover the int8 tile");
    plan.m_block = sme_route ? 2 * aarch64::sme_mr : (sme_i8_route ? 16 * aarch64::sme_mr : kMBlock);
#else
    // The pixel tile is the unit over which a packed weight's whole B panel set
    // is re-walked and a per-tile A pack/accumulator setup is paid for. A
    // 24-row kMBlock (4 x MR) is a quarter of that walk for a 1x1 conv, where
    // the arithmetic per pixel is only IC*OC, so the pointwise routes take a
    // whole row run instead (the tile loop clamps to the row tail and re-splits
    // a short one): a 32->32 int8 conv at 160x160 spent more time in the walk
    // than in the MMA, and the fp routes gain the same walk back (~10% on
    // MobileNetV2 at 4T). The multi-tap routes keep kMBlock, whose A gather
    // would grow the per-slot scratch with the tile.
    plan.m_block = plan.pointwise ? 256 : kMBlock;
#endif
    plan.oh_chunks = 1;
    plan.oc_chunks = 1;

    const int64_t NG = N * G;
    const int64_t nt = std::max<int64_t>(num_threads, 1);
    const int64_t esz = quant ? 1 : static_cast<int64_t>(data_type_size(dt));

    // Rows first (the axis every task shares), then the weight axis when the
    // rows cannot fill the pool.
    //
    // A row chunk must still be worth a micro-kernel tile: split a 7x7 plane to
    // one row and each task is seven pixels against a 24-row tile. The cap is
    // therefore on *pixels* per chunk, not rows.
    //
    // Choose the row split by makespan, not just by "fill the pool": grouped
    // convs make their parallelism on the group axis (regnet: G = 6/13/26), so
    // NG tasks on 4 workers ran 6 as 2 waves, 13 as 4 and 26 as 7. Splitting
    // each group's rows until NG*oh is a multiple of the team balances the
    // waves (G=6 -> oh=2, G=13 -> oh=4, G=26 -> oh=2); the split only repeats
    // a task's own im2col gather, never the shared weight pack.
    const int64_t plane_pixels = std::max<int64_t>(OH, 1) * std::max<int64_t>(OW, 1);
    const int64_t max_row_chunks = std::max<int64_t>(1, plane_pixels / kTaskMinPixels);
    const int64_t max_oh = std::min<int64_t>(
        std::min<int64_t>(max_row_chunks, std::max<int64_t>(OH, 1)),
        std::max<int64_t>(nt, 1));
    int64_t best_oh = 1;
    // waves / tasks: 1/nt is the balanced optimum; ties keep the smaller split.
    double best_ratio = 1e30;
    for (int64_t oh = 1; oh <= max_oh; ++oh) {
        const int64_t tasks = std::max<int64_t>(NG * oh, 1);
        const int64_t waves = (tasks + nt - 1) / nt;
        const double ratio = static_cast<double>(waves) / static_cast<double>(tasks);
        if (ratio + 1e-12 < best_ratio) {
            best_ratio = ratio;
            best_oh = oh;
        }
    }
    plan.oh_chunks = best_oh;
    const int64_t plane_tasks = NG * plan.oh_chunks;
    // The ZA routes keep one whole group on the weight axis: their task tile is
    // the group's whole oc width, so a chunk would start mid-tile and re-gather
    // the same pixels for a slice of it.
    //
    // A thread with no task costs far more than the gather a weight split
    // duplicates, so the split starts as soon as the plane axis alone leaves the
    // pool short — not at 2x oversubscription, which left a 14x14 plane's row
    // chunks on four threads (14x14 512->512 sat at 2.3x on 4T against the 4x
    // the kernel itself scales by; it reads 3.9x once the split fires).
    if (!sme_blob && !sme_route && plane_tasks < nt) {
        // The weight split divides N, so its granularity is a panel (`nr`): two
        // panels per chunk is the smallest split that fills a micro-kernel tile.
        // Splitting 96 oc seven ways leaves 14 live lanes of a 16-wide panel.
        const int64_t max_chunks = std::max<int64_t>(1, oc_per_group / (2 * nr_for_split));
        const int64_t want = (nt + plane_tasks - 1) / plane_tasks;
        plan.oc_chunks = std::clamp<int64_t>(want, 1, max_chunks);
    }

    const bool has_bias = inputs.size() > 2;
    // Mirror fp_finish: a clip bound alone is an active epilogue (it needs the
    // pass), and add_to keeps the residual tile for that pass unless
    // pre-activation reorders it. Sizing must not decide this differently.
    constexpr float kInf = std::numeric_limits<float>::infinity();
    const bool clipped = attrs.epilogue.min_clip > -kInf || attrs.epilogue.max_clip < kInf;
    const bool qdq = attrs.epilogue.qdq_scale > 0.0f;
    const bool epi_active =
        attrs.epilogue.type != EpilogueActivateType::None || clipped || qdq;
    const bool epi_folded = !attrs.add_to && !has_bias && !clipped && !qdq &&
                            (attrs.epilogue.type == EpilogueActivateType::Relu ||
                             attrs.epilogue.type == EpilogueActivateType::Relu6);
    const bool pre_act = attrs.add_to && attrs.residual_pre_activation;
    const bool keep_orig = !quant && attrs.add_to && epi_active && !epi_folded && !pre_act;

    // The residual tile set must cover the task's whole row range for one oc
    // block; split the rows further until it fits (parallelism, not memory).
    if (keep_orig) {
        while (plan.oh_chunks < OH &&
               ((OH + plan.oh_chunks - 1) / plan.oh_chunks) * OW * plan.ocn_block > kTaskTileCap) {
            ++plan.oh_chunks;
        }
    }

    const int64_t rows_in_task = (OH + plan.oh_chunks - 1) / plan.oh_chunks;

    // Rows per accumulator pass. The accumulator is re-read and written once per
    // ic block over the rows one pass covers, so that set — not the whole task —
    // must stay in cache: a 56×56 full-tile set is 800 KB and every pass went to
    // DRAM. The shared prepack makes the extra passes free; a per-task pack pays
    // one pack per (oc block, pass, ic block).
    const int64_t pass_esz = std::max<int64_t>(4, esz);
    plan.ph_block =
        std::clamp<int64_t>(kPassAccBytes / (pass_esz * plan.ocn_block * std::max<int64_t>(OW, 1)),
                            1, std::max<int64_t>(rows_in_task, 1));

    const int64_t nr_max = pg.nr;
    const int64_t kdim_max = pg.kdim_max;

#if !defined(NNOPS_ARCH_SME)
    // The integer route's A tile was the fp route's 24 pixels, but its kernel
    // is 8x16 and its packed B panel is re-walked once per tile: at K = 576 a
    // 24-pixel tile streams the whole 36 KiB panel 21 times a pass. Size the
    // tile by the panel instead — about 64 KiB of A — which is what the SME
    // route already does (128-256 pixels). Large-K shapes clamp to the old
    // tile, where B no longer fits anyway.
    if (quant) {
        const int64_t kdim4 = (kdim_max + 3) & ~int64_t{3};
        const int64_t by_panel = 65536 / std::max<int64_t>(kdim4, 1);
        const int64_t m_block = std::clamp<int64_t>(by_panel, kMBlock, 128);
        plan.m_block = m_block & ~int64_t{7};
    }
#endif
    const int64_t panels_per_oc = pg.panels_oc;

    // The panels: the caller's blob, or one store per call written by this
    // route's own prepack in the identical layout — so a raw and a prepacked
    // call address them the same way, and the weight-axis split needs no
    // special case. Past the cap, one panel set per slot, packed per task.
    const bool shared = !prepacked && pg.total * esz <= kPrepackCap;

    plan.shared_elems = shared ? pg.total : 0;
    plan.pack_size = (prepacked || shared) ? 0 : panels_per_oc * pg.slot_full;
    // int8 gathers bytes padded to whole 4-byte groups (the direct-A kernel reads
    // kc four at a time) — which is why a pointwise int8 tile whose channel block
    // is not a multiple of 4 still needs the gather buffer: the in-row A read
    // cannot be zero-padded.
    const bool pw_gather = quant && plan.pointwise && (ic_per_group % 4 != 0);
    // The quantized route hands the MMA a *packed* A panel (direct-A costs
    // ~2.7x the uops). The panel region comes first in the slot's A area, so its
    // stride is the gather's offset.
    plan.a_pack_stride =
        quant ? gemm_align64(
                    static_cast<int64_t>(num_panels_max(static_cast<int>(plan.m_block), MR_I8)) *
                    geom_ldd_i8_a((kdim_max + 3) & ~int64_t{3})) :
                0;
    plan.a_size = plan.a_pack_stride + ((plan.pointwise && !pw_gather) ?
                                            0 :
                                            plan.m_block * (quant ? ((kdim_max + 3) & ~int64_t{3}) :
                                                                    kdim_max + kABSlack));
    // In HWIO a panel's k row is one OC-length run, nothing transposed. A 1x1
    // weight is read in place and needs only the tail's panel; a multi-tap one
    // restages a whole panel. Either way, only when a task does pack — which
    // neither a prepacked weight nor a shared per-call one does.
    plan.stage_size = plan.pack_size > 0 ? nr_max * kdim_max : 0;
    const int64_t pass_tiles = plan.ph_block * OW;
    plan.orig_size = keep_orig ? pass_tiles * plan.ocn_block : 0;
    // The int32 accumulator is a per-slot tile set shaped like the residual.
    plan.acc_size = quant ? pass_tiles * plan.ocn_block : 0;
    // An fp activation is materialized into a compact s8 NHWC plane once per
    // call. A pre-quantized u8 one is materialized too when it takes the
    // pointwise route (whose in-row A read cannot shift bytes) or the SME one,
    // whose gather packs A straight out of ZA rows and so cannot shift either.
#if defined(NNOPS_ARCH_SME)
    const bool sme_i8_plane = !prepacked && aarch64::available_sme() &&
                              oc_per_group >= aarch64::sme_nr_max;
#else
    constexpr bool sme_i8_plane = false;
#endif
    const bool fp_act = (dt == DataType::f32 || dt == DataType::f16);
    plan.quant_size = (quant && (fp_act || (dt == DataType::u8 &&
                                            (plan.pointwise || sme_blob || sme_i8_plane)))) ?
                          N * in.dims[1] * in.dims[2] * IC :
                          0;

    const int64_t total = NG * plan.oh_chunks * plan.oc_chunks;
    const int64_t avail = (num_slots > 0) ? num_slots : nt;
    plan.num_slots = (use_thread_slots && avail < total) ? avail : total;

    plan.workspace_size = static_cast<size_t>(gemm_scratch_layout(plan, esz).total);
    return plan;
}

} // anonymous namespace

/// The float ladder: the activation's element type picks the kernel. The plan
/// refused every combination this would miss — a refusal here means the plan and
/// the ladder disagree, not that the caller asked for something odd.
Status conv2d_fp_impl(const Conv2DAttributes& attrs, TensorView& output,
                      std::span<const TensorView> inputs, const ComputeContext& ctx,
                      const Conv2DGemmPlan& plan, void* scratch)
{
    switch (inputs[0].data_type()) {
    case DataType::f32:
        conv2d_impl<float>(attrs, output, inputs, ctx, plan, scratch);
        return Status::ok;
    case DataType::f16:
        conv2d_impl<half>(attrs, output, inputs, ctx, plan, scratch);
        return Status::ok;
#ifdef NNOPS_ARCH_AARCH64
    case DataType::bf16:
        conv2d_impl<bfloat16>(attrs, output, inputs, ctx, plan, scratch);
        return Status::ok;
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace impl

// =========================================================================
//  The shared driver — plan, column split, pool, then the family's leaf
// =========================================================================

namespace {

/// [N, H, W, C] cut to `len` columns from `col0`, pitch and layout kept: a
/// column is a whole channel vector.
TensorView wide_window(const TensorView& v, int64_t col0, int64_t len)
{
    const int64_t unit = static_cast<int64_t>(data_type_stride_unit(v.data_type()));
    const int64_t off = col0 * v.shape(3) * unit;
    const int64_t s[4] = {v.shape(0), v.shape(1), len, v.shape(3)};
    auto* base =
        const_cast<char*>(static_cast<const char*>(static_cast<const void*>(v.ptr<uint8_t>())));
    return TensorView(std::span<const int64_t>(s, 4), v.data_type(), base + off, v.pitch(),
                      v.layout(), v.quant_params());
}

/// A one-row output has no oh axis to split, so the plan is left with the weight
/// — and a weight chunk still needs every activation: it duplicates the im2col
/// gather once per chunk where a column chunk divides it. MLAS picks between M
/// and N for the same reason (the larger one), and for a one-row image N = the
/// row is normally the larger. Returns the column-chunk count, 1 for whole.
int64_t wide_split_chunks(const Conv2DAttributes& attrs, std::span<const TensorView> inputs,
                          const TensorView& output, const Conv2DGemmPlan& plan,
                          const ComputeContext& ctx)
{
    const TensorView& input = inputs[0];
    const TensorView& weight = inputs[1];
    const int64_t OW = output.shape(2);
    const int64_t IW = input.shape(2);
    const int64_t workers = std::max<int64_t>(ctx.cpu.worker_count(), 1);
    if (output.shape(1) != 1 || workers <= 1 || inputs.size() > 4) {
        return 1;
    }

    // A chunk pays the weight's halo again, so eight effective kernels of output
    // amortize it. The quantized route also repacks the whole weight into the
    // MMA's A panels per task — compute, not traffic, invisible to the bound
    // below — so its chunks stay longer.
    const int64_t k_eff = attrs.dilation[1] * (attrs.kernel_size[1] - 1) + 1;
    const int64_t min_len =
        std::max<int64_t>(8 * k_eff, is_quantized_conv2d(weight.data_type()) ? 128 : 1);
    if (OW < 2 * min_len || (OW - 1) * attrs.stride[1] - pad_begin(attrs, 1) >= IW) {
        return 1;
    }

    // 1 + 8·io/weight: past that the chunks bury the compute in weight streams.
    const int64_t weight_bytes =
        weight.numel() * static_cast<int64_t>(data_type_size(weight.data_type()));
    const int64_t io_bytes =
        input.numel() * static_cast<int64_t>(data_type_size(input.data_type())) +
        output.numel() * static_cast<int64_t>(data_type_size(output.data_type()));
    const int64_t by_traffic = 1 + (8 * io_bytes) / std::max<int64_t>(weight_bytes, 1);

    // Batch, group and oh divide the gather; only oc_chunks buys width by
    // duplicating it.
    const int64_t plane_items = input.shape(0) * attrs.groups * plan.oh_chunks;
    const int64_t tasks = plane_items * plan.oc_chunks;
    const int64_t chunks = std::clamp<int64_t>(std::min(workers, OW / min_len), 1, by_traffic);

    // Take the column axis only when it is at least as wide as the plan's own
    // grid, and only where that grid is thin: once batch and group fill the
    // pool the split adds no parallelism, only the halo and the weight re-read
    // (a batch-8 layer at 4T read 0.79x with it).
    return (chunks < std::min(workers, tasks) || plane_items >= workers) ? 1 : chunks;
}

/// The shared prologue: descriptors from the views, one plan, one scratch arena,
/// then the family's leaf. A zeroed plan (icn_block 0) is the "unsupported
/// dtype combination" answer, refused before anything is allocated.
Status conv2d_gemm_run(const Conv2DAttributes& attrs, TensorView& output,
                       std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    // conv2d validates at most three operands; keep the descriptor bundle on
    // the stack so the per-call path never allocates.
    if (inputs.size() < 2 || inputs.size() > 3) {
        return Status::invalid_argument;
    }
    std::array<TensorDesc, 3> desc_storage;
    for (size_t i = 0; i < inputs.size(); ++i) {
        desc_storage[i] = inputs[i].desc();
    }
    const std::span<const TensorDesc> descs(desc_storage.data(), inputs.size());
    const TensorDesc outs[] = {output.desc()};

    const Conv2DGemmPlan plan =
        impl::make_plan(attrs, descs, outs, ctx.cpu.thread_count(),
                        ctx.cpu.thread_slot_count() > 0, ctx.cpu.thread_slot_count());
    if (plan.icn_block <= 0) {
        return Status::unsupported;
    }

    // The column split: each chunk is one serial call on its own output window,
    // so no nested region is opened, and the chunks write disjoint columns —
    // bit-exact whatever the count.
    const int64_t col_chunks = wide_split_chunks(attrs, inputs, output, plan, ctx);
    if (col_chunks > 1) {
        const int64_t OW = output.shape(2);
        const int64_t IW = inputs[0].shape(2);
        const int64_t S = attrs.stride[1];
        const int64_t P = pad_begin(attrs, 1);
        const std::array<int64_t, 2> gb = {pad_begin(attrs, 0), P};
        const std::array<int64_t, 2> ge = {pad_end(attrs, 0), pad_end(attrs, 1)};
        std::atomic<int> fail{0};
        ctx.cpu.run(0, col_chunks, [&](int64_t c) {
            const int64_t o0 = c * OW / col_chunks;
            const int64_t o1 = (c + 1) * OW / col_chunks;
            const int64_t origin = std::max<int64_t>(0, o0 * S - P);
            Conv2DAttributes ac = attrs;
            // A chunk shifted right by k pixels needs k·S less leading pad.
            ac.padding_begin = gb;
            ac.padding_begin[1] = std::max<int64_t>(0, P - o0 * S);
            ac.padding_end = ge;
            TensorView ops[4];
            std::copy(inputs.begin(), inputs.end(), ops);
            ops[0] = wide_window(inputs[0], origin, IW - origin);
            TensorView out_c = wide_window(output, o0, o1 - o0);
            const Status st = conv2d_implicit_gemm_kernel(
                ac, out_c, std::span<const TensorView>(ops, inputs.size()), ComputeContext{});
            if (!is_ok(st)) {
                fail.store(static_cast<int>(st), std::memory_order_relaxed);
            }
        });
        const auto r = static_cast<Status>(fail.load());
        return is_ok(r) ? Status::ok : r;
    }

    // A pointwise call with no add_to needs no scratch; a small stack block
    // keeps the unreferenced pointers valid without an arena round trip.
    alignas(64) char no_scratch[64] = {};
    ScratchPtr scratch;
    void* scratch_ptr = no_scratch;
    if (plan.workspace_size != 0) {
        if (!scratch.reset(ctx, plan.workspace_size)) {
            return Status::out_of_memory;
        }
        scratch_ptr = scratch.get();
    }

    // The weight's dtype is the family, whatever the activation is: an s8 weight
    // selects the quantized kernels, and a pre-quantized activation does not.
    return is_quantized_conv2d(inputs[1].data_type()) ?
               impl::conv2d_quant_impl(attrs, output, inputs, ctx, plan, scratch_ptr) :
               impl::conv2d_fp_impl(attrs, output, inputs, ctx, plan, scratch_ptr);
}

} // anonymous namespace

// =========================================================================
//  The prepacked weight (conv2d_prepack_weight, im2col route)
// =========================================================================
//
// The pack compute() otherwise does is a function of the weight alone, so it is
// a load-time artifact: query a descriptor, allocate, fill once — the same
// two-step contract as the Winograd U. It is safe because the geometry comes from
// the attributes plus the weight's own dims, never the activation (hence these
// take channel counts, not a plan), and the plan adopts icn_block/ocn_block from
// conv_packed_weight rather than choosing again — so "the panels
// prepackWeights built" and "the panels the plan sized for" are one decision.
//
// The packed blob is addressed by *panel*: panel p holds output channels
// [p·nr, (p+1)·nr) of one k block, for every k block of the group — so any
// panel-aligned oc range is readable and the plan's N tile stops constraining it.

ConvPackedWeight conv_packed_weight(const Conv2DAttributes& attrs, int64_t ic_per_group,
                                             int64_t oc_per_group, DataType weight_dtype)
{
    ConvPackedWeight g;
    if (ic_per_group <= 0 || oc_per_group <= 0 || attrs.groups <= 0) {
        return g;
    }

    const int64_t karea = attrs.kernel_size[0] * attrs.kernel_size[1];
    const bool quant = is_quantized_conv2d(weight_dtype);
    const int64_t esz = quant ? 1 : static_cast<int64_t>(data_type_size(weight_dtype));

    // Block sizes factorised here so the plan has one place to read them from and
    // prepackWeights can resolve them without an activation. A 1x1 weight at unit
    // stride runs K over the whole channel count in one pass; padding is not
    // consulted (no input shape), and a padded 1x1 gathers with the same wide K.
    const bool unit_1x1 = karea == 1 && attrs.stride[0] == 1 && attrs.stride[1] == 1;
    g.nr = quant ? NR_MAX_I8 : nr_max_dt(weight_dtype);
    // At least 32 input channels per k block: with a raw weight this geometry
    // is also the plan the ZA route packs its per-call B slab against, and a
    // shorter block (16 channels of a 3x3 is 144) leaves the tile's K loop too
    // short to amortise the per-call store and setup — 1050 GFLOPS at 144
    // against 1560 at 576.
    constexpr int64_t kSmeIcMin = 32;
    // The quantized route takes the group's whole K as well. Its side of the
    // trade is the gather: the nine-tap addressing is per pixel and per tap, so
    // a 32-channel block pays it once per block -- eight times for a 256-channel
    // 3x3. Whole-K measured 15% off all six ResNet18 shapes.
    g.icn_block =
        (unit_1x1 || quant) ? ic_per_group :
                   std::min<int64_t>(std::max<int64_t>(
                                         impl::get_ic_block(karea, ic_per_group), kSmeIcMin),
                                     ic_per_group);
    // A huge multi-tap quantized group (the ASPP 2048->256 dilated 3x3s, kdim
    // 18432) streams a multi-megabyte B panel per pixel tile; split its K so a
    // panel set stays near L2 while the output partials are re-read (much less
    // traffic than re-streaming the weights).
    if (quant && !unit_1x1 && karea > 1 &&
        ic_per_group * karea > int64_t{6144} && g.icn_block > 64) {
        const int64_t max_ic = std::max<int64_t>(64, int64_t{2304} / karea);
        if (g.icn_block > max_ic) {
            const int64_t blocks = (ic_per_group + max_ic - 1) / max_ic;
            g.icn_block = ((ic_per_group + blocks - 1) / blocks + 15) & ~int64_t{15};
        }
    }
    // Balance the oc blocks rather than taking kOcnBlock and leaving a sliver:
    // 144 is 80 + 64, not 128 + 16 (an eighth-full block paying every per-block
    // cost: accumulator fill, A pack, epilogue).
    const int64_t oc_blocks_wanted =
        oc_per_group <= impl::kOcnSingleCap ?
            1 :
            (oc_per_group + impl::kOcnBlock - 1) / impl::kOcnBlock;
    const int64_t per_block = (oc_per_group + oc_blocks_wanted - 1) / oc_blocks_wanted;
    g.ocn_block = std::min<int64_t>(oc_per_group, ((per_block + g.nr - 1) / g.nr) * g.nr);

    g.kdim_max = g.icn_block * karea;
    const bool bf16 = weight_dtype == DataType::bf16;
    g.slot_full = gemm_panel_slot(g.kdim_max, g.nr, esz, quant, bf16);
    g.nfull_ic = ic_per_group / g.icn_block;
    g.tail_ic = ic_per_group - g.nfull_ic * g.icn_block;
    g.slot_tail = g.tail_ic ? gemm_panel_slot(g.tail_ic * karea, g.nr, esz, quant, bf16) : 0;
    g.col_elems = g.nfull_ic * g.slot_full + (g.tail_ic ? g.slot_tail : 0);
    // ⌈⌉, not ÷: a lone oc block is the group's own width, which need not be a
    // multiple of nr (24 channels is two panels, one of them half live).
    g.block_panels = (g.ocn_block + g.nr - 1) / g.nr;
    // Count the group's panels the way the blob addresses them — one whole
    // block_panels column per oc block — not as ⌈oc_per_group/nr⌉. The two
    // differ whenever ocn_block's rounding up to nr leaves the last block
    // part-full: 512 channels on aarch64 are 2 blocks of 264, i.e. 44 panels,
    // where ⌈512/12⌉ = 43. Sizing by the blocks is what keeps the last block's
    // shorter panel column inside the buffer.
    const int64_t num_oc_blocks = (oc_per_group + g.ocn_block - 1) / g.ocn_block;
    g.panels_oc = num_oc_blocks * g.block_panels;
    g.group_elems = g.panels_oc * g.col_elems;
    g.total = attrs.groups * g.group_elems;
    if (quant) {
        // The R_b table trails the panels: int32 per output channel, the only
        // part of the blob that is not panel-formatted.
        g.sums_off = g.total;
        const int64_t bytes = attrs.groups * oc_per_group * static_cast<int64_t>(sizeof(int32_t));
        g.total += (bytes + 3) & ~int64_t{3};
    }
    return g;
}

ConvPackedWeight conv_packed_weight_sme(const Conv2DAttributes& attrs, int64_t ic_per_group,
                                        int64_t oc_per_group, DataType weight_dtype)
{
    ConvPackedWeight g;
    const bool q8 = weight_dtype == DataType::s8;
    if (ic_per_group <= 0 || oc_per_group <= 0 || attrs.groups <= 0 ||
        (!q8 && weight_dtype != DataType::f32 && weight_dtype != DataType::f16)) {
        return g;
    }

    const int64_t karea = attrs.kernel_size[0] * attrs.kernel_size[1];
    // The ZA n tile: 32 columns for the float 2x2 face pair, 64 for the int8
    // SMOPA kernel's four 16-column groups. Constants here so this geometry
    // stays buildable without the SME headers.
    constexpr int64_t kSmeBlockN_f32 = 32;
    constexpr int64_t kSmeBlockN_i8 = 64;
    g.sme = true;
    g.nr = q8 ? kSmeBlockN_i8 : kSmeBlockN_f32;
    // One k block: the group's whole K. Every further block is another gather,
    // another A pack and another read-modify-write of the whole accumulator
    // tile set, and on the ZA engine the packed weight already streams the
    // whole k column per panel, so a split buys nothing. Measured on an M4
    // (interleaved A/B, 1T/4T, against the 32-channel ladder block this used
    // to take): 28x28 k3s2 C512->512 1.98x/1.23x, 14x14 k3s2 C256->512
    // 1.49x/1.48x, 56x56 k5s1 C128->128 1.15x/1.00x, 7x7 k1s1 C512->512
    // 1.24x/1.15x — with whole-width oc, below, as the other half.
    g.icn_block = ic_per_group;
    // The task N tile is the group's whole width, rounded to a whole number of
    // 32-column ZA blocks: a task's A is gathered once and every extra oc block
    // re-gathers the same pixels, so a 512-channel group as four 128-column
    // blocks paid for the im2col four times. The accumulator is the output
    // tile itself, so a wide N costs nothing per row.
    g.ocn_block = ((oc_per_group + g.nr - 1) / g.nr) * g.nr;
    g.kdim_max = g.icn_block * karea;
    g.nfull_ic = ic_per_group / g.icn_block;
    g.tail_ic = ic_per_group - g.nfull_ic * g.icn_block;
    g.num_ic_blocks = g.nfull_ic + (g.tail_ic ? 1 : 0);
    g.num_oc_blocks = (oc_per_group + g.nr - 1) / g.nr;
    g.sme_region = sme_b_panel_stride(weight_dtype, g.kdim_max);
    g.slot_full = g.sme_region;
    g.panels_oc = g.num_oc_blocks;
    g.total = attrs.groups * g.num_ic_blocks * g.num_oc_blocks * g.sme_region;
    return g;
}


namespace {

/// The blob's descriptor: [OC, ⌈elems / OC⌉] with an explicit pitch, so numel()
/// is exactly the buffer — how the two-step prepack's callers size their
/// allocation. The dims after [0] carry no meaning.
TensorDesc packed_weight_desc(int64_t oc_per_group, int64_t groups, int64_t elems, DataType dtype,
                              TensorLayout layout)
{
    TensorDesc d;
    if (elems <= 0 || oc_per_group <= 0) {
        return d;
    }
    const int64_t OC = oc_per_group * groups;

    d.rank = 2;
    d.dtype = dtype;
    d.layout = layout;
    d.dims.resize(2);
    d.dims[0] = OC;
    d.dims[1] = (elems + OC - 1) / OC;
    d.row_stride_elems = d.dims[1];
    return d;
}

} // anonymous namespace

TensorDesc conv_packed_weight_desc(const Conv2DAttributes& attrs, const TensorDesc& weight)
{
    // The weight's own dims give the channel counts: HWIO is [KH][KW][IC/G][OC],
    // OIHW is [OC][IC/G][KH][KW].
    if (weight.rank != 4 || !is_raw_conv_weight(weight.layout)) {
        return TensorDesc{};
    }
    const bool oihw = is_oihw_weight(weight.layout);
    const int64_t OC = oihw ? weight.dims[0] : weight.dims[3];
    const int64_t ICG = oihw ? weight.dims[1] : weight.dims[2];
    const int64_t G = attrs.groups;
    if (G <= 0 || OC % G != 0 || ICG <= 0) {
        return TensorDesc{};
    }

    // The ZA blob needs at least one ZA block of output channels; below that
    // the NEON panels are the better packed form.
#if defined(NNOPS_ARCH_SME)
    // The ZA routes' own widths: the float 2x2 tile is 32 columns wide, the
    // int8 SMOPA tile 64.
    const bool sme_fp = (weight.dtype == DataType::f32 || weight.dtype == DataType::f16) &&
                        (OC / G) >= aarch64::sme_fp_nr;
    const bool sme_q8 = weight.dtype == DataType::s8 && (OC / G) >= aarch64::sme_nr_max;
    // An OIHW source packs into the arch-neutral panels; the ZA blob is fed
    // by the HWIO packer only.
    const bool sme_blob = !oihw && (sme_fp || sme_q8) && aarch64::available_sme();
#else
    const bool sme_blob = false;
#endif
    const ConvPackedWeight g = sme_blob ?
                                   conv_packed_weight_sme(attrs, ICG, OC / G, weight.dtype) :
                                   conv_packed_weight(attrs, ICG, OC / G, weight.dtype);
    return packed_weight_desc(OC / G, G, g.total, weight.dtype,
                              sme_blob ? TensorLayout::PackedHWIOSme :
                                         TensorLayout::PackedHWIO);
}

namespace {

/// Pack the HWIO panels (PackedHWIO): one task per (group, oc block, k block,
/// panel). Panels were once packed inside one task per (group, oc block, k
/// block), so a 1x1 conv with OC <= 192 produced a single serial task; the
/// panel axis gives every weight enough independent units to fill the pool.
template <class T>
void pack_weight(const TensorView& weight, TensorView& packed, const ConvPackedWeight& g,
                 int64_t ic_per_group, int64_t oc_per_group, int64_t groups,
                 const ComputeContext& ctx)
{
    const bool oihw = is_oihw_weight(weight.layout());
    const int64_t karea = g.kdim_max / g.icn_block;
    const int64_t num_ic_blocks = g.nfull_ic + (g.tail_ic ? 1 : 0);
    const int64_t num_oc_blocks = (oc_per_group + g.ocn_block - 1) / g.ocn_block;
    const int64_t panels = g.block_panels;
    const int64_t tasks = groups * num_oc_blocks * num_ic_blocks * panels;

    const T* const w = weight.ptr<T>();
    T* const blob = packed.ptr<T>();
    const int64_t OC_full = oihw ? weight.shape(0) : weight.shape(3);
    const int64_t w_ic = OC_full;
    const int64_t w_tap = ic_per_group * w_ic;
    const int64_t stage_elems = g.nr * g.kdim_max;

    impl::with_stage(ctx, tasks, stage_elems * static_cast<int64_t>(sizeof(T)),
                     weight.numel() * static_cast<int64_t>(sizeof(T)),
                     [&](int64_t s, char* stage_raw) {
        int64_t r = s;
        const int64_t pin = r % panels; r /= panels;
        const int64_t ib = r % num_ic_blocks; r /= num_ic_blocks;
        const int64_t ob = r % num_oc_blocks; r /= num_oc_blocks;
        const int64_t gg = r;

        const int64_t oc0 = ob * g.ocn_block + pin * g.nr;
        if (oc0 >= oc_per_group) {
            return;
        }
        const int64_t ocnc = std::min(g.nr, oc_per_group - oc0);
        const int64_t icn = ib * g.icn_block;
        const int64_t icnc = std::min(g.icn_block, ic_per_group - icn);
        const int kdim = static_cast<int>(icnc * karea);
        const int64_t slot = g.slot(ib);
        T* const dst = blob + g.offset(gg, ib, oc0);
        T* const stage = reinterpret_cast<T*>(stage_raw);

        if (!oihw) {
            const T* const w_panel = w + gg * oc_per_group + oc0 + icn * w_ic;
            if (karea == 1) {
                tile_pack_rhs(false, static_cast<int>(ocnc), kdim, dst,
                              static_cast<int>(slot), w_panel, static_cast<int>(w_ic), 1.0f);
                return;
            }
            for (int64_t t = 0; t < karea; ++t) {
                for (int64_t i = 0; i < icnc; ++i) {
                    std::memcpy(stage + (t * icnc + i) * g.nr,
                                w_panel + t * w_tap + i * w_ic,
                                static_cast<size_t>(ocnc) * sizeof(T));
                }
            }
        } else {
            // OIHW: [OC][IC/G][KH][KW]. One output channel's k values are
            // contiguous, in [ic][tap] order; the panel wants [tap][ic] rows of
            // `ocnc` output channels. Gather into the cache-resident stage, then
            // let the arch panel packer write the final layout.
            const T* rows[32];
            int64_t live = 0;
            for (int64_t lane = 0; lane < ocnc && lane < 32; ++lane) {
                const int64_t oc_global = gg * oc_per_group + oc0 + lane;
                rows[lane] = w + (oc_global * ic_per_group + icn) * karea;
                ++live;
            }
            for (int64_t t = 0; t < karea; ++t) {
                for (int64_t i = 0; i < icnc; ++i) {
                    T* const drow = stage + (t * icnc + i) * g.nr;
                    const int64_t src_off = i * karea + t;
                    for (int64_t lane = 0; lane < live; ++lane) {
                        drow[lane] = rows[lane][src_off];
                    }
                    for (int64_t lane = live; lane < g.nr; ++lane) {
                        drow[lane] = T{};
                    }
                }
            }
        }
        tile_pack_rhs(false, static_cast<int>(ocnc), kdim, dst,
                      static_cast<int>(slot), stage, static_cast<int>(g.nr), 1.0f);
    });
}

#if defined(NNOPS_ARCH_SME)
/// The ZA blob (PackedHWIOSme): one whole-K oc block (nr columns: 32 for fp,
/// 64 for s8) per (group, ic block, oc block), so compute() reads it with no
/// per-call pack. The block stride is the kdim_max slot; the last k block packs
/// shorter but stays in it. The s8 twin lives with the quantized route.
template <class T>
void pack_weight_sme(const TensorView& weight, TensorView& packed, const ConvPackedWeight& g,
                     int64_t ic_per_group, int64_t oc_per_group, int64_t groups,
                     const ComputeContext& ctx)
{
    (void)ctx;
    const int64_t karea = g.kdim_max / g.icn_block;
    const int64_t OC = weight.shape(3);
    const int64_t w_ic = OC;
    const int64_t w_tap = ic_per_group * w_ic;
    const T* const w = weight.ptr<T>();
    T* const blob = packed.ptr<T>();
    const int64_t nr = g.nr;
    ScratchArray<T> stage(ctx, karea > 1 ? static_cast<size_t>(g.kdim_max * nr) : 0);

    for (int64_t gg = 0; gg < groups; ++gg) {
        const T* const w_group = w + gg * oc_per_group;
        for (int64_t ib = 0; ib < g.num_ic_blocks; ++ib) {
            const int64_t icn = ib * g.icn_block;
            const int64_t icnc = std::min(g.icn_block, ic_per_group - icn);
            const int64_t kdim = icnc * karea;
            for (int64_t ob = 0; ob < g.num_oc_blocks; ++ob) {
                const int64_t ocn = ob * nr;
                const int64_t np = std::min(nr, oc_per_group - ocn);
                T* const out = blob +
                               ((gg * g.num_ic_blocks + ib) * g.num_oc_blocks + ob) *
                                   g.sme_region;
                const T* const bsrc = w_group + ocn + icn * w_ic;
                if (karea == 1) {
                    tile_pack_rhs_sme(false, static_cast<int>(np), kdim, out, bsrc,
                                      static_cast<int>(w_ic));
                } else {
                    for (int t = 0; t < karea; ++t) {
                        for (int64_t i = 0; i < icnc; ++i) {
                            std::memcpy(stage.data() +
                                            (static_cast<int64_t>(t) * icnc + i) * nr,
                                        bsrc + t * w_tap + i * w_ic,
                                        static_cast<size_t>(np) * sizeof(T));
                        }
                    }
                    tile_pack_rhs_sme(false, static_cast<int>(np), kdim, out, stage.data(),
                                      static_cast<int>(nr));
                }
            }
        }
    }
}
#endif

} // anonymous namespace

void conv_packed_weight_pack(const Conv2DAttributes& attrs, const TensorView& weight,
                             TensorView& packed, const ComputeContext& ctx)
{
    const bool oihw = is_oihw_weight(weight.layout());
    const int64_t OC = oihw ? weight.shape(0) : weight.shape(3);
    const int64_t ICG = oihw ? weight.shape(1) : weight.shape(2);
    const int64_t G = attrs.groups;
    const int64_t OCG = OC / G;
    const DataType dtype = weight.data_type();

    // The blob's layout picks the geometry, and the weight's dtype the family's
    // packer; an s8 weight's blob also carries the R_b table.
    const bool sme_blob = packed.layout() == TensorLayout::PackedHWIOSme;
    NNOPS_ASSERT(!(oihw && sme_blob) && "conv_packed_weight_pack: OIHW has no ZA blob");
    const ConvPackedWeight g = sme_blob ?
                                   conv_packed_weight_sme(attrs, ICG, OCG, dtype) :
                                   conv_packed_weight(attrs, ICG, OCG, dtype);
    NNOPS_ASSERT(packed.numel() >= g.total &&
                 "conv_packed_weight_pack: buffer smaller than the panels");
    if (is_quantized_conv2d(dtype)) {
        conv_packed_weight_pack_i8(weight, packed, g, ICG, OCG, G, ctx);
        return;
    }
    if (sme_blob) {
#if defined(NNOPS_ARCH_SME)
        if (dtype == DataType::f32) {
            pack_weight_sme<float>(weight, packed, g, ICG, OCG, G, ctx);
        } else if (dtype == DataType::f16) {
            pack_weight_sme<half>(weight, packed, g, ICG, OCG, G, ctx);
        } else {
            NNOPS_ASSERT(!"conv_packed_weight_pack: unsupported SME weight dtype");
        }
        return;
#else
        NNOPS_ASSERT(!"conv_packed_weight_pack: SME blob on a non-SME build");
        return;
#endif
    }

    // No zero-fill here: the panel packers mask-load a short panel and zero-fill
    // the lanes past its width, so every byte a consumer reads is written.
    switch (dtype) {
    case DataType::f32:
        pack_weight<float>(weight, packed, g, ICG, OCG, G, ctx);
        break;
    case DataType::f16:
        pack_weight<half>(weight, packed, g, ICG, OCG, G, ctx);
        break;
#ifdef NNOPS_ARCH_AARCH64
    case DataType::bf16:
        pack_weight<bfloat16>(weight, packed, g, ICG, OCG, G, ctx);
        break;
#endif
    default:
        NNOPS_ASSERT(!"conv_packed_weight_pack: unsupported weight dtype");
        return;
    }
}

Conv2DGemmPlan get_conv2d_implicit_gemm_plan(const Conv2DAttributes& attrs,
                                             std::span<const TensorDesc> inputs,
                                             std::span<const TensorDesc> outputs, int num_threads,
                                             bool use_thread_slots, int64_t num_slots)
{
    return impl::make_plan(attrs, inputs, outputs, num_threads, use_thread_slots, num_slots);
}

Status conv2d_implicit_gemm_kernel(const Conv2DAttributes& attrs, TensorView& output,
                                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    return conv2d_gemm_run(attrs, output, inputs, ctx);
}

} // namespace nnops::backend::cpu
