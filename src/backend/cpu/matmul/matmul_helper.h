#pragma once
/// @file matmul_helper.h
/// @brief Inner matrix multiplication — the pack/MMA API and the tile geometry
/// the planned MatMul routes and their workspaces are sized from.
///
/// All arch pack/mma headers share one API in nnops::backend::cpu::x86_64 and
/// aarch64; this header picks the set via NNOPS_ARCH_* and exposes it as `arch`,
/// so consumer code stays free of #ifdef. Conventions that hold for every dtype:
///
///  - A packs down the arch's MR cascade ({6,4,2,1} on x86, {8,4,1} on
///    aarch64; int8 uses {6,4,1} on x86). B packs into uniform nr_max-wide
///    panels with the columns past nc zero-filled, one mma_pack_align (64-byte)
///    slot apart.
///  - int8 always takes a hardware integer MMA (VNNI u8×s8 on x86, SDOT
///    s8×s8 on aarch64, SMMLA on aarch64 when the build enabled i8mm
///    — NNOPS_ENABLE_I8MM — and FEAT_I8MM is present and not disabled). Only
///    the pack layout and the A-side signedness shift differ by arch — see
///    int8_a_pack_bias — and the i8mm switch is inside this layer: every plan
///    above it sees the same MR ladder, panel width and DataTypes.
///  - kc is capped per dtype. The fp 128 is a precision limit on f16 (that
///    kernel accumulates in f16; kc 256 at K=4096 moved the worst deviation
///    0.183 -> 0.230), f32 keeping the same cap. int8's 512 is a tuning
///    choice on an int32 accumulator: 256 measured 3-13% slower, never faster.
///  - The planned routes pack B (tile_mma_direct also takes B in place). A is
///    packed for int8 and bf16, for transpose_a, or when K exceeds
///    PACK_A_K_THRESHOLD; the split runs on N when N > M, else on M.

#include "nnops/detail/simd/cpu_features.hpp"  // NNOPS_ARCH_X86_64 / NNOPS_ARCH_AARCH64
#include "nnops/ops/matmul.hpp"                // MatMulAttributes
#include "nnops/core/tensor_view.hpp"          // TensorDesc
#include "nnops/core/compute_context.hpp"      // ComputeContext (prepack)
#include "backend/cpu/common/common_utils.hpp" // align_up

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>

#ifdef NNOPS_ARCH_X86_64
#include "backend/cpu/x86_64/pack_f16.hpp"
#include "backend/cpu/x86_64/pack_f32.hpp"
#include "backend/cpu/x86_64/pack_q4.hpp"
#include "backend/cpu/x86_64/mma_f16.hpp"
#include "backend/cpu/x86_64/mma_f32.hpp"
#include "backend/cpu/x86_64/mma_qblock.hpp"
#include "backend/cpu/x86_64/pack_dp4a_i8.hpp"
#include "backend/cpu/x86_64/mma_i8.hpp"
#include "backend/cpu/x86_64/matmul_naive.hpp"
#elif defined(NNOPS_ARCH_AARCH64)
#include "backend/cpu/aarch64/pack_f16.hpp"
#include "backend/cpu/aarch64/pack_f32.hpp"
#include "backend/cpu/aarch64/pack_q4.hpp"
#include "backend/cpu/aarch64/mma_f16.hpp"
#include "backend/cpu/aarch64/mma_f32.hpp"
#include "backend/cpu/aarch64/mma_qblock.hpp"
#include "backend/cpu/aarch64/pack_dp4a_i8.hpp"
#include "backend/cpu/aarch64/mma_i8.hpp"
#include "backend/cpu/aarch64/pack_i8mm.hpp"
#include "backend/cpu/aarch64/mma_i8mm.hpp"
#include "backend/cpu/aarch64/matmul_naive.hpp"
#include "backend/cpu/aarch64/pack_bf16.hpp"
#include "backend/cpu/aarch64/mma_bf16.hpp"
#endif

#include "nnops/detail/half.hpp"
#include "nnops/detail/bf16.hpp"

namespace nnops::backend::cpu {

#ifdef NNOPS_ARCH_X86_64
namespace arch = x86_64;
#elif defined(NNOPS_ARCH_AARCH64)
namespace arch = aarch64;
#endif

constexpr int MR_F32[4] = {arch::mr_f32[0], arch::mr_f32[1], arch::mr_f32[2], arch::mr_f32[3]};
constexpr int NR_F32[3] = {arch::nr_f32[0], arch::nr_f32[1], arch::nr_f32[2]};
constexpr int MR_F16[4] = {arch::mr_f16[0], arch::mr_f16[1], arch::mr_f16[2], arch::mr_f16[3]};
constexpr int NR_F16[3] = {arch::nr_f16[0], arch::nr_f16[1], arch::nr_f16[2]};

/// Rungs in an MR ladder, terminators included. Every pack and MMA table is
/// this wide; the float ladder spends one rung on the 2-row panel and the int8
/// one on a zero terminator.
constexpr int MR_LEVELS = 4;

constexpr int MR_MAX_F32 = arch::mr_f32[0];
constexpr int NR_MAX_F32 = arch::nr_f32[0];
constexpr int MR_MAX_F16 = arch::mr_f16[0];
constexpr int NR_MAX_F16 = arch::nr_f16[0];

// bf16 (aarch64 only): the same {8,4,1} rungs and 16-wide panels as f16, so the
// plan's splitting and panel grid carry over unchanged.
#ifdef NNOPS_ARCH_AARCH64
constexpr int MR_BF16[4] = {arch::mr_bf16[0], arch::mr_bf16[1], arch::mr_bf16[2], arch::mr_bf16[3]};
constexpr int NR_BF16[3] = {arch::nr_bf16[0], arch::nr_bf16[1], arch::nr_bf16[2]};
constexpr int MR_MAX_BF16 = MR_BF16[0];
constexpr int NR_MAX_BF16 = NR_BF16[0];
static_assert(arch::bf16_nr_max == NR_MAX_BF16, "the bf16 B panel is the pack's");
#endif

#ifdef NNOPS_ARCH_X86_64
// The Q4 RHS writes the float packers' uniform panels, so its hard-coded
// width must track both NR tables — 16 for f32 and f16 here.
static_assert(arch::q4_nr_max == NR_MAX_F32 && arch::q4_nr_max == NR_MAX_F16,
              "Q4 RHS panel width must match the float RHS panel width");
#elif defined(NNOPS_ARCH_AARCH64)
// Same contract; here the two widths differ (f32 12, f16 16).
static_assert(arch::q4_nr_max<float> == NR_MAX_F32 && arch::q4_nr_max<half> == NR_MAX_F16,
              "Q4 RHS panel width must match the float RHS panel width");
#endif

// int8 panels: A keeps the arch's MR cascade; B and the MMA are uniform.
#ifdef NNOPS_ARCH_X86_64
constexpr int MR_I8[4] = {6, 4, 1, 0};
#elif defined(NNOPS_ARCH_AARCH64)
constexpr int MR_I8[4] = {8, 4, 1, 0};
#endif

constexpr int MR_MAX_I8 = MR_I8[0];
constexpr int NR_MAX_I8 = arch::mma_i8_nr_max;

/// FEAT_I8MM on aarch64: the int8 path runs on SMMLA instead of SDOT. Both
/// routes share the MR ladder and the 12-wide B panel, so nothing above this
/// header forks — only the pack bytes inside a B panel and the kernel that
/// reads them (see aarch64/pack_i8mm.hpp).
///
/// Two gates: the build must have carried the kernels (`NNOPS_ENABLE_I8MM`
/// defines `NNOPS_ARCH_I8MM`), and the core must report FEAT_I8MM. With the
/// macro off the function is a false constant, the two i8mm headers compile to
/// nothing and the binary is SDOT-only — the route a non-i8mm core runs anyway.
inline bool i8mm_enabled() noexcept
{
#if defined(NNOPS_ARCH_AARCH64) && defined(NNOPS_ARCH_I8MM)
    return simd::cpu_has_i8mm();
#else
    return false;
#endif
}

/// k rounded up to the int8 pack's group: eight on the i8mm route (an SMMLA
/// operand is two 8-k fragments), four on SDOT (one vdot lane group).
inline int i8_k_round(int kc) noexcept
{
    return i8mm_enabled() ? ((kc + 7) & ~7) : ((kc + 3) & ~3);
}
inline int64_t i8_k_round64(int64_t kc) noexcept
{
    return i8mm_enabled() ? ((kc + 7) & ~int64_t{7}) : ((kc + 3) & ~int64_t{3});
}

#ifdef NNOPS_ARCH_X86_64
static_assert(arch::mma_i8_b_panel_tail == 16 * 4, "x86 int8 B panel must be 16 wide");
static_assert(arch::mma_i8_folds_a_bias, "x86 int8 kernels fold the A bias per panel");
#else
static_assert(arch::mma_i8_b_panel_tail == 0, "aarch64 int8 B panel must be 12 wide");
static_assert(!arch::mma_i8_folds_a_bias, "aarch64 int8 kernels have no panel tail");
#endif

// ---- the A-side bias: signed/unsigned mismatch, per dtype and arch ----------
//
// One XOR 0x80 in the A pack, so the shift is {-128, 0, +128}: s8 A on x86
// shifts +128 (to u8), u8 A on aarch64 shifts -128 (to s8), the rest are used
// as stored. x86 folds the -bias·Σ_k B[k][n] out in the B panel's correction
// block, aarch64 in the epilogue (see mma_i8_folds_a_bias).
constexpr int int8_a_pack_bias(DataType dt_a) noexcept
{
#ifdef NNOPS_ARCH_X86_64
    return (dt_a == DataType::s8) ? 128 : 0;
#else
    return (dt_a == DataType::s8) ? 0 : -128;
#endif
}

/// A-side shift not already folded out by the kernels; the int8 epilogue's
/// a_bias_offset.
constexpr int int8_epilogue_offset(DataType dt_a) noexcept
{
    return arch::mma_i8_folds_a_bias ? 0 : int8_a_pack_bias(dt_a);
}

/// Bytes of one int8 packed-B panel slot: nr_max columns x ceil(kc/group) k
/// groups, plus x86's correction block, 64-byte aligned. The group is four on
/// SDOT and eight on i8mm, so the slot can be up to one group wider there —
/// every size and stride is computed through this one function, which is what
/// keeps the packed blobs and the workspaces consistent with the kernels.
inline int64_t int8_panel_stride(int64_t kc) noexcept
{
    return static_cast<int64_t>(
        mma_pack_align(static_cast<size_t>(NR_MAX_I8) * static_cast<size_t>(i8_k_round64(kc)) +
                       static_cast<size_t>(arch::mma_i8_b_panel_tail)));
}

/// Largest M-panel height a float tile runs; a working-set model must charge it.
template <class T> constexpr int mr_max_flt()
{
    if constexpr (std::is_same_v<T, float>) {
        return MR_MAX_F32;
    } else if constexpr (std::is_same_v<T, half>) {
        return MR_MAX_F16;
#ifdef NNOPS_ARCH_AARCH64
    } else if constexpr (std::is_same_v<T, bfloat16>) {
        return MR_MAX_BF16;
#endif
    } else {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, half>, "Unsupported type");
    }
}

template <class T> constexpr int nr_max_flt()
{
    if constexpr (std::is_same_v<T, float>) {
        return NR_MAX_F32;
    } else if constexpr (std::is_same_v<T, half>) {
        return NR_MAX_F16;
#ifdef NNOPS_ARCH_AARCH64
    } else if constexpr (std::is_same_v<T, bfloat16>) {
        return NR_MAX_BF16;
#endif
    } else {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, half>, "Unsupported type");
    }
}

/// Runtime-dtype forms of the pair above, for the plans that hold a DataType
/// (conv, attention) rather than a T. bf16 answers with its own geometry —
/// same rungs and panel width as f16 today, but not by construction — so a
/// `dt == f16 ? … : f32` ternary must not be used to pick it.
constexpr int mr_max_dt(DataType dt) noexcept
{
#ifdef NNOPS_ARCH_AARCH64
    if (dt == DataType::bf16) {
        return MR_MAX_BF16;
    }
#endif
    return dt == DataType::f16 ? MR_MAX_F16 : MR_MAX_F32;
}

constexpr int nr_max_dt(DataType dt) noexcept
{
#ifdef NNOPS_ARCH_AARCH64
    if (dt == DataType::bf16) {
        return NR_MAX_BF16;
    }
#endif
    return dt == DataType::f16 ? NR_MAX_F16 : NR_MAX_F32;
}

// =========================================================================
//  Tiling constants (shared by matmul.cpp kernels and workspace sizing)
// =========================================================================

constexpr int64_t KC_F32 = 128;   // attention's k-block length (see attention.cpp)
constexpr int64_t KC_F16 = 128;   // attention's f16 k-block length
constexpr int64_t KC_F16I4 = 256; // fp16×int4: placeholder (future hardware)

// ---- The tile problem ---------------------------------------------------
//
// mc, nc and kc come out of ONE objective (choose_matmul_tile): maximise
// 2·mc·nc·kc / (mc·kc + nc·kc + mc·nc), subject to
//     nt · kc · (mc + nc) · elem_bytes <= L2_shared / 2   (residency)
//     (mr_max + 2·nr_max) · kc · elem_bytes < L1          (next-B prefetch)
//     mc <= MC_MAX, nc <= NC_MAX
// Derivation and the measured A/B: skills/how_to_optimize_gemm.md §2.1.

constexpr int64_t MC_MAX = 768;
constexpr int NC_MAX = 768;

/// lcm(6, 8) = 24: a 24-aligned mc leaves no partial A panel on either arch.
/// (48 would break M-split exactness: M=1024 on 8 workers wants mc=128.)
constexpr int64_t MC_ALIGN = 24;

/// lcm(12, 16) = 48: a multiple of every nr_max the pack can be given.
constexpr int NC_ALIGN = 48;

constexpr int64_t KC_MIN = 128;
constexpr int64_t KC_ALIGN = 32;

constexpr int64_t KC_CAP_F32 = 128;
constexpr int64_t KC_CAP_F16 = 128;
constexpr int64_t KC_CAP_BF16 = 128; // the f16 limit; the kernel accumulates in f32
constexpr int64_t KC_CAP_I8 = 512;

// =========================================================================
//  Per-dtype plan geometry — everything the plan (and matmul.cpp's tile loops)
//  forks on for a dtype.
// =========================================================================

struct MatmulGeom {
    int mr_max;            // widest A micro-panel (head of the MR cascade)
    int nr_max;            // uniform B panel width
    int elem;              // bytes per element (1 for int8)
    int64_t kc_cap;        // per-dtype kc ceiling (KC_CAP_* above)
    bool packs_a_always;   // int8 has no direct-A route
    bool hoists_b_m_split; // int8 packs B once per k-block on the M-split
    const int* mr_levels;  // the A-panel cascade

    /// Packed panel slot stride at a k-block of `kc` (elements for fp, bytes
    /// for int8).
    int64_t (*ldd_b)(int64_t kc);
    int64_t (*ldd_a)(int64_t kc);
};

template <class T> constexpr int64_t geom_ldd_flt(int rows, int64_t kc) noexcept
{
    return static_cast<int64_t>(
        mma_pack_align(static_cast<size_t>(rows) * static_cast<size_t>(kc) * sizeof(T)) /
        sizeof(T));
}

constexpr int64_t geom_ldd_f32_b(int64_t kc) noexcept
{
    return geom_ldd_flt<float>(NR_MAX_F32, kc);
}
constexpr int64_t geom_ldd_f32_a(int64_t kc) noexcept
{
    return geom_ldd_flt<float>(MR_MAX_F32, kc);
}
constexpr int64_t geom_ldd_f16_b(int64_t kc) noexcept { return geom_ldd_flt<half>(NR_MAX_F16, kc); }
constexpr int64_t geom_ldd_f16_a(int64_t kc) noexcept { return geom_ldd_flt<half>(MR_MAX_F16, kc); }

#ifdef NNOPS_ARCH_AARCH64
/// bf16's B panel is BFMMLA's operand layout — ⌈kc/4⌉ k-groups of 64 elements
/// — not the plain nr_max × kc rectangle, so its stride is the pack's, not the
/// aligned product.
constexpr int64_t geom_ldd_bf16_b(int64_t kc) noexcept { return arch::bf16_b_panel_stride(kc); }
constexpr int64_t geom_ldd_bf16_a(int64_t kc) noexcept
{
    return geom_ldd_flt<bfloat16>(MR_MAX_BF16, kc);
}
#endif

/// A panel slot. The A layout is k-grouped like B's, but the group is 4 bytes
/// on SDOT and 8 on i8mm, so this rounds with the same rule (i8_k_round64).
inline int64_t geom_ldd_i8_a(int64_t kc) noexcept
{
    return static_cast<int64_t>(
        mma_pack_align(static_cast<size_t>(MR_MAX_I8) * static_cast<size_t>(i8_k_round64(kc))));
}
// `inline`, not `constexpr`: the slot depends on the runtime i8mm choice, so
// this can never be constant-evaluated (its sibling `geom_ldd_i8_a` is inline
// for the same reason, and GEOM_I8 below is a plain `const`).
inline int64_t geom_ldd_i8_b(int64_t kc) noexcept { return int8_panel_stride(kc); }

inline constexpr MatmulGeom GEOM_F32 = {
    MR_MAX_F32,
    NR_MAX_F32,
    static_cast<int>(sizeof(float)),
    KC_CAP_F32,
    /*packs_a_always=*/false,
    /*hoists_b_m_split=*/false,
    MR_F32,
    geom_ldd_f32_b,
    geom_ldd_f32_a,
};

inline constexpr MatmulGeom GEOM_F16 = {
    MR_MAX_F16,
    NR_MAX_F16,
    static_cast<int>(sizeof(half)),
    KC_CAP_F16,
    /*packs_a_always=*/false,
    /*hoists_b_m_split=*/false,
    MR_F16,
    geom_ldd_f16_b,
    geom_ldd_f16_a,
};

#ifdef NNOPS_ARCH_AARCH64
// No direct-A route: the A operand is a row pair read from a dense panel, and
// every consumer already has the buffer, so A is always packed.
inline constexpr MatmulGeom GEOM_BF16 = {
    MR_MAX_BF16,
    NR_MAX_BF16,
    static_cast<int>(sizeof(bfloat16)),
    KC_CAP_BF16,
    /*packs_a_always=*/true,
    /*hoists_b_m_split=*/false,
    MR_BF16,
    geom_ldd_bf16_b,
    geom_ldd_bf16_a,
};
#endif

// Not constexpr: the panel slot depends on the runtime i8mm choice.
inline const MatmulGeom GEOM_I8 = {
    MR_MAX_I8,
    NR_MAX_I8,
    1,
    KC_CAP_I8,
    /*packs_a_always=*/true,
    /*hoists_b_m_split=*/true,
    MR_I8,
    geom_ldd_i8_b,
    geom_ldd_i8_a,
};

// =========================================================================
//  Panel-grid snapping
// =========================================================================

inline int round_down_nc(int nc, int nr_max) noexcept { return (nc / nr_max) * nr_max; }

/// Snap the n-tile target to the tile grid, or to nr_max if too small for it.
inline int round_nc_target(int nc, int nr_max) noexcept
{
    return (nc >= NC_ALIGN) ? round_down_nc(nc, NC_ALIGN) : round_down_nc(nc, nr_max);
}

/// Clamp nc into [nr_max, N] so the NKM loop always makes progress.
inline int clamp_nc(int nc, int nr_max, int N) noexcept
{
    if (nc < nr_max) {
        nc = nr_max;
    }
    if (nc > N) {
        nc = N;
    }
    return nc;
}

inline int64_t snap_down(int64_t v, int64_t align) noexcept { return (v / align) * align; }

/// Exact integer square root (std::sqrt on doubles can be off by one here).
inline int64_t isqrt_i64(int64_t v) noexcept
{
    if (v <= 0) {
        return 0;
    }
    int64_t r = static_cast<int64_t>(std::sqrt(static_cast<double>(v)));
    while (r > 0 && r * r > v) {
        --r;
    }
    while ((r + 1) * (r + 1) <= v) {
        ++r;
    }
    return r;
}

/// L1 bound: one A panel (mr_max × kc) plus two B panels (nr_max × kc) — the
/// one in use and the one being prefetched — must fit together.
inline int64_t kc_prefetch_bound(int mr_max, int nr_max, int elem_bytes, size_t l1_bytes) noexcept
{
    const int64_t per_kc = static_cast<int64_t>(mr_max + 2 * nr_max) * elem_bytes;
    return (per_kc > 0) ? snap_down(static_cast<int64_t>(l1_bytes) / per_kc, KC_ALIGN) : 0;
}

/// Tile size for one dimension of a split, ≤ @p cap and a whole number of
/// blocks per worker. Pure reuse maximisation split a 1024-row M into 2 blocks
/// at 4 workers (0.72x). One worker keeps the cap.
inline int64_t balance_tile(int64_t dim, int64_t cap, int64_t align, int64_t nt) noexcept
{
    if (dim <= 0) {
        return 1;
    }
    const int64_t cap_a = std::max<int64_t>(snap_down(std::min(cap, dim), align), align);
    if (nt <= 1) {
        return std::min<int64_t>(cap_a, dim);
    }

    // Fewest blocks the cap allows, rounded up to a whole number of blocks per
    // worker; the tile is then the aligned even share of that many blocks.
    const int64_t nb_min = std::max<int64_t>((dim + cap_a - 1) / cap_a, 1);
    const int64_t nb = ((nb_min + nt - 1) / nt) * nt;
    int64_t tile = (((dim + nb - 1) / nb) + align - 1) / align * align;
    tile = std::min<int64_t>(tile, cap_a);
    // ... but a grid wider than the work can fill must not shrink the tile below
    // its efficiency floor: past that point more blocks buy no parallelism, they
    // just make every block pay its own pack and seam. Measured on
    // 1024x512x1024 at 20 workers: mc 48 runs 0.64 TFLOP/s, mc 24 runs 0.33, and
    // the extra 21 blocks are the whole difference. The floor yields to the cap
    // on a machine with so many workers that the residency budget cannot carry
    // two alignment units at all.
    tile = std::max<int64_t>(tile, std::min<int64_t>(2 * align, cap_a));
    return std::min<int64_t>(std::max<int64_t>(tile, 1), dim);
}

/// Shared core of the two entry points below. @p kc_fixed > 0 pins kc and sizes
/// mc/nc around it; 0 lets the solver choose kc too.
inline void choose_tile_impl(int64_t M, int64_t N, int64_t K, int mr_max, int nr_max,
                             int elem_bytes, int64_t num_threads, bool split_n, int64_t kc_cap,
                             int64_t kc_fixed, size_t l1_bytes, size_t l2_bytes, int64_t& mc,
                             int64_t& nc, int64_t& kc) noexcept
{
    const int64_t nt = std::max<int64_t>(num_threads, 1);
    const int64_t esz = std::max<int64_t>(elem_bytes, 1);

    // kc·(mc+nc) <= C is the aggregate residency budget: all nt concurrent blocks
    // hold their own packed A and packed B for the k-block at the same time.
    const int64_t C = static_cast<int64_t>(l2_bytes) / (2 * nt * esz);

    if (kc_fixed > 0) {
        // Fixed kc (attention pins its own): spend what is left on the tile.
        kc = std::min<int64_t>(std::max<int64_t>(kc_fixed, 1), std::max<int64_t>(K, 1));
    }

    // Free kc: the optimum is mc = nc = sqrt(C), kc = sqrt(C)/2. kc pinned: the
    // objective is monotonic, so the tile takes the whole budget.
    const int64_t s_cap = 2 * MC_MAX;
    int64_t s = (kc_fixed > 0) ? (kc > 0 ? C / kc : s_cap) : 2 * isqrt_i64(C);
    s = std::min(s, s_cap);
    s = std::max(s, MC_ALIGN + NC_ALIGN);

    int64_t mc_t = std::max<int64_t>(snap_down(std::min(s / 2, MC_MAX), MC_ALIGN), MC_ALIGN);
    int64_t nc_t = std::max<int64_t>(
        snap_down(std::min(s - mc_t, static_cast<int64_t>(NC_MAX)), NC_ALIGN), NC_ALIGN);

    // The split dimension is balanced; the other spans whole. The target is
    // ~2 blocks per worker — one to keep every worker busy, the second to cover
    // the tail when someone finishes early, which on a hybrid part an E-core
    // worker always does. This is the *block* count; the residency budget C
    // above stays on the worker count, because only that many blocks are live.
    const int64_t block_nt = 2 * nt;
    int64_t mc_raw, nc_raw;
    if (split_n) {
        mc_raw = snap_down(std::min(mc_t, std::max<int64_t>(M, 1)), MC_ALIGN);
        nc_raw = balance_tile(std::max<int64_t>(N, 1), nc_t, NC_ALIGN, block_nt);
    } else {
        mc_raw = balance_tile(std::max<int64_t>(M, 1), mc_t, MC_ALIGN, block_nt);
        nc_raw = std::min(nc_t, std::max<int64_t>(N, 1));
    }
    mc = std::max<int64_t>(mc_raw, 1);

    nc = clamp_nc(
        round_nc_target(static_cast<int>(std::min(nc_raw, std::max<int64_t>(N, 1))), nr_max),
        nr_max, static_cast<int>(std::max<int64_t>(N, 1)));

    if (kc_fixed > 0) {
        return;
    }

    // Routing may have left budget on the table (a short M, a small nt); hand it
    // back to kc rather than wasting it.
    const int64_t span = std::max<int64_t>(mc + nc, 1);
    int64_t lim = (C > 0) ? C / span : 0;
    lim = std::min(lim, kc_prefetch_bound(mr_max, nr_max, elem_bytes, l1_bytes));
    lim = std::min(lim, kc_cap);
    lim = std::min(lim, std::max<int64_t>(K, 1));

    kc = snap_down(lim, KC_ALIGN);
    const int64_t floor_kc = std::min<int64_t>(KC_MIN, std::max<int64_t>(K, 1));
    if (kc < floor_kc) {
        kc = floor_kc;
    }
    kc = std::min(kc, std::max<int64_t>(K, 1));
    if (kc < 1) {
        kc = 1;
    }
}

/// Resolve (mc, nc, kc) for a GEMM of M×N, K deep. Single source of truth for
/// both kernel routing and workspace sizing.
inline void choose_matmul_tile(int64_t M, int64_t N, int64_t K, int mr_max, int nr_max,
                               int elem_bytes, int64_t num_threads, bool split_n, int64_t kc_cap,
                               size_t l1_bytes, size_t l2_bytes, int64_t& mc, int64_t& nc,
                               int64_t& kc) noexcept
{
    choose_tile_impl(M, N, K, mr_max, nr_max, elem_bytes, num_threads, split_n, kc_cap,
                     /*kc_fixed=*/0, l1_bytes, l2_bytes, mc, nc, kc);
}

/// Resolve the tile sizes (mc, nc) for a GEMM of M×N with the caller's own fixed
/// Kc — attention pins its k-block and only wants the two spatial dimensions.
/// Same rule as choose_matmul_tile, so the two stay in step.
inline void resolve_tile_sizes(int64_t M, int64_t N, int64_t mr_max, int64_t nr_max, int64_t kc,
                               int elem_bytes, int64_t num_threads, int& mc, int& nc) noexcept
{
    const auto& f = simd::CpuFeatures::get();
    int64_t mc64 = 0, nc64 = 0, kc_out = 0;
    choose_tile_impl(M, N, /*K=*/kc, static_cast<int>(mr_max), static_cast<int>(nr_max), elem_bytes,
                     num_threads, /*split_n=*/N > M, /*kc_cap=*/kc,
                     /*kc_fixed=*/kc, f.l1_cache_size(), f.l2_shared_cache_size(), mc64, nc64,
                     kc_out);
    mc = static_cast<int>(mc64);
    nc = static_cast<int>(nc64);
}

// =========================================================================
//  Parallel split — block count for the larger-dimension partition
// =========================================================================
//
// Blocks run as contiguous slabs of the larger dimension. The count is
// ceil(larger / mc), deliberately coarser than MLAS's complexity/64K target:
// the GEMM is packed-B-bandwidth bound, so smaller blocks only add pack
// overhead and seams.

inline int64_t split_block_count(int64_t larger, int64_t mc) noexcept
{
    return std::max<int64_t>(1, (larger + mc - 1) / mc);
}

// =========================================================================
//  Pack decision (mirrors onnxruntime MLAS sgemm)
// =========================================================================
//
// B is always packed. A is packed for correctness (transpose_a), for int8, or
// when K is deep enough that its rows no longer fit a page — a panel's direct
// row reads then scatter, and packing makes them sequential. The split
// follows MLAS: split N when N > M, else split M.

/// A is packed when K exceeds this many elements.
constexpr int64_t PACK_A_K_THRESHOLD = 1024;

/// GEMMs with fewer than this many MACs skip the plan for the arch's naive
/// kernel (matmul_small.cpp), avoiding pack/tile/threading overhead.
constexpr int64_t GEMM_FAST_PATH_THRESHOLD = 1024;

inline bool gemm_is_small(int64_t M, int64_t N, int64_t K) noexcept
{
    return M * N * K < GEMM_FAST_PATH_THRESHOLD;
}

/// Panels the largest-first decomposition emits for `n` (quotient chain, O(levels)).
/// A zero entry terminates a short ladder (aarch64's float rungs stop at 1).
constexpr int num_panels(int n, const int* nr, int levels = 4) noexcept
{
    int count = 0;
    int rem = n;
    for (int s = 0; s < levels; ++s) {
        if (nr[s] <= 0) {
            break;
        }
        count += rem / nr[s];
        rem %= nr[s];
    }
    return count;
}

/// Largest `num_panels()` over every mc in [1, n]. The decomposition is NOT
/// monotonic: with {8,4,1}, 143 rows need 21 panels but 144 need 18. So the
/// packed-A buffer must size by this maximum, not num_panels(n, mr). Closed
/// form (one step down from the quotient, recursing) instead of an O(n) scan.
constexpr int num_panels_max(int n, const int* nr, int levels = 4) noexcept
{
    if (n <= 0 || levels <= 0 || nr[0] <= 0) {
        return 0;
    }
    const int step = nr[0];
    const int q = n / step;
    if (q == 0) {
        return num_panels_max(n, nr + 1, levels - 1);
    }
    const int at_q = q + num_panels_max(n - q * step, nr + 1, levels - 1);
    const int below_q = (q - 1) + num_panels_max(step - 1, nr + 1, levels - 1);
    return at_q > below_q ? at_q : below_q;
}

// ---- public API: packers and MMA kernels, `ldd` from the actual k-block ----
void tile_pack_lhs(bool trans, int mc, int kc, float* dst, int ldd, const float* src, int lds,
                   float scale);
void tile_pack_lhs(bool trans, int mc, int kc, half* dst, int ldd, const half* src, int lds,
                   float scale);
void tile_pack_lhs(bool trans, int mc, int kc, bfloat16* dst, int ldd, const bfloat16* src, int lds,
                   float scale);

// ---- uniform-width RHS panels — the only B/MMA route ---------------------
//
// `zero_mode` picks the kernel: true overwrites C, false accumulates.
void tile_pack_rhs(bool trans, int nc, int kc, float* dst, int ldd, const float* src, int lds,
                   float scale);
void tile_pack_rhs(bool trans, int nc, int kc, half* dst, int ldd, const half* src, int lds,
                   float scale);
void tile_pack_rhs(bool trans, int nc, int kc, bfloat16* dst, int ldd, const bfloat16* src, int lds,
                   float scale);

// ---- Q4_0 / Q4_1 / Q8_0 (llama.cpp block formats) RHS --------------------
//
// A block-packed B is a 32-value stream (18 bytes for Q4_0, 20 for Q4_1, 34 for
// Q8_0, selected by `fmt`); the pack fuses unpack + dequantize into the uniform
// panels above (or,
// on aarch64, bf16's BFMMLA layout), so the MMA side is unchanged. Tile origin
// and `src_row_blocks` (row pitch) are in blocks — a panel can start mid-block —
// and `scale` (alpha) multiplies every decoded weight. data_type_stride_unit()
// names the block unit, so batch offsets are blocks too.
void tile_pack_rhs_q4(bool trans, int n_start, int nc, int k_start, int kc, float* dst, int ldd,
                      const void* src, int64_t src_row_blocks, float scale, DataType fmt);
void tile_pack_rhs_q4(bool trans, int n_start, int nc, int k_start, int kc, half* dst, int ldd,
                      const void* src, int64_t src_row_blocks, float scale, DataType fmt);
#ifdef NNOPS_ARCH_AARCH64
// bf16's panels are the BFMMLA operand layout, not the [k][nr] rectangle.
void tile_pack_rhs_q4(bool trans, int n_start, int nc, int k_start, int kc, bfloat16* dst, int ldd,
                      const void* src, int64_t src_row_blocks, float scale, DataType fmt);
#endif

// Two axes. `pack` / `direct` describe A: `pack` takes an already-packed A
// panel, `direct` reads A row-major in place through `lda`. `ldb` describes B:
//   -1    the panels this call packed -- uniform nr_max-wide slots at the
//         k-block's natural pitch, so one call covers the whole N side and the
//         kernel walks them;
//   <-1   a caller-prepacked PackedB blob, one panel per call, the panels -ldb
//         apart (ldd = align(nr_max·K·esz), a function of K, where the k-block's
//         own slot is a function of kc -- hence the explicit stride);
//   >0    the caller's own matrix, K rows `ldb` apart with the N axis
//         contiguous, so panel p is read in place at b + p·nr_max and nothing
//         is materialized. That is what a 1x1 Conv2D can give — the activation
//         is already [ic][pixel] and an HWIO filter already [ic][oc] — so the
//         pack pass disappears rather than getting cheaper. A panel is read
//         whole, so the partial last panel would run past its live columns;
//         that one is packed into @p stage (nr_max · kc elements, caller
//         owned) and read back through the packed path, so only the tail costs
//         a copy. `direct` only: a packed A always pairs with panels.
//
// `bias` (one value per M row) or `col_bias` (one per N column, for the
// NHWC Conv2D whose rows are pixels and a row seed has nothing to hold)
// seeds the accumulator instead of reading C, so the tile is *built*: pass it
// on the first k-block only, or a later one re-seeds and drops the partial sum.
// Either implies the overwrite path (`zero_mode` is ignored). `col_bias` is read
// in whole nr_max-wide lanes past `nc` — the panel loads as a unit and the store
// drops the extra lanes — so the caller pads it to the panel width.
void tile_mma_pack(int mc, int nc, int kc, float* c, int ldc, const float* packed_a, const float* b,
                   int64_t ldb, float clamp_min, float clamp_max, bool zero_mode,
                   const float* bias = nullptr, const float* col_bias = nullptr);
void tile_mma_direct(int mc, int nc, int kc, float* c, int ldc, const float* a, int lda,
                     const float* b, int64_t ldb, float* stage, float clamp_min, float clamp_max,
                     bool zero_mode, const float* bias = nullptr, const float* col_bias = nullptr);
void tile_mma_pack(int mc, int nc, int kc, half* c, int ldc, const half* packed_a, const half* b,
                   int64_t ldb, float clamp_min, float clamp_max, bool zero_mode,
                   const half* bias = nullptr, const half* col_bias = nullptr);
void tile_mma_direct(int mc, int nc, int kc, half* c, int ldc, const half* a, int lda,
                     const half* b, int64_t ldb, half* stage, float clamp_min, float clamp_max,
                     bool zero_mode, const half* bias = nullptr, const half* col_bias = nullptr);
void tile_mma_pack(int mc, int nc, int kc, bfloat16* c, int ldc, const bfloat16* packed_a,
                   const bfloat16* b, int64_t ldb, float clamp_min, float clamp_max, bool zero_mode,
                   const bfloat16* bias = nullptr, const bfloat16* col_bias = nullptr);
void tile_mma_direct(int mc, int nc, int kc, bfloat16* c, int ldc, const bfloat16* a, int lda,
                     const bfloat16* b, int64_t ldb, bfloat16* stage, float clamp_min,
                     float clamp_max, bool zero_mode, const bfloat16* bias = nullptr,
                     const bfloat16* col_bias = nullptr);

// SIMD-accelerated in-place scale: C[i] *= scale
void tile_scale(float* c, int ldc, float scale, int M, int N);
void tile_scale(half* c, int ldc, float scale, int M, int N);
void tile_scale(bfloat16* c, int ldc, float scale, int M, int N);

// Prime an fp output tile before its first k-block: C = scale * C + bias, with
// one bias row covering the tile's columns. This is where MatMul's beta and its
// optional bias enter the accumulator, so the k-blocks only add the product.
void tile_scale_add_bias(float* c, int ldc, float scale, const float* bias, int M, int N);
void tile_scale_add_bias(half* c, int ldc, float scale, const half* bias, int M, int N);
void tile_scale_add_bias(bfloat16* c, int ldc, float scale, const bfloat16* bias, int M, int N);

// ---- int8 (s8×s8) pack + MMA --------------------------------------------
//
// Same shape as the float route, but group-major: 4 int8 per int32 along K, A as
// [row0(4B) row1(4B) ...] and B as [col0(4B) col1(4B) ...] per group, a partial
// final group zero-filled. On x86 each B panel carries a trailing correction
// block (column sums) at int8_panel_stride; aarch64 has none. `a_biased` (from
// int8_a_pack_bias) makes the A pack XOR 0x80 and the B pack write or zero that
// block.
void tile_pack_lhs_i8(bool trans, int mc, int kc, int8_t* dst, int ldd, const int8_t* src, int lds,
                      bool a_biased);

// fp activations straight into the packed int8 A panel: each row is quantised
// with its own offline (scale, zero_point) into a stack buffer and packed,
// byte-identical to quantise-then-pack without the full M×K intermediate.
// Row-major A only. `scale`/`zero` index from the panel's first row and may be
// null, in which case the scalar applies; `u8` only picks the clamp range
// (0..255 vs -128..127), the panel stays signed.
void tile_pack_quant_lhs_i8(int mc, int kc, int8_t* dst, int ldd, const float* src, int lds,
                            const float* scale, const int32_t* zero, float scale_scalar,
                            int32_t zero_scalar, bool u8, bool a_biased);
void tile_pack_quant_lhs_i8(int mc, int kc, int8_t* dst, int ldd, const half* src, int lds,
                            const float* scale, const int32_t* zero, float scale_scalar,
                            int32_t zero_scalar, bool u8, bool a_biased);
void tile_pack_quant_lhs_i8(int mc, int kc, int8_t* dst, int ldd, const bfloat16* src, int lds,
                            const float* scale, const int32_t* zero, float scale_scalar,
                            int32_t zero_scalar, bool u8, bool a_biased);

// `src_shift` treats the source bytes as unsigned and XORs 0x80 into the signed
// range as they are packed — the u8 activation of the quantized Conv2D route. On
// x86 the shift precedes the panel's correction block, so the sums describe the
// bytes the kernel actually multiplies.
void tile_pack_rhs_i8(bool trans, int nc, int kc, int8_t* dst, int ldd, const int8_t* src, int lds,
                      bool a_biased, bool src_shift = false);

// The int8 family, same two axes as the fp one above: `pack` is an already
// packed A panel, `direct` reads A row-major through `lda`. B is always a packed
// panel sequence here — there is no raw variant, the kernels' B layout is the
// packers' — and `ldb` is its panel pitch in bytes: 0 for the layout
// tile_pack_rhs_i8 writes, a prepacked blob's own otherwise. `zero_mode` is the
// C-read axis as on the fp side: true stores A×B into C without reading it, so a
// tile's first K block needs no zero fill. On x86 the accumulators still start
// at the panel's -128·Σb correction, so the stored result equals what the
// accumulate form gives from a zeroed tile.
void tile_mma_pack_i8(int mc, int nc, int kc, int32_t* c, int ldc, const int8_t* packed_a,
                      const int8_t* packed_b, int ldb, int32_t clamp_min, int32_t clamp_max,
                      bool zero_mode);

// A row-major through `lda` (int8 elements; kc must be a multiple of 4, the
// panel's group size). Conv2D's im2col route gathers its activations into
// A, so there is no panel to pack.
void tile_mma_direct_i8(int mc, int nc, int kc, int32_t* c, int ldc, const int8_t* a, int lda,
                        const int8_t* packed_b, int ldb, int32_t clamp_min, int32_t clamp_max,
                        bool zero_mode);

// The requantizing store fused into the int8 kernels (SMMLA when the CPU has
// i8mm, SDOT otherwise, or VNNI on x86): one MMA call covers the whole K and the
// accumulators go straight to the 8-bit destination, so no int32 tile reaches
// memory. The multiplier is `(s_a * s_b) / s_out` (ORT's QLinearConv fold):
// `s_b` (or `s_b_scalar`) the per-column weight scale, `s_a` the activation
// scale, `out_scale` the destination's. `col_bias` is the per-column int32 bias
// with the A-side shift already folded in, and `relu` a floor of zero before the
// scale. `tail`, when non-null, folds the epilogue's Q->DQ round trip and clip
// into the same write-back (the clip and the relu as a trap on the output code);
// it moves the store into the value domain, so the caller passes `out_scale` 1
// and the tail applies `1 / s_out` itself.
void tile_mma_pack_i8_epi(int mc, int nc, int kc, int8_t* out, int64_t ldm,
                          const int8_t* packed_a, const int8_t* packed_b, int ldb,
                          const float* s_b, float s_b_scalar, float s_a, float out_scale,
                          const int32_t* col_bias, int32_t zp_out, bool relu,
                          const Int8EpiTail* tail);
void tile_mma_pack_i8_epi(int mc, int nc, int kc, uint8_t* out, int64_t ldm,
                          const int8_t* packed_a, const int8_t* packed_b, int ldb,
                          const float* s_b, float s_b_scalar, float s_a, float out_scale,
                          const int32_t* col_bias, int32_t zp_out, bool relu,
                          const Int8EpiTail* tail);

#if defined(NNOPS_ARCH_SME)
// ---- SME tiles -----------------------------------------------------------
//
// The same two axes as the NEON API, with the ZA kernels' layouts: A is
// [m/16][k][16] (f16 K pairs interleaved), B [n/64][k][64] (f16 pairs, int8
// fours). A is always packed. `block_stride` is the distance between B's
// 64-column blocks: 0 for the layout the per-call pack writes, a whole-K blob's
// stride otherwise. The MMA signatures mirror `tile_mma_pack`, but the SME pack
// functions own their layout, so `ldd` is not needed on the pack side.
void tile_pack_lhs_sme(bool trans, int mc, int kc, float* dst, const float* src, int lds) noexcept;
void tile_pack_lhs_sme(bool trans, int mc, int kc, half* dst, const half* src, int lds) noexcept;
void tile_pack_rhs_sme(bool trans, int nc, int kc, float* dst, const float* src, int lds) noexcept;
void tile_pack_rhs_sme(bool trans, int nc, int kc, half* dst, const half* src, int lds) noexcept;
// A block-packed B (Q4_0/Q4_1/Q8_0) decoded into the same panels — the ZA
// route's counterpart to tile_pack_rhs_q4. The tile origin is in elements,
// @p src_row_blocks is the B row pitch in blocks of @p fmt, and @p scale
// (MatMul's alpha) rides the decode.
void tile_pack_rhs_q4_sme(bool trans, int n_start, int nc, int k_start, int kc, float* dst,
                          const void* src, int64_t src_row_blocks, float scale,
                          DataType fmt) noexcept;
void tile_pack_rhs_q4_sme(bool trans, int n_start, int nc, int k_start, int kc, half* dst,
                          const void* src, int64_t src_row_blocks, float scale,
                          DataType fmt) noexcept;
void tile_mma_pack_sme(int mc, int nc, int kc, float* c, int ldc, const float* packed_a,
                       const float* b, int64_t block_stride, float clamp_min, float clamp_max,
                       bool zero_mode, const float* col_bias = nullptr);
void tile_mma_pack_sme(int mc, int nc, int kc, half* c, int ldc, const half* packed_a,
                       const half* b, int64_t block_stride, float clamp_min, float clamp_max,
                       bool zero_mode, const half* col_bias = nullptr);

void tile_pack_lhs_i8_sme(bool trans, int mc, int kc, int8_t* dst, const int8_t* src, int lds,
                          bool a_biased) noexcept;
void tile_pack_rhs_i8_sme(bool trans, int nc, int kc, int8_t* dst, const int8_t* src,
                          int lds) noexcept;
void tile_mma_pack_i8_sme(int mc, int nc, int kc, int32_t* c, int ldc, const int8_t* packed_a,
                          const int8_t* b, int64_t block_stride, int32_t clamp_min,
                          int32_t clamp_max, bool zero_mode);
// The same tile with the dequantizing store fused in: no int32 accumulator
// reaches memory. `s_b` (or `s_b_scalar`) is the per-column weight scale, `s_a`
// the per-tensor activation one, and lo/hi are the clip bounds with the
// activation already composed into them.
void tile_mma_pack_i8_sme_epi(int mc, int nc, int kc, float* out, int64_t ldm,
                              const int8_t* packed_a, const int8_t* b, int64_t block_stride,
                              const float* s_b, float s_b_scalar, float s_a,
                              const float* col_bias, float lo, float hi);
void tile_mma_pack_i8_sme_epi(int mc, int nc, int kc, half* out, int64_t ldm,
                              const int8_t* packed_a, const int8_t* b, int64_t block_stride,
                              const float* s_b, float s_b_scalar, float s_a,
                              const float* col_bias, float lo, float hi);
// The same tile requantized to 8 bits: the multiplier is (s_a * s_b) / s_out,
// col_bias the int32 per-column bias, and relu folds in as a floor of zero
// before the requant.
void tile_mma_pack_i8_sme_epi_i8(int mc, int nc, int kc, int8_t* out, int64_t ldm,
                                 const int8_t* packed_a, const int8_t* b, int64_t block_stride,
                                 const float* s_b, float s_b_scalar, float s_a, float out_scale,
                                 const int32_t* col_bias, int32_t zp_out, bool relu);
void tile_mma_pack_i8_sme_epi_i8(int mc, int nc, int kc, uint8_t* out, int64_t ldm,
                                 const int8_t* packed_a, const int8_t* b, int64_t block_stride,
                                 const float* s_b, float s_b_scalar, float s_a, float out_scale,
                                 const int32_t* col_bias, int32_t zp_out, bool relu);
#endif

// XOR every byte of a packed-A panel with 0x80 (s8 → u8 for VNNI).
void xor0x80_i8(int8_t* p, int nbytes);

// =========================================================================
//  Prepacked RHS (MatMul / Linear ::prepackWeights)
// =========================================================================
//
// The blobs, the descriptors and the addressing — one source of truth for the
// query the ops hand back, the pack, and the kernel that reads it later.
//
// The layout is the per-call one, one level up: ceil(N/nr_max) panels of
// nr_max columns, each [seg][nr_max] k-major with the columns past N
// zero-filled, `ldd` elements apart. `seg` is a divisor of K no longer than the
// dtype's kc cap, so the plan can pin kc to one segment; the tile walk then
// reads a block's panels contiguously — the same shape a per-call pack writes —
// and the microkernel covers the whole N block in one call. A K with no useful
// divisor (or a consumer with its own whole-K panel walk) keeps seg 0, one
// panel per k, which the walk reads with an explicit negative pitch.
//
// An int8 blob is cut the same way, and the correction block is why: on x86 a
// panel carries 16 int32 of -128·Σ_k B[k,n] right after its data, and the kernel
// reads them at the call's own kc. So it is cut into k segments of at most
// KC_CAP_I8, each its own sequence of np panels at int8_panel_stride(segment),
// and the plan pins kc to one segment. Last segment sits at a whole panel slot
// too: a caller never has to read its shorter pitch.
//
// That segmented int8 blob is what the planned and dequantizing routes read. On
// an SME machine an s8 weight prepacked for an integral destination instead
// takes `TensorLayout::PackedBSme`, the ZA kernel's `[⌈N/64⌉][⌈K/4⌉][256]`:
// raw B, no correction block, whole K. It accepts s8 and u8 activations alike;
// an fp destination decodes it once to a dense matrix
// (matmul_packed_b_sme_i8_unpack) for the dequantizing route.

struct MatMulPackedB {
    int64_t nr = 0;    ///< panel width (the arch's uniform RHS width)
    int64_t ldd = 0;   ///< panel stride: elements (fp), bytes (int8)
    int64_t np = 0;    ///< ceil(N / nr)
    int64_t seg = 0;   ///< k segment length (int8, and f32/f16 panel blobs); 0 = the whole K
    int64_t total = 0; ///< the blob's numel: np × ldd, × ⌈K/seg⌉ for a segmented blob

    bool ok() const noexcept { return total > 0; }
};

/// The blob's geometry for a product N wide and K deep. `ok()` is false for a
/// dtype with no packed RHS route (anything but f32, f16 — and bf16 on aarch64 —
/// and s8), and for a non-positive extent.
///
/// A float blob is cut into k segments of `seg` rows (a divisor of K), so one
/// segment's panels sit contiguously at the per-call pack's stride — that is
/// what lets the tile walk hand a whole N block to one microkernel call. The
/// matmul routes and Conv3D's prepacked filter use that segmented layout; a
/// consumer with its own whole-K panel walk (the recurrent driver's
/// projection) passes @p segmented = false for the older [panel][K] layout.
MatMulPackedB matmul_packed_b_geom(int64_t N, int64_t K, DataType dtype,
                                   bool segmented = true) noexcept;

/// The SME blob's geometry: the ZA kernels' [⌈N/64⌉] blocks, `ldd` the stride
/// between them over the whole K (f32 K·64, f16 ⌈K/2⌉·128, s8 ⌈K/4⌉·256).
/// Empty when the build/CPU has no SME; the layout is still decoded on the
/// fp-output fallback, so the declaration is arch-neutral.
MatMulPackedB matmul_packed_b_sme_geom(int64_t N, int64_t K, DataType dtype) noexcept;

/// SME tile geometry: one A block is 16 rows, one B block 64 columns, and the
/// k-grouping is the pack's (f16 pairs, int8 fours). `*_panel_stride` is one
/// 64-column B block / 16-row A block; `b_k_offset` the element offset of
/// k-block start @p k inside it. Scalar arithmetic, so the declarations stay
/// arch-neutral: the conv prepack resolves its blob geometry on every build
/// (an SME blob is only produced when available_sme() holds).
int64_t sme_b_panel_stride(DataType dtype, int64_t kc) noexcept;
int64_t sme_a_panel_stride(DataType dtype, int64_t kc) noexcept;
int64_t sme_b_k_offset(DataType dtype, int64_t k) noexcept;
/// K per SME k-block: f32 1024, f16/int8 2048.
int64_t sme_kc_for(DataType dtype) noexcept;

/// The descriptor the blob is allocated from — the query half of the two-step
/// prepack. Shape [N, ⌈elements / N⌉], like the conv blobs: N leads because it
/// is what shape inference reads (Linear's output width, MatMul's N under
/// transpose_b). Rank 0 for a B with no packed form; @p transpose_b says @p raw
/// is ordered [N, K] (Linear's weight, MatMul's transposed B) or [K, N].
///
/// On an SME machine a dense f32/f16 weight takes the ZA kernels' whole-K blob
/// (`TensorLayout::PackedBSme`). An s8 weight does too, but only when
/// @p sme_int8 is set — the prepack cannot see the activation, and an fp
/// activation's quantizing route reads the segmented panel blob instead. The
/// ops pass their `output_dtype`'s integrality here; a caller that supplies the
/// weight for an fp-output compute leaves it false. A transposed Q4_0/Q4_1
/// weight (N % 8 == 0, K % 32 == 0) takes the compact decode blob instead.
TensorDesc matmul_packed_b_desc(const TensorDesc& raw, bool transpose_b, bool sme_int8 = false);

/// Decode an SME-layout s8 blob back to a dense [K][N] row-major matrix. Only
/// the fp-output routes need it: they read the segmented panel blob, so a
/// weight prepacked for an integral output is decoded once rather than misread.
void matmul_packed_b_sme_i8_unpack(const TensorView& packed, int64_t K, int8_t* dst,
                                   const ComputeContext& ctx);

/// Pack a dense s8 B into the SME layout — the int8 half of
/// matmul_packed_b_pack, which owns the float branch.
void matmul_packed_b_sme_i8_pack(const TensorView& raw, TensorView& packed, bool transpose_b);

/// True when @p packed is a coherent blob for a product K deep — its numel is
/// the geometry's. That single check is what catches a blob packed against a
/// different K, which is otherwise indistinguishable from a correct one.
bool matmul_packed_b_matches(const TensorDesc& packed, int64_t K) noexcept;

/// Fill @p packed, sized from matmul_packed_b_desc, from the raw B. @p segmented
/// must name the same geometry the reader resolves (see matmul_packed_b_geom).
void matmul_packed_b_pack(const TensorView& raw, TensorView& packed, bool transpose_b,
                          const ComputeContext& ctx, bool segmented = true);

/// Fill @p packed with the compact single-row Q4_0/Q4_1 decode blob (see
/// matmul_q4_decode.cpp): same 4-bit size as the raw weight stream, transposed
/// per 8-column group. Returns false when the operands are outside the format.
bool matmul_q4_decode_pack(const TensorView& raw, TensorView& packed,
                           const ComputeContext& ctx);

/// Σ_k B[k,n] per column, read out of an int8 blob's panels: the int8 output
/// pass needs it when the activation zero point is not symmetric, and a packed
/// B has no raw matrix left to sweep. @p r_b holds N entries; zero padding
/// (the tail columns and a short final k group) contributes nothing.
void matmul_packed_b_i8_col_sums(const TensorView& packed, int64_t K, int32_t* r_b,
                                 const ComputeContext& ctx);

struct MatMulPlan {
    int64_t mc, nc, kc;     // tile sizes
    int64_t ldd_b;          // packed-B panel stride (elements) at full Kc
    int64_t np_slice;       // panels one packed-B slice holds (see get_matmul_plan)
    bool pack_a;            // A is packed (int8, transpose_a, or K > PACK_A_K_THRESHOLD)
    bool split_n;           // split on N (else on M)
    int64_t num_slots;      // packed-B slices allocated (<= num_blocks; 0 with a prepacked B)
    int64_t workspace_size; // total scratch bytes: packed B, then packed A

    // Packed-A region: num_slots_a slots of np_a panels at the ldd_a stride
    // (elements for fp, bytes for int8; both 64-byte aligned). Sized from the
    // plan's mc/kc, so it is a bound. All three fields stay 0 when !pack_a.
    int64_t ldd_a;         // panel stride at full kc (elements; bytes for int8)
    int64_t np_a;          // panels one packed-A tile holds (num_panels_max(mc, MR))
    int64_t num_slots_a;   // packed-A slots (see get_matmul_plan)
    int64_t pack_a_offset; // byte offset of the region (== the packed-B size)
};

/// Resolve the tile sizes, the split direction and the packed-A/B scratch layout.
/// Covers f32, f16, s8|u8 A × s8 B, and a f32/f16 A with a block-packed
/// (Q4_0/Q4_1/Q8_0) B — plus a bf16 A with a block-packed B on aarch64;
/// all-zero for any other dtype.
///
/// @p use_thread_slots: when the backend reports worker ids, one scratch slot
/// per worker thread instead of one per block (a thread has one block live).
///
/// num_slots_a has its own predicate: int8 hoists its B pack on the M-split
/// (num_slots == 1) but still packs A per block, so the dispatch must index A
/// by `num_slots_a`. One thread always gets one A slot — sizing per block would
/// push a large M-split past the memory pool's ceiling into a per-call OS
/// allocation.
MatMulPlan get_matmul_plan(const MatMulAttributes& attrs, const TensorDesc& a_desc,
                           const TensorDesc& b_desc, int num_threads = 1,
                           bool use_thread_slots = false);

#if defined(NNOPS_ARCH_SME)
/// The same plan for the SME tiles: mc 64, nc in 64-column blocks (up to 1024,
/// enough to fill the pool), kc per dtype, A always packed. The packed-A region
/// is ceil(mc/16) blocks — the ZA kernel's own row geometry, not the NEON MR
/// ladder — and B's stride is the 64-column block. A block-packed
/// (Q4_0/Q4_1/Q8_0) B is served too: its panels are T-sized once decoded, so
/// they are sized by A's dtype. An all-zero
/// plan means the operand pair is not one the SME tiles serve (non-f32/f16/i8,
/// or a bf16 activation).
MatMulPlan get_matmul_plan_sme(const MatMulAttributes& attrs, const TensorDesc& a_desc,
                               const TensorDesc& b_desc, int num_threads = 1,
                               bool use_thread_slots = false);
#endif

/// Diagnostic cap on the fused block-quant small-M route
/// (matmul_qblock_fused.cpp): negative keeps the per-layout M limits, 0 disables
/// the route, > 0 caps M. Benchmarks use it to A/B the fused and packed routes
/// inside one process.
extern int qblock_fused_max_m_override;

} // namespace nnops::backend::cpu
