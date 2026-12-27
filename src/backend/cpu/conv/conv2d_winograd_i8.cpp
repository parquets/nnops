/// @file conv2d_winograd_i8.cpp
/// @brief Winograd Conv2D — the dynamically quantized activation route.
///
/// The algebra is the fp route's (see conv2d_winograd.h): per transform
/// position, M_p = U_p · V_p over the tile axis. What changes is where the
/// numbers live:
///
///   * U is s8. Prepack transforms the filter in f32 per (position, output
///     channel) and requantizes each transformed row against its own absmax,
///     packing the int8 B panels with the scales in each panel's slot tail.
///   * V is quantized per row: the tile's absmax is carried by the input
///     transform itself (a vector max per position, over the whole IC row — the
///     row of that position's GEMM), then the row is quantized to s8 with its
///     per-(position, tile) scale. One tile's fp V is all that is live.
///   * The MMA is int32 and exact. The dequant is folded into the output
///     transform: each position's M lanes are converted and scaled by
///     s_V[position][tile]·s_U[position][oc] as they load, so no fp M copy
///     exists. Bias, epilogue, add_to and the pre-activation residual are the
///     fp forms unchanged.
///
/// The int8 operand contract is matmul_helper's: the A pack biases V's bytes
/// (a_biased = arch::mma_i8_folds_a_bias) and the B panel's correction block
/// folds the -128·Σb term out, so the B panels are packed the same way. The
/// GEMM runs the packed-A kernel, which measured faster than the row-major
/// direct-A kernel on every shape. kc is a multiple of 4 (SDOT/x86's group); the
/// i8mm packer rounds its own k groups and stages the tail.
///
/// F(2,3) only: both the input absmax and the fused output dequant are the
/// 16-position form. Quantizing straight into the A pack from a block-wide fp V
/// (`tile_pack_quant_lhs_i8`) was measured ~10% slower — the 4x-deeper fp V
/// shrinks tile_block — so the s8 V block stays.

#include "backend/cpu/common/prepack_parallel.hpp"
#include "conv2d_winograd.h"
#include "backend/cpu/matmul/matmul_helper.h"        // int8 panel pack/MMA + geometry
#include "backend/cpu/simd_kernel/simd_winograd.hpp" // the F(2,3) transforms
#include "backend/cpu/simd_kernel/simd_quant.hpp"    // quant_kernel::quantization
#include "backend/cpu/simd_kernel/simd_epilogue.hpp" // quant_scale_at / quant_zp_at
#include "backend/cpu/common/scratch.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "nnops/detail/half.hpp"
#include "nnops/detail/assert.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace nnops::backend::cpu {

namespace k = nnops::kernel;
using namespace nnops::simd;

namespace impl {
namespace {

// ---- the filter's single-position transform ---------------------------------
//
// U[i][j] = Σ_{a,b} G[i][a]·g[a][b]·G[j][b], so one position's transform is a
// 3×3 dot product against the outer product of two G rows. Prepack needs many
// single positions (the absmax pass and then the per-panel pack), and
// recomputing only the requested position keeps both passes O(9) per element.

inline const float* wino_g_row(WinoOrder o, int i) noexcept
{
    static const float g23[4][3] = {
        {1.0f, 0.0f, 0.0f}, {0.5f, 0.5f, 0.5f},
        {0.5f, -0.5f, 0.5f}, {0.0f, 0.0f, 1.0f}};
    static const float g43[6][3] = {
        {1.0f / 4.0f, 0.0f, 0.0f},
        {-1.0f / 6.0f, -1.0f / 6.0f, -1.0f / 6.0f},
        {-1.0f / 6.0f, 1.0f / 6.0f, -1.0f / 6.0f},
        {1.0f / 24.0f, 1.0f / 12.0f, 1.0f / 6.0f},
        {1.0f / 24.0f, -1.0f / 12.0f, 1.0f / 6.0f},
        {0.0f, 0.0f, 1.0f}};
    return (o == WinoOrder::F43 ? g43 : g23)[i];
}

inline int wino_g_side(WinoOrder o) noexcept { return o == WinoOrder::F43 ? 6 : 4; }

/// C[a][b] = G[i][a]·G[j][b] for position p = i·side + j.
inline void wino_pos_coeff(WinoOrder o, int64_t p, float c[9]) noexcept
{
    const int side = wino_g_side(o);
    const int i = static_cast<int>(p / side);
    const int j = static_cast<int>(p % side);
    const float* gi = wino_g_row(o, i);
    const float* gj = wino_g_row(o, j);
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            c[a * 3 + b] = gi[a] * gj[b];
        }
    }
}

inline float wino_to_f32(float v) noexcept { return v; }
inline float wino_to_f32(half v) noexcept { return half_to_float(v); }

/// The fp filter's tap `t` of (ic, oc), dequantized if the source is s8.
template <class T>
inline float wino_weight_tap(const T* p, int64_t off) noexcept
{
    return wino_to_f32(p[off]);
}

template <>
inline float wino_weight_tap<int8_t>(const int8_t* p, int64_t off) noexcept
{
    return static_cast<float>(p[off]);
}

// ---- fused dequant + output transform --------------------------------------
//
// The int32 accumulator is read straight into the output transform: each M
// position's 8 output-channel lanes are converted to f32 and scaled by
// s_V[position][tile] · s_U[position][oc] as they load. No dequantized M copy
// reaches memory (and an f16 destination no longer round-trips through f16).

inline v_f32x8 wino_i32_to_f32(const int32_t* p) noexcept
{
#if defined(NNOPS_ARCH_X86_64) && defined(__AVX__)
    return v_f32x8(_mm256_cvtepi32_ps(_mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(p))));
#elif defined(NNOPS_ARCH_AARCH64)
    return v_f32x8(vcvtq_f32_s32(vld1q_s32(p)), vcvtq_f32_s32(vld1q_s32(p + 4)));
#else
    return v_f32x8(static_cast<float>(p[0]), static_cast<float>(p[1]),
                   static_cast<float>(p[2]), static_cast<float>(p[3]),
                   static_cast<float>(p[4]), static_cast<float>(p[5]),
                   static_cast<float>(p[6]), static_cast<float>(p[7]));
#endif
}

/// 8 int32 M lanes, scaled by the position's `mul` vector, f32.
inline v_f32x8 wino_load_m_deq(const int32_t* p, const float* mul, int lanes) noexcept
{
    if (lanes >= 8) {
        return v_mul(wino_i32_to_f32(p), v_load(mul));
    }
    alignas(32) int32_t tmp[8] = {};
    for (int i = 0; i < lanes; ++i) {
        tmp[i] = p[i];
    }
    return v_mul(wino_i32_to_f32(tmp), v_load(mul));
}

/// `winograd_output`, reading int32 M through the per-position scale vectors.
template <class T>
inline void wino_output_dequant(const int32_t* m, int64_t m_plane, T* const p[2][2],
                                const Epilogue& ep, const T* bias, bool add_to, int lanes,
                                const float* mul, bool pre_act = false) noexcept
{
    alignas(32) float t[2][4][8];
    for (int c = 0; c < 4; ++c) {
        const int32_t* mp = m + c * m_plane;
        const v_f32x8 m0 = wino_load_m_deq(mp + 0 * 4 * m_plane, mul + (0 * 4 + c) * 8, lanes);
        const v_f32x8 m1 = wino_load_m_deq(mp + 1 * 4 * m_plane, mul + (1 * 4 + c) * 8, lanes);
        const v_f32x8 m2 = wino_load_m_deq(mp + 2 * 4 * m_plane, mul + (2 * 4 + c) * 8, lanes);
        const v_f32x8 m3 = wino_load_m_deq(mp + 3 * 4 * m_plane, mul + (3 * 4 + c) * 8, lanes);
        v_store(&t[0][c][0], v_add(v_add(m0, m1), m2));
        v_store(&t[1][c][0], v_sub(v_sub(m1, m2), m3));
    }
    const v_f32x8 vb = (bias != nullptr) ? k::wino_load_lanes<T>(bias, lanes) :
                                          k::wino_zero();
    const float tag = 0.0f; // epilogue dispatch only; the value is never read
    const auto emit = [&](T* dst, const v_f32x8& y) {
        if (dst == nullptr) {
            return;
        }
        v_f32x8 v = v_add(y, vb);
        if (add_to && pre_act) {
            v = v_add(v, k::wino_load_lanes<T>(dst, lanes));
        }
        v = nnops::backend::cpu::apply_epilogue_vec<float>(ep, &tag, v);
        if (add_to && !pre_act) {
            v = v_add(v, k::wino_load_lanes<T>(dst, lanes));
        }
        k::wino_store_lanes(dst, v, lanes);
    };
    for (int r = 0; r < 2; ++r) {
        if (p[r][0] == nullptr && p[r][1] == nullptr) {
            continue;
        }
        const v_f32x8 t0 = v_load(&t[r][0][0]);
        const v_f32x8 t1 = v_load(&t[r][1][0]);
        const v_f32x8 t2 = v_load(&t[r][2][0]);
        const v_f32x8 t3 = v_load(&t[r][3][0]);
        emit(p[r][0], v_add(v_add(t0, t1), t2));
        emit(p[r][1], v_sub(v_sub(t1, t2), t3));
    }
}

// =========================================================================
//  Prepack: transform -> per-(position, oc) requantize -> int8 B panels
// =========================================================================

template <class T>
Status wino_pack_i8_t(const TensorView& weight, TensorView& u_out, const WinoU& ug,
                      int64_t ICG, int64_t OCG, int64_t G, const ComputeContext& ctx)
{
    constexpr bool kRawS8 = std::is_same_v<T, int8_t>;
    const int64_t OC = OCG * G;
    const int64_t tap = ICG * OC; // one filter position ([kh][kw]) of all groups
    const bool oihw = is_oihw_weight(weight.layout());
    const int64_t pos = ug.pos;
    const int64_t nr = ug.nr;
    const int64_t kc = ug.kc;
    const int64_t nb = ug.nb;
    const int64_t jb = ug.jb;
    const int64_t jbg = ug.jbg;
    const int64_t ldd = ug.ldd;
    const int64_t plane = ug.plane;
    const int64_t scale_off = wino_u_i8_scale_off(kc);

    NNOPS_ASSERT(pos <= 36);

    const T* w = weight.ptr<T>();
    int8_t* u = u_out.ptr<int8_t>();
    std::memset(u, 0, static_cast<size_t>(ug.total));

    // C[p][a*3+b], and one f32 scale per (position, oc).
    std::vector<float> coef(static_cast<size_t>(pos) * 9);
    for (int64_t p = 0; p < pos; ++p) {
        wino_pos_coeff(ug.order, p, &coef[static_cast<size_t>(p) * 9]);
    }
    std::vector<float> scales(static_cast<size_t>(pos * OC), 1.0f);

    const QuantParams& qw = weight.quant_params();
    const bool raw_s8 = kRawS8;

    // ---- pass 1: each (position, oc) row's absmax ----
    prepack::run(ctx, 0, OC, weight.numel() * static_cast<int64_t>(sizeof(T)), 32 * 1024,
                [&](int64_t o) {
        const float ws = raw_s8 ? quant_scale_at(qw, o) : 1.0f;
        const float wz = raw_s8 ? static_cast<float>(quant_zp_at(qw, o)) : 0.0f;
        float amax[36] = {};
        for (int64_t ic = 0; ic < ICG; ++ic) {
            const T* src = oihw ? (w + (o * ICG + ic) * 9) : (w + ic * OC + o);
            const int64_t tap_step = oihw ? 1 : tap;
            float g9[9];
            for (int t = 0; t < 9; ++t) {
                const float v = wino_weight_tap<T>(src, t * tap_step);
                g9[t] = raw_s8 ? (v - wz) * ws : v;
            }
            for (int64_t p = 0; p < pos; ++p) {
                const float* c = &coef[static_cast<size_t>(p) * 9];
                float acc = 0.0f;
                for (int t = 0; t < 9; ++t) {
                    acc += c[t] * g9[t];
                }
                amax[p] = std::max(amax[p], std::fabs(acc));
            }
        }
        for (int64_t p = 0; p < pos; ++p) {
            scales[static_cast<size_t>(p * OC + o)] = amax[p] > 0.0f ? amax[p] / 127.0f : 1.0f;
        }
    });

    // ---- pass 2: requantize and pack one B panel at a time ----
    // A task owns one (position, k block, oc panel), so its slot writes are
    // disjoint: the payload, the correction block and the scale tail.
    const int64_t tasks = pos * nb * jbg;
    prepack::run(ctx, 0, tasks, weight.numel() * static_cast<int64_t>(sizeof(T)), 32 * 1024,
                [&](int64_t t) {
        int64_t r = t;
        const int64_t p = r % pos;
        r /= pos;
        const int64_t kb = r % nb;
        r /= nb;
        const int64_t jj = r; // g·jb + j
        const int64_t gg = jj / jb;
        const int64_t j = jj - gg * jb;
        const int64_t o0 = gg * OCG + j * nr;

        std::vector<int8_t> panel(static_cast<size_t>(kc * nr));
        const float* c = &coef[static_cast<size_t>(p) * 9];
        for (int64_t kk = 0; kk < kc; ++kk) {
            const int64_t ic = kb * kc + kk;
            for (int64_t col = 0; col < nr; ++col) {
                const int64_t o = o0 + col;
                int32_t q = 0;
                if (j * nr + col < OCG) {
                    const float ws = raw_s8 ? quant_scale_at(qw, o) : 1.0f;
                    const float wz = raw_s8 ? static_cast<float>(quant_zp_at(qw, o)) : 0.0f;
                    const T* src = oihw ? (w + (o * ICG + ic) * 9) : (w + ic * OC + o);
                    const int64_t tap_step = oihw ? 1 : tap;
                    float g9[9];
                    for (int tt = 0; tt < 9; ++tt) {
                        const float v = wino_weight_tap<T>(src, tt * tap_step);
                        g9[tt] = raw_s8 ? (v - wz) * ws : v;
                    }
                    float acc = 0.0f;
                    for (int tt = 0; tt < 9; ++tt) {
                        acc += c[tt] * g9[tt];
                    }
                    const float scale = scales[static_cast<size_t>(p * OC + o)];
                    const float inv = 1.0f / scale;
                    q = static_cast<int32_t>(std::nearbyintf(acc * inv));
                    q = std::min(std::max(q, -127), 127);
                }
                panel[static_cast<size_t>(kk * nr + col)] = static_cast<int8_t>(q);
            }
        }

        int8_t* dst = u + (kb * jbg + jj) * ldd + p * plane;
        tile_pack_rhs_i8(/*trans=*/false, static_cast<int>(nr), static_cast<int>(kc), dst,
                         static_cast<int>(ldd), panel.data(), static_cast<int>(nr),
                         arch::mma_i8_folds_a_bias);
        float* sp = reinterpret_cast<float*>(dst + scale_off);
        for (int64_t col = 0; col < nr; ++col) {
            sp[col] = (j * nr + col < OCG) ?
                          scales[static_cast<size_t>(p * OC + o0 + col)] : 1.0f;
        }
    });
    return Status::ok;
}

// =========================================================================
//  Compute
// =========================================================================

template <class T, WinoOrder O>
void conv2d_winograd_i8_impl(const Conv2DAttributes& attrs, TensorView& output,
                             std::span<const TensorView> inputs, const ComputeContext& ctx,
                             const Conv2DWinogradPlan& plan, void* scratch)
{
    constexpr int64_t kpos = wino_pos(O);
    constexpr int64_t ktile = wino_tile(O);
    const auto& input = inputs[0];
    const auto& u_tensor = inputs[1];
    const bool has_bias = inputs.size() > 2;

    const int64_t logical_h = input.shape(1);
    const int64_t logical_w = input.shape(2);
    const int64_t logical_c = input.shape(3);
    const int64_t in_w_stride = input.stride_elems(2);
    const int64_t in_h_stride = input.stride_elems(1);
    const int64_t in_n_stride = input.stride_elems(0);

    const int64_t logical_oc = output.shape(3);
    const int64_t logical_oh = output.shape(1);
    const int64_t logical_ow = output.shape(2);
    const int64_t out_w_stride = output.stride_elems(2);
    const int64_t out_h_stride = output.stride_elems(1);
    const int64_t out_n_stride = output.stride_elems(0);

    const int64_t G = attrs.groups;
    const int64_t ic_per_group = logical_c / G;
    const int64_t oc_per_group = logical_oc / G;
    const int64_t PH = attrs.padding[0];
    const int64_t PW = attrs.padding[1];
    // The window's per-tap sampling step (see Conv2DWinogradPlan): a dilated
    // 3×3 is phase-decomposed, and inside a phase its 4×4 window is read at
    // stride d.
    const int64_t DH = attrs.dilation[0];
    const int64_t DW = attrs.dilation[1];

    const WinoU& ug = plan.u;
    NNOPS_ASSERT(u_tensor.shape(0) == kpos && u_tensor.shape(1) == ug.nb &&
                 u_tensor.shape(2) == ug.jbg && u_tensor.shape(3) == ug.ldd);
    const int64_t scale_off = wino_u_i8_scale_off(ug.kc);

    const int64_t tiles = plan.num_tiles;
    const int64_t tile_block = plan.tile_block;
    const int64_t num_tile_blocks = plan.num_tile_blocks;
    const int64_t oc_chunks = plan.oc_chunks;
    const int64_t ocn_block = plan.ocn_block;
    const int64_t v_lda = plan.v_lda;
    const int64_t v_p_stride = plan.v_p_stride;
    const int64_t vq_p_stride = plan.vq_p_stride;
    const int64_t m_oc_stride = plan.m_oc_stride;
    const int64_t m_p_stride = tile_block * m_oc_stride;
    const int64_t oc_blocks = (oc_per_group + ocn_block - 1) / ocn_block;

    T* out_ptr = output.ptr<T>();
    const T* in_ptr = input.ptr<T>();
    const int8_t* u_ptr = u_tensor.ptr<int8_t>();
    const T* b_ptr = has_bias ? inputs[2].ptr<T>() : nullptr;

    constexpr int64_t vec = simd_lane_for<T>;

    const int nslots = ctx.cpu.thread_slot_count();
    const bool per_thread = nslots > 0 && plan.num_slots < plan.num_tasks;

    // V is packed into the MMA's A panels per (position, k block). The packed
    // kernel beats the row-major direct-A one on every measured shape (the
    // direct route re-biases and broadcasts each 4-k group per row).
    const int64_t ldd_a = GEOM_I8.ldd_a(ug.kc);

    const auto run_task = [&](int64_t t) {
        int64_t idx = t;
        const int64_t chunk = idx % oc_chunks;
        idx /= oc_chunks;
        const int64_t tb = idx % num_tile_blocks;
        idx /= num_tile_blocks;
        const int64_t g = idx % G;
        idx /= G;
        const int64_t n = idx;

        const int64_t tile0 = tb * tile_block;
        const int64_t ntl = std::min(tile_block, tiles - tile0);

        const int64_t slot = per_thread ? static_cast<int64_t>(ctx.cpu.current_thread_id()) :
                                          std::min(t, plan.num_slots - 1);
        int8_t* slot_base = static_cast<int8_t*>(scratch) + slot * plan.slot_bytes;
        T* vf = reinterpret_cast<T*>(slot_base);                 // one tile's fp V
        int8_t* vq = reinterpret_cast<int8_t*>(vf + plan.v_size); // s8 V block
        float* vs = reinterpret_cast<float*>(vq + plan.vq_size);  // [pos][tile]
        int32_t* mi = reinterpret_cast<int32_t*>(reinterpret_cast<int8_t*>(vs) + plan.vs_size);
        int8_t* ap = reinterpret_cast<int8_t*>(mi + plan.m_size); // packed-A panel set
        float* suv = reinterpret_cast<float*>(ap + plan.a_size);  // s_U per (chunk, pos)

        const T* task_in = in_ptr + n * in_n_stride + g * ic_per_group;
        T* task_out = out_ptr + n * out_n_stride + g * oc_per_group;

        // ---- input transform with the row absmax fused, then quantize ----
        for (int64_t tl = 0; tl < ntl; ++tl) {
            const WinoTilePos pos = wino_decode_tile(plan, tile0 + tl);
            // The phase's decimated subgrid: see the fp kernel's identical walk.
            const int64_t ih0 = (pos.ph - PH) + DH * (ktile * pos.th);
            const int64_t iw0 = (pos.pw - PW) + DW * (ktile * pos.tw);
            alignas(32) v_f32x8 amax[kpos];
            for (int64_t p = 0; p < kpos; ++p) {
                amax[p] = k::wino_zero();
            }
            // Window setup once per tile: the four row bases (null off the
            // plane), the per-column offsets and the valid-column mask. The
            // interior tiles — all but the last row and column — take the
            // unchecked load path.
            const T* wrow[4];
            for (int r = 0; r < 4; ++r) {
                const int64_t h = ih0 + r * DH;
                wrow[r] = (h >= 0 && h < logical_h) ? task_in + h * in_h_stride : nullptr;
            }
            int64_t col_off[4];
            unsigned col_mask = 0;
            for (int c = 0; c < 4; ++c) {
                const int64_t w = iw0 + c * DW;
                col_off[c] = w * in_w_stride;
                if (w >= 0 && w < logical_w) {
                    col_mask |= 1u << c;
                }
            }
            const bool full = col_mask == 15u && wrow[0] != nullptr && wrow[1] != nullptr &&
                              wrow[2] != nullptr && wrow[3] != nullptr;
            if (full) {
                for (int64_t ic = 0; ic < ic_per_group; ic += vec) {
                    const int lanes =
                        static_cast<int>(std::min<int64_t>(vec, ic_per_group - ic));
                    k::winograd_input_absmax<T, true>(wrow, col_off, col_mask, ic, vf + ic,
                                                      v_p_stride, lanes, amax);
                }
            } else {
                for (int64_t ic = 0; ic < ic_per_group; ic += vec) {
                    const int lanes =
                        static_cast<int>(std::min<int64_t>(vec, ic_per_group - ic));
                    k::winograd_input_absmax<T, false>(wrow, col_off, col_mask, ic, vf + ic,
                                                       v_p_stride, lanes, amax);
                }
            }
            for (int64_t p = 0; p < kpos; ++p) {
                const float a = v_reduce_max(amax[p]);
                const float s = a > 0.0f ? a / 127.0f : 1.0f;
                vs[p * tile_block + tl] = s;
                int8_t* q = vq + p * vq_p_stride + tl * v_lda;
                k::quant_kernel::quantization<int8_t>(1, static_cast<int>(ic_per_group), q, 1,
                                                      vf + p * v_p_stride, 1, &s, nullptr);
            }
        }

        const int64_t b0 = chunk * oc_blocks / oc_chunks;
        const int64_t b1 = (chunk + 1) * oc_blocks / oc_chunks;

        for (int64_t b = b0; b < b1; ++b) {
            const int64_t ocn0 = b * ocn_block;
            const int64_t ocnc = std::min(ocn_block, oc_per_group - ocn0);
            const int64_t ocn_gemm = ((ocnc + ug.nr - 1) / ug.nr) * ug.nr;

            // s_U per (8-channel chunk, position), hoisted out of the tile loop:
            // the fused output transform then only multiplies by s_V[tile].
            const int64_t nchunks = (ocnc + 7) / 8;
            for (int64_t c = 0; c < nchunks; ++c) {
                const int64_t oc = c * 8;
                const int lanes = static_cast<int>(std::min<int64_t>(8, ocnc - oc));
                int64_t lane_panel[8], lane_col[8];
                int64_t panel = oc / ug.nr;
                int64_t col = oc - panel * ug.nr;
                for (int lane = 0; lane < 8; ++lane) {
                    if (col == ug.nr) {
                        ++panel;
                        col = 0;
                    }
                    lane_panel[lane] = panel;
                    lane_col[lane] = col++;
                }
                for (int64_t p = 0; p < kpos; ++p) {
                    for (int lane = 0; lane < 8; ++lane) {
                        if (lane >= lanes) {
                            suv[(c * kpos + p) * 8 + lane] = 0.0f;
                            continue;
                        }
                        const int8_t* sp =
                            u_ptr + ((g * ug.jb + ocn0 / ug.nr + lane_panel[lane]) * ug.ldd +
                                     p * ug.plane + scale_off);
                        suv[(c * kpos + p) * 8 + lane] =
                            reinterpret_cast<const float*>(sp)[lane_col[lane]];
                    }
                }
            }

            for (int64_t kb = 0; kb < ug.nb; ++kb) {
                const int64_t kc = ug.kc;
                const int8_t* b_base = u_ptr + (kb * ug.jbg + g * ug.jb + ocn0 / ug.nr) * ug.ldd;
                const int8_t* a_base = vq + kb * kc;
                for (int p = 0; p < kpos; ++p) {
                    int32_t* const m_p = mi + p * m_p_stride;
                    const int8_t* const v_p = a_base + p * vq_p_stride;
                    const int8_t* const u_p = b_base + p * ug.plane;
                    tile_pack_lhs_i8(false, static_cast<int>(ntl), static_cast<int>(kc), ap,
                                     static_cast<int>(ldd_a), v_p, static_cast<int>(v_lda),
                                     arch::mma_i8_folds_a_bias);
                    tile_mma_pack_i8(static_cast<int>(ntl), static_cast<int>(ocn_gemm),
                                     static_cast<int>(kc), m_p, static_cast<int>(m_oc_stride),
                                     ap, u_p, static_cast<int>(ug.ldd),
                                     std::numeric_limits<int32_t>::min(),
                                     std::numeric_limits<int32_t>::max(),
                                     /*zero_mode=*/kb == 0);
                }
            }

            // Output transform with the dequant folded in: the int32 M is
            // scaled by s_V[position][tile] · s_U[position][oc] as each
            // position's channel vector loads, so no fp M copy is written.
            for (int64_t tl = 0; tl < ntl; ++tl) {
                const WinoTilePos pos = wino_decode_tile(plan, tile0 + tl);
                const int64_t oh = pos.ph + DH * (ktile * pos.th);
                const int64_t ow = pos.pw + DW * (ktile * pos.tw);
                for (int64_t oc = 0; oc < ocnc; oc += vec) {
                    const int lanes = static_cast<int>(std::min<int64_t>(vec, ocnc - oc));
                    const int64_t chunk = oc / 8;
                    alignas(32) float mul[kpos][8];
                    for (int64_t p = 0; p < kpos; ++p) {
                        const v_f32x8 sv = v_set1_f32x8(vs[p * tile_block + tl]);
                        v_store(&mul[p][0], v_mul(sv, v_load(&suv[(chunk * kpos + p) * 8])));
                    }
                    T* base = task_out + oh * out_h_stride + ow * out_w_stride + ocn0 + oc;
                    T* dst[ktile][ktile];
                    for (int r = 0; r < ktile; ++r) {
                        for (int c = 0; c < ktile; ++c) {
                            dst[r][c] = (oh + r * DH < logical_oh &&
                                         ow + c * DW < logical_ow) ?
                                            base + r * DH * out_h_stride +
                                                c * DW * out_w_stride :
                                            nullptr;
                        }
                    }
                    const T* bias_oc = b_ptr ? b_ptr + g * oc_per_group + ocn0 + oc : nullptr;
                    wino_output_dequant<T>(mi + tl * m_oc_stride + oc, m_p_stride, dst,
                                           attrs.epilogue, bias_oc, attrs.add_to, lanes,
                                           &mul[0][0], attrs.residual_pre_activation);
                }
            }
        }
    };

    ctx.cpu.run(0, plan.num_tasks, run_task);
}

} // namespace
} // namespace impl

// =========================================================================
//  Public entry points
// =========================================================================

Status wino_pack_weight_i8(const TensorView& weight, TensorView& u_out, const WinoU& ug,
                           int64_t ic_per_group, int64_t oc_per_group, int64_t groups,
                           const ComputeContext& ctx)
{
    switch (weight.data_type()) {
    case DataType::f32:
        return impl::wino_pack_i8_t<float>(weight, u_out, ug, ic_per_group, oc_per_group, groups,
                                           ctx);
    case DataType::f16:
        return impl::wino_pack_i8_t<half>(weight, u_out, ug, ic_per_group, oc_per_group, groups,
                                          ctx);
    case DataType::s8:
        return impl::wino_pack_i8_t<int8_t>(weight, u_out, ug, ic_per_group, oc_per_group, groups,
                                            ctx);
    default:
        return Status::unsupported;
    }
}

Status conv2d_winograd_i8_kernel(const Conv2DAttributes& attrs, TensorView& output,
                                 std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    NNOPS_ASSERT(inputs.size() >= 2);
    const DataType dt = inputs[0].data_type();
    if ((dt != DataType::f32 && dt != DataType::f16) ||
        inputs[1].data_type() != DataType::s8 || output.data_type() != dt ||
        (inputs.size() > 2 && inputs[2].data_type() != dt)) {
        return Status::unsupported;
    }
    NNOPS_ASSERT(inputs[1].layout() == TensorLayout::PackedWinoWeightLast &&
                 "conv2d_winograd_i8_kernel: inputs[1] must be prepacked s8 U "
                 "(run prepackWeights first)");

    std::vector<TensorDesc> descs;
    descs.reserve(inputs.size());
    for (const auto& t : inputs) {
        descs.push_back(t.desc());
    }
    const TensorDesc outs[] = {output.desc()};
    const bool serial = !ctx.cpu.parallel_for;
    const Conv2DWinogradPlan plan = get_conv2d_winograd_plan(
        attrs, descs, outs, ctx.cpu.thread_count(), serial || ctx.cpu.thread_slot_count() > 0,
        ctx.cpu.thread_slot_count());
    NNOPS_ASSERT(plan.quant && plan.workspace_size > 0 &&
                 "conv2d_winograd_i8_kernel: unsupported conv geometry (k3s1, s8 U)");

    NNOPS_ASSERT(plan.order == WinoOrder::F23 &&
                 "conv2d_winograd_i8_kernel: the route is F(2,3) only");
    ScratchPtr scratch(ctx, plan.workspace_size);
    if (dt == DataType::f32) {
        impl::conv2d_winograd_i8_impl<float, WinoOrder::F23>(attrs, output, inputs, ctx, plan,
                                                             scratch.get());
    } else {
        impl::conv2d_winograd_i8_impl<half, WinoOrder::F23>(attrs, output, inputs, ctx, plan,
                                                            scratch.get());
    }
    return Status::ok;
}

} // namespace nnops::backend::cpu
