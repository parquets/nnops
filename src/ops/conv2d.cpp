/// @file conv2d.cpp
/// @brief Conv2D operator dispatch — descriptor checks, kernel selection, and
///        the two prepacked weight products.
///
/// validate() makes the weight order pair with the activation: an NHWC
/// activation takes HWIO, PackedHWIO, PackedHWIOSme, PackedHWIOCuda or
/// PackedWinoWeightLast.
/// The named route then decides: ImplicitGemm accepts a raw or panel-packed
/// weight, Winograd requires the U blob, Depthwise requires the raw
/// [KH][KW][1][OC] weight. A weight that does not belong to the named route is
/// refused rather than rerouted.
///
/// One grouped geometry is not a GEMM at all: a group of one input and one
/// output channel is a depthwise convolution, and the Depthwise route hands it
/// to the depthwise kernels. The weight is already in the order they read —
/// [KH, KW, 1, OC=G] — and indexes as tap·C + c, so nothing is converted, and
/// the prepack query answers the same geometry with no packed form.
///
/// prepack produces one of three things: the Winograd U — [pos][nb][G·jb][ldd]
/// B panels, pos being 16 (F(2,3)) or 36 (F(4,3)) — for the Winograd route, the
/// im2col route's PackedHWIO (or PackedHWIOSme on an SME machine), and on CUDA
/// the int8 kernel's own PackedHWIOCuda. All are built once at load time so
/// compute reads them in place instead of repacking per call. A blob belongs to
/// exactly one route: each backend refuses the others' forms.

#include "nnops/ops/conv2d.hpp"
#include "backend/cpu/common/prepack_parallel.hpp"
#include "nnops/ops/depthwise_conv.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"
#include "nnops/detail/padding.hpp"
#include "backend/cpu/conv/conv2d_implicit_gemm.h"
#include "backend/cpu/conv/conv2d_winograd.h"
#include "backend/cpu/simd_kernel/simd_winograd.hpp"
#if defined(NNOPS_HAS_CUDA)
#include "backend/cuda/conv/conv2d_pack.h"
#endif

#include <algorithm>
#include <cstring>

namespace nnops {

NNOPS_DECLARE_CUDA(Conv2DAttributes, conv2d_cuda)
NNOPS_DECLARE_CPU(DepthwiseConvAttributes, depthwise_conv_cpu)
NNOPS_DECLARE_CUDA(DepthwiseConvAttributes, depthwise_conv_cuda)
NNOPS_DECLARE_CUDA(DepthwiseConvAttributes, depthwise_conv_i8_cuda)

namespace {

bool is_fp(DataType dtype) noexcept
{
    return dtype == DataType::f32 || dtype == DataType::f16 || dtype == DataType::bf16;
}

/// The depthwise kernels walk the weight as a dense [KH][KW][C] run, so a padded
/// row is the one thing the hand-over cannot carry — it would read the pad as
/// channels. A pitched weight is refused by validate() rather than rerouted.
bool dense_weight_run(const TensorDesc& w) noexcept
{
    if (w.row_stride_elems == 0) {
        return true;  // unknown pitch means compact
    }
    const int64_t cols = w.dims[static_cast<size_t>(w.rank - 1)];
    const int64_t unit = static_cast<int64_t>(data_type_stride_unit(w.dtype));
    return w.row_stride_elems * unit == static_cast<int64_t>(data_type_row_bytes(w.dtype, cols));
}

/// The dtype triples the Depthwise route runs. The fp kernel reads the
/// activation and the weight through one element type and writes that same type.
/// The quantized one takes any pre-quantized 8-bit pair — a QDQ graph's u8
/// activation against its s8 weight — and either destination: the fp
/// dequantizing store, or an integer one whose bias is f32 (this kernel
/// accumulates in f32, so that is the domain the bias lives in).
bool depthwise_dtypes_ok(DataType in, DataType weight, DataType out) noexcept
{
    if (is_fp(weight)) {
        return is_fp(in) && in == weight && out == in;
    }
    if (!is_quantized_conv2d(weight)) {
        return false;
    }
    const bool in_int = in == DataType::s8 || in == DataType::u8;
    const bool w_int = weight == DataType::s8 || weight == DataType::u8;
    return in_int && w_int &&
           (out == DataType::f32 || out == DataType::f16 || out == DataType::s8 ||
            out == DataType::u8);
}

/// The dtype a quantized Conv2D writes, from the activation and output_dtype
/// alone — the rule conv2d_output_desc() applies and the recommendation reads.
DataType quant_conv_out_dtype(const Conv2DAttributes& attrs, DataType act) noexcept
{
    const bool fp_act = act == DataType::f32 || act == DataType::f16;
    const bool int_out = attrs.output_dtype == DataType::s8 || attrs.output_dtype == DataType::u8;
    return (int_out || !fp_act) ? attrs.output_dtype : act;
}

/// Vectorised G g Gᵀ across a panel's output-channel columns: the lanes are
/// contiguous output channels, so one transform covers eight channels with
/// the same operation order as the scalar helper.
inline void wino_f23_transform_vec(const nnops::simd::v_f32x8 g[9],
                                   nnops::simd::v_f32x8 u[16]) noexcept
{
    using namespace nnops::simd;
    const v_f32x8 half = v_set1_f32x8(0.5f);
    v_f32x8 t[4][3];
    for (int j = 0; j < 3; ++j) {
        const v_f32x8 g0 = g[0 * 3 + j], g1 = g[1 * 3 + j], g2 = g[2 * 3 + j];
        t[0][j] = g0;
        t[1][j] = v_mul(v_add(v_add(g0, g1), g2), half);
        t[2][j] = v_mul(v_add(v_sub(g0, g1), g2), half);
        t[3][j] = g2;
    }
    for (int i = 0; i < 4; ++i) {
        const v_f32x8 c0 = t[i][0], c1 = t[i][1], c2 = t[i][2];
        u[i * 4 + 0] = c0;
        u[i * 4 + 1] = v_mul(v_add(v_add(c0, c1), c2), half);
        u[i * 4 + 2] = v_mul(v_add(v_sub(c0, c1), c2), half);
        u[i * 4 + 3] = c2;
    }
}

inline void wino_f43_transform_vec(const nnops::simd::v_f32x8 g[9],
                                   nnops::simd::v_f32x8 u[36]) noexcept
{
    using namespace nnops::simd;
    const v_f32x8 c1_6 = v_set1_f32x8(1.0f / 6.0f);
    const v_f32x8 c1_24 = v_set1_f32x8(1.0f / 24.0f);
    const v_f32x8 c2v = v_set1_f32x8(2.0f);
    const v_f32x8 c4v = v_set1_f32x8(4.0f);
    const v_f32x8 c1_4 = v_set1_f32x8(0.25f);
    v_f32x8 t[6][3];
    for (int j = 0; j < 3; ++j) {
        const v_f32x8 g0 = g[0 * 3 + j], g1 = g[1 * 3 + j], g2 = g[2 * 3 + j];
        t[0][j] = v_mul(g0, c1_4);
        t[1][j] = v_mul(v_add(v_add(g0, g1), g2), v_set1_f32x8(-1.0f / 6.0f));
        t[2][j] = v_mul(v_sub(v_sub(g1, g0), g2), c1_6);
        t[3][j] = v_mul(v_add(v_add(g0, v_mul(g1, c2v)), v_mul(g2, c4v)), c1_24);
        t[4][j] = v_mul(v_add(v_sub(g0, v_mul(g1, c2v)), v_mul(g2, c4v)), c1_24);
        t[5][j] = g2;
    }
    for (int i = 0; i < 6; ++i) {
        const v_f32x8 c0 = t[i][0], c1 = t[i][1], c2 = t[i][2];
        u[i * 6 + 0] = v_mul(c0, c1_4);
        u[i * 6 + 1] = v_mul(v_add(v_add(c0, c1), c2), v_set1_f32x8(-1.0f / 6.0f));
        u[i * 6 + 2] = v_mul(v_sub(v_sub(c1, c0), c2), c1_6);
        u[i * 6 + 3] = v_mul(v_add(v_add(c0, v_mul(c1, c2v)), v_mul(c2, c4v)), c1_24);
        u[i * 6 + 4] = v_mul(v_add(v_sub(c0, v_mul(c1, c2v)), v_mul(c2, c4v)), c1_24);
        u[i * 6 + 5] = c2;
    }
}

/// Pack a raw 3x3 filter (HWIO [KH][KW][IC/G][OC] or OIHW [OC][IC/G][KH][KW])
/// into the B panels: the same G g Gᵀ, one 3×3 gather per (ic, oc), written
/// [pos][kb][g·jb + j][ldd] k-major. One task owns a whole output-channel panel,
/// so its writes are contiguous lanes of every position (and a task never
/// shares a cache line with its neighbours); the oc padding is zeroed
/// separately by wino_zero_padding. HWIO hands the panel's gather contiguous
/// runs across OC, OIHW hands each output channel's nine taps contiguous.
template <class T>
void wino_pack_weight_hwio(const TensorView& weight, TensorView& u_out,
                           const backend::cpu::WinoU& ug, int64_t ICG, int64_t OCG,
                           int64_t G, const ComputeContext& ctx)
{
    const bool oihw = is_oihw_weight(weight.layout());
    const T* g = weight.ptr<T>();
    T* u = u_out.ptr<T>();
    // Strides come from the dims, not the pitch: a weight is a load-time constant.
    const int64_t OC = OCG * G;
    const int64_t tap = ICG * OC; // one weight position ([kh][kw]) of all groups
    const bool f23 = ug.order == backend::cpu::WinoOrder::F23;
    const bool za_half = ug.za && std::is_same_v<T, backend::cpu::half>;
    const int64_t nr = ug.nr;
    const int64_t panels = G * ug.jb;
    const int64_t work_bytes = weight.numel() * static_cast<int64_t>(sizeof(T));

    backend::cpu::prepack::run(ctx, 0, panels, work_bytes, 32 * 1024, [&](int64_t task) {
        const int64_t gg = task / ug.jb;
        const int64_t j = task - gg * ug.jb;
        const int64_t o0 = gg * OCG + j * nr;
        const int64_t np = std::min(nr, OCG - j * nr);
        if (np <= 0) {
            return;
        }
        const int64_t jj = gg * ug.jb + j;
        for (int64_t ic = 0; ic < ICG; ++ic) {
            const int64_t kb = ic / ug.kc;
            const int64_t k = ic - kb * ug.kc;
            T gtab[9][32];
            if (!oihw) {
                for (int t = 0; t < 9; ++t) {
                    const T* const src = g + t * tap + ic * OC + o0;
                    for (int64_t col = 0; col < np; ++col) {
                        gtab[t][col] = src[col];
                    }
                }
            } else {
                for (int64_t col = 0; col < np; ++col) {
                    const T* const src = g + ((o0 + col) * ICG + ic) * 9;
                    for (int t = 0; t < 9; ++t) {
                        gtab[t][col] = src[t];
                    }
                }
            }
            alignas(32) T tmp[36][32]; // [pos][col]: one contiguous write per (k, pos)
            for (int64_t c0 = 0; c0 < np; c0 += 8) {
                const int lanes = static_cast<int>(std::min<int64_t>(8, np - c0));
                nnops::simd::v_f32x8 gv[9];
                for (int t = 0; t < 9; ++t) {
                    gv[t] = nnops::kernel::wino_load_lanes<T>(&gtab[t][c0], lanes);
                }
                nnops::simd::v_f32x8 uv[36];
                if (f23) {
                    wino_f23_transform_vec(gv, uv);
                } else {
                    wino_f43_transform_vec(gv, uv);
                }
                for (int64_t p = 0; p < ug.pos; ++p) {
                    nnops::kernel::wino_store_lanes<T>(&tmp[p][c0], uv[p], lanes);
                }
            }
            T* const slot = u + (kb * ug.jbg + jj) * ug.ldd;
            for (int64_t p = 0; p < ug.pos; ++p) {
                T* const row = slot + p * ug.plane;
                if (za_half) {
                    // The ZA f16 panel interleaves a column's K pair: k and k+1
                    // of one column sit at col*2 and col*2+1 of the K-pair row.
                    const int64_t base = (k / 2) * (2 * nr);
                    for (int64_t col = 0; col < np; ++col) {
                        row[base + col * 2 + (k & 1)] = tmp[p][col];
                    }
                } else {
                    std::memcpy(row + k * nr, tmp[p], static_cast<size_t>(np) * sizeof(T));
                }
            }
        }
    });
}

/// Zero only the bytes the Winograd U writer leaves untouched: the panel
/// alignment tail and the oc columns past a group's live width. The writer
/// covers every valid (position, k, oc) cell, so the full-buffer memset the
/// first implementation did was a second pass over the whole 10-100 MB U.
template <class T>
void wino_zero_padding(TensorView& u_out, const backend::cpu::WinoU& ug,
                       int64_t OCG, int64_t G)
{
    T* const u = u_out.ptr<T>();
    const int64_t used = ug.kc * ug.nr;
    const int64_t tail = ug.ldd - used;
    const int64_t slots = ug.nb * ug.jbg;
    if (tail > 0) {
        for (int64_t p = 0; p < ug.pos; ++p) {
            T* const plane = u + p * ug.plane;
            for (int64_t s = 0; s < slots; ++s) {
                std::memset(plane + s * ug.ldd + used, 0,
                            static_cast<size_t>(tail) * sizeof(T));
            }
        }
    }
    const bool za_half = ug.za && std::is_same_v<T, backend::cpu::half>;
    for (int64_t g = 0; g < G; ++g) {
        for (int64_t j = 0; j < ug.jb; ++j) {
            const int64_t live = std::min(ug.nr, OCG - j * ug.nr);
            if (live >= ug.nr) {
                continue;
            }
            const int64_t jj = g * ug.jb + j;
            for (int64_t kb = 0; kb < ug.nb; ++kb) {
                for (int64_t p = 0; p < ug.pos; ++p) {
                    T* const slot = u + p * ug.plane + (kb * ug.jbg + jj) * ug.ldd;
                    for (int64_t k = 0; k < ug.kc; ++k) {
                        for (int64_t col = live; col < ug.nr; ++col) {
                            const int64_t lane =
                                za_half ? ((k / 2) * (2 * ug.nr) + col * 2 + (k & 1))
                                        : (k * ug.nr + col);
                            slot[lane] = T{};
                        }
                    }
                }
            }
        }
    }
}

} // anonymous namespace

// ---- policy queries --------------------------------------------------------

bool depthwise_applicable(const Conv2DAttributes& attrs, const TensorDesc& weight)
{
    if (attrs.groups <= 1 || weight.rank < 4) {
        return false;
    }
    if (is_channel_last_weight(weight.layout)) {
        return weight.dims[2] == 1 && weight.dims[3] == attrs.groups;
    }
    if (is_oihw_weight(weight.layout)) {
        return weight.dims[1] == 1 && weight.dims[0] == attrs.groups;
    }
    return false;
}

WinogradOrder wino_pick_order(int64_t out_h, int64_t out_w, int num_workers) noexcept
{
    return backend::cpu::wino_pick_order(DataType::f32, 0, 0, out_h, out_w, num_workers) ==
                   backend::cpu::WinoOrder::F43
               ? WinogradOrder::F43
               : WinogradOrder::F23;
}

bool winograd_dynamic_quant_applicable(const Conv2DAttributes& attrs, int64_t ic_per_group,
                                       int64_t oc_per_group, int64_t ih, int64_t iw,
                                       int num_workers)
{
    if (attrs.kernel_size[0] != 3 || attrs.kernel_size[1] != 3 || attrs.stride[0] != 1 ||
        attrs.stride[1] != 1 || attrs.dilation[0] != 1 || attrs.dilation[1] != 1 ||
        has_explicit_padding(attrs)) {
        return false;
    }
    if (ic_per_group <= 0 || oc_per_group <= 0 || ih <= 0 || iw <= 0) {
        return false;
    }
    const int64_t narrow = std::min(ic_per_group, oc_per_group);
    const int64_t plane = ih * iw;

    // A 128-wide pair pays everywhere measured: the per-tile transform and the
    // output dequant are amortized, and 4/9 of the im2col GEMM's multiplies is
    // enough to cover them.
    if (narrow >= 128) {
        return true;
    }
    // A 64-wide pair pays on the tiny planes even single-threaded; the mid
    // planes need a team on aarch64 (its im2col GEMM amortizes the gather
    // better there, and one worker measures 1.12-1.25x), and the wide planes
    // need one on both arches.
    if (narrow >= 64) {
        if (plane <= 14 * 14) {
            return true;
        }
        if (plane <= 56 * 56) {
#if defined(NNOPS_ARCH_AARCH64)
            return num_workers >= 8;
#else
            return true;
#endif
        }
        return num_workers >= 8;
    }
    // A 32-wide pair: the per-tile costs are too dear for the 4/9 saving except
    // on the small planes with a full team. The 56x56-and-up planes lose at
    // every team size measured (1.06-1.25x).
    if (narrow >= 32) {
        if (plane <= 14 * 14) {
            return num_workers >= 4;
        }
        return num_workers >= 8 && plane <= 28 * 28;
    }
    return false;
}

void conv2d_recommend_attrs(Conv2DAttributes& attrs, const TensorDesc& input,
                            const TensorDesc& weight, const ComputeContext& ctx)
{
    const bool cpu = ctx.backend == Backend::CPU;
    const bool quant_w = is_quantized_conv2d(weight.dtype);
    // The route the descriptors name, so the recommendation is always one the
    // call accepts: depthwise geometry only when its dtype triple runs there,
    // and Winograd only on the CPU.
    const DataType out_dt = quant_w ? quant_conv_out_dtype(attrs, input.dtype) : input.dtype;
    // Both backends run a quantized depthwise now, with different operands:
    // the CPU takes any 8-bit pair and either destination, the CUDA int8 twin
    // reads an s8 filter, has no residual stage, and writes an 8-bit or
    // f32/f16 value. A triple the backend cannot run stays on the implicit
    // GEMM, which is the route that accepts everything else.
    const bool quant_dw_ok =
        cpu ? depthwise_dtypes_ok(input.dtype, weight.dtype, out_dt)
            : (weight.dtype == DataType::s8 &&
               (input.dtype == DataType::s8 || input.dtype == DataType::u8) &&
               (out_dt == DataType::s8 || out_dt == DataType::u8 ||
                out_dt == DataType::f32 || out_dt == DataType::f16) &&
               !attrs.add_to);
    if (depthwise_applicable(attrs, weight) && dense_weight_run(weight) &&
        (quant_w ? quant_dw_ok
                 : depthwise_dtypes_ok(input.dtype, weight.dtype, out_dt))) {
        attrs.algorithm = ConvAlgorithm::Depthwise;
        attrs.winograd_dynamic_quant = false;
        return;
    }
    const bool oihw = is_oihw_weight(weight.layout);
    const int64_t icg =
        weight.rank >= (oihw ? 2 : 3) ? weight.dims[oihw ? 1 : 2] : 0;
    const int64_t oc = weight.rank >= 4 ? (oihw ? weight.dims[0] : weight.dims[3]) : 0;
    const int64_t ocg = oc / std::max<int64_t>(attrs.groups, 1);
    const int64_t ih = input.rank >= 3 ? input.dims[1] : 0;
    const int64_t iw = input.rank >= 3 ? input.dims[2] : 0;
    if (cpu && attrs.winograd_dynamic_quant &&
        winograd_dynamic_quant_applicable(attrs, icg, ocg, ih, iw,
                                          ctx.cpu.worker_count())) {
        attrs.algorithm = ConvAlgorithm::Winograd;
        return;
    }
    // The dq route was not chosen: clear the flag so the pair stays valid, then
    // let the floating-point policy decide — except for a quantized filter,
    // which has no fp Winograd to fall back to; its im2col GEMM is the route
    // that reads an s8 weight.
    attrs.winograd_dynamic_quant = false;
    if (quant_w) {
        attrs.algorithm = ConvAlgorithm::ImplicitGemm;
        return;
    }
    attrs.algorithm = (cpu && winograd_applicable(attrs, icg, ih, iw)) ? ConvAlgorithm::Winograd
                                                                     : ConvAlgorithm::ImplicitGemm;
}

ConvAlgorithm conv2d_recommend(const Conv2DAttributes& attrs, const TensorDesc& input,
                               const TensorDesc& weight, const ComputeContext& ctx)
{
    Conv2DAttributes resolved = attrs;
    conv2d_recommend_attrs(resolved, input, weight, ctx);
    return resolved.algorithm;
}

// ---- shape inference and validation ----------------------------------------

Status conv2d_output_desc(const Conv2DAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& weight, const TensorDesc& bias, TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, weight, bias};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.size() < 2) {
        return Status::invalid_argument;
    }
    const bool wt_hwio = is_channel_last_weight(inputs[1].layout);
    const std::array<int64_t, 2> pb = {pad_begin(attrs, 0), pad_begin(attrs, 1)};
    const std::array<int64_t, 2> pe = {pad_end(attrs, 0), pad_end(attrs, 1)};
    std::vector<TensorDesc> outs =
        conv2d_output_shape(attrs.kernel_size, attrs.stride, attrs.dilation, pb, pe,
                            static_cast<int>(attrs.auto_pad), attrs.groups, inputs, wt_hwio);
    if (outs.empty()) {
        return Status::invalid_argument;
    }
    // The quantized route writes s8/u8 when output_dtype says so, else the fp
    // activation's dtype (output_dtype for a pre-quantized one); an unsupported
    // request passes through for the kernel plan to refuse.
    if (is_quantized_conv2d(inputs[1].dtype)) {
        outs[0].dtype = quant_conv_out_dtype(attrs, inputs[0].dtype);
    }
    out = outs[0];
    return Status::ok;
}

Status conv2d_validate(const Conv2DAttributes& attrs, const TensorDesc& input,
                       const TensorDesc& weight, const TensorDesc& bias,
                       const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, weight, bias};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    // input, weight [, bias]
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 2, 3, 1));
    // The dynamic-quant flag is a policy for the Winograd route, not a route of
    // its own; naming another algorithm while setting it is a caller error.
    NNOPS_TRY(detail::require(!attrs.winograd_dynamic_quant ||
                              attrs.algorithm == ConvAlgorithm::Winograd));
    NNOPS_TRY(detail::require(is_channel_last(inputs[0].layout)));
    // The weight order must pair with the activation: HWIO, its prepacked form,
    // or the Winograd U.
    const TensorLayout wl = inputs[1].layout;
    NNOPS_TRY(detail::require(is_channel_last_weight(wl) ||
                              wl == TensorLayout::PackedWinoWeightLast ||
                              wl == TensorLayout::PackedHWIO ||
                              wl == TensorLayout::PackedHWIOCuda ||
                              wl == TensorLayout::PackedHWIOSme));

    // The named route must match the weight it is handed. There is no fallback:
    // a U blob under ImplicitGemm, or a raw weight under Winograd, is a caller
    // error rather than a silent reroute.
    const bool u = wl == TensorLayout::PackedWinoWeightLast;
    switch (attrs.algorithm) {
    case ConvAlgorithm::Winograd:
        NNOPS_TRY(detail::require(u));
        // The tile walk reads a symmetric pad; an explicit asymmetric one is
        // refused rather than silently losing its trailing half.
        NNOPS_TRY(detail::require(!has_explicit_padding(attrs), Status::unsupported));
        NNOPS_TRY(detail::require(attrs.kernel_size[0] == 3 && attrs.kernel_size[1] == 3 &&
                                  attrs.stride[0] == 1 && attrs.stride[1] == 1 &&
                                  attrs.dilation[0] >= 1 && attrs.dilation[1] >= 1));
        if (attrs.winograd_dynamic_quant) {
            // The s8 U pairs with an fp activation (the V transform runs in
            // f32); a pre-quantized activation has no dynamic absmax to take and
            // a requantized destination has no output transform. Both are
            // unsupported rather than silently reinterpreted.
            NNOPS_TRY(detail::require(inputs[1].dtype == DataType::s8, Status::unsupported));
            NNOPS_TRY(detail::require(inputs[0].dtype == DataType::f32 ||
                                      inputs[0].dtype == DataType::f16, Status::unsupported));
            // F(2,3) only. The blob's leading dimension is the order, so a
            // 36-position U is refused here even if the attribute says
            // Recommend; a pinned F(4,3) is a caller error.
            NNOPS_TRY(detail::require(attrs.winograd_order != WinogradOrder::F43,
                                      Status::invalid_argument));
            NNOPS_TRY(detail::require(inputs[1].rank == 4 && inputs[1].dims[0] == 16,
                                      Status::unsupported));
        } else {
            NNOPS_TRY(detail::require(inputs[1].dtype == DataType::f32 ||
                                      inputs[1].dtype == DataType::f16, Status::unsupported));
        }
        break;
    case ConvAlgorithm::Depthwise:
        NNOPS_TRY(detail::require(!u && is_channel_last_weight(wl)));
        NNOPS_TRY(detail::require(depthwise_applicable(attrs, inputs[1])));
        NNOPS_TRY(detail::require(dense_weight_run(inputs[1])));
        // fp reads one element type throughout; the quantized pair takes a
        // pre-quantized activation and an fp destination (see the helper).
        NNOPS_TRY(detail::require(
            depthwise_dtypes_ok(inputs[0].dtype, inputs[1].dtype, outputs[0].dtype),
            Status::unsupported));
        if (inputs.size() > 2) {
            // The bias is a real value the dequantizing epilogue adds: f32 (the
            // QDQ export's) or f16 (an fp16 load's), whatever the destination's
            // fp type is; an int32 bias is the accumulate-domain form an
            // integer destination alone reads.
            const DataType odt = outputs[0].dtype;
            const bool int_out = odt == DataType::s8 || odt == DataType::u8;
            const bool fp_bias = inputs[2].dtype == DataType::f32 ||
                                 inputs[2].dtype == DataType::f16;
            const bool ok = fp_bias || (int_out && inputs[2].dtype == DataType::s32);
            NNOPS_TRY(detail::require(ok, Status::unsupported));
        }
        break;
    case ConvAlgorithm::ImplicitGemm:
        NNOPS_TRY(detail::require(!u));
        break;
    }

    // A quantized weight quantizes its activation per call and requantizes into
    // the same float, so a floating-point activation and output are one type:
    // there is no f16-in/f32-out (or f32-in/f16-out) route to fall back on.
    // conv2d_output_desc already reports the activation's dtype for such a
    // call, so this refuses the view that asks for the other one instead of
    // converting it silently.
    if (is_quantized_conv2d(inputs[1].dtype) && !outputs.empty()) {
        const DataType act = inputs[0].dtype;
        const DataType odt = outputs[0].dtype;
        const bool fp_act = act == DataType::f32 || act == DataType::f16;
        const bool fp_out = odt == DataType::f32 || odt == DataType::f16;
        if (fp_act && fp_out && odt != act) {
            return Status::unsupported;
        }
        // The dynamically quantized Winograd route dequantizes into the
        // activation's dtype and runs the fp output transform, so it takes an
        // fp destination (and an fp bias) only.
        if (attrs.winograd_dynamic_quant) {
            NNOPS_TRY(detail::require(fp_act && fp_out && odt == act, Status::unsupported));
            NNOPS_TRY(detail::require(inputs.size() <= 2 ||
                                      inputs[2].dtype == act, Status::unsupported));
        }
    }

    // A pre-activation residual is implemented by every fp CPU route (both
    // layouts, the depthwise route and Winograd) and the reference. The plain
    // quantized GEMM refuses it outright — its accumulate is an integer — but
    // the two routes that dequantize before the epilogue (Winograd's dynamic
    // route and the depthwise store, whose destination the Depthwise branch
    // above just required to be fp) follow the fp rules.
    const bool quant_route_no_pre_act = is_quantized_conv2d(inputs[1].dtype) &&
                                        !attrs.winograd_dynamic_quant &&
                                        attrs.algorithm != ConvAlgorithm::Depthwise;
    if (attrs.add_to && attrs.residual_pre_activation && quant_route_no_pre_act) {
        return Status::unsupported;
    }
    return Status::ok;
}

// ---- execution -------------------------------------------------------------

Status conv2d(const Conv2DAttributes& attrs_in, TensorView& out, TensorView input,
              TensorView weight, TensorView bias, const ComputeContext& ctx)
{
    const TensorView ins[] = {input, weight, bias};
    const size_t n = bias.is_empty() ? 2u : 3u;
    TensorView outs[] = {out};
    NNOPS_TRY(detail::check_views(ctx.backend, std::span<TensorView>(outs, 1),
                                  std::span<const TensorView>(ins, n), 2, 3, 1));

    NNOPS_TRY(conv2d_validate(attrs_in, input.desc(), weight.desc(), bias.desc(), out.desc()));

    // auto_pad lives in the descriptor; kernels only see explicit leading
    // padding. A channel-last activation is [N, H, W, C]: H is axis 1, W axis 2.
    Conv2DAttributes attrs = attrs_in;
    if (attrs.auto_pad != Conv2DAttributes::AutoPad::NOTSET) {
        const int ap = static_cast<int>(attrs.auto_pad);
        attrs.padding[0] =
            resolve_leading_padding(input.shape(1), attrs.kernel_size[0], attrs.stride[0],
                                    attrs.dilation[0], attrs.padding[0], ap);
        attrs.padding[1] =
            resolve_leading_padding(input.shape(2), attrs.kernel_size[1], attrs.stride[1],
                                    attrs.dilation[1], attrs.padding[1], ap);
        // The auto mode resolved into the symmetric shorthand; drop any
        // explicit pad so the two forms cannot disagree.
        attrs.padding_begin = {0, 0};
        attrs.padding_end = {0, 0};
        attrs.auto_pad = Conv2DAttributes::AutoPad::NOTSET;
    }

    // Backend capabilities that are not descriptor rules.
    if (ctx.backend == Backend::CUDA) {
        if (attrs.algorithm == ConvAlgorithm::Winograd) {
            return Status::unsupported;
        }
    }

    const std::span<const TensorView> view_in(ins, n);
    switch (attrs.algorithm) {
    case ConvAlgorithm::Depthwise: {
        DepthwiseConvAttributes dw;
        dw.kernel_size = {1, attrs.kernel_size[0], attrs.kernel_size[1]};
        dw.stride = {1, attrs.stride[0], attrs.stride[1]};
        dw.dilation = {1, attrs.dilation[0], attrs.dilation[1]};
        // The depthwise window walk needs only the leading pad.
        dw.padding = {0, pad_begin(attrs, 0), pad_begin(attrs, 1)};
        dw.epilogue = attrs.epilogue;
        dw.add_to = attrs.add_to;
        dw.residual_pre_activation = attrs.residual_pre_activation;
        if (ctx.backend == Backend::CPU) {
            return backend::cpu::depthwise_conv_cpu(dw, out, view_in, ctx);
        }
#if defined(NNOPS_HAS_CUDA)
        if (ctx.backend == Backend::CUDA) {
            // The quantized twin reads the same raw HWCM weight; the fp kernel
            // owns a floating-point triple, which a quantized one never is.
            if (is_quantized_conv2d(view_in[1].data_type())) {
                return backend::cuda::depthwise_conv_i8_cuda(dw, out, view_in, ctx);
            }
            return backend::cuda::depthwise_conv_cuda(dw, out, view_in, ctx);
        }
#endif
        return Status::unsupported;
    }
    case ConvAlgorithm::Winograd:
        if (ctx.backend != Backend::CPU) {
            return Status::unsupported;
        }
        return backend::cpu::conv2d_winograd_kernel(attrs, out, view_in, ctx);
    case ConvAlgorithm::ImplicitGemm:
        if (ctx.backend == Backend::CPU) {
            return backend::cpu::conv2d_implicit_gemm_kernel(attrs, out, view_in, ctx);
        }
#if defined(NNOPS_HAS_CUDA)
        if (ctx.backend == Backend::CUDA) {
            return backend::cuda::conv2d_cuda(attrs, out, view_in, ctx);
        }
#endif
        return Status::unsupported;
    }
    return Status::unsupported;
}

// ---- prepack ---------------------------------------------------------------

Status conv2d_prepack_weight_desc(const Conv2DAttributes& attrs, const TensorView& weight,
                           std::optional<TensorDesc> activation, const ComputeContext& ctx,
                           TensorDesc& out)
{
    if (weight.rank() != 4 || !is_raw_conv_weight(weight.layout())) {
        return Status::invalid_argument;
    }
    // The dynamic-quant flag is a Winograd policy; prepack must not silently
    // ignore it under another algorithm.
    if (attrs.winograd_dynamic_quant && attrs.algorithm != ConvAlgorithm::Winograd) {
        return Status::invalid_argument;
    }

    // The fp CUDA kernels read the raw weight in place (implicit GEMM only), so
    // the query stays empty for them. The quantized CUDA GEMM does have one:
    // its fill would otherwise gather the HWIO weight per block per k tile. The
    // quantized depthwise kernel reads the raw HWCM form, so a blob would only
    // steer compute() back to the grouped GEMM it was added to avoid.
    if (ctx.backend != Backend::CPU) {
#if defined(NNOPS_HAS_CUDA)
        if (ctx.backend == Backend::CUDA && weight.data_type() == DataType::s8 &&
            attrs.algorithm != ConvAlgorithm::Winograd &&
            attrs.algorithm != ConvAlgorithm::Depthwise) {
            const TensorDesc d = backend::cuda::conv_i8_packed_weight_desc(attrs, weight.desc());
            if (d.rank == 0) {
                return Status::unsupported;
            }
            out = d;
            return Status::ok;
        }
#endif
        return Status::unsupported;
    }

    switch (attrs.algorithm) {
    case ConvAlgorithm::Depthwise:
        // The raw weight is the depthwise form; a blob would steer compute()
        // back to the grouped GEMM and cost a pack the call cannot use.
        return Status::unsupported;

    case ConvAlgorithm::Winograd: {
        const bool dq = attrs.winograd_dynamic_quant;
        const DataType wdt = weight.data_type();
        const bool fp_w = wdt == DataType::f32 || wdt == DataType::f16;
        // The fp route transforms an fp filter; the dynamic route dequantizes
        // an s8 one (or an fp one) and requantizes the transform.
        if (!(fp_w || (dq && wdt == DataType::s8))) {
            return Status::unsupported;
        }
        // The dynamic route is F(2,3) only: F(4,3)'s wider output transform
        // leaves per-position quantization noise around 6% relative L1, and
        // the order's extra multiply saving does not repay that. A pinned
        // F(4,3) is refused; Recommend resolves to F(2,3) below.
        if (dq && attrs.winograd_order == WinogradOrder::F43) {
            return Status::invalid_argument;
        }
        if (attrs.kernel_size[0] != 3 || attrs.kernel_size[1] != 3 || attrs.stride[0] != 1 ||
            attrs.stride[1] != 1 || attrs.dilation[0] < 1 || attrs.dilation[1] < 1) {
            return Status::invalid_argument;
        }
        const bool oihw = is_oihw_weight(weight.layout());
        const int64_t ICG = oihw ? weight.shape(1) : weight.shape(2);
        const int64_t OC = oihw ? weight.shape(0) : weight.shape(3);
        const int64_t G = attrs.groups;
        if (G < 1 || OC % G != 0 || ICG <= 0) {
            return Status::invalid_argument;
        }
        const int64_t OCG = OC / G;

        // The dynamic route is F(2,3) only (see above): Recommend resolves to
        // F(2,3) and a pinned F(4,3) was refused already.
        backend::cpu::WinoOrder order = backend::cpu::WinoOrder::F23;
        if (!dq && attrs.winograd_order == WinogradOrder::F43) {
            order = backend::cpu::WinoOrder::F43;
        } else if (!dq && attrs.winograd_order == WinogradOrder::Recommend) {
            // The order is chosen once, here, and baked into U's leading
            // dimension; compute() reads it back, so the two cannot disagree.
            // The plane that matters is a phase's decimated subgrid (see
            // winograd_applicable), so a dilated conv is priced on IH/d.
            //
            // An extent that is not known at prepack time is -1 (the shape
            // inference convention), and so is an absent activation. The order
            // needs both halves of the plane, so either one being unknown picks
            // the safe F(2,3), whose blob a later compute can still use.
            const int64_t dil_h = std::max<int64_t>(attrs.dilation[0], 1);
            const int64_t dil_w = std::max<int64_t>(attrs.dilation[1], 1);
            const bool has_plane = activation && activation->rank == 4;
            const int64_t oh =
                (has_plane && activation->dims[1] >= 0) ? activation->dims[1] / dil_h : -1;
            const int64_t ow =
                (has_plane && activation->dims[2] >= 0) ? activation->dims[2] / dil_w : -1;
            const int team = std::max(ctx.cpu.thread_slot_count(), 1);
            order = backend::cpu::wino_pick_order(wdt, ICG, OCG, oh, ow, team);
        }

        const backend::cpu::WinoU ug = dq ?
            backend::cpu::wino_u_i8(ICG, OCG, G, order) :
            backend::cpu::wino_u(ICG, OCG, G, wdt, order);
        if (ug.total <= 0) {
            return Status::unsupported;
        }
        const DataType udt = dq ? DataType::s8 : wdt;
        const int64_t u_shape[] = {ug.pos, ug.nb, ug.jbg, ug.ldd};
        TensorDesc d;
        d.rank = 4;
        d.dims = std::span<const int64_t>(u_shape, 4);
        d.dtype = udt;
        d.layout = TensorLayout::PackedWinoWeightLast;
        d.row_stride_elems = ug.ldd;
        out = d;
        return Status::ok;
    }

    case ConvAlgorithm::ImplicitGemm: {
        // The tiny weight — a square 3x3/5x5/7x7 over at most four channels —
        // is a route of its own. On NEON the direct plane kernel convolves the
        // raw weight in place, so a blob would only steer compute() off it; on
        // an SME machine the same geometry runs the GEMM and still packs. The
        // int8 twin answers the same way.
        const int64_t ks = attrs.kernel_size[0];
        const bool oihw = is_oihw_weight(weight.layout());
        const int64_t w_oc = oihw ? weight.shape(0) : weight.shape(3);
        const int64_t w_icg = oihw ? weight.shape(1) : weight.shape(2);
        // Any fp epilogue rides the row pass after the direct kernel; only the
        // quantized round trip / clip stages are outside the fp stem contract.
        const bool ep_ok =
            attrs.epilogue.quant == EpilogueQuantType::None &&
            attrs.epilogue.qdq_scale <= 0.0f;
#if defined(NNOPS_ARCH_AARCH64)
        // The native f16 arm carries an 8-channel tail; f32 and the staged f16
        // path still write 16-channel blocks.
        const bool oc_ok =
            (weight.data_type() == DataType::f16) ? (w_oc >= 16 && w_oc % 8 == 0)
                                                  : (w_oc % 16 == 0);
#else
        const bool oc_ok = w_oc % 16 == 0;
#endif
        // The tiny direct stem kernel reads the raw HWIO filter; an OIHW source
        // takes the panel route and packs a blob.
        const bool stem_geo =
            !oihw && is_channel_last_weight(weight.layout()) && attrs.groups == 1 &&
            (weight.data_type() == DataType::f32 || weight.data_type() == DataType::f16) &&
            w_icg <= 4 && oc_ok && ks == attrs.kernel_size[1] &&
            ks >= 3 && ks <= 7 && (ks & 1) && !attrs.add_to && ep_ok;
        const bool i8_stem_geo = !oihw && backend::cpu::conv_i8_stem_geometry(attrs, weight);

        const TensorDesc d = backend::cpu::conv_packed_weight_desc(attrs, weight.desc());
        if (d.rank == 0) {
            return Status::unsupported;
        }
        if ((stem_geo || i8_stem_geo) && d.layout != TensorLayout::PackedHWIOSme) {
            return Status::unsupported;
        }
        out = d;
        return Status::ok;
    }
    }
    return Status::unsupported;
}

Status conv2d_prepack_weight(const Conv2DAttributes& attrs, const TensorView& weight, TensorView& dst,
                      const ComputeContext& ctx)
{
    if (weight.rank() != 4 || !is_raw_conv_weight(weight.layout()) || dst.is_empty()) {
        return Status::invalid_argument;
    }
    if (attrs.winograd_dynamic_quant && attrs.algorithm != ConvAlgorithm::Winograd) {
        return Status::invalid_argument;
    }

    // The GEMM and CUDA blobs hold the panels only: compute() reads the scales
    // and zero points back off the destination view, so the caller's buffer must
    // carry the source weight's QuantParams (the contract matmul_prepack_weight
    // documents). Without it the epilogue dequantizes with scale 1 and the call
    // is silently wrong. Winograd's s8 U embeds its own per-(position, oc)
    // scales, so that route is exempt.
    if (is_quantized_conv2d(weight.data_type()) && attrs.algorithm == ConvAlgorithm::ImplicitGemm) {
        const QuantParams& src = weight.quant_params();
        const QuantParams& qd = dst.quant_params();
        const bool carried = qd.granularity == src.granularity &&
                             qd.num_scales == src.num_scales && qd.scale == src.scale &&
                             qd.zero_point == src.zero_point &&
                             (src.scale_data == nullptr || qd.scale_data != nullptr) &&
                             (src.zero_point_data == nullptr || qd.zero_point_data != nullptr);
        if (!carried) {
            return Status::invalid_argument;
        }
    }

    if (ctx.backend != Backend::CPU) {
#if defined(NNOPS_HAS_CUDA)
        if (ctx.backend == Backend::CUDA && weight.data_type() == DataType::s8 &&
            attrs.algorithm != ConvAlgorithm::Winograd &&
            attrs.algorithm != ConvAlgorithm::Depthwise) {
            const TensorDesc d = backend::cuda::conv_i8_packed_weight_desc(attrs, weight.desc());
            if (d.rank == 0) {
                return Status::unsupported;
            }
            if (dst.layout() != d.layout || dst.rank() != d.rank ||
                dst.shape(0) != d.dims[0] || dst.shape(1) != d.dims[1]) {
                return Status::invalid_argument;
            }
            return backend::cuda::conv_i8_packed_weight_pack(attrs, weight, dst, ctx);
        }
#endif
        return Status::unsupported;
    }

    switch (attrs.algorithm) {
    case ConvAlgorithm::Depthwise:
        return Status::unsupported;

    case ConvAlgorithm::Winograd: {
        const int64_t pos = dst.rank() > 0 ? dst.shape(0) : 0;
        if (dst.rank() != 4 || (pos != 16 && pos != 36)) {
            return Status::invalid_argument;
        }
        const auto order = pos == 16 ? backend::cpu::WinoOrder::F23
                                     : backend::cpu::WinoOrder::F43;
        const bool oihw = is_oihw_weight(weight.layout());
        const int64_t ICG = oihw ? weight.shape(1) : weight.shape(2);
        const int64_t OC = oihw ? weight.shape(0) : weight.shape(3);
        const int64_t G = attrs.groups;
        if (G < 1 || OC % G != 0 || ICG <= 0) {
            return Status::invalid_argument;
        }
        const int64_t OCG = OC / G;

        if (attrs.winograd_dynamic_quant) {
            // The s8 blob: the transform-domain weight requantized per
            // (position, output channel), panels and scales together. F(2,3)
            // only — a 36-position destination is not this route.
            if (dst.data_type() != DataType::s8 || order != backend::cpu::WinoOrder::F23) {
                return Status::invalid_argument;
            }
            const backend::cpu::WinoU ug = backend::cpu::wino_u_i8(ICG, OCG, G, order);
            if (ug.total <= 0) {
                return Status::unsupported;
            }
            if (dst.shape(0) != ug.pos || dst.shape(1) != ug.nb || dst.shape(2) != ug.jbg ||
                dst.shape(3) != ug.ldd || dst.pitch() != ug.ldd) {
                return Status::invalid_argument;
            }
            if (dst.storage_bytes() < static_cast<size_t>(ug.total)) {
                return Status::invalid_argument;
            }
            return backend::cpu::wino_pack_weight_i8(weight, dst, ug, ICG, OCG, G, ctx);
        }

        const backend::cpu::WinoU ug =
            backend::cpu::wino_u(ICG, OCG, G, weight.data_type(), order);
        if (ug.total <= 0) {
            return Status::unsupported;
        }
        const int64_t elem_size = static_cast<int64_t>(data_type_size(weight.data_type()));
        if (dst.shape(0) != ug.pos || dst.shape(1) != ug.nb || dst.shape(2) != ug.jbg ||
            dst.shape(3) != ug.ldd || dst.pitch() != ug.ldd * elem_size) {
            return Status::invalid_argument;
        }
        if (dst.storage_bytes() < static_cast<size_t>(ug.total) * static_cast<size_t>(elem_size)) {
            return Status::invalid_argument;
        }
        // The oc axis is padded to whole panels; only those columns and the
        // slot-alignment tail need zeroing — the transform writes every live
        // cell.
        if (weight.data_type() == DataType::f32) {
            wino_zero_padding<float>(dst, ug, OCG, G);
            wino_pack_weight_hwio<float>(weight, dst, ug, ICG, OCG, G, ctx);
        } else {
            NNOPS_ASSERT(weight.data_type() == DataType::f16);
            wino_zero_padding<backend::cpu::half>(dst, ug, OCG, G);
            wino_pack_weight_hwio<backend::cpu::half>(weight, dst, ug, ICG, OCG, G, ctx);
        }
        return Status::ok;
    }

    case ConvAlgorithm::ImplicitGemm: {
        const TensorDesc d = backend::cpu::conv_packed_weight_desc(attrs, weight.desc());
        if (d.rank == 0) {
            return Status::unsupported;
        }
        if (dst.layout() != d.layout || dst.rank() != d.rank || dst.shape(0) != d.dims[0] ||
            dst.shape(1) != d.dims[1]) {
            return Status::invalid_argument;
        }
        backend::cpu::conv_packed_weight_pack(attrs, weight, dst, ctx);
        return Status::ok;
    }
    }
    return Status::unsupported;
}

} // namespace nnops
