/// @file test_conv2d.cpp
/// @brief Conv2D tests (CPU and CUDA) on NHWC activations.
///
/// Activations are NHWC and the weight HWIO (TensorFlow's [KH][KW][IC/G][OC]
/// filter), floating point (f32/f16) and quantized. The CPU reference
/// (reference/conv2d_ref) implements OIHW itself, independent of the kernel's
/// order, so every CPU case compares values that were written through a
/// different layout; the conversion between them is only plumbing, and a case
/// that fails is a kernel bug. The CUDA cases at the end of the file compare
/// against the CPU route.
///
/// Contracts the CPU cases pin beyond "matches the reference":
/// - A prepacked filter is invisible. conv2d_prepack_weight is query then
///   fill: an empty output view describes the buffer, the caller owns and
///   sizes it, and the packed run must agree with the raw one byte for byte —
///   otherwise "should I prepack?" would be a numerical decision.
/// - Threaded runs are bit-identical to serial: the chunks are disjoint tiles,
///   and the quantized route's int32 accumulation is associative.
/// - An integer destination matches bit for bit, including the requant and the
///   integer bias; an fp destination is compared with a small relative
///   tolerance, except in the prepacked-filter cases, which already demand bit
///   equality. The quantized prepack carries the per-channel sums the
///   compensation terms read, so each live term gets a case of its own.
/// - Winograd's U is the GEMM's B panels, not U[16][OC][IC/G], and its leading
///   dimension carries the transform order.

#include "nnops/ops/conv2d.hpp"

#include <limits>
#include "nnops/core/compute_context.hpp"
#include "nnops/detail/half.hpp"
#include "backend/cpu/conv/conv2d_implicit_gemm.h"
#include "backend/cpu/conv/conv2d_winograd.h"
#include "backend/cpu/aarch64/sme/mma_sme.hpp"      // available_sme — the SME blob test
#include "backend/cpu/matmul/matmul_helper.h"   // NR_MAX_F32 — the U's panel width
#include "detail/bench_knobs.hpp"               // disable_sme — packed vs raw is one engine
#include "common/cpu_pool.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"
#include "common/channel_last.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_test_helper.hpp"

using namespace nnops;
using nnops::backend::cpu::half;
using nnops::backend::cpu::float_to_half;
using nnops::backend::cpu::half_to_float;

namespace nnops::backend::cpu::reference {
void conv2d_ref(const Conv2DAttributes& attrs, TensorView& output,
                std::span<const TensorView> inputs,
                const ComputeContext& ctx);
void conv2d_int8_ref(const Conv2DAttributes& attrs, TensorView& output,
                     std::span<const TensorView> inputs,
                     const ComputeContext& ctx);
}

namespace {

// ---- type / layout plumbing ---------------------------------------------

template <class T> struct dtype_tag;
template <> struct dtype_tag<float>   { static constexpr DataType value = DataType::f32; };
template <> struct dtype_tag<half>    { static constexpr DataType value = DataType::f16; };
template <> struct dtype_tag<int8_t>  { static constexpr DataType value = DataType::s8; };
template <> struct dtype_tag<uint8_t> { static constexpr DataType value = DataType::u8; };

inline float as_float(float v)   { return v; }
inline float as_float(half v)    { return half_to_float(v); }
inline float as_float(int8_t v)  { return static_cast<float>(v); }
inline float as_float(uint8_t v) { return static_cast<float>(v); }

inline size_t elem_size(DataType dt) { return static_cast<size_t>(data_type_size(dt)); }

inline QuantParams per_tensor(float scale, int32_t zp) {
    QuantParams qp;
    qp.granularity = QuantGranularity::PerTensor;
    qp.scale = scale;
    qp.zero_point = zp;
    return qp;
}

inline QuantParams per_channel(const float* scale, const int32_t* zp, int64_t n) {
    QuantParams qp;
    qp.granularity = QuantGranularity::PerChannel;
    qp.scale_data = scale;
    qp.zero_point_data = zp;
    qp.num_scales = n;
    return qp;
}

/// float → s8/u8 storage, with the arithmetic the quantizers use.
int32_t quant_int(float x, float inv_scale, int32_t zp, bool u8) {
    const int32_t qmin = u8 ? 0 : -128;
    const int32_t qmax = u8 ? 255 : 127;
    int32_t q = static_cast<int32_t>(std::nearbyintf(x * inv_scale)) + zp;
    return std::min(std::max(q, qmin), qmax);
}

/// Minimal fixed-size thread pool (the test_conv2d pattern) exposing a
/// CpuBackend.
using nnops::test::SimplePool;

// ============================================================
// Floating-point cases
// ============================================================

struct FpCase {
    std::array<int64_t, 4> ishape;  ///< N, IC, IH, IW
    int64_t oc, kh, kw, sh, sw, ph, pw, dh, dw, groups;
    bool bias;
    /// Pinned Winograd order (2 or 4); 0 lets the policy choose. Pinning keeps an
    /// end-to-end case on the order it is meant to cover instead of following
    /// the policy's thresholds.
    int64_t wino_order = 0;
    /// Conv2DAttributes::AutoPad, as the enum's integer. The padding fields are
    /// still the resolved leading pads, because the reference only speaks
    /// explicit padding; the kernel resolves the same numbers from the plane.
    int64_t auto_pad = 0;
};

struct FpResult {
    float worst = 0.0f;   ///< max |got − ref| / (1 + |ref|)
    int64_t idx = -1;     ///< where it happened
    float got = 0.0f, want = 0.0f;
};

/// Output descriptor as the one-element vector the call sites index.
static std::vector<TensorDesc> conv_out_desc(const Conv2DAttributes& attrs,
                                             std::span<const TensorDesc> d)
{
    TensorDesc o;
    if (!is_ok(conv2d_output_desc(attrs, d, o))) {
        return {};
    }
    return {o};
}

/// The fixed-arity call with an optional trailing bias.
static Status conv_run(const Conv2DAttributes& attrs, TensorView& out,
                       std::span<const TensorView> in, const ComputeContext& ctx = {})
{
    return conv2d(attrs, out, in[0], in[1], in.size() > 2 ? in[2] : TensorView{}, ctx);
}

/// The class contract's query-or-fill, per call: an empty outputs[0] receives
/// the descriptor view (no data), a populated one receives the packed data.
static void prepack_into(const Conv2DAttributes& attrs, std::span<const TensorView> in,
                         std::span<TensorView> out, const ComputeContext& ctx = {})
{
    if (in.empty() || out.empty()) {
        return;
    }
    if (out[0].is_empty()) {
        std::optional<TensorDesc> act;
        if (in.size() > 1) {
            act = in[1].desc();
        }
        TensorDesc d;
        if (!is_ok(conv2d_prepack_weight_desc(attrs, in[0], act, ctx, d))) {
            return;
        }
        std::vector<int64_t> shape(d.dims.begin(), d.dims.begin() + d.rank);
        const int64_t unit = static_cast<int64_t>(data_type_stride_unit(d.dtype));
        out[0] = TensorView(shape, d.dtype, nullptr, d.row_stride_elems * unit, d.layout,
                            in[0].quant_params());
        return;
    }
    NNOPS_EXPECT_TRUE(is_ok(conv2d_prepack_weight(attrs, in[0], out[0], ctx)));
}

/// Prepack @p w through the op's query-then-fill contract; @p blob must outlive
/// the returned view, which keeps the source filter's quantization parameters —
/// a packed quantized filter is only half the operand.
template <class T>
// @p act is the activation descriptor a Recommend prepack weighs the plane with;
// without it Recommend takes the safe order, F(2,3).
TensorView prepack_filter(const TensorView& w, const Conv2DAttributes& attrs,
                          std::vector<T>& blob,
                          const TensorView* act = nullptr)
{
    TensorView q;
    // Inputs[1] only exists when the caller supplied an activation; building
    // the pair unconditionally would dereference a null pointer for the plain
    // weight-only prepack.
    TensorView wq[2];
    wq[0] = w;
    if (act != nullptr) {
        wq[1] = *act;
    }
    const std::span<const TensorView> wq_span =
        act != nullptr ? std::span<const TensorView>(wq, 2) : std::span<const TensorView>(wq, 1);
    TensorView oq[] = {q};
    prepack_into(attrs, wq_span, oq);
    q = oq[0];
    // The query view has no data pointer; rank is what says a packed form exists.
    NNOPS_EXPECT_TRUE(q.rank() > 0);

    blob.assign(q.storage_bytes() / sizeof(T), T{});
    TensorView v(q.shape_span(), q.data_type(), blob.data(), q.pitch(), q.layout(),
                 q.quant_params());
    TensorView wf[2];
    wf[0] = w;
    if (act != nullptr) {
        wf[1] = *act;
    }
    TensorView of[] = {v};
    prepack_into(attrs, act != nullptr ? std::span<const TensorView>(wf, 2)
                                       : std::span<const TensorView>(wf, 1),
                 of);
    return v;
}

/// Run one case through the CPU route and the OIHW reference on the same values,
/// and report the worst scaled deviation of the output. @p ep / @p add_to extend
/// the case to the epilogue paths, the residual permuted into each side's own
/// order; @p packed_filter additionally requires the run on the raw HWIO filter
/// to come out byte-identical.
FpResult run_fp_case(const FpCase& c, DataType dt,
                     EpilogueActivateType ep = EpilogueActivateType::None,
                     bool add_to = false, uint64_t seed = 900,
                     ConvAlgorithm alg = ConvAlgorithm::ImplicitGemm,
                     bool packed_filter = false,
                     bool pre_act = false,
                     bool allow_sme = false,
                     float min_clip = -std::numeric_limits<float>::infinity(),
                     float max_clip = std::numeric_limits<float>::infinity(),
                     bool prepack_auto = false)
{
    const int64_t N = c.ishape[0], IC = c.ishape[1];
    const int64_t IH = c.ishape[2], IW = c.ishape[3];
    const int64_t ICG = IC / c.groups;
    const int64_t ish[] = {N, IC, IH, IW};                  // NCHW: the reference
    const int64_t ish_cl[] = {N, IH, IW, IC};               // NHWC: the kernel
    const int64_t wsh[] = {c.oc, ICG, c.kh, c.kw};          // OIHW: the reference
    const int64_t wsh_cl[] = {c.kh, c.kw, ICG, c.oc};       // HWIO: the kernel
    const int64_t bsh[] = {c.oc};

    auto [in32v, in32] = test::make_random_tensor(std::span<const int64_t>(ish, 4),
                                                  -1.0f, 1.0f, seed);
    auto [w32v, w32]   = test::make_random_tensor(std::span<const int64_t>(wsh, 4),
                                                  -1.0f, 1.0f, seed + 1);
    std::vector<float> b32v;
    if (c.bias) {
        b32v.resize(static_cast<size_t>(c.oc));
        test::XorShift128 rng(seed + 2);
        rng.fill_float(b32v.data(), c.oc, -1.0f, 1.0f);
    }

    Conv2DAttributes attrs;
    attrs.kernel_size = {c.kh, c.kw};
    attrs.stride      = {c.sh, c.sw};
    attrs.dilation    = {c.dh, c.dw};
    attrs.padding     = {c.ph, c.pw};
    attrs.auto_pad    = static_cast<Conv2DAttributes::AutoPad>(c.auto_pad);
    attrs.groups      = c.groups;
    attrs.epilogue.type = ep;
    attrs.epilogue.min_clip = min_clip;
    attrs.epilogue.max_clip = max_clip;
    attrs.add_to      = add_to;
    attrs.residual_pre_activation = pre_act;
    attrs.algorithm   = alg;
    attrs.winograd_order = static_cast<WinogradOrder>(c.wino_order);


    std::vector<TensorView> ref_ins = {in32, w32};
    {
        // Shape inference speaks channel-last whatever the storage, so the query
        // uses the NHWC dims while the reference keeps the dense tensors.
        TensorDesc in_for_shape = in32.desc();
        in_for_shape.dims = std::span<const int64_t>(ish_cl, 4);
        in_for_shape.layout = TensorLayout::NHWC;
        std::vector<TensorDesc> d = {in_for_shape, w32.desc()};
        if (c.bias) {
            TensorView bv(bsh, DataType::f32, b32v.data());
            ref_ins.push_back(bv);
            d.push_back(bv.desc());
        }
        auto od = conv_out_desc(attrs, d);
        // Channel-last output dims: [N, OH, OW, OC].
        const int64_t OH = od[0].dims[1], OW = od[0].dims[2], OC = od[0].dims[3];
        const int64_t out_n = N * OC * OH * OW;
        // The reference reads and writes dense [N, OC, OH, OW].
        const int64_t ref_dims[] = {N, OC, OH, OW};
        TensorDesc ref_desc;
        ref_desc.rank = 4;
        ref_desc.dims = std::span<const int64_t>(ref_dims, 4);
        ref_desc.dtype = DataType::f32;
        ref_desc.layout = TensorLayout::Dense;

        std::vector<float> res_channel_first;
        if (add_to) {
            res_channel_first.resize(static_cast<size_t>(out_n));
            test::XorShift128 rng(seed + 3);
            rng.fill_float(res_channel_first.data(), out_n, -0.5f, 0.5f);
        }

        std::vector<float> ref_buf(static_cast<size_t>(out_n));
        for (int64_t i = 0; i < out_n; ++i) {
            ref_buf[static_cast<size_t>(i)] = add_to ? res_channel_first[static_cast<size_t>(i)] : 0.0f;
        }
        auto ref_out = test::make_channel_first(ref_desc, ref_buf.data());
        nnops::backend::cpu::reference::conv2d_ref(attrs, ref_out, ref_ins, {});

        auto in_cl = test::channel_first_to_channel_last<float>(in32v, N, IC, IH, IW);
        auto w_cl  = test::oihw_to_hwio<float>(w32v, c.oc, ICG, c.kh, c.kw);
        const std::vector<float> res_cl = add_to
            ? test::channel_first_to_channel_last<float>(res_channel_first, N, OC, OH, OW) : std::vector<float>{};

        auto check = [&](auto tag) -> FpResult {
            // The packed/raw pair is compared bit for bit, so both arms must
            // run the same engine: pin the planned route for that comparison.
            const bool pin_sme_off =
                packed_filter && !allow_sme && alg != ConvAlgorithm::Winograd;
            const int sme_prev =
                pin_sme_off ? nnops::detail::disable_sme.exchange(1, std::memory_order_relaxed) : 0;
            struct SmeRestore {
                bool active;
                int prev;
                ~SmeRestore()
                {
                    if (active) {
                        nnops::detail::disable_sme.store(prev, std::memory_order_relaxed);
                    }
                }
            } sme_restore{pin_sme_off, sme_prev};

            using T = decltype(tag);
            constexpr DataType dtt = dtype_tag<T>::value;
            auto to_T = [](float v) -> T {
                if constexpr (std::is_same_v<T, float>) { return v; }
                else { return float_to_half(v); }
            };

            std::vector<T> in_buf(in_cl.size()), w_buf(w_cl.size());
            for (size_t i = 0; i < in_buf.size(); ++i) { in_buf[i] = to_T(in_cl[i]); }
            for (size_t i = 0; i < w_buf.size(); ++i) { w_buf[i] = to_T(w_cl[i]); }

            TensorView in_v(std::span<const int64_t>(ish_cl, 4), dtt, in_buf.data(),
                            TensorLayout::NHWC);
            TensorView w_v(std::span<const int64_t>(wsh_cl, 4), dtt, w_buf.data(),
                           TensorLayout::HWIO);

            // Winograd consumes a prepacked U; the im2col route can take its
            // own panels the same way.
            std::vector<T> u_buf;
            TensorView u_v;
            if (alg == ConvAlgorithm::Winograd || packed_filter || prepack_auto) {
                // Only a Recommend prepack is told the plane: a pinned order must not
                // start depending on the policy.
                u_v = prepack_filter<T>(w_v, attrs, u_buf, prepack_auto ? &in_v : nullptr);
                // The wide fp cases are the ones the SME prepack serves; the
                // narrow ones stay on PackedHWIO.
                if (allow_sme && packed_filter && alg != ConvAlgorithm::Winograd) {
                    NNOPS_EXPECT_EQ(u_v.layout(), TensorLayout::PackedHWIOSme);
                }
            }

            std::vector<TensorView> ins = {in_v};
            ins.push_back((alg == ConvAlgorithm::Winograd || packed_filter || prepack_auto) ? u_v
                                                                                           : w_v);
            std::vector<T> b_buf;
            if (c.bias) {
                b_buf.resize(static_cast<size_t>(c.oc));
                for (int64_t i = 0; i < c.oc; ++i) { b_buf[i] = to_T(b32v[i]); }
                TensorView b_v(bsh, dtt, b_buf.data());
                ins.push_back(b_v);
            }

            std::vector<T> out_buf(static_cast<size_t>(out_n));
            for (int64_t i = 0; i < out_n; ++i) {
                out_buf[static_cast<size_t>(i)] = to_T(
                    add_to ? res_cl[static_cast<size_t>(i)] : 0.0f);
            }
            const int64_t osh[] = {N, OH, OW, OC};
            TensorView out_v(std::span<const int64_t>(osh, 4), dtt, out_buf.data(),
                             TensorLayout::NHWC);
            const std::vector<T> out_seed = out_buf;
            conv_run(attrs, out_v, ins, {});

            if (packed_filter && !allow_sme && alg != ConvAlgorithm::Winograd &&
                !prepack_auto) {
                std::vector<T> raw_buf = out_seed;
                TensorView raw_v(std::span<const int64_t>(osh, 4), dtt,
                                 raw_buf.data(), TensorLayout::NHWC);
                std::vector<TensorView> raw_ins = ins;
                raw_ins[1] = w_v;
                conv_run(attrs, raw_v, raw_ins, {});
                NNOPS_EXPECT_TRUE(std::memcmp(out_buf.data(), raw_buf.data(),
                                              static_cast<size_t>(out_n) * sizeof(T)) == 0);
            }

            const auto got = test::channel_last_to_channel_first<T>(out_buf, N, OC, OH, OW);
            FpResult r;
            for (int64_t i = 0; i < out_n; ++i) {
                const float a = as_float(got[static_cast<size_t>(i)]);
                const float b = ref_buf[static_cast<size_t>(i)];
                const float rel = std::abs(a - b) / (1.0f + std::abs(b));
                if (rel > r.worst) { r.worst = rel; r.idx = i; r.got = a; r.want = b; }
            }
            return r;
        };

        return (dt == DataType::f32) ? check(float{}) : check(half{});
    }
}

/// Throw when the worst scaled deviation exceeds @p tol.
void expect_fp_close(const FpCase& c, DataType dt, float tol,
                     EpilogueActivateType ep = EpilogueActivateType::None,
                     bool add_to = false, uint64_t seed = 900, int idx = -1,
                     ConvAlgorithm alg = ConvAlgorithm::ImplicitGemm,
                     bool packed_filter = false, bool pre_act = false,
                     bool allow_sme = false,
                     float min_clip = -std::numeric_limits<float>::infinity(),
                     float max_clip = std::numeric_limits<float>::infinity())
{
    const FpResult r = run_fp_case(c, dt, ep, add_to, seed, alg, packed_filter,
                                   pre_act, allow_sme, min_clip, max_clip);
    if (r.worst > tol) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "conv2d vs reference (case %d): |got %.6g - ref %.6g| / (1+|ref|) "
                      "= %.3g at elem %lld (tol %.3g)",
                      idx, double(r.got), double(r.want), double(r.worst),
                      static_cast<long long>(r.idx), double(tol));
        throw std::runtime_error(msg);
    }
}

}  // namespace

// ============================================================
// Hand-verified geometry
// ============================================================

NNOPS_TEST(conv2d_fp_hand_exact) {
    // [N=1, H=4, W=4, C=1] all-ones, 3x3 kernel all-0.5, stride 1, pad 0,
    // bias 0.5: each of the 2x2 outputs is 9 · 1 · 0.5 + 0.5 = 5.0, in HWIO as
    // in OIHW.
    const int64_t ishape[] = {1, 4, 4, 1};
    const int64_t wshape[] = {3, 3, 1, 1};
    const int64_t bshape[] = {1};

    std::vector<float> in_buf(16, 1.0f);   // NHWC [1][4][4][1]
    std::vector<float> w_buf(9, 0.5f);     // HWIO [3][3][1][1]
    std::vector<float> b_buf = {0.5f};

    TensorView input(ishape, DataType::f32, in_buf.data(), TensorLayout::NHWC);
    TensorView weight(wshape, DataType::f32, w_buf.data(), TensorLayout::HWIO);
    TensorView bias(bshape, DataType::f32, b_buf.data());

    Conv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.stride      = {1, 1};
    attrs.padding     = {0, 0};

    const TensorDesc descs[] = {input.desc(), weight.desc(), bias.desc()};
    auto outs = conv_out_desc(attrs, descs);
    NNOPS_EXPECT_EQ(outs[0].layout, TensorLayout::NHWC);
    // [N, OH, OW, OC]
    NNOPS_EXPECT_EQ(outs[0].dims[1], int64_t{2});
    NNOPS_EXPECT_EQ(outs[0].dims[2], int64_t{2});
    NNOPS_EXPECT_EQ(outs[0].dims[3], int64_t{1});

    std::vector<float> out_buf(static_cast<size_t>(outs[0].numel()), 0.0f);
    auto out = test::make_channel_first(outs[0], out_buf.data());
    const TensorView ins[] = {input, weight, bias};
    NNOPS_EXPECT_TRUE(is_ok(conv_run(attrs, out, ins)));

    for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_NEAR(out_buf[static_cast<size_t>(i)], 5.0f, 1e-5f); }
}

/// The input is [N][H][W][C]: a read that assumes the channel is outermost shows
/// up immediately here.
NNOPS_TEST(conv2d_fp_channel_order) {
    // 1x1x2x2 NHWC input, 2 output channels, per-channel 1x1 filters that pick
    // one input channel each: out[oc=0] = 2·c0, out[oc=1] = 3·c1.
    const int64_t ishape[] = {1, 2, 2, 2};
    const int64_t wshape[] = {1, 1, 2, 2};   // HWIO [1][1][IC=2][OC=2]

    // pixel (h, w) = [c0, c1];  stored [h][w][c]
    std::vector<float> in_buf = {1.0f, 5.0f,    2.0f, 6.0f,
                                 3.0f, 7.0f,    4.0f, 8.0f};
    std::vector<float> w_buf  = {2.0f, 0.0f,    0.0f, 3.0f};

    TensorView input(ishape, DataType::f32, in_buf.data(), TensorLayout::NHWC);
    TensorView weight(wshape, DataType::f32, w_buf.data(), TensorLayout::HWIO);

    Conv2DAttributes attrs;   // 1x1 — the pointwise route
    const TensorDesc descs[] = {input.desc(), weight.desc()};
    auto outs = conv_out_desc(attrs, descs);

    std::vector<float> out_buf(static_cast<size_t>(outs[0].numel()), 0.0f);
    auto out = test::make_channel_first(outs[0], out_buf.data());
    const TensorView ins[] = {input, weight};
    NNOPS_EXPECT_TRUE(is_ok(conv_run(attrs, out, ins)));

    // out is [1][2][2][2] = [n][h][w][oc]
    const float want[] = {2.0f, 15.0f,   4.0f, 18.0f,
                          6.0f, 21.0f,   8.0f, 24.0f};
    for (int i = 0; i < 8; ++i) {
        NNOPS_EXPECT_NEAR(out_buf[static_cast<size_t>(i)], want[i], 1e-5f);
    }
}

// ============================================================
// Floating point vs the OIHW reference
// ============================================================

NNOPS_TEST(conv2d_fp_matches_ref) {
    struct Case { FpCase c; uint64_t seed; };
    const Case cases[] = {
        // ---- 3x3, the dominant shape --------------------------------------
        {{{1, 3, 16, 16},   8, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},  1},
        // stride 2 with an odd plane: the pixel tiles end on a partial m_block.
        {{{2, 4, 13, 15},   6, 3, 3, 2, 2, 1, 1, 1, 1, 1, false}, 2},
        // pad 2 on both axes.
        {{{1, 2, 12, 12},   4, 3, 3, 1, 1, 2, 2, 1, 1, 1, true},  3},
        // dilation 2.
        {{{1, 3, 18, 18},   6, 3, 3, 1, 1, 1, 1, 2, 2, 1, false}, 4},
        // groups 2 (oc_per_group 4, ic_per_group 2).
        {{{1, 4, 20, 20},   8, 3, 3, 1, 1, 1, 1, 1, 1, 2, true},  5},
        // groups == IC: ic_per_group 1, a rank-1 panel (kdim = 1 · 9).
        {{{1, 8, 14, 14},   8, 3, 3, 1, 1, 1, 1, 1, 1, 8, false}, 6},
        // IC 40 past icn_block 16 with a tail of 8: three ic blocks, the last on
        // the shorter panel stride, and icn_block < ic_per_group so the B pack
        // stages tap-major.
        {{{1, 40, 12, 12},  24, 3, 3, 1, 1, 1, 1, 1, 1, 1, true}, 7},
        // IC 48 = 3 × 16 exactly: no tail, three full blocks.
        {{{1, 48, 10, 10},  16, 3, 3, 1, 1, 1, 1, 1, 1, 1, false}, 8},
        // wide OC (600 > ocn_block 512): two balanced filter blocks, two panel sets.
        {{{1, 16, 14, 14},  600, 3, 3, 2, 2, 1, 1, 1, 1, 1, false}, 9},
        // OW 29 with m_block 24: the flat 435-pixel plane ends on a 3-pixel tail.
        {{{1, 8, 15, 29},   12, 3, 3, 1, 1, 1, 1, 1, 1, 1, true}, 10},

        // ---- other kernel areas -------------------------------------------
        // 5x5 (kdim 8 · 25 = 200).
        {{{1, 8, 18, 18},   16, 5, 5, 1, 1, 2, 2, 1, 1, 1, true},  11},
        // 5x5 stride 2 (a MobileNet downsample).
        {{{1, 4, 28, 28},   16, 5, 5, 2, 2, 1, 1, 1, 1, 1, false}, 12},
        // 7x7 stride 2 pad 3 (a ResNet stem); IC 3 is narrow enough to stay
        // whole, kdim 3 · 49 = 147.
        {{{1, 3, 32, 32},   16, 7, 7, 2, 2, 3, 3, 1, 1, 1, true},  13},
        // 9x9 at IC 2: the narrow rule still takes the whole group, kdim 162.
        {{{1, 2, 24, 24},   4, 9, 9, 1, 1, 4, 4, 1, 1, 1, false},  14},
        // non-square 3x5 with an asymmetric pad.
        {{{1, 3, 18, 22},   6, 3, 5, 1, 1, 1, 2, 1, 1, 1, false},  15},
        // 2x2 stride 2 with groups.
        {{{1, 4, 20, 20},   8, 2, 2, 2, 2, 1, 1, 1, 1, 2, false},  16},

        // ---- icn_block boundaries -----------------------------------------
        // IC 33 = 32 + 1: the trailing k block is one channel (kdim 9), so the
        // last panel uses the short slot_tail stride.
        {{{1, 33, 12, 12},  24, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},  26},
        // 5x5 over 16 channels: below kSmeIcMin, so the whole group is one K
        // block and the gather walks a 400-wide panel.
        {{{1, 16, 18, 18},  16, 5, 5, 1, 1, 2, 2, 1, 1, 1, false}, 27},
        // 7x7 over 40 channels: one full 32-channel block plus an 8-channel
        // tail, each of which is a whole tap-major panel set.
        {{{1, 40, 11, 11},  40, 7, 7, 1, 1, 3, 3, 1, 1, 1, true},  28},
        // 9x9 over 4 channels: karea > 49, and the whole group still fits the
        // narrow rule (4 · 81 > 256, so the ladder returns 1 and the 32 floor
        // caps at icg).
        {{{1, 4, 20, 20},    8, 9, 9, 1, 1, 4, 4, 1, 1, 1, false}, 29},
        // 11x11 is past every ladder rung; 3 channels stay whole and the gather
        // is 121 elements a pixel.
        {{{1, 3, 24, 24},    8, 11, 11, 1, 1, 5, 5, 1, 1, 1, false}, 30},

        // ---- the oc-block ladder ------------------------------------------
        // OC 200 is past kOcnSingleCap 192, so it balances into two blocks of
        // 100 rounded to the panel width, not 128 + 72.
        {{{1, 12, 16, 16}, 200, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},  44},
        // OC 40 is above the SME gate (32) but below a 64-wide ZA block: on an
        // SME host the tile rounds up to 64 and leaves the tail predicated off.
        {{{1, 8, 14, 14},   40, 3, 3, 1, 1, 1, 1, 1, 1, 1, false}, 45},
        // OC == the SME gate exactly.
        {{{1, 8, 14, 14},   32, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},  46},

        // ---- the tiny filter: a square K <= 7 over <= 4 channels --------
        // The MobileNetV2 stem, which also has no packed form to prepack.
        {{{1, 3, 32, 32},   32, 3, 3, 2, 2, 1, 1, 1, 1, 1, true},  60},
        // IC 1 with an odd plane: the last block is short and every tap is
        // bounds-checked.
        {{{1, 1, 17, 19},   16, 3, 3, 1, 1, 1, 1, 1, 1, 1, false}, 61},
        // IC 4, no padding, dilation on one axis only, 3 vectors of channels.
        {{{1, 4, 11, 13},   48, 3, 3, 1, 1, 0, 0, 2, 1, 1, true},  62},
        // The ResNet stem: a 7x7 at stride 2, where the gather it skips is 49
        // elements a pixel.
        {{{1, 3, 32, 32},   64, 7, 7, 2, 2, 3, 3, 1, 1, 1, true},  63},
        // A 5x5 with padding on one axis only, and a short last pixel block.
        {{{1, 2, 15, 18},   16, 5, 5, 1, 1, 2, 1, 1, 1, 1, false}, 64},

        // ---- 1x1 pointwise (A read from the input row) ---------------------
        // IC 128 = the whole group in one K pass, direct-A read.
        {{{1, 128, 8, 8},   192, 1, 1, 1, 1, 0, 0, 1, 1, 1, true}, 17},
        // IC 512 at unit stride: K is the whole group, one pass.
        {{{1, 512, 5, 5},   64, 1, 1, 1, 1, 0, 0, 1, 1, 1, false}, 18},
        // groups 2 at icg 64 with a batch dimension.
        {{{2, 128, 7, 7},   64, 1, 1, 1, 1, 0, 0, 1, 1, 2, false}, 19},
        // OW 5 < m_block 24: a single partial pixel tile.
        {{{1, 32, 4, 5},    12, 1, 1, 1, 1, 0, 0, 1, 1, 1, true},  20},
        // A 1x1 with a kernel-size-1 attribute but a pitched (non-pointwise)
        // geometry is not reachable here — stride 2 keeps it on the gather.
        {{{1, 32, 12, 12},  16, 1, 1, 2, 2, 0, 0, 1, 1, 1, false}, 21},

        // ---- full-size planes: the model runners' shapes ------------------
        // Here the grid runs out of pixel blocks, not filter blocks.
        {{{1, 64, 56, 56},  64, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},  22},
        {{{1, 64, 112, 112}, 64, 3, 3, 2, 2, 1, 1, 1, 1, 1, false}, 23},
        {{{1, 128, 28, 28}, 128, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},   24},
        {{{1, 64, 56, 56}, 256, 1, 1, 1, 1, 0, 0, 1, 1, 1, false},  25},
    };

    for (size_t i = 0; i < std::size(cases); ++i) {
        expect_fp_close(cases[i].c, DataType::f32, 2e-4f,
                        EpilogueActivateType::None, false, cases[i].seed,
                        static_cast<int>(i));
    }
}

NNOPS_TEST(conv2d_f16_matches_ref) {
    struct Case { FpCase c; uint64_t seed; };
    const Case cases[] = {
        {{{1, 3, 16, 16},  8, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},  31},
        {{{2, 4, 13, 15},  6, 3, 3, 2, 2, 1, 1, 1, 1, 1, false}, 32},
        // the staged-pack path (icn_block 16 < ic_per_group 40, with a tail).
        {{{1, 40, 12, 12}, 24, 3, 3, 1, 1, 1, 1, 1, 1, 1, true}, 33},
        // groups, and a 5x5.
        {{{1, 8, 20, 20},  16, 5, 5, 1, 1, 2, 2, 1, 1, 2, false}, 34},
        // 7x7 stem.
        {{{1, 3, 32, 32},  16, 7, 7, 2, 2, 3, 3, 1, 1, 1, true},  35},
        // 1x1 pointwise, K = 128 in one pass.
        {{{1, 128, 8, 8},  32, 1, 1, 1, 1, 0, 0, 1, 1, 1, true},  36},
        // 1x1 at IC 512: one K pass, as in the f32 list.
        {{{1, 512, 5, 5},  64, 1, 1, 1, 1, 0, 0, 1, 1, 1, false}, 37},
        // a partial pixel tile.
        {{{1, 32, 4, 5},   12, 1, 1, 1, 1, 0, 0, 1, 1, 1, true},  38},
        // ---- the tiny filter: a square K <= 7 over <= 4 channels --------
        {{{1, 3, 32, 32},  32, 3, 3, 2, 2, 1, 1, 1, 1, 1, true},  39},  // MobileNetV2 stem
        {{{1, 1, 17, 19},  16, 3, 3, 1, 1, 1, 1, 1, 1, 1, false}, 40},  // IC 1, odd plane
        {{{1, 4, 11, 13},  48, 3, 3, 1, 1, 0, 0, 2, 1, 1, true},  41},  // IC 4, no pad, dilation
        {{{1, 3, 32, 32},  64, 7, 7, 2, 2, 3, 3, 1, 1, 1, true},  42},  // the ResNet stem
        {{{1, 2, 15, 18},  16, 5, 5, 1, 1, 2, 1, 1, 1, 1, false}, 43},  // 5x5, pad one axis
        // icn_block boundaries at half precision: a one-channel k tail (33 =
        // 32 + 1) and a whole-group 5x5.
        {{{1, 33, 10, 10}, 24, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},  47},
        {{{1, 16, 16, 16}, 16, 5, 5, 1, 1, 2, 2, 1, 1, 1, false}, 48},
        // multi-block OC, balanced the same way as the f32 route.
        {{{1, 12, 12, 12}, 200, 3, 3, 1, 1, 1, 1, 1, 1, 1, false}, 49},
    };

    for (size_t i = 0; i < std::size(cases); ++i) {
        expect_fp_close(cases[i].c, DataType::f16, nnops::test::kF16AccumTol,
                        EpilogueActivateType::None, false, cases[i].seed,
                        static_cast<int>(i));
    }
}

NNOPS_TEST(conv2d_tiny_filter_neon_route_matches_ref) {
    // The tiny filter is a NEON answer: an SME host hands the shape to the ZA
    // GEMM before the direct plane kernel is even considered, so pin SME off to
    // keep the kernel covered here. Both dtype arms are pinned: f32 runs the
    // widened lanes, f16 the native eight-channel ones (which is a different
    // accumulator type and a different error budget from the staged route), and
    // IC 4 / OC 16 / no-pad-dilated / one-axis-pad cover the block and pass
    // tails.
    const int prev = nnops::detail::disable_sme.exchange(1, std::memory_order_relaxed);
    struct SmeRestore {
        int previous;
        ~SmeRestore() { nnops::detail::disable_sme.store(previous, std::memory_order_relaxed); }
    } restore{prev};

    struct Case { FpCase c; uint64_t seed; };
    const Case cases[] = {
        {{{1, 3, 32, 32}, 32, 3, 3, 2, 2, 1, 1, 1, 1, 1, true},  71},  // MobileNetV2 stem
        {{{1, 1, 17, 19}, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, false}, 72},  // IC 1, odd plane
        {{{1, 4, 11, 13}, 48, 3, 3, 1, 1, 0, 0, 2, 1, 1, true},  73},  // no pad, dilation
        {{{1, 3, 32, 32}, 64, 7, 7, 2, 2, 3, 3, 1, 1, 1, true},  74},  // the ResNet stem
        {{{1, 2, 15, 18}, 16, 5, 5, 1, 1, 2, 1, 1, 1, 1, false}, 75},  // one-axis pad, OC 16
        {{{1, 4, 16, 16}, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},  76},  // 32 = one full pass
    };
    for (size_t i = 0; i < std::size(cases); ++i) {
        expect_fp_close(cases[i].c, DataType::f32, 2e-4f, EpilogueActivateType::None, false,
                        cases[i].seed, static_cast<int>(i), ConvAlgorithm::ImplicitGemm, false, false,
                        false);
        expect_fp_close(cases[i].c, DataType::f16, nnops::test::kF16AccumTol,
                        EpilogueActivateType::None, false, cases[i].seed,
                        static_cast<int>(i) + 100);
    }
    // The clamp folds into the half-lane store on the f16 arm; the seed is the
    // bias, which is also the arm's only f32 input.
    expect_fp_close(cases[5].c, DataType::f16, nnops::test::kF16AccumTol,
                    EpilogueActivateType::Relu6, false, 77, 200, ConvAlgorithm::ImplicitGemm, false,
                    false, false, 0.0f, 6.0f);
}

NNOPS_TEST(conv2d_fp_epilogues) {
    // The finish pass is per column here (a tile's rows are pixels).
    const FpCase c = {{1, 6, 11, 11}, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, true};

    const EpilogueActivateType eps[] = {
        EpilogueActivateType::None,      EpilogueActivateType::Relu,
        EpilogueActivateType::Relu6,     EpilogueActivateType::Gelu,
        EpilogueActivateType::Sigmoid,   EpilogueActivateType::Tanh,
        EpilogueActivateType::LeakyRelu, EpilogueActivateType::Silu,
        EpilogueActivateType::HardSwish, EpilogueActivateType::Elu,
    };
    for (size_t i = 0; i < std::size(eps); ++i) {
        expect_fp_close(c, DataType::f32, 2e-4f, eps[i], false, 400 + i,
                        static_cast<int>(i));
        expect_fp_close(c, DataType::f32, 2e-4f, eps[i], true, 500 + i,
                        static_cast<int>(i) + 100);
    }

    // The clamp folds into the MMA store, seeding the accumulator from the bias
    // (the per-column seed) or from zero — different instantiations, so cover
    // both, and the f16 route whose seed arrives as a converted half panel.
    expect_fp_close(c, DataType::f16, nnops::test::kF16AccumTol,
                    EpilogueActivateType::Relu6, false, 606);

    FpCase no_bias = c;
    no_bias.bias = false;
    expect_fp_close(no_bias, DataType::f32, 2e-4f, EpilogueActivateType::Relu, false, 600);
    expect_fp_close(no_bias, DataType::f32, 2e-4f, EpilogueActivateType::Relu6, false, 601);

    // add_to with neither a bias nor an activation: no seed at all, so the tile
    // must be left alone (not zeroed) before the MMA.
    expect_fp_close(no_bias, DataType::f32, 2e-4f, EpilogueActivateType::None, true, 602);
    // ... and with an activation but no bias the residual is added after it, so
    // the accumulator has to start empty even though the tile holds it.
    expect_fp_close(no_bias, DataType::f32, 2e-4f, EpilogueActivateType::Relu, true, 603);
    expect_fp_close(no_bias, DataType::f32, 2e-4f, EpilogueActivateType::Relu6, true, 604);
    expect_fp_close(no_bias, DataType::f16, nnops::test::kF16AccumTol,
                    EpilogueActivateType::Relu, true, 605);

    // The pre-activation order: the shortcut joins the sum the clamp and the
    // activation see, so the accumulator is seeded with it (with the bias) and
    // the epilogue runs as a pass. The residuals carry both signs, so the two
    // orders give different answers.
    expect_fp_close(no_bias, DataType::f32, 2e-4f, EpilogueActivateType::Relu,
                    true, 610, -1, ConvAlgorithm::ImplicitGemm, false, true);
    expect_fp_close(no_bias, DataType::f32, 2e-4f, EpilogueActivateType::Relu6,
                    true, 611, -1, ConvAlgorithm::ImplicitGemm, false, true);
    expect_fp_close(c, DataType::f32, 2e-4f, EpilogueActivateType::Relu,
                    true, 612, -1, ConvAlgorithm::ImplicitGemm, false, true);
    expect_fp_close(c, DataType::f32, 2e-4f, EpilogueActivateType::None,
                    true, 613, -1, ConvAlgorithm::ImplicitGemm, false, true);
    expect_fp_close(c, DataType::f16, nnops::test::kF16AccumTol,
                    EpilogueActivateType::Relu, true, 614, -1,
                    ConvAlgorithm::ImplicitGemm, false, true);
    // A 1x1 pointwise filter and a grouped one.
    expect_fp_close({{1, 64, 7, 7}, 32, 1, 1, 1, 1, 0, 0, 1, 1, 1, true},
                    DataType::f32, 2e-4f, EpilogueActivateType::Relu, true, 615,
                    -1, ConvAlgorithm::ImplicitGemm, false, true);
    expect_fp_close({{1, 8, 12, 12}, 16, 3, 3, 1, 1, 1, 1, 1, 1, 2, false},
                    DataType::f32, 2e-4f, EpilogueActivateType::Relu, true, 616,
                    -1, ConvAlgorithm::ImplicitGemm, false, true);
}

NNOPS_TEST(conv2d_fp_clip) {
    // The descriptor's clip bounds are half the epilogue contract: every backend
    // writes activate(clamp(x, min_clip, max_clip)). Two ways the im2col route
    // used to lose them — an identity activation skipped the pass that applies
    // them, and a foldable one (Relu, Relu6) folded the activation's own bounds
    // over them. The bounds here are inside the range the case's sums reach, so
    // a dropped or widened clip shows up.
    const FpCase c = {{1, 6, 11, 11}, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, true};
    constexpr float kLo = -0.3f;
    constexpr float kHi = 0.4f;

    expect_fp_close(c, DataType::f32, 2e-4f, EpilogueActivateType::None, false, 700,
                    -1, ConvAlgorithm::ImplicitGemm, false, false, false, kLo, kHi);
    // Composed with the foldable activations rather than replaced by them.
    expect_fp_close(c, DataType::f32, 2e-4f, EpilogueActivateType::Relu, false, 701,
                    -1, ConvAlgorithm::ImplicitGemm, false, false, false, kLo, kHi);
    expect_fp_close(c, DataType::f32, 2e-4f, EpilogueActivateType::Relu6, false, 702,
                    -1, ConvAlgorithm::ImplicitGemm, false, false, false, kLo, kHi);
    // A bound narrower than the activation's: min_clip above 0 with Relu6's 6
    // removed by max_clip below it, which is where an overwrite differs.
    expect_fp_close(c, DataType::f32, 2e-4f, EpilogueActivateType::Relu6, false, 703,
                    -1, ConvAlgorithm::ImplicitGemm, false, false, false, 0.1f, 0.2f);
    expect_fp_close(c, DataType::f32, 2e-4f, EpilogueActivateType::Relu, false, 704,
                    -1, ConvAlgorithm::ImplicitGemm, false, false, false, 0.1f, 0.2f);

    // add_to in both orders, and the f16 route whose seed is a converted panel.
    expect_fp_close(c, DataType::f32, 2e-4f, EpilogueActivateType::None, true, 705,
                    -1, ConvAlgorithm::ImplicitGemm, false, false, false, kLo, kHi);
    expect_fp_close(c, DataType::f32, 2e-4f, EpilogueActivateType::None, true, 706,
                    -1, ConvAlgorithm::ImplicitGemm, false, true, false, kLo, kHi);
    expect_fp_close(c, DataType::f16, nnops::test::kF16AccumTol,
                    EpilogueActivateType::None, false, 707,
                    -1, ConvAlgorithm::ImplicitGemm, false, false, false, kLo, kHi);

    // The pointwise hand-off (a 1x1 filter at unit stride goes to the dense
    // GEMM, whose own fold composes with these bounds) and Winograd.
    expect_fp_close({{1, 64, 7, 7}, 32, 1, 1, 1, 1, 0, 0, 1, 1, 1, true},
                    DataType::f32, 2e-4f, EpilogueActivateType::Relu, false, 708,
                    -1, ConvAlgorithm::ImplicitGemm, false, false, false, kLo, kHi);
    expect_fp_close(c, DataType::f32, 2e-4f, EpilogueActivateType::None, false, 709,
                    -1, ConvAlgorithm::Winograd, false, false, false, kLo, kHi);
    expect_fp_close(c, DataType::f32, 2e-4f, EpilogueActivateType::Relu, false, 710,
                    -1, ConvAlgorithm::Winograd, false, false, false, kLo, kHi);
}

// ============================================================
// The prepacked filter — conv2d_prepack_weight on the im2col route
// ============================================================
//
// A graph engine prepacks a filter once, at load time, and hands the blob to
// every compute(). The blob carries everything the per-call prepack used to
// compute, the int8 compensation sums among them, so packing cannot lose.

NNOPS_TEST(conv2d_prepack_query) {
    const int64_t ish[] = {1, 10, 10, 8};   // [N, H, W, C]
    const int64_t wsh[] = {3, 3, 8, 16};    // HWIO: [KH][KW][IC/G][OC]
    std::vector<float> in_buf(1 * 8 * 10 * 10, 0.0f);
    std::vector<float> w_buf(3 * 3 * 8 * 16, 0.0f);
    TensorView in_v(std::span<const int64_t>(ish, 4), DataType::f32, in_buf.data(),
                    TensorLayout::NHWC);
    TensorView w_v(std::span<const int64_t>(wsh, 4), DataType::f32, w_buf.data(),
                   TensorLayout::HWIO);

    Conv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.algorithm = ConvAlgorithm::ImplicitGemm;   // no Winograd U here

    TensorView q;
    const TensorView wi[] = {w_v};
    TensorView wo[] = {q};
    prepack_into(attrs, wi, wo);
    q = wo[0];

    NNOPS_EXPECT_TRUE(q.rank() > 0);
    // 16 output channels is under the ZA route's gate, so the query answers
    // with the panel blob the NEON route reads.
    NNOPS_EXPECT_EQ(q.layout(), TensorLayout::PackedHWIO);
    NNOPS_EXPECT_TRUE(is_packed_conv_weight(q.layout()));
    // [OC, ⌈elements / OC⌉]: shape inference reads OC off axis 0, and numel()
    // is the buffer the caller must provide.
    NNOPS_EXPECT_EQ(q.rank(), int64_t{2});
    NNOPS_EXPECT_EQ(q.shape(0), int64_t{16});
    NNOPS_EXPECT_TRUE(q.shape(1) * q.shape(0) >= int64_t{3 * 3 * 8 * 16});
    NNOPS_EXPECT_EQ(q.pitch(), q.shape(1) * int64_t{sizeof(float)});

    std::vector<float> blob(q.storage_bytes() / sizeof(float), 0.0f);
    TensorView packed_v(q.shape_span(), q.data_type(), blob.data(), q.pitch(),
                        q.layout());
    const TensorView pv[] = {w_v};
    TensorView pf[] = {packed_v};
    prepack_into(attrs, pv, pf);

    std::vector<float> out_buf(1 * 16 * 8 * 8, 0.0f);
    const int64_t osh[] = {1, 8, 8, 16};   // [N, OH, OW, OC]
    TensorView out_v(std::span<const int64_t>(osh, 4), DataType::f32, out_buf.data(),
                     TensorLayout::NHWC);

    // The paired forms run; prepacking does not widen what an activation may
    // pair with.
    const TensorView paired[] = {in_v, packed_v};
    NNOPS_EXPECT_TRUE(is_ok(conv_run(attrs, out_v, paired)));
}

// The tiny filter is a route of its own under ImplicitGemm: on NEON the direct
// kernel convolves the raw filter, so the query declines the blob; on SME the
// GEMM reads the ZA panels. An explicit Winograd request always gets its U —
// the floor is advice, not validity.
NNOPS_TEST(conv2d_prepack_tiny_filter_declines_blob) {
    auto query = [](int64_t ic, int64_t oc, ConvAlgorithm alg) {
        const int64_t wsh[] = {3, 3, ic, oc};
        std::vector<float> w_buf(static_cast<size_t>(9 * ic * oc), 0.0f);
        TensorView w_v(std::span<const int64_t>(wsh, 4), DataType::f32, w_buf.data(),
                       TensorLayout::HWIO);
        Conv2DAttributes attrs;
        attrs.kernel_size = {3, 3};
        attrs.padding = {1, 1};
        attrs.algorithm = alg;
        TensorView q;
        const TensorView wi[] = {w_v};
        TensorView wo[] = {q};
        prepack_into(attrs, wi, wo);
        return wo[0];
    };

    const TensorView tiny = query(3, 64, ConvAlgorithm::ImplicitGemm);
    NNOPS_EXPECT_TRUE(!is_wino_weight(tiny.layout()));
    NNOPS_EXPECT_TRUE(tiny.rank() == 0 || tiny.layout() == TensorLayout::PackedHWIOSme);
    if (nnops::backend::cpu::aarch64::available_sme()) {
        NNOPS_EXPECT_EQ(tiny.layout(), TensorLayout::PackedHWIOSme);
    }

    // Explicit Winograd: the caller asked for it, so the U is produced.
    const TensorView tiny_u = query(3, 64, ConvAlgorithm::Winograd);
    NNOPS_EXPECT_TRUE(is_wino_weight(tiny_u.layout()));

    const TensorView wide = query(32, 64, ConvAlgorithm::ImplicitGemm);
    NNOPS_EXPECT_TRUE(!is_wino_weight(wide.layout()));
}

// The Recommended order is baked into the U's leading dimension at prepack, so
// the decision is observable through the prepack query itself. The U is
// streamed once per tile block, so what F(4,3) costs is bytes per tile; the
// plane says how many tiles there are. A large U amortized over a 14x14 plane
// measured 1.3x faster than F(2,3)'s smaller blob (see wino_pick_order), so
// there is no channel fence: only the plane and the team.
NNOPS_TEST(conv2d_recommend_prepack_follows_the_order_policy) {
    struct Case {
        int64_t ic, oc, h, w;
        int team;
        int64_t want_pos;   // 36 = F(4,3), 16 = F(2,3)
    };
    const Case cases[] = {
        // A 37.7 MB F(4,3) U (2.4x the L3) on planes that amortize it. Under the
        // old 16 MB cap every one of these came back as F(2,3).
        {512, 512, 14, 14, 1, 36},
        {512, 512, 14, 14, 4, 36},
        {512, 512, 28, 28, 10, 36},
        {512, 512, 56, 56, 10, 36},
        {512, 256, 28, 28, 4, 36},
        {256, 128, 28, 28, 4, 36},
        // Below the plane floor F(2,3) keeps it: the padded last tile wastes
        // part of a 10x10 plane and the transform has too few tiles.
        {512, 512, 10, 10, 1, 16},
        {512, 512, 7, 7, 1, 16},
        // The floor itself climbs with the team, so the same 14x14 layer takes
        // F(4,3) on four workers and F(2,3) on ten.
        {512, 512, 14, 14, 10, 16},
        {512, 512, 20, 20, 10, 16},
    };
    for (const auto& c : cases) {
        const int64_t wsh[] = {3, 3, c.ic, c.oc};
        std::vector<float> w_buf(static_cast<size_t>(9 * c.ic * c.oc), 0.0f);
        TensorView w_v(std::span<const int64_t>(wsh, 4), DataType::f32, w_buf.data(),
                       TensorLayout::HWIO);
        const int64_t ish[] = {1, c.h, c.w, c.ic};
        std::vector<float> in_buf(static_cast<size_t>(c.h * c.w * c.ic), 0.0f);
        TensorView in_v(std::span<const int64_t>(ish, 4), DataType::f32, in_buf.data(),
                        TensorLayout::NHWC);

        Conv2DAttributes attrs;   // k3s1, Recommended order
        attrs.kernel_size = {3, 3};
        attrs.padding = {1, 1};
        attrs.algorithm = ConvAlgorithm::Winograd;

        // The team the order is chosen for is the caller's worker count.
        SimplePool pool(c.team);
        ComputeContext ctx;
        ctx.cpu = pool.cpu;
        ctx.cpu.num_threads = [c] { return c.team; };
        ctx.cpu.thread_slots = [c] { return c.team; };

        TensorView q;
        const TensorView wi[] = {w_v, in_v};
        TensorView wo[] = {q};
        prepack_into(attrs, wi, wo, ctx);
        const TensorView out = wo[0];
        NNOPS_EXPECT_TRUE(is_wino_weight(out.layout()));
        NNOPS_EXPECT_EQ(out.shape(0), c.want_pos);
    }
}

// A recommendation must be a route the call accepts. The depthwise branch used
// to name Depthwise for an s8 filter — which the quantized route refuses — and
// Winograd for a backend that has no kernel; this sweep runs the recommend →
// compute chain over the activation/output dtype pairs.
NNOPS_TEST(conv2d_recommendation_is_executable) {
    struct Case {
        DataType in, wt, out;
        int64_t groups;
    };
    const DataType f32 = DataType::f32, f16 = DataType::f16, s8 = DataType::s8, u8 = DataType::u8;
    const Case cases[] = {
        {f32, f32, f32, 1},
        {f16, f16, f16, 1},
        {s8, s8, f32, 1},   // fused QDQ: integer activation, float layer output
        {s8, s8, s8, 1},    // output-boundary fusion
        {u8, s8, u8, 1},
        {f32, s8, f32, 1},  // w8a32: the dq GEMM
        // The depthwise geometry. The quantized pair is reachable now that the
        // route serves an fp destination; the integer destinations stay on the
        // grouped GEMM (their bias is the int32 accumulate's).
        {s8, s8, f32, 8},
        {u8, s8, f32, 8},
        {s8, s8, s8, 8},
        {f32, s8, f32, 8},
        {f32, f32, f32, 8},
    };
    const int64_t N = 1, H = 7, W = 7, IC = 8;
    for (const Case& c : cases) {
        const int64_t OC = c.groups > 1 ? c.groups : 8;
        const int64_t ICG = IC / c.groups;
        const int64_t in_n = N * H * W * IC;
        const int64_t w_n = 3 * 3 * ICG * OC;

        std::vector<float> in_buf(static_cast<size_t>(in_n), 0.0f);
        std::vector<float> w_buf(static_cast<size_t>(w_n), 0.0f);
        std::vector<float> w_scales(static_cast<size_t>(OC), 0.5f);
        std::vector<int32_t> w_zps(static_cast<size_t>(OC), 0);

        const bool int_act = c.in == s8 || c.in == u8;
        const QuantParams qa = int_act || c.wt == s8
                                   ? per_tensor(0.5f, c.in == u8 ? 128 : 0)
                                   : QuantParams{};
        const QuantParams qw = c.wt == s8 ? per_channel(w_scales.data(), w_zps.data(), OC)
                                          : QuantParams{};
        const bool int_out = c.out == s8 || c.out == u8;

        const int64_t in_sh[] = {N, H, W, IC};
        const int64_t w_sh[] = {3, 3, ICG, OC};
        TensorView in_v(in_sh, c.in, in_buf.data(), TensorLayout::NHWC, qa);
        TensorView w_v(w_sh, c.wt, w_buf.data(), TensorLayout::HWIO, qw);

        Conv2DAttributes attrs;
        attrs.kernel_size = {3, 3};
        attrs.padding = {1, 1};
        attrs.groups = c.groups;
        if (int_out) {
            attrs.output_dtype = c.out;
        }
        Conv2DAttributes rec = attrs;
        conv2d_recommend_attrs(rec, in_v.desc(), w_v.desc(), ComputeContext{});

        TensorDesc od;
        NNOPS_EXPECT_EQ(conv2d_output_desc(rec, in_v.desc(), w_v.desc(), TensorDesc{}, od),
                        Status::ok);
        NNOPS_EXPECT_TRUE(od.dtype == c.out);
        std::vector<float> out_buf(static_cast<size_t>(od.numel()), 0.0f);
        const QuantParams qo = int_out ? per_tensor(0.25f, c.out == u8 ? 128 : 0)
                                       : QuantParams{};
        TensorView out_v(std::span<const int64_t>(od.dims.data(), static_cast<size_t>(od.rank)),
                         od.dtype, out_buf.data(), od.layout, qo);
        const Status st = conv2d(rec, out_v, in_v, w_v, TensorView{}, ComputeContext{});
        NNOPS_EXPECT_TRUE(st != Status::unsupported);
        NNOPS_EXPECT_TRUE(is_ok(st));
    }
}

// The Recommend → U → Winograd chain end to end: the prepack query is handed the
// plane, the order it bakes is F(4,3) for a 28x28 plane at any team size, and
// compute() reads that order back off the blob.
NNOPS_TEST(conv2d_recommend_prepack_matches_ref) {
    struct Case { FpCase c; uint64_t seed; };
    const Case cases[] = {
        {{{1, 32, 28, 28}, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, true,  0}, 951},
        {{{1, 64, 28, 28}, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, false, 0}, 952},
    };
    for (size_t i = 0; i < std::size(cases); ++i) {
        // The route the case is here for: Recommend builds a 36-position U for this
        // plane, so compute runs F(4,3) — 28x28 clears the floor at any team.
        {
            const FpCase& fc = cases[i].c;
            const int64_t wsh[] = {fc.kh, fc.kw, fc.ishape[1], fc.oc};
            std::vector<float> w_buf(static_cast<size_t>(9 * fc.ishape[1] * fc.oc), 0.0f);
            TensorView w_v(std::span<const int64_t>(wsh, 4), DataType::f32, w_buf.data(),
                           TensorLayout::HWIO);
            const int64_t ish[] = {fc.ishape[0], fc.ishape[2], fc.ishape[3], fc.ishape[1]};
            std::vector<float> in_buf(static_cast<size_t>(fc.ishape[1] * fc.ishape[2] *
                                                          fc.ishape[3]), 0.0f);
            TensorView in_v(std::span<const int64_t>(ish, 4), DataType::f32, in_buf.data(),
                            TensorLayout::NHWC);
            Conv2DAttributes attrs;
            attrs.kernel_size = {fc.kh, fc.kw};
            attrs.padding = {fc.ph, fc.pw};
            attrs.algorithm = ConvAlgorithm::Winograd;
            TensorDesc qd;
            NNOPS_EXPECT_EQ(conv2d_prepack_weight_desc(attrs, w_v, in_v.desc(), ComputeContext{}, qd),
                            Status::ok);
            NNOPS_EXPECT_TRUE(is_wino_weight(qd.layout));
            NNOPS_EXPECT_EQ(qd.dims[0], int64_t{36});
        }
        // Explicit Winograd, prepacked by the op itself with the plane handed to
        // the query, compared against the OIHW reference.
        const FpResult r = run_fp_case(cases[i].c, DataType::f32, EpilogueActivateType::None,
                                       false, cases[i].seed, ConvAlgorithm::Winograd,
                                       /*packed_filter=*/false, /*pre_act=*/false,
                                       /*allow_sme=*/false,
                                       -std::numeric_limits<float>::infinity(),
                                       std::numeric_limits<float>::infinity(),
                                       /*prepack_auto=*/true);
        if (r.worst > 1e-3f) {
            throw std::runtime_error("conv2d Winograd prepack vs reference (case " +
                                     std::to_string(i) + "): worst " +
                                     std::to_string(double(r.worst)));
        }
    }
}

NNOPS_TEST(conv2d_fp_prepacked_filter) {
    // One case per path the pack has: the panel ladder (icn_block 16/8/2/1),
    // an ic tail, several oc blocks, the wide-K pointwise rule, a filter that
    // outgrows the shared arena (per-task packing), and a real ResNet stage.
    struct Case { FpCase c; uint64_t seed; };
    const Case cases[] = {
        // the basic gather, with a bias
        {{{1, 3, 16, 16},   8, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},  700},
        // stride 2 with an odd plane: the pixel tiles end on a partial m_block
        {{{2, 4, 13, 15},   6, 3, 3, 2, 2, 1, 1, 1, 1, 1, false}, 701},
        // groups 2
        {{{1, 4, 20, 20},   8, 3, 3, 1, 1, 1, 1, 1, 1, 2, true},  702},
        // IC 40 past icn_block 16 with a tail of 8
        {{{1, 40, 12, 12}, 24, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},  703},
        // IC 48 = 3 × 16 exactly, no tail
        {{{1, 48, 10, 10}, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, false}, 704},
        // wide OC 256: two filter blocks
        {{{1, 16, 14, 14}, 256, 3, 3, 2, 2, 1, 1, 1, 1, 1, false}, 705},
        // a 5x5 and a 7x7 stem at narrow IC: the whole group per k block
        {{{1, 8, 18, 18},  16, 5, 5, 1, 1, 2, 2, 1, 1, 1, true},  706},
        // (OC 8 rather than 16: a 7x7 over three channels at a whole vector pair
        // is the direct route's shape, so its filter has no packed form.)
        {{{1, 3, 32, 32},   8, 7, 7, 2, 2, 3, 3, 1, 1, 1, true},  707},
        // 9x9 at IC 4: 4 · 81 > 256, so icn_block drops to 1 — one channel per
        // k block, four panel sets
        {{{1, 4, 24, 24},   8, 9, 9, 1, 1, 4, 4, 1, 1, 1, false}, 708},
        // 1x1 unit stride: K is the whole ic_per_group in one pass
        {{{1, 128, 8, 8},  192, 1, 1, 1, 1, 0, 0, 1, 1, 1, true},  709},
        // 1x1 at IC 512: one K pass, so a single panel set
        {{{1, 512, 5, 5},   64, 1, 1, 1, 1, 0, 0, 1, 1, 1, false}, 710},
        // 1x1 at stride 2: a gather, not pointwise
        {{{1, 32, 12, 12},  16, 1, 1, 2, 2, 0, 0, 1, 1, 1, false}, 711},
        // a full ResNet stage plane
        {{{1, 64, 56, 56},  64, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},  712},
        // 9.4 MB of panels: past the shared-arena cap, so every task packs its
        // own slot from the raw filter while the packed arm just reads
        {{{1, 512, 14, 14}, 512, 3, 3, 1, 1, 1, 1, 1, 1, 1, false}, 713},
    };

    // Winograd builds the U for a k3s1 fp filter — a different
    // algorithm, not a different filter order.
    for (size_t i = 0; i < std::size(cases); ++i) {
        expect_fp_close(cases[i].c, DataType::f32, 2e-4f,
                        EpilogueActivateType::None, false, cases[i].seed,
                        static_cast<int>(i), ConvAlgorithm::ImplicitGemm,
                        /*packed_filter=*/true);
    }

    // f16 rides the same panels at half the width; the pack is dtype-agnostic.
    const FpCase f16_cases[] = {
        {{1, 8, 16, 16},   8, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},
        {{1, 8, 20, 20},  16, 5, 5, 1, 1, 2, 2, 1, 1, 2, false},
        {{1, 3, 32, 32},   8, 7, 7, 2, 2, 3, 3, 1, 1, 1, true},
        {{1, 128, 8, 8},  32, 1, 1, 1, 1, 0, 0, 1, 1, 1, true},
    };
    for (size_t i = 0; i < std::size(f16_cases); ++i) {
        expect_fp_close(f16_cases[i], DataType::f16, nnops::test::kF16AccumTol,
                        EpilogueActivateType::None, false, 750 + i,
                        static_cast<int>(i) + 100, ConvAlgorithm::ImplicitGemm,
                        /*packed_filter=*/true);
    }
}

NNOPS_TEST(conv2d_fp_prepacked_filter_sme) {
    // The wide-OC fp filters prepack into the ZA B layout and run the SME
    // route; explicit ImplicitGemm keeps a k3s1 filter out of the Winograd U.
    namespace cpu = nnops::backend::cpu;
    if (!cpu::aarch64::available_sme()) {
        std::printf("  (no SME kernels on this build or CPU; skipped)\n");
        return;
    }

    const FpCase cases[] = {
        {{1, 16, 14, 14}, 320, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},
        {{1, 48, 10, 10}, 256, 3, 3, 1, 1, 0, 0, 1, 1, 1, false},
        {{1, 128, 8, 8},  320, 1, 1, 1, 1, 0, 0, 1, 1, 1, true},
        {{1, 64, 14, 14}, 512, 3, 3, 2, 2, 1, 1, 1, 1, 1, false},
    };
    for (size_t i = 0; i < std::size(cases); ++i) {
        expect_fp_close(cases[i], DataType::f32, 2e-4f, EpilogueActivateType::None,
                        false, 800 + i, static_cast<int>(i),
                        ConvAlgorithm::ImplicitGemm, /*packed_filter=*/true,
                        /*pre_act=*/false, /*allow_sme=*/true);
    }

    const FpCase f16_cases[] = {
        {{1, 16, 14, 14}, 320, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},
        {{1, 128, 8, 8},  320, 1, 1, 1, 1, 0, 0, 1, 1, 1, true},
    };
    for (size_t i = 0; i < std::size(f16_cases); ++i) {
        expect_fp_close(f16_cases[i], DataType::f16, nnops::test::kF16AccumTol,
                        EpilogueActivateType::None, false, 850 + i,
                        static_cast<int>(i) + 100, ConvAlgorithm::ImplicitGemm,
                        /*packed_filter=*/true, /*pre_act=*/false,
                        /*allow_sme=*/true);
    }
}

// ============================================================
// Winograd F(2×2, 3×3)
// ============================================================
//
// The f2,3 transform with the GEMM's operands swapped:
// pixels are M and output channels N, so U goes into the MMA's B panels instead
// of [16][OC][IC/G] planes. The bias, the epilogue and the residual must still
// land on the reference's values.

NNOPS_TEST(conv2d_wino_matches_ref) {
    struct Case { FpCase c; uint64_t seed; };
    const Case f32_cases[] = {
        // The shapes Winograd is selected for: >= 32 channels per group and a
        // plane of at least 14x14.
        {{{1, 32, 16, 16},  32, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},   71},
        {{{1, 64, 14, 14},  64, 3, 3, 1, 1, 1, 1, 1, 1, 1, false},  72},
        // Several oc blocks (256 > kOcnBlock 64) over a small plane.
        {{{1, 32, 14, 14}, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},   73},
        // Odd OC: the last panel is mostly the zero padding prepack wrote.
        {{{1, 32, 15, 15},   5, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},   74},
        // IC/G 40 is not a multiple of the vector, and 13x15 is odd on both
        // axes: the last tile of every row and of the last row are partial.
        {{{2, 40, 13, 15},  24, 3, 3, 1, 1, 1, 1, 1, 1, 1, false},  75},
        // groups 2 (IC/G 8, OC/G 4 — a single narrow panel per group).
        {{{1, 16, 20, 20},   8, 3, 3, 1, 1, 1, 1, 1, 1, 2, true},   76},
        // A single channel per group (IC/G 1) and a filter over the whole plane.
        {{{1, 2, 10, 10},    4, 3, 3, 1, 1, 1, 1, 1, 1, 2, false},  77},
        // IC 512 over the 256 k-block cap: two K passes. (Its order is F(4,3),
        // so the tolerance that case needs is set in the block below.)
        // pad 0 (OH = IH − 2) and pad 2.
        {{{1, 32, 18, 18},  16, 3, 3, 1, 1, 0, 0, 1, 1, 1, false},  79},
        {{{1, 32, 12, 12},  16, 3, 3, 1, 1, 2, 2, 1, 1, 1, true},   80},
        // 64 channels per group is where prepack switches to F(4,3), so this one
        // runs 4x4 tiles off a 6x6 window and still holds the F(2,3) tolerance.
        {{{1, 64, 16, 16},  64, 3, 3, 1, 1, 1, 1, 1, 1, 1, false},  85},
        // The 7x7 plane floor: the flattened tile grid ends on partial rows and
        // the policy stays on F(2,3) below the 14x14 F(4,3) floor.
        {{{1, 64, 7, 7},    64, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},   95},
        // IC/G 33 = 32 + 1: a one-channel tail in the U's k panels. Pinned to
        // F(2,3) so the tail stays on this order rather than following the
        // 16x16 plane to F(4,3).
        {{{1, 33, 16, 16},  32, 3, 3, 1, 1, 1, 1, 1, 1, 1, false, 2}, 96},
        // Dilated 3×3: d×d phases, each an ordinary 3×3 over a decimated
        // subgrid (see Conv2DWinogradPlan). d2 with pad 1, then unequal
        // dilation and padding on both axes — the phases are per axis.
        {{{1, 64, 16, 16},  64, 3, 3, 1, 1, 1, 1, 2, 2, 1, true,  2}, 120},
        {{{1, 32, 17, 19},  48, 3, 3, 1, 1, 1, 3, 2, 3, 1, true,  2}, 121},
        // groups 2, IC/G 32 and OC/G 16, dilated with a 2-wide pad.
        {{{2, 64, 15, 15},  32, 3, 3, 1, 1, 2, 2, 2, 2, 2, false, 2}, 122},
    };
    for (size_t i = 0; i < std::size(f32_cases); ++i) {
        expect_fp_close(f32_cases[i].c, DataType::f32, 2e-4f,
                        EpilogueActivateType::None, false, f32_cases[i].seed,
                        static_cast<int>(i), ConvAlgorithm::Winograd);
    }

    // F(4,3)'s own tolerance. Bᵀ scales a window by up to 5 and Aᵀ the products
    // by up to 8, so the same f32 reduction carries roughly 1.5-2 bits more
    // error than F(2,3)'s — 3.5e-4 against 2e-4 measured on the 512-channel
    // case. That is the order's price, not a defect, and it is where the extra
    // multiplies are saved.
    const Case f43_cases[] = {
        // An extent odd on both axes, and a last tile column 3 outputs wide.
        {{{1, 64, 15, 17},  96, 3, 3, 1, 1, 1, 1, 1, 1, 1, true, 4}, 86},
        // groups 2 (IC/G 64, OC/G 32) and pad 0.
        {{{1, 128, 16, 16}, 64, 3, 3, 1, 1, 0, 0, 1, 1, 2, false, 4}, 87},
        // Over the 256 k-block cap: two K passes, and a plane barely one tile
        // row of tiles tall (9x9 is 3x3 tiles, the window running past the edge).
        {{{1, 512, 9, 9},   64, 3, 3, 1, 1, 1, 1, 1, 1, 1, true, 4}, 89},
        // The case that set the tolerance above: 512 channels and 3x3 tiles.
        {{{1, 512, 8, 8},   64, 3, 3, 1, 1, 1, 1, 1, 1, 1, true, 4}, 88},
        // OC 48 leaves a partial 16-wide GEMM panel on both sides of the tile
        // split; the plane is just over the F(4,3) floor.
        {{{1, 64, 14, 16},  48, 3, 3, 1, 1, 1, 1, 1, 1, 1, false, 4}, 97},
        // groups 2 with IC/G 48 and OC/G 16, so the per-group panel set is
        // narrower than one tile.
        {{{1, 96, 20, 20},  32, 3, 3, 1, 1, 1, 1, 1, 1, 2, false, 4}, 98},
        // Dilated: the 6×6 window steps every d-th pixel inside a phase. d4 on
        // a 12x12 output (3x3 whole tiles) and d3 on 18x18 with pad 3.
        {{{1, 64, 16, 16},  64, 3, 3, 1, 1, 2, 2, 4, 4, 1, true,  4}, 124},
        {{{1, 32, 18, 18},  96, 3, 3, 1, 1, 3, 3, 3, 3, 1, false, 4}, 125},
    };
    // The order is pinned: prepack is handed no activation descriptor here, so
    // the policy's plane fence would otherwise send every one of these back to
    // F(2,3) and leave the F(4,3) route with no end-to-end f32 coverage.
    for (size_t i = 0; i < std::size(f43_cases); ++i) {
        expect_fp_close(f43_cases[i].c, DataType::f32, 1e-3f,
                        EpilogueActivateType::None, false, f43_cases[i].seed,
                        static_cast<int>(i) + 200, ConvAlgorithm::Winograd);
    }

    // f16 at F(2,3). Pinned so the order stays covered whatever the policy's
    // channel fence does; OC 24 leaves a tail in the 16-wide GEMM panel, and the
    // 13x15 plane is odd on both axes.
    const Case f16_f23_cases[] = {
        {{{1, 32, 16, 16},  32, 3, 3, 1, 1, 1, 1, 1, 1, 1, true,  2},   81},
        {{{1, 64, 14, 14},  32, 3, 3, 1, 1, 1, 1, 1, 1, 1, false, 2},   82},
        {{{1, 40, 13, 15},  24, 3, 3, 1, 1, 1, 1, 1, 1, 1, true,  2},   83},
        {{{2, 16, 20, 20},   8, 3, 3, 1, 1, 1, 1, 1, 1, 2, false, 2},   84},
        // The 7x7 plane floor at half precision, pinned to F(2,3).
        {{{1, 32, 7, 7},    32, 3, 3, 1, 1, 1, 1, 1, 1, 1, true,  2},   99},
        // Dilated at f16, d2 with pad 1.
        {{{1, 32, 16, 16},  32, 3, 3, 1, 1, 1, 1, 2, 2, 1, true,  2},  126},
    };
    for (size_t i = 0; i < std::size(f16_f23_cases); ++i) {
        expect_fp_close(f16_f23_cases[i].c, DataType::f16, nnops::test::kF16AccumTol,
                        EpilogueActivateType::None, false, f16_f23_cases[i].seed,
                        static_cast<int>(i), ConvAlgorithm::Winograd);
    }

    // f16 at F(4,3): offered by the policy only up to 32 channels per group,
    // where the full-scale error still holds the contract (4% at IC/G 32; see
    // wino_pick_order). F(4,3)'s transform cancels harder than F(2,3)'s, so the
    // element-wise metric on near-zero outputs reaches ~0.5 where F(2,3) holds
    // 0.01; that tail is the order's price, and this tolerance is its measured
    // envelope rather than the shared f16 contract. The test is here to catch a
    // structural break in the f16 F(4,3) route, not to pin the error budget.
    constexpr float kF16F43Tol = 8e-1f;
    const Case f16_f43_cases[] = {
        {{{1, 32, 16, 16},  32, 3, 3, 1, 1, 1, 1, 1, 1, 1, true,  4},   91},
        // A wider plane, and OC over the 64-wide GEMM block.
        {{{1, 32, 28, 28}, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, false, 4},   92},
        // groups 2: IC/G 16, OC/G 16.
        {{{1, 32, 20, 20},  32, 3, 3, 1, 1, 1, 1, 1, 1, 2, true,  4},   93},
        // Padded, odd on both axes: the last tile of every row and of the last
        // row are partial.
        {{{1, 24, 15, 17},  24, 3, 3, 1, 1, 1, 1, 1, 1, 1, false, 4},   94},
    };
    for (size_t i = 0; i < std::size(f16_f43_cases); ++i) {
        expect_fp_close(f16_f43_cases[i].c, DataType::f16, kF16F43Tol,
                        EpilogueActivateType::None, false, f16_f43_cases[i].seed,
                        static_cast<int>(i) + 100, ConvAlgorithm::Winograd);
    }
}

NNOPS_TEST(conv2d_wino_epilogues) {
    // Bias and epilogue land on the real 2×2 outputs, in a single write-back.
    const FpCase c = {{1, 32, 15, 14}, 24, 3, 3, 1, 1, 1, 1, 1, 1, 1, true};
    const EpilogueActivateType eps[] = {
        EpilogueActivateType::None,      EpilogueActivateType::Relu,
        EpilogueActivateType::Relu6,     EpilogueActivateType::Gelu,
        EpilogueActivateType::Sigmoid,   EpilogueActivateType::Tanh,
        EpilogueActivateType::LeakyRelu, EpilogueActivateType::Silu,
        EpilogueActivateType::HardSwish, EpilogueActivateType::Elu,
    };
    for (size_t i = 0; i < std::size(eps); ++i) {
        expect_fp_close(c, DataType::f32, 2e-4f, eps[i], false, 700 + i,
                        static_cast<int>(i), ConvAlgorithm::Winograd);
        expect_fp_close(c, DataType::f32, 2e-4f, eps[i], true, 800 + i,
                        static_cast<int>(i) + 100, ConvAlgorithm::Winograd);
    }
    FpCase no_bias = c;
    no_bias.bias = false;
    expect_fp_close(no_bias, DataType::f32, 2e-4f, EpilogueActivateType::Relu6,
                    false, 900, -1, ConvAlgorithm::Winograd);
    expect_fp_close(no_bias, DataType::f32, 2e-4f, EpilogueActivateType::Relu,
                    true, 901, -1, ConvAlgorithm::Winograd);
}

NNOPS_TEST(conv2d_wino_hand_exact) {
    // A 3x3 filter whose only nonzero tap is the center, with per-channel
    // deltas: out[oc] == in[oc] pixel for pixel, which pins the tile
    // flattening, the 2x2 write-back, the channel mapping and the transform
    // round trip at once.
    constexpr int64_t IC = 8, OC = 8, H = 4, W = 4;
    const int64_t ish[] = {1, H, W, IC};   // channel-last
    const int64_t wsh[] = {3, 3, IC, OC};
    std::vector<float> in_buf(static_cast<size_t>(IC * H * W)), w_buf(9 * IC * OC, 0.0f);
    for (int64_t h = 0; h < H; ++h) {
        for (int64_t w = 0; w < W; ++w) {
            for (int64_t c = 0; c < IC; ++c) {
                in_buf[static_cast<size_t>((h * W + w) * IC + c)] =
                    0.25f * static_cast<float>(h * 100 + w * 10 + c + 1);
            }
        }
    }
    for (int64_t c = 0; c < OC; ++c) { w_buf[static_cast<size_t>((4 * IC + c) * OC + c)] = 1.0f; }

    TensorView in_v(std::span<const int64_t>(ish, 4), DataType::f32, in_buf.data(),
                    TensorLayout::NHWC);
    TensorView w_v(std::span<const int64_t>(wsh, 4), DataType::f32, w_buf.data(),
                   TensorLayout::HWIO);

    Conv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.padding = {1, 1};
    attrs.algorithm = ConvAlgorithm::Winograd;

    TensorView q;
    const TensorView wq[] = {w_v};
    TensorView oq[] = {q};
    prepack_into(attrs, wq, oq);
    std::vector<float> u_buf(static_cast<size_t>(oq[0].storage_bytes() / sizeof(float)), 0.0f);
    TensorView u_v(oq[0].shape_span(), DataType::f32, u_buf.data(), oq[0].pitch(),
                   oq[0].layout());
    const TensorView wf[] = {w_v};
    TensorView of[] = {u_v};
    prepack_into(attrs, wf, of);

    const int64_t osh[] = {1, H, W, OC};   // channel-last
    std::vector<float> out_buf(static_cast<size_t>(OC * H * W), 0.0f);
    TensorView out_v(std::span<const int64_t>(osh, 4), DataType::f32, out_buf.data(),
                     TensorLayout::NHWC);
    const TensorView ins[] = {in_v, u_v};
    NNOPS_EXPECT_TRUE(is_ok(conv_run(attrs, out_v, ins)));

    for (size_t i = 0; i < in_buf.size(); ++i) {
        if (std::abs(out_buf[i] - in_buf[i]) > 1e-5f) {
            std::printf("elem %zu (pixel %zu, ch %zu): got %g want %g\n", i,
                        i / static_cast<size_t>(IC), i % static_cast<size_t>(IC),
                        double(out_buf[i]), double(in_buf[i]));
            NNOPS_EXPECT_NEAR(out_buf[i], in_buf[i], 1e-5f);
            break;
        }
    }
}

NNOPS_TEST(conv2d_wino_plan_and_auto) {
    // Winograd consumes the U it is handed: the panels pair with an NHWC
    // activation, and a U that is not the panels must not resolve to a plan at
    // all.
    const int64_t ishape[] = {1, 16, 16, 32};   // [N, H, W, C]
    const int64_t oshape[] = {1, 14, 14, 32};
    std::vector<float> in_buf(32 * 16 * 16, 0.5f);
    std::vector<float> out_buf(32 * 14 * 14, 0.0f);
    TensorView input(std::span<const int64_t>(ishape, 4), DataType::f32,
                     in_buf.data(), TensorLayout::NHWC);
    TensorView output(std::span<const int64_t>(oshape, 4), DataType::f32,
                      out_buf.data(), TensorLayout::NHWC);

    const backend::cpu::WinoU ug =
        backend::cpu::wino_u(32, 32, 1, DataType::f32);
    // The U is laid out in the arch's MMA panels, so both the panel width and
    // the panel count it implies follow the engine: the ZA 32-column B blocks
    // where the tiles are available, the NEON NR_MAX_F32 panels otherwise.
    const int64_t nr_max = backend::cpu::aarch64::available_sme() ?
                               backend::cpu::aarch64::sme_fp_nr :
                               backend::cpu::NR_MAX_F32;
    const int64_t jb = (32 + nr_max - 1) / nr_max;
    NNOPS_EXPECT_EQ(ug.nr, nr_max);
    NNOPS_EXPECT_EQ(ug.kc, int64_t{32});   // one k-block: 32 divides 32
    NNOPS_EXPECT_EQ(ug.nb, int64_t{1});
    NNOPS_EXPECT_EQ(ug.jb, jb);
    NNOPS_EXPECT_EQ(ug.jbg, jb);

    const int64_t u_shape[] = {16, ug.nb, ug.jbg, ug.ldd};
    std::vector<float> u_buf(static_cast<size_t>(ug.total), 0.0f);
    TensorView u(std::span<const int64_t>(u_shape, 4), DataType::f32, u_buf.data(),
                 ug.ldd * static_cast<int64_t>(sizeof(float)),
                 TensorLayout::PackedWinoWeightLast);
    // All-zero is a valid U: the plan is all this case is about.
    const TensorDesc ins[] = {input.desc(), u.desc()};
    const TensorDesc outs[] = {output.desc()};

    Conv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.padding = {1, 1};

    const auto plan = backend::cpu::get_conv2d_winograd_plan(attrs, ins, outs, 1, false);
    NNOPS_EXPECT_TRUE(plan.workspace_size > 0);
    NNOPS_EXPECT_EQ(plan.icn_block, ug.kc);
    NNOPS_EXPECT_EQ(plan.num_tiles, int64_t{7 * 7});
    NNOPS_EXPECT_TRUE(plan.order == backend::cpu::WinoOrder::F23);

    // The order is the U's leading dimension: 36 positions resolves to F(4,3)
    // and a 4x4 tile grid over the same 14x14 output. The panels are otherwise
    // the same shape (32 channels, 32 oc), so only the position count differs.
    {
        const backend::cpu::WinoU ug43 =
            backend::cpu::wino_u(32, 32, 1, DataType::f32,
                                              backend::cpu::WinoOrder::F43);
        NNOPS_EXPECT_EQ(ug43.pos, int64_t{36});
        const int64_t s43[] = {36, ug43.nb, ug43.jbg, ug43.ldd};
        std::vector<float> b43(static_cast<size_t>(ug43.total), 0.0f);
        TensorView u43(std::span<const int64_t>(s43, 4), DataType::f32, b43.data(),
                       ug43.ldd * static_cast<int64_t>(sizeof(float)),
                       TensorLayout::PackedWinoWeightLast);
        const TensorDesc ins43[] = {input.desc(), u43.desc()};
        const auto p43 =
            backend::cpu::get_conv2d_winograd_plan(attrs, ins43, outs, 1, false);
        NNOPS_EXPECT_TRUE(p43.workspace_size > 0);
        NNOPS_EXPECT_TRUE(p43.order == backend::cpu::WinoOrder::F43);
        NNOPS_EXPECT_EQ(p43.num_tiles, int64_t{4 * 4});   // ceil(14/4) squared
        NNOPS_EXPECT_EQ(p43.num_tile_rows, int64_t{4});
        NNOPS_EXPECT_EQ(p43.u.pos, int64_t{36});

        // A leading dimension that is neither order's position count describes
        // no U this route can index.
        const int64_t s_bad[] = {20, ug43.nb, ug43.jbg, ug43.ldd};
        TensorView u_bad(std::span<const int64_t>(s_bad, 4), DataType::f32, b43.data(),
                         ug43.ldd * static_cast<int64_t>(sizeof(float)),
                         TensorLayout::PackedWinoWeightLast);
        const TensorDesc ins_bad[] = {input.desc(), u_bad.desc()};
        NNOPS_EXPECT_EQ(backend::cpu::get_conv2d_winograd_plan(attrs, ins_bad, outs, 1,
                                                              false).workspace_size,
                        0u);
    }
}

NNOPS_TEST(conv2d_threaded_matches_serial) {
    struct Case { FpCase c; uint64_t seed; };
    const Case cases[] = {
        {{{1, 3, 32, 32},   8, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},  61},
        {{{1, 16, 28, 28}, 256, 3, 3, 2, 2, 1, 1, 1, 1, 1, false}, 62},
        {{{1, 128, 16, 16}, 192, 1, 1, 1, 1, 0, 0, 1, 1, 1, true}, 63},
        {{{2, 40, 14, 14},  64, 3, 3, 1, 1, 1, 1, 1, 1, 1, false}, 64},
        // The model runners' hard cases: a plane small enough that the task
        // grid runs out of rows and splits on the filter axis as well.
        {{{1, 64, 56, 56},  64, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},  65},
        {{{1, 128, 28, 28}, 256, 3, 3, 2, 2, 1, 1, 1, 1, 1, false}, 66},
        {{{1, 256, 14, 14}, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, true},  67},
        {{{1, 192, 14, 14},  64, 1, 1, 1, 1, 0, 0, 1, 1, 1, false}, 68},
        {{{1, 512, 7, 7},   512, 1, 1, 1, 1, 0, 0, 1, 1, 1, true},   69},
        // ResNet-18's layer4.0 conv1: one plane-level task, so the filter axis
        // splits, and a split that starts mid-oc-block must still cover the
        // rest of that block.
        {{{1, 256, 14, 14}, 512, 3, 3, 2, 2, 1, 1, 1, 1, 1, true},   70},
    };

    int case_i = 0;
    for (const auto& cs : cases) {
        const FpCase& c = cs.c;
        const int64_t N = c.ishape[0], IC = c.ishape[1];
        const int64_t IH = c.ishape[2], IW = c.ishape[3];
        const int64_t ICG = IC / c.groups;
        const int64_t ish[] = {N, IC, IH, IW};
        const int64_t ish_cl[] = {N, IH, IW, IC};             // NHWC
        const int64_t wsh[] = {c.oc, ICG, c.kh, c.kw};        // OIHW
        const int64_t wsh_cl[] = {c.kh, c.kw, ICG, c.oc};     // HWIO
        const int64_t bsh[] = {c.oc};

        auto [in32v, _] = test::make_random_tensor(std::span<const int64_t>(ish, 4),
                                                   -1.0f, 1.0f, cs.seed);
        auto [w32v, __] = test::make_random_tensor(std::span<const int64_t>(wsh, 4),
                                                   -1.0f, 1.0f, cs.seed + 1);
        std::vector<float> b32v;
        if (c.bias) {
            b32v.resize(static_cast<size_t>(c.oc));
            test::XorShift128 rng(cs.seed + 2);
            rng.fill_float(b32v.data(), c.oc, -1.0f, 1.0f);
        }

        auto in_cl = test::channel_first_to_channel_last<float>(in32v, N, IC, IH, IW);
        auto w_cl  = test::oihw_to_hwio<float>(w32v, c.oc, ICG, c.kh, c.kw);

        Conv2DAttributes attrs;
        attrs.kernel_size = {c.kh, c.kw};
        attrs.stride = {c.sh, c.sw};
        attrs.dilation = {c.dh, c.dw};
        attrs.padding = {c.ph, c.pw};
        attrs.groups = c.groups;

        TensorView in_v(std::span<const int64_t>(ish_cl, 4), DataType::f32, in_cl.data(),
                        TensorLayout::NHWC);
        TensorView w_v(std::span<const int64_t>(wsh_cl, 4), DataType::f32, w_cl.data(),
                       TensorLayout::HWIO);
        std::vector<TensorView> ins = {in_v, w_v};
        if (c.bias) { ins.push_back(TensorView(bsh, DataType::f32, b32v.data())); }
        std::vector<TensorDesc> descs;
        for (const auto& v : ins) { descs.push_back(v.desc()); }
        auto od = conv_out_desc(attrs, descs);
        const int64_t out_n = od[0].numel();
        // [N, OH, OW, OC]
        const int64_t OH = od[0].dims[1], OW = od[0].dims[2], OC = od[0].dims[3];
        const int64_t osh[] = {N, OH, OW, OC};

        auto make_out = [&](std::vector<float>& buf) {
            TensorView v(std::span<const int64_t>(osh, 4), DataType::f32, buf.data(),
                         TensorLayout::NHWC);
            return v;
        };

        std::vector<float> serial_buf(static_cast<size_t>(out_n));
        std::vector<float> threaded_buf(static_cast<size_t>(out_n));
        auto serial_out = make_out(serial_buf);
        auto threaded_out = make_out(threaded_buf);
        conv_run(attrs, serial_out, ins, {});

        for (int nthreads : {2, 3, 4, 5, 6, 8, 20}) {
            SimplePool pool(nthreads);
            ComputeContext ctx;
            // One task per worker: openmp_backend over-subscribes the grid past
            // the fast-core count, which thins the filter-axis split — the one
            // this loop exists to cover. Pin it to the worker count.
            ctx.cpu = pool.cpu;
            ctx.cpu.num_threads = [nthreads] { return nthreads; };
            ctx.cpu.thread_slots = [nthreads] { return nthreads; };
            // Poison the destination first: an oc chunk the task grid never
            // writes would otherwise keep the previous run's correct values,
            // and the comparison could not tell.
            std::fill(threaded_buf.begin(), threaded_buf.end(), -12345.0f);
            conv_run(attrs, threaded_out, ins, ctx);
            if (std::memcmp(serial_buf.data(), threaded_buf.data(),
                            static_cast<size_t>(out_n) * sizeof(float)) != 0) {
                throw std::runtime_error(
                    "conv2d threaded run differs from serial at " +
                    std::to_string(nthreads) + " threads, case " +
                    std::to_string(case_i) + " (" + std::to_string(IC) + "x" +
                    std::to_string(IH) + "x" + std::to_string(IW) + " -> " +
                    std::to_string(c.oc) + "ch, " + std::to_string(c.kh) + "x" +
                    std::to_string(c.kw) + " s" + std::to_string(c.sh) + ")");
            }
        }
        ++case_i;
    }
}

// ============================================================
// Plan and layout contract
// ============================================================

namespace {

/// A dims-only descriptor for plan queries (no data).
TensorDesc shape_desc(std::array<int64_t, 4> s, DataType dt, TensorLayout lay) {
    TensorDesc d;
    for (int64_t v : s) { d.dims.push_back(v); }
    d.rank = 4;
    d.dtype = dt;
    d.layout = lay;
    return d;
}

}  // namespace

NNOPS_TEST(conv2d_plan_blocks) {
    using namespace nnops::backend::cpu;

    struct Case {
        std::array<int64_t, 4> ishape;   // N, IC, IH, IW
        std::array<int64_t, 4> wshape;   // OC, IC/G, KH, KW (OIHW, as authored)
    };
    const Case cases[] = {
        {{1, 128, 8, 8},  {64, 128, 1, 1}},   // 1x1: pointwise, whole group
        {{1, 40, 12, 12}, {24, 40, 3, 3}},    // 3x3: icn 16, tail 8, staged pack
        {{1, 16, 12, 12}, {24, 16, 3, 3}},    // 3x3: icn == icg, contiguous slice
        {{1, 64, 20, 20}, {64, 64, 9, 9}},    // 9x9: the rank-1 rung
    };

    for (const auto& c : cases) {
        Conv2DAttributes attrs;
        attrs.kernel_size = {c.wshape[2], c.wshape[3]};

        const std::array<int64_t, 4> w_hwio = {
            c.wshape[2], c.wshape[3], c.wshape[1], c.wshape[0]};
        // Channel-last activation and output dims.
        const std::array<int64_t, 4> in_cl = {
            c.ishape[0], c.ishape[2], c.ishape[3], c.ishape[1]};
        const TensorDesc ins[] = {shape_desc(in_cl, DataType::f32, TensorLayout::NHWC),
                                  shape_desc(w_hwio, DataType::f32, TensorLayout::HWIO)};
        const int64_t OH = c.ishape[2] - c.wshape[2] + 1;
        const int64_t OW = c.ishape[3] - c.wshape[3] + 1;
        const TensorDesc outs[] = {
            shape_desc({c.ishape[0], OH, OW, c.wshape[0]}, DataType::f32,
                       TensorLayout::NHWC)};

        const auto plan = get_conv2d_implicit_gemm_plan(attrs, ins, outs, /*num_threads=*/1, false);

        NNOPS_EXPECT_TRUE(plan.workspace_size > 0);
        // The float SME route works in 32-row ZA tiles; its gate is 32 output
        // channels per group. Every other route takes a whole row run for a
        // pointwise conv — the walk over the packed B panel set is a larger
        // share than the MMA there — and the 24-row tile for a multi-tap one.
        const bool sme_route = nnops::backend::cpu::aarch64::available_sme() &&
                               c.wshape[0] >= 32;
        const int64_t want_m_block =
            sme_route ? int64_t{32} : (plan.pointwise ? int64_t{256} : int64_t{24});
        NNOPS_EXPECT_EQ(plan.m_block, want_m_block);
        NNOPS_EXPECT_TRUE(plan.icn_block >= 1 && plan.icn_block <= c.wshape[1]);
        // A raw filter's plan geometry is the NEON panel set even when the ZA
        // route runs, so the oc tile is not rounded to 32 here.
        NNOPS_EXPECT_EQ(plan.ocn_block, std::min<int64_t>(512, c.wshape[0]));
        // 1x1: A is the input row, no gather buffer and no tap-major staging.
        if (c.wshape[2] == 1) {
            NNOPS_EXPECT_TRUE(plan.pointwise);
            NNOPS_EXPECT_EQ(plan.a_size, int64_t{0});
            NNOPS_EXPECT_EQ(plan.stage_size, int64_t{0});
        } else {
            NNOPS_EXPECT_FALSE(plan.pointwise);
            NNOPS_EXPECT_TRUE(plan.a_size > 0);
            // The tap-major staging tile belongs to a task that packs: a filter
            // packed once per call (shared, or prepacked by the caller) never
            // restages.
            NNOPS_EXPECT_EQ(plan.stage_size > 0, plan.pack_size > 0);
        }
    }

    // The shared prepack is worth it while the packed weight fits the 8 MiB
    // cap; a 512x512x3x3 f32 filter (~9 MB packed) falls back to a per-task
    // pack.
    {
        Conv2DAttributes attrs;
        attrs.kernel_size = {3, 3};
        const TensorDesc small_ins[] = {
            shape_desc({1, 16, 16, 128}, DataType::f32, TensorLayout::NHWC),
            shape_desc({3, 3, 128, 128}, DataType::f32, TensorLayout::HWIO)};
        const TensorDesc small_outs[] = {
            shape_desc({1, 14, 14, 128}, DataType::f32, TensorLayout::NHWC)};
        const auto small = get_conv2d_implicit_gemm_plan(attrs, small_ins, small_outs, 1, false);
        NNOPS_EXPECT_TRUE(small.shared_elems > 0);
        NNOPS_EXPECT_EQ(small.pack_size, int64_t{0});

        const TensorDesc big_ins[] = {
            shape_desc({1, 8, 8, 512}, DataType::f32, TensorLayout::NHWC),
            shape_desc({3, 3, 512, 512}, DataType::f32, TensorLayout::HWIO)};
        const TensorDesc big_outs[] = {
            shape_desc({1, 6, 6, 512}, DataType::f32, TensorLayout::NHWC)};
        const auto big = get_conv2d_implicit_gemm_plan(attrs, big_ins, big_outs, 1, false);
        NNOPS_EXPECT_EQ(big.shared_elems, int64_t{0});
        NNOPS_EXPECT_TRUE(big.pack_size > 0);
    }
}

NNOPS_TEST(conv2d_layout_pairing) {
    // Only NHWC is supported: the activation must be NHWC and the filter HWIO
    // (or one of its packed forms). A dense descriptor is a caller error,
    // not something to guess at with a per-call weight reshape.
    const int64_t ishape[] = {1, 4, 8, 8};
    const int64_t wshape[] = {3, 3, 4, 8};   // HWIO [KH][KW][IC/G][OC]
    std::vector<float> in_buf(4 * 8 * 8, 0.0f);
    std::vector<float> w_buf(8 * 4 * 9, 0.0f);

    Conv2DAttributes attrs;
    attrs.kernel_size = {3, 3};


    auto compute_with = [&](TensorLayout in_lay, TensorLayout w_lay) {
        TensorView in(ishape, DataType::f32, in_buf.data(), in_lay);
        TensorView wt(wshape, DataType::f32, w_buf.data(), w_lay);
        const TensorDesc descs[] = {in.desc(), wt.desc()};
        const auto outs = conv_out_desc(attrs, descs);
        std::vector<float> out_buf(static_cast<size_t>(outs[0].numel()), 0.0f);
        auto out = test::make_channel_first(outs[0], out_buf.data());
        const TensorView ins[] = {in, wt};
        return conv_run(attrs, out, ins);
    };

    NNOPS_EXPECT_TRUE(is_ok(compute_with(TensorLayout::NHWC, TensorLayout::HWIO)));
    NNOPS_EXPECT_EQ(compute_with(TensorLayout::Dense, TensorLayout::Dense),
                    Status::invalid_argument);
    NNOPS_EXPECT_EQ(compute_with(TensorLayout::NHWC, TensorLayout::Dense),
                    Status::invalid_argument);
    NNOPS_EXPECT_EQ(compute_with(TensorLayout::Dense, TensorLayout::HWIO),
                    Status::invalid_argument);
}

// ============================================================
// Quantized route
// ============================================================

namespace {

struct QCase {
    std::array<int64_t, 4> ishape = {1, 1, 3, 3};  // N, IC, IH, IW
    std::array<int64_t, 4> wshape = {1, 1, 2, 2};  // OC, IC/G, KH, KW (OIHW)
    int64_t kh = 2, kw = 2, sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1;
    /// Trailing pads; -1 means symmetric (same as ph/pw). A case with either
    /// set runs the explicit ONNX pads form.
    int64_t peh = -1, pew = -1;
    int64_t groups = 1;
    DataType act = DataType::s8;      // activation storage / dtype
    DataType out = DataType::f32;     // output dtype
    DataType act_q = DataType::s8;    // act_quant_dtype (fp activations only)
    bool bias = false;
    bool asym_w = false;              // per-channel weight zero point != 0
    float s_x = 0.0078125f;           // 1/128 — exact in binary
    int32_t zp_x = 0;
    float s_out = 0.03125f;
    int32_t zp_out = 0;
    EpilogueActivateType ep = EpilogueActivateType::None;
    /// Conv2DAttributes::AutoPad as its integer; the padding fields stay the
    /// resolved leading pads for the reference.
    int64_t auto_pad = 0;
    uint64_t seed = 1;
};

/// Run one quantized case through the kernel and the OIHW reference on the
/// same stored values, and require agreement: an integer
/// destination bit for bit, an fp one within a small relative tolerance (a
/// last-bit dequant difference is not worth failing on). @p packed_w repeats
/// the call with a prepacked filter and requires it byte for byte.
std::string run_q_case(const QCase& c, const ComputeContext& ctx = {},
                       bool exact = false, bool packed_w = false, int int_tol = 0)
{
    const int64_t N = c.ishape[0], IC = c.ishape[1];
    const int64_t IH = c.ishape[2], IW = c.ishape[3];
    const int64_t OC = c.wshape[0], ICG = c.wshape[1];
    const bool is_u8 = c.act == DataType::u8;
    const bool int_out = c.out == DataType::s8 || c.out == DataType::u8;
    const size_t esz = elem_size(c.act);
    const int64_t ish[] = {N, IC, IH, IW};                // NCHW: the reference
    const int64_t ish_cl[] = {N, IH, IW, IC};             // NHWC: the kernel
    const int64_t wsh[] = {OC, ICG, c.kh, c.kw};          // OIHW: the reference
    const int64_t wsh_cl[] = {c.kh, c.kw, ICG, OC};       // HWIO: the kernel
    const int64_t bsh[] = {OC};

    std::vector<float> act_channel_first(static_cast<size_t>(N * IC * IH * IW));
    {
        test::XorShift128 rng(c.seed);
        rng.fill_float(act_channel_first.data(), static_cast<int64_t>(act_channel_first.size()), -1.0f, 1.0f);
    }
    const auto act_nhwc = test::channel_first_to_channel_last<float>(act_channel_first, N, IC, IH, IW);

    auto store_act = [&](const std::vector<float>& v) {
        std::vector<uint8_t> dst(v.size() * esz);
        const float inv = 1.0f / c.s_x;
        for (size_t i = 0; i < v.size(); ++i) {
            if (c.act == DataType::f32) {
                reinterpret_cast<float*>(dst.data())[i] = v[i];
            } else if (c.act == DataType::f16) {
                reinterpret_cast<half*>(dst.data())[i] = float_to_half(v[i]);
            } else {
                dst[i] = static_cast<uint8_t>(quant_int(v[i], inv, c.zp_x, is_u8));
            }
        }
        return dst;
    };
    auto act_ref = store_act(act_channel_first);
    auto act_op  = store_act(act_nhwc);

    std::vector<int8_t> w_oihw(static_cast<size_t>(OC * ICG * c.kh * c.kw));
    {
        test::XorShift128 rng(c.seed + 1);
        for (auto& v : w_oihw) {
            v = static_cast<int8_t>(quant_int(rng.next_float(-1.0f, 1.0f), 127.0f, 0, false));
        }
    }
    auto w_hwio = test::oihw_to_hwio<int8_t>(w_oihw, OC, ICG, c.kh, c.kw);

    // Bias: the output dtype on an fp destination, int32 on an integer one.
    std::vector<uint8_t> bias_buf;
    if (c.bias) {
        bias_buf.resize(static_cast<size_t>(OC) * (int_out ? sizeof(int32_t) : elem_size(c.out)));
        test::XorShift128 rng(c.seed + 2);
        for (int64_t oc = 0; oc < OC; ++oc) {
            if (int_out) {
                reinterpret_cast<int32_t*>(bias_buf.data())[oc] =
                    static_cast<int32_t>(rng.next_float(-1500.0f, 1500.0f));
                continue;
            }
            const float b = rng.next_float(-0.5f, 0.5f);
            if (c.out == DataType::f16) {
                reinterpret_cast<half*>(bias_buf.data())[oc] = float_to_half(b);
            } else {
                reinterpret_cast<float*>(bias_buf.data())[oc] = b;
            }
        }
    }

    const QuantParams qa = per_tensor(c.s_x, c.zp_x);
    std::vector<float>   w_s(static_cast<size_t>(OC));
    std::vector<int32_t> w_zp(static_cast<size_t>(OC));
    for (int64_t oc = 0; oc < OC; ++oc) {
        w_s[static_cast<size_t>(oc)] = 0.01f * static_cast<float>(1 + oc % 5);
        w_zp[static_cast<size_t>(oc)] =
            c.asym_w ? static_cast<int32_t>(-40 + (oc * 7) % 60) : 0;
    }
    const QuantParams qw = per_channel(w_s.data(), w_zp.data(), OC);
    const QuantParams qo = int_out ? per_tensor(c.s_out, c.zp_out) : QuantParams{};

    Conv2DAttributes attrs;
    attrs.kernel_size = {c.kh, c.kw};
    attrs.stride = {c.sh, c.sw};
    attrs.dilation = {c.dh, c.dw};
    attrs.padding = {c.ph, c.pw};
    attrs.padding_begin = {c.ph, c.pw};
    attrs.padding_end = {c.peh >= 0 ? c.peh : c.ph, c.pew >= 0 ? c.pew : c.pw};
    attrs.auto_pad = static_cast<Conv2DAttributes::AutoPad>(c.auto_pad);
    attrs.groups = c.groups;
    attrs.epilogue.type = c.ep;
    attrs.output_dtype = c.out;
    attrs.act_quant_dtype = c.act_q;


    TensorView ref_in(std::span<const int64_t>(ish, 4), c.act,
                      act_ref.data(), TensorLayout::Dense, qa);
    TensorView ref_w(std::span<const int64_t>(wsh, 4), DataType::s8,
                     w_oihw.data(), TensorLayout::Dense, qw);
    const DataType bdt = int_out ? DataType::s32 : c.out;
    TensorView ref_b(bsh, bdt, bias_buf.empty() ? nullptr : bias_buf.data());

    std::vector<TensorView> ref_ins = {ref_in, ref_w};
    if (c.bias) { ref_ins.push_back(ref_b); }
    // Shape inference speaks channel-last whatever the storage, so the query
    // uses the NHWC dims while the reference keeps the dense tensors.
    TensorDesc in_for_shape = ref_in.desc();
    in_for_shape.dims = std::span<const int64_t>(ish_cl, 4);
    in_for_shape.layout = TensorLayout::NHWC;
    std::vector<TensorDesc> ref_descs = {in_for_shape};
    for (size_t i = 1; i < ref_ins.size(); ++i) { ref_descs.push_back(ref_ins[i].desc()); }
    const auto od = conv_out_desc(attrs, ref_descs);

    // [N, OH, OW, OC]
    const int64_t OH = od[0].dims[1], OW = od[0].dims[2];
    const int64_t out_n = od[0].numel();
    const DataType odt = od[0].dtype;
    // The reference reads and writes dense [N, OC, OH, OW].
    const int64_t ref_dims[] = {N, OC, OH, OW};

    std::vector<uint8_t> ref_buf(od[0].nbytes(), 0);
    {
        auto ref_out = TensorView(std::span<const int64_t>(ref_dims, 4), odt,
                                  ref_buf.data(), TensorLayout::Dense, qo);
        nnops::backend::cpu::reference::conv2d_int8_ref(attrs, ref_out, ref_ins, ctx);
    }

    TensorView op_in(std::span<const int64_t>(ish_cl, 4), c.act,
                     act_op.data(), TensorLayout::NHWC, qa);
    TensorView op_w(std::span<const int64_t>(wsh_cl, 4), DataType::s8,
                    w_hwio.data(), TensorLayout::HWIO, qw);
    TensorView op_b(bsh, bdt, bias_buf.empty() ? nullptr : bias_buf.data());
    std::vector<TensorView> op_ins = {op_in, op_w};
    if (c.bias) { op_ins.push_back(op_b); }
    std::vector<TensorDesc> op_descs;
    for (const auto& v : op_ins) { op_descs.push_back(v.desc()); }
    const auto od2 = conv_out_desc(attrs, op_descs);
    if (od2[0].layout != TensorLayout::NHWC) { return "output layout is not NHWC"; }
    if (od2[0].dtype != odt || od2[0].numel() != out_n) { return "output desc mismatch"; }

    std::vector<uint8_t> op_buf(od2[0].nbytes(), 0);
    {
        auto op_out = TensorView(std::span<const int64_t>(od2[0].dims.data(), 4), odt,
                                 op_buf.data(), TensorLayout::NHWC, qo);
        const Status st = conv_run(attrs, op_out, op_ins, ctx);
        if (!is_ok(st)) { return std::string("kernel returned ") + to_string(st); }
    }

    if (packed_w) {
        TensorView q;
        const TensorView wq[] = {op_w};
        TensorView oq[] = {q};
        prepack_into(attrs, wq, oq);
        q = oq[0];
        // The direct stem kernel reads the raw filter, so the tiny filter
        // queries no blob on a NEON backend — the raw call above covers that
        // route. The ZA route takes a wide enough filter into its own blob;
        // the rest keeps the NEON panels.
        if (q.rank() != 0) {
            if (q.layout() != TensorLayout::PackedHWIO &&
                q.layout() != TensorLayout::PackedHWIOSme) {
                return "a quantized HWIO filter did not query a packed conv layout";
            }
            std::vector<int8_t> blob(q.storage_bytes());
            TensorView pv(q.shape_span(), q.data_type(), blob.data(), q.pitch(),
                          q.layout(), q.quant_params());
            const TensorView wf[] = {op_w};
            TensorView of[] = {pv};
            prepack_into(attrs, wf, of);

            std::vector<TensorView> p_ins = op_ins;
            p_ins[1] = pv;
            std::vector<uint8_t> p_buf(od2[0].nbytes(), 0);
            auto p_out = TensorView(std::span<const int64_t>(od2[0].dims.data(), 4), odt,
                                    p_buf.data(), TensorLayout::NHWC, qo);
            const Status st = conv_run(attrs, p_out, p_ins, ctx);
            if (!is_ok(st)) {
                return std::string("packed kernel returned ") + to_string(st);
            }
            if (std::memcmp(op_buf.data(), p_buf.data(), op_buf.size()) != 0) {
                return "the prepacked filter's output differs from the raw filter's";
            }
        }
    }

    auto compare = [&](auto tag) -> std::string {
        using T = decltype(tag);
        const T* src = reinterpret_cast<const T*>(op_buf.data());
        std::vector<T> nhwc(src, src + out_n);
        const auto got = test::channel_last_to_channel_first<T>(nhwc, N, OC, OH, OW);
        const T* want = reinterpret_cast<const T*>(ref_buf.data());
        int64_t nbad = 0;
        int64_t first = -1;
        for (int64_t i = 0; i < out_n; ++i) {
            const float a = as_float(got[static_cast<size_t>(i)]);
            const float b = as_float(want[i]);
            // An integer destination is bit-exact unless the case says the
            // epilogue may move a code at a rounding tie (a transcendental
            // activation now rides the vector form).
            const bool same = int_out && int_tol > 0
                ? (std::abs(a - b) <= float(int_tol))
                : (exact || int_out)
                      ? (a == b)
                      : (std::abs(a - b) <= 1e-5f * std::max(1.0f, std::abs(b)));
            if (!same) {
                if (first < 0) { first = i; }
                ++nbad;
            }
        }
        if (nbad == 0) { return {}; }
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "%lld of %lld elements differ (first at %lld: kernel %.9g, ref %.9g)",
                      static_cast<long long>(nbad), static_cast<long long>(out_n),
                      static_cast<long long>(first),
                      double(as_float(got[static_cast<size_t>(first)])),
                      double(as_float(want[first])));
        return msg;
    };

    if (odt == DataType::f32)   { return compare(float{}); }
    if (odt == DataType::f16)   { return compare(half{}); }
    if (odt == DataType::s8)    { return compare(int8_t{}); }
    return compare(uint8_t{});
}

/// Run a case and throw with the diagnostic when the routes disagree.
void expect_q_match(const QCase& c, int idx, const ComputeContext& ctx = {},
                    bool exact = false, bool packed_w = false, int int_tol = 0)
{
    const std::string diff = run_q_case(c, ctx, exact, packed_w, int_tol);
    if (!diff.empty()) {
        throw std::runtime_error("conv2d int8 vs reference (case " +
                                 std::to_string(idx) + "): " + diff);
    }
}

}  // namespace

NNOPS_TEST(conv2d_i8_hand_exact) {
    // The hand case, in NHWC/HWIO orders:
    //   input  [1,1,3,3] = 1 2 3 / 4 5 6 / 7 8 9     s8, zp_x = 2,  s_x = 0.25
    //   weight [KH,KW,IC,OC] = [2,2,1,1] = 1 -1 / 2 0    s8, zp_w = 1,  s_w = 0.5
    //   accumulators  -1, -3, -7, -9   →  -0.125, -0.375, -0.875, -1.125
    const int64_t ishape[] = {1, 3, 3, 1};   // [N, H, W, C]
    const int64_t wshape[] = {2, 2, 1, 1};

    std::vector<int8_t> in = {1, 2, 3, 4, 5, 6, 7, 8, 9};   // [h][w][c], c == 1
    std::vector<int8_t> wt = {1, -1, 2, 0};                 // [kh][kw][ic][oc]
    std::vector<float>  ws = {0.5f};
    std::vector<int32_t> wz = {1};

    Conv2DAttributes attrs;
    attrs.kernel_size = {2, 2};
    attrs.stride = {1, 1};
    attrs.padding = {0, 0};

    TensorView input(ishape, DataType::s8, in.data(), TensorLayout::NHWC,
                     per_tensor(0.25f, 2));
    TensorView weight(wshape, DataType::s8, wt.data(), TensorLayout::HWIO,
                      per_channel(ws.data(), wz.data(), 1));

    const TensorDesc descs[] = {input.desc(), weight.desc()};
    auto outs = conv_out_desc(attrs, descs);
    NNOPS_EXPECT_EQ(outs[0].layout, TensorLayout::NHWC);
    // [N, OH, OW, OC]
    NNOPS_EXPECT_EQ(outs[0].dims[1], int64_t{2});
    NNOPS_EXPECT_EQ(outs[0].dims[2], int64_t{2});
    NNOPS_EXPECT_EQ(outs[0].dims[3], int64_t{1});

    std::vector<float> out_buf(4, 0.0f);
    auto out = test::make_channel_first(outs[0], out_buf.data());
    const TensorView ins[] = {input, weight};
    NNOPS_EXPECT_TRUE(is_ok(conv_run(attrs, out, ins)));

    const float expected[4] = {-0.125f, -0.375f, -0.875f, -1.125f};
    for (int i = 0; i < 4; ++i) {
        NNOPS_EXPECT_NEAR(out_buf[static_cast<size_t>(i)], expected[i], 1e-6f);
    }
}

NNOPS_TEST(conv2d_i8_mixed_float_refused) {
    // A quantized filter quantizes its activation per call and requantizes into
    // the same float, so a floating-point activation and output are one type.
    // conv2d_output_desc answers an fp activation with the activation's dtype
    // whatever output_dtype says; a view asking for the other float type is
    // refused rather than converted.
    const int64_t IC = 4, IH = 6, OC = 8;
    const int64_t ishape[] = {1, IH, IH, IC};   // [N, H, W, C]
    const int64_t wshape[] = {3, 3, IC, OC};    // HWIO
    const int64_t oshape[] = {1, IH - 2, IH - 2, OC};

    std::vector<float> act_f32(static_cast<size_t>(IC) * IH * IH, 0.25f);
    std::vector<half> act_f16(act_f32.size(), float_to_half(0.25f));
    std::vector<uint8_t> act_u8(act_f32.size(), 128);
    std::vector<int8_t> wt(3 * 3 * IC * OC, 3);
    std::vector<float> ws(static_cast<size_t>(OC), 0.01f);
    std::vector<int32_t> wz(static_cast<size_t>(OC), 0);
    const size_t out_n = static_cast<size_t>(OC) * (IH - 2) * (IH - 2);
    std::vector<float> out_f32(out_n, 0.f);
    std::vector<half> out_f16(out_n, float_to_half(0.f));

    Conv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.stride = {1, 1};
    attrs.padding = {0, 0};

    TensorView wv(wshape, DataType::s8, wt.data(), TensorLayout::HWIO,
                  per_channel(ws.data(), wz.data(), OC));
    auto input = [&](DataType dt) {
        switch (dt) {
        case DataType::f32:
            return TensorView(ishape, DataType::f32, act_f32.data(), TensorLayout::NHWC);
        case DataType::f16:
            return TensorView(ishape, DataType::f16, act_f16.data(), TensorLayout::NHWC);
        default:
            return TensorView(ishape, DataType::u8, act_u8.data(), TensorLayout::NHWC,
                              per_tensor(1.f / 255, 128));
        }
    };
    auto run = [&](DataType in_dt, DataType out_dt) {
        const TensorView ins[] = {input(in_dt), wv};
        TensorView out = out_dt == DataType::f16
                             ? TensorView(oshape, DataType::f16, out_f16.data(),
                                          TensorLayout::NHWC)
                             : TensorView(oshape, DataType::f32, out_f32.data(),
                                          TensorLayout::NHWC);
        return conv_run(attrs, out, ins, {});
    };

    // The matching pairs, and an integer activation with either fp output.
    NNOPS_EXPECT_EQ(run(DataType::f32, DataType::f32), Status::ok);
    NNOPS_EXPECT_EQ(run(DataType::f16, DataType::f16), Status::ok);
    NNOPS_EXPECT_EQ(run(DataType::u8, DataType::f32), Status::ok);
    NNOPS_EXPECT_EQ(run(DataType::u8, DataType::f16), Status::ok);

    // The mixed ones are not routed, not converted.
    NNOPS_EXPECT_EQ(run(DataType::f16, DataType::f32), Status::unsupported);
    NNOPS_EXPECT_EQ(run(DataType::f32, DataType::f16), Status::unsupported);

    // The descriptor already answers with the activation's dtype, which is why
    // the mixed pair only shows up when a caller hands over its own view.
    const TensorDesc f16_descs[] = {input(DataType::f16).desc(), wv.desc()};
    NNOPS_EXPECT_EQ(conv_out_desc(attrs, f16_descs)[0].dtype, DataType::f16);
}

NNOPS_TEST(conv2d_i8_matches_ref_all_routes) {
    std::vector<QCase> cases;
    auto add = [&](QCase c) { cases.push_back(c); };

    // ---- pre-quantized s8 activation, symmetric weight -------------------
    { QCase c; c.ishape = {1, 4, 8, 8}; c.wshape = {8, 4, 3, 3}; c.kh = c.kw = 3;
      add(c); }
    // ---- s8 with a nonzero zero point + zero padding ----------------------
    { QCase c; c.ishape = {2, 3, 7, 7}; c.wshape = {5, 3, 3, 3}; c.kh = c.kw = 3;
      c.ph = c.pw = 1; c.zp_x = -7; add(c); }
    // ---- u8 activation, the classic symmetric form -----------------------
    { QCase c; c.ishape = {1, 4, 8, 8}; c.wshape = {8, 4, 3, 3}; c.kh = c.kw = 3;
      c.act = DataType::u8; c.zp_x = 128; add(c); }
    // ---- u8 with an asymmetric zero point (XOR + r_b correction) ----------
    { QCase c; c.ishape = {1, 4, 9, 9}; c.wshape = {6, 4, 3, 3}; c.kh = c.kw = 3;
      c.ph = c.pw = 1; c.act = DataType::u8; c.zp_x = 173; add(c); }
    // ---- asymmetric weight zero point → the per-pixel r_a sweep runs -----
    { QCase c; c.ishape = {1, 6, 8, 8}; c.wshape = {7, 6, 3, 3}; c.kh = c.kw = 3;
      c.asym_w = true; add(c); }
    // ---- both asymmetric: every compensation term is live ----------------
    { QCase c; c.ishape = {1, 5, 7, 7}; c.wshape = {6, 5, 3, 3}; c.kh = c.kw = 3;
      c.ph = c.pw = 1; c.act = DataType::u8; c.zp_x = 130; c.asym_w = true; add(c); }
    // ---- explicit ONNX pads, different on the two ends of each axis ------
    { QCase c; c.ishape = {1, 4, 7, 8}; c.wshape = {8, 4, 3, 3}; c.kh = c.kw = 3;
      c.ph = 1; c.pw = 0; c.peh = 2; c.pew = 3; c.seed = 777; add(c); }
    // ---- u8 whose zero point does not cancel the shift (col_term) --------
    { QCase c; c.ishape = {1, 8, 6, 6}; c.wshape = {4, 8, 3, 3}; c.kh = c.kw = 3;
      c.act = DataType::u8; c.zp_x = 120; add(c); }
    // ---- fp32 activation quantized to s8 inside the plane ----------------
    { QCase c; c.ishape = {1, 4, 8, 8}; c.wshape = {8, 4, 3, 3}; c.kh = c.kw = 3;
      c.act = DataType::f32; c.act_q = DataType::s8; add(c); }
    // ---- fp32 activation quantized to u8 ---------------------------------
    { QCase c; c.ishape = {1, 4, 8, 8}; c.wshape = {8, 4, 3, 3}; c.kh = c.kw = 3;
      c.act = DataType::f32; c.act_q = DataType::u8; c.zp_x = 128; c.asym_w = true;
      add(c); }
    // ---- f16 activation with u8 storage, f16 output ----------------------
    { QCase c; c.ishape = {1, 4, 8, 8}; c.wshape = {8, 4, 3, 3}; c.kh = c.kw = 3;
      c.act = DataType::f16; c.out = DataType::f16; c.act_q = DataType::u8;
      c.zp_x = 117; add(c); }
    // ---- an fp activation ignores output_dtype: asking for f32 here still
    //      resolves to f16, so this case runs f16 → f16 (the mixed pair itself
    //      is refused; see conv2d_i8_mixed_float_refused) ------------------
    { QCase c; c.ishape = {1, 3, 6, 6}; c.wshape = {4, 3, 3, 3}; c.kh = c.kw = 3;
      c.act = DataType::f16; c.out = DataType::f32; c.act_q = DataType::s8; add(c); }
    // ---- 1x1 pointwise, pre-quantized u8 (the materialized plane) --------
    { QCase c; c.ishape = {1, 32, 6, 6}; c.wshape = {16, 32, 1, 1}; c.kh = c.kw = 1;
      c.act = DataType::u8; c.zp_x = 128; add(c); }
    // ---- 1x1 pointwise, pre-quantized s8 (read in place) ----------------
    { QCase c; c.ishape = {1, 32, 6, 6}; c.wshape = {16, 32, 1, 1}; c.kh = c.kw = 1;
      c.act = DataType::s8; c.zp_x = 0; add(c); }
    // ---- 1x1 whose channel group is not a multiple of 4 (gather, not A
    //      straight out of the row) ----------------------------------------
    { QCase c; c.ishape = {1, 30, 5, 5}; c.wshape = {12, 30, 1, 1}; c.kh = c.kw = 1;
      c.act = DataType::s8; c.asym_w = true; add(c); }
    // ---- 1x1 with an fp activation (plane + pointwise) -------------------
    { QCase c; c.ishape = {1, 16, 5, 5}; c.wshape = {12, 16, 1, 1}; c.kh = c.kw = 1;
      c.act = DataType::f32; add(c); }
    // ---- groups = 2 ------------------------------------------------------
    { QCase c; c.ishape = {1, 4, 8, 8}; c.wshape = {8, 2, 3, 3}; c.kh = c.kw = 3;
      c.groups = 2; add(c); }
    // ---- groups = 4, u8 --------------------------------------------------
    { QCase c; c.ishape = {1, 8, 8, 8}; c.wshape = {16, 2, 3, 3}; c.kh = c.kw = 3;
      c.groups = 4; c.act = DataType::u8; c.zp_x = 120; add(c); }
    // ---- depthwise (ic_per_group 1) --------------------------------------
    { QCase c; c.ishape = {1, 6, 7, 7}; c.wshape = {6, 1, 3, 3}; c.kh = c.kw = 3;
      c.ph = c.pw = 1; c.groups = 6; add(c); }
    // ---- stride 2 + dilation 2 -------------------------------------------
    { QCase c; c.ishape = {1, 4, 16, 16}; c.wshape = {8, 4, 3, 3}; c.kh = c.kw = 3;
      c.sh = c.sw = 2; c.dh = c.dw = 2; c.ph = c.pw = 1; c.zp_x = 3; c.asym_w = true;
      add(c); }
    // ---- several ic blocks with a tail (40 = 2 · 16 + 8); OC 160 is under
    //      kOcnSingleCap, so it stays one block -----------------------------
    { QCase c; c.ishape = {1, 40, 12, 12}; c.wshape = {160, 40, 3, 3}; c.kh = c.kw = 3;
      c.act = DataType::u8; c.zp_x = 128; c.asym_w = true; c.bias = true;
      c.ep = EpilogueActivateType::Relu6; add(c); }
    // ---- batch 2 with bias + sigmoid, fp activation ----------------------
    { QCase c; c.ishape = {2, 8, 9, 9}; c.wshape = {12, 8, 3, 3}; c.kh = c.kw = 3;
      c.act = DataType::f32; c.bias = true; c.ep = EpilogueActivateType::Sigmoid;
      add(c); }
    // ---- a 5x5 and a 7x7 at narrow IC: the whole group per k block -------
    { QCase c; c.ishape = {1, 8, 16, 16}; c.wshape = {16, 8, 5, 5}; c.kh = c.kw = 5;
      c.ph = c.pw = 2; c.act = DataType::u8; c.zp_x = 128; c.asym_w = true; add(c); }
    { QCase c; c.ishape = {1, 4, 14, 14}; c.wshape = {8, 4, 7, 7}; c.kh = c.kw = 7;
      c.ph = c.pw = 3; add(c); }
    // ---- a 1x1 at unit stride: the whole 40-channel group in one K pass ---
    { QCase c; c.ishape = {1, 40, 6, 6}; c.wshape = {64, 40, 1, 1}; c.kh = c.kw = 1;
      c.act = DataType::u8; c.zp_x = 128; c.asym_w = true; add(c); }
    // ---- f16 output with bias -------------------------------------------
    { QCase c; c.ishape = {1, 8, 8, 8}; c.wshape = {8, 8, 3, 3}; c.kh = c.kw = 3;
      c.act = DataType::f16; c.out = DataType::f16; c.bias = true; add(c); }
    // ---- icn_block boundaries: the quantized route takes the whole group as
    //      one K block, so these are the widths that leave a 1-channel k tail
    //      and the kdim4 rounding of a non-multiple-of-four K --------------
    { QCase c; c.ishape = {1, 33, 12, 12}; c.wshape = {24, 33, 3, 3}; c.kh = c.kw = 3;
      c.asym_w = true; c.bias = true; add(c); }
    // ---- a 5x5 over 16 channels: kdim 400, and the whole group in one pass
    { QCase c; c.ishape = {1, 16, 16, 16}; c.wshape = {16, 16, 5, 5}; c.kh = c.kw = 5;
      c.ph = c.pw = 2; c.act = DataType::u8; c.zp_x = 128; add(c); }
    // ---- a 7x7 over 8 channels, and a 9x9 over 4: the widest gathers -----
    { QCase c; c.ishape = {1, 8, 12, 12}; c.wshape = {8, 8, 7, 7}; c.kh = c.kw = 7;
      c.ph = c.pw = 3; add(c); }
    { QCase c; c.ishape = {1, 4, 20, 20}; c.wshape = {8, 4, 9, 9}; c.kh = c.kw = 9;
      c.ph = c.pw = 4; c.asym_w = true; add(c); }
    // ---- OC past kOcnSingleCap 192: two balanced filter blocks -----------
    { QCase c; c.ishape = {1, 12, 12, 12}; c.wshape = {200, 12, 3, 3};
      c.kh = c.kw = 3; c.ph = c.pw = 1; c.act = DataType::u8; c.zp_x = 128;
      c.asym_w = true; c.bias = true; add(c); }
    // ---- OC 40 is below the SME gate (64), so this one stays on the
    //      generic int8 route even on an SME host -------------------------
    { QCase c; c.ishape = {1, 16, 14, 14}; c.wshape = {40, 16, 3, 3};
      c.kh = c.kw = 3; c.ph = c.pw = 1; c.asym_w = true; add(c); }

    for (size_t i = 0; i < cases.size(); ++i) {
        cases[i].seed = 1000 + i;
        expect_q_match(cases[i], static_cast<int>(i));
    }
}

NNOPS_TEST(conv2d_i8_neon_route_matches_ref) {
    // On an SME host a wide-OC s8 filter takes the ZA route before the plan is
    // even built, so the generic int8 route loses its end-to-end coverage
    // there. Pin SME off for these shapes: OC 64 is exactly the SME gate, 128
    // is two 64-column blocks, and 200 crosses kOcnSingleCap. The int_out case
    // takes the generic int8 epilogue (the fused requantizing store is SME-only).
    const int prev = nnops::detail::disable_sme.exchange(1, std::memory_order_relaxed);
    struct SmeRestore {
        int previous;
        ~SmeRestore() { nnops::detail::disable_sme.store(previous, std::memory_order_relaxed); }
    } restore{prev};

    struct Case { int64_t IC, IH, IW, OC; DataType out; bool asym; bool u8; };
    const Case cases[] = {
        {16, 12, 12, 64, DataType::f32, false, false},
        {16, 12, 12, 128, DataType::f32, true, true},
        {12, 12, 12, 200, DataType::s8, true, true},
        {32, 6, 6, 96, DataType::f32, false, false},
    };
    for (size_t i = 0; i < std::size(cases); ++i) {
        QCase c;
        c.ishape = {1, cases[i].IC, cases[i].IH, cases[i].IW};
        c.wshape = {cases[i].OC, cases[i].IC, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        c.act = cases[i].u8 ? DataType::u8 : DataType::s8;
        c.zp_x = cases[i].u8 ? 128 : 0;
        c.asym_w = cases[i].asym;
        c.bias = true;
        c.out = cases[i].out;
        c.ep = EpilogueActivateType::Relu6;
        c.seed = 5000 + i;
        expect_q_match(c, static_cast<int>(i), {}, /*exact=*/cases[i].out == DataType::s8);
    }
}

// The quantized tiny filter: at most four input channels under a square
// 3x3/5x5/7x7 runs the direct plane kernel (simd_stem_conv.hpp) instead of the
// gather plus MMA — no gather, no panel, and the requantizing store fused in.
// SME is pinned off, since an SME machine keeps the ZA GEMM for these shapes
// (as the float stem does). The cases are the float stem list, quantized:
// every one crosses the kernel's tap, stride, dilation and OC-block tails, and
// an s8 destination has to agree with the reference bit for bit.
NNOPS_TEST(conv2d_i8_stem_matches_ref) {
    const int prev = nnops::detail::disable_sme.exchange(1, std::memory_order_relaxed);
    struct SmeRestore {
        int previous;
        ~SmeRestore() { nnops::detail::disable_sme.store(previous, std::memory_order_relaxed); }
    } restore{prev};

    struct Case {
        int64_t IC, IH, IW, OC, K, S, P, D;
        bool u8, bias, u8out;
        EpilogueActivateType ep;
    };
    const Case cases[] = {
        {3, 32, 32, 32, 3, 2, 1, 1, false, true, false, EpilogueActivateType::None},
        // The ResNet stem, 7x7 over three channels: 37 k groups of twelve.
        {3, 32, 32, 64, 7, 2, 3, 1, false, true, false, EpilogueActivateType::None},
        // u8 in (the +128 shift is the zero point's, not a term), OC 32 = two
        // full sixteen-channel blocks, bias and Relu.
        {4, 16, 16, 32, 3, 1, 1, 1, true, true, true, EpilogueActivateType::Relu},
        // IC 1 and no bias at all.
        {1, 17, 19, 16, 3, 1, 1, 1, false, false, false, EpilogueActivateType::None},
        // One-axis padding and a 5x5.
        {2, 15, 18, 16, 5, 1, 1, 1, false, true, false, EpilogueActivateType::None},
        // No padding with dilation, and OC 24 leaves three groups in the tail.
        {4, 11, 13, 24, 3, 1, 0, 2, false, true, false, EpilogueActivateType::None},
        // One four-channel group only.
        {3, 9, 9, 4, 3, 1, 1, 1, true, true, true, EpilogueActivateType::Relu},
    };
    for (size_t i = 0; i < std::size(cases); ++i) {
        const Case& s = cases[i];
        QCase c;
        c.ishape = {1, s.IC, s.IH, s.IW};
        c.wshape = {s.OC, s.IC, s.K, s.K};
        c.kh = c.kw = s.K;
        c.sh = c.sw = s.S;
        c.ph = c.pw = s.P;
        c.dh = c.dw = s.D;
        c.act = s.u8 ? DataType::u8 : DataType::s8;
        c.zp_x = s.u8 ? 128 : 0;
        c.out = s.u8out ? DataType::u8 : DataType::s8;
        c.zp_out = s.u8out ? 128 : 0;
        c.bias = s.bias;
        c.ep = s.ep;
        c.seed = 7300 + i;
        expect_q_match(c, static_cast<int>(i), {}, /*exact=*/true);
    }
}

NNOPS_TEST(conv2d_i8_prepacked_filter) {
    // Every compensation term reads the packed per-channel sums on a different
    // path, so each gets a case.
    std::vector<QCase> cases;
    auto add = [&](QCase c) { cases.push_back(c); };

    // nothing to compensate: sums are never read
    { QCase c; c.ishape = {1, 4, 8, 8}; c.wshape = {8, 4, 3, 3}; c.kh = c.kw = 3;
      add(c); }
    // u8 whose zero point does not cancel the shift (the column term)
    { QCase c; c.ishape = {1, 8, 6, 6}; c.wshape = {4, 8, 3, 3}; c.kh = c.kw = 3;
      c.act = DataType::u8; c.zp_x = 120; add(c); }
    // asymmetric weight zero point: the per-pixel r_b sweep
    { QCase c; c.ishape = {1, 6, 8, 8}; c.wshape = {7, 6, 3, 3}; c.kh = c.kw = 3;
      c.asym_w = true; add(c); }
    // both terms live, with a nonlinear epilogue
    { QCase c; c.ishape = {1, 5, 7, 7}; c.wshape = {6, 5, 3, 3}; c.kh = c.kw = 3;
      c.ph = c.pw = 1; c.act = DataType::u8; c.zp_x = 130; c.asym_w = true;
      c.ep = EpilogueActivateType::Relu6; add(c); }
    // groups 4
    { QCase c; c.ishape = {1, 8, 8, 8}; c.wshape = {16, 2, 3, 3}; c.kh = c.kw = 3;
      c.groups = 4; c.act = DataType::u8; c.zp_x = 120; add(c); }
    // 1x1 pointwise, pre-quantized
    { QCase c; c.ishape = {1, 32, 6, 6}; c.wshape = {16, 32, 1, 1}; c.kh = c.kw = 1;
      c.act = DataType::s8; add(c); }
    // an ic tail (40 = 2 · 16 + 8) with OC 160 kept as one block
    { QCase c; c.ishape = {1, 40, 12, 12}; c.wshape = {160, 40, 3, 3}; c.kh = c.kw = 3;
      c.act = DataType::u8; c.zp_x = 128; c.asym_w = true; c.bias = true; add(c); }
    // an integer destination: the requant reads the sums folded into the bias
    { QCase c; c.ishape = {1, 8, 8, 8}; c.wshape = {12, 8, 3, 3}; c.kh = c.kw = 3;
      c.out = DataType::s8; c.asym_w = true; c.bias = true; add(c); }
    // fp activation on the materialized plane
    { QCase c; c.ishape = {1, 4, 8, 8}; c.wshape = {8, 4, 3, 3}; c.kh = c.kw = 3;
      c.act = DataType::f32; c.act_q = DataType::u8; c.zp_x = 128; add(c); }
    // a 7x7 with IC 4: the whole group per k block
    { QCase c; c.ishape = {1, 4, 14, 14}; c.wshape = {8, 4, 7, 7}; c.kh = c.kw = 7;
      c.ph = c.pw = 3; c.asym_w = true; add(c); }

    for (size_t i = 0; i < cases.size(); ++i) {
        cases[i].seed = 3000 + i;
        expect_q_match(cases[i], static_cast<int>(i), {}, /*exact=*/true,
                       /*packed_w=*/true);
    }
}

NNOPS_TEST(conv2d_i8_stem_prepack_query) {
#if defined(NNOPS_ARCH_AARCH64)
    // The direct int8 kernel reads the raw filter, so a stem-shaped quantized
    // filter must query no blob on a NEON backend — a blob would steer
    // compute() off the kernel. A 7x7 and an fp destination keep the GEMM and
    // still query one.
    const int prev = nnops::detail::disable_sme.exchange(1, std::memory_order_relaxed);
    struct SmeRestore {
        int previous;
        ~SmeRestore() { nnops::detail::disable_sme.store(previous, std::memory_order_relaxed); }
    } restore{prev};

    auto packed_rank = [](int64_t k, int64_t ic, int64_t oc, DataType out) {
        const int64_t wsh[] = {k, k, ic, oc};
        std::vector<int8_t> wt(static_cast<size_t>(k * k * ic * oc), 1);
        std::vector<float> ws(static_cast<size_t>(oc), 0.5f);
        std::vector<int32_t> wz(static_cast<size_t>(oc), 0);
        TensorView weight(wsh, DataType::s8, wt.data(), TensorLayout::HWIO,
                          per_channel(ws.data(), wz.data(), oc));
        Conv2DAttributes attrs;
        attrs.kernel_size = {k, k};
        attrs.stride = {1, 1};
        attrs.padding = {k / 2, k / 2};
        attrs.output_dtype = out;
        const TensorView wq[] = {weight};
        TensorView q;
        TensorView oq[] = {q};
        prepack_into(attrs, wq, oq);
        return oq[0].rank();
    };

    NNOPS_EXPECT_EQ(packed_rank(3, 3, 64, DataType::s8), int64_t{0});
    NNOPS_EXPECT_EQ(packed_rank(5, 4, 32, DataType::u8), int64_t{0});
    NNOPS_EXPECT_TRUE(packed_rank(7, 3, 64, DataType::s8) != 0);
    // An fp destination leaves the int8 GEMM in place, so the blob is worth
    // building even under a square 3x3.
    NNOPS_EXPECT_TRUE(packed_rank(3, 3, 64, DataType::f32) != 0);
#endif
}

NNOPS_TEST(conv2d_i8_epilogues) {
    const EpilogueActivateType eps[] = {
        EpilogueActivateType::None,      EpilogueActivateType::Relu,
        EpilogueActivateType::Relu6,     EpilogueActivateType::Gelu,
        EpilogueActivateType::Sigmoid,   EpilogueActivateType::Tanh,
        EpilogueActivateType::LeakyRelu, EpilogueActivateType::Silu,
        EpilogueActivateType::HardSwish, EpilogueActivateType::Elu,
    };
    int idx = 0;
    for (auto ep : eps) {
        for (int with_bias = 0; with_bias < 2; ++with_bias) {
            QCase c;
            c.ishape = {1, 6, 7, 7};
            c.wshape = {8, 6, 3, 3};
            c.kh = c.kw = 3;
            c.ph = c.pw = 1;
            c.act = DataType::s8;
            c.zp_x = -5;
            c.asym_w = true;
            c.bias = with_bias != 0;
            c.ep = ep;
            c.seed = static_cast<uint64_t>(2000 + idx);
            // The transcendentals on an fp destination ride the vector
            // epilogue — the form the fp write-back routes already apply — so
            // they compare at that route's tolerance, the rule that moved
            // GeluExact first; the exact forms stay bit for bit.
            const bool exact = ep == EpilogueActivateType::None ||
                               ep == EpilogueActivateType::Relu ||
                               ep == EpilogueActivateType::Relu6 ||
                               ep == EpilogueActivateType::LeakyRelu ||
                               ep == EpilogueActivateType::HardSwish;
            expect_q_match(c, idx++, {}, exact);
        }
    }
}

NNOPS_TEST(conv2d_i8_pointwise_tiles) {
    // The pointwise int8 route walks a whole row run per tile (the tile loop
    // clamps to the row tail and re-splits a short one), and its channel block
    // need not be a multiple of four (the gather path). The cases cross the
    // 256-row tile with a tail, span several tiles, use a width of one, an OC
    // beyond one 16-column panel and a live sub-vector tail; the last two put
    // a transcendental activation on an integer destination, where the vector
    // epilogue may move a code at a rounding tie (hence the one-code
    // tolerance).
    struct Case {
        int64_t IC, IH, IW, OC;
        DataType act;
        bool bias;
        EpilogueActivateType ep;
        int int_tol;
        uint64_t seed;
    };
    const Case cases[] = {
        {30, 3, 97, 32, DataType::u8, true, EpilogueActivateType::Relu, 0, 4100},
        {32, 13, 41, 24, DataType::u8, false, EpilogueActivateType::None, 0, 4101},
        {16, 7, 7, 40, DataType::s8, true, EpilogueActivateType::None, 0, 4102},
        {64, 5, 64, 64, DataType::u8, true, EpilogueActivateType::Silu, 1, 4103},
        {8, 1, 1, 16, DataType::u8, false, EpilogueActivateType::None, 0, 4104},
        {12, 2, 3, 20, DataType::s8, true, EpilogueActivateType::Sigmoid, 1, 4105},
    };
    int idx = 0;
    for (const Case& k : cases) {
        QCase c;
        c.ishape = {1, k.IC, k.IH, k.IW};
        c.wshape = {k.OC, k.IC, 1, 1};
        c.kh = c.kw = 1;
        c.act = k.act;
        c.out = DataType::s8;
        c.zp_x = k.act == DataType::u8 ? 128 : -5;
        c.asym_w = true;
        c.bias = k.bias;
        c.ep = k.ep;
        c.s_out = 0.0625f;
        c.zp_out = -3;
        c.seed = k.seed;
        expect_q_match(c, 4200 + idx++, {}, /*exact=*/false, /*packed_w=*/false,
                       k.int_tol);
    }
}

NNOPS_TEST(conv2d_i8_int_out) {
    // Integer destination: int32 bias, requant to s8/u8, bit-exact.
    for (DataType odt : {DataType::s8, DataType::u8}) {
        QCase c;
        c.ishape = {1, 8, 9, 9};
        c.wshape = {16, 8, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        c.out = odt;
        c.act = DataType::u8;
        c.zp_x = 128;
        c.asym_w = true;
        c.bias = true;
        c.s_out = 0.0625f;
        c.zp_out = (odt == DataType::u8) ? 90 : -20;
        c.seed = 3000;
        expect_q_match(c, 0, {}, /*exact=*/true);
    }
}

// The NEON requantizing store: s8/u8 output straight out of the SMMLA
// accumulators. SME is pinned off so the fused path is the one that runs; the
// weights stay symmetric (a zero point would need the per-pixel r_a sweep,
// which is a separate gate). Column term, bias, Relu and the OC tail widths are
// all live here, and an integer destination has to agree bit for bit.
NNOPS_TEST(conv2d_i8_fused_store_matches_ref) {
    const int prev = nnops::detail::disable_sme.exchange(1, std::memory_order_relaxed);
    struct SmeRestore {
        int previous;
        ~SmeRestore() { nnops::detail::disable_sme.store(previous, std::memory_order_relaxed); }
    } restore{prev};

    struct Case {
        int64_t IC, IH, IW, OC, K;
        bool u8in, u8out, bias, relu;
        int32_t zp_x;
    };
    const Case cases[] = {
        // 16 output channels: one full panel plus a four-column tail.
        {8, 9, 9, 16, 3, false, false, true, false, 0},
        // u8 activation and destination, the zero point cancelling the shift.
        {16, 8, 8, 64, 3, true, true, true, true, 128},
        // u8 whose zero point does not cancel (the column term folds in).
        {8, 7, 7, 40, 3, true, true, false, false, 117},
        // 13 channels: a one-column tail.
        {4, 10, 10, 13, 3, false, true, true, true, 0},
        // Exactly one panel: no tail at all.
        {8, 6, 6, 12, 3, false, false, true, false, 0},
        // A whole-K 1x1 on the materialized plane, and Relu.
        {32, 5, 5, 24, 1, true, false, true, true, 130},
        // The benchmark geometry: 64 -> 128 over a 3x3.
        {64, 7, 7, 128, 3, false, false, true, false, 0},
        // A wide-K tail with a non-multiple-of-8 kdim (33 channels).
        {33, 6, 6, 20, 3, true, true, true, true, 128},
    };
    for (size_t i = 0; i < std::size(cases); ++i) {
        const Case& s = cases[i];
        QCase c;
        c.ishape = {1, s.IC, s.IH, s.IW};
        c.wshape = {s.OC, s.IC, s.K, s.K};
        c.kh = c.kw = s.K;
        c.ph = c.pw = (s.K == 1) ? 0 : 1;
        c.act = s.u8in ? DataType::u8 : DataType::s8;
        c.zp_x = s.zp_x;
        c.out = s.u8out ? DataType::u8 : DataType::s8;
        c.zp_out = s.u8out ? 91 : -19;
        c.s_out = 0.0625f;
        c.bias = s.bias;
        c.ep = s.relu ? EpilogueActivateType::Relu : EpilogueActivateType::None;
        c.seed = 8100 + i;
        expect_q_match(c, static_cast<int>(i), {}, /*exact=*/true);
    }
}


// The quantized route's output-boundary fold: a QDQ graph puts
// QuantizeLinear -> DequantizeLinear -> Clip -> QuantizeLinear between a conv
// and its consumer. Folding that chain into the conv's epilogue (its integer
// destination plus the round trip and the clip) must reproduce the separate
// passes bit for bit. The oracle is the conv's own fp destination — covered by
// the rest of this file — followed by the chain written out in scalar code.
NNOPS_TEST(conv2d_i8_folded_output_matches_chain) {
    struct Case {
        int64_t IC, IH, IW, OC, K;
        bool u8in, bias, bias_i32;
        int32_t zp_x;
        float s1;
        int32_t z1;
        float s2;
        int32_t z2;
        float lo, hi;
    };
    const Case cases[] = {
        // A plain relu6 chain on a full-vector output.
        {16, 9, 9, 32, 3, true, true, false, 128, 0.05f, 120, 0.02f, 110, 0.0f, 6.0f},
        // An oc tail (13 channels, one panel plus five) and a wider clip.
        {8, 7, 7, 13, 3, false, true, false, 0, 0.04f, 118, 0.06f, 100, 0.0f, 4.5f},
        // No bias, a 1x1, and a clip that is not grid-aligned.
        {32, 5, 5, 24, 1, true, false, false, 130, 0.02f, 90, 0.008f, 12, -0.5f, 2.5f},
        // An fp bias is one form; the int32 accumulate-domain bias is the other.
        {12, 6, 6, 20, 3, true, true, true, 117, 0.03f, 100, 0.01f, 50, 0.0f, 6.0f},
    };

    for (size_t ci = 0; ci < std::size(cases); ++ci) {
        const Case& s = cases[ci];
        const int64_t N = 1;
        test::XorShift128 rng(9000 + static_cast<uint64_t>(ci));

        // NHWC u8/s8 activation, HWIO s8 weight, per-channel weight scales.
        std::vector<uint8_t> act(static_cast<size_t>(s.IH * s.IW * s.IC));
        for (auto& v : act) {
            const float x = rng.next_float(-1.0f, 1.0f);
            v = static_cast<uint8_t>(quant_int(x, 1.0f / 0.02f, s.zp_x, s.u8in));
        }
        const int64_t wcount = s.OC * s.IC * s.K * s.K;
        std::vector<int8_t> w(static_cast<size_t>(wcount));
        for (auto& v : w) {
            v = static_cast<int8_t>(quant_int(rng.next_float(-1.0f, 1.0f), 127.0f, 0, false));
        }
        std::vector<float> w_s(static_cast<size_t>(s.OC));
        std::vector<int32_t> w_zp(static_cast<size_t>(s.OC), 0);
        std::vector<float> w_scale(static_cast<size_t>(s.OC));
        for (int64_t oc = 0; oc < s.OC; ++oc) {
            w_scale[static_cast<size_t>(oc)] = 0.004f + 0.0003f * static_cast<float>(oc % 7);
            w_s[static_cast<size_t>(oc)] = w_scale[static_cast<size_t>(oc)];
        }

        std::vector<float> bias_f32(static_cast<size_t>(s.OC));
        std::vector<int32_t> bias_i32(static_cast<size_t>(s.OC));
        for (int64_t oc = 0; oc < s.OC; ++oc) {
            bias_f32[static_cast<size_t>(oc)] = rng.next_float(-0.4f, 0.4f);
            bias_i32[static_cast<size_t>(oc)] = static_cast<int32_t>(rng.next_float(-900.0f, 900.0f));
        }

        const float s_x = 0.02f;
        const int64_t ish[] = {N, s.IH, s.IW, s.IC};
        const int64_t wsh[] = {s.K, s.K, s.IC, s.OC};
        const int64_t bsh[] = {s.OC};

        const QuantParams qa = per_tensor(s_x, s.zp_x);
        const QuantParams qw = per_channel(w_s.data(), w_zp.data(), s.OC);
        const QuantParams qo = per_tensor(s.s2, s.z2);

        Conv2DAttributes attrs;
        attrs.kernel_size = {s.K, s.K};
        attrs.padding = {s.K / 2, s.K / 2};

        // The int32 bias feeds the fold as its accumulate-domain offset; the
        // fp form the oracle sees is the same product the kernel forms.
        std::vector<float> bias_equiv(static_cast<size_t>(s.OC));
        for (int64_t oc = 0; oc < s.OC; ++oc) {
            bias_equiv[static_cast<size_t>(oc)] =
                s.bias_i32 ? static_cast<float>(bias_i32[static_cast<size_t>(oc)]) *
                                 (s_x * w_scale[static_cast<size_t>(oc)])
                           : bias_f32[static_cast<size_t>(oc)];
        }

        // ---- the oracle: the fp destination, then the chain in scalars ------
        TensorView in_desc(ish, s.u8in ? DataType::u8 : DataType::s8, act.data(),
                           TensorLayout::NHWC, qa);
        TensorView w_desc(wsh, DataType::s8, w.data(), TensorLayout::HWIO, qw);
        const TensorDesc fp_descs[] = {in_desc.desc(), w_desc.desc()};
        Conv2DAttributes fp_attrs = attrs;
        fp_attrs.output_dtype = DataType::f32;
        const std::vector<TensorDesc> od = conv_out_desc(fp_attrs, fp_descs);
        NNOPS_EXPECT_TRUE(!od.empty());
        const int64_t out_n = od[0].numel();
        const int64_t OH = od[0].dims[1];
        const int64_t OW = od[0].dims[2];

        std::vector<float> y(static_cast<size_t>(out_n), 0.0f);
        {
            TensorView in(ish, s.u8in ? DataType::u8 : DataType::s8, act.data(),
                          TensorLayout::NHWC, qa);
            TensorView wt(wsh, DataType::s8, w.data(), TensorLayout::HWIO, qw);
            TensorView bs(bsh, DataType::f32, bias_equiv.data(), TensorLayout::Dense);
            TensorView out(std::span<const int64_t>(od[0].dims.data(), 4), DataType::f32,
                           y.data(), TensorLayout::NHWC, qo);
            const TensorView no_bias[] = {in, wt};
            const TensorView with_bias[] = {in, wt, bs};
            const std::span<const TensorView> ins =
                s.bias ? std::span<const TensorView>(with_bias, 3)
                       : std::span<const TensorView>(no_bias, 2);
            NNOPS_EXPECT_TRUE(is_ok(conv_run(fp_attrs, out, ins)));
        }

        // The chain, spelled exactly as the folded kernel computes it: the
        // quantize's fma and nearest-even, the clip, the requantize.
        auto chain = [&](float x) {
            float q = std::nearbyintf(x * (1.0f / s.s1)) + static_cast<float>(s.z1);
            q = std::min(std::max(q, 0.0f), 255.0f);
            float v = (q - static_cast<float>(s.z1)) * s.s1;
            v = std::min(std::max(v, s.lo), s.hi);
            float r = std::nearbyintf(v * (1.0f / s.s2)) + static_cast<float>(s.z2);
            r = std::min(std::max(r, 0.0f), 255.0f);
            return static_cast<uint8_t>(r);
        };
        std::vector<uint8_t> want(static_cast<size_t>(out_n));
        // The fp output is NHWC; walk it in that order.
        for (int64_t i = 0; i < out_n; ++i) {
            want[static_cast<size_t>(i)] = chain(y[static_cast<size_t>(i)]);
        }

        // ---- the folded call ------------------------------------------------
        Conv2DAttributes folded = attrs;
        folded.output_dtype = DataType::u8;
        folded.epilogue.qdq_scale = s.s1;
        folded.epilogue.qdq_zero_point = s.z1;
        folded.epilogue.qdq_min = 0;
        folded.epilogue.qdq_max = 255;
        folded.epilogue.min_clip = s.lo;
        folded.epilogue.max_clip = s.hi;

        std::vector<uint8_t> got(static_cast<size_t>(out_n), 0);
        {
            TensorView in(ish, s.u8in ? DataType::u8 : DataType::s8, act.data(),
                          TensorLayout::NHWC, qa);
            TensorView wt(wsh, DataType::s8, w.data(), TensorLayout::HWIO, qw);
            TensorView out(std::span<const int64_t>(od[0].dims.data(), 4), DataType::u8,
                           got.data(), TensorLayout::NHWC, qo);
            const TensorView no_bias[] = {in, wt};
            TensorView bf(bsh, DataType::f32, bias_equiv.data(), TensorLayout::Dense);
            TensorView bi(bsh, DataType::s32, bias_i32.data(), TensorLayout::Dense);
            const TensorView with_f32[] = {in, wt, bf};
            const TensorView with_i32[] = {in, wt, bi};
            std::span<const TensorView> ins;
            if (!s.bias) {
                ins = std::span<const TensorView>(no_bias, 2);
            } else if (s.bias_i32) {
                ins = std::span<const TensorView>(with_i32, 3);
            } else {
                ins = std::span<const TensorView>(with_f32, 3);
            }
            NNOPS_EXPECT_TRUE(is_ok(conv_run(folded, out, ins)));
        }

        for (int64_t i = 0; i < out_n; ++i) {
            if (got[static_cast<size_t>(i)] != want[static_cast<size_t>(i)]) {
                throw std::runtime_error("conv2d folded output (case " +
                                         std::to_string(ci) + ") differs at element " +
                                         std::to_string(i) + ": got " +
                                         std::to_string(static_cast<int>(got[static_cast<size_t>(i)])) +
                                         ", want " +
                                         std::to_string(static_cast<int>(want[static_cast<size_t>(i)])));
            }
        }
        (void)OH;
        (void)OW;
    }
}

// The same chain through the *fused* write-back: an int32 bias keeps the layer
// off the fp stage, so the round trip, the clip and the destination clamp are
// the requantizing store's own arithmetic (value domain, nearest-even, the same
// fma into the destination's grid). Bit-exact against the scalar chain on every
// arch, including the aarch64 store the SME-off device runs.
NNOPS_TEST(conv2d_i8_tailed_store_matches_chain) {
    const int prev = nnops::detail::disable_sme.exchange(1, std::memory_order_relaxed);
    struct SmeRestore {
        int previous;
        ~SmeRestore() { nnops::detail::disable_sme.store(previous, std::memory_order_relaxed); }
    } restore{prev};

    struct Case {
        int64_t IC, IH, IW, OC, K;
        bool u8in;
        int32_t zp_x;
        float s1;
        int32_t z1;
        float s2;
        int32_t z2;
        float lo, hi;
        bool relu;
    };
    constexpr float inf = std::numeric_limits<float>::infinity();
    const Case cases[] = {
        // A plain relu6 chain on a full-panel output.
        {16, 9, 9, 32, 3, true, 128, 0.05f, 120, 0.02f, 110, 0.0f, 6.0f, false},
        // An oc tail (13 channels: one panel plus five), an s8 activation.
        {8, 7, 7, 13, 3, false, 0, 0.04f, 118, 0.06f, 100, 0.0f, 4.5f, false},
        // A 1x1 and a clip that is not grid-aligned.
        {32, 5, 5, 24, 1, true, 130, 0.02f, 90, 0.008f, 12, -0.5f, 2.5f, false},
        // No bias at all.
        {12, 6, 6, 20, 3, true, 117, 0.03f, 100, 0.01f, 50, 0.0f, 6.0f, false},
        // Relu with no clip, on an oc tail: the floor must land after the round
        // trip (`out_lo = out_zp`), not on the raw accumulate.
        {8, 7, 7, 13, 3, true, 120, 0.04f, 118, 0.06f, 100, -inf, inf, true},
    };

    for (size_t ci = 0; ci < std::size(cases); ++ci) {
        const Case& s = cases[ci];
        const int64_t N = 1;
        test::XorShift128 rng(9100 + static_cast<uint64_t>(ci));

        std::vector<uint8_t> act(static_cast<size_t>(s.IH * s.IW * s.IC));
        for (auto& v : act) {
            const float x = rng.next_float(-1.0f, 1.0f);
            v = static_cast<uint8_t>(quant_int(x, 1.0f / 0.02f, s.zp_x, s.u8in));
        }
        const int64_t wcount = s.OC * s.IC * s.K * s.K;
        std::vector<int8_t> w(static_cast<size_t>(wcount));
        for (auto& v : w) {
            v = static_cast<int8_t>(quant_int(rng.next_float(-1.0f, 1.0f), 127.0f, 0, false));
        }
        std::vector<float> w_s(static_cast<size_t>(s.OC));
        std::vector<int32_t> w_zp(static_cast<size_t>(s.OC), 0);
        std::vector<float> w_scale(static_cast<size_t>(s.OC));
        for (int64_t oc = 0; oc < s.OC; ++oc) {
            w_scale[static_cast<size_t>(oc)] = 0.004f + 0.0003f * static_cast<float>(oc % 7);
            w_s[static_cast<size_t>(oc)] = w_scale[static_cast<size_t>(oc)];
        }
        std::vector<int32_t> bias_i32(static_cast<size_t>(s.OC));
        for (int64_t oc = 0; oc < s.OC; ++oc) {
            bias_i32[static_cast<size_t>(oc)] = static_cast<int32_t>(rng.next_float(-900.0f, 900.0f));
        }
        const bool with_bias = ci != 3;

        const float s_x = 0.02f;
        const int64_t ish[] = {N, s.IH, s.IW, s.IC};
        const int64_t wsh[] = {s.K, s.K, s.IC, s.OC};
        const int64_t bsh[] = {s.OC};

        const QuantParams qa = per_tensor(s_x, s.zp_x);
        const QuantParams qw = per_channel(w_s.data(), w_zp.data(), s.OC);
        const QuantParams qo = per_tensor(s.s2, s.z2);

        Conv2DAttributes attrs;
        attrs.kernel_size = {s.K, s.K};
        attrs.padding = {s.K / 2, s.K / 2};

        std::vector<float> bias_equiv(static_cast<size_t>(s.OC));
        for (int64_t oc = 0; oc < s.OC; ++oc) {
            bias_equiv[static_cast<size_t>(oc)] =
                static_cast<float>(bias_i32[static_cast<size_t>(oc)]) *
                (s_x * w_scale[static_cast<size_t>(oc)]);
        }

        TensorView in_desc(ish, s.u8in ? DataType::u8 : DataType::s8, act.data(),
                           TensorLayout::NHWC, qa);
        TensorView w_desc(wsh, DataType::s8, w.data(), TensorLayout::HWIO, qw);
        const TensorDesc fp_descs[] = {in_desc.desc(), w_desc.desc()};
        Conv2DAttributes fp_attrs = attrs;
        fp_attrs.output_dtype = DataType::f32;
        const std::vector<TensorDesc> od = conv_out_desc(fp_attrs, fp_descs);
        NNOPS_EXPECT_TRUE(!od.empty());
        const int64_t out_n = od[0].numel();

        std::vector<float> y(static_cast<size_t>(out_n), 0.0f);
        {
            TensorView in(ish, s.u8in ? DataType::u8 : DataType::s8, act.data(),
                          TensorLayout::NHWC, qa);
            TensorView wt(wsh, DataType::s8, w.data(), TensorLayout::HWIO, qw);
            TensorView bs(bsh, DataType::f32, bias_equiv.data(), TensorLayout::Dense);
            TensorView out(std::span<const int64_t>(od[0].dims.data(), 4), DataType::f32,
                           y.data(), TensorLayout::NHWC, qo);
            const TensorView no_bias[] = {in, wt};
            const TensorView with_bias_v[] = {in, wt, bs};
            const std::span<const TensorView> ins =
                with_bias ? std::span<const TensorView>(with_bias_v, 3)
                          : std::span<const TensorView>(no_bias, 2);
            NNOPS_EXPECT_TRUE(is_ok(conv_run(fp_attrs, out, ins)));
        }

        auto chain = [&](float x) {
            float q = std::nearbyintf(x * (1.0f / s.s1)) + static_cast<float>(s.z1);
            q = std::min(std::max(q, 0.0f), 255.0f);
            float v = (q - static_cast<float>(s.z1)) * s.s1;
            v = std::min(std::max(v, s.lo), s.hi);
            if (s.relu) {
                v = std::max(v, 0.0f);
            }
            float r = std::nearbyintf(v * (1.0f / s.s2)) + static_cast<float>(s.z2);
            r = std::min(std::max(r, 0.0f), 255.0f);
            return static_cast<uint8_t>(r);
        };
        std::vector<uint8_t> want(static_cast<size_t>(out_n));
        for (int64_t i = 0; i < out_n; ++i) {
            want[static_cast<size_t>(i)] = chain(y[static_cast<size_t>(i)]);
        }

        Conv2DAttributes folded = attrs;
        folded.output_dtype = DataType::u8;
        folded.epilogue.qdq_scale = s.s1;
        folded.epilogue.qdq_zero_point = s.z1;
        folded.epilogue.qdq_min = 0;
        folded.epilogue.qdq_max = 255;
        folded.epilogue.min_clip = s.lo;
        folded.epilogue.max_clip = s.hi;
        folded.epilogue.type = s.relu ? nnops::EpilogueActivateType::Relu
                                      : nnops::EpilogueActivateType::None;

        std::vector<uint8_t> got(static_cast<size_t>(out_n), 0);
        {
            TensorView in(ish, s.u8in ? DataType::u8 : DataType::s8, act.data(),
                          TensorLayout::NHWC, qa);
            TensorView wt(wsh, DataType::s8, w.data(), TensorLayout::HWIO, qw);
            TensorView out(std::span<const int64_t>(od[0].dims.data(), 4), DataType::u8,
                           got.data(), TensorLayout::NHWC, qo);
            TensorView bi(bsh, DataType::s32, bias_i32.data(), TensorLayout::Dense);
            const TensorView no_bias[] = {in, wt};
            const TensorView with_i32[] = {in, wt, bi};
            const std::span<const TensorView> ins =
                with_bias ? std::span<const TensorView>(with_i32, 3)
                          : std::span<const TensorView>(no_bias, 2);
            NNOPS_EXPECT_TRUE(is_ok(conv_run(folded, out, ins)));
        }

        for (int64_t i = 0; i < out_n; ++i) {
            if (got[static_cast<size_t>(i)] != want[static_cast<size_t>(i)]) {
                throw std::runtime_error("conv2d tailed store (case " +
                                         std::to_string(ci) + ") differs at element " +
                                         std::to_string(i) + ": got " +
                                         std::to_string(static_cast<int>(got[static_cast<size_t>(i)])) +
                                         ", want " +
                                         std::to_string(static_cast<int>(want[static_cast<size_t>(i)])));
            }
        }
    }
}

NNOPS_TEST(conv2d_i8_threaded_matches_serial) {
    // Two shapes: a narrow-oc 20x20 plane, and a wide-output one on a plane too
    // small to fill the pool — 64 channels into 512, where the filter axis has
    // to split and a chunk starts mid-oc-block.
    QCase small;
    small.ishape = {1, 16, 20, 20};
    small.wshape = {160, 16, 3, 3};
    small.kh = small.kw = 3;
    small.sh = small.sw = 1;
    small.ph = small.pw = 1;
    small.act = DataType::u8;
    small.zp_x = 128;
    small.asym_w = true;
    small.bias = true;
    small.seed = 4000;

    QCase starved = small;
    starved.ishape = {1, 64, 14, 14};
    starved.wshape = {512, 64, 3, 3};
    starved.seed = 4001;

    const QCase cases[] = {small, starved};
    for (const QCase& c : cases) {
        const std::string serial = run_q_case(c, {}, /*exact=*/true);
        if (!serial.empty()) { throw std::runtime_error("serial: " + serial); }

        for (int nthreads : {2, 3, 5, 6, 20}) {
            SimplePool pool(nthreads);
            ComputeContext ctx;
            ctx.cpu = pool.cpu;
            ctx.cpu.num_threads = [nthreads] { return nthreads; };
            ctx.cpu.thread_slots = [nthreads] { return nthreads; };
            const std::string threaded = run_q_case(c, ctx, /*exact=*/true);
            if (!threaded.empty()) {
                throw std::runtime_error(threaded + " (" + std::to_string(nthreads) +
                                         " threads)");
            }
        }
    }
}

NNOPS_TEST(conv2d_i8_many_oc_blocks_matches_ref) {
    // Eight oc blocks over one pixel tile: the column-inner loop gathers and
    // packs A once per tile and every block then multiplies those panels. A
    // pack sized for the first block only, or a block that walks on to the
    // next weight panel's bytes, shows here as a wrong tail of output
    // channels. The destination is u8 with the int32 bias a folded QDQ graph
    // hands the conv, so the requantizing store is the one that runs.
    QCase c;
    c.ishape = {1, 64, 14, 14};
    c.wshape = {1024, 64, 3, 3};
    c.kh = c.kw = 3;
    c.sh = c.sw = 1;
    c.ph = c.pw = 1;
    c.act = DataType::u8;
    c.out = DataType::u8;
    c.zp_x = 128;
    c.zp_out = -11;
    c.asym_w = false; // the fused store: no weight zero point to compensate
    c.bias = true;
    c.seed = 9001;

    for (const bool packed : {false, true}) {
        const std::string diff = run_q_case(c, {}, /*exact=*/true, packed);
        if (!diff.empty()) {
            throw std::runtime_error(std::string(packed ? "packed: " : "raw: ") + diff);
        }
    }
    // A weight-axis split starts a task mid-oc-block, so the first block of a
    // chunk is short and the rest are whole.
    for (int nthreads : {2, 4, 20}) {
        SimplePool pool(nthreads);
        ComputeContext ctx;
        ctx.cpu = pool.cpu;
        ctx.cpu.num_threads = [nthreads] { return nthreads; };
        ctx.cpu.thread_slots = [nthreads] { return nthreads; };
        const std::string diff = run_q_case(c, ctx, /*exact=*/true);
        if (!diff.empty()) {
            throw std::runtime_error(diff + " (" + std::to_string(nthreads) + " threads)");
        }
    }
}

// ============================================================
// Shape sweeps — the route gates and block tails on odd geometries
// ============================================================
//
// The plan serves both arithmetic families, so the boundaries are walked once
// per family:
//
//  * the input-channel block: the whole group for a 1x1 call and for
//    IC/G <= 32 (get_ic_block's own rungs sit below the 32-channel floor and
//    cannot show on their own), 32-channel blocks past that, with a short
//    trailing block;
//  * the output-channel block: the group below kOcnSingleCap 192, balanced
//    panel-rounded blocks past it, and a last panel that is part-live;
//  * the 24-pixel M tile on a flattened plane, including the pixel count whose
//    remainder is smaller than an MR step (the tail re-splits the tile) and
//    multi-row shapes, which flatten across row boundaries;
//  * the pointwise route (1x1, unit stride, no padding) against the gather,
//    and the tiny-filter stem's extra gate on top of it;
//  * the grouped grid, including a rank-1 panel per group (IC/G 1) and the
//    depthwise weight shape run through the grouped GEMM;
//  * odd kernels, strides, dilations and asymmetric paddings, which move the
//    gather's bounds and the output-plane tails;
//  * the quantized route's own axes: activation storage (s8/u8/f32/f16), the
//    materialized u8 plane against the padded four-byte gather, and the
//    integer destination's requant.
//
// The flags at the end assert both sides of each gate were actually reached,
// so a shape list that stops covering one of them fails instead of passing
// quietly.

namespace {

/// Descriptor-only plan query for a float case, used to prove the sweep hit
/// every branch it claims to.
nnops::backend::cpu::Conv2DGemmPlan sweep_plan_fp(const FpCase& c, DataType dt)
{
    const int64_t icg = c.ishape[1] / c.groups;
    Conv2DAttributes attrs;
    attrs.kernel_size = {c.kh, c.kw};
    attrs.stride = {c.sh, c.sw};
    attrs.dilation = {c.dh, c.dw};
    attrs.padding = {c.ph, c.pw};
    attrs.auto_pad = static_cast<Conv2DAttributes::AutoPad>(c.auto_pad);
    attrs.groups = c.groups;
    const std::array<int64_t, 4> in_cl = {c.ishape[0], c.ishape[2], c.ishape[3],
                                          c.ishape[1]};
    const std::array<int64_t, 4> w_cl = {c.kh, c.kw, icg, c.oc};
    const TensorDesc ins[] = {shape_desc(in_cl, dt, TensorLayout::NHWC),
                              shape_desc(w_cl, dt, TensorLayout::HWIO)};
    const auto od = conv_out_desc(attrs, ins);
    const TensorDesc outs[] = {od[0]};
    return nnops::backend::cpu::get_conv2d_implicit_gemm_plan(attrs, ins, outs, 1, false);
}

/// The same query for a quantized case; the output dtype is the descriptor's
/// own answer (an fp activation resolves it to the activation's dtype).
nnops::backend::cpu::Conv2DGemmPlan sweep_plan_i8(const QCase& c)
{
    Conv2DAttributes attrs;
    attrs.kernel_size = {c.kh, c.kw};
    attrs.stride = {c.sh, c.sw};
    attrs.dilation = {c.dh, c.dw};
    attrs.padding = {c.ph, c.pw};
    attrs.auto_pad = static_cast<Conv2DAttributes::AutoPad>(c.auto_pad);
    attrs.groups = c.groups;
    attrs.output_dtype = c.out;
    attrs.act_quant_dtype = c.act_q;
    const std::array<int64_t, 4> in_cl = {c.ishape[0], c.ishape[2], c.ishape[3],
                                          c.ishape[1]};
    const std::array<int64_t, 4> w_cl = {c.kh, c.kw, c.wshape[1], c.wshape[0]};
    const TensorDesc ins[] = {shape_desc(in_cl, c.act, TensorLayout::NHWC),
                              shape_desc(w_cl, DataType::s8, TensorLayout::HWIO)};
    const auto od = conv_out_desc(attrs, ins);
    const TensorDesc outs[] = {od[0]};
    return nnops::backend::cpu::get_conv2d_implicit_gemm_plan(attrs, ins, outs, 1, false);
}

/// The leading pad SAME_UPPER/SAME_LOWER would resolve for one axis, restated
/// independently of the library's own helper. @p ap is Conv2DAttributes::
/// AutoPad as its integer (VALID = 3).
int64_t auto_pad_begin(int64_t in, int64_t k, int64_t s, int64_t d, int64_t ap)
{
    if (ap == 3) {
        return 0;
    }
    const int64_t eff = d * (k - 1) + 1;
    const int64_t out = (in + s - 1) / s;
    const int64_t total = std::max<int64_t>(0, (out - 1) * s + eff - in);
    return ap == 1 ? total / 2 : total - total / 2;
}

}  // namespace

NNOPS_TEST(conv2d_fp_shape_sweep_matches_ref) {
    std::vector<FpCase> cases;
    const auto add = [&cases](int64_t N, int64_t IC, int64_t IH, int64_t IW, int64_t OC,
                              int64_t kh, int64_t kw, int64_t sh = 1, int64_t sw = 1,
                              int64_t ph = 0, int64_t pw = 0, int64_t dh = 1,
                              int64_t dw = 1, int64_t groups = 1, bool bias = true) {
        FpCase c{};
        c.ishape = {N, IC, IH, IW};
        c.oc = OC;
        c.kh = kh;
        c.kw = kw;
        c.sh = sh;
        c.sw = sw;
        c.ph = ph;
        c.pw = pw;
        c.dh = dh;
        c.dw = dw;
        c.groups = groups;
        c.bias = bias;
        cases.push_back(c);
    };

    // ---- input-channel blocks: whole <= 32, 32-wide blocks past it --------
    // OC 17 keeps a narrow group off the tiny-filter stem (OC % 16 != 0), so
    // the GEMM sees the 1..4 channel cases too.
    for (int64_t icg : {int64_t{1}, int64_t{2}, int64_t{5}, int64_t{8}, int64_t{15},
                        int64_t{16}, int64_t{17}, int64_t{23}, int64_t{31}, int64_t{32},
                        int64_t{33}, int64_t{34}, int64_t{47}, int64_t{48}, int64_t{63},
                        int64_t{64}, int64_t{65}, int64_t{96}, int64_t{97}}) {
        add(1, icg, 7, 7, 17, 3, 3, 1, 1, 1, 1);
    }
    // The wider gathers at the same 32-channel boundary (the trailing block is
    // one tap-major panel set at a shorter kdim).
    const int64_t square_ks[] = {5, 7, 9, 11};
    for (int64_t k : square_ks) {
        for (int64_t icg : {int64_t{31}, int64_t{32}, int64_t{33}, int64_t{40}}) {
            add(1, icg, 9, 9, 13, k, k, 1, 1, k / 2, k / 2);
        }
    }
    // Rectangular kernels move karea across every ladder rung (<= 9, <= 25,
    // <= 49, past 49) and the narrow whole-group rule.
    const std::array<std::array<int64_t, 2>, 21> rects = {{
        {1, 3}, {3, 1}, {1, 5}, {5, 1}, {1, 7}, {7, 1}, {2, 3}, {3, 2},
        {2, 5}, {5, 2}, {3, 5}, {5, 3}, {4, 4}, {6, 6}, {4, 7}, {7, 4},
        {6, 8}, {8, 6}, {10, 12}, {12, 10}, {13, 13},
    }};
    for (const auto& k : rects) {
        add(1, 40, 9, 9, 21, k[0], k[1], 1, 1, k[0] / 2, k[1] / 2);
    }

    // ---- 1x1: A read in place, K spanning the whole group ----------------
    for (int64_t icg : {int64_t{1}, int64_t{3}, int64_t{4}, int64_t{5}, int64_t{7},
                        int64_t{8}, int64_t{15}, int64_t{16}, int64_t{31}, int64_t{32},
                        int64_t{63}, int64_t{64}, int64_t{65}, int64_t{127}, int64_t{128},
                        int64_t{129}, int64_t{255}, int64_t{256}, int64_t{257},
                        int64_t{300}}) {
        add(1, icg, 5, 5, 21, 1, 1);
    }
    // A padded or strided 1x1 is not pointwise: it gathers like any other tap.
    add(1, 33, 6, 7, 21, 1, 1, 1, 1, 1, 1);
    add(1, 33, 6, 7, 21, 1, 1, 2, 2, 0, 0);
    add(1, 33, 6, 7, 21, 1, 1, 2, 1, 1, 0);

    // ---- pixel-tile tails ------------------------------------------------
    // A flat plane of one row, and the same widths three rows deep, so the tile
    // flattens across row boundaries. The widths whose remainder is 1..5 are the
    // p_tail re-split (a 6-pixel MR step on the x86 f32 route).
    for (int64_t w : {int64_t{1}, int64_t{5}, int64_t{6}, int64_t{23}, int64_t{24},
                      int64_t{25}, int64_t{29}, int64_t{30}, int64_t{47}, int64_t{48},
                      int64_t{49}, int64_t{53}}) {
        add(1, 8, 1, w, 21, 1, 1);
        add(1, 8, 3, w, 21, 3, 3, 1, 1, 1, 1);
    }
    add(1, 8, 7, 7, 21, 1, 1);
    add(1, 8, 5, 9, 21, 1, 1);
    add(1, 8, 11, 13, 21, 1, 1);
    add(1, 8, 15, 17, 21, 1, 1);
    add(1, 8, 33, 33, 64, 3, 3, 1, 1, 1, 1);  // several accumulator passes
    add(1, 64, 33, 33, 128, 3, 3, 1, 1, 1, 1);

    // ---- output-channel blocks -------------------------------------------
    for (int64_t ocg : {int64_t{1}, int64_t{3}, int64_t{4}, int64_t{7}, int64_t{8},
                        int64_t{15}, int64_t{16}, int64_t{17}, int64_t{31}, int64_t{32},
                        int64_t{33}, int64_t{63}, int64_t{64}, int64_t{65}, int64_t{95},
                        int64_t{96}, int64_t{97}, int64_t{127}, int64_t{128},
                        int64_t{129}, int64_t{143}, int64_t{144}, int64_t{145},
                        int64_t{191}, int64_t{192}, int64_t{193}, int64_t{199},
                        int64_t{200}, int64_t{255}, int64_t{256}, int64_t{257},
                        int64_t{300}, int64_t{600}, int64_t{1024}}) {
        add(1, 8, 7, 7, ocg, 3, 3, 1, 1, 1, 1);
    }

    // ---- groups, rank-1 panels and batches --------------------------------
    struct GroupCase { int64_t N, IC, IH, IW, OC, groups; };
    const GroupCase gs[] = {
        {2, 16, 9, 7, 34, 2},   // batch and per-group tails
        {3, 21, 7, 9, 24, 3},
        {1, 128, 9, 9, 128, 4},
        {1, 4, 7, 7, 4, 4},     // IC/G 1 and OC/G 1: depthwise via the GEMM
        {1, 8, 7, 7, 8, 8},
        {1, 34, 7, 7, 64, 2},   // IC/G 17: a short group inside each of two
        {1, 16, 7, 7, 100, 2},  // OC/G 50: an interior oc block boundary
        {5, 8, 5, 5, 16, 2},    // batched pointwise
    };
    for (const GroupCase& g : gs) {
        add(g.N, g.IC, g.IH, g.IW, g.OC, 3, 3, 1, 1, 1, 1, 1, 1, g.groups);
    }
    add(5, 8, 5, 5, 16, 1, 1, 1, 1, 0, 0, 1, 1, 2);

    // ---- stride, dilation and asymmetric padding -------------------------
    add(1, 16, 17, 19, 21, 3, 3, 2, 2, 1, 1);
    add(1, 16, 17, 19, 21, 3, 3, 3, 3, 0, 0);
    add(1, 16, 19, 21, 21, 3, 3, 1, 1, 2, 2, 2, 2);
    add(1, 16, 21, 17, 21, 3, 3, 1, 1, 0, 1, 2, 1);
    add(1, 16, 19, 23, 21, 5, 5, 2, 1, 2, 0, 1, 2);
    add(1, 16, 23, 25, 21, 5, 5, 1, 1, 0, 4, 2, 2);
    add(1, 16, 13, 13, 21, 7, 7, 2, 2, 2, 3);
    add(1, 16, 9, 9, 21, 9, 9, 1, 1, 4, 4);

    // ---- the tiny-filter stem, inside and outside its gate ----------------
    add(1, 1, 9, 11, 16, 3, 3, 1, 1, 1, 1);
    add(1, 2, 9, 11, 32, 5, 5, 2, 2, 1, 1);
    add(1, 3, 11, 9, 48, 7, 7, 1, 1, 3, 3);
    add(1, 4, 9, 9, 16, 3, 3, 1, 1, 0, 0, 2, 1);
    add(1, 5, 9, 9, 16, 3, 3, 1, 1, 1, 1);   // IC past 4
    add(1, 3, 9, 9, 15, 3, 3, 1, 1, 1, 1);   // OC not a multiple of 16
    add(1, 3, 9, 9, 16, 2, 2, 1, 1, 0, 0);   // not square
    add(1, 3, 11, 9, 16, 5, 3, 1, 1, 2, 1);  // square only at 3/5/7

    // ---- the shared prepack's 8 MiB cap ----------------------------------
    // 512x512x3x3 f32 packs to ~9.4 MB, past the cap, so the panels are packed
    // per task instead of once per call. The plane is deliberately tiny: this
    // case is about the pack path, not arithmetic.
    add(1, 512, 4, 4, 512, 3, 3, 1, 1, 0, 0);

    bool saw_pointwise = false, saw_gather = false, saw_ic_tail = false;
    bool saw_oc_split = false, saw_grouped = false, saw_batched = false;
    bool saw_per_task_pack = false;
    for (size_t i = 0; i < cases.size(); ++i) {
        const FpCase& c = cases[i];
        const auto plan = sweep_plan_fp(c, DataType::f32);
        saw_pointwise |= plan.icn_block > 0 && plan.pointwise;
        saw_gather |= plan.icn_block > 0 && !plan.pointwise;
        saw_ic_tail |= plan.icn_block > 0 && plan.icn_block < c.ishape[1] / c.groups;
        saw_oc_split |= plan.ocn_block > 0 && plan.ocn_block < c.oc / c.groups;
        saw_per_task_pack |= plan.icn_block > 0 && plan.shared_elems == 0 &&
                             plan.pack_size > 0;
        saw_grouped |= c.groups > 1;
        saw_batched |= c.ishape[0] > 1;

        expect_fp_close(c, DataType::f32, 2e-4f, EpilogueActivateType::None, false,
                        4000 + i, static_cast<int>(i));

        // Every few shapes also run the caller-prepacked blob: its panels are
        // addressed by the same block geometry, so the ic tail and the oc split
        // move the blob's offsets too. The tiny-filter stem declines a blob, so
        // those shapes are skipped rather than asked.
        const bool stem = c.groups == 1 && c.ishape[1] <= 4 && c.oc % 16 == 0 &&
                          c.kh == c.kw && c.kh >= 3 && c.kh <= 7 && (c.kh & 1) == 1;
        if (i % 7 == 0 && !stem) {
            const FpResult pr = run_fp_case(c, DataType::f32, EpilogueActivateType::None,
                                            false, 4400 + i, ConvAlgorithm::ImplicitGemm,
                                            /*packed_filter=*/true);
            NNOPS_EXPECT_TRUE(pr.worst <= 2e-4f);
        }
    }
    NNOPS_EXPECT_TRUE(saw_pointwise && saw_gather);
    NNOPS_EXPECT_TRUE(saw_ic_tail);
    // On an SME host a wide fp group takes the ZA route, whose task N tile is
    // the group's whole width rounded to a 32-column tile — there is no oc
    // split to observe in that plan, so the NEON geometry is the only place the
    // split shows.
    const bool sme_host = nnops::backend::cpu::aarch64::available_sme();
    NNOPS_EXPECT_TRUE(saw_oc_split || sme_host);
    NNOPS_EXPECT_TRUE(saw_per_task_pack);
    NNOPS_EXPECT_TRUE(saw_grouped && saw_batched);

    // The epilogue seams on the same odd extents: a folded Relu, a clip alone
    // (which is a pass, not a fold), add_to after the activation, and the
    // pre-activation order.
    FpCase seam{};
    seam.ishape = {1, 33, 7, 9};
    seam.oc = 17;
    seam.kh = seam.kw = 3;
    seam.sh = seam.sw = seam.dh = seam.dw = 1;
    seam.ph = seam.pw = 1;
    seam.groups = 1;
    seam.bias = true;
    expect_fp_close(seam, DataType::f32, 2e-4f, EpilogueActivateType::Relu, false, 4100);
    expect_fp_close(seam, DataType::f32, 2e-4f, EpilogueActivateType::None, false, 4101,
                    -1, ConvAlgorithm::ImplicitGemm, false, false, false, -0.5f, 0.75f);
    expect_fp_close(seam, DataType::f32, 2e-4f, EpilogueActivateType::Relu6, true, 4102);
    expect_fp_close(seam, DataType::f32, 2e-4f, EpilogueActivateType::Relu, true, 4103,
                    -1, ConvAlgorithm::ImplicitGemm, false, true);
}

NNOPS_TEST(conv2d_f16_shape_sweep_matches_ref) {
    std::vector<FpCase> cases;
    const auto add = [&cases](int64_t N, int64_t IC, int64_t IH, int64_t IW, int64_t OC,
                              int64_t kh, int64_t kw, int64_t sh = 1, int64_t sw = 1,
                              int64_t ph = 0, int64_t pw = 0, int64_t dh = 1,
                              int64_t dw = 1, int64_t groups = 1, bool bias = true) {
        FpCase c{};
        c.ishape = {N, IC, IH, IW};
        c.oc = OC;
        c.kh = kh;
        c.kw = kw;
        c.sh = sh;
        c.sw = sw;
        c.ph = ph;
        c.pw = pw;
        c.dh = dh;
        c.dw = dw;
        c.groups = groups;
        c.bias = bias;
        cases.push_back(c);
    };

    // The same gate grid at half precision, trimmed to the shapes that differ:
    // the f16 panel widths and the half-precision accumulator change the tails.
    for (int64_t icg : {int64_t{1}, int64_t{3}, int64_t{4}, int64_t{8}, int64_t{16},
                        int64_t{17}, int64_t{31}, int64_t{32}, int64_t{33}, int64_t{40},
                        int64_t{64}, int64_t{65}}) {
        add(1, icg, 7, 7, 17, 3, 3, 1, 1, 1, 1);
    }
    const std::array<std::array<int64_t, 2>, 9> rects = {{
        {1, 3}, {3, 1}, {2, 2}, {3, 5}, {5, 3}, {5, 5}, {7, 7}, {9, 9}, {11, 11},
    }};
    for (const auto& k : rects) {
        add(1, 40, 9, 9, 21, k[0], k[1], 1, 1, k[0] / 2, k[1] / 2);
    }
    for (int64_t icg : {int64_t{1}, int64_t{4}, int64_t{16}, int64_t{31}, int64_t{32},
                        int64_t{33}, int64_t{255}, int64_t{256}, int64_t{257}}) {
        add(1, icg, 5, 5, 21, 1, 1);
    }
    add(1, 33, 6, 7, 21, 1, 1, 1, 1, 1, 1);
    add(1, 33, 6, 7, 21, 1, 1, 2, 2, 0, 0);
    for (int64_t w : {int64_t{1}, int64_t{23}, int64_t{24}, int64_t{25}, int64_t{29},
                      int64_t{47}, int64_t{53}}) {
        add(1, 8, 1, w, 21, 1, 1);
        add(1, 8, 3, w, 21, 3, 3, 1, 1, 1, 1);
    }
    for (int64_t ocg : {int64_t{1}, int64_t{15}, int64_t{16}, int64_t{17}, int64_t{127},
                        int64_t{128}, int64_t{129}, int64_t{191}, int64_t{192},
                        int64_t{193}, int64_t{255}, int64_t{256}, int64_t{300},
                        int64_t{600}, int64_t{1024}}) {
        add(1, 8, 7, 7, ocg, 3, 3, 1, 1, 1, 1);
    }
    add(2, 16, 9, 7, 34, 3, 3, 1, 1, 1, 1, 1, 1, 2);
    add(1, 8, 7, 7, 8, 3, 3, 1, 1, 1, 1, 1, 1, 8);
    add(1, 34, 7, 7, 64, 3, 3, 1, 1, 1, 1, 1, 1, 2);
    add(1, 16, 17, 19, 21, 3, 3, 2, 2, 1, 1);
    add(1, 16, 19, 21, 21, 3, 3, 1, 1, 2, 2, 2, 2);
    add(1, 16, 13, 13, 21, 7, 7, 2, 2, 2, 3);
    add(1, 1, 9, 11, 16, 3, 3, 1, 1, 1, 1);
    add(1, 3, 11, 9, 48, 7, 7, 1, 1, 3, 3);

    for (size_t i = 0; i < cases.size(); ++i) {
        // The sweep deliberately spans a much longer reduction than the GEMM
        // tests the arch constant was sized for (the 11x11 rect is K≈4840), and
        // a native f16 accumulator's error grows with K — see kF16AccumTolFor.
        const int64_t k = (cases[i].ishape[1] / cases[i].groups) * cases[i].kh * cases[i].kw;
        expect_fp_close(cases[i], DataType::f16, nnops::test::kF16AccumTolFor(k),
                        EpilogueActivateType::None, false, 6000 + i,
                        static_cast<int>(i));
    }
}

NNOPS_TEST(conv2d_auto_pad_matches_explicit) {
    // SAME_UPPER/SAME_LOWER derive the leading pads from the input plane, so
    // the gather's origin — and, when the stride does not divide the plane, the
    // output extent — move with the shape. The reference only takes explicit
    // padding, so each case resolves its pads by the independent formula above
    // and the same geometry runs once through SAME and once through the
    // explicit pads with the reference.
    struct PadCase
    {
        int64_t N, IC, IH, IW, OC, kh, kw, sh, sw, dh, dw, groups, ap;
    };
    const PadCase cs[] = {
        {1, 8, 7, 13, 16, 3, 3, 2, 2, 1, 1, 1, 1},   // W's total pad is odd
        {1, 8, 7, 13, 16, 3, 3, 2, 2, 1, 1, 1, 2},   // ... and leads on the left
        {1, 8, 6, 9, 16, 3, 3, 2, 2, 1, 1, 1, 1},    // even plane, one-sided
        {1, 3, 9, 10, 16, 5, 5, 1, 1, 1, 1, 1, 1},
        {1, 3, 9, 10, 16, 5, 5, 1, 1, 1, 1, 1, 2},
        {1, 4, 11, 12, 8, 3, 5, 2, 1, 2, 1, 1, 1},   // non-square, dilated
        {2, 8, 5, 8, 16, 1, 1, 2, 3, 1, 1, 1, 1},    // 1x1 still pads for SAME
        {1, 8, 15, 15, 16, 3, 3, 1, 1, 1, 1, 1, 3},  // VALID
        {1, 8, 15, 15, 16, 3, 3, 2, 2, 1, 1, 1, 3},
        {1, 33, 7, 9, 17, 3, 3, 1, 1, 1, 1, 1, 1},   // ic tail
        {1, 9, 10, 10, 200, 3, 3, 2, 2, 1, 1, 1, 2}, // oc blocks
        {2, 16, 7, 7, 34, 3, 3, 1, 1, 1, 1, 2, 1},   // groups and a batch
    };
    for (size_t i = 0; i < std::size(cs); ++i) {
        const PadCase& x = cs[i];
        FpCase c{};
        c.ishape = {x.N, x.IC, x.IH, x.IW};
        c.oc = x.OC;
        c.kh = x.kh;
        c.kw = x.kw;
        c.sh = x.sh;
        c.sw = x.sw;
        c.dh = x.dh;
        c.dw = x.dw;
        c.ph = auto_pad_begin(x.IH, x.kh, x.sh, x.dh, x.ap);
        c.pw = auto_pad_begin(x.IW, x.kw, x.sw, x.dw, x.ap);
        c.groups = x.groups;
        c.bias = true;
        c.auto_pad = x.ap;

        const FpResult r = run_fp_case(c, DataType::f32, EpilogueActivateType::None,
                                       false, 9000 + i);
        NNOPS_EXPECT_TRUE(r.worst <= 2e-4f);
        if (i % 3 == 0) {
            const FpResult h = run_fp_case(c, DataType::f16, EpilogueActivateType::None,
                                           false, 9100 + i);
            NNOPS_EXPECT_TRUE(h.worst <= nnops::test::kF16AccumTol);
        }
    }
}

NNOPS_TEST(conv2d_i8_shape_sweep_matches_ref) {
    std::vector<QCase> cases;
    const auto make = [](int64_t N, int64_t IC, int64_t IH, int64_t IW, int64_t OC,
                         int64_t kh, int64_t kw, int64_t groups = 1) {
        QCase c;
        c.ishape = {N, IC, IH, IW};
        c.wshape = {OC, IC / groups, kh, kw};
        c.kh = kh;
        c.kw = kw;
        c.groups = groups;
        return c;
    };
    const auto add = [&cases](QCase c) { cases.push_back(c); };

    // ---- the whole group is one K block ----------------------------------
    // The quantized plan takes IC/G as one block, so the tails here are kdim's
    // rounding to four bytes and the gather widths, not an ic block boundary.
    for (int64_t icg : {int64_t{1}, int64_t{2}, int64_t{3}, int64_t{4}, int64_t{5},
                        int64_t{7}, int64_t{8}, int64_t{9}, int64_t{15}, int64_t{16},
                        int64_t{17}, int64_t{31}, int64_t{32}, int64_t{33}, int64_t{40},
                        int64_t{63}, int64_t{64}, int64_t{65}, int64_t{127},
                        int64_t{128}, int64_t{129}, int64_t{255}, int64_t{256},
                        int64_t{257}}) {
        QCase c = make(1, icg, 5, 5, 21, 3, 3);
        c.ph = c.pw = 1;
        if (icg % 3 == 0) {
            c.act = DataType::u8;   // the +128 shift, and the kdim4 gather
            c.zp_x = 128;
        }
        add(c);
    }
    // ---- kernel areas, square and rectangular ----------------------------
    const std::array<std::array<int64_t, 2>, 14> ks = {{
        {1, 3}, {3, 1}, {1, 5}, {5, 1}, {1, 7}, {2, 2}, {2, 3},
        {3, 2}, {3, 5}, {4, 4}, {5, 5}, {6, 6}, {7, 7}, {9, 9},
    }};
    for (const auto& k : ks) {
        QCase c = make(1, 40, 9, 9, 21, k[0], k[1]);
        c.ph = k[0] / 2;
        c.pw = k[1] / 2;
        add(c);
    }
    // ---- 1x1: the in-row A read against the padded gather ----------------
    for (int64_t icg : {int64_t{1}, int64_t{3}, int64_t{4}, int64_t{5}, int64_t{7},
                        int64_t{8}, int64_t{15}, int64_t{16}, int64_t{30}, int64_t{31},
                        int64_t{32}, int64_t{33}, int64_t{127}, int64_t{128},
                        int64_t{129}, int64_t{255}, int64_t{256}, int64_t{257}}) {
        QCase c = make(1, icg, 5, 5, 21, 1, 1);
        c.act = (icg % 2) ? DataType::u8 : DataType::s8;
        c.zp_x = c.act == DataType::u8 ? 128 : 0;
        add(c);
    }
    {   // padding and stride turn the pointwise case into a gather
        QCase c = make(1, 33, 6, 7, 21, 1, 1);
        c.ph = c.pw = 1;
        add(c);
    }
    {
        QCase c = make(1, 33, 6, 7, 21, 1, 1);
        c.sh = c.sw = 2;
        add(c);
    }
    // ---- pixel tails on the flattened plane ------------------------------
    for (int64_t w : {int64_t{1}, int64_t{5}, int64_t{23}, int64_t{24}, int64_t{25},
                      int64_t{29}, int64_t{47}, int64_t{48}, int64_t{53}}) {
        add(make(1, 8, 1, w, 21, 1, 1));
        QCase c = make(1, 8, 3, w, 21, 3, 3);
        c.ph = c.pw = 1;
        add(c);
    }
    add(make(1, 8, 7, 7, 21, 1, 1));
    add(make(1, 8, 11, 13, 21, 1, 1));
    add(make(1, 64, 33, 33, 64, 3, 3));
    // ---- output-channel blocks -------------------------------------------
    for (int64_t ocg : {int64_t{1}, int64_t{3}, int64_t{4}, int64_t{7}, int64_t{8},
                        int64_t{15}, int64_t{16}, int64_t{17}, int64_t{31}, int64_t{32},
                        int64_t{33}, int64_t{63}, int64_t{64}, int64_t{65}, int64_t{95},
                        int64_t{96}, int64_t{97}, int64_t{127}, int64_t{128},
                        int64_t{129}, int64_t{143}, int64_t{144}, int64_t{145},
                        int64_t{191}, int64_t{192}, int64_t{193}, int64_t{199},
                        int64_t{200}, int64_t{255}, int64_t{256}, int64_t{257},
                        int64_t{300}, int64_t{600}, int64_t{1024}}) {
        QCase c = make(1, 16, 7, 7, ocg, 3, 3);
        c.ph = c.pw = 1;
        if (ocg % 5 == 0) {
            c.asym_w = true;
            c.bias = true;
        }
        add(c);
    }
    // ---- groups, rank-1 panels, batches ----------------------------------
    struct GroupCase { int64_t N, IC, IH, IW, OC, groups; };
    const GroupCase gs[] = {
        {1, 16, 9, 7, 34, 2},
        {2, 21, 7, 9, 24, 3},
        {1, 128, 9, 9, 128, 4},
        {1, 8, 7, 7, 8, 8},    // depthwise as the grouped GEMM
        {1, 4, 7, 7, 4, 4},
        {1, 34, 7, 7, 64, 2},
        {1, 16, 7, 7, 100, 2},
        {3, 8, 5, 5, 16, 2},
    };
    for (const GroupCase& g : gs) {
        QCase c = make(g.N, g.IC, g.IH, g.IW, g.OC, 3, 3, g.groups);
        c.ph = c.pw = 1;
        c.act = ((g.groups & 1) ? DataType::u8 : DataType::s8);
        c.zp_x = c.act == DataType::u8 ? 120 : 0;
        if (g.groups % 4 == 0) {
            c.asym_w = true;
        }
        add(c);
    }
    // ---- stride, dilation and asymmetric padding -------------------------
    {
        QCase c = make(1, 16, 17, 19, 21, 3, 3);
        c.sh = c.sw = 2;
        c.ph = c.pw = 1;
        add(c);
    }
    {
        QCase c = make(1, 16, 17, 19, 21, 3, 3);
        c.sh = c.sw = 3;
        add(c);
    }
    {
        QCase c = make(1, 16, 19, 21, 21, 3, 3);
        c.ph = c.pw = 2;
        c.dh = c.dw = 2;
        add(c);
    }
    {
        QCase c = make(1, 16, 21, 17, 21, 3, 3);
        c.pw = 1;
        c.dh = 2;
        add(c);
    }
    {
        QCase c = make(1, 16, 19, 23, 21, 5, 5);
        c.sh = 2;
        c.ph = 2;
        c.dw = 2;
        add(c);
    }
    {
        QCase c = make(1, 16, 23, 25, 21, 5, 5);
        c.pw = 4;
        c.dh = c.dw = 2;
        add(c);
    }
    {
        QCase c = make(1, 16, 13, 13, 21, 7, 7);
        c.sh = c.sw = 2;
        c.ph = 2;
        c.pw = 3;
        add(c);
    }
    {
        QCase c = make(1, 16, 9, 9, 21, 9, 9);
        c.ph = c.pw = 4;
        add(c);
    }
    // ---- activation / destination pairs ----------------------------------
    struct DTypeCase
    {
        DataType act, act_q, out;
        bool bias;
        EpilogueActivateType ep;
    };
    const DTypeCase dts[] = {
        {DataType::s8,  DataType::s8,  DataType::s8,  true,  EpilogueActivateType::Relu6},
        {DataType::s8,  DataType::s8,  DataType::u8,  true,  EpilogueActivateType::None},
        {DataType::u8,  DataType::u8,  DataType::s8,  false, EpilogueActivateType::None},
        {DataType::u8,  DataType::u8,  DataType::u8,  true,  EpilogueActivateType::Relu},
        {DataType::u8,  DataType::u8,  DataType::f32, false, EpilogueActivateType::Gelu},
        {DataType::u8,  DataType::u8,  DataType::f16, true,  EpilogueActivateType::None},
        {DataType::s8,  DataType::s8,  DataType::f16, false, EpilogueActivateType::None},
        {DataType::f32, DataType::s8,  DataType::f32, true,  EpilogueActivateType::Relu},
        {DataType::f32, DataType::u8,  DataType::u8,  true,  EpilogueActivateType::None},
        {DataType::f32, DataType::s8,  DataType::s8,  false, EpilogueActivateType::None},
        {DataType::f16, DataType::u8,  DataType::f16, true,  EpilogueActivateType::None},
        {DataType::f16, DataType::s8,  DataType::s8,  true,  EpilogueActivateType::Relu6},
    };
    for (const DTypeCase& d : dts) {
        QCase c = make(3, 33, 7, 9, 23, 3, 3);
        c.ph = c.pw = 1;
        c.act = d.act;
        c.act_q = d.act_q;
        c.out = d.out;
        c.bias = d.bias;
        c.ep = d.ep;
        // The zero point belongs to the quantization target, which an fp
        // activation's act_quant_dtype selects: a u8 target keeps it in
        // [0, 255], an s8 one in [-128, 127].
        const bool u8_target =
            d.act == DataType::u8 ||
            ((d.act == DataType::f32 || d.act == DataType::f16) &&
             d.act_q == DataType::u8);
        c.zp_x = u8_target ? 119 : -5;
        c.zp_out = (d.out == DataType::u8) ? 93 : -11;
        c.asym_w = true;
        add(c);
    }
    // ---- SAME padding, resolved from the plane per call -------------------
    for (int64_t ap : {int64_t{1}, int64_t{2}, int64_t{3}}) {
        QCase c = make(1, 33, 7, 9, 21, 3, 3);
        c.auto_pad = ap;
        c.ph = auto_pad_begin(7, 3, 1, 1, ap);
        c.pw = auto_pad_begin(9, 3, 1, 1, ap);
        add(c);
    }

    bool saw_pointwise = false, saw_gather = false, saw_oc_split = false;
    bool saw_s8 = false, saw_u8 = false, saw_fp_act = false;
    bool saw_int_out = false, saw_fp_out = false;
    bool saw_grouped = false, saw_batched = false, saw_whole_k = true;
    for (size_t i = 0; i < cases.size(); ++i) {
        QCase& c = cases[i];
        const auto plan = sweep_plan_i8(c);
        const int64_t icg = c.ishape[1] / c.groups;
        saw_pointwise |= plan.icn_block > 0 && plan.pointwise;
        saw_gather |= plan.icn_block > 0 && !plan.pointwise;
        saw_oc_split |= plan.ocn_block > 0 && plan.ocn_block < c.wshape[0] / c.groups;
        // The quantized plan gives the group one K block, whatever the kernel
        // area: the whole-K decision is the route's, not the tail's.
        saw_whole_k &= plan.icn_block == icg;
        saw_s8 |= c.act == DataType::s8;
        saw_u8 |= c.act == DataType::u8;
        saw_fp_act |= c.act == DataType::f32 || c.act == DataType::f16;
        saw_int_out |= c.out == DataType::s8 || c.out == DataType::u8;
        saw_fp_out |= c.out == DataType::f32 || c.out == DataType::f16;
        saw_grouped |= c.groups > 1;
        saw_batched |= c.ishape[0] > 1;

        c.seed = 7000 + i;
        const bool exact = c.out == DataType::s8 || c.out == DataType::u8;
        expect_q_match(c, static_cast<int>(i), {}, /*exact=*/exact);
        // Every third shape also runs the prepacked blob (the quantized
        // prepack's sums table trails panels whose offsets follow the same
        // blocks). A tiny-filter geometry queries no blob; the helper skips it.
        if (i % 3 == 0) {
            expect_q_match(c, static_cast<int>(i), {}, /*exact=*/exact,
                           /*packed_w=*/true);
        }
    }
    NNOPS_EXPECT_TRUE(saw_pointwise && saw_gather);
    NNOPS_EXPECT_TRUE(saw_oc_split);
    NNOPS_EXPECT_TRUE(saw_s8 && saw_u8 && saw_fp_act);
    NNOPS_EXPECT_TRUE(saw_int_out && saw_fp_out);
    NNOPS_EXPECT_TRUE(saw_grouped && saw_batched);
    NNOPS_EXPECT_TRUE(saw_whole_k);
}

NNOPS_TEST(conv2d_wino_shape_sweep_matches_ref) {
    std::vector<FpCase> cases;
    const auto add = [&cases](int64_t N, int64_t IC, int64_t H, int64_t W, int64_t OC,
                              int64_t order, int64_t groups = 1, bool bias = true) {
        FpCase c{};
        c.ishape = {N, IC, H, W};
        c.oc = OC;
        c.kh = c.kw = 3;
        c.sh = c.sw = c.dh = c.dw = 1;
        c.ph = c.pw = 1;
        c.groups = groups;
        c.bias = bias;
        c.wino_order = order;
        cases.push_back(c);
    };

    // k3s1p1 makes the output plane the input plane, so these are the tile-grid
    // remainders around F(2,3)'s 2-pixel tile and the transform window's edges.
    for (int64_t h : {int64_t{1}, int64_t{2}, int64_t{3}, int64_t{4}, int64_t{5},
                      int64_t{6}, int64_t{7}, int64_t{8}, int64_t{9}, int64_t{13}}) {
        for (int64_t w : {int64_t{1}, int64_t{2}, int64_t{3}, int64_t{5}, int64_t{8}}) {
            add(1, 32, h, w, 32, 2);
        }
    }
    // Rectangular planes, including one output row and one output column.
    const std::array<std::array<int64_t, 2>, 8> rects = {{
        {1, 9}, {9, 1}, {2, 9}, {9, 2}, {7, 13}, {13, 7}, {15, 15}, {17, 13},
    }};
    for (const auto& hw : rects) {
        add(1, 32, hw[0], hw[1], 32, 2);
    }

    // F(4,3): a 4-pixel output tile and a 6-wide window, so its partial tiles and
    // its window over-read start at different extents.
    const std::array<std::array<int64_t, 2>, 9> f43_planes = {{
        {1, 1}, {1, 4}, {4, 1}, {3, 5}, {5, 3}, {7, 9}, {9, 7}, {13, 14}, {15, 16},
    }};
    for (const auto& hw : f43_planes) {
        add(1, 64, hw[0], hw[1], 32, 4);
    }

    // Output-channel blocks and the GEMM panel tail (OC below and past nr).
    for (int64_t oc : {int64_t{1}, int64_t{2}, int64_t{3}, int64_t{5}, int64_t{7},
                       int64_t{8}, int64_t{15}, int64_t{16}, int64_t{17}, int64_t{31},
                       int64_t{32}, int64_t{33}, int64_t{63}, int64_t{64}, int64_t{65},
                       int64_t{127}, int64_t{128}, int64_t{129}, int64_t{130}}) {
        add(1, 32, 7, 7, oc, 2);
    }
    for (int64_t oc : {int64_t{1}, int64_t{15}, int64_t{16}, int64_t{17}, int64_t{33},
                       int64_t{64}, int64_t{65}, int64_t{128}, int64_t{129}}) {
        add(1, 64, 9, 9, oc, 4);
    }

    // The K block cap (256 channels) and its trailing block.
    for (int64_t ic : {int64_t{1}, int64_t{2}, int64_t{3}, int64_t{31}, int64_t{32},
                       int64_t{33}, int64_t{63}, int64_t{64}, int64_t{65}, int64_t{127},
                       int64_t{128}, int64_t{129}, int64_t{255}, int64_t{256},
                       int64_t{257}}) {
        add(1, ic, 8, 8, 16, 2);
    }
    for (int64_t ic : {int64_t{33}, int64_t{255}, int64_t{256}, int64_t{257},
                       int64_t{512}}) {
        add(1, ic, 9, 9, 16, 4);
    }

    // Groups, batches and the no-bias path at odd extents.
    add(1, 64, 9, 7, 32, 2, 2);
    add(1, 66, 7, 9, 32, 2, 2);
    add(1, 4, 7, 7, 20, 2, 4);
    add(2, 40, 13, 15, 24, 2);
    add(3, 32, 6, 10, 17, 4, 1, false);

    for (size_t i = 0; i < cases.size(); ++i) {
        const FpCase& c = cases[i];
        const float tol = c.wino_order == 4 ? 1e-3f : 2e-4f;
        expect_fp_close(c, DataType::f32, tol, EpilogueActivateType::None, false,
                        8000 + i, static_cast<int>(i), ConvAlgorithm::Winograd);
    }

    // The half-precision route on the same extents, pinned to each order. F(4,3)
    // at f16 carries the order's own measured envelope, as in the fixed cases.
    const size_t f16_begin = cases.size();
    add(1, 32, 1, 1, 32, 2);
    add(1, 32, 3, 7, 33, 2);
    add(1, 33, 7, 3, 17, 2);
    add(1, 32, 15, 17, 33, 2);
    add(1, 32, 9, 9, 32, 4);
    add(1, 64, 14, 15, 48, 4);
    for (size_t i = f16_begin; i < cases.size(); ++i) {
        const FpCase& c = cases[i];
        const float tol = c.wino_order == 4 ? 8e-1f : nnops::test::kF16AccumTol;
        expect_fp_close(c, DataType::f16, tol, EpilogueActivateType::None, false,
                        8300 + i, static_cast<int>(i), ConvAlgorithm::Winograd);
    }
}


// ============================================================
// Asymmetric padding — ONNX's explicit pads = [top, left, bottom, right].
// The gather's origin moves with the leading pad and the output extent with
// both, so the same geometry must equal "zero-pad the activation explicitly,
// then run a valid conv".
// ============================================================

NNOPS_TEST(conv2d_asymmetric_padding_matches_explicit_pad) {
    constexpr int64_t N = 1, IC = 2, IH = 3, IW = 4, OC = 4, KH = 2, KW = 2;
    auto [in_vec, in_view] = test::make_random_tensor({N, IC, IH, IW});
    auto [w_vec, w_view] = test::make_random_tensor({OC, IC, KH, KW});
    (void)in_view;
    (void)w_view;

    auto in_cl = test::channel_first_to_channel_last<float>(in_vec, N, IC, IH, IW);
    auto w_hwio = test::oihw_to_hwio<float>(w_vec, OC, IC, KH, KW);

    Conv2DAttributes attrs;
    attrs.kernel_size = {KH, KW};
    attrs.padding_begin = {1, 0};  // top, left
    attrs.padding_end = {2, 3};    // bottom, right

    const int64_t in_shape[] = {N, IH, IW, IC};
    TensorView in(in_shape, DataType::f32, in_cl.data(), TensorLayout::NHWC);
    const int64_t w_shape[] = {KH, KW, IC, OC};
    TensorView w(w_shape, DataType::f32, w_hwio.data(), TensorLayout::HWIO);

    TensorDesc od;
    NNOPS_EXPECT_TRUE(is_ok(conv2d_output_desc(attrs, in.desc(), w.desc(), TensorDesc{}, od)));
    // OH = (3 + 1 + 2 - 2) + 1 = 5, OW = (4 + 0 + 3 - 2) + 1 = 6.
    NNOPS_EXPECT_EQ(od.dims[1], 5);
    NNOPS_EXPECT_EQ(od.dims[2], 6);
    NNOPS_EXPECT_EQ(od.dims[3], OC);

    std::vector<float> out(static_cast<size_t>(od.numel()));
    TensorView out_v(std::span<const int64_t>(od.dims.data(), static_cast<size_t>(od.rank)),
                     DataType::f32, out.data(), TensorLayout::NHWC);
    NNOPS_EXPECT_TRUE(is_ok(conv2d(attrs, out_v, in, w, TensorView{})));

    // The same activation, explicitly zero-padded and convolved with no pad.
    const int64_t PH = IH + attrs.padding_begin[0] + attrs.padding_end[0];
    const int64_t PW = IW + attrs.padding_begin[1] + attrs.padding_end[1];
    std::vector<float> padded(static_cast<size_t>(N * PH * PW * IC), 0.0f);
    for (int64_t h = 0; h < IH; ++h) {
        for (int64_t x = 0; x < IW; ++x) {
            const float* src = in_cl.data() + ((h * IW) + x) * IC;
            float* dst = padded.data() +
                         (((h + attrs.padding_begin[0]) * PW) + (x + attrs.padding_begin[1])) * IC;
            std::memcpy(dst, src, static_cast<size_t>(IC) * sizeof(float));
        }
    }
    const int64_t pad_shape[] = {N, PH, PW, IC};
    TensorView padded_v(pad_shape, DataType::f32, padded.data(), TensorLayout::NHWC);

    Conv2DAttributes valid = attrs;
    valid.padding_begin = {0, 0};
    valid.padding_end = {0, 0};
    valid.padding = {0, 0};
    std::vector<float> out_explicit(out.size());
    TensorView out_explicit_v(
        std::span<const int64_t>(od.dims.data(), static_cast<size_t>(od.rank)), DataType::f32,
        out_explicit.data(), TensorLayout::NHWC);
    NNOPS_EXPECT_TRUE(is_ok(conv2d(valid, out_explicit_v, padded_v, w, TensorView{})));

    for (size_t i = 0; i < out.size(); ++i) {
        NNOPS_EXPECT_NEAR(out[i], out_explicit[i], 1e-6f);
    }
}

NNOPS_TEST(conv2d_asymmetric_padding_rejected_by_winograd) {
    Conv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.padding_begin = {1, 0};
    attrs.padding_end = {1, 1};
    attrs.algorithm = ConvAlgorithm::Winograd;

    // Descriptors only: a U blob (PackedWinoWeightLast) is what the route wants.
    TensorDesc in; in.rank = 4; in.dtype = DataType::f32; in.layout = TensorLayout::NHWC;
    in.dims = {1, 8, 8, 32};
    TensorDesc u; u.rank = 4; u.dtype = DataType::f32; u.layout = TensorLayout::PackedWinoWeightLast;
    u.dims = {16, 1, 2, 16};
    TensorDesc out; out.rank = 4; out.dtype = DataType::f32; out.layout = TensorLayout::NHWC;
    out.dims = {1, 8, 8, 8};

    NNOPS_EXPECT_TRUE(conv2d_validate(attrs, in, u, TensorDesc{}, out) == Status::unsupported);
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_conv2d {

using namespace nnops;
using namespace nnops::test;

namespace {

struct ConvCase {
    int64_t n = 1, ic = 8, ih = 14, iw = 14;
    int64_t oc = 16;
    int64_t kh = 3, kw = 3;
    int64_t sh = 1, sw = 1;
    int64_t dh = 1, dw = 1;
    int64_t ph = 1, pw = 1;
    int64_t groups = 1;
    DataType dtype = DataType::f32;
    bool use_bias = false;
    bool add_to = false;
    bool pre_act = false;
    ConvAlgorithm algorithm = ConvAlgorithm::ImplicitGemm;
    Epilogue epilogue{};
};

struct Outputs {
    HostTensor tensor;
    int64_t oh = 0, ow = 0;
};

/// Run one case on both backends and compare. Returns the reference result so a
/// caller can cross-check two routes against each other.
Outputs run_case(const ConvCase& c, const char* what)
{
    Conv2DAttributes attrs;
    attrs.kernel_size = {c.kh, c.kw};
    attrs.stride = {c.sh, c.sw};
    attrs.dilation = {c.dh, c.dw};
    attrs.padding = {c.ph, c.pw};
    attrs.groups = c.groups;
    attrs.algorithm = c.algorithm;
    attrs.epilogue = c.epilogue;
    attrs.add_to = c.add_to;
    attrs.residual_pre_activation = c.pre_act;

    const TensorLayout act_layout = TensorLayout::NHWC;
    const TensorLayout wgt_layout = TensorLayout::HWIO;

    const int64_t icg = c.ic / c.groups;
    const int64_t ocg = c.oc / c.groups;

    // NHWC dims are the storage order: [N, H, W, C].
    HostTensor act = make_host_random(std::vector<int64_t>{c.n, c.ih, c.iw, c.ic}, c.dtype,
                                      false, 23, -0.5f, 0.5f, act_layout);
    HostTensor wgt = make_host_random(
        std::vector<int64_t>{c.kh, c.kw, icg, c.oc},
        c.dtype, false, 29, -0.25f, 0.25f, wgt_layout);
    HostTensor bias;
    if (c.use_bias) {
        bias = make_host_random(std::vector<int64_t>{c.oc}, c.dtype, false, 31, -0.25f, 0.25f);
    }
    (void)ocg;

    std::vector<TensorDesc> descs = {act.view.desc(), wgt.view.desc()};
    if (c.use_bias) { descs.push_back(bias.view.desc()); }

    const std::vector<TensorDesc> outs = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return conv2d_output_desc(at, d, o); }, descs);
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();

    Outputs res;
    // NHWC output dims are [N, H, W, C], so H and W sit above the channel axis.
    res.oh = od.dims[static_cast<size_t>(od.rank - 3)];
    res.ow = od.dims[static_cast<size_t>(od.rank - 2)];

    const auto seed = [&](uint64_t s) {
        return c.add_to ? make_host_random(od.dims, od.dtype, false, s, 0.0f, 0.5f,
                                           act_layout)
                        : make_host_zeroed(od.dims, od.dtype, false, act_layout);
    };
    HostTensor out_ref = seed(37);
    HostTensor out_dev = seed(37);

    std::vector<TensorView> cpu_ins = {act.view, wgt.view};
    if (c.use_bias) { cpu_ins.push_back(bias.view); }
    const auto call = [&](TensorView& o, std::span<const TensorView> i,
                          const ComputeContext& cctx) {
        const TensorView b = i.size() > 2 ? i[2] : TensorView{};
        return conv2d(attrs, o, i[0], i[1], b, cctx);
    };
    cpu_run_fn(call, out_ref.view, cpu_ins);

    DeviceTensor dact = to_device(act);
    DeviceTensor dwgt = to_device(wgt);
    DeviceTensor dbias;
    std::vector<TensorView> dev_ins = {dact.view, dwgt.view};
    if (c.use_bias) {
        dbias = to_device(bias);
        dev_ins.push_back(dbias.view);
    }
    DeviceTensor dout = alloc_like(out_dev.view, out_dev);
    cuda_run_fn(call, dout.view, dev_ins);
    from_device(dout, out_dev);

    // The f16 conv accumulates in the tensor core's f16 form by default, which
    // rounds the running sum every 16 k products: the bound grows with K, as in
    // the matmul suite.
    const int64_t k_depth = (c.ic / std::max<int64_t>(c.groups, 1)) * c.kh * c.kw;
    float tol_abs = c.dtype == DataType::f16
                        ? std::max(kF16AccumTol, static_cast<float>(k_depth) * 3.0e-4f)
                        : 1e-3f;
    const float tol_rel = c.dtype == DataType::f16 ? 2e-2f : 1e-4f;
    // A folded Q→DQ round trip is a quantizer: the two engines sum K in
    // different orders, so a product a few ulp either side of a code boundary
    // lands one step apart. One step is the contract's own resolution.
    if (c.epilogue.qdq_scale > 0.0f) {
        tol_abs = std::max(tol_abs, 1.5f * c.epilogue.qdq_scale);
    }
    expect_same(out_dev, out_ref, tol_abs, tol_rel, what);

    res.tensor = std::move(out_ref);
    return res;
}

}  // namespace

NNOPS_TEST(cuda_conv2d_geometry) {
    {
        ConvCase c;
        c.ic = 8; c.oc = 16;         run_case(c, "cuda_conv2d_geometry");
    }
    {
        ConvCase c;   // stride 2
        c.ic = 8; c.oc = 16; c.sh = c.sw = 2;
        c.ph = c.pw = 0;
        run_case(c, "cuda_conv2d_geometry");
    }
    {
        ConvCase c;   // 1x1
        c.ic = 16; c.oc = 32; c.kh = c.kw = 1;
        c.ph = c.pw = 0;
        run_case(c, "cuda_conv2d_geometry");
    }
    {
        ConvCase c;   // non-square filter, dilation 2
        c.ic = 6; c.oc = 12; c.kh = 3; c.kw = 2;
        c.dh = c.dw = 2; c.ph = 2; c.pw = 0;
        run_case(c, "cuda_conv2d_geometry");
    }
    {
        ConvCase c;   // 7x7 plane, several batches
        c.n = 2; c.ic = 16; c.oc = 24;         c.ih = c.iw = 7;
        run_case(c, "cuda_conv2d_geometry");
    }
}

/// A 1x1 convolution to one output channel takes the per-pixel dot route rather
/// than the dense GEMM's n = 1 tile: depth and segmentation heads end on this
/// shape, and at 518x518 it is a bandwidth pass over the activation.
NNOPS_TEST(cuda_conv2d_pw_one_channel) {
    ConvCase c;
    c.ic = 32;
    c.oc = 1;
    c.kh = c.kw = 1;
    c.ph = c.pw = 0;
    c.ih = c.iw = 64; ///< 4096 pixels, where the dense route's gate opens
    c.dtype = DataType::f16;
    c.use_bias = true;
    run_case(c, "cuda_conv2d_pw_one_channel");
    // The reduction's tail: an ic the 8-wide vector does not divide.
    ConvCase tail = c;
    tail.ic = 33;
    tail.ih = tail.iw = 32;
    run_case(tail, "cuda_conv2d_pw_one_channel tail");
    // The epilogue's activation and a batch axis riding the same kernel.
    Epilogue ep;
    ep.type = EpilogueActivateType::Relu;
    ConvCase act = c;
    act.n = 2;
    act.epilogue = ep;
    run_case(act, "cuda_conv2d_pw_one_channel relu");
}

NNOPS_TEST(cuda_conv2d_groups) {
    ConvCase c;
    c.ic = 8; c.oc = 16; c.groups = 2;
    run_case(c, "cuda_conv2d_groups");

    ConvCase d;
    d.ic = 8; d.oc = 8; d.groups = 8;
    run_case(d, "cuda_conv2d_groups");
}

NNOPS_TEST(cuda_conv2d_f16_add_to) {
    Epilogue ep;
    ep.type = EpilogueActivateType::Relu;

    ConvCase c;
    c.ic = 8; c.oc = 16; c.dtype = DataType::f16;
    c.use_bias = true; c.add_to = true; c.epilogue = ep;
    run_case(c, "cuda_conv2d_f16_add_to");

    // The same write-back where the 1x1 route lands: on the dense GEMM add_to
    // is the epilogue's residual pointer, and the clip bounds are its own.
    Epilogue pe;
    pe.type = EpilogueActivateType::LeakyRelu;
    pe.alpha = 0.1f;
    pe.min_clip = -1.0f;
    pe.max_clip = 1.0f;

    ConvCase p;
    p.ic = 32; p.oc = 48; p.kh = p.kw = 1; p.ph = p.pw = 0;
    p.dtype = DataType::f16;
    p.use_bias = true; p.add_to = true; p.epilogue = pe;
    run_case(p, "cuda_conv2d_f16_add_to");

    ConvCase q = p;
    q.dtype = DataType::f32;
    run_case(q, "cuda_conv2d_f16_add_to");

    // The same write-back on the wide-plane tile (128x64 of output), whose
    // Relu tag is its own instantiation of the kernel.
    ConvCase w;
    w.ic = 128; w.oc = 128; w.ih = w.iw = 112; w.kh = w.kw = 3; w.ph = w.pw = 1;
    w.dtype = DataType::f16;
    w.use_bias = true; w.add_to = true; w.epilogue = ep;
    run_case(w, "cuda_conv2d_f16_add_to");
}

/// The ResNet block's order: `relu(conv + identity)` rather than
/// `relu(conv) + identity`. The destination is pre-seeded with the residual
/// either way; the pre-activation form folds it in before the clamp and the
/// activation, which is the CUDA epilogue's beta slot on the dense route and
/// the store's own read on the tiled ones. Both routes and both dtypes.
NNOPS_TEST(cuda_conv2d_pre_activation_residual) {
    Epilogue relu;
    relu.type = EpilogueActivateType::Relu;

    // The implicit-GEMM tile with the residual folded in before the Relu tag.
    ConvCase c;
    c.ic = 8; c.oc = 16; c.dtype = DataType::f16;
    c.use_bias = true; c.add_to = true; c.pre_act = true; c.epilogue = relu;
    run_case(c, "cuda_conv2d_pre_activation_residual");

    // The 1x1 route (dense GEMM, where the term is beta * C) with a clamp that
    // must apply to the sum.
    Epilogue pe;
    pe.type = EpilogueActivateType::LeakyRelu;
    pe.alpha = 0.1f;
    pe.min_clip = -0.5f;
    pe.max_clip = 0.5f;
    ConvCase p;
    p.ic = 32; p.oc = 48; p.kh = p.kw = 1; p.ph = p.pw = 0;
    p.dtype = DataType::f16;
    p.use_bias = true; p.add_to = true; p.pre_act = true; p.epilogue = pe;
    run_case(p, "cuda_conv2d_pre_activation_residual");

    ConvCase q = p;
    q.dtype = DataType::f32;
    run_case(q, "cuda_conv2d_pre_activation_residual");

    // A wide plane: the 128x64 tile whose Relu tag is its own instantiation.
    ConvCase w;
    w.ic = 128; w.oc = 128; w.ih = w.iw = 112; w.kh = w.kw = 3; w.ph = w.pw = 1;
    w.dtype = DataType::f16;
    w.use_bias = true; w.add_to = true; w.pre_act = true; w.epilogue = relu;
    run_case(w, "cuda_conv2d_pre_activation_residual");

    // The depthwise route reads the same contract.
    ConvCase d;
    d.ic = d.oc = 32; d.groups = 32; d.dtype = DataType::f16;
    d.kh = d.kw = 3; d.ph = d.pw = 1;
    d.use_bias = true; d.add_to = true; d.pre_act = true; d.epilogue = relu;
    run_case(d, "cuda_conv2d_pre_activation_residual");
}

NNOPS_TEST(cuda_conv2d_qdq_epilogue) {
    // The QDQ output boundary folds into the write-back: the round trip runs
    // before the clip, then the activation — the CPU's order, on both the
    // implicit-GEMM and the depthwise routes.
    Epilogue rt;
    rt.qdq_scale = 0.011f;
    rt.qdq_zero_point = 5;
    rt.qdq_min = 0;
    rt.qdq_max = 255;

    ConvCase c;
    c.ic = 16; c.oc = 24;
    c.use_bias = true;
    c.epilogue = rt;
    run_case(c, "cuda_conv2d_qdq");

    // A round trip plus a clip and a non-Relu activation (what an integer
    // destination used to drop).
    Epilogue full = rt;
    full.min_clip = -1.5f;
    full.max_clip = 2.5f;
    full.type = EpilogueActivateType::HardSwish;

    ConvCase f;
    f.ic = 16; f.oc = 24; f.dtype = DataType::f16;
    f.use_bias = true;
    f.epilogue = full;
    run_case(f, "cuda_conv2d_qdq");

    // And the wide-plane tile's general tag: the round trip, the clip and a
    // switch-body activation together.
    ConvCase fw = f;
    fw.ic = 128; fw.oc = 128; fw.ih = fw.iw = 112; fw.kh = fw.kw = 3; fw.ph = fw.pw = 1;
    run_case(fw, "cuda_conv2d_qdq");

    // The depthwise route has its own epilogue helper; pin it too.
    ConvCase d;
    d.ic = 16; d.oc = 16; d.groups = 16;
    d.algorithm = ConvAlgorithm::Depthwise;
    d.use_bias = true;
    d.epilogue = full;
    run_case(d, "cuda_conv2d_qdq_depthwise");
}

NNOPS_TEST(cuda_conv2d_wide_channels) {
    // More than 64 output channels and more than 64 pixels: this is the shape
    // that exercises the second piece of a CTA tile wider than the 64-wide MMA
    // tile, which every smaller case here masks out completely.
    ConvCase c;
    c.ic = 64; c.oc = 128; c.ih = c.iw = 14; c.dtype = DataType::f16;
        c.use_bias = true;
    run_case(c, "cuda_conv2d_wide_channels");
}

NNOPS_TEST(cuda_conv2d_wide_planes) {
    // Planes of thousands of pixels rather than tens, so the grid is full and
    // the three things a small case masks all run at scale: the M edge and the
    // partial last tile, the split-K range, and the epilogue's per-row pixel
    // decode. 7x7 and 14x14 sit under one wave of the 64-pixel tile.
    struct Wide {
        int64_t n, ic, oc, side, kh, sh, groups;
        DataType dtype;
    };
    const Wide cases[] = {
        {1, 64, 64, 112, 3, 1, 1, DataType::f32},
        {1, 64, 64, 112, 3, 1, 1, DataType::f16},
        {1, 64, 128, 112, 3, 1, 1, DataType::f16},
        {1, 32, 32, 224, 1, 1, 1, DataType::f16},
        {1, 64, 64, 224, 3, 2, 1, DataType::f32},
        {2, 48, 64, 112, 3, 1, 1, DataType::f16},
        {1, 32, 32, 224, 3, 1, 2, DataType::f32},
        // Past the 65535-pixel wall the old guard stood at, and a stride-2 plane
        // that lands exactly on it: both are the fill's 32-bit offset span, and
        // the CPU oracle is what proves the span is the right bound.
        {1, 32, 32, 320, 3, 1, 1, DataType::f16},
        {1, 16, 32, 512, 3, 2, 1, DataType::f32},
        // The halo-staged 3x3 route: a 64-channel group and an output row that
        // is a whole number of 64-pixel blocks, which is its shape gate. The
        // four rows are the gate's edges -- one block a row, several, more than
        // one n tile, and a grouped layer whose slice is still 64 wide.
        {1, 64, 64, 64, 3, 1, 1, DataType::f16},
        {1, 64, 64, 128, 3, 1, 1, DataType::f16},
        {1, 64, 128, 192, 3, 1, 1, DataType::f16},
        {1, 128, 64, 128, 3, 1, 2, DataType::f16},
        // The wide-plane tile (128x64 of output, 32x32 warps): a plane past its
        // 12544-pixel line with a reduction past its K = 1152 one -- the two
        // gates together -- plus an oc that is not a multiple of the tile so the
        // n edge runs at scale.
        {1, 128, 128, 112, 3, 1, 1, DataType::f16},
        {1, 256, 200, 112, 3, 1, 1, DataType::f16},
        // Deep enough for the tap-fast k order (four k tiles a channel group)
        // and a group count that is not one of the tile's multiples.
        {1, 256, 256, 112, 3, 1, 1, DataType::f16},
        {1, 512, 320, 112, 3, 1, 1, DataType::f16},
        // The same tile over the longer tap walks the route also covers.
        {1, 128, 128, 112, 5, 1, 1, DataType::f16},
        {1, 64, 64, 112, 7, 1, 1, DataType::f16},
        // The 1x1 route on its dense-GEMM pose: past the gate (m = 16384) and in
        // the short-K window, so the filter takes the transposed copy.
        {1, 256, 256, 128, 1, 1, 1, DataType::f16},
        // A narrow-N f32 pointwise: the f32 engine's short-K row, where N is
        // smaller than its 64-wide tile (EfficientNet's first project conv).
        {1, 32, 16, 112, 1, 1, 1, DataType::f32},
    };
    for (const Wide& w : cases) {
        ConvCase c;
        c.n = w.n;
        c.ic = w.ic;
        c.oc = w.oc;
        c.ih = c.iw = w.side;
        c.kh = c.kw = w.kh;
        c.sh = c.sw = w.sh;
        c.ph = c.pw = w.kh / 2;
        c.groups = w.groups;
        c.dtype = w.dtype;
        c.use_bias = true;
        run_case(c, "cuda_conv2d_wide_planes");
    }
}

NNOPS_TEST(cuda_conv2d_i8) {
    // The quantized route on CUDA: a pre-quantized u8/s8 activation against an
    // s8 HWIO filter, compared bit for bit with the CPU route.
    // Integer destinations are exact by construction (the accumulate is int32);
    // the dequantizing ones use the fp tolerance.
    struct I8Conv {
        int64_t n, ic, ih, iw, oc, kh, kw, sh, sw, dh, dw, ph, pw, groups;
        DataType adt, odt;
        bool bias, relu;
        uint64_t seed;
        bool cl = true;    // NHWC activation + HWIO filter
        int32_t zp_x = 999;  // 999 keeps the default; else an explicit value
        bool sym_w = false;  // all-zero per-channel weight zero points
        Epilogue epi{};      // a plain/Relu epilogue unless set below
        bool fp_bias = false; // an integer destination's f32 bias (fp_stage)
    };
    // The QDQ boundary: an integer destination takes the dequantize → epilogue →
    // requantize write-back, and its bias is f32.
    Epilogue qdq_epi;
    qdq_epi.qdq_scale = 0.011f;
    qdq_epi.qdq_zero_point = 5;
    qdq_epi.qdq_min = 0;
    qdq_epi.qdq_max = 255;
    qdq_epi.min_clip = -1.0f;
    qdq_epi.max_clip = 2.0f;
    qdq_epi.type = EpilogueActivateType::HardSwish;

    static float eq_scales[64];
    static int32_t eq_zps[64];
    for (int i = 0; i < 64; ++i) {
        eq_scales[i] = 0.02f + 0.001f * float(i % 11);
        eq_zps[i] = (i % 9) - 4;
    }
    Epilogue eq_row_epi;
    eq_row_epi.type = EpilogueActivateType::Relu;
    eq_row_epi.quant = EpilogueQuantType::Requantize;
    eq_row_epi.quant_scales = eq_scales;
    eq_row_epi.quant_zero_points = eq_zps;
    eq_row_epi.quant_param_count = 64;
    Epilogue eq_tensor_epi = eq_row_epi;
    eq_tensor_epi.quant_param_count = 1;

    // Every (activation, destination) pair the quantized route resolves,
    // (NHWC activation + HWIO filter).
    const I8Conv cases[] = {
        // Isolation: s8 activation with a zero point of 0 and symmetric weights,
        // so the raw accumulate is the whole answer.
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, false, false, 77, true, 0, true},
        // Only the -zp_a·R_b[n] half is live (the weight zero points are zero).
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::s8, false, false, 79, true, 128, true},
        // Only the -(R_a[m] - K·zp_a)·zp_b[n] half is live (the activation zero
        // point is zero).
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, false, false, 78, true, 0, false},

        // IC/G a multiple of 16 so the vector A-fill runs.
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::s8, true, true, 111, true},
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, true, false, 113, true},
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::u8, true, true, 115, true},
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::u8, true, true, 117, true},
        {1, 16, 8, 8, 8, 1, 1, 1, 1, 1, 1, 0, 0, 1, DataType::u8, DataType::f32, true, true, 119, true},
        {1, 16, 8, 8, 8, 1, 1, 1, 1, 1, 1, 0, 0, 1, DataType::s8, DataType::f32, false, false, 121, true},
        {1, 16, 8, 8, 8, 3, 3, 2, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::f16, true, true, 123, true},
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 2, 1, 1, 1, 1, DataType::s8, DataType::f16, true, true, 125, true},
        // Groups split ICG to 8, so this one takes the scalar fill.
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 2, DataType::u8, DataType::s8, true, true, 127, true},
        // Planes wider than the 64-pixel tile, on both fills: the per-pixel
        // activation sums are shared memory indexed by tile row.
        {1, 16, 16, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::s8, true, true, 133, true},
        {1, 16, 12, 12, 16, 3, 3, 1, 1, 1, 1, 1, 1, 2, DataType::u8, DataType::u8, true, true, 137, true},

        // And planes of thousands of pixels, for the same three reasons as the
        // fp wide-plane table.
        {1, 64, 112, 112, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::s8, true, true, 211, true},
        {1, 32, 224, 224, 32, 1, 1, 1, 1, 1, 1, 0, 0, 1, DataType::s8, DataType::f32, false, false, 213, true},

        // Depthwise-shaped groups (IC/G = OC/G = 1) stay on the quantized GEMM.
        {1, 16, 8, 8, 16, 3, 3, 1, 1, 1, 1, 1, 1, 16, DataType::s8, DataType::u8, true, true, 131, true},

        // s8 -> s8 (symmetric quantization) beyond the first cases' 8x8 tile:
        // 128 channels a CTA is the wide tile, OC = 24 misses the 16 B copy-out
        // unit and falls to the 4 B one, and the grouped one splits ICG to 16.
        {1, 128, 16, 16, 128, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, true, false, 301, true, 0, true},
        {1, 32, 32, 32, 24, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, true, true, 303, true, -6, false},
        {1, 32, 16, 16, 32, 3, 3, 1, 1, 1, 1, 1, 1, 2, DataType::s8, DataType::s8, true, false, 305, true, 0, false},
        {1, 64, 56, 56, 128, 1, 1, 1, 1, 1, 1, 0, 0, 1, DataType::s8, DataType::s8, true, false, 307, true, 0, true},

        // Planes small enough for the k reduction to be cut, so the split
        // reduce's plane sums and the per-split activation sums are what
        // produce the answer; the second one leaves through the dequant path.
        {1, 256, 14, 14, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, true, true, 311, true, 0, false},
        {1, 128, 7, 7, 128, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::f32, false, false, 313, true, 0, false},

        // The QDQ output boundary on an integer destination, with the f32 bias
        // the folded chain carries: both storage signs, a clip and a non-Relu
        // activation, and an oc tail that leaves the 16 B copy-out unit (the
        // scalar copy-out has to carry the required codes too).
        {1, 16, 8, 8, 24, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::u8, true, false, 401, true, 128, false, qdq_epi, true},
        {1, 16, 8, 8, 32, 3, 3, 1, 1, 1, 1, 1, 1, 2, DataType::s8, DataType::s8, true, false, 403, true, 0, false, qdq_epi, true},

        // The folded graph's common shape: a plain epilogue, a uint8
        // destination, and the Conv bias left in f32 (ONNX keeps it there).
        // The MobileNetV2 divergence first showed up on exactly this pose at
        // 14x14x576, so it gets its own row at the model's geometry.
        {1, 576, 14, 14, 96, 1, 1, 1, 1, 1, 1, 0, 0, 1, DataType::u8, DataType::u8, true, false, 407, true, 126, false, Epilogue{}, true},

        // The epilogue's per-row and per-tensor Requantize stage overriding the
        // destination grid (an integer output; 8x8 output pixels = 64 rows).
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, true, false, 421, true, 0, true, eq_row_epi},
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, true, false, 423, true, 0, true, eq_tensor_epi},
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const I8Conv& c = cases[ci];
        const int64_t icg = c.ic / c.groups;
        test::XorShift128 rng(c.seed);
        const int64_t an = c.n * c.ic * c.ih * c.iw;
        std::vector<uint8_t> a(static_cast<size_t>(an));
        for (auto& e : a) { e = static_cast<uint8_t>(rng.next_u64() & 0xFFu); }
        const int64_t wn = c.oc * icg * c.kh * c.kw;
        std::vector<int8_t> w(static_cast<size_t>(wn));
        for (auto& e : w) {
            e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127);
        }

        std::vector<float> w_s(static_cast<size_t>(c.oc));
        std::vector<int32_t> w_zp(static_cast<size_t>(c.oc));
        for (int64_t i = 0; i < c.oc; ++i) {
            w_s[static_cast<size_t>(i)] = 0.008f + 0.001f * float(i % 5);
            w_zp[static_cast<size_t>(i)] = c.sym_w ? 0 : int32_t(i % 7) - 3;
        }

        QuantParams qa;
        qa.scale = 0.0078125f;
        qa.zero_point = c.zp_x != 999 ? c.zp_x : (c.adt == DataType::u8 ? 128 : -6);
        QuantParams qw;
        qw.granularity = QuantGranularity::PerChannel;
        qw.scale_data = w_s.data();
        qw.zero_point_data = w_zp.data();
        qw.num_scales = c.oc;
        qw.scale = 0.008f;
        qw.zero_point = 0;
        QuantParams qc;
        qc.scale = 0.03f;
        qc.zero_point = c.odt == DataType::u8 ? 110 : 0;

        const bool int_out = c.odt == DataType::s32 || c.odt == DataType::s8 ||
                             c.odt == DataType::u8;
        const DataType bdt = int_out ? (c.fp_bias ? DataType::f32 : DataType::s32) : c.odt;
        std::vector<uint8_t> bias_bytes;
        if (c.bias) {
            bias_bytes.resize(static_cast<size_t>(c.oc) *
                              size_t(data_type_size(bdt)));
            for (int64_t i = 0; i < c.oc; ++i) {
                if (bdt == DataType::s32) {
                    reinterpret_cast<int32_t*>(bias_bytes.data())[i] =
                        int32_t(rng.next_u64() % 2001) - 1000;
                } else if (bdt == DataType::f16) {
                    reinterpret_cast<nnops::backend::cpu::half*>(
                        bias_bytes.data())[i] =
                        nnops::backend::cpu::float_to_half(
                            rng.next_float(-0.5f, 0.5f));
                } else {
                    reinterpret_cast<float*>(bias_bytes.data())[i] =
                        rng.next_float(-0.5f, 0.5f);
                }
            }
        }

        Conv2DAttributes attrs;
        attrs.kernel_size = {c.kh, c.kw};
        attrs.stride = {c.sh, c.sw};
        attrs.dilation = {c.dh, c.dw};
        attrs.padding = {c.ph, c.pw};
        attrs.groups = c.groups;
        attrs.output_dtype = c.odt;
        attrs.epilogue = c.epi;
        if (c.relu) { attrs.epilogue.type = EpilogueActivateType::Relu; }

        const auto view = [](const std::vector<int64_t>& sh, DataType dt,
                             void* d, TensorLayout lay,
                             const QuantParams& qp = {}) {
            return TensorView(std::span<const int64_t>(sh.data(), sh.size()), dt,
                              d, lay, qp);
        };
        const TensorLayout alay = TensorLayout::NHWC;
        const TensorLayout wlay = TensorLayout::HWIO;
        const std::vector<int64_t> ashape = {c.n, c.ih, c.iw, c.ic};
        const std::vector<int64_t> wshape = {c.kh, c.kw, icg, c.oc};

        TensorView av = view(ashape, c.adt, a.data(), alay, qa);
        TensorView wv = view(wshape, DataType::s8, w.data(), wlay, qw);
        TensorView biasv;
        std::vector<TensorView> ins = {av, wv};
        std::vector<TensorDesc> descs = {av.desc(), wv.desc()};
        if (c.bias) {
            biasv = view({c.oc}, bdt, bias_bytes.data(), TensorLayout::Dense);
            ins.push_back(biasv);
            descs.push_back(biasv.desc());
        }

        const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return conv2d_output_desc(at, d, o); }, descs).front();
        const auto call = [&](TensorView& o, std::span<const TensorView> i,
                              const ComputeContext& cctx) {
            const TensorView b = i.size() > 2 ? i[2] : TensorView{};
            return conv2d(attrs, o, i[0], i[1], b, cctx);
        };
        const std::vector<int64_t> odims(od.dims.begin(), od.dims.begin() + od.rank);
        int64_t on = 1;
        for (auto d : odims) { on *= d; }
        const size_t obytes = static_cast<size_t>(on) *
                              size_t(data_type_size(od.dtype));
        std::vector<uint8_t> out_cpu(obytes, 0);
        std::vector<uint8_t> out_dev(obytes, 0);
        TensorView cv = view(odims, od.dtype, out_cpu.data(), od.layout, qc);
        cpu_run_fn(call, cv, ins);

        CudaBuffer da(static_cast<size_t>(an)), dw(static_cast<size_t>(wn));
        da.upload(a.data(), a.size());
        dw.upload(w.data(), w.size());
        TensorView dav = view(ashape, c.adt, da.data(), alay, qa);
        TensorView dwv = view(wshape, DataType::s8, dw.data(), wlay, qw);
        CudaBuffer dbias;
        std::vector<TensorView> dins = {dav, dwv};
        if (c.bias) {
            dbias = CudaBuffer(bias_bytes.size());
            dbias.upload(bias_bytes.data(), bias_bytes.size());
            dins.push_back(view({c.oc}, bdt, dbias.data(), TensorLayout::Dense));
        }
        CudaBuffer dout(obytes);
        TensorView dcv = view(odims, od.dtype, dout.data(), od.layout, qc);
        // Twice: the automatic split-K rule, then a forced cut. The forced arm is
        // the one compared with the CPU below, and the two must agree with each
        // other on every shape -- not just the ones the heuristic picks.
        auto run_arm = [&](int forced) {
            nnops::detail::cuda_splitk.store(forced, std::memory_order_relaxed);
            dout.zero();
            cuda_run_fn(call, dcv, dins);
            dout.download(out_dev.data(), obytes);
        };
        run_arm(-1);
        std::vector<uint8_t> out_auto(out_dev);
        run_arm(3);
        nnops::detail::cuda_splitk.store(-1, std::memory_order_relaxed);
        NNOPS_EXPECT_TRUE(out_auto == out_dev);

        if (int_out) {
            if (std::memcmp(out_cpu.data(), out_dev.data(), obytes) != 0) {
                const size_t esz = size_t(data_type_size(od.dtype));
                const size_t n = obytes / esz;
                size_t bad = 0;
                while (bad < n &&
                       std::memcmp(out_cpu.data() + bad * esz,
                                   out_dev.data() + bad * esz, esz) == 0) {
                    ++bad;
                }
                char msg[512];
                const auto cpu_at = [&](size_t k) {
                    return od.dtype == DataType::s8 ? int(int8_t(out_cpu[k]))
                                                    : int(out_cpu[k]);
                };
                const auto cuda_at = [&](size_t k) {
                    return od.dtype == DataType::s8 ? int(int8_t(out_dev[k]))
                                                    : int(out_dev[k]);
                };
                int off = std::snprintf(msg, sizeof(msg),
                              "conv2d_i8 case %zu (cl=%d act=%d out=%d): elem %zu; "
                              "cpu:", ci, int(c.cl), int(c.adt), int(c.odt), bad);
                for (size_t k = 0; k < 8 && k < n; ++k) {
                    off += std::snprintf(msg + off, sizeof(msg) - size_t(off), " %d",
                                         od.dtype == DataType::s8
                                             ? int(int8_t(out_cpu[k]))
                                             : int(out_cpu[k]));
                }
                off += std::snprintf(msg + off, sizeof(msg) - size_t(off), " | cuda:");
                for (size_t k = 0; k < 8 && k < n; ++k) {
                    off += std::snprintf(msg + off, sizeof(msg) - size_t(off), " %d",
                                         cuda_at(k));
                }
                off += std::snprintf(msg + off, sizeof(msg) - size_t(off),
                                     " | at bad elem: cpu %d cuda %d", cpu_at(bad),
                                     cuda_at(bad));
                throw std::runtime_error(msg);
            }
            continue;
        }
        const size_t n = obytes / size_t(data_type_size(od.dtype));
        for (size_t i = 0; i < n; ++i) {
            float x = 0.0f, y = 0.0f;
            if (od.dtype == DataType::f16) {
                x = nnops::backend::cpu::half_to_float(
                    reinterpret_cast<const nnops::backend::cpu::half*>(
                        out_dev.data())[i]);
                y = nnops::backend::cpu::half_to_float(
                    reinterpret_cast<const nnops::backend::cpu::half*>(
                        out_cpu.data())[i]);
            } else {
                x = reinterpret_cast<const float*>(out_dev.data())[i];
                y = reinterpret_cast<const float*>(out_cpu.data())[i];
            }
            NNOPS_EXPECT_TRUE(std::fabs(x - y) <=
                              1e-4f * std::max(1.0f, std::fabs(y)));
        }
    }

    // An s32 destination has no Conv2D route on either backend (MatMul keeps it).
    {
        const int64_t ashape[] = {1, 8, 8, 4};   // NHWC [N, H, W, C]
        const int64_t wshape[] = {3, 3, 4, 6};
        std::vector<uint8_t> a(1 * 4 * 8 * 8, 1);
        std::vector<int8_t> w(6 * 4 * 3 * 3, 1);
        QuantParams qa;
        qa.scale = 0.01f;
        qa.zero_point = 128;
        QuantParams qw;
        qw.scale = 0.01f;
        qw.zero_point = 0;
        TensorView av(ashape, DataType::u8, a.data(), TensorLayout::NHWC, qa);
        TensorView wv(wshape, DataType::s8, w.data(), TensorLayout::HWIO, qw);
        const int64_t cshape[] = {1, 6, 6, 6};
        std::vector<int32_t> out(1 * 6 * 6 * 6, 0);
        TensorView cv(cshape, DataType::s32, out.data(), TensorLayout::NHWC);

        Conv2DAttributes attrs;
        attrs.kernel_size = {3, 3};
        attrs.padding = {1, 1};
        attrs.output_dtype = DataType::s32;
        NNOPS_EXPECT_EQ(conv2d(attrs, cv, av, wv, {}, cuda_context()),
                        Status::unsupported);
    }
}

/// The prepacked filter is the same bytes the gather would have produced, so
/// the packed call must be bit-identical to the raw one — not merely close. The
/// cases walk the packer's three tails: an oc block the tile only half fills, an
/// icg that does not divide a 16-byte run, and a group count that makes every
/// group one row wide.
NNOPS_TEST(cuda_conv2d_i8_packed_filter) {
    struct PackedCase {
        int64_t ic, ih, iw, oc, kh, kw, groups;
    };
    const PackedCase cases[] = {
        // ResNet's stem: three input channels, a 7x7 window, and a K that is
        // not a whole tile -- the blob's padded tail.
        {3, 224, 224, 64, 7, 7, 1},
        {64, 32, 32, 64, 3, 3, 1},
        {16, 8, 8, 40, 3, 3, 1},
        {8, 8, 8, 16, 3, 3, 8},
        {64, 16, 16, 128, 1, 1, 1},
        {24, 8, 8, 64, 3, 3, 1},
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const PackedCase& c = cases[ci];
        const int64_t icg = c.ic / c.groups;
        test::XorShift128 rng(311 + ci);

        const int64_t an = c.ic * c.ih * c.iw;
        std::vector<uint8_t> a(static_cast<size_t>(an));
        for (auto& e : a) { e = static_cast<uint8_t>(rng.next_u64() & 0xFFu); }
        const int64_t wn = c.oc * icg * c.kh * c.kw;
        std::vector<int8_t> w(static_cast<size_t>(wn));
        for (auto& e : w) { e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127); }

        std::vector<float> w_s(static_cast<size_t>(c.oc));
        std::vector<int32_t> w_zp(static_cast<size_t>(c.oc));
        for (int64_t i = 0; i < c.oc; ++i) {
            w_s[static_cast<size_t>(i)] = 0.008f + 0.001f * float(i % 5);
            w_zp[static_cast<size_t>(i)] = int32_t(i % 7) - 3;
        }
        QuantParams qa;
        qa.scale = 0.0078125f;
        qa.zero_point = 128;
        QuantParams qw;
        qw.granularity = QuantGranularity::PerChannel;
        qw.scale_data = w_s.data();
        qw.zero_point_data = w_zp.data();
        qw.num_scales = c.oc;
        qw.scale = 0.008f;
        qw.zero_point = 0;
        QuantParams qc;
        qc.scale = 0.03f;
        qc.zero_point = 0;

        Conv2DAttributes attrs;
        attrs.kernel_size = {c.kh, c.kw};
        attrs.padding = {c.kh / 2, c.kw / 2};
        attrs.groups = c.groups;
        attrs.output_dtype = DataType::s8;

        const auto view = [](const std::vector<int64_t>& sh, DataType dt, void* d,
                             TensorLayout lay, const QuantParams& qp) {
            return TensorView(std::span<const int64_t>(sh.data(), sh.size()), dt, d, lay, qp);
        };
        const std::vector<int64_t> ashape = {1, c.ih, c.iw, c.ic};
        const std::vector<int64_t> wshape = {c.kh, c.kw, icg, c.oc};
        TensorView av = view(ashape, DataType::u8, nullptr, TensorLayout::NHWC, qa);
        TensorView wv = view(wshape, DataType::s8, nullptr, TensorLayout::HWIO, qw);
        const std::vector<TensorDesc> descs = {av.desc(), wv.desc()};
        const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return conv2d_output_desc(at, d, o); }, descs).front();
        const std::vector<int64_t> odims(od.dims.begin(), od.dims.begin() + od.rank);
        int64_t on = 1;
        for (auto d : odims) { on *= d; }

        CudaBuffer da(static_cast<size_t>(an)), dw(static_cast<size_t>(wn));
        da.upload(a.data(), a.size());
        dw.upload(w.data(), w.size());
        TensorView dav = view(ashape, DataType::u8, da.data(), TensorLayout::NHWC, qa);
        TensorView dwv = view(wshape, DataType::s8, dw.data(), TensorLayout::HWIO, qw);

        // The raw arm, then the two-step pack and the same call over the blob.
        CudaBuffer draw(static_cast<size_t>(on));
        draw.zero();
        TensorView drawv = view(odims, DataType::s8, draw.data(), od.layout, qc);
        conv2d(attrs, drawv, dav, dwv, {}, cuda_context());

        TensorDesc qd;
        NNOPS_EXPECT_EQ(conv2d_prepack_weight_desc(attrs, dwv, std::nullopt, cuda_context(), qd),
                        Status::ok);
        NNOPS_EXPECT_TRUE(qd.rank == 2);
        NNOPS_EXPECT_TRUE(qd.layout == TensorLayout::PackedHWIOCuda);
        NNOPS_EXPECT_EQ(qd.dims[0], c.oc);
        CudaBuffer dblob(static_cast<size_t>(qd.numel()));
        const std::vector<int64_t> bshape = {qd.dims[0], qd.dims[1]};
        TensorView bv = view(bshape, DataType::s8, dblob.data(), qd.layout, qw);
        NNOPS_EXPECT_EQ(conv2d_prepack_weight(attrs, dwv, bv, cuda_context()), Status::ok);
        NNOPS_CUDA_CHECK(cudaDeviceSynchronize());

        CudaBuffer dpacked(static_cast<size_t>(on));
        dpacked.zero();
        TensorView dpackedv = view(odims, DataType::s8, dpacked.data(), od.layout, qc);
        conv2d(attrs, dpackedv, dav, bv, {}, cuda_context());

        std::vector<int8_t> raw(static_cast<size_t>(on)), packed(static_cast<size_t>(on));
        draw.download(raw.data(), raw.size());
        dpacked.download(packed.data(), packed.size());
        if (std::memcmp(raw.data(), packed.data(), raw.size()) != 0) {
            size_t bad = 0;
            while (bad < raw.size() && raw[bad] == packed[bad]) { ++bad; }
            char msg[512];
            std::snprintf(msg, sizeof(msg),
                          "conv2d_i8 packed case %zu (ic=%lld oc=%lld g=%lld k%lldx%lld): "
                          "elem %zu of %zu; raw %d packed %d",
                          ci, (long long)c.ic, (long long)c.oc, (long long)c.groups,
                          (long long)c.kh, (long long)c.kw, bad, raw.size(), int(raw[bad]),
                          int(packed[bad]));
            throw std::runtime_error(msg);
        }
    }
}

/// The quantized depthwise route against the quantized GEMM it replaced. Both
/// accumulate the same int32 — the GEMM through its zero-point compensation,
/// this kernel per channel vector — and share the epilogue arithmetic, so the
/// two CUDA arms must agree byte for byte. The CPU twin dequantizes the filter
/// and accumulates in f32, so its codes are allowed one step of difference.
NNOPS_TEST(cuda_conv2d_i8_depthwise) {
    // The quantized depthwise route against the quantized GEMM it replaced, and
    // both against a naive reference. The two CUDA routes accumulate the same
    // int32 — the GEMM through its zero-point compensation, this kernel per
    // channel vector — and share the epilogue arithmetic, so they must agree
    // byte for byte. The reference pins the padding rule: a tap outside the
    // window contributes nothing, which is what a padded activation equal to
    // the zero point means.
    struct DwCase {
        int64_t n, c, ih, iw, k, sh, sw, dh, dw, ph, pw;
        DataType adt, odt;
        bool bias, relu;
        uint64_t seed;
        int32_t zp_x;
        Epilogue epi{};
    };
    Epilogue qdq_epi;
    qdq_epi.qdq_scale = 0.011f;
    qdq_epi.qdq_zero_point = 5;
    qdq_epi.qdq_min = 0;
    qdq_epi.qdq_max = 255;
    qdq_epi.min_clip = -2.0f;
    qdq_epi.max_clip = 3.0f;
    qdq_epi.type = EpilogueActivateType::Relu;

    const DwCase cases[] = {
        // Channel widths that pick each vector: 16 (16 B), 24 and 8 (8 B), 12
        // and 20 (4 B), 7 (the scalar script). Both storage signs.
        {1, 16, 8, 8, 3, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::u8, true, true, 11, 128},
        {1, 16, 8, 8, 3, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, false, false, 12, 0},
        {1, 24, 9, 9, 3, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::s8, true, false, 13, 128},
        {1, 12, 7, 7, 3, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::u8, true, true, 14, -3},
        {1, 20, 7, 7, 3, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::u8, true, true, 14, -3},
        {1, 8, 7, 7, 3, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::u8, true, true, 14, -3},
        {1, 7, 7, 7, 3, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, true, false, 20, 0},
        // Stride 2, then dilation 2.
        {1, 32, 11, 11, 3, 2, 2, 1, 1, 1, 1, DataType::u8, DataType::u8, true, false, 15, 120},
        {1, 32, 10, 10, 3, 1, 1, 2, 2, 2, 2, DataType::s8, DataType::s8, true, true, 16, 0},
        // 1x1 and 5x5 taps.
        {1, 16, 6, 6, 1, 1, 1, 1, 1, 0, 0, DataType::u8, DataType::u8, true, true, 17, 128},
        {1, 16, 9, 9, 5, 1, 1, 1, 1, 2, 2, DataType::u8, DataType::s8, false, false, 18, 110},
        // The dequantizing stores.
        {1, 16, 8, 8, 3, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::f32, true, true, 21, 128},
        {1, 16, 8, 8, 3, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::f16, false, false, 22, 0},
        // The folded QDQ boundary on an integer destination, whose bias the
        // Depthwise contract makes f32.
        {1, 16, 8, 8, 3, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::u8, true, false, 23, 128,
         qdq_epi},
        // A real layer's geometry: 64 channels on a 56x56 plane.
        {1, 64, 56, 56, 3, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::u8, true, true, 24, 124},
    };

    const auto view = [](const std::vector<int64_t>& sh, DataType dt, void* d, TensorLayout lay,
                         const QuantParams& qp) {
        return TensorView(std::span<const int64_t>(sh.data(), sh.size()), dt, d, lay, qp);
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const DwCase& c = cases[ci];
        test::XorShift128 rng(c.seed);
        const int64_t an = c.n * c.ih * c.iw * c.c;
        std::vector<uint8_t> a(static_cast<size_t>(an));
        for (auto& e : a) {
            e = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        }
        const int64_t wn = c.c * c.k * c.k;
        std::vector<int8_t> w(static_cast<size_t>(wn));
        for (auto& e : w) {
            e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127);
        }
        std::vector<float> w_s(static_cast<size_t>(c.c));
        std::vector<int32_t> w_zp(static_cast<size_t>(c.c));
        for (int64_t i = 0; i < c.c; ++i) {
            w_s[static_cast<size_t>(i)] = 0.008f + 0.001f * float(i % 5);
            w_zp[static_cast<size_t>(i)] = int32_t(i % 5) - 2;
        }

        QuantParams qa;
        qa.scale = 0.0078125f;
        qa.zero_point = c.zp_x;
        QuantParams qw;
        qw.granularity = QuantGranularity::PerChannel;
        qw.scale_data = w_s.data();
        qw.zero_point_data = w_zp.data();
        qw.num_scales = c.c;
        qw.scale = 0.008f;
        qw.zero_point = 0;
        QuantParams qc;
        qc.scale = 0.03f;
        qc.zero_point = c.odt == DataType::u8 ? 110 : 0;

        const bool int_out = c.odt == DataType::s8 || c.odt == DataType::u8;
        const DataType bdt = int_out ? DataType::f32 : c.odt;
        std::vector<uint8_t> bias_bytes;
        if (c.bias) {
            bias_bytes.resize(static_cast<size_t>(c.c) * size_t(data_type_size(bdt)));
            for (int64_t i = 0; i < c.c; ++i) {
                if (bdt == DataType::f16) {
                    reinterpret_cast<nnops::backend::cpu::half*>(bias_bytes.data())[i] =
                        nnops::backend::cpu::float_to_half(rng.next_float(-0.5f, 0.5f));
                } else {
                    reinterpret_cast<float*>(bias_bytes.data())[i] =
                        rng.next_float(-0.5f, 0.5f);
                }
            }
        }

        Conv2DAttributes attrs;
        attrs.kernel_size = {c.k, c.k};
        attrs.stride = {c.sh, c.sw};
        attrs.dilation = {c.dh, c.dw};
        attrs.padding = {c.ph, c.pw};
        attrs.groups = c.c;
        attrs.output_dtype = c.odt;
        attrs.epilogue = c.epi;
        if (c.relu) {
            attrs.epilogue.type = EpilogueActivateType::Relu;
        }

        const std::vector<int64_t> ashape = {c.n, c.ih, c.iw, c.c};
        const std::vector<int64_t> wshape = {c.k, c.k, 1, c.c};
        std::vector<TensorView> ins = {
            view(ashape, c.adt, a.data(), TensorLayout::NHWC, qa),
            view(wshape, DataType::s8, w.data(), TensorLayout::HWIO, qw)};
        std::vector<TensorDesc> descs = {ins[0].desc(), ins[1].desc()};
        if (c.bias) {
            ins.push_back(
                view({c.c}, bdt, bias_bytes.data(), TensorLayout::Dense, QuantParams{}));
            descs.push_back(ins.back().desc());
        }
        const TensorDesc od =
            desc_one(attrs,
                     [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) {
                         return conv2d_output_desc(at, d, o);
                     },
                     descs)
                .front();
        const std::vector<int64_t> odims(od.dims.begin(), od.dims.begin() + od.rank);
        int64_t on = 1;
        for (auto d : odims) {
            on *= d;
        }
        const size_t obytes = static_cast<size_t>(on) * size_t(data_type_size(od.dtype));

        const auto run = [&](void* out, ConvAlgorithm algorithm, const ComputeContext& cctx) {
            Conv2DAttributes at = attrs;
            at.algorithm = algorithm;
            TensorView o = view(odims, od.dtype, out, od.layout, qc);
            const TensorView b = ins.size() > 2 ? ins[2] : TensorView{};
            return conv2d(at, o, ins[0], ins[1], b, cctx);
        };

        CudaBuffer da(static_cast<size_t>(an)), dw(static_cast<size_t>(wn));
        da.upload(a.data(), a.size());
        dw.upload(w.data(), w.size());
        ins[0] = view(ashape, c.adt, da.data(), TensorLayout::NHWC, qa);
        ins[1] = view(wshape, DataType::s8, dw.data(), TensorLayout::HWIO, qw);
        CudaBuffer dbias;
        if (c.bias) {
            dbias = CudaBuffer(bias_bytes.size());
            dbias.upload(bias_bytes.data(), bias_bytes.size());
            ins[2] = view({c.c}, bdt, dbias.data(), TensorLayout::Dense, QuantParams{});
        }
        std::vector<uint8_t> out_gemm(obytes, 0);
        std::vector<uint8_t> out_dw(obytes, 0);
        CudaBuffer dgemm(obytes), ddw(obytes);
        NNOPS_EXPECT_EQ(run(dgemm.data(), ConvAlgorithm::ImplicitGemm, cuda_context()),
                        Status::ok);
        NNOPS_EXPECT_EQ(run(ddw.data(), ConvAlgorithm::Depthwise, cuda_context()), Status::ok);
        NNOPS_CUDA_CHECK(cudaDeviceSynchronize());
        dgemm.download(out_gemm.data(), obytes);
        ddw.download(out_dw.data(), obytes);

        if (out_gemm != out_dw) {
            size_t bad = 0;
            while (bad < obytes && out_gemm[bad] == out_dw[bad]) {
                ++bad;
            }
            char msg[512];
            std::snprintf(msg, sizeof(msg),
                          "conv2d_i8 depthwise case %zu (c=%lld k%lld stride %lld): byte %zu; "
                          "gemm %d depthwise %d",
                          ci, (long long)c.c, (long long)c.k, (long long)c.sh, bad,
                          int(out_gemm[bad]), int(out_dw[bad]));
            throw std::runtime_error(msg);
        }

        // The naive reference: the accumulate over the taps inside the window,
        // the dequantizing store's f32 epilogue, then the requant.
        const int64_t OH = od.dims[od.rank - 3];
        const int64_t OW = od.dims[od.rank - 2];
        const size_t n = obytes / size_t(data_type_size(od.dtype));
        for (size_t i = 0; i < n; ++i) {
            const int64_t ch = int64_t(i) % c.c;
            const int64_t rest = int64_t(i) / c.c;
            const int64_t ow = rest % OW;
            const int64_t oh = (rest / OW) % OH;
            int64_t acc = 0;
            for (int64_t kh = 0; kh < c.k; ++kh) {
                const int64_t ih = oh * c.sh + kh * c.dh - c.ph;
                if (ih < 0 || ih >= c.ih) {
                    continue;
                }
                for (int64_t kw = 0; kw < c.k; ++kw) {
                    const int64_t iw = ow * c.sw + kw * c.dw - c.pw;
                    if (iw < 0 || iw >= c.iw) {
                        continue;
                    }
                    const size_t xi = size_t((ih * c.iw + iw) * c.c + ch);
                    const size_t wi = size_t((kh * c.k + kw) * c.c + ch);
                    const int32_t xa =
                        c.adt == DataType::s8
                            ? int32_t(reinterpret_cast<const int8_t*>(a.data())[xi])
                            : int32_t(a[xi]);
                    acc += (xa - c.zp_x) * (int32_t(w[wi]) - w_zp[size_t(ch)]);
                }
            }
            float f = float(acc) * (qa.scale * w_s[size_t(ch)]);
            if (c.bias) {
                f += bdt == DataType::f16
                         ? nnops::backend::cpu::half_to_float(
                               reinterpret_cast<const nnops::backend::cpu::half*>(
                                   bias_bytes.data())[ch])
                         : reinterpret_cast<const float*>(bias_bytes.data())[ch];
            }
            f = nnops::apply_epilogue(attrs.epilogue, f);
            if (int_out) {
                const bool u8_dst = od.dtype == DataType::u8;
                float q = std::nearbyintf(f * (1.0f / qc.scale)) + float(qc.zero_point);
                q = std::min(std::max(q, u8_dst ? 0.0f : -128.0f), u8_dst ? 255.0f : 127.0f);
                const int x = od.dtype == DataType::s8
                                  ? int(reinterpret_cast<const int8_t*>(out_dw.data())[i])
                                  : int(out_dw[i]);
                NNOPS_EXPECT_TRUE(std::abs(x - int(q)) <= 1);
                continue;
            }
            float y = 0.0f;
            if (od.dtype == DataType::f16) {
                y = nnops::backend::cpu::half_to_float(
                    reinterpret_cast<const nnops::backend::cpu::half*>(out_dw.data())[i]);
                f = nnops::backend::cpu::half_to_float(
                    nnops::backend::cpu::float_to_half(f));
            } else {
                y = reinterpret_cast<const float*>(out_dw.data())[i];
            }
            NNOPS_EXPECT_TRUE(std::fabs(f - y) <= 1e-4f * std::max(1.0f, std::fabs(f)));
        }
    }
}
}  // namespace cuda_merged_merged_conv2d
#endif  // NNOPS_HAS_CUDA

// Direct ONNX-ecosystem input: conv2d_prepack_weight accepts the raw OIHW
// filter as well as HWIO. Both orders must pack to the same blob byte for byte
// and the packed OIHW blob must drive the same compute result.
NNOPS_TEST(conv2d_prepack_oihw_matches_hwio) {
    const auto fill_weight = [](std::vector<float>& hwio, std::vector<float>& oihw,
                                int64_t kh, int64_t kw, int64_t icg, int64_t oc) {
        const int64_t karea = kh * kw;
        hwio.resize(static_cast<size_t>(kh * kw * icg * oc));
        oihw.resize(static_cast<size_t>(oc * icg * karea));
        for (int64_t o = 0; o < oc; ++o) {
            for (int64_t i = 0; i < icg; ++i) {
                for (int64_t t = 0; t < karea; ++t) {
                    const float v = 0.125f * static_cast<float>((char)((o * 13 + i * 7 + t * 5 + 3) & 15) - 8);
                    oihw[static_cast<size_t>((o * icg + i) * karea + t)] = v;
                    hwio[static_cast<size_t>((t * icg + i) * oc + o)] = v;
                }
            }
        }
    };
    struct Case { int64_t h, w, ic, oc, kh, kw, pad, groups; ConvAlgorithm alg; };
    const Case cases[] = {
        {8, 8, 16, 24, 3, 3, 1, 1, ConvAlgorithm::ImplicitGemm},
        {7, 9, 32, 20, 1, 1, 0, 1, ConvAlgorithm::ImplicitGemm},
        {6, 6, 16, 16, 3, 3, 1, 2, ConvAlgorithm::ImplicitGemm},
        {5, 5, 12, 12, 5, 5, 2, 1, ConvAlgorithm::ImplicitGemm},
        {8, 8, 16, 16, 3, 3, 1, 1, ConvAlgorithm::Winograd},
        {6, 6, 16, 16, 3, 3, 1, 1, ConvAlgorithm::Winograd},
    };
    for (const Case& c : cases) {
        const int64_t icg = c.ic / c.groups;
        std::vector<float> w_hw, w_oi;
        fill_weight(w_hw, w_oi, c.kh, c.kw, icg, c.oc);
        const int64_t sh_hw[] = {c.kh, c.kw, icg, c.oc};
        const int64_t sh_oi[] = {c.oc, icg, c.kh, c.kw};
        TensorView wv_hw(std::span<const int64_t>(sh_hw, 4), DataType::f32, w_hw.data(),
                         TensorLayout::HWIO);
        TensorView wv_oi(std::span<const int64_t>(sh_oi, 4), DataType::f32, w_oi.data(),
                         TensorLayout::OIHW);
        Conv2DAttributes attrs;
        attrs.kernel_size = {c.kh, c.kw};
        attrs.stride = {1, 1};
        attrs.dilation = {1, 1};
        attrs.padding = {c.pad, c.pad};
        attrs.groups = c.groups;
        attrs.algorithm = c.alg;
        std::vector<float> blob_hw, blob_oi;
        TensorView ph = prepack_filter<float>(wv_hw, attrs, blob_hw);
        TensorView po = prepack_filter<float>(wv_oi, attrs, blob_oi);
        NNOPS_EXPECT_EQ(ph.layout(), po.layout());
        NNOPS_EXPECT_EQ(ph.rank(), po.rank());
        NNOPS_EXPECT_EQ(blob_hw.size(), blob_oi.size());
        NNOPS_EXPECT_TRUE(std::memcmp(blob_hw.data(), blob_oi.data(),
                                      blob_hw.size() * sizeof(float)) == 0);

        const int64_t ish[] = {1, c.h, c.w, c.ic};
        const int64_t osh[] = {1, c.h, c.w, c.oc};
        std::vector<float> in(static_cast<size_t>(c.h * c.w * c.ic));
        for (size_t i = 0; i < in.size(); ++i) {
            in[i] = 0.0625f * static_cast<float>((int)((i * 11 + 5) % 17) - 8);
        }
        std::vector<float> out_ref(static_cast<size_t>(c.h * c.w * c.oc));
        std::vector<float> out_new(out_ref.size());
        TensorView in_v(std::span<const int64_t>(ish, 4), DataType::f32, in.data(),
                        TensorLayout::NHWC);
        TensorView ref_v(std::span<const int64_t>(osh, 4), DataType::f32, out_ref.data(),
                         TensorLayout::NHWC);
        TensorView new_v(std::span<const int64_t>(osh, 4), DataType::f32, out_new.data(),
                         TensorLayout::NHWC);
        if (c.alg == ConvAlgorithm::Winograd) {
            const TensorView ins_ref[] = {in_v, ph};
            NNOPS_EXPECT_TRUE(is_ok(conv_run(attrs, ref_v, ins_ref)));
        } else {
            const TensorView ins_ref[] = {in_v, wv_hw};
            NNOPS_EXPECT_TRUE(is_ok(conv_run(attrs, ref_v, ins_ref)));
        }
        const TensorView ins_new[] = {in_v, po};
        NNOPS_EXPECT_TRUE(is_ok(conv_run(attrs, new_v, ins_new)));
        for (size_t i = 0; i < out_ref.size(); ++i) {
            NNOPS_EXPECT_NEAR(out_new[i], out_ref[i], 1e-5f);
        }
    }
}

// f16 rides the same OIHW stage and the same panel kernels; the Winograd U
// transform is also exercised with OIHW input.
NNOPS_TEST(conv2d_prepack_oihw_matches_hwio_f16) {
    struct Case { int64_t h, w, ic, oc, kh, kw, pad; ConvAlgorithm alg; };
    const Case cases[] = {
        {6, 6, 16, 16, 3, 3, 1, ConvAlgorithm::ImplicitGemm},
        {6, 6, 16, 16, 3, 3, 1, ConvAlgorithm::Winograd},
    };
    for (const Case& c : cases) {
        const int64_t karea = c.kh * c.kw;
        std::vector<half> w_hw(static_cast<size_t>(karea * c.ic * c.oc));
        std::vector<half> w_oi(w_hw.size());
        for (int64_t o = 0; o < c.oc; ++o) {
            for (int64_t i = 0; i < c.ic; ++i) {
                for (int64_t t = 0; t < karea; ++t) {
                    const float v = 0.0625f * static_cast<float>((int)((o * 13 + i * 7 + t * 5 + 3) & 15) - 8);
                    const half hv = float_to_half(v);
                    w_oi[static_cast<size_t>((o * c.ic + i) * karea + t)] = hv;
                    w_hw[static_cast<size_t>((t * c.ic + i) * c.oc + o)] = hv;
                }
            }
        }
        const int64_t sh_hw[] = {c.kh, c.kw, c.ic, c.oc};
        const int64_t sh_oi[] = {c.oc, c.ic, c.kh, c.kw};
        TensorView wv_hw(std::span<const int64_t>(sh_hw, 4), DataType::f16, w_hw.data(),
                         TensorLayout::HWIO);
        TensorView wv_oi(std::span<const int64_t>(sh_oi, 4), DataType::f16, w_oi.data(),
                         TensorLayout::OIHW);
        Conv2DAttributes attrs;
        attrs.kernel_size = {c.kh, c.kw};
        attrs.stride = {1, 1};
        attrs.dilation = {1, 1};
        attrs.padding = {c.pad, c.pad};
        attrs.algorithm = c.alg;
        std::vector<half> blob_hw, blob_oi;
        TensorView ph = prepack_filter<half>(wv_hw, attrs, blob_hw);
        TensorView po = prepack_filter<half>(wv_oi, attrs, blob_oi);
        NNOPS_EXPECT_EQ(blob_hw.size(), blob_oi.size());
        NNOPS_EXPECT_TRUE(std::memcmp(blob_hw.data(), blob_oi.data(),
                                      blob_hw.size() * sizeof(half)) == 0);

        const int64_t ish[] = {1, c.h, c.w, c.ic};
        const int64_t osh[] = {1, c.h, c.w, c.oc};
        std::vector<half> in(static_cast<size_t>(c.h * c.w * c.ic));
        for (size_t i = 0; i < in.size(); ++i) {
            in[i] = float_to_half(0.0625f * static_cast<float>((int)((i * 11 + 5) % 17) - 8));
        }
        std::vector<half> out_ref(static_cast<size_t>(c.h * c.w * c.oc));
        std::vector<half> out_new(out_ref.size());
        TensorView in_v(std::span<const int64_t>(ish, 4), DataType::f16, in.data(),
                        TensorLayout::NHWC);
        TensorView ref_v(std::span<const int64_t>(osh, 4), DataType::f16, out_ref.data(),
                         TensorLayout::NHWC);
        TensorView new_v(std::span<const int64_t>(osh, 4), DataType::f16, out_new.data(),
                         TensorLayout::NHWC);
        if (c.alg == ConvAlgorithm::Winograd) {
            const TensorView ins_ref[] = {in_v, ph};
            NNOPS_EXPECT_TRUE(is_ok(conv_run(attrs, ref_v, ins_ref)));
        } else {
            const TensorView ins_ref[] = {in_v, wv_hw};
            NNOPS_EXPECT_TRUE(is_ok(conv_run(attrs, ref_v, ins_ref)));
        }
        const TensorView ins_new[] = {in_v, po};
        NNOPS_EXPECT_TRUE(is_ok(conv_run(attrs, new_v, ins_new)));
        for (size_t i = 0; i < out_ref.size(); ++i) {
            NNOPS_EXPECT_NEAR(half_to_float(out_new[i]), half_to_float(out_ref[i]), 2e-2f);
        }
    }
}

// The quantized panel packer is the same layout for either raw order, including
// the trailing R_b sums table computed from the raw s8 filter.
NNOPS_TEST(conv2d_i8_prepack_oihw_matches_hwio) {
    struct Case { int64_t kh, kw, icg, oc, groups; };
    const Case cases[] = {{3, 3, 8, 16, 1}, {1, 1, 32, 24, 1}, {3, 3, 8, 16, 2}};
    for (const Case& c : cases) {
        const int64_t karea = c.kh * c.kw;
        std::vector<int8_t> hwio(static_cast<size_t>(karea * c.icg * c.oc));
        std::vector<int8_t> oihw(static_cast<size_t>(c.oc * c.icg * karea));
        for (int64_t o = 0; o < c.oc; ++o) {
            for (int64_t i = 0; i < c.icg; ++i) {
                for (int64_t t = 0; t < karea; ++t) {
                    const int8_t v = static_cast<int8_t>(((o * 7 + i * 11 + t * 3 + 5) % 21) - 10);
                    oihw[static_cast<size_t>((o * c.icg + i) * karea + t)] = v;
                    hwio[static_cast<size_t>((t * c.icg + i) * c.oc + o)] = v;
                }
            }
        }
        QuantParams qp;
        qp.scale = 0.03125f;
        qp.zero_point = 0;
        const int64_t sh_hw[] = {c.kh, c.kw, c.icg, c.oc};
        const int64_t sh_oi[] = {c.oc, c.icg, c.kh, c.kw};
        TensorView wv_hw(std::span<const int64_t>(sh_hw, 4), DataType::s8, hwio.data(),
                         TensorLayout::HWIO, qp);
        TensorView wv_oi(std::span<const int64_t>(sh_oi, 4), DataType::s8, oihw.data(),
                         TensorLayout::OIHW, qp);
        Conv2DAttributes attrs;
        attrs.kernel_size = {c.kh, c.kw};
        attrs.stride = {1, 1};
        attrs.dilation = {1, 1};
        attrs.groups = c.groups;
        attrs.algorithm = ConvAlgorithm::ImplicitGemm;
        std::vector<int8_t> blob_hw, blob_oi;
        TensorView ph = prepack_filter<int8_t>(wv_hw, attrs, blob_hw);
        TensorView po = prepack_filter<int8_t>(wv_oi, attrs, blob_oi);
        NNOPS_EXPECT_EQ(blob_hw.size(), blob_oi.size());
        NNOPS_EXPECT_TRUE(std::memcmp(blob_hw.data(), blob_oi.data(), blob_hw.size()) == 0);
    }
}

// The dynamically quantized Winograd U transforms raw OIHW taps in the same
// order and produces the same packed s8 blob byte for byte.
NNOPS_TEST(conv2d_i8_wino_prepack_oihw_matches_hwio) {
    const int64_t ic = 16, oc = 16;
    std::vector<int8_t> hwio(static_cast<size_t>(9 * ic * oc));
    std::vector<int8_t> oihw(hwio.size());
    for (int64_t o = 0; o < oc; ++o) {
        for (int64_t i = 0; i < ic; ++i) {
            for (int64_t t = 0; t < 9; ++t) {
                const int8_t v = static_cast<int8_t>(((o * 7 + i * 11 + t * 3 + 5) % 21) - 10);
                oihw[static_cast<size_t>((o * ic + i) * 9 + t)] = v;
                hwio[static_cast<size_t>((t * ic + i) * oc + o)] = v;
            }
        }
    }
    QuantParams qp;
    qp.scale = 0.03125f;
    qp.zero_point = 0;
    const int64_t sh_hw[] = {3, 3, ic, oc};
    const int64_t sh_oi[] = {oc, ic, 3, 3};
    TensorView wv_hw(std::span<const int64_t>(sh_hw, 4), DataType::s8, hwio.data(),
                     TensorLayout::HWIO, qp);
    TensorView wv_oi(std::span<const int64_t>(sh_oi, 4), DataType::s8, oihw.data(),
                     TensorLayout::OIHW, qp);
    Conv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.stride = {1, 1};
    attrs.dilation = {1, 1};
    attrs.padding = {1, 1};
    attrs.algorithm = ConvAlgorithm::Winograd;
    attrs.winograd_dynamic_quant = true;
    std::vector<int8_t> blob_hw, blob_oi;
    TensorView ph = prepack_filter<int8_t>(wv_hw, attrs, blob_hw);
    TensorView po = prepack_filter<int8_t>(wv_oi, attrs, blob_oi);
    NNOPS_EXPECT_EQ(blob_hw.size(), blob_oi.size());
    NNOPS_EXPECT_TRUE(std::memcmp(blob_hw.data(), blob_oi.data(), blob_hw.size()) == 0);
}
