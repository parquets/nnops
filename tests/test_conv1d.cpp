/// @file test_conv1d.cpp
/// @brief Conv1D against the 2D reference computed on the equivalent lift.
///
/// Conv1D takes an NHWC activation [N, L, C] and an HWIO filter
/// [K, IC/G, OC]. The oracle here is conv2d_ref handed a rank-4 dense
/// view of the same logical values, with the lift written out locally rather
/// than taken from conv_util.h — so a lift the operator got wrong cannot
/// hide behind the same mistake in the expectation.
///
/// Covered: stride/dilation/padding and groups (including the depthwise
/// hand-off to the depthwise kernels).

#include "nnops/ops/conv1d.hpp"
#include "nnops/ops/conv2d.hpp"   // the reference's attribute type
#include "nnops/core/compute_context.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"
#include "common/channel_last.hpp"

#include <span>
#include <vector>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_test_helper.hpp"

using namespace nnops;

namespace nnops::backend::cpu::reference {
void conv2d_ref(const Conv2DAttributes& attrs, TensorView& output,
                std::span<const TensorView> inputs, const ComputeContext& ctx);
}

namespace {

void* vdata(const TensorView& v) {
    return const_cast<void*>(static_cast<const void*>(v.ptr<uint8_t>()));
}

/// [N, C, L] → [N, C, 1, L] — the local restatement of the operator's lift.
TensorView wide_act(const TensorView& v) {
    const int64_t s[4] = {v.shape(0), v.shape(1), 1, v.shape(2)};
    return TensorView(std::span<const int64_t>(s, 4), v.data_type(), vdata(v),
                      v.pitch(), v.layout(), v.quant_params());
}

/// OIHW [OC, IC/G, K] → [OC, IC/G, 1, K]; HWIO [K, IC/G, OC] → [1, K, IC/G, OC].
TensorView wide_w(const TensorView& w) {
    const bool hwio = is_channel_last_weight(w.layout());
    const int64_t s[4] = {hwio ? 1 : w.shape(0), w.shape(hwio ? 0 : 1),
                          hwio ? w.shape(1) : 1, w.shape(2)};
    return TensorView(std::span<const int64_t>(s, 4), w.data_type(), vdata(w),
                      w.pitch(), w.layout(), w.quant_params());
}

Conv2DAttributes to_2d(const Conv1DAttributes& a) {
    Conv2DAttributes c{};
    c.kernel_size = {1, a.kernel_size};
    c.stride      = {1, a.stride};
    c.dilation    = {1, a.dilation};
    c.padding     = {0, a.padding};
    c.padding_begin = {0, a.padding_begin};
    c.padding_end   = {0, a.padding_end};
    c.groups      = a.groups;
    return c;
}

struct Geom {
    const char* name;
    int64_t N, IC, L, OC, G, K, S, D, P;
    bool bias;
    int64_t PB = 0, PE = 0;  ///< explicit leading/trailing pad (nonzero wins)
};

/// NHWC activation + HWIO filter, compared with the 2D reference on the same
/// logical values lifted into dense order.
void run_case(const Geom& g)
{
    const int64_t ICG = g.IC / g.G;
    auto [in_vec, in] = test::make_random_tensor({g.N, g.IC, g.L});
    auto [w_vec, w]   = test::make_random_tensor({g.OC, ICG, g.K});

    Conv1DAttributes attrs;
    attrs.kernel_size = g.K;
    attrs.stride      = g.S;
    attrs.dilation    = g.D;
    attrs.padding     = g.P;
    attrs.padding_begin = g.PB;
    attrs.padding_end = g.PE;
    attrs.groups      = g.G;

    // NHWC activation [N, L, C], filter [K, IC/G, OC].
    auto cl_in_vec = test::to_channel_last<float>(in_vec, g.N, g.IC, g.L);
    auto hwio_vec = test::oihw_to_hwio<float>(w_vec, g.OC, ICG, 1, g.K);
    const int64_t cl_shape[] = {g.N, g.L, g.IC};   // channel-last
    const int64_t hw_shape[] = {g.K, ICG, g.OC};
    TensorView cl_in(std::span<const int64_t>(cl_shape, 3), DataType::f32, cl_in_vec.data(),
                     TensorLayout::NHWC);
    TensorView hwio(std::span<const int64_t>(hw_shape, 3), DataType::f32, hwio_vec.data(),
                    TensorLayout::HWIO);

    const TensorDesc cl_ds[] = {cl_in.desc(), hwio.desc()};
    TensorDesc cl_out_d;
    NNOPS_EXPECT_EQ(conv1d_output_desc(attrs, cl_ds, cl_out_d), Status::ok);
    NNOPS_EXPECT_TRUE(cl_out_d.layout == TensorLayout::NHWC);
    const int64_t OL = cl_out_d.dims[1];   // [N, OL, OC]

    // The expectation: the 2D reference on the same logical values, in the
    // dense order it reads.
    std::vector<float> ref_buf(static_cast<size_t>(cl_out_d.numel()));
    {
        // Dense [N, OC, OL]: the order the 2D reference reads.
        const int64_t ref_dims[] = {g.N, g.OC, OL};
        TensorView ref3(std::span<const int64_t>(ref_dims, 3),
                        DataType::f32, ref_buf.data(), TensorLayout::Dense);
        ComputeContext ctx;
        TensorView ref4 = wide_act(ref3);
        const TensorView ins[] = {wide_act(in), wide_w(w)};
        backend::cpu::reference::conv2d_ref(to_2d(attrs), ref4, ins, ctx);
    }

    std::vector<float> cl_buf(static_cast<size_t>(cl_out_d.numel()));
    TensorView cl_out = test::make_channel_first(cl_out_d, cl_buf.data());
    NNOPS_EXPECT_TRUE(is_ok(conv1d(attrs, cl_out, cl_in, hwio, {})));

    const auto back = test::to_channel_first<float>(cl_buf, g.N, g.OC, OL);
    for (size_t i = 0; i < ref_buf.size(); ++i) {
        NNOPS_EXPECT_NEAR(back[i], ref_buf[i], 1e-4f);
    }
}

}  // namespace

NNOPS_TEST(conv1d_nhwc_f32) {
    run_case({"basic",  2, 4, 23, 6, 1, 3, 1, 1, 1, false});
    run_case({"stride2", 1, 6, 37, 8, 1, 3, 2, 1, 1, false});
    run_case({"groups", 1, 8, 19, 8, 2, 3, 1, 1, 1, false});
    run_case({"depthwise", 1, 6, 27, 6, 6, 3, 1, 1, 1, false});
    run_case({"asym", 2, 4, 23, 6, 1, 3, 1, 1, 1, false, 1, 2});
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_conv1d {

using namespace nnops;
using namespace nnops::test;

namespace {

struct C1Case {
    int64_t n = 1, l = 12, ic = 8, oc = 16;
    int64_t k = 3, s = 1, d = 1, p = 1;
    int64_t groups = 1;
    DataType dtype = DataType::f32;
    bool use_bias = false;
    bool add_to = false;
    bool padded = false;
    Conv1DAttributes::AutoPad auto_pad = Conv1DAttributes::AutoPad::NOTSET;
    Epilogue epilogue{};
};

void run_case(const C1Case& c, const char* what)
{
    Conv1DAttributes attrs;
    attrs.kernel_size = c.k;
    attrs.stride = c.s;
    attrs.dilation = c.d;
    attrs.padding = c.p;
    attrs.groups = c.groups;
    attrs.epilogue = c.epilogue;
    attrs.add_to = c.add_to;
    attrs.auto_pad = c.auto_pad;

    const int64_t icg = c.ic / c.groups;
    HostTensor act = make_host_random(std::vector<int64_t>{c.n, c.l, c.ic}, c.dtype, c.padded, 17,
                                      -0.5f, 0.5f, TensorLayout::NHWC);
    HostTensor wgt = make_host_random(std::vector<int64_t>{c.k, icg, c.oc}, c.dtype, false, 19,
                                      -0.25f, 0.25f, TensorLayout::HWIO);
    HostTensor bias;
    if (c.use_bias) {
        bias = make_host_random(std::vector<int64_t>{c.oc}, c.dtype, false, 23, -0.25f, 0.25f);
    }

    std::vector<TensorDesc> descs = {act.view.desc(), wgt.view.desc()};
    if (c.use_bias) {
        descs.push_back(bias.view.desc());
    }
    const std::vector<TensorDesc> outs = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return conv1d_output_desc(at, d, o); }, descs);
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();

    const auto seed = [&](uint64_t s) {
        return c.add_to ? make_host_random(od.dims, od.dtype, false, s, 0.0f, 0.5f,
                                           TensorLayout::NHWC)
                        : make_host_zeroed(od.dims, od.dtype, false, TensorLayout::NHWC);
    };
    HostTensor out_ref = seed(29);
    HostTensor out_dev = seed(29);

    std::vector<TensorView> cpu_ins = {act.view, wgt.view};
    if (c.use_bias) {
        cpu_ins.push_back(bias.view);
    }
    const auto call = [&](TensorView& o, std::span<const TensorView> i,
                          const ComputeContext& cctx) {
        const TensorView b = i.size() > 2 ? i[2] : TensorView{};
        return conv1d(attrs, o, i[0], i[1], b, cctx);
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

    const float tol_abs = c.dtype == DataType::f16 ? kF16AccumTol : 1e-3f;
    const float tol_rel = c.dtype == DataType::f16 ? 2e-2f : 1e-4f;
    expect_same(out_dev, out_ref, tol_abs, tol_rel, what);
}

} // anonymous namespace

NNOPS_TEST(cuda_conv1d_shapes)
{
    for (DataType dt : {DataType::f32, DataType::f16}) {
        C1Case c;
        c.dtype = dt;
        run_case(c, "cuda_conv1d");
        // A stride the kernel strides over, and a 1-tap filter (the pointwise
        // pose, which the 2D route hands to the dense GEMM).
        c.s = 2;
        c.p = 0;
        run_case(c, "cuda_conv1d_s2");
        c.k = 1;
        c.p = 0;
        run_case(c, "cuda_conv1d_k1");
        // Two taps with no padding: the only in-range position per output.
        c.k = 2;
        c.s = 1;
        run_case(c, "cuda_conv1d_k2");
    }
}

NNOPS_TEST(cuda_conv1d_dilated_padded)
{
    C1Case c;
    c.k = 3;
    c.d = 2;
    c.p = 2;
    c.l = 10;
    run_case(c, "cuda_conv1d_dilated");

    // A channel count the vector fills do not divide.
    C1Case d;
    d.ic = 6;
    d.oc = 12;
    d.k = 3;
    run_case(d, "cuda_conv1d_narrow");
}

NNOPS_TEST(cuda_conv1d_groups)
{
    C1Case c;
    c.ic = 16;
    c.oc = 32;
    c.groups = 4;
    run_case(c, "cuda_conv1d_groups");

    // Depthwise: one channel a group on both sides takes the 2D op's routing to
    // the depthwise kernel, which is what the lift has to preserve.
    C1Case dw;
    dw.ic = 16;
    dw.oc = 16;
    dw.groups = 16;
    dw.k = 3;
    dw.l = 9;
    for (DataType dt : {DataType::f32, DataType::f16}) {
        dw.dtype = dt;
        run_case(dw, "cuda_conv1d_depthwise");
    }
}

NNOPS_TEST(cuda_conv1d_epilogue)
{
    Epilogue relu6;
    relu6.type = EpilogueActivateType::Relu6;
    Epilogue silu;
    silu.type = EpilogueActivateType::Silu;

    for (const Epilogue& ep : {relu6, silu}) {
        C1Case c;
        c.use_bias = true;
        c.epilogue = ep;
        c.add_to = true;
        run_case(c, "cuda_conv1d_epilogue");
    }

    // The clip is the second half of the epilogue contract, and it composes
    // with the activation rather than being replaced by it: on its own, beside
    // the two activations the CPU folds into an accumulator clamp, and beside a
    // non-foldable one. All four must reach the same output.
    for (auto type : {EpilogueActivateType::None, EpilogueActivateType::Relu,
                      EpilogueActivateType::Relu6, EpilogueActivateType::LeakyRelu}) {
        Epilogue clipped;
        clipped.type = type;
        clipped.alpha = 0.1f;
        clipped.min_clip = -0.1f;
        clipped.max_clip = 0.2f;
        C1Case k;
        k.use_bias = true;
        k.epilogue = clipped;
        run_case(k, "cuda_conv1d_clip");
    }
    // The depthwise route takes the 2D op's hand-off, so its own finish sees
    // the same bounds.
    {
        Epilogue clipped;
        clipped.type = EpilogueActivateType::Relu;
        clipped.min_clip = -0.1f;
        clipped.max_clip = 0.2f;
        C1Case dw;
        dw.ic = 16;
        dw.oc = 16;
        dw.groups = 16;
        dw.epilogue = clipped;
        run_case(dw, "cuda_conv1d_clip_depthwise");
    }
}

NNOPS_TEST(cuda_conv1d_batched)
{
    C1Case c;
    c.n = 3;
    c.l = 17;
    c.ic = 12;
    c.oc = 20;
    c.k = 4;
    c.p = 2;
    run_case(c, "cuda_conv1d_batched");
}

NNOPS_TEST(cuda_conv1d_auto_pad)
{
    // auto_pad is resolved inside the kernel on this op — conv1d() does
    // not rewrite the descriptor the way Conv2D's and Conv3D's do — so the lift
    // has to resolve it exactly as the CPU entry does.
    for (auto ap : {Conv1DAttributes::AutoPad::SAME_UPPER, Conv1DAttributes::AutoPad::SAME_LOWER,
                    Conv1DAttributes::AutoPad::VALID}) {
        C1Case c;
        c.k = 3;
        c.s = 2;
        c.p = 0;
        c.l = 11;
        c.auto_pad = ap;
        run_case(c, "cuda_conv1d_auto_pad");
    }
}

NNOPS_TEST(cuda_conv1d_padded_activation)
{
    // A pitched row: the lift keeps the pitch, so the gather still steps whole
    // L·C rows.
    C1Case c;
    c.n = 2;
    c.l = 9;
    c.ic = 6;
    c.oc = 10;
    c.padded = true;
    run_case(c, "cuda_conv1d_padded");
}

// ---- quantized Conv1D ----

namespace {

struct Q1Case {
    int64_t n = 2, l = 15, ic = 8, oc = 16, k = 3, s = 1, d = 1, p = 1, groups = 1;
    DataType act = DataType::u8;
    DataType out = DataType::f32;
    DataType act_q = DataType::s8;
    bool bias = false;
    bool asym_w = false;
    float s_x = 0.0078125f;
    int32_t zp_x = 0;
    float s_out = 0.03125f;
    int32_t zp_out = 0;
    EpilogueActivateType ep = EpilogueActivateType::None;
    Conv1DAttributes::AutoPad auto_pad = Conv1DAttributes::AutoPad::NOTSET;
    uint64_t seed = 1;
};

inline float q1_as_float(float v) { return v; }
inline float q1_as_float(nnops::backend::cpu::half v) { return half_to_float(v); }
inline float q1_as_float(int8_t v) { return float(v); }
inline float q1_as_float(uint8_t v) { return float(v); }
inline size_t q1_esz(DataType dt) { return size_t(data_type_size(dt)); }

inline QuantParams q1_per_tensor(float s, int32_t z) {
    QuantParams q;
    q.scale = s;
    q.zero_point = z;
    return q;
}
inline QuantParams q1_per_channel(const float* s, const int32_t* z, int64_t n) {
    QuantParams q;
    q.granularity = QuantGranularity::PerChannel;
    q.scale_data = s;
    q.zero_point_data = z;
    q.num_scales = n;
    return q;
}
inline int32_t q1_quant(float x, float inv, int32_t zp, bool u8) {
    const int32_t lo = u8 ? 0 : -128;
    const int32_t hi = u8 ? 255 : 127;
    int32_t q = int32_t(std::nearbyintf(x * inv)) + zp;
    return std::min(std::max(q, lo), hi);
}

std::string run_q_case_cuda(const Q1Case& c) {
    using namespace nnops::backend::cpu;
    const int64_t icg = c.ic / c.groups;
    const int64_t in_n = c.n * c.l * c.ic;
    const bool act_u8 = c.act == DataType::u8;
    std::vector<uint8_t> act_buf(static_cast<size_t>(in_n) * q1_esz(c.act));
    {
        test::XorShift128 rng(c.seed);
        const float inv = 1.0f / c.s_x;
        for (int64_t i = 0; i < in_n; ++i) {
            const float v = rng.next_float(-1.0f, 1.0f);
            if (c.act == DataType::f32) {
                reinterpret_cast<float*>(act_buf.data())[i] = v;
            } else if (c.act == DataType::f16) {
                reinterpret_cast<half*>(act_buf.data())[i] = float_to_half(v);
            } else if (act_u8) {
                act_buf[size_t(i)] = uint8_t(q1_quant(v, inv, c.zp_x, true));
            } else {
                reinterpret_cast<int8_t*>(act_buf.data())[i] =
                    int8_t(q1_quant(v, inv, c.zp_x, false));
            }
        }
    }
    const int64_t wn = c.k * icg * c.oc;
    std::vector<int8_t> w_buf(static_cast<size_t>(wn));
    {
        test::XorShift128 rng(c.seed + 1);
        for (auto& v : w_buf) {
            v = int8_t(q1_quant(rng.next_float(-1.0f, 1.0f), 127.0f, 0, false));
        }
    }
    std::vector<float> w_s(size_t(c.oc));
    std::vector<int32_t> w_zp(size_t(c.oc));
    for (int64_t o = 0; o < c.oc; ++o) {
        w_s[size_t(o)] = 0.01f * float(1 + o % 5);
        w_zp[size_t(o)] = c.asym_w ? int32_t(-40 + (o * 7) % 60) : 0;
    }
    const QuantParams qa = q1_per_tensor(c.s_x, c.zp_x);
    const QuantParams qw = q1_per_channel(w_s.data(), w_zp.data(), c.oc);

    Conv1DAttributes attrs;
    attrs.kernel_size = c.k;
    attrs.stride = c.s;
    attrs.dilation = c.d;
    attrs.padding = c.p;
    attrs.groups = c.groups;
    attrs.epilogue.type = c.ep;
    attrs.output_dtype = c.out;
    attrs.act_quant_dtype = c.act_q;
    attrs.auto_pad = c.auto_pad;

    const int64_t ash[] = {c.n, c.l, c.ic};
    const int64_t wsh[] = {c.k, icg, c.oc};
    TensorView av(ash, c.act, act_buf.data(), TensorLayout::NHWC, qa);
    TensorView wv(wsh, DataType::s8, w_buf.data(), TensorLayout::HWIO, qw);
    const TensorDesc base_d[] = {av.desc(), wv.desc()};
    TensorDesc od;
    if (!is_ok(conv1d_output_desc(attrs, base_d, od))) {
        return "output_desc failed";
    }
    const bool int_out = od.dtype == DataType::s8 || od.dtype == DataType::u8;
    std::vector<uint8_t> bias_buf;
    if (c.bias) {
        bias_buf.resize(size_t(c.oc) * (int_out ? sizeof(int32_t) : q1_esz(od.dtype)));
        test::XorShift128 rng(c.seed + 2);
        for (int64_t o = 0; o < c.oc; ++o) {
            if (int_out) {
                reinterpret_cast<int32_t*>(bias_buf.data())[o] =
                    int32_t(rng.next_float(-1500.0f, 1500.0f));
            } else if (od.dtype == DataType::f16) {
                reinterpret_cast<half*>(bias_buf.data())[o] =
                    float_to_half(rng.next_float(-0.5f, 0.5f));
            } else {
                reinterpret_cast<float*>(bias_buf.data())[o] =
                    rng.next_float(-0.5f, 0.5f);
            }
        }
    }
    const DataType bdt = int_out ? DataType::s32 : od.dtype;
    const int64_t bsh[] = {c.oc};
    TensorView bv(bsh, bdt, bias_buf.empty() ? nullptr : bias_buf.data());
    const QuantParams qo = int_out ? q1_per_tensor(c.s_out, c.zp_out) : QuantParams{};
    const int64_t ol = od.dims[1];
    const int64_t osh[] = {c.n, ol, c.oc};
    const size_t obytes = size_t(od.numel()) * q1_esz(od.dtype);
    std::vector<uint8_t> ref_buf(obytes, 0), dev_buf(obytes, 0);

    TensorView rv(osh, od.dtype, ref_buf.data(), TensorLayout::NHWC, qo);
    const Status cst = conv1d(attrs, rv, av, wv, c.bias ? bv : TensorView{}, ComputeContext{});
    if (!is_ok(cst)) return std::string("cpu returned ") + to_string(cst);

    CudaBuffer da(act_buf.size()), dw(w_buf.size()), dout(obytes);
    da.upload(act_buf.data(), act_buf.size());
    dw.upload(w_buf.data(), w_buf.size());
    dout.zero();
    TensorView dav(ash, c.act, da.data(), TensorLayout::NHWC, qa);
    TensorView dwv(wsh, DataType::s8, dw.data(), TensorLayout::HWIO, qw);
    CudaBuffer db;
    TensorView dbv;
    if (c.bias) {
        db = CudaBuffer(bias_buf.size());
        db.upload(bias_buf.data(), bias_buf.size());
        dbv = TensorView(bsh, bdt, db.data(), TensorLayout::Dense);
    }
    TensorView dv(osh, od.dtype, dout.data(), TensorLayout::NHWC, qo);
    const Status ust = conv1d(attrs, dv, dav, dwv, c.bias ? dbv : TensorView{}, cuda_context());
    if (!is_ok(ust)) return std::string("cuda returned ") + to_string(ust);
    CudaBuffer::sync();
    dout.download(dev_buf.data(), dev_buf.size());

    auto compare = [&](auto tag) -> std::string {
        using T = decltype(tag);
        const T* got = reinterpret_cast<const T*>(dev_buf.data());
        const T* want = reinterpret_cast<const T*>(ref_buf.data());
        for (int64_t i = 0; i < od.numel(); ++i) {
            const float a = q1_as_float(got[i]);
            const float b = q1_as_float(want[i]);
            const bool same = int_out ? (a == b)
                                      : (std::abs(a - b) <= 1e-5f * std::max(1.0f, std::abs(b)));
            if (!same) {
                char msg[160];
                std::snprintf(msg, sizeof(msg), "elem %lld: cuda %.9g vs cpu %.9g",
                              (long long)i, double(a), double(b));
                return msg;
            }
        }
        return {};
    };
    if (od.dtype == DataType::f32) return compare(float{});
    if (od.dtype == DataType::f16) return compare(half{});
    if (od.dtype == DataType::s8) return compare(int8_t{});
    return compare(uint8_t{});
}

}  // namespace

NNOPS_TEST(cuda_conv1d_int8_matches_cpu) {
    Q1Case base;
    std::vector<Q1Case> cases;
    cases.push_back(base); // u8 -> f32
    {
        Q1Case c = base;
        c.act = DataType::s8;
        c.zp_x = -7;
        c.out = DataType::f16;
        c.asym_w = true;
        c.bias = true;
        cases.push_back(c);
    }
    {
        Q1Case c = base;
        c.act = DataType::u8;
        c.zp_x = 128;
        c.out = DataType::u8;
        c.bias = true;
        c.ep = EpilogueActivateType::Relu;
        c.asym_w = true;
        c.s = 2;
        cases.push_back(c);
    }
    {
        Q1Case c = base;
        c.act = DataType::f32;
        c.act_q = DataType::u8;
        c.zp_x = 128;
        c.out = DataType::f32;
        c.bias = true;
        c.ep = EpilogueActivateType::Relu6;
        c.groups = 2;
        cases.push_back(c);
    }
    {
        Q1Case c = base;
        c.act = DataType::f16;
        c.act_q = DataType::s8;
        c.zp_x = -3;
        c.out = DataType::f16;
        c.asym_w = true;
        c.bias = true;
        c.ep = EpilogueActivateType::Sigmoid;
        cases.push_back(c);
    }
    {
        Q1Case c = base;
        c.act = DataType::f32;
        c.act_q = DataType::u8;
        c.zp_x = 117;
        c.out = DataType::s8;
        c.s_out = 0.03125f;
        c.zp_out = -5;
        c.bias = true;
        c.ep = EpilogueActivateType::Relu;
        c.k = 5;
        c.s = 2;
        c.d = 2;
        c.p = 2;
        cases.push_back(c);
    }
    {
        Q1Case c = base;
        c.act = DataType::s8;
        c.zp_x = 0;
        c.out = DataType::u8;
        c.bias = true;
        c.asym_w = true;
        c.ic = 12;
        c.oc = 12;
        c.groups = 12;
        cases.push_back(c);
    }
    {
        Q1Case c = base;
        c.act = DataType::u8;
        c.zp_x = 128;
        c.out = DataType::f32;
        c.auto_pad = Conv1DAttributes::AutoPad::SAME_UPPER;
        c.k = 3;
        c.s = 2;
        c.p = 0;
        c.l = 11;
        cases.push_back(c);
    }
    for (size_t i = 0; i < cases.size(); ++i) {
        const std::string diff = run_q_case_cuda(cases[i]);
        if (!diff.empty()) {
            throw std::runtime_error("cuda conv1d int8 case " + std::to_string(i) + ": " + diff);
        }
    }
}

}  // namespace cuda_merged_merged_conv1d
#endif  // NNOPS_HAS_CUDA
