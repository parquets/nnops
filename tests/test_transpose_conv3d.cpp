/// @file test_transpose_conv3d.cpp
/// @brief TransposeConv3D correctness tests on NDHWC activations.
///
/// Hand-computed small shapes pin exact output values, and random cases compare
/// against reference::transpose_conv3d_channel_first_ref (tests/reference),
/// which scatters input-driven and so shares no code with any route the kernel
/// takes. The cases run the operator on NDHWC tensors and transpose
/// the result back element for element before comparing, so one golden serves
/// both orders — including the depthwise route, whose channel is the vector
/// axis, and the layout-aware gather fallback.
///
/// Input:   [N, ID, IH, IW, IC] (channel-last)
/// Weight:  [IC, OC/G, KD, KH, KW] (dense)
/// Output:  [N, OD, OH, OW, OC]

#include "nnops/ops/transpose_conv3d.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "common/channel_last.hpp"
#include "common/cpu_pool.hpp"

#include <atomic>
#include <span>
#include <thread>
#include <vector>
#include <cstdint>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_test_helper.hpp"

using namespace nnops;

// Defined in tests/reference/; the scalar golden, in dense order.
namespace nnops::backend::cpu::reference {
    void transpose_conv3d_channel_first_ref(const TransposeConv3DAttributes& attrs,
                                            TensorView& output,
                                            std::span<const TensorView> inputs,
                                            const ComputeContext& ctx);
}

// =========================================================================
//  NDHWC
// =========================================================================

/// One case: the operator runs on NDHWC tensors, and the result — transposed
/// back element for element — is compared against the scalar golden on the same
/// values. The weight order stays dense in both.
static void test_vs_ref(const std::vector<int64_t>& in_shape,
                           const std::vector<int64_t>& w_shape,
                           const TransposeConv3DAttributes& attrs,
                           bool has_bias = false,
                           bool residual = false)
{
    const int64_t N    = in_shape[0];
    const int64_t IC   = in_shape[1];
    const int64_t S_in = in_shape[2] * in_shape[3] * in_shape[4];
    const int64_t OC   = w_shape[1] * attrs.groups;

    auto [in_vec, in_view] = test::make_random_tensor(in_shape);
    auto [w_vec,  w_view]  = test::make_random_tensor(w_shape);

    std::vector<float> b_vec;
    TensorView b_view;
    if (has_bias) {
        auto p = test::make_random_tensor({OC});
        b_vec = std::move(p.first);
        b_view = p.second;
    }

    // The same values in NDHWC, and the descriptors asked of an NDHWC call
    // — so the output layout the operator reports is part of what is checked.
    const auto in_cl = test::to_channel_last<float>(in_vec, N, IC, S_in);
    // Channel-last dims: [N, ID, IH, IW, IC].
    const int64_t in_cl_shape[] = {in_shape[0], in_shape[2], in_shape[3], in_shape[4],
                                   in_shape[1]};
    TensorView in_cl_view(std::span<const int64_t>(in_cl_shape, 5), DataType::f32,
                          const_cast<float*>(in_cl.data()), TensorLayout::NDHWC);

    TensorDesc out_desc;
    if (has_bias) {
        const TensorDesc d[] = {in_cl_view.desc(), w_view.desc(), b_view.desc()};
        NNOPS_EXPECT_EQ(transpose_conv3d_output_desc(attrs, d, out_desc), Status::ok);
    } else {
        const TensorDesc d[] = {in_cl_view.desc(), w_view.desc()};
        NNOPS_EXPECT_EQ(transpose_conv3d_output_desc(attrs, d, out_desc), Status::ok);
    }
    NNOPS_EXPECT_EQ(out_desc.layout, TensorLayout::NDHWC);

    const auto numel = static_cast<size_t>(out_desc.numel());
    // The reported desc is channel-last [N, OD, OH, OW, OC]; the golden reads
    // dense [N, OC, OD, OH, OW].
    const int64_t OD = out_desc.dims[1];
    const int64_t OH = out_desc.dims[2];
    const int64_t OW = out_desc.dims[3];
    const int64_t ref_dims[] = {N, OC, OD, OH, OW};
    std::vector<float> seed;
    if (residual) {
        seed = test::make_random_tensor(std::span<const int64_t>(ref_dims, 5)).first;
    }

    // The golden: dense in, dense out.
    const std::span<const int64_t> out_dims(out_desc.dims.data(),
                                            static_cast<size_t>(out_desc.rank));
    std::vector<float> ref_buf = seed.empty() ? std::vector<float>(numel, 0.0f) : seed;
    TensorView out_ref(std::span<const int64_t>(ref_dims, 5), DataType::f32,
                       ref_buf.data(), TensorLayout::Dense);
    {
        ComputeContext ctx;
        if (has_bias) {
            const TensorView ins[] = {in_view, w_view, b_view};
            backend::cpu::reference::transpose_conv3d_channel_first_ref(
                attrs, out_ref, ins, ctx);
        } else {
            const TensorView ins[] = {in_view, w_view};
            backend::cpu::reference::transpose_conv3d_channel_first_ref(
                attrs, out_ref, ins, ctx);
        }
    }

    std::vector<float> out_cl(numel, 0.0f);
    if (residual) {
        out_cl = test::to_channel_last<float>(
            seed, N, OC, numel / static_cast<size_t>(N * OC));
    }
    TensorView out_cl_view(out_dims, DataType::f32, out_cl.data(),
                           TensorLayout::NDHWC);
    {
        ComputeContext ctx;
        const TensorView bias = has_bias ? b_view : TensorView{};
        NNOPS_EXPECT_EQ(transpose_conv3d(attrs, out_cl_view, in_cl_view, w_view, bias, ctx),
                        Status::ok);
    }

    const auto got = test::to_channel_first<float>(
        out_cl, N, OC, numel / static_cast<size_t>(N * OC));
    TensorView got_view(std::span<const int64_t>(ref_dims, 5), DataType::f32,
                        const_cast<float*>(got.data()), TensorLayout::Dense);
    NNOPS_EXPECT_TRUE(test::allclose(got_view, out_ref, 1e-4f, 1e-4f));
}

NNOPS_TEST(tconv3d_stride1) {
    TransposeConv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.padding     = {1, 1, 1};

    test_vs_ref({1, 8, 4, 5, 6}, {8, 16, 3, 3, 3}, attrs, /*has_bias=*/true);
}

NNOPS_TEST(tconv3d_stride2) {
    // SW = 2 splits each output row into residue classes, SD and SH do the same
    // above it — the pixel-major scatter's whole geometry.
    TransposeConv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.stride      = {2, 2, 2};
    attrs.padding     = {1, 1, 1};

    test_vs_ref({2, 8, 3, 4, 5}, {8, 8, 3, 3, 3}, attrs);
}

NNOPS_TEST(tconv3d_residual) {
    // The merge is the only writer: bias, pre-activation residual, epilogue and
    // add_to all happen there, on an output that already holds values.
    TransposeConv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.stride      = {2, 2, 2};
    attrs.padding     = {1, 1, 1};
    attrs.epilogue    = {EpilogueActivateType::Relu6};
    attrs.add_to      = true;
    attrs.residual_pre_activation = true;

    test_vs_ref({1, 8, 3, 4, 4}, {8, 8, 3, 3, 3}, attrs, /*has_bias=*/true,
                   /*residual=*/true);
}

NNOPS_TEST(tconv3d_depthwise) {
    // One channel per group: the depthwise route, whose col is the input itself.
    TransposeConv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.stride      = {2, 2, 2};
    attrs.padding     = {1, 1, 1};
    attrs.groups      = 8;

    test_vs_ref({1, 8, 3, 4, 4}, {8, 1, 3, 3, 3}, attrs, /*has_bias=*/true);
}

NNOPS_TEST(tconv3d_grouped) {
    // IC/G = 2 with G = 4: neither depthwise nor the plain one-group shape.
    TransposeConv3DAttributes attrs;
    attrs.kernel_size = {2, 3, 2};
    attrs.stride      = {1, 2, 1};
    attrs.padding     = {0, 1, 0};
    attrs.groups      = 4;

    test_vs_ref({1, 8, 3, 4, 3}, {8, 3, 2, 3, 2}, attrs, /*has_bias=*/true);
}

NNOPS_TEST(tconv3d_gather_fallback) {
    // KD = 17 is past the per-row tap list, so this is the layout-aware gather.
    TransposeConv3DAttributes attrs;
    attrs.kernel_size = {17, 1, 1};

    test_vs_ref({1, 2, 1, 2, 3}, {2, 3, 17, 1, 1}, attrs, /*has_bias=*/true);
}

// ============================================================
// Thread identity
// ============================================================

/// Fixed-size pool over a CpuBackend (the test_conv2d.cpp pattern).
using nnops::test::SimplePool;

NNOPS_TEST(tconv3d_threaded_matches_serial) {
    // The merge is the only writer of an output element, so a thread count may
    // only change the GEMM's accumulation order. add_to with the pre-activation
    // order puts both the scratch merge and the residual read under the
    // comparison.
    const std::vector<int64_t> in_shape = {2, 16, 4, 8, 8};
    const std::vector<int64_t> w_shape  = {16, 16, 3, 3, 3};
    const int64_t N  = in_shape[0];
    const int64_t IC = in_shape[1];
    const int64_t S  = in_shape[2] * in_shape[3] * in_shape[4];

    auto [in_vec, in_cf] = test::make_random_tensor(in_shape);
    auto [w_vec,  w_view] = test::make_random_tensor(w_shape);

    const auto in_cl = test::to_channel_last<float>(in_vec, N, IC, S);
    TensorView in_view(in_shape, DataType::f32, const_cast<float*>(in_cl.data()),
                       TensorLayout::NDHWC);

    TransposeConv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.stride      = {2, 2, 2};
    attrs.padding     = {1, 1, 1};
    attrs.epilogue    = {EpilogueActivateType::Relu6};
    attrs.add_to      = true;
    attrs.residual_pre_activation = true;

    const TensorDesc d[] = {in_view.desc(), w_view.desc()};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(transpose_conv3d_output_desc(attrs, d, out_desc), Status::ok);
    const auto out_dims = std::span<const int64_t>(out_desc.dims.data(), static_cast<size_t>(out_desc.rank));
    const auto numel = static_cast<size_t>(out_desc.numel());
    const int64_t OC = out_desc.dims[1];
    const int64_t outS = static_cast<int64_t>(numel) / (N * OC);

    // A logical residual built in dense order, permuted into each destination's order.
    const auto seed_cf = test::make_random_tensor(out_dims).first;
    const auto seed_cl = test::to_channel_last<float>(seed_cf, N, OC, outS);

    std::vector<float> ref_buf = seed_cl;
    TensorView ref(out_dims, DataType::f32, ref_buf.data(), TensorLayout::NDHWC);
    {
        NNOPS_EXPECT_EQ(transpose_conv3d(attrs, ref, in_view, w_view, {}, ComputeContext{}),
                        Status::ok);
    }

    for (int nt : {2, 4, 20}) {
        std::vector<float> out_buf = seed_cl;
        TensorView out(out_dims, DataType::f32, out_buf.data(), TensorLayout::NDHWC);
        SimplePool pool(nt);
        ComputeContext ctx;
        ctx.cpu = pool.cpu;
        NNOPS_EXPECT_EQ(transpose_conv3d(attrs, out, in_view, w_view, {}, ctx), Status::ok);
        NNOPS_EXPECT_TRUE(test::allclose(out, ref, 1e-5f, 1e-5f));
    }
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_transpose_conv3d {

using namespace nnops;
using namespace nnops::test;

namespace {

struct T3Case {
    int64_t n = 1, id = 4, ih = 5, iw = 6, ic = 8, oc = 16;
    int64_t kd = 3, kh = 3, kw = 3;
    int64_t sd = 1, sh = 1, sw = 1;
    int64_t dd = 1, dh = 1, dw = 1;
    int64_t pd = 1, ph = 1, pw = 1;
    int64_t opd = 0, oph = 0, opw = 0;
    int64_t groups = 1;
    DataType dtype = DataType::f32;
    bool use_bias = false;
    bool add_to = false;
    bool pre_act = false;
    bool padded = false;
    Epilogue epilogue{};
};

void run_case(const T3Case& c, const char* what)
{
    TransposeConv3DAttributes attrs;
    attrs.kernel_size = {c.kd, c.kh, c.kw};
    attrs.stride = {c.sd, c.sh, c.sw};
    attrs.dilation = {c.dd, c.dh, c.dw};
    attrs.padding = {c.pd, c.ph, c.pw};
    attrs.output_padding = {c.opd, c.oph, c.opw};
    attrs.groups = c.groups;
    attrs.epilogue = c.epilogue;
    attrs.add_to = c.add_to;
    attrs.residual_pre_activation = c.pre_act;

    const int64_t ocg = c.oc / c.groups;
    HostTensor act = make_host_random(std::vector<int64_t>{c.n, c.id, c.ih, c.iw, c.ic}, c.dtype,
                                      false, 31, -0.5f, 0.5f, TensorLayout::NDHWC);
    HostTensor wgt = make_host_random(std::vector<int64_t>{c.ic, ocg, c.kd, c.kh, c.kw}, c.dtype,
                                      false, 37, -0.25f, 0.25f);
    HostTensor bias;
    if (c.use_bias) {
        bias = make_host_random(std::vector<int64_t>{c.oc}, c.dtype, false, 41, -0.25f, 0.25f);
    }

    std::vector<TensorDesc> descs = {act.view.desc(), wgt.view.desc()};
    if (c.use_bias) {
        descs.push_back(bias.view.desc());
    }
    const std::vector<TensorDesc> outs = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return transpose_conv3d_output_desc(at, d, o); }, descs);
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();

    const auto seed = [&](uint64_t s) {
        return c.add_to ? make_host_random(od.dims, od.dtype, c.padded, s, 0.0f, 0.5f,
                                           TensorLayout::NDHWC)
                        : make_host_zeroed(od.dims, od.dtype, c.padded, TensorLayout::NDHWC);
    };
    HostTensor out_ref = seed(43);
    HostTensor out_dev = seed(43);

    std::vector<TensorView> cpu_ins = {act.view, wgt.view};
    if (c.use_bias) {
        cpu_ins.push_back(bias.view);
    }
    const auto call = [&](TensorView& o, std::span<const TensorView> i,
                          const ComputeContext& cctx) {
        const TensorView b = i.size() > 2 ? i[2] : TensorView{};
        return transpose_conv3d(attrs, o, i[0], i[1], b, cctx);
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

NNOPS_TEST(cuda_transpose_conv3d_smallest)
{
    // One voxel, one tap, no stride: the smallest product there is.
    T3Case c;
    c.id = c.ih = c.iw = 1;
    c.ic = 4;
    c.oc = 4;
    c.kd = c.kh = c.kw = 1;
    c.pd = c.ph = c.pw = 0;
    run_case(c, "cuda_tconv3d_smallest");
}

NNOPS_TEST(cuda_transpose_conv3d_voxel_rows)
{
    // Two voxels a side, still one tap: the output is strided.
    T3Case c;
    c.id = c.ih = c.iw = 2;
    c.ic = 4;
    c.oc = 4;
    c.kd = c.kh = c.kw = 1;
    c.pd = c.ph = c.pw = 0;
    run_case(c, "cuda_tconv3d_voxel_rows");
}

NNOPS_TEST(cuda_transpose_conv3d_single_tap_stride)
{
    // One tap, stride two: only the aligned outputs contribute.
    T3Case c;
    c.id = c.ih = c.iw = 2;
    c.ic = 4;
    c.oc = 4;
    c.kd = c.kh = c.kw = 1;
    c.pd = c.ph = c.pw = 0;
    c.sd = c.sh = c.sw = 2;
    run_case(c, "cuda_tconv3d_single_tap_stride");
}

NNOPS_TEST(cuda_transpose_conv3d_stride)
{
    for (DataType dt : {DataType::f32, DataType::f16}) {
        T3Case c;
        c.dtype = dt;
        run_case(c, "cuda_tconv3d_s1");
        // A stride leaves output voxels with fewer contributing taps; the
        // residue test is what picks them.
        c.sd = c.sh = c.sw = 2;
        c.pd = c.ph = c.pw = 0;
        run_case(c, "cuda_tconv3d_s2");
        c.opd = c.oph = c.opw = 1;
        run_case(c, "cuda_tconv3d_s2_opad");
        // A stride on one axis only, which mixes the two regimes.
        c.sd = 1;
        c.sh = 2;
        c.sw = 3;
        c.pd = c.ph = c.pw = 1;
        c.opd = c.oph = c.opw = 0;
        run_case(c, "cuda_tconv3d_mixed_stride");
    }
}

NNOPS_TEST(cuda_transpose_conv3d_filters)
{
    T3Case c;
    c.kd = c.kh = c.kw = 2;
    c.pd = c.ph = c.pw = 0;
    run_case(c, "cuda_tconv3d_k2");

    T3Case d;
    d.kd = 4;
    d.kh = 2;
    d.kw = 1;
    d.pd = 3;
    d.ph = 0;
    d.pw = 0;
    d.dd = 2;
    run_case(d, "cuda_tconv3d_dilated");
}

NNOPS_TEST(cuda_transpose_conv3d_groups)
{
    T3Case c;
    c.ic = 16;
    c.oc = 32;
    c.groups = 4;
    run_case(c, "cuda_tconv3d_groups");

    T3Case dw;
    dw.ic = 16;
    dw.oc = 16;
    dw.groups = 16;
    dw.id = dw.ih = dw.iw = 3;
    for (DataType dt : {DataType::f32, DataType::f16}) {
        dw.dtype = dt;
        run_case(dw, "cuda_tconv3d_depthwise");
    }
}

NNOPS_TEST(cuda_transpose_conv3d_epilogue)
{
    Epilogue relu;
    relu.type = EpilogueActivateType::Relu;
    Epilogue silu;
    silu.type = EpilogueActivateType::Silu;

    // Both add_to orders: the residual after the activation, and folded in
    // before it. The operator supports both on this route.
    for (bool pre : {false, true}) {
        for (const Epilogue& ep : {relu, silu}) {
            T3Case c;
            c.use_bias = true;
            c.add_to = true;
            c.pre_act = pre;
            c.epilogue = ep;
            run_case(c, "cuda_tconv3d_epilogue");
        }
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
        T3Case k;
        k.use_bias = true;
        k.epilogue = clipped;
        run_case(k, "cuda_tconv3d_clip");
    }
    // The same bounds on a grouped geometry, whose group loop is a different
    // walk of the same finish.
    {
        Epilogue clipped;
        clipped.type = EpilogueActivateType::Relu;
        clipped.min_clip = -0.1f;
        clipped.max_clip = 0.2f;
        T3Case g;
        g.ic = 16;
        g.oc = 32;
        g.groups = 4;
        g.epilogue = clipped;
        run_case(g, "cuda_tconv3d_clip_groups");
    }

}

NNOPS_TEST(cuda_transpose_conv3d_tiles)
{
    // More than one block on both tile axes, and a padded output row.
    T3Case c;
    c.id = c.ih = c.iw = 4;
    c.oc = 80;
    c.use_bias = true;
    run_case(c, "cuda_tconv3d_tiles");

    T3Case p;
    p.id = p.ih = p.iw = 3;
    p.ic = 5;
    p.oc = 40;
    p.padded = true;
    run_case(p, "cuda_tconv3d_padded_out");
}

NNOPS_TEST(cuda_transpose_conv3d_depthwise_route)
{
    // One channel a group on both sides is its own kernel: the channel in a 16 B
    // lane and the tap list split by stride class. The cases below pin what that
    // route has to get right and what it declines.
    for (DataType dt : {DataType::f32, DataType::f16}) {
        T3Case c;
        c.ic = c.oc = 32;
        c.groups = 32;
        c.id = c.ih = c.iw = 4;
        c.dtype = dt;
        run_case(c, "cuda_tconv3d_dw");
    }

    // A stride larger than one: the residue tables carry the whole tap search,
    // and only one tap in eight contributes.
    T3Case s;
    s.ic = s.oc = 32;
    s.groups = 32;
    s.id = s.ih = s.iw = 4;
    s.sd = s.sh = s.sw = 2;
    s.dtype = DataType::f16;
    run_case(s, "cuda_tconv3d_dw_stride");

    // Per-axis kernel, per-axis dilation, padding wider than the tap list.
    T3Case d;
    d.ic = d.oc = 24;
    d.groups = 24;
    d.id = d.ih = d.iw = 3;
    d.kd = 2;
    d.kh = 3;
    d.kw = 2;
    d.dd = 2;
    d.dh = 1;
    d.dw = 3;
    d.pd = d.ph = d.pw = 2;
    run_case(d, "cuda_tconv3d_dw_dilated");

    // A channel count the 16 B lane cannot take (6 is not a multiple of 8 on
    // f16), so the scalar fallback runs.
    T3Case n;
    n.ic = n.oc = 6;
    n.groups = 6;
    n.id = n.ih = n.iw = 3;
    n.dtype = DataType::f16;
    run_case(n, "cuda_tconv3d_dw_tail");

    // The residual in both orders, with bias and an activation beside it.
    for (bool pre : {false, true}) {
        T3Case r;
        r.ic = r.oc = 32;
        r.groups = 32;
        r.id = r.ih = r.iw = 3;
        r.dtype = DataType::f16;
        r.use_bias = true;
        r.add_to = true;
        r.pre_act = pre;
        r.epilogue.type = EpilogueActivateType::Relu;
        run_case(r, "cuda_tconv3d_dw_residual");
    }

    // The clip beside a non-foldable activation, which the kernel applies after
    // the clamp rather than folding the two.
    T3Case k;
    k.ic = k.oc = 16;
    k.groups = 16;
    k.id = k.ih = k.iw = 3;
    k.epilogue.type = EpilogueActivateType::LeakyRelu;
    k.epilogue.alpha = 0.1f;
    k.epilogue.min_clip = -0.1f;
    k.epilogue.max_clip = 0.2f;
    run_case(k, "cuda_tconv3d_dw_clip");

    // output_padding: the last plane of the output holds taps that do not all
    // land on a voxel.
    T3Case op;
    op.ic = op.oc = 16;
    op.groups = 16;
    op.id = op.ih = op.iw = 3;
    op.sd = op.sh = op.sw = 2;
    op.opd = op.oph = op.opw = 1;
    run_case(op, "cuda_tconv3d_dw_outpad");

    // A pitched output takes the scalar path (the lane needs a contiguous
    // channel run to write 16 B through).
    T3Case pt;
    pt.ic = pt.oc = 16;
    pt.groups = 16;
    pt.id = pt.ih = pt.iw = 3;
    pt.padded = true;
    run_case(pt, "cuda_tconv3d_dw_pitched_out");
}

NNOPS_TEST(cuda_transpose_conv3d_tap_table)
{
    // A tap list past the shared table's 27 entries, and channel counts that do
    // not divide a stage — the walk's carry and the per-index fallback.
    T3Case k;
    k.id = k.ih = k.iw = 4;
    k.ic = 4;
    k.oc = 8;
    k.kd = k.kh = k.kw = 5;
    k.pd = k.ph = k.pw = 2;
    run_case(k, "cuda_tconv3d_tap_table");

    for (int64_t ic : {12, 40}) {
        T3Case w;
        w.ic = ic;
        w.oc = 8;
        w.sd = w.sh = w.sw = 2;
        w.dtype = DataType::f16;
        run_case(w, "cuda_tconv3d_walk_carry");
    }

    // The packed filter's row is padded to a vector, so an output channel count
    // that is not one still fills through it.
    T3Case n;
    n.ic = 6;
    n.oc = 10;
    n.sd = n.sh = n.sw = 2;
    n.dtype = DataType::f16;
    run_case(n, "cuda_tconv3d_packed_tail");
}

NNOPS_TEST(cuda_transpose_conv3d_batched)
{
    T3Case c;
    c.n = 2;
    c.id = 2;
    c.ih = 3;
    c.iw = 4;
    c.ic = 6;
    c.oc = 18;
    c.groups = 3;
    c.sd = c.sh = c.sw = 2;
    c.pd = c.ph = c.pw = 0;
    c.use_bias = true;
    run_case(c, "cuda_tconv3d_batched");
}

NNOPS_TEST(cuda_transpose_conv3d_epilogue_quant)
{
    static const float scales[16] = {0.05f, 0.07f, 0.06f, 0.08f, 0.04f, 0.09f, 0.055f, 0.065f,
                                     0.045f, 0.075f, 0.05f, 0.085f, 0.06f, 0.07f, 0.08f, 0.055f};
    static const int32_t zps[16] = {3, -2, 1, 0, 4, -5, 2, 1, -1, 3, 0, 2, -3, 4, 1, -2};
    for (EpilogueQuantType qt : {EpilogueQuantType::Requantize,
                                 EpilogueQuantType::Dequantize}) {
        Epilogue ep;
        ep.type = EpilogueActivateType::Relu;
        ep.quant = qt;
        ep.quant_scales = scales;
        ep.quant_zero_points = zps;
        ep.quant_param_count = 16;
        T3Case c;
        c.use_bias = true;
        c.add_to = true;
        c.epilogue = ep;
        run_case(c, "cuda_tconv3d_epilogue_quant");
        T3Case dw;
        dw.ic = 16; dw.oc = 16; dw.groups = 16;
        dw.id = dw.ih = dw.iw = 3;
        dw.use_bias = true;
        dw.epilogue = ep;
        run_case(dw, "cuda_tconv3d_epilogue_quant_depthwise");
    }
}
}  // namespace cuda_merged_merged_transpose_conv3d
#endif  // NNOPS_HAS_CUDA
