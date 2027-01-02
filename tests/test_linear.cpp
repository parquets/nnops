/// Unit tests for the Linear operator.
///
/// Linear is X × W^T + bias on the MatMul kernel; most cases compare against
/// `linear_ref` on the same operands: f32/f16, u8×s8 and s8×s8 with per-tensor,
/// per-token and per-channel parameters, optional bias, epilogue, add_to, and
/// rank-1 / batched inputs.
///
/// add_to folds into the GEMM whenever the residual goes on the pre-activation
/// side — `residual_pre_activation`, where it joins the sum the clamp and the
/// activation see — or when the epilogue is identity, where both orders agree.
/// Every CPU route implements that, int8 and q4_1 included: the fp and q4_1
/// routes accumulate onto C, the int8 dequant pass adds C_old before its clip.
/// Any other case takes a compact output-shaped temporary and adds the residual
/// afterwards. An integer output (s32 compensated accumulate, s8/u8 requantized
/// with the output's QuantParams) follows `output_dtype`, not the operand dtype,
/// and takes an int32 [N] bias.
///
/// The prepack pair is linear_prepack_weight_desc / linear_prepack_weight: the query answers
/// with layout PackedB (rank 2, N leading; unsupported for a dtype with no
/// packed form, a u8 weight among them) and a numel the caller sizes the buffer
/// from. The float blob is the GEMM's nr-wide panels over the whole K, so
/// it removes the per-call RHS pack and nothing else: where the raw weight also
/// takes the tiled GEMM the two outputs must be bit-identical. Below the
/// small-product thresholds (M ≤ 4 or M·N·K < 1024) the raw weight runs the
/// pack-free kernel, which a panel-formatted B cannot, so there only the numbers
/// are compared. The int8 blob is the same panels cut into k segments, read by
/// an s8 activation only; its raw arm always takes the tiled GEMM, so those two
/// outputs are bit-identical at every size. A Q4_0/Q4_1 weight (N%8 == 0,
/// K%32 == 0) prepacks into the compact decode blob MatMul's prepack produces;
/// its M=1 route is the w4a8 decode, so it only agrees with the raw weight to
/// the activation-quantization bound.

#include "nnops/ops/linear.hpp"
#include "backend/cpu/matmul/matmul_helper.h"    // the blob geometry / plan kc"
#include "nnops/core/quant_params.hpp"
#include "nnops/detail/q4.hpp"
#include "nnops/detail/half.hpp"
#include "detail/bench_knobs.hpp"              // disable_sme — pin the prepacked comparison
#include "backend/cpu/aarch64/sme/mma_sme.hpp" // available_sme — the blob layout fork
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>
#include "common/cuda_test_helper.hpp"
#include "common/q4_exact_ref.hpp"

#include <limits>
#include "common/cuda_test_helper.hpp"

using namespace nnops;

namespace {

/// The descriptor query as the one-element vector the call sites index.
std::vector<TensorDesc> linear_out_desc(const LinearAttributes& attrs,
                                      std::span<const TensorDesc> d)
{
    TensorDesc o;
    if (!is_ok(linear_output_desc(attrs, d, o))) {
        return {};
    }
    return {o};
}

/// The fixed-arity call with an optional trailing bias.
Status linear_run(const LinearAttributes& attrs, TensorView& out,
                std::span<const TensorView> in, const ComputeContext& ctx = {})
{
    return linear(attrs, out, in[0], in[1], in.size() > 2 ? in[2] : TensorView{}, ctx);
}

}  // namespace

namespace {

/// The prepack pair as one query-then-fill: an empty outputs[0] receives the
/// descriptor view (no data), a populated one receives the packed data. A
/// weight with no packed form leaves the query answer untouched, which is what
/// a caller tests with linear_prepack_weight_desc's status.
void prepack_weight_into(const LinearAttributes& attrs, std::span<const TensorView> in,
                         std::span<TensorView> out, const ComputeContext& ctx = {})
{
    if (in.empty() || out.empty()) {
        return;
    }
    if (out[0].is_empty()) {
        TensorDesc d;
        if (!is_ok(linear_prepack_weight_desc(attrs, in[0], ctx, d))) {
            return;
        }
        const std::vector<int64_t> shape(d.dims.begin(), d.dims.begin() + d.rank);
        const int64_t unit = static_cast<int64_t>(data_type_size(d.dtype));
        out[0] = TensorView(shape, d.dtype, nullptr, d.row_stride_elems * unit, d.layout,
                            in[0].quant_params());
        return;
    }
    NNOPS_EXPECT_TRUE(is_ok(linear_prepack_weight(attrs, in[0], out[0], ctx)));
}

}  // namespace

using nnops::backend::cpu::half;
using nnops::backend::cpu::half_to_float;
using nnops::backend::cpu::float_to_half;
using nnops::backend::cpu::bfloat16;
using nnops::backend::cpu::bfloat16_to_float;
using nnops::backend::cpu::float_to_bfloat16;

namespace nnops::backend::cpu::reference {
void linear_ref(const LinearAttributes& attrs,
                TensorView& output,
                std::span<const TensorView> inputs,
                const ComputeContext& ctx);
}

namespace {

float to_f(float v) { return v; }
float to_f(half v) { return half_to_float(v); }
float to_f(bfloat16 v) { return bfloat16_to_float(v); }

TensorDesc make_desc(std::initializer_list<int64_t> dims,
                     DataType dtype = DataType::f32) {
    TensorDesc d;
    d.rank = static_cast<int64_t>(dims.size());
    d.dims = std::span<const int64_t>(dims.begin(), dims.size());
    d.dtype = dtype;
    d.layout = TensorLayout::Dense;
    return d;
}

/// Run Linear and linear_ref over the same inputs; @p initial seeds add_to's residual.
template <class OutT>
void check_linear(const LinearAttributes& attrs,
                  const std::vector<TensorView>& ins,
                  float tol = 1e-5f,
                  std::span<const OutT> initial = {})
{
    std::vector<TensorDesc> descs;
    descs.reserve(ins.size());
    for (const auto& t : ins) { descs.push_back(t.desc()); }

    auto odescs = linear_out_desc(attrs, descs);
    const TensorDesc& od = odescs[0];

    if constexpr (std::is_same_v<OutT, float>) {
        NNOPS_EXPECT_EQ(od.dtype, DataType::f32);
    } else {
        NNOPS_EXPECT_EQ(od.dtype, DataType::f16);
    }

    std::vector<OutT> got(static_cast<size_t>(od.numel()), OutT{});
    std::vector<OutT> want(static_cast<size_t>(od.numel()), OutT{});
    if (!initial.empty()) {
        got.assign(initial.begin(), initial.end());
        want.assign(initial.begin(), initial.end());
    }

    auto shape = std::span<const int64_t>(od.dims.data(),
                                          static_cast<size_t>(od.rank));
    TensorView og(shape, od.dtype, got.data());
    TensorView ow(shape, od.dtype, want.data());

    linear_run(attrs, og, ins);
    nnops::backend::cpu::reference::linear_ref(attrs, ow, ins, {});

    for (size_t i = 0; i < got.size(); ++i) {
        const float g = to_f(got[i]);
        const float e = to_f(want[i]);
        NNOPS_EXPECT_NEAR(g, e, tol * std::max(1.0f, std::abs(e)));
    }
}

std::vector<int8_t> random_s8(int64_t n, uint64_t seed) {
    std::vector<int8_t> v(static_cast<size_t>(n));
    nnops::test::XorShift128 rng(seed);
    for (auto& e : v) {
        e = static_cast<int8_t>(static_cast<int32_t>(rng.next_u64() % 255) - 127);
    }
    return v;
}

std::vector<uint8_t> random_u8(int64_t n, uint64_t seed) {
    std::vector<uint8_t> v(static_cast<size_t>(n));
    nnops::test::XorShift128 rng(seed);
    for (auto& e : v) {
        e = static_cast<uint8_t>(rng.next_u64() & 0xFF);
    }
    return v;
}

QuantParams per_tensor(float scale, int32_t zp) {
    QuantParams qp;
    qp.granularity = QuantGranularity::PerTensor;
    qp.scale = scale;
    qp.zero_point = zp;
    return qp;
}

QuantParams quant_arrays(QuantGranularity g, const float* scale,
                         const int32_t* zp, int64_t n) {
    QuantParams qp;
    qp.granularity = g;
    qp.scale_data = scale;
    qp.zero_point_data = zp;
    qp.num_scales = n;
    return qp;
}

TensorView make_view(std::span<const int64_t> shape, DataType dt, void* data,
                     const QuantParams& qp = {}) {
    return TensorView(shape, dt, data, TensorLayout::Dense, qp);
}

}  // anonymous namespace

// ---- Hand-verified tests ----

NNOPS_TEST(linear_basic) {
    const int64_t ishape[] = {2, 3};
    const int64_t wshape[] = {4, 3};

    float in_data[6] = {1, 2, 3, 4, 5, 6};
    float w_data[12] = {
        1, 0, 0,   // dot({1,2,3}, {1,0,0}) = 1
        0, 1, 0,   // dot({1,2,3}, {0,1,0}) = 2
        0, 0, 1,   // dot({1,2,3}, {0,0,1}) = 3
        1, 1, 1,   // dot({1,2,3}, {1,1,1}) = 6
    };

    TensorView input(ishape, DataType::f32, in_data);
    TensorView weight(wshape, DataType::f32, w_data);

    auto di = input.desc();
    auto dw = weight.desc();

    const TensorDesc desc_arr[] = {di, dw};
    auto descs = linear_out_desc(LinearAttributes{}, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 2);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 2);
    NNOPS_EXPECT_EQ(descs[0].dims[1], 4);
    NNOPS_EXPECT_EQ(static_cast<int>(descs[0].layout), static_cast<int>(TensorLayout::Dense));
    NNOPS_EXPECT_EQ(static_cast<int>(descs[0].dtype), static_cast<int>(DataType::f32));

    int64_t out_numel = 1;
    for (int64_t i = 0; i < descs[0].rank; ++i) {
        out_numel *= descs[0].dims[i];
    }
    std::vector<float> out_buf(static_cast<size_t>(out_numel), 0.0f);
    auto out = test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {input, weight};
    linear_run(LinearAttributes{}, out, ins);

    // Row 0: dot({1,2,3}, w[i])
    NNOPS_EXPECT_NEAR(out_buf[0], 1.0f, 1e-6f);   // 1*1 + 2*0 + 3*0
    NNOPS_EXPECT_NEAR(out_buf[1], 2.0f, 1e-6f);   // 1*0 + 2*1 + 3*0
    NNOPS_EXPECT_NEAR(out_buf[2], 3.0f, 1e-6f);   // 1*0 + 2*0 + 3*1
    NNOPS_EXPECT_NEAR(out_buf[3], 6.0f, 1e-6f);   // 1*1 + 2*1 + 3*1

    // Row 1: dot({4,5,6}, w[i])
    NNOPS_EXPECT_NEAR(out_buf[4], 4.0f, 1e-6f);   // 4*1 + 5*0 + 6*0
    NNOPS_EXPECT_NEAR(out_buf[5], 5.0f, 1e-6f);   // 4*0 + 5*1 + 6*0
    NNOPS_EXPECT_NEAR(out_buf[6], 6.0f, 1e-6f);   // 4*0 + 5*0 + 6*1
    NNOPS_EXPECT_NEAR(out_buf[7], 15.0f, 1e-6f);  // 4*1 + 5*1 + 6*1
}

NNOPS_TEST(linear_with_bias) {
    const int64_t ishape[] = {1, 2};
    const int64_t wshape[] = {3, 2};
    const int64_t bshape[] = {3};

    float in_data[2] = {1, 2};
    float w_data[6] = {1, 0, 0, 1, 1, 1};
    float b_data[3] = {0.5f, -0.5f, 1.0f};

    TensorView input(ishape, DataType::f32, in_data);
    TensorView weight(wshape, DataType::f32, w_data);
    TensorView bias(bshape, DataType::f32, b_data);

    auto di = input.desc();
    auto dw = weight.desc();

    const TensorDesc desc_arr[] = {di, dw};
    auto descs = linear_out_desc(LinearAttributes{}, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 2);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 1);
    NNOPS_EXPECT_EQ(descs[0].dims[1], 3);
    NNOPS_EXPECT_EQ(static_cast<int>(descs[0].layout), static_cast<int>(TensorLayout::Dense));
    NNOPS_EXPECT_EQ(static_cast<int>(descs[0].dtype), static_cast<int>(DataType::f32));

    int64_t out_numel = 1;
    for (int64_t i = 0; i < descs[0].rank; ++i) {
        out_numel *= descs[0].dims[i];
    }
    std::vector<float> out_buf(static_cast<size_t>(out_numel), 0.0f);
    auto out = test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {input, weight, bias};
    linear_run(LinearAttributes{}, out, ins);

    // dot({1,2}, {1,0}) + 0.5 = 1 + 0.5 = 1.5
    NNOPS_EXPECT_NEAR(out_buf[0], 1.5f, 1e-6f);
    // dot({1,2}, {0,1}) - 0.5 = 2 - 0.5 = 1.5
    NNOPS_EXPECT_NEAR(out_buf[1], 1.5f, 1e-6f);
    // dot({1,2}, {1,1}) + 1.0 = 3 + 1.0 = 4.0
    NNOPS_EXPECT_NEAR(out_buf[2], 4.0f, 1e-6f);
}

// ---- fp32 / fp16 against the reference ----

NNOPS_TEST(linear_f32_random) {
    const int64_t M = 7, K = 37, N = 19;   // odd sizes exercise the tails
    auto [xv, x] = test::make_random_tensor({M, K}, -1.0f, 1.0f, 1);
    auto [wv, w] = test::make_random_tensor({N, K}, -1.0f, 1.0f, 2);
    auto [bv, b] = test::make_random_tensor({N}, -0.5f, 0.5f, 3);

    check_linear<float>(LinearAttributes{}, {x, w, b});
    check_linear<float>(LinearAttributes{}, {x, w});
}

NNOPS_TEST(linear_gated_swiglu) {
    // The gated form: weight [2N, K], bias [2N], output [..., N]. Compared
    // against the reference, which combines the two halves itself — so the
    // shape rule (N, not 2N), the bias split, the gate formula and the epilogue
    // ordering all have to agree.
    const int64_t M = 7, K = 37, N = 19;
    const int64_t n2 = 2 * N;
    auto [xv, x] = test::make_random_tensor({M, K}, -1.0f, 1.0f, 11);
    auto [wv, w] = test::make_random_tensor({n2, K}, -1.0f, 1.0f, 12);
    auto [bv, b] = test::make_random_tensor({n2}, -0.5f, 0.5f, 13);

    LinearAttributes plain;
    plain.gated = true;
    check_linear<float>(plain, {x, w, b});
    check_linear<float>(plain, {x, w});

    // GPT-OSS's SwiGLU: gate scaled 1.702, value offset 1.0, both clamped at 7.
    LinearAttributes oss;
    oss.gated = true;
    oss.gate_alpha = 1.702f;
    oss.gate_beta = 1.0f;
    oss.gate_limit = 7.0f;
    check_linear<float>(oss, {x, w, b});

    // The epilogue and add_to belong to the combine, not to the two halves.
    Epilogue relu;
    relu.type = EpilogueActivateType::Relu;
    LinearAttributes fused;
    fused.gated = true;
    fused.epilogue = relu;
    fused.add_to = true;
    const std::vector<float> seed(static_cast<size_t>(M * N), 0.25f);
    check_linear<float>(fused, {x, w, b}, 1e-5f, seed);

    // Rank-1 X and the f16 storage.
    auto [xv1, x1] = test::make_random_tensor({K}, -1.0f, 1.0f, 14);
    check_linear<float>(plain, {x1, w, b});
    {
        auto x16 = test::f32_to_f16(xv);
        auto w16 = test::f32_to_f16(wv);
        auto b16 = test::f32_to_f16(bv);
        const int64_t xs[] = {M, K};
        const int64_t ws[] = {n2, K};
        const int64_t bs[] = {n2};
        TensorView xf(xs, DataType::f16, x16.data());
        TensorView wf(ws, DataType::f16, w16.data());
        TensorView bf(bs, DataType::f16, b16.data());
        check_linear<half>(plain, {xf, wf, bf}, 2e-2f);
    }
}

NNOPS_TEST(linear_gated_geglu) {
    // gate_activation selects the gate half's activation: Gelu is GeGLU (the
    // Gemma FFN), and the plain activations are the same combine with a
    // different act. alpha only enters Silu, so the GeGLU case leaves it at a
    // non-default value the reference must ignore.
    const int64_t M = 5, K = 23, N = 13;
    const int64_t n2 = 2 * N;
    auto [xv, x] = test::make_random_tensor({M, K}, -1.0f, 1.0f, 21);
    auto [wv, w] = test::make_random_tensor({n2, K}, -1.0f, 1.0f, 22);
    auto [bv, b] = test::make_random_tensor({n2}, -0.5f, 0.5f, 23);

    LinearAttributes gelu;
    gelu.gated = true;
    gelu.gate_activation = EpilogueActivateType::Gelu;
    gelu.gate_alpha = 1.702f;   // ignored by GeGLU
    check_linear<float>(gelu, {x, w, b});
    check_linear<float>(gelu, {x, w});

    // beta and the clamp apply to both gated forms.
    LinearAttributes clamped = gelu;
    clamped.gate_beta = 0.5f;
    clamped.gate_limit = 2.0f;
    check_linear<float>(clamped, {x, w, b});

    // f16 storage.
    {
        auto x16 = test::f32_to_f16(xv);
        auto w16 = test::f32_to_f16(wv);
        auto b16 = test::f32_to_f16(bv);
        const int64_t xs[] = {M, K};
        const int64_t ws[] = {n2, K};
        const int64_t bs[] = {n2};
        TensorView xf(xs, DataType::f16, x16.data());
        TensorView wf(ws, DataType::f16, w16.data());
        TensorView bf(bs, DataType::f16, b16.data());
        check_linear<half>(gelu, {xf, wf, bf}, 2e-2f);
    }

    // A type outside the gate menu is refused, not silently treated as Silu.
    LinearAttributes bad = gelu;
    bad.gate_activation = EpilogueActivateType::LeakyRelu;
    const TensorView ins[] = {x, w};
    std::vector<float> obuf(static_cast<size_t>(M * N), 0.0f);
    const int64_t os[] = {M, N};
    TensorView out(os, DataType::f32, obuf.data());
    TensorView outs[] = {out};
    NNOPS_EXPECT_TRUE(linear(bad, outs[0], ins[0], ins[1], {}) ==
                          Status::unsupported);
}

NNOPS_TEST(linear_gated_shape_and_reject) {
    const int64_t ishape[] = {2, 8};
    const int64_t wshape[] = {11, 8};   // odd row count
    float xd[16] = {};
    float wd[88] = {};
    TensorView x(ishape, DataType::f32, xd);
    TensorView w(wshape, DataType::f32, wd);

    LinearAttributes attrs;
    attrs.gated = true;
    const TensorDesc desc_arr[] = {x.desc(), w.desc()};
    const auto outs = linear_out_desc(attrs, desc_arr);
    NNOPS_EXPECT_EQ(outs[0].dims[1], int64_t(5));   // 11 / 2

    std::vector<float> out_buf(static_cast<size_t>(outs[0].numel()), 0.0f);
    auto y = test::make_channel_first(outs[0], out_buf.data());
    const TensorView ins[] = {x, w};
    NNOPS_EXPECT_TRUE(linear_run(attrs, y, ins) == Status::invalid_argument);

    // int8 has no gated route.
    LinearAttributes q = attrs;
    std::vector<int8_t> xi(16), wi(88);
    TensorView xq(ishape, DataType::s8, xi.data());
    TensorView wq(wshape, DataType::s8, wi.data());
    const TensorDesc qd[] = {xq.desc(), wq.desc()};
    const auto qouts = linear_out_desc(q, qd);
    std::vector<float> qbuf(static_cast<size_t>(qouts[0].numel()), 0.0f);
    auto qy = test::make_channel_first(qouts[0], qbuf.data());
    const TensorView qins[] = {xq, wq};
    NNOPS_EXPECT_TRUE(linear_run(q, qy, qins) == Status::unsupported);
}

NNOPS_TEST(linear_batched) {
    const int64_t B = 3, M = 4, K = 16, N = 8;
    auto [xv, x] = test::make_random_tensor({B, M, K}, -1.0f, 1.0f, 4);
    auto [wv, w] = test::make_random_tensor({N, K}, -1.0f, 1.0f, 5);
    auto [bv, b] = test::make_random_tensor({N}, -0.5f, 0.5f, 6);

    check_linear<float>(LinearAttributes{}, {x, w, b});
}

NNOPS_TEST(linear_rank1) {
    const int64_t K = 24, N = 11;
    auto [xv, x] = test::make_random_tensor({K}, -1.0f, 1.0f, 7);
    auto [wv, w] = test::make_random_tensor({N, K}, -1.0f, 1.0f, 8);
    auto [bv, b] = test::make_random_tensor({N}, -0.5f, 0.5f, 9);

    check_linear<float>(LinearAttributes{}, {x, w, b});
}

NNOPS_TEST(linear_f16) {
    const int64_t M = 5, K = 32, N = 13;
    auto [xv, x] = test::make_random_f16_tensor({M, K}, -1.0f, 1.0f, 10);
    auto [wv, w] = test::make_random_f16_tensor({N, K}, -1.0f, 1.0f, 11);
    auto [bv, b] = test::make_random_f16_tensor({N}, -0.5f, 0.5f, 12);

    check_linear<half>(LinearAttributes{}, {x, w, b}, test::kF16AccumTol);
}

NNOPS_TEST(linear_epilogue_addto) {
    const int64_t M = 6, K = 20, N = 9;
    auto [xv, x] = test::make_random_tensor({M, K}, -1.0f, 1.0f, 13);
    auto [wv, w] = test::make_random_tensor({N, K}, -1.0f, 1.0f, 14);
    auto [bv, b] = test::make_random_tensor({N}, -0.5f, 0.5f, 15);

    LinearAttributes attrs;
    attrs.epilogue.type = EpilogueActivateType::Relu;
    attrs.add_to = true;

    // Non-zero residual so add_to is actually exercised.
    nnops::test::XorShift128 rng(16);
    std::vector<float> initial(static_cast<size_t>(M * N));
    rng.fill_float(initial.data(), M * N, -1.0f, 1.0f);

    check_linear<float>(attrs, {x, w, b}, 1e-5f, initial);
}

NNOPS_TEST(linear_addto_identity) {
    const int64_t M = 4, K = 12, N = 6;
    auto [xv, x] = test::make_random_tensor({M, K}, -1.0f, 1.0f, 17);
    auto [wv, w] = test::make_random_tensor({N, K}, -1.0f, 1.0f, 18);
    auto [bv, b] = test::make_random_tensor({N}, -0.5f, 0.5f, 19);

    LinearAttributes attrs;
    attrs.add_to = true;   // identity epilogue: either order folds

    nnops::test::XorShift128 rng(20);
    std::vector<float> initial(static_cast<size_t>(M * N));
    rng.fill_float(initial.data(), M * N, -1.0f, 1.0f);

    check_linear<float>(attrs, {x, w, b}, 1e-5f, initial);
}

NNOPS_TEST(linear_residual_pre_activation) {
    // The ResNet order — relu(x·wᵀ + bias + residual) — with an active
    // epilogue. The residual folds into the GEMM, so there is no output-shaped
    // temporary: the product, bias and residual are clamped and activated
    // together. The two orders differ wherever the sum crosses zero.
    const int64_t M = 6, K = 20, N = 9;
    auto [xv, x] = test::make_random_tensor({M, K}, -1.0f, 1.0f, 21);
    auto [wv, w] = test::make_random_tensor({N, K}, -1.0f, 1.0f, 22);
    auto [bv, b] = test::make_random_tensor({N}, -0.5f, 0.5f, 23);

    LinearAttributes attrs;
    attrs.epilogue.type = EpilogueActivateType::Relu;
    attrs.add_to = true;
    attrs.residual_pre_activation = true;

    nnops::test::XorShift128 rng(24);
    std::vector<float> initial(static_cast<size_t>(M * N));
    rng.fill_float(initial.data(), M * N, -1.0f, 1.0f);

    check_linear<float>(attrs, {x, w, b}, 1e-5f, initial);
    // No bias: the first k-block accumulates straight onto the residual.
    check_linear<float>(attrs, {x, w}, 1e-5f, initial);

    attrs.epilogue.type = EpilogueActivateType::None;
    check_linear<float>(attrs, {x, w, b}, 1e-5f, initial);
}

NNOPS_TEST(linear_int8_residual_pre_activation) {
    // The int8 routes fold the residual too: the dequant pass reads the
    // destination's old contents and adds them before its clip, which is the
    // same pre-activation order the fp routes get from accumulating onto C.
    const int64_t M = 5, K = 32, N = 17;
    auto xv = random_s8(M * K, 31);
    auto wv = random_s8(N * K, 32);

    const int64_t xshape[] = {M, K};
    const int64_t wshape[] = {N, K};
    auto x = make_view(xshape, DataType::s8, xv.data(), per_tensor(0.02f, 3));
    auto w = make_view(wshape, DataType::s8, wv.data(), per_tensor(0.01f, -2));

    nnops::test::XorShift128 rng(33);
    std::vector<float> initial(static_cast<size_t>(M * N));
    rng.fill_float(initial.data(), M * N, -1.0f, 1.0f);

    LinearAttributes attrs;
    attrs.output_dtype = DataType::f32;
    attrs.epilogue.type = EpilogueActivateType::Relu;
    attrs.add_to = true;
    attrs.residual_pre_activation = true;
    check_linear<float>(attrs, {x, w}, 1e-4f, initial);

    attrs.epilogue.type = EpilogueActivateType::None;
    check_linear<float>(attrs, {x, w}, 1e-4f, initial);
}

// ---- Quantized: u8|s8 × s8 → fp ----

NNOPS_TEST(linear_u8s8_per_tensor) {
    const int64_t M = 5, K = 32, N = 17;
    auto xv = random_u8(M * K, 21);
    auto wv = random_s8(N * K, 22);

    const int64_t xshape[] = {M, K};
    const int64_t wshape[] = {N, K};
    auto x = make_view(xshape, DataType::u8, xv.data(),
                       per_tensor(0.02f, 128));
    auto w = make_view(wshape, DataType::s8, wv.data(),
                       per_tensor(0.01f, 0));

    auto [bv, b] = test::make_random_tensor({N}, -0.5f, 0.5f, 23);

    LinearAttributes attrs;
    attrs.output_dtype = DataType::f32;
    check_linear<float>(attrs, {x, w, b}, 1e-4f);
    check_linear<float>(attrs, {x, w}, 1e-4f);
}

NNOPS_TEST(linear_s8s8_asymmetric) {
    const int64_t M = 6, K = 40, N = 13;
    auto xv = random_s8(M * K, 24);
    auto wv = random_s8(N * K, 25);

    std::vector<float> xs(static_cast<size_t>(M));
    std::vector<int32_t> xzp(static_cast<size_t>(M));
    std::vector<float> ws(static_cast<size_t>(N));
    std::vector<int32_t> wzp(static_cast<size_t>(N));
    for (int64_t i = 0; i < M; ++i) {
        xs[static_cast<size_t>(i)] = 0.01f + 0.001f * static_cast<float>(i);
        xzp[static_cast<size_t>(i)] = static_cast<int32_t>(i) - 3;
    }
    for (int64_t i = 0; i < N; ++i) {
        ws[static_cast<size_t>(i)] = 0.005f + 0.001f * static_cast<float>(i);
        wzp[static_cast<size_t>(i)] = static_cast<int32_t>(i % 5) - 2;
    }

    const int64_t xshape[] = {M, K};
    const int64_t wshape[] = {N, K};
    auto x = make_view(xshape, DataType::s8, xv.data(),
                       quant_arrays(QuantGranularity::PerToken,
                                    xs.data(), xzp.data(), M));
    auto w = make_view(wshape, DataType::s8, wv.data(),
                       quant_arrays(QuantGranularity::PerChannel,
                                    ws.data(), wzp.data(), N));

    auto [bv, b] = test::make_random_tensor({N}, -0.5f, 0.5f, 27);

    check_linear<float>(LinearAttributes{}, {x, w, b}, 1e-4f);
}

NNOPS_TEST(linear_s8s8_f16_out) {
    const int64_t M = 4, K = 32, N = 11;
    auto xv = random_s8(M * K, 28);
    auto wv = random_s8(N * K, 29);

    const int64_t xshape[] = {M, K};
    const int64_t wshape[] = {N, K};
    auto x = make_view(xshape, DataType::s8, xv.data(),
                       per_tensor(0.02f, 0));
    auto w = make_view(wshape, DataType::s8, wv.data(),
                       per_tensor(0.01f, 0));

    auto [bv, b] = test::make_random_f16_tensor({N}, -0.5f, 0.5f, 30);

    LinearAttributes attrs;
    attrs.output_dtype = DataType::f16;
    check_linear<half>(attrs, {x, w, b}, test::kF16AccumTol);
}

NNOPS_TEST(linear_int8_addto) {
    const int64_t M = 5, K = 24, N = 7;
    auto xv = random_u8(M * K, 31);
    auto wv = random_s8(N * K, 32);

    const int64_t xshape[] = {M, K};
    const int64_t wshape[] = {N, K};
    auto x = make_view(xshape, DataType::u8, xv.data(),
                       per_tensor(0.02f, 128));
    auto w = make_view(wshape, DataType::s8, wv.data(),
                       per_tensor(0.01f, 0));

    LinearAttributes attrs;
    attrs.add_to = true;   // int8 route ignores beta → temporary + combine

    nnops::test::XorShift128 rng(33);
    std::vector<float> initial(static_cast<size_t>(M * N));
    rng.fill_float(initial.data(), M * N, -1.0f, 1.0f);

    check_linear<float>(attrs, {x, w}, 1e-4f, initial);
}

NNOPS_TEST(linear_quant_output_dtype) {
    // The quantized output follows output_dtype, not the u8/s8 operand dtype.
    const TensorDesc desc_arr[] = {
        make_desc({4, 8}, DataType::u8),
        make_desc({6, 8}, DataType::s8),
    };

    auto f32_out = linear_out_desc(LinearAttributes{}, desc_arr);
    NNOPS_EXPECT_EQ(f32_out[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(f32_out[0].dims[0], int64_t(4));
    NNOPS_EXPECT_EQ(f32_out[0].dims[1], int64_t(6));

    LinearAttributes attrs;
    attrs.output_dtype = DataType::f16;
    auto f16_out = linear_out_desc(attrs, desc_arr);
    NNOPS_EXPECT_EQ(f16_out[0].dtype, DataType::f16);

    for (DataType odt : {DataType::s32, DataType::s8, DataType::u8}) {
        LinearAttributes iattrs;
        iattrs.output_dtype = odt;
        NNOPS_EXPECT_EQ(linear_out_desc(iattrs, desc_arr)[0].dtype, odt);
    }
}

NNOPS_TEST(linear_int8_output_matches_ref) {
    // s32/s8/u8 against linear_ref bit for bit: int32 [N] bias, Relu, per-token
    // X, per-channel W, and K spanning several k-blocks.
    for (DataType odt : {DataType::s32, DataType::s8, DataType::u8}) {
        const int64_t M = 5, K = 600, N = 13;
        auto xv = random_s8(M * K, 41);
        auto wv = random_s8(N * K, 42);

        std::vector<float> xs(static_cast<size_t>(M));
        std::vector<int32_t> xzp(static_cast<size_t>(M));
        std::vector<float> ws(static_cast<size_t>(N));
        std::vector<int32_t> wzp(static_cast<size_t>(N));
        for (int64_t i = 0; i < M; ++i) {
            xs[static_cast<size_t>(i)] = 0.01f + 0.001f * static_cast<float>(i);
            xzp[static_cast<size_t>(i)] = static_cast<int32_t>(i % 7) - 3;
        }
        for (int64_t i = 0; i < N; ++i) {
            ws[static_cast<size_t>(i)] = 0.005f + 0.001f * static_cast<float>(i);
            wzp[static_cast<size_t>(i)] = static_cast<int32_t>(i % 5) - 2;
        }

        const int64_t xshape[] = {M, K};
        const int64_t wshape[] = {N, K};
        auto x = make_view(xshape, DataType::s8, xv.data(),
                           quant_arrays(QuantGranularity::PerToken,
                                        xs.data(), xzp.data(), M));
        auto w = make_view(wshape, DataType::s8, wv.data(),
                           quant_arrays(QuantGranularity::PerChannel,
                                        ws.data(), wzp.data(), N));

        std::vector<int32_t> bias_buf(static_cast<size_t>(N));
        nnops::test::XorShift128 rng(43);
        for (auto& b : bias_buf) {
            b = static_cast<int32_t>(rng.next_u64() % 20001) - 10000;
        }
        const int64_t bshape[] = {N};
        TensorView b(bshape, DataType::s32, bias_buf.data());

        LinearAttributes attrs;
        attrs.output_dtype = odt;
        attrs.epilogue.type = EpilogueActivateType::Relu;

        const TensorDesc descs[] = {x.desc(), w.desc()};
        const TensorDesc od = linear_out_desc(attrs, descs)[0];
        NNOPS_EXPECT_EQ(od.dtype, odt);

        // 1024 is a power of two: the requant scale adds no rounding of its own.
        const QuantParams oq = per_tensor(1024.0f, odt == DataType::u8 ? 128 : -7);
        std::vector<uint8_t> got(static_cast<size_t>(od.nbytes()), 0);
        std::vector<uint8_t> want(static_cast<size_t>(od.nbytes()), 0);
        const auto shape = std::span<const int64_t>(od.dims.data(),
                                                    static_cast<size_t>(od.rank));
        TensorView og(shape, odt, got.data(), TensorLayout::Dense, oq);
        TensorView ow(shape, odt, want.data(), TensorLayout::Dense, oq);

        const TensorView ins[] = {x, w, b};
        linear_run(attrs, og, ins);
        nnops::backend::cpu::reference::linear_ref(attrs, ow, ins, {});

        NNOPS_EXPECT_EQ(std::memcmp(got.data(), want.data(), got.size()), 0);
    }
}

// ---- The prepacked weight — linear_prepack_weight_desc / linear_prepack_weight ----

namespace {

struct PrepackShape {
    int64_t M, K, N;
    bool bias, relu;
};

/// Raw weight vs the same weight through the two-step contract; @p bitwise when
/// both take the tiled GEMM, so not a single bit may move.
template <class T>
void check_prepacked_weight(const PrepackShape& c, uint64_t seed,
                            bool bitwise = true)
{
    const DataType dt = std::is_same_v<T, half> ? DataType::f16 : DataType::f32;
    const int64_t ishape[] = {c.M, c.K};
    const int64_t wshape[] = {c.N, c.K};
    const int64_t bshape[] = {c.N};

    auto fill = [](std::vector<T>& v, float lo, float hi, uint64_t s) {
        nnops::test::XorShift128 rng(s);
        for (auto& e : v) {
            const float f = lo + (hi - lo) *
                static_cast<float>(rng.next_u64() % 10001) / 10000.0f;
            if constexpr (std::is_same_v<T, half>) { e = float_to_half(f); }
            else { e = f; }
        }
    };

    std::vector<T> xv(static_cast<size_t>(c.M * c.K));
    std::vector<T> wv(static_cast<size_t>(c.N * c.K));
    std::vector<T> bv(static_cast<size_t>(c.N));
    fill(xv, -1.0f, 1.0f, seed);
    fill(wv, -1.0f, 1.0f, seed + 1);
    fill(bv, -0.5f, 0.5f, seed + 2);

    TensorView x(ishape, dt, xv.data());
    TensorView weight(wshape, dt, wv.data());
    TensorView bias;
    if (c.bias) { bias = TensorView(bshape, dt, bv.data()); }

    LinearAttributes attrs;
    if (c.relu) { attrs.epilogue.type = EpilogueActivateType::Relu; }

    std::vector<TensorView> ins = {x, weight};
    if (c.bias) { ins.push_back(bias); }
    std::vector<TensorDesc> descs;
    for (const auto& t : ins) { descs.push_back(t.desc()); }
    const TensorDesc od = linear_out_desc(attrs, descs)[0];

    std::vector<T> got(static_cast<size_t>(od.numel()));
    std::vector<T> want(static_cast<size_t>(od.numel()));
    const auto oshape = std::span<const int64_t>(od.dims.data(),
                                                 static_cast<size_t>(od.rank));
    TensorView og(oshape, od.dtype, got.data());
    TensorView ow(oshape, od.dtype, want.data());

    NNOPS_EXPECT_EQ(linear_run(attrs, og, ins, {}), Status::ok);

    // ---- two-step contract: query the packed descriptor, allocate, fill
    TensorView q;
    const TensorView wq[] = {weight};
    TensorView oq[] = {q};
    prepack_weight_into(attrs, wq, oq);
    q = oq[0];
    // A query answer carries no storage: rank 2 is what separates it from
    // "this weight has no packed form".
    NNOPS_EXPECT_EQ(q.rank(), int64_t(2));
    NNOPS_EXPECT_EQ(static_cast<int>(q.layout()),
                    static_cast<int>(TensorLayout::PackedB));
    // N leads — the dim shape inference reads — and numel is the buffer a caller sizes.
    NNOPS_EXPECT_EQ(q.shape(0), c.N);
    NNOPS_EXPECT_TRUE(q.desc().numel() >= c.N * c.K);
    NNOPS_EXPECT_EQ(q.data_type(), dt);

    std::vector<T> blob(static_cast<size_t>(q.desc().numel()));
    TensorView packed(q.shape_span(), q.data_type(), blob.data(), q.pitch(),
                      q.layout());
    const TensorView wp[] = {weight};
    TensorView opk[] = {packed};
    prepack_weight_into(attrs, wp, opk);

    std::vector<TensorView> pins = ins;
    pins[1] = packed;
    NNOPS_EXPECT_EQ(linear_run(attrs, ow, pins, {}), Status::ok);

    const float tol = std::is_same_v<T, half> ? test::kF16AccumTol : 1e-5f;
    // A prepacked float blob pins kc at its k segment; when that differs from
    // the raw route's solver-chosen kc the summation order moves, so the two
    // agree to rounding rather than bit for bit.
    nnops::MatMulAttributes ma;
    ma.transpose_b = true;  // Linear's weight is [N, K]
    const nnops::backend::cpu::MatMulPackedB bg =
        nnops::backend::cpu::matmul_packed_b_geom(c.N, c.K, dt);
    const nnops::backend::cpu::MatMulPlan raw_plan =
        nnops::backend::cpu::get_matmul_plan(ma, x.desc(), weight.desc(), 1);
    if (bitwise && (bg.seg == 0 || bg.seg == raw_plan.kc)) {
        NNOPS_EXPECT_TRUE(std::memcmp(got.data(), want.data(),
                                      got.size() * sizeof(T)) == 0);
        return;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        const float e = to_f(want[i]);
        NNOPS_EXPECT_NEAR(to_f(got[i]), e, tol * std::max(1.0f, std::abs(e)));
    }
}

}  // anonymous namespace

NNOPS_TEST(linear_prepacked_weight) {
    // Same reason as matmul_prepacked_b: the bit-exact cases compare the packed
    // and raw weight through one kernel, so SME (a separate engine, and one that
    // declines a prepacked B) is pinned off here.
    const int sme_prev =
        nnops::detail::disable_sme.exchange(1, std::memory_order_relaxed);
    struct SmeRestore {
        int prev;
        ~SmeRestore() { nnops::detail::disable_sme.store(prev, std::memory_order_relaxed); }
    } sme_restore{sme_prev};

    // Shapes for the pack's seams: partial n panel, K not a k-block multiple,
    // N below one panel, deep K.
    struct Row { PrepackShape s; bool bitwise; };
    const Row cases[] = {
        // Both tails; M > 4 and past the small-product threshold, so both arms
        // take the tiled GEMM.
        {{  7,   37,  19, true,  false}, true},
        // One row: the raw weight runs the pack-free kernel — numbers only.
        {{  1,    8,   5, false, false}, false},
        {{ 33,  300,  48, true,  true},  true},   // several k-blocks, Relu
        {{ 64,  256,  96, false, false}, true},   // a layer shape, no bias
        {{  5, 1024,  17, true,  false}, true},   // deep K, narrow N
    };

    const size_t ncases = sizeof(cases) / sizeof(cases[0]);
    for (size_t i = 0; i < ncases; ++i) {
        const uint64_t seed = 700 + 10 * static_cast<uint64_t>(i);
        check_prepacked_weight<float>(cases[i].s, seed, cases[i].bitwise);
        check_prepacked_weight<half>(cases[i].s, seed + 5, cases[i].bitwise);
    }
}

NNOPS_TEST(linear_prepacked_weight_wrong_k) {
    // The blob carries no K, so packing against one K and computing another must
    // be refused rather than read past its panels.
    const int64_t wshape[] = {16, 37};
    auto [wv, weight] = test::make_random_tensor({16, 37}, -1.0f, 1.0f, 41);

    TensorView q;
    const TensorView wq[] = {weight};
    TensorView oq[] = {q};
    prepack_weight_into(LinearAttributes{}, wq, oq);
    q = oq[0];

    std::vector<float> blob(static_cast<size_t>(q.desc().numel()));
    TensorView packed(q.shape_span(), q.data_type(), blob.data(), q.pitch(),
                      q.layout());
    const TensorView wp[] = {weight};
    TensorView opk[] = {packed};
    prepack_weight_into(LinearAttributes{}, wp, opk);

    auto [xv, x] = test::make_random_tensor({4, 32}, -1.0f, 1.0f, 42);  // K = 32, not 37
    const int64_t oshape[] = {4, 16};
    std::vector<float> obuf(static_cast<size_t>(4 * 16));
    TensorView out(oshape, DataType::f32, obuf.data());

    const TensorView ins[] = {x, packed};
    NNOPS_EXPECT_EQ(linear_run(LinearAttributes{}, out, ins, {}),
                    Status::invalid_argument);
}

namespace {

/// s8 weight, packed once vs packed per call, same operands. Both arms take the
/// tiled int8 GEMM — the blob only changes the k-block split, and integer
/// accumulation is exact — so the outputs are bit-identical. @p asym drives a
/// non-zero activation zero point, the case whose output pass still needs Σ_k B
/// and therefore reads the packed panels.
void check_prepacked_s8(int64_t M, int64_t K, int64_t N, bool asym,
                        DataType odt, uint64_t seed)
{
    auto xv = random_s8(M * K, seed);
    auto wv = random_s8(N * K, seed + 1);

    std::vector<float> xs(static_cast<size_t>(M), 0.01f);
    std::vector<int32_t> xzp(static_cast<size_t>(M), 0);
    std::vector<float> ws(static_cast<size_t>(N), 0.005f);
    std::vector<int32_t> wzp(static_cast<size_t>(N), 0);
    QuantParams xq = per_tensor(0.01f, 0);
    QuantParams wq = per_tensor(0.005f, 0);
    if (asym) {
        for (int64_t i = 0; i < M; ++i) {
            xs[static_cast<size_t>(i)] = 0.01f + 0.001f * static_cast<float>(i);
            xzp[static_cast<size_t>(i)] = static_cast<int32_t>(i % 7) - 3;
        }
        for (int64_t i = 0; i < N; ++i) {
            ws[static_cast<size_t>(i)] = 0.005f + 0.001f * static_cast<float>(i);
            wzp[static_cast<size_t>(i)] = static_cast<int32_t>(i % 5) - 2;
        }
        xq = quant_arrays(QuantGranularity::PerToken, xs.data(), xzp.data(), M);
        wq = quant_arrays(QuantGranularity::PerChannel, ws.data(), wzp.data(), N);
    }

    const int64_t xshape[] = {M, K};
    const int64_t wshape[] = {N, K};
    TensorView x = make_view(xshape, DataType::s8, xv.data(), xq);
    TensorView weight = make_view(wshape, DataType::s8, wv.data(), wq);

    LinearAttributes attrs;
    attrs.output_dtype = odt;

    const TensorDesc descs[] = {x.desc(), weight.desc()};
    const TensorDesc od = linear_out_desc(attrs, descs)[0];
    const auto oshape = std::span<const int64_t>(od.dims.data(),
                                                 static_cast<size_t>(od.rank));
    std::vector<std::byte> raw_buf(static_cast<size_t>(od.numel()) *
                                   data_type_size(od.dtype));
    std::vector<std::byte> pk_buf(raw_buf.size());
    TensorView raw(oshape, od.dtype, raw_buf.data());
    TensorView pk(oshape, od.dtype, pk_buf.data());

    const TensorView ins[] = {x, weight};
    NNOPS_EXPECT_EQ(linear_run(attrs, raw, ins, {}), Status::ok);

    // Query, allocate, fill. The blob carries the weight's quantization — the
    // output pass reads the per-channel scales off the view it is handed.
    TensorView q;
    TensorView oq[] = {q};
    const TensorView wq_in[] = {weight};
    prepack_weight_into(attrs, wq_in, oq);
    q = oq[0];
    NNOPS_EXPECT_EQ(q.rank(), int64_t(2));
    // The segmented panels on a non-SME path; the ZA blob when SME is on and
    // the destination is integral.
    NNOPS_EXPECT_TRUE(q.layout() == TensorLayout::PackedB ||
                      q.layout() == TensorLayout::PackedBSme);
    NNOPS_EXPECT_EQ(q.shape(0), N);
    NNOPS_EXPECT_TRUE(q.desc().numel() >= N * K);

    std::vector<int8_t> blob(static_cast<size_t>(q.desc().numel()));
    TensorView packed(q.shape_span(), q.data_type(), blob.data(), q.pitch(),
                      q.layout(), weight.quant_params());
    const TensorView wp[] = {weight};
    TensorView opk[] = {packed};
    prepack_weight_into(attrs, wp, opk);

    const TensorView pins[] = {x, packed};
    NNOPS_EXPECT_EQ(linear_run(attrs, pk, pins, {}), Status::ok);
    NNOPS_EXPECT_TRUE(std::memcmp(raw_buf.data(), pk_buf.data(),
                                  raw_buf.size()) == 0);
}

}  // anonymous namespace

NNOPS_TEST(linear_prepacked_weight_int8) {
    // 33: one short segment. 1031: three k segments (512, 512, 7) — a final
    // segment shorter than a dot group. 512/1024: whole segments. The asym rows
    // are the ones whose output pass needs the B column sums.
    //
    // Each blob layout gets its own arm: SME off keeps the segmented panels
    // (with their per-panel correction block), SME on gives the ZA blob for the
    // integral destinations and the segmented one for the fp outputs.
    const auto run_cases = [] {
        check_prepacked_s8(  7,   33, 19, false, DataType::f32, 900);
        check_prepacked_s8(  6, 1031, 21, false, DataType::f32, 910);
        check_prepacked_s8(  6,   40, 13, true,  DataType::f32, 920);
        check_prepacked_s8(  9, 1024, 17, true,  DataType::f32, 930);
        check_prepacked_s8(  5,  512, 40, false, DataType::s32, 940);
        // One row and two: the narrow-M kernels read the blob too.
        check_prepacked_s8(  1, 4096, 37, false, DataType::f32, 950);
        check_prepacked_s8(  2,  777, 21, true,  DataType::f32, 960);
    };
    struct Restore {
        int prev;
        ~Restore() { nnops::detail::disable_sme.store(prev, std::memory_order_relaxed); }
    };
    const bool sme = nnops::backend::cpu::aarch64::available_sme();
    {
        const Restore r{nnops::detail::disable_sme.exchange(1, std::memory_order_relaxed)};
        run_cases();
    }
    if (sme) {
        const Restore r{nnops::detail::disable_sme.exchange(0, std::memory_order_relaxed)};
        run_cases();
    }
}

NNOPS_TEST(linear_prepacked_weight_quantized_has_no_blob) {
    // Only s8 has a packed form: an s8 blob's panel correction block is the s8
    // activation shift, so a u8 weight (and every other dtype) answers rank 0.
    const int64_t wshape[] = {8, 16};
    std::vector<uint8_t> wv(static_cast<size_t>(8 * 16), 3);
    TensorView weight(wshape, DataType::u8, wv.data());

    TensorDesc q;
    NNOPS_EXPECT_TRUE(
        !is_ok(linear_prepack_weight_desc(LinearAttributes{}, weight, {}, q)));
    NNOPS_EXPECT_EQ(q.rank, int64_t(0));
}

// ---- Q4_1 weights ----------------------------------------------------------

namespace {

/// One [rows, cols] Q4_1 matrix (whole-block row padding) plus its decoded
/// values; d and m are f16-exact, so the decoded values are exact in f32.
struct Q4Weight {
    std::vector<uint8_t> bytes;
    std::vector<float> decoded;
    int64_t rows = 0, cols = 0, blocks = 0;
};

Q4Weight make_q4_weight(int64_t rows, int64_t cols, uint32_t seed, DataType fmt = DataType::q4_1)
{
    Q4Weight w;
    w.rows = rows;
    w.cols = cols;
    w.blocks = (cols + q4_1_block_elems - 1) / q4_1_block_elems;
    const int64_t bb = static_cast<int64_t>(data_type_block_bytes(fmt));
    const int qoff = q4_has_min(fmt) ? 4 : 2;
    w.bytes.assign(static_cast<size_t>(rows * w.blocks * bb), 0);
    w.decoded.assign(static_cast<size_t>(rows * cols), 0.0f);

    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < w.blocks; ++b) {
            uint8_t* blk = w.bytes.data() + static_cast<size_t>((r * w.blocks + b) * bb);
            const float d = 0.125f * static_cast<float>(1 + (seed + r + b) % 8);
            const float m =
                q4_has_min(fmt) ? -0.25f * static_cast<float>((seed + 2 * r + b) % 4) : 0.0f;
            const uint16_t d_bits = backend::cpu::half_to_bits(float_to_half(d));
            const uint16_t m_bits = backend::cpu::half_to_bits(float_to_half(m));
            std::memcpy(blk + 0, &d_bits, 2);
            if (q4_has_min(fmt)) {
                std::memcpy(blk + 2, &m_bits, 2);
            }
            for (int j = 0; j < 16; ++j) {
                const int q0 = static_cast<int>((seed + r * 13 + b * 7 + j * 5) & 0x0F);
                const int q1 = static_cast<int>((seed + r * 7 + b * 11 + j * 3) & 0x0F);
                blk[qoff + j] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
            const int64_t base = r * cols + b * q4_1_block_elems;
            const int n =
                static_cast<int>(std::min<int64_t>(q4_1_block_elems, cols - b * q4_1_block_elems));
            for (int j = 0; j < n; ++j) {
                const int q = (j < 16) ? (blk[qoff + j] & 0x0F) : (blk[qoff + j - 16] >> 4);
                const float qv =
                    q4_has_min(fmt) ? static_cast<float>(q) : static_cast<float>(q - 8);
                w.decoded[static_cast<size_t>(base + j)] =
                    half_to_float(float_to_half(d)) * qv +
                    (q4_has_min(fmt) ? half_to_float(float_to_half(m)) : 0.0f);
            }
        }
    }
    return w;
}

template <class T> T from_f32(float f)
{
    if constexpr (std::is_same_v<T, half>) {
        return float_to_half(f);
    } else if constexpr (std::is_same_v<T, bfloat16>) {
        return float_to_bfloat16(f);
    } else {
        return f;
    }
}

/// The bf16 q4_1 pack narrows each decoded weight once; the reference does the
/// same so the comparison is against the operand the GEMM actually reads.
/// (f32/f16 keep the historical f32-decoded reference.)
template <class T> float q4_weight_value(float decoded)
{
    if constexpr (std::is_same_v<T, bfloat16>) {
        return bfloat16_to_float(float_to_bfloat16(decoded));
    } else {
        return decoded;
    }
}

/// Linear with a q4_1 weight against C = A × Wᵀ from the decoded values, then
/// the bias, the pre-activation residual and the activation.
template <class T>
void check_linear_q4(int64_t M, int64_t K, int64_t N, bool with_bias, EpilogueActivateType act,
                     float tol, uint32_t seed, bool pre_act = false, DataType fmt = DataType::q4_1)
{
    Q4Weight w = make_q4_weight(N, K, seed, fmt);

    std::vector<T> a_buf(static_cast<size_t>(M * K));
    nnops::test::XorShift128 rng(seed + 1);
    for (auto& v : a_buf) {
        v = from_f32<T>(rng.next_float(-1.0f, 1.0f));
    }
    std::vector<T> b_buf(static_cast<size_t>(N));
    for (auto& v : b_buf) {
        v = from_f32<T>(rng.next_float(-0.5f, 0.5f));
    }

    const int64_t ashape[] = {M, K};
    const int64_t wshape[] = {N, K};
    const int64_t bshape[] = {N};
    constexpr DataType fp_dt = std::is_same_v<T, half>     ? DataType::f16 :
                               std::is_same_v<T, bfloat16> ? DataType::bf16 :
                                                             DataType::f32;
    TensorView a(ashape, fp_dt, a_buf.data());
    TensorView wv(wshape, fmt, w.bytes.data());
    TensorView bv(bshape, fp_dt, b_buf.data());

    LinearAttributes attrs;
    attrs.epilogue.type = act;
    attrs.add_to = pre_act;
    attrs.residual_pre_activation = pre_act;

    std::vector<TensorDesc> descs = {a.desc(), wv.desc()};
    if (with_bias) { descs.push_back(bv.desc()); }
    const TensorDesc od = linear_out_desc(attrs, descs)[0];
    NNOPS_EXPECT_EQ(od.dtype, a.data_type());
    NNOPS_EXPECT_EQ(od.dims[0], M);
    NNOPS_EXPECT_EQ(od.dims[1], N);

    std::vector<T> out(static_cast<size_t>(M * N), T{});
    if (pre_act) {
        nnops::test::XorShift128 irng(seed + 2);
        for (auto& v : out) { v = from_f32<T>(irng.next_float(-1.0f, 1.0f)); }
    }
    const std::vector<T> resid = out;   // compute() overwrites the residual
    TensorView ov(std::span<const int64_t>(od.dims.data(),
                                           static_cast<size_t>(od.rank)),
                  od.dtype, out.data());
    const std::vector<TensorView> ins = with_bias
        ? std::vector<TensorView>{a, wv, bv} : std::vector<TensorView>{a, wv};
    NNOPS_EXPECT_EQ(linear_run(attrs, ov, ins), Status::ok);

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                acc += to_f(a_buf[static_cast<size_t>(m * K + k)]) *
                       q4_weight_value<T>(w.decoded[static_cast<size_t>(n * K + k)]);
            }
            if (with_bias) { acc += to_f(b_buf[static_cast<size_t>(n)]); }
            if (pre_act) {
                acc += to_f(resid[static_cast<size_t>(m * N + n)]);
            }
            if (act == EpilogueActivateType::Relu6) {
                acc = std::min(std::max(acc, 0.0f), 6.0f);
            } else if (act == EpilogueActivateType::Relu) {
                acc = std::max(acc, 0.0f);
            }
            const size_t i = static_cast<size_t>(m * N + n);
            NNOPS_EXPECT_NEAR(to_f(out[i]), acc, tol * std::max(1.0f, std::abs(acc)));
        }
    }
}

}  // anonymous namespace

NNOPS_TEST(linear_q4_1_weight) {
    const float tol = 2e-4f;
    // M = 1 is the decode shape and the fused kernel's home; 17 is past the f32
    // dot kernel's M limit (16), so it sweeps the packed plan instead. K = 70 and
    // N = 37 are off the 32-value block and the 16-wide panel.
    check_linear_q4<float>(1, 70, 37, false, EpilogueActivateType::None, tol, 31);
    check_linear_q4<float>(1, 70, 37, true, EpilogueActivateType::None, tol, 32);
    check_linear_q4<float>(17, 70, 37, true, EpilogueActivateType::Relu, tol, 33);
    check_linear_q4<float>(5, 33, 18, true, EpilogueActivateType::Relu6, tol, 34);
    check_linear_q4<float>(64, 96, 44, false, EpilogueActivateType::None, tol, 35);
    // The pre-activation residual rides beta through both block routes too:
    // M=1 is the fused kernel, 17 the packed plan.
    check_linear_q4<float>(1, 70, 37, true, EpilogueActivateType::Relu, tol, 36, true);
    check_linear_q4<float>(17, 70, 37, true, EpilogueActivateType::Relu, tol, 37, true);
}

/// Q4_0 differs from Q4_1 only in the decode (d·(q − 8), no min); the same
/// fused/packed/SME route ladder applies.
NNOPS_TEST(linear_q4_0_weight)
{
    const float tol = 2e-4f;
    check_linear_q4<float>(1, 70, 37, false, EpilogueActivateType::None, tol, 31, false,
                           DataType::q4_0);
    check_linear_q4<float>(17, 70, 37, true, EpilogueActivateType::Relu, tol, 33, false,
                           DataType::q4_0);
    check_linear_q4<float>(5, 33, 18, true, EpilogueActivateType::Relu6, tol, 34, false,
                           DataType::q4_0);
    check_linear_q4<float>(64, 96, 44, false, EpilogueActivateType::None, tol, 35, false,
                           DataType::q4_0);
    check_linear_q4<float>(17, 70, 37, true, EpilogueActivateType::Relu, tol, 37, true,
                           DataType::q4_0);
    check_linear_q4<half>(64, 96, 44, false, EpilogueActivateType::None, test::kF16AccumTol, 45,
                          false, DataType::q4_0);
}

NNOPS_TEST(linear_q4_1_weight_f16)
{
    // f16 activations are the w4a16 decode case: the weight decodes into f32
    // registers and the output round-trips through f16 once.
    const float tol = test::kF16AccumTol;
    check_linear_q4<half>(1, 71, 33, false, EpilogueActivateType::None, tol, 41);
    check_linear_q4<half>(32, 71, 33, true, EpilogueActivateType::None, tol, 42);
    check_linear_q4<half>(33, 71, 33, true, EpilogueActivateType::Relu6, tol, 43);
    check_linear_q4<half>(8, 37, 70, true, EpilogueActivateType::None, tol, 44);
}

#if defined(NNOPS_ARCH_AARCH64)
NNOPS_TEST(linear_q4_1_weight_bf16) {
    // The aarch64 bf16 route: the Q4_1 weight decodes into the BFMMLA operand
    // layout, so the same w4a16 shapes are checked against the narrowed decode.
    const float tol = test::kBF16AccumTol;
    check_linear_q4<bfloat16>(1, 71, 33, false, EpilogueActivateType::None, tol, 61);
    check_linear_q4<bfloat16>(32, 71, 33, true, EpilogueActivateType::None, tol, 62);
    check_linear_q4<bfloat16>(33, 71, 33, true, EpilogueActivateType::Relu6, tol, 63);
    check_linear_q4<bfloat16>(8, 37, 70, true, EpilogueActivateType::None, tol, 64);
    // The pre-activation residual rides the same fold as the fp routes.
    check_linear_q4<bfloat16>(17, 70, 37, true, EpilogueActivateType::Relu, tol, 65,
                              /*pre_act=*/true);
}
#endif

NNOPS_TEST(linear_q4_1_rank1_and_batch) {
    // A rank-1 X rides the same buffers as one row; a batched X takes MatMul's
    // per-batch offset over the same weight.
    const int64_t K = 40, N = 9;
    Q4Weight w = make_q4_weight(N, K, 51);
    const int64_t wshape[] = {N, K};
    TensorView wv(wshape, DataType::q4_1, w.bytes.data());

    std::vector<float> x(static_cast<size_t>(K));
    nnops::test::XorShift128 rng(52);
    rng.fill_float(x.data(), K, -1.0f, 1.0f);

    const int64_t xshape[] = {K};
    const int64_t oshape[] = {N};
    TensorView xv(xshape, DataType::f32, x.data());
    std::vector<float> out(static_cast<size_t>(N), 0.0f);
    TensorView ov(oshape, DataType::f32, out.data());

    const TensorView in_a[] = {xv, wv};
    NNOPS_EXPECT_EQ(linear_run(LinearAttributes{}, ov, in_a), Status::ok);
    for (int64_t n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            acc += x[static_cast<size_t>(k)] * w.decoded[static_cast<size_t>(n * K + k)];
        }
        NNOPS_EXPECT_NEAR(out[static_cast<size_t>(n)], acc, 2e-4f * std::max(1.0f, std::abs(acc)));
    }

    const int64_t B = 3;
    std::vector<float> xb(static_cast<size_t>(B * K));
    for (auto& v : xb) { v = rng.next_float(-1.0f, 1.0f); }
    const int64_t xbshape[] = {B, K};
    const int64_t obshape[] = {B, N};
    TensorView xbv(xbshape, DataType::f32, xb.data());
    std::vector<float> outb(static_cast<size_t>(B * N), 0.0f);
    TensorView obv(obshape, DataType::f32, outb.data());

    const TensorView in_b[] = {xbv, wv};
    NNOPS_EXPECT_EQ(linear_run(LinearAttributes{}, obv, in_b), Status::ok);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                acc += xb[static_cast<size_t>(b * K + k)] *
                       w.decoded[static_cast<size_t>(n * K + k)];
            }
            NNOPS_EXPECT_NEAR(outb[static_cast<size_t>(b * N + n)], acc,
                              2e-4f * std::max(1.0f, std::abs(acc)));
        }
    }
}

NNOPS_TEST(linear_q4_1_has_packed_blob) {
    // A q4_1 weight prepacks into the compact decode blob (N%8 == 0, K%32 == 0):
    // the same nibble-transposed blob the MatMul prepack produces, which the
    // single-row decode kernel reads in place. At M = 1 the packed call takes
    // the w4a8 route while the raw weight stays on the fused decode-to-f32
    // route, so the two agree only to the activation quantization.
    Q4Weight w = make_q4_weight(8, 64, 61);
    const int64_t wshape[] = {8, 64};
    TensorView wv(wshape, DataType::q4_1, w.bytes.data());

    TensorDesc q;
    NNOPS_EXPECT_TRUE(
        is_ok(linear_prepack_weight_desc(LinearAttributes{}, wv, {}, q)));
    NNOPS_EXPECT_EQ(q.rank, int64_t(2));
    NNOPS_EXPECT_TRUE(q.layout == TensorLayout::PackedB);
    NNOPS_EXPECT_EQ(q.dims[0], int64_t(8));
    NNOPS_EXPECT_EQ(q.dims[1], int64_t(64));
    NNOPS_EXPECT_EQ(q.dtype, DataType::q4_1);

    std::vector<uint8_t> blob(static_cast<size_t>(q.nbytes()) + 64);
    const int64_t pshape[] = {8, 64};
    TensorView pv(pshape, DataType::q4_1, blob.data(), TensorLayout::PackedB);
    NNOPS_EXPECT_TRUE(is_ok(linear_prepack_weight(LinearAttributes{}, wv, pv, {})));

    const int64_t K = 64, N = 8;
    std::vector<float> x(static_cast<size_t>(K));
    nnops::test::XorShift128 rng(62);
    rng.fill_float(x.data(), K, -1.0f, 1.0f);
    const int64_t xshape[] = {K};
    const int64_t oshape[] = {N};
    TensorView xv(xshape, DataType::f32, x.data());
    std::vector<float> raw_out(static_cast<size_t>(N), 0.0f);
    std::vector<float> pk_out(static_cast<size_t>(N), 0.0f);
    TensorView rov(oshape, DataType::f32, raw_out.data());
    TensorView po(oshape, DataType::f32, pk_out.data());
    const TensorView in_raw[] = {xv, wv};
    const TensorView in_pk[] = {xv, pv};
    NNOPS_EXPECT_TRUE(is_ok(linear_run(LinearAttributes{}, rov, in_raw)));
    NNOPS_EXPECT_TRUE(is_ok(linear_run(LinearAttributes{}, po, in_pk)));
    // The packed blob's M = 1 route is the w4a8 decode (activation quantized to
    // q8 per 32-block), while the raw weight at K = 64 stays on the fused
    // decode-to-f32 route, so the two differ by that activation quantization
    // (measured ~0.6% here); the bound is the q8 error scaled to the output.
    for (int64_t n = 0; n < N; ++n) {
        const float r = raw_out[static_cast<size_t>(n)];
        NNOPS_EXPECT_NEAR(pk_out[static_cast<size_t>(n)], r, 2e-2f * std::max(1.0f, std::abs(r)));
    }
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_linear {

using namespace nnops;

namespace {

/// The fixed-arity Linear call in the shape cpu_run_fn/cuda_run_fn take.
auto linear_call(const LinearAttributes& attrs)
{
    return [attrs](TensorView& o, std::span<const TensorView> i,
                   const ComputeContext& c) {
        return linear(attrs, o, i[0], i[1], i.size() > 2 ? i[2] : TensorView{}, c);
    };
}

/// A single-output span call as the fixed-arity one.
Status linear_compute(const LinearAttributes& attrs, std::span<TensorView> o,
                      std::span<const TensorView> i, const ComputeContext& c)
{
    return linear(attrs, o[0], i[0], i[1], i.size() > 2 ? i[2] : TensorView{}, c);
}

}  // namespace
using namespace nnops::test;

namespace {

struct LinearCase {
    std::vector<int64_t> x_shape;
    int64_t n = 0;          // output features
    DataType dtype = DataType::f32;
    bool use_bias = false;
    bool add_to = false;
    bool padded = true;
    Epilogue epilogue{};
};

void run_case(const LinearCase& c, const char* what)
{
    LinearAttributes attrs;
    attrs.epilogue = c.epilogue;
    attrs.add_to = c.add_to;
    attrs.output_dtype = c.dtype;

    const int64_t k = c.x_shape.back();
    HostTensor x = make_host_random(c.x_shape, c.dtype, c.padded, 11);
    HostTensor w = make_host_random(std::vector<int64_t>{c.n, k}, c.dtype, false, 13);
    HostTensor bias;
    if (c.use_bias) { bias = make_host_random(std::vector<int64_t>{c.n}, c.dtype, false, 19, -0.25f, 0.25f); }

    std::vector<TensorDesc> descs = {x.view.desc(), w.view.desc()};
    if (c.use_bias) { descs.push_back(bias.view.desc()); }

    const std::vector<TensorDesc> outs = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return linear_output_desc(at, d, o); }, descs);
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();

    const auto seed = [&](uint64_t s) {
        return c.add_to ? make_host_random(od.dims, od.dtype, c.padded, s, 0.0f, 0.5f)
                        : make_host_zeroed(od.dims, od.dtype, c.padded);
    };
    HostTensor out_ref = seed(37);
    HostTensor out_dev = seed(37);

    std::vector<TensorView> cpu_ins = {x.view, w.view};
    if (c.use_bias) { cpu_ins.push_back(bias.view); }
    cpu_run_fn(linear_call(attrs), out_ref.view, cpu_ins);

    DeviceTensor dx = to_device(x);
    DeviceTensor dw = to_device(w);
    DeviceTensor dbias;
    std::vector<TensorView> dev_ins = {dx.view, dw.view};
    if (c.use_bias) {
        dbias = to_device(bias);
        dev_ins.push_back(dbias.view);
    }
    DeviceTensor dout = alloc_like(out_dev.view, out_dev);
    cuda_run_fn(linear_call(attrs), dout.view, dev_ins);
    from_device(dout, out_dev);

    const float tol = c.dtype == DataType::f16 ? kF16AccumTol : 1e-4f;
    expect_same(out_dev, out_ref, tol, c.dtype == DataType::f16 ? 2e-2f : 1e-4f, what);
}

/// w4a16 Linear against an exact decoded host reference: an f16 activation, a
/// block-packed weight decoded to f32 and accumulated in f32, and the same
/// epilogue/residual ordering the dense path uses. (The CPU q4 route quantizes
/// the activation to q8 for K >= 256, so it is not an exact oracle here.)
void run_q4_case(const std::vector<int64_t>& xshape, int64_t n, DataType fmt, bool bias,
                 bool add_to, Epilogue ep, bool padded, const char* what)
{
    LinearAttributes attrs;
    attrs.epilogue = ep;
    attrs.add_to = add_to;
    attrs.output_dtype = DataType::f16;

    const int64_t k = xshape.back();
    HostTensor x = make_host_random(xshape, DataType::f16, padded, 41);
    HostTensor w = make_host_q4(std::vector<int64_t>{n, k}, fmt, 43);
    HostTensor b;
    if (bias) {
        b = make_host_random(std::vector<int64_t>{n}, DataType::f16, false, 47, -0.25f, 0.25f);
    }

    std::vector<TensorDesc> descs = {x.view.desc(), w.view.desc()};
    if (bias) {
        descs.push_back(b.view.desc());
    }

    const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return linear_output_desc(at, d, o); }, descs).front();

    const auto seed = [&](uint64_t s) {
        return add_to ? make_host_random(od.dims, od.dtype, false, s, 0.0f, 0.5f) :
                        make_host_zeroed(od.dims, od.dtype, false);
    };
    HostTensor out_ref = seed(53);
    HostTensor out_dev = seed(53);

    q4_exact_linear(attrs, out_ref.view, x.view, w, bias ? &b : nullptr);

    DeviceTensor dx = to_device(x);
    DeviceTensor dw = to_device(w);
    DeviceTensor db;
    std::vector<TensorView> dev_ins = {dx.view, dw.view};
    if (bias) {
        db = to_device(b);
        dev_ins.push_back(db.view);
    }
    DeviceTensor dout = alloc_like(out_dev.view, out_dev);
    cuda_run_fn(linear_call(attrs), dout.view, dev_ins);
    from_device(dout, out_dev);

    expect_same(out_dev, out_ref, kF16AccumTol, 2e-2f, what);
}

}  // namespace

NNOPS_TEST(cuda_linear_2d) {
    for (int64_t m : {1, 7, 64, 65, 200}) {
        LinearCase c;
        c.x_shape = {m, 96};
        c.n = 64;
        c.use_bias = true;
        run_case(c, "cuda_linear_2d");
    }
}

NNOPS_TEST(cuda_linear_ragged_k) {
    for (int64_t k : {1, 7, 16, 17, 63, 64, 65, 130}) {
        LinearCase c;
        c.x_shape = {33, k};
        c.n = 40;
        run_case(c, "cuda_linear_ragged_k");
    }
}

NNOPS_TEST(cuda_linear_f16) {
    LinearCase c;
    c.x_shape = {65, 96};
    c.n = 63;
    c.dtype = DataType::f16;
    c.use_bias = true;
    run_case(c, "cuda_linear_f16");
}

NNOPS_TEST(cuda_linear_batched) {
    {
        LinearCase c;
        c.x_shape = {2, 3, 40};
        c.n = 33;
        c.use_bias = true;
        run_case(c, "cuda_linear_batched");
    }
    {
        LinearCase c;
        c.x_shape = {4, 2, 5, 48};
        c.n = 17;
        run_case(c, "cuda_linear_batched");
    }
}

NNOPS_TEST(cuda_linear_add_to) {
    // add_to is post-activation here, so the activation must be non-identity for
    // the ordering to be observable.
    Epilogue ep;
    ep.type = EpilogueActivateType::Relu;

    LinearCase c;
    c.x_shape = {37, 65};
    c.n = 43;
    c.use_bias = true;
    c.add_to = true;
    c.epilogue = ep;
    run_case(c, "cuda_linear_add_to");

    LinearCase d;
    d.x_shape = {37, 65};
    d.n = 43;
    d.add_to = true;
    run_case(d, "cuda_linear_add_to");
}

NNOPS_TEST(cuda_linear_splitk_residual) {
    // A small M against a long K is what the split-K launcher cuts, and add_to
    // is the term the reduce pass has to apply itself: the residual is added
    // after the activation, once, on the summed planes.
    Epilogue ep;
    ep.type = EpilogueActivateType::Gelu;

    LinearCase c;
    c.x_shape = {8, 4096};
    c.n = 256;
    c.use_bias = true;
    c.add_to = true;
    c.epilogue = ep;
    run_case(c, "cuda_linear_splitk_residual");

    LinearCase f;
    f.x_shape = {1, 2048};
    f.n = 128;
    f.dtype = DataType::f16;
    f.add_to = true;
    f.epilogue = ep;
    run_case(f, "cuda_linear_splitk_residual");
}

NNOPS_TEST(cuda_linear_dense_strides) {
    LinearCase c;
    c.x_shape = {37, 65};
    c.n = 43;
    c.use_bias = true;
    c.padded = false;
    run_case(c, "cuda_linear_dense_strides");
}

NNOPS_TEST(cuda_linear_i8) {
    // u8|s8 activation × s8 weight, both via the shared integer GEMM: an x
    // [.., M, K] against a [N, K] weight. Integer destinations compare byte for
    // byte against the CPU; the dequantizing one uses the fp tolerance.
    const auto run = [](const std::vector<int64_t>& xshape, int64_t N, DataType adt,
                        DataType odt, bool per_token, bool per_channel,
                        bool bias, uint64_t seed) {
        const int64_t M = xshape[xshape.size() - 2];
        const int64_t K = xshape.back();
        int64_t xn = 1;
        for (auto d : xshape) { xn *= d; }
        test::XorShift128 rng(seed);

        std::vector<uint8_t> x(static_cast<size_t>(xn));
        for (auto& e : x) { e = static_cast<uint8_t>(rng.next_u64() & 0xFFu); }
        std::vector<int8_t> w(static_cast<size_t>(N * K));
        for (auto& e : w) {
            e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127);
        }

        std::vector<float> x_s(static_cast<size_t>(M));
        std::vector<int32_t> x_zp(static_cast<size_t>(M));
        std::vector<float> w_s(static_cast<size_t>(N));
        std::vector<int32_t> w_zp(static_cast<size_t>(N));
        for (int64_t i = 0; i < M; ++i) {
            x_s[static_cast<size_t>(i)] = 0.01f + 0.003f * float(i % 6);
            x_zp[static_cast<size_t>(i)] = int32_t(i % 7) - 3;
        }
        for (int64_t i = 0; i < N; ++i) {
            w_s[static_cast<size_t>(i)] = 0.005f + 0.001f * float(i % 4);
            w_zp[static_cast<size_t>(i)] = int32_t(i % 5) - 2;
        }

        QuantParams qx;
        qx.scale = 0.01f;
        qx.zero_point = adt == DataType::u8 ? 128 : -4;
        if (per_token) {
            qx.granularity = QuantGranularity::PerToken;
            qx.scale_data = x_s.data();
            qx.zero_point_data = x_zp.data();
            qx.num_scales = M;
        }
        QuantParams qw;
        qw.scale = 0.005f;
        qw.zero_point = 2;
        if (per_channel) {
            qw.granularity = QuantGranularity::PerChannel;
            qw.scale_data = w_s.data();
            qw.zero_point_data = w_zp.data();
            qw.num_scales = N;
        }
        QuantParams qc;
        qc.scale = 0.02f;
        qc.zero_point = odt == DataType::u8 ? 100 : 0;

        const bool int_out = odt == DataType::s32 || odt == DataType::s8 ||
                             odt == DataType::u8;
        const DataType bdt = int_out ? DataType::s32 : odt;
        std::vector<uint8_t> bias_bytes;
        if (bias) {
            bias_bytes.resize(static_cast<size_t>(N) * size_t(data_type_size(bdt)));
            for (int64_t i = 0; i < N; ++i) {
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

        LinearAttributes attrs;
        attrs.output_dtype = odt;
        const auto view = [](const std::vector<int64_t>& sh, DataType dt,
                             void* d, const QuantParams& qp = {}) {
            return TensorView(std::span<const int64_t>(sh.data(), sh.size()), dt,
                              d, TensorLayout::Dense, qp);
        };

        TensorView xv = view(xshape, adt, x.data(), qx);
        TensorView wv = view({N, K}, DataType::s8, w.data(), qw);
        TensorView biasv;
        std::vector<TensorView> ins = {xv, wv};
        std::vector<TensorDesc> descs = {xv.desc(), wv.desc()};
        if (bias) {
            biasv = view({N}, bdt, bias_bytes.data());
            ins.push_back(biasv);
            descs.push_back(biasv.desc());
        }

        const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return linear_output_desc(at, d, o); }, descs).front();
        const std::vector<int64_t> odims(od.dims.begin(), od.dims.begin() + od.rank);
        int64_t on = 1;
        for (auto d : odims) { on *= d; }
        const size_t obytes = static_cast<size_t>(on) *
                              size_t(data_type_size(od.dtype));
        std::vector<uint8_t> out_cpu(obytes, 0);
        std::vector<uint8_t> out_dev(obytes, 0);
        TensorView cv = view(odims, od.dtype, out_cpu.data(), qc);
        cpu_run_fn(linear_call(attrs), cv, ins);

        CudaBuffer dx(x.size()), dw(w.size());
        dx.upload(x.data(), x.size());
        dw.upload(w.data(), w.size());
        TensorView dxv = view(xshape, adt, dx.data(), qx);
        TensorView dwv = view({N, K}, DataType::s8, dw.data(), qw);
        CudaBuffer dbias;
        std::vector<TensorView> dins = {dxv, dwv};
        if (bias) {
            dbias = CudaBuffer(bias_bytes.size());
            dbias.upload(bias_bytes.data(), bias_bytes.size());
            dins.push_back(view({N}, bdt, dbias.data()));
        }
        CudaBuffer dout(obytes);
        dout.zero();
        TensorView dcv = view(odims, od.dtype, dout.data(), qc);
        cuda_run_fn(linear_call(attrs), dcv, dins);
        dout.download(out_dev.data(), obytes);

        if (int_out) {
            NNOPS_EXPECT_TRUE(std::memcmp(out_cpu.data(), out_dev.data(),
                                          obytes) == 0);
            return;
        }
        const size_t n = obytes / size_t(data_type_size(od.dtype));
        for (size_t i = 0; i < n; ++i) {
            float a = 0.0f, b = 0.0f;
            if (od.dtype == DataType::f16) {
                a = nnops::backend::cpu::half_to_float(
                    reinterpret_cast<const nnops::backend::cpu::half*>(
                        out_dev.data())[i]);
                b = nnops::backend::cpu::half_to_float(
                    reinterpret_cast<const nnops::backend::cpu::half*>(
                        out_cpu.data())[i]);
            } else {
                a = reinterpret_cast<const float*>(out_dev.data())[i];
                b = reinterpret_cast<const float*>(out_cpu.data())[i];
            }
            NNOPS_EXPECT_TRUE(std::fabs(a - b) <= 1e-4f * std::max(1.0f, std::fabs(b)));
        }
    };

    // Every (activation, destination) pair the integer route resolves.
    const DataType adts[] = {DataType::u8, DataType::s8};
    const DataType odts[] = {DataType::s32, DataType::s8, DataType::u8,
                             DataType::f32, DataType::f16};
    uint64_t seed = 61;
    for (DataType adt : adts) {
        for (DataType odt : odts) {
            run({33, 65}, 43, adt, odt, true, true, true, seed++);
            run({3, 8, 40}, 17, adt, odt, false, true, true, seed++);
        }
    }
}

NNOPS_TEST(cuda_linear_rejects_rank_above_six) {
    // Linear shares MatMul's batch front end, so it carries four batch axes and
    // refuses a rank-seven activation at validate time.
    const int64_t xshape[] = {2, 1, 1, 1, 1, 4, 8};
    const int64_t wshape[] = {3, 8};
    std::vector<float> x(2 * 4 * 8, 1.0f);
    std::vector<float> w(3 * 8, 1.0f);
    TensorView xv(xshape, DataType::f32, x.data());
    TensorView wv(wshape, DataType::f32, w.data());
    const int64_t cshape[] = {2, 1, 1, 1, 1, 4, 3};
    std::vector<float> out(2 * 4 * 3, 0.0f);
    TensorView cv(cshape, DataType::f32, out.data());

    const TensorView ins[] = {xv, wv};
    NNOPS_EXPECT_EQ(linear_compute(LinearAttributes{}, {&cv, 1}, ins, cuda_context()),
                    Status::unsupported);
}

NNOPS_TEST(cuda_linear_batched_add_to) {
    // `add_to` means "fold this slice's old output in", so the residual has to
    // carry the same batch offset C does. Reading it un-offset left every slice
    // folding batch 0's -- right only for a batch of one, which is what the
    // 2-D cases above are.
    Epilogue ep;
    ep.type = EpilogueActivateType::Relu;
    for (DataType dt : {DataType::f32, DataType::f16}) {
        LinearCase c;
        c.x_shape = {2, 37, 65};
        c.n = 43;
        c.dtype = dt;
        c.add_to = true;
        c.epilogue = ep;
        run_case(c, dt == DataType::f16 ? "linear batched add_to f16"
                                        : "linear batched add_to f32");
    }
}

NNOPS_TEST(cuda_linear_q4) {
    // w4a16: the weight is a llama.cpp block stream, the activation f16. The
    // oracle is the exact decoded host reference (the CPU q4 route quantizes
    // the activation to q8 for K >= 256, so it is not an exact oracle here);
    // the shapes walk the decode's edges — one row (a decode GEMM), a whole
    // tile, a k that ends mid-block, a pitched activation, and both
    // destinations (plain and add_to, whose residual lands after the
    // activation).
    Epilogue relu;
    relu.type = EpilogueActivateType::Relu;

    for (DataType fmt : {DataType::q4_0, DataType::q4_1, DataType::q8_0}) {
        run_q4_case({1, 96}, 64, fmt, true, false, Epilogue{}, false, "cuda_linear_q4 one row");
        run_q4_case({7, 65}, 43, fmt, false, false, Epilogue{}, true, "cuda_linear_q4 k tail");
        run_q4_case({64, 128}, 96, fmt, true, false, Epilogue{}, false, "cuda_linear_q4 tile");
        run_q4_case({65, 17}, 33, fmt, true, true, relu, false,
                    "cuda_linear_q4 partial block add_to");
        run_q4_case({2, 37, 65}, 33, fmt, true, false, Epilogue{}, false,
                    "cuda_linear_q4 batched");
        // The narrow-m loop: one, four and sixteen live rows, k deep enough
        // for its split. The decode runs in registers there, not through a
        // panel.
        run_q4_case({1, 2048}, 96, fmt, true, false, Epilogue{}, false,
                    "cuda_linear_q4 narrow gemv");
        run_q4_case({3, 1024}, 64, fmt, false, false, Epilogue{}, false,
                    "cuda_linear_q4 narrow four rows");
        run_q4_case({4, 2048}, 128, fmt, true, true, relu, false,
                    "cuda_linear_q4 narrow four rows add_to");
    }
}

NNOPS_TEST(cuda_linear_q4_bf16) {
    // The same block stream with bf16 activations. The CPU has no bf16 block
    // route on x86, so the reference decodes the blocks itself — rounding each
    // weight value to bf16 exactly as the panel fill does — and accumulates in
    // f32, which is the kernel's own arithmetic order-independent sum.
    using nnops::backend::cpu::bfloat16;
    using nnops::backend::cpu::bfloat16_to_float;
    using nnops::backend::cpu::float_to_bfloat16;
    const int64_t M = 37, N = 43, K = 65;
    const int64_t blocks = (K + q4_block_elems - 1) / q4_block_elems;
    const size_t bb = data_type_block_bytes(DataType::q4_1);

    HostTensor x = make_host_random(std::vector<int64_t>{M, K}, DataType::bf16, false, 101);
    HostTensor w = make_host_q4(std::vector<int64_t>{N, K}, DataType::q4_1, 103);

    LinearAttributes attrs;
    attrs.output_dtype = DataType::bf16;
    HostTensor out = make_host_zeroed(std::vector<int64_t>{M, N}, DataType::bf16, false);

    DeviceTensor dx = to_device(x);
    DeviceTensor dw = to_device(w);
    DeviceTensor dout = alloc_like(out.view, out);
    const TensorView ins[] = {dx.view, dw.view};
    cuda_run_fn(linear_call(attrs), dout.view, ins);
    from_device(dout, out);

    const auto* xp = reinterpret_cast<const bfloat16*>(x.bytes.data());
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(w.bytes.data());
    const auto* cp = reinterpret_cast<const bfloat16*>(out.bytes.data());
    float worst = 0.0f;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            float bv[q4_block_elems];
            for (int64_t blk = 0; blk < blocks; ++blk) {
                q4_unpack_block(bp + (n * blocks + blk) * bb, bv, DataType::q4_1);
                for (int j = 0; j < q4_block_elems; ++j) {
                    const int64_t k = blk * q4_block_elems + j;
                    if (k >= K) {
                        break;
                    }
                    const float wv = bfloat16_to_float(float_to_bfloat16(bv[j]));
                    acc += bfloat16_to_float(xp[m * K + k]) * wv;
                }
            }
            const float got = bfloat16_to_float(cp[m * N + n]);
            worst = std::max(worst, std::fabs(got - acc) / std::max(1.0f, std::fabs(acc)));
        }
    }
    NNOPS_EXPECT_TRUE(worst <= 2e-2f);
}

// ============================================================
// The gated form (SwiGLU / GeGLU)
// ============================================================

struct GatedCase {
    std::vector<int64_t> x_shape;
    int64_t n = 0;          // output features; the weight is [2n, k]
    DataType dtype = DataType::f32;
    bool use_bias = false;
    bool add_to = false;
    bool padded = true;
    Epilogue epilogue{};
    EpilogueActivateType gate_act = EpilogueActivateType::Silu;
    float gate_alpha = 1.0f;
    float gate_beta = 0.0f;
    float gate_limit = std::numeric_limits<float>::infinity();
};

/// The weight carries gate and value halves ([2N, K]); the output is [..., N]
/// and the CPU route is the oracle for the combine and the residual order.
void run_gated_case(const GatedCase& c, const char* what)
{
    LinearAttributes attrs;
    attrs.gated = true;
    attrs.gate_activation = c.gate_act;
    attrs.gate_alpha = c.gate_alpha;
    attrs.gate_beta = c.gate_beta;
    attrs.gate_limit = c.gate_limit;
    attrs.epilogue = c.epilogue;
    attrs.add_to = c.add_to;

    const int64_t k = c.x_shape.back();
    HostTensor x = make_host_random(c.x_shape, c.dtype, c.padded, 11);
    HostTensor w = make_host_random(std::vector<int64_t>{2 * c.n, k}, c.dtype, false, 13);
    HostTensor bias;
    if (c.use_bias) {
        bias = make_host_random(std::vector<int64_t>{2 * c.n}, c.dtype, false, 19, -0.25f, 0.25f);
    }

    std::vector<TensorDesc> descs = {x.view.desc(), w.view.desc()};
    if (c.use_bias) { descs.push_back(bias.view.desc()); }
    const std::vector<TensorDesc> outs = desc_one(
        attrs,
        [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) {
            return linear_output_desc(at, d, o);
        },
        descs);
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();
    NNOPS_EXPECT_EQ(od.dims[static_cast<size_t>(od.rank - 1)], c.n);

    const auto seed = [&](uint64_t s) {
        return c.add_to ? make_host_random(od.dims, od.dtype, c.padded, s, 0.0f, 0.5f)
                        : make_host_zeroed(od.dims, od.dtype, c.padded);
    };
    HostTensor out_ref = seed(37);
    HostTensor out_dev = seed(37);

    std::vector<TensorView> cpu_ins = {x.view, w.view};
    if (c.use_bias) { cpu_ins.push_back(bias.view); }
    cpu_run_fn(linear_call(attrs), out_ref.view, cpu_ins);

    DeviceTensor dx = to_device(x);
    DeviceTensor dw = to_device(w);
    std::vector<TensorView> dev_ins = {dx.view, dw.view};
    DeviceTensor dbias;
    if (c.use_bias) {
        dbias = to_device(bias);
        dev_ins.push_back(dbias.view);
    }
    DeviceTensor dout = alloc_like(out_dev.view, out_dev);
    cuda_run_fn(linear_call(attrs), dout.view, dev_ins);
    from_device(dout, out_dev);

    const float tol = c.dtype == DataType::f16 ? kF16AccumTol : 1e-4f;
    expect_same(out_dev, out_ref, tol, c.dtype == DataType::f16 ? 2e-2f : 1e-4f, what);
}

NNOPS_TEST(cuda_linear_gated_f32) {
    for (int64_t m : {1, 7, 64, 65}) {
        GatedCase c;
        c.x_shape = {m, 96};
        c.n = 48;
        c.use_bias = true;
        run_gated_case(c, "cuda_linear_gated_f32");
    }
}

NNOPS_TEST(cuda_linear_gated_f16) {
    GatedCase c;
    c.x_shape = {65, 96};
    c.n = 63;
    c.dtype = DataType::f16;
    c.use_bias = true;
    run_gated_case(c, "cuda_linear_gated_f16");

    GatedCase d;
    d.x_shape = {1, 2048};
    d.n = 128;
    d.dtype = DataType::f16;
    run_gated_case(d, "cuda_linear_gated_f16 decode");
}

NNOPS_TEST(cuda_linear_gated_batched) {
    {
        GatedCase c;
        c.x_shape = {2, 3, 40};
        c.n = 33;
        c.use_bias = true;
        run_gated_case(c, "cuda_linear_gated_batched");
    }
    {
        GatedCase c;
        c.x_shape = {4, 2, 5, 48};
        c.n = 17;
        run_gated_case(c, "cuda_linear_gated_batched 4d");
    }
}

NNOPS_TEST(cuda_linear_gated_activations) {
    // Every gate activation the operator admits, including GPT-OSS's alpha /
    // beta / finite clamp so the clamped branch runs.
    const EpilogueActivateType acts[] = {
        EpilogueActivateType::Silu,    EpilogueActivateType::Gelu,
        EpilogueActivateType::Relu,    EpilogueActivateType::Sigmoid,
        EpilogueActivateType::Tanh,    EpilogueActivateType::None,
    };
    const char* names[] = {"silu", "gelu", "relu", "sigmoid", "tanh", "none"};
    for (int i = 0; i < 6; ++i) {
        GatedCase c;
        c.x_shape = {37, 65};
        c.n = 43;
        c.use_bias = true;
        c.gate_act = acts[i];
        c.gate_alpha = 1.702f;
        c.gate_beta = 1.0f;
        c.gate_limit = 7.0f;
        run_gated_case(c, names[i]);
    }
}

NNOPS_TEST(cuda_linear_gated_epilogue_add_to) {
    Epilogue relu;
    relu.type = EpilogueActivateType::Relu;
    for (DataType dt : {DataType::f32, DataType::f16}) {
        GatedCase c;
        c.x_shape = {37, 65};
        c.n = 43;
        c.dtype = dt;
        c.use_bias = true;
        c.add_to = true;
        c.epilogue = relu;
        c.gate_alpha = 1.702f;
        c.gate_beta = 1.0f;
        c.gate_limit = 7.0f;
        run_gated_case(c, dt == DataType::f16 ? "gated add_to f16" : "gated add_to f32");
    }

    // A short-K split is the pose the dense launcher cuts; the gated route runs
    // the GEMM through the same ladder.
    GatedCase s;
    s.x_shape = {8, 4096};
    s.n = 256;
    s.use_bias = true;
    run_gated_case(s, "cuda_linear_gated_splitk");
}

NNOPS_TEST(cuda_linear_gated_dense_strides) {
    GatedCase c;
    c.x_shape = {37, 65};
    c.n = 43;
    c.use_bias = true;
    c.padded = false;
    run_gated_case(c, "cuda_linear_gated_dense_strides");
}

NNOPS_TEST(cuda_linear_dq) {
    // The fused route MatMul gained, through Linear's [N, K] weight pose. x is
    // float and carries the parameters it is quantized with; w is s8 with
    // per-channel scales; the output is x's dtype, dequantized.
    for (bool per_token : {false, true}) {
        const int64_t M = 9, K = 40, N = 12;
        HostTensor x = make_host_random(std::vector<int64_t>{M, K}, DataType::f32, false,
                                        71, -1.0f, 1.0f);
        test::XorShift128 rng(73);
        std::vector<int8_t> w(static_cast<size_t>(N * K));
        for (auto& e : w) {
            e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127);
        }
        std::vector<float> xs(static_cast<size_t>(M));
        std::vector<int32_t> xz(static_cast<size_t>(M));
        std::vector<float> ws(static_cast<size_t>(N));
        for (int64_t i = 0; i < M; ++i) {
            xs[static_cast<size_t>(i)] = 0.015f + 0.003f * float(i % 5);
            xz[static_cast<size_t>(i)] = int32_t(i % 7) - 3;
        }
        for (int64_t i = 0; i < N; ++i) {
            ws[static_cast<size_t>(i)] = 0.004f + 0.001f * float(i % 5);
        }
        QuantParams qx;
        qx.scale = 0.02f;
        qx.zero_point = -3;
        if (per_token) {
            qx.granularity = QuantGranularity::PerToken;
            qx.scale_data = xs.data();
            qx.zero_point_data = xz.data();
            qx.num_scales = M;
        }
        QuantParams qw;
        qw.granularity = QuantGranularity::PerChannel;
        qw.scale_data = ws.data();
        qw.num_scales = N;

        std::vector<float> bias_bytes(static_cast<size_t>(N));
        for (auto& b : bias_bytes) { b = rng.next_float(-0.5f, 0.5f); }

        const auto view = [](const std::vector<int64_t>& sh, DataType dt, void* d,
                             const QuantParams& qp) {
            return TensorView(std::span<const int64_t>(sh.data(), sh.size()), dt, d,
                              TensorLayout::Dense, qp);
        };
        LinearAttributes attrs;
        TensorView xv = view({M, K}, DataType::f32, x.bytes.data(), qx);
        TensorView wv = view({N, K}, DataType::s8, w.data(), qw);
        TensorView bv = view({N}, DataType::f32, bias_bytes.data(), {});
        const TensorView ins[] = {xv, wv, bv};

        const std::vector<TensorDesc> descs = {xv.desc(), wv.desc(), bv.desc()};
        const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return linear_output_desc(at, d, o); }, descs).front();
        NNOPS_EXPECT_TRUE(od.dtype == DataType::f32);
        const int64_t n = od.dims[0] * od.dims[1];
        std::vector<float> out_cpu(static_cast<size_t>(n), 0.0f);
        std::vector<float> out_dev(static_cast<size_t>(n), 0.0f);
        TensorView cv = view({M, N}, DataType::f32, out_cpu.data(), {});
        cpu_run_fn(linear_call(attrs), cv, ins);

        CudaBuffer dx(x.bytes.size());
        dx.upload(x.bytes.data(), x.bytes.size());
        CudaBuffer dw(static_cast<size_t>(w.size()));
        dw.upload(w.data(), w.size());
        CudaBuffer db(static_cast<size_t>(N) * sizeof(float));
        db.upload(bias_bytes.data(), bias_bytes.size() * sizeof(float));
        CudaBuffer dout(static_cast<size_t>(n) * sizeof(float));
        dout.zero();
        const TensorView dins[] = {view({M, K}, DataType::f32, dx.data(), qx),
                                   view({N, K}, DataType::s8, dw.data(), qw),
                                   view({N}, DataType::f32, db.data(), {})};
        TensorView dcv = view({M, N}, DataType::f32, dout.data(), {});
        cuda_run_fn(linear_call(attrs), dcv, dins);
        dout.download(out_dev.data(), out_dev.size() * sizeof(float));

        for (size_t i = 0; i < out_cpu.size(); ++i) {
            NNOPS_EXPECT_TRUE(std::fabs(out_dev[i] - out_cpu[i]) <=
                              2e-4f * std::max(1.0f, std::fabs(out_cpu[i])));
        }
    }
}
}  // namespace cuda_merged_merged_linear
#endif  // NNOPS_HAS_CUDA
