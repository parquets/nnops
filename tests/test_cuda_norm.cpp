/// @file test_cuda_norm.cpp
/// @brief CUDA Norm against the CPU backend on the same inputs.
///
/// Every case builds one random host tensor and its auxiliary inputs, runs the
/// operator twice — once with Backend::CPU and once with Backend::CUDA over
/// device copies — and compares the outputs. The CPU route is the oracle: it
/// defines the epsilon placement, the scalar-scale rule, the slot order and the
/// add/residual ordering, and both routes read the identical views, so nothing
/// in the comparison depends on a layout conversion.
///
/// The cases split the way the CUDA file does: one block per row for
/// LayerNorm / RMSNorm / L2Norm (tail axis and an interior one), one block per
/// channel for the spatial BatchNorm and GroupNorm routes, and the flat
/// non-spatial BatchNorm map. The spatial routes take NHWC.
///
/// Only compiled under NNOPS_HAS_CUDA.

#include "nnops/ops/norm.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/cuda_test_helper.hpp"

#include <vector>

#ifdef NNOPS_HAS_CUDA

using namespace nnops;
using namespace nnops::test;

namespace {

/// Positional inputs -> NormInputs (the kernel's documented slot order).
NormInputs norm_inputs(const NormAttributes& attrs, std::span<const TensorView> in)
{
    NormInputs n;
    if (in.empty()) {
        return n;
    }
    const bool gated = attrs.gate_activation != EpilogueActivateType::None;
    const size_t trailing =
        (gated ? 1u : 0u) + (attrs.modulate ? (attrs.modulation_gate ? 3u : 2u) : 0u);
    const size_t base = in.size() - trailing;
    size_t i = 0;
    n.input = in[i++];
    switch (attrs.type) {
    case NormType::BatchNorm:
        n.scale = in[i++]; n.bias = in[i++]; n.mean = in[i++]; n.variance = in[i++];
        break;
    case NormType::LayerNorm:
    case NormType::GroupNorm:
        n.scale = in[i++];
        if (base >= 3) {
            n.bias = in[i++];
        }
        break;
    case NormType::RMSNorm:
        n.scale = in[i++];
        break;
    default:
        break;
    }
    if (attrs.add_residual) {
        n.residual = in[i++];
    }
    if (gated) {
        n.gate = in[i++];
    }
    if (attrs.modulate) {
        n.mod_scale = in[i++];
        n.mod_shift = in[i++];
        if (attrs.modulation_gate) {
            n.mod_gate = in[i++];
        }
    }
    return n;
}

/// The fn-based twin of cuda_run/cpu_run.
auto norm_call(const NormAttributes& attrs)
{
    return [attrs](TensorView& out, std::span<const TensorView> in,
                   const ComputeContext& ctx) {
        return norm(attrs, out, norm_inputs(attrs, in), ctx);
    };
}

/// The BackendOp shape run_op_close/run_quant_op take.
BackendOp norm_op(const NormAttributes& attrs)
{
    return {[attrs](std::span<const TensorDesc> d, Backend) {
                TensorDesc o;
                return is_ok(norm_output_desc(attrs, d, o)) ? std::vector<TensorDesc>{o}
                                                           : std::vector<TensorDesc>{};
            },
            [attrs](Backend be, std::span<TensorView> o, std::span<const TensorView> i) {
                ComputeContext ctx = be == Backend::CUDA ? cuda_context() : cpu_context();
                return norm(attrs, o[0], norm_inputs(attrs, i), ctx);
            }};
}

}  // namespace


namespace {

struct NormCase {
    NormType type = NormType::LayerNorm;
    std::vector<int64_t> shape;
    int64_t axis = -1;
    int64_t groups = 1;
    DataType dtype = DataType::f32;
    TensorLayout layout = TensorLayout::Dense;
    bool bias = false;
    bool residual = false;
    bool add_to = false;
    bool scalar_scale = false;
    bool spatial = true;
    /// Force a dense view: the non-spatial BatchNorm map reads a
    /// flat range, which only means anything when the rows have no padding.
    bool dense = false;
};

/// Two f32 reductions of the same row (the CPU's and the block's) round
/// differently, and f16 has to survive both the accumulation and the store.
std::pair<float, float> tolerance(DataType dt)
{
    return dt == DataType::f16 ? std::pair<float, float>{kF16AccumTol, 3e-2f}
                               : std::pair<float, float>{2e-4f, 2e-4f};
}

void run_case(const NormCase& c, const char* what)
{
    NormAttributes attrs;
    attrs.type = c.type;
    attrs.axis = c.axis;
    attrs.num_groups = c.groups;
    attrs.spatial = c.spatial;
    attrs.add_to = c.add_to;
    attrs.add_residual = c.residual;

    const int64_t rank = static_cast<int64_t>(c.shape.size());
    const bool padded = !c.dense && !is_channel_last(c.layout);
    HostTensor x = make_host_random(c.shape, c.dtype, padded, 23, -1.0f, 1.0f,
                                    c.layout);

    const int64_t ax = c.axis < 0 ? c.axis + rank : c.axis;
    int64_t norm_size = 1;
    for (int64_t d = ax; d < rank; ++d) {
        norm_size *= c.shape[static_cast<size_t>(d)];
    }
    // The channel is dim 1 for a dense tensor and innermost for channel-last,
    // whose dims are the storage order.
    const int64_t C = (rank >= 2)
        ? (is_channel_last(c.layout) ? c.shape[static_cast<size_t>(rank - 1)]
                                     : c.shape[1])
        : 1;

    std::vector<HostTensor> own;
    const auto add = [&](std::vector<int64_t> sh, uint64_t seed, float lo, float hi,
                         bool pad, TensorLayout lay) {
        own.push_back(make_host_random(sh, c.dtype, pad, seed, lo, hi, lay));
    };

    // Slot order, per the operator's contract:
    //   BatchNorm [X, scale, bias, mean, var]
    //   LayerNorm [X, scale, bias?, residual?]
    //   RMSNorm   [X, scale, residual?]
    //   GroupNorm [X, scale, bias?]
    //   L2Norm    [X, residual?]
    switch (c.type) {
    case NormType::BatchNorm: {
        const std::vector<int64_t> sh = c.spatial
            ? std::vector<int64_t>{C} : c.shape;
        const bool pad = c.spatial ? false : padded;
        const TensorLayout lay = c.spatial ? TensorLayout::Dense : c.layout;
        add(sh, 71, -1.0f, 1.0f, pad, lay);   // scale
        add(sh, 72, -1.0f, 1.0f, pad, lay);   // bias
        add(sh, 73, -1.0f, 1.0f, pad, lay);   // mean
        add(sh, 74, 0.05f, 1.5f, pad, lay);   // var — must stay positive
        break;
    }
    case NormType::LayerNorm: {
        const std::vector<int64_t> sh = {c.scalar_scale ? 1 : norm_size};
        add(sh, 81, -1.0f, 1.0f, false, TensorLayout::Dense);
        if (c.bias) { add(sh, 82, -1.0f, 1.0f, false, TensorLayout::Dense); }
        if (c.residual) { add(c.shape, 83, -1.0f, 1.0f, padded, c.layout); }
        break;
    }
    case NormType::RMSNorm: {
        const std::vector<int64_t> sh = {c.scalar_scale ? 1 : norm_size};
        add(sh, 91, -1.0f, 1.0f, false, TensorLayout::Dense);
        if (c.residual) { add(c.shape, 92, -1.0f, 1.0f, padded, c.layout); }
        break;
    }
    case NormType::GroupNorm: {
        add({C}, 95, -1.0f, 1.0f, false, TensorLayout::Dense);
        if (c.bias) { add({C}, 96, -1.0f, 1.0f, false, TensorLayout::Dense); }
        break;
    }
    case NormType::L2Norm:
        if (c.residual) { add(c.shape, 97, -1.0f, 1.0f, padded, c.layout); }
        break;
    }

    // `ins` is the call's view list; `aux` is the owner behind each slot (null
    // for the empty bias slot), which the device upload needs.
    std::vector<TensorView> ins;
    std::vector<const HostTensor*> aux;
    ins.push_back(x.view);
    const auto slot = [&](size_t i) {
        ins.push_back(own[i].view);
        aux.push_back(&own[i]);
    };
    switch (c.type) {
    case NormType::BatchNorm:
        for (size_t i = 0; i < own.size(); ++i) { slot(i); }
        break;
    case NormType::LayerNorm:
        // A residual needs the bias slot filled: check_views rejects an empty
        // view, so the cases pair the two.
        NNOPS_EXPECT_TRUE(!c.residual || c.bias);
        slot(0);
        if (c.bias) { slot(1); }
        if (c.residual) { slot(2); }
        break;
    case NormType::RMSNorm:
        slot(0);
        if (c.residual) { slot(1); }
        break;
    case NormType::GroupNorm:
        slot(0);
        if (c.bias) { slot(1); }
        break;
    case NormType::L2Norm:
        if (c.residual) { slot(0); }
        break;
    }

    std::vector<TensorDesc> in_descs;
    in_descs.reserve(ins.size());
    for (const auto& v : ins) { in_descs.push_back(v.desc()); }

    const std::vector<TensorDesc> outs = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return norm_output_desc(at, d, o); }, in_descs);
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();
    NNOPS_EXPECT_TRUE(od.layout == c.layout);
    NNOPS_EXPECT_TRUE(od.dtype == c.dtype);

    // add_to reads the destination, so both runs must start from the same bytes.
    const auto seed = [&](uint64_t s) {
        return c.add_to ? make_host_random(od.dims, od.dtype, padded, s, -1.0f, 1.0f,
                                           c.layout)
                        : make_host_zeroed(od.dims, od.dtype, padded, c.layout);
    };
    HostTensor out_ref = seed(41);
    HostTensor out_dev = seed(41);

    cpu_run_fn(norm_call(attrs), out_ref.view, ins);

    DeviceTensor din = to_device(x);
    std::vector<DeviceTensor> daux;
    daux.reserve(aux.size());
    for (const HostTensor* h : aux) { daux.push_back(to_device(*h)); }
    DeviceTensor dout = alloc_like(out_dev.view, out_dev);

    std::vector<TensorView> dev_ins;
    dev_ins.push_back(din.view);
    for (auto& d : daux) { dev_ins.push_back(d.view); }
    cuda_run_fn(norm_call(attrs), dout.view, dev_ins);
    from_device(dout, out_dev);

    const auto [tol_abs, tol_rel] = tolerance(c.dtype);
    expect_same(out_dev, out_ref, tol_abs, tol_rel, what);
}

}  // namespace

// ============================================================
// LayerNorm
// ============================================================

NNOPS_TEST(cuda_layer_norm_tail) {
    NormCase c;
    c.shape = {2, 3, 16};
    run_case(c, "cuda_layer_norm_tail");
    c.bias = true;
    run_case(c, "cuda_layer_norm_tail_bias");
    c.bias = false;
    c.scalar_scale = true;
    run_case(c, "cuda_layer_norm_tail_scalar");
    c.scalar_scale = false;
    c.add_to = true;
    run_case(c, "cuda_layer_norm_tail_add_to");
}

NNOPS_TEST(cuda_layer_norm_inner_axis) {
    // An axis with dims on both sides: the pre group decodes a mixed radix.
    NormCase c;
    c.shape = {2, 5, 4, 16};
    c.dense = true;
    c.axis = 1;
    run_case(c, "cuda_layer_norm_inner_axis");
    c.axis = 0;
    run_case(c, "cuda_layer_norm_inner_axis_outer");
    c.axis = 2;
    run_case(c, "cuda_layer_norm_inner_axis_mid");
}

NNOPS_TEST(cuda_layer_norm_residual) {
    // The residual slot trails the bias, so every residual case carries one.
    // NHWC is left out on purpose: its tail is strided, which the CPU
    // route's fused `norm(x + r)` does not define (it asserts on it and, in a
    // release build, drops the residual).
    NormCase c;
    c.shape = {2, 3, 16};
    c.residual = true;
    c.bias = true;
    run_case(c, "cuda_layer_norm_residual");
    c.add_to = true;
    run_case(c, "cuda_layer_norm_residual_add_to");
}

NNOPS_TEST(cuda_layer_norm_row_span) {
    // The row kernel keeps a row in shared memory when it fits beside the block's
    // scratch (a 32 KB row does) and re-reads it from global memory when it does
    // not (80 KB does not), so both scripts run here. Every other case in this
    // file has a row of a few dozen elements, which is always the resident one.
    NormCase c;
    c.dense = true;
    c.shape = {2, 8000};
    c.bias = true;
    run_case(c, "cuda_layer_norm_row_resident");
    c.shape = {2, 20000};
    run_case(c, "cuda_layer_norm_row_over_budget");
    c.residual = true;
    run_case(c, "cuda_layer_norm_row_over_budget_residual");
}

NNOPS_TEST(cuda_layer_norm_nhwc) {
    NormCase c;
    c.shape = {2, 5, 6};  // NHWC storage order: [N, L, C]
    c.layout = TensorLayout::NHWC;
    run_case(c, "cuda_layer_norm_nhwc");
    c.bias = true;
    run_case(c, "cuda_layer_norm_nhwc_bias");
    // Over the spatial dims as well as the channels.
    c.bias = false;
    c.axis = 1;
    run_case(c, "cuda_layer_norm_nhwc_inner");
}

NNOPS_TEST(cuda_layer_norm_f16) {
    NormCase c;
    c.shape = {2, 3, 16};
    c.dtype = DataType::f16;
    c.bias = true;
    run_case(c, "cuda_layer_norm_f16");
    c.layout = TensorLayout::NHWC;
    c.shape = {2, 8, 4};  // [N, L, C]
    run_case(c, "cuda_layer_norm_f16");
    // A one-element scale tensor: the row kernel broadcasts it, and the CPU's
    // SIMD path has to as well instead of loading a lane past its end.
    c.layout = TensorLayout::Dense;
    c.bias = false;
    c.scalar_scale = true;
    run_case(c, "cuda_layer_norm_f16_scalar");
}

// ============================================================
// RMSNorm
// ============================================================

NNOPS_TEST(cuda_rms_norm_tail) {
    NormCase c;
    c.type = NormType::RMSNorm;
    c.shape = {3, 4, 24};
    run_case(c, "cuda_rms_norm_tail");
    c.scalar_scale = true;
    run_case(c, "cuda_rms_norm_tail_scalar");
    c.scalar_scale = false;
    c.add_to = true;
    run_case(c, "cuda_rms_norm_tail_add_to");
}

NNOPS_TEST(cuda_rms_norm_inner_axis) {
    NormCase c;
    c.type = NormType::RMSNorm;
    c.shape = {2, 6, 5};
    c.dense = true;
    c.axis = 1;
    run_case(c, "cuda_rms_norm_inner_axis");
}

NNOPS_TEST(cuda_rms_norm_residual) {
    NormCase c;
    c.type = NormType::RMSNorm;
    c.shape = {2, 4, 12};
    c.residual = true;
    run_case(c, "cuda_rms_norm_residual");
}

NNOPS_TEST(cuda_rms_norm_and_f16) {
    NormCase c;
    c.type = NormType::RMSNorm;
    c.shape = {2, 8, 7};  // [N, L, C]
    c.layout = TensorLayout::NHWC;
    run_case(c, "cuda_rms_norm");
    c.dtype = DataType::f16;
    run_case(c, "cuda_rms_norm_f16");
}

// ============================================================
// L2Norm
// ============================================================

NNOPS_TEST(cuda_l2_norm) {
    NormCase c;
    c.type = NormType::L2Norm;
    c.shape = {3, 4, 24};
    run_case(c, "cuda_l2_norm");
    c.residual = true;
    run_case(c, "cuda_l2_norm_residual");
    c.residual = false;
    c.add_to = true;
    run_case(c, "cuda_l2_norm_add_to");
}

NNOPS_TEST(cuda_l2_norm_inner_axis) {
    NormCase c;
    c.type = NormType::L2Norm;
    c.shape = {2, 6, 5};
    c.dense = true;
    c.axis = 1;
    run_case(c, "cuda_l2_norm_inner_axis");
    c.layout = TensorLayout::NHWC;
    c.shape = {2, 5, 6};  // [N, L, C]; L is storage axis 1
    c.axis = 1;
    run_case(c, "cuda_l2_norm_inner_axis");
}

// ============================================================
// GroupNorm
// ============================================================

NNOPS_TEST(cuda_group_norm_group_shapes) {
    NormCase c;
    c.type = NormType::GroupNorm;
    c.layout = TensorLayout::NHWC;
    // One channel per group is instance norm; one group over all of them is the
    // layer-norm-like extreme.
    c.shape = {2, 3, 5, 4};  // NHWC storage order: [N, H, W, C]
    c.groups = 4;
    run_case(c, "cuda_group_norm_instance");
    c.shape = {2, 2, 3, 6};
    c.groups = 1;
    run_case(c, "cuda_group_norm_single");
    c.shape = {3, 7, 6};     // [N, L, C]
    c.groups = 3;
    run_case(c, "cuda_group_norm_rank3");
}

NNOPS_TEST(cuda_group_norm_and_f16) {
    NormCase c;
    c.type = NormType::GroupNorm;
    c.shape = {2, 5, 6, 8};   // NHWC storage order: [N, H, W, C]
    c.layout = TensorLayout::NHWC;
    c.groups = 4;
    run_case(c, "cuda_group_norm");
    c.dtype = DataType::f16;
    c.bias = true;
    run_case(c, "cuda_group_norm_f16");
}

// ============================================================
// BatchNorm
// ============================================================

NNOPS_TEST(cuda_batch_norm_nhwc) {
    NormCase c;
    c.type = NormType::BatchNorm;
    c.shape = {2, 4, 3, 5};  // NHWC storage order: [N, H, W, C]
    c.layout = TensorLayout::NHWC;
    run_case(c, "cuda_batch_norm_nhwc");
}

NNOPS_TEST(cuda_batch_norm_nonspatial) {
    NormCase c;
    c.type = NormType::BatchNorm;
    c.shape = {2, 3, 4, 5};
    c.spatial = false;
    c.dense = true;
    run_case(c, "cuda_batch_norm_nonspatial");
    c.add_to = true;
    run_case(c, "cuda_batch_norm_nonspatial_add_to");
}

NNOPS_TEST(cuda_batch_norm_f16) {
    NormCase c;
    c.type = NormType::BatchNorm;
    c.shape = {2, 3, 8};  // [N, L, C]
    c.dtype = DataType::f16;
    c.layout = TensorLayout::NHWC;
    run_case(c, "cuda_batch_norm_f16");
}

NNOPS_TEST(cuda_norm_one_plus_weight) {
    // Gemma's zero-centered weight: the stored tensor is the offset from one,
    // so the row kernel must apply `w + 1`. The flag is part of the contract
    // for LayerNorm and RMSNorm alike.
    const std::vector<int64_t> shape{1, 4, 8};
    const uint64_t seeds[] = {11, 12};
    for (NormType type : {NormType::LayerNorm, NormType::RMSNorm}) {
        NormAttributes attrs;
        attrs.type = type;
        attrs.axis = -1;
        attrs.one_plus_weight = true;
        HostTensor x = make_host_random(shape, DataType::f32, false, seeds[0], -1.0f, 1.0f);
        HostTensor w = make_host_random(std::vector<int64_t>{8}, DataType::f32, false,
                                        seeds[1], -1.0f, 1.0f);
        const HostTensor ins[] = {x, w};
        run_op_close(norm_op(attrs), ins, 2e-4f, 2e-4f,
                     type == NormType::RMSNorm ? "rmsnorm one_plus_weight"
                                               : "layernorm one_plus_weight");
    }
}

NNOPS_TEST(cuda_norm_gate) {
    // RMSNormGated: `y = rms_norm(x) * scale * act(gate)`, the gate a trailing
    // input shaped like X. The fused step multiplies the row before `add_to`.
    const std::vector<int64_t> shape{1, 4, 8};
    for (EpilogueActivateType act :
         {EpilogueActivateType::Silu, EpilogueActivateType::Gelu, EpilogueActivateType::Relu}) {
        for (bool residual : {false, true}) {
            NormAttributes attrs;
            attrs.type = NormType::RMSNorm;
            attrs.axis = -1;
            attrs.gate_activation = act;
            attrs.add_residual = residual;
            HostTensor x = make_host_random(shape, DataType::f32, false, 51, -1.0f, 1.0f);
            HostTensor w = make_host_random(std::vector<int64_t>{8}, DataType::f32, false, 52,
                                            -1.0f, 1.0f);
            HostTensor r = make_host_random(shape, DataType::f32, false, 53, -1.0f, 1.0f);
            HostTensor g = make_host_random(shape, DataType::f32, false, 54, -2.0f, 2.0f);
            std::vector<HostTensor> own;
            own.push_back(std::move(x));
            own.push_back(std::move(w));
            if (residual) { own.push_back(std::move(r)); }
            own.push_back(std::move(g));
            std::vector<TensorView> ins;
            for (auto& t : own) { ins.push_back(t.view); }
            run_op_close(norm_op(attrs),
                         std::span<const HostTensor>(own.data(), own.size()), 2e-4f, 2e-4f,
                         residual ? "rmsnorm gated + residual" : "rmsnorm gated");
        }
    }
}

// ============================================================
// Quantized input — dequantize, normalize, write back
// ============================================================
//
// The row is the quantization unit, so a per-token pair addresses exactly the
// row it belongs to. The CPU's row sum and the block's reduction tree round
// differently, so an integer destination is compared within one step and a
// dequantized f32 destination within a small budget.

namespace {

QuantParams qtensor(float scale, int32_t zp)
{
    QuantParams qp;
    qp.scale = scale;
    qp.zero_point = zp;
    return qp;
}

void qtoken(int64_t rows, uint64_t seed, std::vector<float>& scale, std::vector<int32_t>& zp,
            QuantParams& qp)
{
    scale.resize(static_cast<size_t>(rows));
    zp.resize(static_cast<size_t>(rows));
    XorShift128 rng(seed);
    for (int64_t r = 0; r < rows; ++r) {
        scale[static_cast<size_t>(r)] = rng.next_float(0.01f, 0.04f);
        zp[static_cast<size_t>(r)] = static_cast<int32_t>(rng.next_u64() % 9) - 4;
    }
    qp.granularity = QuantGranularity::PerToken;
    qp.scale_data = scale.data();
    qp.zero_point_data = zp.data();
    qp.num_scales = rows;
}

}  // namespace

NNOPS_TEST(cuda_layer_norm_quant_input) {
    std::vector<HostTensor> own;
    own.push_back(make_host_int(std::vector<int64_t>{4, 32}, DataType::s8, 511, -128, 127));
    own.push_back(make_host_random(std::vector<int64_t>{32}, DataType::f32, false, 512, -1.0f,
                                   1.0f));
    own.push_back(make_host_random(std::vector<int64_t>{32}, DataType::f32, false, 513, -1.0f,
                                   1.0f));

    const QuantParams xq = qtensor(0.02f, -3);
    const QuantParams yq = qtensor(0.01f, 7);
    const TensorView ins[] = {with_quant_params(own[0].view, xq), own[1].view, own[2].view};
    const HostTensor* owners[] = {&own[0], &own[1], &own[2]};

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;
    attrs.axis = -1;
    attrs.output_dtype = DataType::s8;
    run_quant_op(norm_op(attrs),
                 std::span<const TensorView>(ins, 3),
                 std::span<const HostTensor* const>(owners, 3), yq, 1.0f,
                 "layer_norm quant s8 per-tensor");
}

NNOPS_TEST(cuda_layer_norm_quant_per_token_u8_out) {
    const int64_t rows = 6, cols = 24;
    std::vector<HostTensor> own;
    own.push_back(make_host_int(std::vector<int64_t>{rows, cols}, DataType::s8, 521, -128, 127));
    own.push_back(make_host_random(std::vector<int64_t>{cols}, DataType::f32, false, 522, -1.0f,
                                   1.0f));
    own.push_back(make_host_random(std::vector<int64_t>{cols}, DataType::f32, false, 523,
                                   -1.0f, 1.0f));

    std::vector<float> xs, ys;
    std::vector<int32_t> xz, yz;
    QuantParams xq, yq;
    qtoken(rows, 524, xs, xz, xq);
    qtoken(rows, 525, ys, yz, yq);
    for (int64_t r = 0; r < rows; ++r) {
        yz[static_cast<size_t>(r)] = 90 + static_cast<int32_t>(r);
    }
    const TensorView ins[] = {with_quant_params(own[0].view, xq), own[1].view, own[2].view};
    const HostTensor* owners[] = {&own[0], &own[1], &own[2]};

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;
    attrs.axis = -1;
    attrs.output_dtype = DataType::u8;
    run_quant_op(norm_op(attrs),
                 std::span<const TensorView>(ins, 3),
                 std::span<const HostTensor* const>(owners, 3), yq, 1.0f,
                 "layer_norm quant per-token u8");
}

NNOPS_TEST(cuda_rms_norm_quant_dequantized_output) {
    const int64_t rows = 3, cols = 48;
    std::vector<HostTensor> own;
    own.push_back(make_host_int(std::vector<int64_t>{rows, cols}, DataType::u8, 531, 0, 255));
    own.push_back(make_host_random(std::vector<int64_t>{cols}, DataType::f32, false, 532, 0.5f,
                                   1.5f));

    std::vector<float> xs;
    std::vector<int32_t> xz;
    QuantParams xq;
    qtoken(rows, 533, xs, xz, xq);
    for (int64_t r = 0; r < rows; ++r) {
        xz[static_cast<size_t>(r)] = 110 + static_cast<int32_t>(r);
    }
    const TensorView ins[] = {with_quant_params(own[0].view, xq), own[1].view};
    const HostTensor* owners[] = {&own[0], &own[1]};

    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;
    attrs.axis = -1;
    attrs.output_dtype = DataType::f32;
    run_quant_op(norm_op(attrs),
                 std::span<const TensorView>(ins, 2),
                 std::span<const HostTensor* const>(owners, 2), QuantParams{}, 1e-3f,
                 "rms_norm quant per-token f32 out");
}

NNOPS_TEST(cuda_l2_norm_quant) {
    std::vector<HostTensor> own;
    own.push_back(make_host_int(std::vector<int64_t>{8, 16}, DataType::s8, 541, -128, 127));

    const QuantParams xq = qtensor(0.03f, 1);
    const TensorView ins[] = {with_quant_params(own[0].view, xq)};
    const HostTensor* owners[] = {&own[0]};

    NormAttributes attrs;
    attrs.type = NormType::L2Norm;
    attrs.axis = -1;
    attrs.output_dtype = DataType::f32;
    run_quant_op(norm_op(attrs),
                 std::span<const TensorView>(ins, 1),
                 std::span<const HostTensor* const>(owners, 1), QuantParams{}, 1e-4f,
                 "l2_norm quant");
}

#endif  // NNOPS_HAS_CUDA
