/// @file test_shape_inference.cpp
/// @brief Output-descriptor query tests (<op>_output_desc) across the operator set.
///
/// The helpers check an output descriptor's rank and dims (validate_output also
/// pins layout) and storage_bytes >= nbytes (check_storage_consistent).
/// Descriptor lists are passed as C arrays because MSVC cannot bind an
/// initializer_list to std::span.

#include "nnops/ops/conv2d.hpp"
#include "nnops/ops/conv3d.hpp"
#include "nnops/ops/depthwise_conv.hpp"
#include "nnops/ops/pooling.hpp"
#include "nnops/ops/linear.hpp"
#include "nnops/ops/matmul.hpp"
#include "nnops/ops/attention.hpp"
#include "nnops/ops/multi_latent_attention.hpp"
#include "nnops/ops/activation.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/cumsum.hpp"
#include "nnops/ops/norm.hpp"
#include "nnops/ops/eltwise.hpp"
#include "nnops/ops/unary.hpp"
#include "nnops/ops/reduce.hpp"
#include "nnops/detail/shape_inference.hpp"

#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"

#include <array>
#include <vector>
#include <cstdint>

using namespace nnops;

namespace {

/// The two calls every case makes: the descriptor query, then the run
/// keeps the one-element list the test bodies index.
std::vector<TensorDesc> pooling_desc(const PoolingAttributes& attrs,
                                     std::span<const TensorDesc> inputs)
{
    TensorDesc out;
    if (!is_ok(pooling_output_desc(attrs, inputs, out))) {
        return {};
    }
    return {out};
}

Status pooling_run(const PoolingAttributes& attrs, TensorView& out,
                   std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return pooling(attrs, out, inputs[0], ctx);
}

Status pooling_run(const PoolingAttributes& attrs, std::span<TensorView> outs,
                   std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return pooling(attrs, outs[0], inputs[0], ctx);
}

}  // namespace

namespace {

/// The two calls every case makes: the descriptor query, then the run
/// keeps the one-element list the test bodies index.
std::vector<TensorDesc> softmax_desc(const SoftmaxAttributes& attrs,
                                     std::span<const TensorDesc> inputs)
{
    TensorDesc out;
    if (!is_ok(softmax_output_desc(attrs, inputs, out))) {
        return {};
    }
    return {out};
}

Status softmax_run(const SoftmaxAttributes& attrs, TensorView& out,
                   std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return softmax(attrs, out, inputs[0], ctx);
}

Status softmax_run(const SoftmaxAttributes& attrs, std::span<TensorView> outs,
                   std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return softmax(attrs, outs[0], inputs[0], ctx);
}

}  // namespace

namespace {

/// The two calls every case makes: the descriptor query, then the run
/// keeps the one-element list the test bodies index.
/// Positional inputs -> the named slots (the kernel's documented order).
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

std::vector<TensorDesc> norm_desc(const NormAttributes& attrs,
                                  std::span<const TensorDesc> inputs)
{
    TensorDesc out;
    if (!is_ok(norm_output_desc(attrs, inputs, out))) {
        return {};
    }
    return {out};
}

Status norm_run(const NormAttributes& attrs, TensorView& out,
                std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return norm(attrs, out, norm_inputs(attrs, inputs), ctx);
}

Status norm_run(const NormAttributes& attrs, std::span<TensorView> outs,
                std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return norm(attrs, outs[0], norm_inputs(attrs, inputs), ctx);
}

}  // namespace

namespace {

/// The two calls every case makes: the descriptor query, then the run
/// keeps the one-element list the test bodies index.
std::vector<TensorDesc> reduce_desc(const ReduceAttributes& attrs,
                                    std::span<const TensorDesc> inputs)
{
    TensorDesc out;
    if (!is_ok(reduce_output_desc(attrs, inputs, out))) {
        return {};
    }
    return {out};
}

Status reduce_run(const ReduceAttributes& attrs, TensorView& out,
                  std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return reduce(attrs, out, inputs[0], ctx);
}

Status reduce_run(const ReduceAttributes& attrs, std::span<TensorView> outs,
                  std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return reduce(attrs, outs[0], inputs[0], ctx);
}

}  // namespace

namespace {

/// Linear's descriptor query as the one-element vector the cases index.
std::vector<TensorDesc> linear_out_desc(const LinearAttributes& attrs,
                                        std::span<const TensorDesc> d)
{
    TensorDesc o;
    if (!is_ok(linear_output_desc(attrs, d, o))) {
        return {};
    }
    return {o};
}

/// MatMul's descriptor query as the one-element vector the cases index.
std::vector<TensorDesc> matmul_out_desc(const MatMulAttributes& attrs,
                                        std::span<const TensorDesc> d)
{
    TensorDesc o;
    if (!is_ok(matmul_output_desc(attrs, d, o))) {
        return {};
    }
    return {o};
}

}  // namespace

// ============================================================
// Helpers
// ============================================================

static TensorDesc td(std::initializer_list<int64_t> dims,
                     DataType dtype = DataType::f32,
                     TensorLayout layout = TensorLayout::Dense) {
    TensorDesc d;
    d.dims   = std::span<const int64_t>(dims.begin(), dims.size());
    d.rank   = static_cast<int64_t>(dims.size());
    d.dtype  = dtype;
    d.layout = layout;
    return d;
}

/// storage_bytes() counts 32B-aligned row pitch, so it is >= nbytes() for both
/// Channel-first and packed layouts; the two are equal when the dense row already
/// meets the pitch.
static void check_storage_consistent(const TensorDesc& d) {
    size_t sb = d.storage_bytes();
    size_t nb = d.nbytes();
    NNOPS_EXPECT_TRUE(sb >= nb);
}

static void validate_output(const TensorDesc& desc,
                            int64_t expected_rank,
                            std::initializer_list<int64_t> expected_dims,
                            TensorLayout expected_layout) {
    NNOPS_EXPECT_EQ(desc.rank, expected_rank);
    int i = 0;
    for (auto d : expected_dims) {
        NNOPS_EXPECT_EQ(desc.dims[static_cast<size_t>(i)], d);
        ++i;
    }
    NNOPS_EXPECT_EQ(static_cast<int>(desc.layout), static_cast<int>(expected_layout));
    check_storage_consistent(desc);
}

/// Rank + dims + storage, with no layout expectation.
static void validate_dims(const TensorDesc& desc,
                          int64_t expected_rank,
                          std::initializer_list<int64_t> expected_dims) {
    NNOPS_EXPECT_EQ(desc.rank, expected_rank);
    int i = 0;
    for (auto d : expected_dims) {
        NNOPS_EXPECT_EQ(desc.dims[static_cast<size_t>(i)], d);
        ++i;
    }
    check_storage_consistent(desc);
}

// ============================================================
// 1. Conv2D
// ============================================================

NNOPS_TEST(shape_conv2d_nchwc8) {
    Conv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.stride  = {2, 2};
    attrs.padding = {1, 1};

    TensorDesc in_desc = td({1, 56, 56, 64}, DataType::f32, TensorLayout::NHWC);
    TensorDesc wt_desc = td({128, 64, 3, 3});
    const TensorDesc desc_arr[] = {in_desc, wt_desc};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(conv2d_output_desc(attrs, desc_arr, out_desc), Status::ok);

    validate_output(out_desc, 4, {1, 28, 28, 128}, TensorLayout::NHWC);
    NNOPS_EXPECT_TRUE(out_desc.storage_bytes() >= out_desc.nbytes());
}

// ============================================================
// 2. Conv3D
// ============================================================

NNOPS_TEST(shape_conv3d_basic) {
    Conv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.stride  = {1, 1, 1};
    attrs.padding = {0, 0, 0};

    TensorDesc in_desc = td({1, 16, 224, 224, 3}, DataType::f32, TensorLayout::Dense);
    TensorDesc wt_desc = td({3, 3, 3, 3, 64}, DataType::f32, TensorLayout::DHWIO);
    const TensorDesc desc_arr[] = {in_desc, wt_desc};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(conv3d_output_desc(attrs, desc_arr, out_desc), Status::ok);
    validate_output(out_desc, 5, {1, 14, 222, 222, 64}, TensorLayout::Dense);
}

NNOPS_TEST(shape_conv3d_ncdhwc8) {
    Conv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.stride  = {1, 2, 2};
    attrs.padding = {1, 1, 1};

    TensorDesc in_desc = td({1, 8, 56, 56, 32}, DataType::f16, TensorLayout::NDHWC);
    TensorDesc wt_desc = td({3, 3, 3, 32, 48}, DataType::f16, TensorLayout::DHWIO);
    const TensorDesc desc_arr[] = {in_desc, wt_desc};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(conv3d_output_desc(attrs, desc_arr, out_desc), Status::ok);

    // OD = (8+2-3)/1+1 = 8, OH = (56+2-3)/2+1 = 28, OW = 28
    validate_output(out_desc, 5, {1, 8, 28, 28, 48}, TensorLayout::NDHWC);
    NNOPS_EXPECT_EQ(out_desc.dtype, DataType::f16);
    NNOPS_EXPECT_TRUE(out_desc.storage_bytes() >= out_desc.nbytes());
}

NNOPS_TEST(shape_conv3d_stride2) {
    Conv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.stride  = {2, 2, 2};
    attrs.padding = {0, 0, 0};

    TensorDesc in_desc = td({1, 16, 224, 224, 3});
    TensorDesc wt_desc = td({3, 3, 3, 3, 64}, DataType::f32, TensorLayout::DHWIO);
    const TensorDesc desc_arr[] = {in_desc, wt_desc};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(conv3d_output_desc(attrs, desc_arr, out_desc), Status::ok);

    // OD = (16-3)/2+1 = 7, OH = (224-3)/2+1 = 111
    NNOPS_EXPECT_EQ(out_desc.dims[1], int64_t(7));
    NNOPS_EXPECT_EQ(out_desc.dims[2], int64_t(111));
    NNOPS_EXPECT_EQ(out_desc.dims[3], int64_t(111));
    check_storage_consistent(out_desc);
}

// ============================================================
// 3. DepthwiseConv
// ============================================================

NNOPS_TEST(shape_depthwise_conv_2d) {
    // Channel-last: the dims are [N, H, W, C], matching the memory order.
    DepthwiseConvAttributes attrs;
    attrs.kernel_size = {1, 3, 3};
    attrs.stride  = {1, 1, 1};
    attrs.padding = {1, 1, 1};

    TensorDesc in_desc = td({1, 56, 56, 32}, DataType::f32, TensorLayout::NHWC);
    TensorDesc wt_desc = td({1, 3, 3, 32}, DataType::f32, TensorLayout::HWCM);
    const TensorDesc desc_arr[] = {in_desc, wt_desc};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(depthwise_conv_output_desc(attrs, desc_arr, out_desc), Status::ok);

    // OH = (56+2-3)/1+1 = 56, OW = 56
    validate_output(out_desc, 4, {1, 56, 56, 32}, TensorLayout::NHWC);
}

// ============================================================
// 4. Pooling
// ============================================================

NNOPS_TEST(shape_pooling_2d) {
    PoolingAttributes attrs;
    attrs.kernel_shape = {2, 3, 3};
    attrs.stride   = {1, 2, 2};
    attrs.padding  = {0, 1, 1};

    TensorDesc in_desc = td({1, 56, 56, 32}, DataType::f32, TensorLayout::NHWC);
    const TensorDesc desc_arr[] = {in_desc};
    auto descs = pooling_desc(attrs, desc_arr);

    // OH = (56+2-3)/2+1 = 28
    validate_output(descs[0], 4, {1, 28, 28, 32}, TensorLayout::NHWC);
    NNOPS_EXPECT_TRUE(descs[0].storage_bytes() >= descs[0].nbytes());
}

NNOPS_TEST(shape_pooling_3d_ndhwc) {
    PoolingAttributes attrs;
    attrs.kernel_shape = {2, 2, 2};
    attrs.stride   = {2, 2, 2};
    attrs.padding  = {0, 0, 0};

    TensorDesc in_desc = td({1, 8, 56, 56, 8}, DataType::f32, TensorLayout::NDHWC);
    const TensorDesc desc_arr[] = {in_desc};
    auto descs = pooling_desc(attrs, desc_arr);

    // OD = (8-2)/2+1 = 4, OH = (56-2)/2+1 = 28, OW = 28
    validate_output(descs[0], 5, {1, 4, 28, 28, 8}, TensorLayout::NDHWC);
}

// ============================================================
// 5. Linear
// ============================================================

NNOPS_TEST(shape_linear_2d) {
    LinearAttributes attrs;

    TensorDesc in_desc = td({32, 768});
    TensorDesc wt_desc = td({3072, 768});
    const TensorDesc desc_arr[] = {in_desc, wt_desc};
    auto descs = linear_out_desc(attrs, desc_arr);

    validate_output(descs[0], 2, {32, 3072}, TensorLayout::Dense);
}

NNOPS_TEST(shape_linear_batched) {
    LinearAttributes attrs;

    TensorDesc in_desc = td({2, 4, 128});
    TensorDesc wt_desc = td({512, 128});
    const TensorDesc desc_arr[] = {in_desc, wt_desc};
    auto descs = linear_out_desc(attrs, desc_arr);

    validate_output(descs[0], 3, {2, 4, 512}, TensorLayout::Dense);
}

NNOPS_TEST(shape_linear_layout_propagation) {
    LinearAttributes attrs;

    TensorDesc in_desc = td({8, 64}, DataType::f16, TensorLayout::NHWC);
    TensorDesc wt_desc = td({128, 64}, DataType::f16);
    const TensorDesc desc_arr[] = {in_desc, wt_desc};
    auto descs = linear_out_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);
    NNOPS_EXPECT_EQ(static_cast<int>(descs[0].layout), static_cast<int>(TensorLayout::NHWC));
    validate_dims(descs[0], 2, {8, 128});
}

// ============================================================
// 6. MatMul
// ============================================================

NNOPS_TEST(shape_matmul_2d) {
    MatMulAttributes attrs;

    TensorDesc a_desc = td({4, 256});
    TensorDesc b_desc = td({256, 128});
    const TensorDesc desc_arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, desc_arr);

    validate_output(descs[0], 2, {4, 128}, TensorLayout::Dense);
}

NNOPS_TEST(shape_matmul_transpose_a) {
    MatMulAttributes attrs;
    attrs.transpose_a = true;

    TensorDesc a_desc = td({256, 4});    // [K, M] -> [M, K]
    TensorDesc b_desc = td({256, 128});  // [K, N]
    const TensorDesc desc_arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, desc_arr);

    validate_dims(descs[0], 2, {4, 128});
}

NNOPS_TEST(shape_matmul_transpose_b) {
    MatMulAttributes attrs;
    attrs.transpose_b = true;

    TensorDesc a_desc = td({4, 256});    // [M, K]
    TensorDesc b_desc = td({128, 256});  // [N, K] -> [K, N]
    const TensorDesc desc_arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, desc_arr);

    validate_dims(descs[0], 2, {4, 128});
}

NNOPS_TEST(shape_matmul_batched) {
    MatMulAttributes attrs;

    TensorDesc a_desc = td({2, 3, 4, 256});    // [B1, B2, M, K]
    TensorDesc b_desc = td({2, 1, 256, 128});  // [B1, 1, K, N]
    const TensorDesc desc_arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, desc_arr);

    validate_dims(descs[0], 4, {2, 3, 4, 128});
}

NNOPS_TEST(shape_matmul_broadcast_2d_3d) {
    MatMulAttributes attrs;

    TensorDesc a_desc = td({4, 256});       // [M, K]
    TensorDesc b_desc = td({3, 256, 128});  // [B, K, N]
    const TensorDesc desc_arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, desc_arr);

    validate_dims(descs[0], 3, {3, 4, 128});
}

NNOPS_TEST(shape_matmul_layout_propagation) {
    MatMulAttributes attrs;
    attrs.transpose_a = true;
    attrs.transpose_b = true;

    TensorDesc a_desc = td({128, 4}, DataType::f16, TensorLayout::NHWC);   // [K, M]
    TensorDesc b_desc = td({128, 256}, DataType::f16);                        // [N, K]
    const TensorDesc desc_arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);
    NNOPS_EXPECT_EQ(static_cast<int>(descs[0].layout), static_cast<int>(TensorLayout::NHWC));
    // A[128,4]^T = [4,128] × B[128,256]^T = [256,128] → [4,128]
    validate_dims(descs[0], 2, {4, 128});
}

// ============================================================
// 7. Attention family
// ============================================================

NNOPS_TEST(shape_attention_merged_heads) {
    TensorDesc q_desc = td({1, 128, 768});  // [B, S, H*D]
    TensorDesc k_desc = td({1, 128, 768});
    TensorDesc v_desc = td({1, 128, 768});
    const TensorDesc desc_arr[] = {q_desc, k_desc, v_desc};
    TensorDesc attn_out;
    NNOPS_EXPECT_TRUE(is_ok(attention_output_desc(desc_arr, attn_out)));
    const std::vector<TensorDesc> descs = {attn_out};

    validate_output(descs[0], 3, {1, 128, 768}, TensorLayout::Dense);
}

NNOPS_TEST(shape_attention_per_head) {
    TensorDesc q_desc = td({1, 12, 128, 64});  // [B, H, S, D]
    TensorDesc k_desc = td({1, 12, 128, 64});
    TensorDesc v_desc = td({1, 12, 128, 64});
    const TensorDesc desc_arr[] = {q_desc, k_desc, v_desc};
    TensorDesc attn_out;
    NNOPS_EXPECT_TRUE(is_ok(attention_output_desc(desc_arr, attn_out)));
    const std::vector<TensorDesc> descs = {attn_out};

    validate_output(descs[0], 4, {1, 12, 128, 64}, TensorLayout::Dense);
}

NNOPS_TEST(shape_attention_layout_propagation) {
    TensorDesc q_desc = td({2, 64, 512}, DataType::f16, TensorLayout::NHWC);  // [B, S, H*D]
    TensorDesc k_desc = td({2, 64, 512}, DataType::f16);
    TensorDesc v_desc = td({2, 64, 512}, DataType::f16);
    const TensorDesc desc_arr[] = {q_desc, k_desc, v_desc};
    TensorDesc attn_out;
    NNOPS_EXPECT_TRUE(is_ok(attention_output_desc(desc_arr, attn_out)));
    const std::vector<TensorDesc> descs = {attn_out};

    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);
    NNOPS_EXPECT_EQ(static_cast<int>(descs[0].layout), static_cast<int>(TensorLayout::NHWC));
    validate_dims(descs[0], 3, {2, 64, 512});
}

// ============================================================
// 8. Activation (identity-preserving)
// ============================================================

NNOPS_TEST(shape_activation_identity) {

    TensorDesc in_desc = td({1, 3, 224, 224});
    const TensorDesc desc_arr[] = {in_desc};
    TensorDesc desc0;
    activation_output_desc(ActivationAttributes{}, desc_arr, desc0);

    validate_output(desc0, 4, {1, 3, 224, 224}, TensorLayout::Dense);
}

NNOPS_TEST(shape_activation_nchwc8) {

    TensorDesc in_desc = td({1, 64, 56, 56}, DataType::f32, TensorLayout::NHWC);
    const TensorDesc desc_arr[] = {in_desc};
    TensorDesc desc0;
    activation_output_desc(ActivationAttributes{}, desc_arr, desc0);

    validate_output(desc0, 4, {1, 64, 56, 56}, TensorLayout::NHWC);
}

NNOPS_TEST(shape_activation_f16) {

    TensorDesc in_desc = td({32, 128}, DataType::f16, TensorLayout::Dense);
    const TensorDesc desc_arr[] = {in_desc};
    TensorDesc desc0;
    activation_output_desc(ActivationAttributes{}, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f16);
    validate_dims(desc0, 2, {32, 128});
}

// ============================================================
// 9. Softmax (identity-preserving)
// ============================================================

NNOPS_TEST(shape_softmax_nchwc8) {

    TensorDesc in_desc = td({4, 128, 32}, DataType::f16, TensorLayout::NHWC);
    const TensorDesc desc_arr[] = {in_desc};
    auto descs = softmax_desc(SoftmaxAttributes{}, desc_arr);

    validate_output(descs[0], 3, {4, 128, 32}, TensorLayout::NHWC);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);
}

// ============================================================
// 10. CumSum (identity-preserving)
// ============================================================

NNOPS_TEST(shape_cumsum_identity) {

    TensorDesc in_desc = td({5, 8});
    const TensorDesc desc_arr[] = {in_desc};
    TensorDesc desc0;
    cumsum_output_desc(CumSumAttributes{}, desc_arr, desc0);

    validate_dims(desc0, 2, {5, 8});
}

NNOPS_TEST(shape_cumsum_3d) {

    TensorDesc in_desc = td({3, 4, 5}, DataType::f32, TensorLayout::Dense);
    const TensorDesc desc_arr[] = {in_desc};
    TensorDesc desc0;
    cumsum_output_desc(CumSumAttributes{}, desc_arr, desc0);

    validate_output(desc0, 3, {3, 4, 5}, TensorLayout::Dense);
}

// ============================================================
// 11. BatchNorm (identity-preserving)
// ============================================================

// ============================================================
// 12. LayerNorm (identity-preserving)
// ============================================================

NNOPS_TEST(shape_layer_norm_identity) {
    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;

    TensorDesc in_desc = td({2, 128, 768});
    TensorDesc sc_desc = td({768});
    const TensorDesc desc_arr[] = {in_desc, sc_desc};
    auto descs = norm_desc(attrs, desc_arr);

    validate_output(descs[0], 3, {2, 128, 768}, TensorLayout::Dense);
}

NNOPS_TEST(shape_layer_norm_2d) {
    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;

    TensorDesc in_desc = td({4, 256}, DataType::f16, TensorLayout::Dense);
    TensorDesc sc_desc = td({256}, DataType::f16);
    const TensorDesc desc_arr[] = {in_desc, sc_desc};
    auto descs = norm_desc(attrs, desc_arr);

    validate_output(descs[0], 2, {4, 256}, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);
}

// ============================================================
// 13. RMSNorm (identity-preserving)
// ============================================================

NNOPS_TEST(shape_rms_norm_identity) {
    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;

    TensorDesc in_desc = td({2, 128, 768});
    TensorDesc sc_desc = td({768});
    const TensorDesc desc_arr[] = {in_desc, sc_desc};
    auto descs = norm_desc(attrs, desc_arr);

    validate_output(descs[0], 3, {2, 128, 768}, TensorLayout::Dense);
}

NNOPS_TEST(shape_rms_norm_4d) {
    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;

    TensorDesc in_desc = td({1, 12, 64, 64}, DataType::f32, TensorLayout::Dense);
    TensorDesc sc_desc = td({64});
    const TensorDesc desc_arr[] = {in_desc, sc_desc};
    auto descs = norm_desc(attrs, desc_arr);

    validate_output(descs[0], 4, {1, 12, 64, 64}, TensorLayout::Dense);
}

// ============================================================
// 14. Eltwise (identity-preserving)
// ============================================================

NNOPS_TEST(shape_eltwise_identity) {

    TensorDesc a_desc = td({4, 8, 16});
    TensorDesc b_desc = td({4, 8, 16});
    const TensorDesc desc_arr[] = {a_desc, b_desc};
    TensorDesc desc0;
    eltwise_output_desc(EltwiseAttributes{}, desc_arr, desc0);

    validate_output(desc0, 3, {4, 8, 16}, TensorLayout::Dense);
}

NNOPS_TEST(shape_eltwise_nchwc8) {

    TensorDesc a_desc = td({2, 32, 28, 28}, DataType::f32, TensorLayout::NHWC);
    TensorDesc b_desc = td({2, 32, 28, 28}, DataType::f32, TensorLayout::NHWC);
    const TensorDesc desc_arr[] = {a_desc, b_desc};
    TensorDesc desc0;
    eltwise_output_desc(EltwiseAttributes{}, desc_arr, desc0);

    validate_output(desc0, 4, {2, 32, 28, 28}, TensorLayout::NHWC);
    NNOPS_EXPECT_TRUE(desc0.storage_bytes() >= desc0.nbytes());
}

// ============================================================
// 15. Unary (identity-preserving)
// ============================================================

NNOPS_TEST(shape_unary_identity) {

    TensorDesc in_desc = td({7, 7, 1024});
    const TensorDesc desc_arr[] = {in_desc};
    TensorDesc desc0;
    unary_output_desc(UnaryAttributes{}, desc_arr, desc0);

    validate_output(desc0, 3, {7, 7, 1024}, TensorLayout::Dense);
}

NNOPS_TEST(shape_unary_f16_nchwc8) {

    TensorDesc in_desc = td({1, 256, 14, 14}, DataType::f16, TensorLayout::NHWC);
    const TensorDesc desc_arr[] = {in_desc};
    TensorDesc desc0;
    unary_output_desc(UnaryAttributes{}, desc_arr, desc0);

    validate_output(desc0, 4, {1, 256, 14, 14}, TensorLayout::NHWC);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f16);
}

// ============================================================
// 16. Reduce
// ============================================================

NNOPS_TEST(shape_reduce_sum_axis0) {
    ReduceAttributes attrs;
    attrs.type = ReduceType::Sum;
    attrs.axes = {0};

    TensorDesc in_desc = td({3, 4, 5});
    const TensorDesc desc_arr[] = {in_desc};
    auto descs = reduce_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(4));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(5));
    NNOPS_EXPECT_EQ(static_cast<int>(descs[0].layout), static_cast<int>(TensorLayout::Dense));
    check_storage_consistent(descs[0]);
}

NNOPS_TEST(shape_reduce_keepdims) {
    ReduceAttributes attrs;
    attrs.type = ReduceType::Sum;
    attrs.axes = {1};
    attrs.keepdims = true;

    TensorDesc in_desc = td({3, 4, 5});
    const TensorDesc desc_arr[] = {in_desc};
    auto descs = reduce_desc(attrs, desc_arr);

    validate_output(descs[0], 3, {3, 1, 5}, TensorLayout::Dense);
}

NNOPS_TEST(shape_reduce_negative_axis) {
    ReduceAttributes attrs;
    attrs.type = ReduceType::Sum;
    attrs.axes = {-1};

    TensorDesc in_desc = td({3, 4, 5});
    const TensorDesc desc_arr[] = {in_desc};
    auto descs = reduce_desc(attrs, desc_arr);

    validate_output(descs[0], 2, {3, 4}, TensorLayout::Dense);
}

NNOPS_TEST(shape_reduce_mean_keepdims) {
    ReduceAttributes attrs;
    attrs.type = ReduceType::Mean;
    attrs.axes = {2};
    attrs.keepdims = true;

    TensorDesc in_desc = td({2, 8, 16, 32});
    const TensorDesc desc_arr[] = {in_desc};
    auto descs = reduce_desc(attrs, desc_arr);

    validate_output(descs[0], 4, {2, 8, 1, 32}, TensorLayout::Dense);
}

NNOPS_TEST(shape_reduce) {
    ReduceAttributes attrs;
    attrs.type = ReduceType::Max;
    attrs.axes = {0};
    attrs.keepdims = false;

    TensorDesc in_desc = td({4, 32, 28, 28}, DataType::f32, TensorLayout::NHWC);
    const TensorDesc desc_arr[] = {in_desc};
    auto descs = reduce_desc(attrs, desc_arr);

    // Dropping an axis shifts the channel axis, so the result is Dense.
    NNOPS_EXPECT_EQ(static_cast<int>(descs[0].layout), static_cast<int>(TensorLayout::Dense));
    validate_dims(descs[0], 3, {32, 28, 28});

    // keepdims keeps the rank, so the NHWC tag still describes it.
    attrs.keepdims = true;
    auto kept = reduce_desc(attrs, desc_arr);
    NNOPS_EXPECT_EQ(static_cast<int>(kept[0].layout), static_cast<int>(TensorLayout::NHWC));
    validate_dims(kept[0], 4, {1, 32, 28, 28});
}

// ============================================================
// dtype / layout propagation — cross-op summary
// ============================================================

NNOPS_TEST(shape_dtype_propagation) {

    TensorDesc in_desc = td({2, 4}, DataType::f16, TensorLayout::NHWC);
    const TensorDesc desc_arr[] = {in_desc};
    TensorDesc desc0;
    activation_output_desc(ActivationAttributes{}, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f16);
    NNOPS_EXPECT_EQ(static_cast<int>(desc0.layout), static_cast<int>(TensorLayout::NHWC));
    check_storage_consistent(desc0);
}

NNOPS_TEST(shape_single_input_operator) {

    TensorDesc in_desc = td({1, 3, 32, 32});
    const TensorDesc desc_arr[] = {in_desc};
    TensorDesc desc0;
    activation_output_desc(ActivationAttributes{}, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, int64_t(4));
}

NNOPS_TEST(shape_storage_bytes_channel_first_equality) {

    // {1,8,8,8} f32: row 8*4 = 32B is already pitch-aligned, so
    // nbytes = storage_bytes = 1*8*8*8*4 = 2048.
    TensorDesc in_desc = td({1, 8, 8, 8}, DataType::f32, TensorLayout::Dense);
    const TensorDesc desc_arr[] = {in_desc};
    TensorDesc desc0;
    activation_output_desc(ActivationAttributes{}, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.nbytes(), size_t(2048));
    NNOPS_EXPECT_EQ(desc0.storage_bytes(), desc0.nbytes());
}

NNOPS_TEST(shape_storage_bytes_packed_exceeds_nbytes) {

    // C=10, W=7, f16: nbytes = ceil(10/8)*8 * 7 * 2 = 224; row 7*8*2 = 112
    // pitches to 128 over 2 C-blocks -> storage_bytes = 2 * 128 = 256 > 224.
    TensorDesc in_desc = td({1, 10, 1, 7}, DataType::f16, TensorLayout::NHWC);
    const TensorDesc desc_arr[] = {in_desc};
    TensorDesc desc0;
    activation_output_desc(ActivationAttributes{}, desc_arr, desc0);

    NNOPS_EXPECT_TRUE(desc0.storage_bytes() > desc0.nbytes());
}

// ============================================================
// NHWC layout propagation
// ============================================================

NNOPS_TEST(shape_nchwc16_layout_propagation) {

    TensorDesc in_desc = td({1, 32, 14, 14}, DataType::s8, TensorLayout::NHWC);
    const TensorDesc desc_arr[] = {in_desc};
    TensorDesc desc0;
    activation_output_desc(ActivationAttributes{}, desc_arr, desc0);

    NNOPS_EXPECT_EQ(static_cast<int>(desc0.layout), static_cast<int>(TensorLayout::NHWC));
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::s8);
    check_storage_consistent(desc0);
}

NNOPS_TEST(shape_ncdhwc16_layout_propagation) {
    PoolingAttributes attrs;
    attrs.kernel_shape = {2, 2, 2};
    attrs.stride   = {1, 1, 1};
    attrs.padding  = {0, 0, 0};

    TensorDesc in_desc = td({1, 16, 4, 28, 28}, DataType::s8, TensorLayout::NDHWC);
    const TensorDesc desc_arr[] = {in_desc};
    auto descs = pooling_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(static_cast<int>(descs[0].layout), static_cast<int>(TensorLayout::NDHWC));
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::s8);
    check_storage_consistent(descs[0]);
}

// ============================================================
// 1D and edge cases
// ============================================================

NNOPS_TEST(shape_activation_1d) {

    TensorDesc in_desc = td({128});
    const TensorDesc desc_arr[] = {in_desc};
    TensorDesc desc0;
    activation_output_desc(ActivationAttributes{}, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, int64_t(1));
    NNOPS_EXPECT_EQ(desc0.dims[0], int64_t(128));
    check_storage_consistent(desc0);
}

NNOPS_TEST(shape_eltwise_1d) {

    TensorDesc a_desc = td({256});
    TensorDesc b_desc = td({256});
    const TensorDesc desc_arr[] = {a_desc, b_desc};
    TensorDesc desc0;
    eltwise_output_desc(EltwiseAttributes{}, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, int64_t(1));
    NNOPS_EXPECT_EQ(desc0.dims[0], int64_t(256));
    check_storage_consistent(desc0);
}

NNOPS_TEST(shape_reduce_last_axis) {
    ReduceAttributes attrs;
    attrs.type = ReduceType::Sum;
    attrs.axes = {-1};

    TensorDesc in_desc = td({64});
    const TensorDesc desc_arr[] = {in_desc};
    auto descs = reduce_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(0));
    NNOPS_EXPECT_EQ(descs[0].nbytes(), size_t(4));  // f32
    check_storage_consistent(descs[0]);
}

NNOPS_TEST(shape_linear_1d) {
    LinearAttributes attrs;

    // K=64, N=128
    TensorDesc in_desc = td({64});   // [K]
    TensorDesc wt_desc = td({128, 64});  // [N, K]
    const TensorDesc desc_arr[] = {in_desc, wt_desc};
    auto descs = linear_out_desc(attrs, desc_arr);

    // in_rank 1 takes the else branch (out.dims[0] = N); only storage is pinned.
    (void)descs;
    check_storage_consistent(descs[0]);
}

// ============================================================
// Unknown extents stay unknown
//
// A descriptor may carry -1 for an extent the model does not fix at import
// time. Shape arithmetic must not treat it as a number: (-1 + 2 - 3) / 2 + 1
// is 0, not "unknown", and that 0 used to leak into Model::outputs().
// ============================================================

NNOPS_TEST(shape_conv2d_unknown_spatial) {
    Conv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.stride  = {2, 2};  // the stride that used to turn -1 into 0
    attrs.padding = {1, 1};

    TensorDesc in_desc = td({-1, -1, -1, 3}, DataType::f32, TensorLayout::NHWC);
    TensorDesc wt_desc = td({3, 3, 3, 8}, DataType::f32, TensorLayout::HWIO);
    const TensorDesc desc_arr[] = {in_desc, wt_desc};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(conv2d_output_desc(attrs, desc_arr, out_desc), Status::ok);

    NNOPS_EXPECT_EQ(out_desc.rank, int64_t(4));
    NNOPS_EXPECT_EQ(out_desc.dims[0], int64_t(-1));
    NNOPS_EXPECT_EQ(out_desc.dims[1], int64_t(-1));
    NNOPS_EXPECT_EQ(out_desc.dims[2], int64_t(-1));
    NNOPS_EXPECT_EQ(out_desc.dims[3], int64_t(8));
}

NNOPS_TEST(shape_conv3d_unknown_spatial) {
    Conv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.stride  = {2, 2, 2};
    attrs.padding = {0, 0, 0};

    TensorDesc in_desc = td({-1, -1, -1, -1, 3}, DataType::f32, TensorLayout::NDHWC);
    TensorDesc wt_desc = td({3, 3, 3, 3, 8}, DataType::f32, TensorLayout::DHWIO);
    const TensorDesc desc_arr[] = {in_desc, wt_desc};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(conv3d_output_desc(attrs, desc_arr, out_desc), Status::ok);

    NNOPS_EXPECT_EQ(out_desc.rank, int64_t(5));
    for (int i = 1; i <= 3; ++i) {
        NNOPS_EXPECT_EQ(out_desc.dims[static_cast<size_t>(i)], int64_t(-1));
    }
    NNOPS_EXPECT_EQ(out_desc.dims[4], int64_t(8));
}

NNOPS_TEST(shape_pooling_unknown_spatial) {
    PoolingAttributes attrs;
    attrs.kernel_shape = {2, 3, 3};
    attrs.stride   = {1, 2, 2};
    attrs.padding  = {0, 1, 1};

    TensorDesc in_desc = td({-1, -1, -1, 8}, DataType::f32, TensorLayout::NHWC);
    const TensorDesc desc_arr[] = {in_desc};
    auto descs = pooling_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(-1));
    NNOPS_EXPECT_EQ(descs[0].dims[2], int64_t(-1));
    NNOPS_EXPECT_EQ(descs[0].dims[3], int64_t(8));
}

NNOPS_TEST(shape_transpose_conv_unknown_spatial) {
    std::array<int64_t, 2> kernel{3, 3};
    std::array<int64_t, 2> stride{2, 2};
    std::array<int64_t, 2> dilation{1, 1};
    std::array<int64_t, 2> padding{1, 1};
    std::array<int64_t, 2> output_padding{0, 0};

    TensorDesc in_desc = td({-1, -1, -1, 4}, DataType::f32, TensorLayout::NHWC);
    TensorDesc wt_desc = td({4, 8, 3, 3});  // [IC, OC/G, KH, KW]
    const TensorDesc desc_arr[] = {in_desc, wt_desc};
    auto descs = transpose_conv2d_output_shape(
        kernel, stride, dilation, padding, padding, output_padding, 1, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(-1));
    NNOPS_EXPECT_EQ(descs[0].dims[2], int64_t(-1));
    NNOPS_EXPECT_EQ(descs[0].dims[3], int64_t(8));
}

NNOPS_TEST(shape_concat_unknown_axis) {
    TensorDesc a_desc = td({-1, 4});
    TensorDesc b_desc = td({5, 4});
    const TensorDesc desc_arr[] = {a_desc, b_desc};

    // Summing a -1 into the concatenated axis must stay unknown.
    auto descs = concat_output_shape(0, desc_arr);
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(-1));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(4));

    // On the other axis the extent is concrete.
    auto side = concat_output_shape(1, desc_arr);
    NNOPS_EXPECT_EQ(side[0].dims[0], int64_t(-1));
    NNOPS_EXPECT_EQ(side[0].dims[1], int64_t(8));
}

NNOPS_TEST(shape_slice_unknown_axis) {
    const std::array<int64_t, 1> starts{0};
    const std::array<int64_t, 1> ends{4};
    const std::array<int64_t, 1> axes{1};
    const std::array<int64_t, 1> steps{1};

    TensorDesc in_desc = td({-1, 8});
    const TensorDesc desc_arr[] = {in_desc};
    auto descs = slice_output_shape(starts, ends, axes, steps, desc_arr);
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(-1));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(4));

    // Slicing the unknown axis cannot produce a concrete extent.
    const std::array<int64_t, 1> axis0{0};
    const std::array<int64_t, 1> end1{1};
    auto unknown = slice_output_shape(starts, end1, axis0, steps, desc_arr);
    NNOPS_EXPECT_EQ(unknown[0].dims[0], int64_t(-1));
}

NNOPS_TEST(shape_broadcast_unknown) {
    EltwiseAttributes attrs;
    TensorDesc a_desc = td({1, -1, 4});
    TensorDesc b_desc = td({1, 5, 1});
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(eltwise_output_desc(attrs, a_desc, b_desc, out_desc),
                    Status::ok);

    NNOPS_EXPECT_EQ(out_desc.dims[0], int64_t(1));
    NNOPS_EXPECT_EQ(out_desc.dims[1], int64_t(-1));
    NNOPS_EXPECT_EQ(out_desc.dims[2], int64_t(4));
}
