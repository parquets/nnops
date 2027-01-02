/// @file test_status.cpp
/// @brief The error contract: Status values, the shared check helpers, and the
///        validate()/compute() failure paths of the operators covered here.
///
/// The point of these tests is that a malformed call *returns*, and returns a
/// specific code — no abort, no out-of-bounds access, no write to the output.
/// Each op case is one rule from one op; together they pin the split between
/// validate() (descriptors only, usable at graph-plan time) and compute()
/// (views, i.e. whether there is data behind the descriptors).

#include "nnops/core/status.hpp"
#include "nnops/detail/validate.hpp"

#include "nnops/ops/activation.hpp"
#include "nnops/ops/attention.hpp"
#include "nnops/ops/concat.hpp"
#include "nnops/ops/conv2d.hpp"
#include "nnops/ops/eltwise.hpp"
#include "nnops/ops/embed.hpp"
#include "nnops/ops/matmul.hpp"
#include "nnops/ops/moe.hpp"
#include "nnops/ops/permute.hpp"
#include "nnops/ops/slice.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/topk.hpp"
#include "ops/validate_api.hpp"

#include "common/test_harness.hpp"
#ifdef NNOPS_HAS_CUDA
#include "backend/cuda/common/cuda_status.hpp"
#endif

#include <cstring>
#include <span>
#include <string>
#include <vector>

using namespace nnops;
using nnops::detail::check_counts;
using nnops::detail::check_rank;
using nnops::detail::check_views;

namespace {

TensorDesc desc_of(std::initializer_list<int64_t> dims,
                   DataType dtype = DataType::f32,
                   TensorLayout layout = TensorLayout::Dense)
{
    TensorDesc d;
    d.rank = static_cast<int64_t>(dims.size());
    for (int64_t v : dims) { d.dims.push_back(v); }
    d.dtype = dtype;
    d.layout = layout;
    return d;
}

}  // namespace

// ============================================================
// The value type itself
// ============================================================

NNOPS_TEST(status_value_type) {
    NNOPS_EXPECT_EQ(static_cast<uint8_t>(Status::ok), 0);
    NNOPS_EXPECT_TRUE(is_ok(Status::ok));
    NNOPS_EXPECT_TRUE(!is_error(Status::ok));
    NNOPS_EXPECT_TRUE(is_error(Status::invalid_argument));
    NNOPS_EXPECT_TRUE(is_error(Status::unsupported));
    NNOPS_EXPECT_TRUE(is_error(Status::not_initialized));
    NNOPS_EXPECT_TRUE(is_error(Status::out_of_memory));
    NNOPS_EXPECT_TRUE(is_error(Status::internal));
    NNOPS_EXPECT_TRUE(is_error(Status::device_error));

    NNOPS_EXPECT_EQ(std::string(to_string(Status::ok)), std::string("ok"));
    NNOPS_EXPECT_EQ(std::string(to_string(Status::invalid_argument)),
                    std::string("invalid_argument"));
    NNOPS_EXPECT_EQ(std::string(to_string(Status::unsupported)),
                    std::string("unsupported"));
    NNOPS_EXPECT_EQ(std::string(to_string(Status::not_initialized)),
                    std::string("not_initialized"));
    NNOPS_EXPECT_EQ(std::string(to_string(Status::out_of_memory)),
                    std::string("out_of_memory"));
    NNOPS_EXPECT_EQ(std::string(to_string(Status::internal)),
                    std::string("internal"));
    NNOPS_EXPECT_EQ(std::string(to_string(Status::device_error)),
                    std::string("device_error"));
}

#ifdef NNOPS_HAS_CUDA
NNOPS_TEST(status_cuda_error_mapping) {
    using nnops::backend::cuda::cuda_error_status;
    NNOPS_EXPECT_TRUE(cuda_error_status(cudaSuccess) == Status::ok);
    NNOPS_EXPECT_TRUE(cuda_error_status(cudaErrorMemoryAllocation) == Status::out_of_memory);
    NNOPS_EXPECT_TRUE(cuda_error_status(cudaErrorInvalidValue) == Status::invalid_argument);
    NNOPS_EXPECT_TRUE(cuda_error_status(cudaErrorInvalidConfiguration) == Status::invalid_argument);
    NNOPS_EXPECT_TRUE(cuda_error_status(cudaErrorNotSupported) == Status::unsupported);
    NNOPS_EXPECT_TRUE(cuda_error_status(cudaErrorInvalidDeviceFunction) == Status::unsupported);
    NNOPS_EXPECT_TRUE(cuda_error_status(cudaErrorLaunchOutOfResources) == Status::unsupported);
    NNOPS_EXPECT_TRUE(cuda_error_status(cudaErrorNoDevice) == Status::not_initialized);
    NNOPS_EXPECT_TRUE(cuda_error_status(cudaErrorInitializationError) == Status::not_initialized);
    NNOPS_EXPECT_TRUE(cuda_error_status(cudaErrorIllegalAddress) == Status::device_error);
    NNOPS_EXPECT_TRUE(cuda_error_status(cudaErrorLaunchFailure) == Status::device_error);
    NNOPS_EXPECT_TRUE(cuda_error_status(cudaErrorUnknown) == Status::device_error);
}
#endif

// ============================================================
// The shared check helpers
// ============================================================

NNOPS_TEST(status_helpers) {
    // check_counts: [min, max] on inputs, a floor on outputs.
    NNOPS_EXPECT_TRUE(is_ok(check_counts(1, 1, 1, 1, 1)));
    NNOPS_EXPECT_TRUE(is_error(check_counts(0, 1, 1, 1, 1)));
    NNOPS_EXPECT_TRUE(is_error(check_counts(2, 1, 1, 1, 1)));
    NNOPS_EXPECT_TRUE(is_error(check_counts(1, 0, 1, 1, 1)));
    // An unbounded max accepts any count at or above the minimum.
    NNOPS_EXPECT_TRUE(is_ok(check_counts(9, 1, 2)));
    NNOPS_EXPECT_TRUE(is_error(check_counts(1, 1, 2)));

    // check_rank: hi < 0 means unbounded above.
    NNOPS_EXPECT_TRUE(is_ok(check_rank(2, 2)));
    NNOPS_EXPECT_TRUE(is_ok(check_rank(4, 2)));
    NNOPS_EXPECT_TRUE(is_error(check_rank(1, 2)));
    NNOPS_EXPECT_TRUE(is_ok(check_rank(3, 1, 3)));
    NNOPS_EXPECT_TRUE(is_error(check_rank(4, 1, 3)));

    // The extra parentheses keep the template's comma out of the macro's
    // argument list.
    NNOPS_EXPECT_TRUE((detail::dtype_in<DataType::f32, DataType::f16>(Backend::CPU, DataType::f16)));
    NNOPS_EXPECT_TRUE((!detail::dtype_in<DataType::f32, DataType::f16>(Backend::CPU, DataType::s8)));

    NNOPS_EXPECT_TRUE(is_ok(detail::require(true)));
    NNOPS_EXPECT_TRUE(detail::require(false) == Status::invalid_argument);
    NNOPS_EXPECT_TRUE(detail::require(false, Status::unsupported) ==
                      Status::unsupported);

    // check_views adds "there is data behind the descriptor" to the counts.
    const int64_t shape[] = {4};
    float buf[4] = {};
    TensorView live(shape, DataType::f32, buf);
    TensorView empty;
    TensorView outs[1] = {live};
    const TensorView two_live[2] = {live, live};
    const TensorView one_live[1] = {live};
    const TensorView one_empty[1] = {empty};
    NNOPS_EXPECT_TRUE(is_ok(check_views(Backend::CPU, outs, one_live, 1, 1, 1)));
    NNOPS_EXPECT_TRUE(check_views(Backend::CPU, outs, one_empty, 1, 1, 1) ==
                      Status::invalid_argument);
    NNOPS_EXPECT_TRUE(check_views(Backend::CPU, outs, two_live, 1, 1, 1) ==
                      Status::invalid_argument);
    TensorView empty_outs[1] = {empty};
    NNOPS_EXPECT_TRUE(check_views(Backend::CPU, empty_outs, one_live, 1, 1, 1) ==
                      Status::invalid_argument);
}

// ============================================================
// validate() from descriptors alone — the graph-plan path
// ============================================================

NNOPS_TEST(status_validate_descriptors_only) {
    // No data anywhere in this test: every call goes through the descriptor
    // overload, which is what a graph engine runs before allocating buffers.

    // MatMul with mismatched inner dimensions.
    {
        const TensorDesc in[] = {desc_of({4, 8}), desc_of({16, 32})};
        const TensorDesc out[] = {desc_of({4, 32})};
        NNOPS_EXPECT_TRUE(matmul_validate(MatMulAttributes{}, in, out) ==
                          Status::invalid_argument);

        const TensorDesc ok_in[] = {desc_of({4, 8}), desc_of({8, 32})};
        NNOPS_EXPECT_TRUE(matmul_validate(MatMulAttributes{}, ok_in, out) == Status::ok);

        // A rank-1 operand has no inner dimension to multiply.
        const TensorDesc vec_in[] = {desc_of({8}), desc_of({8, 32})};
        NNOPS_EXPECT_TRUE(matmul_validate(MatMulAttributes{}, vec_in, out) ==
                          Status::invalid_argument);
    }

    // Permute: one entry per axis, and the output is the permuted input shape.
    {
        const int64_t p_short[] = {2, 1};   // the input below has rank 3
        PermuteAttributes attrs;
        attrs.perm = std::span<const int64_t>(p_short, 2);
        const TensorDesc in[] = {desc_of({2, 3, 4})};
        const TensorDesc out[] = {desc_of({3, 2, 4})};
        NNOPS_EXPECT_TRUE(permute_validate(attrs, in, out) == Status::invalid_argument);
    }
    {
        const int64_t p[] = {2, 0, 1};
        PermuteAttributes attrs;
        attrs.perm = std::span<const int64_t>(p, 3);
        const TensorDesc in[] = {desc_of({2, 3, 4})};
        const TensorDesc good[] = {desc_of({4, 2, 3})};
        const TensorDesc bad[] = {desc_of({4, 3, 2})};
        NNOPS_EXPECT_TRUE(permute_validate(attrs, in, good) == Status::ok);
        NNOPS_EXPECT_TRUE(permute_validate(attrs, in, bad) == Status::invalid_argument);
    }

    // Slice: starts/ends/axes must be the same length, and the declared output
    // must be what those ranges produce.
    {
        SliceAttributes attrs;
        attrs.axes = {1};
        attrs.starts = {1};
        attrs.ends = {3};
        attrs.steps = {1, 2};   // one step too many
        const TensorDesc in[] = {desc_of({2, 6})};
        const TensorDesc out[] = {desc_of({2, 2})};
        NNOPS_EXPECT_TRUE(slice_validate(attrs, in, out) == Status::invalid_argument);
    }
    {
        SliceAttributes attrs;
        attrs.axes = {1};
        attrs.starts = {1};
        attrs.ends = {3};
        const TensorDesc in[] = {desc_of({2, 6})};
        const TensorDesc good[] = {desc_of({2, 2})};
        const TensorDesc bad[] = {desc_of({2, 3})};
        NNOPS_EXPECT_TRUE(slice_validate(attrs, in, good) == Status::ok);
        NNOPS_EXPECT_TRUE(slice_validate(attrs, in, bad) == Status::invalid_argument);
    }

    // Embed: non-integer indices are malformed; an unknown weight dtype is unsupported.
    {
        const TensorDesc bad_idx[] = {desc_of({8, 4}), desc_of({2}, DataType::f32)};
        const TensorDesc out[] = {desc_of({2, 4})};
        NNOPS_EXPECT_TRUE(embed_validate(EmbedAttributes{}, bad_idx, out) == Status::invalid_argument);

        const TensorDesc s32_idx[] = {desc_of({8, 4}), desc_of({2}, DataType::s32)};
        NNOPS_EXPECT_TRUE(embed_validate(EmbedAttributes{}, s32_idx, out) == Status::ok);

        const TensorDesc odd_w[] = {desc_of({8, 4}, DataType::s32), desc_of({2}, DataType::s64)};
        NNOPS_EXPECT_TRUE(embed_validate(EmbedAttributes{}, odd_w, out) == Status::unsupported);
    }

    // Softmax runs on either regular layout — the walk is stride-driven — but
    // not on a weight tag, and a quantized input has no route at all.
    {
        const TensorDesc dense[] = {desc_of({2, 8}, DataType::f32)};
        const TensorDesc dense_out[] = {desc_of({2, 8}, DataType::f32)};
        NNOPS_EXPECT_TRUE(softmax_validate(SoftmaxAttributes{}, dense, dense_out) == Status::ok);

        const TensorDesc cl[] = {desc_of({2, 8}, DataType::f32, TensorLayout::NHWC)};
        const TensorDesc cl_out[] = {desc_of({2, 8}, DataType::f32, TensorLayout::NHWC)};
        NNOPS_EXPECT_TRUE(softmax_validate(SoftmaxAttributes{}, cl, cl_out) == Status::ok);

        const TensorDesc wt[] = {desc_of({2, 8}, DataType::f32, TensorLayout::HWIO)};
        const TensorDesc wt_out[] = {desc_of({2, 8}, DataType::f32, TensorLayout::HWIO)};
        NNOPS_EXPECT_TRUE(softmax_validate(SoftmaxAttributes{}, wt, wt_out) == Status::unsupported);

        // Note that a descriptor has no quant parameters — they live on the
        // view — so this rule keys off the dtype alone.
        const TensorDesc q[] = {desc_of({2, 8}, DataType::s8, TensorLayout::NHWC)};
        const TensorDesc q_out[] = {desc_of({2, 8}, DataType::f32, TensorLayout::NHWC)};
        NNOPS_EXPECT_TRUE(softmax_validate(SoftmaxAttributes{}, q, q_out) == Status::unsupported);
    }
}

// ============================================================
// compute(): the view-level rules and the per-op contracts
// ============================================================

NNOPS_TEST(status_input_count) {
    // Every op counts its tensors before it looks at them. An empty view is a
    // valid "wrong count" probe: the count decides, nothing is dereferenced.
    const TensorView none;
    TensorView out[2] = {none, none};
    const TensorView in1[1] = {none};
    const TensorView in2[2] = {none, none};
    const TensorView in3[3] = {none, none, none};
    const TensorView in4[4] = {none, none, none, none};
    const TensorView in9[9] = {none, none, none, none, none,
                               none, none, none, none};
    const std::span<TensorView> one_out(out, 1);

    // Fixed arity is the signature's now; a missing operand is an empty view,
    // which the view gate refuses before any kernel sees it.
    {
        TensorView out0 = none;
        NNOPS_EXPECT_TRUE(activation(ActivationAttributes{}, out0, none, {}) ==
                          Status::invalid_argument);
        NNOPS_EXPECT_TRUE(eltwise(EltwiseAttributes{}, out0, none, {}) ==
                          Status::invalid_argument);
    }
    {
        // The fixed-arity call has no "too few operands": a missing operand is
        // an empty view, which the view gate refuses before any kernel sees it.
        TensorView out0 = none;
        NNOPS_EXPECT_TRUE(matmul(MatMulAttributes{}, out0, in1[0], {}, {}) ==
                          Status::invalid_argument);
    }
    {
        // A fixed-arity call — input, weight, optional bias — so the count is
        // the signature's. An empty operand is caught by the view check.
        TensorView out0 = none;
        NNOPS_EXPECT_TRUE(conv2d(Conv2DAttributes{}, out0, none, none, {}, {}) ==
                          Status::invalid_argument);
    }
    (void)in4;
    {
        // Concat is variadic but needs at least two.
        TensorView out0 = none;
        NNOPS_EXPECT_TRUE(concat(ConcatAttributes{}, out0,
                                 std::span<const TensorView>(in1)) ==
                          Status::invalid_argument);
    }
    {
        // TopK writes values and indices: with a fixed arity the "short list"
        // is gone, and an empty output view is what the gate refuses.
        TensorView values = none;
        TensorView indices = none;
        NNOPS_EXPECT_TRUE(topk(TopKAttributes{}, values, indices, in1[0]) ==
                          Status::invalid_argument);
    }
    {
        // attention(): query, key and value are mandatory slots; naming none of
        // them is refused before any kernel sees the call.
        NNOPS_EXPECT_TRUE(attention(AttentionAttributes{}, one_out[0], AttentionInputs{}) ==
                          Status::invalid_argument);
    }
    {
        // MoE: the required slots are checked by name; a missing one is an
        // empty view. An all-empty call fails whichever slot is looked at first.
        TensorView out0 = none;
        NNOPS_EXPECT_TRUE(moe(MoEAttributes{}, out0, MoEInputs{}) ==
                          Status::invalid_argument);
    }
}

NNOPS_TEST(status_empty_view) {
    // Right count, placeholder data: a descriptor may legitimately carry none
    // (an optional input, a plan), but a call that reaches a kernel may not.
    const int64_t shape[] = {4};
    float buf[4] = {};
    TensorView live(shape, DataType::f32, buf);
    TensorView empty;

    TensorView out[1] = {live};
    const TensorView in_empty[1] = {empty};
    const TensorView in_live[1] = {live};
    const std::span<TensorView> outs(out, 1);

    NNOPS_EXPECT_TRUE(activation(ActivationAttributes{}, out[0], in_empty[0], {}) ==
                      Status::invalid_argument);

    TensorView empty_out[1] = {empty};
    NNOPS_EXPECT_TRUE(activation(ActivationAttributes{}, empty_out[0], in_live[0], {}) ==
                      Status::invalid_argument);

    // The same shapes with data on both sides run.
    NNOPS_EXPECT_TRUE(activation(ActivationAttributes{}, out[0], in_live[0], {}) ==
                      Status::ok);
}

NNOPS_TEST(status_topk_rules) {
    // k and the axis are descriptor-level rules: validate() catches them, so a
    // release build never reads past the axis or sizes the output wrongly.
    const TensorDesc in[] = {desc_of({2, 5})};
    const TensorDesc out[] = {desc_of({2, 1}), desc_of({2, 1})};

    TopKAttributes attrs;
    attrs.k = 0;
    NNOPS_EXPECT_TRUE(topk_validate(attrs, in, out) ==
                      Status::invalid_argument);

    attrs.k = 6;   // the last axis holds 5
    NNOPS_EXPECT_TRUE(topk_validate(attrs, in, out) ==
                      Status::invalid_argument);

    attrs.k = 5;
    attrs.axis = 2;   // rank is 2
    NNOPS_EXPECT_TRUE(topk_validate(attrs, in, out) ==
                      Status::invalid_argument);

    attrs.axis = -1;   // wraps to axis 1
    attrs.k = 3;
    // The indices output is always s64: the kernel writes int64 slots.
    const TensorDesc out3[] = {desc_of({2, 3}), desc_of({2, 3}, DataType::s64)};
    NNOPS_EXPECT_TRUE(topk_validate(attrs, in, out3) ==
                      Status::ok);
}

NNOPS_TEST(status_unsupported_dtype) {
    // A well-formed call with no kernel is "unsupported", not malformed.
    {
        // A is f32 and B is s32: the fp route wants B in A's type (or a block
        // type), and the int8 route wants A in int8. Neither applies.
        const int64_t a_shape[] = {4, 8};
        const int64_t b_shape[] = {8, 16};
        const int64_t o_shape[] = {4, 16};
        float a[32] = {};
        std::vector<int32_t> b(128, 0);
        float out_buf[64] = {};
        TensorView a_v(a_shape, DataType::f32, a);
        TensorView b_v(b_shape, DataType::s32, b.data());
        TensorView out_v(o_shape, DataType::f32, out_buf);
        NNOPS_EXPECT_TRUE(matmul(MatMulAttributes{}, out_v, a_v, b_v, {}) ==
                          Status::unsupported);
    }
    {
        // Embed with an s32 weight: valid shape, no kernel.
        const int64_t w_shape[] = {8, 4};
        const int64_t i_shape[] = {2};
        const int64_t o_shape[] = {2, 4};
        std::vector<int32_t> w(32, 0);
        int64_t idx[2] = {0, 1};
        float out_buf[8] = {};
        TensorView w_v(w_shape, DataType::s32, w.data());
        TensorView i_v(i_shape, DataType::s64, idx);
        TensorView o_v(o_shape, DataType::f32, out_buf);
        NNOPS_EXPECT_TRUE(embed(EmbedAttributes{}, o_v, w_v, i_v) == Status::unsupported);
    }
}

NNOPS_TEST(status_missing_backend_kernel) {
    // An op for a backend with no kernel is constructible; the failure surfaces
    // at compute() as unsupported. (Vulkan has kernels for eltwise and unary only.)
    const int64_t shape[] = {4};
    float buf[4] = {};
    TensorView live(shape, DataType::f32, buf);

    ComputeContext vulkan_ctx;
    vulkan_ctx.backend = Backend::Vulkan;
    NNOPS_EXPECT_TRUE(activation(ActivationAttributes{}, live, live, {}, vulkan_ctx) ==
                      Status::unsupported);

    // The CPU route of the same op runs.
    NNOPS_EXPECT_TRUE(activation(ActivationAttributes{}, live, live, {}) == Status::ok);
}

NNOPS_TEST(status_output_untouched_on_error) {
    // A rejected call leaves the output exactly as it found it, so a caller can
    // retry with a corrected call without re-zeroing the destination.
    const int64_t a_shape[] = {4, 8};
    const int64_t b_shape[] = {16, 32};   // K mismatch: 8 vs 16
    const int64_t o_shape[] = {4, 32};

    float a[32], out_buf[128];
    float b[16 * 32];
    for (float& v : a) { v = 1.0f; }
    for (float& v : b) { v = 1.0f; }
    for (float& v : out_buf) { v = -7.0f; }

    TensorView a_v(a_shape, DataType::f32, a);
    TensorView b_v(b_shape, DataType::f32, b);
    TensorView out_v(o_shape, DataType::f32, out_buf);
    NNOPS_EXPECT_TRUE(matmul(MatMulAttributes{}, out_v, a_v, b_v, {}) ==
                      Status::invalid_argument);
    for (float v : out_buf) { NNOPS_EXPECT_EQ(v, -7.0f); }
}

NNOPS_TEST(status_valid_calls_return_ok) {
    // The happy path of the ops whose checks are more than a count: the same
    // descriptors that validate() accepted must run clean.
    {
        const int64_t a_shape[] = {4, 8};
        const int64_t b_shape[] = {8, 16};
        const int64_t o_shape[] = {4, 16};
        float a[32], b[128], o[64];
        for (float& v : a) { v = 1.0f; }
        for (float& v : b) { v = 1.0f; }
        for (float& v : o) { v = 0.0f; }
        TensorView a_v(a_shape, DataType::f32, a);
        TensorView b_v(b_shape, DataType::f32, b);
        TensorView o_v(o_shape, DataType::f32, o);
        NNOPS_EXPECT_TRUE(matmul(MatMulAttributes{}, o_v, a_v, b_v, {}) == Status::ok);
        for (float v : o) { NNOPS_EXPECT_NEAR(v, 8.0f, 1e-5f); }
    }
    {
        SliceAttributes attrs;
        attrs.axes = {1};
        attrs.starts = {1};
        attrs.ends = {3};
        const int64_t in_shape[] = {2, 6};
        const int64_t o_shape[] = {2, 2};
        float x[12], o[4];
        for (int i = 0; i < 12; ++i) { x[i] = static_cast<float>(i); }
        TensorView x_v(in_shape, DataType::f32, x);
        TensorView o_v(o_shape, DataType::f32, o);
        NNOPS_EXPECT_TRUE(slice(attrs, o_v, x_v) == Status::ok);
        NNOPS_EXPECT_EQ(o[0], 1.0f);
        NNOPS_EXPECT_EQ(o[1], 2.0f);
        NNOPS_EXPECT_EQ(o[2], 7.0f);
        NNOPS_EXPECT_EQ(o[3], 8.0f);
    }
    {
        // Permute along the same path.
        const int64_t p[] = {1, 0};
        PermuteAttributes attrs;
        attrs.perm = std::span<const int64_t>(p, 2);
        const int64_t in_shape[] = {2, 3};
        const int64_t o_shape[] = {3, 2};
        float x[6] = {0, 1, 2, 3, 4, 5};
        float o[6] = {};
        TensorView x_v(in_shape, DataType::f32, x);
        TensorView o_v(o_shape, DataType::f32, o);
        NNOPS_EXPECT_TRUE(permute(attrs, o_v, x_v) == Status::ok);
        const float expected[6] = {0, 3, 1, 4, 2, 5};
        for (int i = 0; i < 6; ++i) { NNOPS_EXPECT_EQ(o[i], expected[i]); }
    }
}
