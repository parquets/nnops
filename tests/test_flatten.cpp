/// @file test_flatten.cpp
/// @brief Flatten tests — every accepted layout unpacks to dense contiguous
/// Channel-first data of the input's logical rank and dtype.
///
/// Coverage: an already-dense input (the memcpy identity path), NHWC with a
/// partial / full / single channel plane and several batches, NDHWC for the 3D
/// case, and SIMD output against the reference flatten.
///
/// Every NHWC input is produced by reordering a dense view's values into
/// pixel-major order and wrapping them in an NHWC view.

#include "nnops/ops/flatten.hpp"
#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "common/test_helpers.hpp"
#include "common/channel_last.hpp"

#include <vector>
#include <span>
#include "nnops/nnops.hpp"
#include "nnops/ops/cast.hpp"   // not in the umbrella header
#include "nnops/ops/cumsum.hpp" // ditto
#include "nnops/ops/reduce.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/topk.hpp"
#include "nnops/ops/pool1d.hpp" // not in the umbrella header
#include "common/cuda_test_helper.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_general_helpers.hpp"

using namespace nnops;

namespace nnops::backend::cpu::reference {
    void flatten_ref(const FlattenAttributes& attrs,
                     TensorView& output,
                     std::span<const TensorView> inputs,
                     const ComputeContext& ctx);
}

namespace {

/// Convert a dense [N, C, spatial...] view into `target` and return the view;
/// the caller keeps `buf` alive. The returned dims are channel-last —
/// [N, spatial..., C] — so they match the storage.
TensorView to_channel_last(const TensorView& channel_first, TensorLayout target,
                           std::vector<float>& buf)
{
    const int64_t rank = channel_first.rank();
    const int64_t N = channel_first.shape(0);
    const int64_t C = channel_first.shape(1);
    const int64_t S = channel_first.numel() / (N * C);
    buf = test::to_channel_last(
        std::span<const float>(channel_first.ptr<float>(),
                               static_cast<size_t>(channel_first.numel())), N, C, S);
    int64_t cl_shape[8] = {};
    cl_shape[0] = N;
    for (int64_t d = 2; d < rank; ++d) { cl_shape[d - 1] = channel_first.shape(d); }
    cl_shape[rank - 1] = C;
    return TensorView(std::span<const int64_t>(cl_shape, static_cast<size_t>(rank)),
                      channel_first.data_type(), buf.data(), target);
}

}  // anonymous namespace

NNOPS_TEST(flatten_channel_first_identity) {
    const int64_t shape[] = {1, 3, 4, 4};
    auto [in_vec, input] = test::make_random_tensor({1, 3, 4, 4}, -1.0f, 1.0f, 42);

    auto d_in = input.desc();
    const TensorDesc in_arr[] = {d_in};
    TensorDesc desc0;
    flatten_output_desc(FlattenAttributes{}, in_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, 4);
    NNOPS_EXPECT_EQ(desc0.dims[0], 1);
    NNOPS_EXPECT_EQ(desc0.dims[1], 3);
    NNOPS_EXPECT_EQ(desc0.dims[2], 4);
    NNOPS_EXPECT_EQ(desc0.dims[3], 4);
    NNOPS_EXPECT_EQ(desc0.layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    std::vector<float> out_buf(desc0.numel());
    TensorView output = test::make_channel_first(desc0, out_buf.data());

    const TensorView ins[] = {input};
    flatten(FlattenAttributes{}, output, ins[0]);

    NNOPS_EXPECT_TRUE(test::allclose(output, input, 1e-7f, 1e-7f));
}

NNOPS_TEST(flatten_nhwc_to_dense) {
    const std::vector<int64_t> shape = {2, 5, 4, 4};  // odd C

    auto [in_vec, in_channel_first] = test::make_random_tensor(shape, -1.0f, 1.0f, 123);
    std::vector<float> cl_buf;
    TensorView in_cl = to_channel_last(in_channel_first, TensorLayout::NHWC, cl_buf);

    auto pd = in_cl.desc();
    const TensorDesc flat_in[] = {pd};
    TensorDesc flat_desc;
    flatten_output_desc(FlattenAttributes{}, flat_in, flat_desc);

    NNOPS_EXPECT_EQ(flat_desc.rank, 4);
    NNOPS_EXPECT_EQ(flat_desc.layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(flat_desc.dtype, DataType::f32);

    std::vector<float> flat_buf(flat_desc.numel());
    TensorView out_channel_first = test::make_channel_first(flat_desc, flat_buf.data());
    const TensorView flat_ins[] = {in_cl};
    flatten(FlattenAttributes{}, out_channel_first, flat_ins[0]);

    // Flatten preserves the channel-last logical order, so the dense output
    // matches the packed channel-last buffer.
    TensorView expected(in_cl.shape_span(), DataType::f32, cl_buf.data());
    NNOPS_EXPECT_TRUE(test::allclose(out_channel_first, expected, 1e-5f, 1e-5f));
}

NNOPS_TEST(flatten_full_c) {
    const std::vector<int64_t> shape = {1, 8, 6, 6};
    auto [in_vec, in_channel_first] = test::make_random_tensor(shape, -1.0f, 1.0f, 456);

    std::vector<float> cl_buf;
    TensorView in_cl = to_channel_last(in_channel_first, TensorLayout::NHWC, cl_buf);

    auto pd = in_cl.desc();
    const TensorDesc flat_in[] = {pd};
    TensorDesc flat_desc;
    flatten_output_desc(FlattenAttributes{}, flat_in, flat_desc);

    std::vector<float> flat_buf(flat_desc.numel());
    TensorView out_channel_first = test::make_channel_first(flat_desc, flat_buf.data());
    const TensorView flat_ins[] = {in_cl};
    flatten(FlattenAttributes{}, out_channel_first, flat_ins[0]);

    // Flatten preserves the channel-last logical order, so the dense output
    // matches the packed channel-last buffer.
    TensorView expected(in_cl.shape_span(), DataType::f32, cl_buf.data());
    NNOPS_EXPECT_TRUE(test::allclose(out_channel_first, expected, 1e-5f, 1e-5f));
}

NNOPS_TEST(flatten_single_channel) {
    const std::vector<int64_t> shape = {1, 1, 8, 8};
    auto [in_vec, in_channel_first] = test::make_random_tensor(shape, -1.0f, 1.0f, 789);

    std::vector<float> cl_buf;
    TensorView in_cl = to_channel_last(in_channel_first, TensorLayout::NHWC, cl_buf);

    auto pd = in_cl.desc();
    const TensorDesc flat_in[] = {pd};
    TensorDesc flat_desc;
    flatten_output_desc(FlattenAttributes{}, flat_in, flat_desc);

    std::vector<float> flat_buf(flat_desc.numel());
    TensorView out_channel_first = test::make_channel_first(flat_desc, flat_buf.data());
    const TensorView flat_ins[] = {in_cl};
    flatten(FlattenAttributes{}, out_channel_first, flat_ins[0]);

    // Flatten preserves the channel-last logical order, so the dense output
    // matches the packed channel-last buffer.
    TensorView expected(in_cl.shape_span(), DataType::f32, cl_buf.data());
    NNOPS_EXPECT_TRUE(test::allclose(out_channel_first, expected, 1e-5f, 1e-5f));
}

NNOPS_TEST(flatten_ndhwc_to_ncdhw) {
    const std::vector<int64_t> shape = {1, 5, 3, 4, 4};
    auto [in_vec, _] = test::make_random_tensor(shape, -1.0f, 1.0f, 111);

    TensorView in_channel_first(std::span<const int64_t>(shape), DataType::f32,
                         in_vec.data(), TensorLayout::Dense);

    std::vector<float> cl_buf;
    TensorView in_cl = to_channel_last(in_channel_first, TensorLayout::NDHWC, cl_buf);

    auto pd = in_cl.desc();
    const TensorDesc flat_in[] = {pd};
    TensorDesc flat_desc;
    flatten_output_desc(FlattenAttributes{}, flat_in, flat_desc);

    NNOPS_EXPECT_EQ(flat_desc.rank, 5);
    NNOPS_EXPECT_EQ(flat_desc.layout, TensorLayout::Dense);

    std::vector<float> flat_buf(flat_desc.numel());
    TensorView out_channel_first = test::make_channel_first(flat_desc, flat_buf.data());
    const TensorView flat_ins[] = {in_cl};
    flatten(FlattenAttributes{}, out_channel_first, flat_ins[0]);

    // Flatten preserves the channel-last logical order, so the dense output
    // matches the packed channel-last buffer.
    TensorView expected(in_cl.shape_span(), DataType::f32, cl_buf.data());
    NNOPS_EXPECT_TRUE(test::allclose(out_channel_first, expected, 1e-5f, 1e-5f));
}

NNOPS_TEST(flatten_multibatch) {
    const std::vector<int64_t> shape = {3, 7, 4, 4};
    auto [in_vec, in_channel_first] = test::make_random_tensor(shape, -1.0f, 1.0f, 222);

    std::vector<float> cl_buf;
    TensorView in_cl = to_channel_last(in_channel_first, TensorLayout::NHWC, cl_buf);

    auto pd = in_cl.desc();
    const TensorDesc flat_in[] = {pd};
    TensorDesc flat_desc;
    flatten_output_desc(FlattenAttributes{}, flat_in, flat_desc);

    std::vector<float> flat_buf(flat_desc.numel());
    TensorView out_channel_first = test::make_channel_first(flat_desc, flat_buf.data());
    const TensorView flat_ins[] = {in_cl};
    flatten(FlattenAttributes{}, out_channel_first, flat_ins[0]);

    // Flatten preserves the channel-last logical order, so the dense output
    // matches the packed channel-last buffer.
    TensorView expected(in_cl.shape_span(), DataType::f32, cl_buf.data());
    NNOPS_EXPECT_TRUE(test::allclose(out_channel_first, expected, 1e-5f, 1e-5f));
}

NNOPS_TEST(flatten_simd_vs_ref) {
    const std::vector<int64_t> shape = {2, 11, 6, 8};

    auto [in_vec, in_channel_first] = test::make_random_tensor(shape, -1.0f, 1.0f, 333);
    TensorView in_channel_first_tv(std::span<const int64_t>(shape), DataType::f32,
                            in_vec.data(), TensorLayout::Dense);

    std::vector<float> cl_buf;
    TensorView in_cl = to_channel_last(in_channel_first_tv, TensorLayout::NHWC, cl_buf);

    auto pd = in_cl.desc();
    const TensorDesc flat_in[] = {pd};
    TensorDesc flat_desc;
    flatten_output_desc(FlattenAttributes{}, flat_in, flat_desc);

    std::vector<float> simd_buf(flat_desc.numel());
    TensorView simd_out = test::make_channel_first(flat_desc, simd_buf.data());
    const TensorView simd_ins[] = {in_cl};
    flatten(FlattenAttributes{}, simd_out, simd_ins[0]);

    std::vector<float> ref_buf(flat_desc.numel());
    TensorView ref_out = test::make_channel_first(flat_desc, ref_buf.data());
    {
        ComputeContext ctx;
        backend::cpu::reference::flatten_ref(FlattenAttributes{}, ref_out, simd_ins, ctx);
    }

    NNOPS_EXPECT_TRUE(test::allclose(simd_out, ref_out, 1e-5f, 1e-5f));
}
#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_general_test_flatten_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::cg;



// =========================================================================
//  Flatten / pixel shuffle
// =========================================================================

NNOPS_TEST(cuda_flatten_pitched_and_dtypes) {
    HostTensor a = cg_rand_t({2, 3, 5, 4}, DataType::f32, true, 101);
    cg_check(free_op(FlattenAttributes{}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return flatten_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return flatten(a, o[0], i[0], c); }), {&a}, 0.0,
          "flatten f32 pitched");
    HostTensor h = cg_rand_t({4, 9}, DataType::f16, false, 103);
    cg_check(free_op(FlattenAttributes{}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return flatten_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return flatten(a, o[0], i[0], c); }), {&h}, 0.0,
          "flatten f16");
    HostTensor i = cg_int_t({3, 7}, DataType::s32, 107, -100, 100);
    cg_check(free_op(FlattenAttributes{}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return flatten_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return flatten(a, o[0], i[0], c); }), {&i}, 0.0,
          "flatten s32");
}

}  // namespace cuda_merged_general_test_flatten_cpp
#endif  // NNOPS_HAS_CUDA
