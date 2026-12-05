/// @file test_cuda_channel_shuffle.cpp
/// @brief CUDA ChannelShuffle against the CPU backend.
///
/// Every case builds its inputs, runs the operator on both backends over the
/// same bytes and compares them byte for byte. A shuffle only moves elements,
/// so identity is the right bar — and it covers f16 and the integer dtypes
/// without a widening pass.
///
/// Both storage shapes are pinned: a channel-first (Dense) tensor copies whole
/// channel planes and is built with a padded row pitch, while a channel-last
/// (NHWC/NDHWC) one walks pixels and must stay dense (its strides ignore the
/// pitch). The concat-fused form (two inputs), `groups == 1` (a plain concat)
/// and a grouped count that does not divide the channel total are covered too.
///
/// Only compiled under NNOPS_HAS_CUDA.

#include "nnops/ops/channel_shuffle.hpp"

#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/cuda_test_helper.hpp"

#include <span>
#include <vector>

#ifdef NNOPS_HAS_CUDA

using namespace nnops;
using namespace nnops::test;

namespace {

/// One call's inputs: shapes, dtypes and the storage order they were built in.
struct ShuffleInputs {
    std::vector<std::vector<int64_t>> shapes;
    std::vector<DataType> dtypes;
    TensorLayout layout = TensorLayout::Dense;
    bool padded = false;
};

std::vector<HostTensor> make_inputs(const ShuffleInputs& spec)
{
    std::vector<HostTensor> out;
    for (size_t i = 0; i < spec.shapes.size(); ++i) {
        const DataType dt = spec.dtypes[i];
        if (dt == DataType::s8 || dt == DataType::u8) {
            HostTensor t = make_host_int(spec.shapes[i], dt, 41 + i, -40, 60);
            out.push_back(std::move(t));
        } else {
            HostTensor t = make_host_random(spec.shapes[i], dt, spec.padded, 41 + i, -1.0f,
                                            1.0f, spec.layout);
            out.push_back(std::move(t));
        }
    }
    return out;
}

BackendOp shuffle_op(int64_t groups)
{
    ChannelShuffleAttributes attrs;
    attrs.groups = groups;
    return free_op(
        attrs,
        [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) {
            return channel_shuffle_output_desc(at, d, o);
        },
        [](const auto& at, std::span<TensorView> o, std::span<const TensorView> i,
           const ComputeContext& c) { return channel_shuffle(at, o[0], i, c); });
}

void run(const ShuffleInputs& spec, int64_t groups, const char* what)
{
    std::vector<HostTensor> ins = make_inputs(spec);
    run_op_both(shuffle_op(groups), std::span<const HostTensor>(ins), what);
}

} // anonymous namespace

// ============================================================
// Channel-first: whole channel planes
// ============================================================

NNOPS_TEST(cuda_channel_shuffle_dense) {
    // One input, a grouped shuffle. The padded pitch is what the plane walk's
    // row stride has to honour.
    {
        ShuffleInputs s;
        s.shapes = {{1, 58, 5, 7}};
        s.dtypes = {DataType::f32};
        s.padded = true;
        run(s, 2, "cuda_channel_shuffle_dense");
    }
    // The ShuffleNet block: two branch planes joined and shuffled at once.
    {
        ShuffleInputs s;
        s.shapes = {{1, 58, 6, 5}, {1, 58, 6, 5}};
        s.dtypes = {DataType::f16, DataType::f16};
        s.padded = true;
        run(s, 2, "cuda_channel_shuffle_dense_concat");
    }
    // groups == 1 is a plain channel concat, with unequal channel counts.
    {
        ShuffleInputs s;
        s.shapes = {{1, 5, 3, 2}, {1, 7, 3, 2}};
        s.dtypes = {DataType::f32, DataType::f32};
        s.padded = true;
        run(s, 1, "cuda_channel_shuffle_dense_groups_one");
    }
}

// ============================================================
// Channel-last: pixels and their channel vectors
// ============================================================

NNOPS_TEST(cuda_channel_shuffle_nhwc) {
    {
        ShuffleInputs s;
        s.shapes = {{1, 5, 4, 116}};
        s.dtypes = {DataType::f32};
        s.layout = TensorLayout::NHWC;
        run(s, 2, "cuda_channel_shuffle_nhwc");
    }
    {
        ShuffleInputs s;
        s.shapes = {{1, 5, 4, 58}, {1, 5, 4, 58}};
        s.dtypes = {DataType::f16, DataType::f16};
        s.layout = TensorLayout::NHWC;
        run(s, 2, "cuda_channel_shuffle_nhwc_concat");
    }
    // groups == 2 with an odd half: the vector zip covers pairs two at a time,
    // so the last pair takes the scalar tail.
    {
        ShuffleInputs s;
        s.shapes = {{1, 5, 4, 29}, {1, 5, 4, 29}};
        s.dtypes = {DataType::f32, DataType::f32};
        s.layout = TensorLayout::NHWC;
        run(s, 2, "cuda_channel_shuffle_nhwc_odd_half");
    }
    // Three groups over a channel count that is not its multiple, and a
    // rank-3 pixel walk.
    {
        ShuffleInputs s;
        s.shapes = {{2, 9, 30}, {2, 9, 30}};
        s.dtypes = {DataType::f32, DataType::f32};
        s.layout = TensorLayout::NHWC;
        run(s, 3, "cuda_channel_shuffle_nhwc_three_groups");
    }
}

// ============================================================
// Movement dtypes: the bytes never change
// ============================================================

NNOPS_TEST(cuda_channel_shuffle_int_dtypes) {
    for (DataType dt : {DataType::s8, DataType::u8, DataType::s32}) {
        ShuffleInputs s;
        s.shapes = {{1, 24, 3, 3}, {1, 24, 3, 3}};
        s.dtypes = {dt, dt};
        s.padded = true;
        run(s, 2, "cuda_channel_shuffle_int");
    }
}

#endif  // NNOPS_HAS_CUDA
