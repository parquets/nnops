/// @file test_channel_shuffle.cpp
/// @brief ChannelShuffle — the grouped channel permutation, and the branch
///        concat fused into it.
///
/// The reference is a direct index walk: output channel c reads the
/// concatenated channel (c % G)·(C/G) + c/G, which is the torch/torchvision
/// shuffle. The op only moves elements, so every case must match bit-exactly.

#include "nnops/ops/channel_shuffle.hpp"
#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"
#include "common/test_helpers.hpp"

#include <cmath>
#include <span>
#include <vector>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_test_helper.hpp"

using namespace nnops;

namespace {

/// For each output channel: owning input and channel inside it.
struct Mapping {
    std::vector<int64_t> owner;
    std::vector<int64_t> channel;
    int64_t channels = 0;
};

Mapping mapping_of(const std::vector<int64_t>& in_channels, int64_t groups)
{
    Mapping m;
    for (const int64_t c : in_channels) {
        m.channels += c;
    }
    const int64_t per_group = m.channels / groups;
    std::vector<int64_t> owner_of(static_cast<size_t>(m.channels));
    std::vector<int64_t> channel_of(static_cast<size_t>(m.channels));
    int64_t owner = 0;
    int64_t start = 0;
    for (int64_t source = 0; source < m.channels; ++source) {
        while (source >= start + in_channels[static_cast<size_t>(owner)]) {
            start += in_channels[static_cast<size_t>(owner)];
            ++owner;
        }
        owner_of[static_cast<size_t>(source)] = owner;
        channel_of[static_cast<size_t>(source)] = source - start;
    }
    m.owner.resize(static_cast<size_t>(m.channels));
    m.channel.resize(static_cast<size_t>(m.channels));
    for (int64_t c = 0; c < m.channels; ++c) {
        const int64_t source = (c % groups) * per_group + c / groups;
        m.owner[static_cast<size_t>(c)] = owner_of[static_cast<size_t>(source)];
        m.channel[static_cast<size_t>(c)] = channel_of[static_cast<size_t>(source)];
    }
    return m;
}

/// Channel-first reference: one contiguous plane of `inner` per (n, channel).
std::vector<float> reference_planes(const std::vector<std::vector<float>>& ins,
                                    const std::vector<int64_t>& in_channels, int64_t inner,
                                    int64_t groups)
{
    const Mapping m = mapping_of(in_channels, groups);
    const int64_t batch = static_cast<int64_t>(ins[0].size()) / (in_channels[0] * inner);
    std::vector<float> out(static_cast<size_t>(batch * m.channels * inner));
    for (int64_t n = 0; n < batch; ++n) {
        for (int64_t c = 0; c < m.channels; ++c) {
            const size_t owner = static_cast<size_t>(m.owner[static_cast<size_t>(c)]);
            const int64_t src = (n * in_channels[owner] +
                                 m.channel[static_cast<size_t>(c)]) * inner;
            const int64_t dst = (n * m.channels + c) * inner;
            for (int64_t e = 0; e < inner; ++e) {
                out[static_cast<size_t>(dst + e)] =
                    ins[owner][static_cast<size_t>(src + e)];
            }
        }
    }
    return out;
}

/// Channel-last reference: one channel vector per pixel.
std::vector<float> reference_pixels(const std::vector<std::vector<float>>& ins,
                                    const std::vector<int64_t>& in_channels, int64_t pixels,
                                    int64_t groups)
{
    const Mapping m = mapping_of(in_channels, groups);
    std::vector<float> out(static_cast<size_t>(pixels * m.channels));
    for (int64_t p = 0; p < pixels; ++p) {
        for (int64_t c = 0; c < m.channels; ++c) {
            const size_t owner = static_cast<size_t>(m.owner[static_cast<size_t>(c)]);
            out[static_cast<size_t>(p * m.channels + c)] =
                ins[owner][static_cast<size_t>(p * in_channels[owner] +
                                               m.channel[static_cast<size_t>(c)])];
        }
    }
    return out;
}

std::vector<float> run_op(const std::vector<std::vector<int64_t>>& shapes,
                          const std::vector<std::vector<float>>& ins, int64_t groups,
                          TensorLayout layout, std::vector<int64_t>& out_shape)
{
    std::vector<TensorView> views;
    std::vector<TensorDesc> descs;
    for (size_t i = 0; i < ins.size(); ++i) {
        TensorView v(std::span<const int64_t>(shapes[i].data(), shapes[i].size()),
                     DataType::f32, const_cast<float*>(ins[i].data()), layout);
        views.push_back(v);
        descs.push_back(v.desc());
    }
    ChannelShuffleAttributes attrs;
    attrs.groups = groups;
    TensorDesc out_desc;
    const Status status = channel_shuffle_output_desc(attrs, descs, out_desc);
    NNOPS_EXPECT_EQ(status, Status::ok);
    out_shape.assign(out_desc.dims.begin(), out_desc.dims.begin() + out_desc.rank);
    std::vector<float> out(static_cast<size_t>(out_desc.numel()));
    TensorView out_view(std::span<const int64_t>(out_shape.data(), out_shape.size()),
                        DataType::f32, out.data(), layout);
    ComputeContext ctx;
    NNOPS_EXPECT_EQ(channel_shuffle(attrs, out_view, views, ctx), Status::ok);
    return out;
}

bool bit_equal(const std::vector<float>& a, const std::vector<float>& b)
{
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return true;
}

} // anonymous namespace

NNOPS_TEST(channel_shuffle_dense_single) {
    constexpr int64_t C = 58, H = 5, W = 7;
    auto [buf, _] = test::make_random_tensor({1, C, H, W}, -1.0f, 1.0f, 1);
    std::vector<std::vector<float>> ins{buf};
    std::vector<std::vector<int64_t>> shapes{{1, C, H, W}};
    std::vector<int64_t> out_shape;
    const std::vector<float> out = run_op(shapes, ins, 2, TensorLayout::Dense, out_shape);
    NNOPS_EXPECT_EQ(out_shape[1], C);
    NNOPS_EXPECT_TRUE(bit_equal(out, reference_planes(ins, {C}, H * W, 2)));
}

NNOPS_TEST(channel_shuffle_dense_concat) {
    // The ShuffleNet block: two branch planes joined on the channel axis and
    // the pair shuffled, without materializing the concat.
    constexpr int64_t A = 58, B = 58, H = 6, W = 5;
    auto [a, _a] = test::make_random_tensor({1, A, H, W}, -1.0f, 1.0f, 2);
    auto [b, _b] = test::make_random_tensor({1, B, H, W}, -2.0f, 2.0f, 3);
    std::vector<std::vector<float>> ins{a, b};
    std::vector<std::vector<int64_t>> shapes{{1, A, H, W}, {1, B, H, W}};
    std::vector<int64_t> out_shape;
    const std::vector<float> out = run_op(shapes, ins, 2, TensorLayout::Dense, out_shape);
    NNOPS_EXPECT_EQ(out_shape[1], A + B);
    NNOPS_EXPECT_TRUE(bit_equal(out, reference_planes(ins, {A, B}, H * W, 2)));
}

NNOPS_TEST(channel_shuffle_nhwc_single) {
    constexpr int64_t C = 116, H = 5, W = 4;
    auto [buf, _] = test::make_random_tensor({1, H, W, C}, -1.0f, 1.0f, 4);
    std::vector<std::vector<float>> ins{buf};
    std::vector<std::vector<int64_t>> shapes{{1, H, W, C}};
    std::vector<int64_t> out_shape;
    const std::vector<float> out = run_op(shapes, ins, 2, TensorLayout::NHWC, out_shape);
    NNOPS_EXPECT_EQ(out_shape[3], C);
    NNOPS_EXPECT_TRUE(bit_equal(out, reference_pixels(ins, {C}, H * W, 2)));
}

NNOPS_TEST(channel_shuffle_nhwc_concat) {
    constexpr int64_t A = 58, B = 58, H = 5, W = 4;
    auto [a, _a] = test::make_random_tensor({1, H, W, A}, -1.0f, 1.0f, 5);
    auto [b, _b] = test::make_random_tensor({1, H, W, B}, -2.0f, 2.0f, 6);
    std::vector<std::vector<float>> ins{a, b};
    std::vector<std::vector<int64_t>> shapes{{1, H, W, A}, {1, H, W, B}};
    std::vector<int64_t> out_shape;
    const std::vector<float> out = run_op(shapes, ins, 2, TensorLayout::NHWC, out_shape);
    NNOPS_EXPECT_TRUE(bit_equal(out, reference_pixels(ins, {A, B}, H * W, 2)));
}

NNOPS_TEST(channel_shuffle_nhwc_zip) {
    // Both halves are one 8-lane-aligned run, which takes the interleaving
    // zip path rather than the scalar walk.
    constexpr int64_t A = 64, B = 64, H = 4, W = 3;
    auto [a, _a] = test::make_random_tensor({1, H, W, A}, -1.0f, 1.0f, 10);
    auto [b, _b] = test::make_random_tensor({1, H, W, B}, -2.0f, 2.0f, 11);
    std::vector<std::vector<float>> ins{a, b};
    std::vector<std::vector<int64_t>> shapes{{1, H, W, A}, {1, H, W, B}};
    std::vector<int64_t> out_shape;
    const std::vector<float> out = run_op(shapes, ins, 2, TensorLayout::NHWC, out_shape);
    NNOPS_EXPECT_EQ(out_shape[3], A + B);
    NNOPS_EXPECT_TRUE(bit_equal(out, reference_pixels(ins, {A, B}, H * W, 2)));
}

NNOPS_TEST(channel_shuffle_groups_one_is_concat) {
    constexpr int64_t A = 5, B = 7, H = 3, W = 2;
    auto [a, _a] = test::make_random_tensor({1, A, H, W}, -1.0f, 1.0f, 7);
    auto [b, _b] = test::make_random_tensor({1, B, H, W}, -1.0f, 1.0f, 8);
    std::vector<std::vector<int64_t>> shapes{{1, A, H, W}, {1, B, H, W}};
    std::vector<std::vector<float>> ins{a, b};
    std::vector<int64_t> out_shape;
    const std::vector<float> out = run_op(shapes, ins, 1, TensorLayout::Dense, out_shape);
    NNOPS_EXPECT_TRUE(bit_equal(out, reference_planes(ins, {A, B}, H * W, 1)));
}

NNOPS_TEST(channel_shuffle_rejects_bad_groups) {
    auto [buf, view] = test::make_random_tensor({1, 10, 4, 4}, -1.0f, 1.0f, 9);
    const TensorDesc desc = view.desc();
    ChannelShuffleAttributes attrs;
    attrs.groups = 3;  // 10 is not divisible by 3
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(channel_shuffle_output_desc(
                        attrs, std::span<const TensorDesc>(&desc, 1), out_desc),
                    Status::invalid_argument);
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_channel_shuffle {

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
}  // namespace cuda_merged_merged_channel_shuffle
#endif  // NNOPS_HAS_CUDA
