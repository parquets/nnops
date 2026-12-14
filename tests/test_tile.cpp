/// @file test_tile.cpp
/// @brief Tile and Expand tests — per-axis repetition, NumPy broadcast, a rank
/// increase and a -1 target axis.
///
/// Tile's output is in.dims * repeats, axis by axis. Expand right-aligns the
/// target against the input: a size-1 (or missing) input axis repeats, any other
/// axis must land on its own extent, and -1 copies the input's extent.

#include "nnops/ops/tile.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "ops/validate_api.hpp"

#include <vector>
#include "nnops/ops/concat.hpp"
#include "nnops/ops/pad.hpp"
#include "nnops/ops/permute.hpp"
#include "nnops/ops/slice.hpp"
#include "nnops/ops/split.hpp"
#include "common/cuda_test_helper.hpp"
#include <span>
#include <utility>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_move_helpers.hpp"

using namespace nnops;

NNOPS_TEST(tile_1d) {
    float data[] = {1, 2};
    const int64_t shape[] = {2};
    TensorView in(shape, DataType::f32, data);

    TileAttributes attrs;
    attrs.repeats = {3};

    const TensorDesc in_arr[] = {in.desc()};
    TensorDesc desc0;
    tile_output_desc(attrs, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.dims[0], 6);

    float out[6] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {in};
    NNOPS_EXPECT_TRUE(tile(attrs, ov, ins[0]) == Status::ok);

    const float want[6] = {1, 2, 1, 2, 1, 2};
    for (int i = 0; i < 6; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(tile_2d) {
    float data[] = {1, 2, 3, 4};
    const int64_t shape[] = {2, 2};
    TensorView in(shape, DataType::f32, data);

    TileAttributes attrs;
    attrs.repeats = {2, 2};

    const TensorDesc in_arr[] = {in.desc()};
    TensorDesc desc0;
    tile_output_desc(attrs, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.dims[0], 4);
    NNOPS_EXPECT_EQ(desc0.dims[1], 4);

    float out[16] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {in};
    NNOPS_EXPECT_TRUE(tile(attrs, ov, ins[0]) == Status::ok);

    const float want[16] = {
        1, 2, 1, 2,
        3, 4, 3, 4,
        1, 2, 1, 2,
        3, 4, 3, 4,
    };
    for (int i = 0; i < 16; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(tile_int64_exact) {
    int64_t data[] = {-1, 1234567890123LL};
    const int64_t shape[] = {2};
    TensorView in(shape, DataType::s64, data);

    TileAttributes attrs;
    attrs.repeats = {2};

    const TensorDesc in_arr[] = {in.desc()};
    TensorDesc desc0;
    tile_output_desc(attrs, in_arr, desc0);

    int64_t out[4] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {in};
    NNOPS_EXPECT_TRUE(tile(attrs, ov, ins[0]) == Status::ok);

    NNOPS_EXPECT_EQ(out[0], data[0]);
    NNOPS_EXPECT_EQ(out[1], data[1]);
    NNOPS_EXPECT_EQ(out[2], data[0]);
    NNOPS_EXPECT_EQ(out[3], data[1]);
}

NNOPS_TEST(expand_row_broadcast) {
    float data[] = {1, 2, 3};
    const int64_t shape[] = {1, 3};
    TensorView in(shape, DataType::f32, data);

    ExpandAttributes attrs;
    attrs.shape = {2, 3};

    const TensorDesc in_arr[] = {in.desc()};
    TensorDesc desc0;
    expand_output_desc(attrs, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.dims[0], 2);
    NNOPS_EXPECT_EQ(desc0.dims[1], 3);

    float out[6] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {in};
    NNOPS_EXPECT_TRUE(expand(attrs, ov, ins[0]) == Status::ok);

    const float want[6] = {1, 2, 3, 1, 2, 3};
    for (int i = 0; i < 6; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(expand_rank_increase) {
    float data[] = {1, 2, 3};
    const int64_t shape[] = {3};
    TensorView in(shape, DataType::f32, data);

    ExpandAttributes attrs;
    attrs.shape = {2, 2, 3};

    const TensorDesc in_arr[] = {in.desc()};
    TensorDesc desc0;
    expand_output_desc(attrs, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.rank, 3);
    NNOPS_EXPECT_EQ(desc0.dims[0], 2);
    NNOPS_EXPECT_EQ(desc0.dims[1], 2);
    NNOPS_EXPECT_EQ(desc0.dims[2], 3);

    float out[12] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {in};
    NNOPS_EXPECT_TRUE(expand(attrs, ov, ins[0]) == Status::ok);

    for (int i = 0; i < 12; ++i) {
        NNOPS_EXPECT_NEAR(out[i], data[i % 3], 1e-6f);
    }
}

NNOPS_TEST(expand_minus_one_keeps_axis) {
    float data[] = {1, 2, 3};
    const int64_t shape[] = {1, 3};
    TensorView in(shape, DataType::f32, data);

    ExpandAttributes attrs;
    attrs.shape = {4, -1};

    const TensorDesc in_arr[] = {in.desc()};
    TensorDesc desc0;
    expand_output_desc(attrs, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.dims[0], 4);
    NNOPS_EXPECT_EQ(desc0.dims[1], 3);

    float out[12] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {in};
    NNOPS_EXPECT_TRUE(expand(attrs, ov, ins[0]) == Status::ok);

    for (int i = 0; i < 12; ++i) {
        NNOPS_EXPECT_NEAR(out[i], data[i % 3], 1e-6f);
    }
}

NNOPS_TEST(tile_expand_reject_bad_attrs) {
    float data[] = {1, 2, 3, 4, 5, 6};
    const int64_t shape[] = {2, 3};
    TensorView in(shape, DataType::f32, data);
    const TensorDesc in_arr[] = {in.desc()};

    {
        TileAttributes attrs;
        attrs.repeats = {2};  // needs one per axis
        const TensorDesc out_arr[] = {in.desc()};
        NNOPS_EXPECT_TRUE(tile_validate(attrs, in_arr, out_arr) == Status::invalid_argument);
    }
    {
        ExpandAttributes attrs;
        attrs.shape = {4, 3};  // 2 does not broadcast to 4
        TensorDesc desc0;
        expand_output_desc(attrs, in_arr, desc0);
        NNOPS_EXPECT_TRUE(expand_validate(attrs, in_arr, std::span<const TensorDesc>(&desc0, 1)) ==
                          Status::invalid_argument);
    }
}
#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_move_test_tile_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::mv;



// ============================================================
// Tile and Expand
// ============================================================

NNOPS_TEST(cuda_tile_basic) {
    for (DataType dt : {DataType::f32, DataType::f16}) {
        HostTensor a = mv_rnd({2, 3}, dt);
        const HostTensor in[] = {std::move(a)};
        run_op_both(free_op(TileAttributes{{2, 3}}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return tile_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return tile(a, o[0], i[0], c); }),
                 std::span<const HostTensor>(in), "cuda_tile_basic");
    }
    {
        HostTensor a = mv_rnd({1, 2, 3}, DataType::f32, true);
        const HostTensor in[] = {std::move(a)};
        run_op_both(free_op(TileAttributes{{2, 1, 2}}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return tile_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return tile(a, o[0], i[0], c); }),
                 std::span<const HostTensor>(in), "cuda_tile_basic");
    }
}


NNOPS_TEST(cuda_tile_last_axis_only) {
    HostTensor a = mv_rnd({3, 4}, DataType::f32);
    const HostTensor in[] = {std::move(a)};
    run_op_both(free_op(TileAttributes{{1, 3}}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return tile_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return tile(a, o[0], i[0], c); }),
             std::span<const HostTensor>(in), "cuda_tile_last");
    {
        HostTensor b = mv_rnd({5}, DataType::f16);
        const HostTensor inb[] = {std::move(b)};
        run_op_both(free_op(TileAttributes{{4}}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return tile_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return tile(a, o[0], i[0], c); }),
                 std::span<const HostTensor>(inb), "cuda_tile_rank1");
    }
}


NNOPS_TEST(cuda_tile_int_dtypes) {
    HostTensor a = mv_raw({2, 3, 4}, DataType::s32);
    const HostTensor in[] = {std::move(a)};
    run_op_both(free_op(TileAttributes{{1, 2, 3}}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return tile_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return tile(a, o[0], i[0], c); }),
             std::span<const HostTensor>(in), "cuda_tile_s32");
}


NNOPS_TEST(cuda_expand_broadcast) {
    HostTensor a = mv_rnd({1, 3, 1}, DataType::f32);
    const HostTensor in[] = {std::move(a)};
    run_op_both(free_op(ExpandAttributes{{2, 3, 4}}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return expand_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return expand(a, o[0], i[0], c); }),
             std::span<const HostTensor>(in), "cuda_expand_broadcast");
}


NNOPS_TEST(cuda_expand_rank_increase) {
    {
        HostTensor a = mv_rnd({3}, DataType::f16);
        const HostTensor in[] = {std::move(a)};
        run_op_both(free_op(ExpandAttributes{{2, 2, 3}}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return expand_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return expand(a, o[0], i[0], c); }),
                 std::span<const HostTensor>(in), "cuda_expand_rank");
    }
    {
        // -1 keeps the input's extent on that axis.
        HostTensor a = mv_rnd({2, 4}, DataType::f32);
        const HostTensor in[] = {std::move(a)};
        run_op_both(free_op(ExpandAttributes{{3, 2, -1}}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return expand_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return expand(a, o[0], i[0], c); }),
                 std::span<const HostTensor>(in), "cuda_expand_minus_one");
    }
    {
        HostTensor a = mv_rnd({4, 1, 5}, DataType::f32, true);
        const HostTensor in[] = {std::move(a)};
        run_op_both(free_op(ExpandAttributes{{4, 3, 5}}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return expand_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return expand(a, o[0], i[0], c); }),
                 std::span<const HostTensor>(in), "cuda_expand_mid_axis");
    }
}

}  // namespace cuda_merged_move_test_tile_cpp
#endif  // NNOPS_HAS_CUDA
