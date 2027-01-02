/// @file test_scatter.cpp
/// @brief ScatterElements / ScatterND tests — the copy base, the three
/// reductions, negative indices, whole-slice updates and rejection.
///
/// Both operators first copy data into the output, then write updates, so an
/// element nothing addresses keeps its input value. Reduction None overwrites;
/// Add and Mul accumulate. ScatterND writes a data[k:] slice per tuple.

#include "nnops/ops/scatter.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "nnops/detail/simd/simd.hpp"

#include <vector>
#include "nnops/ops/gather.hpp"
#include "common/cuda_test_helper.hpp"
#include <span>
#include <utility>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_move_helpers.hpp"

using namespace nnops;

NNOPS_TEST(scatter_elements_axis0) {
    float data[] = {1, 2, 3, 4, 5, 6};
    const int64_t d_shape[] = {2, 3};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx[] = {1, 0, 1};
    const int64_t i_shape[] = {1, 3};
    TensorView indices(i_shape, DataType::s64, idx);

    float upd[] = {10, 20, 30};
    TensorView updates(i_shape, DataType::f32, upd);

    ScatterElementsAttributes attrs{0};
    const TensorDesc in_arr[] = {d.desc(), indices.desc(), updates.desc()};
    TensorDesc desc0;
    scatter_elements_output_desc(attrs, in_arr, desc0);

    float out[6] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices, updates};
    NNOPS_EXPECT_TRUE(scatter_elements(attrs, ov, ins[0], ins[1], ins[2]) == Status::ok);

    const float want[6] = {1, 20, 3, 10, 5, 30};
    for (int i = 0; i < 6; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(scatter_elements_add_and_mul) {
    float data[] = {1, 1, 1, 1};
    const int64_t d_shape[] = {2, 2};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx[] = {0, 1, 0, 1};
    const int64_t i_shape[] = {2, 2};
    TensorView indices(i_shape, DataType::s64, idx);

    float upd[] = {10, 20, 30, 40};
    TensorView updates(i_shape, DataType::f32, upd);

    ScatterElementsAttributes attrs;
    attrs.axis = 0;
    attrs.reduction = ScatterReduction::Add;

    const TensorDesc in_arr[] = {d.desc(), indices.desc(), updates.desc()};
    TensorDesc desc0;
    scatter_elements_output_desc(attrs, in_arr, desc0);

    float out_add[4] = {};
    TensorView ov = test::make_channel_first(desc0, out_add);
    const TensorView ins[] = {d, indices, updates};
    NNOPS_EXPECT_TRUE(scatter_elements(attrs, ov, ins[0], ins[1], ins[2]) == Status::ok);

    NNOPS_EXPECT_NEAR(out_add[0], 41.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_add[3], 61.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_add[1], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_add[2], 1.0f, 1e-6f);

    float base2[] = {2, 2, 2, 2};
    TensorView d2(d_shape, DataType::f32, base2);
    attrs.reduction = ScatterReduction::Mul;

    float out_mul[4] = {};
    TensorView ov2 = test::make_channel_first(desc0, out_mul);
    const TensorView ins2[] = {d2, indices, updates};
    NNOPS_EXPECT_TRUE(scatter_elements(attrs, ov2, ins2[0], ins2[1], ins2[2]) == Status::ok);

    NNOPS_EXPECT_NEAR(out_mul[0], 600.0f, 1e-4f);
    NNOPS_EXPECT_NEAR(out_mul[3], 1600.0f, 1e-4f);
    NNOPS_EXPECT_NEAR(out_mul[1], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_mul[2], 2.0f, 1e-6f);
}

NNOPS_TEST(scatter_elements_negative_index) {
    float data[] = {1, 2, 3, 4, 5, 6};
    const int64_t d_shape[] = {2, 3};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx[] = {-1, 0};
    const int64_t i_shape[] = {2, 1};
    TensorView indices(i_shape, DataType::s64, idx);

    float upd[] = {99, 88};
    TensorView updates(i_shape, DataType::f32, upd);

    ScatterElementsAttributes attrs{1};
    const TensorDesc in_arr[] = {d.desc(), indices.desc(), updates.desc()};
    TensorDesc desc0;
    scatter_elements_output_desc(attrs, in_arr, desc0);

    float out[6] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices, updates};
    NNOPS_EXPECT_TRUE(scatter_elements(attrs, ov, ins[0], ins[1], ins[2]) == Status::ok);

    NNOPS_EXPECT_NEAR(out[2], 99.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out[3], 88.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out[0], 1.0f, 1e-6f);
}

NNOPS_TEST(scatter_elements_f16_bits) {
    using nnops::backend::cpu::half;
    using nnops::backend::cpu::half_to_bits;
    half data[3];
    const float vals[3] = {1.5f, -2.0f, 0.25f};
    for (int i = 0; i < 3; ++i) { simd::s_store(&data[i], vals[i]); }

    const int64_t d_shape[] = {3};
    TensorView d(d_shape, DataType::f16, data);

    int64_t idx[] = {0};
    const int64_t i_shape[] = {1};
    TensorView indices(i_shape, DataType::s64, idx);

    half upd[1];
    simd::s_store(&upd[0], 7.5f);
    TensorView updates(i_shape, DataType::f16, upd);

    ScatterElementsAttributes attrs{0};
    const TensorDesc in_arr[] = {d.desc(), indices.desc(), updates.desc()};
    TensorDesc desc0;
    scatter_elements_output_desc(attrs, in_arr, desc0);

    half out[3];
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices, updates};
    NNOPS_EXPECT_TRUE(scatter_elements(attrs, ov, ins[0], ins[1], ins[2]) == Status::ok);

    NNOPS_EXPECT_EQ(half_to_bits(out[0]), half_to_bits(upd[0]));
    NNOPS_EXPECT_EQ(half_to_bits(out[1]), half_to_bits(data[1]));
    NNOPS_EXPECT_EQ(half_to_bits(out[2]), half_to_bits(data[2]));
}

NNOPS_TEST(scatter_nd_element) {
    float data[] = {1, 1, 1, 1};
    const int64_t d_shape[] = {2, 2};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx[] = {0, 1};
    const int64_t i_shape[] = {1, 2};
    TensorView indices(i_shape, DataType::s64, idx);

    float upd[] = {5};
    const int64_t u_shape[] = {1};
    TensorView updates(u_shape, DataType::f32, upd);

    ScatterNDAttributes nd_attrs{};
    const TensorDesc in_arr[] = {d.desc(), indices.desc(), updates.desc()};
    TensorDesc desc0;
    scatter_nd_output_desc(nd_attrs, in_arr, desc0);

    float out[4] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices, updates};
    NNOPS_EXPECT_TRUE(scatter_nd(nd_attrs, ov, ins[0], ins[1], ins[2]) == Status::ok);

    const float want[4] = {1, 5, 1, 1};
    for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(scatter_nd_slice_add) {
    float data[] = {1, 1, 1, 1, 1, 1, 1, 1};
    const int64_t d_shape[] = {2, 2, 2};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx[] = {0};
    const int64_t i_shape[] = {1, 1};
    TensorView indices(i_shape, DataType::s64, idx);

    float upd[] = {10, 20, 30, 40};
    const int64_t u_shape[] = {1, 2, 2};
    TensorView updates(u_shape, DataType::f32, upd);

    ScatterNDAttributes attrs;
    attrs.reduction = ScatterReduction::Add;

    const TensorDesc in_arr[] = {d.desc(), indices.desc(), updates.desc()};
    TensorDesc desc0;
    scatter_nd_output_desc(attrs, in_arr, desc0);

    float out[8] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices, updates};
    NNOPS_EXPECT_TRUE(scatter_nd(attrs, ov, ins[0], ins[1], ins[2]) == Status::ok);

    const float want[8] = {11, 21, 31, 41, 1, 1, 1, 1};
    for (int i = 0; i < 8; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(scatter_rejects_out_of_range) {
    float data[] = {1, 2, 3};
    const int64_t d_shape[] = {3};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx[] = {3};
    const int64_t i_shape[] = {1};
    TensorView indices(i_shape, DataType::s64, idx);

    float upd[] = {9};
    TensorView updates(i_shape, DataType::f32, upd);

    ScatterElementsAttributes attrs{0};
    const TensorDesc in_arr[] = {d.desc(), indices.desc(), updates.desc()};
    TensorDesc desc0;
    scatter_elements_output_desc(attrs, in_arr, desc0);

    float out[3] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices, updates};
    NNOPS_EXPECT_TRUE(scatter_elements(attrs, ov, ins[0], ins[1], ins[2]) == Status::invalid_argument);

    ScatterNDAttributes nd_attrs{};
    int64_t idx_nd[] = {5};
    const int64_t i_nd_shape[] = {1, 1};
    TensorView indices_nd(i_nd_shape, DataType::s64, idx_nd);
    const TensorDesc in_nd[] = {d.desc(), indices_nd.desc(), updates.desc()};
    TensorDesc nd_desc;
    scatter_nd_output_desc(nd_attrs, in_nd, nd_desc);
    TensorView ov_nd = test::make_channel_first(nd_desc, out);
    const TensorView ins_nd[] = {d, indices_nd, updates};
    NNOPS_EXPECT_TRUE(scatter_nd(nd_attrs, ov_nd, ins_nd[0], ins_nd[1], ins_nd[2]) == Status::invalid_argument);
}
#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_gs_test_scatter_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::mv;



// ============================================================
// ScatterElements
// ============================================================

NNOPS_TEST(cuda_scatter_elements_none) {
    for (DataType dt : {DataType::f32, DataType::f16}) {
        HostTensor d = mv_rnd({2, 3}, dt, true);
        HostTensor i = mv_idxs({1, 3}, DataType::s64, {1, 0, -1});
        HostTensor u = mv_rnd({1, 3}, dt, false, 41);
        const HostTensor in[] = {std::move(d), std::move(i), std::move(u)};
        run_op_both(free_op(ScatterElementsAttributes{0}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_elements_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return scatter_elements(a, o[0], i[0], i[1], i[2], c); }), std::span<const HostTensor>(in), "cuda_scatter_elements_none");
    }
}


NNOPS_TEST(cuda_scatter_elements_axis1) {
    HostTensor d = mv_rnd({2, 4}, DataType::f32);
    HostTensor i = mv_idxs({2, 2}, DataType::s32, {3, 0, 1, 2});
    HostTensor u = mv_rnd({2, 2}, DataType::f32, false, 43);
    const HostTensor in[] = {std::move(d), std::move(i), std::move(u)};
    run_op_both(free_op(ScatterElementsAttributes{1}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_elements_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return scatter_elements(a, o[0], i[0], i[1], i[2], c); }), std::span<const HostTensor>(in), "cuda_scatter_elements_axis1");
}


NNOPS_TEST(cuda_scatter_elements_add) {
    // One update per destination: accumulations are one add either side. The
    // repeated-index case runs on s32 below, where the order cannot matter.
    HostTensor d = mv_rnd({3, 4}, DataType::f32);
    HostTensor i = mv_idxs({3, 2}, DataType::s64, {0, 1, 2, 3, 1, 0});
    HostTensor u = mv_rnd({3, 2}, DataType::f32, false, 47);
    const HostTensor in[] = {std::move(d), std::move(i), std::move(u)};
    run_op_both(free_op(ScatterElementsAttributes{1, ScatterReduction::Add}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_elements_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return scatter_elements(a, o[0], i[0], i[1], i[2], c); }), std::span<const HostTensor>(in), "cuda_scatter_elements_add");
}


NNOPS_TEST(cuda_scatter_elements_int_add_repeats) {
    HostTensor d = mv_raw({3, 2}, DataType::s32);
    HostTensor i = mv_idxs({3, 2}, DataType::s32, {0, 0, 1, 1, 0, 0});
    HostTensor u = mv_raw({3, 2}, DataType::s32);
    const HostTensor in[] = {std::move(d), std::move(i), std::move(u)};
    run_op_both(free_op(ScatterElementsAttributes{1, ScatterReduction::Add}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_elements_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return scatter_elements(a, o[0], i[0], i[1], i[2], c); }), std::span<const HostTensor>(in), "cuda_scatter_elements_int_add");
}


NNOPS_TEST(cuda_scatter_elements_mul) {
    HostTensor d = mv_rnd({2, 5}, DataType::f32);
    HostTensor i = mv_idxs({2, 2}, DataType::s64, {4, 0, 2, 3});
    HostTensor u = mv_rnd({2, 2}, DataType::f32, false, 53);
    const HostTensor in[] = {std::move(d), std::move(i), std::move(u)};
    run_op_both(free_op(ScatterElementsAttributes{1, ScatterReduction::Mul}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_elements_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return scatter_elements(a, o[0], i[0], i[1], i[2], c); }), std::span<const HostTensor>(in), "cuda_scatter_elements_mul");
}


// ============================================================
// ScatterND
// ============================================================

NNOPS_TEST(cuda_scatter_nd_none) {
    // Each tuple writes a whole [k:] slice.
    HostTensor d = mv_rnd({3, 2, 4}, DataType::f32, true);
    HostTensor i = mv_idxs({2, 2}, DataType::s64, {0, 1, -1, 0});
    HostTensor u = mv_rnd({2, 4}, DataType::f32, false, 59);
    const HostTensor in[] = {std::move(d), std::move(i), std::move(u)};
    run_op_both(free_op(ScatterNDAttributes{ScatterReduction::None}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_nd_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return scatter_nd(a, o[0], i[0], i[1], i[2], c); }), std::span<const HostTensor>(in), "cuda_scatter_nd_none");
}


NNOPS_TEST(cuda_scatter_nd_add_and_f16) {
    {
        HostTensor d = mv_rnd({4, 3}, DataType::f32);
        HostTensor i = mv_idxs({2, 1}, DataType::s32, {1, 3});
        HostTensor u = mv_rnd({2, 3}, DataType::f32, false, 61);
        const HostTensor in[] = {std::move(d), std::move(i), std::move(u)};
        run_op_both(free_op(ScatterNDAttributes{ScatterReduction::Add}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_nd_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return scatter_nd(a, o[0], i[0], i[1], i[2], c); }), std::span<const HostTensor>(in), "cuda_scatter_nd_add");
    }
    {
        HostTensor d = mv_rnd({2, 3, 2}, DataType::f16);
        HostTensor i = mv_idxs({2, 2}, DataType::s64, {0, 2, 1, 0});
        HostTensor u = mv_rnd({2, 2}, DataType::f16, false, 67);
        const HostTensor in[] = {std::move(d), std::move(i), std::move(u)};
        run_op_both(free_op(ScatterNDAttributes{ScatterReduction::None}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_nd_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return scatter_nd(a, o[0], i[0], i[1], i[2], c); }), std::span<const HostTensor>(in), "cuda_scatter_nd_f16");
    }
}

}  // namespace cuda_merged_gs_test_scatter_cpp
#endif  // NNOPS_HAS_CUDA

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_gs_test_scatter_range {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::mv;

namespace {
template <class Op> Status run_op_cuda(Op&& op, std::initializer_list<const HostTensor*> ins)
{
    std::vector<TensorDesc> descs;
    for (const HostTensor* t : ins) {
        descs.push_back(t->view.desc());
    }
    const auto odescs = op.out_desc(descs, Backend::CUDA);
    if (odescs.empty()) {
        return Status::invalid_argument;
    }
    HostTensor out = make_host_zeroed(odescs[0].dims, odescs[0].dtype, false, odescs[0].layout);
    std::vector<DeviceTensor> dins;
    std::vector<TensorView> dviews;
    for (const HostTensor* t : ins) {
        dins.push_back(to_device(*t));
        dviews.push_back(dins.back().view);
    }
    DeviceTensor dout = alloc_like(out.view, out);
    TensorView ov = dout.view;
    return op.compute(Backend::CUDA, std::span<TensorView>(&ov, 1),
                      std::span<const TensorView>(dviews.data(), dviews.size()));
}
}  // namespace

NNOPS_TEST(cuda_scatter_rejects_out_of_range) {
    {
        HostTensor d = mv_rnd({3}, DataType::f32);
        HostTensor i = mv_idxs({1}, DataType::s64, {3});
        HostTensor u = mv_rnd({1}, DataType::f32, false, 71);
        const HostTensor ins[] = {d, i, u};
        auto op = free_op(ScatterElementsAttributes{0},
                          [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_elements_output_desc(at, d, o); },
                          [](auto& a, auto o, auto i, auto& c) { return scatter_elements(a, o[0], i[0], i[1], i[2], c); });
        NNOPS_EXPECT_EQ(run_op_cuda(op, {&ins[0], &ins[1], &ins[2]}), Status::invalid_argument);
    }
    {
        HostTensor d = mv_rnd({3}, DataType::f32);
        HostTensor i = mv_idxs({1, 1}, DataType::s32, {5});
        HostTensor u = mv_rnd({1}, DataType::f32, false, 73);
        const HostTensor ins[] = {d, i, u};
        auto op = free_op(ScatterNDAttributes{ScatterReduction::None},
                          [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_nd_output_desc(at, d, o); },
                          [](auto& a, auto o, auto i, auto& c) { return scatter_nd(a, o[0], i[0], i[1], i[2], c); });
        NNOPS_EXPECT_EQ(run_op_cuda(op, {&ins[0], &ins[1], &ins[2]}), Status::invalid_argument);
    }
}

NNOPS_TEST(cuda_scatter_all_dtype_reductions) {
    // Add on the narrow integers and Mul on half: previously refused; the
    // generic word/64-bit CAS covers them.
    for (ScatterReduction red : {ScatterReduction::Add, ScatterReduction::Mul}) {
        {
            HostTensor d = mv_raw({2, 3}, DataType::s8);
            HostTensor i = mv_idxs({2, 2}, DataType::s64, {2, 0, 1, 2});
            HostTensor u = mv_raw({2, 2}, DataType::s8);
            const HostTensor in[] = {std::move(d), std::move(i), std::move(u)};
            run_op_both(free_op(ScatterElementsAttributes{1, red},
                                [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_elements_output_desc(at, d, o); },
                                [](auto& a, auto o, auto i, auto& c) { return scatter_elements(a, o[0], i[0], i[1], i[2], c); }),
                         std::span<const HostTensor>(in), "cuda_scatter s8 reduction");
        }
        {
            HostTensor d = mv_raw({2, 3}, DataType::u8);
            HostTensor i = mv_idxs({2, 2}, DataType::s32, {2, 0, 1, 2});
            HostTensor u = mv_raw({2, 2}, DataType::u8);
            const HostTensor in[] = {std::move(d), std::move(i), std::move(u)};
            run_op_both(free_op(ScatterElementsAttributes{1, red},
                                [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_elements_output_desc(at, d, o); },
                                [](auto& a, auto o, auto i, auto& c) { return scatter_elements(a, o[0], i[0], i[1], i[2], c); }),
                         std::span<const HostTensor>(in), "cuda_scatter u8 reduction");
        }
        {
            HostTensor d = mv_rnd({2, 3}, DataType::f16);
            HostTensor i = mv_idxs({2, 2}, DataType::s64, {2, 0, 1, 2});
            HostTensor u = mv_rnd({2, 2}, DataType::f16, false, 79);
            const HostTensor in[] = {std::move(d), std::move(i), std::move(u)};
            run_op_both(free_op(ScatterElementsAttributes{1, red},
                                [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_elements_output_desc(at, d, o); },
                                [](auto& a, auto o, auto i, auto& c) { return scatter_elements(a, o[0], i[0], i[1], i[2], c); }),
                         std::span<const HostTensor>(in), "cuda_scatter f16 reduction");
        }
    }
}

NNOPS_TEST(cuda_scatter_validation_opt_out_clamps) {
    // With validation off the host round trip is skipped and the kernel clamps
    // the out-of-range index 3 into 3 rows to row 2.
    HostTensor d = mv_rnd({3}, DataType::f32);
    HostTensor i = mv_idxs({1}, DataType::s64, {3});
    HostTensor u = mv_rnd({1}, DataType::f32, false, 81);
    const std::vector<int64_t> oshape{3};
    HostTensor out = make_host_zeroed(oshape, DataType::f32, false);
    DeviceTensor dd = to_device(d);
    DeviceTensor di = to_device(i);
    DeviceTensor du = to_device(u);
    DeviceTensor dout = alloc_like(out.view, out);
    ComputeContext ctx;
    ctx.backend = Backend::CUDA;
    ctx.cuda_validate_indices = false;
    TensorView ov = dout.view;
    NNOPS_EXPECT_EQ(scatter_elements(ScatterElementsAttributes{0}, ov, dd.view, di.view,
                                     du.view, ctx),
                    Status::ok);
    CudaBuffer::sync();
    from_device(dout, out);
    const float* dp = reinterpret_cast<const float*>(d.bytes.data());
    const float* up = reinterpret_cast<const float*>(u.bytes.data());
    const float* op = reinterpret_cast<const float*>(out.bytes.data());
    NNOPS_EXPECT_NEAR(op[0], dp[0], 1e-6f);
    NNOPS_EXPECT_NEAR(op[1], dp[1], 1e-6f);
    NNOPS_EXPECT_NEAR(op[2], up[0], 1e-6f);
}

}  // namespace cuda_merged_gs_test_scatter_range
#endif
