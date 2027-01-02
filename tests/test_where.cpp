/// @file test_where.cpp
/// @brief Where / Compare / Logical tests — broadcast selects, every relation,
/// the logic gates, and the u8 result convention.
///
/// A condition byte is true when nonzero, so u8 and s8 share one test. Compare
/// accepts f32/f16/s32/s64 and Logical s8/u8/s32/s64; both emit u8 0/1 and
/// broadcast their operands. NaN compares false in every relation, including
/// Equal against another NaN.

#include "nnops/ops/where.hpp"
#include "nnops/ops/compare.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "ops/validate_api.hpp"

#include <vector>
#include <limits>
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

NNOPS_TEST(where_basic) {
    uint8_t cond[] = {1, 0, 1, 0};
    const int64_t c_shape[] = {4};
    TensorView cv(c_shape, DataType::u8, cond);

    float x[] = {1, 2, 3, 4};
    float y[] = {10, 20, 30, 40};
    TensorView xv(c_shape, DataType::f32, x);
    TensorView yv(c_shape, DataType::f32, y);

    const TensorDesc in_arr[] = {cv.desc(), xv.desc(), yv.desc()};
    TensorDesc desc0;
    where_output_desc(WhereAttributes{}, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);
    NNOPS_EXPECT_EQ(desc0.dims[0], 4);

    float out[4] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {cv, xv, yv};
    NNOPS_EXPECT_TRUE(where(WhereAttributes{}, ov, ins[0], ins[1], ins[2]) == Status::ok);

    const float want[4] = {1, 20, 3, 40};
    for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(where_broadcast_condition) {
    uint8_t cond[] = {1, 0};
    const int64_t c_shape[] = {2, 1};
    TensorView cv(c_shape, DataType::u8, cond);

    float x[] = {1, 2, 3, 4, 5, 6};
    const int64_t d_shape[] = {2, 3};
    TensorView xv(d_shape, DataType::f32, x);
    float y[] = {10, 20, 30, 40, 50, 60};
    TensorView yv(d_shape, DataType::f32, y);

    const TensorDesc in_arr[] = {cv.desc(), xv.desc(), yv.desc()};
    TensorDesc desc0;
    where_output_desc(WhereAttributes{}, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.dims[0], 2);
    NNOPS_EXPECT_EQ(desc0.dims[1], 3);

    float out[6] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {cv, xv, yv};
    NNOPS_EXPECT_TRUE(where(WhereAttributes{}, ov, ins[0], ins[1], ins[2]) == Status::ok);

    const float want[6] = {1, 2, 3, 40, 50, 60};
    for (int i = 0; i < 6; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(where_f16_exact) {
    using nnops::backend::cpu::half;
    using nnops::backend::cpu::half_to_bits;
    uint8_t cond[] = {0, 1};
    const int64_t c_shape[] = {2};
    TensorView cv(c_shape, DataType::u8, cond);

    half x[2], y[2];
    simd::s_store(&x[0], 1.5f);
    simd::s_store(&x[1], 2.5f);
    simd::s_store(&y[0], -1.5f);
    simd::s_store(&y[1], -2.5f);
    TensorView xv(c_shape, DataType::f16, x);
    TensorView yv(c_shape, DataType::f16, y);

    const TensorDesc in_arr[] = {cv.desc(), xv.desc(), yv.desc()};
    TensorDesc desc0;
    where_output_desc(WhereAttributes{}, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f16);

    half out[2];
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {cv, xv, yv};
    NNOPS_EXPECT_TRUE(where(WhereAttributes{}, ov, ins[0], ins[1], ins[2]) == Status::ok);

    NNOPS_EXPECT_EQ(half_to_bits(out[0]), half_to_bits(y[0]));
    NNOPS_EXPECT_EQ(half_to_bits(out[1]), half_to_bits(x[1]));
}

NNOPS_TEST(where_rejects_bad_operands) {
    float cond[] = {1, 0};  // f32 is not a condition
    const int64_t shape[] = {2};
    TensorView cv(shape, DataType::f32, cond);
    float a[] = {1, 2};
    TensorView av(shape, DataType::f32, a);
    using nnops::backend::cpu::half;
    half h[2] = {};
    TensorView hv(shape, DataType::f16, h);

    const TensorDesc bad_cond[] = {cv.desc(), av.desc(), av.desc()};
    const TensorDesc out_desc[] = {av.desc()};
    NNOPS_EXPECT_TRUE(where_validate(WhereAttributes{}, bad_cond, out_desc) == Status::unsupported);

    uint8_t c8[] = {1, 0};
    TensorView c8v(shape, DataType::u8, c8);
    const TensorDesc bad_branch[] = {c8v.desc(), av.desc(), hv.desc()};
    NNOPS_EXPECT_TRUE(where_validate(WhereAttributes{}, bad_branch, out_desc) == Status::invalid_argument);
}

namespace {

void run_compare(CompareType type, const float* a, const float* b, size_t n,
                 uint8_t* out) {
    const int64_t shape[] = {static_cast<int64_t>(n)};
    TensorView av(shape, DataType::f32, const_cast<float*>(a));
    TensorView bv(shape, DataType::f32, const_cast<float*>(b));

    CompareAttributes attrs;
    attrs.type = type;
    const TensorDesc in_arr[] = {av.desc(), bv.desc()};
    TensorDesc desc0;
    compare_output_desc(attrs, in_arr, desc0);
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {av, bv};
    NNOPS_EXPECT_TRUE(compare(attrs, ov, ins[0], ins[1]) == Status::ok);
}

}  // namespace

NNOPS_TEST(compare_relations) {
    const float a[4] = {1, 2, 3, 4};
    const float b[4] = {2, 2, 2, 2};
    uint8_t out[4];

    run_compare(CompareType::Equal, a, b, 4, out);
    const uint8_t eq[4] = {0, 1, 0, 0};
    for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_EQ(out[i], eq[i]); }

    run_compare(CompareType::Greater, a, b, 4, out);
    const uint8_t gt[4] = {0, 0, 1, 1};
    for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_EQ(out[i], gt[i]); }

    run_compare(CompareType::Less, a, b, 4, out);
    const uint8_t lt[4] = {1, 0, 0, 0};
    for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_EQ(out[i], lt[i]); }

    run_compare(CompareType::GreaterOrEqual, a, b, 4, out);
    const uint8_t ge[4] = {0, 1, 1, 1};
    for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_EQ(out[i], ge[i]); }

    run_compare(CompareType::LessOrEqual, a, b, 4, out);
    const uint8_t le[4] = {1, 1, 0, 0};
    for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_EQ(out[i], le[i]); }
}

NNOPS_TEST(compare_broadcast_and_f16) {
    using nnops::backend::cpu::half;
    half h[3];
    simd::s_store(&h[0], 1.0f);
    simd::s_store(&h[1], 2.0f);
    simd::s_store(&h[2], 3.0f);
    const int64_t h_shape[] = {3};
    TensorView hv(h_shape, DataType::f16, h);

    half t;
    simd::s_store(&t, 1.5f);
    const int64_t t_shape[] = {1};
    TensorView tv(t_shape, DataType::f16, &t);

    CompareAttributes attrs;
    attrs.type = CompareType::Greater;
    const TensorDesc in_arr[] = {hv.desc(), tv.desc()};
    TensorDesc desc0;
    compare_output_desc(attrs, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.dims[0], 3);

    uint8_t out[3] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {hv, tv};
    NNOPS_EXPECT_TRUE(compare(attrs, ov, ins[0], ins[1]) == Status::ok);

    const uint8_t want[3] = {0, 1, 1};
    for (int i = 0; i < 3; ++i) { NNOPS_EXPECT_EQ(out[i], want[i]); }
}

NNOPS_TEST(compare_where_vector_runs) {
    // 37 elements crosses the 8-lane body and leaves a tail, for both the
    // operand-operand and the operand-broadcast forms.
    using nnops::backend::cpu::half;
    constexpr int64_t n = 37;
    float af[n], bf[n];
    uint8_t cond[n];
    for (int64_t i = 0; i < n; ++i) {
        af[i] = static_cast<float>((i * 7) % 11) - 5.0f;
        bf[i] = static_cast<float>((i * 3) % 7) - 3.0f;
        cond[i] = (i % 3 == 0) ? 1 : 0;
    }
    const int64_t shape[] = {n};
    const int64_t one[] = {1};
    float b0 = bf[0];

    auto check_compare = [&](CompareType type, auto pred) {
        TensorView av(shape, DataType::f32, af);
        TensorView bv(shape, DataType::f32, bf);
        TensorView b1v(one, DataType::f32, &b0);
        CompareAttributes attrs;
        attrs.type = type;
        uint8_t out[n], out1[n];
        TensorView ov(shape, DataType::u8, out);
        TensorView o1v(shape, DataType::u8, out1);
        NNOPS_EXPECT_EQ(compare(attrs, ov, av, bv), Status::ok);
        NNOPS_EXPECT_EQ(compare(attrs, o1v, av, b1v), Status::ok);
        for (int64_t i = 0; i < n; ++i) {
            NNOPS_EXPECT_EQ(out[i], pred(af[i], bf[i]) ? uint8_t{1} : uint8_t{0});
            NNOPS_EXPECT_EQ(out1[i], pred(af[i], b0) ? uint8_t{1} : uint8_t{0});
        }
    };
    check_compare(CompareType::Equal, [](float a, float b) { return a == b; });
    check_compare(CompareType::Greater, [](float a, float b) { return a > b; });
    check_compare(CompareType::Less, [](float a, float b) { return a < b; });
    check_compare(CompareType::GreaterOrEqual, [](float a, float b) { return a >= b; });
    check_compare(CompareType::LessOrEqual, [](float a, float b) { return a <= b; });

    // Where: f32 vector + broadcast branch, and f16 exact.
    {
        TensorView cv(shape, DataType::u8, cond);
        TensorView xv(shape, DataType::f32, af);
        TensorView yv(shape, DataType::f32, bf);
        TensorView y1v(one, DataType::f32, &b0);
        float out[n], out1[n];
        TensorView ov(shape, DataType::f32, out);
        TensorView o1v(shape, DataType::f32, out1);
        NNOPS_EXPECT_EQ(where(WhereAttributes{}, ov, cv, xv, yv), Status::ok);
        NNOPS_EXPECT_EQ(where(WhereAttributes{}, o1v, cv, xv, y1v), Status::ok);
        for (int64_t i = 0; i < n; ++i) {
            NNOPS_EXPECT_EQ(out[i], cond[i] ? af[i] : bf[i]);
            NNOPS_EXPECT_EQ(out1[i], cond[i] ? af[i] : b0);
        }
    }
    {
        half ah[n], bh[n], out[n];
        for (int64_t i = 0; i < n; ++i) {
            simd::s_store(&ah[i], af[i]);
            simd::s_store(&bh[i], bf[i]);
        }
        TensorView cv(shape, DataType::u8, cond);
        TensorView xv(shape, DataType::f16, ah);
        TensorView yv(shape, DataType::f16, bh);
        TensorView ov(shape, DataType::f16, out);
        NNOPS_EXPECT_EQ(where(WhereAttributes{}, ov, cv, xv, yv), Status::ok);
        for (int64_t i = 0; i < n; ++i) {
            const float want = cond[i] ? af[i] : bf[i];
            NNOPS_EXPECT_EQ(simd::s_load(&out[i]), want);
        }
        // f16 compare over the same length.
        uint8_t cmp[n];
        TensorView cov(shape, DataType::u8, cmp);
        CompareAttributes attrs;
        attrs.type = CompareType::Greater;
        NNOPS_EXPECT_EQ(compare(attrs, cov, xv, yv), Status::ok);
        for (int64_t i = 0; i < n; ++i) {
            NNOPS_EXPECT_EQ(cmp[i], af[i] > bf[i] ? uint8_t{1} : uint8_t{0});
        }
    }
#if defined(NNOPS_ARCH_AARCH64)
    {
        // bf16 rides the same f32-lane path where the CPU backend admits it.
        using nnops::backend::cpu::bfloat16;
        bfloat16 ab[n], bb[n], out[n];
        for (int64_t i = 0; i < n; ++i) {
            simd::s_store(&ab[i], af[i]);
            simd::s_store(&bb[i], bf[i]);
        }
        TensorView cv(shape, DataType::u8, cond);
        TensorView xv(shape, DataType::bf16, ab);
        TensorView yv(shape, DataType::bf16, bb);
        TensorView ov(shape, DataType::bf16, out);
        NNOPS_EXPECT_EQ(where(WhereAttributes{}, ov, cv, xv, yv), Status::ok);
        for (int64_t i = 0; i < n; ++i) {
            const float want = cond[i] ? simd::s_load(&ab[i]) : simd::s_load(&bb[i]);
            NNOPS_EXPECT_EQ(simd::s_load(&out[i]), want);
        }
        uint8_t cmp[n];
        TensorView cov(shape, DataType::u8, cmp);
        CompareAttributes attrs;
        attrs.type = CompareType::LessOrEqual;
        NNOPS_EXPECT_EQ(compare(attrs, cov, xv, yv), Status::ok);
        for (int64_t i = 0; i < n; ++i) {
            const float av = simd::s_load(&ab[i]);
            const float bv = simd::s_load(&bb[i]);
            NNOPS_EXPECT_EQ(cmp[i], av <= bv ? uint8_t{1} : uint8_t{0});
        }
    }
#endif
}

NNOPS_TEST(compare_nan) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float a[2] = {nan, 1.0f};
    const float b[2] = {nan, nan};
    uint8_t out[2];

    run_compare(CompareType::Equal, a, b, 2, out);
    NNOPS_EXPECT_EQ(out[0], uint8_t(0));
    NNOPS_EXPECT_EQ(out[1], uint8_t(0));

    run_compare(CompareType::Greater, a, b, 2, out);
    NNOPS_EXPECT_EQ(out[0], uint8_t(0));
    NNOPS_EXPECT_EQ(out[1], uint8_t(0));

    run_compare(CompareType::LessOrEqual, a, b, 2, out);
    NNOPS_EXPECT_EQ(out[0], uint8_t(0));
    NNOPS_EXPECT_EQ(out[1], uint8_t(0));
}

NNOPS_TEST(logical_gates) {
    uint8_t a[] = {1, 0, 2, 0};
    uint8_t b[] = {1, 1, 0, 0};
    const int64_t shape[] = {4};
    TensorView av(shape, DataType::u8, a);
    TensorView bv(shape, DataType::u8, b);

    auto run = [&](LogicalType type, const uint8_t* want) {
        LogicalAttributes attrs;
        attrs.type = type;
        const TensorDesc in_arr[] = {av.desc(), bv.desc()};
        TensorDesc desc0;
        logical_output_desc(attrs, in_arr, desc0);
        NNOPS_EXPECT_EQ(desc0.dtype, DataType::u8);
        uint8_t out[4] = {};
        TensorView ov = test::make_channel_first(desc0, out);
        const TensorView ins[] = {av, bv};
        NNOPS_EXPECT_TRUE(logical(attrs, ov, ins[0], ins[1]) == Status::ok);
        for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_EQ(out[i], want[i]); }
    };

    const uint8_t and_want[4] = {1, 0, 0, 0};
    const uint8_t or_want[4] = {1, 1, 1, 0};
    const uint8_t xor_want[4] = {0, 1, 1, 0};
    run(LogicalType::And, and_want);
    run(LogicalType::Or, or_want);
    run(LogicalType::Xor, xor_want);
}

NNOPS_TEST(logical_not_int32) {
    int32_t a[] = {0, 5, -3};
    const int64_t shape[] = {3};
    TensorView av(shape, DataType::s32, a);

    LogicalAttributes attrs;
    attrs.type = LogicalType::Not;
    const TensorDesc in_arr[] = {av.desc()};
    TensorDesc desc0;
    logical_output_desc(attrs, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.dims[0], 3);

    uint8_t out[3] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {av};
    NNOPS_EXPECT_TRUE(logical(attrs, ov, ins[0], {}) == Status::ok);

    const uint8_t want[3] = {1, 0, 0};
    for (int i = 0; i < 3; ++i) { NNOPS_EXPECT_EQ(out[i], want[i]); }
}

NNOPS_TEST(logical_rejects_float) {
    float a[] = {1.0f, 0.0f};
    const int64_t shape[] = {2};
    TensorView av(shape, DataType::f32, a);
    uint8_t out[2] = {};

    LogicalAttributes attrs;
    attrs.type = LogicalType::Not;
    const TensorDesc in_arr[] = {av.desc()};
    const TensorDesc out_desc[] = {av.desc()};
    NNOPS_EXPECT_TRUE(logical_validate(attrs, in_arr, out_desc) == Status::unsupported);

    TensorView ov = test::make_channel_first(av.desc(), out);
    const TensorView ins[] = {av};
    NNOPS_EXPECT_TRUE(logical(attrs, ov, ins[0], {}) == Status::unsupported);
}

NNOPS_TEST(compare_rejects_mixed_dtypes) {
    const int64_t shape[] = {2};
    float a[] = {1, 2};
    using nnops::backend::cpu::half;
    half h[2] = {};
    TensorView av(shape, DataType::f32, a);
    TensorView hv(shape, DataType::f16, h);

    const TensorDesc in_arr[] = {av.desc(), hv.desc()};
    const TensorDesc out_desc[] = {av.desc()};
    NNOPS_EXPECT_TRUE(compare_validate(CompareAttributes{}, in_arr, out_desc) ==
                      Status::invalid_argument);
}
#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_general_test_where_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::cg;



// =========================================================================
//  Compare / Logical
// =========================================================================

NNOPS_TEST(cuda_compare_broadcast) {
    const std::vector<int64_t> a_shape = {2, 3, 4};
    const std::vector<int64_t> b_shape = {2, 1, 4};
    HostTensor a = make_host_random(a_shape, DataType::f32, false, 41, -1.0f, 1.0f);
    HostTensor b = make_host_random(b_shape, DataType::f32, false, 43, -1.0f, 1.0f);
    reinterpret_cast<float*>(a.bytes.data())[5] = std::nanf("");

    for (CompareType t : {CompareType::Equal, CompareType::Greater, CompareType::Less,
                          CompareType::GreaterOrEqual, CompareType::LessOrEqual}) {
        CompareAttributes attrs;
        attrs.type = t;
        cg_check(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return compare_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return compare(a, o[0], i[0], i[1], c); }), {&a, &b}, 0.0,
              "compare f32");
    }

    HostTensor ia = cg_make_host_int(a_shape, DataType::s32, 47, -5, 5);
    HostTensor ib = cg_make_host_int(b_shape, DataType::s32, 53, -5, 5);
    CompareAttributes eq;
    cg_check(free_op(eq, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return compare_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return compare(a, o[0], i[0], i[1], c); }), {&ia, &ib}, 0.0,
          "compare s32");
}


NNOPS_TEST(cuda_logical_broadcast) {
    const std::vector<int64_t> a_shape = {2, 3, 4};
    const std::vector<int64_t> b_shape = {3, 1};
    HostTensor a = cg_make_host_int(a_shape, DataType::u8, 59, 0, 3);
    HostTensor b = cg_make_host_int(b_shape, DataType::u8, 61, 0, 1);
    for (LogicalType t : {LogicalType::And, LogicalType::Or, LogicalType::Xor}) {
        LogicalAttributes attrs;
        attrs.type = t;
        cg_check(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return logical_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return logical(a, o[0], i[0], i[1], c); }), {&a, &b}, 0.0,
              "logical u8");
    }
    LogicalAttributes not_a;
    not_a.type = LogicalType::Not;
    cg_check(free_op(not_a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return logical_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) {
                        return logical(a, o[0], i[0],
                                       i.size() > 1 ? i[1] : TensorView{}, c);
                    }),
          {&a}, 0.0, "logical not");

    HostTensor ia = cg_make_host_int(a_shape, DataType::s32, 67, -2, 2);
    HostTensor ib = cg_make_host_int(b_shape, DataType::s32, 71, -2, 2);
    LogicalAttributes attrs;
    cg_check(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return logical_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return logical(a, o[0], i[0], i[1], c); }), {&ia, &ib}, 0.0,
          "logical s32");
}


// =========================================================================
//  Where
// =========================================================================

NNOPS_TEST(cuda_where_broadcast) {
    const std::vector<int64_t> out_shape = {2, 3, 4};
    HostTensor cond = cg_int_t({2, 1, 4}, DataType::u8, 73, 0, 1);
    HostTensor x = make_host_random(out_shape, DataType::f32, false, 79, -1.0f, 1.0f);
    HostTensor y = cg_rand_t({3, 4}, DataType::f32, false, 83, -1.0f, 1.0f);
    cg_check(free_op(WhereAttributes{}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return where_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return where(a, o[0], i[0], i[1], i[2], c); }), {&cond, &x, &y}, 0.0,
          "where f32 broadcast");

    HostTensor ix = cg_make_host_int(out_shape, DataType::s32, 89, -9, 9);
    HostTensor iy = cg_int_t({3, 4}, DataType::s32, 97, -9, 9);
    cg_check(free_op(WhereAttributes{}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return where_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return where(a, o[0], i[0], i[1], i[2], c); }), {&cond, &ix, &iy}, 0.0,
          "where s32 broadcast");
}

}  // namespace cuda_merged_general_test_where_cpp
#endif  // NNOPS_HAS_CUDA
