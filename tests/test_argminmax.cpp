/// @file test_argminmax.cpp
/// @brief ArgMax / ArgMin (CPU and CUDA): hand-verified indices, brute-force cross-checks,
/// and the descriptor surface.

#include "nnops/ops/argminmax.hpp"
#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "common/test_helpers.hpp"

#include <vector>
#include <cstring>
#include <limits>
#include "common/cuda_test_helper.hpp"
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include "common/cuda_test_helper.hpp"

using namespace nnops;

namespace {

std::vector<TensorDesc> argmax_desc(const ArgMinMaxAttributes& attrs,
                                    std::span<const TensorDesc> inputs)
{
    TensorDesc out;
    if (!is_ok(argminmax_output_desc(attrs, inputs, out))) {
        return {};
    }
    return {out};
}

Status argmax_run(const ArgMinMaxAttributes& attrs, TensorView& out,
                  std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return argmax(attrs, out, inputs[0], ctx);
}

Status argmax_run(const ArgMinMaxAttributes& attrs, std::span<TensorView> outs,
                  std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return argmax(attrs, outs[0], inputs[0], ctx);
}

std::vector<TensorDesc> argmin_desc(const ArgMinMaxAttributes& attrs,
                                    std::span<const TensorDesc> inputs)
{
    TensorDesc out;
    if (!is_ok(argminmax_output_desc(attrs, inputs, out))) {
        return {};
    }
    return {out};
}

Status argmin_run(const ArgMinMaxAttributes& attrs, TensorView& out,
                  std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return argmin(attrs, out, inputs[0], ctx);
}

Status argmin_run(const ArgMinMaxAttributes& attrs, std::span<TensorView> outs,
                  std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return argmin(attrs, outs[0], inputs[0], ctx);
}

}  // namespace

// ============================================================
// Hand-verified tests — ArgMax
// ============================================================

NNOPS_TEST(argmax_1d_basic) {
    const int64_t shape[] = {5};
    float data[] = {1.0f, 5.0f, 3.0f, 9.0f, 2.0f};
    int64_t out_data = -1;

    TensorView in(shape, DataType::f32, data);

    ArgMinMaxAttributes attrs;
    attrs.type = ArgMinMaxType::Max;
    attrs.axis = 0;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = argmax_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 0);  // scalar
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::s64);

    auto output = test::make_channel_first(descs[0], &out_data);
    const TensorView ins[] = {in};
    argmax_run(attrs, output, ins);

    NNOPS_EXPECT_EQ(out_data, 3);  // index of max (9.0)
}

NNOPS_TEST(argmax_1d_with_keepdims) {
    const int64_t shape[] = {5};
    float data[] = {10.0f, 3.0f, 7.0f, 1.0f, 8.0f};
    int64_t out_data[1] = {-1};

    TensorView in(shape, DataType::f32, data);

    ArgMinMaxAttributes attrs;
    attrs.type = ArgMinMaxType::Max;
    attrs.axis = 0;
    attrs.keepdims = true;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = argmax_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 1);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 1);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::s64);

    auto output = test::make_channel_first(descs[0], out_data);
    const TensorView ins[] = {in};
    argmax_run(attrs, output, ins);

    NNOPS_EXPECT_EQ(out_data[0], 0);  // max at index 0 (10.0)
}

NNOPS_TEST(argmax_2d_axis1) {
    const int64_t shape[] = {2, 4};  // 4 columns per row, axis=1
    float data[] = {1.0f, 9.0f, 3.0f, 2.0f,
                    5.0f, 1.0f, 8.0f, 4.0f};
    int64_t out_data[2] = {-1, -1};

    TensorView in(shape, DataType::f32, data);

    ArgMinMaxAttributes attrs;
    attrs.type = ArgMinMaxType::Max;
    attrs.axis = 1;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = argmax_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 1);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 2);

    auto output = test::make_channel_first(descs[0], out_data);
    const TensorView ins[] = {in};
    argmax_run(attrs, output, ins);

    NNOPS_EXPECT_EQ(out_data[0], 1);  // row 0: max 9.0 at idx 1
    NNOPS_EXPECT_EQ(out_data[1], 2);  // row 1: max 8.0 at idx 2
}

NNOPS_TEST(argmax_3d_axis0) {
    const int64_t shape[] = {3, 2, 2};  // axis=0: per (row,col) depth argmax
    // Depth 0: [1,2; 3,4]  Depth 1: [5,6; 7,8]  Depth 2: [2,1; 4,3]
    float data[] = {1.0f, 2.0f, 3.0f, 4.0f,
                    5.0f, 6.0f, 7.0f, 8.0f,
                    2.0f, 1.0f, 4.0f, 3.0f};
    int64_t out_data[4] = {-1};

    TensorView in(shape, DataType::f32, data);

    ArgMinMaxAttributes attrs;
    attrs.type = ArgMinMaxType::Max;
    attrs.axis = 0;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = argmax_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 2);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 2);
    NNOPS_EXPECT_EQ(descs[0].dims[1], 2);

    auto output = test::make_channel_first(descs[0], out_data);
    const TensorView ins[] = {in};
    argmax_run(attrs, output, ins);

    // Position (0,0): depths [1, 5, 2] → max 5 at depth 1
    NNOPS_EXPECT_EQ(out_data[0], 1);
    // Position (0,1): depths [2, 6, 1] → max 6 at depth 1
    NNOPS_EXPECT_EQ(out_data[1], 1);
    // Position (1,0): depths [3, 7, 4] → max 7 at depth 1
    NNOPS_EXPECT_EQ(out_data[2], 1);
    // Position (1,1): depths [4, 8, 3] → max 8 at depth 1
    NNOPS_EXPECT_EQ(out_data[3], 1);
}

// ============================================================
// Hand-verified tests — ArgMin
// ============================================================

NNOPS_TEST(argmin_1d_basic) {
    const int64_t shape[] = {5};
    float data[] = {8.0f, 5.0f, 1.0f, 9.0f, 2.0f};
    int64_t out_data = -1;

    TensorView in(shape, DataType::f32, data);

    ArgMinMaxAttributes attrs;
    attrs.type = ArgMinMaxType::Min;
    attrs.axis = 0;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = argmin_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 0);  // scalar
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::s64);

    auto output = test::make_channel_first(descs[0], &out_data);
    const TensorView ins[] = {in};
    argmin_run(attrs, output, ins);

    NNOPS_EXPECT_EQ(out_data, 2);  // min 1.0 at idx 2
}

NNOPS_TEST(argmin_2d_axis1) {
    const int64_t shape[] = {2, 3};
    float data[] = {5.0f, 1.0f, 8.0f,
                    4.0f, 7.0f, 2.0f};
    int64_t out_data[2] = {-1, -1};

    TensorView in(shape, DataType::f32, data);

    ArgMinMaxAttributes attrs;
    attrs.type = ArgMinMaxType::Min;
    attrs.axis = 1;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = argmin_desc(attrs, desc_arr);

    auto output = test::make_channel_first(descs[0], out_data);
    const TensorView ins[] = {in};
    argmin_run(attrs, output, ins);

    NNOPS_EXPECT_EQ(out_data[0], 1);  // row 0: min 1.0 at idx 1
    NNOPS_EXPECT_EQ(out_data[1], 2);  // row 1: min 2.0 at idx 2
}

// ============================================================
// Random tests
// ============================================================

NNOPS_TEST(argmax_random_vs_ref) {
    auto [data, in] = test::make_random_tensor({4, 10}, -1.0f, 1.0f, 123);

    ArgMinMaxAttributes attrs;
    attrs.type = ArgMinMaxType::Max;
    attrs.axis = 1;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = argmax_desc(attrs, desc_arr);

    std::vector<int64_t> out_data(4, -1);
    auto output = test::make_channel_first(descs[0], out_data.data());
    const TensorView ins[] = {in};
    argmax_run(attrs, output, ins);

    for (int64_t r = 0; r < 4; ++r) {
        int64_t best_idx = 0;
        float best_val = data[r * 10];
        for (int64_t c = 1; c < 10; ++c) {
            if (data[r * 10 + c] > best_val) {
                best_val = data[r * 10 + c];
                best_idx = c;
            }
        }
        NNOPS_EXPECT_EQ(out_data[r], best_idx);
    }
}

NNOPS_TEST(argmin_random_vs_ref) {
    auto [data, in] = test::make_random_tensor({3, 8}, -1.0f, 1.0f, 456);

    ArgMinMaxAttributes attrs;
    attrs.type = ArgMinMaxType::Min;
    attrs.axis = 1;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = argmin_desc(attrs, desc_arr);

    std::vector<int64_t> out_data(3, -1);
    auto output = test::make_channel_first(descs[0], out_data.data());
    const TensorView ins[] = {in};
    argmin_run(attrs, output, ins);

    for (int64_t r = 0; r < 3; ++r) {
        int64_t best_idx = 0;
        float best_val = data[r * 8];
        for (int64_t c = 1; c < 8; ++c) {
            if (data[r * 8 + c] < best_val) {
                best_val = data[r * 8 + c];
                best_idx = c;
            }
        }
        NNOPS_EXPECT_EQ(out_data[r], best_idx);
    }
}

// ============================================================
// The walk follows the strides, not the shape
// ============================================================

/// A 5-element row stored in an 8-element pitch, reduced along the channel axis
/// so the dims after it (H, W) are the ones the pitch breaks. The padding cells
/// hold a value that would win, so a walk that reads them answers with the wrong
/// index rather than settling for a tie.
NNOPS_TEST(argmax_pitched_row) {
    constexpr int64_t N = 2, C = 4, H = 3, W = 5;
    constexpr int64_t pitch = 8;
    constexpr float pad_val = 100.0f;

    std::vector<float> logical(N * C * H * W);
    for (size_t i = 0; i < logical.size(); ++i) {
        logical[i] = static_cast<float>((i * 37) % 23) * 0.5f;
    }
    auto at = [&](int64_t n, int64_t c, int64_t h, int64_t w) -> float {
        return logical[((n * C + c) * H + h) * W + w];
    };

    std::vector<float> storage(N * C * H * pitch, pad_val);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t w = 0; w < W; ++w) {
                    storage[((n * C + c) * H + h) * pitch + w] = at(n, c, h, w);
                }
            }
        }
    }

    const int64_t shape[] = {N, C, H, W};
    TensorView in(shape, DataType::f32, storage.data(), pitch * 4);

    ArgMinMaxAttributes attrs;
    attrs.type = ArgMinMaxType::Max;
    attrs.axis = 1;
    const TensorDesc d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = argmax_desc(attrs, desc_arr);

    std::vector<int64_t> out_data(N * H * W, -1);
    auto output = test::make_channel_first(descs[0], out_data.data());
    const TensorView ins[] = {in};
    argmax_run(attrs, output, ins);

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t w = 0; w < W; ++w) {
                int64_t best_idx = 0;
                float best_val = at(n, 0, h, w);
                for (int64_t c = 1; c < C; ++c) {
                    if (at(n, c, h, w) > best_val) {
                        best_val = at(n, c, h, w);
                        best_idx = c;
                    }
                }
                NNOPS_EXPECT_EQ(out_data[(n * H + h) * W + w], best_idx);
            }
        }
    }
}

/// Channel-last memory: dims are (n, h, w, c) with the channel innermost,
/// reduced over the channel — nothing follows the axis, so the remaining dims
/// are a plain dense walk.
NNOPS_TEST(argmax_nhwc) {
    constexpr int64_t N = 2, C = 4, H = 3, W = 5;

    // Memory order (n, h, w, c).
    std::vector<float> storage(N * H * W * C);
    for (size_t i = 0; i < storage.size(); ++i) {
        storage[i] = static_cast<float>((i * 29) % 17) * 0.25f;
    }
    auto at = [&](int64_t n, int64_t c, int64_t h, int64_t w) -> float {
        return storage[((n * H + h) * W + w) * C + c];
    };

    const int64_t shape[] = {N, H, W, C};
    TensorView in(shape, DataType::f32, storage.data(), TensorLayout::NHWC);

    ArgMinMaxAttributes attrs;
    attrs.type = ArgMinMaxType::Max;
    attrs.axis = 3;  // the channel is the last axis
    const TensorDesc d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = argmax_desc(attrs, desc_arr);

    // The output inherits the input layout, so it is NHWC too: the
    // values are read back through its own strides.
    std::vector<int64_t> out_data(N * H * W, -1);
    auto output = test::make_channel_first(descs[0], out_data.data());
    const TensorView ins[] = {in};
    argmax_run(attrs, output, ins);

    const int64_t o_n = output.stride_elems(0);
    const int64_t o_h = output.stride_elems(1);
    const int64_t o_w = output.stride_elems(2);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t w = 0; w < W; ++w) {
                int64_t best_idx = 0;
                float best_val = at(n, 0, h, w);
                for (int64_t c = 1; c < C; ++c) {
                    if (at(n, c, h, w) > best_val) {
                        best_val = at(n, c, h, w);
                        best_idx = c;
                    }
                }
                NNOPS_EXPECT_EQ(out_data[n * o_n + h * o_h + w * o_w], best_idx);
            }
        }
    }
}

NNOPS_TEST(argmax_class_1d) {
    const int64_t shape[] = {4};
    float data[] = {1.0f, 8.0f, 3.0f, 6.0f};
    int64_t out_data = -1;

    TensorView in(shape, DataType::f32, data);

    ArgMinMaxAttributes attrs;
    attrs.type = ArgMinMaxType::Max;
    attrs.axis = 0;
    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = argmax_desc(attrs, desc_arr);

    auto output = test::make_channel_first(descs[0], &out_data);
    const TensorView ins[] = {in};
    argmax_run(attrs, output, ins);

    NNOPS_EXPECT_EQ(out_data, 1);  // max 8.0 at idx 1
}

NNOPS_TEST(argmin_class_1d) {
    const int64_t shape[] = {4};
    float data[] = {7.0f, 3.0f, 9.0f, 1.0f};
    int64_t out_data = -1;

    TensorView in(shape, DataType::f32, data);

    ArgMinMaxAttributes attrs;
    attrs.type = ArgMinMaxType::Min;
    attrs.axis = 0;
    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = argmin_desc(attrs, desc_arr);

    auto output = test::make_channel_first(descs[0], &out_data);
    const TensorView ins[] = {in};
    argmin_run(attrs, output, ins);

    NNOPS_EXPECT_EQ(out_data, 3);  // min 1.0 at idx 3
}

// The vector reduction must include the partial lane block past its last full
// vector, and its NaN rule must match the scalar order: a NaN at index 0 keeps
// index 0, a NaN later is skipped.
NNOPS_TEST(argmax_vector_tail_and_nan) {
    const float nan = std::numeric_limits<float>::quiet_NaN();

    auto run_1d = [&](const std::vector<float>& vals, ArgMinMaxType type,
                      const char* what) -> int64_t {
        const int64_t shape[] = {static_cast<int64_t>(vals.size())};
        TensorView in(shape, DataType::f32, const_cast<float*>(vals.data()));
        ArgMinMaxAttributes attrs;
        attrs.type = type;
        attrs.axis = 0;
        const TensorDesc d_in = in.desc();
        const TensorDesc desc_arr[] = {d_in};
        auto descs = argmax_desc(attrs, desc_arr);
        int64_t out_data = -1;
        auto output = test::make_channel_first(descs[0], &out_data);
        const TensorView ins[] = {in};
        const Status st = (type == ArgMinMaxType::Max) ? argmax_run(attrs, output, ins) :
                                                         argmin_run(attrs, output, ins);
        NNOPS_EXPECT_EQ(st, Status::ok);
        (void)what;
        return out_data;
    };

    {
        std::vector<float> vals(37, 1.0f);
        vals[36] = 9.0f;
        NNOPS_EXPECT_EQ(run_1d(vals, ArgMinMaxType::Max, "tail max"), int64_t(36));
    }
    {
        std::vector<float> vals(37, 1.0f);
        vals[33] = -9.0f;
        NNOPS_EXPECT_EQ(run_1d(vals, ArgMinMaxType::Min, "tail min"), int64_t(33));
    }
    {
        std::vector<float> vals(64, 1.0f);
        vals[5] = nan;
        vals[50] = 7.0f;
        NNOPS_EXPECT_EQ(run_1d(vals, ArgMinMaxType::Max, "mid nan"), int64_t(50));
    }
    {
        std::vector<float> vals(64, 1.0f);
        vals[0] = nan;
        vals[50] = 7.0f;
        NNOPS_EXPECT_EQ(run_1d(vals, ArgMinMaxType::Max, "first nan"), int64_t(0));
    }
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_argminmax {

using namespace nnops;
using namespace nnops::test;

namespace {

/// A dense s64 tensor laid out like the operator's own output descriptor. The
/// descriptor's dims array is longer than its rank, so the view must be built
/// from `rank` entries rather than from the array.
HostTensor make_output(const TensorDesc& od)
{
    const auto shape = std::span<const int64_t>(od.dims.data(),
                                                static_cast<size_t>(od.rank));
    HostTensor t;
    const TensorView probe(shape, od.dtype, nullptr, od.layout);
    // A rank-0 output has no elements to size the buffer from.
    t.bytes.assign(static_cast<size_t>(std::max<int64_t>(probe.storage_bytes(), 8)),
                   std::byte{0});
    t.view = TensorView(shape, od.dtype, t.bytes.data(), od.layout);
    return t;
}

struct ArgCase {
    std::vector<int64_t> shape;
    int64_t axis = -1;
    ArgMinMaxType type = ArgMinMaxType::Max;
    bool use_argmin = false;
    bool keepdims = false;
    bool padded = false;
    TensorLayout layout = TensorLayout::Dense;
    DataType dtype = DataType::f32;
};

/// The index tensors are s64, which the shared float comparison does not widen,
/// so they are compared as integers. Both sides are dense, so the memory order is
/// the comparison: the point of the test is that the two backends agree on where
/// every index goes, and a padded or NHWC output would only hide that.
void expect_index_same(const HostTensor& got, const HostTensor& want, const char* what)
{
    const int64_t n = got.view.numel();
    const auto* gp = reinterpret_cast<const int64_t*>(got.bytes.data());
    const auto* wp = reinterpret_cast<const int64_t*>(want.bytes.data());
    for (int64_t i = 0; i < n; ++i) {
        if (gp[i] != wp[i]) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "%s: at %lld got %lld want %lld", what,
                          static_cast<long long>(i), static_cast<long long>(gp[i]),
                          static_cast<long long>(wp[i]));
            throw std::runtime_error(msg);
        }
    }
}

/// The CPU/device call for one case: argmax() or argmin(), the name picking
/// the comparison direction.
auto arg_call(const ArgCase& c, const ArgMinMaxAttributes& attrs)
{
    return [c, attrs](TensorView& out, std::span<const TensorView> in,
                      const ComputeContext& ctx) {
        return c.use_argmin ? argmin(attrs, out, in[0], ctx)
                            : argmax(attrs, out, in[0], ctx);
    };
}

/// Run one case over a given activation: CPU first (the oracle), then the same
/// bytes on the device, and compare the two index tensors.
void run_host(const HostTensor& act, const ArgCase& c, const char* what)
{
    ArgMinMaxAttributes attrs;
    attrs.type = c.type;
    attrs.axis = c.axis;
    attrs.keepdims = c.keepdims;

    const std::vector<TensorDesc> descs = {act.view.desc()};
    const std::vector<TensorDesc> outs = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return argminmax_output_desc(at, d, o); }, descs);
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();
    NNOPS_EXPECT_EQ(od.dtype, DataType::s64);

    HostTensor out_ref = make_output(od);
    HostTensor out_dev = make_output(od);

    std::vector<TensorView> cpu_ins = {act.view};
    cpu_run_fn(arg_call(c, attrs), out_ref.view, cpu_ins);

    DeviceTensor dact = to_device(act);
    std::vector<TensorView> dev_ins = {dact.view};
    DeviceTensor dout = alloc_like(out_dev.view, out_dev);
    cuda_run_fn(arg_call(c, attrs), dout.view, dev_ins);
    from_device(dout, out_dev);

    expect_index_same(out_dev, out_ref, what);
}

void run_case(const ArgCase& c, const char* what)
{
    HostTensor act = make_host_random(c.shape, c.dtype, c.padded, 41, -1.0f, 1.0f,
                                      c.layout);
    run_host(act, c, what);
}

/// A dense f32 host tensor filled from `vals` in memory order.
HostTensor make_host_values(std::span<const int64_t> shape,
                            const std::vector<float>& vals,
                            TensorLayout layout = TensorLayout::Dense)
{
    HostTensor t;
    const TensorView probe(shape, DataType::f32, nullptr, layout);
    t.bytes.assign(probe.storage_bytes(), std::byte{0});
    t.view = TensorView(shape, DataType::f32, t.bytes.data(), layout);
    auto* p = reinterpret_cast<float*>(t.bytes.data());
    for (size_t i = 0; i < vals.size(); ++i) { p[i] = vals[i]; }
    return t;
}

}  // namespace

// ============================================================
// The axis is the last one: the warp-a-row kernel
// ============================================================

NNOPS_TEST(cuda_argmax_axis_last) {
    {
        ArgCase c;   // one row: a single warp walks the whole axis
        c.shape = {1024};
        c.axis = 0;
        run_case(c, "cuda_argmax_axis_last");
    }
    {
        ArgCase c;   // the logits shape
        c.shape = {8, 1000};
        run_case(c, "cuda_argmax_axis_last");
    }
    {
        ArgCase c;   // the same with keepdims
        c.shape = {8, 1000};
        c.keepdims = true;
        run_case(c, "cuda_argmax_axis_last");
    }
    {
        ArgCase c;   // an axis just past a warp
        c.shape = {4, 33};
        c.axis = 1;
        run_case(c, "cuda_argmax_axis_last");
    }
    {
        ArgCase c;   // the same, on the ArgMin entry point
        c.shape = {5, 17};
        c.axis = -1;
        c.type = ArgMinMaxType::Min;
        c.use_argmin = true;
        run_case(c, "cuda_argmax_axis_last");
    }
    {
        ArgCase c;   // f16
        c.shape = {3, 64};
        c.dtype = DataType::f16;
        run_case(c, "cuda_argmax_axis_last");
    }
}

// ============================================================
// Any other axis: the thread-per-output kernel
// ============================================================

NNOPS_TEST(cuda_argmax_inner) {
    {
        ArgCase c;   // a channel plane: inner = H*W
        c.shape = {4, 16, 8, 8};
        c.axis = 1;
        run_case(c, "cuda_argmax_inner");
    }
    {
        ArgCase c;   // a narrow inner tail
        c.shape = {2, 8, 12, 10};
        c.axis = 2;
        run_case(c, "cuda_argmax_inner");
    }
    {
        ArgCase c;   // axis 0: one outer step, a wide inner run
        c.shape = {4, 6, 5};
        c.axis = 0;
        run_case(c, "cuda_argmax_inner");
    }
    {
        ArgCase c;   // keepdims keeps the reduced axis at one
        c.shape = {3, 7, 5, 9};
        c.axis = 1;
        c.keepdims = true;
        run_case(c, "cuda_argmax_inner");
    }
    {
        ArgCase c;   // ArgMin, f16
        c.shape = {2, 6, 7, 4};
        c.axis = 2;
        c.type = ArgMinMaxType::Min;
        c.use_argmin = true;
        c.dtype = DataType::f16;
        run_case(c, "cuda_argmax_inner");
    }
}

// ============================================================
// A padded pitch, both ends of the axis
// ============================================================

NNOPS_TEST(cuda_argmax_padded) {
    {
        ArgCase c;   // the padded axis is the reduced one
        c.shape = {3, 5, 7, 11};
        c.axis = 3;
        c.padded = true;
        run_case(c, "cuda_argmax_padded");
    }
    {
        ArgCase c;   // the padded pitch is the inner tail
        c.shape = {3, 5, 7, 11};
        c.axis = 2;
        c.padded = true;
        run_case(c, "cuda_argmax_padded");
    }
    {
        ArgCase c;   // a padded plane, batch above one
        c.shape = {2, 4, 9, 13};
        c.axis = 1;
        c.padded = true;
        run_case(c, "cuda_argmax_padded");
    }
}

// ============================================================
// NHWC: the dims after the axis are interleaved
// ============================================================

NNOPS_TEST(cuda_argmax_nhwc) {
    {
        ArgCase c;   // the channel is the axis, the spatial tail is interleaved
        c.shape = {4, 8, 8, 16};
        c.axis = 3;
        c.layout = TensorLayout::NHWC;
        run_case(c, "cuda_argmax_nhwc");
    }
    {
        ArgCase c;   // a spatial axis: the channel sits inside the inner group
        c.shape = {2, 12, 10, 8};
        c.axis = 1;
        c.layout = TensorLayout::NHWC;
        run_case(c, "cuda_argmax_nhwc");
    }
    {
        ArgCase c;   // the batch axis: a single outer position, a wide tail
        c.shape = {4, 5, 6};
        c.axis = 0;
        c.layout = TensorLayout::NHWC;
        run_case(c, "cuda_argmax_nhwc");
    }
    {
        ArgCase c;   // keepdims, ArgMin, f16
        c.shape = {3, 5, 7, 8};
        c.axis = 2;
        c.keepdims = true;
        c.type = ArgMinMaxType::Min;
        c.use_argmin = true;
        c.dtype = DataType::f16;
        c.layout = TensorLayout::NHWC;
        run_case(c, "cuda_argmax_nhwc");
    }
}

// ============================================================
// The tie and NaN rules, built by hand
// ============================================================

NNOPS_TEST(cuda_argmax_ties) {
    // Four values, so most rows tie and the first of the tied indices has to
    // survive both the warp tree and the scalar walk.
    std::vector<float> vals;
    for (size_t i = 0; i < 8 * 40; ++i) {
        vals.push_back(static_cast<float>(i % 4));
    }
    {
        ArgCase c;
        c.shape = {8, 40};
        run_host(make_host_values(c.shape, vals), c, "cuda_argmax_ties");
    }
    {
        ArgCase c;
        c.shape = {8, 5, 8};
        c.axis = 1;
        run_host(make_host_values(c.shape, vals), c, "cuda_argmax_ties");
    }
    {
        ArgCase c;
        c.shape = {8, 40};
        c.type = ArgMinMaxType::Min;
        c.use_argmin = true;
        run_host(make_host_values(c.shape, vals), c, "cuda_argmax_ties");
    }
}

NNOPS_TEST(cuda_argmax_nan) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    // Row 0 starts on a NaN, row 1 holds one in the middle, row 2 is all NaN.
    const std::vector<float> vals = {nan, 1.0f, 2.0f,
                                     1.0f, nan, 3.0f,
                                     nan, nan, nan};
    ArgCase c;
    c.shape = {3, 3};

    HostTensor act = make_host_values(c.shape, vals);
    run_host(act, c, "cuda_argmax_nan");

    // ... and the same rule read back off the reference: a NaN at index 0 keeps
    // the answer at 0, a NaN anywhere else is skipped.
    ArgMinMaxAttributes attrs;
    attrs.axis = 1;
    const auto call = [attrs](TensorView& o, std::span<const TensorView> i,
                              const ComputeContext& ctx) {
        return argmax(attrs, o, i[0], ctx);
    };
    const TensorDesc in_desc = act.view.desc();
    TensorDesc od;
    NNOPS_EXPECT_TRUE(is_ok(argminmax_output_desc(attrs, {&in_desc, 1}, od)));
    HostTensor out = make_output(od);
    std::vector<TensorView> ins = {act.view};
    cpu_run_fn(call, out.view, ins);
    const auto* p = reinterpret_cast<const int64_t*>(out.bytes.data());
    NNOPS_EXPECT_EQ(p[0], int64_t(0));   // x[0] is NaN
    NNOPS_EXPECT_EQ(p[1], int64_t(2));   // 3.0, the NaN skipped
    NNOPS_EXPECT_EQ(p[2], int64_t(0));   // all NaN
}
}  // namespace cuda_merged_merged_argminmax
#endif  // NNOPS_HAS_CUDA
