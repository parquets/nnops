#pragma once
/// @file cuda_elementwise_helpers.hpp
/// @brief Shared helpers for the merged CUDA elementwise cases.
#ifdef NNOPS_HAS_CUDA
#include "nnops/ops/activation.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/eltwise.hpp"
#include "nnops/ops/unary.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"
#include "common/cuda_test_helper.hpp"
#include <vector>
namespace nnops::test::ce {
constexpr float kF32Abs = 2e-4f;
constexpr float kF32Rel = 2e-4f;
constexpr float kF16Abs = 2e-2f;
constexpr float kF16Rel = 4e-2f;

void run_activation(ActivationType type, std::vector<int64_t> shape, DataType dt,
                    bool padded, TensorLayout layout = TensorLayout::NHWC,
                    bool add_to = false, const char* what = "")
{
    ActivationAttributes attrs;
    attrs.type = type;
    attrs.add_to = add_to;

    HostTensor in = make_host_random(shape, dt, padded, 17, -1.0f, 1.0f, layout);
    const HostTensor ins[] = {in};
    // The CPU route evaluates the transcendental ones with its own SIMD
    // approximation, so this is a tolerance compare, not a byte compare.
    const float tol_abs = dt == DataType::f16 ? kF16Abs : kF32Abs;
    const float tol_rel = dt == DataType::f16 ? kF16Rel : kF32Rel;
    run_op_close(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return activation_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return activation(a, o[0], i[0], {}, c); }), ins,
                 tol_abs, tol_rel, what);
}

void run_softmax(std::vector<int64_t> shape, int64_t axis, DataType dt,
                 bool padded, TensorLayout layout = TensorLayout::NHWC,
                 bool log_softmax = false, const char* what = "",
                 float tol_abs = 0.0f, float tol_rel = 0.0f,
                 float temperature = 1.0f)
{
    SoftmaxAttributes attrs;
    attrs.axis = axis;
    attrs.log_softmax = log_softmax;
    attrs.temperature = temperature;

    // NHWC views must stay dense: their strides never consult the pitch.
    const bool pad = padded && !is_channel_last(layout);
    HostTensor in = make_host_random(shape, dt, pad, 19, -4.0f, 4.0f, layout);
    const HostTensor ins[] = {in};
    run_op_close(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return softmax_output_desc(at, d, o); },
                         [](const SoftmaxAttributes& a, std::span<TensorView> o,
                            std::span<const TensorView> i, const ComputeContext& c) {
                             return softmax(a, o[0], i[0], c);
                         }),
                 ins, tol_abs, tol_rel, what);
}

QuantParams per_tensor(float scale, int32_t zp)
{
    QuantParams qp;
    qp.scale = scale;
    qp.zero_point = zp;
    return qp;
}

/// Random per-row parameters over `rows`; the caller binds them to a view.
void fill_per_token(int64_t rows, uint64_t seed, std::vector<float>& scale,
                    std::vector<int32_t>& zp, QuantParams& qp)
{
    scale.resize(static_cast<size_t>(rows));
    zp.resize(static_cast<size_t>(rows));
    XorShift128 rng(seed);
    for (int64_t r = 0; r < rows; ++r) {
        scale[static_cast<size_t>(r)] = rng.next_float(0.01f, 0.05f);
        zp[static_cast<size_t>(r)] = static_cast<int32_t>(rng.next_u64() % 9) - 4;
    }
    qp.granularity = QuantGranularity::PerToken;
    qp.scale_data = scale.data();
    qp.zero_point_data = zp.data();
    qp.num_scales = rows;
}
}  // namespace nnops::test::ce
#endif  // NNOPS_HAS_CUDA
