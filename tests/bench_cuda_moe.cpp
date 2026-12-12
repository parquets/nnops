/// @file bench_cuda_moe.cpp
/// @brief CUDA throughput for the two fused-FFN operators: Linear's gated form
///        (SwiGLU/GeGLU) and MoE's routed experts.
///
/// Gated Linear is one GEMM over the [2N, K] weight plus one combine pass, so a
/// row prices the whole fused FFN projection against the GEMM's own 2·M·2N·K.
/// MoE adds the routing, the gather and the per-token mixing around
/// `k · (FC1 + FC2)` per token, so its rows price a full sparse layer.
///
/// The shapes are the LLM regimes: a prefill batch through a wide FFN, the
/// decode row, and a narrow E so the grouped grid is thin. Every weight is
/// uploaded once and every timing is a CUDA-event median.
///
/// Only compiled under NNOPS_HAS_CUDA.

#include "nnops/ops/linear.hpp"
#include "nnops/ops/moe.hpp"
#include "common/bench_harness.hpp"
#include "common/cuda_test_helper.hpp"
#include "common/cuda_bench_helper.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef NNOPS_HAS_CUDA

using namespace nnops;
using namespace nnops::test;

namespace {

auto linear_call(const LinearAttributes& attrs)
{
    return [attrs](TensorView& o, std::span<const TensorView> i,
                   const ComputeContext& c) {
        return linear(attrs, o, i[0], i[1], i.size() > 2 ? i[2] : TensorView{}, c);
    };
}

auto moe_call(const MoEAttributes& attrs)
{
    return [attrs](TensorView& o, std::span<const TensorView> v, const ComputeContext& c) {
        MoEInputs in;
        const auto at = [v](size_t i) { return i < v.size() ? v[i] : TensorView{}; };
        in.input = at(0);
        in.router_probs = at(1);
        in.fc1_experts_weights = at(2);
        in.fc1_experts_bias = at(3);
        in.fc2_experts_weights = at(4);
        in.fc2_experts_bias = at(5);
        in.fc3_experts_weights = at(6);
        in.fc3_experts_bias = at(7);
        in.router_weights = at(8);
        return moe(attrs, o, in, c);
    };
}

/// NNOPS_BENCH_ROW selects one row by substring, for a profiler run that wants
/// a single geometry's launches.
bool bench_row(const char* tag)
{
    const char* f = std::getenv("NNOPS_BENCH_ROW");
    return f == nullptr || std::strstr(tag, f) != nullptr;
}

std::string geo(const std::vector<int64_t>& x, int64_t n)
{
    std::string s;
    for (size_t i = 0; i < x.size(); ++i) {
        s += (i ? "x" : "") + std::to_string(x[i]);
    }
    s += " -> " + std::to_string(n);
    return s;
}

/// One gated Linear call: the weight is [2N, K] and the output [M, N].
void run_gated(int64_t m, int64_t n, int64_t k, DataType dt, EpilogueActivateType act,
               const char* tag)
{
    if (!bench_row(tag)) {
        return;
    }
    LinearAttributes attrs;
    attrs.gated = true;
    attrs.gate_activation = act;
    attrs.gate_alpha = 1.702f;
    attrs.gate_beta = 1.0f;
    attrs.gate_limit = 7.0f;

    HostTensor hx = make_host_random(std::vector<int64_t>{m, k}, dt, false, 11, -0.5f, 0.5f);
    HostTensor hw =
        make_host_random(std::vector<int64_t>{2 * n, k}, dt, false, 13, -0.25f, 0.25f);
    HostTensor hb = make_host_random(std::vector<int64_t>{2 * n}, dt, false, 19, -0.25f, 0.25f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{m, n}, dt, false);

    DeviceTensor dx = to_device(hx);
    DeviceTensor dw = to_device(hw);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);

    const TensorView ins[] = {dx.view, dw.view, db.view};
    TensorView out = dc.view;
    auto launch = [&] { cuda_launch_fn(linear_call(attrs), out, ins); };
    const double ms = cuda_median_ms(launch);

    const double flops = 2.0 * double(m) * double(2 * n) * double(k);
    print_cuda_row(tag, geo({m, k}, n), ms, cuda_gflops(ms, flops));
}

/// One MoE layer: T tokens, top-k of E experts, H hidden, I intermediate. The
/// gated form packs gate and value into fc1 (2I) and drops fc3.
void run_moe(int64_t T, int64_t H, int64_t E, int64_t I, int64_t k, DataType dt,
             MoEActivation act, SwiGLULayout layout, const char* tag, bool q4 = false)
{
    if (!bench_row(tag)) {
        return;
    }
    const bool gated = act == MoEActivation::SwiGLU || act == MoEActivation::GeGLU;
    const int64_t fc1_out = gated ? 2 * I : I;

    HostTensor hin = make_host_random(std::vector<int64_t>{T, H}, dt, false, 1, -0.5f, 0.5f);
    HostTensor hrouter = make_host_random(std::vector<int64_t>{T, E}, dt, false, 2, -2.0f, 2.0f);
    HostTensor hfc1 = q4 ? make_host_q4(std::vector<int64_t>{E, fc1_out, H}, DataType::q4_1, 3)
                         : make_host_random(std::vector<int64_t>{E, fc1_out, H}, dt, false, 3,
                                            -0.25f, 0.25f);
    HostTensor hfc1b = make_host_random(std::vector<int64_t>{E, fc1_out}, dt, false, 4);
    HostTensor hfc2 = q4 ? make_host_q4(std::vector<int64_t>{E, H, I}, DataType::q4_1, 5)
                         : make_host_random(std::vector<int64_t>{E, H, I}, dt, false, 5, -0.25f,
                                            0.25f);
    HostTensor hfc2b = make_host_random(std::vector<int64_t>{E, H}, dt, false, 6);
    HostTensor hout = make_host_zeroed(std::vector<int64_t>{T, H}, dt, false);

    DeviceTensor din = to_device(hin);
    DeviceTensor drouter = to_device(hrouter);
    DeviceTensor dfc1 = to_device(hfc1);
    DeviceTensor dfc1b = to_device(hfc1b);
    DeviceTensor dfc2 = to_device(hfc2);
    DeviceTensor dfc2b = to_device(hfc2b);
    DeviceTensor dout = to_device(hout);

    MoEAttributes attrs;
    attrs.k = k;
    attrs.activation = act;
    attrs.swiglu_layout = layout;

    std::vector<TensorView> ins = {din.view,      drouter.view, dfc1.view, dfc1b.view,
                                   dfc2.view,     dfc2b.view,    TensorView{}, TensorView{},
                                   TensorView{}};
    TensorView out = dout.view;
    auto launch = [&] { cuda_launch_fn(moe_call(attrs), out, ins); };
    const double ms = cuda_median_ms(launch, 3, 9);

    const double flops = 4.0 * double(T) * double(k) * double(H) * double(I) *
                         (gated ? 1.5 : 1.0);
    std::string g = std::to_string(T) + "x" + std::to_string(H) + "x" + std::to_string(E) +
                    "x" + std::to_string(I) + " k" + std::to_string(k);
    print_cuda_row(tag, g, ms, cuda_gflops(ms, flops));
}

}  // namespace

NNOPS_BENCH(cuda_gated_linear_f16)
{
    print_cuda_header("CUDA gated Linear f16");
    for (int64_t m : {1, 16, 128, 512, 2048}) {
        run_gated(m, 4096, 4096, DataType::f16, EpilogueActivateType::Silu, "swiglu");
    }
    run_gated(512, 11008, 4096, DataType::f16, EpilogueActivateType::Silu, "swiglu ffn");
    run_gated(512, 11008, 4096, DataType::f16, EpilogueActivateType::Gelu, "geglu ffn");
}

NNOPS_BENCH(cuda_gated_linear_f32)
{
    print_cuda_header("CUDA gated Linear f32");
    for (int64_t m : {1, 16, 128, 512}) {
        run_gated(m, 2048, 2048, DataType::f32, EpilogueActivateType::Silu, "swiglu");
    }
}

NNOPS_BENCH(cuda_moe_f16)
{
    print_cuda_header("CUDA MoE f16");
    const MoEActivation silu = MoEActivation::Silu;
    run_moe(1, 2048, 8, 5632, 2, DataType::f16, silu, SwiGLULayout::Separate, "decode k2");
    run_moe(16, 2048, 8, 5632, 2, DataType::f16, silu, SwiGLULayout::Separate, "decode16 k2");
    run_moe(512, 2048, 8, 5632, 2, DataType::f16, silu, SwiGLULayout::Separate, "prefill k2");
    run_moe(2048, 2048, 8, 5632, 2, DataType::f16, silu, SwiGLULayout::Separate, "prefill2048");
    run_moe(512, 2048, 64, 5632, 2, DataType::f16, silu, SwiGLULayout::Separate, "E64 k2");
    run_moe(512, 2048, 8, 5632, 2, DataType::f16, MoEActivation::SwiGLU, SwiGLULayout::Block,
            "swiglu block");
    run_moe(1, 2048, 8, 5632, 2, DataType::f16, silu, SwiGLULayout::Separate, "q4 decode", true);
    run_moe(512, 2048, 8, 5632, 2, DataType::f16, silu, SwiGLULayout::Separate, "q4 prefill",
            true);
    run_moe(1, 2048, 64, 5632, 2, DataType::f16, silu, SwiGLULayout::Separate, "q4 E64", true);
}

NNOPS_BENCH(cuda_moe_f32)
{
    print_cuda_header("CUDA MoE f32");
    run_moe(128, 1024, 8, 2816, 2, DataType::f32, MoEActivation::Silu, SwiGLULayout::Separate,
            "f32 k2");
    run_moe(1024, 1024, 8, 2816, 2, DataType::f32, MoEActivation::Silu,
            SwiGLULayout::Separate, "f32 prefill");
    run_moe(1, 1024, 8, 2816, 2, DataType::f32, MoEActivation::Silu, SwiGLULayout::Separate,
            "f32 decode");
}

#endif  // NNOPS_HAS_CUDA
