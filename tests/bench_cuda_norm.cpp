/// @file bench_cuda_norm.cpp
/// @brief CUDA row-norm bandwidth — LayerNorm and RMSNorm over transformer rows.
///
/// A row norm does no MACs worth counting: it reads the row, reduces it, and
/// writes it back, so the column this bench prints is GB/s, against the bytes
/// the op has to move at minimum (read x, read the residual when it has one,
/// write y). The gap to the device's bandwidth is what the kernel's occupancy
/// and its second read cost.
///
/// The rows are the ones the models pose: a ViT-S / DepthAnything block's
/// [1369, 384], a ViT-B's [197, 768], a ViT-L's [197, 1024], and the LLM
/// shapes (a 1536-wide RMSNorm at 512 rows, a 4096-wide one at 2048). The
/// residual-fused form is a row of its own — it is what a transformer block's
/// `norm(x + sublayer(x))` becomes once the add is folded in.
///
/// Only compiled under NNOPS_HAS_CUDA.

#include "nnops/ops/norm.hpp"
#include "common/bench_harness.hpp"
#include "common/cuda_test_helper.hpp"
#include "common/cuda_bench_helper.hpp"

#include <cstdio>
#include <string>
#include <vector>

#ifdef NNOPS_HAS_CUDA

using namespace nnops;
using namespace nnops::test;

namespace {

struct NormBenchCase {
    int64_t rows = 1369;
    int64_t hidden = 384;
    NormType type = NormType::LayerNorm;
    bool bias = false;
    bool residual = false;
    DataType dtype = DataType::f16;

    /// The least the op can move: x in, y out, and the residual when there is
    /// one. The scale and bias vectors are a row a piece.
    double moved_bytes() const
    {
        const double row = double(rows) * double(hidden) *
                           double(data_type_size(dtype));
        return row * (residual ? 3.0 : 2.0);
    }
};

std::string norm_geometry(const NormBenchCase& c)
{
    char buf[128];
    std::snprintf(buf, sizeof(buf), "[%lld, %lld] %s%s%s %s", (long long)c.rows,
                  (long long)c.hidden,
                  c.type == NormType::LayerNorm ? "layernorm" : "rmsnorm",
                  c.bias ? "+bias" : "", c.residual ? "+res" : "",
                  c.dtype == DataType::f16 ? "f16" : "f32");
    return buf;
}

/// Median of a launched call, the same harness the other CUDA benches use.
double measure(const NormBenchCase& c)
{
    NormAttributes attrs;
    attrs.type = c.type;
    attrs.axis = -1;
    attrs.epsilon = 1e-5f;

    HostTensor x = make_host_random(std::vector<int64_t>{c.rows, c.hidden}, c.dtype, false,
                                    13, -1.0f, 1.0f);
    HostTensor scale = make_host_random(std::vector<int64_t>{c.hidden}, c.dtype, false, 14,
                                        -1.0f, 1.0f);
    HostTensor bias = make_host_zeroed(std::vector<int64_t>{c.bias ? c.hidden : 1}, c.dtype,
                                       false);
    HostTensor res = make_host_random(std::vector<int64_t>{c.rows, c.hidden}, c.dtype, false,
                                      15, -1.0f, 1.0f);
    HostTensor y = make_host_zeroed(std::vector<int64_t>{c.rows, c.hidden}, c.dtype, false);

    DeviceTensor dx = to_device(x);
    DeviceTensor dscale = to_device(scale);
    DeviceTensor dbias = to_device(bias);
    DeviceTensor dres = to_device(res);
    DeviceTensor dy = to_device(y);

    NormInputs in;
    in.input = dx.view;
    in.scale = dscale.view;
    if (c.bias) {
        in.bias = dbias.view;
    }
    if (c.residual) {
        in.residual = dres.view;
    }

    return cuda_median_ms([&] {
        cuda_launch_fn(
            [&](TensorView& out, std::span<const TensorView>, const ComputeContext& ctx) {
                return norm(attrs, out, in, ctx);
            },
            dy.view, std::span<const TensorView>());
    });
}

void run_norm(const NormBenchCase& c, const char* tag)
{
    const double ms = measure(c);
    const double gbps = ms > 0.0 ? c.moved_bytes() / (ms * 1e6) : 0.0;
    std::printf("  %-12s %-34s %9.4f ms %8.1f GB/s\n", tag, norm_geometry(c).c_str(),
                ms, gbps);
}

} // namespace

NNOPS_BENCH(cuda_norm_rows) {
    print_cuda_header("CUDA row norms: the transformer rows");
    struct L {
        int64_t rows, hidden;
        NormType type;
        bool bias, residual;
        const char* name;
    };
    const L layers[] = {
        {1369, 384, NormType::LayerNorm, true, false, "vit-s ln"},
        {1369, 384, NormType::LayerNorm, true, true, "vit-s ln+res"},
        {197, 768, NormType::LayerNorm, true, false, "vit-b ln"},
        {197, 1024, NormType::LayerNorm, true, false, "vit-l ln"},
        {512, 1536, NormType::RMSNorm, false, false, "llm rms 1536"},
        {2048, 4096, NormType::RMSNorm, false, false, "llm rms 4096"},
    };
    for (DataType dt : {DataType::f16, DataType::f32}) {
        std::printf("\n  --- %s ---\n", dt == DataType::f16 ? "f16" : "f32");
        for (const L& l : layers) {
            NormBenchCase c;
            c.rows = l.rows;
            c.hidden = l.hidden;
            c.type = l.type;
            c.bias = l.bias;
            c.residual = l.residual;
            c.dtype = dt;
            run_norm(c, l.name);
        }
    }
}

#endif // NNOPS_HAS_CUDA
