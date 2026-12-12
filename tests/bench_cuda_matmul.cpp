/// @file bench_cuda_matmul.cpp
/// @brief CUDA MatMul throughput — the hand-written PTX GEMM across sizes,
///        dtypes and layouts.
///
/// One row per geometry, reporting GPU milliseconds per call and GFLOPS over
/// 2·M·N·K. The kernel behind it is one CTA tile per dtype, 128 threads and a
/// cp.async pipeline: 64x64x64 3-stage with an m16n8k16 tensor-core MMA on f16,
/// and on f32 a 16-wide-k FMA tile that goes 64x64x16 3-stage at small grids and
/// 64x128x16 2-stage once the grid can refill the machine. The tables therefore
/// answer two questions: how close f32 gets to the FMA peak, and how much the
/// tensor-core path buys over it at the same shape.
///
/// Sections:
///  - f32 and f16 square-and-oblong sweeps, from one wave (128³) to a graph
///    that fills the GPU (4096³). The oblong rows are the LLM shapes: a long
///    K against a small M is the decode GEMM, a large M against equal N and K
///    is the prefill one.
///  - the same ladder against cuBLAS, which is the only external reference this
///    backend has: a ratio under 1.0 is ours losing, and it prices what is left
///    of the distance to a tuned library rather than to the roofline.
///  - the four transpose combinations on a size that is large enough for the
///    copy atom to matter and small enough to run red-hot.
///  - batched GEMMs, where the batch axis multiplies the grid and each matrix
///    is small: the row shows how much the per-matrix tail costs when there are
///    not enough CTAs to fill 38 SMs from one matrix alone.
///  - the epilogue, as the delta between a plain product and bias+Relu: the
///    accumulator never leaves registers, so what a row shows is the extra
///    registers and the activation's arithmetic, not memory traffic.
///
/// Reading the numbers: an RTX 3060 Ti (38 SMs, 1.67 GHz) nominally peaks at
/// 16.2 TFLOPS f32, and a pure-FMA loop sustains 15.3 of it. cuBLAS tops out
/// around 10.8 TFLOPS at 4096³. Timing is CUDA-event based with a warm-up,
/// median of 11 samples.
///
/// Only compiled under NNOPS_HAS_CUDA.

#include "nnops/ops/matmul.hpp"
#include "common/bench_harness.hpp"
#include "common/cuda_test_helper.hpp"
#include "common/cuda_bench_helper.hpp"
#include "detail/bench_knobs.hpp"
#include "backend/cuda/matmul/matmul_f16_host.hpp"
#include "backend/cuda/matmul/matmul_f32_host.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef NNOPS_HAS_CUDA

#include <cublas_v2.h>

#ifndef NNOPS_F16_MEGA
#define NNOPS_F16_MEGA 0
#endif
/// Menu rows this build compiles: the 256x256 megatile is opt-in (it never won
/// a measured shape and dominated the build). A sweep past the compiled rows
/// would only print empty timings.
constexpr int kTileMenuRows = 6;

#define NNOPS_CUBLAS_CHECK(call)                                              \
    do {                                                                      \
        const cublasStatus_t st_ = (call);                                    \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                   \
            throw std::runtime_error("cublas: " + std::to_string(int(st_)));  \
        }                                                                     \
    } while (0)

using namespace nnops;

namespace {

/// The fixed-arity call in the shape cuda_launch_fn / cpu_run_fn take.
auto matmul_call(const MatMulAttributes& attrs)
{
    return [attrs](TensorView& o, std::span<const TensorView> i,
                   const ComputeContext& c) {
        return matmul(attrs, o, i[0], i[1], i.size() > 2 ? i[2] : TensorView{}, c);
    };
}

}  // namespace
using namespace nnops::test;

namespace {

/// Tolerance for the f16 engine's native accumulator: the running sum is
/// rounded every 16 k products, so the bound grows with K, while the CPU oracle
/// widens every add. The slope is the aarch64 native-accumulator one, with the
/// same extra margin the test suite keeps.
float f16_acc_tol(int64_t k)
{
    return std::max(kF16AccumTol, static_cast<float>(k) * 3.0e-4f);
}

std::string matmul_geometry(int64_t m, int64_t n, int64_t k, bool ta, bool tb)
{
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%lldx%lldx%lld%s%s", (long long)m, (long long)n,
                  (long long)k, ta ? " ta" : "", tb ? " tb" : "");
    return buf;
}

/// One dense product on the device, timed with events. Returns GFLOPS.
double run_dense(int64_t m, int64_t n, int64_t k, DataType dt, bool ta, bool tb,
                 Epilogue ep, bool bias, const char* tag, int inner = 1)
{
    MatMulAttributes attrs;
    attrs.transpose_a = ta;
    attrs.transpose_b = tb;
    attrs.epilogue = ep;

    const std::vector<int64_t> a_shape =
        ta ? std::vector<int64_t>{k, m} : std::vector<int64_t>{m, k};
    const std::vector<int64_t> b_shape =
        tb ? std::vector<int64_t>{n, k} : std::vector<int64_t>{k, n};

    HostTensor ha = make_host_random(a_shape, dt, false, 17, -0.5f, 0.5f);
    HostTensor hb = make_host_random(b_shape, dt, false, 29, -0.5f, 0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{m, n}, dt, false);

    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);
    DeviceTensor dbias;
    if (bias) {
        HostTensor hbias = make_host_random(std::vector<int64_t>{n}, dt, false, 31, -0.25f, 0.25f);
        dbias = to_device(hbias);
    }

    std::vector<TensorView> ins = {da.view, db.view};
    if (bias) { ins.push_back(dbias.view); }

    TensorView out = dc.view;
    auto launch = [&] { cuda_launch_fn(matmul_call(attrs), out, ins); };
    const double ms = cuda_median_ms(launch, 3, 11, inner);

    const double flops = 2.0 * double(m) * double(n) * double(k);
    print_cuda_row(tag, matmul_geometry(m, n, k, ta, tb), ms, cuda_gflops(ms, flops));
    return cuda_gflops(ms, flops);
}

/// The w4a16 twin of run_dense: the same product with B uploaded as a llama.cpp
/// block stream. The GFLOPs are the product's, so a row reads directly against
/// the dense one it replaces.
double run_q4(int64_t m, int64_t n, int64_t k, DataType fmt, bool tb, const char* tag)
{
    MatMulAttributes attrs;
    attrs.transpose_b = tb;

    const std::vector<int64_t> a_shape{m, k};
    const std::vector<int64_t> b_shape =
        tb ? std::vector<int64_t>{n, k} : std::vector<int64_t>{k, n};

    HostTensor ha = make_host_random(a_shape, DataType::f16, false, 17, -0.5f, 0.5f);
    HostTensor hb = make_host_q4(b_shape, fmt, 29);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{m, n}, DataType::f16, false);

    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);

    std::vector<TensorView> ins = {da.view, db.view};

    TensorView out = dc.view;
    auto launch = [&] { cuda_launch_fn(matmul_call(attrs), out, ins); };
    const double ms = cuda_median_ms(launch);

    const double flops = 2.0 * double(m) * double(n) * double(k);
    print_cuda_row(tag, matmul_geometry(m, n, k, false, tb), ms, cuda_gflops(ms, flops));
    return cuda_gflops(ms, flops);
}

/// The narrow-m route's two reads of one block stream, alternated inside a
/// single process: this host's clock drifts between processes, so the ratio is
/// the deliverable and `detail::cuda_q4_narrow` is what holds both kernels in
/// one binary. Arm 0 stages the stream through shared memory with the lanes of a
/// warp covering one column's run; arm 1 is the per-column global read the route
/// shipped with.
void run_q4_ab(int64_t m, int64_t n, int64_t k, DataType fmt, int rounds,
               std::atomic<int>* knob, const char* arm_tag, const char* ref_tag)
{
    MatMulAttributes attrs;
    attrs.transpose_b = true;

    HostTensor ha = make_host_random(std::vector<int64_t>{m, k}, DataType::f16, false, 17, -0.5f,
                                     0.5f);
    HostTensor hb = make_host_q4(std::vector<int64_t>{n, k}, fmt, 29);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{m, n}, DataType::f16, false);

    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);

    const std::vector<TensorView> ins = {da.view, db.view};
    TensorView o = dc.view;
    auto launch = [&] { cuda_launch_fn(matmul_call(attrs), o, ins); };

    std::vector<double> staged, direct;
    for (int r = 0; r < rounds; ++r) {
        double s[2], d[2];
        for (int rep = 0; rep < 2; ++rep) {
            knob->store(0);
            s[rep] = cuda_median_ms(launch, 3, 11, 8);
            knob->store(1);
            d[rep] = cuda_median_ms(launch, 3, 11, 8);
        }
        staged.push_back(std::min(s[0], s[1]));
        direct.push_back(std::min(d[0], d[1]));
    }
    knob->store(-1);
    auto med = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    // The two arms must agree bit for bit: same decode, same k order, only a
    // different read. A bench that timed a wrong arm would still time it.
    HostTensor got[2];
    for (int arm = 0; arm < 2; ++arm) {
        knob->store(arm);
        cuda_launch_fn(matmul_call(attrs), o, ins);
        CudaBuffer::sync();
        from_device(dc, got[arm]);
    }
    knob->store(-1);
    const bool same = got[0].bytes == got[1].bytes;
    const double s = med(staged), d = med(direct);
    const char* name = fmt == DataType::q4_0 ? "q4_0" : (fmt == DataType::q4_1 ? "q4_1" : "q8_0");
    std::printf("    %-8s %-20s | %s %8.4f  %s %8.4f | %5.2fx%s\n", name,
                matmul_geometry(m, n, k, false, true).c_str(), arm_tag, s, ref_tag, d, d / s,
                same ? "" : "  ARMS DIFFER");
}

/// The same row-major product through cuBLAS. cuBLAS is column-major, so it is
/// handed the transposes — C^T = B^T·A^T — which costs nothing because the
/// leading dimensions come out as the operand's own row length (n for B, k for
/// A, n for C) and only the argument order flips.
void cublas_dense(cublasHandle_t h, int64_t m, int64_t n, int64_t k, DataType dt,
                  const void* a, const void* b, void* c)
{
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const int ni = int(n), mi = int(m), ki = int(k);
    if (dt == DataType::f16) {
        NNOPS_CUBLAS_CHECK(cublasGemmEx(
            h, CUBLAS_OP_N, CUBLAS_OP_N, ni, mi, ki, &alpha, b, CUDA_R_16F, ni, a,
            CUDA_R_16F, ki, &beta, c, CUDA_R_16F, ni, CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        NNOPS_CUBLAS_CHECK(cublasSgemm(
            h, CUBLAS_OP_N, CUBLAS_OP_N, ni, mi, ki, &alpha,
            static_cast<const float*>(b), ni, static_cast<const float*>(a), ki,
            &beta, static_cast<float*>(c), ni));
    }
}

/// The transposed-B twin: `C = A·Bᵀ` with B stored `[n][k]`. cuBLAS reaches it
/// as the column-major product `Cᵀ = B·Aᵀ`, which needs no copy — the operand
/// row lengths and `n` for C are the leading dimensions either way.
void cublas_dense_nt(cublasHandle_t h, int64_t m, int64_t n, int64_t k, DataType dt,
                     const void* a, const void* b, void* c)
{
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const int ni = int(n), mi = int(m), ki = int(k);
    if (dt == DataType::f16) {
        NNOPS_CUBLAS_CHECK(cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N, ni, mi, ki, &alpha, b, CUDA_R_16F, ki, a,
            CUDA_R_16F, ki, &beta, c, CUDA_R_16F, ni, CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        NNOPS_CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, ni, mi, ki,
                                       &alpha, static_cast<const float*>(b), ki,
                                       static_cast<const float*>(a), ki, &beta,
                                       static_cast<float*>(c), ni));
    }
}

/// The int8 twins. Same column-major transpose trick as above; the only int8
/// specificity is that the scalars are int32 and the compute type is 32I, which
/// is cuBLAS's name for the same IMMA instructions the hand-written tile emits.
/// cuBLAS requires the leading dimensions of an 8-bit operand to be multiples of
/// four, which the square sizes here satisfy.
void cublas_i8_nn(cublasHandle_t h, int64_t m, int64_t n, int64_t k,
                  const void* a, const void* b, void* c)
{
    const int32_t alpha = 1;
    const int32_t beta = 0;
    const int ni = int(n), mi = int(m), ki = int(k);
    NNOPS_CUBLAS_CHECK(cublasGemmEx(
        h, CUBLAS_OP_N, CUBLAS_OP_N, ni, mi, ki, &alpha, b, CUDA_R_8I, ni, a,
        CUDA_R_8I, ki, &beta, c, CUDA_R_32I, ni, CUBLAS_COMPUTE_32I,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void cublas_i8_nt(cublasHandle_t h, int64_t m, int64_t n, int64_t k,
                  const void* a, const void* b, void* c)
{
    const int32_t alpha = 1;
    const int32_t beta = 0;
    const int ni = int(n), mi = int(m), ki = int(k);
    NNOPS_CUBLAS_CHECK(cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N, ni, mi, ki, &alpha, b, CUDA_R_8I, ki, a,
        CUDA_R_8I, ki, &beta, c, CUDA_R_32I, ni, CUBLAS_COMPUTE_32I,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/// Both arms of one geometry, prepared once and then run alternately: a clock
/// excursion moves the two together, and the ratio survives it. Running one arm
/// to completion and then the other does not — the same kernel measured 10-13%
/// apart across two processes, and back-to-back arms drift by as much.
struct DenseArms {
    HostTensor ha, hb, hc;      ///< nnops operands (host side, uploads once)
    DeviceTensor da, db, dc;
    MatMulAttributes attrs;   ///< the GEMM the nnops arm runs
    TensorView out;
    std::vector<TensorView> ins;

    HostTensor ga, gb, gc;      ///< the same geometry for cuBLAS
    DeviceTensor gda, gdb, gdc;
    cublasHandle_t handle = nullptr;

    int64_t m = 0, n = 0, k = 0;
    DataType dt = DataType::f32;

    ~DenseArms()
    {
        if (handle != nullptr) { cublasDestroy(handle); }
    }
};

/// One launch, bracketed by a pair of events. The caller reuses the events so
/// the loop does not pay a create/destroy a sample.
template <class F>
double timed_launch(F&& launch, cudaEvent_t begin, cudaEvent_t end)
{
    NNOPS_CUDA_CHECK(cudaEventRecord(begin));
    launch();
    NNOPS_CUDA_CHECK(cudaEventRecord(end));
    NNOPS_CUDA_CHECK(cudaEventSynchronize(end));
    float elapsed = 0.0f;
    NNOPS_CUDA_CHECK(cudaEventElapsedTime(&elapsed, begin, end));
    return double(elapsed);
}

double median_of(std::vector<double> ms)
{
    const size_t mid = ms.size() / 2;
    std::nth_element(ms.begin(), ms.begin() + std::ptrdiff_t(mid), ms.end());
    return ms[mid];
}

std::pair<double, double> bench_vs_cublas(int64_t m, int64_t n, int64_t k, DataType dt,
                                          bool tb = false,
                                          const char* tag_override = nullptr)
{
    DenseArms a;
    a.m = m;
    a.n = n;
    a.k = k;
    a.dt = dt;
    const char* tag = dt == DataType::f32 ? "f32 nnops" : "f16 nnops";
    if (tag_override != nullptr) { tag = tag_override; }
    const char* ctag = dt == DataType::f32 ? "f32 cublas" : "f16 cublas";

    const std::vector<int64_t> b_shape = tb ? std::vector<int64_t>{n, k}
                                            : std::vector<int64_t>{k, n};
    a.ha = make_host_random(std::vector<int64_t>{m, k}, dt, false, 17, -0.5f, 0.5f);
    a.hb = make_host_random(b_shape, dt, false, 29, -0.5f, 0.5f);
    a.hc = make_host_zeroed(std::vector<int64_t>{m, n}, dt, false);
    a.da = to_device(a.ha);
    a.db = to_device(a.hb);
    a.dc = to_device(a.hc);
    MatMulAttributes attrs;
    attrs.transpose_b = tb;
    a.attrs = attrs;
    a.ins = {a.da.view, a.db.view};
    a.out = a.dc.view;

    a.ga = make_host_random(std::vector<int64_t>{m, k}, dt, false, 17, -0.5f, 0.5f);
    a.gb = make_host_random(b_shape, dt, false, 29, -0.5f, 0.5f);
    a.gc = make_host_zeroed(std::vector<int64_t>{m, n}, dt, false);
    a.gda = to_device(a.ga);
    a.gdb = to_device(a.gb);
    a.gdc = to_device(a.gc);
    NNOPS_CUBLAS_CHECK(cublasCreate(&a.handle));

    auto ours = [&] { cuda_launch_fn(matmul_call(a.attrs), a.out, a.ins); };
    auto theirs = [&] {
        if (tb) {
            cublas_dense_nt(a.handle, m, n, k, dt, a.gda.buf.data(),
                            a.gdb.buf.data(), a.gdc.buf.data());
        } else {
            cublas_dense(a.handle, m, n, k, dt, a.gda.buf.data(), a.gdb.buf.data(),
                         a.gdc.buf.data());
        }
    };

    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;
    NNOPS_CUDA_CHECK(cudaEventCreate(&begin));
    NNOPS_CUDA_CHECK(cudaEventCreate(&end));

    CudaBuffer::sync();
    ours();
    theirs();
    CudaBuffer::sync();

    // Twelve samples each, alternating which arm leads, so neither side always
    // runs into the same cache and clock state.
    std::vector<double> ms_ours;
    std::vector<double> ms_theirs;
    for (int i = 0; i < 12; ++i) {
        if (i % 2 == 0) {
            ms_ours.push_back(timed_launch(ours, begin, end));
            ms_theirs.push_back(timed_launch(theirs, begin, end));
        } else {
            ms_theirs.push_back(timed_launch(theirs, begin, end));
            ms_ours.push_back(timed_launch(ours, begin, end));
        }
    }
    NNOPS_CUDA_CHECK(cudaEventDestroy(begin));
    NNOPS_CUDA_CHECK(cudaEventDestroy(end));

    const double om = median_of(ms_ours);
    const double tm = median_of(ms_theirs);
    const double flops = 2.0 * double(m) * double(n) * double(k);
    const std::string geo = matmul_geometry(m, n, k, false, tb);
    print_cuda_row(tag, geo, om, cuda_gflops(om, flops));
    print_cuda_row(ctag, geo, tm, cuda_gflops(tm, flops));
    std::printf("  %-18s %-34s %9.4f x   nnops / cublas\n", "ratio", geo.c_str(),
                om / tm);
    return {om, tm};
}

/// cuBLAS on freshly allocated bytes — the reference arm of `run_dense`. Same
/// timing helper, same warm-up, so the two rows are directly comparable.
double run_cublas(int64_t m, int64_t n, int64_t k, DataType dt, const char* tag)
{
    HostTensor ha = make_host_random(std::vector<int64_t>{m, k}, dt, false, 17, -0.5f, 0.5f);
    HostTensor hb = make_host_random(std::vector<int64_t>{k, n}, dt, false, 29, -0.5f, 0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{m, n}, dt, false);

    const DeviceTensor da = to_device(ha);
    const DeviceTensor db = to_device(hb);
    const DeviceTensor dc = to_device(hc);

    cublasHandle_t handle = nullptr;
    NNOPS_CUBLAS_CHECK(cublasCreate(&handle));
    auto launch = [&] {
        cublas_dense(handle, m, n, k, dt, da.buf.data(), db.buf.data(), dc.buf.data());
    };
    const double ms = cuda_median_ms(launch);
    NNOPS_CUBLAS_CHECK(cublasDestroy(handle));

    const double flops = 2.0 * double(m) * double(n) * double(k);
    print_cuda_row(tag, matmul_geometry(m, n, k, false, false), ms,
                   cuda_gflops(ms, flops));
    return cuda_gflops(ms, flops);
}

/// A batched product: A [b, m, k] against B [b, k, n].
double run_batched(int64_t b, int64_t m, int64_t n, int64_t k, DataType dt,
                   const char* tag)
{
    HostTensor ha = make_host_random(std::vector<int64_t>{b, m, k}, dt, false, 19, -0.5f, 0.5f);
    HostTensor hb = make_host_random(std::vector<int64_t>{b, k, n}, dt, false, 23, -0.5f, 0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{b, m, n}, dt, false);

    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);

    const TensorView ins[] = {da.view, db.view};
    TensorView out = dc.view;
    auto launch = [&] { cuda_launch_fn(matmul_call(MatMulAttributes{}), out, ins); };
    const double ms = cuda_median_ms(launch);

    const double flops = 2.0 * double(b) * double(m) * double(n) * double(k);
    char geo[96];
    std::snprintf(geo, sizeof(geo), "b%lld %lldx%lldx%lld", (long long)b,
                  (long long)m, (long long)n, (long long)k);
    print_cuda_row(tag, geo, ms, cuda_gflops(ms, flops));
    return cuda_gflops(ms, flops);
}

void sweep(DataType dt, const char* tag)
{
    const int64_t sizes[] = {128, 256, 512, 1024, 2048, 4096};
    for (int64_t s : sizes) {
        run_dense(s, s, s, dt, false, false, Epilogue{}, false, tag);
    }
    // A decode-shaped product and a prefill-shaped one.
    run_dense(16, 4096, 4096, dt, false, false, Epilogue{}, false, tag);
    run_dense(512, 1024, 4096, dt, false, false, Epilogue{}, false, tag);
}

}  // namespace

NNOPS_BENCH(cuda_matmul_f32) {
    print_cuda_header("CUDA MatMul f32");
    sweep(DataType::f32, "f32");
}

NNOPS_BENCH(cuda_matmul_f16) {
    print_cuda_header("CUDA MatMul f16 (tensor core)");
    sweep(DataType::f16, "f16");
}

NNOPS_BENCH(cuda_matmul_transposes) {
    print_cuda_header("CUDA MatMul transpose combinations (1024^3)");
    for (int flags = 0; flags < 4; ++flags) {
        const bool ta = (flags & 1) != 0;
        const bool tb = (flags & 2) != 0;
        run_dense(1024, 1024, 1024, DataType::f32, ta, tb, Epilogue{}, false,
                  "f32");
        run_dense(1024, 1024, 1024, DataType::f16, ta, tb, Epilogue{}, false,
                  "f16");
    }
}

/// w4a16 against the dense f16 weight it replaces: the same product, so the
/// ratio is what the decode costs and what the halved weight stream buys. The
/// rows are the shapes a llama-family graph asks for — the decode batch sizes
/// (1, 16) and two prefills — with Linear's `[n][k]` weight.
NNOPS_BENCH(cuda_matmul_q4) {
    print_cuda_header("CUDA MatMul w4a16 (f16 activation, block weight)");
    const int64_t shapes[][3] = {
        {1, 4096, 4096}, {2, 4096, 4096}, {4, 4096, 4096}, {8, 4096, 4096},
        {16, 4096, 4096}, {128, 4096, 4096}, {512, 4096, 4096},
        {1, 32000, 4096}, {2, 32000, 4096}, {4, 32000, 4096}, {16, 32000, 4096},
    };
    for (const auto& s : shapes) {
        run_dense(s[0], s[1], s[2], DataType::f16, false, true, Epilogue{}, false,
                  "f16 dense NT");
        for (DataType fmt : {DataType::q4_0, DataType::q4_1, DataType::q8_0}) {
            const char* name = fmt == DataType::q4_0 ? "q4_0 NT" :
                               fmt == DataType::q4_1 ? "q4_1 NT" : "q8_0 NT";
            run_q4(s[0], s[1], s[2], fmt, true, name);
        }
    }
}

/// The narrow-m route's read, both arms in one binary: the decode shapes where
/// the block stream is the whole cost.
NNOPS_BENCH(cuda_matmul_q4_ab) {
    print_cuda_header("CUDA MatMul w4a16 narrow-m: staged block stream vs per-column read");
    const int64_t shapes[][3] = {{1, 4096, 4096},  {4, 4096, 4096},  {8, 4096, 4096},
                                 {16, 4096, 4096}, {1, 32000, 4096}, {4, 32000, 4096},
                                 {8, 32000, 4096}, {16, 32000, 4096}};
    for (const auto& s : shapes) {
        for (DataType fmt : {DataType::q4_0, DataType::q4_1, DataType::q8_0}) {
            run_q4_ab(s[0], s[1], s[2], fmt, 3, &::nnops::detail::cuda_q4_narrow, "staged",
                      "direct");
        }
    }
}

/// The tile's B fill, both arms in one binary: the prefill shapes, where the
/// block decode is repeated once per m block of the grid.
NNOPS_BENCH(cuda_matmul_q4_fill) {
    print_cuda_header("CUDA MatMul w4a16 tile B fill: four-lane block vs per-vector decode");
    const int64_t shapes[][3] = {{128, 4096, 4096}, {512, 4096, 4096}, {64, 8192, 2048}};
    for (const auto& s : shapes) {
        for (DataType fmt : {DataType::q4_0, DataType::q4_1, DataType::q8_0}) {
            run_q4_ab(s[0], s[1], s[2], fmt, 3, &::nnops::detail::cuda_q4_fill, "split",
                      "per-vec");
        }
    }
}

NNOPS_BENCH(cuda_matmul_cublas) {
    print_cuda_header("CUDA MatMul vs cuBLAS");
    // The squares, then the two oblongs a graph actually asks for: a prefill
    // product (a few hundred rows against a deep k) and the decode one.
    const int64_t shapes[][3] = {{512, 512, 512},   {1024, 1024, 1024},
                                 {2048, 2048, 2048}, {4096, 4096, 4096},
                                 {512, 4096, 4096}, {16, 4096, 4096}};
    for (const auto& s : shapes) {
        for (DataType dt : {DataType::f32, DataType::f16}) {
            bench_vs_cublas(s[0], s[1], s[2], dt);
        }
    }
}

/// The hand-written PTX kernel against cuBLAS, every 128 along the diagonal,
/// both B layouts.
NNOPS_BENCH(cuda_matmul_ptx_cublas) {
    print_cuda_header("CUDA MatMul f16: hand-written PTX vs cuBLAS, 128..4096");
    for (int64_t side = 128; side <= 4096; side += 128) {
        bench_vs_cublas(side, side, side, DataType::f16, true);
    }
    for (int64_t side = 128; side <= 4096; side += 512) {
        bench_vs_cublas(side, side, side, DataType::f16, false);
    }
}

/// The decode product alone, so `detail::cuda_splitk` can sweep its narrow-m
/// split count without the squares in the same run also seeing the knob. The
/// `tb` rows are the same products as `Linear` asks for them, with the weight
/// stored `[n][k]`.
NNOPS_BENCH(cuda_matmul_decode) {
    print_cuda_header("CUDA MatMul decode shapes vs cuBLAS");
    for (DataType dt : {DataType::f32, DataType::f16}) {
        bench_vs_cublas(16, 4096, 4096, dt);
        bench_vs_cublas(16, 8192, 2048, dt);
        bench_vs_cublas(16, 2048, 8192, dt);
        bench_vs_cublas(16, 4096, 4096, dt, true);
        bench_vs_cublas(16, 8192, 2048, dt, true);
        bench_vs_cublas(16, 2048, 8192, dt, true);
        bench_vs_cublas(1, 4096, 4096, dt, true);
    }
}

/// The GEMMs the ONNX zoo actually poses, deduplicated, against cuBLAS and
/// against the dtype's nominal peak. M is the token/pixel axis, K and N are the
/// weight's, and `tb` marks Linear's `[N, K]` weight (the torchvision Gemms);
/// every MatMul with a constant B is n-major `[K, N]`, which is `tb = false`.
NNOPS_BENCH(cuda_matmul_onnx) {
    print_cuda_header("CUDA MatMul: the shapes the ONNX models pose");
    struct Sh { int64_t m, n, k; bool tb; const char* name; };
    const Sh shapes[] = {
        {197, 2304, 768, false, "vit qkv"},        {197, 768, 3072, false, "vit fc2"},
        {197, 768, 768, true, "vit out_proj"},     {197, 3072, 768, false, "vit fc1"},
        {2364, 197, 64, false, "vit qk"},          {2364, 64, 197, false, "vit av"},
        {1370, 1536, 384, false, "vits fc1"},      {1370, 384, 1536, false, "vits fc2"},
        {1370, 1152, 384, false, "vits qkv"},      {1370, 384, 384, true, "vits proj"},
        {8220, 1370, 64, false, "vits qk"},        {8220, 64, 1370, false, "vits av"},
        {1370, 3072, 768, false, "vitb fc1"},      {1370, 768, 3072, false, "vitb fc2"},
        {1370, 2304, 768, false, "vitb qkv"},      {16440, 1370, 64, false, "vitb qk"},
        {16440, 64, 1370, false, "vitb av"},       {196, 1536, 384, false, "swin fc1"},
        {196, 384, 1536, false, "swin fc2"},       {196, 1152, 384, false, "swin qkv"},
        {2352, 49, 32, false, "swin attn"},        {2352, 32, 49, false, "swin av"},
        {3136, 384, 96, false, "swin s1 fc1"},     {3136, 96, 384, false, "swin s1 fc2"},
        {784, 768, 192, false, "cnx fc1"},         {784, 192, 768, false, "cnx fc2"},
        {49, 3072, 768, false, "cnx cls fc1"},     {49, 768, 3072, false, "cnx cls fc2"},
        {1, 1280, 1280, true, "mbv2 head"},        {1, 1024, 1024, true, "mbv3 head"},
        {1, 512, 512, true, "resnet head"},        {8, 128, 128, false, "linear"},
    };
    for (DataType dt : {DataType::f32, DataType::f16}) {
        // Two f16 peaks: the engine accumulates f16 (double rate on GA10x),
        // cuBLAS's gemmEx here asks for f32 accumulation (CUBLAS_COMPUTE_32F).
        const double peak = dt == DataType::f32 ? 16.2 : 65.2;
        const double ref_peak = dt == DataType::f32 ? 16.2 : 32.6;
        std::printf("\n  --- %s, peak %.1f TFLOPS%s ---\n",
                    dt == DataType::f32 ? "f32" : "f16", peak,
                    dt == DataType::f32 ? "" : " (ours, f16 accum; cuBLAS at 32.6)");
        for (const Sh& s : shapes) {
            const auto [ours, theirs] = bench_vs_cublas(s.m, s.n, s.k, dt, s.tb);
            const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
            const double o = cuda_gflops(ours, flops) / (peak * 1000.0) * 100.0;
            const double t = cuda_gflops(theirs, flops) / (ref_peak * 1000.0) * 100.0;
            std::printf("  ==> %-14s %23lldx%lldx%lld%s ours %5.1f%%  cublas %5.1f%%\n",
                        s.name, (long long)s.m, (long long)s.n, (long long)s.k,
                        s.tb ? " tb" : "  ", o, t);
        }
    }
}

/// The compiled tile menu on the ONNX shapes, NN (B n-major) only: the same
/// geometry through all eight `F16TileShape` instantiations, so a tile that
/// suits a starved grid can be spotted without rebuilding.
NNOPS_BENCH(cuda_matmul_onnx_tiles) {
    print_cuda_header("CUDA MatMul f16 NN: the tile menu on the ONNX shapes");
    static const char* const kNames[] = {"64x64/4blk", "64x64/raster", "128x128/pipe",
                                         "128x128/w8",
                                         "256x256/pipe", "64x16/narrow"};
    struct Sh { int64_t m, n, k; bool tb; const char* name; };
    const Sh shapes[] = {
        {197, 3072, 768, false, "vit fc1"},   {197, 768, 3072, false, "vit fc2"},
        {197, 2304, 768, false, "vit qkv"},   {197, 768, 768, true, "vit proj"},
        {1370, 3072, 768, false, "vitb fc1"}, {1370, 768, 3072, false, "vitb fc2"},
        {1370, 2304, 768, false, "vitb qkv"}, {1370, 384, 384, true, "vits proj"},
        {1370, 1152, 384, false, "vits qkv"}, {1370, 1536, 384, false, "vits fc1"},
        {1370, 384, 1536, false, "vits fc2"}, {3136, 384, 96, false, "swin s1"},
        {784, 768, 192, false, "cnx fc1"},    {784, 192, 768, false, "cnx fc2"},
        {49, 768, 3072, false, "cnx cls fc2"},{16440, 1370, 64, false, "vitb qk"},
        {16440, 64, 1370, false, "vitb av"},  {2364, 197, 64, false, "vit qk"},
        {2352, 49, 32, false, "swin attn"},   {2048, 2048, 2048, true, "sq 2048 TN"},
        {1370, 3072, 768, true, "vitb fc1 tn"}, {1370, 768, 3072, true, "vitb fc2 tn"},
        {1024, 1024, 1024, true, "sq 1024 TN"},
        {512, 1024, 4096, false, "prefill 512"}, {16, 4096, 4096, false, "decode 16"},
        {2048, 2048, 2048, false, "sq 2048 NN"},
    };
    for (const Sh& s : shapes) {
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16,
                                         false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(s.tb ? std::vector<int64_t>{s.n, s.k}
                                              : std::vector<int64_t>{s.k, s.n},
                                         DataType::f16, false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16,
                                         false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
        std::printf("\n  --- %s  %lldx%lldx%lld%s ---\n", s.name, (long long)s.m,
                    (long long)s.n, (long long)s.k, s.tb ? " tb" : "");
        for (int t = 0; t < kTileMenuRows; ++t) {
            nnops::backend::cuda::F16Call call;
            call.a = da.view.ptr<void>();
            call.b = db.view.ptr<void>();
            call.c = dc.view.ptr<void>();
            call.m = int(s.m);
            call.n = int(s.n);
            call.k = int(s.k);
            call.lda = s.k;
            call.ldb = s.tb ? s.k : s.n;
            call.ldc = s.n;
            call.trans_b = s.tb;
            call.tile = t;
            if (!nnops::backend::cuda::f16_dense_call(call, nullptr) ||
                cudaDeviceSynchronize() != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            double ms = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                ms = std::min(ms, cuda_median_ms(
                                      [&] { nnops::backend::cuda::f16_dense_call(call, nullptr); },
                                      2, 7));
            }
            std::printf("  %-18s %8.4f ms %8.0f GFLOPS\n", kNames[t], ms,
                        cuda_gflops(ms, flops));
        }
    }
}

/// The same product with a row pitch that is and is not a 16 B multiple: the
/// fill's vector path is gated on the pitch, so the pair prices what an
/// unaligned N costs. 1370 is depth_anything's token count; 1376 is its
/// eight-element round-up.
/// The levers on the starved ONNX shapes, interleaved inside one process: the
/// raster tile against the plain one, and the split count against the whole-K
/// pass. The host's clock drifts between processes, so a row measured in its
/// own run cannot be compared with another.
NNOPS_BENCH(cuda_matmul_onnx_tuning) {
    print_cuda_header("CUDA MatMul f16 NN: tile and split on the starved ONNX shapes");
    struct Sh { int64_t m, n, k; const char* name; };
    const Sh shapes[] = {
        {197, 768, 3072, "vit fc2"},   {197, 3072, 768, "vit fc1"},
        {197, 2304, 768, "vit qkv"},   {197, 768, 768, "vit proj"},
        {196, 384, 1536, "swin fc2"},  {196, 1536, 384, "swin fc1"},
        {196, 1152, 384, "swin qkv"},  {49, 768, 3072, "cnx cls fc2"},
        {49, 3072, 768, "cnx cls fc1"}, {3136, 384, 96, "swin s1 fc1"},
        {16440, 1370, 64, "vitb qk"},  {1370, 1152, 384, "vits qkv"},
        {16440, 64, 1370, "vitb av"},  {1370, 384, 384, "vits proj"},
        {1370, 768, 3072, "vitb fc2"}, {2048, 2048, 2048, "sq 2048"},
    };
    const int tiles[] = {0, 1};
    // cuBLAS's own launch config on these shapes is 3-way split-K (grid z=3),
    // so the ladder brackets it: automatic, whole-K, 3 and 4. Whole-K (`0`) is
    // the baseline the cut has to beat -- the earlier ladder had no such arm,
    // so a shape's own uncut time was never in the table.
    const int splits[] = {-1, 0, 3, 4};
    for (const Sh& s : shapes) {
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16,
                                         false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{s.k, s.n}, DataType::f16,
                                         false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16,
                                         false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        nnops::backend::cuda::F16Call call;
        call.a = da.view.ptr<void>();
        call.b = db.view.ptr<void>();
        call.c = dc.view.ptr<void>();
        call.m = int(s.m);
        call.n = int(s.n);
        call.k = int(s.k);
        call.lda = s.k;
        call.ldb = s.n;
        call.ldc = s.n;
        call.trans_b = false;
        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);

        double best_t[2] = {0, 0};
        for (int rep = 0; rep < 3; ++rep) {
            for (int i = 0; i < 2; ++i) {
                const int a = (rep & 1) ? 1 - i : i;
                call.tile = tiles[a];
                const double ms = cuda_median_ms(
                    [&] { nnops::backend::cuda::f16_dense_call(call, nullptr, true); }, 2, 7);
                best_t[a] = std::max(best_t[a], cuda_gflops(ms, flops));
            }
        }
        // Then the split count on the plain tile, with the automatic tile as the
        // reference arm so the row carries the production pick too.
        call.tile = -1;
        double best_s[4] = {0, 0, 0, 0};
        for (int rep = 0; rep < 3; ++rep) {
            for (int i = 0; i < 4; ++i) {
                const int a = (rep & 1) ? 3 - i : i;
                nnops::detail::cuda_splitk.store(splits[a]);
                const double ms = cuda_median_ms(
                    [&] { nnops::backend::cuda::f16_dense_call(call, nullptr, true); }, 2, 7);
                best_s[a] = std::max(best_s[a], cuda_gflops(ms, flops));
            }
        }
        // Then the deep row under the same ladder: split-K now reaches the
        // pipelined body, so the narrow tiles' split numbers cannot stand in
        // for the deep row's.
        call.tile = 2;
        double best_d[4] = {0, 0, 0, 0};
        for (int rep = 0; rep < 3; ++rep) {
            for (int i = 0; i < 4; ++i) {
                const int a = (rep & 1) ? 3 - i : i;
                nnops::detail::cuda_splitk.store(splits[a]);
                const double ms = cuda_median_ms(
                    [&] { nnops::backend::cuda::f16_dense_call(call, nullptr, true); }, 2, 7);
                best_d[a] = std::max(best_d[a], cuda_gflops(ms, flops));
            }
        }
        // And the eight-warp twin under the same ladder: on a starved grid its
        // 256-thread blocks fill the SMs with half the block count the deep
        // row needs.
        call.tile = 3;
        double best_w[4] = {0, 0, 0, 0};
        for (int rep = 0; rep < 3; ++rep) {
            for (int i = 0; i < 4; ++i) {
                const int a = (rep & 1) ? 3 - i : i;
                nnops::detail::cuda_splitk.store(splits[a]);
                const double ms = cuda_median_ms(
                    [&] { nnops::backend::cuda::f16_dense_call(call, nullptr, true); }, 2, 7);
                best_w[a] = std::max(best_w[a], cuda_gflops(ms, flops));
            }
        }
        nnops::detail::cuda_splitk.store(-1);
        std::printf("  %-12s %6lldx%5lldx%5lld  plain %6.0f ras %6.0f | auto %6.0f s0 %6.0f"
                    " s3 %6.0f s4 %6.0f | deep %6.0f d0 %6.0f d3 %6.0f d4 %6.0f |"
                    " wide %6.0f w0 %6.0f w3 %6.0f w4 %6.0f GFLOPS\n",
                    s.name, (long long)s.m, (long long)s.n, (long long)s.k, best_t[0],
                    best_t[1], best_s[0], best_s[1], best_s[2], best_s[3], best_d[0],
                    best_d[1], best_d[2], best_d[3], best_w[0], best_w[1], best_w[2],
                    best_w[3]);
    }
}

/// The attention products' depth: the same 16440x1370 output at K = 64..1024.
/// A time that halves when K doubles is a pipeline paying for the output; a
/// time that scales with K is the mainloop.
/// The f32 engine on the same starved shapes, with the split swept: the f32
/// rule is stricter than the f16 one (it only cuts under a quarter wave), so
/// this is what decides whether the twin heuristic ports over.
NNOPS_BENCH(cuda_matmul_f32_split_onnx) {
    print_cuda_header("CUDA MatMul f32 NN: split sweep on the starved ONNX shapes");
    struct Sh { int64_t m, n, k; const char* name; };
    const Sh shapes[] = {
        {197, 768, 3072, "vit fc2"},   {197, 3072, 768, "vit fc1"},
        {49, 768, 3072, "cnx cls fc2"}, {196, 384, 1536, "swin fc2"},
        {1370, 384, 1536, "vits fc2"}, {1370, 1536, 384, "vits fc1"},
        {16440, 1370, 64, "vitb qk"},  {16440, 64, 1370, "vitb av"},
    };
    const int splits[] = {-1, 2, 4, 8};
    for (const Sh& s : shapes) {
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f32,
                                         false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{s.k, s.n}, DataType::f32,
                                         false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f32,
                                         false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        nnops::backend::cuda::F32Call call;
        call.a = da.view.ptr<void>();
        call.b = db.view.ptr<void>();
        call.c = dc.view.ptr<void>();
        call.m = int(s.m);
        call.n = int(s.n);
        call.k = int(s.k);
        call.lda = s.k;
        call.ldb = s.n;
        call.ldc = s.n;
        call.trans_b = false;
        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
        double best[4] = {0, 0, 0, 0};
        for (int rep = 0; rep < 3; ++rep) {
            for (int i = 0; i < 4; ++i) {
                const int a = (rep & 1) ? 3 - i : i;
                nnops::detail::cuda_splitk.store(splits[a]);
                const double ms = cuda_median_ms(
                    [&] { nnops::backend::cuda::f32_dense_call(call, nullptr, true); }, 2, 7);
                best[a] = std::max(best[a], cuda_gflops(ms, flops));
            }
        }
        nnops::detail::cuda_splitk.store(-1);
        std::printf("  %-12s %6lldx%5lldx%5lld  auto %6.0f s2 %6.0f s4 %6.0f s8 %6.0f GFLOPS\n",
                    s.name, (long long)s.m, (long long)s.n, (long long)s.k, best[0],
                    best[1], best[2], best[3]);
    }
}

/// What the ONNX MLP poses cost on top of the product: the ViT mlp.0 carries a
/// GELU epilogue and mlp.3 carries the residual as beta = 1 (nninfer folds the
/// Add into the destination). Both are measured here against the plain call at
/// the same geometry.
NNOPS_BENCH(cuda_matmul_onnx_epilogue) {
    print_cuda_header("CUDA MatMul f16: the ONNX MLP epilogues, interleaved per round");
    struct Sh { int64_t m, n, k; const char* name; };
    const Sh shapes[] = {
        {1370, 3072, 768, "vitb fc1"}, {1370, 768, 3072, "vitb fc2"},
        {197, 3072, 768, "vit fc1"},   {197, 768, 3072, "vit fc2"},
    };
    struct Arm { int act; float beta; const char* tag; };
    const Arm arms[] = {
        {0, 0.0f, "plain"},
        {int(EpilogueActivateType::Relu), 0.0f, "relu"},
        {int(EpilogueActivateType::Sigmoid), 0.0f, "sigmoid"},
        {int(EpilogueActivateType::Silu), 0.0f, "silu"},
        {int(EpilogueActivateType::Tanh), 0.0f, "tanh"},
        {int(EpilogueActivateType::Relu6), 0.0f, "relu6"},
        {int(EpilogueActivateType::HardSwish), 0.0f, "hardswish"},
        {int(EpilogueActivateType::GeluExact), 0.0f, "gelu-exact"},
        {int(EpilogueActivateType::Gelu), 0.0f, "gelu-tanh"},
        {0, 1.0f, "residual"},
    };
    constexpr int kArms = int(sizeof(arms) / sizeof(arms[0]));
    for (const Sh& s : shapes) {
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16,
                                         false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{s.k, s.n}, DataType::f16,
                                         false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16,
                                         false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);

        // The clock on this host moves more between arms than an activation
        // costs, so the arms are interleaved inside one process and each keeps
        // its best sample: the ratio against `plain` is the deliverable.
        double best[kArms] = {};
        for (int rep = 0; rep < 3; ++rep) {
            for (int a = 0; a < kArms; ++a) {
                const int ai = (rep & 1) ? kArms - 1 - a : a;
                nnops::backend::cuda::F16Call call;
                call.a = da.view.ptr<void>();
                call.b = db.view.ptr<void>();
                call.c = dc.view.ptr<void>();
                call.m = int(s.m);
                call.n = int(s.n);
                call.k = int(s.k);
                call.lda = s.k;
                call.ldb = s.n;
                call.ldc = s.n;
                call.trans_b = false;
                call.epi.type = EpilogueActivateType(arms[ai].act);
                call.epi.beta = arms[ai].beta;
                const double ms = cuda_median_ms(
                    [&] { nnops::backend::cuda::f16_dense_call(call, nullptr); }, 2, 7);
                best[ai] = best[ai] == 0.0 ? ms : std::min(best[ai], ms);
            }
        }
        const double base = best[0];
        for (int a = 0; a < kArms; ++a) {
            std::printf("  %-12s %-12s %8.4f ms %8.0f GFLOPS  %+.1f%%\n", s.name,
                        arms[a].tag, best[a], cuda_gflops(best[a], flops),
                        100.0 * (best[a] - base) / base);
        }
    }
}

NNOPS_BENCH(cuda_matmul_onnx_epilogue_f32) {
    print_cuda_header("CUDA MatMul f32: the ONNX MLP epilogues (compile-time tags + tables)");
    struct Sh { int64_t m, n, k; const char* name; };
    const Sh shapes[] = {
        {1370, 3072, 768, "vitb fc1"}, {1370, 768, 3072, "vitb fc2"},
        {197, 3072, 768, "vit fc1"},   {197, 768, 3072, "vit fc2"},
    };
    for (const Sh& s : shapes) {
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f32,
                                         false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{s.k, s.n}, DataType::f32,
                                         false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f32,
                                         false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);

        struct Arm { int act; float beta; const char* tag; };
        const Arm arms[] = {
            {0, 0.0f, "plain"},
            {int(EpilogueActivateType::Relu), 0.0f, "relu"},
            {int(EpilogueActivateType::Sigmoid), 0.0f, "sigmoid"},
            {int(EpilogueActivateType::Silu), 0.0f, "silu"},
            {int(EpilogueActivateType::Tanh), 0.0f, "tanh"},
            {int(EpilogueActivateType::Relu6), 0.0f, "relu6"},
            {int(EpilogueActivateType::HardSwish), 0.0f, "hardswish"},
            {int(EpilogueActivateType::GeluExact), 0.0f, "gelu-exact"},
            {int(EpilogueActivateType::Gelu), 0.0f, "gelu-tanh"},
            {0, 1.0f, "residual"},
        };
        constexpr int kArms = int(sizeof(arms) / sizeof(arms[0]));
        const auto time = [&](const Arm& a) {
            nnops::backend::cuda::F32Call call;
            call.a = da.view.ptr<void>();
            call.b = db.view.ptr<void>();
            call.c = dc.view.ptr<void>();
            call.m = int(s.m);
            call.n = int(s.n);
            call.k = int(s.k);
            call.lda = s.k;
            call.ldb = s.n;
            call.ldc = s.n;
            call.trans_b = false;
            call.epi.type = EpilogueActivateType(a.act);
            call.epi.beta = a.beta;
            // Forced: the auto ladder hands a sub-wave grid (197x768x3072 is 12
            // blocks) to the narrow-m engine, and this section prices the
            // epilogue on this engine, not the gate.
            return cuda_median_ms(
                [&] { nnops::backend::cuda::f32_dense_call(call, nullptr, true); }, 2, 7);
        };
        // Interleaved and best-of-3, like the f16 twin above: the clock on this
        // host moves more between arms than an activation costs, and a
        // sequential sweep measured the last two arms -- gelu-tanh and residual
        // -- 14% *faster* than plain.
        double best[kArms] = {};
        for (int rep = 0; rep < 3; ++rep) {
            for (int a = 0; a < kArms; ++a) {
                const int ai = (rep & 1) ? kArms - 1 - a : a;
                const double ms = time(arms[ai]);
                best[ai] = best[ai] == 0.0 ? ms : std::min(best[ai], ms);
            }
        }
        for (int a = 0; a < kArms; ++a) {
            std::printf("  %-12s %-12s %8.4f ms %8.0f GFLOPS  %+.1f%%\n", s.name,
                        arms[a].tag, best[a], cuda_gflops(best[a], flops),
                        100.0 * (best[a] - best[0]) / best[0]);
        }
    }
}

NNOPS_BENCH(cuda_matmul_k_scaling) {
    print_cuda_header("CUDA MatMul f16 NN: 16440x1370 at K = 64..1024");
    for (int64_t k : {64, 128, 256, 512, 1024}) {
        const auto [ours, theirs] = bench_vs_cublas(16440, 1370, k, DataType::f16);
        (void)ours;
        (void)theirs;
    }
}

NNOPS_BENCH(cuda_matmul_pitch) {
    print_cuda_header("CUDA MatMul: the row pitch's cost (aligned vs 1370)");
    struct Sh { int64_t m, n, k; const char* name; };
    const Sh shapes[] = {
        {16440, 1370, 64, "vitb qk  n1370"}, {16440, 1376, 64, "vitb qk  n1376"},
        {16440, 64, 1370, "vitb av  k1370"}, {16440, 64, 1376, "vitb av  k1376"},
        {8220, 1370, 64, "vits qk  n1370"},  {8220, 1376, 64, "vits qk  n1376"},
        {2364, 197, 64, "vit qk   n197"},    {2364, 200, 64, "vit qk   n200"},
    };
    for (DataType dt : {DataType::f32, DataType::f16}) {
        std::printf("\n  --- %s ---\n", dt == DataType::f32 ? "f32" : "f16");
        for (const Sh& s : shapes) {
            const auto [ours, theirs] = bench_vs_cublas(s.m, s.n, s.k, dt);
            (void)theirs;
            (void)ours;
        }
    }
}

NNOPS_BENCH(cuda_matmul_batched) {
    print_cuda_header("CUDA MatMul batched");
    for (int64_t b : {2, 8, 32}) {
        run_batched(b, 128, 128, 128, DataType::f32, "f32");
        run_batched(b, 128, 128, 128, DataType::f16, "f16");
    }
    // One big matrix per batch: the batch axis is nearly free here.
    run_batched(4, 1024, 1024, 1024, DataType::f16, "f16");
}

NNOPS_BENCH(cuda_matmul_epilogue) {
    print_cuda_header("CUDA MatMul epilogue (1024^3)");

    const double plain = run_dense(1024, 1024, 1024, DataType::f32, false, false,
                                   Epilogue{}, false, "f32 plain");

    Epilogue relu;
    relu.type = EpilogueActivateType::Relu;
    const double fused = run_dense(1024, 1024, 1024, DataType::f32, false, false,
                                   relu, true, "f32 bias+relu");
    std::printf("  bias+relu costs %.1f%% of the plain product\n",
                100.0 * (plain - fused) / plain);

    const double plain16 = run_dense(1024, 1024, 1024, DataType::f16, false, false,
                                     Epilogue{}, false, "f16 plain");
    const double fused16 = run_dense(1024, 1024, 1024, DataType::f16, false, false,
                                     relu, true, "f16 bias+relu");
    std::printf("  bias+relu costs %.1f%% of the plain product\n",
                100.0 * (plain16 - fused16) / plain16);
}

/// u8 × s8 → s32: the MatMulInteger shape. The QuantParams are per-tensor, so
/// the measured overhead is the two reduction sweeps plus the compensation.
double run_i8(int64_t m, int64_t n, int64_t k, const char* tag,
              bool tb = false)
{
    MatMulAttributes attrs;
    attrs.output_dtype = DataType::s32;
    attrs.transpose_b = tb;

    test::XorShift128 rng(17);
    std::vector<uint8_t> a(static_cast<size_t>(m * k));
    for (auto& e : a) { e = static_cast<uint8_t>(rng.next_u64() & 0xFFu); }
    std::vector<int8_t> b(static_cast<size_t>(k * n));
    for (auto& e : b) {
        e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127);
    }

    QuantParams qa;
    qa.scale = 0.01f;
    qa.zero_point = 128;
    QuantParams qb;
    qb.scale = 0.004f;
    qb.zero_point = 3;

    CudaBuffer da(a.size()), db(b.size());
    CudaBuffer dc(static_cast<size_t>(m * n) * sizeof(int32_t));
    da.upload(a.data(), a.size());
    db.upload(b.data(), b.size());
    dc.zero();

    const int64_t as[] = {m, k};
    const int64_t bs[] = {tb ? n : k, tb ? k : n};
    const int64_t cs[] = {m, n};
    TensorView av(std::span<const int64_t>(as, 2), DataType::u8, da.data(),
                  TensorLayout::Dense, qa);
    TensorView bv(std::span<const int64_t>(bs, 2), DataType::s8, db.data(),
                  TensorLayout::Dense, qb);
    TensorView cv(std::span<const int64_t>(cs, 2), DataType::s32, dc.data());

    const TensorView ins[] = {av, bv};
    const double ms = cuda_median_ms([&] { cuda_launch_fn(matmul_call(attrs), cv, ins); });

    const double flops = 2.0 * double(m) * double(n) * double(k);
    print_cuda_row(tag, matmul_geometry(m, n, k, false, tb), ms,
                   cuda_gflops(ms, flops));
    return cuda_gflops(ms, flops);
}

/// The hand-written PTX f16 GEMM (64x32 per warp) through the operator, against
/// cuBLAS, on the NN pose.
NNOPS_BENCH(cuda_matmul_f16_nn) {
    print_cuda_header("CUDA MatMul f16 NN: hand-written PTX vs cuBLAS");
    for (int64_t side : {256, 512, 1024, 2048, 4096}) {
        MatMulAttributes attrs;   // NN: B is [K, N]
        HostTensor ha = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f16, false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f16, false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{side, side},
                                         DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc_man = to_device(hc);

        // The oracle is the CPU route, so the kernel is checked against the
        // operator contract rather than against another device engine.
        const std::vector<TensorDesc> descs = {ha.view.desc(), hb.view.desc()};
        const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); }, descs).front();
        HostTensor href = make_host_zeroed(od.dims, od.dtype, false);
        const TensorView cpu_ins[] = {ha.view, hb.view};
        cpu_run_fn(matmul_call(attrs), href.view, cpu_ins);

        const TensorView ins[] = {da.view, db.view};
        TensorView o_ptx = dc_man.view;
        const double ms_man = cuda_median_ms([&] { cuda_launch_fn(matmul_call(attrs), o_ptx, ins); });

        from_device(dc_man, hc);
        expect_same(hc, href, f16_acc_tol(side), 2e-2f, "cuda_matmul_f16_nn");

        DeviceTensor gda = to_device(ha);
        DeviceTensor gdb = to_device(hb);
        DeviceTensor gdc = to_device(hc);
        cublasHandle_t handle = nullptr;
        NNOPS_CUBLAS_CHECK(cublasCreate(&handle));
        const double ms_cub = cuda_median_ms([&] {
            cublas_dense(handle, side, side, side, DataType::f16, gda.buf.data(),
                         gdb.buf.data(), gdc.buf.data());
        });
        cublasDestroy(handle);

        const double flops = 2.0 * double(side) * double(side) * double(side);
        print_cuda_row("ptx", matmul_geometry(side, side, side, false, false),
                       ms_man, cuda_gflops(ms_man, flops));
        print_cuda_row("cublas", matmul_geometry(side, side, side, false, false),
                       ms_cub, cuda_gflops(ms_cub, flops));
    }
}

NNOPS_BENCH(cuda_matmul_f16_tn) {
    print_cuda_header("CUDA MatMul f16 TN: hand-written PTX vs cuBLAS");
    for (int64_t side : {256, 512, 1024, 2048, 4096}) {
        MatMulAttributes attrs;
        attrs.transpose_b = true;
        HostTensor ha = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f16, false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f16, false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{side, side},
                                         DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc_man = to_device(hc);

        const std::vector<TensorDesc> descs = {ha.view.desc(), hb.view.desc()};
        const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); }, descs).front();
        HostTensor href = make_host_zeroed(od.dims, od.dtype, false);
        const TensorView cpu_ins[] = {ha.view, hb.view};
        cpu_run_fn(matmul_call(attrs), href.view, cpu_ins);

        const TensorView ins[] = {da.view, db.view};
        TensorView o_ptx = dc_man.view;
        const double ms_man =
            cuda_median_ms([&] { cuda_launch_fn(matmul_call(attrs), o_ptx, ins); });

        from_device(dc_man, hc);
        expect_same(hc, href, f16_acc_tol(side), 2e-2f, "cuda_matmul_f16_tn");

        // cuBLAS on its own buffers, in the same warm state, so the two rows of
        // a size are one measurement rather than two runs.
        DeviceTensor gda = to_device(ha);
        DeviceTensor gdb = to_device(hb);
        DeviceTensor gdc = to_device(hc);
        cublasHandle_t handle = nullptr;
        NNOPS_CUBLAS_CHECK(cublasCreate(&handle));
        const double ms_cub = cuda_median_ms([&] {
            cublas_dense_nt(handle, side, side, side, DataType::f16,
                            gda.buf.data(), gdb.buf.data(), gdc.buf.data());
        });
        cublasDestroy(handle);

        const double flops = 2.0 * double(side) * double(side) * double(side);
        print_cuda_row("ptx", matmul_geometry(side, side, side, false, true),
                       ms_man, cuda_gflops(ms_man, flops));
        print_cuda_row("cublas", matmul_geometry(side, side, side, false, true),
                       ms_cub, cuda_gflops(ms_cub, flops));
    }
}

/// Fixed 1024x1024 output, k grown: if the efficiency climbs with k at a
/// constant block count, the shallow sizes are paying a per-CTA startup cost
/// rather than missing parallelism.
NNOPS_BENCH(cuda_matmul_k_ramp) {
    print_cuda_header("CUDA MatMul f32 1024x1024xK: k ramp at a fixed grid");
    for (int64_t k : {1024, 2048, 4096, 8192}) {
        nnops::backend::cuda::F32Call call_ours;
        HostTensor ha = make_host_random(std::vector<int64_t>{1024, k},
                                         DataType::f32, false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{1024, k},
                                         DataType::f32, false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{1024, 1024},
                                         DataType::f32, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        call_ours.a = da.view.ptr<void>();
        call_ours.b = db.view.ptr<void>();
        call_ours.c = dc.view.ptr<void>();
        call_ours.m = 1024;
        call_ours.n = 1024;
        call_ours.k = int(k);
        call_ours.lda = k;
        call_ours.ldb = k;
        call_ours.ldc = 1024;
        call_ours.trans_b = true;
        call_ours.tile = 2;
        const double ms = cuda_median_ms([&] {
            nnops::backend::cuda::f32_dense_call(call_ours, nullptr);
        });

        cublasHandle_t handle = nullptr;
        NNOPS_CUBLAS_CHECK(cublasCreate(&handle));
        HostTensor ga = make_host_random(std::vector<int64_t>{1024, k},
                                         DataType::f32, false, 17, -0.5f, 0.5f);
        HostTensor gb = make_host_random(std::vector<int64_t>{1024, k},
                                         DataType::f32, false, 29, -0.5f, 0.5f);
        HostTensor gc = make_host_zeroed(std::vector<int64_t>{1024, 1024},
                                         DataType::f32, false);
        DeviceTensor gda = to_device(ga);
        DeviceTensor gdb = to_device(gb);
        DeviceTensor gdc = to_device(gc);
        const double ms_cub = cuda_median_ms([&] {
            cublas_dense_nt(handle, 1024, 1024, k, DataType::f32, gda.buf.data(),
                            gdb.buf.data(), gdc.buf.data());
        });
        cublasDestroy(handle);

        const double flops = 2.0 * 1024.0 * 1024.0 * double(k);
        print_cuda_row("simt", matmul_geometry(1024, 1024, k, false, true), ms,
                       cuda_gflops(ms, flops));
        print_cuda_row("cublas", matmul_geometry(1024, 1024, k, false, true), ms_cub,
                       cuda_gflops(ms_cub, flops));
    }
}

/// Tile times split-K at 1024^3, which is where cuBLAS runs a 128x64 tile with
/// gridDim.z = 2 (`ampere_sgemm_128x64_tn`): the question is whether the same
/// shape plus a cut beats our 128x128 tile with none.
NNOPS_BENCH(cuda_matmul_shallow_f) {
    print_cuda_header("CUDA MatMul f32 1024^3 TN: tile x split-K");
    auto& knob = nnops::detail::cuda_splitk;
    for (int64_t side : {1024, 1536}) {
        MatMulAttributes attrs;
        attrs.transpose_b = true;
        HostTensor ha = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f32, false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f32, false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{side, side},
                                         DataType::f32, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        const double flops = 2.0 * double(side) * double(side) * double(side);
        for (int tile = 0; tile < 3; ++tile) {
            for (int splits : {0, 2, 4}) {
                knob.store(splits);
                nnops::backend::cuda::F32Call call;
                call.a = da.view.ptr<void>();
                call.b = db.view.ptr<void>();
                call.c = dc.view.ptr<void>();
                call.m = int(side);
                call.n = int(side);
                call.k = int(side);
                call.lda = side;
                call.ldb = side;
                call.ldc = side;
                call.trans_b = true;
                call.tile = tile;
                const double ms = cuda_median_ms([&] {
                    nnops::backend::cuda::f32_dense_call(call, nullptr);
                });
                char tag[48];
                std::snprintf(tag, sizeof(tag), "tile%d/split%d", tile, splits);
                print_cuda_row(tag, matmul_geometry(side, side, side, false, true),
                               ms, cuda_gflops(ms, flops));
            }
        }
        knob.store(-1);
    }
}

/// The two n-major poses at one size, one launch each, so a profiler can put
/// the A-arrival-order pair side by side: NN reads A `[m][k]`, NT reads it
/// `[k][m]`, and that difference is the whole 10% between them.
NNOPS_BENCH(cuda_matmul_one_nn_nt) {
    print_cuda_header("CUDA MatMul f32 2048^3 NN then NT (single launches)");
    for (int pose = 0; pose < 2; ++pose) {
        MatMulAttributes attrs;
        attrs.transpose_a = pose == 1;
        HostTensor ha = make_host_random(std::vector<int64_t>{2048, 2048},
                                         DataType::f32, false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{2048, 2048},
                                         DataType::f32, false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{2048, 2048},
                                         DataType::f32, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        const TensorView ins[] = {da.view, db.view};
        TensorView out = dc.view;
        cuda_launch_fn(matmul_call(attrs), out, ins);
        CudaBuffer::sync();
    }
}

/// 4096^3 f32 NN, one launch: the hand-written SIMT kernel, so a profiler lands
/// on it rather than on a ladder of launches.
NNOPS_BENCH(cuda_matmul_profile_nn) {
    print_cuda_header("CUDA MatMul f32 4096^3 NN (single launch)");
    MatMulAttributes attrs;   // NN: B is [K, N]
    HostTensor ha = make_host_random(std::vector<int64_t>{4096, 4096},
                                     DataType::f32, false, 17, -0.5f, 0.5f);
    HostTensor hb = make_host_random(std::vector<int64_t>{4096, 4096},
                                     DataType::f32, false, 29, -0.5f, 0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{4096, 4096},
                                     DataType::f32, false);
    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);
    const TensorView ins[] = {da.view, db.view};
    TensorView out = dc.view;
    cuda_launch_fn(matmul_call(attrs), out, ins);
    CudaBuffer::sync();
}

/// One 1024^3 f32 launch each -- ours and cuBLAS -- so a profiler lands on a
/// single kernel per run and the two launch configurations can be compared
/// without guessing which of a ladder's launches it caught.
NNOPS_BENCH(cuda_matmul_one_f) {
    print_cuda_header("CUDA MatMul f32 1024^3 (single launch, ours)");
    MatMulAttributes attrs;
    attrs.transpose_b = true;
    HostTensor ha = make_host_random(std::vector<int64_t>{1024, 1024},
                                     DataType::f32, false, 17, -0.5f, 0.5f);
    HostTensor hb = make_host_random(std::vector<int64_t>{1024, 1024},
                                     DataType::f32, false, 29, -0.5f, 0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{1024, 1024},
                                     DataType::f32, false);
    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);
    const TensorView ins[] = {da.view, db.view};
    TensorView out = dc.view;
    cuda_launch_fn(matmul_call(attrs), out, ins);
    CudaBuffer::sync();
}

NNOPS_BENCH(cuda_matmul_one_f_cublas) {
    print_cuda_header("CUDA MatMul f32 1024^3 (single launch, cuBLAS)");
    HostTensor ha = make_host_random(std::vector<int64_t>{1024, 1024},
                                     DataType::f32, false, 17, -0.5f, 0.5f);
    HostTensor hb = make_host_random(std::vector<int64_t>{1024, 1024},
                                     DataType::f32, false, 29, -0.5f, 0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{1024, 1024},
                                     DataType::f32, false);
    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);
    cublasHandle_t handle = nullptr;
    NNOPS_CUBLAS_CHECK(cublasCreate(&handle));
    cublas_dense_nt(handle, 1024, 1024, 1024, DataType::f32, da.buf.data(),
                    db.buf.data(), dc.buf.data());
    CudaBuffer::sync();
    cublasDestroy(handle);
}

/// The f32 GEMM against cuBLAS on the interleaved harness -- twelve samples with
/// the arms alternating, which is the only comparison this host's +-10% drift
/// leaves trustworthy.
NNOPS_BENCH(cuda_matmul_interleaved_f) {
    print_cuda_header("CUDA MatMul f32 TN: interleaved vs cuBLAS");
    // Both B layouts, since the k-major and n-major poses take different tiles.
    for (bool tb : {true, false}) {
        for (int64_t side : {2048, 4096}) {
            bench_vs_cublas(side, side, side, DataType::f32, tb,
                            tb ? "f32 simt TN" : "f32 simt NN");
        }
    }
}

/// The f32 split-K cut, swept by the knob: which shapes want the reduction cut
/// and how far. Collapsing the tail of a shallow grid is the whole question.
NNOPS_BENCH(cuda_matmul_splitk_f) {
    print_cuda_header("CUDA MatMul f32 TN: split-K sweep (0 = one pass)");
    auto& knob = nnops::detail::cuda_splitk;
    for (int64_t side : {512, 1024, 2048}) {
        MatMulAttributes attrs;
        attrs.transpose_b = true;
        HostTensor ha = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f32, false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f32, false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{side, side},
                                         DataType::f32, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        const TensorView ins[] = {da.view, db.view};
        const double flops = 2.0 * double(side) * double(side) * double(side);
        for (int splits : {0, 2, 4, 8}) {
            knob.store(splits);
            TensorView out = dc.view;
            const double ms = cuda_median_ms([&] { cuda_launch_fn(matmul_call(attrs), out, ins); });
            char tag[32];
            std::snprintf(tag, sizeof(tag), "split%d", splits);
            print_cuda_row(tag, matmul_geometry(side, side, side, false, true), ms,
                           cuda_gflops(ms, flops));
        }
        knob.store(-1);
    }
}

/// The f32 tile menu, at the same geometry, so the register block and the ring
/// depth can be compared without rebuilding.
NNOPS_BENCH(cuda_matmul_simt_tiles) {
    print_cuda_header("CUDA MatMul f32 TN: hand-written SIMT tile sweep");
    static const char* const kNames[] = {"8x4 64x64 4blk", "8x8/2x2 4warp",
                                         "8x8/2x2 4warp no-raster"};
    for (int64_t side : {1024, 2048, 4096}) {
        MatMulAttributes attrs;
        attrs.transpose_b = true;
        HostTensor ha = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f32, false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f32, false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{side, side},
                                         DataType::f32, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        HostTensor href;
        if (side == 1024) {
            const std::vector<TensorDesc> descs = {ha.view.desc(), hb.view.desc()};
            const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); }, descs).front();
            href = make_host_zeroed(od.dims, od.dtype, false);
            const TensorView cpu_ins[] = {ha.view, hb.view};
            cpu_run_fn(matmul_call(attrs), href.view, cpu_ins);
        }

        const double flops = 2.0 * double(side) * double(side) * double(side);
        for (int t = 0; t < 3; ++t) {
            nnops::backend::cuda::F32Call call;
            call.a = da.view.ptr<void>();
            call.b = db.view.ptr<void>();
            call.c = dc.view.ptr<void>();
            call.m = int(side);
            call.n = int(side);
            call.k = int(side);
            call.lda = side;
            call.ldb = side;
            call.ldc = side;
            call.trans_b = true;
            call.tile = t;
            const double ms = cuda_median_ms([&] {
                nnops::backend::cuda::f32_dense_call(call, nullptr);
            });
            if (side == 1024) {
                from_device(dc, hc);
                char what[96];
                std::snprintf(what, sizeof(what), "cuda_matmul_simt_tiles %s @%lld",
                              kNames[t], static_cast<long long>(side));
                expect_same(hc, href, 1e-4f, 1e-3f, what);
            }
            print_cuda_row(kNames[t], matmul_geometry(side, side, side, false, true),
                           ms, cuda_gflops(ms, flops));
        }
    }

    // The same menu on the n-major pose, in the same warm state: its tile
    // ranking is not the k-major one's.
    for (int64_t side : {1024, 2048, 4096}) {
        HostTensor ha = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f32, false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f32, false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{side, side},
                                         DataType::f32, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        const double flops = 2.0 * double(side) * double(side) * double(side);
        for (int t = 0; t < 3; ++t) {
            nnops::backend::cuda::F32Call call;
            call.a = da.view.ptr<void>();
            call.b = db.view.ptr<void>();
            call.c = dc.view.ptr<void>();
            call.m = int(side);
            call.n = int(side);
            call.k = int(side);
            call.lda = side;
            call.ldb = side;
            call.ldc = side;
            call.trans_b = false;
            call.tile = t;
            const double ms = cuda_median_ms([&] {
                nnops::backend::cuda::f32_dense_call(call, nullptr);
            });
            print_cuda_row(kNames[t],
                           matmul_geometry(side, side, side, false, false), ms,
                           cuda_gflops(ms, flops));
        }
    }
}

/// The short-K product a 1x1 convolution poses: the pixel axis as M, the
/// channels as K, and the HWIO filter's rows as B. K is eight k tiles or fewer
/// here, so the ring's prologue and everything else a block pays once are a
/// visible share of it, and the tile ranking is not the square products'. The
/// menu is swept in place and order-reversed per repetition, so a row's best is
/// not the last arm measured.
NNOPS_BENCH(cuda_matmul_shortk) {
    print_cuda_header("CUDA MatMul f16 short-K (the 1x1-conv pose) over the tile menu");
    struct Sk { int64_t m, n, k; bool trans_b; };
    const Sk shapes[] = {
        {50176, 256, 256, false},  // 224x224x256 k1
        {50176, 256, 64, false},   // 224x224x64 k1
        {12544, 256, 256, false},  // 112x112x256 k1
        {200704, 128, 128, false}, // 448x448x128 k1
        {50176, 256, 256, true},   // the same product with Linear's [N, K] weight
        // The same plane at a deeper reduction: where the short-K rows' rate
        // ends up once the ring has something to hide behind.
        {50176, 256, 512, false}, {50176, 256, 1024, false}, {50176, 256, 2048, false},
    };
    constexpr int kTiles = 3;
    for (const Sk& s : shapes) {
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16, false, 17,
                                         -0.5f, 0.5f);
        HostTensor hb = make_host_random(
            s.trans_b ? std::vector<int64_t>{s.n, s.k} : std::vector<int64_t>{s.k, s.n},
            DataType::f16, false, 29, -0.25f, 0.25f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);

        nnops::backend::cuda::F16Call call;
        call.a = da.view.ptr<void>();
        call.b = db.view.ptr<void>();
        call.c = dc.view.ptr<void>();
        call.m = int(s.m);
        call.n = int(s.n);
        call.k = int(s.k);
        call.lda = s.k;
        call.ldb = s.trans_b ? s.k : s.n;
        call.ldc = s.n;
        call.trans_b = s.trans_b;

        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
        double best[kTiles] = {};
        for (int rep = 0; rep < 2; ++rep) {
            for (int i = 0; i < kTiles; ++i) {
                const int t = (rep & 1) ? kTiles - 1 - i : i;
                call.tile = t;
                const double ms = cuda_median_ms(
                    [&] { nnops::backend::cuda::f16_dense_call(call, nullptr); });
                best[t] = std::max(best[t], cuda_gflops(ms, flops));
            }
        }
        int top = 0;
        for (int t = 1; t < kTiles; ++t) {
            if (best[t] > best[top]) { top = t; }
        }
        std::printf("  %-24s %s  K=%3lld  t0 %5.0f t1 %5.0f t2 %5.0f t3 %5.0f"
                    " t4 %5.0f t5 %5.0f t6 %5.0f t7 %5.0f | best t%d\n",
                    matmul_geometry(s.m, s.n, s.k, false, s.trans_b).c_str(),
                    s.trans_b ? "tb" : "nn", (long long)s.k, best[0], best[1], best[2], best[3],
                    best[4], best[5], best[6], best[7], top);
    }
}

/// The two B poses on the same product, interleaved: the 1x1-conv pose is
/// `[pixels][ic] x [ic][oc]` (n-major B, the filter as it sits in HWIO), and the
/// same product with the filter transposed is the tb pose. If the pose is worth
/// anything here, the 1x1 route can prepack the filter once and take it.
NNOPS_BENCH(cuda_matmul_shortk_pose) {
    print_cuda_header("CUDA MatMul f16 short-K: the two B poses, interleaved");
    struct Sk { int64_t m, n, k; };
    const Sk shapes[] = {{50176, 256, 256}, {50176, 256, 64},  {12544, 256, 256},
                         {200704, 128, 128}, {50176, 256, 512}, {50176, 256, 1024},
                         {50176, 512, 512}};
    for (const Sk& s : shapes) {
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16, false, 17,
                                         -0.5f, 0.5f);
        HostTensor hbn = make_host_random(std::vector<int64_t>{s.k, s.n}, DataType::f16, false, 29,
                                          -0.25f, 0.25f);
        HostTensor hbt = make_host_random(std::vector<int64_t>{s.n, s.k}, DataType::f16, false, 29,
                                          -0.25f, 0.25f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor dbn = to_device(hbn);
        DeviceTensor dbt = to_device(hbt);
        DeviceTensor dc = to_device(hc);

        nnops::backend::cuda::F16Call base;
        base.a = da.view.ptr<void>();
        base.c = dc.view.ptr<void>();
        base.m = int(s.m);
        base.n = int(s.n);
        base.k = int(s.k);
        base.lda = s.k;
        base.ldc = s.n;
        base.tile = 1;
        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
        double best[2] = {0.0, 0.0};
        for (int rep = 0; rep < 4; ++rep) {
            for (int arm = 0; arm < 2; ++arm) {
                const int a = (rep & 1) ? 1 - arm : arm;
                nnops::backend::cuda::F16Call call = base;
                call.b = a == 0 ? dbn.view.ptr<void>() : dbt.view.ptr<void>();
                call.trans_b = a != 0;
                call.ldb = a == 0 ? s.n : s.k;
                const double ms = cuda_median_ms(
                    [&] { nnops::backend::cuda::f16_dense_call(call, nullptr); });
                best[a] = std::max(best[a], cuda_gflops(ms, flops));
            }
        }
        std::printf("  %-24s K=%4lld  nn %7.0f  tb %7.0f GFLOPS  | %.3fx\n",
                    matmul_geometry(s.m, s.n, s.k, false, false).c_str(), (long long)s.k,
                    best[0], best[1], best[1] / best[0]);
    }
}

/// The same tile reached two ways at 4096^3 f16 TN: through the operator (which
/// picks it by pose) and through a direct call with the tile named, on one pair
/// of buffers. The sweep's direct call measured 4.41 ms where the operator
/// measures 5.07, and this is what tells the two apart.
NNOPS_BENCH(cuda_matmul_h_path_cmp) {
    print_cuda_header("CUDA MatMul f16 4096^3 TN: operator route vs direct call");
    const int64_t side = 4096;
    MatMulAttributes attrs;
    attrs.transpose_b = true;
    HostTensor ha = make_host_random(std::vector<int64_t>{side, side},
                                     DataType::f16, false, 17, -0.5f, 0.5f);
    HostTensor hb = make_host_random(std::vector<int64_t>{side, side},
                                     DataType::f16, false, 29, -0.5f, 0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{side, side},
                                     DataType::f16, false);
    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);
    const double flops = 2.0 * double(side) * double(side) * double(side);

    const TensorView ins[] = {da.view, db.view};
    TensorView out = dc.view;
    const double ms_op = cuda_median_ms([&] { cuda_launch_fn(matmul_call(attrs), out, ins); });

    nnops::backend::cuda::F16Call call;
    call.a = da.view.ptr<void>();
    call.b = db.view.ptr<void>();
    call.c = dc.view.ptr<void>();
    call.m = int(side);
    call.n = int(side);
    call.k = int(side);
    call.lda = side;
    call.ldb = side;
    call.ldc = side;
    call.trans_b = true;
    // tile 0 again at the end: if the last measurement always wins, the sweep's
    // 15% for the direct epilogue was order, not the epilogue.
    for (int t : {0, 0, 0, 0, 0}) {
        call.tile = t;
        const double ms = cuda_median_ms([&] {
            nnops::backend::cuda::f16_dense_call(call, nullptr);
        });
        char tag[32];
        std::snprintf(tag, sizeof(tag), "direct tile%d", t);
        print_cuda_row(tag, matmul_geometry(side, side, side, false, true), ms,
                       cuda_gflops(ms, flops));
    }
    print_cuda_row("operator", matmul_geometry(side, side, side, false, true), ms_op,
                   cuda_gflops(ms_op, flops));
}

/// f16 against cuBLAS on the interleaved harness, both B layouts.
NNOPS_BENCH(cuda_matmul_interleaved_h) {
    print_cuda_header("CUDA MatMul f16: interleaved vs cuBLAS");
    for (bool tb : {true, false}) {
        for (int64_t side : {1024, 2048, 4096}) {
            bench_vs_cublas(side, side, side, DataType::f16, tb,
                            tb ? "f16 ptx TN" : "f16 ptx NN");
        }
    }
}

/// f32 across all four transpose poses in one warm state: the hand-written SIMT
/// tile and cuBLAS, on its own buffers.
NNOPS_BENCH(cuda_matmul_f32_poses) {
    print_cuda_header("CUDA MatMul f32: hand-written SIMT vs cuBLAS");
    for (int pose = 0; pose < 4; ++pose)
    for (int64_t side : {256, 512, 1024, 2048, 4096}) {
        const bool ta = (pose & 1) != 0;
        const bool tb = (pose & 2) != 0;
        MatMulAttributes attrs;
        attrs.transpose_a = ta;
        attrs.transpose_b = tb;
        HostTensor ha = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f32, false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f32, false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{side, side},
                                         DataType::f32, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc_simt = to_device(hc);

        const std::vector<TensorDesc> descs = {ha.view.desc(), hb.view.desc()};
        const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); }, descs).front();
        HostTensor href = make_host_zeroed(od.dims, od.dtype, false);
        const TensorView cpu_ins[] = {ha.view, hb.view};
        cpu_run_fn(matmul_call(attrs), href.view, cpu_ins);

        const TensorView ins[] = {da.view, db.view};
        TensorView o_simt = dc_simt.view;
        const double ms_simt = cuda_median_ms([&] { cuda_launch_fn(matmul_call(attrs), o_simt, ins); });

        from_device(dc_simt, hc);
        expect_same(hc, href, 1e-4f, 1e-3f, "cuda_matmul_f32_poses");

        DeviceTensor gda = to_device(ha);
        DeviceTensor gdb = to_device(hb);
        DeviceTensor gdc = to_device(hc);
        cublasHandle_t handle = nullptr;
        NNOPS_CUBLAS_CHECK(cublasCreate(&handle));
        const double ms_cub = cuda_median_ms([&] {
            if (ta && tb) {
                cublas_dense_nt(handle, side, side, side, DataType::f32,
                                gdb.buf.data(), gda.buf.data(), gdc.buf.data());
            } else if (ta) {
                cublas_dense(handle, side, side, side, DataType::f32,
                             gdb.buf.data(), gda.buf.data(), gdc.buf.data());
            } else if (tb) {
                cublas_dense_nt(handle, side, side, side, DataType::f32,
                                gda.buf.data(), gdb.buf.data(), gdc.buf.data());
            } else {
                cublas_dense(handle, side, side, side, DataType::f32,
                             gda.buf.data(), gdb.buf.data(), gdc.buf.data());
            }
        });
        cublasDestroy(handle);

        const double flops = 2.0 * double(side) * double(side) * double(side);
        print_cuda_row("simt", matmul_geometry(side, side, side, ta, tb),
                       ms_simt, cuda_gflops(ms_simt, flops));
        print_cuda_row("cublas", matmul_geometry(side, side, side, ta, tb),
                       ms_cub, cuda_gflops(ms_cub, flops));
    }
}

/// The tile menu: every compiled `F16TileShape`, at the same geometry, so the
/// per-warp value tile and the cp.async ring can be compared without rebuilding.
/// Correctness rides on the smallest size only; the large ones are timings.
NNOPS_BENCH(cuda_matmul_ptx_tiles) {
    print_cuda_header("CUDA MatMul f16 TN: hand-written PTX tile sweep");
    static const char* const kNames[] = {"64x64/4blk", "64x64/raster", "128x128/pipe",
                                         "128x128/w8",
                                         "256x256/pipe", "64x16/narrow"};
    for (int64_t side : {384, 1024, 2048, 4096}) {
        MatMulAttributes attrs;
        attrs.transpose_b = true;
        HostTensor ha = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f16, false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f16, false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{side, side},
                                         DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);

        HostTensor href;
        if (side <= 1024) {
            const std::vector<TensorDesc> descs = {ha.view.desc(), hb.view.desc()};
            const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); }, descs).front();
            href = make_host_zeroed(od.dims, od.dtype, false);
            const TensorView cpu_ins[] = {ha.view, hb.view};
            cpu_run_fn(matmul_call(attrs), href.view, cpu_ins);
        }

        const double flops = 2.0 * double(side) * double(side) * double(side);
        // One f16 running sum over the whole reduction: prices the tile arms
        // without the chunk plane's traffic.
        nnops::detail::cuda_f16_chunk.store(0);
        for (int t = 0; t < kTileMenuRows; ++t) {
            nnops::backend::cuda::F16Call call;
            call.a = da.view.ptr<void>();
            call.b = db.view.ptr<void>();
            call.c = dc.view.ptr<void>();
            call.m = int(side);
            call.n = int(side);
            call.k = int(side);
            call.lda = side;
            call.ldb = side;
            call.ldc = side;
            call.trans_b = true;
            call.tile = t;
            const bool ok = nnops::backend::cuda::f16_dense_call(call, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                std::fprintf(stderr, "tile %d @%lld: %s\n", t,
                             static_cast<long long>(side),
                             cudaGetErrorString(cudaGetLastError()));
                std::fflush(stderr);
                continue;
            }
            const double ms = cuda_median_ms([&] {
                nnops::backend::cuda::f16_dense_call(call, nullptr);
            });
            from_device(dc, hc);
            char what[96];
            std::snprintf(what, sizeof(what), "cuda_matmul_ptx_tiles %s @%lld",
                          kNames[t], static_cast<long long>(side));
            std::fprintf(stderr, "tile %d @%lld launch=%d\n", t,
                         static_cast<long long>(side), int(ok));
            std::fflush(stderr);
            if (side <= 1024) { expect_same(hc, href, f16_acc_tol(side), 2e-2f, what); }
            print_cuda_row(kNames[t], matmul_geometry(side, side, side, false, true),
                           ms, cuda_gflops(ms, flops));
        }
        nnops::detail::cuda_f16_chunk.store(-1);
    }

    // The n-major pose takes its own panel layout, so the menu has to be swept
    // there too: the two largest sizes are enough to rank it.
    for (int64_t side : {384, 1024, 2048, 4096}) {
        MatMulAttributes attrs;   // NN: B is [K, N]
        HostTensor ha = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f16, false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{side, side},
                                         DataType::f16, false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{side, side},
                                         DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        const double flops = 2.0 * double(side) * double(side) * double(side);
        for (int t = 0; t < kTileMenuRows; ++t) {
            nnops::backend::cuda::F16Call call;
            call.a = da.view.ptr<void>();
            call.b = db.view.ptr<void>();
            call.c = dc.view.ptr<void>();
            call.m = int(side);
            call.n = int(side);
            call.k = int(side);
            call.lda = side;
            call.ldb = side;
            call.ldc = side;
            call.trans_b = false;
            call.tile = t;
            const double ms = cuda_median_ms([&] {
                nnops::backend::cuda::f16_dense_call(call, nullptr);
            });
            print_cuda_row(kNames[t], matmul_geometry(side, side, side, false, false),
                           ms, cuda_gflops(ms, flops));
        }
    }
}

/// The decode shapes with the split count swept in one process, interleaved:
/// the host drifts 15-20% between runs, so an arm measured in its own process
/// cannot be compared with the heuristic's pick. `detail::cuda_splitk` is set
/// per call; 0 disables the cut and -1 is the automatic choice.
NNOPS_BENCH(cuda_matmul_decode_split) {
    print_cuda_header("CUDA MatMul f16 decode: split-K A/B (interleaved)");
    struct Shape {
        int64_t m, n, k;
        bool tb;
    };
    const Shape shapes[] = {{16, 4096, 4096, false}, {16, 8192, 2048, false},
                            {16, 2048, 8192, false}, {16, 4096, 4096, true},
                            {16, 8192, 2048, true},  {16, 2048, 8192, true}};
    const int knobs[] = {0, -1, 2, 3, 5, 8, 12, 16};
    constexpr int kKnobs = 8;
    auto& knob = nnops::detail::cuda_splitk;

    for (const Shape& s : shapes) {
        MatMulAttributes attrs;
        attrs.transpose_b = s.tb;
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16,
                                         false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(
            std::vector<int64_t>{s.tb ? s.n : s.k, s.tb ? s.k : s.n}, DataType::f16, false,
            29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        std::vector<TensorView> ins = {da.view, db.view};
        TensorView out = dc.view;
        auto launch = [&] { cuda_launch_fn(matmul_call(attrs), out, ins); };

        cudaEvent_t begin = nullptr, end = nullptr;
        NNOPS_CUDA_CHECK(cudaEventCreate(&begin));
        NNOPS_CUDA_CHECK(cudaEventCreate(&end));
        for (int k : knobs) {
            knob.store(k, std::memory_order_relaxed);
            launch();
        }
        CudaBuffer::sync();

        std::vector<std::vector<double>> samples(kKnobs);
        for (int round = 0; round < 12; ++round) {
            for (int i = 0; i < kKnobs; ++i) {
                const int ki = round % 2 == 0 ? i : kKnobs - 1 - i;
                knob.store(knobs[ki], std::memory_order_relaxed);
                samples[ki].push_back(timed_launch(launch, begin, end));
            }
        }
        knob.store(-1, std::memory_order_relaxed);
        NNOPS_CUDA_CHECK(cudaEventDestroy(begin));
        NNOPS_CUDA_CHECK(cudaEventDestroy(end));

        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
        const std::string geo = matmul_geometry(s.m, s.n, s.k, false, s.tb);
        for (int i = 0; i < kKnobs; ++i) {
            char tag[48];
            std::snprintf(tag, sizeof(tag), "f16 split=%d", knobs[i]);
            const double ms = median_of(samples[i]);
            print_cuda_row(tag, geo, ms, cuda_gflops(ms, flops));
        }
    }
}

/// The two engines on the decode shapes, interleaved in one process: the
/// automatic route (the tiled kernel, split-K filled) against the FFMA
/// streaming loop forced by `detail::cuda_narrow_m`.
NNOPS_BENCH(cuda_matmul_decode_route) {
    print_cuda_header("CUDA MatMul f16 decode: tiled vs narrow-m (interleaved)");
    struct Shape {
        int64_t m, n, k;
        bool tb;
    };
    const Shape shapes[] = {{16, 4096, 4096, false}, {16, 8192, 2048, false},
                            {16, 2048, 8192, false}, {16, 4096, 4096, true},
                            {16, 8192, 2048, true},  {16, 2048, 8192, true}};
    auto& knob = nnops::detail::cuda_narrow_m;

    for (const Shape& s : shapes) {
        MatMulAttributes attrs;
        attrs.transpose_b = s.tb;
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16,
                                         false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(
            std::vector<int64_t>{s.tb ? s.n : s.k, s.tb ? s.k : s.n}, DataType::f16, false,
            29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        std::vector<TensorView> ins = {da.view, db.view};
        TensorView out = dc.view;
        auto launch = [&] { cuda_launch_fn(matmul_call(attrs), out, ins); };

        cudaEvent_t begin = nullptr, end = nullptr;
        NNOPS_CUDA_CHECK(cudaEventCreate(&begin));
        NNOPS_CUDA_CHECK(cudaEventCreate(&end));
        // {route, loop variant}: 0 keeps the tiled engine first; 1 forces the
        // FFMA loop in each of its four (columns x B-rows) groups; -1 is the
        // automatic rule. Interleaved, so a clock excursion moves all six.
        const int routes[] = {0, 1, 1, 1, 1, -1};
        const int variants[] = {0, 0, 1, 2, 3, 0};
        constexpr int kArms = 6;
        static const char* const kArmNames[kArms] = {
            "f16 tiled", "f16 narrow prod", "f16 narrow 4x16",
            "f16 narrow 2x16", "f16 narrow 2x32", "f16 auto"};
        auto& var = nnops::detail::cuda_narrow_var;
        for (int i = 0; i < kArms; ++i) {
            knob.store(routes[i], std::memory_order_relaxed);
            var.store(variants[i], std::memory_order_relaxed);
            launch();
        }
        CudaBuffer::sync();

        std::vector<std::vector<double>> samples(kArms);
        for (int round = 0; round < 12; ++round) {
            for (int i = 0; i < kArms; ++i) {
                const int ai = round % 2 == 0 ? i : kArms - 1 - i;
                knob.store(routes[ai], std::memory_order_relaxed);
                var.store(variants[ai], std::memory_order_relaxed);
                samples[size_t(ai)].push_back(timed_launch(launch, begin, end));
            }
        }
        knob.store(-1, std::memory_order_relaxed);
        var.store(0, std::memory_order_relaxed);
        NNOPS_CUDA_CHECK(cudaEventDestroy(begin));
        NNOPS_CUDA_CHECK(cudaEventDestroy(end));

        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
        const std::string geo = matmul_geometry(s.m, s.n, s.k, false, s.tb);
        double ms[kArms];
        for (int i = 0; i < kArms; ++i) {
            ms[i] = median_of(samples[size_t(i)]);
            print_cuda_row(kArmNames[i], geo, ms[i], cuda_gflops(ms[i], flops));
        }
        std::printf("    ratios/tiled:");
        for (int i = 1; i < kArms; ++i) {
            std::printf(" %.3f", ms[i] / ms[0]);
        }
        std::printf("\n");
    }
}

/// The small squares whose split choice changed: their tiled grid is under
/// twenty blocks, so the starved rule now cuts the reduction even where the
/// planes are larger than the operands. That trade can go either way, so the
/// cut and the uncut product are interleaved here.
NNOPS_BENCH(cuda_matmul_small_split) {
    print_cuda_header("CUDA MatMul f16 small squares: split-K A/B");
    auto& knob = nnops::detail::cuda_splitk;
    for (int64_t side : {96, 128, 192, 256, 320}) {
        MatMulAttributes attrs;
        HostTensor ha = make_host_random(std::vector<int64_t>{side, side}, DataType::f16,
                                         false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{side, side}, DataType::f16,
                                         false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{side, side}, DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        std::vector<TensorView> ins = {da.view, db.view};
        TensorView out = dc.view;
        auto launch = [&] { cuda_launch_fn(matmul_call(attrs), out, ins); };

        cudaEvent_t begin = nullptr, end = nullptr;
        NNOPS_CUDA_CHECK(cudaEventCreate(&begin));
        NNOPS_CUDA_CHECK(cudaEventCreate(&end));
        for (int k : {-1, 0}) {
            knob.store(k, std::memory_order_relaxed);
            launch();
        }
        CudaBuffer::sync();

        std::vector<double> ms_auto;
        std::vector<double> ms_off;
        for (int round = 0; round < 12; ++round) {
            if (round % 2 == 0) {
                knob.store(-1, std::memory_order_relaxed);
                ms_auto.push_back(timed_launch(launch, begin, end));
                knob.store(0, std::memory_order_relaxed);
                ms_off.push_back(timed_launch(launch, begin, end));
            } else {
                knob.store(0, std::memory_order_relaxed);
                ms_off.push_back(timed_launch(launch, begin, end));
                knob.store(-1, std::memory_order_relaxed);
                ms_auto.push_back(timed_launch(launch, begin, end));
            }
        }
        knob.store(-1, std::memory_order_relaxed);
        NNOPS_CUDA_CHECK(cudaEventDestroy(begin));
        NNOPS_CUDA_CHECK(cudaEventDestroy(end));

        const double flops = 2.0 * double(side) * double(side) * double(side);
        const std::string geo = matmul_geometry(side, side, side, false, false);
        const double am = median_of(ms_auto);
        const double om = median_of(ms_off);
        print_cuda_row("f16 auto", geo, am, cuda_gflops(am, flops));
        print_cuda_row("f16 split off", geo, om, cuda_gflops(om, flops));
        std::printf("    ratio auto/off %.3f\n", am / om);
    }
}

/// One 4096^3 f16 / f32 launch each, for a profiler that lands on one kernel.
NNOPS_BENCH(cuda_matmul_one_h) {
    print_cuda_header("CUDA MatMul f16 4096^3 (single launch)");
    run_dense(4096, 4096, 4096, DataType::f16, false, false, Epilogue{}, false,
              "f16");
}

NNOPS_BENCH(cuda_matmul_one_s) {
    print_cuda_header("CUDA MatMul f32 4096^3 (single launch)");
    run_dense(4096, 4096, 4096, DataType::f32, false, false, Epilogue{}, false,
              "f32");
}

/// The square ladder the tuning sweeps run: 128 to 4096 in steps of 128.
NNOPS_BENCH(cuda_matmul_ladder) {
    print_cuda_header("CUDA MatMul ladder 128..4096 step 128 (square, f32/f16)");
    for (int64_t side = 128; side <= 4096; side += 128) {
        run_dense(side, side, side, DataType::f32, false, false, Epilogue{},
                  false, "f32");
        run_dense(side, side, side, DataType::f16, false, false, Epilogue{},
                  false, "f16");
    }
}

/// The same ladder against cuBLAS, for the ratio rather than the absolute.
NNOPS_BENCH(cuda_matmul_ladder_cublas) {
    print_cuda_header("CUDA MatMul ladder vs cuBLAS (square, f32/f16)");
    for (int64_t side = 128; side <= 4096; side += 256) {
        for (DataType dt : {DataType::f32, DataType::f16}) {
            bench_vs_cublas(side, side, side, dt);
        }
    }
}

/// One 4096^3 launch, for a profiler that has to land on exactly this kernel.
NNOPS_BENCH(cuda_matmul_i8_one) {
    print_cuda_header("CUDA MatMul int8 4096^3 (single launch)");
    run_i8(4096, 4096, 4096, "i8 tb", true);
}

NNOPS_BENCH(cuda_matmul_i8) {
    print_cuda_header("CUDA MatMul int8 (u8 x s8 -> s32)");
    for (int64_t s : {128, 256, 512, 1024, 2048, 4096}) {
        run_i8(s, s, s, "i8");
    }
    run_i8(16, 4096, 4096, "i8");
    run_i8(512, 1024, 4096, "i8");
    // Decode: the narrow-m kernel, both operand orientations.
    run_i8(1, 4096, 4096, "i8");
    run_i8(4, 4096, 4096, "i8");
    run_i8(16, 4096, 4096, "i8 tb", true);
    run_i8(16, 8192, 2048, "i8 tb", true);
    run_i8(1, 4096, 4096, "i8 tb", true);
    // The k-contiguous B (Linear's [N, K] weight) takes the cp.async fill.
    for (int64_t s : {512, 1024, 2048, 4096}) {
        run_i8(s, s, s, "i8 tb", true);
    }
    run_i8(512, 1024, 4096, "i8 tb", true);
    // K scaling at a fixed output: a constant cost (epilogue, output write)
    // shows up as a non-linear share.
    run_i8(4096, 4096, 512, "i8 tb", true);
    run_i8(4096, 4096, 1024, "i8 tb", true);
    run_i8(4096, 4096, 2048, "i8 tb", true);
}

/// The int8 operator route across its output dtypes and both B layouts, on the
/// interleaved harness: twelve samples, so the number is not one lucky launch.
/// Correctness has already been settled by the CPU oracle in test_cuda_matmul.
NNOPS_BENCH(cuda_matmul_i8_ptx) {
    print_cuda_header("CUDA MatMul int8 u8xs8->s32: output dtypes, both B layouts");

    // The raw integer destination and the dequantizing ones: the epilogue
    // families the hand-written kernel answers for.
    for (DataType odt : {DataType::s32, DataType::s8, DataType::u8,
                        DataType::f32, DataType::f16}) {
    for (bool tb : {true, false}) {
        for (int64_t side : {512, 1024, 2048, 4096}) {
            const int64_t m = side, n = side, k = side;
            MatMulAttributes attrs;
            attrs.output_dtype = odt;
            attrs.transpose_b = tb;

            test::XorShift128 rng(17);
            std::vector<uint8_t> a(static_cast<size_t>(m * k));
            for (auto& e : a) { e = static_cast<uint8_t>(rng.next_u64() & 0xFFu); }
            std::vector<int8_t> b(static_cast<size_t>(k * n));
            for (auto& e : b) {
                e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127);
            }
            QuantParams qa;
            qa.scale = 0.01f;
            qa.zero_point = 128;
            QuantParams qb;
            qb.scale = 0.004f;
            qb.zero_point = 3;

            CudaBuffer da(a.size()), db(b.size());
            CudaBuffer dc(static_cast<size_t>(m * n) * sizeof(int32_t));
            da.upload(a.data(), a.size());
            db.upload(b.data(), b.size());
            dc.zero();

            const int64_t as[] = {m, k};
            const int64_t bs[] = {tb ? n : k, tb ? k : n};
            const int64_t cs[] = {m, n};
            TensorView av(std::span<const int64_t>(as, 2), DataType::u8,
                          da.data(), TensorLayout::Dense, qa);
            TensorView bv(std::span<const int64_t>(bs, 2), DataType::s8,
                          db.data(), TensorLayout::Dense, qb);
            TensorView cv(std::span<const int64_t>(cs, 2), odt, dc.data());

            const TensorView ins[] = {av, bv};
            auto ptx = [&] { cuda_launch_fn(matmul_call(attrs), cv, ins); };

            cudaEvent_t begin = nullptr;
            cudaEvent_t end = nullptr;
            NNOPS_CUDA_CHECK(cudaEventCreate(&begin));
            NNOPS_CUDA_CHECK(cudaEventCreate(&end));
            CudaBuffer::sync();
            ptx();
            CudaBuffer::sync();

            std::vector<double> ms_ptx;
            for (int i = 0; i < 12; ++i) {
                ms_ptx.push_back(timed_launch(ptx, begin, end));
            }
            NNOPS_CUDA_CHECK(cudaEventDestroy(begin));
            NNOPS_CUDA_CHECK(cudaEventDestroy(end));

            std::sort(ms_ptx.begin(), ms_ptx.end());
            const double p = ms_ptx[ms_ptx.size() / 2];
            const double flops = 2.0 * double(m) * double(n) * double(k);
            const auto geo = matmul_geometry(m, n, k, false, tb);
            print_cuda_row(tb ? "i8 ptx NT" : "i8 ptx NN", geo, p,
                           cuda_gflops(p, flops));
        }
    }
    }
}

/// The hand-written int8 PTX tile against cuBLAS, which reaches the same IMMA
/// instructions through `CUBLAS_COMPUTE_32I`. One caveat travels with the
/// numbers: cuBLAS computes the bare integer product, while the operator's
/// MatMulInteger contract also sweeps the two reduction planes and applies the
/// zero-point compensation per output element -- that extra work is ours and is
/// included.
NNOPS_BENCH(cuda_matmul_i8_cublas) {
    print_cuda_header("CUDA MatMul int8 s8xs8->s32: hand-written PTX vs cuBLAS");

    struct Shape {
        int64_t m, n, k;
        bool tb;
    };
    const Shape shapes[] = {
        // Squares, both B layouts.
        {128, 128, 128, false},    {256, 256, 256, false},
        {512, 512, 512, false},    {1024, 1024, 1024, false},
        {2048, 2048, 2048, false}, {4096, 4096, 4096, false},
        {128, 128, 128, true},     {256, 256, 256, true},
        {512, 512, 512, true},     {1024, 1024, 1024, true},
        {2048, 2048, 2048, true},  {4096, 4096, 4096, true},
        // A fixed output with k growing: the constant cost (epilogue, output
        // write) shows up as a non-linear share.
        {4096, 4096, 512, true},
        {4096, 4096, 1024, true},
        {4096, 4096, 2048, true},
        // Off-square, then the decode shapes, which take the narrow dp4a kernel
        // rather than the tile.
        {512, 1024, 4096, true},
        {16, 4096, 4096, false},
        {16, 4096, 4096, true},
        {1, 4096, 4096, true},
    };

    for (const Shape& sh : shapes) {
        const int64_t m = sh.m, n = sh.n, k = sh.k;
        const bool tb = sh.tb;
        MatMulAttributes attrs;
        attrs.output_dtype = DataType::s32;
        attrs.transpose_b = tb;

        test::XorShift128 rng(17);
        std::vector<int8_t> a(static_cast<size_t>(m * k));
        for (auto& e : a) {
            e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127);
        }
        std::vector<int8_t> b(static_cast<size_t>(k * n));
        for (auto& e : b) {
            e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127);
        }
        QuantParams qa;
        qa.scale = 0.01f;
        qa.zero_point = -5;
        QuantParams qb;
        qb.scale = 0.004f;
        qb.zero_point = 3;

        CudaBuffer da(a.size()), db(b.size());
        CudaBuffer dc(static_cast<size_t>(m * n) * sizeof(int32_t));
        da.upload(a.data(), a.size());
        db.upload(b.data(), b.size());
        dc.zero();

        const int64_t as[] = {m, k};
        const int64_t bs[] = {tb ? n : k, tb ? k : n};
        const int64_t cs[] = {m, n};
        TensorView av(std::span<const int64_t>(as, 2), DataType::s8, da.data(),
                      TensorLayout::Dense, qa);
        TensorView bv(std::span<const int64_t>(bs, 2), DataType::s8, db.data(),
                      TensorLayout::Dense, qb);
        TensorView cv(std::span<const int64_t>(cs, 2), DataType::s32, dc.data());

        const TensorView ins[] = {av, bv};

        cublasHandle_t handle = nullptr;
        NNOPS_CUBLAS_CHECK(cublasCreate(&handle));

        // The layout mapping is what the whole comparison rests on, so it is
        // checked rather than assumed: with both zero points at zero the
        // operator contract collapses to `raw`, which is exactly the bare
        // product cuBLAS is asked for, and the two must agree byte for byte.
        if (m * n <= (int64_t(1) << 20)) {
            QuantParams qa0 = qa;
            qa0.zero_point = 0;
            QuantParams qb0 = qb;
            qb0.zero_point = 0;
            TensorView a0(std::span<const int64_t>(as, 2), DataType::s8,
                          da.data(), TensorLayout::Dense, qa0);
            TensorView b0(std::span<const int64_t>(bs, 2), DataType::s8,
                          db.data(), TensorLayout::Dense, qb0);
            TensorView c0(std::span<const int64_t>(cs, 2), DataType::s32,
                          dc.data());
            CudaBuffer dref(static_cast<size_t>(m * n) * sizeof(int32_t));
            dref.zero();
            const TensorView in0[] = {a0, b0};
            cuda_launch_fn(matmul_call(attrs), c0, in0);
            if (tb) {
                cublas_i8_nt(handle, m, n, k, da.data(), db.data(),
                             dref.data());
            } else {
                cublas_i8_nn(handle, m, n, k, da.data(), db.data(),
                             dref.data());
            }
            std::vector<int32_t> h0(static_cast<size_t>(m * n));
            std::vector<int32_t> h1(static_cast<size_t>(m * n));
            dc.download(h0.data(), h0.size() * sizeof(int32_t));
            dref.download(h1.data(), h1.size() * sizeof(int32_t));
            size_t bad = 0;
            for (size_t i = 0; i < h0.size(); ++i) {
                if (h0[i] != h1[i]) { ++bad; }
            }
            std::printf("    check %s %lldx%lldx%lld: %zu of %zu differ\n",
                        tb ? "NT" : "NN", static_cast<long long>(m),
                        static_cast<long long>(n), static_cast<long long>(k),
                        bad, h0.size());
            dc.zero();
        }

        auto ours = [&] { cuda_launch_fn(matmul_call(attrs), cv, ins); };
        auto theirs = [&] {
            if (tb) {
                cublas_i8_nt(handle, m, n, k, da.data(), db.data(), dc.data());
            } else {
                cublas_i8_nn(handle, m, n, k, da.data(), db.data(), dc.data());
            }
        };

        cudaEvent_t begin = nullptr;
        cudaEvent_t end = nullptr;
        NNOPS_CUDA_CHECK(cudaEventCreate(&begin));
        NNOPS_CUDA_CHECK(cudaEventCreate(&end));
        CudaBuffer::sync();
        ours();
        theirs();
        CudaBuffer::sync();

        std::vector<double> ms_ours, ms_theirs;
        for (int i = 0; i < 12; ++i) {
            if (i % 2 == 0) {
                ms_ours.push_back(timed_launch(ours, begin, end));
                ms_theirs.push_back(timed_launch(theirs, begin, end));
            } else {
                ms_theirs.push_back(timed_launch(theirs, begin, end));
                ms_ours.push_back(timed_launch(ours, begin, end));
            }
        }
        NNOPS_CUDA_CHECK(cudaEventDestroy(begin));
        NNOPS_CUDA_CHECK(cudaEventDestroy(end));
        cublasDestroy(handle);

        std::sort(ms_ours.begin(), ms_ours.end());
        std::sort(ms_theirs.begin(), ms_theirs.end());
        const double o = ms_ours[ms_ours.size() / 2];
        const double t = ms_theirs[ms_theirs.size() / 2];
        const double flops = 2.0 * double(m) * double(n) * double(k);
        const auto geo = matmul_geometry(m, n, k, false, tb);
        // The narrow-m gate sends at most sixteen rows to the dp4a kernel, so the
        // label says which of the two hand-written routes answered.
        const bool narrow = m <= 16 && k >= 256;
        char tag[48];
        std::snprintf(tag, sizeof(tag), "i8 %s %s", narrow ? "dp4a" : "ptx",
                      tb ? "NT" : "NN");
        print_cuda_row(tag, geo, o, cuda_gflops(o, flops));
        char ctag[48];
        std::snprintf(ctag, sizeof(ctag), "i8 cublas %s", tb ? "NT" : "NN");
        print_cuda_row(ctag, geo, t, cuda_gflops(t, flops));
        std::printf("    ratio %s/cublas %.3f\n", narrow ? "dp4a" : "ptx",
                    o / t);
    }
}

/// The same 4096^3 at the automatic tile against cuBLAS, both B layouts, so "is
/// cuBLAS's lead a tiling difference or an instruction-path one" is a
/// measurement, not an argument.
NNOPS_BENCH(cuda_matmul_i8_cublas_tiles) {
    print_cuda_header("CUDA MatMul int8 4096^3: auto tile vs cuBLAS");

    for (bool tb : {true, false}) {
        const int64_t m = 4096, n = 4096, k = 4096;
        MatMulAttributes attrs;
        attrs.output_dtype = DataType::s32;
        attrs.transpose_b = tb;

        test::XorShift128 rng(17);
        std::vector<int8_t> a(static_cast<size_t>(m * k));
        for (auto& e : a) {
            e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127);
        }
        std::vector<int8_t> b(static_cast<size_t>(k * n));
        for (auto& e : b) {
            e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127);
        }
        QuantParams qa;
        qa.scale = 0.01f;
        qa.zero_point = -5;
        QuantParams qb;
        qb.scale = 0.004f;
        qb.zero_point = 3;

        CudaBuffer da(a.size()), db(b.size());
        CudaBuffer dc(static_cast<size_t>(m * n) * sizeof(int32_t));
        da.upload(a.data(), a.size());
        db.upload(b.data(), b.size());
        dc.zero();
        const int64_t as[] = {m, k};
        const int64_t bs[] = {tb ? n : k, tb ? k : n};
        const int64_t cs[] = {m, n};
        TensorView av(std::span<const int64_t>(as, 2), DataType::s8, da.data(),
                      TensorLayout::Dense, qa);
        TensorView bv(std::span<const int64_t>(bs, 2), DataType::s8, db.data(),
                      TensorLayout::Dense, qb);
        TensorView cv(std::span<const int64_t>(cs, 2), DataType::s32, dc.data());
        const TensorView ins[] = {av, bv};
        const double flops = 2.0 * double(m) * double(n) * double(k);
        const auto geo = matmul_geometry(m, n, k, false, tb);

        cublasHandle_t handle = nullptr;
        NNOPS_CUBLAS_CHECK(cublasCreate(&handle));
        const double cm = cuda_median_ms([&] {
            if (tb) {
                cublas_i8_nt(handle, m, n, k, da.data(), db.data(), dc.data());
            } else {
                cublas_i8_nn(handle, m, n, k, da.data(), db.data(), dc.data());
            }
        });
        cublasDestroy(handle);
        print_cuda_row(tb ? "i8 cublas NT" : "i8 cublas NN", geo, cm,
                       cuda_gflops(cm, flops));

        const double ms = cuda_median_ms([&] { cuda_launch_fn(matmul_call(attrs), cv, ins); });
        print_cuda_row(tb ? "i8 auto NT" : "i8 auto NN", geo, ms,
                       cuda_gflops(ms, flops));
        std::printf("    ratio auto/cublas %.3f\n", ms / cm);
    }
}

/// cuBLAS's own f16-accumulate encoding against its f32-accumulate one: the
/// practical ceiling a tuned library reaches on this card, for the same
/// products the hand-written kernel runs. `CUBLAS_COMPUTE_16F` is the
/// f16-accumulate mode; its scalars are halves, not floats.
NNOPS_BENCH(cuda_matmul_cublas16) {
    print_cuda_header("CUDA MatMul f16: cuBLAS f16 accumulate vs f32 accumulate");
    struct Sh { int64_t m, n, k; const char* name; };
    const Sh shapes[] = {
        {4096, 4096, 4096, "square 4096"}, {2048, 2048, 2048, "square 2048"},
        {1024, 1024, 1024, "square 1024"}, {1370, 3072, 768, "vitb fc1"},
        {1370, 768, 3072, "vitb fc2"},     {197, 3072, 768, "vit fc1"},
        {16440, 1370, 64, "vitb qk"},      {3136, 384, 96, "swin s1 fc1"},
    };
    for (const Sh& s : shapes) {
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16, false, 17,
                                         -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{s.n, s.k}, DataType::f16, false, 29,
                                         -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        cublasHandle_t h = nullptr;
        NNOPS_CUBLAS_CHECK(cublasCreate(&h));
        const int ni = int(s.n), mi = int(s.m), ki = int(s.k);
        const float fone = 1.0f, fzero = 0.0f;
        const __half hone = __float2half(1.0f), hzero = __float2half(0.0f);
        const double ms32 = cuda_median_ms([&] {
            NNOPS_CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, ni, mi, ki, &fone,
                                            db.buf.data(), CUDA_R_16F, ki, da.buf.data(),
                                            CUDA_R_16F, ki, &fzero, dc.buf.data(), CUDA_R_16F,
                                            ni, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        });
        const double ms16 = cuda_median_ms([&] {
            NNOPS_CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, ni, mi, ki, &hone,
                                            db.buf.data(), CUDA_R_16F, ki, da.buf.data(),
                                            CUDA_R_16F, ki, &hzero, dc.buf.data(), CUDA_R_16F,
                                            ni, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        });
        cublasDestroy(h);
        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
        std::printf("  %-12s %6lldx%5lldx%5lld | f32acc %7.4f ms %6.1f TFLOPS |"
                    " f16acc %7.4f ms %6.1f TFLOPS (%4.2fx)\n",
                    s.name, (long long)s.m, (long long)s.n, (long long)s.k, ms32,
                    cuda_gflops(ms32, flops) / 1000.0, ms16,
                    cuda_gflops(ms16, flops) / 1000.0, ms32 / ms16);
    }
}

/// cuBLAS's own f16-accumulate product: the same `mma...f16.f16.f16.f16`
/// opcode the engine runs. The other comparisons in this file hand cuBLAS f32
/// accumulation, which is twice as slow on GA10x and flatters us; this one is
/// the apples-to-apples arm.
void cublas_dense16(cublasHandle_t h, int64_t m, int64_t n, int64_t k, bool tb,
                    const void* a, const void* b, void* c)
{
    const int ni = int(n), mi = int(m), ki = int(k);
    const __half one = __float2half(1.0f), zero = __float2half(0.0f);
    if (tb) {
        NNOPS_CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, ni, mi, ki, &one, b,
                                        CUDA_R_16F, ki, a, CUDA_R_16F, ki, &zero, c,
                                        CUDA_R_16F, ni, CUBLAS_COMPUTE_16F,
                                        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // Both operands row-major: as column-major views they are B(N,K) and
        // A(K,M), and C^T = B*A^T is a plain NN product at (m,n) = (n,m).
        NNOPS_CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, ni, mi, ki, &one, b,
                                        CUDA_R_16F, ni, a, CUDA_R_16F, ki, &zero, c,
                                        CUDA_R_16F, ni, CUBLAS_COMPUTE_16F,
                                        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

/// The f32-accumulate twin of the call above: same layouts, float scalars.
void cublas_dense32(cublasHandle_t h, int64_t m, int64_t n, int64_t k, bool tb,
                    const void* a, const void* b, void* c)
{
    const int ni = int(n), mi = int(m), ki = int(k);
    const float one = 1.0f, zero = 0.0f;
    if (tb) {
        NNOPS_CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, ni, mi, ki, &one, b,
                                        CUDA_R_16F, ki, a, CUDA_R_16F, ki, &zero, c,
                                        CUDA_R_16F, ni, CUBLAS_COMPUTE_32F,
                                        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        NNOPS_CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, ni, mi, ki, &one, b,
                                        CUDA_R_16F, ni, a, CUDA_R_16F, ki, &zero, c,
                                        CUDA_R_16F, ni, CUBLAS_COMPUTE_32F,
                                        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

/// Three arms, one product, all on the same f16 inputs and all rounded to f16
/// on the way out: the engine's f16 running sum, cuBLAS with
/// `CUBLAS_COMPUTE_16F`, and cuBLAS with `CUBLAS_COMPUTE_32F`. `16 vs 32` is
/// cuBLAS's own f16-accumulate error, `ours vs 32` is ours, and `ours vs 16`
/// shows whether the two f16 kernels agree with each other as closely as each
/// agrees with the f32 sum.
NNOPS_BENCH(cuda_matmul_f16_acc_vs_cublas) {
    print_cuda_header("CUDA MatMul f16: accumulate error, ours vs cuBLAS 16F vs 32F");
    struct Sh { int64_t m, n, k; bool tb; const char* name; };
    const Sh shapes[] = {
        {1024, 1024, 1024, true, "1024^3 TN"}, {2048, 2048, 2048, true, "2048^3 TN"},
        {4096, 4096, 4096, true, "4096^3 TN"}, {1370, 3072, 768, false, "vitb fc1"},
        {1370, 768, 3072, false, "vitb fc2"},  {197, 3072, 768, false, "vit fc1"},
        {1370, 1152, 384, false, "vits qkv"},  {3136, 384, 96, false, "swin s1 fc1"},
    };
    for (const Sh& s : shapes) {
        MatMulAttributes attrs;
        attrs.transpose_b = s.tb;
        const std::vector<int64_t> bs =
            s.tb ? std::vector<int64_t>{s.n, s.k} : std::vector<int64_t>{s.k, s.n};
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16, false,
                                         17, -1.0f, 1.0f);
        HostTensor hb = make_host_random(bs, DataType::f16, false, 29, -1.0f, 1.0f);
        HostTensor ho = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        HostTensor h16 = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        HostTensor h32 = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor d_o = to_device(ho);
        DeviceTensor d_16 = to_device(h16);
        DeviceTensor d_32 = to_device(h32);
        const TensorView ins[] = {da.view, db.view};
        TensorView out = d_o.view;
        cuda_launch_fn(matmul_call(attrs), out, ins);
        cublasHandle_t h = nullptr;
        NNOPS_CUBLAS_CHECK(cublasCreate(&h));
        cublas_dense16(h, s.m, s.n, s.k, s.tb, da.view.ptr<void>(), db.view.ptr<void>(),
                       d_16.view.ptr<void>());
        cublas_dense32(h, s.m, s.n, s.k, s.tb, da.view.ptr<void>(), db.view.ptr<void>(),
                       d_32.view.ptr<void>());
        cublasDestroy(h);
        from_device(d_o, ho);
        from_device(d_16, h16);
        from_device(d_32, h32);
        double e_o32 = 0, e_16_32 = 0, e_o16 = 0, max_ref = 0;
        for (int64_t r = 0; r < s.m; ++r) {
            const auto* po = reinterpret_cast<const std::byte*>(ho.bytes.data() + r * ho.view.pitch());
            const auto* p16 = reinterpret_cast<const std::byte*>(h16.bytes.data() + r * h16.view.pitch());
            const auto* p32 = reinterpret_cast<const std::byte*>(h32.bytes.data() + r * h32.view.pitch());
            auto fo = to_floats(po, DataType::f16, static_cast<size_t>(s.n));
            auto f16 = to_floats(p16, DataType::f16, static_cast<size_t>(s.n));
            auto f32 = to_floats(p32, DataType::f16, static_cast<size_t>(s.n));
            for (int64_t c = 0; c < s.n; ++c) {
                e_o32 = std::max(e_o32, std::abs(double(fo[c]) - double(f32[c])));
                e_16_32 = std::max(e_16_32, std::abs(double(f16[c]) - double(f32[c])));
                e_o16 = std::max(e_o16, std::abs(double(fo[c]) - double(f16[c])));
                max_ref = std::max(max_ref, std::abs(double(f32[c])));
            }
        }
        std::printf("  %-12s %6lldx%5lldx%5lld | ours-32 %8.5f | cb16-32 %8.5f |"
                    " ours-cb16 %8.5f | max|ref| %7.1f\n",
                    s.name, (long long)s.m, (long long)s.n, (long long)s.k, e_o32, e_16_32,
                    e_o16, max_ref);
        std::fflush(stdout);
    }
}

/// Accuracy and throughput on the same products, in one process: ours at its
/// automatic route, ours with the k-fold at 1024, cuBLAS 16F and cuBLAS 32F.
/// The errors are max |value - cuBLAS 32F| over the whole product (the same
/// reference the chunk bench uses); the throughput is the median GFLOPS of the
/// four arms measured round-robin, so the clock drifts together.
NNOPS_BENCH(cuda_matmul_f16_vs_cublas_full) {
    print_cuda_header("CUDA MatMul f16: accuracy and GFLOPS vs cuBLAS 16F / 32F");
    struct Sh { int64_t m, n, k; bool tb; const char* name; };
    const Sh shapes[] = {
        {1024, 1024, 1024, true, "1024^3 TN"}, {2048, 2048, 2048, true, "2048^3 TN"},
        {4096, 4096, 4096, true, "4096^3 TN"}, {2048, 2048, 2048, false, "2048^3 NN"},
        {1370, 3072, 768, false, "vitb fc1"},  {1370, 768, 3072, false, "vitb fc2"},
        {256, 768, 3072, false, "256x768x3072"}, {256, 3072, 768, false, "256x3072x768"},
        {197, 768, 3072, false, "vit fc2"},    {197, 3072, 768, false, "vit fc1"},
        {1370, 1152, 384, false, "vits qkv"},  {3136, 384, 96, false, "swin s1 fc1"},
    };
    for (const Sh& s : shapes) {
        MatMulAttributes attrs;
        attrs.transpose_b = s.tb;
        const std::vector<int64_t> bs =
            s.tb ? std::vector<int64_t>{s.n, s.k} : std::vector<int64_t>{s.k, s.n};
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16, false,
                                         17, -1.0f, 1.0f);
        HostTensor hb = make_host_random(bs, DataType::f16, false, 29, -1.0f, 1.0f);
        HostTensor h_o = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        HostTensor h_c = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        HostTensor h_16 = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        HostTensor h_32 = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor d_o = to_device(h_o);
        DeviceTensor d_c = to_device(h_c);
        DeviceTensor d_16 = to_device(h_16);
        DeviceTensor d_32 = to_device(h_32);
        const TensorView ins[] = {da.view, db.view};
        TensorView out_o = d_o.view, out_c = d_c.view;
        cublasHandle_t h = nullptr;
        NNOPS_CUBLAS_CHECK(cublasCreate(&h));
        const auto arm_o = [&] {
            nnops::detail::cuda_f16_chunk.store(-1);
            cuda_launch_fn(matmul_call(attrs), out_o, ins);
        };
        const auto arm_c = [&] {
            nnops::detail::cuda_f16_chunk.store(1024);
            cuda_launch_fn(matmul_call(attrs), out_c, ins);
        };
        const auto arm_16 = [&] {
            cublas_dense16(h, s.m, s.n, s.k, s.tb, da.view.ptr<void>(), db.view.ptr<void>(),
                           d_16.view.ptr<void>());
        };
        const auto arm_32 = [&] {
            cublas_dense32(h, s.m, s.n, s.k, s.tb, da.view.ptr<void>(), db.view.ptr<void>(),
                           d_32.view.ptr<void>());
        };
        const auto measure = [&](int i) {
            switch (i) {
            case 0: return cuda_median_ms(arm_o, 2, 7);
            case 1: return cuda_median_ms(arm_c, 2, 7);
            case 2: return cuda_median_ms(arm_16, 2, 7);
            default: return cuda_median_ms(arm_32, 2, 7);
            }
        };
        double best[4] = {1e30, 1e30, 1e30, 1e30};
        for (int rep = 0; rep < 4; ++rep) {
            for (int j = 0; j < 4; ++j) {
                const int i = (j + rep) & 3;
                best[i] = std::min(best[i], measure(i));
            }
        }
        arm_o();
        arm_c();
        arm_16();
        arm_32();
        cublasDestroy(h);
        nnops::detail::cuda_f16_chunk.store(-1);
        from_device(d_o, h_o);
        from_device(d_c, h_c);
        from_device(d_16, h_16);
        from_device(d_32, h_32);
        const auto err_vs = [&](const HostTensor& hv) {
            double e = 0.0;
            for (int64_t r = 0; r < s.m; ++r) {
                const auto* pv = reinterpret_cast<const std::byte*>(hv.bytes.data() +
                                                                    r * hv.view.pitch());
                const auto* pw = reinterpret_cast<const std::byte*>(h_32.bytes.data() +
                                                                    r * h_32.view.pitch());
                auto fv = to_floats(pv, DataType::f16, static_cast<size_t>(s.n));
                auto fw = to_floats(pw, DataType::f16, static_cast<size_t>(s.n));
                for (int64_t c = 0; c < s.n; ++c) {
                    e = std::max(e, std::abs(double(fv[static_cast<size_t>(c)]) -
                                             double(fw[static_cast<size_t>(c)])));
                }
            }
            return e;
        };
        double max_ref = 0.0;
        for (int64_t r = 0; r < s.m; ++r) {
            const auto* pw = reinterpret_cast<const std::byte*>(h_32.bytes.data() +
                                                                r * h_32.view.pitch());
            auto fw = to_floats(pw, DataType::f16, static_cast<size_t>(s.n));
            for (int64_t c = 0; c < s.n; ++c) {
                max_ref = std::max(max_ref, std::abs(double(fw[static_cast<size_t>(c)])));
            }
        }
        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
        const double g_o = cuda_gflops(best[0], flops);
        const double g_c = cuda_gflops(best[1], flops);
        const double g_16 = cuda_gflops(best[2], flops);
        const double g_32 = cuda_gflops(best[3], flops);
        std::printf("  %-12s %5lldx%5lldx%5lld | ours %8.0f GF e %7.4f | c1024 %8.0f GF"
                    " e %7.4f | cb16 %8.0f GF e %7.4f | cb32 %8.0f GF | ref %6.1f |"
                    " %4.2fx\n",
                    s.name, (long long)s.m, (long long)s.n, (long long)s.k, g_o,
                    err_vs(h_o), g_c, err_vs(h_c), g_16, err_vs(h_16), g_32, max_ref,
                    g_o / std::max(g_16, 1e-9));
        std::fflush(stdout);
    }
}

/// Every shape the f16 matmul benches pose, ours (auto tile) against cuBLAS's
/// f16-accumulate kernel, interleaved in one process so the clock drifts
/// together. Ratio > 1 means the engine is faster.
NNOPS_BENCH(cuda_matmul_f16_vs_cublas16) {
    print_cuda_header("CUDA MatMul f16: every bench shape vs cuBLAS f16 accumulate");
    struct Sh { int64_t m, n, k; bool tb; const char* name; };
    const Sh shapes[] = {
        {128, 128, 128, false, "128^3"},
        {256, 256, 256, false, "256^3"},
        {512, 512, 512, false, "512^3"},
        {1024, 1024, 1024, false, "1024^3"},
        {2048, 2048, 2048, false, "2048^3"},
        {4096, 4096, 4096, false, "4096^3"},
        {1024, 1024, 1024, true, "1024^3 TN"},
        {2048, 2048, 2048, true, "2048^3 TN"},
        {4096, 4096, 4096, true, "4096^3 TN"},
        {16, 4096, 4096, false, "16x4096x4096"},
        {512, 1024, 4096, false, "512x1024x4096"},
        {197, 2304, 768, false, "vit qkv"},
        {197, 768, 3072, false, "vit fc2"},
        {197, 768, 768, true, "vit out_proj"},
        {197, 3072, 768, false, "vit fc1"},
        {2364, 197, 64, false, "vit qk"},
        {2364, 64, 197, false, "vit av"},
        {1370, 1536, 384, false, "vits fc1"},
        {1370, 384, 1536, false, "vits fc2"},
        {1370, 1152, 384, false, "vits qkv"},
        {1370, 384, 384, true, "vits proj"},
        {8220, 1370, 64, false, "vits qk"},
        {8220, 64, 1370, false, "vits av"},
        {1370, 3072, 768, false, "vitb fc1"},
        {1370, 768, 3072, false, "vitb fc2"},
        {1370, 2304, 768, false, "vitb qkv"},
        {16440, 1370, 64, false, "vitb qk"},
        {16440, 64, 1370, false, "vitb av"},
        {196, 1536, 384, false, "swin fc1"},
        {196, 384, 1536, false, "swin fc2"},
        {196, 1152, 384, false, "swin qkv"},
        {2352, 49, 32, false, "swin attn"},
        {2352, 32, 49, false, "swin av"},
        {3136, 384, 96, false, "swin s1 fc1"},
        {3136, 96, 384, false, "swin s1 fc2"},
        {784, 768, 192, false, "cnx fc1"},
        {784, 192, 768, false, "cnx fc2"},
        {49, 3072, 768, false, "cnx cls fc1"},
        {49, 768, 3072, false, "cnx cls fc2"},
        {1, 1280, 1280, true, "mbv2 head"},
        {1, 1024, 1024, true, "mbv3 head"},
        {1, 512, 512, true, "resnet head"},
        {8, 128, 128, false, "linear"},
    };
    for (const Sh& s : shapes) {
        MatMulAttributes attrs;
        attrs.transpose_b = s.tb;
        const std::vector<int64_t> bs =
            s.tb ? std::vector<int64_t>{s.n, s.k} : std::vector<int64_t>{s.k, s.n};
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16, false,
                                         17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(bs, DataType::f16, false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        const TensorView ins[] = {da.view, db.view};
        TensorView out = dc.view;
        const auto ours = [&] { cuda_launch_fn(matmul_call(attrs), out, ins); };
        cublasHandle_t h = nullptr;
        NNOPS_CUBLAS_CHECK(cublasCreate(&h));
        const auto theirs = [&] {
            cublas_dense16(h, s.m, s.n, s.k, s.tb, da.view.ptr<void>(),
                           db.view.ptr<void>(), dc.view.ptr<void>());
        };
        double best_o = 1e30, best_c = 1e30;
        for (int rep = 0; rep < 4; ++rep) {
            if (rep & 1) {
                best_c = std::min(best_c, cuda_median_ms(theirs, 2, 7));
                best_o = std::min(best_o, cuda_median_ms(ours, 2, 7));
            } else {
                best_o = std::min(best_o, cuda_median_ms(ours, 2, 7));
                best_c = std::min(best_c, cuda_median_ms(theirs, 2, 7));
            }
        }
        // Accuracy: both arms against a 32F-accumulate reference on the same
        // inputs. The running half sum is what CUBLAS_COMPUTE_16F does too, so
        // the pair of errors is what says whether an f16-accumulate gap is ours
        // or the format's.
        const std::vector<int64_t> os = {s.m, s.n};
        HostTensor h_ref = make_host_zeroed(os, DataType::f16, false);
        HostTensor h_o2 = make_host_zeroed(os, DataType::f16, false);
        HostTensor h_c2 = make_host_zeroed(os, DataType::f16, false);
        DeviceTensor d_ref = to_device(h_ref);
        DeviceTensor d_o2 = to_device(h_o2);
        DeviceTensor d_c2 = to_device(h_c2);
        cuda_launch_fn(matmul_call(attrs), d_o2.view, ins);
        cublas_dense16(h, s.m, s.n, s.k, s.tb, da.view.ptr<void>(), db.view.ptr<void>(),
                       d_c2.view.ptr<void>());
        cublas_dense32(h, s.m, s.n, s.k, s.tb, da.view.ptr<void>(), db.view.ptr<void>(),
                       d_ref.view.ptr<void>());
        from_device(d_ref, h_ref);
        from_device(d_o2, h_o2);
        from_device(d_c2, h_c2);
        const auto err_vs_ref = [&](const HostTensor& hv) {
            double e = 0.0;
            for (int64_t r = 0; r < s.m; ++r) {
                const auto* pv = reinterpret_cast<const std::byte*>(hv.bytes.data() +
                                                                    r * hv.view.pitch());
                const auto* pw = reinterpret_cast<const std::byte*>(h_ref.bytes.data() +
                                                                    r * h_ref.view.pitch());
                auto fv = to_floats(pv, DataType::f16, static_cast<size_t>(s.n));
                auto fw = to_floats(pw, DataType::f16, static_cast<size_t>(s.n));
                for (int64_t c = 0; c < s.n; ++c) {
                    e = std::max(e, std::abs(double(fv[static_cast<size_t>(c)]) -
                                             double(fw[static_cast<size_t>(c)])));
                }
            }
            return e;
        };
        double peak = 0.0;
        for (int64_t r = 0; r < s.m; ++r) {
            const auto* pw = reinterpret_cast<const std::byte*>(h_ref.bytes.data() +
                                                                r * h_ref.view.pitch());
            auto fw = to_floats(pw, DataType::f16, static_cast<size_t>(s.n));
            for (int64_t c = 0; c < s.n; ++c) {
                peak = std::max(peak, std::abs(double(fw[static_cast<size_t>(c)])));
            }
        }
        cublasDestroy(h);
        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
        const double ot = cuda_gflops(best_o, flops) / 1000.0;
        const double ct = cuda_gflops(best_c, flops) / 1000.0;
        std::printf("  %-14s %6lldx%5lldx%5lld%s | ours %8.4f ms %6.1f TF |"
                    " cublas %8.4f ms %6.1f TF | %5.2fx | e %7.4f / %7.4f (pk %5.2f)%s\n",
                    s.name, (long long)s.m, (long long)s.n, (long long)s.k,
                    s.tb ? " tb" : "  ", best_o, ot, best_c, ct, ot / ct,
                    err_vs_ref(h_o2), err_vs_ref(h_c2), peak,
                    ot + 0.05 < ct ? "  <-- BEHIND" : "");
        std::fflush(stdout);
    }
}

/// The fixed cost of a tile: at a fixed grid, GFLOPS against K splits a block's
/// time into a k-loop slope and a constant -- the prologue, the epilogue and
/// any fold. The arms are the automatic route and one whole-reduction sum. The
/// last pair runs several launches between one pair of events, which is what
/// says how much of the constant is the launch itself.
NNOPS_BENCH(cuda_matmul_f16_k_ramp) {
    print_cuda_header("CUDA MatMul f16 at a fixed grid: K ramp");
    for (int64_t side : {512, 1024, 2048}) {
        for (int64_t k : {384, 512, 768, 1024, 1536, 2048, 3072, 4096}) {
            for (int arm = 0; arm < 2; ++arm) {
                nnops::detail::cuda_f16_chunk.store(arm == 0 ? -1 : 0);
                run_dense(side, side, k, DataType::f16, false, false, Epilogue{}, false,
                          arm == 0 ? "f16 auto " : "f16 whole");
            }
        }
    }
    nnops::detail::cuda_f16_chunk.store(-1);
    for (int inner : {1, 8}) {
        run_dense(1024, 1024, 1024, DataType::f16, false, false, Epilogue{}, false,
                  inner == 1 ? "f16 1024^3" : "f16 1024^3 x8", inner);
        run_dense(2048, 2048, 2048, DataType::f16, false, false, Epilogue{}, false,
                  inner == 1 ? "f16 2048^3" : "f16 2048^3 x8", inner);
    }
}

/// The f16-accumulate error against an f32-accumulate reference on the same
/// f16 inputs. The running half sum is what `CUBLAS_COMPUTE_16F` and LeetCUDA's
/// hgemm both do; this prices the rounding the CPU oracle would otherwise hide
/// behind the K-scaled tolerance, and shows what `cuda_f16_chunk` buys.
NNOPS_BENCH(cuda_matmul_f16_acc_error) {
    print_cuda_header("CUDA MatMul f16: running-half-sum error vs f32 accumulate");
    struct Sh { int64_t m, n, k; bool tb; const char* name; };
    const Sh shapes[] = {
        {1024, 1024, 1024, true, "square 1024"}, {2048, 2048, 2048, true, "square 2048"},
        {4096, 4096, 4096, true, "square 4096"}, {1370, 3072, 768, false, "vitb fc1"},
        {1370, 768, 3072, false, "vitb fc2"},    {197, 3072, 768, false, "vit fc1"},
        {2057, 4103, 4096, true, "ragged TN"},   {2057, 4103, 4096, false, "ragged NN"},
    };
    for (const Sh& s : shapes) {
        MatMulAttributes attrs;
        attrs.transpose_b = s.tb;
        const std::vector<int64_t> bs =
            s.tb ? std::vector<int64_t>{s.n, s.k} : std::vector<int64_t>{s.k, s.n};
        HostTensor ha =
            make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16, false, 17, -1.0f, 1.0f);
        HostTensor hb = make_host_random(bs, DataType::f16, false, 29, -1.0f, 1.0f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        HostTensor hr = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        DeviceTensor dr = to_device(hr);
        // The reference: the same f16 products, summed in f32, through the TN
        // form (B as [N,K]) every comparison in this file uses.
        HostTensor hbt = make_host_zeroed(std::vector<int64_t>{s.n, s.k}, DataType::f16, false);
        const std::ptrdiff_t bp = hb.view.pitch(), bt = hbt.view.pitch();
        for (int64_t kk = 0; kk < s.k; ++kk) {
            for (int64_t nn = 0; nn < s.n; ++nn) {
                const int64_t src_off = s.tb ? nn * bp + kk * 2 : kk * bp + nn * 2;
                *reinterpret_cast<uint16_t*>(hbt.bytes.data() + nn * bt + kk * 2) =
                    *reinterpret_cast<const uint16_t*>(hb.bytes.data() + src_off);
            }
        }
        DeviceTensor dbt = to_device(hbt);
        cublasHandle_t h = nullptr;
        NNOPS_CUBLAS_CHECK(cublasCreate(&h));
        const int ni = int(s.n), mi = int(s.m), ki = int(s.k);
        const float fone = 1.0f, fzero = 0.0f;
        NNOPS_CUBLAS_CHECK(cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N, ni, mi, ki, &fone, dbt.buf.data(), CUDA_R_16F, ki,
            da.buf.data(), CUDA_R_16F, ki, &fzero, dr.buf.data(), CUDA_R_16F, ni,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        cublasDestroy(h);
        from_device(dr, hr);

        const TensorView ins[] = {da.view, db.view};
        TensorView out = dc.view;
        const auto launch = [&] { cuda_launch_fn(matmul_call(attrs), out, ins); };
        std::printf("  %-12s %6lldx%5lldx%5lld |", s.name, (long long)s.m, (long long)s.n,
                    (long long)s.k);
        // The last arm is the forced split: the f32-plane path on the
        // pipelined rows has no other accuracy check.
        // The half-reduction arm is the candidate automatic default: one flush
        // at K/2 is the cheapest cut that shortens every chain by half.
        // The first arm is what a caller gets with no knob set at all.
        const int arms[][2] = {{-1, -1}, {0, -1}, {int(s.k / 2), -1}, {512, -1}, {1024, -1},
                               {0, 2}, {0, 4}};
        constexpr int kArms = int(sizeof(arms) / sizeof(arms[0]));
        double best[kArms];
        double errs[kArms];
        double refs[kArms];
        // Errors once, then timing rounds with the arm order alternating: a
        // fold changes the instantiation, and whichever arm runs first in a
        // shape reads a colder clock than the rest.
        for (int a = 0; a < kArms; ++a) {
            best[a] = 1e18;
            nnops::detail::cuda_f16_chunk.store(arms[a][0]);
            nnops::detail::cuda_splitk.store(arms[a][1]);
            launch();
            from_device(dc, hc);
            double max_err = 0.0, max_ref = 0.0;
            for (int64_t r = 0; r < s.m; ++r) {
                const std::byte* gp = hc.bytes.data() + static_cast<size_t>(r * hc.view.pitch());
                const std::byte* wp = hr.bytes.data() + static_cast<size_t>(r * hr.view.pitch());
                auto gf = to_floats(gp, DataType::f16, static_cast<size_t>(s.n));
                auto wf = to_floats(wp, DataType::f16, static_cast<size_t>(s.n));
                for (int64_t c = 0; c < s.n; ++c) {
                    const double d = std::abs(double(gf[static_cast<size_t>(c)]) -
                                              double(wf[static_cast<size_t>(c)]));
                    max_err = std::max(max_err, d);
                    max_ref = std::max(max_ref, std::abs(double(wf[static_cast<size_t>(c)])));
                }
            }
            errs[a] = max_err;
            refs[a] = max_ref;
        }
        for (int round = 0; round < 3; ++round) {
            for (int i = 0; i < kArms; ++i) {
                const int a = (round & 1) != 0 ? kArms - 1 - i : i;
                nnops::detail::cuda_f16_chunk.store(arms[a][0]);
                nnops::detail::cuda_splitk.store(arms[a][1]);
                const double ms = cuda_median_ms(launch, 1, 5);
                best[a] = std::min(best[a], ms);
            }
        }
        for (int a = 0; a < kArms; ++a) {
            char tag[16];
            if (arms[a][1] > 0) {
                std::snprintf(tag, sizeof(tag), "spl%-2d", arms[a][1]);
            } else {
                std::snprintf(tag, sizeof(tag), "     ");
            }
            if (arms[a][0] < 0) {
                std::snprintf(tag, sizeof(tag), "auto ");
            }
            std::printf("  chunk %-4d %s max|err| %8.5f (%5.3f%% of %7.2f) %7.3f ms",
                        arms[a][0], tag, errs[a], 100.0 * errs[a] / std::max(refs[a], 1e-30),
                        refs[a], best[a]);
        }
        nnops::detail::cuda_f16_chunk.store(-1);
        nnops::detail::cuda_splitk.store(-1);
        std::printf("\n");
    }
}

/// One wide-grid product with an explicit tile, for a counter profile: the
/// runner's substring filter selects it and ncu takes a single launch. The tile
/// index is the sweep's, so the same binary profiles whichever arm won.
NNOPS_BENCH(cuda_matmul_probe) {
    const int64_t m = 4096, n = 4096, k = 4096;
    HostTensor ha = make_host_random(std::vector<int64_t>{m, k}, DataType::f16, false, 17, -0.5f,
                                     0.5f);
    HostTensor hb = make_host_random(std::vector<int64_t>{n, k}, DataType::f16, false, 29, -0.5f,
                                     0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{m, n}, DataType::f16, false);
    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);
    nnops::backend::cuda::F16Call call;
    call.a = da.view.ptr<void>();
    call.b = db.view.ptr<void>();
    call.c = dc.view.ptr<void>();
    call.m = int(m);
    call.n = int(n);
    call.k = int(k);
    call.lda = k;
    call.ldb = k;
    call.ldc = n;
    call.trans_b = true;
    call.tile = 2;
    for (int i = 0; i < 5; ++i) {
        nnops::backend::cuda::f16_dense_call(call, nullptr);
    }
    cudaDeviceSynchronize();
    std::printf("probe: 4096^3 TN, deep tile, 5 launches\n");
}

/// One launch each of the two shapes where cuBLAS beats the tile menu on both
/// axes, for a counter profile: vits fc1 is the shallow-K (K=384) case and
/// vitb fc2 the medium one. The runner's substring filter selects the row, so
/// ncu takes exactly one kernel launch.
NNOPS_BENCH(cuda_matmul_probe_weak) {
    const int64_t m = 1370, n = 1536, k = 384;
    HostTensor ha = make_host_random(std::vector<int64_t>{m, k}, DataType::f16, false, 17, -0.5f,
                                     0.5f);
    HostTensor hb = make_host_random(std::vector<int64_t>{k, n}, DataType::f16, false, 29, -0.5f,
                                     0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{m, n}, DataType::f16, false);
    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);
    nnops::backend::cuda::F16Call call;
    call.a = da.view.ptr<void>();
    call.b = db.view.ptr<void>();
    call.c = dc.view.ptr<void>();
    call.m = int(m);
    call.n = int(n);
    call.k = int(k);
    call.lda = k;
    call.ldb = n;
    call.ldc = n;
    call.trans_b = false;
    call.tile = -1;
    nnops::backend::cuda::f16_dense_call(call, nullptr);
    cudaDeviceSynchronize();
    std::printf("probe: vits fc1 1370x1536x384 NN, one launch\n");
}

NNOPS_BENCH(cuda_matmul_probe_vitb) {
    const int64_t m = 1370, n = 768, k = 3072;
    HostTensor ha = make_host_random(std::vector<int64_t>{m, k}, DataType::f16, false, 17, -0.5f,
                                     0.5f);
    HostTensor hb = make_host_random(std::vector<int64_t>{k, n}, DataType::f16, false, 29, -0.5f,
                                     0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{m, n}, DataType::f16, false);
    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);
    nnops::backend::cuda::F16Call call;
    call.a = da.view.ptr<void>();
    call.b = db.view.ptr<void>();
    call.c = dc.view.ptr<void>();
    call.m = int(m);
    call.n = int(n);
    call.k = int(k);
    call.lda = k;
    call.ldb = n;
    call.ldc = n;
    call.trans_b = false;
    call.tile = -1;
    nnops::backend::cuda::f16_dense_call(call, nullptr);
    cudaDeviceSynchronize();
    std::printf("probe: vitb fc2 1370x768x3072 NN, one launch\n");
}

/// cuBLAS 16F on the two shapes where it beats the tile menu worst, for a
/// counter profile: its launch configuration is the answer the menu is missing.
NNOPS_BENCH(cuda_matmul_probe_cublas) {
    struct Sh { int64_t m, n, k; const char* name; };
    const Sh shapes[] = {{197, 768, 3072, "vit fc2"}, {1370, 768, 3072, "vitb fc2"}};
    for (const Sh& s : shapes) {
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16, false,
                                         17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{s.k, s.n}, DataType::f16, false,
                                         29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        cublasHandle_t h = nullptr;
        NNOPS_CUBLAS_CHECK(cublasCreate(&h));
        const auto arm = [&] {
            cublas_dense16(h, s.m, s.n, s.k, false, da.view.ptr<void>(), db.view.ptr<void>(),
                           dc.view.ptr<void>());
        };
        arm();
        cudaDeviceSynchronize();
        cublasDestroy(h);
        std::printf("probe: cuBLAS 16F %s %lldx%lldx%lld\n", s.name, (long long)s.m,
                    (long long)s.n, (long long)s.k);
    }
}

/// One production launch of this engine on 197x768x3072, so a counter profile
/// of it sits next to cuBLAS's `256x64` kernel on the same product: the auto
/// rule's tile and its split, nothing timed. The split path launches the
/// reduction pass too, which is the second kernel the profiler sees.
NNOPS_BENCH(cuda_matmul_probe_vitfc2) {
    const int64_t m = 197, n = 768, k = 3072;
    HostTensor ha =
        make_host_random(std::vector<int64_t>{m, k}, DataType::f16, false, 17, -0.5f, 0.5f);
    HostTensor hb =
        make_host_random(std::vector<int64_t>{k, n}, DataType::f16, false, 29, -0.5f, 0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{m, n}, DataType::f16, false);
    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);
    nnops::backend::cuda::F16Call call;
    call.a = da.view.ptr<void>();
    call.b = db.view.ptr<void>();
    call.c = dc.view.ptr<void>();
    call.m = int(m);
    call.n = int(n);
    call.k = int(k);
    call.lda = k;
    call.ldb = n;
    call.ldc = n;
    call.trans_b = false;
    call.tile = -1;
    nnops::backend::cuda::f16_dense_call(call, nullptr, true);
    cudaDeviceSynchronize();
    std::printf("probe: ours f16 197x768x3072 (auto route)\n");
}

/// The chunk knob on the shapes that matter: 0 keeps one f16 sum over the
/// whole reduction (no global plane), the rest flush every N k elements.
NNOPS_BENCH(cuda_matmul_chunk) {
    print_cuda_header("CUDA MatMul f16: the chunk size on big and model shapes");
    struct Sh { int64_t m, n, k; bool tb; const char* name; };
    const Sh shapes[] = {{4096, 4096, 4096, true, "square 4096"},
                         {2048, 2048, 2048, true, "square 2048"},
                         {1370, 3072, 768, false, "vitb fc1"},
                         {197, 3072, 768, false, "vit fc1"}};
    for (const Sh& s : shapes) {
        MatMulAttributes attrs;
        attrs.transpose_b = s.tb;
        const std::vector<int64_t> bs = s.tb ? std::vector<int64_t>{s.n, s.k}
                                             : std::vector<int64_t>{s.k, s.n};
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16, false, 17,
                                         -0.5f, 0.5f);
        HostTensor hb = make_host_random(bs, DataType::f16, false, 29, -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        const TensorView ins[] = {da.view, db.view};
        TensorView out = dc.view;
        auto launch = [&] { cuda_launch_fn(matmul_call(attrs), out, ins); };
        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
        std::printf("  %-12s", s.name);
        for (int chunk : {0, 256, 512, 1024, 2048}) {
            nnops::detail::cuda_f16_chunk.store(chunk);
            const double ms = cuda_median_ms(launch, 2, 7);
            std::printf("  c%-4d %6.0f", chunk, cuda_gflops(ms, flops));
        }
        nnops::detail::cuda_f16_chunk.store(-1);
        std::printf(" GFLOPS\n");
    }
}

/// Temporary: the one case the split-K test fails on, printed element by
/// element against the CPU oracle.
NNOPS_BENCH(cuda_matmul_ptx_one) {
    // One launch on one shape and tile, for a profiler to pick out with
    // --launch-count 1: the tile sweep's own launches are hard to skip to.
    const int64_t side = 4096;
    HostTensor ha = make_host_random(std::vector<int64_t>{side, side}, DataType::f16, false, 17,
                                     -0.5f, 0.5f);
    HostTensor hb = make_host_random(std::vector<int64_t>{side, side}, DataType::f16, false, 29,
                                     -0.5f, 0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{side, side}, DataType::f16, false);
    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);
    nnops::detail::cuda_f16_chunk.store(0);
    nnops::backend::cuda::F16Call call;
    call.a = da.view.ptr<void>();
    call.b = db.view.ptr<void>();
    call.c = dc.view.ptr<void>();
    call.m = call.n = call.k = int(side);
    call.lda = call.ldb = call.ldc = side;
    call.trans_b = true;
    call.tile = 2;
    nnops::backend::cuda::f16_dense_call(call, nullptr);
    cudaDeviceSynchronize();
    nnops::detail::cuda_f16_chunk.store(-1);
    std::printf("  one launch: %lld^3, tile 2\n", (long long)side);
}

NNOPS_BENCH(cuda_matmul_probe_shape) {
    // One shape from the environment, launched NNOPS_PROBE_REPS times, so a
    // profiler (or a k ramp) reaches any product without a rebuild:
    //   NNOPS_PROBE="1370,1152,384,t" NNOPS_PROBE_REPS=3 bench ... cuda_matmul_probe_shape
    // The trailing 't' is the transposed-B pose; leave it off for the n-major one.
    const char* spec = std::getenv("NNOPS_PROBE");
    if (spec == nullptr) {
        std::printf("  set NNOPS_PROBE=m,n,k[,t]\n");
        return;
    }
    long long m = 0, n = 0, k = 0;
    char pose = 0;
    if (std::sscanf(spec, "%lld,%lld,%lld,%c", &m, &n, &k, &pose) < 3) {
        std::printf("  bad NNOPS_PROBE '%s'\n", spec);
        return;
    }
    const bool tb = (pose == 't');
    const char* reps_s = std::getenv("NNOPS_PROBE_REPS");
    const int reps = reps_s != nullptr ? std::max(1, std::atoi(reps_s)) : 3;
    const bool force_f16 = std::getenv("NNOPS_PROBE_FORCE") != nullptr;
    // NNOPS_PROBE_TILE names a row of the tile table for the forced-f16 arm, so
    // a shape can be priced on every tile without a rebuild (0 plain, 1 raster,
    // 2 deep, 3 wide, 4 mega, 5 narrow); unset means the gate's own pick.
    const char* tile_s = std::getenv("NNOPS_PROBE_TILE");
    const int probe_tile = tile_s != nullptr ? std::atoi(tile_s) : -1;
    MatMulAttributes attrs;
    attrs.transpose_b = tb;
    const std::vector<int64_t> bs =
        tb ? std::vector<int64_t>{n, k} : std::vector<int64_t>{k, n};
    HostTensor ha = make_host_random(std::vector<int64_t>{m, k}, DataType::f16, false, 17, -0.5f,
                                     0.5f);
    HostTensor hb = make_host_random(bs, DataType::f16, false, 29, -0.5f, 0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{m, n}, DataType::f16, false);
    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);
    const TensorView ins[] = {da.view, db.view};
    TensorView out = dc.view;
    // The forced arm reaches the f16 engine on grids the gate declines, which is
    // how a shape's fallback route is priced against the one it fell back from.
    nnops::backend::cuda::F16Call call;
    call.a = da.view.ptr<void>();
    call.b = db.view.ptr<void>();
    call.c = dc.view.ptr<void>();
    call.m = int(m);
    call.n = int(n);
    call.k = int(k);
    call.lda = k;
    call.ldb = tb ? k : n;
    call.ldc = n;
    call.trans_b = tb;
    call.tile = probe_tile;
    const auto arm = [&] {
        if (force_f16) {
            nnops::backend::cuda::f16_dense_call(call, nullptr, true);
        } else {
            cuda_launch_fn(matmul_call(attrs), out, ins);
        }
    };
    for (int i = 0; i < reps; ++i) {
        arm();
    }
    cudaDeviceSynchronize();
    const double flops = 2.0 * double(m) * double(n) * double(k);
    const double ms = cuda_median_ms(arm, 2, 7);
    char tile_tag[32] = {};
    if (probe_tile >= 0) {
        std::snprintf(tile_tag, sizeof(tile_tag), " tile=%d", probe_tile);
    }
    std::printf("  probe %lldx%lldx%lld%s%s%s: %.4f ms %.0f GFLOPS (%d launches first)\n",
                m, n, k, tb ? " tb" : "  ", force_f16 ? " forced-f16" : "  ", tile_tag, ms,
                cuda_gflops(ms, flops), reps);
}

NNOPS_BENCH(cuda_matmul_ptx_quick) {
    // One shape, every tile, no verification: the fast loop for a mainloop
    // experiment.
    static const char* const kNames[] = {"64x64/4blk", "64x64/raster", "128x128/pipe",
                                         "128x128/w8",
                                         "256x256/pipe", "64x16/narrow"};
    const int64_t side = 4096;
    HostTensor ha = make_host_random(std::vector<int64_t>{side, side}, DataType::f16, false, 17,
                                     -0.5f, 0.5f);
    HostTensor hb = make_host_random(std::vector<int64_t>{side, side}, DataType::f16, false, 29,
                                     -0.5f, 0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{side, side}, DataType::f16, false);
    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);
    const double flops = 2.0 * double(side) * double(side) * double(side);
    nnops::detail::cuda_f16_chunk.store(0);
    for (int t = 0; t < kTileMenuRows; ++t) {
        nnops::backend::cuda::F16Call call;
        call.a = da.view.ptr<void>();
        call.b = db.view.ptr<void>();
        call.c = dc.view.ptr<void>();
        call.m = call.n = call.k = int(side);
        call.lda = call.ldb = call.ldc = side;
        call.trans_b = true;
        call.tile = t;
        nnops::backend::cuda::f16_dense_call(call, nullptr);
        const double ms = cuda_median_ms([&] {
            nnops::backend::cuda::f16_dense_call(call, nullptr);
        });
        print_cuda_row(kNames[t], matmul_geometry(side, side, side, false, true), ms,
                       cuda_gflops(ms, flops));
    }
    nnops::detail::cuda_f16_chunk.store(-1);
}

NNOPS_BENCH(cuda_matmul_dbg_split) {
    print_cuda_header("dbg: 33x17x2048 f16 split-K");
    const int64_t m = 33, n = 17, k = 2048;
    MatMulAttributes attrs;
    HostTensor ha = make_host_random(std::vector<int64_t>{m, k}, DataType::f16, true, 17);
    HostTensor hb = make_host_random(std::vector<int64_t>{k, n}, DataType::f16, true, 29);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{m, n}, DataType::f16, true);
    HostTensor href = make_host_zeroed(std::vector<int64_t>{m, n}, DataType::f16, true);
    const TensorView cpu_ins[] = {ha.view, hb.view};
    cpu_run_fn(matmul_call(attrs), href.view, cpu_ins);
    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);
    const TensorView ins[] = {da.view, db.view};
    TensorView out = dc.view;
    for (int chunk : {0, 128, 512}) {
        nnops::detail::cuda_f16_chunk.store(chunk);
        cuda_launch_fn(matmul_call(attrs), out, ins);
        from_device(dc, hc);
        int bad = 0;
        for (int64_t r = 0; r < m; ++r) {
        const std::byte* gp = hc.bytes.data() + static_cast<size_t>(r * hc.view.pitch());
        const std::byte* wp = href.bytes.data() + static_cast<size_t>(r * href.view.pitch());
        auto gf = to_floats(gp, DataType::f16, static_cast<size_t>(n));
        auto wf = to_floats(wp, DataType::f16, static_cast<size_t>(n));
        for (int64_t cidx = 0; cidx < n; ++cidx) {
            if (gf[cidx] != wf[cidx]) {
                if (bad < 12) {
                    std::printf("  [%lld,%lld] got %.6f want %.6f\n", (long long)r,
                                (long long)cidx, double(gf[cidx]), double(wf[cidx]));
                }
                ++bad;
            }
        }
    }
        std::printf("  chunk %d: mismatches %d of %lld\n", chunk, bad,
                    (long long)(m * n));
    }
    nnops::detail::cuda_f16_chunk.store(-1);
}

/// The vision backbones' own products: DepthAnything-v2's ViT-S/14 at 518 px
/// (1369 tokens, hidden 384) and torchvision's ViT-B/16 at 224 px (197 tokens,
/// hidden 768, mlp 3072). These are the shapes a graph really poses, and they
/// are the ones whose rate sits under TensorRT's.
///
/// Each shape goes through every tile row, with the chunk fold disabled, and
/// with the reduction cut two and four ways: the fold is an accuracy knob whose
/// plane is a write plus a read of the whole output, and the split is the
/// 197-row grid's own question -- 48 blocks fill 38 SMs but leave them a third
/// of a tile short.
///
/// Measured on a warm card (P0, the kernel queue kept full): the four vits
/// products run 19-33 TFLOPS and the four vitb ones 12-27, against a nominal
/// 65.2. A single launch measured on an idle card reads a third of that or
/// less, because this part drops to 210 MHz between kernels -- interleave the
/// arms in one process and keep the queue full, or the number is the clock's,
/// not the kernel's.
NNOPS_BENCH(cuda_matmul_backbone) {
    print_cuda_header("CUDA MatMul f16: the ViT / DepthAnything backbone shapes");
    struct Sh { int64_t m, n, k; bool tb; const char* name; };
    const Sh shapes[] = {
        {1370, 1152, 384, false, "vits qkv"},  {1370, 384, 384, true, "vits proj"},
        {1370, 1536, 384, false, "vits fc1"},  {1370, 384, 1536, false, "vits fc2"},
        {197, 2304, 768, false, "vitb qkv"},   {197, 768, 768, true, "vitb proj"},
        {197, 3072, 768, false, "vitb fc1"},   {197, 768, 3072, false, "vitb fc2"},
        // The mobile nets' projection layers: a very wide pixel axis against
        // 16-32 output channels, which is what the narrow-n rows exist for.
        {12544, 16, 32, false, "mbv2 pw16"},   {3136, 24, 96, false, "mbv2 pw24"},
        {784, 32, 144, false, "mbv2 pw32"},    {3136, 16, 16, false, "mbv3 pw16"},
        {196, 40, 96, false, "mbv3 pw40"},     {3136, 48, 96, false, "mbv3 pw48"},
        {3136, 64, 96, false, "n64 probe"},    {784, 64, 192, false, "n64 probe 784"},
    };
    for (const Sh& s : shapes) {
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16,
                                         false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(s.tb ? std::vector<int64_t>{s.n, s.k}
                                              : std::vector<int64_t>{s.k, s.n},
                                         DataType::f16, false, 29, -0.25f, 0.25f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16,
                                         false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        nnops::backend::cuda::F16Call call;
        call.a = da.view.ptr<void>();
        call.b = db.view.ptr<void>();
        call.c = dc.view.ptr<void>();
        call.m = int(s.m);
        call.n = int(s.n);
        call.k = int(s.k);
        call.lda = s.k;
        call.ldb = s.tb ? s.k : s.n;
        call.ldc = s.n;
        call.trans_b = s.tb;
        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
        // {auto, plain, raster, deep, wide, narrow, auto-nofold}, each timed in
        // its own window so the host clock drifts under every arm alike.
        const int tiles_of[7] = {-1, 0, 1, 2, 3, 5, -1};
        double best[7] = {};
        for (int rep = 0; rep < 4; ++rep) {
            for (int a = 0; a < 7; ++a) {
                const int arm = (rep & 1) ? 6 - a : a;
                call.tile = tiles_of[arm];
                nnops::detail::cuda_f16_chunk.store(arm == 6 ? 0 : -1);
                const double ms = cuda_median_ms(
                    [&] { nnops::backend::cuda::f16_dense_call(call, nullptr, true); },
                    2, 7, 8);
                best[arm] = std::max(best[arm], cuda_gflops(ms, flops));
            }
        }
        nnops::detail::cuda_f16_chunk.store(-1);
        std::printf("  %-10s %5lldx%5lldx%5lld%s auto %6.0f plain %6.0f ras %6.0f"
                    " deep %6.0f wide %6.0f | narrow %6.0f nofold %6.0f GFLOPS\n",
                    s.name, (long long)s.m, (long long)s.n, (long long)s.k,
                    s.tb ? " tb" : "  ", best[0], best[1], best[2], best[3], best[4],
                    best[5], best[6]);
    }
}

/// The CNNs' classifier head: one row of pixels against 1000 classes. The
/// tiled engine puts ceil(n/64) blocks on the machine -- sixteen for ResNet18's
/// 512-wide input, on sixteen SMs -- and TRT does the same product in 8 us
/// against our 31. The arms are the levers that could close it: the split (the
/// grid is a tenth of a wave), the narrow-m FFMA loop (which the n-major pose
/// reaches but the Gemm's k-major weight does not), and the plain tile.
NNOPS_BENCH(cuda_matmul_classifier) {
    print_cuda_header("CUDA MatMul f16: the classifier head (m=1)");
    struct Sh { int64_t m, n, k; bool tb; const char* name; };
    const Sh shapes[] = {
        {1, 1000, 512, true, "resnet18 fc"},  {1, 1000, 1280, true, "mbv2 fc"},
        {1, 1000, 512, false, "resnet18 nn"}, {1, 1000, 576, true, "mbv3 fc01"},
        {1, 1000, 1024, true, "mbv3 fc2"},
    };
    for (const Sh& s : shapes) {
        MatMulAttributes attrs;
        attrs.transpose_b = s.tb;
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, s.k}, DataType::f16, false,
                                         17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(
            std::vector<int64_t>{s.tb ? s.n : s.k, s.tb ? s.k : s.n}, DataType::f16, false, 29,
            -0.5f, 0.5f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16, false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        std::vector<TensorView> ins = {da.view, db.view};
        TensorView out = dc.view;
        auto launch = [&] { cuda_launch_fn(matmul_call(attrs), out, ins); };
        const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
        // {auto, split 0, split 2, split 4, split 8, narrow-m forced}
        const int splits[5] = {-1, 0, 2, 4, 8};
        double best[6] = {};
        for (int rep = 0; rep < 4; ++rep) {
            for (int a = 0; a < 6; ++a) {
                const int arm = (rep & 1) ? 5 - a : a;
                nnops::detail::cuda_splitk.store(arm < 5 ? splits[arm] : 0);
                nnops::detail::cuda_narrow_m.store(arm == 5 ? 1 : -1);
                const double ms = cuda_median_ms(launch, 2, 9, 8);
                best[arm] = std::max(best[arm], cuda_gflops(ms, flops));
            }
        }
        nnops::detail::cuda_splitk.store(-1);
        nnops::detail::cuda_narrow_m.store(-1);
        const auto us = [&](double g) { return g > 0.0 ? flops / (g * 1e6) * 1e3 : 0.0; };
        std::printf("  %-12s %5lldx%5lldx%5lld%s auto %6.2f us  s0 %6.2f  s2 %6.2f"
                    "  s4 %6.2f  s8 %6.2f | narrow-m %6.2f us\n",
                    s.name, (long long)s.m, (long long)s.n, (long long)s.k, s.tb ? " tb" : "  ",
                    us(best[0]), us(best[1]), us(best[2]), us(best[3]), us(best[4]), us(best[5]));
    }
}

/// A fixed 1370x1536 output over a K ramp, on the plain and wide rows: the
/// slope is the mainloop's rate and the intercept is everything a CTA pays
/// once -- the panel prime, the epilogue's stage and the output write. The
/// K=32 row is the intercept's own (four k tiles, so almost nothing else), and
/// the K=384 row is the shape the ViT-S mlp poses.
NNOPS_BENCH(cuda_matmul_backbone_ramp) {
    print_cuda_header("CUDA MatMul f16: 1370x1536 over K, plain and wide");
    for (int64_t k : {32, 64, 128, 256, 384, 768, 1536, 3072}) {
        HostTensor ha = make_host_random(std::vector<int64_t>{1370, k}, DataType::f16,
                                         false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{k, 1536}, DataType::f16,
                                         false, 29, -0.25f, 0.25f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{1370, 1536}, DataType::f16,
                                         false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        nnops::backend::cuda::F16Call call;
        call.a = da.view.ptr<void>();
        call.b = db.view.ptr<void>();
        call.c = dc.view.ptr<void>();
        call.m = 1370;
        call.n = 1536;
        call.k = int(k);
        call.lda = k;
        call.ldb = 1536;
        call.ldc = 1536;
        call.trans_b = false;
        const double flops = 2.0 * double(1370) * 1536.0 * double(k);
        // plain and wide, each with the automatic fold and with one running sum
        // over the whole reduction: the fold's plane is two output traversals,
        // so its price is flat in K -- the pair separates it from the
        // mainloop's slope.
        const int tiles_of[4] = {0, 0, 3, 3};
        const int fold_of[4] = {-1, 0, -1, 0};
        double b[4] = {};
        for (int rep = 0; rep < 3; ++rep) {
            for (int a = 0; a < 4; ++a) {
                const int arm = (rep & 1) ? 3 - a : a;
                call.tile = tiles_of[arm];
                nnops::detail::cuda_f16_chunk.store(fold_of[arm]);
                const double ms = cuda_median_ms(
                    [&] { nnops::backend::cuda::f16_dense_call(call, nullptr, true); },
                    2, 7, 8);
                b[arm] = std::max(b[arm], cuda_gflops(ms, flops));
            }
        }
        nnops::detail::cuda_f16_chunk.store(-1);
        std::printf("  K=%5lld  plain fold %7.0f whole %7.0f  wide fold %7.0f whole %7.0f"
                    " GFLOPS\n",
                    (long long)k, b[0], b[1], b[2], b[3]);
    }
}

/// What a block pays once: a K=32 product is one k tile, so the time is the
/// panel prime, the epilogue and the output write, with almost no products in
/// it. Times are printed per output byte, which is the only thing these rows
/// have in common.
NNOPS_BENCH(cuda_matmul_backbone_epi) {
    print_cuda_header("CUDA MatMul f16 K=32: the per-block epilogue cost");
    // The card's own copy and fill rates on the same buffer, as the floor a
    // write of this size can reach.
    for (const int64_t bytes : {int64_t{1050152}, int64_t{4208640}, int64_t{33554432}}) {
        CudaBuffer src(bytes), dst(bytes);
        NNOPS_CUDA_CHECK(cudaMemset(src.data(), 0, size_t(bytes)));
        const double cp = cuda_median_ms(
            [&] { cudaMemcpyAsync(dst.data(), src.data(), size_t(bytes), cudaMemcpyDeviceToDevice); },
            2, 11);
        const double st = cuda_median_ms([&] { cudaMemsetAsync(dst.data(), 0, size_t(bytes)); }, 2,
                                         11);
        const double mb = double(bytes) / 1e6;
        std::printf("  %6.2f MB  memcpy %8.4f ms (%6.1f GB/s)  memset %8.4f ms (%6.1f GB/s)\n",
                    mb, cp, mb / cp, st, mb / st);
    }
    struct Sh { int64_t m, n; const char* name; };
    const Sh shapes[] = {
        {512, 512, "sq 512"},     {1370, 384, "vits fc2"},   {1370, 1152, "vits qkv"},
        {1370, 1536, "vits fc1"}, {197, 3072, "vitb fc1"},   {197, 768, "vitb proj"},
        {4096, 4096, "sq 4096 out"},
    };
    for (const Sh& s : shapes) {
        const int64_t k = 32;
        HostTensor ha = make_host_random(std::vector<int64_t>{s.m, k}, DataType::f16,
                                         false, 17, -0.5f, 0.5f);
        HostTensor hb = make_host_random(std::vector<int64_t>{k, s.n}, DataType::f16,
                                         false, 29, -0.25f, 0.25f);
        HostTensor hc = make_host_zeroed(std::vector<int64_t>{s.m, s.n}, DataType::f16,
                                         false);
        DeviceTensor da = to_device(ha);
        DeviceTensor db = to_device(hb);
        DeviceTensor dc = to_device(hc);
        nnops::backend::cuda::F16Call call;
        call.a = da.view.ptr<void>();
        call.b = db.view.ptr<void>();
        call.c = dc.view.ptr<void>();
        call.m = int(s.m);
        call.n = int(s.n);
        call.k = int(k);
        call.lda = k;
        call.ldb = s.n;
        call.ldc = s.n;
        call.trans_b = false;
        const double ms = cuda_median_ms(
            [&] { nnops::backend::cuda::f16_dense_call(call, nullptr, true); }, 2, 11, 8);
        call.tile = 0;
        const double ms_plain = cuda_median_ms(
            [&] { nnops::backend::cuda::f16_dense_call(call, nullptr, true); }, 2, 11, 8);
        call.tile = 3;
        const double ms_wide = cuda_median_ms(
            [&] { nnops::backend::cuda::f16_dense_call(call, nullptr, true); }, 2, 11, 8);
        const double out_mb = double(s.m) * double(s.n) * 2.0 / 1e6;
        std::printf("  %-14s %5lldx%5lld  out %6.2f MB  auto %8.4f ms (%6.1f GB/s)"
                    "  plain %8.4f (%6.1f)  wide %8.4f (%6.1f)\n",
                    s.name, (long long)s.m, (long long)s.n, out_mb, ms, out_mb / ms,
                    ms_plain, out_mb / ms_plain, ms_wide, out_mb / ms_wide);
    }
}

/// The shapes the ViT/DA graphs actually call, f16 against int8. The square
/// sweeps above say where the integer tile wins; this says whether the model's
/// K (384-768) and M (197-1370) are past that point.
NNOPS_BENCH(cuda_matmul_model_shapes) {
    print_cuda_header("CUDA MatMul at model shapes: f16 vs int8 (B = [N,K])");
    const int64_t shapes[][3] = {
        {197, 2304, 768},  {197, 3072, 768},  {197, 768, 768},
        {1370, 1536, 384}, {1370, 384, 1536}, {197, 197, 64},
    };
    for (const auto& s : shapes) {
        const double f16 = run_dense(s[0], s[1], s[2], DataType::f16, false, true,
                                     Epilogue{}, false, "f16");
        const double i8 = run_i8(s[0], s[1], s[2], "i8 tb", true);
        std::printf("  %-8s %-34s i8/f16 %.2fx\n", "ratio",
                    matmul_geometry(s[0], s[1], s[2], false, true).c_str(), i8 / f16);
    }
}

/// The 1x1 convolutions of MobileNetV2/ResNet as dense products (M = pixels).
/// A pointwise conv is exactly this GEMM, so these rows price the alternative
/// to the conv kernel's gather fill. Measured, the integer product is 0.6-0.9x
/// the f16 one at these shapes — the gather the conv kernel pays is cheaper
/// than the GEMM's per-call reduction and fill at this K, which is why the
/// pointwise conv stays on its own kernel.
NNOPS_BENCH(cuda_matmul_pointwise_shapes) {
    print_cuda_header("CUDA MatMul at pointwise-conv shapes: f16 vs int8 (B = [N,K])");
    const int64_t shapes[][3] = {
        {12544, 96, 16},  {6272, 144, 24},  {1568, 576, 96},
        {392, 960, 160},  {49, 1280, 320},  {3136, 128, 64},
        {784, 512, 128},  {196, 512, 512},
    };
    for (const auto& s : shapes) {
        const double f16 = run_dense(s[0], s[1], s[2], DataType::f16, false, true,
                                     Epilogue{}, false, "f16");
        const double i8 = run_i8(s[0], s[1], s[2], "i8 tb", true);
        std::printf("  %-8s %-34s i8/f16 %.2fx\n", "ratio",
                    matmul_geometry(s[0], s[1], s[2], false, true).c_str(), i8 / f16);
    }
}

#endif  // NNOPS_HAS_CUDA
