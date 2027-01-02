/// @file test_eltwise_hexagon.cpp
/// @brief Eltwise operator tests on the Hexagon DSP backend.
///
/// Runs on an Android aarch64 device with a CDSP and libnnops-htp-vXX.so on
/// ADSP_LIBRARY_PATH. Covers f32/f16 correctness for Add/Sub/Mul/Div/Min/Max/
/// Pow, add_to, scalar broadcast, error contracts, and a throughput probe.

#include "nnops/ops/eltwise.hpp"
#include "nnops/hexagon.hpp"
#include "nnops/detail/half.hpp"
#include "common/test_harness.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace nnops;
using Half = backend::cpu::half;

namespace {

struct Device {
    hexagon::Session session;
    Device()
    {
        Status st = session.open();
        if (is_error(st)) {
            throw std::runtime_error(std::string("hexagon session open failed: ") + to_string(st) +
                                     " (" + session.last_error() + ")");
        }
    }
};

Device& dev()
{
    static Device d;
    return d;
}

void expect_ok(Status st, const char* what)
{
    if (is_error(st)) {
        throw std::runtime_error(std::string(what) + ": " + to_string(st));
    }
}

template <typename T>
DataType dtype_of();
template <>
DataType dtype_of<float>() { return DataType::f32; }
template <>
DataType dtype_of<Half>() { return DataType::f16; }

float to_float(float v) { return v; }
float to_float(Half v) { return backend::cpu::half_to_float(v); }
Half from_float_half(float v) { return backend::cpu::float_to_half(v); }

float ref_op(EltwiseType type, float x, float y)
{
    switch (type) {
    case EltwiseType::Add: return x + y;
    case EltwiseType::Sub: return x - y;
    case EltwiseType::Mul: return x * y;
    case EltwiseType::Div: return x / y;
    case EltwiseType::Min: return x < y ? x : y;
    case EltwiseType::Max: return x > y ? x : y;
    case EltwiseType::Pow: return std::pow(x, y);
    }
    return 0.0f;
}

struct Case {
    int64_t a_numel;
    int64_t b_numel;
    int64_t out_numel;
};

template <typename T>
std::vector<float> run_case(const std::vector<T>& in_a, const std::vector<T>& in_b,
                            const std::vector<T>* init_out, EltwiseType type, bool add_to,
                            Case c)
{
    Device& d = dev();
    hexagon::Buffer ba, bb, bo;
    expect_ok(ba.allocate(d.session, in_a.size() * sizeof(T)), "alloc a");
    expect_ok(bb.allocate(d.session, in_b.size() * sizeof(T)), "alloc b");
    expect_ok(bo.allocate(d.session, static_cast<size_t>(c.out_numel) * sizeof(T)), "alloc out");
    std::memcpy(ba.data(), in_a.data(), in_a.size() * sizeof(T));
    std::memcpy(bb.data(), in_b.data(), in_b.size() * sizeof(T));
    if (init_out != nullptr) {
        std::memcpy(bo.data(), init_out->data(), init_out->size() * sizeof(T));
    } else {
        std::memset(bo.data(), 0, static_cast<size_t>(c.out_numel) * sizeof(T));
    }

    ComputeContext ctx;
    ctx.backend = Backend::Hexagon;
    ctx.hexagon_session = &d.session;
    HexagonBuffer bufs[3] = {ba.handle(), bb.handle(), bo.handle()};
    ctx.hexagon_buffers = bufs;
    ctx.hexagon_buffers_count = 3;

    int64_t sa[1] = {c.a_numel};
    int64_t sb[1] = {c.b_numel};
    int64_t so[1] = {c.out_numel};
    TensorView av(sa, dtype_of<T>(), ba.data());
    TensorView bv(sb, dtype_of<T>(), bb.data());
    TensorView ov(so, dtype_of<T>(), bo.data());

    EltwiseAttributes attrs;
    attrs.type = type;
    attrs.add_to = add_to;
    Status st = eltwise(attrs, ov, av, bv, ctx);
    if (is_error(st)) {
        throw std::runtime_error(std::string("eltwise failed: ") + to_string(st));
    }

    std::vector<T> raw(static_cast<size_t>(c.out_numel));
    std::memcpy(raw.data(), bo.data(), raw.size() * sizeof(T));
    std::vector<float> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        out[i] = to_float(raw[i]);
    }
    return out;
}

template <typename T>
std::vector<T> make_data(int64_t n, uint32_t seed, float lo, float hi)
{
    std::vector<T> v(static_cast<size_t>(n));
    uint32_t x = seed;
    for (int64_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        float t = static_cast<float>((x >> 8) & 0xffffffu) / 16777216.0f;
        float val = lo + t * (hi - lo);
        if constexpr (std::is_same_v<T, Half>) {
            v[static_cast<size_t>(i)] = from_float_half(val);
        } else {
            v[static_cast<size_t>(i)] = val;
        }
    }
    return v;
}

template <typename T>
void check_case(EltwiseType type, bool add_to, int64_t n, uint32_t seed)
{
    const float alo = (type == EltwiseType::Pow) ? 0.25f : -2.0f;
    const float ahi = (type == EltwiseType::Pow) ? 2.0f : 2.0f;
    auto a = make_data<T>(n, seed, alo, ahi);
    auto b = make_data<T>(n, seed * 7u + 1u, 0.5f, 3.0f);
    std::vector<T> init;
    const std::vector<T>* init_ptr = nullptr;
    if (add_to) {
        init = make_data<T>(n, seed * 13u + 5u, -1.0f, 1.0f);
        init_ptr = &init;
    }
    auto out = run_case<T>(a, b, init_ptr, type, add_to, {n, n, n});

    const float tol = std::is_same_v<T, Half> ? 3e-3f : 1e-4f;
    for (int64_t i = 0; i < n; ++i) {
        float x = to_float(a[static_cast<size_t>(i)]);
        float y = to_float(b[static_cast<size_t>(i)]);
        float expected = ref_op(type, x, y);
        if (add_to) {
            expected += to_float(init[static_cast<size_t>(i)]);
        }
        if constexpr (std::is_same_v<T, Half>) {
            expected = to_float(from_float_half(expected));
        }
        float diff = std::abs(out[static_cast<size_t>(i)] - expected);
        float scale = 1.0f + std::abs(expected);
        if (std::isnan(out[static_cast<size_t>(i)]) || std::isnan(expected) ||
            diff > tol * scale) {
            throw std::runtime_error("mismatch at " + std::to_string(i) + ": got " +
                                     std::to_string(out[static_cast<size_t>(i)]) + " expected " +
                                     std::to_string(expected));
        }
    }
}

}  // namespace

NNOPS_TEST(eltwise_hexagon_f32_ops)
{
    check_case<float>(EltwiseType::Add, false, 12345, 11);
    check_case<float>(EltwiseType::Sub, false, 4096, 12);
    check_case<float>(EltwiseType::Mul, false, 4096, 13);
    check_case<float>(EltwiseType::Div, false, 1024, 14);
    check_case<float>(EltwiseType::Min, false, 4096, 15);
    check_case<float>(EltwiseType::Max, false, 4096, 16);
    check_case<float>(EltwiseType::Pow, false, 257, 17);
}

NNOPS_TEST(eltwise_hexagon_f16_ops)
{
    check_case<Half>(EltwiseType::Add, false, 12345, 21);
    check_case<Half>(EltwiseType::Sub, false, 4096, 22);
    check_case<Half>(EltwiseType::Mul, false, 4096, 23);
    check_case<Half>(EltwiseType::Div, false, 1024, 24);
    check_case<Half>(EltwiseType::Min, false, 4096, 25);
    check_case<Half>(EltwiseType::Max, false, 4096, 26);
    check_case<Half>(EltwiseType::Pow, false, 257, 27);
}

NNOPS_TEST(eltwise_hexagon_add_to)
{
    check_case<float>(EltwiseType::Add, true, 4096, 31);
    check_case<float>(EltwiseType::Mul, true, 4096, 32);
    check_case<Half>(EltwiseType::Add, true, 4096, 33);
    check_case<Half>(EltwiseType::Mul, true, 4096, 34);
}

NNOPS_TEST(eltwise_hexagon_scalar_broadcast)
{
    const int64_t n = 3000;
    auto b = make_data<float>(n, 41, -2.0f, 2.0f);
    std::vector<float> a1 = {2.5f};
    auto out = run_case<float>(a1, b, nullptr, EltwiseType::Add, false, {1, n, n});
    for (int64_t i = 0; i < n; ++i) {
        NNOPS_EXPECT_NEAR(out[static_cast<size_t>(i)], 2.5f + b[static_cast<size_t>(i)], 1e-4f);
    }
    auto a = make_data<float>(n, 42, -2.0f, 2.0f);
    std::vector<float> b1 = {0.25f};
    out = run_case<float>(a, b1, nullptr, EltwiseType::Mul, false, {n, 1, n});
    for (int64_t i = 0; i < n; ++i) {
        NNOPS_EXPECT_NEAR(out[static_cast<size_t>(i)], a[static_cast<size_t>(i)] * 0.25f, 1e-4f);
    }

    // f16 scalar broadcast (b scalar)
    auto ah = make_data<Half>(n, 43, -2.0f, 2.0f);
    std::vector<Half> bh = {from_float_half(0.5f)};
    auto oh = run_case<Half>(ah, bh, nullptr, EltwiseType::Add, false, {n, 1, n});
    for (int64_t i = 0; i < n; ++i) {
        float expected = to_float(from_float_half(to_float(ah[static_cast<size_t>(i)]) + 0.5f));
        NNOPS_EXPECT_NEAR(oh[static_cast<size_t>(i)], expected, 3e-3f);
    }
}

NNOPS_TEST(eltwise_hexagon_contracts)
{
    Device& d = dev();
    hexagon::Buffer ba, bb, bo;
    expect_ok(ba.allocate(d.session, 64), "alloc a");
    expect_ok(bb.allocate(d.session, 64), "alloc b");
    expect_ok(bo.allocate(d.session, 64), "alloc out");

    ComputeContext ctx;
    ctx.backend = Backend::Hexagon;
    HexagonBuffer bufs[3] = {ba.handle(), bb.handle(), bo.handle()};
    ctx.hexagon_buffers = bufs;
    ctx.hexagon_buffers_count = 3;

    // Missing session -> invalid_argument.
    int64_t s2[1] = {2};
    TensorView v2(s2, DataType::f32, ba.data());
    EltwiseAttributes attrs;
    Status st = eltwise(attrs, v2, v2, v2, ctx);
    NNOPS_EXPECT_EQ(st, Status::invalid_argument);

    // bf16 is unsupported on Hexagon (rejected before dispatch).
    ctx.hexagon_session = &d.session;
    TensorView bf(s2, DataType::bf16, ba.data());
    st = eltwise(attrs, bf, bf, bf, ctx);
    NNOPS_EXPECT_EQ(st, Status::unsupported);

    // General NumPy broadcast ([2,3] + [3]) is not implemented on this backend.
    int64_t sa[2] = {2, 3};
    int64_t sb[1] = {3};
    int64_t so[2] = {2, 3};
    TensorView av(sa, DataType::f32, ba.data());
    TensorView bv(sb, DataType::f32, bb.data());
    TensorView ov(so, DataType::f32, bo.data());
    st = eltwise(attrs, ov, av, bv, ctx);
    NNOPS_EXPECT_EQ(st, Status::unsupported);
}

NNOPS_TEST(eltwise_hexagon_vtcm_pipeline)
{
    // The kernel's DMA chunk is 256 KB, so these sizes (about 200 KB of f32 or
    // 100 KB of f16) fit one chunk: eltwise_vtcm declines a single-chunk call
    // and the cases run on the direct HVX path, with a non-vector tail.
    const int64_t nf32 = 3 * (64 * 1024 / 4) + 777;
    const int64_t nf16 = 3 * (64 * 1024 / 2) + 777;
    check_case<float>(EltwiseType::Add, false, nf32, 51);
    check_case<float>(EltwiseType::Mul, false, nf32, 52);
    check_case<float>(EltwiseType::Sub, false, nf32, 53);
    check_case<float>(EltwiseType::Min, false, nf32, 54);
    check_case<float>(EltwiseType::Max, false, nf32, 55);
    check_case<Half>(EltwiseType::Add, false, nf16, 56);
    check_case<Half>(EltwiseType::Mul, false, nf16, 57);
    check_case<float>(EltwiseType::Add, true, nf32, 58);
    check_case<Half>(EltwiseType::Mul, true, nf16, 59);

    auto b = make_data<float>(nf32, 61, -2.0f, 2.0f);
    std::vector<float> a1 = {1.5f};
    auto out = run_case<float>(a1, b, nullptr, EltwiseType::Add, false, {1, nf32, nf32});
    for (int64_t i = 0; i < nf32; ++i) {
        NNOPS_EXPECT_NEAR(out[static_cast<size_t>(i)], 1.5f + b[static_cast<size_t>(i)], 1e-4f);
    }
    auto ah = make_data<Half>(nf16, 62, -2.0f, 2.0f);
    std::vector<Half> bh = {from_float_half(0.5f)};
    auto oh = run_case<Half>(ah, bh, nullptr, EltwiseType::Add, false, {nf16, 1, nf16});
    for (int64_t i = 0; i < nf16; ++i) {
        float expected = to_float(from_float_half(to_float(ah[static_cast<size_t>(i)]) + 0.5f));
        NNOPS_EXPECT_NEAR(oh[static_cast<size_t>(i)], expected, 3e-3f);
    }
}

NNOPS_TEST(eltwise_hexagon_session_reopen)
{
    // Two sessions in sequence: the first Session's close must release VTCM on
    // the DSP so the second session acquires it again (and keeps the fast path).
    const int64_t n = 1 << 20;
    for (int round = 0; round < 4; ++round) {
        hexagon::Session s;
        expect_ok(s.open(), "session open");
        hexagon::Buffer ba, bb, bo;
        expect_ok(ba.allocate(s, static_cast<size_t>(n) * sizeof(float)), "alloc a");
        expect_ok(bb.allocate(s, static_cast<size_t>(n) * sizeof(float)), "alloc b");
        expect_ok(bo.allocate(s, static_cast<size_t>(n) * sizeof(float)), "alloc out");
        float* pa = static_cast<float*>(ba.data());
        float* pb = static_cast<float*>(bb.data());
        for (int64_t i = 0; i < n; ++i) { pa[i] = 1.0f; pb[i] = 2.0f; }
        ComputeContext ctx;
        ctx.backend = Backend::Hexagon;
        ctx.hexagon_session = &s;
        HexagonBuffer bufs[3] = {ba.handle(), bb.handle(), bo.handle()};
        ctx.hexagon_buffers = bufs;
        ctx.hexagon_buffers_count = 3;
        int64_t shape[1] = {n};
        TensorView av(shape, DataType::f32, pa);
        TensorView bv(shape, DataType::f32, pb);
        TensorView ov(shape, DataType::f32, bo.data());
        EltwiseAttributes attrs;
        attrs.type = EltwiseType::Add;
        expect_ok(eltwise(attrs, ov, av, bv, ctx), "eltwise");
        float* po = static_cast<float*>(bo.data());
        for (int64_t i = 0; i < n; ++i) {
            if (po[i] != 3.0f) {
                throw std::runtime_error("reopen output mismatch");
            }
        }
        std::cout << "  [reopen] round " << round << ": DSP " << s.last_cycles() << " us"
                  << std::endl;
        // s closes at scope exit, sending SHUTDOWN and releasing VTCM.
    }
}

NNOPS_TEST(eltwise_hexagon_perf)
{
    Device& d = dev();
    auto bench = [&](DataType dt, const char* name, const char* cast, int64_t n,
                     size_t elem_size) {
        hexagon::Buffer ba, bb, bo;
        expect_ok(ba.allocate(d.session, static_cast<size_t>(n) * elem_size), "alloc a");
        expect_ok(bb.allocate(d.session, static_cast<size_t>(n) * elem_size), "alloc b");
        expect_ok(bo.allocate(d.session, static_cast<size_t>(n) * elem_size), "alloc out");
        if (dt == DataType::f32) {
            float* pa = static_cast<float*>(ba.data());
            float* pb = static_cast<float*>(bb.data());
            for (int64_t i = 0; i < n; ++i) { pa[i] = 1.0f; pb[i] = 2.0f; }
        } else {
            Half* pa = static_cast<Half*>(ba.data());
            Half* pb = static_cast<Half*>(bb.data());
            for (int64_t i = 0; i < n; ++i) {
                pa[i] = from_float_half(1.0f);
                pb[i] = from_float_half(2.0f);
            }
        }

        ComputeContext ctx;
        ctx.backend = Backend::Hexagon;
        ctx.hexagon_session = &d.session;
        HexagonBuffer bufs[3] = {ba.handle(), bb.handle(), bo.handle()};
        ctx.hexagon_buffers = bufs;
        ctx.hexagon_buffers_count = 3;
        int64_t shape[1] = {n};
        TensorView av(shape, dt, ba.data());
        TensorView bv(shape, dt, bb.data());
        TensorView ov(shape, dt, bo.data());
        EltwiseAttributes attrs;
        attrs.type = EltwiseType::Add;

        for (int i = 0; i < 5; ++i) {
            expect_ok(eltwise(attrs, ov, av, bv, ctx), "warmup");
        }
        const int iters = 50;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            expect_ok(eltwise(attrs, ov, av, bv, ctx), "bench");
        }
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        double bytes = 3.0 * static_cast<double>(n) * static_cast<double>(elem_size);
        double gbs = bytes / (us * 1e-6) / 1e9;
        std::cout << "  [perf] " << name << " add " << n << " elems: " << us << " us/op, "
                  << gbs << " GB/s (effective), DSP " << d.session.last_cycles()
                  << " us" << std::endl;

        if (dt == DataType::f32) {
            float* po = static_cast<float*>(bo.data());
            for (int64_t i = 0; i < n; ++i) {
                if (po[i] != 3.0f) {
                    throw std::runtime_error("perf output mismatch (f32)");
                }
            }
        } else {
            Half* po = static_cast<Half*>(bo.data());
            for (int64_t i = 0; i < n; ++i) {
                if (to_float(po[i]) != 3.0f) {
                    throw std::runtime_error("perf output mismatch (f16)");
                }
            }
        }
        (void)cast;
    };
    bench(DataType::f32, "f32", "", 1 << 20, sizeof(float));
    bench(DataType::f16, "f16", "", 1 << 21, sizeof(Half));
}
