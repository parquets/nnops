#pragma once

#include "common/desc_span_api.hpp"
/// @file bench_harness.hpp
/// @brief Minimal benchmarking utilities for nnops.
///
/// No external dependencies. Uses std::chrono for timing.

#include "nnops/core/compute_context.hpp"
#include "nnops/core/status.hpp"
#include "pool_arena.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace nnops::test {

/// A failed status in a bench is a hard error: print where and abort, so a
/// broken shape query cannot be timed as if it had produced a buffer.
inline void check_ok(nnops::Status st, const char* what)
{
    if (!nnops::is_ok(st)) {
        std::fprintf(stderr, "bench: %s failed: %s\n", what, nnops::to_string(st));
        std::abort();
    }
}

/// A bench ComputeContext with the reference arena installed: per-call scratch
/// reuses the shared pool instead of hitting aligned new/delete every call.
inline nnops::ComputeContext bench_context()
{
    nnops::ComputeContext ctx;
    nnops::extras::install_pool_arena(ctx);
    return ctx;
}

/// The thread ladder a bench runs: NNOPS_BENCH_THREADS="1,4" pins it with the
/// same spelling the benches' private parsers use, otherwise the bench's own
/// default list stands.
inline std::vector<int> bench_thread_pin(std::vector<int> fallback)
{
    if (const char* env = std::getenv("NNOPS_BENCH_THREADS")) {
        std::vector<int> pinned;
        for (const char* p = env; *p;) {
            char* end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end != p && v > 0) {
                pinned.push_back(static_cast<int>(v));
            }
            p = (end != p) ? end : p + 1;
            if (*p == ',') {
                ++p;
            }
        }
        if (!pinned.empty()) {
            return pinned;
        }
    }
    return fallback;
}

struct BenchResult {
    std::string name;
    double elapsed_ms;
    int64_t iterations;
};

/// Run a benchmark function `iterations` times and report timing.
template <typename F>
BenchResult benchmark(const std::string& name, int64_t iterations, F&& fn) {
    auto start = std::chrono::high_resolution_clock::now();
    fn();
    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    return {name, ms, iterations};
}

inline void report_bench(const BenchResult& r) {
    std::cout << "  BENCH " << r.name
              << ": " << r.elapsed_ms << " ms"
              << " (" << r.iterations << " iters)" << std::endl;
}

// ---- benchmark registration (mirrors the test framework) ----
using BenchFn = std::function<void()>;

struct BenchEntry {
    std::string name;
    BenchFn fn;
};

inline std::vector<BenchEntry>& bench_registry() {
    static std::vector<BenchEntry> reg;
    return reg;
}

struct BenchRegistrar {
    BenchRegistrar(std::string name, BenchFn fn) {
        bench_registry().push_back({std::move(name), std::move(fn)});
    }
};

}  // namespace nnops::test

// The name is recorded too, so the runner can take an optional substring
// filter: `bench_matmul q4` runs only the Q4_1 cases.
#define NNOPS_BENCH(name) \
    static void _nnops_bench_##name(); \
    static ::nnops::test::BenchRegistrar _nnops_bench_reg_##name(#name, _nnops_bench_##name); \
    static void _nnops_bench_##name()
