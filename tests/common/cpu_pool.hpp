#pragma once
/// @file bench_pool.hpp
/// @brief Which CpuBackend the multithreaded bench rows run on.
///
/// The benchmarks carry two interchangeable schedulers for the same hooks:
///
///   OpenMP        — a persistent team (nnops/core/openmp_backend.hpp), the
///                   backend an embedding application would normally install.
///   SimplePool    — one thread per call, spawned and joined inside
///                   parallel_for; measures the caller-side start-up too.
///
/// `NNOPS_BENCH_OMP` picks: unset or "1" uses OpenMP when the build has it,
/// "0"/"false" forces SimplePool. Both live in one binary, so the comparison is
/// same-instrument: the only variable is the backend. When the build has no
/// OpenMP the row falls back to SimplePool (and says so if it was asked for).

#include "nnops/core/compute_context.hpp"
#include "nnops/core/openmp_backend.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace nnops::test {

/// True when the benches should drive `ctx.cpu` with OpenMP.
inline bool bench_use_openmp() {
    static const bool use = [] {
        const char* s = std::getenv("NNOPS_BENCH_OMP");
        if (s != nullptr && (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0)) {
            return false;
        }
        if (!nnops::openmp_available()) {
            if (s != nullptr) {
                std::fprintf(stderr,
                             "NNOPS_BENCH_OMP is set but this build has no OpenMP "
                             "(configure with -DNNOPS_OPENMP=ON); using SimplePool\n");
            }
            return false;
        }
        return true;
    }();
    return use;
}

/// One line naming the backend, for the header of a threaded table.
inline const char* bench_pool_name() {
    return bench_use_openmp() ? "openmp" : "simple-pool";
}

/// The one multithreaded test/bench pool: OpenMP when the build has it and
/// the environment did not opt out, else one thread per parallel_for call.
/// Every bench and every bit-exact threading test drives this same object.
struct SimplePool {
    explicit SimplePool(int nthreads) : nthreads_(nthreads) {
        if (nnops::test::bench_use_openmp()) {
            cpu = nnops::openmp_backend(nthreads);
            return;
        }
        cpu.parallel_for = [this](int64_t begin, int64_t end, const ParallelForBody& body) {
            this->parallel_for(begin, end, body);
        };
        cpu.num_threads = [this]() { return nthreads_; };
        cpu.thread_id = []() { return current_thread_id_; };
    }

    void parallel_for(int64_t begin, int64_t end, const ParallelForBody& body) const {
        std::atomic<int64_t> next{begin};
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nthreads_));
        for (int t = 0; t < nthreads_; ++t) {
            workers.emplace_back([&, t]() {
                current_thread_id_ = t;
                for (;;) {
                    const int64_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= end) { break; }
                    body(i);
                }
            });
        }
        for (auto& w : workers) { w.join(); }
    }

    ComputeContext context() const {
        ComputeContext c;
        c.cpu = cpu;
        return c;
    }

    int nthreads_;
    CpuBackend cpu;
    inline static thread_local int current_thread_id_ = 0;
};

using BenchPool = SimplePool;

}  // namespace nnops::test
