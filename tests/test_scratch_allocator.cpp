/// @file test_scratch_allocator.cpp
/// @brief ComputeContext scratch hooks and the context-bound RAII wrappers.
///
/// The library owns no allocator: allocation is a caller hook
/// (ComputeContext::scratch). These tests pin the hook contract — 64-byte
/// alignment, the default fallback, the external arena path — and the
/// ScratchPtr/ScratchArray lifetime rules.

#include "nnops/core/compute_context.hpp"
#include "backend/cpu/common/scratch.hpp"
#include "pool_arena.hpp"
#include "common/test_harness.hpp"

#include <atomic>
#include <cstdint>
#include <new>
#include <thread>
#include <vector>

using nnops::ComputeContext;
using nnops::backend::cpu::ScratchArray;
using nnops::backend::cpu::ScratchPtr;

namespace {

constexpr size_t kAlign = ComputeContext::scratch_alignment;

inline bool aligned(void* p) { return (reinterpret_cast<uintptr_t>(p) % kAlign) == 0; }

/// An external arena that only counts calls: proves the context dispatches to
/// the installed allocator rather than an internal one.
struct CountingArena final : nnops::ScratchAllocator {
    std::atomic<uint64_t> allocs{0};
    std::atomic<uint64_t> frees{0};

    void* allocate(size_t bytes) override
    {
        allocs.fetch_add(1, std::memory_order_relaxed);
        return ::operator new(bytes != 0 ? bytes : 1, std::align_val_t{kAlign}, std::nothrow);
    }
    void deallocate(void* ptr) noexcept override
    {
        if (ptr == nullptr) {
            return;
        }
        frees.fetch_add(1, std::memory_order_relaxed);
        ::operator delete(ptr, std::align_val_t{kAlign});
    }
};

} // anonymous namespace

NNOPS_TEST(context_default_scratch_is_aligned_and_frees) {
    ComputeContext ctx;
    for (size_t size : {size_t{1}, size_t{64}, size_t{100}, size_t{1024},
                        size_t{65536}, size_t{4u * 1024u * 1024u}, size_t{40u * 1024u * 1024u}}) {
        void* p = ctx.allocate(size);
        NNOPS_EXPECT_TRUE(p != nullptr);
        NNOPS_EXPECT_TRUE(aligned(p));
        auto* bytes = static_cast<uint8_t*>(p);
        bytes[0] = 0xAB;
        if (size > 1) {
            bytes[size - 1] = 0xCD;
        }
        NNOPS_EXPECT_EQ(bytes[0], uint8_t{0xAB});
        if (size > 1) {
            NNOPS_EXPECT_EQ(bytes[size - 1], uint8_t{0xCD});
        }
        ctx.deallocate(p);
    }

    // A zero-byte request still yields a valid pointer, matching a real block.
    void* zero = ctx.allocate(0);
    NNOPS_EXPECT_TRUE(zero != nullptr);
    NNOPS_EXPECT_TRUE(aligned(zero));
    ctx.deallocate(zero);
    ctx.deallocate(nullptr); // no-op
}

NNOPS_TEST(context_dispatches_to_installed_arena) {
    CountingArena arena;
    ComputeContext ctx;
    ctx.scratch = &arena;

    {
        ScratchArray<int32_t> a(ctx, 256);
        NNOPS_EXPECT_TRUE(static_cast<bool>(a));
        NNOPS_EXPECT_EQ(a.size(), size_t{256});
        NNOPS_EXPECT_TRUE(aligned(a.data()));
        a[0] = 7;
        a[255] = 9;
        NNOPS_EXPECT_EQ(a[0], int32_t{7});
        NNOPS_EXPECT_EQ(a[255], int32_t{9});
        NNOPS_EXPECT_EQ(arena.allocs.load(), uint64_t{1});
        NNOPS_EXPECT_EQ(arena.frees.load(), uint64_t{0});
    }
    NNOPS_EXPECT_EQ(arena.frees.load(), uint64_t{1});

    {
        ScratchPtr p(ctx, 4096);
        NNOPS_EXPECT_TRUE(static_cast<bool>(p));
        NNOPS_EXPECT_TRUE(aligned(p.get()));
        NNOPS_EXPECT_EQ(arena.allocs.load(), uint64_t{2});
    }
    NNOPS_EXPECT_EQ(arena.frees.load(), uint64_t{2});
}

NNOPS_TEST(scratch_array_binds_then_resets) {
    CountingArena arena;
    ComputeContext ctx;
    ctx.scratch = &arena;

    ScratchArray<float> a(ctx);
    NNOPS_EXPECT_TRUE(a.empty());
    NNOPS_EXPECT_TRUE(a.reset(16));
    NNOPS_EXPECT_EQ(a.size(), size_t{16});
    a.zero(16);
    for (size_t i = 0; i < a.size(); ++i) {
        NNOPS_EXPECT_EQ(a[i], 0.0f);
    }
    a.assign(4, 2.5f);
    NNOPS_EXPECT_EQ(a.size(), size_t{4});
    NNOPS_EXPECT_EQ(a[3], 2.5f);

    // Same size keeps the block; a different size returns and reallocates.
    float* same = a.data();
    NNOPS_EXPECT_TRUE(a.reset(4));
    NNOPS_EXPECT_EQ(a.data(), same);

    // Moving transfers ownership; the source must not free it.
    const uint64_t frees_before = arena.frees.load();
    ScratchArray<float> moved(std::move(a));
    NNOPS_EXPECT_EQ(a.data(), static_cast<float*>(nullptr));
    NNOPS_EXPECT_EQ(moved.size(), size_t{4});
    NNOPS_EXPECT_EQ(arena.frees.load(), frees_before);
    moved.reset();
    NNOPS_EXPECT_EQ(arena.frees.load(), frees_before + 1);

    // An unbound array cannot allocate.
    ScratchArray<int> unbound;
    NNOPS_EXPECT_TRUE(!unbound.reset(8));
}

NNOPS_TEST(scratch_ptr_reallocates_and_moves) {
    CountingArena arena;
    ComputeContext ctx;
    ctx.scratch = &arena;

    ScratchPtr p(ctx, 128);
    NNOPS_EXPECT_TRUE(p.get() != nullptr);
    NNOPS_EXPECT_TRUE(p.reset(ctx, 8192));
    NNOPS_EXPECT_TRUE(aligned(p.get()));

    ScratchPtr moved(std::move(p));
    NNOPS_EXPECT_EQ(p.get(), static_cast<void*>(nullptr));
    NNOPS_EXPECT_TRUE(moved.get() != nullptr);

    moved = ScratchPtr(ctx, 256);
    NNOPS_EXPECT_TRUE(moved.get() != nullptr);
    moved.reset();
    NNOPS_EXPECT_TRUE(!moved);
}

NNOPS_TEST(pool_arena_reuses_blocks_and_releases) {
    nnops::extras::PoolArena arena;
    arena.release_all();

    void* p1 = arena.allocate(4096);
    NNOPS_EXPECT_TRUE(p1 != nullptr);
    NNOPS_EXPECT_TRUE(aligned(p1));
    NNOPS_EXPECT_EQ(arena.live_bytes(), size_t{4096});
    arena.deallocate(p1);
    NNOPS_EXPECT_EQ(arena.live_bytes(), size_t{0});
    NNOPS_EXPECT_EQ(arena.pooled_bytes(), size_t{4096});

    // Same size class: the next request recycles the same block.
    void* p2 = arena.allocate(4096);
    NNOPS_EXPECT_EQ(p1, p2);
    arena.deallocate(p2);

    arena.release_all();
    NNOPS_EXPECT_EQ(arena.pooled_bytes(), size_t{0});

    // Oversize requests bypass the free lists and are returned directly.
    void* big = arena.allocate(40u * 1024u * 1024u);
    NNOPS_EXPECT_TRUE(big != nullptr);
    NNOPS_EXPECT_TRUE(aligned(big));
    arena.deallocate(big);
    NNOPS_EXPECT_EQ(arena.live_bytes(), size_t{0});
    NNOPS_EXPECT_EQ(arena.pooled_bytes(), size_t{0});
}

NNOPS_TEST(pool_arena_is_thread_safe) {
    nnops::extras::PoolArena arena;
    ComputeContext ctx;
    ctx.scratch = &arena;

    constexpr int kThreads = 8;
    constexpr int kIters = 500;
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&] {
            for (int i = 0; i < kIters; ++i) {
                ScratchPtr p(ctx, static_cast<size_t>(64 + (i % 17) * 128));
                if (p.get() == nullptr) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                p.as<uint8_t>()[0] = 1;
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    NNOPS_EXPECT_EQ(failures.load(), 0);
    NNOPS_EXPECT_EQ(arena.live_bytes(), size_t{0});
    arena.release_all();
    NNOPS_EXPECT_EQ(arena.pooled_bytes(), size_t{0});
}
