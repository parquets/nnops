#pragma once
/// @file pool_arena.hpp
/// @brief Reference external ScratchAllocator for the CPU backend.
///
/// The operator library owns no scratch allocator: callers install one through
/// ComputeContext::scratch and may use whatever strategy their application
/// wants. This one — size-class free lists behind a mutex, 64-byte aligned
/// blocks, bounded retention — is kept outside the library as a convenience for
/// the models, the benchmarks and embedding applications. It is header-only and
/// no operator includes it.
///
/// Usage:
///   nnops::ComputeContext ctx;
///   nnops::extras::install_pool_arena(ctx);   // or a process-wide shared arena
///   op.compute(output, inputs, ctx, nullptr);

#include "nnops/core/compute_context.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <new>

namespace nnops::extras {

class PoolArena final : public nnops::ScratchAllocator {
public:
    static constexpr size_t kAlign = nnops::ComputeContext::scratch_alignment;
    static constexpr size_t kMinClass = 64;
    static constexpr size_t kMaxClass = 32u * 1024u * 1024u;
    static constexpr size_t kMaxPooledBytes = 64u * 1024u * 1024u;
    static constexpr int kNumClasses = 20;

    PoolArena() = default;
    ~PoolArena() override { release_all(); }

    PoolArena(const PoolArena&) = delete;
    PoolArena& operator=(const PoolArena&) = delete;

    void* allocate(size_t bytes) override
    {
        const size_t cls = class_size(bytes);
        if (cls == 0) {
            Block* b = make_block(bytes, 0);
            if (b == nullptr) {
                return nullptr;
            }
            std::lock_guard<std::mutex> lock(mutex_);
            live_bytes_ += bytes;
            return b + 1;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        const int i = class_index(cls);
        Block* b = free_[i];
        if (b != nullptr) {
            free_[i] = b->next;
            pooled_bytes_ -= cls;
            --pooled_blocks_;
        } else {
            b = make_block(cls, 1);
            if (b == nullptr) {
                return nullptr;
            }
        }
        live_bytes_ += cls;
        return b + 1;
    }

    void deallocate(void* ptr) noexcept override
    {
        if (ptr == nullptr) {
            return;
        }
        Block* b = static_cast<Block*>(ptr) - 1;
        const size_t size = b->size;
        if (!b->pooled) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                live_bytes_ -= size;
            }
            destroy_block(b);
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        live_bytes_ -= size;
        if (pooled_bytes_ + size > kMaxPooledBytes) {
            destroy_block(b);
            return;
        }
        const int i = class_index(size);
        b->next = free_[i];
        free_[i] = b;
        pooled_bytes_ += size;
        ++pooled_blocks_;
    }

    /// Return every pooled (free) block to the OS.
    void release_all() noexcept
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (Block*& head : free_) {
            while (head != nullptr) {
                Block* next = head->next;
                destroy_block(head);
                head = next;
            }
        }
        pooled_bytes_ = 0;
        pooled_blocks_ = 0;
    }

    /// Bytes currently handed out to callers.
    size_t live_bytes() const noexcept
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return live_bytes_;
    }
    /// Bytes currently sitting in the free lists.
    size_t pooled_bytes() const noexcept
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return pooled_bytes_;
    }
    /// Blocks currently sitting in the free lists.
    size_t pooled_blocks() const noexcept
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return pooled_blocks_;
    }

private:
    struct alignas(kAlign) Block {
        Block* next;
        size_t size;     // payload bytes
        uint32_t pooled; // 1 = recyclable size class, 0 = direct oversize
        uint32_t magic;
    };
    static_assert(sizeof(Block) == kAlign, "header must keep the payload aligned");

    static constexpr uint32_t kMagic = 0x4E4E4F50u; // "NNOP"

    static size_t class_size(size_t bytes) noexcept
    {
        if (bytes > kMaxClass) {
            return 0;
        }
        if (bytes < kMinClass) {
            bytes = kMinClass;
        }
        return std::bit_ceil(bytes);
    }
    static int class_index(size_t cls) noexcept
    {
        return static_cast<int>(std::countr_zero(cls) - std::countr_zero(kMinClass));
    }
    static Block* make_block(size_t payload, uint32_t pooled) noexcept
    {
        auto* b = static_cast<Block*>(
            ::operator new(sizeof(Block) + payload, std::align_val_t{kAlign}, std::nothrow));
        if (b != nullptr) {
            b->next = nullptr;
            b->size = payload;
            b->pooled = pooled;
            b->magic = kMagic;
        }
        return b;
    }
    static void destroy_block(Block* b) noexcept
    {
        ::operator delete(b, std::align_val_t{kAlign});
    }

    mutable std::mutex mutex_;
    std::array<Block*, kNumClasses> free_{};
    size_t live_bytes_ = 0;
    size_t pooled_bytes_ = 0;
    size_t pooled_blocks_ = 0;
};

/// The process-wide arena the models and benchmarks install by default.
inline PoolArena& shared_pool_arena()
{
    static PoolArena arena;
    return arena;
}

/// Point @p ctx at the shared arena.
inline void install_pool_arena(nnops::ComputeContext& ctx) noexcept
{
    ctx.scratch = &shared_pool_arena();
}

} // namespace nnops::extras
