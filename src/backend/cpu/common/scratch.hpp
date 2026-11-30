#pragma once
/// @file scratch.hpp
/// @brief RAII scratch allocation bound to a ComputeContext.
///
/// Operators take transient buffers from the caller's allocator
/// (ComputeContext::allocate / deallocate, see nnops/core/compute_context.hpp)
/// instead of a process-wide pool; these wrappers scope a block to one call so
/// every byte returns on exit. They hold a pointer to the context, which must
/// outlive them — always true inside compute().
///
/// ScratchArray is the operator-side replacement for std::vector so a per-call
/// request does not value-initialize its elements; call zero()/assign() when a
/// consumer relies on that.

#include "nnops/core/compute_context.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace nnops::backend::cpu {

/// RAII guard for one scratch block: frees it on destruction.
class ScratchPtr {
public:
    ScratchPtr() noexcept = default;
    explicit ScratchPtr(const ComputeContext& ctx) noexcept : ctx_(&ctx) {}
    explicit ScratchPtr(const ComputeContext& ctx, size_t bytes) : ctx_(&ctx) { reset(bytes); }
    ~ScratchPtr() { reset(); }

    ScratchPtr(const ScratchPtr&) = delete;
    ScratchPtr& operator=(const ScratchPtr&) = delete;

    ScratchPtr(ScratchPtr&& o) noexcept : ctx_(o.ctx_), ptr_(o.ptr_) { o.ptr_ = nullptr; }
    ScratchPtr& operator=(ScratchPtr&& o) noexcept
    {
        if (this != &o) {
            reset();
            ctx_ = o.ctx_;
            ptr_ = o.ptr_;
            o.ptr_ = nullptr;
        }
        return *this;
    }

    void* get() const noexcept { return ptr_; }
    template <class T> T* as() const noexcept { return static_cast<T*>(ptr_); }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    /// Free the block (if any) and clear the guard.
    void reset() noexcept
    {
        if (ptr_ != nullptr && ctx_ != nullptr) {
            ctx_->deallocate(ptr_);
        }
        ptr_ = nullptr;
    }

    /// Free any current block and allocate @p bytes from @p ctx.
    bool reset(const ComputeContext& ctx, size_t bytes)
    {
        reset();
        ctx_ = &ctx;
        ptr_ = ctx_->allocate(bytes != 0 ? bytes : 1);
        return ptr_ != nullptr;
    }

private:
    bool reset(size_t bytes)
    {
        reset();
        ptr_ = ctx_ != nullptr ? ctx_->allocate(bytes != 0 ? bytes : 1) : nullptr;
        return ptr_ != nullptr;
    }

    const ComputeContext* ctx_ = nullptr;
    void* ptr_ = nullptr;
};

/// Typed, uninitialized scratch array over a context-bound block.
template <class T> class ScratchArray {
public:
    ScratchArray() noexcept = default;
    explicit ScratchArray(const ComputeContext& ctx) noexcept : ctx_(&ctx) {}
    ScratchArray(const ComputeContext& ctx, size_t n) : ctx_(&ctx) { reset(n); }
    ~ScratchArray() { release(); }

    ScratchArray(const ScratchArray&) = delete;
    ScratchArray& operator=(const ScratchArray&) = delete;

    ScratchArray(ScratchArray&& o) noexcept : ctx_(o.ctx_), ptr_(o.ptr_), n_(o.n_)
    {
        o.ptr_ = nullptr;
        o.n_ = 0;
    }
    ScratchArray& operator=(ScratchArray&& o) noexcept
    {
        if (this != &o) {
            release();
            ctx_ = o.ctx_;
            ptr_ = o.ptr_;
            n_ = o.n_;
            o.ptr_ = nullptr;
            o.n_ = 0;
        }
        return *this;
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return n_; }
    bool empty() const noexcept { return n_ == 0; }
    T* begin() noexcept { return ptr_; }
    T* end() noexcept { return ptr_ + n_; }
    const T* begin() const noexcept { return ptr_; }
    const T* end() const noexcept { return ptr_ + n_; }
    T& operator[](size_t i) noexcept { return ptr_[i]; }
    const T& operator[](size_t i) const noexcept { return ptr_[i]; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    /// Attach the context used by reset()/release(). Only valid while the array
    /// owns no block; a struct member binds once the owning context resolves.
    void bind(const ComputeContext& ctx) noexcept { ctx_ = &ctx; }

    /// Free the block (if any) and clear the array.
    void reset() noexcept { release(); }

    /// Size the array, keeping the block when the size is unchanged.
    bool reset(size_t n)
    {
        if (n == n_ && (n == 0 || ptr_ != nullptr)) {
            return true;
        }
        release();
        if (n == 0) {
            return true;
        }
        if (ctx_ == nullptr) {
            return false;
        }
        ptr_ = static_cast<T*>(ctx_->allocate(n * sizeof(T)));
        if (ptr_ == nullptr) {
            return false;
        }
        n_ = n;
        return true;
    }

    /// Size the array and fill every element with @p v.
    void assign(size_t n, T v)
    {
        if (reset(n)) {
            std::fill_n(ptr_, n, v);
        }
    }
    /// Size the array and zero every element.
    void zero(size_t n) { assign(n, T{}); }

private:
    void release() noexcept
    {
        if (ptr_ != nullptr && ctx_ != nullptr) {
            ctx_->deallocate(ptr_);
        }
        ptr_ = nullptr;
        n_ = 0;
    }

    const ComputeContext* ctx_ = nullptr;
    T* ptr_ = nullptr;
    size_t n_ = 0;
};

} // namespace nnops::backend::cpu
