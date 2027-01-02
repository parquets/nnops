#pragma once
/// @file tensor_view.hpp
/// @brief TensorView — a non-owning view of tensor data with shape, pitch, layout, and type metadata.
///
/// TensorView holds no memory; the caller owns the buffer. Shape is inline
/// (SmallVector, kMaxRank = 8), so construction never allocates.
///
/// Pitch model (like OpenCV cv::Mat::step[0]): pitch is the byte distance
/// between consecutive rows, a row being the innermost dimension; outer
/// dimensions are dense. Departures from "a row is elements × elem_size":
///  - block-packed dtypes (q4_0, q4_1, q8_0) have no per-element size —
///    data_type_size() is 0 and strides step in 18/20/34-byte blocks — so every
///    row/stride computation goes through data_type_row_bytes() /
///    data_type_stride_unit();
///  - NHWC/NDHWC keep C inside the row, so a row is one
///    spatial line: W pixels × C channels.
///
/// The default layout is Dense: the logical dims are the memory order, with no
/// channel-axis semantics. TensorDesc::row_pitch() aligns rows to 32 bytes by
/// default; a TensorView built with an explicit pitch accepts any value >= the
/// minimum.
///   Dense uint8,        W=70:    pitch = 96  (70 rounded up to a multiple of 32)
///   NHWC uint8,         W*C=56:  pitch = 64  (56 rounded up to a multiple of 32)

#include "nnops/core/data_type.hpp"
#include "nnops/core/tensor_layout.hpp"
#include "nnops/core/quant_params.hpp"
#include "nnops/detail/small_vector.hpp"
#include "nnops/detail/assert.hpp"

#include <cstdint>
#include <cstddef>
#include <span>

namespace nnops {

/// Lightweight tensor metadata (no data pointer, no ownership): the descriptor
/// the plan-time queries receive, analogous to TensorRT's PluginTensorDesc.
struct TensorDesc {
    static constexpr int64_t kMaxRank = 8;

    detail::SmallVector<int64_t, kMaxRank> dims;
    int64_t rank = 0;
    DataType dtype = DataType::f32;
    TensorLayout layout = TensorLayout::Dense;

    /// Row stride in units of data_type_stride_unit(); 0 = unknown, which
    /// consumers must treat as compact.
    int64_t row_stride_elems = 0;

    /// Logical element count (product of dims).
    int64_t numel() const noexcept {
        if (rank == 0) {
            return 1; // scalar = 1 element
        }
        int64_t n = 1;
        for (int64_t i = 0; i < rank; ++i) {
            n *= dims[static_cast<size_t>(i)];
        }
        return n;
    }

    /// Bytes for numel(), rounding the innermost dim up to whole blocks
    /// (q4_1, s4/u4); excludes per-row pitch padding — see storage_bytes().
    size_t nbytes() const noexcept {
        if (data_type_size(dtype) == 0) {
            if (rank <= 0) {
                return data_type_row_bytes(dtype, 1);
            }
            const int64_t cols = dims[static_cast<size_t>(rank - 1)];
            const int64_t rows = (cols > 0) ? numel() / cols : 0;
            return static_cast<size_t>(rows) * data_type_row_bytes(dtype, cols);
        }
        return static_cast<size_t>(numel()) * data_type_size(dtype);
    }

    /// Row pitch in bytes, aligned up to `alignment`.
    /// For rank < 2 this is the storage unit (element or block size).
    int64_t row_pitch(int64_t alignment = 32) const noexcept {
        if (rank < 2) {
            return static_cast<int64_t>(data_type_stride_unit(dtype));
        }
        // A rank-2 tensor has one pixel per row either way, so the channel-last
        // row is W*C only from rank 3 up.
        const int64_t row_elems = (is_channel_last(layout) && rank >= 3)
            ? dims[static_cast<size_t>(rank - 2)] *
                  dims[static_cast<size_t>(rank - 1)]
            : dims[static_cast<size_t>(rank - 1)];
        const int64_t row_bytes =
            static_cast<int64_t>(data_type_row_bytes(dtype, row_elems));
        return ((row_bytes + alignment - 1) / alignment) * alignment;
    }

    /// Actual storage size including default-aligned row pitch (32B).
    size_t storage_bytes(int64_t alignment = 32) const noexcept {
        if (rank < 2) {
            return nbytes();
        }
        const int64_t aligned_row = row_pitch(alignment);
        int64_t rows = 1;
        if (is_channel_last(layout)) {
            // [N][spatial…][W][C]: a row is one spatial line, so every axis
            // outside the two innermost multiplies the row count. At rank 2
            // there is no W axis: one row is one [N][C] pixel block.
            const int64_t outer = (rank >= 3) ? rank - 2 : 1;
            for (int64_t d = 0; d < outer; ++d) {
                rows *= dims[static_cast<size_t>(d)];
            }
        } else {
            // dims[1] merges into the row pitch only where it is a channel axis
            // of its own; at rank 2 it *is* the last dim, which row_pitch already
            // covers, so counting it here sizes the tensor by another factor of W.
            rows = dims[0];
            if (rank > 2) {
                rows *= dims[1];
            }
            for (int64_t d = 2; d < rank - 1; ++d) {
                rows *= dims[static_cast<size_t>(d)];
            }
        }
        return static_cast<size_t>(rows * aligned_row);
    }
};

class TensorView {
public:
    static constexpr int64_t kMaxRank = 8;

    // ---- Construction ----

    TensorView() = default;

    /// Dense (contiguous) view: pitch is one row's bytes, no padding.
    TensorView(std::span<const int64_t> shape, DataType dtype,
               void* data, TensorLayout layout = TensorLayout::Dense,
               QuantParams qp = {})
        : dtype_(dtype), layout_(layout), data_(data), quant_params_(qp)
    {
        NNOPS_ASSERT(shape.size() <= kMaxRank);
        rank_ = static_cast<int64_t>(shape.size());
        shape_ = shape;
        if (rank_ >= 2) {
            const int64_t row_elems =
                (is_channel_last(layout) && rank_ >= 3)
                    ? shape_[static_cast<size_t>(rank_ - 2)] *
                          shape_[static_cast<size_t>(rank_ - 1)]
                    : shape_[static_cast<size_t>(rank_ - 1)];
            pitch_ = static_cast<int64_t>(data_type_row_bytes(dtype, row_elems));
        } else if (rank_ == 1) {
            pitch_ = static_cast<int64_t>(data_type_stride_unit(dtype));
        } else {
            pitch_ = 0;
        }
    }

    /// View over padded/aligned data: `pitch` (bytes) may exceed the dense row size.
    TensorView(std::span<const int64_t> shape, DataType dtype,
               void* data, int64_t pitch,
               TensorLayout layout = TensorLayout::Dense,
               QuantParams qp = {})
        : dtype_(dtype), layout_(layout), data_(data), pitch_(pitch), quant_params_(qp)
    {
        NNOPS_ASSERT(shape.size() <= kMaxRank);
        rank_ = static_cast<int64_t>(shape.size());
        shape_ = shape;
        if (rank_ >= 2) {
            const int64_t row_elems = (is_channel_last(layout) && rank_ >= 3)
                ? shape_[static_cast<size_t>(rank_ - 2)] *
                      shape_[static_cast<size_t>(rank_ - 1)]
                : shape_[static_cast<size_t>(rank_ - 1)];
            const int64_t min_pitch =
                static_cast<int64_t>(data_type_row_bytes(dtype, row_elems));
            NNOPS_ASSERT(pitch_ >= min_pitch);
        }
    }

    // ---- Accessors ----

    int64_t rank() const noexcept { return rank_; }

    const int64_t* shape() const noexcept { return shape_.data(); }

    std::span<const int64_t> shape_span() const noexcept {
        return {shape_.data(), static_cast<size_t>(rank_)};
    }

    int64_t shape(int64_t dim) const noexcept {
        NNOPS_ASSERT(dim >= 0 && dim < rank_);
        return shape_[static_cast<size_t>(dim)];
    }

    /// Row pitch in bytes.
    int64_t pitch() const noexcept { return pitch_; }

    DataType data_type() const noexcept { return dtype_; }

    TensorLayout layout() const noexcept { return layout_; }

    const QuantParams& quant_params() const noexcept { return quant_params_; }

    /// s8/u8/s4/u4 with active scale/zp; f8 and the block-packed q4_0/q4_1/q8_0
    /// carry no QuantParams.
    bool is_quantized() const noexcept {
        return is_quantized_dtype(dtype_) && quant_params_.is_active();
    }

    template <typename T>
    T* ptr() noexcept { return static_cast<T*>(data_); }

    template <typename T>
    const T* ptr() const noexcept { return static_cast<const T*>(data_); }

    /// Pointer to the first element of row `row_id` (offset = row_id * pitch()).
    template <typename T>
    T* ptr(size_t row_id) noexcept {
        return reinterpret_cast<T*>(static_cast<char*>(data_) + row_id * static_cast<size_t>(pitch_));
    }

    template <typename T>
    const T* ptr(size_t row_id) const noexcept {
        return reinterpret_cast<const T*>(static_cast<const char*>(data_) + row_id * static_cast<size_t>(pitch_));
    }

    /// Logical element count (product of dims); storage_bytes() adds padding.
    int64_t numel() const noexcept {
        if (rank_ == 0) { return data_ != nullptr ? 1 : 0; }  // scalar=1, empty=0
        int64_t n = 1;
        for (int64_t i = 0; i < rank_; ++i) {
            n *= shape_[static_cast<size_t>(i)];
        }
        return n;
    }

    /// Buffer size in bytes including row pitch padding.
    size_t nbytes() const noexcept {
        return storage_bytes();
    }

    /// total_rows() × pitch; for rank < 2, one row's bytes.
    size_t storage_bytes() const noexcept {
        if (rank_ < 2) {
            return data_type_row_bytes(dtype_, numel());
        }
        return static_cast<size_t>(total_rows()) * static_cast<size_t>(pitch_);
    }

    bool is_empty() const noexcept { return data_ == nullptr; }

    /// Lightweight TensorDesc (no data pointer) for workspace queries.
    TensorDesc desc() const noexcept {
        TensorDesc d;
        d.rank = rank_;
        d.dims = shape_;
        d.dtype = dtype_;
        d.layout = layout_;
        if (rank_ >= 2) {
            const int64_t unit = static_cast<int64_t>(data_type_stride_unit(dtype_));
            d.row_stride_elems = (unit > 0) ? pitch_ / unit : 0;
        }
        return d;
    }

    // ---- Derived stride helpers (element counts, not bytes) ----

    /// Element stride for one step in `dim` (element counts, not bytes).
    /// The innermost dim steps one element; the second-innermost comes from
    /// pitch, so it may exceed shape[rank-1].
    int64_t stride_elems(int64_t dim) const noexcept {
        NNOPS_ASSERT(dim >= 0 && dim < rank_);
        // A channel-last layout's dims *are* its memory order: [N][spatial…][C].
        // C is innermost, a spatial step inside a row moves a whole C block, and
        // the outermost spatial axis is one row pitch (which a pitched view may
        // pad), so everything outside it steps by whole rows.
        if (is_channel_last(layout_)) {
            if (dim == rank_ - 1) { return 1; }
            if (dim == rank_ - 2) { return shape_[static_cast<size_t>(rank_ - 1)]; }
            int64_t s = row_stride_elems();
            for (int64_t i = rank_ - 3; i > dim; --i) {
                s *= shape_[static_cast<size_t>(i)];
            }
            return s;
        }
        if (dim == rank_ - 1) {
            return 1;
        }
        const int64_t unit = static_cast<int64_t>(data_type_stride_unit(dtype_));
        if (unit <= 0) { return 0; }  // no element/block storage unit (s4/u4)
        int64_t s = pitch_ / unit;
        if (dim == rank_ - 2) { return s; }
        for (int64_t i = rank_ - 3; i >= dim; --i) {
            s = shape_[static_cast<size_t>(i + 1)] * s;
        }
        return s;
    }

    /// Elements per row: pitch / data_type_stride_unit(); 1 for rank < 2.
    int64_t row_stride_elems() const noexcept {
        if (rank_ < 2) { return 1; }
        const int64_t unit = static_cast<int64_t>(data_type_stride_unit(dtype_));
        return (unit > 0) ? pitch_ / unit : 0;
    }

    // ---- Layout-aware accessors ----

    /// Channels per contiguously-stored block: a dense tensor keeps each channel
    /// as its own block (C), NHWC/NDHWC packs all of C into every pixel (one
    /// channel block per spatial position).
    int64_t num_channel_blocks() const noexcept {
        if (rank_ < 2) {
            return 1;
        }
        // A channel-last tensor keeps all of C inside every pixel: one block.
        // Any other order keeps each channel as its own block.
        return is_channel_last(layout_) ? 1 : shape_[1];
    }

    /// Element stride between channel blocks: row_stride_elems() × inner
    /// spatial dims (a channel-last tensor has one block, so the row stride).
    int64_t channel_block_stride_elems() const noexcept {
        if (rank_ < 3 || is_channel_last(layout_)) {
            return row_stride_elems();
        }
        int64_t s = row_stride_elems();
        for (int64_t d = 2; d < rank_ - 1; ++d) {
            s *= shape_[static_cast<size_t>(d)];
        }
        return s;
    }

    /// Flat row count: N × channel blocks × inner spatial dims (NHWC/NDHWC
    /// has no channel axis in the count).
    int64_t total_rows() const noexcept {
        if (rank_ < 1) {
            return 0;
        }
        if (is_channel_last(layout_)) {
            // [N][spatial…][W][C]: a row is one spatial line, so everything
            // outside the two innermost axes multiplies the count. A rank-2
            // tensor has no W axis: one row is one [N][C] pixel block.
            const int64_t outer = (rank_ >= 3) ? rank_ - 2 : 1;
            int64_t rows = 1;
            for (int64_t d = 0; d < outer; ++d) {
                rows *= shape_[static_cast<size_t>(d)];
            }
            return rows;
        }
        int64_t rows = shape_[0];  // N
        // Channel blocks only apply with spatial dims (rank >= 3): a rank-2
        // [N, C] has C as the last dim, so a row is the whole C block.
        if (rank_ >= 3) {
            rows *= num_channel_blocks();
        }
        for (int64_t d = 2; d < rank_ - 1; ++d) {
            rows *= shape_[static_cast<size_t>(d)];
        }
        return rows;
    }

private:
    detail::SmallVector<int64_t, kMaxRank> shape_;
    void* data_ = nullptr;
    int64_t pitch_ = 0;  // row pitch in bytes
    DataType dtype_ = DataType::f32;
    TensorLayout layout_ = TensorLayout::Dense;
    QuantParams quant_params_;  // scale / zero_point / granularity
    int64_t rank_ = 0;
};

namespace detail {
/// True when the view's axes are the storage order with no padding between
/// them, i.e. one flat index reaches every element by stride alone. A kernel
/// that assumes "the next group is one group-width further on" needs this: a
/// pitched row breaks that, and the pitch is only visible here. The CPU's
/// `is_compact_view` (src/backend/cpu/common/strided_walk.hpp) and the CUDA
/// movement kernels' `view_is_compact` (move_common.cuh) are the same
/// predicate; this one lives in `detail` beside the view so an operator entry
/// can ask it without pulling in either backend header.
inline bool view_is_compact(const TensorView& v)
{
    int64_t want = 1;
    for (int64_t d = v.rank() - 1; d >= 0; --d) {
        if (v.shape(d) != 1 && v.stride_elems(d) != want) {
            return false;
        }
        want *= v.shape(d);
    }
    return true;
}
}  // namespace detail


}  // namespace nnops
