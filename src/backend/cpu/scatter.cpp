/// @file scatter.cpp
/// @brief CPU ScatterElements / ScatterND — copy data, then write the updates.
///
/// The output starts as a copy of data (a logical walk, so pitch and layout are
/// carried by the strides), then every index tuple writes its element or slice.
/// The index range is checked before the walk for the same reason as Gather:
/// the parallel body cannot fail mid-stream.

#include "nnops/ops/scatter.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/detail/shape_inference.hpp"
#include "common/strided_walk.hpp"
#include "common/dtype_dispatch.hpp"
#include "nnops/detail/simd/simd.hpp"

#include <algorithm>
#include <cstring>

#include <cstdint>
#include <type_traits>
#include <utility>

namespace nnops::backend::cpu {

namespace {

template <typename T> inline void apply_reduction(T* dst, const T* src, ScatterReduction red)
{
    if (red == ScatterReduction::None) {
        *dst = *src;
        return;
    }
    if constexpr (std::is_same_v<T, half>) {
        const float d = simd::s_load(dst);
        const float s = simd::s_load(src);
        simd::s_store(dst, red == ScatterReduction::Add ? d + s : d * s);
    } else {
        *dst = (red == ScatterReduction::Add) ? static_cast<T>(*dst + *src) :
                                                static_cast<T>(*dst * *src);
    }
}

/// True when axes [from_dim, rank) are one physically contiguous run.
inline bool tail_dense(const TensorView& v, int64_t from_dim)
{
    int64_t want = 1;
    for (int64_t d = v.rank() - 1; d >= from_dim; --d) {
        if (v.shape(d) != 1 && v.stride_elems(d) != want) {
            return false;
        }
        want *= v.shape(d);
    }
    return true;
}

template <typename T>
void copy_logical(const TensorView& src, TensorView& dst, const ComputeContext& ctx)
{
    // The output starts as a copy of `data`, and both are usually plain dense
    // tensors: that is one memcpy, not a per-element stride walk. It is split
    // across the pool — a KV-cache scatter first copies the whole cache.
    if (shared_dense_tail(src, dst).run == src.numel()) {
        constexpr int64_t kChunk = int64_t{1} << 16;
        const int64_t total = src.numel();
        const int64_t chunks = (total + kChunk - 1) / kChunk;
        const T* sp = src.ptr<T>();
        T* dp = dst.ptr<T>();
        ctx.cpu.run(0, chunks, [&](int64_t c) {
            const int64_t off = c * kChunk;
            const int64_t n = std::min(kChunk, total - off);
            std::memcpy(dp + off, sp + off, static_cast<size_t>(n) * sizeof(T));
        });
        return;
    }

    int64_t dims[8], sstr[8], dstr[8];
    for (int64_t d = 0; d < src.rank(); ++d) {
        dims[d] = src.shape(d);
        sstr[d] = src.stride_elems(d);
        dstr[d] = dst.stride_elems(d);
    }
    const T* sp = src.ptr<T>();
    T* dp = dst.ptr<T>();
    walk_logical(dims, src.rank(), src.numel(), ctx, [&](const int64_t* o) {
        dp[flat_offset(o, dstr, src.rank())] = sp[flat_offset(o, sstr, src.rank())];
    });
}

template <typename I> bool scatter_elements_indices_valid(const TensorView& indices, int64_t limit)
{
    const I* p = indices.ptr<I>();
    int64_t st[8];
    logical_strides(indices, st);
    int64_t dims[8];
    for (int64_t d = 0; d < indices.rank(); ++d) {
        dims[d] = indices.shape(d);
    }

    const int64_t n = indices.numel();
    int64_t idx[8] = {};
    int64_t off = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t v = static_cast<int64_t>(p[off]);
        if (v < -limit || v >= limit) {
            return false;
        }
        for (int64_t d = indices.rank() - 1; d >= 0; --d) {
            ++idx[d];
            off += st[d];
            if (idx[d] < dims[d]) {
                break;
            }
            idx[d] = 0;
            off -= st[d] * dims[d];
        }
    }
    return true;
}

template <typename I>
bool scatter_nd_indices_valid(const TensorView& indices, const TensorView& data)
{
    const I* p = indices.ptr<I>();
    const int64_t qr = indices.rank();
    const int64_t k = indices.shape(qr - 1);
    const int64_t tuples = indices.numel() / k;

    int64_t st[8];
    logical_strides(indices, st);
    const int64_t last_stride = st[qr - 1];

    int64_t dims[8];
    for (int64_t d = 0; d < qr - 1; ++d) {
        dims[d] = indices.shape(d);
    }
    int64_t idx[8] = {};
    int64_t base = 0;
    for (int64_t t = 0; t < tuples; ++t) {
        for (int64_t j = 0; j < k; ++j) {
            const int64_t v = static_cast<int64_t>(p[base + j * last_stride]);
            const int64_t limit = data.shape(j);
            if (v < -limit || v >= limit) {
                return false;
            }
        }
        for (int64_t d = qr - 2; d >= 0; --d) {
            ++idx[d];
            base += st[d];
            if (idx[d] < dims[d]) {
                break;
            }
            idx[d] = 0;
            base -= st[d] * dims[d];
        }
    }
    return true;
}

template <typename T, typename I>
void scatter_elements_impl(const ScatterElementsAttributes& attrs, TensorView& output,
                           const TensorView& data, const TensorView& indices,
                           const TensorView& updates, const ComputeContext& ctx)
{
    copy_logical<T>(data, output, ctx);

    const int64_t rank = data.rank();
    const int64_t axis = resolve_axis(attrs.axis, rank);

    int64_t istr[8], ustr[8], ostr[8], idims[8];
    logical_strides(indices, istr);
    logical_strides(updates, ustr);
    logical_strides(output, ostr);
    for (int64_t d = 0; d < rank; ++d) {
        idims[d] = indices.shape(d);
    }

    const I* iptr = indices.ptr<I>();
    const T* uptr = updates.ptr<T>();
    T* optr = output.ptr<T>();

    walk_logical(idims, rank, indices.numel(), ctx, [&](const int64_t* o) {
        int64_t io = 0, oo = 0;
        for (int64_t d = 0; d < rank; ++d) {
            io += o[d] * istr[d];
            if (d != axis) {
                oo += o[d] * ostr[d];
            }
        }
        int64_t k = static_cast<int64_t>(iptr[io]);
        if (k < 0) {
            k += data.shape(axis);
        }
        oo += k * ostr[axis];

        apply_reduction(&optr[oo], &uptr[flat_offset(o, ustr, rank)], attrs.reduction);
    });
}

template <typename T, typename I>
void scatter_nd_impl(const ScatterNDAttributes& attrs, TensorView& output, const TensorView& data,
                     const TensorView& indices, const TensorView& updates,
                     const ComputeContext& ctx)
{
    copy_logical<T>(data, output, ctx);

    const int64_t qr = indices.rank();
    const int64_t k = indices.shape(qr - 1);
    int64_t inner = 1;
    for (int64_t d = k; d < data.rank(); ++d) {
        inner *= data.shape(d);
    }
    const int64_t tuples = indices.numel() / k;

    int64_t istr[8], ostr[8];
    logical_strides(indices, istr);
    // The writes land in `output`, whose strides need not be `data`'s: a pitched
    // source and a compact output describe the same logical tensor but not the
    // same offsets.
    logical_strides(output, ostr);
    const int64_t last_stride = istr[qr - 1];

    // The inner slice of the output and of the updates share the same index
    // math: both have data[k:] trailing axes with the same extents.
    int64_t inner_ostr[8], inner_ustr[8];
    int64_t trailing_dims[8];
    const int64_t inner_rank = data.rank() - k;
    logical_strides(updates, inner_ustr);
    for (int64_t d = 0; d < inner_rank; ++d) {
        inner_ostr[d] = ostr[k + d];
        trailing_dims[d] = data.shape(k + d);
    }

    const I* iptr = indices.ptr<I>();
    const T* uptr = updates.ptr<T>();
    T* optr = output.ptr<T>();

    // A plain scatter writes whole contiguous slices, so the inner block moves
    // as one copy (a KV-cache row write); a reduction still visits elements.
    const int64_t tuple_rank = qr - 1;
    const bool copy_inner = (attrs.reduction == ScatterReduction::None) &&
                            tail_dense(data, k) && tail_dense(updates, tuple_rank) &&
                            tail_dense(output, k) && inner > 0;
    const size_t inner_bytes = static_cast<size_t>(inner) * sizeof(T);

    int64_t dims[8];
    for (int64_t d = 0; d < qr - 1; ++d) {
        dims[d] = indices.shape(d);
    }

    int64_t idx[8] = {};
    int64_t base = 0;
    for (int64_t t = 0; t < tuples; ++t) {
        int64_t ds = 0;
        for (int64_t j = 0; j < k; ++j) {
            int64_t v = static_cast<int64_t>(iptr[base + j * last_stride]);
            if (v < 0) {
                v += data.shape(j);
            }
            ds += v * ostr[j];
        }
        const int64_t us = flat_offset(idx, inner_ustr, tuple_rank);

        if (copy_inner) {
            std::memcpy(optr + ds, uptr + us, inner_bytes);
        } else {
            int64_t inner_idx[8] = {};
            int64_t io = 0, uo = 0;
            for (int64_t m = 0; m < inner; ++m) {
                apply_reduction(&optr[ds + io], &uptr[us + uo], attrs.reduction);
                for (int64_t d = inner_rank - 1; d >= 0; --d) {
                    ++inner_idx[d];
                    io += inner_ostr[d];
                    uo += inner_ustr[tuple_rank + d];
                    if (inner_idx[d] < trailing_dims[d]) {
                        break;
                    }
                    inner_idx[d] = 0;
                    io -= inner_ostr[d] * trailing_dims[d];
                    uo -= inner_ustr[tuple_rank + d] * trailing_dims[d];
                }
            }
        }

        for (int64_t d = tuple_rank - 1; d >= 0; --d) {
            ++idx[d];
            base += istr[d];
            if (idx[d] < dims[d]) {
                break;
            }
            idx[d] = 0;
            base -= istr[d] * dims[d];
        }
    }
}

} // anonymous namespace

Status scatter_elements_cpu(const ScatterElementsAttributes& attrs, TensorView& output,
                            std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto& data = inputs[0];
    const auto& indices = inputs[1];
    const auto& updates = inputs[2];
    const int64_t axis = resolve_axis(attrs.axis, data.rank());
    const int64_t limit = data.shape(axis);

    bool dispatched = false;
    if (indices.data_type() == DataType::s64) {
        if (!scatter_elements_indices_valid<int64_t>(indices, limit)) {
            return Status::invalid_argument;
        }
        dispatched = for_each_data_type(data.data_type(), [&](auto tag) {
            using T = typename decltype(tag)::type;
            scatter_elements_impl<T, int64_t>(attrs, output, data, indices, updates, ctx);
        });
    } else {
        if (!scatter_elements_indices_valid<int32_t>(indices, limit)) {
            return Status::invalid_argument;
        }
        dispatched = for_each_data_type(data.data_type(), [&](auto tag) {
            using T = typename decltype(tag)::type;
            scatter_elements_impl<T, int32_t>(attrs, output, data, indices, updates, ctx);
        });
    }
    return dispatched ? Status::ok : Status::unsupported;
}

Status scatter_nd_cpu(const ScatterNDAttributes& attrs, TensorView& output,
                      std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto& data = inputs[0];
    const auto& indices = inputs[1];
    const auto& updates = inputs[2];

    bool dispatched = false;
    if (indices.data_type() == DataType::s64) {
        if (!scatter_nd_indices_valid<int64_t>(indices, data)) {
            return Status::invalid_argument;
        }
        dispatched = for_each_data_type(data.data_type(), [&](auto tag) {
            using T = typename decltype(tag)::type;
            scatter_nd_impl<T, int64_t>(attrs, output, data, indices, updates, ctx);
        });
    } else {
        if (!scatter_nd_indices_valid<int32_t>(indices, data)) {
            return Status::invalid_argument;
        }
        dispatched = for_each_data_type(data.data_type(), [&](auto tag) {
            using T = typename decltype(tag)::type;
            scatter_nd_impl<T, int32_t>(attrs, output, data, indices, updates, ctx);
        });
    }
    return dispatched ? Status::ok : Status::unsupported;
}

} // namespace nnops::backend::cpu
