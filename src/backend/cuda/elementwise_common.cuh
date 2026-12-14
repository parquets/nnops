/// @file elementwise_common.cuh
/// @brief The row/flat geometry and vector loop every elementwise operator
///        shares (Activation, Unary, Eltwise, Clamp).
///
/// A rank-1 (or scalar) tensor runs the flat grid; a higher-rank tensor walks
/// rows of the last logical axis (for an NHWC/NDHWC view, the spatial line
/// `W·C`). The vector loop moves one 16 B lane per thread step whenever every
/// row base is 16 B aligned, and the scalar loop covers the tail and unaligned
/// rows.

#pragma once

#include "cuda_common.cuh"
#include "nnops/core/tensor_view.hpp"

#include <algorithm>

namespace nnops::backend::cuda {
namespace elem {

/// One elementwise call's launch geometry.
struct Geometry {
    bool flat = true;
    int64_t total = 0;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t in_ld = 0;
    int64_t out_ld = 0;
    unsigned grid = 1;
    int block = kCudaBlockSize;
};

inline Geometry make_geometry(const TensorView& in, const TensorView& out, int vec)
{
    Geometry g;
    g.total = in.numel();
    const int64_t rank = in.rank();
    if (rank <= 1) {
        g.flat = true;
        g.rows = 1;
        g.cols = g.total;
        g.in_ld = g.total;
        g.out_ld = g.total;
        const int64_t blocks = ceil_div(g.total, int64_t(kCudaBlockSize) * vec);
        g.grid = static_cast<unsigned>(std::max<int64_t>(blocks, 1));
        return g;
    }
    g.flat = false;
    g.cols = (rank >= 3 && is_channel_last(in.layout())) ? in.shape(rank - 2) * in.shape(rank - 1)
                                                         : in.shape(rank - 1);
    g.rows = in.total_rows();
    g.in_ld = in.row_stride_elems();
    g.out_ld = out.row_stride_elems();
    g.block = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(g.cols, kCudaBlockSize)));
    g.grid = static_cast<unsigned>(std::max<int64_t>(g.rows, 1));
    return g;
}

template <class T> constexpr int vec_width() noexcept
{
    return int(16 / sizeof(T));
}

/// One unary vector+scalar run over `n` elements: `op` maps f32 to f32, and
/// `add_to` accumulates onto the destination after the op, matching every
/// elementwise operator's contract.
template <class T, class Op>
__device__ inline void unary_run(const T* __restrict__ in, T* __restrict__ out, int64_t n,
                                 int64_t vec_end, int64_t tid, int64_t nth, bool add_to,
                                 const Op& op)
{
    constexpr int VEC = vec_width<T>();
    for (int64_t i = tid * VEC; i < vec_end; i += nth * VEC) {
        float v[VEC];
        load_channels<T, VEC>(in + i, v);
#pragma unroll
        for (int k = 0; k < VEC; ++k) {
            v[k] = op(v[k]);
        }
        if (add_to) {
            float o[VEC];
            load_channels<T, VEC>(out + i, o);
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                v[k] += o[k];
            }
        }
        store_channels<T, VEC>(out + i, v);
    }
    for (int64_t i = vec_end + tid; i < n; i += nth) {
        float r = op(s_load(in + i));
        if (add_to) {
            r += s_load(out + i);
        }
        s_store(out + i, r);
    }
}

} // namespace elem
} // namespace nnops::backend::cuda
