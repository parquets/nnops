/// @file permute.cu
/// @brief CUDA Permute — a layout walk, plus a tiled transpose for the
///        permutations that have no contiguous run to walk.
///
/// The general case is `move_common.cuh`: output axis d reads input axis
/// perm[d], so the source layout is the input's stride array reordered and the
/// destination is compact. A row of the output is a run at one source stride,
/// which is why the walk stays cheap even when no axis lines up.
///
/// The exception is any permutation that groups into [prefix][A][B] ->
/// [prefix][B][A]: the innermost output axis then has the input's *row* stride,
/// so every element of a row lands in a different 128 B line. The last-two swap
/// (the transpose MatMul weights arrive in) and the [N,H,W,C] <-> [N,C,H,W]
/// pair the importer wraps around a convolution's channel-first view both have
/// that shape, and take a 32x32 shared-memory tile instead, one block per tile
/// per batch slice. The tile route needs both operands dense (it indexes slices
/// as `m*k`), and falls back to the walk when they are not.
///
/// f32, f16, bf16, s8, u8, s32 and s64 in, out at the same dtype — the
/// whole-element set the CPU's movement kernels carry. The transpose tile is a
/// byte move, so the integer types take it as readily as the floats.

#include "move_common.cuh"
#include "nnops/ops/permute.hpp"

namespace nnops::backend::cuda {
namespace {

// ============================================================
// Tiled transpose (last-two swap)
// ============================================================

constexpr int kTransposeTile = 32;
constexpr int kTransposeRows = 8;

template <class T>
__global__ void transpose_tile_kernel(const T* __restrict__ src, T* __restrict__ dst, int64_t m,
                                      int64_t k)
{
    __shared__ T tile[kTransposeTile][kTransposeTile + 1];

    const int tx = int(threadIdx.x);
    const int ty = int(threadIdx.y);
    const T* s = src + int64_t(blockIdx.z) * m * k;
    T* d = dst + int64_t(blockIdx.z) * m * k;
    const int64_t k0 = int64_t(blockIdx.x) * kTransposeTile;
    const int64_t m_tiles = (m + kTransposeTile - 1) / kTransposeTile;

    for (int64_t m_tile = blockIdx.y; m_tile < m_tiles; m_tile += gridDim.y) {
        const int64_t m0 = m_tile * kTransposeTile;

        for (int j = 0; j < kTransposeTile; j += kTransposeRows) {
            const int64_t r = m0 + ty + j;
            const int64_t c = k0 + tx;
            if (r < m && c < k) {
                tile[ty + j][tx] = s[r * k + c];
            }
        }
        __syncthreads();

        for (int j = 0; j < kTransposeTile; j += kTransposeRows) {
            const int64_t r = k0 + ty + j;
            const int64_t c = m0 + tx;
            if (r < k && c < m) {
                d[r * m + c] = tile[tx][ty + j];
            }
        }
        __syncthreads();
    }
}

/// The permutation as a 2-D transpose once its axes are grouped: a prefix of
/// axes that stay in place, then two consecutive runs of the input's axes that
/// the output swaps as whole blocks ([prefix][A][B] -> [prefix][B][A]).
///
/// This is the last-two swap, and also the channel-order pair the importer's
/// wrappers use — [N,H,W,C] -> [N,C,H,W] is [N][H*W][C] -> [N][C][H*W], where
/// grouping the axes is what turns a strided walk into one tile pass.
bool transpose_split(const PermuteAttributes& attrs, const TensorView& input,
                     int64_t& batch, int64_t& a, int64_t& b)
{
    const int64_t rank = input.rank();
    if (rank < 2 || static_cast<int64_t>(attrs.perm.size()) != rank) {
        return false;
    }
    int64_t p = 0;
    while (p < rank && attrs.perm[static_cast<size_t>(p)] == p) {
        ++p;
    }
    if (rank - p < 2) {
        return false;  // at most one axis moves: no transpose
    }
    for (int64_t s = p + 1; s < rank; ++s) {
        int64_t j = p;
        bool ok = true;
        for (int64_t i = s; i < rank && ok; ++i, ++j) {
            ok = attrs.perm[static_cast<size_t>(j)] == i;
        }
        for (int64_t i = p; i < s && ok; ++i, ++j) {
            ok = attrs.perm[static_cast<size_t>(j)] == i;
        }
        if (!ok) {
            continue;
        }
        batch = 1;
        for (int64_t i = 0; i < p; ++i) {
            batch *= input.shape(i);
        }
        a = 1;
        for (int64_t i = p; i < s; ++i) {
            a *= input.shape(i);
        }
        b = 1;
        for (int64_t i = s; i < rank; ++i) {
            b *= input.shape(i);
        }
        return a > 0 && b > 0;
    }
    return false;
}

/// The tiled route, when both operands are dense and the tile grid fits CUDA's
/// limits. Returns false to mean "use the layout walk".
template <class T>
bool try_transpose(const PermuteAttributes& attrs, const TensorView& input,
                   TensorView& output, cudaStream_t stream)
{
    if (input.rank() < 2) {
        return false;
    }
    if (!view_is_compact(input) || !view_is_compact(output)) {
        return false;
    }

    int64_t batch = 1, m = 0, k = 0;
    if (!transpose_split(attrs, input, batch, m, k)) {
        return false;
    }
    if (m == 0 || k == 0) {
        return true;
    }
    if (batch > 65535) {
        return false;
    }

    const dim3 grid(static_cast<unsigned>(ceil_div(k, int64_t(kTransposeTile))),
                    static_cast<unsigned>(std::min<int64_t>(
                        ceil_div(m, int64_t(kTransposeTile)), 65535)),
                    static_cast<unsigned>(batch));
    const dim3 block(kTransposeTile, kTransposeRows);
    transpose_tile_kernel<T><<<grid, block, 0, stream>>>(input.ptr<T>(), output.ptr<T>(), m, k);
    return true;
}

// ============================================================
// Entry
// ============================================================

template <class T>
Status permute_entry(const PermuteAttributes& attrs, TensorView& output, const TensorView& input,
                     cudaStream_t stream)
{
    const int64_t rank = input.rank();
    if (rank == 1) {
        const size_t bytes = static_cast<size_t>(input.numel()) * sizeof(T);
        if (bytes != 0) {
            CUDA_CHECK(cudaMemcpyAsync(output.ptr<T>(), input.ptr<T>(), bytes,
                                       cudaMemcpyDeviceToDevice, stream));
        }
        return Status::ok;
    }

    if (try_transpose<T>(attrs, input, output, stream)) {
        return cuda_launch_status();
    }

    int64_t dims[8], src_strides[8], dst_strides[8];
    fill_output_dims(output, dims);
    const int64_t total = output.numel();
    if (total == 0) {
        return Status::ok;
    }

    for (int64_t d = 0; d < rank; ++d) {
        src_strides[d] = input.stride_elems(attrs.perm[static_cast<size_t>(d)]);
        dst_strides[d] = output.stride_elems(d);
    }
    for (int64_t d = rank; d < 8; ++d) {
        src_strides[d] = 0;
        dst_strides[d] = 0;
    }

    MovePlan p;
    p.rank = rank;
    p.src = make_move_layout(dims, src_strides);
    p.dst = make_move_layout(dims, dst_strides);
    p.cols = dims[rank - 1];
    p.rows = total / p.cols;
    p.src_step = src_strides[rank - 1];
    p.dst_step = dst_strides[rank - 1];
    p.dst_compact = view_is_compact(output);
    for (int d = 0; d < 8; ++d) {
        p.dims[d] = dims[d];
        p.src_strides[d] = src_strides[d];
    }
    return launch_move(input.ptr<T>(), output.ptr<T>(), p, stream);
}

} // anonymous namespace

Status permute_cuda(const PermuteAttributes& attrs, TensorView& output,
                    std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const auto stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    return dispatch_move_dtype(inputs[0].data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        return permute_entry<T>(attrs, output, inputs[0], stream);
    });
}

} // namespace nnops::backend::cuda
