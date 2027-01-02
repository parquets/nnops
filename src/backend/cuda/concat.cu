/// @file concat.cu
/// @brief CUDA Concat — one layout walk per input, each writing its own band of
///        the output.
///
/// The concat axis is the only place the inputs disagree: input i owns the
/// output range [offset, offset + dim_i) on that axis, which is a base offset
/// of `offset * out.stride(axis)` and nothing else. So the call is one
/// `move_common.cuh` walk per input, over that input's own extents and strides
/// with the output's strides — pitch on either side needs no special case, and
/// a rank-1 concat is a flat copy of each input into the running position.
///
/// f32, f16, bf16, s8, u8, s32 and s64 in, out at the same dtype — the
/// whole-element set the CPU's movement kernels carry.

#include "move_common.cuh"
#include "nnops/ops/concat.hpp"

namespace nnops::backend::cuda {
namespace {

template <class T>
Status concat_entry(const ConcatAttributes& attrs, TensorView& output,
                    std::span<const TensorView> inputs, cudaStream_t stream)
{
    const int64_t rank = output.rank();
    T* dst = output.ptr<T>();

    if (rank < 2) {
        int64_t off = 0;
        for (const auto& in : inputs) {
            const size_t bytes = static_cast<size_t>(in.numel()) * sizeof(T);
            if (bytes != 0) {
                CUDA_CHECK(cudaMemcpyAsync(dst + off, in.ptr<T>(), bytes, cudaMemcpyDeviceToDevice,
                                           stream));
            }
            off += in.numel();
        }
        return Status::ok;
    }

    const int64_t ax = attrs.axis < 0 ? attrs.axis + rank : attrs.axis;
    int64_t dst_strides[8];
    fill_view_strides(output, dst_strides);

    int64_t band = 0;
    for (const auto& in : inputs) {
        const int64_t total = in.numel();
        if (total != 0) {
            // Both sides dense: every block of equal leading coordinates is one
            // contiguous run on each side, so the operand is `outer` copies of a
            // slab. This is the shifted-window roll (slice + concat of the very
            // same buffer) and the patch merge, and one copy each is what they
            // want — the row walk would take a block per row for the same bytes.
            int64_t slab_outer = 1;
            for (int64_t d = 0; d < ax; ++d) {
                slab_outer *= in.shape(d);
            }
            const int64_t src_slab = total / slab_outer;
            // A slab has to be worth a launch: concatenating on a late axis
            // leaves one copy per leading coordinate, which is the row walk
            // spelled worse.
            if (view_is_compact(in) && view_is_compact(output) &&
                slab_outer <= 8 &&
                static_cast<size_t>(src_slab) * sizeof(T) >= (1u << 14)) {
                const int64_t dst_slab = output.numel() / slab_outer;
                const int64_t dst_off = band * output.stride_elems(ax);
                for (int64_t o = 0; o < slab_outer; ++o) {
                    const size_t bytes =
                        static_cast<size_t>(src_slab) * sizeof(T);
                    CUDA_CHECK(cudaMemcpyAsync(
                        dst + dst_off + o * dst_slab,
                        in.ptr<T>() + o * src_slab, bytes,
                        cudaMemcpyDeviceToDevice, stream));
                }
                band += in.shape(ax);
                continue;
            }
            int64_t dims[8], src_strides[8];
            for (int64_t d = 0; d < rank; ++d) {
                dims[d] = in.shape(d);
            }
            for (int64_t d = rank; d < 8; ++d) {
                dims[d] = 1;
            }
            fill_view_strides(in, src_strides);

            MovePlan p;
            p.rank = rank;
            p.src = make_move_layout(dims, src_strides);
            p.dst = make_move_layout(dims, dst_strides);
            p.dst_base = band * output.stride_elems(ax);
            p.cols = dims[rank - 1];
            p.rows = total / p.cols;
            p.src_step = src_strides[rank - 1];
            p.dst_step = dst_strides[rank - 1];
            p.dst_compact = false;
            for (int d = 0; d < 8; ++d) {
                p.dims[d] = dims[d];
                p.src_strides[d] = src_strides[d];
            }
            {
                const Status st = launch_move(in.ptr<T>(), dst, p, stream);
                if (!is_ok(st)) {
                    return st;
                }
            }
        }
        band += in.shape(ax);
    }
    return Status::ok;
}

} // anonymous namespace

Status concat_cuda(const ConcatAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const auto stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    return dispatch_move_dtype(inputs[0].data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        return concat_entry<T>(attrs, output, inputs, stream);
    });
}

} // namespace nnops::backend::cuda
