/// @file permute.cpp
/// @brief SIMD-optimized CPU implementation of dimension permute (transpose).
///
/// Dense data: each output element comes from a permuted input position. Two
/// routes, picked from `perm`:
///   1. A batched matrix transpose (tiled 8x8 SIMD via
///      kernel::tiled_transpose_2d). Two spellings, both dense slices of a
///      (batch, M, K) view:
///        - last-two-dims swap: perm[i]==i for i<rank-2 and the last two
///          exchanged. Covers 2D transpose and batched (B,M,K)->(B,K,M).
///        - channel move with the spatial dims in order: (…,H,W,C) ->
///          (…,C,H,W), i.e. perm[] = …,(rank-1),(rank-2),(rank-3), and its
///          inverse (…,C,H,W) -> (…,H,W,C). As a matrix the two are
///          (H·W, C) -> (C, H·W) and back. This is the relayout a channel-last
///          conv needs at a channel-first boundary; the scalar walk it used to
///          take was 6x slower on a 600x800 output.
///   2. General n-D: scalar strided copy, parallel over the outer index; a row
///      whose innermost output dim maps to input stride 1 is a memcpy.
///
/// The batch stride between slices is M*K: dense data makes the two
/// transposed dims innermost and contiguous. A pitched row or a spatial view
/// breaks that, so the tiled route is gated on both operands being compact and
/// such a call falls through to the stride-driven walk.

#include "nnops/ops/permute.hpp"
#include "simd_kernel/simd_permute.hpp"
#include "common/dtype_dispatch.hpp"
#include "common/strided_walk.hpp"

#include <algorithm>
#include <cstring>

namespace nnops::backend::cpu {

namespace {

/// The tiled transpose indexes a slice as `m * k`, which only holds when the
/// rows sit back to back.
bool is_compact(const TensorView& v) { return is_compact_view(v); }

} // anonymous namespace

/// Transpose `batch` dense [M × K] slices to [K × M]: the tiled kernel, one
/// matrix per task.
///
/// One task per slice is the natural split, but a single image's channel move
/// (`N,H,W,C -> N,C,H,W` with N == 1) is one slice, and on YOLO's shapes those
/// 1.6 MB copies then ran on one worker and did not scale at all: 68 of them
/// were 12% of the 1T time and 28% of the 4T one. When the slices cannot fill
/// the grid, the longer axis is cut into bands of the destination — cutting M
/// writes a contiguous run of every destination row, cutting K writes whole
/// destination rows — and each band is its own task.
template <typename T>
void permute_batched_transpose_impl(TensorView& output, std::span<const TensorView> inputs,
                                    int64_t batch, int64_t M, int64_t K,
                                    const ComputeContext& ctx)
{
    const T* in_ptr = inputs[0].ptr<T>();
    T* out_ptr = output.ptr<T>();
    const int64_t slice_elems = M * K;

    // A slice smaller than this does not repay a second task.
    constexpr int64_t kMinSplitElems = int64_t(1) << 16;
    // A whole call below this size stays on the caller: tiny transposes (a
    // recurrent layer's [B,T,H] swap, a small head reshape) would otherwise
    // wake workers for a few hundred elements.
    constexpr int64_t kMinParallelBytes = 32 * 1024;
    const int64_t per_slice =
        (slice_elems >= kMinSplitElems && batch > 0)
            ? std::max<int64_t>(1, (int64_t(ctx.cpu.thread_count()) + batch - 1) / batch)
            : 1;
    if (per_slice <= 1) {
        auto body = [&](int64_t b) {
            kernel::tiled_transpose_2d<T>(in_ptr + b * slice_elems,
                                          out_ptr + b * slice_elems, M, K, K, M);
        };
        if (batch <= 1 || batch * slice_elems * static_cast<int64_t>(sizeof(T)) <
                              kMinParallelBytes) {
            for (int64_t b = 0; b < batch; ++b) {
                body(b);
            }
        } else {
            ctx.cpu.run(0, batch, body);
        }
        return;
    }

    const bool cut_m = M >= K;
    const int64_t long_axis = cut_m ? M : K;
    const int64_t band = std::max<int64_t>(1, (long_axis + per_slice - 1) / per_slice);
    const int64_t bands = (long_axis + band - 1) / band;

    auto body = [&](int64_t task) {
        const int64_t b = task / bands;
        const int64_t start = (task % bands) * band;
        const int64_t len = std::min(band, long_axis - start);
        const T* slice_in = in_ptr + b * slice_elems;
        T* slice_out = out_ptr + b * slice_elems;
        if (cut_m) {
            // Source rows [start, start+len): destination columns.
            kernel::tiled_transpose_2d<T>(slice_in + start * K, slice_out + start, len, K,
                                          K, M);
        } else {
            // Source columns [start, start+len): destination rows.
            kernel::tiled_transpose_2d<T>(slice_in + start, slice_out + start * M, M, len,
                                          K, M);
        }
    };
    ctx.cpu.run(0, batch * bands, body);
}

template <typename T>
void permute_impl(const PermuteAttributes& attrs, TensorView& output,
                  std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto& input = inputs[0];
    const int64_t rank = input.rank();
    const auto& perm = attrs.perm;

    if (rank == 1) {
        std::memcpy(output.ptr<void>(), input.ptr<void>(),
                    static_cast<size_t>(input.numel()) * sizeof(T));
        return;
    }

    const int64_t total = output.numel();
    if (total == 0) {
        return;
    }

    // The view's own strides, so a pitched row (pitch > shape[rank-1]) and a
    // spatial view both read what the buffer actually holds.
    int64_t in_strides[TensorDesc::kMaxRank];
    for (int64_t i = 0; i < rank; ++i) {
        in_strides[i] = input.stride_elems(i);
    }

    // Strides over dims 0..rank-2 only: outer_idx has the inner dim divided out.
    int64_t outer_strides[TensorDesc::kMaxRank];
    if (rank >= 2) {
        outer_strides[rank - 2] = 1;
        for (int64_t i = rank - 3; i >= 0; --i) {
            outer_strides[i] = outer_strides[i + 1] * output.shape(i + 1);
        }
    }

    const T* in_ptr = input.ptr<T>();
    T* out_ptr = output.ptr<T>();

    const int64_t inner_dim = output.shape(rank - 1);
    const int64_t outer_total = total / inner_dim;

    const int64_t last_perm_dim = perm[static_cast<size_t>(rank - 1)];
    const int64_t in_inner_step = in_strides[static_cast<size_t>(last_perm_dim)];

    int64_t out_strides[TensorDesc::kMaxRank];
    for (int64_t d = 0; d < rank; ++d) {
        out_strides[d] = output.stride_elems(d);
    }

    auto body = [&](int64_t outer_idx) {
        int64_t tmp = outer_idx;
        int64_t in_base = 0;
        int64_t out_base = 0;
        for (int64_t d = 0; d < rank - 1; ++d) {
            int64_t coord = tmp / outer_strides[d];
            tmp %= outer_strides[d];
            in_base += coord * in_strides[perm[static_cast<size_t>(d)]];
            out_base += coord * out_strides[d];
        }

        T* out_row = out_ptr + out_base;

        if (in_inner_step == 1) {
            std::memcpy(out_row, in_ptr + in_base, static_cast<size_t>(inner_dim) * sizeof(T));
        } else {
            for (int64_t i = 0; i < inner_dim; ++i) {
                out_row[i] = in_ptr[in_base + i * in_inner_step];
            }
        }
    };

    constexpr int64_t kMinParallelBytes = 32 * 1024;
    if (outer_total <= 1 ||
        total * static_cast<int64_t>(sizeof(T)) < kMinParallelBytes) {
        for (int64_t i = 0; i < outer_total; ++i) {
            body(i);
        }
    } else {
        ctx.cpu.run(0, outer_total, body);
    }
}

Status permute_cpu(const PermuteAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto dtype = inputs[0].data_type();
    const auto& input = inputs[0];
    const int64_t rank = input.rank();

    // A batched matrix transpose, in either spelling. `batch == 0` means the
    // stored copy no longer indexes as dense (batch, M, K) slices.
    int64_t batch = 0, M = 0, K = 0;
    if (rank >= 2 && attrs.perm[static_cast<size_t>(rank - 2)] == rank - 1 &&
        attrs.perm[static_cast<size_t>(rank - 1)] == rank - 2) {
        bool outer_identity = true;
        for (int64_t i = 0; i < rank - 2; ++i) {
            outer_identity = outer_identity && attrs.perm[static_cast<size_t>(i)] == i;
        }
        if (outer_identity) {
            batch = 1;
            for (int64_t i = 0; i < rank - 2; ++i) {
                batch *= input.shape(i);
            }
            M = input.shape(rank - 2);
            K = input.shape(rank - 1);
        }
    }
    if (batch == 0 && rank >= 3) {
        bool outer_identity = true;
        for (int64_t i = 0; i < rank - 3; ++i) {
            outer_identity = outer_identity && attrs.perm[static_cast<size_t>(i)] == i;
        }
        const int64_t p0 = attrs.perm[static_cast<size_t>(rank - 3)];
        const int64_t p1 = attrs.perm[static_cast<size_t>(rank - 2)];
        const int64_t p2 = attrs.perm[static_cast<size_t>(rank - 1)];
        if (outer_identity &&
            ((p0 == rank - 1 && p1 == rank - 3 && p2 == rank - 2) ||
             (p0 == rank - 2 && p1 == rank - 1 && p2 == rank - 3))) {
            batch = 1;
            for (int64_t i = 0; i < rank - 3; ++i) {
                batch *= input.shape(i);
            }
            // (…,H,W,C) -> (…,C,H,W): rows H·W, columns C; the inverse is the
            // same matrix the other way round.
            const bool last_to_rank3 = p0 == rank - 1;
            M = last_to_rank3 ? input.shape(rank - 3) * input.shape(rank - 2)
                              : input.shape(rank - 3);
            K = last_to_rank3 ? input.shape(rank - 1)
                              : input.shape(rank - 2) * input.shape(rank - 1);
        }
    }
    if (batch > 0 && !(is_compact(input) && is_compact(output))) {
        batch = 0;
    }

    // The tiled 8x8 transpose is an fp kernel; every other dtype (and every
    // other permutation) is the stride-driven element copy, which is
    // dtype-generic.
    const bool fp = dtype == DataType::f32 || dtype == DataType::f16 ||
                    (dtype == DataType::bf16 && nnops::detail::bf16_cpu_enabled);
    if (batch > 0 && fp) {
        dispatch_f32_f16(dtype, "permute_cpu", [&](auto tag) {
            using T = typename decltype(tag)::type;
            permute_batched_transpose_impl<T>(output, inputs, batch, M, K, ctx);
        });
        return Status::ok;
    }

    if (!for_each_data_type(dtype, [&](auto tag) {
            using T = typename decltype(tag)::type;
            permute_impl<T>(attrs, output, inputs, ctx);
        })) {
        return Status::unsupported;
    }
    return Status::ok;
}

} // namespace nnops::backend::cpu
