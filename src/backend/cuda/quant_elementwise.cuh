#pragma once
/// @file quant_elementwise.cuh
/// @brief The fused dequantize → op → requantize surface the CUDA element-wise
///        and row routes share, plus the staging a per-row parameter array needs.
///
/// The CPU's fused paths (common/elementwise.hpp, norm's row route, pooling_i8)
/// dequantize an s8/u8 element as `(x - zp) * scale`, run the op in f32, and
/// requantize as `round(v / scale) + zp`, round-to-nearest-even, clamped to the
/// storage type. The device arithmetic here is the same, with the dequantize
/// folded into the single FMA the CPU's vector path uses:
///
///     x*scale - zp*scale
///
/// One `RowParam` holds a row's four derived constants, so a kernel that walks
/// a row decodes its scale/zero_point once and then runs FMA + rint on every
/// element.
///
/// Per-tensor parameters ride by value. PerToken arrays are host-side metadata
/// on the view, as they are for Embed's weight, so a route that reads them
/// stages a device copy once per call (`stage_qparams`). PerChannel is treated
/// as per-tensor, which is what the CPU's fused transform does too.
///
/// The fused element-wise kernels walk the tensor as M dense rows of
/// shape(rank-1) — the decomposition the CPU's quantized transform uses — so a
/// pitched view is read as if it were dense, exactly as the CPU reads it.

#include "cuda_common.cuh"
#include "backend/cuda/common/workspace.hpp"
#include "nnops/core/quant_params.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/core/status.hpp"

#include <cstdint>

namespace nnops::backend::cuda {
namespace qelem {

// ============================================================
// Per-row parameters
// ============================================================

/// One row's derived constants: the FMA addend for the dequantize, and the
/// multiply factor for the requantize.
struct RowParam {
    float scale;
    float neg_zero_scale;
    float inv_scale;
    float zero;
};

__host__ __device__ inline RowParam make_row_param(float scale, int32_t zero) noexcept
{
    RowParam p;
    p.scale = scale;
    p.neg_zero_scale = -static_cast<float>(zero) * scale;
    p.inv_scale = 1.0f / scale;
    p.zero = static_cast<float>(zero);
    return p;
}

/// A view's quantization resolved to "one scalar or a per-row array".
struct ParamRef {
    const float* scale_rows = nullptr;
    const int32_t* zp_rows = nullptr;
    float scale = 1.0f;
    int32_t zero = 0;
    bool per_row = false;
};

__host__ __device__ inline RowParam row_param(const ParamRef& r, int64_t row) noexcept
{
    if (!r.per_row) {
        return make_row_param(r.scale, r.zero);
    }
    return make_row_param(r.scale_rows[row], r.zp_rows != nullptr ? r.zp_rows[row] : 0);
}

// ============================================================
// Element conversion
// ============================================================

__device__ inline float dequant(int8_t x, const RowParam& p) noexcept
{
    return fmaf(static_cast<float>(x), p.scale, p.neg_zero_scale);
}

__device__ inline float dequant(uint8_t x, const RowParam& p) noexcept
{
    return fmaf(static_cast<float>(x), p.scale, p.neg_zero_scale);
}

/// f32 → s8/u8: scale, round the quotient to nearest even, add the zero point,
/// saturate (ONNX QuantizeLinear order). Folding the zero point into the fma
/// would round `x/scale + zp` and lose the fraction a large zp needs.
template <class T> __device__ inline T requant(float v, const RowParam& p) noexcept
{
    const float q = rintf(v * p.inv_scale) + p.zero;
    if constexpr (std::is_same_v<T, int8_t>) {
        return static_cast<int8_t>(fminf(fmaxf(q, -128.0f), 127.0f));
    } else {
        return static_cast<uint8_t>(fminf(fmaxf(q, 0.0f), 255.0f));
    }
}

/// A quantized storage type stores through `requant`; every float type through
/// the ordinary narrow.
template <class T> __device__ inline void store_elem(T* p, float v, const RowParam& qp) noexcept
{
    if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
        *p = requant<T>(v, qp);
    } else {
        s_store(p, v);
    }
}

/// 16 one-byte elements — one 128-bit lane.
template <class T> struct alignas(16) pack16 {
    T data[16];
};

// ============================================================
// Host-side staging for a per-row parameter array
// ============================================================

using Stage = DeviceScratch;

/// Resolve a view's QuantParams into a `ParamRef`, staging the per-row arrays
/// when the granularity is PerToken. `rows` is the number of rows the kernel
/// will index.
inline Status stage_qparams(const QuantParams& qp, int64_t rows, cudaStream_t stream,
                            Stage& scale_stage, Stage& zp_stage, ParamRef& out)
{
    out.per_row = false;
    out.scale = qp.scale;
    out.zero = qp.zero_point;
    if (qp.granularity != QuantGranularity::PerToken || qp.scale_data == nullptr) {
        return Status::ok;
    }
    if (qp.num_scales < rows) {
        return Status::invalid_argument;
    }
    if (!scale_stage.alloc(rows * 4, stream) ||
        !scale_stage.upload(qp.scale_data, rows * 4, stream)) {
        return Status::internal;
    }
    if (qp.zero_point_data != nullptr &&
        (!zp_stage.alloc(rows * 4, stream) ||
         !zp_stage.upload(qp.zero_point_data, rows * 4, stream))) {
        return Status::internal;
    }
    out.per_row = true;
    out.scale_rows = static_cast<const float*>(scale_stage.ptr);
    out.zp_rows = static_cast<const int32_t*>(zp_stage.ptr);
    return Status::ok;
}


// ============================================================
// The fused row routes — shared by Activation, Unary and Eltwise
// ============================================================

/// One 128-bit lane (16 elements) per thread step, with the row's parameters
/// decoded once per row. The grid covers the rows on y and column lanes on x;
/// a row longer than the grid's reach strides on.
template <class InT, class OutT, class Op>
__global__ void quant_unary_row_kernel(const InT* __restrict__ input, OutT* __restrict__ output,
                                       int64_t rows, int64_t cols, ParamRef qin, ParamRef qout,
                                       Op op)
{
    constexpr int VEC = 16;
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const RowParam pin = row_param(qin, row);
        const RowParam pout = row_param(qout, row);
        const InT* in_row = input + row * cols;
        OutT* out_row = output + row * cols;

        const int64_t vec_end = aligned16(in_row, out_row) ? (cols / VEC) * VEC : 0;
        const int64_t vstep = int64_t(gridDim.x) * blockDim.x * VEC;
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x * VEC + threadIdx.x * VEC; i < vec_end;
             i += vstep) {
            const pack16<InT> v = *reinterpret_cast<const pack16<InT>*>(&in_row[i]);
            pack16<OutT> r;
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                r.data[k] = requant<OutT>(op(dequant(v.data[k], pin)), pout);
            }
            *reinterpret_cast<pack16<OutT>*>(&out_row[i]) = r;
        }

        const int64_t sstep = int64_t(gridDim.x) * blockDim.x;
        for (int64_t i = vec_end + int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < cols;
             i += sstep) {
            out_row[i] = requant<OutT>(op(dequant(in_row[i], pin)), pout);
        }
    }
}

template <class InT, class OutT, class Op>
Status launch_quant_unary(const TensorView& input, TensorView& output, Op op,
                          cudaStream_t stream)
{
    const int64_t total = input.numel();
    if (total == 0) {
        return Status::ok;
    }
    const int64_t cols = input.shape(input.rank() - 1);
    if (cols <= 0) {
        return Status::invalid_argument;
    }
    const int64_t rows = total / cols;

    Stage in_scale_s, in_zp_s, out_scale_s, out_zp_s;
    ParamRef qin, qout;
    Status st = stage_qparams(input.quant_params(), rows, stream, in_scale_s, in_zp_s, qin);
    if (is_ok(st)) {
        st = stage_qparams(output.quant_params(), rows, stream, out_scale_s, out_zp_s, qout);
    }
    if (is_ok(st)) {
        constexpr int VEC = 16;
        const int block_size = kCudaBlockSize;
        const int64_t col_tiles = ceil_div(cols, int64_t(block_size) * VEC);
        const dim3 grid(static_cast<unsigned>(std::min<int64_t>(col_tiles, 65535)),
                        static_cast<unsigned>(std::min<int64_t>(rows, 65535)));
        quant_unary_row_kernel<InT, OutT, Op><<<grid, block_size, 0, stream>>>(
            input.ptr<InT>(), output.ptr<OutT>(), rows, cols, qin, qout, op);
        st = cudaGetLastError() == cudaSuccess ? Status::ok : Status::internal;
    }
    in_scale_s.release(stream);
    in_zp_s.release(stream);
    out_scale_s.release(stream);
    out_zp_s.release(stream);
    return st;
}

template <class InT, class OutT, class Op>
__global__ void quant_binary_row_kernel(const InT* __restrict__ a, const InT* __restrict__ b,
                                        OutT* __restrict__ output, int64_t rows, int64_t cols,
                                        ParamRef qa, ParamRef qb, ParamRef qout, Op op)
{
    constexpr int VEC = 16;
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const RowParam pa = row_param(qa, row);
        const RowParam pb = row_param(qb, row);
        const RowParam po = row_param(qout, row);
        const InT* a_row = a + row * cols;
        const InT* b_row = b + row * cols;
        OutT* o_row = output + row * cols;

        const int64_t vec_end = aligned16(a_row, b_row, o_row) ? (cols / VEC) * VEC : 0;
        const int64_t vstep = int64_t(gridDim.x) * blockDim.x * VEC;
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x * VEC + threadIdx.x * VEC; i < vec_end;
             i += vstep) {
            const pack16<InT> va = *reinterpret_cast<const pack16<InT>*>(&a_row[i]);
            const pack16<InT> vb = *reinterpret_cast<const pack16<InT>*>(&b_row[i]);
            pack16<OutT> r;
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                r.data[k] = requant<OutT>(
                    op(dequant(va.data[k], pa), dequant(vb.data[k], pb)), po);
            }
            *reinterpret_cast<pack16<OutT>*>(&o_row[i]) = r;
        }

        const int64_t sstep = int64_t(gridDim.x) * blockDim.x;
        for (int64_t i = vec_end + int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < cols;
             i += sstep) {
            o_row[i] = requant<OutT>(
                op(dequant(a_row[i], pa), dequant(b_row[i], pb)), po);
        }
    }
}

template <class InT, class OutT, class Op>
Status launch_quant_binary(const TensorView& a, const TensorView& b, TensorView& output, Op op,
                           cudaStream_t stream)
{
    const int64_t total = a.numel();
    if (total == 0) {
        return Status::ok;
    }
    const int64_t cols = a.shape(a.rank() - 1);
    if (cols <= 0) {
        return Status::invalid_argument;
    }
    const int64_t rows = total / cols;

    Stage a_s, a_z, b_s, b_z, o_s, o_z;
    ParamRef qa, qb, qo;
    Status st = stage_qparams(a.quant_params(), rows, stream, a_s, a_z, qa);
    if (is_ok(st)) {
        st = stage_qparams(b.quant_params(), rows, stream, b_s, b_z, qb);
    }
    if (is_ok(st)) {
        st = stage_qparams(output.quant_params(), rows, stream, o_s, o_z, qo);
    }
    if (is_ok(st)) {
        constexpr int VEC = 16;
        const int block_size = kCudaBlockSize;
        const int64_t col_tiles = ceil_div(cols, int64_t(block_size) * VEC);
        const dim3 grid(static_cast<unsigned>(std::min<int64_t>(col_tiles, 65535)),
                        static_cast<unsigned>(std::min<int64_t>(rows, 65535)));
        quant_binary_row_kernel<InT, OutT, Op><<<grid, block_size, 0, stream>>>(
            a.ptr<InT>(), b.ptr<InT>(), output.ptr<OutT>(), rows, cols, qa, qb, qo, op);
        st = cudaGetLastError() == cudaSuccess ? Status::ok : Status::internal;
    }
    a_s.release(stream);
    a_z.release(stream);
    b_s.release(stream);
    b_z.release(stream);
    o_s.release(stream);
    o_z.release(stream);
    return st;
}

} // namespace qelem
} // namespace nnops::backend::cuda
