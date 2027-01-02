/// @file depthwise_conv_i8.cu
/// @brief CUDA depthwise 2D convolution on NHWC — the quantized route.
///
/// s8/u8 activation against an s8 per-channel weight in the raw HWCM form, one
/// output channel a group. The channel axis is dense, so a thread owns one
/// vector of channels and every tap is then one vector load of the activation
/// and one of the weight — the same lane-per-channel walk the fp twin takes,
/// with the products kept in int32.
///
/// The accumulate is `(x - zp_x)·(w - zp_w[c])` summed over the taps inside the
/// window, which is exact by construction and is what the implicit-GEMM route
/// computes through its zero-point compensation (its A fill pads with zp_x, so
/// the two agree bit for bit). The epilogue then runs in the float value domain
/// — the folded round trip, the clip, the activation — and either requantizes
/// with the destination's own grid or writes the fp value.
///
/// Why the route exists: the grouped int8 GEMM prices a depthwise window as
/// `groups` one-channel 1×K matmuls and spends a 16×8×32 MMA on nine MACs.
/// MobileNetV2 read 0.487 ms on one 56x56x144 3x3 through it; the fp twin of
/// the same layer is 0.026 ms.
///
/// Not supported: add_to (the integer stores have no residual stage — the same
/// refusal conv2d_i8 makes), a pre-packed weight (the raw HWCM form is this
/// kernel's operand), and bf16 destinations.

#include "../cuda_common.cuh"
#include "../matmul/matmul_i8_common.cuh"
#include "nnops/detail/assert.hpp"
#include "nnops/detail/padding.hpp"
#include "nnops/ops/depthwise_conv.hpp"

#include <algorithm>
#include <type_traits>

namespace nnops::backend::cuda {

namespace {

// ============================================================
// Geometry and vector lanes
// ============================================================

/// One launch's geometry. All scalars, passed by value.
struct DwI8Geom {
    int64_t c_begin;
    int64_t chunks;
    int64_t N;
    int64_t IH, IW;
    int64_t OH, OW;
    int64_t KH, KW;
    int64_t SH, SW;
    int64_t DH, DW;
    int64_t PH, PW;
    int64_t in_row_stride, in_pix_stride;
    int64_t out_row_stride, out_pix_stride;
    int64_t w_tap_stride;
    int32_t zp_x;
    float sc_x;
    const float* sc_w;   // per-channel, or null for the scalar
    const int32_t* zp_w;
    float sc_w_scalar;
    int32_t zp_w_scalar;
    QdqStage qdq;
    EpilogueActivateType ep_type;
    float ep_alpha;
    float ep_beta;
    float ep_min;
    float ep_max;
    float out_scale;
    int32_t out_zp;
    bool bias_int;
    bool bias_half;
    bool epi_fp;
    bool relu;
};

/// An N-element run of bytes, held in the register file: the type a vector
/// load returns, matching cuda_common's pack8 pattern for the 2-byte lanes.
template <typename T, int N>
struct alignas(N) packN {
    T data[N];
};

/// One vector of activation codes, widened to int32 so the zero-point
/// subtraction keeps the sign the storage type gives it.
template <typename T, int Vec>
__device__ __forceinline__ void load_lanes(const T* ptr, int32_t (&dst)[Vec]) noexcept
{
    const packN<T, Vec> r = *reinterpret_cast<const packN<T, Vec>*>(ptr);
#pragma unroll
    for (int i = 0; i < Vec; ++i) {
        dst[i] = int32_t(r.data[i]);
    }
}

/// The epilogue's final step for one lane: the integer destination's two
/// write-backs (the straight requant, or the dequantize → epilogue → requantize
/// one the folded QDQ boundary needs) and the fp one.
template <typename OutT>
__device__ __forceinline__ OutT dw_i8_finish(const DwI8Geom& g, int64_t gc, int32_t v,
                                             const void* bias, float s_w) noexcept
{
    if constexpr (std::is_same_v<OutT, int8_t> || std::is_same_v<OutT, uint8_t>) {
        if (g.epi_fp) {
            const float scale = s_w * g.sc_x;
            float f = float(v) * scale;
            if (bias != nullptr) {
                if (g.bias_int) {
                    f += float(static_cast<const int32_t*>(bias)[gc]) * scale;
                } else if (g.bias_half) {
                    f += __half2float(static_cast<const __half*>(bias)[gc]);
                } else {
                    f += static_cast<const float*>(bias)[gc];
                }
            }
            f = gemm_finish_epilogue(g.qdq, g.ep_type, g.ep_alpha, g.ep_beta, g.ep_min,
                                     g.ep_max, f);
            int32_t qi =
                int32_t(nearbyintf(f * (1.0f / g.out_scale))) + g.out_zp;
            if constexpr (std::is_same_v<OutT, uint8_t>) {
                qi = qi < 0 ? 0 : (qi > 255 ? 255 : qi);
            } else {
                qi = qi < -128 ? -128 : (qi > 127 ? 127 : qi);
            }
            return OutT(qi);
        }
        if (bias != nullptr) {
            v += static_cast<const int32_t*>(bias)[gc];
        }
        if (g.relu) {
            v = v < 0 ? 0 : v;
        }
        // (s_a * s_w) / s_out, ORT's QLinearConv association.
        return detail::i8_requant<OutT>(v, (g.sc_x * s_w) / g.out_scale, float(g.out_zp));
    } else {
        float f = float(v) * (s_w * g.sc_x);
        if (bias != nullptr) {
            // The fp destination adds the bias in the value domain; its storage
            // is the bias's own (f32 on a QDQ export, f16 after an fp16 load).
            if (g.bias_half) {
                f += __half2float(static_cast<const __half*>(bias)[gc]);
            } else {
                f += static_cast<const float*>(bias)[gc];
            }
        }
        f = gemm_finish_epilogue(g.qdq, g.ep_type, g.ep_alpha, g.ep_beta, g.ep_min, g.ep_max,
                                 f);
        return OutT(f);
    }
}

/// The block the fp twin uses: x lanes walk channel vectors (a warp covers
/// consecutive chunks of one pixel) and y lanes walk output columns.
struct DwI8Block {
    int bx, by;
};

inline DwI8Block dw_i8_block(int64_t chunks)
{
    const int bx = int(std::min<int64_t>(chunks, kCudaWarpSize));
    return {bx, kCudaBlockSize / bx};
}

// ============================================================
// The kernel — one channel vector per thread
// ============================================================

template <typename InT, typename OutT, int Vec>
__global__ void depthwise_conv_i8_kernel(const InT* __restrict__ input,
                                         const int8_t* __restrict__ weight,
                                         const void* __restrict__ bias,  // may be nullptr
                                         OutT* __restrict__ output, DwI8Geom g)
{
    const int64_t chunk = int64_t(blockIdx.y) * blockDim.x + threadIdx.x;
    const int64_t ow = int64_t(blockIdx.z) * blockDim.y + threadIdx.y;
    if (chunk >= g.chunks || ow >= g.OW) {
        return;
    }

    const int64_t img = int64_t(blockIdx.x) / g.OH;
    const int64_t oh = int64_t(blockIdx.x) % g.OH;
    const int64_t c0 = g.c_begin + chunk * Vec;

    const InT* in_img = input + img * g.IH * g.in_row_stride + c0;
    const int8_t* w_base = weight + c0;

    int32_t zpw[Vec];
    float scw[Vec];
#pragma unroll
    for (int i = 0; i < Vec; ++i) {
        zpw[i] = g.zp_w != nullptr ? g.zp_w[c0 + i] : g.zp_w_scalar;
        scw[i] = g.sc_w != nullptr ? g.sc_w[c0 + i] : g.sc_w_scalar;
    }

    int32_t acc[Vec];
#pragma unroll
    for (int i = 0; i < Vec; ++i) {
        acc[i] = 0;
    }

    const int64_t iw_base = ow * g.SW - g.PW;
    for (int64_t kh = 0; kh < g.KH; ++kh) {
        const int64_t ih = oh * g.SH + kh * g.DH - g.PH;
        if (ih < 0 || ih >= g.IH) {
            continue;
        }
        const InT* row = in_img + ih * g.in_row_stride;
        const int8_t* w_row = w_base + kh * g.KW * g.w_tap_stride;
        for (int64_t kw = 0; kw < g.KW; ++kw) {
            const int64_t iw = iw_base + kw * g.DW;
            if (iw < 0 || iw >= g.IW) {
                continue;
            }
            int32_t xv[Vec];
            int32_t wv[Vec];
            load_lanes<InT, Vec>(row + iw * g.in_pix_stride, xv);
            load_lanes<int8_t, Vec>(w_row + kw * g.w_tap_stride, wv);
#pragma unroll
            for (int i = 0; i < Vec; ++i) {
                acc[i] += (xv[i] - g.zp_x) * (wv[i] - zpw[i]);
            }
        }
    }

    OutT* out = output + img * g.OH * g.out_row_stride + oh * g.out_row_stride +
                ow * g.out_pix_stride + c0;
#pragma unroll
    for (int i = 0; i < Vec; ++i) {
        out[i] = dw_i8_finish<OutT>(g, c0 + i, acc[i], bias, scw[i]);
    }
}

// ============================================================
// Host-side launcher
// ============================================================

template <typename InT, typename OutT, int Vec>
void dw_i8_launch(DwI8Geom g, int64_t c_begin, int64_t c_count, const TensorView& input,
                  const TensorView& weight, const TensorView* bias, TensorView& output,
                  cudaStream_t stream)
{
    if (c_count <= 0) {
        return;
    }
    g.c_begin = c_begin;
    g.chunks = c_count / Vec;

    const DwI8Block blk = dw_i8_block(g.chunks);
    const dim3 block(unsigned(blk.bx), unsigned(blk.by), 1);
    const unsigned gy = unsigned((g.chunks + blk.bx - 1) / blk.bx);
    const unsigned gz = unsigned((g.OW + blk.by - 1) / blk.by);
    const dim3 grid(unsigned(g.N * g.OH), gy, gz);

    const InT* in = input.ptr<InT>();
    const int8_t* w = weight.ptr<int8_t>();
    const void* b = bias != nullptr ? bias->ptr<void>() : nullptr;
    OutT* out = output.ptr<OutT>();
    depthwise_conv_i8_kernel<InT, OutT, Vec><<<grid, block, 0, stream>>>(in, w, b, out, g);
}

/// One dtype pair's entry: pick the widest aligned channel vector, launch, and
/// cover whatever a 16-byte vector cannot reach with the scalar script.
template <typename InT, typename OutT>
Status dw_i8_run(const DepthwiseConvAttributes& attrs, TensorView& output,
                 std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const auto& input = inputs[0];
    const auto& weight = inputs[1];
    const bool has_bias = inputs.size() > 2;
    const int64_t rank = input.rank();
    const int64_t C = input.shape(rank - 1);

    DwI8Geom g{};
    g.N = input.shape(0);
    g.IH = input.shape(rank - 3);
    g.IW = input.shape(rank - 2);
    g.OH = output.shape(rank - 3);
    g.OW = output.shape(rank - 2);

    g.KH = attrs.kernel_size[1];
    g.KW = attrs.kernel_size[2];
    g.SH = attrs.stride[1];
    g.SW = attrs.stride[2];
    g.DH = attrs.dilation[1];
    g.DW = attrs.dilation[2];
    g.PH = pad_begin(attrs, 1);
    g.PW = pad_begin(attrs, 2);

    g.in_pix_stride = C;
    g.in_row_stride = input.row_stride_elems();
    g.out_pix_stride = C;
    g.out_row_stride = output.row_stride_elems();
    g.w_tap_stride = C;

    g.ep_type = attrs.epilogue.type;
    g.ep_alpha = attrs.epilogue.alpha;
    g.ep_beta = attrs.epilogue.beta;
    g.ep_min = attrs.epilogue.min_clip;
    g.ep_max = attrs.epilogue.max_clip;
    g.qdq = make_qdq_stage(attrs.epilogue);

    const QuantParams& qa = input.quant_params();
    g.zp_x = qa.zero_point_data != nullptr ? qa.zero_point_data[0] : qa.zero_point;
    g.sc_x = qa.scale_data != nullptr ? qa.scale_data[0] : qa.scale;

    // The weight's per-channel arrays are host memory by contract (the raw HWCM
    // weight carries them in its QuantParams), so they are staged on the device
    // for the kernel — the same copy the implicit-GEMM route makes.
    const QuantParams& qw = weight.quant_params();
    g.sc_w_scalar = qw.scale;
    g.zp_w_scalar = qw.zero_point;
    detail::GemmWorkspace ws;
    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    int64_t off_zp = -1;
    int64_t off_sc = -1;
    int64_t cursor = 0;
    if (qw.zero_point_data != nullptr) {
        off_zp = cursor;
        cursor += (C * 4 + 15) & ~int64_t(15);
    }
    if (qw.scale_data != nullptr) {
        off_sc = cursor;
        cursor += (C * 4 + 15) & ~int64_t(15);
    }
    if (cursor > 0) {
        ws = detail::gemm_workspace_alloc(cursor, stream);
        if (ws.ptr == nullptr) {
            return Status::out_of_memory;
        }
        char* const base = static_cast<char*>(ws.ptr);
        const auto copy_in = [&](const void* src, int64_t off) -> cudaError_t {
            return off < 0 ? cudaSuccess
                           : cudaMemcpyAsync(base + off, src, size_t(C * 4),
                                             cudaMemcpyHostToDevice, stream);
        };
        const cudaError_t zp_err = copy_in(qw.zero_point_data, off_zp);
        const cudaError_t sc_err = copy_in(qw.scale_data, off_sc);
        if (zp_err != cudaSuccess || sc_err != cudaSuccess) {
            detail::gemm_workspace_free(ws, stream);
            (void)cudaGetLastError();
            return cuda_error_status(zp_err != cudaSuccess ? zp_err : sc_err);
        }
        g.zp_w = off_zp >= 0 ? reinterpret_cast<const int32_t*>(base + off_zp) : nullptr;
        g.sc_w = off_sc >= 0 ? reinterpret_cast<const float*>(base + off_sc) : nullptr;
    }

    I8OutKind kind = I8OutKind::S32;
    if (!i8_out_kind(output.data_type(), kind) || kind == I8OutKind::S32 ||
        kind == I8OutKind::BF16) {
        detail::gemm_workspace_free(ws, stream);
        return Status::unsupported;
    }
    const bool int_out = kind == I8OutKind::S8 || kind == I8OutKind::U8;
    g.epi_fp = int_out && (epilogue_needs_fp(attrs.epilogue) ||
                           (has_bias && (inputs[2].data_type() == DataType::f32 ||
                                         inputs[2].data_type() == DataType::f16)));
    g.bias_int = g.epi_fp && has_bias && inputs[2].data_type() == DataType::s32;
    g.bias_half = has_bias && inputs[2].data_type() == DataType::f16;
    g.relu = int_out && !g.epi_fp && attrs.epilogue.type == EpilogueActivateType::Relu;
    if (int_out) {
        const QuantParams& qc = output.quant_params();
        g.out_scale = qc.scale_data != nullptr ? qc.scale_data[0] : qc.scale;
        g.out_zp = qc.zero_point_data != nullptr ? qc.zero_point_data[0] : qc.zero_point;
        if (!(g.out_scale > 0.0f)) {
            detail::gemm_workspace_free(ws, stream);
            return Status::unsupported;
        }
    }

    const TensorView* bias = has_bias ? &inputs[2] : nullptr;

    // A vector needs the channel run it loads to start on a vector boundary:
    // a pixel is C bytes, a row is W of them, and the chunk offset is a
    // multiple of the width.
    const auto aligned = [&](int v) {
        return (C % v) == 0 && (g.in_row_stride % v) == 0 &&
               (g.out_row_stride % v) == 0 &&
               (reinterpret_cast<uintptr_t>(input.ptr<void>()) % unsigned(v)) == 0 &&
               (reinterpret_cast<uintptr_t>(output.ptr<void>()) % unsigned(v)) == 0 &&
               (reinterpret_cast<uintptr_t>(weight.ptr<void>()) % unsigned(v)) == 0;
    };
    const auto launch = [&](int v) {
        switch (v) {
        case 16:
            dw_i8_launch<InT, OutT, 16>(g, 0, C, input, weight, bias, output, stream);
            break;
        case 8:
            dw_i8_launch<InT, OutT, 8>(g, 0, C, input, weight, bias, output, stream);
            break;
        case 4:
            dw_i8_launch<InT, OutT, 4>(g, 0, C, input, weight, bias, output, stream);
            break;
        case 2:
            dw_i8_launch<InT, OutT, 2>(g, 0, C, input, weight, bias, output, stream);
            break;
        default:
            dw_i8_launch<InT, OutT, 1>(g, 0, C, input, weight, bias, output, stream);
            break;
        }
    };
    bool launched = false;
    for (const int v : {16, 8, 4, 2}) {
        if (aligned(v)) {
            launch(v);
            launched = true;
            break;
        }
    }
    if (!launched) {
        launch(1);
    }
    // The staged arrays die on the stream, after the kernel that reads them.
    detail::gemm_workspace_free(ws, stream);
    return cuda_launch_status();
}

}  // namespace

Status depthwise_conv_i8_cuda(const DepthwiseConvAttributes& attrs, TensorView& output,
                              std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const TensorView& act = inputs[0];
    const TensorView& wgt = inputs[1];
    const TensorView* bias = inputs.size() > 2 ? &inputs[2] : nullptr;

    const DataType in_dt = act.data_type();
    if (in_dt != DataType::u8 && in_dt != DataType::s8) {
        return Status::unsupported;
    }
    // The weight's per-channel arrays are the raw HWCM form; a packed blob is
    // the grouped GEMM's operand.
    if (wgt.data_type() != DataType::s8 || wgt.rank() != act.rank()) {
        return Status::unsupported;
    }
    if (attrs.add_to) {
        return Status::unsupported;
    }
    if (act.rank() != 4) {
        return Status::unsupported;
    }
    if (act.stride_elems(act.rank() - 1) != 1 || output.stride_elems(act.rank() - 1) != 1) {
        return Status::unsupported;
    }
    if (output.numel() == 0) {
        return Status::ok;
    }
    if (bias != nullptr) {
        const DataType bdt = bias->data_type();
        const DataType odt = output.data_type();
        const bool odt_int = odt == DataType::s8 || odt == DataType::u8;
        const bool ok = (bdt == DataType::f32 || bdt == DataType::f16) ||
                        (odt_int && bdt == DataType::s32);
        if (!ok) {
            return Status::unsupported;
        }
    }

    const bool f32_out = output.data_type() == DataType::f32;
    if (f32_out) {
        if (in_dt == DataType::u8) {
            return dw_i8_run<uint8_t, float>(attrs, output, inputs, ctx);
        }
        return dw_i8_run<int8_t, float>(attrs, output, inputs, ctx);
    }
    if (output.data_type() == DataType::f16) {
        if (in_dt == DataType::u8) {
            return dw_i8_run<uint8_t, __half>(attrs, output, inputs, ctx);
        }
        return dw_i8_run<int8_t, __half>(attrs, output, inputs, ctx);
    }
    if (output.data_type() == DataType::u8) {
        if (in_dt == DataType::u8) {
            return dw_i8_run<uint8_t, uint8_t>(attrs, output, inputs, ctx);
        }
        return dw_i8_run<int8_t, uint8_t>(attrs, output, inputs, ctx);
    }
    if (output.data_type() == DataType::s8) {
        if (in_dt == DataType::u8) {
            return dw_i8_run<uint8_t, int8_t>(attrs, output, inputs, ctx);
        }
        return dw_i8_run<int8_t, int8_t>(attrs, output, inputs, ctx);
    }
    return Status::unsupported;
}

}  // namespace nnops::backend::cuda
