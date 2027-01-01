/// @file embed.cpp
/// @brief CPU embedding lookup — a row copy for fp weights, per-row dequant for
/// int8/uint8.
///
/// output row i is weight[indices[i]], with s32 or s64 indices clamped to
/// [0, V-1]; the indices are the parallel axis, run through ctx.cpu.run.
///
/// An s8/u8 weight dequantizes per row: out[j] = (w[idx,j] - zp[idx]) * scale[idx],
/// via the arch kernels (`quant_kernel::dequantization<T>` in x86_64/quant.hpp /
/// aarch64/quant.hpp); the f16 output overload writes f16 in one pass, with no
/// f32 staging buffer. Quantization must be per-row — PerToken does this
/// directly, and PerChannel on the [V, dim] weight quantizes along axis 0 (the
/// vocab entry), so it is the same thing. Per-tensor and block granularities
/// are rejected.

#include "nnops/ops/embed.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/detail/q4.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "backend/cpu/common/dtype_dispatch.hpp"
#include "nnops/detail/half.hpp"
#include "nnops/detail/simd/cpu_features.hpp"

#if defined(NNOPS_ARCH_X86_64)
#include "x86_64/quant.hpp"
#elif defined(NNOPS_ARCH_AARCH64)
#include "aarch64/quant.hpp"
#else
#error "embed: unsupported architecture for quantization kernels"
#endif

#include <cstring>

namespace nnops::backend::cpu {

#if defined(NNOPS_ARCH_X86_64)
namespace quant_kernel = nnops::backend::cpu::x86_64;
#elif defined(NNOPS_ARCH_AARCH64)
namespace quant_kernel = nnops::backend::cpu::aarch64;
#endif

namespace {

template <typename T>
void embed_direct_impl(const EmbedAttributes& /*attrs*/, TensorView& output,
                       std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto& weight = inputs[0];
    const auto& indices = inputs[1];

    const int64_t V = weight.shape(0);
    const int64_t dim = weight.shape(1);
    const int64_t num_indices = indices.numel();

    const T* weight_ptr = weight.ptr<T>();
    // The row step is the pitch, whatever the rank: a rank-2 [V][dim] table is
    // the same model, and its rows may be padded like any other.
    const int64_t w_row_stride = weight.row_stride_elems();

    T* out_ptr = output.ptr<T>();
    const int64_t out_row_stride = output.row_stride_elems();
    const bool is_i64 = (indices.data_type() == DataType::s64);
    const size_t row_bytes = static_cast<size_t>(dim) * sizeof(T);

    auto body = [&](int64_t n) {
        int64_t idx;
        if (is_i64) {
            idx = static_cast<const int64_t*>(indices.ptr<void>())[n];
        } else {
            idx = static_cast<const int32_t*>(indices.ptr<void>())[n];
        }

        if (idx < 0) {
            idx = 0;
        }
        if (idx >= V) {
            idx = V - 1;
        }

        std::memcpy(out_ptr + n * out_row_stride, weight_ptr + idx * w_row_stride, row_bytes);
    };

    ctx.cpu.run(0, num_indices, body);
}

template <typename T> // T = weight storage type (int8_t / uint8_t)
void embed_int8_dequant_impl(const EmbedAttributes& /*attrs*/, TensorView& output,
                             std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto& weight = inputs[0];
    const auto& indices = inputs[1];

    const auto& qp = weight.quant_params();
    const bool per_row = (qp.granularity == QuantGranularity::PerToken) ||
                         (qp.granularity == QuantGranularity::PerChannel);
    NNOPS_ASSERT(per_row);
    const bool has_zp = (qp.zero_point_data != nullptr);

    const int64_t V = weight.shape(0);
    const int64_t dim = weight.shape(1);
    const int64_t num_indices = indices.numel();

    const T* weight_ptr = weight.ptr<T>();
    const int64_t w_row_elems = dim; // int8/uint8: 1 byte per element

    const bool out_f16 = (output.data_type() == DataType::f16);
    const bool is_i64 = (indices.data_type() == DataType::s64);
    const int64_t out_row_stride = output.row_stride_elems();

    const int dim_i = static_cast<int>(dim);

    const auto resolve_idx = [&](int64_t n) -> int64_t {
        int64_t idx = is_i64 ? static_cast<const int64_t*>(indices.ptr<void>())[n] :
                               static_cast<const int32_t*>(indices.ptr<void>())[n];
        if (idx < 0) {
            idx = 0;
        }
        if (idx >= V) {
            idx = V - 1;
        }
        return idx;
    };

    const auto body = [&](int64_t n) {
        const int64_t idx = resolve_idx(n);
        const T* w_row = weight_ptr + idx * w_row_elems;

        const float s_val = qp.scale_data[idx];
        const float zp_val = has_zp ? static_cast<float>(qp.zero_point_data[idx]) : 0.0f;

        if (out_f16) {
            half* dst = output.ptr<half>() + n * out_row_stride;
            quant_kernel::dequantization<T>(1, dim_i, dst, dim_i, w_row, dim_i, &s_val, &zp_val);
        } else if (output.data_type() == DataType::bf16) {
            // The arch kernel has f32 and f16 stores only, so a bf16 row
            // dequantizes through a stack chunk and narrows on the way out.
            bfloat16* dst = output.ptr<bfloat16>() + n * out_row_stride;
            constexpr int kChunk = 256;
            float tmp[kChunk];
            for (int64_t off = 0; off < dim; off += kChunk) {
                const int c = static_cast<int>(std::min<int64_t>(kChunk, dim - off));
                quant_kernel::dequantization<T>(1, c, tmp, c, w_row + off, c, &s_val, &zp_val);
                for (int i = 0; i < c; ++i) {
                    simd::s_store(&dst[off + i], tmp[i]);
                }
            }
        } else {
            float* dst = output.ptr<float>() + n * out_row_stride;
            quant_kernel::dequantization<T>(1, dim_i, dst, dim_i, w_row, dim_i, &s_val, &zp_val);
        }
    };

    ctx.cpu.run(0, num_indices, body);
}

inline float embed_f16_at(const uint8_t* p)
{
    uint16_t bits = 0;
    std::memcpy(&bits, p, sizeof(bits));
    return half_to_float(half_from_bits(bits));
}

void unpack_q6k_block(const uint8_t* p, float* y)
{
    const float d = embed_f16_at(p + 208);
    const uint8_t* ql = p;
    const uint8_t* qh = p + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = static_cast<int8_t>(
                (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = static_cast<int8_t>(
                (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = static_cast<int8_t>(
                (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = static_cast<int8_t>(
                (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

template <class OutT>
void embed_block_impl(const EmbedAttributes& /*attrs*/, TensorView& output,
                      std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto& weight = inputs[0];
    const auto& indices = inputs[1];
    const DataType fmt = weight.data_type();
    const int64_t V = weight.shape(0);
    const int64_t dim = weight.shape(1);
    const int64_t num_indices = indices.numel();
    const int64_t be = data_type_block_elems(fmt);
    const int64_t block_bytes = static_cast<int64_t>(data_type_block_bytes(fmt));
    const int64_t row_blocks = dim / be;
    const int64_t row_bytes = weight.row_stride_elems() * block_bytes;
    const int64_t out_row_stride = output.row_stride_elems();
    const bool is_i64 = (indices.data_type() == DataType::s64);
    const uint8_t* const table = weight.ptr<uint8_t>();
    OutT* const out_ptr = output.ptr<OutT>();

    auto body = [&](int64_t n) {
        int64_t idx = is_i64
                          ? static_cast<const int64_t*>(indices.ptr<void>())[n]
                          : static_cast<const int32_t*>(indices.ptr<void>())[n];
        idx = idx < 0 ? 0 : (idx >= V ? V - 1 : idx);
        const uint8_t* const row = table + idx * row_bytes;
        OutT* const out_row = out_ptr + n * out_row_stride;
        for (int64_t b = 0; b < row_blocks; ++b) {
            float tmp[256];
            const uint8_t* blk = row + b * block_bytes;
            if (fmt == DataType::q6_k) {
                unpack_q6k_block(blk, tmp);
            } else {
                q4_unpack_block(blk, tmp, fmt);
            }
            for (int64_t j = 0; j < be; ++j) {
                if constexpr (std::is_same_v<OutT, half>) {
                    out_row[b * be + j] = float_to_half(tmp[j]);
                } else {
                    out_row[b * be + j] = tmp[j];
                }
            }
        }
    };
    ctx.cpu.run(0, num_indices, body);
}

} // anonymous namespace

Status embed_cpu(const EmbedAttributes& attrs, TensorView& output,
                 std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const auto w_dtype = inputs[0].data_type();
    const auto o_dtype = output.data_type();

    if (w_dtype == DataType::f32) {
        embed_direct_impl<float>(attrs, output, inputs, ctx);
        return Status::ok;
    }
    if (w_dtype == DataType::f16) {
        embed_direct_impl<half>(attrs, output, inputs, ctx);
        return Status::ok;
    }
#ifdef NNOPS_ARCH_AARCH64
    if (w_dtype == DataType::bf16) {
        embed_direct_impl<bfloat16>(attrs, output, inputs, ctx);
        return Status::ok;
    }
#endif

    NNOPS_ASSERT(is_float_dtype(o_dtype));
    if (w_dtype == DataType::s8) {
        embed_int8_dequant_impl<int8_t>(attrs, output, inputs, ctx);
    } else if (w_dtype == DataType::u8) {
        embed_int8_dequant_impl<uint8_t>(attrs, output, inputs, ctx);
    } else if (w_dtype == DataType::q4_0 || w_dtype == DataType::q4_1 ||
               w_dtype == DataType::q8_0 || w_dtype == DataType::q6_k) {
        if (o_dtype == DataType::f16) {
            embed_block_impl<half>(attrs, output, inputs, ctx);
        } else {
            embed_block_impl<float>(attrs, output, inputs, ctx);
        }
    } else {
        NNOPS_ASSERT(!"embed_cpu: unsupported weight dtype");
    }
    return Status::ok;
}

} // namespace nnops::backend::cpu
