#pragma once
/// @file q4_exact_ref.hpp
/// @brief Exact host oracle for the CUDA w4a16 tests: decode the block-packed
///        weight to f32 and accumulate in f32, the arithmetic the CUDA q4
///        kernels aim at (f16 activations widened to f32, block weights decoded
///        to f32). The 16-bit tile panels round the decoded weights to f16 on
///        the way in; the tests' tolerances cover that rounding.
///
/// The CPU q4 routes are not an exact oracle for these cases: for K >= 256 the
/// CPU quantizes the activation to q8 per 32-value block (w4a8), while the CUDA
/// w4a16 kernels do not. Comparing the two measures that approximation and
/// overflows a tight tolerance on cancelled deep-K outputs.
#ifdef NNOPS_HAS_CUDA

#include "common/cuda_test_helper.hpp"
#include "nnops/core/epilogue.hpp"
#include "nnops/detail/q4.hpp"

#include <algorithm>
#include <vector>

namespace nnops::test {

/// Decode @p rows block rows of @p cols values (blocks packed along the last
/// dimension) from a HostTensor into dense row-major f32.
inline std::vector<float> q4_decode_host_rows(const HostTensor& w, int64_t rows, int64_t cols,
                                              DataType fmt)
{
    const int64_t be = data_type_block_elems(fmt);
    const int64_t blocks = (cols + be - 1) / be;
    const size_t bb = data_type_block_bytes(fmt);
    std::vector<float> out(static_cast<size_t>(rows * cols));
    const uint8_t* p = reinterpret_cast<const uint8_t*>(w.bytes.data());
    float vals[64];
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < blocks; ++b) {
            q4_unpack_block(p + static_cast<size_t>(r * blocks + b) * bb, vals, fmt);
            const int64_t base = b * be;
            const int64_t n = std::min<int64_t>(be, cols - base);
            for (int64_t j = 0; j < n; ++j) {
                out[static_cast<size_t>(r * cols + base + j)] = vals[j];
            }
        }
    }
    return out;
}

/// Exact MatMul(A f16, B block-packed) with the operator post-pass
/// (alpha, bias, beta*old, epilogue), writing the f16 destination.
inline void q4_exact_matmul(const MatMulAttributes& attrs, TensorView& out,
                            const TensorView& a, const HostTensor& b_host,
                            const HostTensor* bias)
{
    using backend::cpu::float_to_half;
    using backend::cpu::half;
    using backend::cpu::half_to_float;

    const TensorView& b = b_host.view;
    const int64_t ar = a.rank();
    const int64_t br = b.rank();
    const int64_t M = attrs.transpose_a ? a.shape(ar - 1) : a.shape(ar - 2);
    const int64_t K = attrs.transpose_a ? a.shape(ar - 2) : a.shape(ar - 1);
    const int64_t N = attrs.transpose_b ? b.shape(br - 2) : b.shape(br - 1);
    const int64_t pb0 = b.shape(br - 2);
    const int64_t pb1 = b.shape(br - 1);
    const int64_t a_batch_n = ar - 2;
    const int64_t b_batch_n = br - 2;
    int64_t b_batch = 1;
    for (int64_t d = 0; d < b_batch_n; ++d) {
        b_batch *= b.shape(d);
    }
    const std::vector<float> b_dec =
        q4_decode_host_rows(b_host, b_batch * pb0, pb1, b.data_type());

    const int64_t orank = out.rank();
    const int64_t obatch_n = orank - 2;
    int64_t obatch = 1;
    for (int64_t d = 0; d < obatch_n; ++d) {
        obatch *= out.shape(d);
    }
    const auto* a_ptr = a.ptr<half>();
    const auto* bias_ptr = bias != nullptr ? bias->view.ptr<half>() : nullptr;
    auto* o_ptr = out.ptr<half>();
    const int64_t a_rs = a.row_stride_elems();
    const int64_t o_rs = out.stride_elems(orank - 2);

    for (int64_t bi = 0; bi < obatch; ++bi) {
        int64_t coord[8] = {};
        int64_t rem = bi;
        for (int64_t d = obatch_n - 1; d >= 0; --d) {
            coord[d] = rem % out.shape(d);
            rem /= out.shape(d);
        }
        int64_t a_base = 0;
        int64_t o_base = 0;
        int64_t b_bf = 0;
        for (int64_t d = 0; d < a_batch_n; ++d) {
            const int64_t odim = d + (obatch_n - a_batch_n);
            const int64_t c = (a.shape(d) == 1) ? 0 : coord[odim];
            a_base += c * a.stride_elems(d);
        }
        for (int64_t d = 0; d < b_batch_n; ++d) {
            const int64_t odim = d + (obatch_n - b_batch_n);
            const int64_t c = (b.shape(d) == 1) ? 0 : coord[odim];
            b_bf = b_bf * b.shape(d) + c;
        }
        for (int64_t d = 0; d < obatch_n; ++d) {
            o_base += coord[d] * out.stride_elems(d);
        }
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                float sum = 0.0f;
                for (int64_t k = 0; k < K; ++k) {
                    const int64_t r = attrs.transpose_a ? k : m;
                    const int64_t c = attrs.transpose_a ? m : k;
                    const float av = half_to_float(a_ptr[a_base + r * a_rs + c]);
                    const int64_t brow = attrs.transpose_b ? n : k;
                    const int64_t bcol = attrs.transpose_b ? k : n;
                    const float bv = b_dec[static_cast<size_t>((b_bf * pb0 + brow) * pb1 + bcol)];
                    sum += av * bv;
                }
                if (attrs.alpha != 1.0f) {
                    sum *= attrs.alpha;
                }
                if (bias_ptr != nullptr) {
                    sum += half_to_float(bias_ptr[n]);
                }
                const int64_t oi = o_base + m * o_rs + n;
                const float old = half_to_float(o_ptr[oi]);
                if (attrs.beta != 0.0f) {
                    sum += attrs.beta * old;
                }
                o_ptr[oi] = float_to_half(apply_epilogue(attrs.epilogue, sum));
            }
        }
    }
}

/// Exact Linear(X f16, W block-packed [N, K]): bias, epilogue, then add_to.
inline void q4_exact_linear(const LinearAttributes& attrs, TensorView& out,
                            const TensorView& x, const HostTensor& w_host,
                            const HostTensor* bias)
{
    using backend::cpu::float_to_half;
    using backend::cpu::half;
    using backend::cpu::half_to_float;

    const TensorView& w = w_host.view;
    const int64_t xr = x.rank();
    const int64_t K = x.shape(xr - 1);
    const int64_t N = w.shape(0);
    const int64_t rows = x.numel() / K;
    const std::vector<float> w_dec =
        q4_decode_host_rows(w_host, N, K, w.data_type());
    const auto* xp = x.ptr<half>();
    auto* op = out.ptr<half>();
    const auto* bp = bias != nullptr ? bias->view.ptr<half>() : nullptr;

    for (int64_t r = 0; r < rows; ++r) {
        int64_t rem = r;
        int64_t x_base = 0;
        int64_t o_base = 0;
        for (int64_t d = xr - 2; d >= 0; --d) {
            const int64_t coord = rem % x.shape(d);
            rem /= x.shape(d);
            x_base += coord * x.stride_elems(d);
            o_base += coord * out.stride_elems(d);
        }
        for (int64_t n = 0; n < N; ++n) {
            float sum = 0.0f;
            const float* wr = w_dec.data() + static_cast<size_t>(n * K);
            for (int64_t k = 0; k < K; ++k) {
                sum += half_to_float(xp[x_base + k]) * wr[k];
            }
            if (bp != nullptr) {
                sum += half_to_float(bp[n]);
            }
            sum = apply_epilogue(attrs.epilogue, sum);
            const int64_t oi = o_base + n;
            if (attrs.add_to) {
                sum += half_to_float(op[oi]);
            }
            op[oi] = float_to_half(sum);
        }
    }
}

} // namespace nnops::test
#endif  // NNOPS_HAS_CUDA
