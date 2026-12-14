#pragma once
/// @file simd_permute.hpp
/// @brief Tiled 2D transpose via v_transpose_8x8 — the core of the Permute
/// operator's last-two-dims swap (2D transpose, batched (B,M,K)->(B,K,M)).
///
/// Full 8×8 tiles transpose in registers with the unpack/permute intrinsics;
/// partial right/bottom edge tiles fall back to a scalar element copy. The
/// caller owns the parallelism — this takes one matrix.

#include "nnops/detail/simd/simd.hpp"

#include <algorithm>

namespace nnops::kernel {

using namespace simd;

/// Narrow-row transpose [M × K] -> [K × M] with M <= 4: every 8x8 tile is a
/// partial tile, so the generic body falls back to the scalar per-element walk
/// for the whole plane. Walking output rows in order (and unrolling M) turns
/// the 3-channel NCHW<->NHWC boundary into three sequential input streams and
/// one sequential output stream.
template <int M, typename T>
inline void transpose_narrow_rows(const T* in_ptr, T* out_ptr, int64_t K, int64_t in_ld,
                                  int64_t out_ld)
{
    for (int64_t k = 0; k < K; ++k) {
        T* dst = out_ptr + k * out_ld;
        for (int m = 0; m < M; ++m) {
            dst[m] = in_ptr[m * in_ld + k];
        }
    }
}

/// Narrow-column transpose [M × K] -> [K × M] with K <= 4: walk source rows
/// in order and scatter into the K sequential destination streams.
template <int K, typename T>
inline void transpose_narrow_cols(const T* in_ptr, T* out_ptr, int64_t M, int64_t in_ld,
                                  int64_t out_ld)
{
    for (int64_t m = 0; m < M; ++m) {
        const T* src = in_ptr + m * in_ld;
        for (int k = 0; k < K; ++k) {
            out_ptr[k * out_ld + m] = src[k];
        }
    }
}

/// Transpose [M × K] at @p in_ptr (row stride @p in_ld) to [K × M] at
/// @p out_ptr (row stride @p out_ld).
template <typename T>
inline void tiled_transpose_2d(const T* in_ptr, T* out_ptr, int64_t M, int64_t K, int64_t in_ld,
                               int64_t out_ld)
{
    if (M >= 2 && M <= 4 && K >= 16) {
        switch (M) {
        case 2:
            transpose_narrow_rows<2>(in_ptr, out_ptr, K, in_ld, out_ld);
            return;
        case 3:
            transpose_narrow_rows<3>(in_ptr, out_ptr, K, in_ld, out_ld);
            return;
        default:
            transpose_narrow_rows<4>(in_ptr, out_ptr, K, in_ld, out_ld);
            return;
        }
    }
    if (K >= 2 && K <= 4 && M >= 16) {
        switch (K) {
        case 2:
            transpose_narrow_cols<2>(in_ptr, out_ptr, M, in_ld, out_ld);
            return;
        case 3:
            transpose_narrow_cols<3>(in_ptr, out_ptr, M, in_ld, out_ld);
            return;
        default:
            transpose_narrow_cols<4>(in_ptr, out_ptr, M, in_ld, out_ld);
            return;
        }
    }
    constexpr int64_t TILE = 8; // SIMD lane width for both f32/f16
    const int64_t num_tile_rows = (M + TILE - 1) / TILE;

    for (int64_t ti = 0; ti < num_tile_rows; ++ti) {
        const int64_t i = ti * TILE; // start row in input
        const int64_t tile_m = std::min(TILE, M - i);

        for (int64_t j = 0; j < K; j += TILE) {
            const int64_t tile_k = std::min(TILE, K - j);

            if (tile_m == TILE && tile_k == TILE) {
                auto r0 = v_load(&in_ptr[(i + 0) * in_ld + j]);
                auto r1 = v_load(&in_ptr[(i + 1) * in_ld + j]);
                auto r2 = v_load(&in_ptr[(i + 2) * in_ld + j]);
                auto r3 = v_load(&in_ptr[(i + 3) * in_ld + j]);
                auto r4 = v_load(&in_ptr[(i + 4) * in_ld + j]);
                auto r5 = v_load(&in_ptr[(i + 5) * in_ld + j]);
                auto r6 = v_load(&in_ptr[(i + 6) * in_ld + j]);
                auto r7 = v_load(&in_ptr[(i + 7) * in_ld + j]);

                v_transpose_8x8(r0, r1, r2, r3, r4, r5, r6, r7);

                v_store(&out_ptr[(j + 0) * out_ld + i], r0);
                v_store(&out_ptr[(j + 1) * out_ld + i], r1);
                v_store(&out_ptr[(j + 2) * out_ld + i], r2);
                v_store(&out_ptr[(j + 3) * out_ld + i], r3);
                v_store(&out_ptr[(j + 4) * out_ld + i], r4);
                v_store(&out_ptr[(j + 5) * out_ld + i], r5);
                v_store(&out_ptr[(j + 6) * out_ld + i], r6);
                v_store(&out_ptr[(j + 7) * out_ld + i], r7);
            } else {
                for (int64_t mi = 0; mi < tile_m; ++mi) {
                    for (int64_t kj = 0; kj < tile_k; ++kj) {
                        out_ptr[(j + kj) * out_ld + (i + mi)] = in_ptr[(i + mi) * in_ld + (j + kj)];
                    }
                }
            }
        }
    }
}

} // namespace nnops::kernel
