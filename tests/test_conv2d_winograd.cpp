/// @file test_conv2d_winograd.cpp
/// @brief Unit tests for the Winograd Conv2D path (k3s1),
///        F(2×2,3×3) and F(4×4,3×3).
///
/// The weight transform is checked against a naive scalar reference written
/// longhand from each order's definition; the F(4,3) input and output
/// transforms are checked on NHWC planes. The order policy is pinned at
/// its fences: winograd_applicable's admission and wino_pick_order's F(2,3) /
/// F(4,3) decision.
///
/// The end-to-end Winograd-vs-reference cases live in
/// test_conv2d, where the activation, the HWIO filter and the prepacked U are
/// all NHWC.
///
/// Winograd and direct convolution are algebraically equal but not bit-identical
/// (the transform reorders the sums and, at f16, adds a rounding step), so those
/// comparisons are tolerance-based.

#include "nnops/ops/conv2d.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/detail/half.hpp"
#include "backend/cpu/conv/conv2d_winograd.h"
#include "backend/cpu/matmul/matmul_helper.h"
#include "backend/cpu/simd_kernel/simd_winograd.hpp"
#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace nnops;
using nnops::backend::cpu::half;
using nnops::backend::cpu::float_to_half;
using nnops::backend::cpu::half_to_float;

// ============================================================
// Transform matrices, restated independently of the kernel
// ============================================================
//
// Bᵀ is applied as (d·B) then (Bᵀ·e); Aᵀ as (Aᵀ·m) then (·A); G as written.
// Longhand, so a typo in simd_winograd.hpp cannot hide behind a shared helper.

static void naive_gggt(const float g[3][3], float u[4][4]) {
    static const float G[4][3] = {
        {1.0f, 0.0f, 0.0f}, {0.5f, 0.5f, 0.5f},
        {0.5f, -0.5f, 0.5f}, {0.0f, 0.0f, 1.0f}};
    float t[4][3];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 3; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 3; ++k) { s += G[i][k] * g[k][j]; }
            t[i][j] = s;
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 3; ++k) { s += t[i][k] * G[j][k]; }  // ·Gᵀ
            u[i][j] = s;
        }
    }
}

// ---- the F(4,3) matrices, restated the same way ---------------------------

static void naive_btdb43(const float d[6][6], float v[6][6]) {
    static const float Bt[6][6] = {
        {4, 0, -5, 0, 1, 0}, {0, -4, -4, 1, 1, 0}, {0, 4, -4, -1, 1, 0},
        {0, -2, -1, 2, 1, 0}, {0, 2, -1, -2, 1, 0}, {0, 4, 0, -5, 0, 1}};
    float e[6][6];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 6; ++k) { s += d[i][k] * Bt[j][k]; }  // d·B
            e[i][j] = s;
        }
    }
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 6; ++k) { s += Bt[i][k] * e[k][j]; }
            v[i][j] = s;
        }
    }
}

static void naive_atma43(const float m[6][6], float y[4][4]) {
    static const float At[4][6] = {
        {1, 1, 1, 1, 1, 0}, {0, 1, -1, 2, -2, 0},
        {0, 1, 1, 4, 4, 0}, {0, 1, -1, 8, -8, 1}};
    float t[4][6];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 6; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 6; ++k) { s += At[i][k] * m[k][j]; }
            t[i][j] = s;
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 6; ++k) { s += t[i][k] * At[j][k]; }
            y[i][j] = s;
        }
    }
}

static void naive_gggt43(const float g[3][3], float u[6][6]) {
    static const float G[6][3] = {
        {1.0f / 4.0f, 0.0f, 0.0f},
        {-1.0f / 6.0f, -1.0f / 6.0f, -1.0f / 6.0f},
        {-1.0f / 6.0f, 1.0f / 6.0f, -1.0f / 6.0f},
        {1.0f / 24.0f, 1.0f / 12.0f, 1.0f / 6.0f},
        {1.0f / 24.0f, -1.0f / 12.0f, 1.0f / 6.0f},
        {0.0f, 0.0f, 1.0f}};
    float t[6][3];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 3; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 3; ++k) { s += G[i][k] * g[k][j]; }
            t[i][j] = s;
        }
    }
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 3; ++k) { s += t[i][k] * G[j][k]; }
            u[i][j] = s;
        }
    }
}

// ============================================================
// Transform unit tests
// ============================================================

NNOPS_TEST(wino_weight_transform_matches_naive) {
    test::XorShift128 rng(0xC0FFEE);
    for (int trial = 0; trial < 20; ++trial) {
        float g[3][3], ubuf[4][4];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) { g[i][j] = rng.next_float(-2.0f, 2.0f); }
        }
        nnops::kernel::winograd_weight_transform(&g[0][0], 3, &ubuf[0][0], 4);
        float want[4][4];
        naive_gggt(g, want);
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                NNOPS_EXPECT_NEAR(ubuf[i][j], want[i][j], 1e-5f);
            }
        }
    }
}

NNOPS_TEST(wino_weight_transform_plane_strides) {
    // Same transform, but with the p = i·4 + j position scattered into 16
    // planes the way prepack stores U (ld_u = 4·plane, ld_c = plane).
    const int plane = 3;  // pretend OC·ICG == 3
    const int ld_u = 4 * plane;
    const int ld_c = plane;
    test::XorShift128 rng(42);
    float g[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) { g[i][j] = rng.next_float(-1.0f, 1.0f); }
    }
    std::vector<float> u(16 * plane, -99.0f);
    nnops::kernel::winograd_weight_transform(&g[0][0], 3, u.data(), ld_u, ld_c);

    float want[4][4];
    naive_gggt(g, want);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const int p = i * 4 + j;
            NNOPS_EXPECT_NEAR(u[p * plane + 0], want[i][j], 1e-5f);
        }
    }
}

// ============================================================
// F(4,3) transforms
// ============================================================

NNOPS_TEST(wino43_weight_transform_matches_naive) {
    // p = i·6 + j, scattered into 36 planes the way prepack stores U.
    const int plane = 3;
    const int ld_u = 6 * plane;
    const int ld_c = plane;
    test::XorShift128 rng(0x43);
    for (int trial = 0; trial < 20; ++trial) {
        float g[3][3];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) { g[i][j] = rng.next_float(-2.0f, 2.0f); }
        }
        std::vector<float> u(36 * plane, -99.0f);
        nnops::kernel::winograd43_weight_transform(&g[0][0], 3, u.data(), ld_u, ld_c);

        float want[6][6];
        naive_gggt43(g, want);
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                NNOPS_EXPECT_NEAR(u[(i * 6 + j) * plane], want[i][j], 1e-6f);
            }
        }
    }
}

NNOPS_TEST(wino43_input_transform_matches_naive) {
    // A 12x12 NHWC plane holds four 4x4 tiles in a row and three tile rows; the
    // window of the corner tile reads four rows and columns of zeros.
    constexpr int IH = 12, IW = 12, IC = 8;
    constexpr int64_t kVPlane = 8;  // one tile per position
    std::vector<float> plane(static_cast<size_t>(IH * IW * IC));
    test::XorShift128 rng(0x4343);
    for (auto& x : plane) { x = rng.next_float(-3.0f, 3.0f); }

    std::vector<float> v(36 * kVPlane, -99.0f);
    const int th = 2, tw = 2;  // tile [8..11] x [8..11]: its window ends at 13
    nnops::kernel::winograd43_input<float>(
        plane.data(), IW * IC, IC, 4 * th, 4 * tw, IH, IW,
        v.data(), kVPlane, IC);

    for (int k = 0; k < IC; ++k) {
        float d[6][6];
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                const int h = 4 * th + r, w = 4 * tw + c;
                d[r][c] = (h < IH && w < IW)
                        ? plane[static_cast<size_t>((h * IW + w) * IC + k)] : 0.0f;
            }
        }
        float want[6][6];
        naive_btdb43(d, want);
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                NNOPS_EXPECT_NEAR(v[(i * 6 + j) * kVPlane + k], want[i][j], 1e-3f);
            }
        }
    }
}

NNOPS_TEST(wino43_output_transform_matches_naive) {
    // m is [pos][oc] for one tile; the write-back adds the bias and applies the
    // epilogue on the four real outputs, and a null destination writes nothing.
    constexpr int kOcn = 8;
    std::vector<float> m(36 * kOcn);
    test::XorShift128 rng(0x434343);
    for (auto& x : m) { x = rng.next_float(-2.0f, 2.0f); }
    std::vector<float> bias(kOcn);
    for (auto& b : bias) { b = rng.next_float(-1.0f, 1.0f); }

    std::vector<float> out(16 * kOcn, -7.0f);
    float* p[4][4];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) { p[r][c] = out.data() + (r * 4 + c) * kOcn; }
    }
    p[3][2] = nullptr;  // past the output extent: must stay untouched
    const Epilogue ep{};
    nnops::kernel::winograd43_output<float>(m.data(), kOcn, p, ep, bias.data(),
                                                 false, kOcn);

    for (int k = 0; k < kOcn; ++k) {
        float mm[6][6];
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) { mm[i][j] = m[(i * 6 + j) * kOcn + k]; }
        }
        float want[4][4];
        naive_atma43(mm, want);
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                const float got = out[static_cast<size_t>((r * 4 + c) * kOcn + k)];
                if (p[r][c] == nullptr) {
                    NNOPS_EXPECT_EQ(got, -7.0f);
                } else {
                    NNOPS_EXPECT_NEAR(got, want[r][c] + bias[k], 1e-3f);
                }
            }
        }
    }
}

// ============================================================
// Selection policy and the Auto algorithm
// ============================================================

NNOPS_TEST(wino_applicable_thresholds) {
    Conv2DAttributes a;
    a.kernel_size = {3, 3};
    a.padding = {1, 1};

    // Every condition met: k3s1, 32 channels, a 14x14 input.
    NNOPS_EXPECT_TRUE(winograd_applicable(a, 32, 14, 14));
    NNOPS_EXPECT_TRUE(winograd_applicable(a, 512, 56, 56));

    NNOPS_EXPECT_FALSE(winograd_applicable(a, 31, 14, 14));  // too few channels
    NNOPS_EXPECT_FALSE(winograd_applicable(a, 64, 6, 14));   // too short
    NNOPS_EXPECT_FALSE(winograd_applicable(a, 64, 14, 6));   // too narrow

    // The plane floor is 7x7: it flattens its tiles and keeps
    // winning down to one tile row.
    NNOPS_EXPECT_TRUE(winograd_applicable(a, 64, 7, 7));
    NNOPS_EXPECT_FALSE(winograd_applicable(a, 64, 6, 7));
    NNOPS_EXPECT_FALSE(winograd_applicable(a, 64, 7, 6));
    NNOPS_EXPECT_TRUE(winograd_applicable(a, 512, 14, 14));

    Conv2DAttributes k1 = a;
    k1.kernel_size = {1, 1};
    NNOPS_EXPECT_FALSE(winograd_applicable(k1, 64, 28, 28));

    Conv2DAttributes s2 = a;
    s2.stride = {2, 2};
    NNOPS_EXPECT_FALSE(winograd_applicable(s2, 64, 28, 28));

    // Dilation is not a fence in itself: the d×d phases are each an ordinary
    // 3×3 conv on a decimated subgrid, so the multiply saving and transform
    // cost are unchanged — the plane floor just applies to that subgrid.
    Conv2DAttributes d2 = a;
    d2.dilation = {2, 2};
    NNOPS_EXPECT_TRUE(winograd_applicable(d2, 64, 28, 28));
    // Heavy dilation falls out: the fence applies to a phase's decimated
    // subgrid, and a 75x100 plane at d12 is a 6x8 subgrid — a Winograd tile
    // would be mostly empty, so the im2col route keeps the ASPP convs.
    Conv2DAttributes d12 = a;
    d12.dilation = {12, 36};
    NNOPS_EXPECT_FALSE(winograd_applicable(d12, 2048, 75, 100));
    // d2 on a 16x16 plane is an 8x8 subgrid per phase: still inside the fence.
    Conv2DAttributes d2_small = a;
    d2_small.dilation = {2, 2};
    NNOPS_EXPECT_TRUE(winograd_applicable(d2_small, 64, 16, 16));

    // winograd_applicable is advice about the geometry, not a route switch:
    // the caller's off switch is simply not setting algorithm = Winograd.
    Conv2DAttributes off = a;
    off.algorithm = ConvAlgorithm::ImplicitGemm;
    NNOPS_EXPECT_TRUE(winograd_applicable(off, 64, 28, 28));
}

NNOPS_TEST(wino_pick_order_fences) {
    using nnops::backend::cpu::WinoOrder;
    using nnops::backend::cpu::wino_pick_order;
    // f16 picks on the same rules as f32: F(4,3) from the plane floor up, with
    // no channel fence (the wider error is documented, not gated) ...
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f16, 32, 32, 56, 56) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f16, 64, 64, 56, 56) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f16, 128, 128, 56, 56) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f16, 256, 256, 14, 14, 4) ==
                      WinoOrder::F43);
    // ... and F(2,3) below the plane floor. A 512x512 f16 filter is an 18.9 MB
    // U and still takes F(4,3) where the plane can amortize it: the blob size
    // is not the test, the plane is.
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f16, 64, 64, 7, 7) ==
                      WinoOrder::F23);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f16, 512, 512, 56, 56) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f16, 512, 512, 14, 14, 4) ==
                      WinoOrder::F43);
    // The floor moves with the team: a 14x14 plane is one
    // whole-plane block on a small pool (1.47x of F(2,3) at 1 thread on
    // 256->256), and past four workers that block stops filling the pool
    // (0.60x at 20).
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 64, 64, 28, 28, 20) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 64, 64, 28, 28, 1) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 256, 256, 14, 14, 1) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 256, 256, 14, 14, 4) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 256, 256, 14, 14, 20) ==
                      WinoOrder::F23);
    // F(4,3) from a 28x28 plane up ...
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 64, 64, 28, 28) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 256, 256, 56, 56) ==
                      WinoOrder::F43);
    // ... and down to 14, where a single whole-plane block still pays. Under
    // that floor it does not: 7x7 is a 4-tile grid and F(4,3) measured 1.6x
    // F(2,3) there.
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 512, 64, 27, 56) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 512, 64, 13, 56) ==
                      WinoOrder::F23);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 64, 64, 7, 7) ==
                      WinoOrder::F23);
    // An unknown plane takes the safe order — as 0 or as the -1 sentinel, and
    // one unknown half is enough: the order is priced on both.
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 64, 64, 0, 0) ==
                      WinoOrder::F23);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 64, 64, -1, 56) ==
                      WinoOrder::F23);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 64, 64, 56, -1) ==
                      WinoOrder::F23);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 64, 64, -1, -1) ==
                      WinoOrder::F23);
    // There is no U-size fence: 36 positions x IC x OC x 4 B is 37.7 MB at
    // 512x512 (2.4x the L3) and F(4,3) still beats F(2,3)'s 16.8 MB blob from a
    // 12x12 plane up — 1.3x at 12x12 and 14x14, 1.5-2.1x from 16x16, measured
    // at 1, 4, 8 and 10 workers. The blob is streamed once per tile block, so
    // what it costs is bytes per tile, and the plane is the thing that says how
    // many tiles there are. Every channel count takes the same decision.
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 512, 512, 56, 56) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 512, 512, 28, 28) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 512, 512, 14, 14, 4) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 512, 256, 28, 28) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 256, 128, 28, 28) ==
                      WinoOrder::F43);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 256, 256, 28, 28) ==
                      WinoOrder::F43);
    // The plane floor is what still fences the huge-U cases: under it the
    // padded last tile wastes part of the plane and the transform has too few
    // tiles to amortize (10x10 measured a wash at 8-10 workers, 7x7 a loss).
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 512, 512, 13, 56) ==
                      WinoOrder::F23);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 512, 512, 10, 10, 8) ==
                      WinoOrder::F23);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 512, 512, 7, 7, 1) ==
                      WinoOrder::F23);
    // ... and it climbs with the team, so the same 14x14 huge-U layer takes
    // F(4,3) on four workers and F(2,3) on ten.
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 512, 512, 14, 14, 10) ==
                      WinoOrder::F23);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 512, 512, 20, 20, 10) ==
                      WinoOrder::F23);
    NNOPS_EXPECT_TRUE(wino_pick_order(DataType::f32, 512, 512, 28, 28, 10) ==
                      WinoOrder::F43);
}

// ============================================================
// The dynamically quantized activation route
// ============================================================
//
// The filter is genuinely s8 (per-channel scales, as a quantized model ships
// it); the activation stays fp and is quantized per V row inside the kernel.
// The oracle is a direct NHWC convolution over the *dequantized* filter, so the
// only error left is the transform-domain quantization this route introduces.
//
// The reference reads the same storage the kernel does (an f16 activation's
// reference uses the f16-rounded values), so a storage cast is not counted.

namespace {

inline float dq_as_float(float v) { return v; }
inline float dq_as_float(half v) { return half_to_float(v); }

template <class T> inline T dq_store(float v);
template <> inline float dq_store<float>(float v) { return v; }
template <> inline half dq_store<half>(float v) { return float_to_half(v); }

/// Direct NHWC k3s1 correlation over an fp HWIO filter, in double.
void dq_direct_ref(std::span<const float> in, int64_t N, int64_t H, int64_t W, int64_t IC,
                   std::span<const float> w, int64_t OC, int64_t G, int64_t pad,
                   std::span<const float> bias, std::span<const float> residual,
                   std::vector<float>& out, int64_t dil = 1)
{
    const int64_t ICG = IC / G;
    const int64_t OCG = OC / G;
    const int64_t OH = H + 2 * pad - 2 * dil;
    const int64_t OW = W + 2 * pad - 2 * dil;
    out.assign(static_cast<size_t>(N * OH * OW * OC), 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t oc = 0; oc < OC; ++oc) {
            const int64_t gg = oc / OCG;
            const int64_t ol = oc - gg * OCG;
            (void)ol;
            for (int64_t oh = 0; oh < OH; ++oh) {
                for (int64_t ow = 0; ow < OW; ++ow) {
                    double acc = bias[static_cast<size_t>(oc)];
                    for (int64_t icl = 0; icl < ICG; ++icl) {
                        for (int64_t kh = 0; kh < 3; ++kh) {
                            const int64_t ih = oh + kh * dil - pad;
                            if (ih < 0 || ih >= H) { continue; }
                            for (int64_t kw = 0; kw < 3; ++kw) {
                                const int64_t iw = ow + kw * dil - pad;
                                if (iw < 0 || iw >= W) { continue; }
                                const float x = in[static_cast<size_t>(
                                    ((n * H + ih) * W + iw) * IC + gg * ICG + icl)];
                                const float ww = w[static_cast<size_t>(
                                    ((kh * 3 + kw) * ICG + icl) * OC + oc)];
                                acc += static_cast<double>(x) * ww;
                            }
                        }
                    }
                    float y = static_cast<float>(acc);
                    y += residual[static_cast<size_t>(((n * OH + oh) * OW + ow) * OC + oc)];
                    out[static_cast<size_t>(((n * OH + oh) * OW + ow) * OC + oc)] = y;
                }
            }
        }
    }
}

struct DqCase {
    const char* name;
    int64_t N, H, W, IC, OC, G, pad;
    int64_t order;   // 2 = F(2,3), 4 = F(4,3)
    bool add_to;
    float tol;
    int64_t dil = 1; // per-axis dilation; the route's fence is dilation 1, but
                     // the kernel handles any (a phase-decomposed dilated conv)
};

static void naive_btdb23(const float d[4][4], float v[4][4]) {
    static const float Bt[4][4] = {
        {1, 0, -1, 0}, {0, 1, 1, 0}, {0, -1, 1, 0}, {0, 1, 0, -1}};
    float e[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) { s += d[i][k] * Bt[j][k]; }
            e[i][j] = s;
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) { s += Bt[i][k] * e[k][j]; }
            v[i][j] = s;
        }
    }
}

static void naive_atma23(const float m[4][4], float y[2][2]) {
    static const float At[2][4] = {{1, 1, 1, 0}, {0, 1, -1, -1}};
    float t[2][4];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) { s += At[i][k] * m[k][j]; }
            t[i][j] = s;
        }
    }
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) { s += t[i][k] * At[j][k]; }
            y[i][j] = s;
        }
    }
}

/// The intended route, written out independently: per-row V quantization, the
/// exact int8 dot, per-(position, oc) U scales, dequant, and the longhand
/// output transform. If the kernel matches this, any error left against the
/// direct convolution is the quantization's, not the implementation's.
/// (The U panel byte layout read here is the SDOT/x86 group-4 package.)
void dq_pipeline_oracle(const DqCase& c, const nnops::backend::cpu::WinoU& ug,
                        std::span<const float> in_ref, std::span<const int8_t> u_blob,
                        std::span<const float> bias, std::span<const float> residual,
                        std::vector<float>& out)
{
    const bool f43 = ug.order == nnops::backend::cpu::WinoOrder::F43;
    const int side = f43 ? 6 : 4;
    const int tile = f43 ? 4 : 2;
    const int64_t pos = ug.pos;
    const int64_t nr = ug.nr;
    const int64_t kc = ug.kc;
    const int64_t IC = c.IC, OC = c.OC, G = c.G, H = c.H, W = c.W;
    const int64_t ICG = IC / G, OCG = OC / G;
    const int64_t OH = H + 2 * c.pad - 2;
    const int64_t OW = W + 2 * c.pad - 2;
    const int64_t TH = (OH + tile - 1) / tile;
    const int64_t TW = (OW + tile - 1) / tile;
    const int64_t scale_off = nnops::backend::cpu::wino_u_i8_scale_off(kc);

    // ---- U: dequantize the packed panels (K is the group's ICG) ----
    std::vector<int8_t> qU(static_cast<size_t>(pos * OC * ICG), 0);
    std::vector<float> sU(static_cast<size_t>(pos * OC), 1.0f);
    for (int64_t p = 0; p < pos; ++p) {
        for (int64_t oc = 0; oc < OC; ++oc) {
            const int64_t gg = oc / OCG;
            const int64_t ol = oc - gg * OCG;
            const int64_t j = ol / nr;
            const int64_t col = ol % nr;
            sU[static_cast<size_t>(p * OC + oc)] =
                *reinterpret_cast<const float*>(u_blob.data() +
                                                ((gg * ug.jb + j) * ug.ldd + p * ug.plane +
                                                 scale_off + 4 * col));
            for (int64_t ic = 0; ic < ICG; ++ic) {
                const int64_t kb = ic / kc;
                const int64_t k = ic % kc;
                const size_t off = static_cast<size_t>(
                    (kb * ug.jbg + gg * ug.jb + j) * ug.ldd + p * ug.plane +
                    (k / 4) * (nr * 4) + col * 4 + (k % 4));
                qU[static_cast<size_t>((p * OC + oc) * ICG + ic)] = u_blob[off];
            }
        }
    }

    // ---- V: naive transform, per-(row, group) absmax, s8 ----
    std::vector<float> sV(static_cast<size_t>(TH * TW * pos * G), 1.0f);
    std::vector<int8_t> qV(static_cast<size_t>(TH * TW * pos * G * ICG), 0);
    std::vector<float> vtmp(static_cast<size_t>(ICG));
    for (int64_t th = 0; th < TH; ++th) {
        for (int64_t tw = 0; tw < TW; ++tw) {
            const int64_t t = th * TW + tw;
            for (int64_t gg = 0; gg < G; ++gg) {
                for (int64_t p = 0; p < pos; ++p) {
                    const int pi = static_cast<int>(p / side);
                    const int pj = static_cast<int>(p % side);
                    float amax = 0.0f;
                    for (int64_t ic = 0; ic < ICG; ++ic) {
                        float d[6][6] = {};
                        for (int r = 0; r < side; ++r) {
                            for (int q = 0; q < side; ++q) {
                                const int64_t ih = tile * th + r - c.pad;
                                const int64_t iw = tile * tw + q - c.pad;
                                if (ih < 0 || ih >= H || iw < 0 || iw >= W) { continue; }
                                d[r][q] = in_ref[static_cast<size_t>(
                                    ((ih * W + iw) * IC) + gg * ICG + ic)];
                            }
                        }
                        float v = 0.0f;
                        if (f43) {
                            float vv[6][6];
                            naive_btdb43(d, vv);
                            v = vv[pi][pj];
                        } else {
                            float d4[4][4];
                            for (int r = 0; r < 4; ++r) {
                                for (int q = 0; q < 4; ++q) { d4[r][q] = d[r][q]; }
                            }
                            float vv[4][4];
                            naive_btdb23(d4, vv);
                            v = vv[pi][pj];
                        }
                        vtmp[static_cast<size_t>(ic)] = v;
                        amax = std::max(amax, std::fabs(v));
                    }
                    const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
                    sV[static_cast<size_t>((t * pos + p) * G + gg)] = s;
                    for (int64_t ic = 0; ic < ICG; ++ic) {
                        const long qv = std::lround(vtmp[static_cast<size_t>(ic)] / s);
                        qV[static_cast<size_t>(((t * pos + p) * G + gg) * ICG + ic)] =
                            static_cast<int8_t>(std::min<long>(127, std::max<long>(-128, qv)));
                    }
                }
            }
        }
    }

    // ---- M, dequant, output transform, bias/residual ----
    out.assign(static_cast<size_t>(c.N * OH * OW * OC), 0.0f);
    for (int64_t n = 0; n < c.N; ++n) {
        for (int64_t th = 0; th < TH; ++th) {
            for (int64_t tw = 0; tw < TW; ++tw) {
                const int64_t t = th * TW + tw;
                for (int64_t oc = 0; oc < OC; ++oc) {
                    const int64_t gg = oc / OCG;
                    float m[6][6] = {};
                    for (int64_t p = 0; p < pos; ++p) {
                        int64_t acc = 0;
                        for (int64_t ic = 0; ic < ICG; ++ic) {
                            acc += static_cast<int64_t>(
                                       qV[static_cast<size_t>(((t * pos + p) * G + gg) * ICG + ic)]) *
                                   static_cast<int64_t>(
                                       qU[static_cast<size_t>((p * OC + oc) * ICG + ic)]);
                        }
                        m[p / side][p % side] =
                            static_cast<float>(acc) *
                            sV[static_cast<size_t>((t * pos + p) * G + gg)] *
                            sU[static_cast<size_t>(p * OC + oc)];
                    }
                    float y[4][4] = {};
                    if (f43) {
                        naive_atma43(m, y);
                    } else {
                        float m4[4][4];
                        for (int r = 0; r < 4; ++r) {
                            for (int q = 0; q < 4; ++q) { m4[r][q] = m[r][q]; }
                        }
                        float y2[2][2];
                        naive_atma23(m4, y2);
                        for (int r = 0; r < 2; ++r) {
                            for (int q = 0; q < 2; ++q) { y[r][q] = y2[r][q]; }
                        }
                    }
                    for (int r = 0; r < tile; ++r) {
                        for (int q = 0; q < tile; ++q) {
                            const int64_t oh = tile * th + r;
                            const int64_t ow = tile * tw + q;
                            if (oh >= OH || ow >= OW) { continue; }
                            const size_t idx =
                                static_cast<size_t>(((n * OH + oh) * OW + ow) * OC + oc);
                            out[idx] = y[r][q] + bias[static_cast<size_t>(oc)] + residual[idx];
                        }
                    }
                }
            }
        }
    }
}

template <class TIn>
void dq_run_case(const DqCase& c, const ComputeContext& ctx, std::vector<TIn>* out_copy = nullptr)
{
    constexpr DataType kInDt = std::is_same_v<TIn, half> ? DataType::f16 : DataType::f32;
    test::XorShift128 rng(0xD0D0u + static_cast<uint64_t>(c.H * 100 + c.IC + c.order));

    const int64_t IC = c.IC, OC = c.OC, H = c.H, W = c.W, N = c.N;

    // Activation in fp32, then (for an f16 case) rounded to storage; the
    // reference sees the rounded values so the cast is shared.
    std::vector<float> in_f(static_cast<size_t>(N * H * W * IC));
    for (auto& x : in_f) { x = rng.next_float(-1.0f, 1.0f); }
    std::vector<TIn> in_buf(in_f.size());
    std::vector<float> in_ref(in_f.size());
    for (size_t i = 0; i < in_f.size(); ++i) {
        in_buf[i] = dq_store<TIn>(in_f[i]);
        in_ref[i] = dq_as_float(in_buf[i]);
    }

    // Filter: fp32, then quantized per output channel to s8.
    std::vector<float> w_fp(static_cast<size_t>(9 * IC * OC));
    for (auto& x : w_fp) { x = rng.next_float(-1.0f, 1.0f); }
    std::vector<float> w_scale(static_cast<size_t>(OC), 1.0f);
    for (int64_t oc = 0; oc < OC; ++oc) {
        float amax = 0.0f;
        for (int64_t k = 0; k < 9; ++k) {
            for (int64_t ic = 0; ic < IC; ++ic) {
                amax = std::max(amax, std::fabs(w_fp[static_cast<size_t>((k * IC + ic) * OC + oc)]));
            }
        }
        w_scale[static_cast<size_t>(oc)] = amax > 0.0f ? amax / 127.0f : 1.0f;
    }
    std::vector<int8_t> w_s8(w_fp.size());
    std::vector<float> w_deq(w_fp.size());
    for (size_t i = 0; i < w_fp.size(); ++i) {
        const size_t oc = i % static_cast<size_t>(OC);
        const float s = w_scale[oc];
        const long q = std::lround(w_fp[i] / s);
        w_s8[i] = static_cast<int8_t>(std::min<long>(127, std::max<long>(-127, q)));
        w_deq[i] = static_cast<float>(w_s8[i]) * s;
    }

    std::vector<float> bias(static_cast<size_t>(OC));
    for (auto& b : bias) { b = rng.next_float(-0.2f, 0.2f); }
    std::vector<TIn> bias_store(static_cast<size_t>(OC));
    for (size_t i = 0; i < bias.size(); ++i) { bias_store[i] = dq_store<TIn>(bias[i]); }
    for (size_t i = 0; i < bias.size(); ++i) { bias[i] = dq_as_float(bias_store[i]); }

    const int64_t OH = H + 2 * c.pad - 2;
    const int64_t OW = W + 2 * c.pad - 2;
    std::vector<float> residual(static_cast<size_t>(N * OH * OW * OC), 0.0f);
    if (c.add_to) {
        for (auto& x : residual) { x = rng.next_float(-0.5f, 0.5f); }
    }

    const int64_t ish[] = {N, H, W, IC};
    const int64_t wsh[] = {3, 3, IC / c.G, OC};
    const int64_t bsh[] = {OC};
    QuantParams wq;
    wq.granularity = QuantGranularity::PerChannel;
    wq.scale_data = w_scale.data();
    wq.num_scales = OC;
    TensorView in_v(std::span<const int64_t>(ish, 4), kInDt, in_buf.data(), TensorLayout::NHWC);
    TensorView w_v(std::span<const int64_t>(wsh, 4), DataType::s8, w_s8.data(),
                   TensorLayout::HWIO, wq);
    TensorView b_v(std::span<const int64_t>(bsh, 1), kInDt, bias_store.data());

    Conv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.stride = {1, 1};
    attrs.dilation = {c.dil, c.dil};
    attrs.padding = {c.pad, c.pad};
    attrs.groups = c.G;
    attrs.algorithm = ConvAlgorithm::Winograd;
    attrs.winograd_order = c.order == 4 ? WinogradOrder::F43 : WinogradOrder::F23;
    attrs.winograd_dynamic_quant = true;
    attrs.add_to = c.add_to;

    TensorDesc od;
    NNOPS_EXPECT_TRUE(is_ok(conv2d_output_desc(attrs, in_v.desc(), w_v.desc(), b_v.desc(), od)));
    NNOPS_EXPECT_EQ(od.dtype, kInDt);

    // Residual lives in the destination; the kernel reads it in place.
    std::vector<TIn> out_buf(static_cast<size_t>(od.numel()));
    for (size_t i = 0; i < out_buf.size(); ++i) {
        out_buf[i] = dq_store<TIn>(residual[i]);
    }
    for (size_t i = 0; i < out_buf.size(); ++i) { residual[i] = dq_as_float(out_buf[i]); }

    TensorView out_v(std::span<const int64_t>(od.dims.data(), od.rank), od.dtype,
                     out_buf.data(), TensorLayout::NHWC);

    // Prepack the s8 U: query, allocate, fill.
    TensorDesc qd;
    const std::optional<TensorDesc> act = in_v.desc();
    NNOPS_EXPECT_TRUE(is_ok(conv2d_prepack_weight_desc(attrs, w_v, act, ctx, qd)));
    NNOPS_EXPECT_EQ(qd.dtype, DataType::s8);
    NNOPS_EXPECT_TRUE(qd.rank == 4 && (qd.dims[0] == 16 || qd.dims[0] == 36));
    std::vector<int8_t> u_buf(qd.storage_bytes());
    const int64_t u_pitch =
        qd.row_stride_elems * static_cast<int64_t>(data_type_stride_unit(qd.dtype));
    TensorView u_v(std::span<const int64_t>(qd.dims.data(), qd.rank), qd.dtype, u_buf.data(),
                   u_pitch, qd.layout);
    NNOPS_EXPECT_TRUE(is_ok(conv2d_prepack_weight(attrs, w_v, u_v, ctx)));

    NNOPS_EXPECT_TRUE(is_ok(conv2d(attrs, out_v, in_v, u_v, b_v, ctx)));

    // The kernel must reproduce the intended pipeline exactly; only then is the
    // gap to the direct convolution the quantization's own. The oracle's naive
    // transforms differ from the kernel's in the last f32 bits, which can flip
    // an f16 activation's V quantization boundary — so the exact check runs on
    // the f32 cases, where the transforms agree.
    // The exact-pipeline oracle walks a dilation-1 tile grid; a dilated case is
    // checked against the direct reference only.
    if constexpr (std::is_same_v<TIn, float>) {
        // The oracle reads the SDOT/x86 group-4 U package; i8mm builds zip
        // their k groups differently, so the structural check does not apply.
        if (c.dil == 1 && !nnops::backend::cpu::i8mm_enabled()) {
        const auto ug = nnops::backend::cpu::wino_u_i8(
            IC / c.G, OC / c.G, c.G,
            c.order == 4 ? nnops::backend::cpu::WinoOrder::F43
                         : nnops::backend::cpu::WinoOrder::F23);
        std::vector<float> orc;
        dq_pipeline_oracle(c, ug, in_ref, u_buf, bias, residual, orc);
        double osum = 0.0;
        for (size_t i = 0; i < orc.size(); ++i) {
            osum += std::fabs(dq_as_float(out_buf[i]) - orc[i]) /
                    (1.0f + std::fabs(orc[i]));
        }
        NNOPS_EXPECT_TRUE(osum / std::max<size_t>(1, orc.size()) <= 5e-3);
        }
    }

    if (out_copy != nullptr) { *out_copy = out_buf; }

    std::vector<float> want;
    dq_direct_ref(in_ref, N, H, W, IC, w_deq, OC, c.G, c.pad, bias, residual, want, c.dil);

    double sum_abs_err = 0.0, sum_abs_want = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const float got = dq_as_float(out_buf[i]);
        sum_abs_err += std::fabs(got - want[i]);
        sum_abs_want += std::fabs(want[i]);
    }
    NNOPS_EXPECT_TRUE(sum_abs_err / std::max(1e-9, sum_abs_want) <= c.tol);
}

/// A minimal fixed-size pool, so the serial-vs-threaded comparison installs a
/// real grid hook (the default context is serial).
struct DqPool {
    explicit DqPool(int nthreads) : nthreads_(nthreads) {
        cpu.parallel_for = [this](int64_t begin, int64_t end, const ParallelForBody& body) {
            std::atomic<int64_t> next{begin};
            std::vector<std::thread> workers;
            for (int t = 0; t < nthreads_; ++t) {
                workers.emplace_back([&, t]() {
                    current_thread_id_ = t;
                    for (;;) {
                        int64_t i = next.fetch_add(1, std::memory_order_relaxed);
                        if (i >= end) { break; }
                        body(i);
                    }
                });
            }
            for (auto& w : workers) { w.join(); }
        };
        cpu.num_threads = [this]() { return nthreads_; };
        cpu.thread_id = []() { return current_thread_id_; };
    }
    int nthreads_;
    CpuBackend cpu;
    inline static thread_local int current_thread_id_ = 0;
};

} // namespace

NNOPS_TEST(wino_dq_direct_i8_gemm_matches_scalar) {
    // The route feeds tile_mma_direct_i8 a prepacked B panel it built itself
    // (with a slot tail after the correction block). Check that contract on
    // several M/N widths and the s8 direct-A bias fold.
    test::XorShift128 rng(0x6E3);
    for (int kc : {8, 32}) {
        for (int mc : {1, 3, 6, 8}) {
            for (int nc : {16, 32}) {
                std::vector<int8_t> A(static_cast<size_t>(mc * kc));
                std::vector<int8_t> Bm(static_cast<size_t>(kc * nc));
                for (auto& x : A) { x = static_cast<int8_t>(rng.next_u64() % 61 - 30); }
                for (auto& x : Bm) { x = static_cast<int8_t>(rng.next_u64() % 61 - 30); }

                const int64_t ldd = nnops::backend::cpu::int8_panel_stride(kc);
                const int64_t np = (nc + nnops::backend::cpu::NR_MAX_I8 - 1) /
                                   nnops::backend::cpu::NR_MAX_I8;
                std::vector<int8_t> panel(static_cast<size_t>(np * ldd), int8_t{0});
                nnops::backend::cpu::tile_pack_rhs_i8(
                    false, nc, kc, panel.data(), static_cast<int>(ldd), Bm.data(), nc,
                    nnops::backend::cpu::arch::mma_i8_folds_a_bias);

                std::vector<int32_t> C(static_cast<size_t>(mc * nc), -999);
                nnops::backend::cpu::tile_mma_direct_i8(
                    mc, nc, kc, C.data(), nc, A.data(), kc, panel.data(),
                    static_cast<int>(ldd), std::numeric_limits<int32_t>::min(),
                    std::numeric_limits<int32_t>::max(), /*zero_mode=*/true);

                for (int r = 0; r < mc; ++r) {
                    for (int n = 0; n < nc; ++n) {
                        int32_t want = 0;
                        for (int k = 0; k < kc; ++k) {
                            want += static_cast<int32_t>(A[static_cast<size_t>(r * kc + k)]) *
                                    Bm[static_cast<size_t>(k * nc + n)];
                        }
                        if (C[static_cast<size_t>(r * nc + n)] != want) {
                            std::cout << "  gemm mismatch kc=" << kc << " mc=" << mc
                                      << " nc=" << nc << " r=" << r << " n=" << n
                                      << " got=" << C[static_cast<size_t>(r * nc + n)]
                                      << " want=" << want << std::endl;
                        }
                        NNOPS_EXPECT_EQ(C[static_cast<size_t>(r * nc + n)], want);
                    }
                }
            }
        }
    }
}

NNOPS_TEST(wino_dq_packed_i8_gemm_matches_scalar) {
    // The route's GEMM: V packed with tile_pack_lhs_i8, consumed by
    // tile_mma_pack_i8. Row counts include 9 and 10, whose walks use different
    // panel counts (9 is 4+1+1+1, 10 is 6+4) — the reason the plan sizes the
    // packed-A set by n/MR + MR, not by the walk of tile_block alone.
    test::XorShift128 rng(0x9AC);
    for (int kc : {8, 32}) {
        for (int mc : {1, 3, 6, 9, 10, 17}) {
            for (int nc : {16, 32}) {
                std::vector<int8_t> A(static_cast<size_t>(mc * kc));
                std::vector<int8_t> Bm(static_cast<size_t>(kc * nc));
                for (auto& x : A) { x = static_cast<int8_t>(rng.next_u64() % 61 - 30); }
                for (auto& x : Bm) { x = static_cast<int8_t>(rng.next_u64() % 61 - 30); }

                const int64_t ldd_b = nnops::backend::cpu::int8_panel_stride(kc);
                const int64_t np = (nc + nnops::backend::cpu::NR_MAX_I8 - 1) /
                                   nnops::backend::cpu::NR_MAX_I8;
                std::vector<int8_t> bpanel(static_cast<size_t>(np * ldd_b), int8_t{0});
                nnops::backend::cpu::tile_pack_rhs_i8(
                    false, nc, kc, bpanel.data(), static_cast<int>(ldd_b), Bm.data(), nc,
                    nnops::backend::cpu::arch::mma_i8_folds_a_bias);

                const int64_t ldd_a = nnops::backend::cpu::GEOM_I8.ldd_a(kc);
                const int64_t a_bound = (mc / nnops::backend::cpu::MR_MAX_I8 +
                                         nnops::backend::cpu::MR_MAX_I8) * ldd_a;
                std::vector<int8_t> ap(static_cast<size_t>(a_bound), int8_t{0});
                nnops::backend::cpu::tile_pack_lhs_i8(
                    false, mc, kc, ap.data(), static_cast<int>(ldd_a), A.data(), kc,
                    nnops::backend::cpu::arch::mma_i8_folds_a_bias);

                std::vector<int32_t> C(static_cast<size_t>(mc * nc), -999);
                nnops::backend::cpu::tile_mma_pack_i8(
                    mc, nc, kc, C.data(), nc, ap.data(), bpanel.data(),
                    static_cast<int>(ldd_b), std::numeric_limits<int32_t>::min(),
                    std::numeric_limits<int32_t>::max(), /*zero_mode=*/true);

                for (int r = 0; r < mc; ++r) {
                    for (int n = 0; n < nc; ++n) {
                        int32_t want = 0;
                        for (int k = 0; k < kc; ++k) {
                            want += static_cast<int32_t>(A[static_cast<size_t>(r * kc + k)]) *
                                    Bm[static_cast<size_t>(k * nc + n)];
                        }
                        NNOPS_EXPECT_EQ(C[static_cast<size_t>(r * nc + n)], want);
                    }
                }
            }
        }
    }
}

NNOPS_TEST(wino_dq_prepack_blob_matches_naive) {
    // Check the s8 U blob itself: dequantize each packed panel byte with its
    // stored scale and compare against the longhand G g Gᵀ for every position.
    // The byte read below is the SDOT/x86 group-4 package; i8mm builds have the
    // 8-k zipped one, so this test's layout knowledge does not carry there.
    if (nnops::backend::cpu::i8mm_enabled()) { return; }
    constexpr int64_t IC = 8, OC = 16;
    {
        const auto ug = nnops::backend::cpu::wino_u_i8(
            IC, OC, 1, nnops::backend::cpu::WinoOrder::F23);
        NNOPS_EXPECT_TRUE(ug.total > 0);

        test::XorShift128 rng(0xB10B);
        std::vector<float> w(static_cast<size_t>(9 * IC * OC));
        for (auto& x : w) { x = rng.next_float(-1.0f, 1.0f); }

        const int64_t wsh[] = {3, 3, IC, OC};
        TensorView w_v(std::span<const int64_t>(wsh, 4), DataType::f32, w.data(),
                       TensorLayout::HWIO);
        std::vector<int8_t> blob(static_cast<size_t>(ug.total));
        const int64_t ush[] = {ug.pos, ug.nb, ug.jbg, ug.ldd};
        TensorView u_v(std::span<const int64_t>(ush, 4), DataType::s8, blob.data(), ug.ldd,
                       TensorLayout::PackedWinoWeightLast);
        NNOPS_EXPECT_TRUE(is_ok(nnops::backend::cpu::wino_pack_weight_i8(w_v, u_v, ug, IC, OC, 1,
                                                                        ComputeContext{})));

        const int64_t scale_off = nnops::backend::cpu::wino_u_i8_scale_off(ug.kc);
        const int64_t nr = nnops::backend::cpu::NR_MAX_I8;
        for (int64_t p = 0; p < ug.pos; ++p) {
            for (int64_t oc = 0; oc < OC; ++oc) {
                const int64_t panel = oc / nr;
                const int64_t col = oc % nr;
                const int8_t* base = blob.data() + panel * ug.ldd + p * ug.plane;
                const float* sp = reinterpret_cast<const float*>(base + scale_off);
                const float s = sp[col];
                for (int64_t ic = 0; ic < IC; ++ic) {
                    const int64_t kb = ic / ug.kc;
                    const int64_t k = ic % ug.kc;
                    // The SDOT/x86 package: [k group][col][4 k].
                    const int64_t off = (kb * ug.jbg + panel) * ug.ldd + p * ug.plane +
                                        (k / 4) * (nr * 4) + col * 4 + (k % 4);
                    const float got = static_cast<float>(blob[static_cast<size_t>(off)]) * s;

                    float g[3][3];
                    const int64_t tap = IC * OC;
                    for (int t = 0; t < 9; ++t) {
                        g[t / 3][t % 3] = w[static_cast<size_t>(ic * OC + oc + t * tap)];
                    }
                    float u[4][4];
                    naive_gggt(g, u);
                    const float want = u[p / 4][p % 4];
                    if (std::fabs(got - want) > 0.5f * s + 1e-4f) {
                        std::cout << "  mismatch p=" << p << " oc=" << oc << " ic=" << ic
                                  << " got=" << got << " want=" << want << " s=" << s
                                  << std::endl;
                    }
                    NNOPS_EXPECT_NEAR(got, want, 0.5f * s + 1e-4f);
                }
            }
        }
    }
}

NNOPS_TEST(wino_dq_rejects_f43) {
    // The route is F(2,3) only: a pinned F(4,3) is refused at the query, and
    // Recommend resolves to the 16-position blob.
    const int64_t wsh[] = {3, 3, 32, 32};
    std::vector<float> w(static_cast<size_t>(9 * 32 * 32), 0.5f);
    TensorView w_v(std::span<const int64_t>(wsh, 4), DataType::f32, w.data(), TensorLayout::HWIO);
    Conv2DAttributes a;
    a.kernel_size = {3, 3};
    a.padding = {1, 1};
    a.algorithm = ConvAlgorithm::Winograd;
    a.winograd_dynamic_quant = true;
    a.winograd_order = WinogradOrder::F43;
    TensorDesc qd;
    NNOPS_EXPECT_EQ(conv2d_prepack_weight_desc(a, w_v, std::nullopt, ComputeContext{}, qd),
                    Status::invalid_argument);
    a.winograd_order = WinogradOrder::Recommend;
    NNOPS_EXPECT_TRUE(is_ok(conv2d_prepack_weight_desc(a, w_v, std::nullopt, ComputeContext{}, qd)));
    NNOPS_EXPECT_EQ(qd.dims[0], int64_t{16});
}

NNOPS_TEST(wino_prepack_unknown_extent_uses_f23) {
    // An extent unknown at prepack time is -1 (shape inference's convention).
    // The order needs both halves of the plane, so either one being unknown
    // resolves Recommend to the safe F(2,3) blob; a known 28x28 plane still
    // clears the floor and builds F(4,3).
    const int64_t wsh[] = {3, 3, 32, 32};
    std::vector<float> w(static_cast<size_t>(9 * 32 * 32), 0.5f);
    TensorView w_v(std::span<const int64_t>(wsh, 4), DataType::f32, w.data(), TensorLayout::HWIO);
    Conv2DAttributes a;
    a.kernel_size = {3, 3};
    a.padding = {1, 1};
    a.algorithm = ConvAlgorithm::Winograd;
    a.winograd_order = WinogradOrder::Recommend;

    const auto plane = [](int64_t h, int64_t ww) {
        TensorDesc d;
        d.rank = 4;
        d.dims.push_back(1);
        d.dims.push_back(h);
        d.dims.push_back(ww);
        d.dims.push_back(32);
        d.layout = TensorLayout::NHWC;
        return d;
    };
    const auto pos = [&](std::optional<TensorDesc> act) {
        TensorDesc qd;
        NNOPS_EXPECT_EQ(conv2d_prepack_weight_desc(a, w_v, act, ComputeContext{}, qd),
                        Status::ok);
        return qd.dims[0];
    };
    NNOPS_EXPECT_EQ(pos(plane(-1, -1)), int64_t{16});
    NNOPS_EXPECT_EQ(pos(plane(-1, 28)), int64_t{16});
    NNOPS_EXPECT_EQ(pos(plane(28, -1)), int64_t{16});
    NNOPS_EXPECT_EQ(pos(plane(28, 28)), int64_t{36});
    NNOPS_EXPECT_EQ(pos(std::nullopt), int64_t{16});
}

NNOPS_TEST(wino_dynamic_quant_matches_reference) {
    // Bounds are the measured relative L1 with a margin (uniform-random data):
    // F(2,3) sits near 1.2% in every case; the kernel itself is pinned to ~1e-6
    // by the oracle. (The route is F(2,3) only — F(4,3)'s wider output transform
    // leaves ~6% and is refused at validate/prepack.)
    const DqCase cases[] = {
        {"f32 F23 14x14 32->32",   1, 14, 14, 32, 32, 1, 1, 2, false, 0.015f},
        {"f32 F23 14x14 64->64",   1, 14, 14, 64, 64, 1, 1, 2, false, 0.015f},
        {"f32 F23 9x9 32->32",     1,  9,  9, 32, 32, 1, 1, 2, false, 0.015f},
        {"f32 F23 10x10 grouped",  1, 10, 10, 64, 64, 2, 1, 2, false, 0.015f},
        {"f32 F23 add_to",         1, 14, 14, 32, 32, 1, 1, 2, true,  0.015f},
        // Dilated: the phase-decomposed grid (pad == dil keeps the extent).
        {"f32 F23 d2 14x14",       1, 14, 14, 32, 32, 1, 2, 2, false, 0.015f, 2},
        {"f32 F23 d3 15x15",       1, 15, 15, 32, 32, 1, 3, 2, false, 0.015f, 3},
        {"f32 F23 d2 grouped",     1, 14, 14, 64, 64, 2, 2, 2, true,  0.015f, 2},
        {"f16 F23 14x14 32->32",   1, 14, 14, 32, 32, 1, 1, 2, false, 0.015f},
        {"f16 F23 14x14 64->64",   1, 14, 14, 64, 64, 1, 1, 2, false, 0.015f},
    };
    for (const auto& c : cases) {
        if (std::string(c.name).rfind("f16", 0) == 0) {
            dq_run_case<half>(c, {});
        } else {
            dq_run_case<float>(c, {});
        }
    }
}

NNOPS_TEST(wino_dynamic_quant_threaded_is_bit_identical) {
    const DqCase c{"f32 F23 14x14 64->64", 1, 14, 14, 64, 64, 1, 1, 2, false, 0.015f};
    std::vector<float> serial, threaded;
    dq_run_case<float>(c, {}, &serial);

    DqPool pool(4);
    ComputeContext ctx;
    ctx.cpu = pool.cpu;
    dq_run_case<float>(c, ctx, &threaded);

    NNOPS_EXPECT_EQ(serial.size(), threaded.size());
    for (size_t i = 0; i < serial.size(); ++i) {
        NNOPS_EXPECT_EQ(serial[i], threaded[i]);
    }
}

// The dynamic-quant fence: the route's own crossover with the int8 implicit
// GEMM. Pinned at the measured points (see the header's table), not at the
// exact boundaries, so a policy retune keeps these honest.
NNOPS_TEST(wino_dq_applicable_thresholds) {
    Conv2DAttributes a;
    a.kernel_size = {3, 3};
    a.padding = {1, 1};

    // A 128-wide pair is in from every plane and team size measured.
    NNOPS_EXPECT_TRUE(winograd_dynamic_quant_applicable(a, 128, 128, 224, 224, 1));
    NNOPS_EXPECT_TRUE(winograd_dynamic_quant_applicable(a, 128, 128, 56, 56, 1));
    NNOPS_EXPECT_TRUE(winograd_dynamic_quant_applicable(a, 512, 128, 7, 7, 1));

    // A 64-wide pair: the tiny planes need no team; the mid planes do on
    // aarch64; the wide planes need one on both arches.
    NNOPS_EXPECT_TRUE(winograd_dynamic_quant_applicable(a, 64, 64, 14, 14, 1));
#if defined(NNOPS_ARCH_AARCH64)
    NNOPS_EXPECT_FALSE(winograd_dynamic_quant_applicable(a, 64, 64, 56, 56, 1));
    NNOPS_EXPECT_FALSE(winograd_dynamic_quant_applicable(a, 64, 64, 56, 56, 4));
    NNOPS_EXPECT_TRUE(winograd_dynamic_quant_applicable(a, 64, 64, 56, 56, 8));
#else
    NNOPS_EXPECT_TRUE(winograd_dynamic_quant_applicable(a, 64, 64, 56, 56, 1));
#endif
    NNOPS_EXPECT_FALSE(winograd_dynamic_quant_applicable(a, 64, 64, 112, 112, 4));
    NNOPS_EXPECT_TRUE(winograd_dynamic_quant_applicable(a, 64, 64, 112, 112, 8));

    // A 32-wide pair: 28x28 and under, with a full team. The 56x56-and-up
    // planes lose at every team size measured.
    NNOPS_EXPECT_FALSE(winograd_dynamic_quant_applicable(a, 32, 32, 56, 56, 20));
    NNOPS_EXPECT_FALSE(winograd_dynamic_quant_applicable(a, 32, 32, 28, 28, 4));
    NNOPS_EXPECT_TRUE(winograd_dynamic_quant_applicable(a, 32, 32, 28, 28, 8));
    NNOPS_EXPECT_FALSE(winograd_dynamic_quant_applicable(a, 32, 32, 14, 14, 1));
    NNOPS_EXPECT_TRUE(winograd_dynamic_quant_applicable(a, 32, 32, 14, 14, 4));

    // Narrower than 32 never pays, and the geometry gate is the route's.
    NNOPS_EXPECT_FALSE(winograd_dynamic_quant_applicable(a, 16, 64, 28, 28, 20));
    NNOPS_EXPECT_FALSE(winograd_dynamic_quant_applicable(a, 64, 16, 28, 28, 20));
    Conv2DAttributes k1 = a;
    k1.kernel_size = {1, 1};
    NNOPS_EXPECT_FALSE(winograd_dynamic_quant_applicable(k1, 128, 128, 28, 28, 20));
    Conv2DAttributes s2 = a;
    s2.stride = {2, 2};
    NNOPS_EXPECT_FALSE(winograd_dynamic_quant_applicable(s2, 128, 128, 28, 28, 20));
    Conv2DAttributes d2 = a;
    d2.dilation = {2, 2};
    NNOPS_EXPECT_FALSE(winograd_dynamic_quant_applicable(d2, 128, 128, 28, 28, 20));
}

// conv2d_recommend_attrs owns the route/flag pair: the dq fence where it
// applies, and a fallback that stays valid for the filter's dtype.
NNOPS_TEST(conv2d_recommend_resolves_the_dq_pair) {
    const auto desc = [](int64_t d0, int64_t d1, int64_t d2, int64_t d3, DataType dt,
                         TensorLayout lay) {
        TensorDesc d;
        d.rank = 4;
        d.dims.push_back(d0);
        d.dims.push_back(d1);
        d.dims.push_back(d2);
        d.dims.push_back(d3);
        d.dtype = dt;
        d.layout = lay;
        return d;
    };
    DqPool pool(8);
    ComputeContext ctx;
    ctx.cpu = pool.cpu;

    Conv2DAttributes base;
    base.kernel_size = {3, 3};
    base.padding = {1, 1};

    // A winning shape: Winograd with the flag kept, whichever filter dtype.
    const TensorDesc in28 = desc(1, 28, 28, 128, DataType::f32, TensorLayout::NHWC);
    const TensorDesc w_s8 = desc(3, 3, 128, 128, DataType::s8, TensorLayout::HWIO);
    const TensorDesc w_fp = desc(3, 3, 128, 128, DataType::f32, TensorLayout::HWIO);
    for (const TensorDesc* w : {&w_s8, &w_fp}) {
        Conv2DAttributes a = base;
        a.winograd_dynamic_quant = true;
        conv2d_recommend_attrs(a, in28, *w, ctx);
        NNOPS_EXPECT_TRUE(a.algorithm == ConvAlgorithm::Winograd);
        NNOPS_EXPECT_TRUE(a.winograd_dynamic_quant);
        Conv2DAttributes dq = base;
        dq.winograd_dynamic_quant = true;
        NNOPS_EXPECT_TRUE(conv2d_recommend(dq, in28, *w, ctx) ==
                          ConvAlgorithm::Winograd);
    }

    // A losing shape with an s8 filter: no fp Winograd to fall back to, so the
    // pair becomes ImplicitGemm with the flag cleared.
    {
        const TensorDesc in56 = desc(1, 56, 56, 32, DataType::f32, TensorLayout::NHWC);
        const TensorDesc w = desc(3, 3, 32, 32, DataType::s8, TensorLayout::HWIO);
        Conv2DAttributes a = base;
        a.winograd_dynamic_quant = true;
        conv2d_recommend_attrs(a, in56, w, ctx);
        NNOPS_EXPECT_TRUE(a.algorithm == ConvAlgorithm::ImplicitGemm);
        NNOPS_EXPECT_FALSE(a.winograd_dynamic_quant);

        // Without the opt-in an s8 filter stays on its own route too: the fp
        // Winograd fence must not claim a weight it cannot read.
        a = base;
        conv2d_recommend_attrs(a, in56, w, ctx);
        NNOPS_EXPECT_TRUE(a.algorithm == ConvAlgorithm::ImplicitGemm);
    }

    // An fp filter without the opt-in keeps the floating-point policy.
    {
        const TensorDesc in = desc(1, 28, 28, 64, DataType::f32, TensorLayout::NHWC);
        const TensorDesc w = desc(3, 3, 64, 64, DataType::f32, TensorLayout::HWIO);
        Conv2DAttributes a = base;
        conv2d_recommend_attrs(a, in, w, ctx);
        NNOPS_EXPECT_TRUE(a.algorithm == ConvAlgorithm::Winograd);
        NNOPS_EXPECT_FALSE(a.winograd_dynamic_quant);
    }

    // A depthwise geometry wins first and clears the flag.
    {
        const TensorDesc in = desc(1, 28, 28, 32, DataType::f32, TensorLayout::NHWC);
        const TensorDesc w = desc(3, 3, 1, 32, DataType::f32, TensorLayout::HWIO);
        Conv2DAttributes a = base;
        a.groups = 32;
        a.winograd_dynamic_quant = true;
        conv2d_recommend_attrs(a, in, w, ctx);
        NNOPS_EXPECT_TRUE(a.algorithm == ConvAlgorithm::Depthwise);
        NNOPS_EXPECT_FALSE(a.winograd_dynamic_quant);
    }
}
