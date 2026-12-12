/// @file test_cuda_matmul.cpp
/// @brief CUDA MatMul against the CPU backend on the same inputs.
///
/// Every case builds one random host operand pair, runs the operator twice —
/// once with Backend::CPU and once with Backend::CUDA over device copies — and
/// compares the outputs. The oracle is the CPU route rather than a hand-written
/// reference so the epilogue contract (alpha on the product alone, the bias
/// between product and activation, clamp and activation on the finished sum,
/// beta times the old C) is tested exactly as the operator defines it.
///
/// Cases cover the shapes the kernel branches on: M/N edges (a 5x3x7 product
/// inside one 64x64 tile), a grid wide enough to select the 64x128 f32 tile,
/// a K that is not a multiple of the 16-element MMA
/// step, both transpose flags (each picks a different copy atom and LDSM
/// operand), f32 and f16, a grid deep enough for the wide f16 tile, batched
/// broadcasting, padded row pitches — the
/// padded case is where a stray 16 B vector load of a row tail would corrupt
/// the result — and the two front-end ceilings, rank six and a flattened batch
/// that fits blockIdx.z.
///
/// The int8 block (u8|s8 × s8) shares that CPU-oracle shape: the accumulate is
/// integer, so every integer destination is compared bit for bit, per-token and
/// per-channel zero points included; the dequantizing destinations use the fp
/// tolerance. Its QuantParams buffers are host arrays, which the backend stages
/// for the device — the same contract the CPU route reads.
///
/// Only compiled under NNOPS_HAS_CUDA.

#include "nnops/ops/matmul.hpp"
#include "nnops/detail/half.hpp"
#include "detail/bench_knobs.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/cuda_test_helper.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#ifdef NNOPS_HAS_CUDA

using namespace nnops;

namespace {

/// The fixed-arity MatMul call in the shape cpu_run_fn/cuda_run_fn take.
auto matmul_call(const MatMulAttributes& attrs)
{
    return [attrs](TensorView& o, std::span<const TensorView> i,
                   const ComputeContext& c) {
        return matmul(attrs, o, i[0], i[1], i.size() > 2 ? i[2] : TensorView{}, c);
    };
}

/// A single-output span call as the fixed-arity one.
Status matmul_compute(const MatMulAttributes& attrs, std::span<TensorView> o,
                      std::span<const TensorView> i, const ComputeContext& c)
{
    return matmul(attrs, o[0], i[0], i[1], i.size() > 2 ? i[2] : TensorView{}, c);
}

}  // namespace
using namespace nnops::test;

namespace {

struct MatmulCase {
    std::vector<int64_t> a_shape;
    std::vector<int64_t> b_shape;
    bool transpose_a = false;
    bool transpose_b = false;
    float alpha = 1.0f;
    float beta = 0.0f;
    DataType dtype = DataType::f32;
    bool use_bias = false;
    bool padded = true;
    Epilogue epilogue{};
};

/// Tolerance pair for the dtype. The f16 engine accumulates in the tensor
/// core's f16 form by default, so its running sum is rounded every 16 k
/// products and the bound has to grow with K; the CPU oracle widens every add,
/// so all of the error is ours. The slope is the aarch64 native-accumulator
/// one, doubled for margin: 1.5e-4·K is ~0.6 at K = 4096.
std::pair<float, float> tolerance(DataType dt, int64_t k)
{
    if (dt != DataType::f16) {
        return {1e-4f, 1e-4f};
    }
    return {std::max(kF16AccumTol, static_cast<float>(k) * 3.0e-4f), 2e-2f};
}

void run_case(const MatmulCase& c, const char* what)
{
    MatMulAttributes attrs;
    attrs.transpose_a = c.transpose_a;
    attrs.transpose_b = c.transpose_b;
    attrs.alpha = c.alpha;
    attrs.beta = c.beta;
    attrs.epilogue = c.epilogue;

    HostTensor a = make_host_random(c.a_shape, c.dtype, c.padded, 17);
    HostTensor b = make_host_random(c.b_shape, c.dtype, c.padded, 29);
    HostTensor bias;
    if (c.use_bias) {
        const int64_t n = c.transpose_b ? c.b_shape[c.b_shape.size() - 2]
                                        : c.b_shape.back();
        bias = make_host_random(std::vector<int64_t>{n}, c.dtype, false, 31, -0.25f, 0.25f);
    }

    std::vector<TensorDesc> descs = {a.view.desc(), b.view.desc()};
    if (c.use_bias) { descs.push_back(bias.view.desc()); }

    const std::vector<TensorDesc> outs = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); }, descs);
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();

    // beta != 0 reads the destination, so both runs must start from the same
    // bytes; identical seeds give identical initial content.
    const auto seed = [&](uint64_t s) {
        return c.beta != 0.0f
                   ? make_host_random(od.dims, od.dtype, c.padded, s)
                   : make_host_zeroed(od.dims, od.dtype, c.padded);
    };
    HostTensor out_ref = seed(41);
    HostTensor out_dev = seed(41);

    std::vector<TensorView> cpu_ins = {a.view, b.view};
    if (c.use_bias) { cpu_ins.push_back(bias.view); }
    cpu_run_fn(matmul_call(attrs), out_ref.view, cpu_ins);

    DeviceTensor da = to_device(a);
    DeviceTensor db = to_device(b);
    DeviceTensor dbias;
    std::vector<TensorView> dev_ins = {da.view, db.view};
    if (c.use_bias) {
        dbias = to_device(bias);
        dev_ins.push_back(dbias.view);
    }
    DeviceTensor dout = alloc_like(out_dev.view, out_dev);
    cuda_run_fn(matmul_call(attrs), dout.view, dev_ins);
    from_device(dout, out_dev);

    const int64_t k = c.transpose_a ? c.a_shape.front() : c.a_shape.back();
    auto [tol_abs, tol_rel] = tolerance(c.dtype, k);
    // A folded Q→DQ round trip is a quantizer: the two engines sum K in
    // different orders, so a product a few ulp either side of a code boundary
    // lands one step apart. One step is the contract's own resolution, not a
    // disagreement.
    if (c.epilogue.qdq_scale > 0.0f) {
        tol_abs = std::max(tol_abs, 1.5f * c.epilogue.qdq_scale);
    }
    expect_same(out_dev, out_ref, tol_abs, tol_rel, what);
}

}  // namespace

NNOPS_TEST(cuda_matmul_f32_shapes) {
    const int64_t shapes[][2] = {{64, 64}, {65, 63}, {1, 1000}, {1000, 1},
                                 {5, 7},    {129, 250}, {33, 17}};
    for (const auto& s : shapes) {
        MatmulCase c;
        c.a_shape = {s[0], 96};
        c.b_shape = {96, s[1]};
        run_case(c, "cuda_matmul_f32_shapes");
    }
}

NNOPS_TEST(cuda_matmul_unit_m_batch) {
    // A sequence-major projection -- [S, 1, K] against a [K, N] weight -- is one
    // [S, K] product in memory: the batch slices are consecutive rows. The
    // engine folds the unit M into the batch so the weight streams once. The
    // ViT's QKV line is the first pose; the rank-4 row pins the stride chain,
    // and the transposed-B row the Linear shape.
    {
        MatmulCase c;
        c.a_shape = {197, 1, 768};
        c.b_shape = {768, 2304};
        c.use_bias = true;
        run_case(c, "cuda_matmul_unit_m_qkv");
    }
    {
        MatmulCase c;
        c.a_shape = {33, 1, 128};
        c.b_shape = {128, 256};
        c.dtype = DataType::f16;
        c.use_bias = true;
        run_case(c, "cuda_matmul_unit_m_f16");
    }
    {
        MatmulCase c;
        c.a_shape = {2, 3, 1, 64};
        c.b_shape = {64, 32};
        c.use_bias = true;
        run_case(c, "cuda_matmul_unit_m_rank4");
    }
    {
        MatmulCase c;
        c.a_shape = {48, 1, 96};
        c.b_shape = {64, 96};
        c.transpose_b = true;
        c.use_bias = true;
        run_case(c, "cuda_matmul_unit_m_transpose_b");
    }
}

NNOPS_TEST(cuda_matmul_f32_wide_tile) {
    // Enough CTAs for the launcher to pick the 64x128 f32 tile; one geometry
    // that divides both tile axes, one where both overhang. Each transpose flag
    // pairs it with a different shared-memory layout and copy atom.
    const int64_t shapes[][2] = {{1024, 2048}, {1400, 1200}};
    for (const auto& s : shapes) {
        for (int flags = 0; flags < 4; ++flags) {
            MatmulCase c;
            c.transpose_a = (flags & 1) != 0;
            c.transpose_b = (flags & 2) != 0;
            c.a_shape = c.transpose_a ? std::vector<int64_t>{96, s[0]}
                                      : std::vector<int64_t>{s[0], 96};
            c.b_shape = c.transpose_b ? std::vector<int64_t>{s[1], 96}
                                      : std::vector<int64_t>{96, s[1]};
            run_case(c, "cuda_matmul_f32_wide_tile");
        }
    }
}

NNOPS_TEST(cuda_matmul_f32_ragged_k) {
    // K shorter than one 64-element k tile, and a k tile plus a partial one.
    for (int64_t k : {1, 7, 16, 17, 63, 64, 65, 130}) {
        MatmulCase c;
        c.a_shape = {40, k};
        c.b_shape = {k, 40};
        run_case(c, "cuda_matmul_f32_ragged_k");
    }
}

NNOPS_TEST(cuda_matmul_f16_shapes) {
    const int64_t shapes[][2] = {{64, 64}, {65, 63}, {5, 7}, {129, 250}};
    for (const auto& s : shapes) {
        MatmulCase c;
        c.a_shape = {s[0], 96};
        c.b_shape = {96, s[1]};
        c.dtype = DataType::f16;
        run_case(c, "cuda_matmul_f16_shapes");
    }
}

NNOPS_TEST(cuda_matmul_f16_paired_tile) {
    // The f16 launcher pairs two 64-wide tiles into one 256-thread block only on
    // a grid of at least one full wave *and* a long k loop, so this is the
    // smallest pair of geometries that reaches it: one that divides both tile
    // axes, one where both overhang (the N tail is the paired CTA's own risk —
    // its odd group has no tile at all, and the second B panel is masked). The
    // oracle is the CPU route, which is why these two cases cost seconds, not
    // milliseconds.
    const int64_t shapes[][2] = {{2048, 4096}, {2057, 4103}};
    bool transpose_b = false;
    for (const auto& s : shapes) {
        MatmulCase c;
        c.dtype = DataType::f16;
        c.transpose_b = transpose_b;
        c.a_shape = {s[0], 4096};
        c.b_shape = c.transpose_b ? std::vector<int64_t>{s[1], 4096}
                                  : std::vector<int64_t>{4096, s[1]};
        run_case(c, "cuda_matmul_f16_paired_tile");
        transpose_b = true;  // the second B layout, on the tail geometry
    }
}

NNOPS_TEST(cuda_matmul_f16_narrow_n) {
    // The narrow-n row takes every f16 product of at most 48 output channels,
    // which is the mobile nets' projection shape: a very wide pixel axis
    // against a handful of channels. 16 is one whole 16-wide n tile, 24 and 40
    // are the tail (40 leaves three tiles, the last two thirds live), and the
    // transposed pose is the conv route's: its 1x1 filter arrives [oc][ic] and
    // the engine reads the k-major B panel.
    struct Sh { int64_t m, n, k; bool tb; };
    const Sh shapes[] = {{12544, 16, 32, false}, {3136, 24, 96, false},
                         {784, 32, 144, false},  {196, 40, 96, true},
                         {3136, 48, 96, false}};
    for (const Sh& s : shapes) {
        MatmulCase c;
        c.dtype = DataType::f16;
        c.transpose_b = s.tb;
        c.use_bias = true;
        c.a_shape = {s.m, s.k};
        c.b_shape = s.tb ? std::vector<int64_t>{s.n, s.k}
                         : std::vector<int64_t>{s.k, s.n};
        run_case(c, "cuda_matmul_f16_narrow_n");
    }
}

NNOPS_TEST(cuda_matmul_splitk) {
    // Grids one or two tiles deep against a long reduction: the launcher cuts k
    // and reduces the planes, so these are the shapes that reach that pass.
    // The M and N tails matter here as much as anywhere — each split writes only
    // its in-bounds tile — and both dtypes take the cut.
    const int64_t shapes[][2] = {{1, 512}, {16, 256}, {33, 17}, {65, 130}};
    for (const auto& s : shapes) {
        for (DataType dt : {DataType::f32, DataType::f16}) {
            MatmulCase c;
            c.dtype = dt;
            c.a_shape = {s[0], 2048};
            c.b_shape = {2048, s[1]};
            char what[64];
            std::snprintf(what, sizeof(what), "cuda_matmul_splitk %lldx%lld %s",
                          (long long)s[0], (long long)s[1],
                          dt == DataType::f16 ? "f16" : "f32");
            run_case(c, what);
        }
    }

    // The epilogue runs in the reduce pass on the summed planes, with beta
    // reading the destination there rather than in the split blocks.
    MatmulCase c;
    c.a_shape = {8, 4096};
    c.b_shape = {4096, 128};
    c.beta = 0.5f;
    c.use_bias = true;
    c.epilogue.type = EpilogueActivateType::Relu;
    run_case(c, "cuda_matmul_splitk_epilogue");

    // The batch axis multiplies the grid while the split axis rides on it:
    // blockIdx.z carries batch·splits + split, so this pins that arithmetic.
    MatmulCase b;
    b.a_shape = {2, 8, 2048};
    b.b_shape = {2, 2048, 128};
    run_case(b, "cuda_matmul_splitk_batched");

    // The ViT fc2 geometry with a fused residual: 197 rows is two tiles, N=768
    // is six, and K=3072 cuts four ways, so the reduce grid is large enough for
    // a redundant writer to race the one that owns the element. beta reads the
    // destination, so every block must be the only writer of its cells.
    for (int i = 0; i < 3; ++i) {
        MatmulCase rag;
        rag.a_shape = {197, 3072};
        rag.b_shape = {3072, 768};
        rag.beta = 1.0f;
        run_case(rag, "cuda_matmul_splitk_residual_large");
    }
}

NNOPS_TEST(cuda_matmul_transposes) {
    // A is [M,K] or the transposed [K,M]; B is [K,N] or the transposed [N,K].
    for (int flags = 0; flags < 4; ++flags) {
        MatmulCase c;
        c.transpose_a = (flags & 1) != 0;
        c.transpose_b = (flags & 2) != 0;
        c.a_shape = c.transpose_a ? std::vector<int64_t>{48, 37}
                                  : std::vector<int64_t>{37, 48};
        c.b_shape = c.transpose_b ? std::vector<int64_t>{91, 48}
                                  : std::vector<int64_t>{48, 91};
        run_case(c, "cuda_matmul_transposes");
    }
}

NNOPS_TEST(cuda_matmul_transposes_f16) {
    for (int flags = 0; flags < 4; ++flags) {
        MatmulCase c;
        c.transpose_a = (flags & 1) != 0;
        c.transpose_b = (flags & 2) != 0;
        c.dtype = DataType::f16;
        c.a_shape = c.transpose_a ? std::vector<int64_t>{48, 37}
                                  : std::vector<int64_t>{37, 48};
        c.b_shape = c.transpose_b ? std::vector<int64_t>{91, 48}
                                  : std::vector<int64_t>{48, 91};
        run_case(c, "cuda_matmul_transposes_f16");
    }
}

NNOPS_TEST(cuda_matmul_f32_simt_poses) {
    // All four transpose poses through the hand-written f32 tile: each pose is
    // its own panel order and its own FMA nest.
    for (int flags = 0; flags < 4; ++flags) {
        for (const auto& s : {std::pair<int64_t, int64_t>{256, 384},
                             std::pair<int64_t, int64_t>{517, 263}}) {
            MatmulCase c;
            c.transpose_a = (flags & 1) != 0;
            c.transpose_b = (flags & 2) != 0;
            c.a_shape = c.transpose_a ? std::vector<int64_t>{96, s.first}
                                      : std::vector<int64_t>{s.first, 96};
            c.b_shape = c.transpose_b ? std::vector<int64_t>{s.second, 96}
                                      : std::vector<int64_t>{96, s.second};
            run_case(c, "cuda_matmul_f32_simt_poses");
        }
    }
}

NNOPS_TEST(cuda_matmul_epilogue_forced) {
    // The operator epilogue (alpha, bias, beta, clamp, activation) runs inside
    // the hand-written kernels for both dtypes, at shapes the grid gate takes.
    // The narrow cases below put it on the same kernels from the other side.
    // bf16 has no CPU route on x86-64, so the oracle would be missing;
    // its epilogue path is covered by the bf16 suite's own arms.
    for (DataType dt : {DataType::f32, DataType::f16}) {
        MatmulCase c;
        c.dtype = dt;
        c.a_shape = {512, 96};
        c.b_shape = {96, 640};
        c.alpha = 0.5f;
        c.beta = 0.25f;
        c.use_bias = true;
        c.epilogue.type = EpilogueActivateType::Relu;
        run_case(c, "cuda_matmul_epilogue_forced");

        // The k-major pose takes the other epilogue path in the f16 kernel
        // (straight out of the accumulators), so it gets its own case.
        MatmulCase t;
        t.dtype = dt;
        t.transpose_b = true;
        t.a_shape = {512, 96};
        t.b_shape = {640, 96};
        t.alpha = 0.5f;
        t.beta = 0.25f;
        t.use_bias = true;
        t.epilogue.type = EpilogueActivateType::Relu;
        run_case(t, "cuda_matmul_epilogue_forced_tn");

        MatmulCase g;
        g.dtype = dt;
        g.a_shape = {517, 263};
        g.b_shape = {263, 129};
        g.use_bias = true;
        g.epilogue.type = EpilogueActivateType::Gelu;
        run_case(g, "cuda_matmul_epilogue_forced_gelu");

        // The exact GELU runs the f32-accurate polynomial erf, not libdevice's
        // erff: the two differ by ~1e-7, a rounding step of the result. The
        // alpha pushes products past the polynomial's 3.9 saturation, so the
        // constant tail is checked as well as the body.
        MatmulCase e;
        e.dtype = dt;
        e.a_shape = {517, 263};
        e.b_shape = {263, 129};
        e.alpha = 4.0f;
        e.use_bias = true;
        e.epilogue.type = EpilogueActivateType::GeluExact;
        run_case(e, "cuda_matmul_epilogue_forced_gelu_exact");
    }
}

NNOPS_TEST(cuda_matmul_epilogue_tags) {
    // Every activation, through the engines' compile-time tags. The shapes must
    // pass the f32 grid gate (128x128 default tile, so 7*6 = 42 blocks against
    // 38 SMs): the older forced shapes above are 512x640 = 20 blocks and are
    // declined into the fallback engine, which is why this sweep exists. The
    // tag path is also where the exact-GELU and sigmoid tables are read, so the
    // oracle check covers their interpolation error too.
    const EpilogueActivateType acts[] = {
        EpilogueActivateType::None,      EpilogueActivateType::Relu,
        EpilogueActivateType::Relu6,     EpilogueActivateType::Gelu,
        EpilogueActivateType::GeluExact, EpilogueActivateType::HardSwish,
        EpilogueActivateType::Silu,      EpilogueActivateType::Sigmoid,
        EpilogueActivateType::Tanh,      EpilogueActivateType::LeakyRelu,
        EpilogueActivateType::Elu,
    };
    for (DataType dt : {DataType::f32, DataType::f16}) {
        for (const EpilogueActivateType a : acts) {
            MatmulCase c;
            c.dtype = dt;
            c.a_shape = {896, 96};
            c.b_shape = {96, 768};
            c.alpha = 0.5f;
            c.beta = 0.25f;
            c.use_bias = true;
            c.epilogue.type = a;
            c.epilogue.alpha = 0.1f;
            c.epilogue.beta = 1.0f;
            run_case(c, "cuda_matmul_epilogue_tags");
        }
    }
}

NNOPS_TEST(cuda_matmul_f16_poses_forced) {
    // All four transpose poses through the f16 PTX kernel. The A-transposed pair
    // keeps A in its `[k][m]` arrival order and reads it with ldmatrix.trans, so
    // each pose is its own panel order and fragment shuffle.
    for (int flags = 0; flags < 4; ++flags) {
        for (const auto& s : {std::pair<int64_t, int64_t>{256, 384},
                             std::pair<int64_t, int64_t>{517, 263}}) {
            MatmulCase c;
            c.dtype = DataType::f16;
            c.transpose_a = (flags & 1) != 0;
            c.transpose_b = (flags & 2) != 0;
            c.a_shape = c.transpose_a ? std::vector<int64_t>{96, s.first}
                                      : std::vector<int64_t>{s.first, 96};
            c.b_shape = c.transpose_b ? std::vector<int64_t>{s.second, 96}
                                      : std::vector<int64_t>{96, s.second};
            run_case(c, "cuda_matmul_f16_poses_forced");
        }
    }
}

NNOPS_TEST(cuda_matmul_batch_forced) {
    // f16/bf16 batches fold into blockIdx.z beside the k splits, so a batched
    // product is the same kernel.
    for (DataType dt : {DataType::f32, DataType::f16}) {
        {
            MatmulCase c;
            c.dtype = dt;
            c.a_shape = {3, 640, 96};
            c.b_shape = {96, 320};
            run_case(c, "cuda_matmul_batch_forced_broadcast");
        }
        {
            MatmulCase c;
            c.dtype = dt;
            c.a_shape = {3, 512, 96};
            c.b_shape = {3, 96, 320};
            run_case(c, "cuda_matmul_batch_forced_both");
        }
    }
}

NNOPS_TEST(cuda_matmul_batched_broadcast) {
    // A: [2, 3, 5, 40], B: [2, 1, 40, 7] — batch dims align from the right, so
    // B's middle 1 broadcasts over A's innermost batch axis.
    {
        MatmulCase c;
        c.a_shape = {2, 3, 5, 40};
        c.b_shape = {2, 1, 40, 7};
        run_case(c, "cuda_matmul_batched_broadcast");
    }
    // B broadcast over the batch: [2, 5, 40, 7] against [40, 7].
    {
        MatmulCase c;
        c.a_shape = {2, 5, 40};
        c.b_shape = {40, 7};
        run_case(c, "cuda_matmul_batched_broadcast");
    }
    // Both operands batched.
    {
        MatmulCase c;
        c.a_shape = {4, 2, 3, 40};
        c.b_shape = {4, 1, 40, 9};
        run_case(c, "cuda_matmul_batched_broadcast");
    }
}

NNOPS_TEST(cuda_matmul_epilogue) {
    auto make = [](float alpha, float beta, bool bias, Epilogue ep) {
        MatmulCase c;
        c.a_shape = {37, 65};
        c.b_shape = {65, 43};
        c.alpha = alpha;
        c.beta = beta;
        c.use_bias = bias;
        c.epilogue = ep;
        return c;
    };

    run_case(make(0.5f, 0.0f, true, Epilogue{}), "cuda_matmul_epilogue");
    run_case(make(1.0f, 1.0f, true, Epilogue{}), "cuda_matmul_epilogue");

    Epilogue relu6;
    relu6.type = EpilogueActivateType::Relu6;
    run_case(make(1.0f, 0.0f, true, relu6), "cuda_matmul_epilogue");

    Epilogue clamp;
    clamp.min_clip = -0.05f;
    clamp.max_clip = 0.08f;
    run_case(make(2.0f, 0.5f, true, clamp), "cuda_matmul_epilogue");

    Epilogue gelu;
    gelu.type = EpilogueActivateType::Gelu;
    run_case(make(1.0f, 0.0f, false, gelu), "cuda_matmul_epilogue");

    // The folded Q→DQ round trip, alone and with a clip and an activation: the
    // epilogue runs in the tile kernel's element pass, so this is the f16 and
    // f32 GEMMs' stage.
    Epilogue qdq;
    qdq.qdq_scale = 0.009f;
    qdq.qdq_zero_point = 7;
    qdq.qdq_min = 0;
    qdq.qdq_max = 255;
    run_case(make(1.0f, 0.0f, true, qdq), "cuda_matmul_qdq");

    Epilogue qdq_full = qdq;
    qdq_full.min_clip = -0.4f;
    qdq_full.max_clip = 0.4f;
    qdq_full.type = EpilogueActivateType::HardSwish;
    run_case(make(1.0f, 0.0f, true, qdq_full), "cuda_matmul_qdq");

    Epilogue act16;
    act16.type = EpilogueActivateType::Relu;
    MatmulCase c = make(1.0f, 0.0f, true, act16);
    c.dtype = DataType::f16;
    run_case(c, "cuda_matmul_epilogue");

    // beta with the tile-origin move: an edge tile is moved back to end on the
    // operand, recomputes its neighbour's cells, and must neither read nor
    // write them. Each shape below puts a moved tile on a pipelined row --
    // 197 rows is two tiles, the second one shifted, and the last is 12 blocks,
    // so its edge tile also writes a split's plane.
    MatmulCase rag = make(1.0f, 1.0f, true, Epilogue{});
    rag.dtype = DataType::f16;
    rag.a_shape = {197, 768};
    rag.b_shape = {768, 2304};
    run_case(rag, "cuda_matmul_epilogue");
    rag.a_shape = {1370, 768};
    rag.b_shape = {768, 3072};
    run_case(rag, "cuda_matmul_epilogue");
    rag.a_shape = {197, 3072};
    rag.b_shape = {3072, 768};
    run_case(rag, "cuda_matmul_epilogue");
}

NNOPS_TEST(cuda_matmul_wide_n) {
    // N past the once-shipped 65535 cap. The f32 tile walks n on blockIdx.y, so
    // the real bound is the tile count: 70000 columns is 547 tiles.
    MatmulCase c;
    c.a_shape = {3, 8};
    c.b_shape = {8, 70000};
    run_case(c, "cuda_matmul_wide_n");
}

NNOPS_TEST(cuda_matmul_dense_strides) {
    // Same geometry with tight rows: exercises the unpadded ldc/lda/ldb path.
    MatmulCase c;
    c.a_shape = {37, 65};
    c.b_shape = {65, 43};
    c.padded = false;
    c.use_bias = true;
    run_case(c, "cuda_matmul_dense_strides");
}

NNOPS_TEST(cuda_matmul_i8_rejects_unsupported) {
    // The fp-activation × s8 pair is a route now, so the refusals left are the
    // parameter shapes it does not define: no active QuantParams on A (a float
    // A is not a quantized tensor), and a per-channel A scale, which the CPU
    // refuses too. Both answer before anything is launched, so the host
    // pointers here are never read by a kernel.
    const int64_t ashape[] = {4, 8};
    const int64_t bshape[] = {8, 4};
    std::vector<float> a(32, 1.0f);
    std::vector<int8_t> b(32, 1);
    std::vector<float> a_s(4, 0.01f);
    std::vector<int32_t> a_zp(4, 0);
    const int64_t cshape[] = {4, 4};
    std::vector<float> out(16, 0.0f);
    TensorView bv(bshape, DataType::s8, b.data());
    TensorView cv(cshape, DataType::f32, out.data());

    {
        TensorView av(ashape, DataType::f32, a.data());
        const TensorView ins[] = {av, bv};
        NNOPS_EXPECT_EQ(matmul_compute(MatMulAttributes{}, {&cv, 1}, ins, cuda_context()),
                        Status::invalid_argument);
    }
    {
        QuantParams qa;
        qa.granularity = QuantGranularity::PerChannel;
        qa.scale_data = a_s.data();
        qa.num_scales = 8;
        TensorView av(ashape, DataType::f32, a.data(), TensorLayout::Dense, qa);
        const TensorView ins[] = {av, bv};
        NNOPS_EXPECT_EQ(matmul_compute(MatMulAttributes{}, {&cv, 1}, ins, cuda_context()),
                        Status::invalid_argument);
    }
}

// ============================================================
// int8 — MatMulInteger semantics (u8|s8 × s8)
// ============================================================

namespace {

int64_t numel_of(const std::vector<int64_t>& s)
{
    int64_t n = 1;
    for (auto d : s) { n *= d; }
    return n;
}

TensorView view_of(const std::vector<int64_t>& shape, DataType dt, void* data,
                   const QuantParams& qp = {})
{
    return TensorView(std::span<const int64_t>(shape.data(), shape.size()), dt,
                      data, TensorLayout::Dense, qp);
}

struct I8Case {
    std::vector<int64_t> ashape, bshape;
    DataType adt = DataType::s8;
    DataType odt = DataType::s32;
    bool ta = false, tb = false;
    bool bias = false;
    bool relu = false;
    bool per_token = false;
    bool per_channel = false;
    uint64_t seed = 3;
};

/// One int8 call through both backends. Integer destinations are exact by
/// construction (the accumulate is int32), so they compare byte for byte; the
/// dequantizing destinations get the fp tolerance.
void run_i8_case(const I8Case& c, const char* what)
{
    const int64_t ar = static_cast<int64_t>(c.ashape.size());
    const int64_t br = static_cast<int64_t>(c.bshape.size());
    const int64_t M = c.ta ? c.ashape[ar - 1] : c.ashape[ar - 2];
    const int64_t K = c.ta ? c.ashape[ar - 2] : c.ashape[ar - 1];
    const int64_t N = c.tb ? c.bshape[br - 2] : c.bshape[br - 1];
    NNOPS_EXPECT_EQ(K, c.tb ? c.bshape[br - 1] : c.bshape[br - 2]);

    test::XorShift128 rng(c.seed);
    std::vector<uint8_t> a(static_cast<size_t>(numel_of(c.ashape)));
    for (auto& e : a) { e = static_cast<uint8_t>(rng.next_u64() & 0xFFu); }
    std::vector<int8_t> b(static_cast<size_t>(numel_of(c.bshape)));
    for (auto& e : b) {
        e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127);
    }

    std::vector<float> a_s(static_cast<size_t>(M));
    std::vector<int32_t> a_zp(static_cast<size_t>(M));
    std::vector<float> b_s(static_cast<size_t>(N));
    std::vector<int32_t> b_zp(static_cast<size_t>(N));
    for (int64_t i = 0; i < M; ++i) {
        a_s[static_cast<size_t>(i)] = 0.01f + 0.002f * float(i % 7);
        a_zp[static_cast<size_t>(i)] = int32_t(i % 9) - 4;
    }
    for (int64_t i = 0; i < N; ++i) {
        b_s[static_cast<size_t>(i)] = 0.004f + 0.001f * float(i % 5);
        b_zp[static_cast<size_t>(i)] = int32_t(i % 7) - 3;
    }

    QuantParams qa;
    qa.scale = 0.01f;
    qa.zero_point = c.adt == DataType::u8 ? 128 : -5;
    if (c.per_token) {
        qa.granularity = QuantGranularity::PerToken;
        qa.scale_data = a_s.data();
        qa.zero_point_data = a_zp.data();
        qa.num_scales = M;
    }
    QuantParams qb;
    qb.scale = 0.004f;
    qb.zero_point = 3;
    if (c.per_channel) {
        qb.granularity = QuantGranularity::PerChannel;
        qb.scale_data = b_s.data();
        qb.zero_point_data = b_zp.data();
        qb.num_scales = N;
    }
    QuantParams qc;
    qc.scale = 0.02f;
    qc.zero_point = c.odt == DataType::u8 ? 120 : 0;

    const bool int_out = c.odt == DataType::s32 || c.odt == DataType::s8 ||
                         c.odt == DataType::u8;
    const DataType bdt = int_out ? DataType::s32 : c.odt;
    std::vector<uint8_t> bias_bytes;
    if (c.bias) {
        bias_bytes.resize(static_cast<size_t>(N) * size_t(data_type_size(bdt)));
        for (int64_t i = 0; i < N; ++i) {
            if (bdt == DataType::s32) {
                reinterpret_cast<int32_t*>(bias_bytes.data())[i] =
                    int32_t(rng.next_u64() % 3001) - 1500;
            } else if (bdt == DataType::f16) {
                reinterpret_cast<nnops::backend::cpu::half*>(bias_bytes.data())[i] =
                    nnops::backend::cpu::float_to_half(
                        rng.next_float(-0.5f, 0.5f));
            } else {
                reinterpret_cast<float*>(bias_bytes.data())[i] =
                    rng.next_float(-0.5f, 0.5f);
            }
        }
    }

    MatMulAttributes attrs;
    attrs.transpose_a = c.ta;
    attrs.transpose_b = c.tb;
    attrs.output_dtype = c.odt;
    if (c.relu) { attrs.epilogue.type = EpilogueActivateType::Relu; }

    TensorView av = view_of(c.ashape, c.adt, a.data(), qa);
    TensorView bv = view_of(c.bshape, DataType::s8, b.data(), qb);
    TensorView biasv;
    std::vector<TensorView> ins = {av, bv};
    std::vector<TensorDesc> descs = {av.desc(), bv.desc()};
    if (c.bias) {
        biasv = view_of({N}, bdt, bias_bytes.data());
        ins.push_back(biasv);
        descs.push_back(biasv.desc());
    }

    const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); }, descs).front();
    const std::vector<int64_t> odims(od.dims.begin(),
                                     od.dims.begin() + od.rank);
    const size_t obytes = static_cast<size_t>(numel_of(odims)) *
                          size_t(data_type_size(od.dtype));

    std::vector<uint8_t> out_cpu(obytes, 0);
    std::vector<uint8_t> out_dev(obytes, 0);
    TensorView cv = view_of(odims, od.dtype, out_cpu.data(), qc);
    cpu_run_fn(matmul_call(attrs), cv, ins);

    CudaBuffer da(static_cast<size_t>(a.size()));
    CudaBuffer db(static_cast<size_t>(b.size()));
    da.upload(a.data(), a.size());
    db.upload(b.data(), b.size());
    TensorView dav = view_of(c.ashape, c.adt, da.data(), qa);
    TensorView dbv = view_of(c.bshape, DataType::s8, db.data(), qb);

    CudaBuffer dbias;
    std::vector<TensorView> dins = {dav, dbv};
    if (c.bias) {
        dbias = CudaBuffer(bias_bytes.size());
        dbias.upload(bias_bytes.data(), bias_bytes.size());
        dins.push_back(view_of({N}, bdt, dbias.data()));
    }

    CudaBuffer dout(obytes);
    dout.zero();
    TensorView dcv = view_of(odims, od.dtype, dout.data(), qc);
    cuda_run_fn(matmul_call(attrs), dcv, dins);
    dout.download(out_dev.data(), obytes);

    if (int_out) {
        if (std::memcmp(out_cpu.data(), out_dev.data(), obytes) != 0) {
            const size_t esz = size_t(data_type_size(od.dtype));
            const size_t n = obytes / esz;
            size_t bad = 0;
            while (bad < n &&
                   std::memcmp(out_cpu.data() + bad * esz,
                               out_dev.data() + bad * esz, esz) == 0) {
                ++bad;
            }
            char msg[256];
            auto val = [&](const std::vector<uint8_t>& buf) {
                if (od.dtype == DataType::s8) {
                    return int(reinterpret_cast<const int8_t*>(buf.data())[bad]);
                }
                if (od.dtype == DataType::u8) {
                    return int(buf[bad]);
                }
                return int(reinterpret_cast<const int32_t*>(buf.data())[bad]);
            };
            std::snprintf(msg, sizeof(msg),
                          "%s: a=(%lld,%lld) ta=%d tb=%d out=%d elem %zu (of %zu) "
                          "cpu=%d cuda=%d",
                          what, (long long)c.ashape[0],
                          (long long)c.ashape.back(), int(c.ta), int(c.tb),
                          int(c.odt), bad, n, val(out_cpu), val(out_dev));
            throw std::runtime_error(msg);
        }
        return;
    }

    const size_t n = obytes / size_t(data_type_size(od.dtype));
    for (size_t i = 0; i < n; ++i) {
        float x = 0.0f, y = 0.0f;
        if (od.dtype == DataType::f16) {
            x = nnops::backend::cpu::half_to_float(
                reinterpret_cast<const nnops::backend::cpu::half*>(
                    out_dev.data())[i]);
            y = nnops::backend::cpu::half_to_float(
                reinterpret_cast<const nnops::backend::cpu::half*>(
                    out_cpu.data())[i]);
        } else {
            x = reinterpret_cast<const float*>(out_dev.data())[i];
            y = reinterpret_cast<const float*>(out_cpu.data())[i];
        }
        NNOPS_EXPECT_TRUE(std::fabs(x - y) <=
                          1e-4f * std::max(1.0f, std::fabs(y)));
    }
}

}  // namespace

NNOPS_TEST(cuda_matmul_i8_s32) {
    // The raw MatMulInteger destination: tails on both axes, both activation
    // storages, the bias and the Relu stage.
    { I8Case c; c.ashape = {37, 65}; c.bshape = {65, 43};
      c.adt = DataType::u8; c.bias = true; c.relu = true; c.seed = 11;
      run_i8_case(c, "cuda_matmul_i8_s32"); }
    { I8Case c; c.ashape = {37, 65}; c.bshape = {43, 65}; c.tb = true;
      c.adt = DataType::s8; c.bias = true; c.per_token = true;
      c.per_channel = true; c.seed = 13;
      run_i8_case(c, "cuda_matmul_i8_s32"); }
    // K inside one tile and past it; the vectorized path and the scalar gather
    // (B stored [K, N]) both run.
    { I8Case c; c.ashape = {16, 33}; c.bshape = {33, 9};
      c.adt = DataType::u8; c.seed = 17;
      run_i8_case(c, "cuda_matmul_i8_s32"); }
    { I8Case c; c.ashape = {64, 64}; c.bshape = {64, 64};
      c.adt = DataType::s8; c.seed = 19;
      run_i8_case(c, "cuda_matmul_i8_s32"); }
    // transpose_a stages A through its own fill.
    { I8Case c; c.ashape = {65, 37}; c.bshape = {65, 43}; c.ta = true;
      c.adt = DataType::u8; c.bias = true; c.seed = 23;
      run_i8_case(c, "cuda_matmul_i8_s32"); }
    // The 4-byte transpose fills with both axes ragged: B [K, N] whose row pitch
    // divides by four, and a transposed A whose row pitch does.
    { I8Case c; c.ashape = {70, 96}; c.bshape = {96, 40};
      c.adt = DataType::u8; c.seed = 29;
      run_i8_case(c, "cuda_matmul_i8_s32"); }
    { I8Case c; c.ashape = {96, 72}; c.bshape = {96, 41}; c.ta = true;
      c.adt = DataType::s8; c.bias = true; c.seed = 31;
      run_i8_case(c, "cuda_matmul_i8_s32"); }
}

NNOPS_TEST(cuda_matmul_i8_ptx_forced) {
    // The hand-written int8 tile (NN and NT: A row-major, B either k-major or
    // n-major). A [K, N] B is staged through the 4x4 byte transpose, which
    // needs a word-addressable pitch -- the odd-N cases below are there to
    // prove the route still answers when it is not.
    // Interior tiles: both fills take their 16 B vector path and the k loop
    // never sees a tail.
    { I8Case c; c.ashape = {128, 128}; c.bshape = {128, 128};
      c.adt = DataType::s8; c.seed = 301;
      run_i8_case(c, "cuda_matmul_i8_ptx_forced_nn"); }
    { I8Case c; c.ashape = {128, 128}; c.bshape = {128, 128}; c.tb = true;
      c.adt = DataType::u8; c.bias = true; c.relu = true; c.seed = 303;
      run_i8_case(c, "cuda_matmul_i8_ptx_forced_nt"); }
    // Per-token and per-channel zero points ride the same compensation.
    { I8Case c; c.ashape = {128, 192}; c.bshape = {128, 192}; c.tb = true;
      c.adt = DataType::s8; c.per_token = true; c.per_channel = true;
      c.bias = true; c.seed = 305;
      run_i8_case(c, "cuda_matmul_i8_ptx_forced_nt_per"); }
    // Ragged m and n tails past a whole tile, k across two tiles.
    { I8Case c; c.ashape = {70, 96}; c.bshape = {96, 40};
      c.adt = DataType::u8; c.bias = true; c.relu = true; c.seed = 307;
      run_i8_case(c, "cuda_matmul_i8_ptx_forced_nn_tail"); }
    { I8Case c; c.ashape = {100, 96}; c.bshape = {44, 96}; c.tb = true;
      c.adt = DataType::s8; c.per_channel = true; c.seed = 309;
      run_i8_case(c, "cuda_matmul_i8_ptx_forced_nt_tail"); }
    // K inside one tile, and a k tail that ends inside the 32-byte MMA step.
    { I8Case c; c.ashape = {37, 33}; c.bshape = {33, 40};
      c.adt = DataType::s8; c.bias = true; c.seed = 311;
      run_i8_case(c, "cuda_matmul_i8_ptx_forced_k_tail"); }
    { I8Case c; c.ashape = {64, 100}; c.bshape = {64, 100}; c.tb = true;
      c.adt = DataType::u8; c.relu = true; c.seed = 313;
      run_i8_case(c, "cuda_matmul_i8_ptx_forced_k_tail_nt"); }
    // TN and TT: A is stored [K, M], so its fill goes through the same byte 4x4
    // transpose the NN pose uses for B. The panel is k-major in every pose, so
    // the fragment map and the MMA do not change -- only this fill does.
    { I8Case c; c.ashape = {96, 100}; c.bshape = {44, 96}; c.ta = true;
      c.tb = true; c.adt = DataType::u8; c.bias = true; c.relu = true;
      c.seed = 317;
      run_i8_case(c, "cuda_matmul_i8_ptx_forced_tn"); }
    { I8Case c; c.ashape = {96, 64}; c.bshape = {96, 40}; c.ta = true;
      c.adt = DataType::s8; c.per_channel = true; c.seed = 319;
      run_i8_case(c, "cuda_matmul_i8_ptx_forced_tt"); }
    // Both axes ragged past a whole tile, k across two of them.
    { I8Case c; c.ashape = {130, 72}; c.bshape = {72, 130}; c.ta = true;
      c.tb = true; c.adt = DataType::s8; c.bias = true; c.seed = 321;
      run_i8_case(c, "cuda_matmul_i8_ptx_forced_tn_tail"); }
    // K inside one tile with A transposed: the fill zeroes its k tail.
    { I8Case c; c.ashape = {40, 64}; c.bshape = {40, 40}; c.ta = true;
      c.adt = DataType::u8; c.seed = 323;
      run_i8_case(c, "cuda_matmul_i8_ptx_forced_tt_ktail"); }

    // All four poses at sizes that leave a tail on both axes and a k that
    // crosses two tiles.
    { I8Case c; c.ashape = {150, 130}; c.bshape = {130, 68};
      c.adt = DataType::u8; c.bias = true; c.seed = 331;
      run_i8_case(c, "cuda_matmul_i8_ptx_rows_nn"); }
    { I8Case c; c.ashape = {150, 130}; c.bshape = {70, 130}; c.tb = true;
      c.adt = DataType::s8; c.per_channel = true; c.seed = 333;
      run_i8_case(c, "cuda_matmul_i8_ptx_rows_nt"); }
    { I8Case c; c.ashape = {130, 152}; c.bshape = {130, 40}; c.ta = true;
      c.adt = DataType::u8; c.bias = true; c.seed = 335;
      run_i8_case(c, "cuda_matmul_i8_ptx_rows_tn"); }
    { I8Case c; c.ashape = {130, 152}; c.bshape = {44, 130}; c.ta = true;
      c.tb = true; c.adt = DataType::s8; c.relu = true; c.seed = 337;
      run_i8_case(c, "cuda_matmul_i8_ptx_rows_tt"); }

    // The other four destinations, which were the CuTe engine's until now: the
    // s8/u8 requant and the f32/f16 dequantization, each with the bias its
    // format carries, over both B layouts.
    const DataType odts[] = {DataType::s8, DataType::u8, DataType::f32,
                             DataType::f16};
    uint64_t seed = 341;
    for (DataType odt : odts) {
        { I8Case c; c.ashape = {150, 130}; c.bshape = {130, 68}; c.odt = odt;
          c.adt = DataType::u8; c.bias = true; c.relu = true;
          c.per_token = true; c.per_channel = true; c.seed = seed++;
          run_i8_case(c, "cuda_matmul_i8_ptx_dst_nn"); }
        { I8Case c; c.ashape = {150, 130}; c.bshape = {70, 130}; c.odt = odt;
          c.tb = true; c.adt = DataType::s8; c.bias = true; c.seed = seed++;
          run_i8_case(c, "cuda_matmul_i8_ptx_dst_nt"); }
        // Tails on both axes, no bias, and the fp activation on the dequantized
        // path only (an integer destination applies Relu and nothing else).
        { I8Case c; c.ashape = {71, 96}; c.bshape = {96, 40}; c.odt = odt;
          c.seed = seed++;
          run_i8_case(c, "cuda_matmul_i8_ptx_dst_nn_tail"); }
        // An odd column count: the pitch refuses every pair store, so the scalar
        // fallback of each destination has to agree with the CPU too.
        { I8Case c; c.ashape = {150, 130}; c.bshape = {41, 130}; c.odt = odt;
          c.tb = true; c.adt = DataType::u8; c.bias = true; c.seed = seed++;
          run_i8_case(c, "cuda_matmul_i8_ptx_dst_nt_odd"); }
    }
}

NNOPS_TEST(cuda_matmul_i8_requant) {
    // s8/u8 destinations: per-token and per-channel scales feed the CPU's exact
    // round-away-from-zero requant, so these stay bit-exact.
    { I8Case c; c.ashape = {33, 17}; c.bshape = {17, 29};
      c.adt = DataType::s8; c.odt = DataType::u8; c.bias = true;
      c.per_token = true; c.per_channel = true; c.relu = true; c.seed = 31;
      run_i8_case(c, "cuda_matmul_i8_requant"); }
    { I8Case c; c.ashape = {3, 8, 40}; c.bshape = {40, 7};
      c.adt = DataType::u8; c.odt = DataType::s8; c.per_channel = true;
      c.seed = 37;
      run_i8_case(c, "cuda_matmul_i8_requant"); }
}

NNOPS_TEST(cuda_matmul_i8_decode) {
    // The narrow-m (decode) path: at most sixteen rows take the column-parallel
    // dp4a kernel, whose split-K planes are reduced with the same epilogue.
    // Both operand orientations and both activation storages.
    { I8Case c; c.ashape = {16, 1024}; c.bshape = {1024, 512};
      c.adt = DataType::u8; c.seed = 131;
      run_i8_case(c, "cuda_matmul_i8_decode"); }
    { I8Case c; c.ashape = {16, 2048}; c.bshape = {512, 2048}; c.tb = true;
      c.adt = DataType::s8; c.bias = true; c.seed = 137;
      run_i8_case(c, "cuda_matmul_i8_decode"); }
    { I8Case c; c.ashape = {1, 4096}; c.bshape = {4096, 128};
      c.adt = DataType::u8; c.seed = 139;
      run_i8_case(c, "cuda_matmul_i8_decode"); }
    { I8Case c; c.ashape = {16, 4096}; c.bshape = {128, 4096}; c.tb = true;
      c.adt = DataType::u8; c.odt = DataType::f32; c.per_token = true;
      c.per_channel = true; c.seed = 149;
      run_i8_case(c, "cuda_matmul_i8_decode"); }
    { I8Case c; c.ashape = {5, 1000}; c.bshape = {1000, 77};
      c.adt = DataType::s8; c.odt = DataType::s8; c.bias = true; c.relu = true;
      c.seed = 151;
      run_i8_case(c, "cuda_matmul_i8_decode"); }
}

NNOPS_TEST(cuda_matmul_i8_all_combos) {
    // The whole supported matrix: A u8|s8 × B s8, into every destination the
    // operator resolves (s32, s8, u8, f32, f16), with bias + Relu on each and
    // then again through a transposed, per-channel weight.
    const DataType adts[] = {DataType::u8, DataType::s8};
    const DataType odts[] = {DataType::s32, DataType::s8, DataType::u8,
                             DataType::f32, DataType::f16};
    uint64_t seed = 200;
    for (DataType adt : adts) {
        for (DataType odt : odts) {
            I8Case c;
            c.ashape = {23, 41};
            c.bshape = {41, 19};
            c.adt = adt;
            c.odt = odt;
            c.bias = true;
            c.relu = true;
            c.per_token = true;
            c.seed = seed++;
            run_i8_case(c, "cuda_matmul_i8_all_combos");

            I8Case t;
            t.ashape = {23, 41};
            t.bshape = {19, 41};
            t.tb = true;
            t.adt = adt;
            t.odt = odt;
            t.per_channel = true;
            t.seed = seed++;
            run_i8_case(t, "cuda_matmul_i8_all_combos");
        }
    }
}

// ---- the constant-B blob (PackedBCudaQuant) --------------------------------

namespace {

/// The two-step prepack on a device weight: the descriptor query sizes the
/// blob, the pack pass fills it, and the view carries the weight's own
/// QuantParams so the engine can find the per-channel sections.
struct PackedBBlob {
    CudaBuffer buf;
    TensorView view;
};

PackedBBlob make_packed_b(const MatMulAttributes& attrs, const TensorView& w_dev)
{
    TensorDesc pd{};
    NNOPS_EXPECT_EQ(matmul_prepack_weight_desc(attrs, w_dev, cuda_context(), pd), Status::ok);
    NNOPS_EXPECT_EQ(int(pd.layout), int(TensorLayout::PackedBCudaQuant));
    NNOPS_EXPECT_EQ(pd.dims[0], w_dev.shape(0));
    PackedBBlob out;
    out.buf = CudaBuffer(static_cast<size_t>(pd.dims[0] * pd.dims[1]));
    out.view = TensorView(
        std::span<const int64_t>(pd.dims.data(), static_cast<size_t>(pd.rank)), pd.dtype,
        out.buf.data(), pd.layout, w_dev.quant_params());
    NNOPS_EXPECT_EQ(matmul_prepack_weight(attrs, w_dev, out.view, cuda_context()), Status::ok);
    CudaBuffer::sync();
    return out;
}

} // namespace

NNOPS_TEST(cuda_matmul_i8_packed_b) {
    // The int8 engine reads B, its column sums and the per-channel arrays out
    // of the blob in place; a dense CPU run over the same weight is the oracle
    // (the accumulate is integer, so the comparison is byte exact). The blob
    // carries no K: the shape inference must take it from A.
    const int64_t M = 37, N = 41, K = 44;
    test::XorShift128 rng(211);
    std::vector<uint8_t> a(static_cast<size_t>(M * K));
    for (auto& e : a) { e = static_cast<uint8_t>(rng.next_u64() & 0xFFu); }
    std::vector<int8_t> w(static_cast<size_t>(N * K));
    for (auto& e : w) { e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127); }
    std::vector<float> w_s(static_cast<size_t>(N));
    std::vector<int32_t> w_zp(static_cast<size_t>(N));
    for (int64_t i = 0; i < N; ++i) {
        w_s[static_cast<size_t>(i)] = 0.004f + 0.001f * float(i % 5);
        w_zp[static_cast<size_t>(i)] = int32_t(i % 7) - 3;
    }
    std::vector<int32_t> bias32(static_cast<size_t>(N));
    for (int64_t i = 0; i < N; ++i) {
        bias32[static_cast<size_t>(i)] = int32_t(rng.next_u64() % 3001) - 1500;
    }

    QuantParams qa;
    qa.scale = 0.01f;
    qa.zero_point = 128;
    QuantParams qb;
    qb.scale = 0.004f;
    qb.zero_point = 3;
    qb.granularity = QuantGranularity::PerChannel;
    qb.scale_data = w_s.data();
    qb.zero_point_data = w_zp.data();
    qb.num_scales = N;
    QuantParams qc;
    qc.scale = 0.02f;
    qc.zero_point = 0;

    const std::vector<int64_t> ashape = {M, K};
    const std::vector<int64_t> bshape = {N, K}; // the Linear pose
    const std::vector<int64_t> oshape = {M, N};

    TensorView av = view_of(ashape, DataType::u8, a.data(), qa);
    TensorView bv = view_of(bshape, DataType::s8, w.data(), qb);
    TensorView biasv = view_of({N}, DataType::s32, bias32.data());

    MatMulAttributes attrs;
    attrs.transpose_b = true;
    attrs.output_dtype = DataType::s32;

    // The dense reference.
    const TensorView cpu_ins[] = {av, bv, biasv};
    std::vector<int32_t> out_cpu(static_cast<size_t>(M * N), 0);
    TensorView cv = view_of(oshape, DataType::s32, out_cpu.data(), qc);
    NNOPS_EXPECT_EQ(matmul_compute(attrs, {&cv, 1}, cpu_ins, cpu_context()), Status::ok);

    // The device side: A and the raw weight on the device, the blob packed
    // from it once, then the same call.
    CudaBuffer da(static_cast<size_t>(a.size()));
    da.upload(a.data(), a.size());
    CudaBuffer dw(static_cast<size_t>(w.size()));
    dw.upload(w.data(), w.size());
    CudaBuffer dbias(static_cast<size_t>(N) * sizeof(int32_t));
    dbias.upload(bias32.data(), static_cast<size_t>(N) * sizeof(int32_t));
    TensorView dav = view_of(ashape, DataType::u8, da.data(), qa);
    TensorView dbv = view_of(bshape, DataType::s8, dw.data(), qb);
    TensorView dbiasv = view_of({N}, DataType::s32, dbias.data());
    const PackedBBlob blob = make_packed_b(attrs, dbv);

    // Shape inference treats the blob as N-carrying / K-from-A.
    TensorDesc od{};
    NNOPS_EXPECT_EQ(
        matmul_output_desc(attrs, dav.desc(), blob.view.desc(), dbiasv.desc(), od),
        Status::ok);
    NNOPS_EXPECT_EQ(od.dims[0], M);
    NNOPS_EXPECT_EQ(od.dims[1], N);

    const TensorView dev_ins[] = {dav, blob.view, dbiasv};
    CudaBuffer dout(static_cast<size_t>(M * N) * sizeof(int32_t));
    dout.zero();
    TensorView dcv = view_of(oshape, DataType::s32, dout.data(), qc);
    NNOPS_EXPECT_EQ(matmul_compute(attrs, {&dcv, 1}, dev_ins, cuda_context()), Status::ok);

    std::vector<int32_t> out_dev(static_cast<size_t>(M * N), 0);
    dout.download(out_dev.data(), out_dev.size() * sizeof(int32_t));
    NNOPS_EXPECT_TRUE(std::memcmp(out_cpu.data(), out_dev.data(),
                                  out_dev.size() * sizeof(int32_t)) == 0);

    // A real-valued bias on an integer destination — the folded-QDQ pose. The
    // store takes the dequantize → Relu → requantize write-back, whose
    // rounding the CPU pass matches exactly.
    MatMulAttributes fq = attrs;
    fq.output_dtype = DataType::s8;
    fq.epilogue.type = EpilogueActivateType::Relu;
    std::vector<float> bias_f(static_cast<size_t>(N));
    for (int64_t i = 0; i < N; ++i) {
        bias_f[static_cast<size_t>(i)] = rng.next_float(-0.2f, 0.2f);
    }
    QuantParams qs;
    qs.scale = 0.02f;
    qs.zero_point = -4;

    TensorView fbias = view_of({N}, DataType::f32, bias_f.data());
    const TensorView fcpu_ins[] = {av, bv, fbias};
    std::vector<int8_t> fout_cpu(static_cast<size_t>(M * N), 0);
    TensorView fcv = view_of(oshape, DataType::s8, fout_cpu.data(), qs);
    NNOPS_EXPECT_EQ(matmul_compute(fq, {&fcv, 1}, fcpu_ins, cpu_context()), Status::ok);

    CudaBuffer fdbias(static_cast<size_t>(N) * sizeof(float));
    fdbias.upload(bias_f.data(), bias_f.size() * sizeof(float));
    const TensorView fdev_ins[] = {dav, blob.view, view_of({N}, DataType::f32, fdbias.data())};
    CudaBuffer fdout(static_cast<size_t>(M * N));
    fdout.zero();
    TensorView fdcv = view_of(oshape, DataType::s8, fdout.data(), qs);
    NNOPS_EXPECT_EQ(matmul_compute(fq, {&fdcv, 1}, fdev_ins, cuda_context()), Status::ok);

    std::vector<int8_t> fout_dev(static_cast<size_t>(M * N), 0);
    fdout.download(fout_dev.data(), fout_dev.size());
    NNOPS_EXPECT_TRUE(std::memcmp(fout_cpu.data(), fout_dev.data(), fout_dev.size()) == 0);
}

NNOPS_TEST(cuda_matmul_i8_dequant) {
    // fp destinations dequantize with s_a·s_b, then clip and activate.
    { I8Case c; c.ashape = {21, 19}; c.bshape = {19, 33};
      c.adt = DataType::s8; c.odt = DataType::f32; c.bias = true;
      c.per_token = true; c.per_channel = true; c.relu = true; c.seed = 41;
      run_i8_case(c, "cuda_matmul_i8_dequant"); }
    { I8Case c; c.ashape = {2, 3, 5, 16}; c.bshape = {16, 11};
      c.adt = DataType::u8; c.odt = DataType::f16; c.seed = 43;
      run_i8_case(c, "cuda_matmul_i8_dequant"); }
    { I8Case c; c.ashape = {40, 32}; c.bshape = {48, 32}; c.tb = true;
      c.adt = DataType::u8; c.odt = DataType::f32; c.per_channel = true;
      c.seed = 47;
      run_i8_case(c, "cuda_matmul_i8_dequant"); }
}

/// w4a16 against the CPU route: an f16 activation and a llama.cpp block
/// weight, in both physical B layouts. The CPU packed route decodes the same
/// bytes, so it is the oracle for the kernel's own decode, the batch offset
/// (which is counted in blocks, not elements) and the epilogue.
void run_q4_case(const std::vector<int64_t>& ashape, const std::vector<int64_t>& bshape,
                 bool transpose_a, bool transpose_b, DataType fmt, float alpha, float beta,
                 Epilogue ep, bool bias, const char* what)
{
    MatMulAttributes attrs;
    attrs.transpose_a = transpose_a;
    attrs.transpose_b = transpose_b;
    attrs.alpha = alpha;
    attrs.beta = beta;
    attrs.epilogue = ep;

    HostTensor a = make_host_random(ashape, DataType::f16, false, 17);
    HostTensor b = make_host_q4(bshape, fmt, 29);
    HostTensor bias_t;
    if (bias) {
        // The bias is indexed by the column: N is B's row count when
        // transposed, its last extent otherwise.
        const int64_t n = transpose_b ? bshape[bshape.size() - 2] : bshape.back();
        bias_t = make_host_random(std::vector<int64_t>{n}, DataType::f16, false, 31, -0.25f, 0.25f);
    }

    std::vector<TensorDesc> descs = {a.view.desc(), b.view.desc()};
    if (bias) {
        descs.push_back(bias_t.view.desc());
    }

    const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); }, descs).front();
    const auto seed = [&](uint64_t s) {
        return beta != 0.0f ? make_host_random(od.dims, od.dtype, false, s, 0.0f, 0.5f) :
                              make_host_zeroed(od.dims, od.dtype, false);
    };
    HostTensor out_ref = seed(37);
    HostTensor out_dev = seed(37);

    std::vector<TensorView> cpu_ins = {a.view, b.view};
    if (bias) {
        cpu_ins.push_back(bias_t.view);
    }
    cpu_run_fn(matmul_call(attrs), out_ref.view, cpu_ins);

    DeviceTensor da = to_device(a);
    DeviceTensor db = to_device(b);
    DeviceTensor dbias;
    std::vector<TensorView> dev_ins = {da.view, db.view};
    if (bias) {
        dbias = to_device(bias_t);
        dev_ins.push_back(dbias.view);
    }
    DeviceTensor dout = alloc_like(out_dev.view, out_dev);
    cuda_run_fn(matmul_call(attrs), dout.view, dev_ins);
    from_device(dout, out_dev);

    expect_same(out_dev, out_ref, kF16AccumTol, 2e-2f, what);
}

NNOPS_TEST(cuda_matmul_q4) {
    Epilogue relu;
    relu.type = EpilogueActivateType::Relu;

    for (DataType fmt : {DataType::q4_0, DataType::q4_1, DataType::q8_0}) {
        // [M, K] x [N, K] with transpose_b, the Linear pose: one row, a k tail,
        // and a full tile against a wider N.
        run_q4_case({1, 96}, {64, 96}, false, true, fmt, 1.0f, 0.0f, Epilogue{}, false,
                    "cuda_matmul_q4 k-major");
        run_q4_case({5, 65}, {64, 65}, false, true, fmt, 1.0f, 0.0f, Epilogue{}, true,
                    "cuda_matmul_q4 k tail");
        run_q4_case({64, 128}, {96, 128}, false, true, fmt, 0.5f, 0.5f, relu, true,
                    "cuda_matmul_q4 alpha beta relu");
        // [M, K] x [K, N] without transpose_b: the pose whose block is picked by
        // the column instead of the row.
        run_q4_case({5, 65}, {65, 64}, false, false, fmt, 1.0f, 0.0f, Epilogue{}, true,
                    "cuda_matmul_q4 n-major");
        run_q4_case({64, 128}, {128, 96}, false, false, fmt, 1.0f, 0.0f, relu, false,
                    "cuda_matmul_q4 n-major tile");
    }

    // The narrow-m loop (a Linear pose at most sixteen rows deep), taken here
    // through MatMul's own front end.
    run_q4_case({4, 2048}, {80, 2048}, false, true, DataType::q4_1, 1.0f, 0.0f, Epilogue{},
                true, "cuda_matmul_q4 narrow");

    // transpose_a goes through the A panel's own copy atom.
    run_q4_case({65, 8}, {64, 65}, true, true, DataType::q4_1, 1.0f, 0.0f, Epilogue{}, false,
                "cuda_matmul_q4 transpose_a");

    // A batched B: each slice's block offset is its row count times the pitch,
    // counted in blocks.
    run_q4_case({2, 7, 64}, {2, 33, 64}, false, true, DataType::q4_1, 1.0f, 0.0f, Epilogue{},
                true, "cuda_matmul_q4 batched B");
    run_q4_case({3, 5, 64}, {64, 64}, false, true, DataType::q4_0, 1.0f, 0.0f, Epilogue{}, false,
                "cuda_matmul_q4 broadcast B");

    // A forced split covers the reduce pass: the main kernel writes one f32
    // plane per split and the reduce has to sum all of them, so the count has
    // to reach it through the parameter block. A tile pose (64 rows), since the
    // narrow-m loop carries its own split plumbing.
    auto& splitk = nnops::detail::cuda_splitk;
    splitk.store(4);
    run_q4_case({64, 2048}, {256, 2048}, false, true, DataType::q4_1, 1.0f, 0.0f, Epilogue{},
                true, "cuda_matmul_q4 split-K");
    splitk.store(-1);
}

NNOPS_TEST(cuda_matmul_f16_narrow_k) {
    // A narrow-N product at a deep reduction runs the plain (non-pipelined)
    // row. That body has no fold, so the automatic chunk must not hand it an
    // accumulator plane: nothing would ever write it and the epilogue would
    // read its bits as a partial sum. 2048 rows against N = 64 is one wave of
    // the 64x64 tile, so no split covers for it either.
    MatmulCase c;
    c.dtype = DataType::f16;
    c.a_shape = {2048, 2048};
    c.b_shape = {2048, 64};
    run_case(c, "cuda_matmul_f16_narrow_k");
}

NNOPS_TEST(cuda_matmul_rejects_rank_above_six) {
    // Four batch axes are all the kernels carry, so a rank-seven call is refused
    // by validate() instead of reaching the launch and failing there.
    const int64_t ashape[] = {2, 1, 1, 1, 1, 4, 8};
    const int64_t bshape[] = {8, 3};
    std::vector<float> a(2 * 4 * 8, 1.0f);
    std::vector<float> b(8 * 3, 1.0f);
    TensorView av(ashape, DataType::f32, a.data());
    TensorView bv(bshape, DataType::f32, b.data());
    const int64_t cshape[] = {2, 1, 1, 1, 1, 4, 3};
    std::vector<float> out(2 * 4 * 3, 0.0f);
    TensorView cv(cshape, DataType::f32, out.data());

    const TensorView ins[] = {av, bv};
    NNOPS_EXPECT_EQ(matmul_compute(MatMulAttributes{}, {&cv, 1}, ins, cuda_context()),
                    Status::unsupported);
}

NNOPS_TEST(cuda_matmul_rejects_oversized_batch) {
    // 256x256 batch slices: each axis is legal on its own, but the flattened
    // batch overflows gridDim.z, so the call has to come back unsupported
    // rather than as a launch error surfaced as internal.
    const int64_t ashape[] = {256, 256, 4, 8};
    const int64_t bshape[] = {8, 3};
    std::vector<float> a(256 * 256 * 4 * 8, 1.0f);
    std::vector<float> b(8 * 3, 1.0f);
    TensorView av(ashape, DataType::f32, a.data());
    TensorView bv(bshape, DataType::f32, b.data());
    const int64_t cshape[] = {256, 256, 4, 3};
    std::vector<float> out(256 * 256 * 4 * 3, 0.0f);
    TensorView cv(cshape, DataType::f32, out.data());

    const TensorView ins[] = {av, bv};
    NNOPS_EXPECT_EQ(matmul_compute(MatMulAttributes{}, {&cv, 1}, ins, cuda_context()),
                    Status::unsupported);
}

// ============================================================
// Offline-quantized activations (fp A with QuantParams × s8 B)
// ============================================================

namespace {

struct DqCase {
    std::vector<int64_t> ashape, bshape;
    DataType adt = DataType::f32;
    DataType act = DataType::s8;
    bool tb = false;
    bool bias = false;
    bool per_token = false;
    bool per_channel_b = false;
    bool relu = false;
    /// Run CUDA on the packed constant-B blob (the CPU oracle keeps the dense
    /// weight; it has no reader for the CUDA layout).
    bool packed_b = false;
    uint64_t seed = 21;
};

/// One dq call through both backends. The CPU quantizes A with the same
/// parameters and rides the same integer GEMM, so the outputs agree to the
/// dequant arithmetic's rounding (the CPU products run in double in places).
void run_dq_case(const DqCase& c, const char* what)
{
    const int64_t ar = static_cast<int64_t>(c.ashape.size());
    const int64_t br = static_cast<int64_t>(c.bshape.size());
    const int64_t M = c.ashape[ar - 2];
    const int64_t K = c.ashape[ar - 1];
    const int64_t N = c.tb ? c.bshape[br - 2] : c.bshape[br - 1];
    NNOPS_EXPECT_EQ(K, c.tb ? c.bshape[br - 1] : c.bshape[br - 2]);
    // A's physical rows: the flattened leading dims and the M axis.
    const int64_t rows = numel_of(c.ashape) / K;

    test::XorShift128 rng(c.seed);
    HostTensor a = make_host_random(c.ashape, c.adt, false, c.seed, -1.0f, 1.0f);
    std::vector<float> a_s(static_cast<size_t>(rows));
    std::vector<int32_t> a_zp(static_cast<size_t>(rows));
    for (int64_t i = 0; i < rows; ++i) {
        a_s[static_cast<size_t>(i)] = 0.015f + 0.003f * float(i % 5);
        a_zp[static_cast<size_t>(i)] = int32_t(i % 7) - 3;
    }
    QuantParams qa;
    qa.scale = 0.02f;
    qa.zero_point = -3;
    if (c.per_token) {
        qa.granularity = QuantGranularity::PerToken;
        qa.scale_data = a_s.data();
        qa.zero_point_data = a_zp.data();
        qa.num_scales = rows;
    }

    std::vector<int8_t> b(static_cast<size_t>(numel_of(c.bshape)));
    for (auto& e : b) {
        e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127);
    }
    std::vector<float> b_s(static_cast<size_t>(N));
    std::vector<int32_t> b_zp(static_cast<size_t>(N));
    for (int64_t i = 0; i < N; ++i) {
        b_s[static_cast<size_t>(i)] = 0.004f + 0.001f * float(i % 5);
        b_zp[static_cast<size_t>(i)] = int32_t(i % 7) - 3;
    }
    QuantParams qb;
    qb.scale = 0.004f;
    qb.zero_point = 3;
    if (c.per_channel_b) {
        qb.granularity = QuantGranularity::PerChannel;
        qb.scale_data = b_s.data();
        qb.zero_point_data = b_zp.data();
        qb.num_scales = N;
    }

    std::vector<uint8_t> bias_bytes;
    if (c.bias) {
        bias_bytes.resize(static_cast<size_t>(N) * size_t(data_type_size(c.adt)));
        for (int64_t i = 0; i < N; ++i) {
            if (c.adt == DataType::f16) {
                reinterpret_cast<nnops::backend::cpu::half*>(bias_bytes.data())[i] =
                    nnops::backend::cpu::float_to_half(rng.next_float(-0.5f, 0.5f));
            } else {
                reinterpret_cast<float*>(bias_bytes.data())[i] = rng.next_float(-0.5f, 0.5f);
            }
        }
    }

    MatMulAttributes attrs;
    attrs.transpose_b = c.tb;
    attrs.act_quant_dtype = c.act;
    if (c.relu) {
        attrs.epilogue.type = EpilogueActivateType::Relu;
    }

    TensorView av = view_of(c.ashape, c.adt, a.bytes.data(), qa);
    TensorView bv = view_of(c.bshape, DataType::s8, b.data(), qb);
    TensorView biasv;
    std::vector<TensorView> ins = {av, bv};
    std::vector<TensorDesc> descs = {av.desc(), bv.desc()};
    if (c.bias) {
        biasv = view_of({N}, c.adt, bias_bytes.data());
        ins.push_back(biasv);
        descs.push_back(biasv.desc());
    }

    const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); }, descs).front();
    NNOPS_EXPECT_TRUE(od.dtype == c.adt);
    const std::vector<int64_t> odims(od.dims.begin(), od.dims.begin() + od.rank);
    const size_t obytes = static_cast<size_t>(numel_of(odims)) *
                          size_t(data_type_size(od.dtype));
    std::vector<uint8_t> out_cpu(obytes, 0);
    std::vector<uint8_t> out_dev(obytes, 0);
    TensorView cv = view_of(odims, od.dtype, out_cpu.data());
    cpu_run_fn(matmul_call(attrs), cv, ins);

    CudaBuffer da(a.bytes.size());
    da.upload(a.bytes.data(), a.bytes.size());
    CudaBuffer db(static_cast<size_t>(b.size()));
    db.upload(b.data(), b.size());
    TensorView dav = view_of(c.ashape, c.adt, da.data(), qa);
    TensorView dbv = view_of(c.bshape, DataType::s8, db.data(), qb);
    PackedBBlob blob;
    if (c.packed_b) {
        // The engine reads the blob instead of the raw weight; the oracle above
        // ran the dense CPU route on the same bytes.
        blob = make_packed_b(attrs, dbv);
        dbv = blob.view;
    }
    CudaBuffer dbias;
    std::vector<TensorView> dins = {dav, dbv};
    if (c.bias) {
        dbias = CudaBuffer(bias_bytes.size());
        dbias.upload(bias_bytes.data(), bias_bytes.size());
        dins.push_back(view_of({N}, c.adt, dbias.data()));
    }
    CudaBuffer dout(obytes);
    dout.zero();
    TensorView dcv = view_of(odims, od.dtype, dout.data());
    cuda_run_fn(matmul_call(attrs), dcv, dins);
    dout.download(out_dev.data(), obytes);

    const size_t n = obytes / size_t(data_type_size(od.dtype));
    const auto got = to_floats(out_dev.data(), od.dtype, n);
    const auto want = to_floats(out_cpu.data(), od.dtype, n);
    for (size_t i = 0; i < n; ++i) {
        NNOPS_EXPECT_TRUE(std::fabs(got[i] - want[i]) <=
                          2e-4f * std::max(1.0f, std::fabs(want[i])));
    }
}

}  // namespace

NNOPS_TEST(cuda_matmul_dq_per_tensor) {
    for (bool tb : {false, true}) {
        DqCase c;
        c.ashape = {37, 48};
        c.bshape = tb ? std::vector<int64_t>{91, 48} : std::vector<int64_t>{48, 91};
        c.tb = tb;
        c.bias = true;
        run_dq_case(c, "cuda_matmul_dq_per_tensor");

        DqCase r = c;
        r.relu = true;
        run_dq_case(r, "cuda_matmul_dq_per_tensor_relu");
    }
}

NNOPS_TEST(cuda_matmul_dq_per_token) {
    DqCase c;
    c.ashape = {8, 64};
    c.bshape = {64, 16};
    c.per_token = true;
    c.per_channel_b = true;
    run_dq_case(c, "cuda_matmul_dq_per_token");
}

NNOPS_TEST(cuda_matmul_dq_per_token_u8) {
    DqCase c;
    c.ashape = {8, 64};
    c.bshape = {64, 16};
    c.per_token = true;
    c.per_channel_b = true;
    c.act = DataType::u8;
    c.seed = 23;
    run_dq_case(c, "cuda_matmul_dq_per_token_u8");
}

NNOPS_TEST(cuda_matmul_dq_per_token_f16) {
    DqCase c;
    c.ashape = {8, 64};
    c.bshape = {64, 16};
    c.per_token = true;
    c.per_channel_b = true;
    c.adt = DataType::f16;
    c.bias = true;
    c.seed = 25;
    run_dq_case(c, "cuda_matmul_dq_per_token_f16");
}

NNOPS_TEST(cuda_matmul_dq_packed_b) {
    // The dequantizing route on the packed blob: its A is quantized per call,
    // then the same integer engine reads B, the column sums and the
    // per-channel arrays in place. The CPU oracle runs the dense weight.
    DqCase c;
    c.ashape = {8, 64};
    c.bshape = {16, 64}; // [N, K]
    c.tb = true;
    c.per_token = true;
    c.per_channel_b = true;
    c.packed_b = true;
    run_dq_case(c, "cuda_matmul_dq_packed_b");

    DqCase f = c;
    f.adt = DataType::f16;
    f.bias = true;
    f.seed = 29;
    run_dq_case(f, "cuda_matmul_dq_packed_b_f16");

    // The engine's epilogue runs off the blob too.
    DqCase t = c;
    t.relu = true;
    t.seed = 31;
    run_dq_case(t, "cuda_matmul_dq_packed_b_relu");
}

NNOPS_TEST(cuda_matmul_dq_batched) {
    // A carries the batch and the per-token table spans all its rows.
    DqCase c;
    c.ashape = {2, 9, 13};
    c.bshape = {13, 7};
    c.per_token = true;
    run_dq_case(c, "cuda_matmul_dq_batched");

    // A broadcast across a three-way batch: every product reads A's own rows.
    DqCase b;
    b.ashape = {5, 9};
    b.bshape = {3, 9, 6};
    b.per_token = true;
    b.seed = 27;
    run_dq_case(b, "cuda_matmul_dq_broadcast_a");
}

#endif  // NNOPS_HAS_CUDA
