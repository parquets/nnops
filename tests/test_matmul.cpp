/// @file test_matmul.cpp
/// @brief MatMul operator tests — the functional API against the CPU reference.
///
/// Most tests drive the public shape:
///   1. const TensorDesc arr[] = {a_desc, b_desc};
///      auto descs = matmul_out_desc(attrs, arr);   // matmul_output_desc
///   2. Validate descs[0].rank/dims/layout/dtype
///   3. Create output via nnops::test::make_channel_first(descs[0], buf.data())
///   4. const TensorView ins[] = {a, b}; matmul_run(attrs, out, ins);  // matmul()
/// The plan-only tests skip 1-5 and call get_matmul_plan directly;
/// matmul_naive_kernel_layouts calls arch::matmul_naive the same way.
///
/// Oracles: reference::matmul_ref (f32; declared test-locally, following the
/// test_concat.cpp pattern) and matmul_dq_ref, which backs only the fp-A
/// dequantizing route. The hand-computed cases pin the elementwise contract
/// independently of either: C = epilogue(alpha*A*B + bias + beta*C_old), with
/// the bias between product and activation, and clamp and activation both on
/// the finished sum. alpha scales the product alone; the int8 accumulator has no
/// alpha of its own, so that route ignores it.
///
/// f16 is compared against the f32 reference on the same values with the
/// arch-aware kF16AccumTol (x86 fp32 accumulators vs native fp16 on aarch64).
/// matmul_f16_deep_k_accumulation bounds a 4096-long reduction relatively
/// instead — max |ref| is ~80 there, so an absolute tolerance would not catch a
/// broken accumulation.
///
/// Beyond elementwise results the file pins the CPU plan: the closed-form
/// num_panels / num_panels_max against the stepwise loops they replace, the
/// tile rule's four constraints, and that the packed-A region and N-split panels
/// hold every tile a dispatch can hand the pack (the {8,4,1} panel decomposition
/// is not monotonic in mc). Threading must be bit-identical to serial: blocks
/// write disjoint C tiles and no reduction is reordered.
///
/// The prepacked-B contract (matmul_prepack_weight_desc / matmul_prepack_weight): the query
/// answers a rank-2 PackedB carrying no storage; a packed B must
/// agree bit-for-bit with a raw B that also takes the tiled GEMM — same panels,
/// same k-blocks, same accumulation order, only when the pack runs moves — and
/// only approximately where the raw B would have taken a pack-free kernel. A
/// blob has no K and no alpha slot, so wrong-K computes and alpha calls are
/// refused.
///
/// The N sweep walks the rungs of the packed-B kernels rather than round
/// numbers: 16 is one full panel, 17 the paired loop plus a lone panel, 32 two
/// pairs and 33 a pair plus a tail, with M 1 through 5 crossing the row widths
/// that read one panel or two per call, and K = 37 leaving a tail inside every
/// panel as well.
///
/// Helpers: make_padded_f32 / make_matmul_inputs build wide-stride views with
/// zero padding lanes, so a stray read of padding corrupts the comparison;
/// SimplePool is a fixed-size claim-per-item pool injected through
/// ComputeContext, riding the OpenMP adapter when the build has it.

#include "nnops/ops/matmul.hpp"
#include "nnops/core/quant_params.hpp"
#include "backend/cpu/matmul/matmul_helper.h"   // get_matmul_plan — to pin the pack_a route
#include "backend/cpu/aarch64/sme/mma_sme.hpp"      // available_sme — the SME route's own gate
#include "detail/bench_knobs.hpp"               // disable_sme — the SME / generic A/B pin
#include "common/test_harness.hpp"
#include "common/cpu_pool.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>
#include <thread>
#include <cmath>
#include "nnops/detail/half.hpp"
#include "common/cuda_test_helper.hpp"
#include "common/q4_exact_ref.hpp"

#include "common/cuda_test_helper.hpp"

using namespace nnops;

namespace {

/// The descriptor query as the one-element vector the call sites index.
std::vector<TensorDesc> matmul_out_desc(const MatMulAttributes& attrs,
                                      std::span<const TensorDesc> d)
{
    TensorDesc o;
    if (!is_ok(matmul_output_desc(attrs, d, o))) {
        return {};
    }
    return {o};
}

/// The fixed-arity call with an optional trailing bias.
Status matmul_run(const MatMulAttributes& attrs, TensorView& out,
                std::span<const TensorView> in, const ComputeContext& ctx = {})
{
    return matmul(attrs, out, in[0], in[1], in.size() > 2 ? in[2] : TensorView{}, ctx);
}

}  // namespace


namespace {

// Most tables below run the same case for f32 and f16; these convert at the
// edges so the body stays type-generic.
template <typename T>
T cast_to(float v) {
    if constexpr (std::is_same_v<T, float>) { return v; }
    else { return backend::cpu::float_to_half(v); }
}

template <typename T>
float cast_from(T v) {
    if constexpr (std::is_same_v<T, float>) { return v; }
    else { return backend::cpu::half_to_float(v); }
}

/// Scope-pin the CPU SME route: off forces the generic tiled engine, on restores
/// the hardware verdict. A no-op on a build or CPU without the SME kernels,
/// where the route declines either way.
struct SmePin {
    explicit SmePin(bool on)
        : previous(detail::disable_sme.load(std::memory_order_relaxed))
    {
        detail::disable_sme.store(on ? 0 : 1, std::memory_order_relaxed);
    }
    ~SmePin() { detail::disable_sme.store(previous, std::memory_order_relaxed); }
    SmePin(const SmePin&) = delete;
    SmePin& operator=(const SmePin&) = delete;
    int previous;
};

}  // namespace

namespace nnops::backend::cpu::reference {
void matmul_ref(const MatMulAttributes& attrs,
                TensorView& output,
                std::span<const TensorView> inputs,
                const ComputeContext& ctx);
void matmul_dq_ref(const MatMulAttributes& attrs,
                   TensorView& output,
                   std::span<const TensorView> inputs,
                   const ComputeContext& ctx);
}

using nnops::test::kF16AccumTol;
using nnops::test::kBF16AccumTol;

NNOPS_TEST(matmul_basic_2d) {
    // A: [2, 3], B: [3, 2]  →  C: [2, 2]
    const int64_t ashape[] = {2, 3};
    const int64_t bshape[] = {3, 2};

    // A = [[1, 2, 3], [4, 5, 6]]
    float a_data[6] = {1, 2, 3, 4, 5, 6};
    // B = [[1, 0], [0, 1], [1, 1]]
    float b_data[6] = {1, 0, 0, 1, 1, 1};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    NNOPS_EXPECT_EQ(nelem, int64_t(4));
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    float* c = out_buf.data();
    // Row 0: dot({1,2,3}, B[:,0])=4, dot({1,2,3}, B[:,1])=5
    NNOPS_EXPECT_NEAR(c[0], 4.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[1], 5.0f, 1e-6f);
    // Row 1: dot({4,5,6}, B[:,0])=10, dot({4,5,6}, B[:,1])=11
    NNOPS_EXPECT_NEAR(c[2], 10.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[3], 11.0f, 1e-6f);
}

NNOPS_TEST(matmul_transpose_a) {
    // A phys [3, 2] → logical A^T [2, 3]; B: [3, 2]; C: [2, 2]
    const int64_t ashape[] = {3, 2};
    const int64_t bshape[] = {3, 2};

    // Physical A = [[1, 2], [3, 4], [5, 6]] → logical A^T = [[1, 3, 5], [2, 4, 6]]
    float a_data[6] = {1, 2, 3, 4, 5, 6};
    // B = [[1, 0], [0, 1], [1, 1]]
    float b_data[6] = {1, 0, 0, 1, 1, 1};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};
    attrs.transpose_a = true;

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));  // M = a.shape[1] = 2
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(2));  // N = b.shape[1] = 2
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    float* c = out_buf.data();
    // Logical A^T = [[1,3,5],[2,4,6]]
    // Row 0: dot({1,3,5}, {1,0,1}) = 6, dot({1,3,5}, {0,1,1}) = 8
    NNOPS_EXPECT_NEAR(c[0], 6.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[1], 8.0f, 1e-6f);
    // Row 1: dot({2,4,6}, {1,0,1}) = 8, dot({2,4,6}, {0,1,1}) = 10
    NNOPS_EXPECT_NEAR(c[2], 8.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[3], 10.0f, 1e-6f);
}

NNOPS_TEST(matmul_transpose_b) {
    // A: [2, 3]; B phys: [2, 3] → logical B^T: [3, 2]; C: [2, 2]
    const int64_t ashape[] = {2, 3};
    const int64_t bshape[] = {2, 3};

    // A = [[1, 2, 3], [4, 5, 6]]
    float a_data[6] = {1, 2, 3, 4, 5, 6};
    // Physical B = [[1, 0, 0], [0, 1, 0]] → logical B^T = [[1, 0], [0, 1], [0, 0]]
    float b_data[6] = {1, 0, 0, 0, 1, 0};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};
    attrs.transpose_b = true;

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));  // M
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(2));  // N = b.shape[0] = 2
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    float* c = out_buf.data();
    // B^T logical = [[1,0],[0,1],[0,0]]
    // Row 0: dot({1,2,3}, B^T[:,0]) = 1, dot({1,2,3}, B^T[:,1]) = 2
    NNOPS_EXPECT_NEAR(c[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[1], 2.0f, 1e-6f);
    // Row 1: dot({4,5,6}, B^T[:,0]) = 4, dot({4,5,6}, B^T[:,1]) = 5
    NNOPS_EXPECT_NEAR(c[2], 4.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[3], 5.0f, 1e-6f);
}

NNOPS_TEST(matmul_transpose_both) {
    // A phys [3, 2] → A^T [2, 3]; B phys [2, 3] → B^T [3, 2]; C: [2, 2]
    const int64_t ashape[] = {3, 2};
    const int64_t bshape[] = {2, 3};

    // Physical A = [[1, 2], [3, 4], [5, 6]] → A^T = [[1, 3, 5], [2, 4, 6]]
    float a_data[6] = {1, 2, 3, 4, 5, 6};
    // Physical B = [[1, 0, 0], [0, 1, 0]] → B^T = [[1, 0], [0, 1], [0, 0]]
    float b_data[6] = {1, 0, 0, 0, 1, 0};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};
    attrs.transpose_a = true;
    attrs.transpose_b = true;

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));  // M = a.shape[1] = 2
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(2));  // N = b.shape[0] = 2
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    float* c = out_buf.data();
    // A^T = [[1,3,5],[2,4,6]], B^T = [[1,0],[0,1],[0,0]]
    // Row 0: dot({1,3,5}, {1,0,0}) = 1, dot({1,3,5}, {0,1,0}) = 3
    NNOPS_EXPECT_NEAR(c[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[1], 3.0f, 1e-6f);
    // Row 1: dot({2,4,6}, {1,0,0}) = 2, dot({2,4,6}, {0,1,0}) = 4
    NNOPS_EXPECT_NEAR(c[2], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[3], 4.0f, 1e-6f);
}

NNOPS_TEST(matmul_batch_3d) {
    // A: [2, 2, 3], B: [2, 3, 2]  →  C: [2, 2, 2]
    const int64_t ashape[] = {2, 2, 3};
    const int64_t bshape[] = {2, 3, 2};

    // Batch 0 A = [[1,2,3],[4,5,6]]; batch 1 A = [[7,8,9],[10,11,12]]
    float a_data[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

    // Batch 0 B = [[1,0],[0,1],[1,1]]; batch 1 B = [[1,0],[0,1],[0,0]]
    float b_data[12] = {1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(3));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));  // batch
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(2));  // M
    NNOPS_EXPECT_EQ(descs[0].dims[2], int64_t(2));  // N
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    NNOPS_EXPECT_EQ(nelem, int64_t(8));
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    float* c = out_buf.data();

    // Batch 0: same as basic_2d
    NNOPS_EXPECT_NEAR(c[0], 4.0f, 1e-6f);   // dot({1,2,3}, {1,0,1})
    NNOPS_EXPECT_NEAR(c[1], 5.0f, 1e-6f);   // dot({1,2,3}, {0,1,1})
    NNOPS_EXPECT_NEAR(c[2], 10.0f, 1e-6f);  // dot({4,5,6}, {1,0,1})
    NNOPS_EXPECT_NEAR(c[3], 11.0f, 1e-6f);  // dot({4,5,6}, {0,1,1})

    // Batch 1: B=[[1,0],[0,1],[0,0]], so C = upper-left 2×2 of A
    NNOPS_EXPECT_NEAR(c[4], 7.0f, 1e-6f);   // dot({7,8,9}, {1,0,0})
    NNOPS_EXPECT_NEAR(c[5], 8.0f, 1e-6f);   // dot({7,8,9}, {0,1,0})
    NNOPS_EXPECT_NEAR(c[6], 10.0f, 1e-6f);  // dot({10,11,12}, {1,0,0})
    NNOPS_EXPECT_NEAR(c[7], 11.0f, 1e-6f);  // dot({10,11,12}, {0,1,0})
}

NNOPS_TEST(matmul_broadcast_a_2d_x_3d) {
    // A: [2, 3] broadcast × B: [3, 3, 3]  →  C: [3, 2, 3]
    // (M=2, K=3 from A; N=3 from B; batch=3 from B)
    const int64_t ashape[] = {2, 3};
    const int64_t bshape[] = {3, 3, 3};

    // A = [[1, 0, 0], [0, 1, 0]]
    float a_data[6] = {1, 0, 0, 0, 1, 0};

    // B batch 0 = identity-like: [[1,0,0],[0,1,0],[0,0,1]]
    // B batch 1 = all ones:       [[1,1,1],[1,1,1],[1,1,1]]
    // B batch 2 = zeros:          [[0,0,0],[0,0,0],[0,0,0]]
    float b_data[27] = {
        1,0,0, 0,1,0, 0,0,1,   // batch 0
        1,1,1, 1,1,1, 1,1,1,   // batch 1
        0,0,0, 0,0,0, 0,0,0,   // batch 2
    };

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(3));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(3));  // batch (from B)
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(2));  // M (from A)
    NNOPS_EXPECT_EQ(descs[0].dims[2], int64_t(3));  // N (from B)
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    NNOPS_EXPECT_EQ(nelem, int64_t(18));
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    float* c = out_buf.data();

    // Batch 0: A × I = A  →  [[1,0,0],[0,1,0]]
    NNOPS_EXPECT_NEAR(c[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[1], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[2], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[3], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[4], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[5], 0.0f, 1e-6f);

    // Batch 1: A × all-ones → each row sum of A's row: [[1,1,1],[1,1,1]]
    NNOPS_EXPECT_NEAR(c[6], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[7], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[8], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[9], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[10], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[11], 1.0f, 1e-6f);

    // Batch 2: A × zeros = all zeros
    NNOPS_EXPECT_NEAR(c[12], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[13], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[14], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[15], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[16], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[17], 0.0f, 1e-6f);
}

NNOPS_TEST(matmul_broadcast_b_3d_x_2d) {
    // A: [3, 2, 3] × B: [3, 2]  →  C: [3, 2, 2]
    const int64_t ashape[] = {3, 2, 3};
    const int64_t bshape[] = {3, 2};

    // A batches: [[1,2,3],[4,5,6]]; [[1,0,0],[0,1,0]]; zeros
    float a_data[18] = {
        1,2,3, 4,5,6,
        1,0,0, 0,1,0,
        0,0,0, 0,0,0,
    };

    // B = [[1, 0], [0, 1], [1, 1]]
    float b_data[6] = {1, 0, 0, 1, 1, 1};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(3));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(3));  // batch
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(2));  // M
    NNOPS_EXPECT_EQ(descs[0].dims[2], int64_t(2));  // N
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    NNOPS_EXPECT_EQ(nelem, int64_t(12));
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    float* c = out_buf.data();

    // Batch 0: same as basic_2d
    NNOPS_EXPECT_NEAR(c[0], 4.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[1], 5.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[2], 10.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[3], 11.0f, 1e-6f);

    // Batch 1: A = [[1,0,0],[0,1,0]] against the same B → C[0,0]=1,
    // C[1,1]=1, off-diagonal 0.
    NNOPS_EXPECT_NEAR(c[4], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[5], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[6], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[7], 1.0f, 1e-6f);

    // Batch 2: A = zeros → C = zeros
    NNOPS_EXPECT_NEAR(c[8], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[9], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[10], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[11], 0.0f, 1e-6f);
}

NNOPS_TEST(matmul_broadcast_multi_dim) {
    // A: [2,1,3,4] → batch [2,1,3], M=3, K=4
    // B: [1,4,4,2] → batch [1,4,4], K=4, N=2 → broadcast batch [2,4,3]
    // C: [2,4,3,2]
    const int64_t ashape[] = {2, 1, 3, 4};
    const int64_t bshape[] = {1, 4, 4, 2};

    // A[0,0] is a 3x4 one-hot (diagonal); A[1,0] has a single 1 at (0,3).
    // Total elements: 2*1*3*4 = 24.
    std::vector<float> a_data(24, 0.0f);
    a_data[0] = 1.0f;                       // A[0,0,0,0]
    a_data[5] = 1.0f;                       // A[0,0,1,1]
    a_data[10] = 1.0f;                      // A[0,0,2,2]
    a_data[15] = 1.0f;                      // A[1,0,0,3]

    // B[0,0] = I rows 0-1; B[0,1] has 1s at (2,0) and (3,1); B[0,2] = 0;
    // B[0,3] = all ones. Total elements: 1*4*4*2 = 32.
    std::vector<float> b_data(32, 0.0f);
    // B[0,0,:,:]: row 0=[1,0], row 1=[0,1]
    b_data[0] = 1.0f; b_data[3] = 1.0f;
    // B[0,1,:,:]: row 2=[1,0], row 3=[0,1]
    b_data[8+4+0] = 1.0f;   // B[0,1,2,0] = 1
    b_data[8+6+1] = 1.0f;   // B[0,1,3,1] = 1
    // B[0,3,:,:]: all ones
    for (int i = 0; i < 8; ++i) {
        b_data[24 + i] = 1.0f;
    }

    TensorView a(ashape, DataType::f32, a_data.data());
    TensorView b(bshape, DataType::f32, b_data.data());

    MatMulAttributes attrs{};

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(4));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));   // batch dim 0
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(4));   // batch dim 1
    NNOPS_EXPECT_EQ(descs[0].dims[2], int64_t(3));   // M
    NNOPS_EXPECT_EQ(descs[0].dims[3], int64_t(2));   // N
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    NNOPS_EXPECT_EQ(nelem, int64_t(2 * 4 * 3 * 2));
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    float* c = out_buf.data();

    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_TRUE(!std::isnan(c[i]));
        NNOPS_EXPECT_TRUE(!std::isinf(c[i]));
    }

    // C[0,0] = A[0,0] × B[0,0]: both diagonal, so C[0,0] = I and the rest 0.
    int64_t s0 = 0;  // offset for b0=0, b1=0: 0*4*3*2 + 0*3*2 = 0
    NNOPS_EXPECT_NEAR(c[s0 + 0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[s0 + 1], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[s0 + 2], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[s0 + 3], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[s0 + 4], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[s0 + 5], 0.0f, 1e-6f);

    // C[0,1] = A[0,0] × B[0,1]: B's 1 at (2,0) meets A's row 2 → C[2,0] = 1.
    int64_t s1 = 1 * 3 * 2;  // b0=0, b1=1: offset = 1 * (M*N)
    NNOPS_EXPECT_NEAR(c[s1 + 4], 1.0f, 1e-6f);   // C[0,1,2,0] = 1
    NNOPS_EXPECT_NEAR(c[s1 + 5], 0.0f, 1e-6f);   // C[0,1,2,1] = 0

    // B[0,3] is all ones and A[0,0] has one 1 per row, so C[0,3] is all 1.
    int64_t s3 = 3 * 3 * 2;  // b0=0, b1=3
    for (int j = 0; j < 6; ++j) {
        NNOPS_EXPECT_NEAR(c[s3 + j], 1.0f, 1e-6f);
    }

    // A[1,0]'s single 1 is at (0,3), which B[0,0] has no column for → 0.
    int64_t s10 = 1 * 4 * 3 * 2 + 0 * 3 * 2;  // b0=1, b1=0
    NNOPS_EXPECT_NEAR(c[s10 + 0], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[s10 + 1], 0.0f, 1e-6f);

    // A[1,0] · B[0,1]: the 1s line up at column 3 → C[1,1,0,1] = 1.
    int64_t s11 = 1 * 4 * 3 * 2 + 1 * 3 * 2;  // b0=1, b1=1
    NNOPS_EXPECT_NEAR(c[s11 + 1], 1.0f, 1e-6f);

    // B[0,3] all ones: C[1,3,0,:] = {1,1}, rows 1-2 zero (A rows 1,2 are 0).
    int64_t s13 = 1 * 4 * 3 * 2 + 3 * 3 * 2;  // b0=1, b1=3
    NNOPS_EXPECT_NEAR(c[s13 + 0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[s13 + 1], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[s13 + 2], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[s13 + 3], 0.0f, 1e-6f);
}

NNOPS_TEST(matmul_beta_add_to_output) {
    // A: [2, 3], B: [3, 2]  →  C: [2, 2]
    const int64_t ashape[] = {2, 3};
    const int64_t bshape[] = {3, 2};

    float a_data[6] = {1, 2, 3, 4, 5, 6};
    float b_data[6] = {1, 0, 0, 1, 1, 1};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};
    attrs.beta = 0.5f;

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    std::vector<float> out_buf(nelem);
    // Pre-fill C_old with 10.0
    for (auto& v : out_buf) {
        v = 10.0f;
    }
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    float* c = out_buf.data();
    // C_new = A×B + 0.5 * C_old
    // Row 0: A×B = (4,5), +0.5*10 = (4+5, 5+5) = (9, 10)
    NNOPS_EXPECT_NEAR(c[0], 9.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[1], 10.0f, 1e-6f);
    // Row 1: A×B = (10,11), +0.5*10 = (10+5, 11+5) = (15, 16)
    NNOPS_EXPECT_NEAR(c[2], 15.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[3], 16.0f, 1e-6f);
}

NNOPS_TEST(matmul_beta_zero_overwrite) {
    // A: [2, 3], B: [3, 2]  →  C: [2, 2]
    const int64_t ashape[] = {2, 3};
    const int64_t bshape[] = {3, 2};

    float a_data[6] = {1, 2, 3, 4, 5, 6};
    float b_data[6] = {1, 0, 0, 1, 1, 1};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};  // beta = 0.0 (default)

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    std::vector<float> out_buf(nelem);
    // garbage: beta=0 must ignore it
    for (auto& v : out_buf) {
        v = 999.0f;
    }
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    float* c = out_buf.data();
    // C = A×B + 0*999 = A×B (same as basic_2d)
    NNOPS_EXPECT_NEAR(c[0], 4.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[1], 5.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[2], 10.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[3], 11.0f, 1e-6f);
}

NNOPS_TEST(matmul_epilogue_relu) {
    // A: [2, 3], B: [3, 2]  →  C: [2, 2]
    // B answers both signs so Relu has work to do.
    const int64_t ashape[] = {2, 3};
    const int64_t bshape[] = {3, 2};

    // A = [[1, 2, 3], [-4, -5, -6]]
    float a_data[6] = {1, 2, 3, -4, -5, -6};
    // B = [[1, -1], [1, -1], [1, -1]]
    float b_data[6] = {1, -1, 1, -1, 1, -1};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};
    attrs.epilogue.type = EpilogueActivateType::Relu;

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    float* c = out_buf.data();
    // A×B = [[6,-6],[-15,15]] (row sums over ±1 columns), then Relu.
    NNOPS_EXPECT_NEAR(c[0], 6.0f, 1e-6f);    // relu(6) = 6
    NNOPS_EXPECT_NEAR(c[1], 0.0f, 1e-6f);    // relu(-6) = 0
    NNOPS_EXPECT_NEAR(c[2], 0.0f, 1e-6f);    // relu(-15) = 0
    NNOPS_EXPECT_NEAR(c[3], 15.0f, 1e-6f);   // relu(15) = 15
}

NNOPS_TEST(matmul_epilogue_gelu_exact) {
    // The exact (erf) GELU rides the fp write-back for an f32 and an f16
    // destination. The expected values are the scalar formula on the same
    // products; the f16 case computes them from the f16-rounded operands, so
    // only the destination's storage rounding remains.
    const int64_t ashape[] = {3, 5};
    const int64_t bshape[] = {5, 4};
    auto [av, a] = test::make_random_tensor({3, 5}, -2.0f, 2.0f, 1201);
    auto [bv, b] = test::make_random_tensor({5, 4}, -2.0f, 2.0f, 1202);

    MatMulAttributes attrs{};
    attrs.epilogue.type = EpilogueActivateType::GeluExact;

    const auto expected_for = [](const std::vector<float>& av_in,
                                 const std::vector<float>& bv_in) {
        std::vector<float> expected(12);
        for (int m = 0; m < 3; ++m) {
            for (int n = 0; n < 4; ++n) {
                float x = 0.0f;
                for (int k = 0; k < 5; ++k) {
                    x += av_in[static_cast<size_t>(m * 5 + k)] *
                         bv_in[static_cast<size_t>(k * 4 + n)];
                }
                expected[static_cast<size_t>(m * 4 + n)] =
                    0.5f * x * (1.0f + std::erf(x * 0.7071067811865476f));
            }
        }
        return expected;
    };

    {
        const std::vector<float> expected = expected_for(av, bv);
        const TensorDesc arr[] = {a.desc(), b.desc()};
        auto descs = matmul_out_desc(attrs, arr);
        NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
        std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
        auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
        const TensorView ins[] = {a, b};
        matmul_run(attrs, output, ins);
        for (size_t i = 0; i < out_buf.size(); ++i) {
            NNOPS_EXPECT_NEAR(out_buf[i], expected[i], 1e-5f);
        }
    }
    {
        auto a_f16 = test::f32_to_f16(av);
        auto b_f16 = test::f32_to_f16(bv);
        std::vector<float> av_h(a_f16.size());
        std::vector<float> bv_h(b_f16.size());
        for (size_t i = 0; i < a_f16.size(); ++i) {
            av_h[i] = nnops::backend::cpu::half_to_float(a_f16[i]);
        }
        for (size_t i = 0; i < b_f16.size(); ++i) {
            bv_h[i] = nnops::backend::cpu::half_to_float(b_f16[i]);
        }
        const std::vector<float> expected = expected_for(av_h, bv_h);

        TensorView af(ashape, DataType::f16, a_f16.data());
        TensorView bf(bshape, DataType::f16, b_f16.data());
        const TensorDesc arr[] = {af.desc(), bf.desc()};
        auto descs = matmul_out_desc(attrs, arr);
        NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);
        std::vector<nnops::backend::cpu::half> out_buf(
            static_cast<size_t>(descs[0].numel()));
        auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
        const TensorView ins[] = {af, bf};
        matmul_run(attrs, output, ins);
        for (size_t i = 0; i < out_buf.size(); ++i) {
            const float got =
                nnops::backend::cpu::half_to_float(out_buf[i]);
            NNOPS_EXPECT_NEAR(got, expected[i], 1e-2f);
        }
    }
}

NNOPS_TEST(matmul_epilogue_clip_composes) {
    // The clip bounds are the other half of the epilogue contract:
    // activate(clamp(x, min_clip, max_clip)). The pure-clamp fold composes with
    // them instead of writing the activation's own bounds over them —
    // clamp(clamp(x, 0.5, 2), 0, 6) is clamp(x, 0.5, 2), where replacing them
    // would have yielded clamp(x, 0, 6).
    const int64_t ashape[] = {2, 3};
    const int64_t bshape[] = {3, 2};
    float a_data[6] = {1, 2, 3, -4, -5, -6};
    float b_data[6] = {1, -1, 1, -1, 1, -1};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};
    attrs.epilogue.type = EpilogueActivateType::Relu6;
    attrs.epilogue.min_clip = 0.5f;
    attrs.epilogue.max_clip = 2.0f;

    const TensorDesc arr[] = {a.desc(), b.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    // A×B = [[6,-6],[-15,15]], then clamp(0.5, 2) and Relu6 (a no-op inside it).
    float* c = out_buf.data();
    NNOPS_EXPECT_NEAR(c[0], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[1], 0.5f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[2], 0.5f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[3], 2.0f, 1e-6f);
}

/// The QDQ round trip sits between the accumulator and the clip
/// (`qdq -> clamp -> activation`, include/nnops/core/epilogue.hpp). The CPU
/// route used to clip the accumulator in the MMA store and again in the
/// in-place epilogue, which is `clamp(qdq(clamp(x)))` -- a different value
/// wherever the round trip is not idempotent on the clip boundary. 100.5 with
/// scale 3 and a 100 clip: pre-clipped it quantizes 100/3 to 33 and lands on
/// 99, the contract order quantizes 33.5 to 34 and clips 102 to 100.
NNOPS_TEST(matmul_epilogue_qdq_clip_order) {
    const int64_t ashape[] = {1, 2};
    const int64_t bshape[] = {2, 2};
    float a_data[2] = {1.0f, 1.0f};
    float b_data[4] = {50.25f, -50.25f, 50.25f, -50.25f};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};
    attrs.epilogue.qdq_scale = 3.0f;
    attrs.epilogue.qdq_zero_point = 0;
    attrs.epilogue.qdq_min = -128;
    attrs.epilogue.qdq_max = 127;
    attrs.epilogue.min_clip = -100.0f;
    attrs.epilogue.max_clip = 100.0f;

    const TensorDesc arr[] = {a.desc(), b.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    // A x B = [100.5, -100.5]: the round trip first, then the clip.
    float* c = out_buf.data();
    NNOPS_EXPECT_NEAR(c[0], 100.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[1], -100.0f, 1e-6f);

    // A plain Relu under a round trip is the in-place pass too: it used to be
    // folded into the store bounds, which cannot express the round trip, so
    // the QDQ stage was dropped. qdq(100.5) = 102, relu keeps it.
    MatMulAttributes relu{};
    relu.epilogue.type = EpilogueActivateType::Relu;
    relu.epilogue.qdq_scale = 3.0f;
    relu.epilogue.qdq_min = 0;
    relu.epilogue.qdq_max = 255;
    auto relu_desc = matmul_out_desc(relu, arr);
    std::vector<float> relu_buf(static_cast<size_t>(relu_desc[0].numel()));
    auto relu_out = nnops::test::make_channel_first(relu_desc[0], relu_buf.data());
    matmul_run(relu, relu_out, ins);
    // qdq(100.5) = 102; qdq(-100.5) quantizes below the u8 zero point and reads
    // back 0, which Relu keeps.
    NNOPS_EXPECT_NEAR(relu_buf[0], 102.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(relu_buf[1], 0.0f, 1e-6f);
}

/// The QDQ epilogue has the same order as QuantizeLinear: round the quotient,
/// then add the zero point. Folding the zero point into the fma rounds
/// `x/scale + zp`; with a large zp the f32 sum loses the fraction. The value is
/// the MobileNetV3 SE case — 0.05834212 / 0.007778957 = 7.4999924, so the code
/// is 131 and the round trip reads back (131 - 124) * scale. The fma form
/// rounds 131.5 to even and produced 132 (one extra quantization step).
NNOPS_TEST(matmul_epilogue_qdq_rounds_before_zero_point) {
    constexpr float kScale = 0.007778957f;
    constexpr float kX = 0.05834212f;

    // The scalar stage first, then the same value through a MatMul epilogue
    // wide enough to reach the vector pass.
    nnops::Epilogue ep{};
    ep.qdq_scale = kScale;
    ep.qdq_zero_point = 124;
    ep.qdq_min = 0;
    ep.qdq_max = 255;
    const float expected = (131.0f - 124.0f) * kScale;
    NNOPS_EXPECT_NEAR(nnops::apply_epilogue(ep, kX), expected, 1e-7f);

    const int64_t ashape[] = {1, 1};
    const int64_t bshape[] = {1, 8};
    float a_data[1] = {1.0f};
    float b_data[8] = {kX, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};
    attrs.epilogue = ep;
    const TensorDesc arr[] = {a.desc(), b.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_buf[0], expected, 1e-7f);
    for (size_t i = 1; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_NEAR(out_buf[i], 0.0f, 1e-7f);
    }
}

NNOPS_TEST(matmul_epilogue_relu_with_beta) {
    // A: [1, 2], B: [2, 2]  →  C: [1, 2]
    const int64_t ashape[] = {1, 2};
    const int64_t bshape[] = {2, 2};

    // A = [[1, -2]]
    float a_data[2] = {1, -2};
    // B = [[3, -4], [5, -6]]
    float b_data[4] = {3, -4, 5, -6};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};
    attrs.beta = 0.5f;
    attrs.epilogue.type = EpilogueActivateType::Relu;

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    std::vector<float> out_buf(nelem);
    // Pre-fill C_old with 10.0
    for (auto& v : out_buf) {
        v = 10.0f;
    }
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    float* c = out_buf.data();
    // A×B = [[-7,8]]; +0.5·10 → [[-2,13]] → relu → [[0,13]].
    NNOPS_EXPECT_NEAR(c[0], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[1], 13.0f, 1e-6f);
}

// ============================================================
// Bias — the optional third input
// ============================================================

namespace {

QuantParams bias_per_tensor(float scale, int32_t zp) {
    QuantParams qp;
    qp.granularity = QuantGranularity::PerTensor;
    qp.scale = scale;
    qp.zero_point = zp;
    return qp;
}

TensorView quant_view(const int64_t* shape, int64_t rank, DataType dt, void* data,
                      const QuantParams& qp) {
    return TensorView(std::span<const int64_t>(shape, static_cast<size_t>(rank)),
                      dt, data, TensorLayout::Dense, qp);
}

/// Run MatMul and matmul_ref on the same f32 operands; @p initial seeds C for beta.
void expect_matches_ref(const MatMulAttributes& attrs,
                        const std::vector<TensorView>& ins,
                        std::span<const float> initial = {},
                        float tol = 1e-4f)
{
    std::vector<TensorDesc> descs;
    descs.reserve(ins.size());
    for (const auto& t : ins) { descs.push_back(t.desc()); }

    const auto odescs = matmul_out_desc(attrs, descs);
    const TensorDesc& od = odescs[0];
    NNOPS_EXPECT_EQ(od.dtype, DataType::f32);

    std::vector<float> got(static_cast<size_t>(od.numel()), 0.0f);
    std::vector<float> want(got.size(), 0.0f);
    if (!initial.empty()) {
        std::copy(initial.begin(), initial.end(), got.begin());
        std::copy(initial.begin(), initial.end(), want.begin());
    }

    TensorView og = nnops::test::make_channel_first(od, got.data());
    TensorView ow = nnops::test::make_channel_first(od, want.data());

    matmul_run(attrs, og, ins);
    nnops::backend::cpu::reference::matmul_ref(attrs, ow, ins, {});

    for (size_t i = 0; i < got.size(); ++i) {
        NNOPS_EXPECT_NEAR(got[i], want[i], tol * std::max(1.0f, std::abs(want[i])));
    }
}

}  // anonymous namespace

NNOPS_TEST(matmul_bias_basic_2d) {
    // A = [[1,2,3],[4,5,6]], B = [[1,0],[0,1],[1,1]]  →  A×B = [[4,5],[10,11]]
    // bias = [10,-20] adds down the columns: [[14,-15],[20,-9]].
    const int64_t ashape[] = {2, 3};
    const int64_t bshape[] = {3, 2};
    const int64_t bias_shape[] = {2};

    float a_data[6] = {1, 2, 3, 4, 5, 6};
    float b_data[6] = {1, 0, 0, 1, 1, 1};
    float bias_data[2] = {10, -20};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);
    TensorView bias(bias_shape, DataType::f32, bias_data);

    MatMulAttributes attrs{};

    const TensorDesc arr[] = {a.desc(), b.desc(), bias.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b, bias};
    matmul_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_buf[0], 14.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[1], -15.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[2], 20.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[3], -9.0f, 1e-6f);
}

NNOPS_TEST(matmul_bias_precedes_activation) {
    // relu(6-10)=0, relu(-6+10)=4, relu(-15-10)=0, relu(15+10)=25.
    // Adding the bias after Relu would give [[-4,10],[-10,25]] — the 4 pins the order.
    const int64_t ashape[] = {2, 3};
    const int64_t bshape[] = {3, 2};
    const int64_t bias_shape[] = {2};

    float a_data[6] = {1, 2, 3, -4, -5, -6};
    float b_data[6] = {1, -1, 1, -1, 1, -1};
    float bias_data[2] = {-10, 10};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);
    TensorView bias(bias_shape, DataType::f32, bias_data);

    MatMulAttributes attrs{};
    attrs.epilogue.type = EpilogueActivateType::Relu;

    const TensorDesc arr[] = {a.desc(), b.desc(), bias.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b, bias};
    matmul_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_buf[0], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[1], 4.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[2], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[3], 25.0f, 1e-6f);
}

NNOPS_TEST(matmul_bias_with_beta) {
    // Small route: A = [[1,-2]], B = [[3,-4],[5,-6]]  →  [[-7,8]].
    // +bias [1,-1] = [-6,7], +0.5×C_old(10) = [-1,12].
    const int64_t ashape[] = {1, 2};
    const int64_t bshape[] = {2, 2};
    const int64_t bias_shape[] = {2};

    float a_data[2] = {1, -2};
    float b_data[4] = {3, -4, 5, -6};
    float bias_data[2] = {1, -1};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);
    TensorView bias(bias_shape, DataType::f32, bias_data);

    MatMulAttributes attrs{};
    attrs.beta = 0.5f;

    const TensorDesc arr[] = {a.desc(), b.desc(), bias.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 10.0f);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b, bias};
    matmul_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_buf[0], -1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[1], 12.0f, 1e-6f);
}

NNOPS_TEST(matmul_bias_tiled_with_beta) {
    // Tiled shape, random bias, beta = 1.5 over a seeded C — the accumulate-into-C path.
    auto [av, a] = test::make_random_tensor({37, 65}, -1.0f, 1.0f, 910);
    auto [bv, b] = test::make_random_tensor({65, 41}, -1.0f, 1.0f, 911);
    auto [zbv, bias] = test::make_random_tensor({41}, -0.5f, 0.5f, 912);

    MatMulAttributes attrs{};
    attrs.beta = 1.5f;
    std::vector<float> initial(37 * 41, 0.25f);
    expect_matches_ref(attrs, {a, b, bias}, initial);
}

NNOPS_TEST(matmul_bias_transpose_b) {
    // [M, K] × [N, K] (transpose_b, the Linear weight layout), biased over N.
    auto [av, a] = test::make_random_tensor({23, 71}, -1.0f, 1.0f, 920);
    auto [bvt, bt] = test::make_random_tensor({19, 71}, -1.0f, 1.0f, 921);
    auto [zbv, bias] = test::make_random_tensor({19}, -0.5f, 0.5f, 922);

    MatMulAttributes attrs{};
    attrs.transpose_b = true;
    expect_matches_ref(attrs, {a, bt, bias});
}

NNOPS_TEST(matmul_bias_batched_broadcast) {
    // C[2,3,5] from 3D A × 2D B: the bias broadcasts over batch and M too.
    {
        auto [av, a] = test::make_random_tensor({2, 3, 8}, -1.0f, 1.0f, 930);
        auto [bv, b] = test::make_random_tensor({8, 5}, -1.0f, 1.0f, 931);
        auto [zbv, bias] = test::make_random_tensor({5}, -0.5f, 0.5f, 932);
        expect_matches_ref(MatMulAttributes{}, {a, b, bias});
    }
    {
        // Both batched with a broadcast batch dim: [2,1,M,K] × [2,K,N].
        auto [av, a] = test::make_random_tensor({2, 1, 4, 9}, -1.0f, 1.0f, 933);
        auto [bv, b] = test::make_random_tensor({2, 9, 7}, -1.0f, 1.0f, 934);
        auto [zbv, bias] = test::make_random_tensor({7}, -0.5f, 0.5f, 935);
        expect_matches_ref(MatMulAttributes{}, {a, b, bias});
    }
}

NNOPS_TEST(matmul_bias_small_and_gemv_routes) {
    // M=1 decode, a single output column, and a K off the pack width.
    {
        auto [av, a] = test::make_random_tensor({1, 17}, -1.0f, 1.0f, 940);
        auto [bv, b] = test::make_random_tensor({17, 13}, -1.0f, 1.0f, 941);
        auto [zbv, bias] = test::make_random_tensor({13}, -0.5f, 0.5f, 942);
        expect_matches_ref(MatMulAttributes{}, {a, b, bias});
    }
    {
        auto [av, a] = test::make_random_tensor({3, 23}, -1.0f, 1.0f, 943);
        auto [bv, b] = test::make_random_tensor({23, 1}, -1.0f, 1.0f, 944);
        auto [zbv, bias] = test::make_random_tensor({1}, -0.5f, 0.5f, 945);
        expect_matches_ref(MatMulAttributes{}, {a, b, bias});
    }
    {
        // The streaming GEMV route (M <= 4, above the naive MAC threshold);
        // beta and alpha ride the same accumulator prime as the bias.
        auto [av, a] = test::make_random_tensor({2, 128}, -1.0f, 1.0f, 946);
        auto [bv, b] = test::make_random_tensor({128, 256}, -1.0f, 1.0f, 947);
        auto [zbv, bias] = test::make_random_tensor({256}, -0.5f, 0.5f, 948);
        expect_matches_ref(MatMulAttributes{}, {a, b, bias});

        MatMulAttributes attrs{};
        attrs.alpha = 1.5f;
        attrs.beta = 0.5f;
        const std::vector<float> initial(2 * 256, 0.25f);
        expect_matches_ref(attrs, {a, b, bias}, initial);
    }
}

NNOPS_TEST(matmul_bias_f16) {
    // f16 operands and bias against the f32 reference on the same values.
    auto [a32, _] = test::make_random_tensor({12, 40}, -1.0f, 1.0f, 950);
    auto [b32, __] = test::make_random_tensor({40, 9}, -1.0f, 1.0f, 951);
    auto [z32, ___] = test::make_random_tensor({9}, -0.5f, 0.5f, 952);
    auto a_f16 = test::f32_to_f16(a32);
    auto b_f16 = test::f32_to_f16(b32);
    auto bias_f16 = test::f32_to_f16(z32);

    const int64_t a_shape[] = {12, 40};
    const int64_t b_shape[] = {40, 9};
    const int64_t bias_shape[] = {9};
    TensorView a(a_shape, DataType::f16, a_f16.data());
    TensorView b(b_shape, DataType::f16, b_f16.data());
    TensorView bias(bias_shape, DataType::f16, bias_f16.data());

    MatMulAttributes attrs{};

    const TensorDesc arr[] = {a.desc(), b.desc(), bias.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);

    std::vector<nnops::backend::cpu::half> out_buf(
        static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b, bias};
    matmul_run(attrs, output, ins);

    TensorView a32v(a_shape, DataType::f32, a32.data());
    TensorView b32v(b_shape, DataType::f32, b32.data());
    TensorView z32v(bias_shape, DataType::f32, z32.data());
    const TensorDesc ref_arr[] = {a32v.desc(), b32v.desc(), z32v.desc()};
    auto ref_descs = matmul_out_desc(attrs, ref_arr);
    std::vector<float> ref_buf(static_cast<size_t>(ref_descs[0].numel()));
    auto ref_out = nnops::test::make_channel_first(ref_descs[0], ref_buf.data());
    const TensorView ref_ins[] = {a32v, b32v, z32v};
    nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ref_ins, {});

    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[i]), ref_buf[i], kF16AccumTol);
    }
}

NNOPS_TEST(matmul_bias_int8_dequant) {
    // s8 × s8 → f32, bias on the dequantized accumulate before Relu:
    //   acc·(0.5·0.25) = [[0.125,0.25],[0.375,0.5]], +[1,-1],
    //   relu → [[1.125,0],[1.375,0]]
    const int64_t ashape[] = {2, 2};
    const int64_t bshape[] = {2, 2};
    const int64_t bias_shape[] = {2};

    int8_t a_data[4] = {1, 2, 3, 4};
    int8_t b_data[4] = {1, 0, 0, 1};
    float bias_data[2] = {1.0f, -1.0f};

    TensorView a = quant_view(ashape, 2, DataType::s8, a_data,
                              bias_per_tensor(0.5f, 0));
    TensorView b = quant_view(bshape, 2, DataType::s8, b_data,
                              bias_per_tensor(0.25f, 0));
    TensorView bias(bias_shape, DataType::f32, bias_data);

    MatMulAttributes attrs{};
    attrs.output_dtype = DataType::f32;
    attrs.epilogue.type = EpilogueActivateType::Relu;

    const TensorDesc arr[] = {a.desc(), b.desc(), bias.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b, bias};
    matmul_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_buf[0], 1.125f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[1], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[2], 1.375f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[3], 0.0f, 1e-6f);
}

NNOPS_TEST(matmul_bias_fp_activation_dq) {
    // fp A (per-token) × s8 B (per-channel) on the dequantizing route;
    // matmul_dq_ref carries the same bias-then-activation order.
    const int64_t M = 6, K = 32, N = 13;
    auto [av, a_f32] = test::make_random_tensor({M, K}, -2.0f, 2.0f, 960);

    std::vector<float> a_s(static_cast<size_t>(M));
    std::vector<int32_t> a_zp(static_cast<size_t>(M));
    for (int64_t m = 0; m < M; ++m) {
        a_s[static_cast<size_t>(m)] = 0.02f + 0.005f * static_cast<float>(m);
        a_zp[static_cast<size_t>(m)] = static_cast<int32_t>(m) - 3;
    }

    std::vector<int8_t> bv(static_cast<size_t>(K * N));
    nnops::test::XorShift128 rng(961);
    for (auto& v : bv) {
        v = static_cast<int8_t>(static_cast<int32_t>(rng.next_u64() % 255) - 127);
    }
    std::vector<float> b_s(static_cast<size_t>(N));
    std::vector<int32_t> b_zp(static_cast<size_t>(N));
    for (int64_t n = 0; n < N; ++n) {
        b_s[static_cast<size_t>(n)] = 0.004f + 0.004f * static_cast<float>(n % 8) / 7.0f;
        b_zp[static_cast<size_t>(n)] = static_cast<int32_t>(n % 5) - 2;
    }

    QuantParams qa;
    qa.granularity = QuantGranularity::PerToken;
    qa.scale_data = a_s.data();
    qa.zero_point_data = a_zp.data();
    qa.num_scales = M;

    QuantParams qb;
    qb.granularity = QuantGranularity::PerChannel;
    qb.scale_data = b_s.data();
    qb.zero_point_data = b_zp.data();
    qb.num_scales = N;

    const int64_t ashape[] = {M, K};
    const int64_t bshape[] = {K, N};
    const int64_t bias_shape[] = {N};
    TensorView a = quant_view(ashape, 2, DataType::f32, av.data(), qa);
    TensorView b = quant_view(bshape, 2, DataType::s8, bv.data(), qb);
    auto [zv, bias] = test::make_random_tensor({N}, -0.5f, 0.5f, 962);

    MatMulAttributes attrs{};

    const TensorDesc arr[] = {a.desc(), b.desc(), bias.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);

    std::vector<float> got(static_cast<size_t>(descs[0].numel()));
    std::vector<float> want(got.size());
    auto og = nnops::test::make_channel_first(descs[0], got.data());
    auto ow = nnops::test::make_channel_first(descs[0], want.data());

    const TensorView ins[] = {a, b, bias};
    matmul_run(attrs, og, ins);
    nnops::backend::cpu::reference::matmul_dq_ref(attrs, ow, ins, {});

    for (size_t i = 0; i < got.size(); ++i) {
        NNOPS_EXPECT_NEAR(got[i], want[i], 1e-6f * std::max(1.0f, std::abs(want[i])));
    }
}

NNOPS_TEST(matmul_bias_clip_bounds) {
    // C = clamp(A×B + bias): [[4,5],[10,11]] + [10,-20] = [[14,-15],[20,-9]]
    // → [[14,-15],[15,-9]]. A biased call runs neutral kernels, so this pins
    // that the post-pass still applies the caller's bounds.
    const int64_t ashape[] = {2, 3};
    const int64_t bshape[] = {3, 2};
    const int64_t bias_shape[] = {2};

    float a_data[6] = {1, 2, 3, 4, 5, 6};
    float b_data[6] = {1, 0, 0, 1, 1, 1};
    float bias_data[2] = {10, -20};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);
    TensorView bias(bias_shape, DataType::f32, bias_data);

    MatMulAttributes attrs{};
    attrs.epilogue.min_clip = -15.0f;
    attrs.epilogue.max_clip = 15.0f;

    const TensorDesc arr[] = {a.desc(), b.desc(), bias.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b, bias};
    matmul_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_buf[0], 14.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[1], -15.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[2], 15.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[3], -9.0f, 1e-6f);
}

NNOPS_TEST(matmul_bias_relu6) {
    // Bias then Relu6, both ends hit: [[14,-15],[20,-9]] → [[6,0],[6,0]].
    const int64_t ashape[] = {2, 3};
    const int64_t bshape[] = {3, 2};
    const int64_t bias_shape[] = {2};

    float a_data[6] = {1, 2, 3, 4, 5, 6};
    float b_data[6] = {1, 0, 0, 1, 1, 1};
    float bias_data[2] = {10, -20};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);
    TensorView bias(bias_shape, DataType::f32, bias_data);

    MatMulAttributes attrs{};
    attrs.epilogue.type = EpilogueActivateType::Relu6;

    const TensorDesc arr[] = {a.desc(), b.desc(), bias.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b, bias};
    matmul_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_buf[0], 6.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[1], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[2], 6.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[3], 0.0f, 1e-6f);
}

NNOPS_TEST(matmul_bias_transpose_a) {
    // Same product as matmul_bias_basic_2d with A stored [K, M] (transposed-A pack).
    const int64_t ashape[] = {3, 2};
    const int64_t bshape[] = {3, 2};
    const int64_t bias_shape[] = {2};

    float a_data[6] = {1, 4, 2, 5, 3, 6};
    float b_data[6] = {1, 0, 0, 1, 1, 1};
    float bias_data[2] = {10, -20};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);
    TensorView bias(bias_shape, DataType::f32, bias_data);

    MatMulAttributes attrs{};
    attrs.transpose_a = true;

    const TensorDesc arr[] = {a.desc(), b.desc(), bias.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(2));
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b, bias};
    matmul_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_buf[0], 14.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[1], -15.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[2], 20.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[3], -9.0f, 1e-6f);
}

NNOPS_TEST(matmul_bias_int8_dequant_clip) {
    // dequantize → bias → clamp → activate:
    //   acc·(0.5·0.25) = [[0.125,0.25],[0.375,0.5]], +[1,-1],
    //   clamp -1..1 then relu → [[1,0],[1,0]]
    const int64_t ashape[] = {2, 2};
    const int64_t bshape[] = {2, 2};
    const int64_t bias_shape[] = {2};

    int8_t a_data[4] = {1, 2, 3, 4};
    int8_t b_data[4] = {1, 0, 0, 1};
    float bias_data[2] = {1.0f, -1.0f};

    TensorView a = quant_view(ashape, 2, DataType::s8, a_data,
                              bias_per_tensor(0.5f, 0));
    TensorView b = quant_view(bshape, 2, DataType::s8, b_data,
                              bias_per_tensor(0.25f, 0));
    TensorView bias(bias_shape, DataType::f32, bias_data);

    MatMulAttributes attrs{};
    attrs.output_dtype = DataType::f32;
    attrs.epilogue.type = EpilogueActivateType::Relu;
    attrs.epilogue.min_clip = -1.0f;
    attrs.epilogue.max_clip = 1.0f;

    const TensorDesc arr[] = {a.desc(), b.desc(), bias.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    std::vector<float> got(static_cast<size_t>(descs[0].numel()));
    auto og = nnops::test::make_channel_first(descs[0], got.data());

    // matmul_dq_ref only backs the fp-A route, so these hand-computed values are the spec.
    const TensorView ins[] = {a, b, bias};
    matmul_run(attrs, og, ins);

    NNOPS_EXPECT_NEAR(got[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(got[1], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(got[2], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(got[3], 0.0f, 1e-6f);
}

// ============================================================
// alpha: C = epilogue(alpha·(A×B) + bias + beta·C_old)
// ============================================================

NNOPS_TEST(matmul_alpha_fp_routes) {
    // One case per routing decision (packed MMA tile NN/NT/TT, small-M, GEMV);
    // alpha ∉ {0, 1} on every one.
    struct Case {
        int64_t M, N, K;
        bool ta, tb;
        float alpha, beta;
    };
    const Case cases[] = {
        {64, 48, 96, false, false, 2.0f, 0.0f},   // packed, NN
        {64, 48, 96, false, true,  -0.5f, 0.0f},  // packed, NT
        {13, 21, 300, true, true,  1.5f, 0.5f},   // packed, TT, multi-k-block
        {8, 37, 40, false, false,  3.0f, 0.0f},   // small-M / packed boundary
        {2, 33, 70, false, true,  -2.0f, 1.0f},   // small-M
        {1, 64, 40, false, false,  0.25f, 0.0f},  // GEMV, M=1
        {3, 64, 40, false, true,   4.0f, -1.0f},  // GEMV, transposed B
    };

    uint64_t seed = 7100;
    for (const Case& c : cases) {
        int64_t a_shape[2];
        int64_t b_shape[2];
        if (c.ta) { a_shape[0] = c.K; a_shape[1] = c.M; }
        else      { a_shape[0] = c.M; a_shape[1] = c.K; }
        if (c.tb) { b_shape[0] = c.N; b_shape[1] = c.K; }
        else      { b_shape[0] = c.K; b_shape[1] = c.N; }

        auto [a_vec, a] = test::make_random_tensor(
            std::span<const int64_t>(a_shape, 2), -2.0f, 2.0f, seed++);
        auto [b_vec, b] = test::make_random_tensor(
            std::span<const int64_t>(b_shape, 2), -2.0f, 2.0f, seed++);

        MatMulAttributes attrs{};
        attrs.transpose_a = c.ta;
        attrs.transpose_b = c.tb;
        attrs.alpha = c.alpha;
        attrs.beta = c.beta;

        const TensorDesc arr[] = {a.desc(), b.desc()};
        auto descs = matmul_out_desc(attrs, arr);
        NNOPS_EXPECT_EQ(descs[0].dims[0], c.M);
        NNOPS_EXPECT_EQ(descs[0].dims[1], c.N);

        std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
        auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
        // beta ∉ {0}: give the accumulate real prior data.
        for (size_t i = 0; i < out_buf.size(); ++i) {
            out_buf[i] = 0.25f * static_cast<float>(i % 7) - 0.5f;
        }

        const TensorView ins[] = {a, b};
        matmul_run(attrs, output, ins);

        std::vector<float> ref_buf(out_buf.size());
        auto ref_out = nnops::test::make_channel_first(descs[0], ref_buf.data());
        for (size_t i = 0; i < ref_buf.size(); ++i) {
            ref_buf[i] = 0.25f * static_cast<float>(i % 7) - 0.5f;
        }
        nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ins, {});

        NNOPS_EXPECT_TRUE(test::allclose(output, ref_out, 1e-4f, 1e-5f));
    }
}

NNOPS_TEST(matmul_alpha_scales_product_only) {
    // A×B = [[4,5],[10,11]], alpha = 2 → [[8,10],[20,22]], +bias [10,-20]
    // → [[18,-10],[30,2]], +C_old [[1,2],[3,4]] → [[19,-8],[33,6]].
    // Neither the bias nor C_old is scaled.
    const int64_t ashape[] = {2, 3};
    const int64_t bshape[] = {3, 2};
    const int64_t bias_shape[] = {2};

    float a_data[6] = {1, 2, 3, 4, 5, 6};
    float b_data[6] = {1, 0, 0, 1, 1, 1};
    float bias_data[2] = {10, -20};
    float c_init[4] = {1, 2, 3, 4};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);
    TensorView bias(bias_shape, DataType::f32, bias_data);

    MatMulAttributes attrs{};
    attrs.alpha = 2.0f;
    attrs.beta = 1.0f;

    const TensorDesc arr[] = {a.desc(), b.desc(), bias.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    std::copy(std::begin(c_init), std::end(c_init), out_buf.begin());
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b, bias};
    matmul_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_buf[0], 19.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[1], -8.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[2], 33.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[3], 6.0f, 1e-6f);
}

NNOPS_TEST(matmul_alpha_before_activation) {
    // The clamp/activation sees alpha·(A×B) + bias: [[18,-10],[30,2]] →
    // clamp -15..15 → relu → [[15,0],[15,2]].
    const int64_t ashape[] = {2, 3};
    const int64_t bshape[] = {3, 2};
    const int64_t bias_shape[] = {2};

    float a_data[6] = {1, 2, 3, 4, 5, 6};
    float b_data[6] = {1, 0, 0, 1, 1, 1};
    float bias_data[2] = {10, -20};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);
    TensorView bias(bias_shape, DataType::f32, bias_data);

    MatMulAttributes attrs{};
    attrs.alpha = 2.0f;
    attrs.epilogue.type = EpilogueActivateType::Relu;
    attrs.epilogue.min_clip = -15.0f;
    attrs.epilogue.max_clip = 15.0f;

    const TensorDesc arr[] = {a.desc(), b.desc(), bias.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b, bias};
    matmul_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_buf[0], 15.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[1], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[2], 15.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[3], 2.0f, 1e-6f);
}

NNOPS_TEST(matmul_alpha_f16) {
    // f16 operands, alpha folded into the f16 RHS pack.
    auto [a32, _] = test::make_random_tensor({12, 40}, -1.0f, 1.0f, 960);
    auto [b32, __] = test::make_random_tensor({40, 9}, -1.0f, 1.0f, 961);
    auto a_f16 = test::f32_to_f16(a32);
    auto b_f16 = test::f32_to_f16(b32);

    const int64_t a_shape[] = {12, 40};
    const int64_t b_shape[] = {40, 9};
    TensorView a(a_shape, DataType::f16, a_f16.data());
    TensorView b(b_shape, DataType::f16, b_f16.data());

    MatMulAttributes attrs{};
    attrs.alpha = 2.5f;

    const TensorDesc arr[] = {a.desc(), b.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);

    std::vector<nnops::backend::cpu::half> out_buf(
        static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    TensorView a32v(a_shape, DataType::f32, a32.data());
    TensorView b32v(b_shape, DataType::f32, b32.data());
    const TensorDesc ref_arr[] = {a32v.desc(), b32v.desc()};
    auto ref_descs = matmul_out_desc(attrs, ref_arr);
    std::vector<float> ref_buf(static_cast<size_t>(ref_descs[0].numel()));
    auto ref_out = nnops::test::make_channel_first(ref_descs[0], ref_buf.data());
    const TensorView ref_ins[] = {a32v, b32v};
    nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ref_ins, {});

    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[i]), ref_buf[i], kF16AccumTol);
    }
}

NNOPS_TEST(matmul_alpha_ignored_on_integer_route) {
    // alpha is a floating-point scale; the int8 accumulator has none of its own.
    const int64_t ashape[] = {2, 2};
    const int64_t bshape[] = {2, 2};

    int8_t a_data[4] = {1, 2, 3, 4};
    int8_t b_data[4] = {1, 0, 0, 1};

    TensorView a = quant_view(ashape, 2, DataType::s8, a_data, bias_per_tensor(0.5f, 0));
    TensorView b = quant_view(bshape, 2, DataType::s8, b_data, bias_per_tensor(0.25f, 0));

    auto run = [&](float alpha, std::vector<float>& out) {
        MatMulAttributes attrs{};
        attrs.output_dtype = DataType::f32;
        attrs.alpha = alpha;
        const TensorDesc arr[] = {a.desc(), b.desc()};
        auto descs = matmul_out_desc(attrs, arr);
        out.assign(static_cast<size_t>(descs[0].numel()), 0.0f);
        auto output = nnops::test::make_channel_first(descs[0], out.data());
        const TensorView ins[] = {a, b};
        matmul_run(attrs, output, ins);
    };

    std::vector<float> plain, scaled;
    run(1.0f, plain);
    run(2.0f, scaled);
    for (size_t i = 0; i < plain.size(); ++i) {
        NNOPS_EXPECT_NEAR(scaled[i], plain[i], 1e-6f);
    }

    // Sanity: the unscaled result really is the product × (0.5·0.25) = 0.125.
    NNOPS_EXPECT_NEAR(plain[0], 0.125f, 1e-6f);
    NNOPS_EXPECT_NEAR(plain[3], 0.5f, 1e-6f);
}

NNOPS_TEST(matmul_1x1_dot) {
    // A: [1, 4], B: [4, 1]  →  C: [1, 1]
    const int64_t ashape[] = {1, 4};
    const int64_t bshape[] = {4, 1};

    float a_data[4] = {1, 2, 3, 4};
    float b_data[4] = {5, 6, 7, 8};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(1));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(1));
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    // dot({1,2,3,4}, {5,6,7,8}) = 5+12+21+32 = 70
    NNOPS_EXPECT_NEAR(out_buf[0], 70.0f, 1e-6f);
}

NNOPS_TEST(matmul_square) {
    // A: [3, 3], B: [3, 3]  →  C: [3, 3]
    const int64_t ashape[] = {3, 3};
    const int64_t bshape[] = {3, 3};

    // A = identity
    float a_data[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    // B = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    float b_data[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};

    TensorView a(ashape, DataType::f32, a_data);
    TensorView b(bshape, DataType::f32, b_data);

    MatMulAttributes attrs{};

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(3));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(3));
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    float* c = out_buf.data();
    // I × B = B
    NNOPS_EXPECT_NEAR(c[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[1], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[2], 3.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[3], 4.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[4], 5.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[5], 6.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[6], 7.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[7], 8.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(c[8], 9.0f, 1e-6f);
}

NNOPS_TEST(matmul_random) {
    auto [a_vec, a] = test::make_random_tensor({8, 16});
    auto [b_vec, b] = test::make_random_tensor({16, 32});

    MatMulAttributes attrs{};

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(8));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(32));
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    NNOPS_EXPECT_EQ(nelem, int64_t(8 * 32));
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_TRUE(!std::isnan(out_buf[i]));
        NNOPS_EXPECT_TRUE(!std::isinf(out_buf[i]));
    }
}

NNOPS_TEST(matmul_random_batch) {
    auto [a_vec, a] = test::make_random_tensor({4, 8, 16});
    auto [b_vec, b] = test::make_random_tensor({4, 16, 32});

    MatMulAttributes attrs{};

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(3));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(4));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(8));
    NNOPS_EXPECT_EQ(descs[0].dims[2], int64_t(32));
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    NNOPS_EXPECT_EQ(nelem, int64_t(4 * 8 * 32));
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_TRUE(!std::isnan(out_buf[i]));
        NNOPS_EXPECT_TRUE(!std::isinf(out_buf[i]));
    }
}

NNOPS_TEST(matmul_random_transpose_a) {
    auto [a_vec, a] = test::make_random_tensor({16, 8});   // phys [K, M]
    auto [b_vec, b] = test::make_random_tensor({16, 32});  // [K, N]

    MatMulAttributes attrs{};
    attrs.transpose_a = true;

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(8));   // M
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(32));  // N
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_TRUE(!std::isnan(out_buf[i]));
        NNOPS_EXPECT_TRUE(!std::isinf(out_buf[i]));
    }
}

NNOPS_TEST(matmul_random_transpose_b) {
    auto [a_vec, a] = test::make_random_tensor({8, 16});   // [M, K]
    auto [b_vec, b] = test::make_random_tensor({32, 16});  // phys [N, K]

    MatMulAttributes attrs{};
    attrs.transpose_b = true;

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(8));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(32));  // N = b.shape[0]
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    int64_t nelem = descs[0].numel();
    std::vector<float> out_buf(nelem);
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins);

    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_TRUE(!std::isnan(out_buf[i]));
        NNOPS_EXPECT_TRUE(!std::isinf(out_buf[i]));
    }
}

// ============================================================
// Fused path — SIMD pack + MMA kernels
// ============================================================
// packed A on the kernel stack, packed B in pooled scratch; compute() takes a null workspace.

NNOPS_TEST(matmul_packed_transpose_both_workspace) {
    auto [a_vec, a] = test::make_random_tensor({13, 21});   // phys [K, M] (transpose_a)
    auto [b_vec, b] = test::make_random_tensor({29, 13});   // phys [N, K] (transpose_b)

    MatMulAttributes attrs{};
    attrs.transpose_a = true;
    attrs.transpose_b = true;

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    // M = A.shape[1] (21), N = B.shape[0] (29)
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(21));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(29));

    std::vector<float> out_buf(descs[0].numel());
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins, {});

    std::vector<float> ref_buf(descs[0].numel());
    auto ref_out = nnops::test::make_channel_first(descs[0], ref_buf.data());
    nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ins, {});

    NNOPS_EXPECT_TRUE(test::allclose(output, ref_out, 1e-4f, 1e-5f));
}

NNOPS_TEST(matmul_packed_multiple_kblocks) {
    // K = 300 spans several 128-wide k-blocks (KC_CAP_F32): multi-k-block
    // accumulation and the last-k epilogue/clamp in the packed path.
    auto [a_vec, a] = test::make_random_tensor({6, 300});    // [M, K]
    auto [b_vec, b] = test::make_random_tensor({9, 300});    // phys [N, K]

    MatMulAttributes attrs{};
    attrs.transpose_b = true;

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(6));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(9));

    std::vector<float> out_buf(descs[0].numel());
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins, {});

    std::vector<float> ref_buf(descs[0].numel());
    auto ref_out = nnops::test::make_channel_first(descs[0], ref_buf.data());
    nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ins, {});

    NNOPS_EXPECT_TRUE(test::allclose(output, ref_out, 1e-3f, 1e-4f));
}

NNOPS_TEST(matmul_packed_beta_relu_workspace) {
    // Beta + Relu in the packed path: C = relu(A×B + beta×C_old).
    auto [a_vec, a] = test::make_random_tensor({64, 64});  // [M, K]
    auto [b_vec, b] = test::make_random_tensor({32, 64});  // phys [N, K]

    MatMulAttributes attrs{};
    attrs.transpose_b = true;
    attrs.beta = 0.5f;
    attrs.epilogue.type = EpilogueActivateType::Relu;

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);

    std::vector<float> out_buf(descs[0].numel());
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    // Seed C with old values so beta scaling is observable.
    std::vector<float> ref_buf(descs[0].numel());
    auto ref_out = nnops::test::make_channel_first(descs[0], ref_buf.data());
    for (size_t i = 0; i < out_buf.size(); ++i) {
        out_buf[i] = static_cast<float>(i) * 0.25f;
        ref_buf[i] = out_buf[i];
    }

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins, {});
    nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ins, {});

    NNOPS_EXPECT_TRUE(test::allclose(output, ref_out, 1e-4f, 1e-5f));
}

NNOPS_TEST(matmul_packed_batched_workspace) {
    // Batched (rank 3) transpose_b through the packed path.
    auto [a_vec, a] = test::make_random_tensor({2, 16, 16});   // [B, M, K]
    auto [b_vec, b] = test::make_random_tensor({2, 16, 16});   // phys [B, N, K]

    MatMulAttributes attrs{};
    attrs.transpose_b = true;

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(3));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(16));
    NNOPS_EXPECT_EQ(descs[0].dims[2], int64_t(16));

    std::vector<float> out_buf(descs[0].numel());
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins, {});

    std::vector<float> ref_buf(descs[0].numel());
    auto ref_out = nnops::test::make_channel_first(descs[0], ref_buf.data());
    nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ins, {});

    NNOPS_EXPECT_TRUE(test::allclose(output, ref_out, 1e-4f, 1e-5f));
}

NNOPS_TEST(matmul_packed_f16_workspace) {
    // f16 transpose_a through the fused path, against the f32 reference.
    auto [a_f32, _] = test::make_random_tensor({7, 6}, -1.0f, 1.0f, 777);  // phys [K, M]
    auto [b_f32, __] = test::make_random_tensor({7, 5}, -1.0f, 1.0f, 888);  // [K, N]
    auto a_f16 = test::f32_to_f16(a_f32);
    auto b_f16 = test::f32_to_f16(b_f32);

    const int64_t a_shape[] = {7, 6};
    const int64_t b_shape[] = {7, 5};
    TensorView a(a_shape, DataType::f16, a_f16.data());
    TensorView b(b_shape, DataType::f16, b_f16.data());

    MatMulAttributes attrs{};
    attrs.transpose_a = true;

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);

    std::vector<nnops::backend::cpu::half> out_buf(descs[0].numel());
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins, {});

    const int64_t a32_shape[] = {7, 6};
    const int64_t b32_shape[] = {7, 5};
    TensorView a32(a32_shape, DataType::f32, a_f32.data());
    TensorView b32(b32_shape, DataType::f32, b_f32.data());
    const TensorDesc ref_arr[] = {a32.desc(), b32.desc()};
    auto ref_descs = matmul_out_desc(attrs, ref_arr);
    std::vector<float> ref_buf(ref_descs[0].numel());
    auto ref_out = nnops::test::make_channel_first(ref_descs[0], ref_buf.data());
    const TensorView ref_ins[] = {a32, b32};
    nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ref_ins, {});

    for (int64_t i = 0; i < descs[0].numel(); ++i) {
        float v = simd::s_load(&out_buf[static_cast<size_t>(i)]);
        NNOPS_EXPECT_NEAR(v, ref_buf[static_cast<size_t>(i)], kF16AccumTol);
    }
}

NNOPS_TEST(matmul_f16_deep_k_accumulation) {
    namespace cpu = nnops::backend::cpu;

    // aarch64's f16 kernel accumulates in f16, so kc bounds how many products
    // round into the accumulator before the C read-modify-write; this shape
    // settles on kc = 128 (KC_CAP_F16). Pin the deep-K worst case.
    const int64_t M = 64, K = 4096, N = 64;
    auto [a_f32, _]  = test::make_random_tensor({M, K}, -1.0f, 1.0f, 4242);
    auto [b_f32, __] = test::make_random_tensor({K, N}, -1.0f, 1.0f, 4243);
    auto a_f16 = test::f32_to_f16(a_f32);
    auto b_f16 = test::f32_to_f16(b_f32);

    const int64_t a_shape[] = {M, K};
    const int64_t b_shape[] = {K, N};
    TensorView a(a_shape, DataType::f16, a_f16.data());
    TensorView b(b_shape, DataType::f16, b_f16.data());

    MatMulAttributes attrs{};
    const TensorDesc arr[] = {a.desc(), b.desc()};
    auto descs = matmul_out_desc(attrs, arr);

    // Pin the kc this shape gets; if the rule moves it, the test still checks correctness.
    const auto plan = cpu::get_matmul_plan(attrs, a.desc(), b.desc(), 1);

    std::vector<cpu::half> out_buf(descs[0].numel());
    auto output = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins, {});

    const int64_t a32_shape[] = {M, K};
    const int64_t b32_shape[] = {K, N};
    TensorView a32(a32_shape, DataType::f32, a_f32.data());
    TensorView b32(b32_shape, DataType::f32, b_f32.data());
    const TensorDesc ref_arr[] = {a32.desc(), b32.desc()};
    auto ref_descs = matmul_out_desc(attrs, ref_arr);
    std::vector<float> ref_buf(ref_descs[0].numel());
    auto ref_out = test::make_channel_first(ref_descs[0], ref_buf.data());
    const TensorView ref_ins[] = {a32, b32};
    cpu::reference::matmul_ref(attrs, ref_out, ref_ins, {});

    float worst = 0.0f, maxref = 0.0f;
    for (int64_t i = 0; i < descs[0].numel(); ++i) {
        const float v = simd::s_load(&out_buf[static_cast<size_t>(i)]);
        const float r = ref_buf[static_cast<size_t>(i)];
        worst = std::max(worst, std::fabs(v - r));
        maxref = std::max(maxref, std::fabs(r));
    }
    NNOPS_EXPECT_EQ(plan.kc, int64_t{128});

    // max |ref| is ~80 from a 4096-long reduction, so the absolute kF16AccumTol
    // of the small-GEMM f16 tests does not apply; bound relative instead.
    // Measured: 0.23% at kc = 128 (0.29% at kc = 256, which the rule no longer
    // reaches); ~2x headroom, so it catches a broken accumulation, not drift.
    NNOPS_EXPECT_TRUE(worst <= 0.005f * maxref);
}

NNOPS_TEST(matmul_f16_transpose_b_packed) {
    // f16 transpose_b through the packed path (B into the pooled panel
    // scratch). N = 25 = 16 + 9 (x86 zero-pads the tail, aarch64 splits 8 + 1)
    // and K = 13 = 8 + 5 exercise the panel and k tails.
    auto [a_f32, _]  = test::make_random_tensor({7, 13},  -1.0f, 1.0f, 901);  // [M, K]
    auto [b_f32, __] = test::make_random_tensor({25, 13}, -1.0f, 1.0f, 902);  // phys [N, K]
    auto a_f16 = test::f32_to_f16(a_f32);
    auto b_f16 = test::f32_to_f16(b_f32);

    const int64_t a_shape[] = {7, 13};
    const int64_t b_shape[] = {25, 13};
    TensorView a(a_shape, DataType::f16, a_f16.data());
    TensorView b(b_shape, DataType::f16, b_f16.data());

    MatMulAttributes attrs{};
    attrs.transpose_b = true;

    const TensorDesc arr[] = {a.desc(), b.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(25));

    std::vector<nnops::backend::cpu::half> out_buf(descs[0].numel());
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins, {});

    const int64_t a32_shape[] = {7, 13};
    const int64_t b32_shape[] = {25, 13};
    TensorView a32(a32_shape, DataType::f32, a_f32.data());
    TensorView b32(b32_shape, DataType::f32, b_f32.data());
    const TensorDesc ref_arr[] = {a32.desc(), b32.desc()};
    auto ref_descs = matmul_out_desc(attrs, ref_arr);
    std::vector<float> ref_buf(ref_descs[0].numel());
    auto ref_out = nnops::test::make_channel_first(ref_descs[0], ref_buf.data());
    const TensorView ref_ins[] = {a32, b32};
    nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ref_ins, {});

    for (int64_t i = 0; i < descs[0].numel(); ++i) {
        float v = simd::s_load(&out_buf[static_cast<size_t>(i)]);
        NNOPS_EXPECT_NEAR(v, ref_buf[static_cast<size_t>(i)], kF16AccumTol);
    }
}

// ============================================================
// Pack-decision + threading helpers
// ============================================================

// Explicit row pitch; padding lanes stay 0 so a stray read corrupts the comparison.
static std::pair<std::vector<float>, TensorView>
make_padded_f32(int64_t rows, int64_t cols, int64_t pitch_elems, uint64_t seed) {
    std::vector<float> buf(static_cast<size_t>(rows * pitch_elems), 0.0f);
    nnops::test::XorShift128 rng(seed);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            buf[static_cast<size_t>(r * pitch_elems + c)] = rng.next_float(-1.0f, 1.0f);
        }
    }
    const int64_t shape[] = {rows, cols};
    TensorView tv(shape, DataType::f32, buf.data(),
                  pitch_elems * static_cast<int64_t>(sizeof(float)));
    return {std::move(buf), tv};
}

// Minimal fixed-size claim-per-item pool exposing a CpuBackend for injection
// into ComputeContext.
using nnops::test::SimplePool;

// ============================================================
// Wide-stride pack decision
// ============================================================

NNOPS_TEST(matmul_padded_b_stride_pack_b_workspace) {
    // Wide row stride on non-transposed B: pack_b triggers (M > mc re-reads B,
    // ldb > 1024 is page-scattered); the pooled scratch is sized for all of N.
    const int64_t M = 256, K = 128, N = 2048;
    auto [a_vec, a] = test::make_random_tensor({M, K}, -1.0f, 1.0f, 101);
    auto [b_vec, b] = make_padded_f32(K, N, /*pitch_elems=*/4096, 202);

    NNOPS_EXPECT_EQ(b.desc().row_stride_elems, 4096);

    MatMulAttributes attrs{};

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);

    std::vector<float> out_buf(descs[0].numel());
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins, {});

    std::vector<float> ref_buf(descs[0].numel());
    auto ref_out = nnops::test::make_channel_first(descs[0], ref_buf.data());
    nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ins, {});

    NNOPS_EXPECT_TRUE(test::allclose(output, ref_out, 1e-3f, 1e-4f));
}

NNOPS_TEST(matmul_padded_b_stride_f16_workspace) {
    // f16 variant: B is padded to a 4096-element (8 KB) row pitch, so the B
    // pack reads rows two pages apart. B is packed on every tiled route, so
    // this is the packer's pitch handling rather than a stride-gated branch.
    const int64_t M = 256, K = 256, N = 1024;
    const int64_t pitch_elems = 4096;

    auto [a_f32, _] = test::make_random_tensor({M, K}, -1.0f, 1.0f, 303);
    auto [b_f32, __] = make_padded_f32(K, N, pitch_elems, 404);
    auto a_f16 = test::f32_to_f16(a_f32);
    auto b_f16 = test::f32_to_f16(b_f32);

    const int64_t a_shape[] = {M, K};
    const int64_t b_shape[] = {K, N};
    TensorView a(a_shape, DataType::f16, a_f16.data());
    TensorView b(b_shape, DataType::f16, b_f16.data(),
                 pitch_elems * static_cast<int64_t>(sizeof(nnops::backend::cpu::half)));

    NNOPS_EXPECT_EQ(b.desc().row_stride_elems, pitch_elems);

    MatMulAttributes attrs{};
    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);

    std::vector<nnops::backend::cpu::half> out_buf(descs[0].numel());
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins, {});

    const int64_t a32_shape[] = {M, K};
    const int64_t b32_shape[] = {K, N};
    TensorView a32(a32_shape, DataType::f32, a_f32.data());
    TensorView b32(b32_shape, DataType::f32, b_f32.data(),
                   pitch_elems * static_cast<int64_t>(sizeof(float)));
    const TensorDesc ref_arr[] = {a32.desc(), b32.desc()};
    auto ref_descs = matmul_out_desc(attrs, ref_arr);
    std::vector<float> ref_buf(ref_descs[0].numel());
    auto ref_out = nnops::test::make_channel_first(ref_descs[0], ref_buf.data());
    const TensorView ref_ins[] = {a32, b32};
    nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ref_ins, {});

    for (int64_t i = 0; i < descs[0].numel(); ++i) {
        float v = simd::s_load(&out_buf[static_cast<size_t>(i)]);
        NNOPS_EXPECT_NEAR(v, ref_buf[static_cast<size_t>(i)], kF16AccumTol);
    }
}

NNOPS_TEST(matmul_padded_a_stride_correctness) {
    // Wide row stride on A on the direct-A route: K = 512 is under
    // PACK_A_K_THRESHOLD, so the MMA reads A at the caller's pitch rather than
    // from a packed panel; the reference reads the same padded source.
    const int64_t M = 512, K = 512, N = 512;
    auto [a_vec, a] = make_padded_f32(M, K, /*pitch_elems=*/2048, 707);
    auto [b_vec, b] = test::make_random_tensor({K, N}, -1.0f, 1.0f, 808);

    NNOPS_EXPECT_EQ(a.desc().row_stride_elems, 2048);

    MatMulAttributes attrs{};

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);

    std::vector<float> out_buf(descs[0].numel());
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins, {});

    std::vector<float> ref_buf(descs[0].numel());
    auto ref_out = nnops::test::make_channel_first(descs[0], ref_buf.data());
    nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ins, {});

    NNOPS_EXPECT_TRUE(test::allclose(output, ref_out, 1e-3f, 1e-4f));
}

NNOPS_TEST(matmul_f32_nn_direct_tile_remainders) {
    // A compact non-transposed A stays on the unpacked-A (pack_a=0) route,
    // which decomposes M by MR_F32 ({6,4,1} on x86, {8,4,1} on aarch64). M walks
    // those boundaries, K the 4-wide unroll and the 128 k-block, N the panel
    // tail widths, each tile against the reference.
    const int64_t Ms[] = {1, 5, 6, 7, 8, 13, 143, 144, 145};
    const int64_t Ks[] = {1, 3, 4, 7, 128, 129};
    const int64_t Ns[] = {1, 13, 17};

    for (int64_t M : Ms) {
        for (int64_t K : Ks) {
            for (int64_t N : Ns) {
                auto [a_vec, a] = test::make_random_tensor({M, K});
                auto [b_vec, b] = test::make_random_tensor({K, N});

                MatMulAttributes attrs{};

                // Pin the route: direct only while K <= PACK_A_K_THRESHOLD; else
                // the test silently covers the packed kernels instead.
                const auto plan = nnops::backend::cpu::get_matmul_plan(
                    attrs, a.desc(), b.desc(), 1);
                if (plan.pack_a) {
                    throw std::runtime_error(
                        "matmul_f32_nn_direct_tile_remainders: expected pack_a=0 at M="
                        + std::to_string(M) + " K=" + std::to_string(K));
                }

                const TensorDesc arr[] = {a.desc(), b.desc()};
                auto descs = matmul_out_desc(attrs, arr);

                std::vector<float> out_buf(descs[0].numel());
                auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
                const TensorView ins[] = {a, b};
                matmul_run(attrs, output, ins, {});

                std::vector<float> ref_buf(descs[0].numel());
                auto ref_out = nnops::test::make_channel_first(descs[0], ref_buf.data());
                nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ins, {});

                if (!test::allclose(output, ref_out, 1e-4f, 1e-5f)) {
                    throw std::runtime_error(
                        "matmul_f32_nn_direct_tile_remainders: mismatch at M="
                        + std::to_string(M) + " K=" + std::to_string(K)
                        + " N=" + std::to_string(N));
                }
            }
        }
    }
}

NNOPS_TEST(matmul_f16_nn_direct_tile_remainders) {
    // f16 complement: a compact non-transposed A stays on the unpacked-A
    // (pack_a=0) route, which decomposes M by MR_F16 (the same table as MR_F32).
    // M walks those boundaries, K the 4-wide unroll and the 128 k-block, N the
    // NR_F16 = {16,8,1} panel widths, each tile against the f32 reference.
    const int64_t Ms[] = {1, 4, 5, 8, 9, 12, 13, 143, 144, 145};
    const int64_t Ks[] = {1, 3, 4, 5, 128, 129};
    const int64_t Ns[] = {1, 17, 25};  // 16+1 and 16+8+1

    for (int64_t M : Ms) {
        for (int64_t K : Ks) {
            for (int64_t N : Ns) {
                auto [a_f32, _] = test::make_random_tensor({M, K}, -1.0f, 1.0f, 909);
                auto [b_f32, __] = test::make_random_tensor({K, N}, -1.0f, 1.0f, 1010);
                auto a_f16 = test::f32_to_f16(a_f32);
                auto b_f16 = test::f32_to_f16(b_f32);

                const int64_t a_shape[] = {M, K};
                const int64_t b_shape[] = {K, N};
                TensorView a(a_shape, DataType::f16, a_f16.data());
                TensorView b(b_shape, DataType::f16, b_f16.data());

                MatMulAttributes attrs{};

                // Pin the route: direct only while K <= PACK_A_K_THRESHOLD; else
                // the test silently covers the packed kernels instead.
                const auto plan = nnops::backend::cpu::get_matmul_plan(
                    attrs, a.desc(), b.desc(), 1);
                if (plan.pack_a) {
                    throw std::runtime_error(
                        "matmul_f16_nn_direct_tile_remainders: expected pack_a=0 at M="
                        + std::to_string(M) + " K=" + std::to_string(K));
                }

                const TensorDesc arr[] = {a.desc(), b.desc()};
                auto descs = matmul_out_desc(attrs, arr);
                NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);

                std::vector<nnops::backend::cpu::half> out_buf(descs[0].numel());
                auto output = nnops::test::make_channel_first(descs[0], out_buf.data());

                const TensorView ins[] = {a, b};
                matmul_run(attrs, output, ins, {});

                const int64_t a32_shape[] = {M, K};
                const int64_t b32_shape[] = {K, N};
                TensorView a32(a32_shape, DataType::f32, a_f32.data());
                TensorView b32(b32_shape, DataType::f32, b_f32.data());
                const TensorDesc ref_arr[] = {a32.desc(), b32.desc()};
                auto ref_descs = matmul_out_desc(attrs, ref_arr);
                std::vector<float> ref_buf(ref_descs[0].numel());
                auto ref_out = nnops::test::make_channel_first(ref_descs[0], ref_buf.data());
                const TensorView ref_ins[] = {a32, b32};
                nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ref_ins, {});

                for (int64_t i = 0; i < descs[0].numel(); ++i) {
                    const float v = simd::s_load(&out_buf[static_cast<size_t>(i)]);
                    const float r = ref_buf[static_cast<size_t>(i)];
                    if (std::fabs(v - r) > kF16AccumTol) {
                        throw std::runtime_error(
                            "matmul_f16_nn_direct_tile_remainders: mismatch at M="
                            + std::to_string(M) + " K=" + std::to_string(K)
                            + " N=" + std::to_string(N) + " idx=" + std::to_string(i)
                            + " got=" + std::to_string(v) + " want=" + std::to_string(r));
                    }
                }
            }
        }
    }
}

NNOPS_TEST(matmul_int8_nn_tile_remainders) {
    // The integer route has the same M/N/K boundaries as fp, but its own pack
    // (four K per group, a 12/16-wide B panel with a k-group tail) and its own
    // M ladder. SME is pinned off so the generic route runs on an SME host too;
    // shapes below the small/GEMV gates stay there, and the rest walk the tiled
    // path. Symmetric per-tensor operands keep the expected value an exact int32
    // dot, so a tail read one group short fails by a value, not by noise.
    const SmePin sme_off(/*on=*/false);

    struct Shape {
        int64_t M, N, K;
        bool ta, tb;
    };
    const Shape shapes[] = {
        {1, 1, 1, false, false},     // the scalar/small route
        {1, 13, 4, false, false},    // one row, one k group
        {4, 17, 9, false, false},    // the GEMV rung, N past one panel
        {5, 33, 7, false, false},    // just past the one-row rung
        {8, 16, 8, false, false},    // exactly one M panel and one k group
        {9, 13, 17, false, false},   // M, N and K all on tails
        {17, 12, 129, false, false}, // M and K past their blocks
        {33, 64, 64, false, false},  // several tiles in both axes
        {33, 65, 3, false, false},   // N one past a 64-block, tiny K
        {65, 17, 65, false, false},  // several M blocks, N tails
        {64, 1, 7, false, false},    // a single output column
        {17, 16, 1, false, false},   // one k group only
        {143, 17, 4, false, false},  // lopsided, K one group
        {144, 145, 8, false, false}, // M and N on full MR/panel boundaries
        {9, 33, 17, false, true},    // B stored N×K
        {17, 12, 129, true, false},  // A stored K×M (forces the A pack)
        {33, 70, 129, true, true},   // both packed
    };

    for (size_t ci = 0; ci < std::size(shapes); ++ci) {
        const Shape& s = shapes[ci];
        const int64_t a_rows = s.ta ? s.K : s.M, a_cols = s.ta ? s.M : s.K;
        const int64_t b_rows = s.tb ? s.N : s.K, b_cols = s.tb ? s.K : s.N;
        const int64_t ashape[] = {a_rows, a_cols};
        const int64_t bshape[] = {b_rows, b_cols};

        nnops::test::XorShift128 rng(7000 + static_cast<uint64_t>(ci));
        std::vector<int8_t> av(static_cast<size_t>(a_rows * a_cols));
        std::vector<int8_t> bv(static_cast<size_t>(b_rows * b_cols));
        for (auto& e : av) { e = static_cast<int8_t>(static_cast<int>(rng.next_u64() % 255) - 127); }
        for (auto& e : bv) { e = static_cast<int8_t>(static_cast<int>(rng.next_u64() % 255) - 127); }

        TensorView a(ashape, DataType::s8, av.data(), TensorLayout::Dense,
                     bias_per_tensor(0.01f, 0));
        TensorView b(bshape, DataType::s8, bv.data(), TensorLayout::Dense,
                     bias_per_tensor(0.004f, 0));

        MatMulAttributes attrs;
        attrs.transpose_a = s.ta;
        attrs.transpose_b = s.tb;
        attrs.output_dtype = DataType::s32;

        const TensorDesc descs[] = {a.desc(), b.desc()};
        const auto od = matmul_out_desc(attrs, descs)[0];
        std::vector<int32_t> out_buf(static_cast<size_t>(od.numel()));
        TensorView out(std::span<const int64_t>(od.dims.data(),
                                                static_cast<size_t>(od.rank)),
                       DataType::s32, out_buf.data());
        const TensorView ins[] = {a, b};
        NNOPS_EXPECT_EQ(matmul_run(attrs, out, ins, {}), Status::ok);

        for (int64_t m = 0; m < s.M; ++m) {
            for (int64_t n = 0; n < s.N; ++n) {
                int64_t acc = 0;
                for (int64_t k = 0; k < s.K; ++k) {
                    const int64_t ai = s.ta ? k * a_cols + m : m * a_cols + k;
                    const int64_t bi = s.tb ? n * b_cols + k : k * b_cols + n;
                    acc += static_cast<int32_t>(av[static_cast<size_t>(ai)]) *
                           static_cast<int32_t>(bv[static_cast<size_t>(bi)]);
                }
                NNOPS_EXPECT_EQ(out_buf[static_cast<size_t>(m * s.N + n)],
                                static_cast<int32_t>(acc));
            }
        }
    }
}

// ============================================================
// Shape sweeps — every route and tail boundary on odd shapes
// ============================================================
//
// The route gates are M*N*K < GEMM_FAST_PATH_THRESHOLD (naive), M <= 4 (GEMV),
// then the tiled path, where pack_a turns on for transpose_a or K past
// PACK_A_K_THRESHOLD and the split runs on N when N > M, else M. The grids walk
// each boundary on deliberately odd shapes, under all four transposes; the flags
// at the end assert both sides of pack_a and of the split were actually reached.

NNOPS_TEST(matmul_f32_shape_sweep_matches_ref) {
    namespace cpu = nnops::backend::cpu;
    using Shape = std::array<int64_t, 3>;

    std::vector<Shape> shapes;
    const auto add = [&shapes](int64_t M, int64_t N, int64_t K) {
        shapes.push_back(Shape{M, N, K});
    };

    const int64_t mr0 = cpu::MR_F32[0];
    const int64_t mr1 = cpu::MR_F32[1];
    const int64_t nr0 = cpu::NR_F32[0];
    const int64_t nr1 = cpu::NR_F32[1];
    const int64_t kc = cpu::KC_CAP_F32;

    // The naive gate from both sides: 1023 MACs is naive, 1024 splits between
    // the one-row GEMV and the tiled path at M = 4.
    add(1, 1, 1);
    add(2, 3, 7);
    add(3, 5, 11);
    add(8, 8, 15);
    add(4, 4, 63);
    add(1, 1023, 1);
    add(4, 4, 64);
    add(1, 32, 32);
    add(8, 4, 32);

    // The GEMV gate: M = 1..4 with N and K large, one k-block past.
    add(1, 17, 33);
    add(2, 129, 257);
    add(3, 65, 1025);
    add(4, 33, 1024);
    add(1, 2049, 1);
    add(4, 257, 129);

    // M across the rung boundaries.
    for (int64_t M : {int64_t{1}, mr0 - 1, mr0, mr0 + 1, mr1 - 1, mr1, mr1 + 1,
                      mr0 + mr1, int64_t{143}, int64_t{145}}) {
        add(M, nr0 + 1, 129);
    }

    // N across the panel widths {nr0, nr1, 1}.
    for (int64_t N : {int64_t{1}, nr0 - 1, nr0, nr0 + 1, nr0 + nr1 - 1, nr0 + nr1,
                      nr0 + nr1 + 1, 2 * nr0 - 1, 2 * nr0, 2 * nr0 + 1, int64_t{127},
                      int64_t{129}}) {
        add(mr0 + 1, N, 129);
    }

    // K across the 4-wide unroll, the k-block, and the pack-A threshold.
    for (int64_t K : {int64_t{1}, int64_t{2}, int64_t{3}, int64_t{4}, int64_t{5},
                      int64_t{31}, int64_t{32}, int64_t{33}, kc - 1, kc, kc + 1,
                      2 * kc - 1, 2 * kc, 2 * kc + 1, int64_t{1023}, int64_t{1024},
                      int64_t{1025}, int64_t{1031}}) {
        add(mr0 + 1, nr0 + 1, K);
    }

    // Both split directions, and each axis carrying the parallelism.
    add(5, 257, 129);
    add(257, 5, 129);
    add(31, 32, 65);
    add(32, 31, 65);

    std::sort(shapes.begin(), shapes.end());
    shapes.erase(std::unique(shapes.begin(), shapes.end()), shapes.end());

    bool saw_pack_a = false, saw_direct_a = false;
    bool saw_split_n = false, saw_split_m = false;
    for (size_t ci = 0; ci < shapes.size(); ++ci) {
        const Shape& s = shapes[ci];
        for (int tr = 0; tr < 4; ++tr) {
            const bool ta = (tr & 1) != 0;
            const bool tb = (tr & 2) != 0;
            auto [a_vec, a] = test::make_random_tensor(
                {ta ? s[2] : s[0], ta ? s[0] : s[2]}, -1.0f, 1.0f,
                7000 + ci * 4 + static_cast<uint64_t>(tr));
            auto [b_vec, b] = test::make_random_tensor(
                {tb ? s[1] : s[2], tb ? s[2] : s[1]}, -1.0f, 1.0f,
                9000 + ci * 4 + static_cast<uint64_t>(tr));

            MatMulAttributes attrs;
            attrs.transpose_a = ta;
            attrs.transpose_b = tb;

            const auto plan = cpu::get_matmul_plan(attrs, a.desc(), b.desc(), 1);
            saw_pack_a |= plan.pack_a;
            saw_direct_a |= !plan.pack_a;
            saw_split_n |= plan.split_n;
            saw_split_m |= !plan.split_n;

            expect_matches_ref(attrs, {a, b});
        }
    }
    NNOPS_EXPECT_TRUE(saw_pack_a && saw_direct_a);
    NNOPS_EXPECT_TRUE(saw_split_n && saw_split_m);

    // Batched odd shapes: full batch, then each operand broadcast from 2-D.
    {
        auto [av, a] = test::make_random_tensor({2, 7, 129}, -1.0f, 1.0f, 501);
        auto [bv, b] = test::make_random_tensor({2, 129, 33}, -1.0f, 1.0f, 502);
        MatMulAttributes attrs;
        expect_matches_ref(attrs, {a, b});
    }
    {
        auto [av, a] = test::make_random_tensor({5, 65}, -1.0f, 1.0f, 503);
        auto [bv, b] = test::make_random_tensor({3, 65, 17}, -1.0f, 1.0f, 504);
        MatMulAttributes attrs;
        expect_matches_ref(attrs, {a, b});
    }
    {
        auto [av, a] = test::make_random_tensor({3, 7, 129}, -1.0f, 1.0f, 505);
        auto [bv, b] = test::make_random_tensor({129, 5}, -1.0f, 1.0f, 506);
        MatMulAttributes attrs;
        expect_matches_ref(attrs, {a, b});
    }

    // The epilogue seams on odd shapes: bias on the last axis, beta over a
    // pre-filled C, then clamp and activation in the kernel's order.
    for (const Shape& s : {Shape{5, 17, 129}, Shape{13, 33, 65}, Shape{1, 33, 257}}) {
        auto [a_vec, a] = test::make_random_tensor({s[0], s[2]}, -1.0f, 1.0f, 31);
        auto [b_vec, b] = test::make_random_tensor({s[2], s[1]}, -1.0f, 1.0f, 32);
        std::vector<float> bias_vec(static_cast<size_t>(s[1]));
        for (size_t i = 0; i < bias_vec.size(); ++i) {
            bias_vec[i] = static_cast<float>(i % 7) * 0.125f - 0.5f;
        }
        const int64_t bias_shape[] = {s[1]};
        TensorView bias(bias_shape, DataType::f32, bias_vec.data());

        MatMulAttributes attrs;
        attrs.beta = 0.5f;
        attrs.epilogue.type = EpilogueActivateType::Relu;
        attrs.epilogue.min_clip = -0.75f;
        attrs.epilogue.max_clip = 1.5f;

        const TensorDesc descs[] = {a.desc(), b.desc(), bias.desc()};
        const auto od = matmul_out_desc(attrs, descs)[0];
        const std::vector<float> initial(static_cast<size_t>(od.numel()), 0.25f);
        expect_matches_ref(attrs, {a, b, bias}, initial);
    }
}

NNOPS_TEST(matmul_f16_shape_sweep_matches_ref) {
    namespace cpu = nnops::backend::cpu;
    using Shape = std::array<int64_t, 3>;

    std::vector<Shape> shapes;
    const auto add = [&shapes](int64_t M, int64_t N, int64_t K) {
        shapes.push_back(Shape{M, N, K});
    };

    const int64_t mr0 = cpu::MR_F16[0];
    const int64_t mr1 = cpu::MR_F16[1];
    const int64_t nr0 = cpu::NR_F16[0];
    const int64_t kc = cpu::KC_CAP_F16;

    // Same three gates as fp32, with the f16 panel and k-block boundaries.
    add(1, 1, 1);
    add(3, 5, 11);
    add(8, 8, 15);
    add(4, 4, 64);
    add(1, 17, 33);
    add(2, 129, 257);
    add(3, 65, 1025);
    add(4, 33, 1024);

    for (int64_t M : {mr0 - 1, mr0, mr0 + 1, mr1 - 1, mr1 + 1, int64_t{143},
                      int64_t{145}}) {
        add(M, nr0 + 1, 129);
    }
    for (int64_t N : {int64_t{1}, nr0 - 1, nr0, nr0 + 1, 2 * nr0 + 1, int64_t{127},
                      int64_t{129}}) {
        add(mr0 + 1, N, 129);
    }
    for (int64_t K : {int64_t{1}, int64_t{3}, int64_t{4}, int64_t{5}, kc - 1, kc,
                      kc + 1, int64_t{513}, int64_t{1025}, int64_t{1031}}) {
        add(mr0 + 1, nr0 + 1, K);
    }
    add(5, 257, 129);
    add(257, 5, 129);

    std::sort(shapes.begin(), shapes.end());
    shapes.erase(std::unique(shapes.begin(), shapes.end()), shapes.end());

    for (size_t ci = 0; ci < shapes.size(); ++ci) {
        const Shape& s = shapes[ci];
        for (int tr = 0; tr < 4; ++tr) {
            const bool ta = (tr & 1) != 0;
            const bool tb = (tr & 2) != 0;
            const int64_t a_rows = ta ? s[2] : s[0], a_cols = ta ? s[0] : s[2];
            const int64_t b_rows = tb ? s[1] : s[2], b_cols = tb ? s[2] : s[1];
            const uint64_t seed = 12000 + ci * 4 + static_cast<uint64_t>(tr);

            auto [a_f32, _] = test::make_random_tensor(
                {a_rows, a_cols}, -1.0f, 1.0f, seed);
            auto [b_f32, __] = test::make_random_tensor(
                {b_rows, b_cols}, -1.0f, 1.0f, seed + 1);
            auto a_f16 = test::f32_to_f16(a_f32);
            auto b_f16 = test::f32_to_f16(b_f32);

            const int64_t a_shape[] = {a_rows, a_cols};
            const int64_t b_shape[] = {b_rows, b_cols};
            TensorView a(a_shape, DataType::f16, a_f16.data());
            TensorView b(b_shape, DataType::f16, b_f16.data());

            MatMulAttributes attrs;
            attrs.transpose_a = ta;
            attrs.transpose_b = tb;

            const TensorDesc descs[] = {a.desc(), b.desc()};
            const auto od = matmul_out_desc(attrs, descs)[0];
            std::vector<nnops::backend::cpu::half> out_buf(
                static_cast<size_t>(od.numel()));
            auto output = nnops::test::make_channel_first(od, out_buf.data());
            const TensorView ins[] = {a, b};
            matmul_run(attrs, output, ins, {});

            TensorView a32(a_shape, DataType::f32, a_f32.data());
            TensorView b32(b_shape, DataType::f32, b_f32.data());
            const TensorDesc ref_arr[] = {a32.desc(), b32.desc()};
            auto ref_descs = matmul_out_desc(attrs, ref_arr);
            std::vector<float> ref_buf(static_cast<size_t>(ref_descs[0].numel()));
            auto ref_out = nnops::test::make_channel_first(ref_descs[0], ref_buf.data());
            const TensorView ref_ins[] = {a32, b32};
            nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ref_ins, {});

            for (int64_t i = 0; i < od.numel(); ++i) {
                const float got = simd::s_load(&out_buf[static_cast<size_t>(i)]);
                const float want = ref_buf[static_cast<size_t>(i)];
                NNOPS_EXPECT_TRUE(std::fabs(got - want)
                                  <= kF16AccumTol + 0.005f * std::fabs(want));
            }
        }
    }
}

NNOPS_TEST(matmul_mkn_transpose_a_multik) {
    // transpose_a → pack_a (NKM order, B always packed); multi-k/multi-m exercise
    // beta@k==0, Relu clamp, the last-k epilogue.
    const int64_t K = 300, M = 256, N = 128;
    auto [a_vec, a] = test::make_random_tensor({K, M}, -1.0f, 1.0f, 505);  // phys [K, M]
    auto [b_vec, b] = test::make_random_tensor({K, N}, -1.0f, 1.0f, 606);  // [K, N]

    MatMulAttributes attrs{};
    attrs.transpose_a = true;
    attrs.beta = 0.5f;
    attrs.epilogue.type = EpilogueActivateType::Relu;

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);

    std::vector<float> out_buf(descs[0].numel(), 1.0f);  // prefill for beta
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins, {});

    std::vector<float> ref_buf(descs[0].numel(), 1.0f);
    auto ref_out = nnops::test::make_channel_first(descs[0], ref_buf.data());
    nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ins, {});

    NNOPS_EXPECT_TRUE(test::allclose(output, ref_out, 1e-3f, 1e-4f));
}

// ============================================================
// Multithreading: bit-identical to serial
// ============================================================

namespace {
struct MatmulInputs {
    std::vector<float> a_buf, b_buf;
    TensorView a, b;
};

MatmulInputs make_matmul_inputs(int64_t M, int64_t K, int64_t N,
                                bool ta, bool tb, bool pad_b, uint64_t seed)
{
    const int64_t a_rows = ta ? K : M, a_cols = ta ? M : K;
    const int64_t b_rows = tb ? N : K, b_cols = tb ? K : N;

    auto [a_buf, a] = test::make_random_tensor({a_rows, a_cols}, -1.0f, 1.0f, seed);
    std::vector<float> b_buf;
    TensorView b;
    if (pad_b) {
        const int64_t pitch = b_cols + 2048;  // wide pitch: the B pack's rows span pages
        b_buf.assign(static_cast<size_t>(b_rows * pitch), 0.0f);
        nnops::test::XorShift128 rng(seed + 1);
        for (int64_t r = 0; r < b_rows; ++r) {
            for (int64_t c = 0; c < b_cols; ++c) {
                b_buf[static_cast<size_t>(r * pitch + c)] = rng.next_float(-1.0f, 1.0f);
            }
        }
        const int64_t shape[] = {b_rows, b_cols};
        b = TensorView(shape, DataType::f32, b_buf.data(),
                       pitch * static_cast<int64_t>(sizeof(float)));
    } else {
        auto [buf, view] = test::make_random_tensor({b_rows, b_cols}, -1.0f, 1.0f, seed + 1);
        b_buf = std::move(buf);
        b = view;
    }
    return {std::move(a_buf), std::move(b_buf), a, b};
}
}  // anonymous namespace

NNOPS_TEST(matmul_threaded_matches_serial) {
    // Threading must be bit-identical: disjoint C tiles, no reduction reordered.
    const int64_t M = 200, K = 160, N = 300;

    struct Case { const char* name; bool ta; bool tb; bool pad_b; };
    const Case cases[] = {
        {"nn", false, false, false},
        {"ta", true, false, false},
        {"tb", false, true, false},
        {"tatb", true, true, false},
        {"pad_b", false, false, true},
    };

    for (const Case& c : cases) {
        for (int nthreads : {2, 4}) {
            MatmulInputs in = make_matmul_inputs(M, K, N, c.ta, c.tb, c.pad_b, 1234);

            MatMulAttributes attrs{};
            attrs.transpose_a = c.ta;
            attrs.transpose_b = c.tb;

            auto a_desc = in.a.desc();
            auto b_desc = in.b.desc();
            const TensorDesc arr[] = {a_desc, b_desc};
            auto descs = matmul_out_desc(attrs, arr);

            const TensorView ins[] = {in.a, in.b};

            std::vector<float> serial_buf(descs[0].numel());
            auto serial_out = test::make_channel_first(descs[0], serial_buf.data());
            matmul_run(attrs, serial_out, ins, {});

            SimplePool pool(nthreads);
            ComputeContext ctx;
            ctx.cpu = pool.cpu;
            std::vector<float> threaded_buf(descs[0].numel());
            auto threaded_out = test::make_channel_first(descs[0], threaded_buf.data());
            matmul_run(attrs, threaded_out, ins, ctx);

            for (int64_t i = 0; i < descs[0].numel(); ++i) {
                if (serial_buf[static_cast<size_t>(i)] != threaded_buf[static_cast<size_t>(i)]) {
                    throw std::runtime_error(
                        std::string("matmul_threaded_matches_serial: bit mismatch at ") +
                        std::to_string(i) + " (case " + c.name + ", " +
                        std::to_string(nthreads) + " threads)");
                }
            }

            std::vector<float> ref_buf(descs[0].numel());
            auto ref_out = test::make_channel_first(descs[0], ref_buf.data());
            nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ins, {});
            NNOPS_EXPECT_TRUE(test::allclose(serial_out, ref_out, 1e-3f, 1e-4f));
        }
    }
}

NNOPS_TEST(matmul_packed_a_region_holds_every_tile_height) {
    namespace cpu = nnops::backend::cpu;

    // The packed-A region must hold the panels of the per-block height the
    // dispatch picks (<= plan.mc, not plan.mc itself): the {8,4,1} decomposition
    // is not monotonic — on aarch64 143 rows need 21 panels and 144 only 18 — so
    // sizing at num_panels(plan.mc) under-counts. transpose_a forces pack_a.
    for (int64_t M : {int64_t{143}, int64_t{144}, int64_t{145}, int64_t{572},
                      int64_t{1024}, int64_t{1152}}) {
        MatmulInputs in = make_matmul_inputs(M, 128, 64, /*ta=*/true, false, false, 7);
        MatMulAttributes attrs{};
        attrs.transpose_a = true;
        const auto a_desc = in.a.desc();
        const auto b_desc = in.b.desc();

        for (int nt : {1, 2, 4}) {
            const auto plan = cpu::get_matmul_plan(attrs, a_desc, b_desc, nt);
            NNOPS_EXPECT_TRUE(plan.pack_a);

            // Worst panel count over every height the block can hand the pack,
            // at plan.ldd_a (the widest stride, since actual_kc <= plan.kc):
            // num_panels_max, not num_panels(plan.mc, ..).
            int worst = 0;
            for (int mc = 1; mc <= static_cast<int>(plan.mc); ++mc) {
                const int c = cpu::num_panels(mc, cpu::MR_F32);
                worst = (c > worst) ? c : worst;
            }
            NNOPS_EXPECT_EQ(plan.np_a, int64_t{worst});

            // Geometry from the plan's own kc; the region is 64-byte aligned so
            // the slots after it stay aligned (the pack/MMA kernels assume it).
            const int64_t ldd_a = static_cast<int64_t>(
                cpu::mma_pack_align(cpu::MR_MAX_F32 * static_cast<int>(plan.kc) * 4) / 4);
            NNOPS_EXPECT_EQ(plan.ldd_a, ldd_a);
            NNOPS_EXPECT_EQ(plan.pack_a_offset % 64, int64_t{0});
            NNOPS_EXPECT_EQ((plan.np_a * plan.ldd_a * 4) % 64, int64_t{0});
            NNOPS_EXPECT_EQ(plan.workspace_size,
                            plan.pack_a_offset
                                + plan.num_slots_a * plan.np_a * plan.ldd_a * 4);
        }
    }
}

NNOPS_TEST(matmul_panel_counts_match_their_stepwise_definitions) {
    namespace cpu = nnops::backend::cpu;

    // num_panels/num_panels_max are closed forms of the stepwise loops: "take
    // nr[s] while it fits" leaves rem % nr[s], so it is the quotient chain, and
    // the max over [1, n] sits at q = n/nr[0] or a short q-1 with a worst-case
    // remainder. Closed form is O(levels) where the scan was O(n*levels) — 2.6 us
    // at n = 1024 for {12,4,1} — and worth nothing if the recursion is wrong,
    // so pin both against the loops for every NR/MR list and every width.
    auto stepwise = [](int n, const int* nr, int levels) {
        int count = 0;
        int i = 0;
        for (int s = 0; s < levels; ++s) {
            if (nr[s] <= 0) { break; }
            for (; i + nr[s] <= n; i += nr[s]) { ++count; }
        }
        return count;
    };

    struct List { const int* nr; int levels; };
    for (const List& l : {List{cpu::MR_F32, cpu::MR_LEVELS}, List{cpu::MR_F16, cpu::MR_LEVELS},
                          List{cpu::NR_F32, 3}, List{cpu::NR_F16, 3},
                          List{cpu::MR_I8, cpu::MR_LEVELS}}) {
        for (int n = 1; n <= 8192; ++n) {
            NNOPS_EXPECT_EQ(cpu::num_panels(n, l.nr, l.levels), stepwise(n, l.nr, l.levels));
            int worst = 0;
            for (int mc = 1; mc <= n; ++mc) {
                const int c = stepwise(mc, l.nr, l.levels);
                worst = c > worst ? c : worst;
            }
            NNOPS_EXPECT_EQ(cpu::num_panels_max(n, l.nr, l.levels), worst);
        }
    }
}

NNOPS_TEST(matmul_tile_rule_properties) {
    namespace cpu = nnops::backend::cpu;

    // One rule picks mc/nc/kc for every dtype, maximising reuse subject to:
    // (a) aggregate L2 of concurrent blocks, (b) L1 prefetch residency,
    // (c) MC_MAX/NC_MAX, (d) the MC/NC/KC alignment grids. Pin all four.
    struct Dtype {
        DataType dt;
        int mr_max, nr_max;
        int64_t esz, kc_cap;
    };
    const Dtype dtypes[] = {
        {DataType::f32, cpu::MR_MAX_F32, cpu::NR_MAX_F32, 4, cpu::KC_CAP_F32},
        {DataType::f16, cpu::MR_MAX_F16, cpu::NR_MAX_F16, 2, cpu::KC_CAP_F16},
        {DataType::s8,  cpu::MR_MAX_I8,  cpu::NR_MAX_I8,  1, cpu::KC_CAP_I8},
    };

    const auto& f = nnops::simd::CpuFeatures::get();
    const int64_t l1 = static_cast<int64_t>(f.l1_cache_size());
    const int64_t l2 = static_cast<int64_t>(f.l2_shared_cache_size());

    const int64_t Ms[]  = {1, 7, 24, 100, 143, 256, 512, 1024, 4096};
    const int64_t Ns[]  = {1, 8, 48, 100, 256, 1024, 2048};
    const int64_t Ks[]  = {1, 32, 128, 129, 256, 512, 3000};
    const int64_t nts[] = {1, 2, 4, 8, 16};

    for (const Dtype& d : dtypes) {
        for (int64_t M : Ms) {
            for (int64_t N : Ns) {
                for (int64_t K : Ks) {
                    TensorDesc ad, bd;
                    ad.rank = bd.rank = 2;
                    ad.dtype = bd.dtype = d.dt;
                    ad.dims.push_back(M); ad.dims.push_back(K);
                    bd.dims.push_back(K); bd.dims.push_back(N);
                    MatMulAttributes attrs{};
                    for (int64_t nt : nts) {
                        const auto p = cpu::get_matmul_plan(attrs, ad, bd, nt);

                        // (c) ceiling, (d) grid: below the align width the tile
                        // sits on the mr/nr grid, so only large tiles pin the alignment.
                        NNOPS_EXPECT_TRUE(p.mc <= cpu::MC_MAX);
                        NNOPS_EXPECT_TRUE(p.mc % cpu::MC_ALIGN == 0 ||
                                          p.mc < cpu::MC_ALIGN);
                        NNOPS_EXPECT_TRUE(p.nc <= cpu::NC_MAX);
                        NNOPS_EXPECT_TRUE(p.nc % cpu::NC_ALIGN == 0 ||
                                          p.nc < cpu::NC_ALIGN);
                        NNOPS_EXPECT_TRUE(p.kc % cpu::KC_ALIGN == 0 || p.kc == K);

                        // kc never exceeds its dtype cap nor the reduction length.
                        NNOPS_EXPECT_TRUE(p.kc <= d.kc_cap);
                        NNOPS_EXPECT_TRUE(p.kc <= K);

                        // (b) prefetch residency: mr_max rows of A + 2·nr_max columns of B in L1.
                        NNOPS_EXPECT_TRUE((d.mr_max + 2 * static_cast<int64_t>(d.nr_max)) *
                                              p.kc * d.esz <= l1);

                        // (a) aggregate L2. KC_MIN is the one escape — it can
                        // raise kc back over the budget for a very large span at
                        // high thread count — so a floor hit is exempt.
                        const bool floored =
                            p.kc == std::min<int64_t>(cpu::KC_MIN, K);
                        NNOPS_EXPECT_TRUE(floored ||
                                          nt * p.kc * (p.mc + p.nc) * d.esz <= l2 / 2);
                    }
                }
            }
        }
    }
}

NNOPS_TEST(matmul_n_split_slice_holds_every_tile_width) {
    namespace cpu = nnops::backend::cpu;

    // N-side sibling of matmul_packed_a_region_holds_every_tile_height. The
    // N-split packs each n-block's B into its own slice, indexed as
    // blk*np_slice*ldd_b; the last block holds N mod nc columns, so the widest
    // tile (nc) is the worst case and np_slice must cover ceil(n/nr_max) panels.
    // K = 256 is exactly two 128-wide k-blocks, so every block packs at
    // plan.kc and the demand below is exact; if the rule ever trims kc the
    // check stays valid but stops being tight.
    for (int64_t N : {int64_t{2000}, int64_t{2001}, int64_t{2047}, int64_t{2048}}) {
        MatmulInputs in = make_matmul_inputs(64, 256, N, false, false, false, 3);
        MatMulAttributes attrs{};
        const auto plan = cpu::get_matmul_plan(attrs, in.a.desc(), in.b.desc(), 4);

        NNOPS_EXPECT_TRUE(plan.split_n);
        // A's row stride is K = 256, so this is the direct-A route and the
        // packed-A region empty; the offsets below are pure packed-B, hence exact.
        NNOPS_EXPECT_TRUE(!plan.pack_a);
        NNOPS_EXPECT_EQ(plan.num_slots, (N + plan.nc - 1) / plan.nc);

        // Panels the uniform pack emits for a tile of n columns.
        const int nr0 = cpu::NR_F32[0];
        const auto panels_for = [nr0](int64_t n) {
            return (n + nr0 - 1) / nr0;
        };
        NNOPS_EXPECT_EQ(plan.np_slice, panels_for(plan.nc));

        // Every block, at its dispatch offset, stays inside the workspace.
        const int64_t nb = (N + plan.nc - 1) / plan.nc;
        const int64_t capacity = plan.workspace_size / static_cast<int64_t>(sizeof(float));
        for (int64_t blk = 0; blk < nb; ++blk) {
            const int64_t left = N - blk * plan.nc;
            const int64_t n_count = (left < plan.nc) ? left : plan.nc;
            const int64_t demand = panels_for(n_count) * plan.ldd_b;
            NNOPS_EXPECT_TRUE(blk * plan.np_slice * plan.ldd_b + demand <= capacity);
        }
    }
}

NNOPS_TEST(matmul_packed_a_bad_remainder_threaded) {
    // End-to-end cover for that non-monotonicity: the last block is exactly
    // mc-1 rows, the worst case the region must hold. mc is a multiple of
    // MC_ALIGN = 24 and the worst count sits one row under it (24k-1 needs
    // 3k+3 panels, 24k only 3k), so num_panels_max exceeds num_panels(plan.mc)
    // by construction. Both shapes reach the pack via transpose_a with K ==
    // plan.kc, so the pack uses the full-kc stride the region is sized at.
    //   - M = 575, 4 workers: mc = 72 (the 2x-workers block target),
    //     blocks 72 x7 + 71.
    //   - M = 287, 2 workers: mc = 72, blocks 72,72,72,71.
    struct Case { int64_t M; int nthreads; int64_t want_mc; };
    const Case cases[] = {
        {575, 4, 72},
        {287, 2, 72},
    };

    for (const Case& c : cases) {
        const int64_t K = 128, N = 64;
        MatmulInputs in = make_matmul_inputs(c.M, K, N, /*ta=*/true, /*tb=*/false,
                                             /*pad_b=*/false, 7);

        MatMulAttributes attrs{};
        attrs.transpose_a = true;

        auto a_desc = in.a.desc();
        auto b_desc = in.b.desc();
        const TensorDesc arr[] = {a_desc, b_desc};
        auto descs = matmul_out_desc(attrs, arr);

        // Pin the premise: if the tile-shrink or clamp rule changes, these stop
        // covering the bad remainder.
        const auto plan = nnops::backend::cpu::get_matmul_plan(attrs, a_desc, b_desc,
                                                               c.nthreads);
        NNOPS_EXPECT_EQ(plan.mc, c.want_mc);
        NNOPS_EXPECT_TRUE(plan.pack_a);
        NNOPS_EXPECT_EQ(plan.np_a,
                        int64_t{nnops::backend::cpu::num_panels_max(static_cast<int>(plan.mc), nnops::backend::cpu::MR_F32)});
        // np_a really does exceed num_panels(plan.mc), the naive sizing that
        // would put the short block's extra panels past the region end.
        NNOPS_EXPECT_TRUE(plan.np_a >
                          nnops::backend::cpu::num_panels(static_cast<int>(plan.mc),
                                                          nnops::backend::cpu::MR_F32));

        const TensorView ins[] = {in.a, in.b};
        std::vector<float> got(descs[0].numel()), want(descs[0].numel());
        auto out = test::make_channel_first(descs[0], got.data());
        auto ref_out = test::make_channel_first(descs[0], want.data());

        SimplePool pool(c.nthreads);
        ComputeContext ctx;
        ctx.cpu = pool.cpu;
        matmul_run(attrs, out, ins, ctx);
        nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ins, {});

        NNOPS_EXPECT_TRUE(test::allclose(out, ref_out, 1e-3f, 1e-4f));
    }
}

NNOPS_TEST(matmul_threaded_multi_block_slots) {
    // M-split with far more m-blocks than workers, so a thread reuses its
    // packed-B slot across the blocks it claims. balance_tile targets
    // 2 * nthreads blocks below MC_MAX * nthreads = 768 * nthreads, so slot
    // mode needs a big M; every row below is in the thousands. The "ta" rows carry the same shape
    // as "nn" with A stored transposed. The result must stay bit-identical.
    struct Case { const char* name; int64_t M, K, N; bool ta; int nthreads; };
    const Case cases[] = {
        {"nn",      4096, 128, 512, false, 2},
        {"nn",      4096, 128, 512, false, 4},
        {"ta",      4096, 128, 512, true,  2},
        {"ta",      4096, 128, 512, true,  4},
        {"nn-big",  8192, 512, 256, false, 2},
        {"nn-big",  8192, 512, 256, false, 4},
        {"nn-big",  8192, 512, 256, false, 8},
    };

    for (const Case& c : cases) {
        MatmulInputs in = make_matmul_inputs(c.M, c.K, c.N, c.ta, /*tb=*/false,
                                             /*pad_b=*/false, 77);

        MatMulAttributes attrs{};
        attrs.transpose_a = c.ta;

        const TensorDesc arr[] = {in.a.desc(), in.b.desc()};
        auto descs = matmul_out_desc(attrs, arr);
        const TensorView ins[] = {in.a, in.b};

        // Guard against a vacuous test: the plan must really be in slot mode
        // (fewer slots than blocks).
        const auto plan = nnops::backend::cpu::get_matmul_plan(
            attrs, in.a.desc(), in.b.desc(), c.nthreads, /*use_thread_slots=*/true);
        const int64_t num_blocks =
            nnops::backend::cpu::split_block_count(c.M, plan.mc);
        if (!(plan.num_slots < num_blocks)) {
            throw std::runtime_error(
                std::string("matmul_threaded_multi_block_slots: expected slot mode (") +
                c.name + ", " + std::to_string(c.nthreads) + "t), got num_slots=" +
                std::to_string(plan.num_slots) + " blocks=" + std::to_string(num_blocks));
        }

        std::vector<float> serial_buf(descs[0].numel());
        auto serial_out = test::make_channel_first(descs[0], serial_buf.data());
        matmul_run(attrs, serial_out, ins, {});

        SimplePool pool(c.nthreads);
        ComputeContext ctx;
        ctx.cpu = pool.cpu;
        std::vector<float> threaded_buf(descs[0].numel());
        auto threaded_out = test::make_channel_first(descs[0], threaded_buf.data());
        matmul_run(attrs, threaded_out, ins, ctx);

        for (int64_t i = 0; i < descs[0].numel(); ++i) {
            if (serial_buf[static_cast<size_t>(i)] != threaded_buf[static_cast<size_t>(i)]) {
                throw std::runtime_error(
                    std::string("matmul_threaded_multi_block_slots: bit mismatch at ") +
                    std::to_string(i) + " (case " + c.name + ", " +
                    std::to_string(c.nthreads) + " threads)");
            }
        }
    }
}

NNOPS_TEST(matmul_threaded_batched) {
    // Batched matmul through the threading pool; each batch element parallelizes independently.
    const int64_t B = 3, M = 96, K = 128, N = 160;
    auto [a_vec, a] = test::make_random_tensor({B, M, K}, -1.0f, 1.0f, 909);
    auto [b_vec, b] = test::make_random_tensor({B, K, N}, -1.0f, 1.0f, 1010);

    MatMulAttributes attrs{};

    auto a_desc = a.desc();
    auto b_desc = b.desc();
    const TensorDesc arr[] = {a_desc, b_desc};
    auto descs = matmul_out_desc(attrs, arr);

    SimplePool pool(4);
    ComputeContext ctx;
    ctx.cpu = pool.cpu;

    std::vector<float> out_buf(descs[0].numel());
    auto output = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins, ctx);

    std::vector<float> ref_buf(descs[0].numel());
    auto ref_out = test::make_channel_first(descs[0], ref_buf.data());
    nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ins, {});

    NNOPS_EXPECT_TRUE(test::allclose(output, ref_out, 1e-3f, 1e-4f));
}

// ============================================================
// Small-GEMM kernel (arch::matmul_naive), called directly
// ============================================================

NNOPS_TEST(matmul_naive_kernel_layouts) {
    // The small-GEMM kernel bypasses the operator, so its coverage names the
    // layouts: all four transpose pairs, N on both sides of the vector width, k
    // tails, padded pitches on A/B/C, and beta folded into C.
    namespace cpu = nnops::backend::cpu;
    using cpu::half;

    const int64_t shapes[][3] = {{1, 1, 1}, {2, 3, 4}, {5, 4, 8},
                                 {9, 8, 13}, {3, 16, 5}, {4, 21, 9}};

    const auto run = [&](auto dtype_tag) {
        using T = decltype(dtype_tag);
        constexpr float tol = std::is_same_v<T, float> ? 1e-5f : kF16AccumTol;

        for (const auto& s : shapes) {
            const int64_t M = s[0], N = s[1], K = s[2];
            for (int ta = 0; ta < 2; ++ta) {
                for (int tb = 0; tb < 2; ++tb) {
                    for (int64_t pad : {int64_t{0}, int64_t{3}}) {
                        const int64_t a_rows = ta ? K : M, a_cols = ta ? M : K;
                        const int64_t b_rows = tb ? N : K, b_cols = tb ? K : N;
                        const int64_t apitch = a_cols + pad;
                        const int64_t bpitch = b_cols + pad;
                        const int64_t ldc = N + 1;
                        const float beta = pad ? 0.5f : 0.0f;

                        nnops::test::XorShift128 rng(17 + static_cast<uint64_t>(pad));
                        std::vector<T> abuf(static_cast<size_t>(a_rows * apitch));
                        std::vector<T> bbuf(static_cast<size_t>(b_rows * bpitch));
                        std::vector<T> cbuf(static_cast<size_t>(M * ldc));
                        for (int64_t r = 0; r < a_rows; ++r) {
                            for (int64_t c = 0; c < a_cols; ++c) {
                                abuf[static_cast<size_t>(r * apitch + c)] = cast_to<T>(rng.next_float());
                            }
                        }
                        for (int64_t r = 0; r < b_rows; ++r) {
                            for (int64_t c = 0; c < b_cols; ++c) {
                                bbuf[static_cast<size_t>(r * bpitch + c)] = cast_to<T>(rng.next_float());
                            }
                        }
                        for (auto& v : cbuf) { v = cast_to<T>(1.0f); }

                        cpu::arch::matmul_naive(static_cast<int>(M), static_cast<int>(N),
                                                static_cast<int>(K),
                                                abuf.data(), static_cast<int>(apitch), ta != 0,
                                                bbuf.data(), static_cast<int>(bpitch), tb != 0,
                                                cbuf.data(), static_cast<int>(ldc), 1.0f, beta);

                        for (int64_t m = 0; m < M; ++m) {
                            for (int64_t n = 0; n < N; ++n) {
                                float want = 0.0f;
                                for (int64_t k = 0; k < K; ++k) {
                                    const float av = cast_from<T>(abuf[static_cast<size_t>(
                                        ta ? k * apitch + m : m * apitch + k)]);
                                    const float bv = cast_from<T>(bbuf[static_cast<size_t>(
                                        tb ? n * bpitch + k : k * bpitch + n)]);
                                    want += av * bv;
                                }
                                if (beta != 0.0f) { want += beta * 1.0f; }
                                NNOPS_EXPECT_NEAR(cast_from<T>(cbuf[static_cast<size_t>(m * ldc + n)]),
                                                  want, tol);
                            }
                        }
                    }
                }
            }
        }
    };

    run(0.0f);
    run(half{});
}

// ============================================================
// GEMV route (M <= GEMV_M_MAX): direct kernels, no packing
// ============================================================

NNOPS_TEST(matmul_gemv_route_layouts) {
    // Small M leaves the packed route: the direct kernel streams B once. Every
    // shape below is far above GEMM_FAST_PATH_THRESHOLD, so each takes it —
    // except ta+tb, which the kernel declines and the packed path answers.
    // Covers both dtypes, all transpose pairs, k/n tails, both sides of the
    // 1024-wide GEMV block, beta, Relu, a broadcast batch, and B over the 24 MB
    // cutoff that switches the nn kernel from register tile to stream.
    namespace cpu = nnops::backend::cpu;
    using cpu::half;

    struct Case {
        int64_t M, N, K;
        bool ta, tb, batch, beta, relu;
    };
    const Case cases[] = {
        {1, 3000, 64,   false, false, false, false, false},
        {2, 129,  512,  false, true,  false, true,  true},
        {3, 1024, 300,  true,  false, false, false, false},
        {4, 33,   4096, false, false, false, true,  false},
        {1, 700,  900,  false, false, true,  false, true},
        {2, 100,  700,  true,  true,  false, false, false},
        // B over the 24 MB cutoff at f32 (25 MB) and f16 (25 MB) — the streaming
        // kernel at M=2 and M=1 respectively; 3073 leaves a k row below the
        // unroll depth.
        {2, 2048, 3073, false, false, false, true,  false},
        {1, 4096, 3073, false, false, false, false, false},
    };

    const auto run = [&](auto dtype_tag) {
        using T = decltype(dtype_tag);
        constexpr float tol = std::is_same_v<T, float> ? 1e-4f : kF16AccumTol;
        constexpr DataType dt = std::is_same_v<T, float> ? DataType::f32
                                                         : DataType::f16;

        for (const Case& c : cases) {
            const int64_t a_rows = c.ta ? c.K : c.M;
            const int64_t a_cols = c.ta ? c.M : c.K;
            const int64_t b_rows = c.tb ? c.N : c.K;
            const int64_t b_cols = c.tb ? c.K : c.N;
            const int64_t batch = c.batch ? 2 : 1;

            // The reference is f32-only, so it reads f32 mirrors of the same values.
            nnops::test::XorShift128 rng(31);
            std::vector<float> af32(static_cast<size_t>(batch * a_rows * a_cols));
            std::vector<float> bf32(static_cast<size_t>(batch * b_rows * b_cols));
            for (auto& v : af32) { v = rng.next_float(-1.0f, 1.0f); }
            for (auto& v : bf32) { v = rng.next_float(-1.0f, 1.0f); }
            std::vector<T> abuf(af32.size());
            std::vector<T> bbuf(bf32.size());
            for (size_t i = 0; i < af32.size(); ++i) { abuf[i] = cast_to<T>(af32[i]); }
            for (size_t i = 0; i < bf32.size(); ++i) { bbuf[i] = cast_to<T>(bf32[i]); }

            TensorView a, b, a32, b32;
            if (c.batch) {
                const int64_t as[] = {batch, a_rows, a_cols};
                const int64_t bs[] = {batch, b_rows, b_cols};
                a   = TensorView(as, dt, abuf.data());
                b   = TensorView(bs, dt, bbuf.data());
                a32 = TensorView(as, DataType::f32, af32.data());
                b32 = TensorView(bs, DataType::f32, bf32.data());
            } else {
                const int64_t as[] = {a_rows, a_cols};
                const int64_t bs[] = {b_rows, b_cols};
                a   = TensorView(as, dt, abuf.data());
                b   = TensorView(bs, dt, bbuf.data());
                a32 = TensorView(as, DataType::f32, af32.data());
                b32 = TensorView(bs, DataType::f32, bf32.data());
            }

            MatMulAttributes attrs{};
            attrs.transpose_a = c.ta;
            attrs.transpose_b = c.tb;
            if (c.beta) { attrs.beta = 0.5f; }
            if (c.relu) { attrs.epilogue.type = EpilogueActivateType::Relu; }

            const TensorDesc arr[] = {a.desc(), b.desc()};
            auto descs = matmul_out_desc(attrs, arr);
            std::vector<T> got_buf(static_cast<size_t>(descs[0].numel()));
            std::vector<float> want_buf(static_cast<size_t>(descs[0].numel()));
            // Seed C so a beta would be observable.
            for (size_t i = 0; i < got_buf.size(); ++i) {
                got_buf[i] = cast_to<T>(static_cast<float>(i % 17) * 0.25f);
                want_buf[i] = cast_from<T>(got_buf[i]);
            }
            auto got = nnops::test::make_channel_first(descs[0], got_buf.data());

            const TensorView ins[] = {a, b};
            matmul_run(attrs, got, ins, {});

            const TensorView ref_ins[] = {a32, b32};
            const TensorDesc ref_arr[] = {a32.desc(), b32.desc()};
            auto ref_descs = matmul_out_desc(attrs, ref_arr);
            auto want = nnops::test::make_channel_first(ref_descs[0], want_buf.data());
            cpu::reference::matmul_ref(attrs, want, ref_ins, {});

            for (size_t i = 0; i < got_buf.size(); ++i) {
                NNOPS_EXPECT_NEAR(cast_from<T>(got_buf[i]), want_buf[i], tol);
            }
        }
    };

    run(float{});
    run(half{});
}

// ============================================================
// The prepacked B — matmul_prepack_weight_desc / matmul_prepack_weight
// ============================================================

namespace {

// The two-step in one place: query with an empty view (the answer carries no
// storage), allocate what that answer says the blob is, then hand the storage
// back to be filled. The caller owns the buffer; the quant params ride on B,
// since a packed B has to dequantize exactly as the raw one did.
template <typename T>
TensorView prepack_b(const MatMulAttributes& attrs, TensorView b,
                     std::vector<T>& blob) {
    // The query answers the blob's descriptor; a B with no packed form carries
    // none, and rank 2 is what separates the two.
    TensorDesc q;
    NNOPS_EXPECT_TRUE(is_ok(matmul_prepack_weight_desc(attrs, b, {}, q)));
    NNOPS_EXPECT_EQ(q.rank, int64_t(2));
    NNOPS_EXPECT_TRUE(q.layout == TensorLayout::PackedB ||
                      q.layout == TensorLayout::PackedBSme);
    NNOPS_EXPECT_TRUE(q.numel() >= b.numel());

    blob.assign(static_cast<size_t>(q.numel()), T{});
    const std::vector<int64_t> shape(q.dims.begin(), q.dims.begin() + q.rank);
    const int64_t unit = static_cast<int64_t>(data_type_size(q.dtype));
    TensorView packed(shape, q.dtype, blob.data(), q.row_stride_elems * unit,
                      q.layout, b.quant_params());
    NNOPS_EXPECT_TRUE(is_ok(matmul_prepack_weight(attrs, b, packed, {})));
    return packed;
}

}  // namespace

NNOPS_TEST(matmul_sme_matches_reference) {
    namespace cpu = nnops::backend::cpu;
    if (!cpu::aarch64::available_sme()) {
        std::printf("  (no SME kernels on this build or CPU; skipped)\n");
        return;
    }

    // Shapes that fill the 16-row / 16-column faces, plus tails on both axes and
    // a K that is not a multiple of anything. Every transpose pose, because the
    // SME packers read A and B through a transpose flag of their own.
    struct Case {
        int64_t M, N, K;
        bool ta, tb;
    };
    const Case cases[] = {
        {64, 64, 64, false, false},
        {64, 96, 256, false, false},  // a layer shape
        {64, 96, 256, true, false},   // A stored K×M
        {64, 96, 256, false, true},   // B stored N×K
        {64, 96, 256, true, true},
        {33, 70, 129, false, false},  // row, column and K tails
        {17, 16, 1, false, false},    // one K
        {128, 320, 512, false, false},
        // The tiles' three M shapes: a partial low row group (17 < 32), a
        // partial second group (20 and 31), and exactly one full group.
        {17, 48, 33, false, false},
        {20, 48, 33, false, false},
        {31, 48, 33, false, false},
        {32, 48, 33, false, false},
        // N in the second 32-column B block only, and a single column.
        {64, 40, 7, false, false},
        {64, 1, 33, false, false},
    };

    const auto run = [&](auto dtype_tag) {
        using T = decltype(dtype_tag);
        const DataType dt = std::is_same_v<T, float> ? DataType::f32 : DataType::f16;
        // Two f32 summations of the same products differ only in the order the
        // k-blocks and the ZA rows were added; sqrt(K) roundings at K = 512 land
        // a little above 1e-5, so the bound is 1e-4 relative.
        const float tol = std::is_same_v<T, float> ? 1e-4f : kF16AccumTol;

        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const Case& c = cases[ci];
            const int64_t ashape[] = {c.ta ? c.K : c.M, c.ta ? c.M : c.K};
            const int64_t bshape[] = {c.tb ? c.N : c.K, c.tb ? c.K : c.N};

            std::vector<T> av(static_cast<size_t>(c.M * c.K));
            std::vector<T> bv(static_cast<size_t>(c.K * c.N));
            nnops::test::XorShift128 rng(900 + 10 * static_cast<uint64_t>(ci));
            for (auto& e : av) { e = cast_to<T>(rng.next_float()); }
            for (auto& e : bv) { e = cast_to<T>(rng.next_float()); }

            TensorView a(ashape, dt, av.data());
            TensorView b(bshape, dt, bv.data());

            MatMulAttributes attrs;
            attrs.transpose_a = c.ta;
            attrs.transpose_b = c.tb;

            const TensorDesc descs[] = {a.desc(), b.desc()};
            const auto od = matmul_out_desc(attrs, descs);
            std::vector<T> want(static_cast<size_t>(od[0].numel()));
            std::vector<T> got(static_cast<size_t>(od[0].numel()));
            auto wo = nnops::test::make_channel_first(od[0], want.data());
            auto go = nnops::test::make_channel_first(od[0], got.data());

            const TensorView ins[] = {a, b};
            {
                const SmePin pin(/*on=*/false);
                NNOPS_EXPECT_EQ(matmul_run(attrs, wo, ins, {}), Status::ok);
            }
            {
                const SmePin pin(/*on=*/true);
                NNOPS_EXPECT_EQ(matmul_run(attrs, go, ins, {}), Status::ok);
            }

            for (size_t i = 0; i < want.size(); ++i) {
                const float e = cast_from<T>(want[i]);
                NNOPS_EXPECT_NEAR(cast_from<T>(got[i]), e, tol * std::max(1.0f, std::abs(e)));
            }
        }
    };

    run(float{});
    run(half{});
}

NNOPS_TEST(matmul_sme_i8_matches_reference) {
    // The SME integer route against the planned one on the same operands, plus
    // an exact int32 reference for the raw destination: zero-point
    // compensation, an integer bias, Relu and requantizing all have to land on
    // the same bytes. Every case runs the generic route with SME pinned off, so
    // the comparison is SME-on vs SME-off, not SME vs a second copy of itself.
    namespace cpu = nnops::backend::cpu;
    if (!cpu::aarch64::available_sme()) {
        std::printf("  (no SME kernels on this build or CPU; skipped)\n");
        return;
    }

    struct Case {
        int64_t M, N, K;
        bool ta, tb, u8a, asym, bias, relu;
        DataType odt;
        /// Per-tensor A zero point override; INT32_MIN keeps the default
        /// (128 for u8, 0 for s8). Conv2D's u8 activation uses e.g. 173.
        int32_t azp = INT32_MIN;
    };
    const Case cases[] = {
        {64, 64, 64, false, false, false, false, false, false, DataType::s32},
        {64, 96, 256, false, false, false, false, false, false, DataType::s32},
        {64, 96, 256, true, false, false, false, false, false, DataType::s32},
        {64, 96, 256, false, true, false, false, false, false, DataType::s32},
        {33, 70, 129, false, false, false, true, false, false, DataType::s32},
        {33, 70, 129, false, false, true, false, false, false, DataType::s32},
        {33, 70, 129, false, false, true, true, false, false, DataType::s32},
        {33, 70, 129, false, false, false, true, true, false, DataType::s32},
        {33, 70, 129, false, false, false, true, true, true, DataType::s32},
        {17, 16, 1, false, false, false, false, false, false, DataType::s32},
        {128, 320, 512, false, false, false, false, false, false, DataType::s32},
        // Conv2D's u8 plane: a per-tensor zero point that is not 128, so the
        // plane shift does not cancel and the column sums are live.
        {81, 54, 4, false, false, true, false, false, false, DataType::s32, 173},
        {64, 96, 256, false, false, true, false, false, false, DataType::s32, 173},
        {64, 96, 257, false, false, false, true, false, false, DataType::s8},
        {64, 96, 257, false, false, true, true, true, false, DataType::u8},
        {16, 16, 17, false, false, false, false, false, false, DataType::s8},
        // The SMOPA tile's M and N tails: a partial 16-row group, a 64-column
        // block with 1 and 48 live columns, and a single output column.
        {20, 48, 33, false, false, false, false, false, false, DataType::s32},
        {31, 1, 65, false, false, false, true, false, false, DataType::s32},
        {17, 65, 32, false, false, true, false, false, false, DataType::s32},
        {17, 129, 4, false, true, false, false, true, false, DataType::s8},
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Case& c = cases[ci];
        const int64_t a_rows = c.ta ? c.K : c.M;
        const int64_t a_cols = c.ta ? c.M : c.K;
        const int64_t b_rows = c.tb ? c.N : c.K;
        const int64_t b_cols = c.tb ? c.K : c.N;
        const int64_t ashape[] = {a_rows, a_cols};
        const int64_t bshape[] = {b_rows, b_cols};

        nnops::test::XorShift128 rng(4242 + static_cast<uint64_t>(ci));
        std::vector<uint8_t> av(static_cast<size_t>(a_rows * a_cols));
        std::vector<uint8_t> bv(static_cast<size_t>(b_rows * b_cols));
        for (auto& e : av) { e = static_cast<uint8_t>(rng.next_u64() & 0xffu); }
        for (auto& e : bv) { e = static_cast<uint8_t>(rng.next_u64() & 0xffu); }

        const int32_t azp0 =
            c.azp != INT32_MIN ? c.azp : (c.u8a ? 128 : 0);
        std::vector<float> a_s(static_cast<size_t>(c.M), 0.01f);
        std::vector<float> b_s(static_cast<size_t>(c.N), 0.004f);
        std::vector<int32_t> a_zp(static_cast<size_t>(c.M), azp0);
        std::vector<int32_t> b_zp(static_cast<size_t>(c.N), 0);
        QuantParams qa = bias_per_tensor(0.01f, azp0);
        QuantParams qb = bias_per_tensor(0.004f, 0);
        if (c.asym) {
            for (int64_t i = 0; i < c.M; ++i) {
                a_s[static_cast<size_t>(i)] = 0.01f + 0.002f * static_cast<float>(i % 9);
                a_zp[static_cast<size_t>(i)] =
                    (c.u8a ? 120 : -3) + static_cast<int32_t>(i % 9);
            }
            for (int64_t i = 0; i < c.N; ++i) {
                b_s[static_cast<size_t>(i)] = 0.004f + 0.001f * static_cast<float>(i % 5);
                b_zp[static_cast<size_t>(i)] = static_cast<int32_t>(i % 5) - 2;
            }
            qa.granularity = QuantGranularity::PerToken;
            qa.scale_data = a_s.data();
            qa.zero_point_data = a_zp.data();
            qa.num_scales = c.M;
            qb.granularity = QuantGranularity::PerChannel;
            qb.scale_data = b_s.data();
            qb.zero_point_data = b_zp.data();
            qb.num_scales = c.N;
        }

        const DataType adt = c.u8a ? DataType::u8 : DataType::s8;
        TensorView a(ashape, adt, av.data(), TensorLayout::Dense, qa);
        TensorView b(bshape, DataType::s8, bv.data(), TensorLayout::Dense, qb);

        std::vector<int32_t> biasv(static_cast<size_t>(c.N));
        nnops::test::XorShift128 brng(99 + static_cast<uint64_t>(ci));
        for (auto& v : biasv) {
            v = static_cast<int32_t>(brng.next_u64() % 41) - 20;
        }
        const int64_t bshape_bias[] = {c.N};
        TensorView bias(bshape_bias, DataType::s32, biasv.data());

        MatMulAttributes attrs;
        attrs.transpose_a = c.ta;
        attrs.transpose_b = c.tb;
        attrs.output_dtype = c.odt;
        if (c.relu) { attrs.epilogue.type = EpilogueActivateType::Relu; }

        TensorDesc ins_descs[3];
        ins_descs[0] = a.desc();
        ins_descs[1] = b.desc();
        const size_t n_in = c.bias ? 3 : 2;
        if (c.bias) { ins_descs[2] = bias.desc(); }
        const auto od = matmul_out_desc(attrs, 
            std::span<const TensorDesc>(ins_descs, n_in))[0];
        const auto oshape = std::span<const int64_t>(od.dims.data(),
                                                     static_cast<size_t>(od.rank));
        const size_t out_bytes =
            static_cast<size_t>(od.numel()) * data_type_size(od.dtype);
        std::vector<std::byte> gen_buf(out_bytes);
        std::vector<std::byte> sme_buf(out_bytes);

        QuantParams qo = bias_per_tensor(2.0f, c.odt == DataType::u8 ? 128 : -7);
        TensorView gen(oshape, od.dtype, gen_buf.data(), TensorLayout::Dense, qo);
        TensorView sme(oshape, od.dtype, sme_buf.data(), TensorLayout::Dense, qo);

        TensorView ins[3] = {a, b, bias};
        const std::span<const TensorView> ins_span(ins, n_in);
        {
            const SmePin pin(/*on=*/false);
            NNOPS_EXPECT_EQ(matmul_run(attrs, gen, ins_span, {}), Status::ok);
        }
        {
            const SmePin pin(/*on=*/true);
            NNOPS_EXPECT_EQ(matmul_run(attrs, sme, ins_span, {}), Status::ok);
        }
        NNOPS_EXPECT_TRUE(std::memcmp(gen_buf.data(), sme_buf.data(), out_bytes) == 0);

        if (c.odt != DataType::s32) {
            continue;
        }
        // Exact reference: MatMulInteger's (a − zp_a)·(b − zp_b), then the
        // integer bias and Relu the output pass applies.
        const int32_t* gen32 = reinterpret_cast<const int32_t*>(gen_buf.data());
        for (int64_t m = 0; m < c.M; ++m) {
            for (int64_t n = 0; n < c.N; ++n) {
                int64_t acc = 0;
                for (int64_t k = 0; k < c.K; ++k) {
                    const int64_t ai = c.ta ? k * a_cols + m : m * a_cols + k;
                    const int64_t bi = c.tb ? n * b_cols + k : k * b_cols + n;
                    const int32_t aval =
                        c.u8a ? static_cast<int32_t>(av[static_cast<size_t>(ai)]) :
                                static_cast<int32_t>(static_cast<int8_t>(
                                    av[static_cast<size_t>(ai)]));
                    const int32_t bval =
                        static_cast<int32_t>(static_cast<int8_t>(bv[static_cast<size_t>(bi)]));
                    const int32_t za = c.asym ? a_zp[static_cast<size_t>(m)] : azp0;
                    const int32_t zb = c.asym ? b_zp[static_cast<size_t>(n)] : 0;
                    acc += static_cast<int64_t>(aval - za) * (bval - zb);
                }
                if (c.bias) { acc += biasv[static_cast<size_t>(n)]; }
                if (c.relu && acc < 0) { acc = 0; }
                NNOPS_EXPECT_EQ(static_cast<int64_t>(
                                    gen32[m * c.N + n]),
                                acc);
            }
        }
    }
}

NNOPS_TEST(matmul_sme_i8_prepacked) {
    // The SME s8 blob against the same product's per-call pack. Integral
    // destinations are what make the prepack choose this layout; both operand
    // polarities and both output kinds are covered, with a K tail.
    namespace cpu = nnops::backend::cpu;
    if (!cpu::aarch64::available_sme()) {
        std::printf("  (no SME kernels on this build or CPU; skipped)\n");
        return;
    }

    struct Case {
        int64_t M, N, K;
        bool tb, u8a;
        DataType odt;
    };
    const Case cases[] = {
        {64, 96, 257, false, false, DataType::s32},
        {64, 96, 257, true, false, DataType::s32},
        {64, 96, 257, false, true, DataType::s32},
        {33, 70, 129, false, false, DataType::s32},
        {64, 96, 257, false, false, DataType::s8},
        {64, 96, 257, false, true, DataType::u8},
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Case& c = cases[ci];
        const int64_t ashape[] = {c.M, c.K};
        const int64_t bshape[] = {c.tb ? c.N : c.K, c.tb ? c.K : c.N};

        nnops::test::XorShift128 rng(5150 + static_cast<uint64_t>(ci));
        std::vector<uint8_t> av(static_cast<size_t>(c.M * c.K));
        std::vector<uint8_t> bv(static_cast<size_t>(c.K * c.N));
        for (auto& e : av) { e = static_cast<uint8_t>(rng.next_u64() & 0xffu); }
        for (auto& e : bv) { e = static_cast<uint8_t>(rng.next_u64() & 0xffu); }

        const DataType adt = c.u8a ? DataType::u8 : DataType::s8;
        const int32_t azp = c.u8a ? 128 : 0;
        TensorView a(ashape, adt, av.data(), TensorLayout::Dense,
                     bias_per_tensor(0.01f, azp));
        TensorView b(bshape, DataType::s8, bv.data(), TensorLayout::Dense,
                     bias_per_tensor(0.004f, 0));

        MatMulAttributes attrs;
        attrs.transpose_b = c.tb;
        attrs.output_dtype = c.odt;

        const TensorDesc descs[] = {a.desc(), b.desc()};
        const auto od = matmul_out_desc(attrs, descs)[0];
        const auto oshape = std::span<const int64_t>(od.dims.data(),
                                                     static_cast<size_t>(od.rank));
        const size_t out_bytes =
            static_cast<size_t>(od.numel()) * data_type_size(od.dtype);
        std::vector<std::byte> raw_buf(out_bytes);
        std::vector<std::byte> pk_buf(out_bytes);
        QuantParams qo = bias_per_tensor(2.0f, c.odt == DataType::u8 ? 128 : -7);
        TensorView raw(oshape, od.dtype, raw_buf.data(), TensorLayout::Dense, qo);
        TensorView pk(oshape, od.dtype, pk_buf.data(), TensorLayout::Dense, qo);

        const TensorView ins[] = {a, b};
        NNOPS_EXPECT_EQ(matmul_run(attrs, raw, ins, {}), Status::ok);

        std::vector<int8_t> blob;
        TensorView packed = prepack_b(attrs, b, blob);
        NNOPS_EXPECT_EQ(static_cast<int>(packed.layout()),
                        static_cast<int>(TensorLayout::PackedBSme));

        const TensorView pins[] = {a, packed};
        NNOPS_EXPECT_EQ(matmul_run(attrs, pk, pins, {}), Status::ok);
        NNOPS_EXPECT_TRUE(std::memcmp(raw_buf.data(), pk_buf.data(), out_bytes) == 0);
    }
}

NNOPS_TEST(matmul_sme_i8_blob_fp_output) {
    // A weight prepacked for an integral output is still readable when the call
    // dequantizes: the SME blob is raw B in the ZA order, so it is decoded to a
    // dense matrix once. Both the integer-A and the fp-A dequantizing routes
    // are covered.
    namespace cpu = nnops::backend::cpu;
    if (!cpu::aarch64::available_sme()) {
        std::printf("  (no SME kernels on this build or CPU; skipped)\n");
        return;
    }

    const int64_t M = 32, N = 48, K = 128;
    const int64_t ashape[] = {M, K};
    const int64_t bshape[] = {K, N};

    nnops::test::XorShift128 rng(8080);
    std::vector<uint8_t> av(static_cast<size_t>(M * K));
    std::vector<uint8_t> bv(static_cast<size_t>(K * N));
    for (auto& e : av) { e = static_cast<uint8_t>(rng.next_u64() & 0xffu); }
    for (auto& e : bv) { e = static_cast<uint8_t>(rng.next_u64() & 0xffu); }

    TensorView b(bshape, DataType::s8, bv.data(), TensorLayout::Dense, bias_per_tensor(0.004f, 0));

    // An integral-output op is what makes the prepack choose the SME layout.
    std::vector<int8_t> blob;
    TensorView packed = prepack_b(MatMulAttributes{}, b, blob);
    NNOPS_EXPECT_EQ(static_cast<int>(packed.layout()),
                    static_cast<int>(TensorLayout::PackedBSme));

    const auto run_dq = [&](const TensorView& b_view, const TensorView& a) {
        MatMulAttributes attrs;
        attrs.output_dtype = DataType::f32;
        const TensorDesc descs[] = {a.desc(), b_view.desc()};
        const auto od = matmul_out_desc(attrs, descs)[0];
        const auto oshape = std::span<const int64_t>(od.dims.data(),
                                                     static_cast<size_t>(od.rank));
        std::vector<float> out(static_cast<size_t>(od.numel()));
        TensorView o(oshape, DataType::f32, out.data());
        const TensorView ins[] = {a, b_view};
        NNOPS_EXPECT_EQ(matmul_run(attrs, o, ins, {}), Status::ok);
        return out;
    };

    // Integer A: s8 × s8 with an fp destination.
    TensorView a8(ashape, DataType::s8, av.data(), TensorLayout::Dense,
                  bias_per_tensor(0.01f, 0));
    const auto raw8 = run_dq(b, a8);
    const auto pk8 = run_dq(packed, a8);
    NNOPS_EXPECT_TRUE(raw8 == pk8);

    // fp A carrying its offline parameters: the fused dq route quantizes on the
    // fly, and the blob is decoded before it.
    std::vector<float> af(static_cast<size_t>(M * K));
    for (size_t i = 0; i < af.size(); ++i) {
        af[i] = static_cast<float>(static_cast<int8_t>(av[i])) * 0.01f;
    }
    QuantParams qa = bias_per_tensor(0.01f, 0);
    TensorView af32(ashape, DataType::f32, af.data(), TensorLayout::Dense, qa);
    const auto rawf = run_dq(b, af32);
    const auto pkf = run_dq(packed, af32);
    NNOPS_EXPECT_TRUE(rawf == pkf);
}

NNOPS_TEST(matmul_prepacked_b) {
    namespace cpu = nnops::backend::cpu;

    // The packing claims bit-exactness against the same product's raw route, so
    // both arms have to be the same kernel. SME is a different engine with its
    // own summation order and declines a prepacked B anyway; pin the test to the
    // generic tiled route, whose numbers SME's are checked against separately
    // (matmul_sme_matches_reference).
    const SmePin sme_off(/*on=*/false);

    struct Case {
        int64_t B, M, K, N;
        bool tb;
        bool bitwise;
    };
    const Case cases[] = {
        {1,  5,   37,  19, false, true},   // tails on both axes
        {1,  5,   37,  19, true,  true},   // the same product, B stored [N, K]
        {1,  1,    8,   5, true,  false},  // 40 MACs: the raw B takes the naive small kernel
        // 17 rows leave a 1-row tail panel on both ABIs (17 = 8+8+1, 6+6+4+1),
        // where the 1-row kernel pairs two packed panels. M must exceed
        // GEMV_M_MAX so the raw B takes the tiled GEMM too: at M <= 4 the raw B
        // is a GEMV, and f16 only agrees approximately with the tiled route.
        {1, 17,   64,  64, false, true},
        {1,  1,   96,  40, true,  false},  // the same, with a k off the pack width and a tail panel
        {3, 16,  300,  48, false, true},   // batched A, several k-blocks
        {2, 64,  256,  96, true,  true},   // a layer shape, B broadcast
        {1,  4, 1024,  17, false, false},  // deep K, M = 4: the raw B is a GEMV
    };

    const auto run = [&](auto dtype_tag) {
        using T = decltype(dtype_tag);
        const DataType dt = std::is_same_v<T, float> ? DataType::f32
                                                    : DataType::f16;

        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const Case& c = cases[ci];
            const int64_t ashape[] = {c.B, c.M, c.K};
            const int64_t bshape[] = {c.tb ? c.N : c.K, c.tb ? c.K : c.N};

            std::vector<T> av(static_cast<size_t>(c.B * c.M * c.K));
            std::vector<T> bv(static_cast<size_t>(c.K * c.N));
            nnops::test::XorShift128 rng(500 + 10 * static_cast<uint64_t>(ci));
            for (auto& e : av) { e = cast_to<T>(rng.next_float()); }
            for (auto& e : bv) { e = cast_to<T>(rng.next_float()); }

            TensorView a(ashape, dt, av.data());
            TensorView b(bshape, dt, bv.data());

            MatMulAttributes attrs;
            attrs.transpose_b = c.tb;

            const TensorDesc descs[] = {a.desc(), b.desc()};
            const auto od = matmul_out_desc(attrs, descs);

            std::vector<T> raw(static_cast<size_t>(od[0].numel()));
            std::vector<T> pk(static_cast<size_t>(od[0].numel()));
            auto ro = nnops::test::make_channel_first(od[0], raw.data());
            auto po = nnops::test::make_channel_first(od[0], pk.data());

            const TensorView ins[] = {a, b};
            NNOPS_EXPECT_EQ(matmul_run(attrs, ro, ins, {}), Status::ok);

            // ---- two-step contract: query, allocate, fill
            // Leading N: what shape inference reads and the panel count is built from.
            std::vector<T> blob;
            TensorView packed = prepack_b(attrs, b, blob);
            NNOPS_EXPECT_EQ(packed.shape(0), c.N);

            const TensorDesc pdescs[] = {a.desc(), packed.desc()};
            const auto pod = matmul_out_desc(attrs, pdescs);
            NNOPS_EXPECT_EQ(pod[0].rank, od[0].rank);
            for (int64_t d = 0; d < od[0].rank; ++d) {
                NNOPS_EXPECT_EQ(pod[0].dims[static_cast<size_t>(d)],
                                od[0].dims[static_cast<size_t>(d)]);
            }

            const TensorView pins[] = {a, packed};
            NNOPS_EXPECT_EQ(matmul_run(attrs, po, pins, {}), Status::ok);

            const float tol = std::is_same_v<T, float> ? 1e-5f : kF16AccumTol;
            // A prepacked float blob pins kc at its k segment, so its
            // k-blocking — and with it the summation order — can differ from
            // the raw route's solver-chosen kc. The two are bit-exact only when
            // the block boundaries agree.
            const cpu::MatMulPackedB bg =
                cpu::matmul_packed_b_geom(c.N, c.K, dt);
            const cpu::MatMulPlan raw_plan =
                cpu::get_matmul_plan(attrs, a.desc(), b.desc(), 1);
            if (c.bitwise && (bg.seg == 0 || bg.seg == raw_plan.kc)) {
                NNOPS_EXPECT_TRUE(std::memcmp(raw.data(), pk.data(),
                                              raw.size() * sizeof(T)) == 0);
                continue;
            }
            for (size_t i = 0; i < raw.size(); ++i) {
                const float e = cast_from<T>(raw[i]);
                NNOPS_EXPECT_NEAR(cast_from<T>(pk[i]), e, tol * std::max(1.0f, std::abs(e)));
            }
        }
    };

    run(float{});
    run(half{});
}

NNOPS_TEST(matmul_prepacked_b_sme) {
    namespace cpu = nnops::backend::cpu;
    if (!cpu::aarch64::available_sme()) {
        std::printf("  (no SME kernels; skipped)\n");
        return;
    }
    // The weight on an SME machine is packed once into the ZA kernels' blocked
    // layout — f32 [K][64], f16 [ceil(K/2)][128] — and both engines read it: the
    // SME route for M past the small gate, the GEMV (f16 through a vld2
    // de-interleave) below it. This compares the blob against raw B in both
    // regimes and both dtypes.
    const int64_t N = 96, K = 200;
    const auto run = [&](auto dtype_tag) {
        using T = decltype(dtype_tag);
        const DataType dt = std::is_same_v<T, float> ? DataType::f32 : DataType::f16;
        const float tol = std::is_same_v<T, float> ? 1e-4f : kF16AccumTol;

        nnops::test::XorShift128 rng(77);
        std::vector<T> av(static_cast<size_t>(K * 200));
        std::vector<T> bv(static_cast<size_t>(K * N));
        for (auto& e : av) { e = cast_to<T>(rng.next_float()); }
        for (auto& e : bv) { e = cast_to<T>(rng.next_float()); }

        const int64_t bshape[] = {K, N};
        TensorView b(bshape, dt, bv.data());

        std::vector<T> blob;
        TensorView packed = prepack_b(MatMulAttributes{}, b, blob);
        NNOPS_EXPECT_EQ(static_cast<int>(packed.layout()),
                        static_cast<int>(TensorLayout::PackedBSme));

        for (int64_t M : {int64_t(1), int64_t(5), int64_t(16), int64_t(64)}) {
            const int64_t ashape[] = {M, K};
            TensorView a(ashape, dt, av.data());
            const TensorDesc descs[] = {a.desc(), b.desc()};
            const auto od = matmul_out_desc(MatMulAttributes{}, descs);
            std::vector<T> raw_out(static_cast<size_t>(od[0].numel()));
            std::vector<T> pk_out(static_cast<size_t>(od[0].numel()));
            auto ro = nnops::test::make_channel_first(od[0], raw_out.data());
            auto po = nnops::test::make_channel_first(od[0], pk_out.data());

            const TensorView rins[] = {a, b};
            const TensorView pins[] = {a, packed};
            NNOPS_EXPECT_EQ(matmul_run(MatMulAttributes{}, ro, rins, {}), Status::ok);
            NNOPS_EXPECT_EQ(matmul_run(MatMulAttributes{}, po, pins, {}), Status::ok);
            for (size_t i = 0; i < raw_out.size(); ++i) {
                const float want = cast_from<T>(raw_out[i]);
                NNOPS_EXPECT_NEAR(cast_from<T>(pk_out[i]), want,
                                  tol * std::max(1.0f, std::abs(want)));
            }
        }
    };
    run(float{});
    run(half{});
}

NNOPS_TEST(matmul_prepacked_b_n_tails) {
    // N in and around the 1-row kernel's two-panel rung. That kernel reads two
    // packed panels per call, so 16 takes the 16-wide remainder, 17 the paired
    // loop plus a single panel, 32 two pairs and 33 a pair plus a tail. K = 37
    // leaves a tail inside every panel too. M = 5 falls off the rung and must
    // still see one panel per call.
    //
    // The blob only exists off an SME machine — prepackWeights declines it
    // there and leaves B raw — so this test, which is about the panel contract,
    // pins the non-SME answer.
    const SmePin sme_off(/*on=*/false);
    const int64_t Ns[] = {1, 15, 16, 17, 31, 32, 33, 40, 47, 48, 64, 65};
    const int64_t Ms[] = {1, 4, 5};
    const int64_t K = 37;

    const auto run = [&](auto dtype_tag) {
        using T = decltype(dtype_tag);
        const DataType dt = std::is_same_v<T, float> ? DataType::f32 : DataType::f16;
        const float tol = std::is_same_v<T, float> ? 1e-4f : kF16AccumTol;

        for (int64_t M : Ms) {
            for (int64_t N : Ns) {
                const int64_t ashape[] = {M, K};
                const int64_t bshape[] = {K, N};

                std::vector<float> av(static_cast<size_t>(M * K));
                std::vector<float> bv(static_cast<size_t>(K * N));
                nnops::test::XorShift128 rng(900 + static_cast<uint64_t>(M * 100 + N));
                rng.fill_float(av.data(), M * K, -1.0f, 1.0f);
                rng.fill_float(bv.data(), K * N, -1.0f, 1.0f);

                std::vector<T> avT(av.size()), bvT(bv.size());
                for (size_t i = 0; i < av.size(); ++i) { avT[i] = cast_to<T>(av[i]); }
                for (size_t i = 0; i < bv.size(); ++i) { bvT[i] = cast_to<T>(bv[i]); }

                TensorView a(ashape, dt, avT.data());
                TensorView b(bshape, dt, bvT.data());
                TensorView a32(ashape, DataType::f32, av.data());
                TensorView b32(bshape, DataType::f32, bv.data());

                MatMulAttributes attrs;
                const TensorDesc descs[] = {a.desc(), b.desc()};
                const auto od = matmul_out_desc(attrs, descs);
                const int64_t out_n = od[0].numel();

                TensorDesc od32 = od[0];
                od32.dtype = DataType::f32;
                std::vector<float> ref(static_cast<size_t>(out_n));
                auto ref_out = nnops::test::make_channel_first(od32, ref.data());
                const TensorView ref_ins[] = {a32, b32};
                nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ref_ins,
                                                           {});

                std::vector<T> blob;
                TensorView packed = prepack_b(attrs, b, blob);

                std::vector<T> out_buf(static_cast<size_t>(out_n));
                auto out = nnops::test::make_channel_first(od[0], out_buf.data());
                const TensorView ins[] = {a, packed};
                NNOPS_EXPECT_EQ(matmul_run(attrs, out, ins, {}), Status::ok);

                for (int64_t i = 0; i < out_n; ++i) {
                    const float e = ref[static_cast<size_t>(i)];
                    NNOPS_EXPECT_NEAR(cast_from<T>(out_buf[static_cast<size_t>(i)]), e,
                                      tol * std::max(1.0f, std::abs(e)));
                }
            }
        }
    };

    run(float{});
    run(half{});
}

NNOPS_TEST(matmul_prepacked_b_int8) {
    // The int8 blob is the same panels cut into k segments; the plan pins kc to
    // one segment, and integer accumulation is exact, so raw and packed agree
    // bit for bit. Both operand layouts and both output kinds are covered, and
    // the asymmetric rows are the ones whose output pass still needs Σ_k B —
    // which a packed B can only give back out of its panels.
    struct Case {
        int64_t M, K, N;
        bool tb;
        DataType odt;
        bool asym;
    };
    const Case cases[] = {
        { 5,   37, 19, false, DataType::s32, false},  // tails on both axes
        { 5,   37, 19, true,  DataType::s32, false},  // the same B stored [N, K]
        { 6, 1031, 21, true,  DataType::f32, false},  // 512 + 512 + 7
        { 6,  520, 33, false, DataType::f32, true },  // 512 + 8, both zero points live
        { 9,  256, 17, true,  DataType::s32, true },
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Case& c = cases[ci];
        const int64_t ashape[] = {c.M, c.K};
        const int64_t bshape[] = {c.tb ? c.N : c.K, c.tb ? c.K : c.N};

        std::vector<int8_t> av(static_cast<size_t>(c.M * c.K));
        std::vector<int8_t> bv(static_cast<size_t>(c.K * c.N));
        nnops::test::XorShift128 rng(980 + 10 * static_cast<uint64_t>(ci));
        for (auto& e : av) {
            e = static_cast<int8_t>(static_cast<int32_t>(rng.next_u64() % 255) - 127);
        }
        for (auto& e : bv) {
            e = static_cast<int8_t>(static_cast<int32_t>(rng.next_u64() % 255) - 127);
        }

        std::vector<float> a_s(static_cast<size_t>(c.M), 0.01f);
        std::vector<int32_t> a_zp(static_cast<size_t>(c.M), 0);
        std::vector<float> b_s(static_cast<size_t>(c.N), 0.004f);
        std::vector<int32_t> b_zp(static_cast<size_t>(c.N), 0);
        QuantParams qa = bias_per_tensor(0.01f, 0);
        QuantParams qb = bias_per_tensor(0.004f, 0);
        if (c.asym) {
            for (int64_t i = 0; i < c.M; ++i) {
                a_s[static_cast<size_t>(i)] = 0.01f + 0.002f * static_cast<float>(i % 9);
                a_zp[static_cast<size_t>(i)] = static_cast<int32_t>(i % 7) - 3;
            }
            for (int64_t i = 0; i < c.N; ++i) {
                b_s[static_cast<size_t>(i)] = 0.004f + 0.001f * static_cast<float>(i % 5);
                b_zp[static_cast<size_t>(i)] = static_cast<int32_t>(i % 5) - 2;
            }
            qa.granularity = QuantGranularity::PerToken;
            qa.scale_data = a_s.data();
            qa.zero_point_data = a_zp.data();
            qa.num_scales = c.M;
            qb.granularity = QuantGranularity::PerChannel;
            qb.scale_data = b_s.data();
            qb.zero_point_data = b_zp.data();
            qb.num_scales = c.N;
        }

        TensorView a = quant_view(ashape, 2, DataType::s8, av.data(), qa);
        TensorView b = quant_view(bshape, 2, DataType::s8, bv.data(), qb);

        MatMulAttributes attrs;
        attrs.transpose_b = c.tb;
        attrs.output_dtype = c.odt;

        const TensorDesc descs[] = {a.desc(), b.desc()};
        const auto od = matmul_out_desc(attrs, descs)[0];
        const auto oshape = std::span<const int64_t>(od.dims.data(),
                                                     static_cast<size_t>(od.rank));
        std::vector<std::byte> raw_buf(static_cast<size_t>(od.numel()) *
                                       data_type_size(od.dtype));
        std::vector<std::byte> pk_buf(raw_buf.size());
        TensorView raw(oshape, od.dtype, raw_buf.data());
        TensorView pk(oshape, od.dtype, pk_buf.data());

        const TensorView ins[] = {a, b};
        NNOPS_EXPECT_EQ(matmul_run(attrs, raw, ins, {}), Status::ok);

        std::vector<int8_t> blob;
        TensorView packed = prepack_b(attrs, b, blob);
        NNOPS_EXPECT_EQ(packed.shape(0), c.N);

        const TensorView pins[] = {a, packed};
        NNOPS_EXPECT_EQ(matmul_run(attrs, pk, pins, {}), Status::ok);
        NNOPS_EXPECT_TRUE(std::memcmp(raw_buf.data(), pk_buf.data(),
                                      raw_buf.size()) == 0);
    }
}

NNOPS_TEST(matmul_prepacked_b_int8_rejects_u8_activation) {
    // The segmented blob's panels are written with the s8 activation shift
    // folded in, so only an s8 A may read them — a u8 A is refused, not
    // silently mis-read. Pin SME off: the SME blob is raw B and takes u8 (see
    // matmul_sme_i8_prepacked).
    const SmePin sme_off(/*on=*/false);
    const int64_t ashape[] = {4, 32};
    const int64_t bshape[] = {32, 16};
    std::vector<uint8_t> av(static_cast<size_t>(4 * 32), 7);
    std::vector<int8_t> bv(static_cast<size_t>(32 * 16), 5);
    TensorView a = quant_view(ashape, 2, DataType::u8, av.data(),
                              bias_per_tensor(0.01f, 128));
    TensorView b = quant_view(bshape, 2, DataType::s8, bv.data(),
                              bias_per_tensor(0.004f, 0));

    std::vector<int8_t> blob;
    TensorView packed = prepack_b(MatMulAttributes{}, b, blob);

    const int64_t oshape[] = {4, 16};
    std::vector<int32_t> obuf(static_cast<size_t>(4 * 16));
    TensorView out(oshape, DataType::s32, obuf.data());
    const TensorView ins[] = {a, packed};
    NNOPS_EXPECT_EQ(matmul_run(MatMulAttributes{}, out, ins, {}), Status::unsupported);
}

NNOPS_TEST(matmul_prepacked_b_contract_errors) {
    // Same reason as matmul_prepacked_b_n_tails: the blob is the non-SME answer.
    const SmePin sme_off(/*on=*/false);
    const int64_t bshape[] = {37, 19};
    auto [bv, b] = test::make_random_tensor({37, 19}, -1.0f, 1.0f, 61);

    std::vector<float> blob;
    TensorView packed = prepack_b(MatMulAttributes{}, b, blob);

    // The blob carries no K (only N), so a mismatched-K compute is refused
    // rather than reading past the panels.
    auto [av, a] = test::make_random_tensor({4, 31}, -1.0f, 1.0f, 62);
    const int64_t oshape[] = {4, 19};
    std::vector<float> obuf(static_cast<size_t>(4 * 19));
    TensorView out(oshape, DataType::f32, obuf.data());
    const TensorView ins[] = {a, packed};
    NNOPS_EXPECT_EQ(matmul_run(MatMulAttributes{}, out, ins, {}),
                    Status::invalid_argument);

    // alpha rode the per-call RHS pack: a load-time blob has no slot for it.
    MatMulAttributes scaled;
    scaled.alpha = 2.0f;
    const int64_t ok_a[] = {4, 37};
    std::vector<float> abuf2(static_cast<size_t>(4 * 37), 1.0f);
    TensorView a2(ok_a, DataType::f32, abuf2.data());
    const TensorView sins[] = {a2, packed};
    NNOPS_EXPECT_EQ(matmul_run(scaled, out, sins, {}), Status::unsupported);
}

// ============================================================
// bf16 — aarch64 only; x86 refuses the dtype
// ============================================================
//
// bf16 rides the f16 tests' contract: compared against the f32 reference on
// the same values, within the arch-aware kBF16AccumTol. The kernels are
// BFMMLA's (FEAT_BF16) with a widening f32 fallback for pre-v8.6 cores; on a
// core with the instruction, the fallback is reachable only through the
// bf16_force_wide test hook, so the tests below run both paths.

#if defined(NNOPS_ARCH_AARCH64)

namespace {

/// Run one bf16 matmul case and compare every element to the f32 reference.
/// `force_wide` drives the fallback kernel; `tol` is absolute.
void run_bf16_case(const MatMulAttributes& attrs,
                   std::initializer_list<int64_t> a_shape,
                   std::initializer_list<int64_t> b_shape,
                   uint64_t seed, float tol, bool force_wide) {
    namespace cpu = nnops::backend::cpu;
    const std::vector<int64_t> as(a_shape), bs(b_shape);
    auto [a32, _]  = test::make_random_tensor(as, -1.0f, 1.0f, seed);
    auto [b32, __] = test::make_random_tensor(bs, -1.0f, 1.0f, seed + 1);
    auto a_bf = test::f32_to_bf16(a32);
    auto b_bf = test::f32_to_bf16(b32);

    TensorView a(std::span<const int64_t>(as), DataType::bf16, a_bf.data());
    TensorView b(std::span<const int64_t>(bs), DataType::bf16, b_bf.data());

    const TensorDesc arr[] = {a.desc(), b.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::bf16);

    std::vector<cpu::bfloat16> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = test::make_channel_first(descs[0], out_buf.data());

    cpu::aarch64::bf16_force_wide = force_wide;
    const TensorView ins[] = {a, b};
    const auto st = matmul_run(attrs, output, ins, {});
    cpu::aarch64::bf16_force_wide = false;
    NNOPS_EXPECT_EQ(st, Status::ok);

    TensorView a32v(std::span<const int64_t>(as), DataType::f32, a32.data());
    TensorView b32v(std::span<const int64_t>(bs), DataType::f32, b32.data());
    const TensorDesc ref_arr[] = {a32v.desc(), b32v.desc()};
    auto ref_descs = matmul_out_desc(attrs, ref_arr);
    std::vector<float> ref_buf(static_cast<size_t>(ref_descs[0].numel()));
    auto ref_out = test::make_channel_first(ref_descs[0], ref_buf.data());
    const TensorView ref_ins[] = {a32v, b32v};
    cpu::reference::matmul_ref(attrs, ref_out, ref_ins, {});

    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[i]), ref_buf[i], tol);
    }
}

}  // namespace

NNOPS_TEST(matmul_bf16_basic) {
    // Both paths on the same shape: one kc block (K = 40), a partial N panel
    // (N = 9) and rows past mr (M = 12 = 8 + 4).
    for (const bool wide : {false, true}) {
        MatMulAttributes attrs{};
        run_bf16_case(attrs, {12, 40}, {40, 9}, 950, kBF16AccumTol, wide);
    }
}

NNOPS_TEST(matmul_bf16_transpose_b_packed) {
    // transpose_b through the B pack, N = 25 = 16 + 9 panels and K = 13 = 8 + 9
    // leaving a tail inside every panel's last k-group.
    for (const bool wide : {false, true}) {
        MatMulAttributes attrs{};
        attrs.transpose_b = true;
        run_bf16_case(attrs, {7, 13}, {25, 13}, 901, kBF16AccumTol, wide);
    }
}

NNOPS_TEST(matmul_bf16_transpose_a) {
    // transpose_a packs A out of the caller's [K, M] view into dense rows.
    for (const bool wide : {false, true}) {
        MatMulAttributes attrs{};
        attrs.transpose_a = true;
        run_bf16_case(attrs, {7, 33}, {7, 11}, 911, kBF16AccumTol, wide);
    }
}

NNOPS_TEST(matmul_bf16_tiled_and_odd_k) {
    // A tiled shape (K over two kc blocks, M and N over several panels) and an
    // odd K whose tail k-group is partial (37 = 9*4 + 1), both paths.
    for (const bool wide : {false, true}) {
        MatMulAttributes attrs{};
        run_bf16_case(attrs, {33, 100}, {100, 33}, 921, kBF16AccumTol, wide);
        run_bf16_case(attrs, {5, 37}, {37, 17}, 931, kBF16AccumTol, wide);
    }
}

NNOPS_TEST(matmul_bf16_tile_remainders) {
    // The bf16 route has its own MR/panel ladder and k-group rounding, and the
    // BFMMLA panel's k tail is the path a wrong group count breaks. Walk the
    // first panel boundary on each axis and a K past the 128 k-block, on both
    // the narrow and the forced-wide kernel.
    for (const bool wide : {false, true}) {
        for (int64_t M : {int64_t{1}, int64_t{9}, int64_t{17}}) {
            for (int64_t K : {int64_t{1}, int64_t{5}, int64_t{129}}) {
                for (int64_t N : {int64_t{1}, int64_t{17}, int64_t{33}}) {
                    MatMulAttributes attrs{};
                    run_bf16_case(attrs, {M, K}, {K, N},
                                  7100 + static_cast<uint64_t>(M * 100 + K * 10 + N),
                                  kBF16AccumTol, wide);
                }
            }
        }
        // K not a multiple of the eight-wide group at both ends of a panel.
        MatMulAttributes attrs{};
        run_bf16_case(attrs, {7, 13}, {13, 25}, 7200, kBF16AccumTol, wide);
        run_bf16_case(attrs, {33, 37}, {37, 19}, 7201, kBF16AccumTol, wide);
    }
}

NNOPS_TEST(matmul_bf16_prepacked_b) {
    // The blob is the BFMMLA panel layout, so a prepacked B must agree
    // bit-for-bit with a raw B that takes the same tiled GEMM.
    constexpr int64_t M = 5, K = 37, N = 25;   // odd k-group tail + 16+9 panels
    auto [a32, _]  = test::make_random_tensor({M, K}, -1.0f, 1.0f, 941);
    auto [b32, __] = test::make_random_tensor({K, N}, -1.0f, 1.0f, 942);
    auto a_bf = test::f32_to_bf16(a32);
    auto b_bf = test::f32_to_bf16(b32);

    const int64_t a_shape[] = {M, K};
    const int64_t b_shape[] = {K, N};
    TensorView a(a_shape, DataType::bf16, a_bf.data());
    TensorView b(b_shape, DataType::bf16, b_bf.data());

    MatMulAttributes attrs{};
    std::vector<nnops::backend::cpu::bfloat16> blob;
    TensorView packed = prepack_b(attrs, b, blob);

    const TensorDesc arr[] = {a.desc(), packed.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::bf16);

    std::vector<nnops::backend::cpu::bfloat16> raw_buf(static_cast<size_t>(M * N));
    std::vector<nnops::backend::cpu::bfloat16> pk_buf(static_cast<size_t>(M * N));
    auto raw_out = test::make_channel_first(descs[0], raw_buf.data());
    auto pk_out = test::make_channel_first(descs[0], pk_buf.data());

    const TensorView raw_ins[] = {a, b};
    matmul_run(attrs, raw_out, raw_ins, {});
    const TensorView pk_ins[] = {a, packed};
    NNOPS_EXPECT_EQ(matmul_run(attrs, pk_out, pk_ins, {}), Status::ok);

    for (size_t i = 0; i < raw_buf.size(); ++i) {
        NNOPS_EXPECT_EQ(pk_buf[i].bits, raw_buf[i].bits);
    }
}

NNOPS_TEST(matmul_bf16_bias) {
    // bf16 operands and bias against the f32 reference (the bias seeds the
    // accumulator column-wise, before the clamp and the activation).
    auto [a32, _]  = test::make_random_tensor({12, 40}, -1.0f, 1.0f, 950);
    auto [b32, __] = test::make_random_tensor({40, 9}, -1.0f, 1.0f, 951);
    auto [z32, ___] = test::make_random_tensor({9}, -0.5f, 0.5f, 952);
    auto a_bf = test::f32_to_bf16(a32);
    auto b_bf = test::f32_to_bf16(b32);
    auto bias_bf = test::f32_to_bf16(z32);

    const int64_t a_shape[] = {12, 40};
    const int64_t b_shape[] = {40, 9};
    const int64_t bias_shape[] = {9};
    TensorView a(a_shape, DataType::bf16, a_bf.data());
    TensorView b(b_shape, DataType::bf16, b_bf.data());
    TensorView bias(bias_shape, DataType::bf16, bias_bf.data());

    MatMulAttributes attrs{};
    const TensorDesc arr[] = {a.desc(), b.desc(), bias.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::bf16);

    std::vector<nnops::backend::cpu::bfloat16> out_buf(
        static_cast<size_t>(descs[0].numel()));
    auto output = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {a, b, bias};
    NNOPS_EXPECT_EQ(matmul_run(attrs, output, ins, {}), Status::ok);

    TensorView a32v(a_shape, DataType::f32, a32.data());
    TensorView b32v(b_shape, DataType::f32, b32.data());
    TensorView z32v(bias_shape, DataType::f32, z32.data());
    const TensorDesc ref_arr[] = {a32v.desc(), b32v.desc(), z32v.desc()};
    auto ref_descs = matmul_out_desc(attrs, ref_arr);
    std::vector<float> ref_buf(static_cast<size_t>(ref_descs[0].numel()));
    auto ref_out = test::make_channel_first(ref_descs[0], ref_buf.data());
    const TensorView ref_ins[] = {a32v, b32v, z32v};
    nnops::backend::cpu::reference::matmul_ref(attrs, ref_out, ref_ins, {});

    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[i]), ref_buf[i], kBF16AccumTol);
    }
}

NNOPS_TEST(matmul_bf16_deep_k_accumulation) {
    namespace cpu = nnops::backend::cpu;

    // Same contract as the f16 deep-K test: the kc-blocked loop carries partial
    // sums through C, which is bf16, so error grows with K. Pin kc and the
    // worst case relative to max |ref|.
    const int64_t M = 64, K = 4096, N = 64;
    auto [a32, _]  = test::make_random_tensor({M, K}, -1.0f, 1.0f, 4242);
    auto [b32, __] = test::make_random_tensor({K, N}, -1.0f, 1.0f, 4243);
    auto a_bf = test::f32_to_bf16(a32);
    auto b_bf = test::f32_to_bf16(b32);

    const int64_t a_shape[] = {M, K};
    const int64_t b_shape[] = {K, N};
    TensorView a(a_shape, DataType::bf16, a_bf.data());
    TensorView b(b_shape, DataType::bf16, b_bf.data());

    MatMulAttributes attrs{};
    const TensorDesc arr[] = {a.desc(), b.desc()};
    auto descs = matmul_out_desc(attrs, arr);
    const auto plan = cpu::get_matmul_plan(attrs, a.desc(), b.desc(), 1);

    std::vector<cpu::bfloat16> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {a, b};
    matmul_run(attrs, output, ins, {});

    TensorView a32v(a_shape, DataType::f32, a32.data());
    TensorView b32v(b_shape, DataType::f32, b32.data());
    const TensorDesc ref_arr[] = {a32v.desc(), b32v.desc()};
    auto ref_descs = matmul_out_desc(attrs, ref_arr);
    std::vector<float> ref_buf(static_cast<size_t>(ref_descs[0].numel()));
    auto ref_out = test::make_channel_first(ref_descs[0], ref_buf.data());
    const TensorView ref_ins[] = {a32v, b32v};
    cpu::reference::matmul_ref(attrs, ref_out, ref_ins, {});

    float worst = 0.0f, maxref = 0.0f;
    for (int64_t i = 0; i < descs[0].numel(); ++i) {
        const float v = simd::s_load(&out_buf[static_cast<size_t>(i)]);
        const float r = ref_buf[static_cast<size_t>(i)];
        worst = std::max(worst, std::fabs(v - r));
        maxref = std::max(maxref, std::fabs(r));
    }
    NNOPS_EXPECT_EQ(plan.kc, cpu::KC_CAP_BF16);
    NNOPS_EXPECT_TRUE(worst <= 0.02f * maxref);
}

#else  // x86_64 and anything else: bf16 is not a route here

NNOPS_TEST(matmul_bf16_unsupported) {
    // The bf16 kernels live in the aarch64 backend only; elsewhere the dtype is
    // refused rather than silently widened into an f32 route.
    auto [a32, _]  = test::make_random_tensor({4, 8}, -1.0f, 1.0f, 951);
    auto [b32, __] = test::make_random_tensor({8, 5}, -1.0f, 1.0f, 952);
    auto a_bf = test::f32_to_bf16(a32);
    auto b_bf = test::f32_to_bf16(b32);
    const int64_t a_shape[] = {4, 8};
    const int64_t b_shape[] = {8, 5};
    TensorView a(a_shape, DataType::bf16, a_bf.data());
    TensorView b(b_shape, DataType::bf16, b_bf.data());

    const TensorDesc arr[] = {a.desc(), b.desc()};
    auto descs = matmul_out_desc(MatMulAttributes{}, arr);
    std::vector<nnops::backend::cpu::bfloat16> out_buf(
        static_cast<size_t>(descs[0].numel()));
    auto output = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {a, b};
    NNOPS_EXPECT_EQ(matmul_run(MatMulAttributes{}, output, ins, {}), Status::unsupported);
}

#endif

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_matmul {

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
    // Every activation, through the engines' compile-time tags. The shape must
    // pass the f32 grid gate (the 64x64 default tile: 14·12 = 168 blocks
    // against 38 SMs) and the f16 gate, which applies only below K = 256 (168
    // against the plain row's 152 slots). The older forced shapes above are
    // 512x640 (80 blocks, which f16 declines) and 517x129 (27 blocks, which
    // f32 declines), which is why this sweep exists. The tag path is also where
    // the exact-GELU and sigmoid tables are read, so the oracle check covers
    // their interpolation error too.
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

/// w4a16 against an exact decoded host reference: an f16 activation and a
/// llama.cpp block weight, in both physical B layouts. The reference decodes
/// the blocks to f32 and accumulates in f32 (the kernel's own arithmetic); the
/// CPU q4 routes are not used as the oracle because for K >= 256 they quantize
/// the activation to q8 per block, measuring that approximation instead of the
/// kernel's. Also checks the batch offset (counted in blocks, not elements) and
/// the epilogue.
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

    q4_exact_matmul(attrs, out_ref.view, a.view, b, bias ? &bias_t : nullptr);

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

    // Deep-K rows add the panel's f16 rounding of the decoded block weights to
    // the error (accumulation is f32, the destination f16), so the bound grows
    // a little with K.
    const int64_t kdim = attrs.transpose_a ? ashape[ashape.size() - 2] : ashape.back();
    expect_same(out_dev, out_ref, kF16AccumTol + 2e-5f * static_cast<float>(kdim), 2e-2f,
                what);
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

NNOPS_TEST(cuda_matmul_q4_decode_tile) {
    // Decode tile route: one row, K = 1024, wide N with a row tail (4100 is
    // not a multiple of the 16-row tile). Exercises the staged cp.async copy,
    // Q4_0's funnel-shifted block realignment, and the tail-row epilogue.
    for (DataType fmt : {DataType::q4_0, DataType::q4_1}) {
        run_q4_case({1, 1024}, {4100, 1024}, false, true, fmt, 1.0f, 0.0f, Epilogue{},
                    false, "cuda_matmul_q4 decode tile");
        run_q4_case({1, 1024}, {8192, 1024}, false, true, fmt, 1.0f, 0.0f, Epilogue{},
                    false, "cuda_matmul_q4 decode tile wide");
    }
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
}  // namespace cuda_merged_merged_matmul
#endif  // NNOPS_HAS_CUDA
