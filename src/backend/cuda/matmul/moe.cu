/// @file moe.cu
/// @brief CUDA Mixture-of-Experts — fused router + per-expert FFN, on grouped
///        GEMMs.
///
/// Semantics are the CPU route's (backend/cpu/matmul/moe.cpp): the logits are
/// scored over all experts, top-K are selected (ties toward the lower index),
/// optionally renormalized and scaled, and each selected expert's FFN
/// contributes `w · expert_out` to its token. The work is split into the same
/// two phases, so neither races:
///
///   A. per expert — FC1 (+ activation or the gate×value combine) and FC2 over
///      the expert's routed rows, into that expert's private per-route slots;
///   B. per token — sum the token's K contributions in j order and write the
///      output row.
///
/// Everything stays on the device; the only host-side knowledge the calls need
/// is `n tiles x experts`, both known from the shapes. Phase A is one grouped
/// kernel launch per product: `blockIdx.y` names the expert, `blockIdx.x` the n
/// tile, and the block walks that expert's m tiles from a per-expert entry
/// (matmul_dense_host.hpp's GemmGroupEntry) that a small kernel builds after
/// the route counts are known. The alternative — a host loop over experts —
/// needs the counts on the host, and that D2H copy would both serialize the
/// pipeline and make the call un-capturable in a CUDA graph.
///
/// The routing itself: one kernel scores and selects (one block per token, the
/// row in shared memory), a prefix sum over the expert counts turns them into
/// offsets, a second routing pass assigns each route its global slot, and the
/// gathered rows are copied once.
///
/// The per-expert products run on the dense engines (matmul_op.cuh), so an f16
/// activation can pair with a block-packed Q4_0/Q4_1/Q8_0 weight on the w4a16
/// route; f32 weights are dense only (the engine is 16-bit).
///
/// Gated experts share Linear's combine (gate_combine.cu) in all three layouts:
/// Separate keeps fc1 and fc3 in two buffers, Interleaved reads adjacent pairs
/// and writes a compact row, and Block combines in place in the gate half, which
/// is what FC2 reads through an ld of 2I.

#include "../cuda_common.cuh"
#include "gate_combine.cuh"
#include "gemm_common.cuh"
#include "moe_plan.cuh"
#include "moe_reduce.cuh"
#include "matmul_f16_host.hpp"
#include "matmul_f32_host.hpp"
#include "matmul_q4_host.hpp"
#include "matmul_op.cuh"

#include "nnops/ops/moe.hpp"

#include <algorithm>
#include <climits>
#include <limits>
#include <vector>

namespace nnops::backend::cuda {
namespace {

constexpr int kRouteThreads = 32;
constexpr int kMoeThreads = 256;

inline int64_t align_up(int64_t v) noexcept { return (v + 255) & ~int64_t{255}; }

/// Optional inputs may be omitted or passed empty; either means "not provided".
inline bool has_input(std::span<const TensorView> inputs, size_t i) noexcept
{
    return i < inputs.size() && !inputs[i].is_empty();
}

/// The expert activation as a GEMM epilogue; the gated forms have none because
/// the combine reads the gate raw.
inline EpilogueActivateType epilogue_of(MoEActivation act) noexcept
{
    switch (act) {
    case MoEActivation::Relu:
        return EpilogueActivateType::Relu;
    case MoEActivation::Gelu:
        return EpilogueActivateType::Gelu;
    case MoEActivation::Silu:
        return EpilogueActivateType::Silu;
    case MoEActivation::Identity:
    case MoEActivation::SwiGLU:
    case MoEActivation::GeGLU:
        break;
    }
    return EpilogueActivateType::None;
}

/// The gate half's activation: SwiGLU is Silu (with activation_alpha), GeGLU is
/// Gelu — the shared gate_combine formula in both cases.
inline EpilogueActivateType gate_act_of(MoEActivation act) noexcept
{
    return act == MoEActivation::GeGLU ? EpilogueActivateType::Gelu
                                       : EpilogueActivateType::Silu;
}

/// Sigmoid saturates on its own; sqrt-softplus needs the guard at 20 that ggml
/// uses — past it log1p(exp(x)) already equals x in f32, and exp(x) overflows
/// near 88. Softmax is normalized over the whole row in the kernel.
__device__ inline float moe_score_sigmoid(float x) noexcept
{
    return 1.0f / (1.0f + expf(-x));
}

__device__ inline float moe_score_sqrt_softplus(float x) noexcept
{
    return sqrtf(x > 20.0f ? x : log1pf(expf(x)));
}

// ============================================================
// Routing
// ============================================================

/// One block per token, one active thread; the row's scores live in shared
/// memory. Selection sets a chosen score to -inf, which is exactly the CPU's
/// `used` flag: the ascending scan with a strict comparison then keeps the
/// lower index on an exact tie and never revisits a route.
template <class T>
__global__ void moe_route_kernel(const T* logits, int64_t logit_pitch, const T* rw,
                                 int64_t rw_pitch, int64_t tokens, int experts, int k,
                                 int gating, bool normalize, float scale,
                                 int32_t* route_expert, float* route_weight, int32_t* counts)
{
    extern __shared__ float probs[];
    const int64_t t = blockIdx.x;
    if (t >= tokens || threadIdx.x != 0) {
        return;
    }

    const T* lg = logits + t * logit_pitch;
    if (gating == int(MoERouterGating::Softmax)) {
        float mx = s_load(lg);
        for (int e = 1; e < experts; ++e) {
            mx = fmaxf(mx, s_load(lg + e));
        }
        float sum = 0.0f;
        for (int e = 0; e < experts; ++e) {
            probs[e] = expf(s_load(lg + e) - mx);
            sum += probs[e];
        }
        const float inv = 1.0f / sum;
        for (int e = 0; e < experts; ++e) {
            probs[e] *= inv;
        }
    } else {
        const auto score = gating == int(MoERouterGating::Sigmoid) ? moe_score_sigmoid :
                                                                    moe_score_sqrt_softplus;
        for (int e = 0; e < experts; ++e) {
            probs[e] = score(s_load(lg + e));
        }
    }

    int32_t* ids = route_expert + t * k;
    float* ws = route_weight + t * k;
    for (int j = 0; j < k; ++j) {
        int best = -1;
        for (int e = 0; e < experts; ++e) {
            if (best < 0 || probs[e] > probs[best]) {
                best = e;
            }
        }
        ws[j] = rw != nullptr ? s_load(rw + t * rw_pitch + best) : probs[best];
        ids[j] = best;
        probs[best] = -std::numeric_limits<float>::infinity();
        atomicAdd(counts + best + 1, 1);
    }

    if (normalize) {
        float sum = 0.0f;
        for (int j = 0; j < k; ++j) {
            sum += ws[j];
        }
        const float inv = (sum != 0.0f) ? 1.0f / sum : 0.0f;
        for (int j = 0; j < k; ++j) {
            ws[j] *= inv;
        }
    }
    if (scale != 1.0f) {
        for (int j = 0; j < k; ++j) {
            ws[j] *= scale;
        }
    }
}

/// Counts (at [e+1]) to exclusive offsets; E is small, one thread is enough.
__global__ void moe_prefix_kernel(int32_t* off, int experts)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    for (int e = 0; e < experts; ++e) {
        off[e + 1] += off[e];
    }
}

/// Group the routes by expert: each route takes the next cursor of its expert,
/// and the slot maps back to the token it came from.
__global__ void moe_slot_kernel(const int32_t* route_expert, int32_t* cursor, int32_t* slot,
                                int32_t* route_row, int64_t total, int k)
{
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const int e = route_expert[i];
    const int s = atomicAdd(cursor + e, 1);
    slot[i] = s;
    route_row[s] = static_cast<int32_t>(i / k);
}

/// One block per slot: copy the routed token's row into the compact gather.
template <class T>
__global__ void moe_gather_kernel(const T* in, int64_t in_pitch, const int32_t* route_row,
                                  T* out, int64_t hidden)
{
    const int64_t s = blockIdx.x;
    const T* src = in + static_cast<int64_t>(route_row[s]) * in_pitch;
    T* dst = out + s * hidden;
    for (int64_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        dst[c] = src[c];
    }
}

/// Phase B: one block per token, its k contributions summed in j order.
template <class T>
__global__ void moe_output_kernel(const T* eout, int64_t hidden, const int32_t* slot,
                                  const float* weight, T* out, int64_t out_pitch, int k)
{
    const int64_t t = blockIdx.x;
    T* o = out + t * out_pitch;
    for (int64_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < k; ++j) {
            const int64_t idx = t * k + j;
            acc += weight[idx] * s_load(eout + static_cast<int64_t>(slot[idx]) * hidden + c);
        }
        s_store(o + c, acc);
    }
}

// ============================================================
// The per-expert entry table
// ============================================================

/// What a grouped stage's entries are built from: uniform pointers/strides plus
/// the expert offsets, all in device memory.
struct MoeGroupSpec {
    const int32_t* off = nullptr;
    const uint8_t* a_base = nullptr; ///< the stage's A buffer
    const uint8_t* w_base = nullptr; ///< the stacked expert weight
    const uint8_t* bias_base = nullptr;
    uint8_t* c_base = nullptr;
    GemmGroupEntry* out = nullptr;
    uint8_t* partial = nullptr;    ///< the stage's [split][routes][n] plane
    int64_t partial_row_bytes = 0; ///< one route row of that plane
    uint8_t* acc = nullptr;        ///< the same for the chunk-fold plane
    int64_t acc_row_bytes = 0;
    int64_t a_ld = 0;              ///< elements
    int64_t c_ld = 0;              ///< elements
    int64_t w_expert_bytes = 0;    ///< one expert's whole weight block
    int64_t bias_expert_stride = 0; ///< elements
    int64_t esz = 0;               ///< the activation element's bytes
};

/// One thread per expert: its rows from the offsets, its bases by the same row
/// arithmetic the CPU route does. Runs on the stream, so the routed buffers are
/// final before the grouped launches read them.
__global__ void moe_group_kernel(MoeGroupSpec s, int experts)
{
    const int e = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= experts) {
        return;
    }
    const int64_t begin = s.off[e];
    const int64_t rows = s.off[e + 1] - begin;
    GemmGroupEntry g;
    g.a = s.a_base + begin * s.a_ld * s.esz;
    g.b = s.w_base + int64_t(e) * s.w_expert_bytes;
    g.c = s.c_base + begin * s.c_ld * s.esz;
    g.bias = s.bias_base != nullptr
                 ? s.bias_base + int64_t(e) * s.bias_expert_stride * s.esz
                 : nullptr;
    g.partial = s.partial != nullptr ? s.partial + begin * s.partial_row_bytes : nullptr;
    g.acc = s.acc != nullptr ? s.acc + begin * s.acc_row_bytes : nullptr;
    g.m = static_cast<int>(rows);
    s.out[e] = g;
}

// ============================================================
// The per-expert products
// ============================================================

/// One grouped stage's uniform parameters; the per-expert rows and bases are in
/// the table.
struct MoeStage {
    int64_t m = 0; ///< the route count: an upper bound on any expert's rows
    const void* a = nullptr;
    int64_t lda = 0;
    const void* b = nullptr;
    int64_t ldb = 0;
    void* c = nullptr;
    int64_t ldc = 0;
    int64_t n = 0, k = 0;
    DataType wdt = DataType::f32;
    Epilogue ep{};
    // The k-cut, when this stage takes one: the [split][routes][n] plane and
    // the uniform bias base the reduce indexes by expert.
    void* partial = nullptr;
    int splits = 1;
    const void* bias = nullptr;
    int64_t bias_ld = 0;
    int chunk_tiles = 0; ///< the f16 chunk fold's k tiles (0 = no fold)
    void* acc = nullptr; ///< the fold plane's uniform base
};

/// Sum a stage's k slices and write its destination through the epilogue. A
/// no-op when the stage did not cut its reduction.
inline Status moe_reduce_stage(DataType dt, const MoeStage& s, int experts, const int32_t* off,
                               bool half_plane, cudaStream_t stream)
{
    if (s.splits <= 1) {
        return Status::ok;
    }
    const bool ran =
        dt == DataType::f16
            ? detail::moe_split_reduce<__half>(s.partial, s.splits, s.m, s.n, off, experts, s.bias,
                                               s.bias_ld, s.c, s.ldc, s.ep, half_plane, stream)
            : detail::moe_split_reduce<float>(s.partial, s.splits, s.m, s.n, off, experts, s.bias,
                                              s.bias_ld, s.c, s.ldc, s.ep, half_plane, stream);
    return ran ? cuda_launch_status() : Status::internal;
}

inline Status moe_grouped_stage(DataType dt, const MoeStage& s, const GemmGroupEntry* group,
                                int experts, const int32_t* off, int32_t* mt_off,
                                cudaStream_t stream)
{
    if (s.n <= 0 || s.k <= 0 || experts <= 0) {
        return Status::ok;
    }
    if (s.m <= 0 || s.m > INT_MAX || s.n > INT_MAX || s.k > INT_MAX) {
        return Status::unsupported;
    }
    const bool packed = is_block_packed_dtype(s.wdt);
    if (packed) {
        if (dt != DataType::f16) {
            return Status::unsupported;
        }
        Q4Call q;
        q.gemm.m = static_cast<int>(s.m);
        q.gemm.a = s.a;
        q.gemm.b = s.b;
        q.gemm.c = s.c;
        q.gemm.n = static_cast<int>(s.n);
        q.gemm.k = static_cast<int>(s.k);
        q.gemm.lda = s.lda;
        q.gemm.ldb = s.ldb;
        q.gemm.ldc = s.ldc;
        q.gemm.partial = s.splits > 1 ? static_cast<float*>(s.partial) : nullptr;
        q.gemm.k_splits = s.splits;
        q.gemm.split_plane_ld = s.splits > 1 ? s.m : 0;
        q.gemm.epi = gemm_epilogue(s.ep);
        q.gemm.epi.alpha = 1.0f;
        q.gemm.epi.beta = 0.0f;
        q.gemm.trans_a = false;
        q.gemm.trans_b = true;
        q.b_row_blocks = s.ldb;
        q.fmt = static_cast<int>(s.wdt);
        if (!q4_grouped_call(q, group, experts, off, mt_off, stream)) {
            return Status::unsupported;
        }
        Status st = cuda_launch_status();
        if (is_ok(st)) {
            // The w4a16 tile accumulates in f32, so its plane is f32.
            st = moe_reduce_stage(dt, s, experts, off, /*half_plane=*/false, stream);
        }
        return st;
    }
    if (s.wdt != dt) {
        return Status::unsupported;
    }
    if (dt == DataType::f32) {
        F32Call f;
        f.m = static_cast<int>(s.m);
        f.a = s.a;
        f.b = s.b;
        f.c = s.c;
        f.n = static_cast<int>(s.n);
        f.k = static_cast<int>(s.k);
        f.lda = s.lda;
        f.ldb = s.ldb;
        f.ldc = s.ldc;
        f.partial = s.splits > 1 ? static_cast<float*>(s.partial) : nullptr;
        f.k_splits = s.splits;
        f.split_plane_ld = s.splits > 1 ? s.m : 0;
        f.epi = gemm_epilogue(s.ep);
        f.epi.alpha = 1.0f;
        f.epi.beta = 0.0f;
        f.trans_a = false;
        f.trans_b = true;
        if (!f32_grouped_call(f, group, experts, off, mt_off, stream)) {
            return Status::unsupported;
        }
        Status st = cuda_launch_status();
        if (is_ok(st)) {
            st = moe_reduce_stage(dt, s, experts, off, /*half_plane=*/false, stream);
        }
        return st;
    }
    F16Call f;
    f.m = static_cast<int>(s.m);
    f.a = s.a;
    f.b = s.b;
    f.c = s.c;
    f.n = static_cast<int>(s.n);
    f.k = static_cast<int>(s.k);
    f.lda = s.lda;
    f.ldb = s.ldb;
    f.ldc = s.ldc;
    f.partial = s.splits > 1 ? static_cast<float*>(s.partial) : nullptr;
    f.k_splits = s.splits;
    f.split_plane_ld = s.splits > 1 ? s.m : 0;
    f.chunk_tiles = s.chunk_tiles;
    f.epi = gemm_epilogue(s.ep);
    f.epi.alpha = 1.0f;
    f.epi.beta = 0.0f;
    f.trans_a = false;
    f.trans_b = true;
    if (!f16_grouped_call(f, group, experts, off, mt_off, stream)) {
        return Status::unsupported;
    }
    Status st = cuda_launch_status();
    if (is_ok(st)) {
        // The f16 tile accumulates in halves, so the plane is halves and the
        // reduce widens each before adding.
        st = moe_reduce_stage(dt, s, experts, off, /*half_plane=*/true, stream);
    }
    return st;
}

/// The k slices a grouped stage cuts. Two reasons: a starved grid fills the
/// machine, and an f16 accumulator bounds its running sum -- one unbroken f16
/// sum over a long K is the error the dense engine caps by folding at half the
/// reduction, and a split's f32 plane sum is that same bound.
inline int moe_split_count(int64_t total, int64_t experts, int64_t n, int64_t k,
                           int64_t plane_elem_bytes)
{
    if (total <= 0 || experts <= 0 || n <= 0 || k <= 0) {
        return 1;
    }
    const int64_t k_tiles = (k + 31) / 32;
    if (k_tiles < 4) {
        return 1;
    }
    const int sm = detail::device_sm_count();
    const int64_t slots = sm > 0 ? int64_t(sm) * 4 : 0;
    const int64_t est_m = (total + 63) / 64 + std::min(total, experts);
    const int64_t blocks = est_m * ((n + 63) / 64);
    int64_t splits = 1;
    if (slots > 0 && blocks * 2 <= slots) {
        splits = slots / (blocks > 0 ? blocks : 1);
    }
    // Only the f16 accumulator takes the cut. The f32 and w4a16 engines sum in
    // f32 already, so a split there would buy latency only -- and at these
    // shapes the thin row already fills the machine.
    if (plane_elem_bytes != 2) {
        splits = 1;
    } else if (k >= 768) {
        // One cut at half the reduction: the dense engine's own accuracy bound,
        // taken from the same K floor.
        splits = std::max<int64_t>(splits, 2);
    }
    splits = std::min<int64_t>(splits, 16);
    splits = std::min<int64_t>(splits, k_tiles / 4);
    constexpr int64_t kPlaneCap = int64_t{128} << 20;
    while (splits > 1 && splits * total * n * plane_elem_bytes > kPlaneCap) {
        splits /= 2;
    }
    return splits < 2 ? 1 : int(splits);
}

// ============================================================
// The whole operator
// ============================================================

template <class T>
Status moe_cuda_impl(const MoEAttributes& attrs, TensorView& output,
                     std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const TensorView& input = inputs[0];
    const TensorView& router = inputs[1];
    const TensorView& fc1_w = inputs[2];
    const TensorView& fc2_w = inputs[4];

    const TensorView* fc1_b = has_input(inputs, 3) ? &inputs[3] : nullptr;
    const TensorView* fc2_b = has_input(inputs, 5) ? &inputs[5] : nullptr;
    const TensorView* fc3_w = has_input(inputs, 6) ? &inputs[6] : nullptr;
    const TensorView* fc3_b = has_input(inputs, 7) ? &inputs[7] : nullptr;
    const TensorView* rw = has_input(inputs, 8) ? &inputs[8] : nullptr;

    const DataType dt = input.data_type();
    if (dt != DataType::f32 && dt != DataType::f16) {
        return Status::unsupported;
    }
    if (input.rank() < 2 || router.rank() != 2 || fc1_w.rank() != 3 || fc2_w.rank() != 3) {
        return Status::invalid_argument;
    }
    if (output.data_type() != dt) {
        return Status::invalid_argument;
    }

    const int64_t H = input.shape(input.rank() - 1);
    if (H <= 0) {
        return Status::ok;
    }
    const int64_t tokens = input.numel() / H;
    const int64_t E = router.shape(1);
    const int64_t I = fc2_w.shape(2);
    const int64_t fc1_out = fc1_w.shape(1);
    const int64_t k = attrs.k;

    if (tokens <= 0 || output.numel() == 0) {
        return Status::ok;
    }
    if (E <= 0 || I <= 0 || fc1_out <= 0) {
        return Status::invalid_argument;
    }
    if (attrs.use_sparse_mixer || k < 1 || k > E) {
        return Status::unsupported;
    }
    if (router.shape(0) != tokens || fc1_w.shape(0) != E || fc2_w.shape(0) != E ||
        fc2_w.shape(1) != H) {
        return Status::invalid_argument;
    }
    if (router.data_type() != dt || (rw != nullptr && rw->data_type() != dt) ||
        (fc1_b != nullptr && fc1_b->data_type() != dt) ||
        (fc2_b != nullptr && fc2_b->data_type() != dt) ||
        (fc3_b != nullptr && fc3_b->data_type() != dt)) {
        return Status::invalid_argument;
    }
    // The gemm front end is 32-bit in its extents, and the route scratch indexes
    // with int32.
    if (H > INT_MAX || I > INT_MAX || tokens > INT_MAX || E > 65535 || E > INT_MAX ||
        tokens * k > INT_MAX) {
        return Status::unsupported;
    }
    // The routing kernel keeps a token's whole score row in shared memory.
    if (E * int64_t{sizeof(float)} > kCudaSmemBudget) {
        return Status::unsupported;
    }

    // ---- expert shapes, gated layouts -----------------------------------
    const MoEActivation act = attrs.activation;
    const bool gated = act == MoEActivation::SwiGLU || act == MoEActivation::GeGLU;
    const bool separate = gated && attrs.swiglu_layout == SwiGLULayout::Separate;
    const bool interleaved = gated && attrs.swiglu_layout == SwiGLULayout::Interleaved;
    const bool block = gated && attrs.swiglu_layout == SwiGLULayout::Block;
    if (gated && !separate && !interleaved && !block) {
        return Status::unsupported;
    }

    if (separate) {
        if (fc3_w == nullptr || fc3_w->rank() != 3 || fc3_w->shape(0) != E ||
            fc3_w->shape(1) != I || fc3_w->shape(2) != H) {
            return Status::invalid_argument;
        }
        if (fc1_out != I) {
            return Status::invalid_argument;
        }
    } else if (gated) {
        if (fc1_out != 2 * I || fc3_w != nullptr) {
            return Status::invalid_argument;
        }
    } else if (fc1_out != I) {
        return Status::invalid_argument;
    }

    // ---- weight dtypes ---------------------------------------------------
    // A dense weight pairs with the activation's dtype; a block-packed one needs
    // a 16-bit activation, which is the w4a16 engine's pose.
    const DataType w1dt = fc1_w.data_type();
    const DataType w2dt = fc2_w.data_type();
    const DataType w3dt = fc3_w != nullptr ? fc3_w->data_type() : w1dt;
    const DataType wdts[3] = {w1dt, w2dt, w3dt};
    for (DataType w : wdts) {
        if (w == DataType::f32 || w == DataType::f16) {
            if (w != dt) {
                return Status::unsupported;
            }
        } else if (is_block_packed_dtype(w)) {
            if (dt != DataType::f16) {
                return Status::unsupported;
            }
        } else {
            return Status::unsupported;
        }
    }

    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    const int64_t esz = static_cast<int64_t>(sizeof(T));
    const int64_t total = tokens * k;

    // ---- the k cut each stage takes --------------------------------------
    // Two mechanisms, chosen by the row the stage runs on. The deep row is the
    // pipelined one, whose chunk fold stages its plane through shared memory --
    // the dense engine's own bound, and the cheap way to write the plane. A
    // thin or plain row has no fold compiled in, so its f16 bound is a split
    // summed by the reduce pass; those grids are small enough that the plane
    // traffic is cheap. The plane width follows the engine's accumulator:
    // halves for the f16 tile, floats for f32 and w4a16 (which sum in f32).
    const int64_t elem1 = is_block_packed_dtype(w1dt) ? 4 : (dt == DataType::f16 ? 2 : 4);
    const int64_t elem3 = is_block_packed_dtype(w3dt) ? 4 : (dt == DataType::f16 ? 2 : 4);
    const int64_t elem2 = is_block_packed_dtype(w2dt) ? 4 : (dt == DataType::f16 ? 2 : 4);
    const bool deep = moe_deep_rows(total, E);
    const auto chunk_of = [&](int64_t k, int64_t elem) {
        // The dense engine cuts at half the reduction, from K = 768 up.
        return (deep && elem == 2 && k >= 768) ? int(std::max<int64_t>(1, (k / 2) / 32)) : 0;
    };
    const auto split_of = [&](int64_t n, int64_t k, int64_t elem) {
        return deep ? 1 : moe_split_count(total, E, n, k, elem);
    };
    const int splits1 = split_of(fc1_out, H, elem1);
    const int splits3 = separate ? split_of(I, H, elem3) : 1;
    const int splits2 = split_of(H, I, elem2);
    const int chunk1 = chunk_of(H, elem1);
    const int chunk3 = separate ? chunk_of(H, elem3) : 0;
    const int chunk2 = chunk_of(I, elem2);
    const int64_t plane_bytes =
        std::max({int64_t(splits1) * total * fc1_out * elem1,
                  int64_t(splits3) * total * I * elem3,
                  int64_t(splits2) * total * H * elem2,
                  int64_t(chunk1) > 0 ? total * fc1_out * 2 : 0,
                  int64_t(chunk3) > 0 ? total * I * 2 : 0,
                  int64_t(chunk2) > 0 ? total * H * 2 : 0});

    // ---- scratch ---------------------------------------------------------
    int64_t bytes = 0;
    const auto region_bytes = [&](int64_t nbytes) {
        bytes = align_up(bytes) + nbytes;
    };
    const auto region = [&](int64_t elems) { region_bytes(elems * esz); };
    region_bytes((E + 1) * 4);                    // expert offsets (counts at [e+1])
    region_bytes(E * 4);                          // slot cursor
    region_bytes(total * 4);                      // route_expert
    region_bytes(total * 4);                      // route_weight
    region_bytes(total * 4);                      // slot
    region_bytes(total * 4);                      // route_row
    region_bytes((E + 1) * 4);                    // per-stage m-tile prefix
    region_bytes(plane_bytes);                    // the [split][routes][n] planes
    region_bytes(E * int64_t{sizeof(GemmGroupEntry)}); // FC1 entries
    region_bytes(E * int64_t{sizeof(GemmGroupEntry)}); // FC2 entries
    if (separate) {
        region_bytes(E * int64_t{sizeof(GemmGroupEntry)}); // FC3 entries
    }
    region(total * H);                            // gather
    if (!block) {
        region(total * I);                        // gates (non-gated / Separate / Interleaved)
    }
    if (separate) {
        region(total * I);                        // values
    }
    if (gated && !separate) {
        region(total * 2 * I);                    // gv, the fused gate|value rows
    }
    region(total * H);                            // eout, one expert output row per route

    detail::GemmWorkspace ws = detail::gemm_workspace_alloc(bytes, stream);
    if (ws.ptr == nullptr) {
        return Status::out_of_memory;
    }

    char* const base = static_cast<char*>(ws.ptr);
    int64_t used = 0;
    const auto take_bytes = [&](int64_t nbytes) {
        used = align_up(used);
        char* q = base + used;
        used += nbytes;
        return q;
    };
    const auto take = [&](int64_t elems) {
        return reinterpret_cast<T*>(take_bytes(elems * esz));
    };

    int32_t* off = reinterpret_cast<int32_t*>(take_bytes((E + 1) * 4));
    int32_t* cursor = reinterpret_cast<int32_t*>(take_bytes(E * 4));
    int32_t* route_expert = reinterpret_cast<int32_t*>(take_bytes(total * 4));
    float* route_weight = reinterpret_cast<float*>(take_bytes(total * 4));
    int32_t* slot = reinterpret_cast<int32_t*>(take_bytes(total * 4));
    int32_t* route_row = reinterpret_cast<int32_t*>(take_bytes(total * 4));
    int32_t* mt_off = reinterpret_cast<int32_t*>(take_bytes((E + 1) * 4));
    void* plane = take_bytes(plane_bytes);
    auto* group1 = reinterpret_cast<GemmGroupEntry*>(
        take_bytes(E * int64_t{sizeof(GemmGroupEntry)}));
    auto* group2 = reinterpret_cast<GemmGroupEntry*>(
        take_bytes(E * int64_t{sizeof(GemmGroupEntry)}));
    auto* group3 = separate
                       ? reinterpret_cast<GemmGroupEntry*>(
                             take_bytes(E * int64_t{sizeof(GemmGroupEntry)}))
                       : nullptr;
    T* gather = take(total * H);
    T* gates = block ? nullptr : take(total * I);
    T* values = separate ? take(total * I) : nullptr;
    T* gv = (gated && !separate) ? take(total * 2 * I) : nullptr;
    T* eout = take(total * H);

    // ---- routing, grouping, gather --------------------------------------
    Status st = Status::ok;
    if (cudaMemsetAsync(off, 0, static_cast<size_t>((E + 1) * 4), stream) != cudaSuccess) {
        st = Status::internal;
    }
    if (is_ok(st)) {
        moe_route_kernel<T><<<static_cast<unsigned>(tokens), kRouteThreads,
                               static_cast<size_t>(E * 4), stream>>>(
            router.ptr<T>(), router.row_stride_elems(), rw != nullptr ? rw->ptr<T>() : nullptr,
            rw != nullptr ? rw->row_stride_elems() : 0, tokens, static_cast<int>(E),
            static_cast<int>(k), static_cast<int>(attrs.router_gating),
            attrs.normalize_routing_weights, attrs.routed_scaling_factor, route_expert,
            route_weight, off);
        st = cuda_launch_status();
    }
    if (is_ok(st)) {
        moe_prefix_kernel<<<1, 1, 0, stream>>>(off, static_cast<int>(E));
        if (cudaGetLastError() != cudaSuccess) {
            st = Status::internal;
        } else if (cudaMemcpyAsync(cursor, off, static_cast<size_t>(E * 4),
                                   cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            st = Status::internal;
        }
    }
    if (is_ok(st)) {
        const int64_t blocks = (total + kMoeThreads - 1) / kMoeThreads;
        moe_slot_kernel<<<static_cast<unsigned>(blocks), kMoeThreads, 0, stream>>>(
            route_expert, cursor, slot, route_row, total, static_cast<int>(k));
        st = cuda_launch_status();
    }
    if (is_ok(st)) {
        moe_gather_kernel<T><<<static_cast<unsigned>(total), kMoeThreads, 0, stream>>>(
            input.ptr<T>(), input.row_stride_elems(), route_row, gather, H);
        st = cuda_launch_status();
    }

    // ---- the per-expert entry tables ------------------------------------
    const auto* fc1_base = static_cast<const uint8_t*>(fc1_w.ptr<void>());
    const auto* fc2_base = static_cast<const uint8_t*>(fc2_w.ptr<void>());
    const auto* fc3_base =
        fc3_w != nullptr ? static_cast<const uint8_t*>(fc3_w->ptr<void>()) : nullptr;
    const int64_t fc1_pitch = fc1_w.pitch();
    const int64_t fc2_pitch = fc2_w.pitch();
    const int64_t fc3_pitch = fc3_w != nullptr ? fc3_w->pitch() : 0;
    const int64_t fc1_ld = fc1_w.row_stride_elems();
    const int64_t fc2_ld = fc2_w.row_stride_elems();
    const int64_t fc3_ld = fc3_w != nullptr ? fc3_w->row_stride_elems() : 0;

    const auto* fc1b_base = fc1_b != nullptr ? static_cast<const uint8_t*>(fc1_b->ptr<void>())
                                             : nullptr;
    const auto* fc2b_base = fc2_b != nullptr ? static_cast<const uint8_t*>(fc2_b->ptr<void>())
                                             : nullptr;
    const auto* fc3b_base = fc3_b != nullptr ? static_cast<const uint8_t*>(fc3_b->ptr<void>())
                                             : nullptr;

    const int64_t fc1b_ld = fc1_b != nullptr ? fc1_b->row_stride_elems() : 0;
    const int64_t fc2b_ld = fc2_b != nullptr ? fc2_b->row_stride_elems() : 0;
    const int64_t fc3b_ld = fc3_b != nullptr ? fc3_b->row_stride_elems() : 0;

    // The fused layouts write FC1's 2I-wide result to gv; only Block reads it
    // back through an ld of 2I (Interleaved's combine writes the compact row).
    const bool fused = gated && !separate;
    const int64_t ld1 = fused ? 2 * I : I;
    const int64_t ld2 = block ? 2 * I : I;
    uint8_t* const a1 = reinterpret_cast<uint8_t*>(gather);
    uint8_t* const c1 = reinterpret_cast<uint8_t*>(fused ? static_cast<T*>(gv) : gates);
    uint8_t* const a2 = reinterpret_cast<uint8_t*>(block ? static_cast<T*>(gv) : gates);
    uint8_t* const c2 = reinterpret_cast<uint8_t*>(eout);
    const int group_blocks = static_cast<int>((E + kMoeThreads - 1) / kMoeThreads);

    if (is_ok(st)) {
        // FC1 (gate) and, on the Separate layout, FC3 (value).
        MoeGroupSpec s1;
        s1.off = off;
        s1.a_base = a1;
        s1.w_base = fc1_base;
        s1.bias_base = fc1b_base;
        s1.c_base = c1;
        s1.out = group1;
        s1.partial = splits1 > 1 ? static_cast<uint8_t*>(plane) : nullptr;
        s1.partial_row_bytes = fc1_out * elem1;
        s1.acc = chunk1 > 0 ? static_cast<uint8_t*>(plane) : nullptr;
        s1.acc_row_bytes = fc1_out * 2;
        s1.a_ld = H;
        s1.c_ld = ld1;
        s1.w_expert_bytes = fc1_out * fc1_pitch;
        s1.bias_expert_stride = fc1b_ld;
        s1.esz = esz;
        moe_group_kernel<<<group_blocks, kMoeThreads, 0, stream>>>(s1, static_cast<int>(E));
        if (separate) {
            MoeGroupSpec s3;
            s3.off = off;
            s3.a_base = a1;
            s3.w_base = fc3_base;
            s3.bias_base = fc3b_base;
            s3.c_base = reinterpret_cast<uint8_t*>(values);
            s3.out = group3;
            s3.partial = splits3 > 1 ? static_cast<uint8_t*>(plane) : nullptr;
            s3.partial_row_bytes = I * elem3;
            s3.acc = chunk3 > 0 ? static_cast<uint8_t*>(plane) : nullptr;
            s3.acc_row_bytes = I * 2;
            s3.a_ld = H;
            s3.c_ld = I;
            s3.w_expert_bytes = I * fc3_pitch;
            s3.bias_expert_stride = fc3b_ld;
            s3.esz = esz;
            moe_group_kernel<<<group_blocks, kMoeThreads, 0, stream>>>(s3, static_cast<int>(E));
        }
        MoeGroupSpec s2;
        s2.off = off;
        s2.a_base = a2;
        s2.w_base = fc2_base;
        s2.bias_base = fc2b_base;
        s2.c_base = c2;
        s2.out = group2;
        s2.partial = splits2 > 1 ? static_cast<uint8_t*>(plane) : nullptr;
        s2.partial_row_bytes = H * elem2;
        s2.acc = chunk2 > 0 ? static_cast<uint8_t*>(plane) : nullptr;
        s2.acc_row_bytes = H * 2;
        s2.a_ld = ld2;
        s2.c_ld = H;
        s2.w_expert_bytes = H * fc2_pitch;
        s2.bias_expert_stride = fc2b_ld;
        s2.esz = esz;
        moe_group_kernel<<<group_blocks, kMoeThreads, 0, stream>>>(s2, static_cast<int>(E));
        st = cuda_launch_status();
    }

    // ---- phase A: the grouped expert products ---------------------------
    Epilogue act_ep{};
    act_ep.type = gated ? EpilogueActivateType::None : epilogue_of(act);
    const Epilogue no_ep{};
    const EpilogueActivateType gate_act = gate_act_of(act);

    if (is_ok(st)) {
        // FC1: [total, H] × [fc1_width, H]ᵀ -> the route rows, batch-epilogue
        // (or raw for the gated forms, whose combine owns the activation).
        st = moe_grouped_stage(dt,
                               {total, gather, H, fc1_base, fc1_ld, c1, ld1, fc1_out, H, w1dt,
                                act_ep, splits1 > 1 ? plane : nullptr, splits1, fc1b_base,
                                fc1b_ld, chunk1, chunk1 > 0 ? plane : nullptr},
                               group1, static_cast<int>(E), off, mt_off, stream);
    }
    if (is_ok(st) && separate) {
        st = moe_grouped_stage(dt,
                               {total, gather, H, fc3_base, fc3_ld, values, I, I, H, w3dt, no_ep,
                                splits3 > 1 ? plane : nullptr, splits3, fc3b_base, fc3b_ld,
                                chunk3, chunk3 > 0 ? plane : nullptr},
                               group3, static_cast<int>(E), off, mt_off, stream);
    }
    if (is_ok(st) && gated) {
        // One combine over every route row: the two halves are per-route, and
        // the routes are already grouped (the row index is the slot).
        if (separate) {
            st = gate_combine(dt, gate_act, gates, I, values, I, gates, I, total, I,
                              attrs.activation_alpha, attrs.activation_beta,
                              attrs.swiglu_limit, no_ep, false, stream);
        } else if (interleaved) {
            st = gate_combine_pairs(dt, gate_act, gv, 2 * I, gates, I, total, I,
                                    attrs.activation_alpha, attrs.activation_beta,
                                    attrs.swiglu_limit, no_ep, false, stream);
        } else {
            st = gate_combine(dt, gate_act, gv, 2 * I, gv + I, 2 * I, gv, 2 * I, total, I,
                              attrs.activation_alpha, attrs.activation_beta,
                              attrs.swiglu_limit, no_ep, false, stream);
        }
    }
    if (is_ok(st)) {
        // FC2: [total, ld2] × [H, I]ᵀ -> the per-route expert output.
        st = moe_grouped_stage(dt,
                               {total, a2, ld2, fc2_base, fc2_ld, eout, H, H, I, w2dt, no_ep,
                                splits2 > 1 ? plane : nullptr, splits2, fc2b_base, fc2b_ld,
                                chunk2, chunk2 > 0 ? plane : nullptr},
                               group2, static_cast<int>(E), off, mt_off, stream);
    }

    // ---- phase B: the token's routed sum ---------------------------------
    if (is_ok(st)) {
        moe_output_kernel<T><<<static_cast<unsigned>(tokens), kMoeThreads, 0, stream>>>(
            eout, H, slot, route_weight, output.ptr<T>(), output.row_stride_elems(),
            static_cast<int>(k));
        st = cuda_launch_status();
    }

    detail::gemm_workspace_free(ws, stream);
    return st;
}

} // anonymous namespace

Status moe_cuda(const MoEAttributes& attrs, TensorView& output,
                std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    switch (inputs[0].data_type()) {
    case DataType::f32:
        return moe_cuda_impl<float>(attrs, output, inputs, ctx);
    case DataType::f16:
        return moe_cuda_impl<__half>(attrs, output, inputs, ctx);
    default:
        return Status::unsupported;
    }
}

} // namespace nnops::backend::cuda
