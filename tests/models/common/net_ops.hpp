#pragma once

#include "../../common/desc_span_api.hpp"
/// @file net_ops.hpp
/// @brief One-line wrappers around the nnops operators a CNN forward pass
///        needs: shape inference, buffer allocation and execution in one call.
///
/// The model runners read like the PyTorch definition of the network — that is
/// the point. Every wrapper hands back its own activation, so a runner can hold
/// intermediates for the per-layer comparison; the storage under it comes from
/// the free list in model_io.hpp, so a steady-state pass allocates nothing.

#include "nnops/core/openmp_backend.hpp"
#include "pool_arena.hpp"
#include "nnops/ops/activation.hpp"
#include "nnops/ops/clamp.hpp"
#include "nnops/ops/conv2d.hpp"
#include "nnops/ops/depthwise_conv.hpp"
#include "nnops/ops/eltwise.hpp"
#include "nnops/ops/linear.hpp"
#include "nnops/ops/norm.hpp"
#include "nnops/ops/pooling.hpp"

#include "model_check.hpp"
#include "model_io.hpp"
#include "model_prof.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace model {

using nnops::Backend;
using nnops::DataType;
using nnops::TensorDesc;
using nnops::TensorView;

/// Worker count for the runners from NNOPS_MODEL_THREADS, or 0 when the
/// variable is unset — which leaves the context alone, so the default stays the
/// sequential backend (what the runners check against PyTorch) and a bench that
/// installed its own pool keeps it.
///
/// Capped at the fast-core count on a hybrid CPU. An E-core runs AVX2 as two
/// 128-bit halves, so a team sized to every logical CPU leaves the P-cores
/// waiting at each barrier for a worker that is half as fast: MobileNetV2 at
/// 224 on 6 P-cores + 8 E-cores runs 1.7 ms at 5-6 workers, 1.9 at 8 and 2.1 at
/// 20, and the wait costs 79% of all CPU time. The cap is a model-harness
/// policy, not the backend's — one deep GEMM does want them (bench_matmul's
/// N-split reaches 7.2x at 20 workers against 3.7x at 4). NNOPS_MODEL_E_CORES=1
/// turns it off.
inline int model_threads()
{
    static const int n = [] {
        const char* s = std::getenv("NNOPS_MODEL_THREADS");
        if (s == nullptr) { return 0; }
        const long v = std::strtol(s, nullptr, 10);
        if (v <= 0) { return 0; }
        int want = static_cast<int>(v);
        const int fast = nnops::simd::CpuFeatures::get().fast_core_count();
        const char* use_all = std::getenv("NNOPS_MODEL_E_CORES");
        if (fast > 0 && want > fast && (use_all == nullptr || use_all[0] == '0')) {
            want = fast;
        }
        return want;
    }();
    return n;
}

/// The split the runners ask the OpenMP provider for: the provider's own auto
/// policy (equal shares up to the fast-core count, an over-subscribed dynamic
/// grid past it — see openmp_backend.hpp) unless the environment overrides it.
/// NNOPS_MODEL_ITEMS sets the tasks per worker (1 restores the plain static
/// split) and NNOPS_MODEL_SPLIT=dynamic claims items as workers finish.
inline nnops::OpenMPSplit model_split()
{
    static const nnops::OpenMPSplit s = [] {
        nnops::OpenMPSplit out;
        bool explicit_items = false;
        if (const char* v = std::getenv("NNOPS_MODEL_ITEMS")) {
            const long n = std::strtol(v, nullptr, 10);
            if (n > 0) {
                out.items_per_thread = static_cast<int>(n);
                explicit_items = true;
            }
        }
        if (const char* v = std::getenv("NNOPS_MODEL_SPLIT")) {
            if (std::strcmp(v, "dynamic") == 0) {
                out.dynamic = true;
            } else if (!explicit_items) {
                // A stated "static" also pins the item count, which is what
                // keeps the provider's auto policy from over-subscribing.
                out.items_per_thread = 1;
            }
        }
        return out;
    }();
    return s;
}

/// The ComputeContext every wrapper hands to compute(). A model-level bench
/// installs a thread pool here rather than plumbing a context through every
/// wrapper; so does the NNOPS_MODEL_THREADS switch above.
inline nnops::ComputeContext& context()
{
    // Operator scratch comes from this arena; the library itself owns none.
    static nnops::ComputeContext ctx = [] {
        nnops::ComputeContext c;
        nnops::extras::install_pool_arena(c);
        return c;
    }();
    static int installed = -1;
    const int want = model_threads();
    if (want != 0 && want != installed) {
        ctx.cpu = (want > 1) ? nnops::openmp_backend(want, model_split())
                             : nnops::CpuBackend{};
        installed = want;
    }
    return ctx;
}

/// @p dst := @p src for two views of one logical tensor. Row by row, because a
/// view's pitch is its own; this is the `add_to` contract's fill — the operator
/// reads the output buffer's existing content as the residual.
///
/// Over the backend's rows: the copy it replaces (a separate add) was a parallel
/// kernel, so a serial fill would hand the threads' share of one pass back —
/// which at 20 threads is the whole saving. Below @c kSerialBytes a dispatch
/// costs more than the bytes.
inline void copy_like(TensorView& dst, const TensorView& src)
{
    constexpr int64_t kSerialBytes = 64 * 1024;
    const int64_t rows  = src.total_rows();
    const int64_t inner = (rows > 0) ? src.numel() / rows : 0;
    const int64_t esz   = static_cast<int64_t>(nnops::data_type_size(src.data_type()));
    uint8_t* d = dst.ptr<uint8_t>();
    const uint8_t* s = src.ptr<uint8_t>();
    const int64_t d_step = dst.row_stride_elems() * esz;
    const int64_t s_step = src.row_stride_elems() * esz;
    // Tight on both sides: the rows are adjacent in both, so it is one run. The
    // row loop exists for a pitch, and an NHWC residual never has one —
    // without this a 56x56x24 residual is 3136 memcpys of 96 bytes, and the
    // call overhead is most of the copy.
    if (d_step == inner * esz && s_step == inner * esz) {
        std::memcpy(d, s, static_cast<size_t>(inner * rows * esz));
        return;
    }
    const auto copy_row = [&](int64_t r) {
        std::memcpy(d + r * d_step, s + r * s_step, static_cast<size_t>(inner * esz));
    };
    if (src.numel() * esz < kSerialBytes) {
        for (int64_t r = 0; r < rows; ++r) { copy_row(r); }
        return;
    }
    context().cpu.run(0, rows, copy_row);
}

/// Run one operator and hand back its (single) output buffer. @p residual, when
/// given, is the `add_to` seed: the output buffer starts as its value and the
/// operator accumulates into it.
template <class Op>
Buf run(const char* what, Op& op, std::span<const TensorView> inputs,
        const TensorView* residual = nullptr)
{
    ProfScope prof(what);
    std::vector<TensorDesc> in_desc;
    in_desc.reserve(inputs.size());
    for (const auto& v : inputs) { in_desc.push_back(v.desc()); }

    const auto out_desc = op.getOutputTensorDesc(in_desc);
    Buf out = alloc(out_desc[0]);
    if (residual != nullptr) { copy_like(out.view, *residual); }   // add_to seed

    TensorView outputs[] = {out.view};
    require_ok(op.compute(outputs, inputs, context()), what);
    return out;
}

/// The functional-API twin of run() for the fixed-arity conv family: outputs
/// inferred from the descriptors, then the call with an optional trailing bias.
template <class Attrs, class DescFn, class ComputeFn>
Buf run_conv(const char* what, const Attrs& attrs, DescFn desc_fn, ComputeFn compute_fn,
             std::span<const TensorView> inputs, const TensorView* residual = nullptr)
{
    ProfScope prof(what);
    std::vector<TensorDesc> in_desc;
    in_desc.reserve(inputs.size());
    for (const auto& v : inputs) { in_desc.push_back(v.desc()); }

    TensorDesc out_desc;
    require_ok(desc_fn(attrs, in_desc, out_desc), what);
    Buf out = alloc(out_desc);
    if (residual != nullptr) { copy_like(out.view, *residual); }   // add_to seed

    const TensorView bias = inputs.size() > 2 ? inputs[2] : TensorView{};
    require_ok(compute_fn(attrs, out.view, inputs[0], inputs[1], bias, context()), what);
    return out;
}

/// The free-operator twin of run(): a descriptor query and a positional call.
template <class Attrs, class DescFn, class ComputeFn>
Buf run_free(const char* what, const Attrs& attrs, DescFn desc_fn, ComputeFn compute_fn,
             std::span<const TensorView> inputs)
{
    ProfScope prof(what);
    std::vector<TensorDesc> in_desc;
    in_desc.reserve(inputs.size());
    for (const auto& v : inputs) { in_desc.push_back(v.desc()); }

    TensorDesc out_desc;
    require_ok(desc_fn(attrs, in_desc, out_desc), what);
    Buf out = alloc(out_desc);
    require_ok(compute_fn(attrs, out.view, inputs, context()), what);
    return out;
}

namespace detail {

/// One element read as f32 whatever the tensor stores. The load-time weight
/// transforms are the only loops here, so the branch costs nothing.
inline float load_elem(const TensorView& t, int64_t i) noexcept
{
    if (t.data_type() == DataType::f16) {
        return nnops::backend::cpu::half_to_float(t.ptr<nnops::backend::cpu::half>()[i]);
    }
    return t.ptr<float>()[i];
}

/// The inverse: write an element in the tensor's own dtype. The fold computes
/// in f32 and narrows here, so an f16 weight is rounded once, not per tap.
inline void store_elem(TensorView& t, int64_t i, float v) noexcept
{
    if (t.data_type() == DataType::f16) {
        t.ptr<nnops::backend::cpu::half>()[i] = nnops::backend::cpu::float_to_half(v);
    } else {
        t.ptr<float>()[i] = v;
    }
}

/// A filter reordered into the order an NHWC activation reads.
struct WeightCopy {
    std::vector<int64_t> shape;  ///< the source's, to catch a reused address
    Buf buf;
};

/// The copy already made from @p w, or nullptr. Same key and the same guard as
/// folded(): the artifact hands out one view per tensor, so the address
/// identifies it — but only while the tensor is alive, hence the shape check.
inline const TensorView* find_copy(std::map<const void*, WeightCopy>& cache,
                                   const TensorView& w)
{
    auto it = cache.find(w.ptr<float>());
    if (it == cache.end()) { return nullptr; }
    bool same = static_cast<int64_t>(it->second.shape.size()) == w.rank();
    for (int64_t d = 0; same && d < w.rank(); ++d) {
        same = it->second.shape[static_cast<size_t>(d)] == w.shape(d);
    }
    return same ? &it->second.buf.view : nullptr;
}

inline const TensorView& store_copy(std::map<const void*, WeightCopy>& cache,
                                    const TensorView& w, Buf buf)
{
    WeightCopy& slot = cache[w.ptr<float>()];
    slot.shape.assign(w.shape(), w.shape() + w.rank());
    slot.buf = std::move(buf);
    return slot.buf.view;
}

}  // namespace detail

/// The conv filter in TensorFlow's order — torch's [OC, IC/G, KH, KW] to
/// [KH, KW, IC/G, OC] — which is what an NHWC activation reads: the
/// output channel is the contiguous axis, so a B panel is a copy, not a gather.
/// A load-time transform cached per weight buffer, like the Winograd U below.
inline const TensorView& hwio_weight(const TensorView& w)
{
    static std::map<const void*, detail::WeightCopy> cache;
    if (const TensorView* hit = detail::find_copy(cache, w)) { return *hit; }

    const int64_t OC  = w.shape(0);
    const int64_t ICG = w.shape(1);
    const int64_t KH  = w.shape(2);
    const int64_t KW  = w.shape(3);
    TensorDesc d;
    d.rank = 4;
    d.dtype = w.data_type();
    d.layout = nnops::TensorLayout::HWIO;
    d.dims.resize(4);
    d.dims[0] = KH; d.dims[1] = KW; d.dims[2] = ICG; d.dims[3] = OC;
    Buf buf = alloc(d);

    // Writes are the contiguous run, reads are a column of the source: one
    // output channel's K values are ICG·KH·KW apart.
    const int64_t taps = KH * KW;
    for (int64_t t = 0; t < taps; ++t) {
        for (int64_t i = 0; i < ICG; ++i) {
            const int64_t s = i * taps + t;
            const int64_t o = (t * ICG + i) * OC;
            for (int64_t c = 0; c < OC; ++c) {
                detail::store_elem(buf.view, o + c,
                                   detail::load_elem(w, s + c * ICG * taps));
            }
        }
    }
    return detail::store_copy(cache, w, std::move(buf));
}

/// The depthwise filter in TensorFlow's order — torch's [C, 1, KH, KW] to
/// [KH, KW, C] — the order whose tap stride *is* the channel count, so one
/// vector load is one tap of eight channels.
inline const TensorView& hwcm_weight(const TensorView& w)
{
    static std::map<const void*, detail::WeightCopy> cache;
    if (const TensorView* hit = detail::find_copy(cache, w)) { return *hit; }

    const int64_t C  = w.shape(0);
    const int64_t KH = w.shape(2);
    const int64_t KW = w.shape(3);
    TensorDesc d;
    d.rank = 3;
    d.dtype = w.data_type();
    d.layout = nnops::TensorLayout::HWCM;
    d.dims.resize(3);
    d.dims[0] = KH; d.dims[1] = KW; d.dims[2] = C;
    Buf buf = alloc(d);

    const int64_t taps = KH * KW;
    for (int64_t t = 0; t < taps; ++t) {
        for (int64_t c = 0; c < C; ++c) {
            detail::store_elem(buf.view, t * C + c,
                               detail::load_elem(w, c * taps + t));
        }
    }
    return detail::store_copy(cache, w, std::move(buf));
}

/// The Winograd-transformed copy of a 3×3 weight (U = G·g·Gᵀ), made once per
/// weight buffer — the artifact hands out one view per tensor, so the pointer
/// identifies it, and a runner that calls conv2d per layer pays for the
/// transform once.
///
/// The weight's layout picks the U form: OIHW gives the [16][OC][IC/G] form,
/// HWIO the HWIO panels, so an NHWC caller passes the HWIO view
/// (a distinct buffer, hence a distinct cache entry).
inline const TensorView& winograd_weight(const TensorView& w,
                                         const TensorView& x,
                                         const nnops::Conv2DAttributes& attrs)
{
    // Keyed by the weight, the plane and the team: the transform order is baked
    // into U, and the plane and the worker count are both what pick it, so one
    // filter run at two resolutions or two team sizes is two blobs.
    const int64_t plane = x.shape(1) * 100000 + x.shape(2);
    const nnops::ComputeContext& ctx = context();
    const int team = std::max(ctx.cpu.thread_slot_count(), 1);
    static std::map<std::tuple<const void*, int64_t, int>, detail::WeightCopy> cache;
    const auto key =
        std::make_tuple(static_cast<const void*>(w.ptr<float>()), plane, team);
    const auto hit = cache.find(key);
    if (hit != cache.end() &&
        static_cast<int64_t>(hit->second.shape.size()) == w.rank()) {
        bool same = true;
        for (int64_t d = 0; same && d < w.rank(); ++d) {
            same = hit->second.shape[static_cast<size_t>(d)] == w.shape(d);
        }
        if (same) { return hit->second.buf.view; }
    }

    // Two-step prepack: query the U descriptor, allocate it, fill it. The
    // activation rides along so the order can weigh the plane it will run on.
    TensorDesc qd;
    require_ok(nnops::conv2d_prepack_weight_desc(attrs, w, x.desc(), ctx, qd), "conv2d/wino query");
    Buf u = alloc(qd);
    require_ok(nnops::conv2d_prepack_weight(attrs, w, u.view, ctx), "conv2d/wino prepack");

    detail::WeightCopy& slot = cache[key];
    slot.shape.assign(w.shape(), w.shape() + w.rank());
    slot.buf = std::move(u);
    return slot.buf.view;
}

/// Whether the runners prepack their filters — always on, except for the A/B
/// arm that prices it (NNOPS_MODEL_PREPACK=0 hands compute() the raw filter,
/// which packs per call, into the shared arena or per task).
inline bool prepack_enabled()
{
    static const bool on = [] {
        const char* s = std::getenv("NNOPS_MODEL_PREPACK");
        return s == nullptr ||
               (std::strcmp(s, "0") != 0 && std::strcmp(s, "false") != 0);
    }();
    return on;
}

/// A pinned Winograd transform order (2 = F(2,3), 4 = F(4,3)), or 0 for the
/// policy's own choice — the A/B arm that prices the two on a whole model.
inline int64_t winograd_order_override()
{
    static const int64_t order = []() -> int64_t {
        const char* s = std::getenv("NNOPS_MODEL_WINO_ORDER");
        if (s == nullptr) { return 0; }
        const long v = std::strtol(s, nullptr, 10);
        return (v == 2 || v == 4) ? v : 0;
    }();
    return order;
}

/// The im2col route's prepacked filter (PackedHWIO, or the ZA layout
/// PackedHWIOSme on an SME host), made once per weight buffer by the same
/// two-step prepack as the U above. Both im2col drivers — fp and int8 — read
/// the blob in place, so what it removes is the per-call pack: the shared
/// arena copy a fitting weight would otherwise need, and on a starved plane a
/// pack per task.
///
/// The algorithm is pinned to ImplicitGemm so the product is unambiguous: the
/// Winograd branch asks for U, and this branch is the one that asked for panels.
inline const TensorView& packed_weight(const TensorView& w,
                                       const nnops::Conv2DAttributes& attrs)
{
    static std::map<const void*, detail::WeightCopy> cache;
    if (const TensorView* hit = detail::find_copy(cache, w)) { return *hit; }

    nnops::Conv2DAttributes use = attrs;
    use.algorithm = nnops::ConvAlgorithm::ImplicitGemm;
    const nnops::ComputeContext& ctx = context();
    TensorDesc qd;
    // The query answers unsupported when the filter has no packed form: a 3x3
    // over at most four channels is convoluted in place by the direct route, so
    // the raw filter is what compute() wants.
    if (!nnops::is_ok(nnops::conv2d_prepack_weight_desc(use, w, std::nullopt, ctx, qd)) ||
        qd.rank < 2) {
        return w;
    }
    Buf blob = alloc(qd, w.quant_params());
    require_ok(nnops::conv2d_prepack_weight(use, w, blob.view, ctx), "conv2d packed prepack");

    return detail::store_copy(cache, w, std::move(blob));
}

/// NNOPS_MODEL_PROF=shape: one profile row per layer shape, so a per-layer
/// table lines up with another framework's per-node profile.
inline bool prof_per_shape()
{
    static const bool on = [] {
        const char* v = std::getenv("NNOPS_MODEL_PROF");
        return v != nullptr && std::strcmp(v, "shape") == 0;
    }();
    return on;
}

/// Run a conv on the weight it should take: Winograd reads the transformed U
/// when the geometry pays for it, the im2col route its packed filter otherwise.
/// Shape inference always reads the raw weight, so it is queried first — only
/// compute() sees the prepacked form.
inline Buf conv2d_run(const TensorView& x, const TensorView& w,
                      const TensorView* b, const nnops::Conv2DAttributes& attrs,
                      const char* wino_row = "conv2d/wino",
                      const char* gemm_row = "conv2d/im2col",
                      const TensorView* residual = nullptr)
{
    // The layout of the activation picks the filter order: torch's OIHW for a
    // Dense input, HWIO for an NHWC one. Both read the same numbers —
    // the copy is a load-time transform, cached per weight buffer.
    const TensorView wl =
        nnops::is_channel_last(x.layout()) ? hwio_weight(w) : w;
    // A residual rides the conv instead of a separate add: the operator reads
    // the output buffer's own content, so the caller fills it first and what
    // disappears is one whole read-modify-write pass over the output.
    nnops::Conv2DAttributes use = attrs;
    if (residual != nullptr) { use.add_to = true; }
    // Channel-last: [N, H, W, C].
    const bool wino =
        nnops::winograd_applicable(use, x.shape(3) / use.groups, x.shape(1), x.shape(2));
    use.algorithm = wino ? nnops::ConvAlgorithm::Winograd
                         : nnops::ConvAlgorithm::ImplicitGemm;
    if (wino && winograd_order_override() != 0) {
        use.winograd_order =
            static_cast<nnops::WinogradOrder>(winograd_order_override());
    }
    // The route is in the row name, so the profile can price the two against
    // each other just by reading the table. A fused caller renames the rows, so
    // a folded conv and a plain one do not share a line.
    std::string shape_row;
    if (prof_per_shape()) {
        // The converted filter is HWIO, the raw one OIHW.
        const bool hwio = wl.layout() == nnops::TensorLayout::HWIO;
        char text[96];
        std::snprintf(text, sizeof text, "conv k%llds%lld @%lld %lld->%lld g%lld%s",
                      static_cast<long long>(hwio ? wl.shape(0) : wl.shape(2)),
                      static_cast<long long>(use.stride[0]),
                      static_cast<long long>(x.shape(1)),
                      static_cast<long long>(x.shape(3) / use.groups),
                      static_cast<long long>(hwio ? wl.shape(3) : wl.shape(0)),
                      static_cast<long long>(use.groups),
                      residual != nullptr ? "+add" : "");
        shape_row = text;
    }
    ProfScope prof(prof_per_shape() ? shape_row.c_str()
                                    : (wino ? wino_row : gemm_row));
    const TensorView u = wino ? winograd_weight(wl, x, use)
                              : (prepack_enabled() ? packed_weight(wl, use) : wl);

    TensorDesc in_desc[3] = {x.desc(), wl.desc()};
    TensorView in[3] = {x, u};
    size_t n = 2;
    if (b) {
        in_desc[n] = b->desc();
        in[n++] = *b;
    }
    TensorDesc out_desc;
    require_ok(nnops::conv2d_output_desc(use, {in_desc, n}, out_desc), "conv2d");
    Buf out = alloc(out_desc);
    if (residual != nullptr) { copy_like(out.view, *residual); }
    const TensorView bias = n > 2 ? in[2] : TensorView{};
    require_ok(nnops::conv2d(use, out.view, in[0], in[1], bias, context()), "conv2d");
    return out;
}

inline Buf conv2d(const TensorView& x, const TensorView& w, const TensorView& b,
                  int64_t kernel, int64_t stride, int64_t pad,
                  int64_t groups = 1)
{
    nnops::Conv2DAttributes attrs;
    attrs.kernel_size = {kernel, kernel};
    attrs.stride = {stride, stride};
    attrs.padding = {pad, pad};
    attrs.groups = groups;
    return conv2d_run(x, w, &b, attrs);
}

/// Convolution with no bias (every conv in these networks is followed by a
/// BatchNorm, which carries the shift).
inline Buf conv2d(const TensorView& x, const TensorView& w,
                  int64_t kernel, int64_t stride, int64_t pad,
                  int64_t groups = 1)
{
    nnops::Conv2DAttributes attrs;
    attrs.kernel_size = {kernel, kernel};
    attrs.stride = {stride, stride};
    attrs.padding = {pad, pad};
    attrs.groups = groups;
    return conv2d_run(x, w, nullptr, attrs);
}

/// The depthwise filter in the order @p x's layout reads: torch's
/// [C, 1, KH, KW] as it is for a Dense activation, HWCM [KH, KW, C] for an NHWC
/// one. Either way no prepack step is involved.
inline TensorView depthwise_weight(const TensorView& x, const TensorView& w)
{
    return nnops::is_channel_last(x.layout()) ? hwcm_weight(w) : w;
}

/// Depthwise 2D convolution. The torch weight [C, 1, KH, KW] and bias [C] go in
/// as they are: a Dense input takes the raw filter, with no prepack.
inline Buf depthwise_conv(const TensorView& x, const TensorView& w, const TensorView& b,
                          int64_t kernel, int64_t stride, int64_t pad)
{
    nnops::DepthwiseConvAttributes attrs;
    attrs.kernel_size = {1, kernel, kernel};
    attrs.stride = {1, stride, stride};
    attrs.padding = {0, pad, pad};
    const TensorView in[] = {x, depthwise_weight(x, w), b};
    return run_conv("depthwise_conv", attrs, [](auto& a, std::span<const TensorDesc> d, TensorDesc& o) { return nnops::depthwise_conv_output_desc(a, d, o); },
                    nnops::depthwise_conv, in);
}

inline Buf depthwise_conv(const TensorView& x, const TensorView& w,
                          int64_t kernel, int64_t stride, int64_t pad)
{
    nnops::DepthwiseConvAttributes attrs;
    attrs.kernel_size = {1, kernel, kernel};
    attrs.stride = {1, stride, stride};
    attrs.padding = {0, pad, pad};
    const TensorView in[] = {x, depthwise_weight(x, w)};
    return run_conv("depthwise_conv", attrs, [](auto& a, std::span<const TensorDesc> d, TensorDesc& o) { return nnops::depthwise_conv_output_desc(a, d, o); },
                    nnops::depthwise_conv, in);
}

inline Buf batch_norm(const TensorView& x, const TensorView& scale,
                      const TensorView& bias, const TensorView& mean,
                      const TensorView& var, float eps = 1e-5f)
{
    nnops::NormAttributes attrs;
    attrs.type = nnops::NormType::BatchNorm;
    attrs.epsilon = eps;
    const TensorView in[] = {x, scale, bias, mean, var};
    return run_free("batch_norm", attrs, [](auto& a, std::span<const TensorDesc> d, TensorDesc& o) { return nnops::norm_output_desc(a, d, o); },
                    [](const nnops::NormAttributes& a, TensorView& o,
                       std::span<const TensorView> i, const nnops::ComputeContext& ctx) {
                        nnops::NormInputs n;
                        n.input = i[0];
                        n.scale = i[1];
                        n.bias = i[2];
                        n.mean = i[3];
                        n.variance = i[4];
                        return nnops::norm(a, o, n, ctx);
                    },
                    in);
}

inline Buf relu(const TensorView& x)
{
    nnops::ActivationAttributes attrs;
    attrs.type = nnops::ActivationType::Relu;
    const TensorView in[] = {x};
    return run_free("relu", attrs, [](auto& a, std::span<const TensorDesc> d, TensorDesc& o) { return nnops::activation_output_desc(a, d, o); },
                    [](const nnops::ActivationAttributes& a, TensorView& o,
                       std::span<const TensorView> i, const nnops::ComputeContext& ctx) {
                        return nnops::activation(a, o, i[0], {}, ctx);
                    },
                    in);
}

/// ReLU6 — as PyTorch defines it, a clamp to [0, 6].
inline Buf relu6(const TensorView& x)
{
    nnops::ClampAttributes attrs;
    attrs.min_val = 0.0f;
    attrs.max_val = 6.0f;
    const TensorView in[] = {x};
    return run_free("relu6", attrs, [](auto& a, std::span<const TensorDesc> d, TensorDesc& o) { return nnops::clamp_output_desc(a, d, o); },
                    [](const nnops::ClampAttributes& a, TensorView& o,
                       std::span<const TensorView> i, const nnops::ComputeContext& ctx) {
                        return nnops::clamp(a, o, i[0], ctx);
                    },
                    in);
}

// ============================================================
// conv -> BatchNorm -> activation as one operator call
// ============================================================
//
// A torchvision BatchNorm is a per-channel affine on the conv's output:
//
//   y = gamma * (conv(x, w) - mean) / sqrt(var + eps) + beta
//     = conv(x, w * s) + t,   s = gamma / sqrt(var + eps),   t = beta - mean * s
//
// so for inference it folds into the weight and a bias — exactly, up to the
// rounding order. What that buys is not arithmetic but the two extra passes:
// the activation then rides the conv's write-back as its epilogue, and the BN
// never makes a round trip through memory at all.
//
// The fold is a load-time transform, and a runner calls the fused wrapper once
// per layer per forward, so it is cached per weight buffer — the same reasoning
// as winograd_weight()'s U cache.

/// The four tensors of a BatchNorm, plus epsilon. By value: the artifact hands
/// out one view per tensor and they must outlive the fold.
struct BatchNormParams {
    TensorView gamma;
    TensorView beta;
    TensorView mean;
    TensorView var;
    float eps = 1e-5f;
};

/// torchvision's BatchNorm tensor names, under a module prefix.
inline BatchNormParams batch_norm_params(const ModelArtifact& m,
                                         const std::string& prefix)
{
    return {m.at(prefix + ".weight"), m.at(prefix + ".bias"),
            m.at(prefix + ".running_mean"), m.at(prefix + ".running_var"), 1e-5f};
}

inline Buf batch_norm(const TensorView& x, const BatchNormParams& bn)
{
    return batch_norm(x, bn.gamma, bn.beta, bn.mean, bn.var, bn.eps);
}

/// True when the runners should fold (NNOPS_MODEL_FUSE=0 is the unfused
/// baseline: conv -> batch_norm -> activation as three separate calls).
inline bool fuse_enabled()
{
    static const bool on = [] {
        const char* s = std::getenv("NNOPS_MODEL_FUSE");
        return !(s != nullptr &&
                 (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0));
    }();
    return on;
}

namespace detail {

/// A 1-D buffer over @p values — the folded bias, and nothing else so far. The
/// values are f32 (the fold computes there); @p dt is the buffer's own dtype,
/// so an f16 graph gets an f16 bias and rounds once.
inline Buf make_vector(std::vector<float> values, DataType dt = DataType::f32)
{
    Buf b;
    const int64_t n = static_cast<int64_t>(values.size());
    const size_t bytes = static_cast<size_t>(n) *
                         (dt == DataType::f16 ? sizeof(nnops::backend::cpu::half)
                                              : sizeof(float));
    b.data.assign((bytes + sizeof(float) - 1) / sizeof(float), 0.0f);
    const int64_t shape[] = {n};
    b.view = TensorView(shape, dt, b.data.data());
    for (int64_t i = 0; i < n; ++i) {
        store_elem(b.view, i, values[static_cast<size_t>(i)]);
    }
    return b;
}

/// A conv+BN pair folded into the weight it should be called with: the scaled
/// filter and the shift as a bias vector.
struct Folded {
    Buf weight;
    Buf bias;
    // What the fold was made from. The cache is keyed on the weight's address,
    // and an address is only unique while the tensor is alive: a caller who
    // frees one model and loads another can see the same pointer. Rebuild
    // rather than hand back a fold of somebody else's filter.
    std::vector<int64_t> shape;
    const void* bn_key[4] = {nullptr, nullptr, nullptr, nullptr};
};

inline const Folded& folded(const TensorView& w, const BatchNormParams& bn)
{
    static std::map<const void*, Folded> cache;
    const void* bn_key[4] = {bn.gamma.ptr<float>(), bn.beta.ptr<float>(),
                             bn.mean.ptr<float>(), bn.var.ptr<float>()};
    auto it = cache.find(w.ptr<float>());
    if (it != cache.end()) {
        bool same = it->second.shape.size() == static_cast<size_t>(w.rank());
        for (int64_t d = 0; same && d < w.rank(); ++d) {
            same = it->second.shape[static_cast<size_t>(d)] == w.shape(d);
        }
        for (int i = 0; same && i < 4; ++i) { same = it->second.bn_key[i] == bn_key[i]; }
        if (same) { return it->second; }
    }

    // Output channel block: OC filters for a conv, one filter per channel for
    // depthwise (OC == C there), so the loop covers both.
    const int64_t oc   = w.shape(0);
    const float* gamma = bn.gamma.ptr<float>();
    const float* beta  = bn.beta.ptr<float>();
    const float* mean  = bn.mean.ptr<float>();
    const float* var   = bn.var.ptr<float>();

    Folded f;
    f.weight = alloc(w.desc());
    // Elements, not the buffer's float words: an f16 filter stores two elements
    // per word, so `data.size() / oc` would halve the stride.
    const int64_t per = w.numel() / oc;
    std::vector<float> bias(static_cast<size_t>(oc));
    for (int64_t o = 0; o < oc; ++o) {
        const float s = gamma[o] / std::sqrt(var[o] + bn.eps);
        for (int64_t i = 0; i < per; ++i) {
            store_elem(f.weight.view, o * per + i,
                       load_elem(w, o * per + i) * s);
        }
        bias[static_cast<size_t>(o)] = beta[o] - mean[o] * s;
    }
    f.bias = make_vector(std::move(bias), w.data_type());
    f.shape.assign(w.rank(), 0);
    for (int64_t d = 0; d < w.rank(); ++d) { f.shape[static_cast<size_t>(d)] = w.shape(d); }
    for (int i = 0; i < 4; ++i) { f.bn_key[i] = bn_key[i]; }
    cache[w.ptr<float>()] = std::move(f);
    return cache[w.ptr<float>()];
}

}  // namespace detail

/// conv -> BatchNorm -> @p act in one call: BN folded into the weight and bias,
/// @p act (Relu / Relu6 / None) riding the conv's epilogue. None is the
/// projection case — conv+BN only, which still merges two passes into one.
inline Buf conv2d_bn_act(const TensorView& x, const TensorView& w,
                         const BatchNormParams& bn,
                         nnops::EpilogueActivateType act,
                         int64_t kernel, int64_t stride, int64_t pad,
                         int64_t groups = 1,
                         const TensorView* residual = nullptr,
                         bool residual_pre_act = false)
{
    nnops::Conv2DAttributes attrs;
    attrs.kernel_size = {kernel, kernel};
    attrs.stride = {stride, stride};
    attrs.padding = {pad, pad};
    attrs.groups = groups;
    attrs.epilogue.type = act;
    // ResNet's `relu(conv + shortcut)`: the residual joins the accumulator
    // before the activation, so the relu is the conv's epilogue rather than a
    // separate pass over the output.
    attrs.residual_pre_activation = residual_pre_act;
    const detail::Folded& f = detail::folded(w, bn);
    return conv2d_run(x, f.weight.view, &f.bias.view, attrs,
                      "conv2d_fused/wino", "conv2d_fused/im2col", residual);
}

/// Depthwise conv -> BatchNorm -> @p act in one call. The filter is [C, 1, KH,
/// KW] and the BN is per channel, which is exactly the filter's own axis.
inline Buf depthwise_bn_act(const TensorView& x, const TensorView& w,
                            const BatchNormParams& bn,
                            nnops::EpilogueActivateType act,
                            int64_t kernel, int64_t stride, int64_t pad,
                            const TensorView* residual = nullptr)
{
    nnops::DepthwiseConvAttributes attrs;
    attrs.kernel_size = {1, kernel, kernel};
    attrs.stride = {1, stride, stride};
    attrs.padding = {0, pad, pad};
    attrs.epilogue.type = act;
    if (residual != nullptr) { attrs.add_to = true; }
    const detail::Folded& f = detail::folded(w, bn);
    const TensorView in[] = {x, depthwise_weight(x, f.weight.view), f.bias.view};
    return run_conv("depthwise_fused", attrs, [](auto& a, std::span<const TensorDesc> d, TensorDesc& o) { return nnops::depthwise_conv_output_desc(a, d, o); },
                    nnops::depthwise_conv, in, residual);
}

inline Buf add(const TensorView& a, const TensorView& b)
{
    nnops::EltwiseAttributes attrs;
    attrs.type = nnops::EltwiseType::Add;
    const TensorView in[] = {a, b};
    return run_free("add", attrs, [](auto& a, std::span<const TensorDesc> d, TensorDesc& o) { return nnops::eltwise_output_desc(a, d, o); },
                    [](const nnops::EltwiseAttributes& e, TensorView& o,
                       std::span<const TensorView> i, const nnops::ComputeContext& ctx) {
                        return nnops::eltwise(e, o, i[0], i[1], ctx);
                    },
                    in);
}

/// MaxPool2d on the tensor as it is: the pooling operator takes NHWC activations,
/// so the runner's layout carries through.
inline Buf max_pool(const TensorView& x, int64_t kernel, int64_t stride,
                    int64_t pad)
{
    nnops::PoolingAttributes attrs;
    attrs.type = nnops::PoolingType::Max;
    attrs.kernel_shape = {1, kernel, kernel};
    attrs.stride = {1, stride, stride};
    attrs.padding = {0, pad, pad};
    const TensorView in[] = {x};
    return run_free("max_pool", attrs, [](auto& a, std::span<const TensorDesc> d, TensorDesc& o) { return nnops::pooling_output_desc(a, d, o); },
                    [](const nnops::PoolingAttributes& a, TensorView& o,
                       std::span<const TensorView> i, const nnops::ComputeContext& ctx) {
                        return nnops::pooling(a, o, i[0], ctx);
                    },
                    in);
}

/// Average over the whole spatial extent (PyTorch's AdaptiveAvgPool2d(1)) —
/// the pooling operator's global mode, one call instead of a mean per axis.
inline Buf global_avg_pool(const TensorView& x)
{
    nnops::PoolingAttributes attrs;
    attrs.type = nnops::PoolingType::Average;
    attrs.global = true;
    const TensorView in[] = {x};
    return run_free("global_avg_pool", attrs, [](auto& a, std::span<const TensorDesc> d, TensorDesc& o) { return nnops::pooling_output_desc(a, d, o); },
                    [](const nnops::PoolingAttributes& a, TensorView& o,
                       std::span<const TensorView> i, const nnops::ComputeContext& ctx) {
                        return nnops::pooling(a, o, i[0], ctx);
                    },
                    in);
}

/// The Linear weight packed once, for compute() to read in place — the same
/// two-step contract and the same pointer-keyed cache as the conv filters
/// above. What it removes is the per-call RHS pack: every forward would
/// otherwise repack the whole [N, K] weight into the GEMM's uniform panels.
///
/// A weight with no packed form (u8, bf16, or an integer type other than s8)
/// comes back raw, which is what compute() takes anyway; f32, f16, s8 and the
/// Q4 block formats pack. An s8 weight packs here too, but only an s8
/// activation may hand the result to compute().
inline const TensorView& packed_linear_weight(const TensorView& w)
{
    static std::map<const void*, detail::WeightCopy> cache;
    if (const TensorView* hit = detail::find_copy(cache, w)) { return *hit; }

    const nnops::LinearAttributes attrs;
    TensorDesc q;
    // A weight with no packed form answers unsupported and carries no shape.
    if (!is_ok(nnops::linear_prepack_weight_desc(attrs, w, context(), q)) || q.rank < 2) {
        return w;
    }

    Buf blob = alloc(q, w.quant_params());
    TensorView pack = blob.view;
    require_ok(nnops::linear_prepack_weight(attrs, w, pack, context()), "packed_linear_weight");

    return detail::store_copy(cache, w, std::move(blob));
}

inline Buf linear(const TensorView& x, const TensorView& w, const TensorView& b)
{
    // Shape inference reads the raw weight's [N, K]; only the call sees the
    // panels — the descriptor leads with N, so the output shape is the same.
    const TensorView wl = prepack_enabled() ? packed_linear_weight(w) : w;
    const TensorView in[] = {x, wl, b};
    return run_conv("linear", nnops::LinearAttributes{}, [](auto& a, std::span<const TensorDesc> d, TensorDesc& o) { return nnops::linear_output_desc(a, d, o); },
                    nnops::linear, in);
}

/// A [N, C, 1, 1] pooled tensor seen as [N, C] — the reshape is a no-op on
/// contiguous data, and Linear takes its reduction over the last axis. A global
/// pool has one pixel, so [N][1][1][C] is [N][C] too.
inline TensorView flatten_to_2d(TensorView& pooled)
{
    const int64_t shape[] = {pooled.shape(0), pooled.shape(pooled.rank() - 1)};
    return TensorView(shape, pooled.data_type(), pooled.ptr<uint8_t>());
}

/// @p x — [N, C, H, W] — with its pixels on the inside, the graph boundary of an
/// NHWC run. Copied channel by channel: the artifact's tensors are NCHW, and
/// this runs once per forward on the 3×224×224 input.
inline Buf to_channel_last(const TensorView& x)
{
    const int64_t N = x.shape(0), C = x.shape(1);
    const int64_t H = x.shape(2), W = x.shape(3);
    TensorDesc d;
    d.rank = 4;
    d.dtype = x.data_type();
    d.layout = nnops::TensorLayout::NHWC;
    d.dims.resize(4);
    // Channel-last dims: the storage order is the logical order.
    d.dims[0] = N; d.dims[1] = H; d.dims[2] = W; d.dims[3] = C;
    Buf out = alloc(d);

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            const int64_t s = (n * C + c) * H * W;
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t w = 0; w < W; ++w) {
                    detail::store_elem(out.view, ((n * H + h) * W + w) * C + c,
                                       detail::load_elem(x, s + h * W + w));
                }
            }
        }
    }
    return out;
}

/// The inverse, for a comparison against the NCHW checkpoints in the artifact.
/// Verification only — a timed pass does not call it.
inline Buf channel_first_copy_of(const TensorView& x)
{
    // x is channel-last: [N, H, W, C].
    const int64_t N = x.shape(0), C = x.shape(x.rank() - 1);
    const int64_t H = x.shape(1), W = x.shape(2);
    const int64_t shape[] = {N, C, H, W};
    TensorDesc d;
    d.rank = 4;
    d.dtype = x.data_type();
    d.layout = nnops::TensorLayout::Dense;
    d.dims.resize(4);
    d.dims[0] = N; d.dims[1] = C; d.dims[2] = H; d.dims[3] = W;
    Buf out = alloc(d);

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            const int64_t o = (n * C + c) * H * W;
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t w = 0; w < W; ++w) {
                    detail::store_elem(out.view, o + h * W + w,
                                       detail::load_elem(x, ((n * H + h) * W + w) * C + c));
                }
            }
        }
    }
    return out;
}

/// Compare @p actual against the artifact's NCHW @p expected, reordering the NHWC
/// activation first — every checkpoint in an artifact is NCHW.
inline void compare_checkpoint(ModelCheck& check, const std::string& name,
                               const TensorView& actual, const TensorView& expected)
{
    if (actual.layout() == nnops::TensorLayout::NHWC) {
        // The conversion's cost belongs to the check, so the profiler sees it
        // in (other) only on a verification pass — but it is a full transpose
        // of every activation, so a disabled check has to skip it, not just
        // skip the sweep it feeds (0.6 ms of a 3.2 ms MobileNetV2 pass at 20
        // threads, all of it charged to the NHWC arm).
        if (!check.enabled()) { return; }
        const Buf channel_first = channel_first_copy_of(actual);
        check.compare(name, channel_first.view, expected);
        return;
    }
    check.compare(name, actual, expected);
}

}  // namespace model
