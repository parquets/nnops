/// @file test_rnn.cpp
/// @brief Unit tests for the recurrent family — RNN, GRU and LSTM.
///
/// Every operator is compared against `reference::*_ref`, a scalar transcription
/// of the ONNX equations in its own translation unit, so agreement is evidence
/// about the math rather than about a shared bug. The cases then walk the axes
/// the fused kernel forks on:
///
///  - hidden widths that are and are not multiples of 8 (the interleave pads to
///    blocks of eight, so H % 8 is where a Y store can run off the caller's row);
///  - forward, reverse and bidirectional (the reverse timeline is chunked
///    downwards, and its Y rows are indexed by the real t);
///  - sequence_lens, including a length of 0 (a row that never steps, whose
///    final state is zeroed) and a padded tail (whose Y rows are zero);
///  - bias, initial_h and initial_c as optional inputs, plus the LSTM's optional
///    Y_c and a run with no Y at all;
///  - GRU linear_before_reset both ways — that is a different accumulation, not
///    a different flop count;
///  - input_forget and clip, the two attributes that change the gate arithmetic;
///  - H past the k-block cap, so the recurrent product is split in k;
///  - f16, where the gate buffer itself is half precision;
///  - pitched X and Y, since both are read and written by row stride;
///  - a one-row batch, which takes the matrix-vector route for the recurrent
///    product (a sub-panel width, a k split, and several column blocks);
///  - a single step (T = 1), where Y and Y_h collapse onto each other and the
///    sequence machinery has nothing to iterate over;
///  - a threaded run, compared against the sequential one.

#include "nnops/nnops.hpp"

#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"
#include "common/test_helpers.hpp"

#include "nnops/core/openmp_backend.hpp"
#include "nnops/detail/validate.hpp"
#include "ops/validate_api.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>
#include "common/cuda_test_helper.hpp"
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include "common/cuda_test_helper.hpp"

using namespace nnops;

namespace {

RecurrentInputs recurrent_inputs(std::span<const TensorView> in)
{
    RecurrentInputs r;
    if (in.size() > 0) { r.x = in[0]; }
    if (in.size() > 1) { r.w = in[1]; }
    if (in.size() > 2) { r.r = in[2]; }
    if (in.size() > 3) { r.b = in[3]; }
    if (in.size() > 4) { r.sequence_lens = in[4]; }
    if (in.size() > 5) { r.initial_h = in[5]; }
    if (in.size() > 6) { r.initial_c = in[6]; }
    if (in.size() > 7) { r.p = in[7]; }
    return r;
}

std::vector<TensorDesc> rnn_desc(const RnnAttributes& a, std::span<const TensorDesc> in)
{
    TensorDesc y, yh;
    if (!is_ok(rnn_output_desc(a, in, y, yh))) { return {}; }
    return {y, yh};
}

std::vector<TensorDesc> gru_desc(const GruAttributes& a, std::span<const TensorDesc> in)
{
    TensorDesc y, yh;
    if (!is_ok(gru_output_desc(a, in, y, yh))) { return {}; }
    return {y, yh};
}

std::vector<TensorDesc> lstm_desc(const LstmAttributes& a, std::span<const TensorDesc> in)
{
    TensorDesc y, yh, yc;
    if (!is_ok(lstm_output_desc(a, in, y, yh, yc))) { return {}; }
    return {y, yh, yc};
}

Status rnn_run(const RnnAttributes& a, std::span<TensorView> outs,
               std::span<const TensorView> ins, const ComputeContext& ctx = {})
{
    return rnn(a, outs[0], outs[1], recurrent_inputs(ins), ctx);
}

Status gru_run(const GruAttributes& a, std::span<TensorView> outs,
               std::span<const TensorView> ins, const ComputeContext& ctx = {})
{
    return gru(a, outs[0], outs[1], recurrent_inputs(ins), ctx);
}

Status lstm_run(const LstmAttributes& a, std::span<TensorView> outs,
                std::span<const TensorView> ins, const ComputeContext& ctx = {})
{
    static TensorView no_cell{};
    TensorView& yc = outs.size() > 2 ? outs[2] : no_cell;
    return lstm(a, outs[0], outs[1], yc, recurrent_inputs(ins), ctx);
}

/// One adapter per operator, so the prepack template below stays generic over
/// the free-function surface the three now share.
struct Rnn {
    using Attrs = RnnAttributes;
    static Status run(const Attrs& a, std::span<TensorView> outs,
                      std::span<const TensorView> ins, const ComputeContext& ctx) {
        return rnn_run(a, outs, ins, ctx);
    }
    static Status prepack_desc(const Attrs& a, std::span<const TensorView> ins,
                               const ComputeContext& ctx, TensorDesc& out) {
        return rnn_prepack_weight_desc(a, recurrent_inputs(ins), ctx, out);
    }
    static Status prepack(const Attrs& a, std::span<const TensorView> ins, TensorView& dst,
                          const ComputeContext& ctx) {
        return rnn_prepack_weight(a, recurrent_inputs(ins), dst, ctx);
    }
};

struct Gru {
    using Attrs = GruAttributes;
    static Status run(const Attrs& a, std::span<TensorView> outs,
                      std::span<const TensorView> ins, const ComputeContext& ctx) {
        return gru_run(a, outs, ins, ctx);
    }
    static Status prepack_desc(const Attrs& a, std::span<const TensorView> ins,
                               const ComputeContext& ctx, TensorDesc& out) {
        return gru_prepack_weight_desc(a, recurrent_inputs(ins), ctx, out);
    }
    static Status prepack(const Attrs& a, std::span<const TensorView> ins, TensorView& dst,
                          const ComputeContext& ctx) {
        return gru_prepack_weight(a, recurrent_inputs(ins), dst, ctx);
    }
};

struct Lstm {
    using Attrs = LstmAttributes;
    static Status run(const Attrs& a, std::span<TensorView> outs,
                      std::span<const TensorView> ins, const ComputeContext& ctx) {
        return lstm_run(a, outs, ins, ctx);
    }
    static Status prepack_desc(const Attrs& a, std::span<const TensorView> ins,
                               const ComputeContext& ctx, TensorDesc& out) {
        return lstm_prepack_weight_desc(a, recurrent_inputs(ins), ctx, out);
    }
    static Status prepack(const Attrs& a, std::span<const TensorView> ins, TensorView& dst,
                          const ComputeContext& ctx) {
        return lstm_prepack_weight(a, recurrent_inputs(ins), dst, ctx);
    }
};

}  // namespace

using nnops::test::XorShift128;

// Test-local declarations; the references are defined in their own unit.
namespace nnops::backend::cpu::reference {
void rnn_ref(const RnnAttributes&, std::span<TensorView>, std::span<const TensorView>);
void gru_ref(const GruAttributes&, std::span<TensorView>, std::span<const TensorView>);
void lstm_ref(const LstmAttributes&, std::span<TensorView>, std::span<const TensorView>);
}  // namespace nnops::backend::cpu::reference

namespace ref = nnops::backend::cpu::reference;

namespace {

using nnops::backend::cpu::bfloat16;
using nnops::backend::cpu::half;
using nnops::simd::s_load;
using nnops::simd::s_store;

/// f32's GEMM reorders the sums and the f16 route rounds the gate buffer, so the
/// two get different bars; both are absolute against a reference on the same
/// inputs.
constexpr float kF32Tol = 2e-4f;

using nnops::test::dt_of;

template <typename T>
void fill_random(std::vector<T>& v, XorShift128& rng, float lo = -1.0f, float hi = 1.0f) {
    for (auto& e : v) { s_store(&e, rng.next_float(lo, hi)); }
}

template <typename T>
float max_diff(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) { return 1e30f; }
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(s_load(&a[i]) - s_load(&b[i])));
    }
    return m;
}

/// One case's shapes and optional-input mask. Times are small on purpose: the
/// reference costs T·B·G·H·(I+H) and nothing here needs a long sequence.
struct Geo {
    int64_t T = 4, B = 2, I = 3, H = 6;
    RnnDirection dir = RnnDirection::Forward;
    bool bias = true;
    bool seq = false;
    bool h0 = false;
    bool c0 = false;
    bool want_y = true;
    bool want_yc = true;
    /// Extra elements at the end of each X and Y row, so both views are pitched
    /// the way a slice of a larger tensor is. The padding is filled like data and
    /// every output comparison covers it: a write past a row shows up.
    int64_t pad = 0;
    uint64_t seed = 11;
    /// W and R are s8 with one symmetric scale per gate row — the W8A8 route.
    /// The reference sees them dequantized, so it agrees to the activation
    /// quantisation's own error rather than to the packing.
    bool q8 = false;
    /// A multiplier on the quantized weights' row scales. At a wide hidden size
    /// the random weights drive every tanh into its flat region, where the
    /// quantisation noise of a 520-term product is amplified; a smaller scale
    /// keeps the case linear so the tolerance stays meaningful.
    float q8_wscale = 1.0f;
    /// X arrives as s8 with a per-row scale table instead of floating point.
    bool x_s8 = false;
};

/// Owns every operand of one run and the views over them.
template <typename T>
struct Fixture {
    std::vector<T> x, w, r, b, h0, c0;
    std::vector<int32_t> seq;
    std::vector<T> y, yh, yc;
    std::vector<TensorView> ins, outs;
    // The quantized route's storage: s8 bytes and their per-row scales, with
    // `w`/`r`/`xd` holding the dequantized values the reference reads.
    std::vector<int8_t> wq, rq, xq;
    std::vector<float> wscale, rscale, xscale;
    std::vector<T> xd;
    TensorView x_ref_view;
    std::vector<TensorView> ins_ref;

    void build(RecurrentMode mode, const Geo& g) {
        const DataType dt = dt_of<T>();
        const int64_t G = recurrent_gates(mode);
        const int64_t D = rnn_num_directions(g.dir);
        const bool lstm = mode == RecurrentMode::Lstm;

        const int64_t xw = g.I + g.pad;
        const int64_t yw = g.H + g.pad;
        const int64_t esz = static_cast<int64_t>(sizeof(T));

        x.assign(static_cast<size_t>(g.T * g.B * xw), T{});
        w.assign(static_cast<size_t>(D * G * g.H * g.I), T{});
        r.assign(static_cast<size_t>(D * G * g.H * g.H), T{});
        b.assign(g.bias ? static_cast<size_t>(D * 2 * G * g.H) : 0, T{});
        h0.assign(g.h0 ? static_cast<size_t>(D * g.B * g.H) : 0, T{});
        c0.assign(g.c0 ? static_cast<size_t>(D * g.B * g.H) : 0, T{});
        seq.assign(g.seq ? static_cast<size_t>(g.B) : 0, 0);
        y.assign(static_cast<size_t>(g.T * D * g.B * yw), T{});
        yh.assign(static_cast<size_t>(D * g.B * g.H), T{});
        yc.assign(lstm ? static_cast<size_t>(D * g.B * g.H) : 0, T{});

        XorShift128 rng(g.seed);
        fill_random(x, rng);
        // Weights in [-0.5, 0.5) so the gate pre-activations stay off the
        // sigmoid's and tanh's flat regions at the widths used here.
        fill_random(w, rng, -0.5f, 0.5f);
        fill_random(r, rng, -0.5f, 0.5f);
        fill_random(b, rng);
        fill_random(h0, rng);
        fill_random(c0, rng);
        for (auto& s : seq) {
            s = static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(g.T + 1));
        }
        if (seq.size() > 1) { seq[0] = 0; }  // a row that never steps, always

        int64_t s_x[3] = {g.T, g.B, g.I};
        int64_t s_w[3] = {D, G * g.H, g.I};
        int64_t s_r[3] = {D, G * g.H, g.H};
        int64_t s_b[2] = {D, 2 * G * g.H};
        int64_t s_s[1] = {g.B};
        int64_t s_h[3] = {D, g.B, g.H};
        int64_t s_y[4] = {g.T, D, g.B, g.H};

        ins.clear();
        ins.push_back(g.pad > 0
                          ? TensorView(std::span<const int64_t>(s_x, 3), dt, x.data(),
                                       xw * esz)
                          : TensorView(std::span<const int64_t>(s_x, 3), dt, x.data()));
        ins.push_back(TensorView(std::span<const int64_t>(s_w, 3), dt, w.data()));
        ins.push_back(TensorView(std::span<const int64_t>(s_r, 3), dt, r.data()));
        ins.push_back(g.bias ? TensorView(std::span<const int64_t>(s_b, 2), dt, b.data())
                             : TensorView{});
        ins.push_back(g.seq ? TensorView(std::span<const int64_t>(s_s, 1), DataType::s32,
                                         seq.data())
                            : TensorView{});
        ins.push_back(g.h0 ? TensorView(std::span<const int64_t>(s_h, 3), dt, h0.data())
                           : TensorView{});
        if (lstm) {
            ins.push_back(g.c0 ? TensorView(std::span<const int64_t>(s_h, 3), dt, c0.data())
                               : TensorView{});
        }
        // Trailing absence is a shorter list; absence in the middle stays an
        // empty slot, which is the only way to name input 5 without input 4.
        while (!ins.empty() && ins.back().is_empty()) { ins.pop_back(); }

        outs.clear();
        if (!g.want_y) {
            outs.push_back(TensorView{});
        } else if (g.pad > 0) {
            outs.push_back(TensorView(std::span<const int64_t>(s_y, 4), dt, y.data(),
                                      yw * esz));
        } else {
            outs.push_back(TensorView(std::span<const int64_t>(s_y, 4), dt, y.data()));
        }
        outs.push_back(TensorView(std::span<const int64_t>(s_h, 3), dt, yh.data()));
        if (lstm) {
            outs.push_back(g.want_yc
                               ? TensorView(std::span<const int64_t>(s_h, 3), dt, yc.data())
                               : TensorView{});
        }

        // The reference reads the floating views taken before W/R/X turn into s8;
        // quantize_* rewrites the fp vectors they point at with the dequantized
        // values, so the comparison is against the quantization's own error.
        ins_ref = ins;
        if (g.q8) { quantize_weights(mode, g); }
        if (g.x_s8) { quantize_x(g); }
        if (g.x_s8) { ins_ref[0] = x_ref_view; }
    }

    /// W and R become s8 with one positive scale per gate row; the fp vectors the
    /// fixture already owns are rewritten as the dequantized values, which is what
    /// the reference solves with.
    void quantize_weights(RecurrentMode mode, const Geo& g) {
        const int64_t G = recurrent_gates(mode);
        const int64_t D = rnn_num_directions(g.dir);
        XorShift128 rng(g.seed * 3 + 1);
        wq.resize(w.size());
        rq.resize(r.size());
        wscale.assign(static_cast<size_t>(D * G * g.H), 0.0f);
        rscale.assign(static_cast<size_t>(D * G * g.H), 0.0f);

        const auto fill = [&](std::vector<int8_t>& q, std::vector<float>& sc,
                              std::vector<T>& deq, int64_t cols) {
            for (int64_t row = 0; row < D * G * g.H; ++row) {
                // Scales that differ per row: a table packed out of order does not
                // cancel out.
                const float s = (0.002f + 0.006f * rng.next_float(0.0f, 1.0f)) *
                                g.q8_wscale;
                sc[static_cast<size_t>(row)] = s;
                for (int64_t k = 0; k < cols; ++k) {
                    const auto v = static_cast<int8_t>(
                        static_cast<int>(rng.next_u64() % 255) - 127);
                    q[static_cast<size_t>(row * cols + k)] = v;
                    s_store(&deq[static_cast<size_t>(row * cols + k)],
                            static_cast<float>(v) * s);
                }
            }
        };
        fill(wq, wscale, w, g.I);
        fill(rq, rscale, r, g.H);

        const int64_t rows = D * G * g.H;
        QuantParams qpw;
        qpw.granularity = QuantGranularity::PerToken;
        qpw.scale_data = wscale.data();
        qpw.num_scales = rows;
        QuantParams qpr;
        qpr.granularity = QuantGranularity::PerToken;
        qpr.scale_data = rscale.data();
        qpr.num_scales = rows;

        int64_t s_w[3] = {D, G * g.H, g.I};
        int64_t s_r[3] = {D, G * g.H, g.H};
        // The pack reads the fp bias as the compute dtype, so `b` stays as built.
        ins[1] = TensorView(std::span<const int64_t>(s_w, 3), DataType::s8,
                            wq.data(), TensorLayout::Dense, qpw);
        ins[2] = TensorView(std::span<const int64_t>(s_r, 3), DataType::s8,
                            rq.data(), TensorLayout::Dense, qpr);
    }

    /// X as s8 with one scale per [t, b] row; `xd` holds the dequantized values,
    /// which the reference reads instead.
    void quantize_x(const Geo& g) {
        const int64_t xw = g.I + g.pad;
        const int64_t rows = g.T * g.B;
        xq.resize(static_cast<size_t>(rows * xw));
        xd.resize(static_cast<size_t>(rows * xw));
        xscale.assign(static_cast<size_t>(rows), 0.0f);
        XorShift128 rng(g.seed * 7 + 3);
        for (int64_t row = 0; row < rows; ++row) {
            const float s = 0.002f + 0.004f * rng.next_float(0.0f, 1.0f);
            xscale[static_cast<size_t>(row)] = s;
            for (int64_t k = 0; k < xw; ++k) {
                const auto v = static_cast<int8_t>(
                    static_cast<int>(rng.next_u64() % 255) - 127);
                xq[static_cast<size_t>(row * xw + k)] = v;
                s_store(&xd[static_cast<size_t>(row * xw + k)],
                        static_cast<float>(v) * s);
            }
        }
        QuantParams qp;
        qp.granularity = QuantGranularity::PerToken;
        qp.scale_data = xscale.data();
        qp.num_scales = rows;
        int64_t s_x[3] = {g.T, g.B, g.I};
        const int64_t esz = static_cast<int64_t>(sizeof(T));
        ins[0] = g.pad > 0
                     ? TensorView(std::span<const int64_t>(s_x, 3), DataType::s8,
                                  xq.data(), xw, TensorLayout::Dense, qp)
                     : TensorView(std::span<const int64_t>(s_x, 3), DataType::s8,
                                  xq.data(), TensorLayout::Dense, qp);
        x_ref_view = g.pad > 0
                         ? TensorView(std::span<const int64_t>(s_x, 3), dt_of<T>(),
                                      xd.data(), xw * esz)
                         : TensorView(std::span<const int64_t>(s_x, 3), dt_of<T>(),
                                      xd.data());
    }

    /// Zero the outputs, run the scalar reference, and return the operator's own
    /// results as floats so the two can be compared.
    void run_reference(RecurrentMode mode, const RnnAttributes& ra,
                       const GruAttributes& ga, const LstmAttributes& la) {
        got_y = y;
        got_yh = yh;
        got_yc = yc;
        std::fill(y.begin(), y.end(), T{});
        std::fill(yh.begin(), yh.end(), T{});
        std::fill(yc.begin(), yc.end(), T{});

        switch (mode) {
        case RecurrentMode::Rnn:
            ref::rnn_ref(ra, outs, ins_ref);
            break;
        case RecurrentMode::Gru:
            ref::gru_ref(ga, outs, ins_ref);
            break;
        case RecurrentMode::Lstm:
            ref::lstm_ref(la, outs, ins_ref);
            break;
        }
    }

    std::vector<T> got_y, got_yh, got_yc;
};

/// Shared tail of the three checks: run the op, then the reference, and compare
/// every output the case asked for.
template <typename T>
void compare_outputs(Fixture<T>& f, const Geo& g, bool lstm, float tol,
                     const char* what) {
    const float dy = g.want_y ? max_diff(f.got_y, f.y) : 0.0f;
    const float dh = max_diff(f.got_yh, f.yh);
    const float dc = (lstm && g.want_yc) ? max_diff(f.got_yc, f.yc) : 0.0f;
    if (dy > tol || dh > tol || dc > tol) {
        throw std::runtime_error(std::string(what) + ": Y " + std::to_string(dy) +
                                 ", Y_h " + std::to_string(dh) + ", Y_c " +
                                 std::to_string(dc) + " > " + std::to_string(tol));
    }
}

template <typename T>
void check_rnn(const Geo& g, const RnnAttributes& a, float tol) {
    Fixture<T> f;
    f.build(RecurrentMode::Rnn, g);
    NNOPS_EXPECT_TRUE(is_ok(rnn_run(a, f.outs, f.ins, ComputeContext{})));
    f.run_reference(RecurrentMode::Rnn, a, {}, {});
    compare_outputs(f, g, false, tol, "rnn");
}

template <typename T>
void check_gru(const Geo& g, const GruAttributes& a, float tol) {
    Fixture<T> f;
    f.build(RecurrentMode::Gru, g);
    NNOPS_EXPECT_TRUE(is_ok(gru_run(a, f.outs, f.ins, ComputeContext{})));
    f.run_reference(RecurrentMode::Gru, {}, a, {});
    compare_outputs(f, g, false, tol, "gru");
}

template <typename T>
void check_lstm(const Geo& g, const LstmAttributes& a, float tol) {
    Fixture<T> f;
    f.build(RecurrentMode::Lstm, g);
    NNOPS_EXPECT_TRUE(is_ok(lstm_run(a, f.outs, f.ins, ComputeContext{})));
    f.run_reference(RecurrentMode::Lstm, {}, {}, a);
    compare_outputs(f, g, true, tol, "lstm");
}

template <typename T>
void expect_same(const std::vector<T>& a, const std::vector<T>& b, const char* what) {
    const float d = max_diff(a, b);
    if (d != 0.0f) {
        throw std::runtime_error(std::string("prepacked run differs in ") + what +
                                 " by " + std::to_string(d));
    }
}

/// One op, twice: as its caller would run it with the raw weights, then with W
/// replaced by the blob the prepack pair built from those same weights. The blob
/// holds the interleave and the packs the kernel would otherwise redo per call,
/// in the same order, so the two runs must agree bit for bit — a tolerance here
/// would hide a blob read at the wrong offset.
template <typename T, typename Op, typename AttrT>
void check_prepacked(RecurrentMode mode, const Geo& g, const AttrT& a) {
    Fixture<T> f;
    f.build(mode, g);
    NNOPS_EXPECT_TRUE(is_ok(Op::run(a, f.outs, f.ins, ComputeContext{})));
    const std::vector<T> raw_y = f.y, raw_yh = f.yh, raw_yc = f.yc;

    // The documented two-step: the query answers the descriptor, the fill
    // writes the buffer it names.
    TensorDesc query{};
    NNOPS_EXPECT_TRUE(is_ok(Op::prepack_desc(a, f.ins, {}, query)));
    // "No packed form" is unsupported, so a rank here separates the two.
    NNOPS_EXPECT_EQ(query.rank, 1);
    NNOPS_EXPECT_TRUE(query.numel() > 0);
    NNOPS_EXPECT_TRUE(query.layout == TensorLayout::PackedRecurrent);
    // A quantized blob is its own element size — s8, one byte per panel — so the
    // buffer is sized from what the query answered, not from the compute type.
    NNOPS_EXPECT_TRUE(query.dtype == f.ins[1].data_type());

    const size_t blob_bytes = static_cast<size_t>(query.numel()) * data_type_size(query.dtype);
    std::vector<uint8_t> blob(blob_bytes, uint8_t{});
    const int64_t bs[1] = {query.numel()};
    TensorView packed(std::span<const int64_t>(bs, 1), query.dtype, blob.data(),
                      TensorLayout::PackedRecurrent);
    NNOPS_EXPECT_TRUE(is_ok(Op::prepack(a, f.ins, packed, {})));

    f.ins[1] = packed;
    std::fill(f.y.begin(), f.y.end(), T{});
    std::fill(f.yh.begin(), f.yh.end(), T{});
    std::fill(f.yc.begin(), f.yc.end(), T{});
    NNOPS_EXPECT_TRUE(is_ok(Op::run(a, f.outs, f.ins, ComputeContext{})));
    expect_same(f.y, raw_y, "Y");
    expect_same(f.yh, raw_yh, "Y_h");
    expect_same(f.yc, raw_yc, "Y_c");
}

// =========================================================================
//  RNN
// =========================================================================

NNOPS_TEST(rnn_forward_matches_reference) {
    RnnAttributes a;
    a.hidden_size = 6;
    Geo g;
    g.T = 5; g.B = 3; g.I = 7; g.H = 6;
    g.h0 = false;
    check_rnn<float>(g, a, kF32Tol);
}

NNOPS_TEST(rnn_hidden_padding_tails) {
    // H % 8 != 0 exercises the padded state lanes and the masked Y store.
    for (int64_t H : {1, 5, 8, 13}) {
        RnnAttributes a;
        a.hidden_size = H;
        Geo g;
        g.T = 3; g.B = 4; g.I = 5; g.H = H; g.bias = true;
        check_rnn<float>(g, a, kF32Tol);
    }
}

NNOPS_TEST(rnn_activation_clip_and_reverse) {
    for (auto act : {RnnActivation::Relu, RnnActivation::LeakyRelu,
                     RnnActivation::Elu, RnnActivation::Tanh}) {
        RnnAttributes a;
        a.hidden_size = 9;
        a.activation = act;
        a.activation_alpha = 0.25f;
        a.clip = 0.75f;
        a.direction = RnnDirection::Reverse;
        Geo g;
        g.T = 4; g.B = 2; g.I = 6; g.H = 9; g.dir = RnnDirection::Reverse;
        g.seq = true; g.h0 = true;
        check_rnn<float>(g, a, kF32Tol);
    }
}

NNOPS_TEST(rnn_bidirectional_matches_reference) {
    RnnAttributes a;
    a.hidden_size = 7;
    a.direction = RnnDirection::Bidirectional;
    Geo g;
    g.T = 4; g.B = 3; g.I = 4; g.H = 7; g.dir = RnnDirection::Bidirectional;
    g.h0 = false;
    check_rnn<float>(g, a, kF32Tol);
}

NNOPS_TEST(rnn_f16_matches_reference) {
    RnnAttributes a;
    a.hidden_size = 10;
    a.direction = RnnDirection::Bidirectional;
    Geo g;
    g.T = 3; g.B = 2; g.I = 6; g.H = 10; g.dir = RnnDirection::Bidirectional;
    check_rnn<half>(g, a, test::kF16AccumTol);
}

// =========================================================================
//  LSTM
// =========================================================================

NNOPS_TEST(lstm_forward_matches_reference) {
    LstmAttributes a;
    a.hidden_size = 8;
    Geo g;
    g.T = 5; g.B = 3; g.I = 6; g.H = 8;
    g.h0 = false; g.c0 = true;
    check_lstm<float>(g, a, kF32Tol);
}

NNOPS_TEST(lstm_hidden_padding_tails) {
    for (int64_t H : {1, 7, 8, 11}) {
        LstmAttributes a;
        a.hidden_size = H;
        Geo g;
        g.T = 3; g.B = 2; g.I = 4; g.H = H; g.h0 = true; g.c0 = true;
        check_lstm<float>(g, a, kF32Tol);
    }
}

NNOPS_TEST(lstm_input_forget_clip_and_reverse) {
    LstmAttributes a;
    a.hidden_size = 9;
    a.input_forget = true;
    a.clip = 1.25f;
    a.direction = RnnDirection::Reverse;
    Geo g;
    g.T = 4; g.B = 2; g.I = 5; g.H = 9; g.dir = RnnDirection::Reverse;
    g.seq = true; g.h0 = true; g.c0 = true;
    check_lstm<float>(g, a, kF32Tol);
}

NNOPS_TEST(lstm_bidirectional_sequence_lens) {
    LstmAttributes a;
    a.hidden_size = 6;
    a.direction = RnnDirection::Bidirectional;
    Geo g;
    g.T = 5; g.B = 4; g.I = 3; g.H = 6; g.dir = RnnDirection::Bidirectional;
    g.seq = true; g.h0 = true; g.c0 = true;
    check_lstm<float>(g, a, kF32Tol);
}

NNOPS_TEST(lstm_alternate_activations) {
    LstmAttributes a;
    a.hidden_size = 5;
    a.activation_f = RnnActivation::Sigmoid;
    a.activation_g = RnnActivation::Relu;
    a.activation_h = RnnActivation::Tanh;
    Geo g;
    g.T = 3; g.B = 2; g.I = 3; g.H = 5;
    check_lstm<float>(g, a, kF32Tol);
}

NNOPS_TEST(lstm_optional_outputs) {
    // No Y at all: only the final states come back.
    {
        LstmAttributes a;
        a.hidden_size = 4;
        Geo g;
        g.T = 3; g.B = 2; g.I = 3; g.H = 4; g.h0 = true;
        g.want_y = false;
        check_lstm<float>(g, a, kF32Tol);
    }
    // No Y_c either.
    {
        LstmAttributes a;
        a.hidden_size = 4;
        Geo g;
        g.T = 3; g.B = 2; g.I = 3; g.H = 4;
        g.want_yc = false;
        check_lstm<float>(g, a, kF32Tol);
    }
}

NNOPS_TEST(lstm_f16_matches_reference) {
    LstmAttributes a;
    a.hidden_size = 8;
    a.direction = RnnDirection::Reverse;
    Geo g;
    g.T = 3; g.B = 2; g.I = 5; g.H = 8; g.dir = RnnDirection::Reverse;
    g.h0 = false; g.c0 = true;
    check_lstm<half>(g, a, test::kF16AccumTol);
}

// =========================================================================
//  GRU
// =========================================================================

NNOPS_TEST(gru_linear_before_reset_both) {
    {
        // A ZA-width blob: whole-K 64-column blocks, and the raw pack must land
        // on the same bytes.
        LstmAttributes a;
        a.hidden_size = 128;
        Geo g;
        g.T = 3; g.B = 4; g.I = 96; g.H = 128; g.h0 = true; g.c0 = true; g.q8 = true;
        g.q8_wscale = 0.1f;
        check_prepacked<float, Lstm>(RecurrentMode::Lstm, g, a);
    }
    for (bool lbr : {false, true}) {
        GruAttributes a;
        a.hidden_size = 7;
        a.linear_before_reset = lbr;
        Geo g;
        g.T = 4; g.B = 3; g.I = 5; g.H = 7;
        g.h0 = false;
        check_gru<float>(g, a, kF32Tol);
    }
}

NNOPS_TEST(gru_hidden_padding_tails) {
    for (int64_t H : {1, 5, 8, 15}) {
        GruAttributes a;
        a.hidden_size = H;
        Geo g;
        g.T = 3; g.B = 2; g.I = 3; g.H = H; g.h0 = true;
        check_gru<float>(g, a, kF32Tol);
    }
}

NNOPS_TEST(gru_reverse_and_bidirectional) {
    for (bool lbr : {false, true}) {
        for (auto dir : {RnnDirection::Reverse, RnnDirection::Bidirectional}) {
            GruAttributes a;
            a.hidden_size = 6;
            a.linear_before_reset = lbr;
            a.direction = dir;
            a.clip = 2.0f;
            Geo g;
            g.T = 4; g.B = 3; g.I = 4; g.H = 6; g.dir = dir;
            g.seq = true; g.h0 = true;
            check_gru<float>(g, a, kF32Tol);
        }
    }
}

NNOPS_TEST(gru_f16_matches_reference) {
    for (bool lbr : {false, true}) {
        GruAttributes a;
        a.hidden_size = 9;
        a.linear_before_reset = lbr;
        Geo g;
        g.T = 3; g.B = 2; g.I = 5; g.H = 9; g.h0 = true;
        check_gru<half>(g, a, test::kF16AccumTol);
    }
}

#if defined(NNOPS_ARCH_AARCH64)
// bf16 is a compute dtype only on aarch64 — validate() refuses it where no
// kernel exists — so its cases live behind the arch gate. The gate buffer is
// bf16, exactly as the f16 route's is half, and the bar is the shared
// kBF16AccumTol.

NNOPS_TEST(rnn_bf16_matches_reference) {
    RnnAttributes a;
    a.hidden_size = 10;
    a.direction = RnnDirection::Bidirectional;
    Geo g;
    g.T = 3; g.B = 2; g.I = 6; g.H = 10; g.dir = RnnDirection::Bidirectional;
    g.h0 = true;
    check_rnn<bfloat16>(g, a, test::kBF16AccumTol);
}

NNOPS_TEST(rnn_bf16_hidden_past_k_block_cap) {
    // H past the 128-column cap splits the recurrent product in k, and B = 1
    // puts it on the one-row rung, whose kernel call takes two of the blob's
    // packed bf16 panels at a time. Those panels sit a whole-K slot apart, which
    // on a short final k block is not this call's own packing stride — reading
    // one panel per slot is an O(1) error rather than noise.
    RnnAttributes a;
    a.hidden_size = 130;
    Geo g;
    g.T = 2; g.B = 1; g.I = 5; g.H = 130; g.h0 = true;
    check_rnn<bfloat16>(g, a, test::kBF16AccumTol);
}

NNOPS_TEST(lstm_bf16_matches_reference) {
    LstmAttributes a;
    a.hidden_size = 9;
    a.direction = RnnDirection::Bidirectional;
    Geo g;
    g.T = 3; g.B = 2; g.I = 5; g.H = 9; g.dir = RnnDirection::Bidirectional;
    g.seq = true; g.h0 = true; g.c0 = true;
    check_lstm<bfloat16>(g, a, test::kBF16AccumTol);
}

NNOPS_TEST(gru_bf16_matches_reference) {
    {
        // A ZA-width blob: whole-K 64-column blocks, and the raw pack must land
        // on the same bytes.
        LstmAttributes a;
        a.hidden_size = 128;
        Geo g;
        g.T = 3; g.B = 4; g.I = 96; g.H = 128; g.h0 = true; g.c0 = true; g.q8 = true;
        g.q8_wscale = 0.1f;
        check_prepacked<float, Lstm>(RecurrentMode::Lstm, g, a);
    }
    for (bool lbr : {false, true}) {
        GruAttributes a;
        a.hidden_size = 7;
        a.linear_before_reset = lbr;
        Geo g;
        g.T = 3; g.B = 3; g.I = 5; g.H = 7; g.h0 = true;
        check_gru<bfloat16>(g, a, test::kBF16AccumTol);
    }
}

NNOPS_TEST(bf16_prepacked_matches_raw) {
    // The blob's bf16 panels come from the same packer compute() would call, so
    // the prepacked run must stay bit-identical.
    for (bool lbr : {false, true}) {
        GruAttributes a;
        a.hidden_size = 6;
        a.linear_before_reset = lbr;
        Geo g;
        g.T = 3; g.B = 2; g.I = 4; g.H = 6; g.h0 = true;
        check_prepacked<bfloat16, Gru>(RecurrentMode::Gru, g, a);
    }
}
#endif  // NNOPS_ARCH_AARCH64

NNOPS_TEST(single_step_geometries) {
    // T = 1 is the decoder's per-token call: one step, no loop, so whatever the
    // driver does before and after the loop is all there is. B = 1 and I = 1
    // drop the batch and the input axis; h0/c0 make the only step read the
    // carried state rather than the initial one.
    {
        RnnAttributes a;
        a.hidden_size = 6;
        Geo g;
        g.T = 1; g.B = 1; g.I = 1; g.H = 6; g.h0 = true;
        check_rnn<float>(g, a, kF32Tol);
    }
    {
        // No bias, no initial state: the defaults the driver must fill in.
        RnnAttributes a;
        a.hidden_size = 8;
        Geo g;
        g.T = 1; g.B = 5; g.I = 3; g.H = 8; g.bias = false;
        check_rnn<float>(g, a, kF32Tol);
    }
    {
        LstmAttributes a;
        a.hidden_size = 5;
        Geo g;
        g.T = 1; g.B = 1; g.I = 2; g.H = 5; g.h0 = true; g.c0 = true;
        check_lstm<float>(g, a, kF32Tol);
    }
    {
        // Bidirectional at T = 1: both directions see the same single step.
        LstmAttributes a;
        a.hidden_size = 16;
        a.direction = RnnDirection::Bidirectional;
        Geo g;
        g.T = 1; g.B = 3; g.I = 4; g.H = 16;
        g.dir = RnnDirection::Bidirectional; g.h0 = true; g.c0 = true;
        check_lstm<float>(g, a, kF32Tol);
    }
    {
        GruAttributes a;
        a.hidden_size = 7;
        a.linear_before_reset = true;
        Geo g;
        g.T = 1; g.B = 2; g.I = 3; g.H = 7; g.h0 = true;
        check_gru<float>(g, a, kF32Tol);
    }
}

NNOPS_TEST(recurrent_shape_sweep) {
    // Boundary shapes for the tiling the driver forks on: H % 8, B on both
    // sides of a row tile, I % 8, and an H past the 128-wide k cap. Time stays
    // short because the reference costs T·B·G·H·(I+H).
    struct S {
        int64_t T, B, I, H;
    };
    const S shapes[] = {
        {1, 1, 1, 1},     // every axis degenerate
        {1, 4, 17, 7},    // I past two vectors, H below one
        {2, 9, 1, 16},    // B past a row tile, one input channel
        {3, 17, 33, 24},  // B and I on tails, H a full 3 x 8
        {4, 2, 64, 32},   // I and H whole multiples
        {5, 3, 7, 64},    // a narrow input under a wide hidden
        {2, 8, 8, 130},   // H past the f32 k cap
    };
    for (const S& s : shapes) {
        RnnAttributes a;
        a.hidden_size = s.H;
        Geo g;
        g.T = s.T;
        g.B = s.B;
        g.I = s.I;
        g.H = s.H;
        g.bias = (s.B % 2) != 0;
        g.h0 = true;
        try {
            check_rnn<float>(g, a, kF32Tol);
        } catch (const std::exception& e) {
            throw std::runtime_error("rnn T=" + std::to_string(s.T) + " B=" +
                                     std::to_string(s.B) + " I=" + std::to_string(s.I) +
                                     " H=" + std::to_string(s.H) + ": " + e.what());
        }
    }

    // LSTM and GRU have a different gate count and carry an extra state; one
    // boundary shape each, including the single-row rung and a k-cap split.
    {
        LstmAttributes a;
        a.hidden_size = 9;
        Geo g;
        g.T = 2; g.B = 17; g.I = 5; g.H = 9;
        g.h0 = true; g.c0 = true;
        check_lstm<float>(g, a, kF32Tol);
    }
    {
        GruAttributes a;
        a.hidden_size = 33;
        a.linear_before_reset = true;
        Geo g;
        g.T = 3; g.B = 1; g.I = 17; g.H = 33;
        g.h0 = true;
        check_gru<float>(g, a, kF32Tol);
    }
    {
        LstmAttributes a;
        a.hidden_size = 130;
        Geo g;
        g.T = 2; g.B = 5; g.I = 7; g.H = 130;
        g.h0 = true; g.c0 = true;
        check_lstm<float>(g, a, 2e-3f);
    }

    // The half-precision gate buffer on the same boundaries. H = 7 gives the
    // plan kc = 8 (the f16 pair rounding), so I at 6, 9 and 33 cover one, two
    // and five input-projection k blocks on an even start; 31/32 put the tail
    // one short of and exactly on the block.
    for (int64_t I : {int64_t{6}, int64_t{9}, int64_t{17}, int64_t{31},
                      int64_t{32}, int64_t{33}}) {
        RnnAttributes a;
        a.hidden_size = 7;
        Geo g;
        g.T = 2; g.B = 5; g.I = I; g.H = 7;
        g.h0 = true;
        try {
            check_rnn<half>(g, a, test::kF16AccumTol);
        } catch (const std::exception& e) {
            throw std::runtime_error("f16 rnn I=" + std::to_string(I) + ": " + e.what());
        }
    }
    {
        GruAttributes a;
        a.hidden_size = 17;
        Geo g;
        g.T = 2; g.B = 3; g.I = 33; g.H = 17;
        g.h0 = true;
        check_gru<half>(g, a, test::kF16AccumTol);
    }
    {
        LstmAttributes a;
        a.hidden_size = 9;
        Geo g;
        g.T = 2; g.B = 3; g.I = 33; g.H = 9;
        g.h0 = true; g.c0 = true;
        check_lstm<half>(g, a, test::kF16AccumTol);
    }
}

// =========================================================================
//  W8A8 — s8 weights, per-row scale, dynamically quantized activations
// =========================================================================

/// The weights are exactly what the reference solves with (the fixture's s8 rows
/// dequantize to the fp values it is handed), so what is left is the activation's
/// own per-row quantisation: half an int8 step of that row's max, run through the
/// gate functions. A weight scale attached to the wrong column would be orders of
/// magnitude larger.
constexpr float kQ8Tol = 2e-2f;

NNOPS_TEST(q8_rnn_matches_reference) {
    for (int64_t H : {5, 8, 16}) {
        RnnAttributes a;
        a.hidden_size = H;
        Geo g;
        g.T = 4; g.B = 3; g.I = 7; g.H = H; g.h0 = true; g.q8 = true;
        check_rnn<float>(g, a, kQ8Tol);
    }
}

NNOPS_TEST(q8_lstm_matches_reference) {
    LstmAttributes a;
    a.hidden_size = 9;
    a.direction = RnnDirection::Bidirectional;
    Geo g;
    g.T = 4; g.B = 2; g.I = 5; g.H = 9; g.dir = RnnDirection::Bidirectional;
    g.seq = true; g.h0 = true; g.c0 = true; g.q8 = true;
    check_lstm<float>(g, a, kQ8Tol);
}

NNOPS_TEST(q8_gru_matches_reference) {
    {
        // A ZA-width blob: whole-K 64-column blocks, and the raw pack must land
        // on the same bytes.
        LstmAttributes a;
        a.hidden_size = 128;
        Geo g;
        g.T = 3; g.B = 4; g.I = 96; g.H = 128; g.h0 = true; g.c0 = true; g.q8 = true;
        g.q8_wscale = 0.1f;
        check_prepacked<float, Lstm>(RecurrentMode::Lstm, g, a);
    }
    for (bool lbr : {false, true}) {
        GruAttributes a;
        a.hidden_size = 7;
        a.linear_before_reset = lbr;
        a.clip = 1.5f;
        Geo g;
        g.T = 3; g.B = 3; g.I = 5; g.H = 7; g.h0 = true; g.q8 = true;
        check_gru<float>(g, a, kQ8Tol);
    }
}

NNOPS_TEST(q8_hidden_past_k_block_cap) {
    // H > 512 splits the recurrent product into two k blocks, so R's panels in
    // the second slab are addressed at a different offset from the first's — and
    // a wrong offset is an O(1) error, not a noise-level one. The weights are
    // scaled down because at this width the unscaled random ones saturate every
    // tanh, where the 520-term product's quantisation noise is amplified.
    RnnAttributes a;
    a.hidden_size = 520;
    Geo g;
    g.T = 3; g.B = 2; g.I = 6; g.H = 520; g.h0 = true; g.q8 = true;
    g.q8_wscale = 0.1f;
    check_rnn<float>(g, a, kQ8Tol);
}

NNOPS_TEST(q8_s8_activation_and_f16_compute) {
    // X arrives quantized with its own per-row table: the projection packs the
    // bytes as stored instead of quantizing them. And an f16 X makes the gate
    // math f16, while the weights stay s8.
    {
        LstmAttributes a;
        a.hidden_size = 8;
        Geo g;
        g.T = 3; g.B = 2; g.I = 6; g.H = 8; g.h0 = true; g.c0 = true;
        g.q8 = true; g.x_s8 = true;
        check_lstm<float>(g, a, kQ8Tol);
    }
    {
        RnnAttributes a;
        a.hidden_size = 10;
        Geo g;
        g.T = 3; g.B = 2; g.I = 5; g.H = 10; g.h0 = true; g.q8 = true;
        check_rnn<half>(g, a, test::kF16AccumTol + kQ8Tol);
    }
    {
        // Wide enough for the ZA layout, and f16 compute: the quantize pass and
        // the staging pack under the engine's own tile.
        RnnAttributes a;
        a.hidden_size = 64;
        Geo g;
        g.T = 3; g.B = 2; g.I = 64; g.H = 64; g.h0 = true; g.q8 = true;
        g.q8_wscale = 0.1f;
        check_rnn<half>(g, a, test::kF16AccumTol + kQ8Tol);
    }
    {
        // The same width with the activation bytes stored: they reach the ZA
        // staging as stored instead of being quantized there.
        LstmAttributes a;
        a.hidden_size = 96;
        Geo g;
        g.T = 3; g.B = 2; g.I = 96; g.H = 96; g.h0 = true; g.c0 = true;
        g.q8 = true; g.x_s8 = true; g.q8_wscale = 0.1f;
        check_lstm<float>(g, a, kQ8Tol);
    }
    {
        // Pitched X and Y on the quantized route: the panel pack and the Y store
        // both honour the row stride.
        RnnAttributes a;
        a.hidden_size = 6;
        Geo g;
        g.T = 3; g.B = 2; g.I = 4; g.H = 6; g.h0 = true; g.q8 = true; g.pad = 3;
        check_rnn<float>(g, a, kQ8Tol);
    }
}

#if defined(NNOPS_ARCH_AARCH64)
NNOPS_TEST(q8_bf16_compute_matches_reference) {
    // s8 weights with a bf16 activation: the compute dtype follows X, so the
    // int32 accumulator is dequantized into a bf16 gate buffer and the bias the
    // blob stores as f32 is converted to bf16 by the driver.
    {
        RnnAttributes a;
        a.hidden_size = 10;
        Geo g;
        g.T = 3; g.B = 2; g.I = 5; g.H = 10; g.h0 = true; g.q8 = true;
        check_rnn<bfloat16>(g, a, test::kBF16AccumTol + kQ8Tol);
    }
    {
        LstmAttributes a;
        a.hidden_size = 8;
        Geo g;
        g.T = 3; g.B = 2; g.I = 6; g.H = 8; g.h0 = true; g.c0 = true;
        g.q8 = true;
        check_lstm<bfloat16>(g, a, test::kBF16AccumTol + kQ8Tol);
    }
    {
        // A ZA-width shape in bf16: bf16 has no vector quantize kernel, so the
        // staging fill takes the scalar arm.
        RnnAttributes a;
        a.hidden_size = 64;
        Geo g;
        g.T = 3; g.B = 3; g.I = 64; g.H = 64; g.h0 = true; g.q8 = true;
        g.q8_wscale = 0.1f;
        check_rnn<bfloat16>(g, a, test::kBF16AccumTol + kQ8Tol);
    }
}
#endif  // NNOPS_ARCH_AARCH64

NNOPS_TEST(q8_prepacked_matches_raw) {
    // The blob's panels and scales go through the same writer compute() uses, so
    // the prepacked run is bit-identical — a tolerance here would hide a region
    // read at the wrong offset.
    {
        LstmAttributes a;
        a.hidden_size = 9;
        Geo g;
        g.T = 4; g.B = 2; g.I = 5; g.H = 9; g.h0 = true; g.c0 = true; g.q8 = true;
        check_prepacked<float, Lstm>(RecurrentMode::Lstm, g, a);
    }
    {
        // A ZA-width blob: whole-K 64-column blocks, and the raw pack must land
        // on the same bytes.
        LstmAttributes a;
        a.hidden_size = 128;
        Geo g;
        g.T = 3; g.B = 4; g.I = 96; g.H = 128; g.h0 = true; g.c0 = true; g.q8 = true;
        g.q8_wscale = 0.1f;
        check_prepacked<float, Lstm>(RecurrentMode::Lstm, g, a);
    }
    for (bool lbr : {false, true}) {
        GruAttributes a;
        a.hidden_size = 7;
        a.linear_before_reset = lbr;
        Geo g;
        g.T = 3; g.B = 3; g.I = 5; g.H = 7; g.h0 = true; g.q8 = true;
        check_prepacked<float, Gru>(RecurrentMode::Gru, g, a);
    }
    {
        // A quantized blob for the f16 compute route: the bias rides the blob as
        // f32 and the driver converts it.
        RnnAttributes a;
        a.hidden_size = 11;
        Geo g;
        g.T = 3; g.B = 2; g.I = 6; g.H = 11; g.h0 = true; g.q8 = true;
        check_prepacked<half, Rnn>(RecurrentMode::Rnn, g, a);
    }
}

NNOPS_TEST(q8_rejects_asymmetric_quantisation) {
    // Symmetric only: a non-zero zero point needs correction terms the kernel
    // does not carry, so it is refused rather than silently dropped. The
    // descriptor cannot carry quant params, so this is compute()'s verdict.
    LstmAttributes a;
    a.hidden_size = 5;
    Geo g;
    g.T = 2; g.B = 2; g.I = 4; g.H = 5; g.q8 = true;
    Fixture<float> f;
    f.build(RecurrentMode::Lstm, g);

    // The baseline runs.
    NNOPS_EXPECT_TRUE(is_ok(lstm_run(a, f.outs, f.ins, ComputeContext{})));

    const int64_t D = 1, G = 4;
    int64_t s_w[3] = {D, G * g.H, g.I};
    {
        QuantParams qp;
        qp.granularity = QuantGranularity::PerToken;
        qp.scale_data = f.wscale.data();
        qp.num_scales = D * G * g.H;
        qp.zero_point = 1;  // asymmetric
        TensorView wv(std::span<const int64_t>(s_w, 3), DataType::s8, f.wq.data(),
                      TensorLayout::Dense, qp);
        std::vector<TensorView> ins = f.ins;
        ins[1] = wv;
        NNOPS_EXPECT_EQ(lstm_run(a, f.outs, ins, ComputeContext{}),
                        Status::unsupported);
    }
    {
        // A scale table shorter than one row per gate row is not a per-row table.
        QuantParams qp;
        qp.granularity = QuantGranularity::PerToken;
        qp.scale_data = f.wscale.data();
        qp.num_scales = 3;
        TensorView wv(std::span<const int64_t>(s_w, 3), DataType::s8, f.wq.data(),
                      TensorLayout::Dense, qp);
        std::vector<TensorView> ins = f.ins;
        ins[1] = wv;
        NNOPS_EXPECT_EQ(lstm_run(a, f.outs, ins, ComputeContext{}),
                        Status::unsupported);
    }
    {
        // A blob bakes the scales in and hides the weight from compute()'s
        // checks, so the packer applies the same rule: an asymmetric W gets no
        // packed form (a rank-0 answer), rather than a blob with wrong scales.
        QuantParams qp;
        qp.granularity = QuantGranularity::PerToken;
        qp.scale_data = f.wscale.data();
        qp.num_scales = D * G * g.H;
        qp.zero_point = -3;
        TensorView wv(std::span<const int64_t>(s_w, 3), DataType::s8, f.wq.data(),
                      TensorLayout::Dense, qp);
        std::vector<TensorView> ins = f.ins;
        ins[1] = wv;
        TensorDesc q{};
        NNOPS_EXPECT_EQ(lstm_prepack_weight_desc(a, recurrent_inputs(ins), {}, q), Status::unsupported);
        NNOPS_EXPECT_EQ(q.rank, 0);
    }
}

NNOPS_TEST(q8_validation_is_dtype_only) {
    // validate() reads descriptors, which carry no quant params: it can only say
    // that an s8 weight pairs with an s8 R, and that the bias, the states and the
    // outputs are the activation's floating type.
    std::vector<TensorDesc> in(3);
    in[0].rank = 3; in[0].dims = {4, 2, 3}; in[0].dtype = DataType::f32;
    in[1].rank = 3; in[1].dims = {1, 4 * 5, 3}; in[1].dtype = DataType::s8;
    in[2].rank = 3; in[2].dims = {1, 4 * 5, 5}; in[2].dtype = DataType::s8;
    std::vector<TensorDesc> out(3);
    out[0].rank = 4; out[0].dims = {4, 1, 2, 5}; out[0].dtype = DataType::f32;
    out[1].rank = 3; out[1].dims = {1, 2, 5}; out[1].dtype = DataType::f32;
    out[2].rank = 3; out[2].dims = {1, 2, 5}; out[2].dtype = DataType::f32;

    LstmAttributes a;
    a.hidden_size = 5;
    NNOPS_EXPECT_TRUE(is_ok(lstm_validate(a, in, out)));

    // An f16 activation with s8 weights is the f16 compute route.
    auto in_f16 = in;
    in_f16[0].dtype = DataType::f16;
    auto out_f16 = out;
    for (auto& o : out_f16) { o.dtype = DataType::f16; }
    NNOPS_EXPECT_TRUE(is_ok(lstm_validate(a, in_f16, out_f16)));

    // An s8 R is required beside an s8 W.
    auto bad = in;
    bad[2].dtype = DataType::f32;
    NNOPS_EXPECT_EQ(lstm_validate(a, bad, out), Status::invalid_argument);

    // The bias and states are the compute dtype, not the weight's.
    auto bad_bias = in;
    bad_bias.resize(4);
    bad_bias[3].rank = 2;
    bad_bias[3].dims = {1, 2 * 4 * 5};
    bad_bias[3].dtype = DataType::s8;
    NNOPS_EXPECT_EQ(lstm_validate(a, bad_bias, out), Status::invalid_argument);
}

// =========================================================================
//  Cross-cutting
// =========================================================================

NNOPS_TEST(hidden_past_the_k_block_cap) {
    // H > 128 splits the recurrent product into two k-blocks: the first builds
    // the tile, the second accumulates into it.
    LstmAttributes a;
    a.hidden_size = 136;
    Geo g;
    g.T = 2; g.B = 2; g.I = 6; g.H = 136;
    g.h0 = false; g.c0 = true;
    check_lstm<float>(g, a, 2e-3f);
}

NNOPS_TEST(sequence_lens_zero_row) {
    // Row 0 has length 0 (set by the fixture): it never steps, so Y is zero
    // everywhere and the final state is zeroed rather than the initial state.
    LstmAttributes a;
    a.hidden_size = 5;
    Geo g;
    g.T = 4; g.B = 3; g.I = 3; g.H = 5;
    g.seq = true; g.h0 = true; g.c0 = true;
    Fixture<float> f;
    f.build(RecurrentMode::Lstm, g);
    NNOPS_EXPECT_TRUE(is_ok(lstm_run(a, f.outs, f.ins, ComputeContext{})));
    for (int64_t d = 0; d < 2; ++d) {
        for (int64_t h = 0; h < 5; ++h) {
            const size_t at = static_cast<size_t>((d * g.B + 0) * g.H + h);
            if (d == 0) {  // one direction only
                NNOPS_EXPECT_NEAR(f.yh[at], 0.0f, 1e-6f);
            }
        }
    }
    f.run_reference(RecurrentMode::Lstm, {}, {}, a);
    compare_outputs(f, g, true, kF32Tol, "seq0");
}

NNOPS_TEST(threaded_matches_sequential) {
    LstmAttributes a;
    a.hidden_size = 12;
    a.direction = RnnDirection::Bidirectional;
    Geo g;
    g.T = 4; g.B = 16; g.I = 8; g.H = 12; g.dir = RnnDirection::Bidirectional;
    g.h0 = false; g.c0 = true;

    Fixture<float> seq_f, th_f;
    seq_f.build(RecurrentMode::Lstm, g);
    th_f.build(RecurrentMode::Lstm, g);
    th_f.y = seq_f.y;  // same initial contents, though both start zeroed

    NNOPS_EXPECT_TRUE(is_ok(lstm_run(a, seq_f.outs, seq_f.ins, ComputeContext{})));

    ComputeContext ctx;
    ctx.cpu = openmp_backend(4);
    NNOPS_EXPECT_TRUE(is_ok(lstm_run(a, th_f.outs, th_f.ins, ctx)));

    // Not bit-exact: the thread count picks a different tile grid, and the MMA
    // micro-kernels for different m-levels accumulate in different orders.
    NNOPS_EXPECT_TRUE(max_diff(seq_f.y, th_f.y) < 1e-5f);
    NNOPS_EXPECT_TRUE(max_diff(seq_f.yh, th_f.yh) < 1e-5f);
    NNOPS_EXPECT_TRUE(max_diff(seq_f.yc, th_f.yc) < 1e-5f);
}

NNOPS_TEST(batch_one_narrow_and_wide_hidden) {
    // A one-row batch still steps m-level 1 through the MMA, and these widths
    // pick its edges: H < 8 leaves RNN and the GRU h~ phase with a sub-panel
    // width, and H > 128 splits k across two blocks.
    {
        RnnAttributes a;
        a.hidden_size = 5;
        Geo g;
        g.T = 4; g.B = 1; g.I = 3; g.H = 5; g.h0 = true;
        check_rnn<float>(g, a, kF32Tol);
    }
    {
        GruAttributes a;
        a.hidden_size = 5;
        a.linear_before_reset = true;
        Geo g;
        g.T = 4; g.B = 1; g.I = 3; g.H = 5; g.h0 = true;
        check_gru<float>(g, a, kF32Tol);
    }
    {
        LstmAttributes a;
        a.hidden_size = 136;
        Geo g;
        g.T = 3; g.B = 1; g.I = 4; g.H = 136; g.h0 = false; g.c0 = true;
        check_lstm<float>(g, a, 2e-3f);
    }
    {
        LstmAttributes a;
        a.hidden_size = 9;
        a.direction = RnnDirection::Bidirectional;
        Geo g;
        g.T = 3; g.B = 1; g.I = 6; g.H = 9; g.dir = RnnDirection::Bidirectional;
        g.seq = true; g.h0 = true; g.c0 = true;
        check_lstm<float>(g, a, kF32Tol);
    }
    {
        GruAttributes a;
        a.hidden_size = 11;
        Geo g;
        g.T = 3; g.B = 1; g.I = 5; g.H = 11; g.h0 = true;
        check_gru<half>(g, a, test::kF16AccumTol);
    }
    {
        RnnAttributes a;
        a.hidden_size = 12;
        a.direction = RnnDirection::Reverse;
        Geo g;
        g.T = 3; g.B = 1; g.I = 4; g.H = 12; g.dir = RnnDirection::Reverse;
        check_rnn<half>(g, a, test::kF16AccumTol);
    }
}

NNOPS_TEST(batch_one_threaded_matches_sequential) {
    // H = 256 is wide enough that a one-row step splits its columns across the
    // team, so the GEMV runs over several column blocks in parallel and each
    // must write only its own.
    LstmAttributes a;
    a.hidden_size = 256;
    Geo g;
    g.T = 3; g.B = 1; g.I = 4; g.H = 256; g.h0 = true; g.c0 = true;

    Fixture<float> seq_f, th_f;
    seq_f.build(RecurrentMode::Lstm, g);
    th_f.build(RecurrentMode::Lstm, g);

    NNOPS_EXPECT_TRUE(is_ok(lstm_run(a, seq_f.outs, seq_f.ins, ComputeContext{})));

    ComputeContext ctx;
    ctx.cpu = openmp_backend(4);
    NNOPS_EXPECT_TRUE(is_ok(lstm_run(a, th_f.outs, th_f.ins, ctx)));

    // Each block owns a disjoint width of the gate row, so a block that also
    // reads its neighbour's within-row offset still lands on the reference.
    seq_f.run_reference(RecurrentMode::Lstm, {}, {}, a);
    th_f.run_reference(RecurrentMode::Lstm, {}, {}, a);
    compare_outputs(seq_f, g, true, kF32Tol, "lstm one block");
    compare_outputs(th_f, g, true, kF32Tol, "lstm split columns");
}

NNOPS_TEST(wide_step_threaded_matches_sequential) {
    // Rows as well as columns: H = 256 over four threads splits the step's grid
    // both ways, and each block must take its own width of the bias vectors.
    LstmAttributes a;
    a.hidden_size = 256;
    Geo g;
    g.T = 2; g.B = 8; g.I = 8; g.H = 256; g.h0 = true; g.c0 = true;

    Fixture<float> f;
    f.build(RecurrentMode::Lstm, g);
    ComputeContext ctx;
    ctx.cpu = openmp_backend(4);
    NNOPS_EXPECT_TRUE(is_ok(lstm_run(a, f.outs, f.ins, ctx)));
    f.run_reference(RecurrentMode::Lstm, {}, {}, a);
    compare_outputs(f, g, true, kF32Tol, "lstm wide split");
}

NNOPS_TEST(pitched_views) {
    // X and Y are slices of larger tensors: their rows have a pitch the kernel
    // has to honour on both sides. The padding is filled like data and is part
    // of the comparison, so a store past a row lands where it can be seen.
    {
        LstmAttributes a;
        a.hidden_size = 9;
        a.direction = RnnDirection::Bidirectional;
        Geo g;
        g.T = 4; g.B = 2; g.I = 5; g.H = 9; g.dir = RnnDirection::Bidirectional;
        g.h0 = true; g.c0 = true; g.pad = 3;
        check_lstm<float>(g, a, kF32Tol);
    }
    {
        GruAttributes a;
        a.hidden_size = 11;
        a.linear_before_reset = true;
        Geo g;
        g.T = 3; g.B = 3; g.I = 7; g.H = 11; g.h0 = true; g.pad = 5;
        check_gru<half>(g, a, test::kF16AccumTol);
    }
    {
        RnnAttributes a;
        a.hidden_size = 6;
        a.direction = RnnDirection::Reverse;
        Geo g;
        g.T = 3; g.B = 2; g.I = 4; g.H = 6; g.dir = RnnDirection::Reverse;
        g.seq = true; g.pad = 1;
        check_rnn<float>(g, a, kF32Tol);
    }
}

NNOPS_TEST(prepacked_weights_match_raw) {
    // Every branch of the pack — RNN and LSTM's single phase, GRU's two, GRU's
    // merged three-gate phase, both precisions, bias present and absent,
    // bidirectional, a hidden that is not a multiple of 8, H past the k-block
    // cap, and a hidden inferred from R (which the query has to reproduce).
    {
        RnnAttributes a;
        a.hidden_size = 6;
        Geo g;
        g.T = 4; g.B = 3; g.I = 7; g.H = 6; g.h0 = true;
        check_prepacked<float, Rnn>(RecurrentMode::Rnn, g, a);
    }
    {
        RnnAttributes a;
        a.hidden_size = 5;
        Geo g;
        g.T = 3; g.B = 2; g.I = 4; g.H = 5; g.bias = false; g.h0 = true;
        check_prepacked<half, Rnn>(RecurrentMode::Rnn, g, a);
    }
    {
        // A ZA-width blob: whole-K 64-column blocks, and the raw pack must land
        // on the same bytes.
        LstmAttributes a;
        a.hidden_size = 128;
        Geo g;
        g.T = 3; g.B = 4; g.I = 96; g.H = 128; g.h0 = true; g.c0 = true; g.q8 = true;
        g.q8_wscale = 0.1f;
        check_prepacked<float, Lstm>(RecurrentMode::Lstm, g, a);
    }
    for (bool lbr : {false, true}) {
        GruAttributes a;
        a.hidden_size = 7;
        a.linear_before_reset = lbr;
        a.direction = RnnDirection::Bidirectional;
        Geo g;
        g.T = 3; g.B = 3; g.I = 5; g.H = 7; g.dir = RnnDirection::Bidirectional;
        g.seq = true; g.h0 = true;
        check_prepacked<float, Gru>(RecurrentMode::Gru, g, a);
    }
    {
        GruAttributes a;  // no bias: the blob carries the zeroes instead
        a.hidden_size = 9;
        Geo g;
        g.T = 3; g.B = 2; g.I = 6; g.H = 9; g.bias = false; g.h0 = true;
        check_prepacked<half, Gru>(RecurrentMode::Gru, g, a);
    }
    {
        LstmAttributes a;
        a.hidden_size = 9;
        a.direction = RnnDirection::Reverse;
        Geo g;
        g.T = 4; g.B = 2; g.I = 5; g.H = 9; g.dir = RnnDirection::Reverse;
        g.seq = true; g.h0 = true; g.c0 = true;
        check_prepacked<float, Lstm>(RecurrentMode::Lstm, g, a);
    }
    {
        LstmAttributes a;  // hidden_size left at 0: read off R by both sides
        Geo g;
        g.T = 3; g.B = 2; g.I = 4; g.H = 8; g.h0 = true; g.c0 = true;
        check_prepacked<half, Lstm>(RecurrentMode::Lstm, g, a);
    }
    {
        LstmAttributes a;  // H past the 128 k-block cap
        a.hidden_size = 136;
        Geo g;
        g.T = 2; g.B = 1; g.I = 4; g.H = 136; g.c0 = true;
        check_prepacked<float, Lstm>(RecurrentMode::Lstm, g, a);
    }
}

NNOPS_TEST(prepacked_weights_reject_foreign_blobs) {
    // A blob says what it was packed for, so a layer of another geometry — or a
    // buffer that never went through the packer — is refused, not misread.
    LstmAttributes wide;
    wide.hidden_size = 11;
    Geo gw;
    gw.T = 2; gw.B = 2; gw.I = 5; gw.H = 11;
    Fixture<float> fw;
    fw.build(RecurrentMode::Lstm, gw);

    TensorDesc q{};
    NNOPS_EXPECT_TRUE(is_ok(lstm_prepack_weight_desc(wide, recurrent_inputs(fw.ins), {}, q)));
    NNOPS_EXPECT_TRUE(q.numel() > 0);
    std::vector<float> blob(static_cast<size_t>(q.numel()), 0.0f);
    const int64_t bs[1] = {q.numel()};
    TensorView packed(std::span<const int64_t>(bs, 1), DataType::f32, blob.data(),
                      TensorLayout::PackedRecurrent);
    NNOPS_EXPECT_TRUE(is_ok(lstm_prepack_weight(wide, recurrent_inputs(fw.ins), packed, {})));
    // The geometry it was packed for still runs.
    fw.ins[1] = packed;
    NNOPS_EXPECT_TRUE(is_ok(lstm_run(wide, fw.outs, fw.ins, ComputeContext{})));

    // A narrower layer with the same I: only the header's hidden disagrees.
    LstmAttributes narrow;
    narrow.hidden_size = 6;
    Geo gn;
    gn.T = 2; gn.B = 2; gn.I = 5; gn.H = 6;
    Fixture<float> fn;
    fn.build(RecurrentMode::Lstm, gn);
    fn.ins[1] = packed;
    NNOPS_EXPECT_EQ(lstm_run(narrow, fn.outs, fn.ins, ComputeContext{}),
                    Status::invalid_argument);

    // Zeroes of the right size: the magic does not match.
    std::vector<float> zeros(blob.size(), 0.0f);
    TensorView not_a_blob(std::span<const int64_t>(bs, 1), DataType::f32, zeros.data(),
                          TensorLayout::PackedRecurrent);
    fw.ins[1] = not_a_blob;
    NNOPS_EXPECT_EQ(lstm_run(wide, fw.outs, fw.ins, ComputeContext{}),
                    Status::invalid_argument);
}

NNOPS_TEST(hidden_size_inferred_from_R) {
    LstmAttributes a;  // hidden_size left at 0
    Geo g;
    g.T = 2; g.B = 2; g.I = 3; g.H = 4;
    check_lstm<float>(g, a, kF32Tol);
}

// =========================================================================
//  Shape inference and validation
// =========================================================================


NNOPS_TEST(shape_inference) {
    int64_t s_x[3] = {5, 3, 7};
    int64_t s_w[3] = {2, 4 * 6, 7};
    int64_t s_r[3] = {2, 4 * 6, 6};
    std::vector<TensorDesc> in(3);
    in[0].rank = 3; in[0].dims = {5, 3, 7}; in[0].dtype = DataType::f32;
    in[1].rank = 3; in[1].dims = {2, 24, 7}; in[1].dtype = DataType::f32;
    in[2].rank = 3; in[2].dims = {2, 24, 6}; in[2].dtype = DataType::f32;

    LstmAttributes la;
    la.hidden_size = 6;
    la.direction = RnnDirection::Bidirectional;
    auto out = lstm_desc(la, in);
    NNOPS_EXPECT_EQ(out.size(), size_t{3});
    NNOPS_EXPECT_EQ(out[0].rank, 4);
    NNOPS_EXPECT_EQ(out[0].dims[0], 5);
    NNOPS_EXPECT_EQ(out[0].dims[1], 2);
    NNOPS_EXPECT_EQ(out[0].dims[2], 3);
    NNOPS_EXPECT_EQ(out[0].dims[3], 6);
    NNOPS_EXPECT_EQ(out[1].rank, 3);
    NNOPS_EXPECT_EQ(out[1].dims[0], 2);
    NNOPS_EXPECT_EQ(out[2].dims[2], 6);

    // hidden_size 0 is inferred from R, and RNN/GRU have no Y_c.
    int64_t s_rr[3] = {1, 12, 4};
    in[1].dims = {1, 12, 7};
    in[2].dims = {1, 12, 4};
    RnnAttributes ra;
    auto rout = rnn_desc(ra, in);
    NNOPS_EXPECT_EQ(rout.size(), size_t{2});
    NNOPS_EXPECT_EQ(rout[0].dims[3], 4);
    NNOPS_EXPECT_EQ(rout[1].dims[0], 1);
    (void)s_x; (void)s_w; (void)s_r; (void)s_rr;
}

NNOPS_TEST(validation_rejects) {
    auto make = [](int64_t h) {
        std::vector<TensorDesc> in(3);
        in[0].rank = 3; in[0].dims = {4, 2, 3}; in[0].dtype = DataType::f32;
        in[1].rank = 3; in[1].dims = {1, 4 * h, 3}; in[1].dtype = DataType::f32;
        in[2].rank = 3; in[2].dims = {1, 4 * h, h}; in[2].dtype = DataType::f32;
        return in;
    };
    std::vector<TensorDesc> gout(3);
    gout[0].rank = 4; gout[0].dims = {4, 1, 2, 5}; gout[0].dtype = DataType::f32;
    gout[1].rank = 3; gout[1].dims = {1, 2, 5}; gout[1].dtype = DataType::f32;
    gout[2].rank = 3; gout[2].dims = {1, 2, 5}; gout[2].dtype = DataType::f32;

    LstmAttributes ok_a;
    ok_a.hidden_size = 5;
    NNOPS_EXPECT_TRUE(is_ok(lstm_validate(ok_a, make(5), gout)));

    // An attribute hidden width that disagrees with R.
    {
        LstmAttributes wide;
        wide.hidden_size = 6;
        NNOPS_EXPECT_EQ(lstm_validate(wide, make(5), gout), Status::invalid_argument);
    }

    // A gate count that is not 4·H (an RNN weight handed to an LSTM).
    {
        auto in = make(5);
        in[1].dims = {1, 3 * 5, 3};
        in[2].dims = {1, 3 * 5, 5};
        NNOPS_EXPECT_EQ(lstm_validate(ok_a, in, gout), Status::invalid_argument);
    }
    // Peepholes are not implemented, and are refused rather than ignored. Input 7
    // is P, so the three optionals before it have to be named as absent.
    {
        auto in = make(5);
        in.resize(8);  // rank-0 descriptors: bias, sequence_lens, initial_h, initial_c
        TensorDesc p;
        p.rank = 1; p.dims = {15}; p.dtype = DataType::f32;
        in[7] = p;
        NNOPS_EXPECT_EQ(lstm_validate(ok_a, in, gout), Status::unsupported);

        // The same list without P is fine.
        in[7] = TensorDesc{};
        NNOPS_EXPECT_TRUE(is_ok(lstm_validate(ok_a, in, gout)));
    }
    // An activation with no kernel here (ScaledTanh and HardSigmoid are ONNX's,
    // not this library's).
    {
        LstmAttributes bad;
        bad.hidden_size = 5;
        bad.activation_f = static_cast<RnnActivation>(42);
        NNOPS_EXPECT_EQ(lstm_validate(bad, make(5), gout), Status::unsupported);
    }
    // NHWC is not a layout this kernel reads.
    {
        LstmAttributes last;
        last.hidden_size = 5;
        last.layout = 1;
        NNOPS_EXPECT_EQ(lstm_validate(last, make(5), gout), Status::unsupported);
    }
    // Too few inputs.
    {
        auto in = make(5);
        in.resize(2);
        NNOPS_EXPECT_EQ(lstm_validate(ok_a, in, gout), Status::invalid_argument);
    }
}

NNOPS_TEST(unsupported_backend_and_dtype) {
    // A backend with no kernel says so instead of running the wrong code.
    LstmAttributes a;
    a.hidden_size = 4;
    Geo g;
    g.T = 2; g.B = 1; g.I = 3; g.H = 4;
    Fixture<float> f;
    f.build(RecurrentMode::Lstm, g);
    ComputeContext other;
    other.backend = Backend::Vulkan;
    NNOPS_EXPECT_EQ(lstm_run(a, f.outs, f.ins, other), Status::unsupported);

    // bf16 is a compute dtype wherever some backend in this build carries it —
    // the descriptor check is backend-free — and the per-backend refusal (an
    // x86-64 CPU has no bf16 kernel) is the compute entry's.
    const bool bf16_build =
        nnops::detail::dtype_admitted<DataType::f32, DataType::f16, DataType::s8>(
            DataType::bf16);
    std::vector<TensorDesc> in(3);
    in[0].rank = 3; in[0].dims = {2, 2, 3}; in[0].dtype = DataType::bf16;
    in[1].rank = 3; in[1].dims = {1, 16, 3}; in[1].dtype = DataType::bf16;
    in[2].rank = 3; in[2].dims = {1, 16, 4}; in[2].dtype = DataType::bf16;
    std::vector<TensorDesc> out(2);
    NNOPS_EXPECT_EQ(lstm_validate(a, in, out),
                    bf16_build ? Status::ok : Status::unsupported);
}

}  // namespace


#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_rnn {

using namespace nnops;
using namespace nnops::test;

namespace {

/// One case's shapes and optional-input mask. Times stay small: the point is
/// the walk, not the flop count, and every step is a launch on both sides.
struct Geo {
    int64_t T = 4, B = 2, I = 3, H = 6;
    RnnDirection dir = RnnDirection::Forward;
    DataType dt = DataType::f32;
    bool bias = true;
    bool seq = false;
    bool h0 = false;
    bool c0 = false;
    bool want_y = true;
    bool want_yc = true;
    /// Extra storage at the end of each X and Y row, so both views carry a
    /// pitch. The padding is filled like data; the comparison skips it, and a
    /// write past a row shows up.
    bool padded = false;
    uint64_t seed = 11;
};

std::pair<float, float> tolerance(DataType dt)
{
    // The device reorders the gate sums and rounds the gate buffer differently
    // from the CPU's f16 MMA, so the two f16 routes get the shared budget.
    return dt == DataType::f16 ? std::pair<float, float>{kF16AccumTol, 2e-2f}
                               : std::pair<float, float>{2e-4f, 2e-4f};
}

/// A [B] int32 sequence-length tensor. One row never steps, so the "past its
/// length" path is always exercised; the rest stop somewhere in the sequence.
HostTensor make_sequence(int64_t batch, int64_t seq, uint64_t seed)
{
    HostTensor t;
    t.bytes.assign(static_cast<size_t>(batch) * sizeof(int32_t), std::byte{0});
    auto* p = reinterpret_cast<int32_t*>(t.bytes.data());
    XorShift128 rng(seed);
    for (int64_t b = 0; b < batch; ++b) {
        p[b] = static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(seq + 1));
    }
    if (batch > 0) {
        p[0] = 0;
    }
    const int64_t shape[1] = {batch};
    t.view = TensorView(std::span<const int64_t>(shape, 1), DataType::s32, t.bytes.data());
    return t;
}

template <class AttrT>
void run_case(const Geo& g, RecurrentMode mode, const AttrT& attrs, const char* what)
{
    const int64_t G = recurrent_gates(mode);
    const int64_t D = rnn_num_directions(g.dir);
    const bool lstm = mode == RecurrentMode::Lstm;
    const std::pair<float, float> tol = tolerance(g.dt);

    std::vector<int64_t> x_shape = {g.T, g.B, g.I};
    std::vector<int64_t> w_shape = {D, G * g.H, g.I};
    std::vector<int64_t> r_shape = {D, G * g.H, g.H};
    std::vector<int64_t> b_shape = {D, 2 * G * g.H};
    std::vector<int64_t> h_shape = {D, g.B, g.H};
    std::vector<int64_t> y_shape = {g.T, D, g.B, g.H};

    HostTensor x = make_host_random(x_shape, g.dt, g.padded, g.seed + 1);
    HostTensor w = make_host_random(w_shape, g.dt, false, g.seed + 2);
    HostTensor r = make_host_random(r_shape, g.dt, false, g.seed + 3);
    HostTensor bias;
    HostTensor h0;
    HostTensor c0;
    HostTensor seq;
    if (g.bias) {
        bias = make_host_random(b_shape, g.dt, false, g.seed + 4, -1.0f, 1.0f);
    }
    if (g.seq) {
        seq = make_sequence(g.B, g.T, g.seed + 5);
    }
    if (g.h0) {
        h0 = make_host_random(h_shape, g.dt, false, g.seed + 6, -1.0f, 1.0f);
    }
    if (lstm && g.c0) {
        c0 = make_host_random(h_shape, g.dt, false, g.seed + 7, -1.0f, 1.0f);
    }

    // Inputs: 0 X, 1 W, 2 R, 3 B, 4 sequence_lens, 5 initial_h, 6 initial_c.
    // Trailing absence is a shorter list; a hole stays an empty view.
    std::vector<TensorView> ins = {x.view, w.view, r.view};
    const auto put = [&](size_t i, bool present, const HostTensor& t) {
        if (i >= ins.size()) {
            ins.resize(i + 1);
        }
        ins[i] = present ? t.view : TensorView{};
    };
    put(3, g.bias, bias);
    put(4, g.seq, seq);
    put(5, g.h0, h0);
    if (lstm) {
        put(6, g.c0, c0);
    }
    while (!ins.empty() && ins.back().is_empty()) {
        ins.pop_back();
    }

    // Outputs: 0 Y, 1 Y_h, 2 Y_c (LSTM only).
    HostTensor y;
    HostTensor yh = make_host_zeroed(h_shape, g.dt, false);
    HostTensor yc;
    if (g.want_y) {
        y = make_host_zeroed(y_shape, g.dt, g.padded);
    }
    if (lstm && g.want_yc) {
        yc = make_host_zeroed(h_shape, g.dt, false);
    }
    std::vector<TensorView> outs;
    std::vector<const HostTensor*> out_src;
    outs.push_back(g.want_y ? y.view : TensorView{});
    out_src.push_back(g.want_y ? &y : nullptr);
    outs.push_back(yh.view);
    out_src.push_back(&yh);
    if (lstm) {
        outs.push_back(g.want_yc ? yc.view : TensorView{});
        out_src.push_back(g.want_yc ? &yc : nullptr);
    }

    const test::BackendOp op = test::recurrent_op(attrs);
    const Status cpu_st = op.compute(Backend::CPU, outs, ins);
    if (cpu_st != Status::ok) {
        throw std::runtime_error(std::string(what) + ": cpu compute failed");
    }

    // The same bytes on the device. An absent optional stays an empty view --
    // uploading a zero-size buffer would hand the kernel a live pointer to one
    // byte, which is not the same thing.
    std::vector<const HostTensor*> src(ins.size(), nullptr);
    src[0] = &x;
    src[1] = &w;
    src[2] = &r;
    if (g.bias) { src[3] = &bias; }
    if (g.seq) { src[4] = &seq; }
    if (g.h0) { src[5] = &h0; }
    if (lstm && g.c0) { src[6] = &c0; }

    std::vector<DeviceTensor> dins_store;
    dins_store.reserve(ins.size());
    std::vector<TensorView> dins;
    dins.reserve(ins.size());
    for (size_t i = 0; i < ins.size(); ++i) {
        if (src[i] == nullptr) {
            dins.push_back(TensorView{});
        } else {
            dins_store.push_back(to_device(*src[i]));
            dins.push_back(dins_store.back().view);
        }
    }

    std::vector<DeviceTensor> douts(outs.size());
    std::vector<TensorView> dv(outs.size());
    for (size_t i = 0; i < outs.size(); ++i) {
        if (outs[i].is_empty()) {
            dv[i] = TensorView{};
            continue;
        }
        const bool padded = (i == 0 && g.padded);
        HostTensor zero = make_host_zeroed(outs[i].shape_span(), g.dt, padded);
        douts[i] = alloc_like(outs[i], zero);
        dv[i] = douts[i].view;
    }

    const Status dev_st = op.compute(Backend::CUDA, dv, dins);
    if (dev_st != Status::ok) {
        throw std::runtime_error(std::string(what) + ": cuda compute returned " +
                                 to_string(dev_st));
    }
    CudaBuffer::sync();

    for (size_t i = 0; i < outs.size(); ++i) {
        if (outs[i].is_empty()) {
            continue;
        }
        const bool padded = (i == 0 && g.padded);
        HostTensor got = make_host_zeroed(outs[i].shape_span(), g.dt, padded);
        from_device(douts[i], got);
        expect_same(got, *out_src[i], tol.first, tol.second, what);
    }
}

RnnAttributes rnn_attrs(const Geo& g, RnnActivation act = RnnActivation::Tanh,
                        float clip = 0.0f)
{
    RnnAttributes a;
    a.hidden_size = g.H;
    a.direction = g.dir;
    a.activation = act;
    a.clip = clip;
    return a;
}

GruAttributes gru_attrs(const Geo& g, bool lbr, float clip = 0.0f)
{
    GruAttributes a;
    a.hidden_size = g.H;
    a.direction = g.dir;
    a.linear_before_reset = lbr;
    a.clip = clip;
    return a;
}

LstmAttributes lstm_attrs(const Geo& g, bool input_forget = false, float clip = 0.0f)
{
    LstmAttributes a;
    a.hidden_size = g.H;
    a.direction = g.dir;
    a.input_forget = input_forget;
    a.clip = clip;
    return a;
}

// =========================================================================
//  RNN
// =========================================================================

NNOPS_TEST(cuda_rnn_forward) {
    Geo g;
    g.T = 5;
    g.B = 3;
    g.I = 7;
    g.H = 6;
    run_case(g, RecurrentMode::Rnn, rnn_attrs(g), "rnn forward");
}

NNOPS_TEST(cuda_rnn_reverse_with_state_and_lens) {
    Geo g;
    g.T = 6;
    g.B = 4;
    g.I = 5;
    g.H = 5;
    g.dir = RnnDirection::Reverse;
    g.seq = true;
    g.h0 = true;
    g.padded = true;
    run_case(g, RecurrentMode::Rnn, rnn_attrs(g), "rnn reverse");
}

NNOPS_TEST(cuda_rnn_f16) {
    Geo g;
    g.T = 4;
    g.B = 2;
    g.I = 5;
    g.H = 9;
    g.dt = DataType::f16;
    g.seq = true;
    g.h0 = true;
    run_case(g, RecurrentMode::Rnn, rnn_attrs(g), "rnn f16");
}

NNOPS_TEST(cuda_rnn_relu_and_elu) {
    Geo g;
    g.T = 3;
    g.B = 2;
    g.I = 4;
    g.H = 7;
    for (RnnActivation act : {RnnActivation::Relu, RnnActivation::LeakyRelu,
                              RnnActivation::Elu}) {
        g.seed += 3;
        run_case(g, RecurrentMode::Rnn, rnn_attrs(g, act, 1.5f),
                                     "rnn nonlinear activation");
    }
}

// =========================================================================
//  GRU
// =========================================================================

NNOPS_TEST(cuda_gru_both_reset_readings) {
    Geo g;
    g.T = 5;
    g.B = 3;
    g.I = 4;
    g.H = 7;
    g.seq = true;
    g.h0 = true;
    for (bool lbr : {false, true}) {
        g.seed += 11;
        run_case(g, RecurrentMode::Gru, gru_attrs(g, lbr),
                                     lbr ? "gru linear_before_reset" : "gru reset-before");
    }
}

NNOPS_TEST(cuda_gru_bidirectional_f16) {
    Geo g;
    g.T = 4;
    g.B = 2;
    g.I = 6;
    g.H = 5;
    g.dt = DataType::f16;
    g.dir = RnnDirection::Bidirectional;
    g.bias = true;
    run_case(g, RecurrentMode::Gru, gru_attrs(g, false, 0.75f),
                                 "gru bidirectional f16");
}

// =========================================================================
//  LSTM
// =========================================================================

NNOPS_TEST(cuda_lstm_forward_with_cell) {
    Geo g;
    g.T = 5;
    g.B = 3;
    g.I = 6;
    g.H = 8;
    g.seq = true;
    g.h0 = true;
    g.c0 = true;
    run_case(g, RecurrentMode::Lstm, lstm_attrs(g), "lstm forward");
}

NNOPS_TEST(cuda_lstm_bidirectional_reverse_paths) {
    Geo g;
    g.T = 6;
    g.B = 2;
    g.I = 3;
    g.H = 5;
    g.dir = RnnDirection::Bidirectional;
    g.seq = true;
    g.h0 = true;
    g.c0 = true;
    g.padded = true;
    run_case(g, RecurrentMode::Lstm, lstm_attrs(g),
                                   "lstm bidirectional");
}

NNOPS_TEST(cuda_lstm_input_forget_and_clip) {
    Geo g;
    g.T = 4;
    g.B = 3;
    g.I = 5;
    g.H = 6;
    g.h0 = true;
    g.c0 = true;
    run_case(g, RecurrentMode::Lstm,
                                   lstm_attrs(g, /*input_forget=*/true, 0.5f),
                                   "lstm input_forget + clip");
}

NNOPS_TEST(cuda_lstm_f16) {
    Geo g;
    g.T = 4;
    g.B = 2;
    g.I = 5;
    g.H = 7;
    g.dt = DataType::f16;
    g.seq = true;
    g.h0 = true;
    g.c0 = true;
    run_case(g, RecurrentMode::Lstm, lstm_attrs(g), "lstm f16");
}

NNOPS_TEST(cuda_lstm_single_step_and_no_y) {
    Geo g;
    g.T = 1;
    g.B = 3;
    g.I = 4;
    g.H = 5;
    run_case(g, RecurrentMode::Lstm, lstm_attrs(g),
                                   "lstm single step");

    Geo only_state = g;
    only_state.want_y = false;
    only_state.h0 = true;
    only_state.c0 = true;
    run_case(only_state, RecurrentMode::Lstm, lstm_attrs(only_state),
                                   "lstm without Y");
}

NNOPS_TEST(cuda_lstm_single_row_batch) {
    // One row is the narrow-m pose of both products, and the only way a phase
    // grid collapses to one block.
    Geo g;
    g.T = 5;
    g.B = 1;
    g.I = 4;
    g.H = 9;
    g.seq = true;
    g.h0 = true;
    g.c0 = true;
    run_case(g, RecurrentMode::Lstm, lstm_attrs(g), "lstm B = 1");
}

NNOPS_TEST(cuda_lstm_hidden_one) {
    Geo g;
    g.T = 3;
    g.B = 2;
    g.I = 2;
    g.H = 1;
    run_case(g, RecurrentMode::Lstm, lstm_attrs(g), "lstm H = 1");
}

// =========================================================================
//  Wide hidden sizes: the hinted narrow products
// =========================================================================

/// The step and projection products are handed a split count of their own when
/// they are short and narrow (see narrow_split_hint). That path only opens for
/// a vectorisable pose — a hidden size on the 16 B bound and K ≥ 256 — which
/// the small fixtures above do not reach, so these cases walk it: H a multiple
/// of eight, K = H at 256 and 512, and both f32 and f16.
NNOPS_TEST(cuda_lstm_hinted_split_f32) {
    Geo g;
    g.T = 4;
    g.B = 8;
    g.I = 64;
    g.H = 256;
    g.seq = true;
    g.h0 = true;
    g.c0 = true;
    run_case(g, RecurrentMode::Lstm, lstm_attrs(g),
                                   "lstm hinted split f32");
}

NNOPS_TEST(cuda_lstm_hinted_split_f16) {
    Geo g;
    g.T = 4;
    g.B = 8;
    g.I = 64;
    g.H = 256;
    g.dt = DataType::f16;
    g.seq = true;
    g.h0 = true;
    g.c0 = true;
    run_case(g, RecurrentMode::Lstm, lstm_attrs(g),
                                   "lstm hinted split f16");
}

/// A wide hidden with a single batch row takes the cooperative persistent
/// timeline: the hidden axis is split over several blocks and the blocks meet
/// at a grid barrier per timestep. Cover all three one-phase kinds plus f16.
NNOPS_TEST(cuda_lstm_grid_timeline_f32) {
    Geo g;
    g.T = 4;
    g.B = 1;
    g.I = 64;
    g.H = 256;
    g.seq = true;
    g.h0 = true;
    g.c0 = true;
    run_case(g, RecurrentMode::Lstm, lstm_attrs(g),
                                   "lstm grid timeline f32");
}

NNOPS_TEST(cuda_lstm_grid_timeline_f16) {
    Geo g;
    g.T = 4;
    g.B = 1;
    g.I = 32;
    g.H = 128;
    g.dt = DataType::f16;
    g.seq = true;
    g.h0 = true;
    g.c0 = true;
    run_case(g, RecurrentMode::Lstm, lstm_attrs(g),
                                   "lstm grid timeline f16");
}

NNOPS_TEST(cuda_gru_lbr_grid_timeline_f32) {
    Geo g;
    g.T = 3;
    g.B = 1;
    g.I = 32;
    g.H = 128;
    g.seq = true;
    g.h0 = true;
    run_case(g, RecurrentMode::Gru, gru_attrs(g, true),
                                   "gru lbr grid timeline f32");
}

NNOPS_TEST(cuda_rnn_grid_timeline_f32) {
    Geo g;
    g.T = 3;
    g.B = 1;
    g.I = 32;
    g.H = 128;
    g.seq = true;
    g.h0 = true;
    run_case(g, RecurrentMode::Rnn, rnn_attrs(g),
                                   "rnn grid timeline f32");
}

NNOPS_TEST(cuda_rnn_hinted_split_f32) {
    // RNN's gate row is H, so H = 512 puts both products on the narrowest grid.
    Geo g;
    g.T = 4;
    g.B = 8;
    g.I = 64;
    g.H = 512;
    g.seq = true;
    g.h0 = true;
    run_case(g, RecurrentMode::Rnn, rnn_attrs(g),
                                 "rnn hinted split f32");
}

NNOPS_TEST(cuda_gru_hinted_split_f16) {
    // Both readings: lbr splits the gate row into 2H + H phases, the other into
    // one 3H pass, so the two walk different hint values.
    Geo g;
    g.T = 4;
    g.B = 8;
    g.I = 64;
    g.H = 256;
    g.dt = DataType::f16;
    g.seq = true;
    g.h0 = true;
    for (bool lbr : {false, true}) {
        g.seed += 7;
        run_case(g, RecurrentMode::Gru, gru_attrs(g, lbr),
                                     lbr ? "gru hinted f16 lbr" : "gru hinted f16");
    }
}

NNOPS_TEST(cuda_lstm_decode_hinted_projection) {
    // T = 1 makes the input projection a short-M product as well, which is the
    // other place the hint is applied.
    Geo g;
    g.T = 1;
    g.B = 8;
    g.I = 256;
    g.H = 256;
    g.h0 = true;
    g.c0 = true;
    run_case(g, RecurrentMode::Lstm, lstm_attrs(g),
                                   "lstm decode hinted projection");
}

/// bf16 is admitted on the CUDA backend (the x86 CPU has no bf16 kernel), so the
/// oracle is the f32 CPU route over inputs that are already bf16-representable:
/// every value is rounded first, which makes the only difference between the two
/// runs the device's bf16 rounding of the gate products and the state.
NNOPS_TEST(cuda_lstm_bf16_against_rounded_f32) {
    const int64_t Tn = 4, B = 2, I = 5, H = 6, D = 1, G = 4;
    const std::vector<int64_t> x_shape = {Tn, B, I};
    const std::vector<int64_t> w_shape = {D, G * H, I};
    const std::vector<int64_t> r_shape = {D, G * H, H};
    const std::vector<int64_t> b_shape = {D, 2 * G * H};
    const std::vector<int64_t> h_shape = {D, B, H};
    const std::vector<int64_t> y_shape = {Tn, D, B, H};

    HostTensor x = bf16_rounded_host(make_host_random(x_shape, DataType::f32, false, 101));
    HostTensor w = bf16_rounded_host(make_host_random(w_shape, DataType::f32, false, 103));
    HostTensor r = bf16_rounded_host(make_host_random(r_shape, DataType::f32, false, 107));
    HostTensor b = bf16_rounded_host(
        make_host_random(b_shape, DataType::f32, false, 109, -1.0f, 1.0f));
    HostTensor h0 = bf16_rounded_host(
        make_host_random(h_shape, DataType::f32, false, 113, -1.0f, 1.0f));
    HostTensor c0 = bf16_rounded_host(
        make_host_random(h_shape, DataType::f32, false, 127, -1.0f, 1.0f));
    HostTensor y = make_host_zeroed(y_shape, DataType::f32, false);
    HostTensor yh = make_host_zeroed(h_shape, DataType::f32, false);
    HostTensor yc = make_host_zeroed(h_shape, DataType::f32, false);

    const std::vector<TensorView> ins = {x.view, w.view, r.view, b.view, TensorView{},
                                         h0.view, c0.view};
    std::vector<TensorView> outs = {y.view, yh.view, yc.view};

    LstmAttributes a;
    a.hidden_size = H;
    const test::BackendOp op_cpu = test::recurrent_op(a);
    if (op_cpu.compute(Backend::CPU, outs, ins) != Status::ok) {
        throw std::runtime_error("lstm bf16: cpu oracle failed");
    }

    HostTensor xb = to_bf16_host(x, false);
    HostTensor wb = to_bf16_host(w, false);
    HostTensor rb = to_bf16_host(r, false);
    HostTensor bb = to_bf16_host(b, false);
    HostTensor hb = to_bf16_host(h0, false);
    HostTensor cb = to_bf16_host(c0, false);
    DeviceTensor dx = to_device(xb);
    DeviceTensor dw = to_device(wb);
    DeviceTensor dr = to_device(rb);
    DeviceTensor db = to_device(bb);
    DeviceTensor dh = to_device(hb);
    DeviceTensor dc = to_device(cb);

    HostTensor zy = make_host_zeroed(y_shape, DataType::bf16, false);
    HostTensor zyh = make_host_zeroed(h_shape, DataType::bf16, false);
    HostTensor zyc = make_host_zeroed(h_shape, DataType::bf16, false);
    DeviceTensor dy = alloc_like(zy.view, zy);
    DeviceTensor dyh = alloc_like(zyh.view, zyh);
    DeviceTensor dyc = alloc_like(zyc.view, zyc);

    std::vector<TensorView> dins = {dx.view, dw.view, dr.view, db.view, TensorView{},
                                    dh.view, dc.view};
    std::vector<TensorView> douts = {dy.view, dyh.view, dyc.view};

    const Status st = op_cpu.compute(Backend::CUDA, douts, dins);
    if (st != Status::ok) {
        throw std::runtime_error(std::string("lstm bf16: cuda compute returned ") +
                                 to_string(st));
    }
    CudaBuffer::sync();

    HostTensor gy = make_host_zeroed(y_shape, DataType::bf16, false);
    HostTensor gyh = make_host_zeroed(h_shape, DataType::bf16, false);
    HostTensor gyc = make_host_zeroed(h_shape, DataType::bf16, false);
    from_device(dy, gy);
    from_device(dyh, gyh);
    from_device(dyc, gyc);

    // Compare in one dtype: the reference is rounded to bf16 too, so the two
    // sides differ only by the device's own bf16 rounding. bf16 keeps seven
    // mantissa bits and the state is re-rounded every step, hence the budget.
    constexpr float kTol = 3e-2f;
    expect_same(gy, to_bf16_host(y, false), kTol, kTol, "lstm bf16 Y");
    expect_same(gyh, to_bf16_host(yh, false), kTol, kTol, "lstm bf16 Y_h");
    expect_same(gyc, to_bf16_host(yc, false), kTol, kTol, "lstm bf16 Y_c");
}

NNOPS_TEST(cuda_rnn_rejects_prepacked) {
    // A PackedRecurrent view is a CPU-packer blob this driver has no reader
    // for; it is refused rather than misread. (An s8 weight is the W8A8 route
    // the cases below cover.)
    std::vector<float> blob(64, 0.0f);
    std::vector<float> x(2 * 1 * 2, 0.0f);
    std::vector<float> r(1 * 2 * 2, 0.0f);
    const int64_t xs[] = {2, 1, 2};
    const int64_t ws[] = {64};
    const int64_t rs[] = {1, 2, 2};
    RnnAttributes a;
    a.hidden_size = 2;
    const test::BackendOp op = test::recurrent_op(a);
    TensorView xv(xs, DataType::f32, x.data());
    TensorView wv(ws, DataType::f32, blob.data(), TensorLayout::PackedRecurrent);
    TensorView rv(rs, DataType::f32, r.data());
    const TensorView ins[] = {xv, wv, rv};
    const int64_t ys[] = {2, 1, 1, 2};
    std::vector<float> y(2 * 1 * 1 * 2, 0.0f);
    std::vector<float> yh(1 * 1 * 2, 0.0f);
    TensorView yv(ys, DataType::f32, y.data());
    const int64_t hs[] = {1, 1, 2};
    TensorView hv(hs, DataType::f32, yh.data());
    TensorView outs[] = {yv, hv};
    const Status st = op.compute(Backend::CUDA, outs, ins);
    if (st != Status::unsupported) {
        throw std::runtime_error(std::string("prepacked W: status ") + to_string(st));
    }
}

}  // namespace

// =========================================================================
//  W8A8 — s8 weights, the activation quantized per row
// =========================================================================

/// One quantized layer: s8 W and R with symmetric per-gate-row scales (one
/// table per direction), the compute dtype's bias and state, and either a
/// floating X — quantized per row on the fly — or an s8 X with its own
/// per-token table.
template <class AttrT>
void run_q8_case(const Geo& g, RecurrentMode mode, const AttrT& attrs, bool x_s8,
                 const char* what)
{
    const int64_t G = recurrent_gates(mode);
    const int64_t D = rnn_num_directions(g.dir);
    const bool lstm = mode == RecurrentMode::Lstm;
    const std::pair<float, float> tol = tolerance(g.dt);

    const std::vector<int64_t> x_shape = {g.T, g.B, g.I};
    const std::vector<int64_t> w_shape = {D, G * g.H, g.I};
    const std::vector<int64_t> r_shape = {D, G * g.H, g.H};
    const std::vector<int64_t> b_shape = {D, 2 * G * g.H};
    const std::vector<int64_t> h_shape = {D, g.B, g.H};
    const std::vector<int64_t> y_shape = {g.T, D, g.B, g.H};

    const int64_t rows = g.T * g.B;
    HostTensor x;
    QuantParams qx;
    std::vector<float> x_sc(static_cast<size_t>(rows));
    if (x_s8) {
        x = make_host_int(x_shape, DataType::s8, g.seed + 1, -127, 127);
        for (int64_t i = 0; i < rows; ++i) {
            x_sc[static_cast<size_t>(i)] = 0.01f + 0.002f * float(i % 5);
        }
        qx.granularity = QuantGranularity::PerToken;
        qx.scale_data = x_sc.data();
        qx.num_scales = rows;
        x.view = with_quant_params(x.view, qx);
    } else {
        x = make_host_random(x_shape, g.dt, g.padded, g.seed + 1);
    }

    test::XorShift128 rng(g.seed + 2);
    std::vector<int8_t> w(static_cast<size_t>(D * G * g.H * g.I));
    std::vector<int8_t> r(static_cast<size_t>(D * G * g.H * g.H));
    for (auto& e : w) { e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127); }
    for (auto& e : r) { e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127); }
    std::vector<float> w_sc(static_cast<size_t>(D * G * g.H));
    std::vector<float> r_sc(static_cast<size_t>(D * G * g.H));
    for (int64_t i = 0; i < D * G * g.H; ++i) {
        w_sc[static_cast<size_t>(i)] = 0.003f + 0.001f * float(i % 4);
        r_sc[static_cast<size_t>(i)] = 0.002f + 0.001f * float(i % 5);
    }
    QuantParams qw;
    qw.granularity = QuantGranularity::PerToken;
    qw.scale_data = w_sc.data();
    qw.num_scales = D * G * g.H;
    QuantParams qr;
    qr.granularity = QuantGranularity::PerToken;
    qr.scale_data = r_sc.data();
    qr.num_scales = D * G * g.H;

    HostTensor bias;
    HostTensor h0;
    HostTensor c0;
    if (g.bias) {
        bias = make_host_random(b_shape, g.dt, false, g.seed + 4, -1.0f, 1.0f);
    }
    if (g.h0) { h0 = make_host_random(h_shape, g.dt, false, g.seed + 6, -1.0f, 1.0f); }
    if (lstm && g.c0) { c0 = make_host_random(h_shape, g.dt, false, g.seed + 7, -1.0f, 1.0f); }

    TensorView wv = TensorView(std::span<const int64_t>(w_shape.data(), 3), DataType::s8,
                               w.data(), TensorLayout::Dense, qw);
    TensorView rv = TensorView(std::span<const int64_t>(r_shape.data(), 3), DataType::s8,
                               r.data(), TensorLayout::Dense, qr);
    std::vector<TensorView> ins = {x.view, wv, rv};
    const auto put = [&](size_t i, bool present, const HostTensor& t) {
        if (i >= ins.size()) { ins.resize(i + 1); }
        ins[i] = present ? t.view : TensorView{};
    };
    put(3, g.bias, bias);
    put(4, false, bias);
    put(5, g.h0, h0);
    if (lstm) { put(6, g.c0, c0); }
    while (!ins.empty() && ins.back().is_empty()) { ins.pop_back(); }

    HostTensor y = make_host_zeroed(y_shape, g.dt, g.padded);
    HostTensor yh = make_host_zeroed(h_shape, g.dt, false);
    HostTensor yc;
    if (lstm) { yc = make_host_zeroed(h_shape, g.dt, false); }
    std::vector<TensorView> outs = {y.view, yh.view};
    if (lstm) { outs.push_back(yc.view); }

    const test::BackendOp op_cpu = test::recurrent_op(attrs);
    if (op_cpu.compute(Backend::CPU, outs, ins) != Status::ok) {
        throw std::runtime_error(std::string(what) + ": cpu compute failed");
    }

    const HostTensor* src[7] = {&x, nullptr, nullptr, g.bias ? &bias : nullptr, nullptr,
                                g.h0 ? &h0 : nullptr, (lstm && g.c0) ? &c0 : nullptr};

    std::vector<TensorView> dins(ins.size());
    std::vector<DeviceTensor> store;
    std::vector<CudaBuffer> wbuf(2);
    for (size_t i = 0; i < ins.size(); ++i) {
        if (i == 1 || i == 2) {
            const std::vector<int8_t>& bytes = (i == 1) ? w : r;
            wbuf[i - 1] = CudaBuffer(bytes.size());
            wbuf[i - 1].upload(bytes.data(), bytes.size());
            const std::vector<int64_t>& sh = (i == 1) ? w_shape : r_shape;
            dins[i] = TensorView(std::span<const int64_t>(sh.data(), 3), DataType::s8,
                                 wbuf[i - 1].data(), TensorLayout::Dense,
                                 (i == 1) ? qw : qr);
        } else if (src[i] != nullptr) {
            store.push_back(to_device(*src[i]));
            TensorView v = store.back().view;
            if (i == 0 && x_s8) { v = with_quant_params(v, qx); }
            dins[i] = v;
        } else {
            dins[i] = TensorView{};
        }
    }

    std::vector<DeviceTensor> douts(outs.size());
    std::vector<TensorView> dv(outs.size());
    for (size_t i = 0; i < outs.size(); ++i) {
        const bool padded = (i == 0 && g.padded);
        HostTensor zero = make_host_zeroed(outs[i].shape_span(), g.dt, padded);
        douts[i] = alloc_like(outs[i], zero);
        dv[i] = douts[i].view;
    }

    const Status st = op_cpu.compute(Backend::CUDA, dv, dins);
    if (st != Status::ok) {
        throw std::runtime_error(std::string(what) + ": cuda compute returned " +
                                 to_string(st));
    }
    CudaBuffer::sync();

    const HostTensor* want[] = {&y, &yh, lstm ? &yc : nullptr};
    for (size_t i = 0; i < outs.size(); ++i) {
        const bool padded = (i == 0 && g.padded);
        HostTensor got = make_host_zeroed(outs[i].shape_span(), g.dt, padded);
        from_device(douts[i], got);
        expect_same(got, *want[i], tol.first, tol.second, what);
    }
}

NNOPS_TEST(cuda_rnn_w8a8) {
    Geo g;
    g.seed = 91;
    run_q8_case(g, RecurrentMode::Rnn, rnn_attrs(g), false, "rnn w8a8");
}

NNOPS_TEST(cuda_lstm_w8a8_bidirectional) {
    Geo g;
    g.dir = RnnDirection::Bidirectional;
    g.bias = true;
    g.h0 = true;
    g.c0 = true;
    g.padded = true;
    g.seed = 93;
    run_q8_case(g, RecurrentMode::Lstm, lstm_attrs(g), false,
                                      "lstm w8a8 bidirectional");
}

NNOPS_TEST(cuda_gru_w8a8_f16) {
    for (bool lbr : {false, true}) {
        Geo g;
        g.dt = DataType::f16;
        g.B = 1;
        g.T = 3;
        g.seed = 95 + (lbr ? 1 : 0);
        run_q8_case(g, RecurrentMode::Gru, gru_attrs(g, lbr), false,
                                        lbr ? "gru lbr w8a8 f16" : "gru w8a8 f16");
    }
}

NNOPS_TEST(cuda_rnn_w8a8_s8_activation) {
    Geo g;
    g.seed = 97;
    run_q8_case(g, RecurrentMode::Rnn, rnn_attrs(g), true,
                                    "rnn w8a8 s8 activation");
}
}  // namespace cuda_merged_merged_rnn
#endif  // NNOPS_HAS_CUDA
