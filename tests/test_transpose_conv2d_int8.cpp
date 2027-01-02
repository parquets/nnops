/// @file test_transpose_conv2d_int8.cpp
/// @brief Bit-exactness tests for the quantized TransposeConv2D route (CPU and
///        CUDA).
///
/// Route matrix: activation u8 / s8 / f16 / f32 (per-tensor QuantParams) ×
/// weight s8 (per-channel QuantParams) → f32 / f16 / s8 / u8 output, across
/// bias, epilogues, groups and depthwise, stride / dilation / padding /
/// output_padding.
///
/// Every table-driven case is compared bit for bit against
/// `transpose_conv2d_int8_ref`. The dot product is integer, so the kernel's
/// GEMM order and the reference's ic-outer order agree exactly, and both sides
/// share the dequant/requant expression. The fp-activation cases use a
/// power-of-two activation scale, which makes x·(1/scale) exact.
///
/// The kernel runs on NHWC storage and the reference on the same values in
/// dense order, converting the result back before the comparison: the layouts
/// are a permutation, so the bits must survive it.
///
/// Integer destinations run the epilogue activation on the int32 accumulator
/// before the requant; the asymmetric-activation / symmetric-weight cases give
/// the compensation both live terms.
///
/// Threading is part of the contract: the same case must give identical bits at
/// 2/4/8 threads, since an output row's merge has to stay inside its own task.

#include "nnops/ops/transpose_conv2d.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/detail/half.hpp"
#include "backend/cpu/matmul/matmul.h"
#include "common/test_harness.hpp"
#include "common/cpu_pool.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"
#include "common/channel_last.hpp"
#ifdef NNOPS_HAS_CUDA
#include "common/cuda_test_helper.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace nnops;
using nnops::backend::cpu::half;
using nnops::backend::cpu::float_to_half;
using nnops::backend::cpu::half_to_bits;
using nnops::backend::cpu::half_to_float;

namespace nnops::backend::cpu::reference {
void transpose_conv2d_int8_ref(const TransposeConv2DAttributes& attrs,
                               TensorView& output,
                               std::span<const TensorView> inputs,
                               const ComputeContext& ctx);
}

namespace {

QuantParams per_tensor(float scale, int32_t zp) {
    QuantParams qp;
    qp.granularity = QuantGranularity::PerTensor;
    qp.scale = scale;
    qp.zero_point = zp;
    return qp;
}

QuantParams per_channel(const float* scale, const int32_t* zp, int64_t n) {
    QuantParams qp;
    qp.granularity = QuantGranularity::PerChannel;
    qp.scale_data = scale;
    qp.zero_point_data = zp;
    qp.num_scales = n;
    return qp;
}

/// float → s8/u8 storage, with the arithmetic the kernels use.
int32_t quant_int(float x, float inv_scale, int32_t zp, bool u8) {
    const int32_t qmin = u8 ? 0 : -128;
    const int32_t qmax = u8 ? 255 : 127;
    int32_t q = static_cast<int32_t>(std::nearbyintf(x * inv_scale)) + zp;
    return std::min(std::max(q, qmin), qmax);
}

inline size_t elem_size(DataType dt) {
    return static_cast<size_t>(data_type_size(dt));
}

struct Case {
    std::array<int64_t, 4> ishape = {1, 1, 3, 3};  // N, IC, IH, IW
    std::array<int64_t, 4> wshape = {1, 1, 2, 2};  // IC, OC/G, KH, KW
    int64_t kh = 2, kw = 2, sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1;
    int64_t out_pad_h = 0, out_pad_w = 0;
    int64_t groups = 1;
    DataType act = DataType::s8;      // activation storage / dtype
    DataType out = DataType::f32;     // output dtype
    DataType act_q = DataType::s8;    // act_quant_dtype (fp activations only)
    bool bias = false;
    float s_x = 0.0078125f;           // 1/128 — exact in binary
    int32_t zp_x = 0;
    float s_out = 0.03125f;           // requant scale, integer output only
    int32_t zp_out = 0;
    bool asym_w = false;              // per-channel weight zero point != 0
    EpilogueActivateType ep = EpilogueActivateType::None;
    int64_t in_pitch = 0;             // > IW → pitched input storage
    int64_t out_pitch = 0;            // > OW → pitched output storage
    uint64_t seed = 1;
};

/// Owns a case's dense-order buffers and the views over them — views last, so a
/// resize dangles. A case permutes these on the way in and out.
struct Fixture {
    Case c;
    std::vector<uint8_t> act;         // activation storage
    std::vector<int8_t>  w;           // weight storage [IC][OC/G][KH][KW]
    std::vector<uint8_t> bias;        // bias storage (empty when unused)
    std::vector<float>   w_s;         // per-channel weight scales
    std::vector<int32_t> w_zp;        // per-channel weight zero points
    QuantParams qa, qw;
    QuantParams out_q;                // the requant's parameters (integer output)
    TransposeConv2DAttributes attrs;
    std::vector<TensorView> ins;

    explicit Fixture(const Case& cs) : c(cs) {
        const int64_t N = c.ishape[0], IC = c.ishape[1];
        const int64_t IH = c.ishape[2], IW = c.ishape[3];
        const int64_t OC = c.wshape[1] * c.groups;
        const int64_t pitch = c.in_pitch ? c.in_pitch : IW;
        const bool is_u8 = (c.act == DataType::u8);
        const bool int_out = (c.out == DataType::s8 || c.out == DataType::u8);

        // ---- activation ----
        act.resize(static_cast<size_t>(N * IC * IH * pitch) * elem_size(c.act));
        {
            test::XorShift128 rng(c.seed);
            const float inv = 1.0f / c.s_x;
            for (int64_t i = 0; i < N * IC * IH; ++i) {
                for (int64_t w = 0; w < pitch; ++w) {
                    const int64_t idx = i * pitch + w;
                    // Pitch tail sentinel: reading past the row shows up here.
                    const float x = (w < IW) ? rng.next_float(-1.0f, 1.0f) : 1000.0f;
                    if (c.act == DataType::f32) {
                        reinterpret_cast<float*>(act.data())[idx] = x;
                    } else if (c.act == DataType::f16) {
                        reinterpret_cast<half*>(act.data())[idx] = float_to_half(x);
                    } else {
                        act[static_cast<size_t>(idx)] = static_cast<uint8_t>(
                            quant_int(x, inv, c.zp_x, is_u8));
                    }
                }
            }
        }

        // ---- weight + its per-channel parameters ----
        NNOPS_EXPECT_EQ(c.wshape[0], IC);
        const int64_t wnumel = IC * c.wshape[1] * c.kh * c.kw;
        w.resize(static_cast<size_t>(wnumel));
        w_s.resize(static_cast<size_t>(OC));
        w_zp.resize(static_cast<size_t>(OC));
        {
            test::XorShift128 rng(c.seed + 1);
            for (int64_t i = 0; i < wnumel; ++i) {
                w[static_cast<size_t>(i)] =
                    static_cast<int8_t>(quant_int(rng.next_float(-1.0f, 1.0f), 127.0f, 0, false));
            }
            for (int64_t oc = 0; oc < OC; ++oc) {
                w_s[static_cast<size_t>(oc)] = 0.01f * static_cast<float>(1 + oc % 5);
                w_zp[static_cast<size_t>(oc)] =
                    c.asym_w ? static_cast<int32_t>(-40 + (oc * 7) % 60) : 0;
            }
        }

        // ---- bias: the output dtype on an fp destination, int32 on s8/u8 ----
        if (c.bias) {
            bias.resize(static_cast<size_t>(OC) *
                        (int_out ? sizeof(int32_t) : elem_size(c.out)));
            test::XorShift128 rng(c.seed + 2);
            for (int64_t oc = 0; oc < OC; ++oc) {
                if (int_out) {
                    reinterpret_cast<int32_t*>(bias.data())[oc] =
                        static_cast<int32_t>(rng.next_float(-1500.0f, 1500.0f));
                    continue;
                }
                const float b = rng.next_float(-0.5f, 0.5f);
                if (c.out == DataType::f16) {
                    reinterpret_cast<half*>(bias.data())[oc] = float_to_half(b);
                } else {
                    reinterpret_cast<float*>(bias.data())[oc] = b;
                }
            }
        }

        // ---- views ----
        qa = per_tensor(c.s_x, c.zp_x);
        qw = per_channel(w_s.data(), w_zp.data(), OC);
        if (int_out) { out_q = per_tensor(c.s_out, c.zp_out); }

        attrs.kernel_size = {c.kh, c.kw};
        attrs.stride = {c.sh, c.sw};
        attrs.dilation = {c.dh, c.dw};
        attrs.padding = {c.ph, c.pw};
        attrs.output_padding = {c.out_pad_h, c.out_pad_w};
        attrs.groups = c.groups;
        attrs.epilogue.type = c.ep;
        attrs.output_dtype = c.out;
        attrs.act_quant_dtype = c.act_q;

        const std::span<const int64_t> ishape(c.ishape.data(), 4);
        if (c.in_pitch) {
            ins.push_back(TensorView(ishape, c.act, act.data(),
                                     c.in_pitch * static_cast<int64_t>(elem_size(c.act)),
                                     TensorLayout::Dense, qa));
        } else {
            ins.push_back(TensorView(ishape, c.act, act.data(), TensorLayout::Dense, qa));
        }
        const std::span<const int64_t> wshape(c.wshape.data(), 4);
        ins.push_back(TensorView(wshape, DataType::s8, w.data(), TensorLayout::Dense, qw));
        if (c.bias) {
            const int64_t bshape[] = {OC};
            const DataType bdt = int_out ? DataType::s32 : c.out;
            ins.push_back(TensorView(bshape, bdt, bias.data(), TensorLayout::Dense));
        }
    }

    std::vector<TensorDesc> descs() const {
        std::vector<TensorDesc> d;
        d.reserve(ins.size());
        for (const auto& v : ins) { d.push_back(v.desc()); }
        return d;
    }
};

/// Deterministic initial output contents (no add_to on this route: overwritten).
void seed_output(std::vector<uint8_t>& buf, DataType dt, uint64_t seed) {
    test::XorShift128 rng(seed);
    if (dt == DataType::s8 || dt == DataType::u8) {
        for (auto& b : buf) { b = static_cast<uint8_t>(rng.next_u64() & 0xFFu); }
        return;
    }
    const int64_t n = static_cast<int64_t>(buf.size() / elem_size(dt));
    for (int64_t i = 0; i < n; ++i) {
        const float v = rng.next_float(-1.0f, 1.0f);
        if (dt == DataType::f16) {
            reinterpret_cast<half*>(buf.data())[i] = float_to_half(v);
        } else {
            reinterpret_cast<float*>(buf.data())[i] = v;
        }
    }
}

/// A view with the QuantParams an integer destination needs.
TensorView make_out_view(const TensorDesc& desc, void* data, const QuantParams& qp,
                         int64_t pitch_elems = 0) {
    auto shape = std::span<const int64_t>(desc.dims.data(), static_cast<size_t>(desc.rank));
    if (pitch_elems > 0) {
        return TensorView(shape, desc.dtype, data,
                          pitch_elems * static_cast<int64_t>(data_type_size(desc.dtype)),
                          desc.layout, qp);
    }
    return TensorView(shape, desc.dtype, data, desc.layout, qp);
}

struct OutPlan { size_t bytes = 0; int64_t pitch = 0; };

OutPlan out_plan(const TensorDesc& od, const Case& c) {
    const int64_t OW = od.dims[static_cast<size_t>(od.rank) - 1];
    OutPlan p;
    p.pitch = c.out_pitch ? c.out_pitch : OW;
    p.bytes = static_cast<size_t>(od.numel() / OW * p.pitch) * elem_size(od.dtype);
    return p;
}

struct Result {
    std::vector<uint8_t> buf;
    TensorDesc desc;
};

/// [N][C][H][W] (pitched rows allowed) → dense [N][H][W][C], element-wise so it
/// works for every storage width.
std::vector<uint8_t> to_cl(std::span<const uint8_t> src, size_t esz, int64_t N,
                           int64_t C, int64_t H, int64_t W, int64_t pitch) {
    std::vector<uint8_t> dst(src.size());
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t h = 0; h < H; ++h) {
                const uint8_t* s = src.data() +
                    (((n * C + c) * H + h) * pitch) * static_cast<int64_t>(esz);
                for (int64_t w = 0; w < W; ++w) {
                    std::memcpy(dst.data() + ((((n * H + h) * W + w) * C + c) *
                                              static_cast<int64_t>(esz)),
                                s + w * static_cast<int64_t>(esz), esz);
                }
            }
        }
    }
    return dst;
}

/// The inverse: dense [N][H][W][C] → dense [N][C][H][W].
std::vector<uint8_t> to_cf(std::span<const uint8_t> src, size_t esz, int64_t N,
                           int64_t C, int64_t H, int64_t W) {
    std::vector<uint8_t> dst(src.size());
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t w = 0; w < W; ++w) {
                    std::memcpy(dst.data() + (((n * C + c) * H + h) * W + w) *
                                              static_cast<int64_t>(esz),
                                src.data() + ((((n * H + h) * W + w) * C + c) *
                                              static_cast<int64_t>(esz)), esz);
                }
            }
        }
    }
    return dst;
}

Result run_route(const Case& c, const ComputeContext& ctx, bool reference) {
    Fixture f(c);

    // Shape inference speaks channel-last whatever the storage, so the query
    // uses the NHWC dims; the reference reads the dense order.
    const int64_t N  = c.ishape[0];
    const int64_t IC = c.ishape[1];
    const int64_t IH = c.ishape[2];
    const int64_t IW = c.ishape[3];
    const int64_t ishape_cl[] = {N, IH, IW, IC};
    std::vector<TensorDesc> cf_ins = f.descs();
    TensorDesc in_cl_desc = cf_ins[0];
    in_cl_desc.dims = std::span<const int64_t>(ishape_cl, 4);
    in_cl_desc.layout = TensorLayout::NHWC;
    std::vector<TensorDesc> q_ins = {in_cl_desc};
    for (size_t i = 1; i < cf_ins.size(); ++i) { q_ins.push_back(cf_ins[i]); }
    TensorDesc cl_out0;
    NNOPS_EXPECT_EQ(transpose_conv2d_output_desc(f.attrs, q_ins, cl_out0), Status::ok);
    const int64_t OH = cl_out0.dims[1];
    const int64_t OW = cl_out0.dims[2];
    const int64_t OC = cl_out0.dims[3];
    const int64_t dense_out_dims[] = {N, OC, OH, OW};
    TensorDesc cf_out = cl_out0;
    cf_out.layout = TensorLayout::Dense;
    cf_out.dims = std::span<const int64_t>(dense_out_dims, 4);
    const TensorDesc* cf_outs_view = &cf_out;
    (void)cf_outs_view;
    const size_t  esz = elem_size(cf_out.dtype);

    if (reference) {
        Result r;
        r.desc = cf_out;
        const OutPlan p = out_plan(cf_out, c);
        r.buf.assign(p.bytes, 0);
        // The same pre-existing contents as the kernel's buffer: a pitched row's
        // tail is nobody's to write, and seeding both makes that show up.
        seed_output(r.buf, cf_out.dtype, c.seed + 3);
        auto out = make_out_view(cf_out, r.buf.data(), f.out_q, p.pitch);
        nnops::backend::cpu::reference::transpose_conv2d_int8_ref(
            f.attrs, out, f.ins, ctx);
        return r;
    }

    // ---- permute the activation in, the output back ----
    const int64_t in_pitch = c.in_pitch ? c.in_pitch : IW;
    std::vector<uint8_t> act_cl =
        to_cl(f.act, elem_size(c.act), N, IC, IH, IW, in_pitch);

    TensorView in_cl(std::span<const int64_t>(ishape_cl, 4), c.act, act_cl.data(),
                     TensorLayout::NHWC, f.qa);

    std::vector<TensorDesc> cl_ins;
    cl_ins.push_back(in_cl.desc());
    for (size_t i = 1; i < f.ins.size(); ++i) { cl_ins.push_back(f.ins[i].desc()); }
    TensorDesc cl_outs2;
    NNOPS_EXPECT_EQ(transpose_conv2d_output_desc(f.attrs, cl_ins, cl_outs2), Status::ok);
    NNOPS_EXPECT_EQ(cl_outs2.dtype, cf_out.dtype);
    NNOPS_EXPECT_EQ(cl_outs2.layout, TensorLayout::NHWC);

    std::vector<uint8_t> out_cl(static_cast<size_t>(cl_outs2.numel()) * esz, 0);
    auto cl_view = make_out_view(cl_outs2, out_cl.data(), f.out_q);

    const TensorView cl_bias = f.ins.size() > 2 ? f.ins[2] : TensorView{};
    NNOPS_EXPECT_EQ(transpose_conv2d(f.attrs, cl_view, in_cl, f.ins[1], cl_bias, ctx),
                    Status::ok);

    Result r;
    r.desc = cf_out;
    r.buf = to_cf(out_cl, esz, N, OC, OH, OW);
    return r;
}

/// First differing output element, as a description (empty when bit-identical).
std::string first_difference(const Result& a, const Result& b) {
    if (a.buf.size() != b.buf.size()) { return "size mismatch"; }
    if (std::memcmp(a.buf.data(), b.buf.data(), a.buf.size()) == 0) { return {}; }

    const size_t esz = elem_size(a.desc.dtype);
    const size_t n = a.buf.size() / esz;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(a.buf.data() + i * esz, b.buf.data() + i * esz, esz) != 0) {
            char msg[160];
            if (a.desc.dtype == DataType::f16) {
                const half* x = reinterpret_cast<const half*>(a.buf.data()) + i;
                const half* y = reinterpret_cast<const half*>(b.buf.data()) + i;
                std::snprintf(msg, sizeof(msg),
                              "elem %zu: kernel 0x%04x (%.6f) vs ref 0x%04x (%.6f)",
                              i, unsigned(half_to_bits(*x)), double(half_to_float(*x)),
                              unsigned(half_to_bits(*y)), double(half_to_float(*y)));
            } else if (a.desc.dtype == DataType::s8) {
                std::snprintf(msg, sizeof(msg), "elem %zu: kernel %d vs ref %d", i,
                              int(static_cast<int8_t>(a.buf[i])),
                              int(static_cast<int8_t>(b.buf[i])));
            } else if (a.desc.dtype == DataType::u8) {
                std::snprintf(msg, sizeof(msg), "elem %zu: kernel %d vs ref %d", i,
                              int(a.buf[i]), int(b.buf[i]));
            } else {
                const float* x = reinterpret_cast<const float*>(a.buf.data()) + i;
                const float* y = reinterpret_cast<const float*>(b.buf.data()) + i;
                std::snprintf(msg, sizeof(msg), "elem %zu: kernel %.9g vs ref %.9g", i,
                              double(*x), double(*y));
            }
            return msg;
        }
    }
    return "byte mismatch with equal elements";
}

/// Run a case through both routes and require bit-identical output.
void expect_matches_ref(const Case& c, const ComputeContext& ctx = {}, int idx = -1) {
    const Result fast = run_route(c, ctx, /*reference=*/false);
    const Result ref  = run_route(c, ctx, /*reference=*/true);
    const std::string diff = first_difference(fast, ref);
    if (!diff.empty()) {
        throw std::runtime_error(std::string("transpose_conv2d_int8 vs reference (case ") +
                                 std::to_string(idx) + ", NHWC" +
                                 "): " + diff);
    }
}

/// Every case compares against the dense-order reference.
void expect_matches_ref_both(Case c, int idx) {
    expect_matches_ref(c, {}, idx);
}

// ============================================================
// Table-driven: every route against the reference, bit for bit
// ============================================================

NNOPS_TEST(tconv2d_i8_matches_ref_fp_out) {
    std::vector<Case> cases;

    // ---- pre-quantized s8 activation, symmetric weight (no compensation) ----
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        cases.push_back(c);
    }
    // ---- stride 2 (the residue classes) + zero point ----
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.sh = c.sw = 2;
        c.ph = c.pw = 1;
        c.zp_x = -7;
        cases.push_back(c);
    }
    // ---- u8 activation: zp == 128 (the classic symmetric u8 form) ----
    {
        Case c;
        c.ishape = {2, 4, 7, 7};
        c.wshape = {4, 6, 3, 3};
        c.kh = c.kw = 3;
        c.act = DataType::u8;
        c.zp_x = 128;
        cases.push_back(c);
    }
    // ---- u8 asymmetric zero point: the plane shift must cancel exactly ----
    {
        Case c;
        c.ishape = {1, 4, 9, 9};
        c.wshape = {4, 6, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        c.act = DataType::u8;
        c.zp_x = 173;
        cases.push_back(c);
    }
    // ---- asymmetric weight zero point ----
    {
        Case c;
        c.ishape = {1, 6, 8, 8};
        c.wshape = {6, 7, 3, 3};
        c.kh = c.kw = 3;
        c.asym_w = true;
        cases.push_back(c);
    }
    // ---- dilation 2 ----
    {
        Case c;
        c.ishape = {1, 4, 6, 6};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.dh = c.dw = 2;
        c.asym_w = true;
        cases.push_back(c);
    }
    // ---- output_padding ----
    {
        Case c;
        c.ishape = {1, 4, 5, 5};
        c.wshape = {4, 8, 1, 1};
        c.kh = c.kw = 1;
        c.sh = c.sw = 2;
        c.out_pad_h = c.out_pad_w = 1;
        cases.push_back(c);
    }
    // ---- groups = 2 ----
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 4, 3, 3};
        c.kh = c.kw = 3;
        c.groups = 2;
        c.ph = c.pw = 1;
        cases.push_back(c);
    }
    // ---- depthwise (groups == IC), the K = 1 GEMM ----
    {
        Case c;
        c.ishape = {1, 8, 9, 9};
        c.wshape = {8, 1, 3, 3};
        c.kh = c.kw = 3;
        c.groups = 8;
        c.sh = c.sw = 2;
        c.ph = c.pw = 1;
        c.bias = true;
        cases.push_back(c);
    }
    // ---- fp32 activation quantized into the plane (s8 storage) ----
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.act = DataType::f32;
        c.act_q = DataType::s8;
        cases.push_back(c);
    }
    // ---- fp32 activation quantized to u8 ----
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.act = DataType::f32;
        c.act_q = DataType::u8;
        c.zp_x = 128;
        c.asym_w = true;
        c.bias = true;
        cases.push_back(c);
    }
    // ---- f16 activation and f16 output ----
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.act = DataType::f16;
        c.out = DataType::f16;
        c.act_q = DataType::u8;
        c.zp_x = 117;
        c.bias = true;
        c.ep = EpilogueActivateType::Sigmoid;
        cases.push_back(c);
    }
    // ---- wide OC over several chunks, bias + Relu6 ----
    {
        Case c;
        c.ishape = {1, 16, 12, 12};
        c.wshape = {16, 160, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        c.act = DataType::u8;
        c.zp_x = 128;
        c.asym_w = true;
        c.bias = true;
        c.ep = EpilogueActivateType::Relu6;
        cases.push_back(c);
    }
    for (size_t i = 0; i < cases.size(); ++i) {
        cases[i].seed = 1000 + i;
        expect_matches_ref_both(cases[i], static_cast<int>(i));
    }
}

// ============================================================
// Epilogues: the clip runs before the activation, matching fp's order
// ============================================================

NNOPS_TEST(tconv2d_i8_epilogues_match_ref) {
    const EpilogueActivateType eps[] = {
        EpilogueActivateType::None,      EpilogueActivateType::Relu,
        EpilogueActivateType::Relu6,     EpilogueActivateType::Gelu,
        EpilogueActivateType::Sigmoid,   EpilogueActivateType::Tanh,
        EpilogueActivateType::LeakyRelu, EpilogueActivateType::Silu,
        EpilogueActivateType::HardSwish, EpilogueActivateType::Elu,
    };
    int seed = 2000;
    for (auto ep : eps) {
        for (int with_bias = 0; with_bias < 2; ++with_bias) {
            Case c;
            c.ishape = {1, 6, 7, 7};
            c.wshape = {6, 8, 3, 3};
            c.kh = c.kw = 3;
            c.ph = c.pw = 1;
            c.zp_x = -5;
            c.asym_w = true;
            c.bias = with_bias != 0;
            c.ep = ep;
            c.seed = static_cast<uint64_t>(seed++);
            expect_matches_ref_both(c, static_cast<int>(seed));
        }
    }
}

// ============================================================
// Integer output (s8 / u8) — int32 bias, requant
// ============================================================

NNOPS_TEST(tconv2d_i8_int_out_matches_ref) {
    std::vector<Case> cases;

    // ---- s8 out / s8 act, asymmetric weight, int32 bias ----
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        c.zp_x = -9;
        c.out = DataType::s8;
        c.asym_w = true;
        c.bias = true;
        c.zp_out = -7;
        cases.push_back(c);
    }
    // ---- u8 out / u8 act with the classic zp 128 ----
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.act = DataType::u8;
        c.zp_x = 128;
        c.out = DataType::u8;
        c.bias = true;
        c.zp_out = 128;
        cases.push_back(c);
    }
    // ---- stride 2 + output_padding, u8 out ----
    {
        Case c;
        c.ishape = {2, 5, 7, 7};
        c.wshape = {5, 6, 3, 3};
        c.kh = c.kw = 3;
        c.sh = c.sw = 2;
        c.ph = c.pw = 1;
        c.out_pad_h = c.out_pad_w = 1;
        c.act = DataType::u8;
        c.zp_x = 173;
        c.out = DataType::u8;
        c.asym_w = true;
        c.zp_out = 3;
        cases.push_back(c);
    }
    // ---- Relu before the requant ----
    {
        Case c;
        c.ishape = {1, 6, 7, 7};
        c.wshape = {6, 8, 3, 3};
        c.kh = c.kw = 3;
        c.out = DataType::s8;
        c.ep = EpilogueActivateType::Relu;
        c.bias = true;
        cases.push_back(c);
    }
    // ---- fp32 activation quantized to s8, s8 out ----
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.act = DataType::f32;
        c.act_q = DataType::s8;
        c.out = DataType::s8;
        c.bias = true;
        cases.push_back(c);
    }
    // ---- f16 activation quantized to u8, u8 out ----
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.act = DataType::f16;
        c.act_q = DataType::u8;
        c.zp_x = 117;
        c.out = DataType::u8;
        c.zp_out = 120;
        cases.push_back(c);
    }
    // ---- groups = 2 ----
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 4, 3, 3};
        c.kh = c.kw = 3;
        c.groups = 2;
        c.out = DataType::s8;
        c.bias = true;
        c.asym_w = true;
        cases.push_back(c);
    }
    // ---- depthwise, u8 out ----
    {
        Case c;
        c.ishape = {1, 8, 9, 9};
        c.wshape = {8, 1, 3, 3};
        c.kh = c.kw = 3;
        c.groups = 8;
        c.ph = c.pw = 1;
        c.out = DataType::u8;
        c.zp_out = 128;
        c.bias = true;
        cases.push_back(c);
    }
    // ---- saturation-heavy requant scale (most outputs clamp) ----
    {
        Case c;
        c.ishape = {1, 16, 10, 10};
        c.wshape = {16, 160, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        c.act = DataType::u8;
        c.zp_x = 128;
        c.out = DataType::s8;
        c.asym_w = true;
        c.bias = true;
        c.s_out = 0.001953125f;
        cases.push_back(c);
    }
    // ---- pitched input, integer output ----
    {
        Case c;
        c.ishape = {1, 4, 8, 7};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        c.in_pitch = 12;
        c.out = DataType::s8;
        c.bias = true;
        cases.push_back(c);
    }

    for (size_t i = 0; i < cases.size(); ++i) {
        cases[i].seed = 5000 + i;
        expect_matches_ref_both(cases[i], static_cast<int>(i));
    }
}

// ============================================================
// Threading: identical bits across thread counts
// ============================================================

/// Minimal fixed-size pool exposing a CpuBackend (test_conv2d.cpp pattern).
using nnops::test::SimplePool;

NNOPS_TEST(tconv2d_i8_threaded_matches_serial) {
    struct TCase {
        std::array<int64_t, 4> ishape, wshape;
        int64_t kh, kw, sh, sw, ph, pw, groups;
        DataType act, out;
    };
    const TCase cases[] = {
        {{1, 8, 24, 24}, {8, 16, 3, 3}, 3, 3, 1, 1, 1, 1, 1, DataType::s8,  DataType::f32},
        {{2, 8, 16, 16}, {8, 12, 3, 3}, 3, 3, 2, 2, 1, 1, 1, DataType::u8, DataType::u8},
        {{1, 16, 12, 12}, {16, 32, 3, 3}, 3, 3, 1, 1, 1, 1, 1, DataType::f16, DataType::f16},
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto& tc = cases[ci];
        Case c;
        c.ishape = tc.ishape;
        c.wshape = tc.wshape;
        c.kh = tc.kh; c.kw = tc.kw;
        c.sh = tc.sh; c.sw = tc.sw;
        c.ph = tc.ph; c.pw = tc.pw;
        c.groups = tc.groups;
        c.act = tc.act;
        c.out = tc.out;
        if (tc.act == DataType::f32 || tc.act == DataType::f16) {
            c.act_q = DataType::s8;
        }
        c.zp_x = (tc.act == DataType::u8) ? 128 : -4;
        c.asym_w = true;
        c.bias = (ci % 2) == 0;
        c.seed = 4000 + ci;

        const Result serial = run_route(c, {}, false);
        const Result ref    = run_route(c, {}, true);
        NNOPS_EXPECT_TRUE(first_difference(serial, ref).empty());

        for (int nthreads : {2, 4, 8}) {
            SimplePool pool(nthreads);
            ComputeContext ctx;
            ctx.cpu = pool.cpu;
            const Result threaded = run_route(c, ctx, false);
            const std::string diff = first_difference(serial, threaded);
            NNOPS_EXPECT_TRUE(diff.empty());
            if (!diff.empty()) {
                throw std::runtime_error("tconv2d_i8_threaded (" +
                                         std::to_string(nthreads) + " threads): " + diff);
            }
        }
    }
}

}  // namespace


#ifdef NNOPS_HAS_CUDA
namespace {
using namespace nnops::test;

void run_cuda_case(const Case& c, int idx) {
    Fixture f(c);
    const int64_t N = c.ishape[0];
    const int64_t IC = c.ishape[1];
    const int64_t IH = c.ishape[2];
    const int64_t IW = c.ishape[3];
    const int64_t OC = c.wshape[1] * c.groups;
    const bool int_out = c.out == DataType::s8 || c.out == DataType::u8;
    const int64_t in_pitch = c.in_pitch ? c.in_pitch : IW;
    std::vector<uint8_t> act_cl = to_cl(f.act, elem_size(c.act), N, IC, IH, IW, in_pitch);

    const int64_t ishape_cl[] = {N, IH, IW, IC};
    TensorView in_cl(std::span<const int64_t>(ishape_cl, 4), c.act, act_cl.data(),
                     TensorLayout::NHWC, f.qa);
    std::vector<TensorDesc> cl_ins = {in_cl.desc()};
    for (size_t i = 1; i < f.ins.size(); ++i) {
        cl_ins.push_back(f.ins[i].desc());
    }
    TensorDesc od;
    NNOPS_EXPECT_EQ(transpose_conv2d_output_desc(f.attrs, cl_ins, od), Status::ok);
    const int64_t OH = od.dims[1], OW = od.dims[2];
    const size_t esz = elem_size(od.dtype);

    // CPU reference in dense [N][C][OH][OW] order, then converted to NHWC.
    Result ref;
    ref.desc = od;
    ref.desc.layout = TensorLayout::Dense;
    const int64_t dense_dims[] = {N, OC, OH, OW};
    ref.desc.dims = std::span<const int64_t>(dense_dims, 4);
    ref.buf.assign(static_cast<size_t>(N * OC * OH * OW) * esz, 0);
    {
        TensorView out(std::span<const int64_t>(dense_dims, 4), od.dtype, ref.buf.data(),
                       TensorLayout::Dense, f.out_q);
        nnops::backend::cpu::reference::transpose_conv2d_int8_ref(f.attrs, out, f.ins, {});
    }
    std::vector<uint8_t> ref_cl =
        to_cl(ref.buf, esz, N, OC, OH, OW, OW); // ref is [N,C,OH,OW], to_cl yields NHWC

    const size_t act_bytes = act_cl.size();
    const size_t w_bytes = f.w.size();
    CudaBuffer dact(act_bytes), dwgt(w_bytes), dout(static_cast<size_t>(od.numel()) * esz);
    dact.upload(act_cl.data(), act_bytes);
    dwgt.upload(f.w.data(), w_bytes);
    dout.zero();
    TensorView din(std::span<const int64_t>(ishape_cl, 4), c.act, dact.data(),
                   TensorLayout::NHWC, f.qa);
    TensorView dwv(std::span<const int64_t>(c.wshape.data(), 4), DataType::s8,
                   dwgt.data(), TensorLayout::Dense, f.qw);
    CudaBuffer dbias;
    TensorView dbias_v;
    if (c.bias) {
        const int64_t bshape[] = {OC};
        const DataType bdt = int_out ? DataType::s32 : c.out;
        dbias = CudaBuffer(f.bias.size());
        dbias.upload(f.bias.data(), f.bias.size());
        dbias_v = TensorView(std::span<const int64_t>(bshape, 1), bdt, dbias.data(),
                             TensorLayout::Dense);
    }
    TensorView dout_v(std::span<const int64_t>(od.dims.data(), 4), od.dtype, dout.data(),
                      TensorLayout::NHWC, f.out_q);
    const Status st = transpose_conv2d(f.attrs, dout_v, din, dwv, dbias_v, cuda_context());
    if (!is_ok(st)) {
        throw std::runtime_error(std::string("cuda tconv2d int8 returned ") + to_string(st));
    }
    CudaBuffer::sync();
    std::vector<uint8_t> got(static_cast<size_t>(od.numel()) * esz, 0);
    dout.download(got.data(), got.size());
    if (got != ref_cl) {
        const size_t nvals = got.size() / esz;
        for (size_t i = 0; i < nvals; ++i) {
            if (std::memcmp(got.data() + i * esz, ref_cl.data() + i * esz, esz) != 0) {
                const int64_t c = int64_t(i) % OC;
                const int64_t ow = (int64_t(i) / OC) % OW;
                const int64_t oh = (int64_t(i) / (OC * OW)) % OH;
                const int64_t nb = int64_t(i) / (OC * OH * OW);
                char msg[256];
                if (od.dtype == DataType::f32) {
                    const float a = reinterpret_cast<const float*>(got.data())[i];
                    const float b = reinterpret_cast<const float*>(ref_cl.data())[i];
                    std::snprintf(msg, sizeof(msg),
                                  "case %d idx %zu (n%lld c%lld oh%lld ow%lld): got %.9g ref %.9g",
                                  idx, i, (long long)nb, (long long)c, (long long)oh,
                                  (long long)ow, double(a), double(b));
                } else {
                    std::snprintf(msg, sizeof(msg), "case %d idx %zu (n%lld c%lld oh%lld ow%lld)",
                                  idx, i, (long long)nb, (long long)c, (long long)oh,
                                  (long long)ow);
                }
                throw std::runtime_error(msg);
            }
        }
        throw std::runtime_error(std::string("cuda transpose_conv2d int8 mismatch on case ") +
                                 std::to_string(idx));
    }
}

NNOPS_TEST(cuda_transpose_conv2d_int8_matches_ref) {
    std::vector<Case> cases;
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        cases.push_back(c);
    }
    {
        Case c;
        c.ishape = {1, 6, 9, 9};
        c.wshape = {6, 8, 3, 3};
        c.kh = c.kw = 3;
        c.sh = c.sw = 2;
        c.ph = c.pw = 1;
        c.zp_x = -7;
        c.out_pad_h = c.out_pad_w = 1;
        cases.push_back(c);
    }
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        c.act = DataType::u8;
        c.zp_x = 128;
        c.out = DataType::u8;
        c.bias = true;
        c.zp_out = 128;
        c.asym_w = true;
        cases.push_back(c);
    }
    {
        Case c;
        c.ishape = {1, 6, 7, 7};
        c.wshape = {6, 8, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        c.out = DataType::s8;
        c.bias = true;
        c.ep = EpilogueActivateType::Relu;
        cases.push_back(c);
    }
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        c.act = DataType::f32;
        c.act_q = DataType::u8;
        c.zp_x = 128;
        c.out = DataType::f32;
        c.asym_w = true;
        c.bias = true;
        c.ep = EpilogueActivateType::Relu6;
        cases.push_back(c);
    }
    {
        Case c;
        c.ishape = {1, 4, 8, 8};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.act = DataType::f16;
        c.out = DataType::f16;
        c.act_q = DataType::u8;
        c.zp_x = 117;
        c.bias = true;
        c.ep = EpilogueActivateType::Sigmoid;
        cases.push_back(c);
    }
    {
        Case c;
        c.ishape = {1, 8, 8, 8};
        c.wshape = {8, 2, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        c.groups = 4;
        cases.push_back(c);
    }
    {
        Case c;
        c.ishape = {1, 8, 9, 9};
        c.wshape = {8, 1, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        c.groups = 8;
        c.out = DataType::u8;
        c.zp_out = 128;
        c.bias = true;
        cases.push_back(c);
    }
    {
        Case c;
        c.ishape = {1, 8, 9, 9};
        c.wshape = {8, 8, 3, 3};
        c.kh = c.kw = 3;
        c.ph = c.pw = 1;
        c.groups = 8;
        c.out = DataType::u8;
        c.zp_out = 128;
        c.bias = true;
        cases.push_back(c);
    }
    {
        Case c;
        c.ishape = {1, 4, 7, 7};
        c.wshape = {4, 8, 3, 3};
        c.kh = c.kw = 3;
        c.dh = c.dw = 2;
        c.ph = c.pw = 2;
        cases.push_back(c);
    }
    {
        Case c;
        c.ishape = {1, 4, 6, 6};
        c.wshape = {4, 8, 1, 1};
        c.kh = c.kw = 1;
        c.sh = c.sw = 2;
        c.ph = c.pw = 0;
        c.bias = true;
        c.ep = EpilogueActivateType::Relu6;
        cases.push_back(c);
    }
    for (size_t i = 0; i < cases.size(); ++i) {
        run_cuda_case(cases[i], static_cast<int>(i));
    }
}
}  // namespace
#endif  // NNOPS_HAS_CUDA
