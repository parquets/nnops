#pragma once
/// @file cuda_general_helpers.hpp
/// @brief Shared host-tensor and CPU-vs-CUDA comparison helpers for the merged
///        CUDA cases of the general (non-conv/attention/recurrent) operators.
#ifdef NNOPS_HAS_CUDA
#include "nnops/nnops.hpp"
#include "nnops/ops/cast.hpp"
#include "nnops/ops/cumsum.hpp"
#include "nnops/ops/reduce.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/topk.hpp"
#include "nnops/ops/pool1d.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/cuda_test_helper.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
namespace nnops::test::cg {
namespace {
/// TopK writes two outputs, so it does not fit free_op()'s one-descriptor shape.
BackendOp cg_topk_op(const TopKAttributes& attrs)
{
    return {[attrs](std::span<const TensorDesc> d, Backend) {
                TensorDesc values, indices;
                return is_ok(topk_output_desc(attrs, d, values, indices))
                           ? std::vector<TensorDesc>{values, indices}
                           : std::vector<TensorDesc>{};
            },
            [attrs](Backend be, std::span<TensorView> o, std::span<const TensorView> i) {
                ComputeContext ctx = be == Backend::CUDA ? cuda_context() : cpu_context();
                return topk(attrs, o[0], o[1], i[0], ctx);
            }};
}

/// NonMaxSuppression: five named slots, two outputs.
BackendOp cg_nms_op(const NonMaxSuppressionAttributes& attrs)
{
    return {[attrs](std::span<const TensorDesc> d, Backend) {
                TensorDesc indices, count;
                return is_ok(non_max_suppression_output_desc(attrs, d, indices, count))
                           ? std::vector<TensorDesc>{indices, count}
                           : std::vector<TensorDesc>{};
            },
            [attrs](Backend be, std::span<TensorView> o, std::span<const TensorView> i) {
                const auto at = [&](size_t k) {
                    return k < i.size() ? i[k] : TensorView{};
                };
                NonMaxSuppressionInputs in;
                in.boxes = at(0);
                in.scores = at(1);
                in.max_output_boxes_per_class = at(2);
                in.iou_threshold = at(3);
                in.score_threshold = at(4);
                return non_max_suppression(attrs, o[0], o[1], in,
                                           be == Backend::CUDA ? cuda_context()
                                                              : cpu_context());
            }};
}

/// A dense host tensor of an integer dtype (make_host_random fills floats).
HostTensor cg_make_host_int(std::span<const int64_t> shape, DataType dt, uint64_t seed,
                         int64_t lo, int64_t hi)
{
    HostTensor t;
    const TensorView probe(shape, dt, nullptr);
    t.bytes.assign(probe.storage_bytes(), std::byte{0});
    XorShift128 rng(seed);
    const int64_t n = probe.numel();
    if (dt == DataType::s8) {
        auto* p = reinterpret_cast<int8_t*>(t.bytes.data());
        for (int64_t i = 0; i < n; ++i) {
            p[i] = static_cast<int8_t>(lo + int64_t(rng.next_u64() % uint64_t(hi - lo + 1)));
        }
    } else if (dt == DataType::u8) {
        auto* p = reinterpret_cast<uint8_t*>(t.bytes.data());
        for (int64_t i = 0; i < n; ++i) {
            p[i] = static_cast<uint8_t>(lo + int64_t(rng.next_u64() % uint64_t(hi - lo + 1)));
        }
    } else if (dt == DataType::s32) {
        auto* p = reinterpret_cast<int32_t*>(t.bytes.data());
        for (int64_t i = 0; i < n; ++i) {
            p[i] = static_cast<int32_t>(lo + int64_t(rng.next_u64() % uint64_t(hi - lo + 1)));
        }
    } else {
        auto* p = reinterpret_cast<int64_t*>(t.bytes.data());
        for (int64_t i = 0; i < n; ++i) {
            p[i] = lo + int64_t(rng.next_u64() % uint64_t(hi - lo + 1));
        }
    }
    t.view = TensorView(shape, dt, t.bytes.data());
    return t;
}

inline HostTensor cg_rand_t(std::initializer_list<int64_t> shape, DataType dt, bool padded,
                         uint64_t seed, float lo = -0.5f, float hi = 0.5f)
{
    const std::vector<int64_t> s(shape);
    return make_host_random(s, dt, padded, seed, lo, hi);
}

inline HostTensor cg_int_t(std::initializer_list<int64_t> shape, DataType dt, uint64_t seed,
                        int64_t lo, int64_t hi)
{
    const std::vector<int64_t> s(shape);
    return cg_make_host_int(s, dt, seed, lo, hi);
}

inline HostTensor cg_as_layout(HostTensor t, TensorLayout layout)
{
    t.view = TensorView(t.view.shape_span(), t.view.data_type(), t.bytes.data(), layout);
    return t;
}

inline HostTensor cg_as_nhwc(HostTensor t) { return cg_as_layout(t, TensorLayout::NHWC); }
inline HostTensor cg_as_ndhwc(HostTensor t) { return cg_as_layout(t, TensorLayout::NDHWC); }

inline HostTensor cg_zero_t(std::initializer_list<int64_t> shape, DataType dt)
{
    const std::vector<int64_t> s(shape);
    return make_host_zeroed(s, dt, false);
}

double cg_load_elem(const std::byte* p, DataType dt)
{
    switch (dt) {
    case DataType::f32:
        return *reinterpret_cast<const float*>(p);
    case DataType::f16: {
        const uint16_t h = *reinterpret_cast<const uint16_t*>(p);
        return double(to_floats(&h, DataType::f16, 1)[0]);
    }
    case DataType::bf16: {
        const uint16_t h = *reinterpret_cast<const uint16_t*>(p);
        return double(to_floats(&h, DataType::bf16, 1)[0]);
    }
    case DataType::s8:
        return *reinterpret_cast<const int8_t*>(p);
    case DataType::u8:
        return *reinterpret_cast<const uint8_t*>(p);
    case DataType::s32:
        return *reinterpret_cast<const int32_t*>(p);
    case DataType::s64:
        return static_cast<double>(*reinterpret_cast<const int64_t*>(p));
    default:
        return 0.0;
    }
}

void cg_expect_close_any(const HostTensor& got, const HostTensor& want, double tol,
                      const char* what)
{
    const DataType dt = got.view.data_type();
    const int64_t esz = data_type_size(dt);
    const int64_t rows = got.view.rank() >= 2 ? got.view.total_rows() : 1;
    const int64_t cols = rows > 0 ? got.view.numel() / rows : 0;
    for (int64_t r = 0; r < rows; ++r) {
        const std::byte* gp = got.bytes.data() + r * got.view.pitch();
        const std::byte* wp = want.bytes.data() + r * want.view.pitch();
        for (int64_t c = 0; c < cols; ++c) {
            const double a = cg_load_elem(gp + c * esz, dt);
            const double b = cg_load_elem(wp + c * esz, dt);
            if (std::isnan(a) && std::isnan(b)) {
                continue;
            }
            const double diff = std::abs(a - b);
            if (diff > tol) {
                char msg[320];
                std::snprintf(msg, sizeof(msg),
                              "%s: row %lld col %lld got %.17g want %.17g (|d|=%g)",
                              what, static_cast<long long>(r), static_cast<long long>(c), a,
                              b, diff);
                throw std::runtime_error(msg);
            }
        }
    }
}

/// Run `make(backend)` on both backends and compare every output. The output
/// views come from the CPU op's descriptors, so each case is just the operator,
/// its attributes and the input list.
template <class Factory>
void cg_check(Factory make, std::initializer_list<const HostTensor*> ins, double tol,
           const char* what);
void cg_check(const BackendOp& op, std::initializer_list<const HostTensor*> ins, double tol,
           const char* what)
{
    std::vector<TensorDesc> descs;
    std::vector<TensorView> views;
    for (const HostTensor* t : ins) {
        descs.push_back(t != nullptr ? t->view.desc() : TensorDesc{});
        views.push_back(t != nullptr ? t->view : TensorView{});
    }

    const std::vector<TensorDesc> odescs = op.out_desc(descs, Backend::CPU);
    if (odescs.empty()) {
        throw std::runtime_error(std::string(what) + ": no output desc");
    }

    std::vector<HostTensor> ref;
    std::vector<HostTensor> got;
    for (const TensorDesc& d : odescs) {
        ref.push_back(make_host_zeroed(d.dims, d.dtype, false, d.layout));
        got.push_back(make_host_zeroed(d.dims, d.dtype, false, d.layout));
    }
    std::vector<TensorView> rv, gv;
    for (HostTensor& t : ref) {
        rv.push_back(t.view);
    }
    for (HostTensor& t : got) {
        gv.push_back(t.view);
    }
    const Status cpu_st = op.compute(Backend::CPU, rv, views);
    if (cpu_st != Status::ok) {
        throw std::runtime_error(std::string(what) + ": cpu compute returned " +
                                 to_string(cpu_st));
    }

    std::vector<DeviceTensor> dins(ins.size());
    std::vector<TensorView> dv;
    dv.reserve(ins.size());
    size_t di = 0;
    for (const HostTensor* t : ins) {
        if (t == nullptr) {
            dv.push_back(TensorView{});
        } else {
            dins[di] = to_device(*t);
            dv.push_back(dins[di].view);
        }
        ++di;
    }
    std::vector<DeviceTensor> douts;
    for (size_t i = 0; i < odescs.size(); ++i) {
        douts.push_back(alloc_like(gv[i], got[i]));
    }
    std::vector<TensorView> do_views;
    for (DeviceTensor& d : douts) {
        do_views.push_back(d.view);
    }

    const Status st = op.compute(Backend::CUDA, do_views, dv);
    if (st != Status::ok) {
        throw std::runtime_error(std::string(what) + ": cuda compute returned " +
                                 to_string(st));
    }
    CudaBuffer::sync();
    for (size_t i = 0; i < douts.size(); ++i) {
        from_device(douts[i], got[i]);
        cg_expect_close_any(got[i], ref[i], tol, what);
    }
}

/// Values distinct along `axis` (coords * 0.5 on a 1/8 grid) so a selection or
/// a scan has no ties to disagree on.
HostTensor cg_distinct_by_axis(std::vector<int64_t> shape, int64_t axis, DataType dt)
{
    HostTensor t = make_host_zeroed(shape, dt, false);
    const TensorView& v = t.view;
    const int64_t total = v.numel();
    const int64_t n = shape[static_cast<size_t>(axis)];
    int64_t stride = 1;
    for (size_t d = static_cast<size_t>(axis) + 1; d < shape.size(); ++d) {
        stride *= shape[d];
    }
    float* p = reinterpret_cast<float*>(t.bytes.data());
    for (int64_t i = 0; i < total; ++i) {
        const int64_t coord = (i / stride) % n;
        p[i] = static_cast<float>(coord) * 0.25f + static_cast<float>(i % 7) * 1e-3f;
    }
    if (dt == DataType::f16) {
        std::vector<float> tmp(p, p + total);
        HostTensor h = make_host_zeroed(shape, DataType::f16, false);
        auto* q = reinterpret_cast<nnops::backend::cpu::half*>(h.bytes.data());
        for (int64_t i = 0; i < total; ++i) {
            simd::s_store(&q[i], tmp[static_cast<size_t>(i)]);
        }
        return h;
    }
    return t;
}
}  // namespace
}  // namespace nnops::test::cg
#endif  // NNOPS_HAS_CUDA
