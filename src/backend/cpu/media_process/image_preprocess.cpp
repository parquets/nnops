/// @file image_preprocess.cpp
/// @brief CPU raw image/video preprocessing: VLM patch tensor and
///        classification/detection NCHW/NHWC tensor modes.

#include "nnops/ops/image_preprocess.hpp"

#include "backend/cpu/common/scratch.hpp"
#include "nnops/detail/half.hpp"
#include "nnops/detail/simd/simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace nnops::backend::cpu {

namespace {

struct Tap {
    int64_t i0 = 0;
    int64_t i1 = 0;
    float w = 0.0f;
    bool pad = false;
};

struct AxisMap {
    const Tap* taps = nullptr;
    int64_t out_size = 0;
};

Tap make_tap(int64_t o, int64_t src_min, int64_t src_len, int64_t out_size,
             int64_t content_begin, int64_t content_len)
{
    Tap t;
    if (o < content_begin || o >= content_begin + content_len) {
        t.pad = true;
        return t;
    }
    const int64_t local = o - content_begin;
    if (src_len == content_len) {
        t.i0 = t.i1 = src_min + local;
        t.w = 0.0f;
        return t;
    }
    const float scale = static_cast<float>(src_len) / static_cast<float>(content_len);
    const float src = (static_cast<float>(local) + 0.5f) * scale - 0.5f;
    const float floored = std::floor(src);
    const int64_t base = static_cast<int64_t>(floored);
    const int64_t lo = src_min;
    const int64_t hi = src_min + src_len - 1;
    t.i0 = std::clamp<int64_t>(src_min + base, lo, hi);
    t.i1 = std::clamp<int64_t>(src_min + base + 1, lo, hi);
    t.w = src - floored;
    return t;
}

void build_axis(int64_t src_min, int64_t src_len, int64_t out_size,
                int64_t content_begin, int64_t content_len, Tap* taps)
{
    for (int64_t o = 0; o < out_size; ++o) {
        taps[o] = make_tap(o, src_min, src_len, out_size, content_begin, content_len);
    }
}

inline float clamp_byte(float v)
{
    return std::clamp(v, 0.0f, 255.0f);
}

template <RawImageFormat Fmt>
inline void decode_pixel(const uint8_t* frame, int64_t width, int64_t height,
                         int64_t row_stride, int64_t x, int64_t y, float* rgb)
{
    if constexpr (Fmt == RawImageFormat::RGB8) {
        const uint8_t* p = frame + y * row_stride + x * 3;
        rgb[0] = static_cast<float>(p[0]);
        rgb[1] = static_cast<float>(p[1]);
        rgb[2] = static_cast<float>(p[2]);
    } else if constexpr (Fmt == RawImageFormat::RGBA8) {
        const uint8_t* p = frame + y * row_stride + x * 4;
        rgb[0] = static_cast<float>(p[0]);
        rgb[1] = static_cast<float>(p[1]);
        rgb[2] = static_cast<float>(p[2]);
    } else if constexpr (Fmt == RawImageFormat::GRAY8) {
        const float v = static_cast<float>(frame[y * row_stride + x]);
        rgb[0] = rgb[1] = rgb[2] = v;
    } else if constexpr (Fmt == RawImageFormat::NV12) {
        const float Y = static_cast<float>(frame[y * row_stride + x]);
        const int64_t uv_off = row_stride * height + (y / 2) * row_stride +
                               (x & ~int64_t{1});
        const uint8_t* uv = frame + uv_off;
        const float U = static_cast<float>(uv[0]) - 128.0f;
        const float V = static_cast<float>(uv[1]) - 128.0f;
        rgb[0] = clamp_byte(Y + 1.402f * V);
        rgb[1] = clamp_byte(Y - 0.344136f * U - 0.714136f * V);
        rgb[2] = clamp_byte(Y + 1.772f * U);
    } else {
        const int64_t c_stride = (width + 1) / 2;
        const int64_t c_height = (height + 1) / 2;
        const int64_t y_plane = row_stride * height;
        const float Y = static_cast<float>(frame[y * row_stride + x]);
        const float U = static_cast<float>(
            frame[y_plane + (y / 2) * c_stride + x / 2]) - 128.0f;
        const float V = static_cast<float>(
            frame[y_plane + c_height * c_stride + (y / 2) * c_stride + x / 2]) -
                        128.0f;
        rgb[0] = clamp_byte(Y + 1.402f * V);
        rgb[1] = clamp_byte(Y - 0.344136f * U - 0.714136f * V);
        rgb[2] = clamp_byte(Y + 1.772f * U);
    }
}

void blend_rows(float* dst, const float* a, const float* b, float w, int64_t n)
{
    if (w <= 0.0f) {
        std::memcpy(dst, a, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    if (w >= 1.0f) {
        std::memcpy(dst, b, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    using namespace nnops::simd;
    const v_f32x8 vw = v_set1_f32x8(w);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const v_f32x8 va = v_load(a + i);
        const v_f32x8 vb = v_load(b + i);
        v_store(dst + i, v_fmadd(v_sub(vb, va), vw, va));
    }
    for (; i < n; ++i) {
        dst[i] = a[i] + (b[i] - a[i]) * w;
    }
}

template <RawImageFormat Fmt>
inline void compute_hrow(const uint8_t* frame,
                         const ImagePreprocessAttributes& attrs,
                         int64_t row_stride, const AxisMap& xmap, int64_t src_row,
                         const float alpha[3], const float beta[3],
                         const float pad_norm[3], float* hrow)
{
    const int64_t out_w = attrs.out_width;
    const int64_t width = attrs.width;
    const int64_t height = attrs.height;
    for (int64_t ox = 0; ox < out_w; ++ox) {
        const Tap& tx = xmap.taps[ox];
        if (tx.pad) {
            for (int c = 0; c < 3; ++c) {
                hrow[c * out_w + ox] = pad_norm[c];
            }
            continue;
        }
        float p0[3], p1[3];
        decode_pixel<Fmt>(frame, width, height, row_stride, tx.i0, src_row, p0);
        decode_pixel<Fmt>(frame, width, height, row_stride, tx.i1, src_row, p1);
        const float wx = tx.w;
        for (int c = 0; c < 3; ++c) {
            const float v = p0[c] + (p1[c] - p0[c]) * wx;
            hrow[c * out_w + ox] = v * alpha[c] + beta[c];
        }
    }
}

template <RawImageFormat Fmt>
void resize_frame_planar_fmt(const uint8_t* frame,
                             const ImagePreprocessAttributes& attrs,
                             int64_t row_stride, const AxisMap& xmap,
                             const AxisMap& ymap, float* planar, float* hrows,
                             const float alpha[3], const float beta[3],
                             const float pad_norm[3])
{
    const int64_t out_h = attrs.out_height;
    const int64_t out_w = attrs.out_width;
    const int64_t plane = out_h * out_w;
    const int64_t hsize = 3 * out_w;
    int64_t cached_row[2] = {-1, -1};
    int next_slot = 0;
    auto get_hrow = [&](int64_t src_row) -> const float* {
        for (int s = 0; s < 2; ++s) {
            if (cached_row[s] == src_row) {
                return hrows + s * hsize;
            }
        }
        const int slot = next_slot;
        next_slot ^= 1;
        float* dst = hrows + slot * hsize;
        compute_hrow<Fmt>(frame, attrs, row_stride, xmap, src_row, alpha, beta,
                          pad_norm, dst);
        cached_row[slot] = src_row;
        return dst;
    };
    for (int64_t oy = 0; oy < out_h; ++oy) {
        const Tap& ty = ymap.taps[oy];
        if (ty.pad) {
            for (int c = 0; c < 3; ++c) {
                float* dst = planar + c * plane + oy * out_w;
                for (int64_t i = 0; i < out_w; ++i) {
                    dst[i] = pad_norm[c];
                }
            }
            continue;
        }
        const float* h0 = get_hrow(ty.i0);
        const float* h1 = get_hrow(ty.i1);
        for (int c = 0; c < 3; ++c) {
            blend_rows(planar + c * plane + oy * out_w, h0 + c * out_w,
                       h1 + c * out_w, ty.w, out_w);
        }
    }
}

void resize_frame_planar(const uint8_t* frame,
                         const ImagePreprocessAttributes& attrs,
                         int64_t row_stride, const AxisMap& xmap,
                         const AxisMap& ymap, float* planar, float* hrows,
                         const float alpha[3], const float beta[3],
                         const float pad_norm[3])
{
    switch (attrs.format) {
    case RawImageFormat::RGB8:
        resize_frame_planar_fmt<RawImageFormat::RGB8>(
            frame, attrs, row_stride, xmap, ymap, planar, hrows, alpha, beta,
            pad_norm);
        break;
    case RawImageFormat::RGBA8:
        resize_frame_planar_fmt<RawImageFormat::RGBA8>(
            frame, attrs, row_stride, xmap, ymap, planar, hrows, alpha, beta,
            pad_norm);
        break;
    case RawImageFormat::GRAY8:
        resize_frame_planar_fmt<RawImageFormat::GRAY8>(
            frame, attrs, row_stride, xmap, ymap, planar, hrows, alpha, beta,
            pad_norm);
        break;
    case RawImageFormat::NV12:
        resize_frame_planar_fmt<RawImageFormat::NV12>(
            frame, attrs, row_stride, xmap, ymap, planar, hrows, alpha, beta,
            pad_norm);
        break;
    case RawImageFormat::YUV420P:
        resize_frame_planar_fmt<RawImageFormat::YUV420P>(
            frame, attrs, row_stride, xmap, ymap, planar, hrows, alpha, beta,
            pad_norm);
        break;
    }
}

int64_t packed_row_stride(const ImagePreprocessAttributes& attrs)
{
    if (attrs.row_stride != 0) {
        return attrs.row_stride;
    }
    switch (attrs.format) {
    case RawImageFormat::RGB8: return attrs.width * 3;
    case RawImageFormat::RGBA8: return attrs.width * 4;
    case RawImageFormat::GRAY8: return attrs.width;
    case RawImageFormat::NV12:
    case RawImageFormat::YUV420P: return attrs.width;
    }
    return attrs.width;
}

int64_t frame_bytes_of(const ImagePreprocessAttributes& attrs, int64_t row_stride)
{
    switch (attrs.format) {
    case RawImageFormat::RGB8:
        return (attrs.height - 1) * row_stride + attrs.width * 3;
    case RawImageFormat::RGBA8:
        return (attrs.height - 1) * row_stride + attrs.width * 4;
    case RawImageFormat::GRAY8:
        return (attrs.height - 1) * row_stride + attrs.width;
    case RawImageFormat::NV12:
        return row_stride * attrs.height + row_stride * ((attrs.height + 1) / 2);
    case RawImageFormat::YUV420P:
        return row_stride * attrs.height +
               2 * ((attrs.width + 1) / 2) * ((attrs.height + 1) / 2);
    }
    return 0;
}

void store_f32(float* dst, const float* src, int64_t n)
{
    std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
}

void store_f16(half* dst, const float* src, int64_t n)
{
    using namespace nnops::simd;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        v_store_f32(dst + i, v_load(src + i));
    }
    for (; i < n; ++i) {
        dst[i] = float_to_half(src[i]);
    }
}

}  // namespace

Status image_preprocess_cpu(const ImagePreprocessAttributes& attrs,
                            TensorView& out, std::span<const TensorView> inputs,
                            const ComputeContext& ctx)
{
    const uint8_t* raw = inputs[0].ptr<uint8_t>();
    const int64_t row_stride = packed_row_stride(attrs);
    const int64_t frame_bytes = frame_bytes_of(attrs, row_stride);
    const int64_t frame_stride =
        attrs.frame_stride_bytes != 0 ? attrs.frame_stride_bytes : frame_bytes;
    const int64_t out_w = attrs.out_width;
    const int64_t out_h = attrs.out_height;
    const int64_t plane = out_h * out_w;
    float alpha[3], beta[3], pad_norm[3];
    for (int c = 0; c < 3; ++c) {
        const float sd = attrs.std[static_cast<size_t>(c)];
        alpha[c] = 1.0f / (255.0f * sd);
        beta[c] = -attrs.mean[static_cast<size_t>(c)] / sd;
        pad_norm[c] = (attrs.pad_value / 255.0f) / sd -
                      attrs.mean[static_cast<size_t>(c)] / sd;
    }
    const bool f16 = out.data_type() == DataType::f16;
    uint8_t* out_begin = out.ptr<uint8_t>();

    std::vector<Tap> xtaps(static_cast<size_t>(out_w));
    std::vector<Tap> ytaps(static_cast<size_t>(out_h));

    if (attrs.mode == ImagePreprocessMode::Tensor) {
        switch (attrs.resize_mode) {
        case ImageResizeMode::Stretch:
            build_axis(0, attrs.width, out_w, 0, out_w, xtaps.data());
            build_axis(0, attrs.height, out_h, 0, out_h, ytaps.data());
            break;
        case ImageResizeMode::CenterCrop: {
            const ImageCenterCropGeometry g = image_center_crop_geometry(attrs);
            build_axis(g.x, g.width, out_w, 0, out_w, xtaps.data());
            build_axis(g.y, g.height, out_h, 0, out_h, ytaps.data());
            break;
        }
        case ImageResizeMode::Letterbox: {
            const ImageLetterboxGeometry g = image_letterbox_geometry(attrs);
            build_axis(0, attrs.width, out_w, g.pad_left, g.resized_width,
                       xtaps.data());
            build_axis(0, attrs.height, out_h, g.pad_top, g.resized_height,
                       ytaps.data());
            break;
        }
        }
        const size_t hrow_bytes =
            static_cast<size_t>(2 * 3 * out_w) * sizeof(float);
        const size_t scratch_bytes =
            static_cast<size_t>(3 * plane) * sizeof(float) + hrow_bytes + 128;
        ScratchPtr scratch(ctx, scratch_bytes);
        if (!scratch) {
            return Status::out_of_memory;
        }
        auto* planar = static_cast<float*>(scratch.get());
        auto* hrows = reinterpret_cast<float*>(
            (reinterpret_cast<uintptr_t>(planar + 3 * plane) + 15u) &
            ~uintptr_t{15});
        AxisMap xmap{xtaps.data(), out_w};
        AxisMap ymap{ytaps.data(), out_h};
        resize_frame_planar(raw, attrs, row_stride, xmap, ymap, planar, hrows,
                            alpha, beta, pad_norm);
        const bool nchw = attrs.output_layout == TensorLayout::Dense;
        if (nchw) {
            for (int c = 0; c < 3; ++c) {
                const int oc = attrs.swap_rb ? 2 - c : c;
                const float* src = planar + c * plane;
                const int64_t base = oc * plane;
                if (f16) {
                    store_f16(reinterpret_cast<half*>(out_begin +
                                                      base * 2), src, plane);
                } else {
                    store_f32(reinterpret_cast<float*>(out_begin +
                                                       base * 4), src, plane);
                }
            }
        } else {
            const int64_t total = plane * 3;
            if (f16) {
                half* dst = reinterpret_cast<half*>(out_begin);
                for (int64_t i = 0; i < plane; ++i) {
                    for (int c = 0; c < 3; ++c) {
                        const int oc = attrs.swap_rb ? 2 - c : c;
                        dst[i * 3 + oc] = float_to_half(planar[c * plane + i]);
                    }
                }
            } else {
                float* dst = reinterpret_cast<float*>(out_begin);
                for (int64_t i = 0; i < plane; ++i) {
                    const float v0 = planar[i];
                    const float v1 = planar[plane + i];
                    const float v2 = planar[2 * plane + i];
                    if (!attrs.swap_rb) {
                        dst[i * 3 + 0] = v0;
                        dst[i * 3 + 1] = v1;
                        dst[i * 3 + 2] = v2;
                    } else {
                        dst[i * 3 + 0] = v2;
                        dst[i * 3 + 1] = v1;
                        dst[i * 3 + 2] = v0;
                    }
                }
            }
            (void)total;
        }
        return Status::ok;
    }

    // ---- VLM patch tensor ----
    const int64_t P = attrs.patch_size;
    const int64_t T = attrs.temporal_patch_size;
    const int64_t gh = out_h / P;
    const int64_t gw = out_w / P;
    const int64_t chunks = attrs.temporal_chunks;
    const int64_t patch_dim = 3 * T * P * P;
    build_axis(0, attrs.width, out_w, 0, out_w, xtaps.data());
    build_axis(0, attrs.height, out_h, 0, out_h, ytaps.data());
    AxisMap xmap{xtaps.data(), out_w};
    AxisMap ymap{ytaps.data(), out_h};

    const size_t hrow_bytes =
        static_cast<size_t>(2 * 3 * out_w) * sizeof(float);
    const size_t plane_bytes =
        static_cast<size_t>(T * 3) * static_cast<size_t>(plane) * sizeof(float) +
        hrow_bytes + 128;
    ScratchPtr scratch(ctx, plane_bytes);
    if (!scratch) {
        return Status::out_of_memory;
    }
    auto* planes = static_cast<float*>(scratch.get());
    auto* hrows = reinterpret_cast<float*>(
        (reinterpret_cast<uintptr_t>(planes + T * 3 * plane) + 15u) &
        ~uintptr_t{15});
    for (int64_t tc = 0; tc < chunks; ++tc) {
        int64_t frames[8] = {};
        const float* slot_plane[8] = {};
        int64_t distinct = 0;
        for (int64_t tt = 0; tt < T; ++tt) {
            const int64_t want = tc * T + tt;
            frames[tt] = std::min<int64_t>(want, attrs.frame_count - 1);
            int found = -1;
            for (int64_t s = 0; s < tt; ++s) {
                if (frames[s] == frames[tt]) {
                    found = static_cast<int>(s);
                    break;
                }
            }
            if (found >= 0) {
                slot_plane[tt] = slot_plane[found];
            } else {
                float* plane_ptr = planes + distinct * 3 * plane;
                resize_frame_planar(raw + frames[tt] * frame_stride, attrs,
                                    row_stride, xmap, ymap, plane_ptr, hrows,
                                    alpha, beta, pad_norm);
                slot_plane[tt] = plane_ptr;
                ++distinct;
            }
        }
        for (int64_t gy = 0; gy < gh; ++gy) {
            for (int64_t gx = 0; gx < gw; ++gx) {
                const int64_t row = (tc * gh + gy) * gw + gx;
                float* dst_row = f16
                    ? nullptr
                    : reinterpret_cast<float*>(out_begin + row * patch_dim * 4);
                half* dst_row16 = f16
                    ? reinterpret_cast<half*>(out_begin + row * patch_dim * 2)
                    : nullptr;
                int64_t col = 0;
                for (int c = 0; c < 3; ++c) {
                    for (int64_t tt = 0; tt < T; ++tt) {
                        const float* src_plane = slot_plane[tt] + c * plane;
                        for (int64_t py = 0; py < P; ++py) {
                            const float* src = src_plane +
                                               (gy * P + py) * out_w + gx * P;
                            if (f16) {
                                store_f16(dst_row16 + col, src, P);
                            } else {
                                store_f32(dst_row + col, src, P);
                            }
                            col += P;
                        }
                    }
                }
            }
        }
    }
    return Status::ok;
}

}  // namespace nnops::backend::cpu
