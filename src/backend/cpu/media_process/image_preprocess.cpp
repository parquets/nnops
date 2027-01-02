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
#include <type_traits>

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
    } else if constexpr (Fmt == RawImageFormat::GRAY_ALPHA8) {
        const float v = static_cast<float>(frame[y * row_stride + x * 2]);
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

template <typename OutT>
void blend_rows_out(OutT* dst, const float* a, const float* b, float w,
                    float alpha, float beta, int64_t n)
{
    using namespace nnops::simd;
    const v_f32x8 vw = v_set1_f32x8(w);
    const v_f32x8 valpha = v_set1_f32x8(alpha);
    const v_f32x8 vbeta = v_set1_f32x8(beta);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const v_f32x8 va = v_load(a + i);
        const v_f32x8 vb = v_load(b + i);
        const v_f32x8 raw = v_fmadd(v_sub(vb, va), vw, va);
        const v_f32x8 res = v_fmadd(raw, valpha, vbeta);
        if constexpr (std::is_same_v<OutT, float>) {
            v_store(dst + i, res);
        } else {
            v_store_f32(dst + i, res);
        }
    }
    for (; i < n; ++i) {
        const float raw = a[i] + (b[i] - a[i]) * w;
        const float v = raw * alpha + beta;
        if constexpr (std::is_same_v<OutT, float>) {
            dst[i] = v;
        } else {
            dst[i] = float_to_half(v);
        }
    }
}

template <RawImageFormat Fmt>
inline void decode_row_pixel(const uint8_t* frame, const uint8_t* row_ptr,
                             int64_t width, int64_t height, int64_t row_stride,
                             int64_t y, int64_t x, float* rgb)
{
    if constexpr (Fmt == RawImageFormat::RGB8) {
        const uint8_t* p = row_ptr + x * 3;
        rgb[0] = static_cast<float>(p[0]);
        rgb[1] = static_cast<float>(p[1]);
        rgb[2] = static_cast<float>(p[2]);
    } else if constexpr (Fmt == RawImageFormat::RGBA8) {
        const uint8_t* p = row_ptr + x * 4;
        rgb[0] = static_cast<float>(p[0]);
        rgb[1] = static_cast<float>(p[1]);
        rgb[2] = static_cast<float>(p[2]);
    } else if constexpr (Fmt == RawImageFormat::GRAY8) {
        const float v = static_cast<float>(row_ptr[x]);
        rgb[0] = rgb[1] = rgb[2] = v;
    } else if constexpr (Fmt == RawImageFormat::GRAY_ALPHA8) {
        const float v = static_cast<float>(row_ptr[x * 2]);
        rgb[0] = rgb[1] = rgb[2] = v;
    } else {
        decode_pixel<Fmt>(frame, width, height, row_stride, x, y, rgb);
    }
}

template <RawImageFormat Fmt>
inline void decode_row_rgba(const uint8_t* frame, const uint8_t* row_ptr,
                            int64_t width, int64_t height, int64_t row_stride,
                            int64_t y, int64_t x, float rgba[4])
{
    if constexpr (Fmt == RawImageFormat::RGB8) {
        const uint8_t* p = row_ptr + x * 3;
        rgba[0] = p[0];
        rgba[1] = p[1];
        rgba[2] = p[2];
        rgba[3] = 255.0f;
    } else if constexpr (Fmt == RawImageFormat::RGBA8) {
        const uint8_t* p = row_ptr + x * 4;
        rgba[0] = p[0];
        rgba[1] = p[1];
        rgba[2] = p[2];
        rgba[3] = p[3];
    } else if constexpr (Fmt == RawImageFormat::GRAY8) {
        const float v = row_ptr[x];
        rgba[0] = rgba[1] = rgba[2] = v;
        rgba[3] = 255.0f;
    } else if constexpr (Fmt == RawImageFormat::GRAY_ALPHA8) {
        const uint8_t* p = row_ptr + x * 2;
        const float v = p[0];
        rgba[0] = rgba[1] = rgba[2] = v;
        rgba[3] = p[1];
    } else {
        float rgb[3];
        decode_pixel<Fmt>(frame, width, height, row_stride, x, y, rgb);
        rgba[0] = rgb[0];
        rgba[1] = rgb[1];
        rgba[2] = rgb[2];
        rgba[3] = 255.0f;
    }
}

inline float luma_of(const float rgba[4])
{
    return 0.299f * rgba[0] + 0.587f * rgba[1] + 0.114f * rgba[2];
}

inline int64_t swapped_channel(int64_t c, int64_t channels)
{
    if (channels < 3) {
        return c;
    }
    if (c == 0) {
        return 2;
    }
    if (c == 2) {
        return 0;
    }
    return c;
}

template <RawImageFormat Fmt>
inline void compute_hrow(const uint8_t* frame,
                         const ImagePreprocessAttributes& attrs,
                         int64_t row_stride, const AxisMap& xmap, int64_t src_row,
                         float pad_raw, float* hrow)
{
    const int64_t C = attrs.output_channels;
    const int64_t out_w = attrs.out_width;
    const int64_t width = attrs.width;
    const int64_t height = attrs.height;
    const uint8_t* row_ptr = frame + src_row * row_stride;
    if (C == 3) {
        for (int64_t ox = 0; ox < out_w; ++ox) {
            const Tap& tx = xmap.taps[ox];
            if (tx.pad) {
                for (int c = 0; c < 3; ++c) {
                    hrow[c * out_w + ox] = pad_raw;
                }
                continue;
            }
            float p0[3], p1[3];
            decode_row_pixel<Fmt>(frame, row_ptr, width, height, row_stride,
                                  src_row, tx.i0, p0);
            decode_row_pixel<Fmt>(frame, row_ptr, width, height, row_stride,
                                  src_row, tx.i1, p1);
            const float wx = tx.w;
            for (int c = 0; c < 3; ++c) {
                hrow[c * out_w + ox] = p0[c] + (p1[c] - p0[c]) * wx;
            }
        }
        return;
    }
    for (int64_t ox = 0; ox < out_w; ++ox) {
        const Tap& tx = xmap.taps[ox];
        if (tx.pad) {
            for (int64_t c = 0; c < C; ++c) {
                hrow[c * out_w + ox] = pad_raw;
            }
            continue;
        }
        float p0[4], p1[4];
        decode_row_rgba<Fmt>(frame, row_ptr, width, height, row_stride,
                             src_row, tx.i0, p0);
        decode_row_rgba<Fmt>(frame, row_ptr, width, height, row_stride,
                             src_row, tx.i1, p1);
        const float wx = tx.w;
        float v[4];
        for (int c = 0; c < 4; ++c) {
            v[c] = p0[c] + (p1[c] - p0[c]) * wx;
        }
        if (C == 1) {
            hrow[ox] = luma_of(v);
        } else if (C == 2) {
            hrow[ox] = luma_of(v);
            hrow[out_w + ox] = v[3];
        } else {
            for (int64_t c = 0; c < 4; ++c) {
                hrow[c * out_w + ox] = v[c];
            }
        }
    }
}

template <RawImageFormat Fmt, typename OutT, bool SwapRB = false>
void resize_rows_fmt(const uint8_t* frame,
                     const ImagePreprocessAttributes& attrs,
                     int64_t row_stride, const AxisMap& xmap,
                     const AxisMap& ymap, OutT* planar, float* hrows,
                     const float alpha[3], const float beta[3],
                     const float pad_norm[3], int64_t oy_begin,
                     int64_t oy_end, int64_t dst_row0, int64_t dst_rows)
{
    const int64_t out_w = attrs.out_width;
    const int64_t C = attrs.output_channels;
    const int64_t plane = dst_rows * out_w;
    const int64_t hsize = C * out_w;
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
        compute_hrow<Fmt>(frame, attrs, row_stride, xmap, src_row,
                          attrs.pad_value, dst);
        cached_row[slot] = src_row;
        return dst;
    };
    for (int64_t oy = oy_begin; oy < oy_end; ++oy) {
        const Tap& ty = ymap.taps[oy];
        if (ty.pad) {
            for (int64_t c = 0; c < C; ++c) {
                const int64_t oc = SwapRB ? swapped_channel(c, C) : c;
                OutT* dst = planar + oc * plane + (oy - dst_row0) * out_w;
                for (int64_t i = 0; i < out_w; ++i) {
                    if constexpr (std::is_same_v<OutT, float>) {
                        dst[i] = pad_norm[c];
                    } else {
                        dst[i] = float_to_half(pad_norm[c]);
                    }
                }
            }
            continue;
        }
        const float* h0 = get_hrow(ty.i0);
        const float* h1 = get_hrow(ty.i1);
        for (int64_t c = 0; c < C; ++c) {
            const int64_t oc = SwapRB ? swapped_channel(c, C) : c;
            blend_rows_out<OutT>(planar + oc * plane + (oy - dst_row0) * out_w,
                                 h0 + c * out_w, h1 + c * out_w, ty.w,
                                 alpha[c], beta[c], out_w);
        }
    }
}

template <RawImageFormat Fmt, typename OutT, bool SwapRB = false>
void resize_frame_planar_fmt(const uint8_t* frame,
                             const ImagePreprocessAttributes& attrs,
                             int64_t row_stride, const AxisMap& xmap,
                             const AxisMap& ymap, OutT* planar, float* hrows,
                             const float alpha[3], const float beta[3],
                             const float pad_norm[3], const ComputeContext& ctx,
                             int64_t slots, int64_t dst_row0, int64_t dst_rows)
{
    const int64_t out_w = attrs.out_width;
    if (slots <= 1 || dst_rows < 8) {
        resize_rows_fmt<Fmt, OutT, SwapRB>(frame, attrs, row_stride, xmap,
                                           ymap, planar, hrows, alpha, beta,
                                           pad_norm, dst_row0,
                                           dst_row0 + dst_rows, dst_row0,
                                           dst_rows);
        return;
    }
    const int64_t hstride = 2 * attrs.output_channels * out_w;
    const int64_t chunks = std::min<int64_t>(dst_rows, slots * 4);
    ctx.cpu.run(0, chunks, [&](int64_t chunk) {
        int slot = ctx.cpu.current_thread_id();
        if (slot < 0 || slot >= slots) {
            slot = 0;
        }
        const int64_t begin = dst_row0 + chunk * dst_rows / chunks;
        const int64_t end = dst_row0 + (chunk + 1) * dst_rows / chunks;
        if (begin >= end) {
            return;
        }
        resize_rows_fmt<Fmt, OutT, SwapRB>(
            frame, attrs, row_stride, xmap, ymap, planar,
            hrows + slot * hstride, alpha, beta, pad_norm, begin, end,
            dst_row0, dst_rows);
    });
}

template <typename OutT, bool SwapRB = false>
void resize_frame_planar_out(const uint8_t* frame,
                             const ImagePreprocessAttributes& attrs,
                             int64_t row_stride, const AxisMap& xmap,
                             const AxisMap& ymap, OutT* planar, float* hrows,
                             const float alpha[3], const float beta[3],
                             const float pad_norm[3], const ComputeContext& ctx,
                             int64_t slots, int64_t dst_row0, int64_t dst_rows)
{
    switch (attrs.format) {
    case RawImageFormat::RGB8:
        resize_frame_planar_fmt<RawImageFormat::RGB8, OutT, SwapRB>(
            frame, attrs, row_stride, xmap, ymap, planar, hrows, alpha, beta,
            pad_norm, ctx, slots, dst_row0, dst_rows);
        break;
    case RawImageFormat::RGBA8:
        resize_frame_planar_fmt<RawImageFormat::RGBA8, OutT, SwapRB>(
            frame, attrs, row_stride, xmap, ymap, planar, hrows, alpha, beta,
            pad_norm, ctx, slots, dst_row0, dst_rows);
        break;
    case RawImageFormat::GRAY8:
        resize_frame_planar_fmt<RawImageFormat::GRAY8, OutT, SwapRB>(
            frame, attrs, row_stride, xmap, ymap, planar, hrows, alpha, beta,
            pad_norm, ctx, slots, dst_row0, dst_rows);
        break;
    case RawImageFormat::GRAY_ALPHA8:
        resize_frame_planar_fmt<RawImageFormat::GRAY_ALPHA8, OutT, SwapRB>(
            frame, attrs, row_stride, xmap, ymap, planar, hrows, alpha, beta,
            pad_norm, ctx, slots, dst_row0, dst_rows);
        break;
    case RawImageFormat::NV12:
        resize_frame_planar_fmt<RawImageFormat::NV12, OutT, SwapRB>(
            frame, attrs, row_stride, xmap, ymap, planar, hrows, alpha, beta,
            pad_norm, ctx, slots, dst_row0, dst_rows);
        break;
    case RawImageFormat::YUV420P:
        resize_frame_planar_fmt<RawImageFormat::YUV420P, OutT, SwapRB>(
            frame, attrs, row_stride, xmap, ymap, planar, hrows, alpha, beta,
            pad_norm, ctx, slots, dst_row0, dst_rows);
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
    case RawImageFormat::GRAY_ALPHA8: return attrs.width * 2;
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
    case RawImageFormat::GRAY_ALPHA8:
        return (attrs.height - 1) * row_stride + attrs.width * 2;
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
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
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


template <RawImageFormat Fmt, typename OutT, bool SwapRB = false>
void resize_rows_nhwc_fmt(const uint8_t* frame,
                          const ImagePreprocessAttributes& attrs,
                          int64_t row_stride, const AxisMap& xmap,
                          const AxisMap& ymap, OutT* out, float* scratch,
                          const float alpha[3], const float beta[3],
                          const float pad_norm[3], const ComputeContext& ctx,
                          int64_t slots)
{
    const int64_t out_h = attrs.out_height;
    const int64_t out_w = attrs.out_width;
    const int64_t C = attrs.output_channels;
    const int64_t hstride = 2 * C * out_w;
    const int64_t slot_floats = 3 * C * out_w;
    auto process_range = [&](int64_t begin, int64_t end, int slot) {
        float* hrows = scratch + slot * slot_floats;
        float* rowbuf = hrows + hstride;
        int64_t cached_row[2] = {-1, -1};
        int next_slot = 0;
        auto get_hrow = [&](int64_t src_row) -> const float* {
            for (int s2 = 0; s2 < 2; ++s2) {
                if (cached_row[s2] == src_row) {
                    return hrows + s2 * C * out_w;
                }
            }
            const int s2 = next_slot;
            next_slot ^= 1;
            float* dst = hrows + s2 * C * out_w;
            compute_hrow<Fmt>(frame, attrs, row_stride, xmap, src_row,
                              attrs.pad_value, dst);
            cached_row[s2] = src_row;
            return dst;
        };
        for (int64_t oy = begin; oy < end; ++oy) {
            const Tap& ty = ymap.taps[oy];
            if (ty.pad) {
                for (int64_t c = 0; c < C; ++c) {
                    for (int64_t i = 0; i < out_w; ++i) {
                        rowbuf[c * out_w + i] = pad_norm[c];
                    }
                }
            } else {
                const float* h0 = get_hrow(ty.i0);
                const float* h1 = get_hrow(ty.i1);
                for (int64_t c = 0; c < C; ++c) {
                    blend_rows_out<float>(rowbuf + c * out_w, h0 + c * out_w,
                                          h1 + c * out_w, ty.w, alpha[c],
                                          beta[c], out_w);
                }
            }
            OutT* dst_row = out + oy * out_w * C;
            for (int64_t x = 0; x < out_w; ++x) {
                for (int64_t c = 0; c < C; ++c) {
                    const int64_t oc = SwapRB ? swapped_channel(c, C) : c;
                    const float v = rowbuf[c * out_w + x];
                    if constexpr (std::is_same_v<OutT, float>) {
                        dst_row[x * C + oc] = v;
                    } else {
                        dst_row[x * C + oc] = float_to_half(v);
                    }
                }
            }
        }
    };
    if (slots <= 1 || out_h < 8) {
        process_range(0, out_h, 0);
        return;
    }
    const int64_t chunks = std::min<int64_t>(out_h, slots * 4);
    ctx.cpu.run(0, chunks, [&](int64_t chunk) {
        int slot = ctx.cpu.current_thread_id();
        if (slot < 0 || slot >= slots) {
            slot = 0;
        }
        const int64_t begin = chunk * out_h / chunks;
        const int64_t end = (chunk + 1) * out_h / chunks;
        if (begin < end) {
            process_range(begin, end, slot);
        }
    });
}

template <typename OutT, bool SwapRB = false>
void resize_frame_nhwc_out(const uint8_t* frame,
                           const ImagePreprocessAttributes& attrs,
                           int64_t row_stride, const AxisMap& xmap,
                           const AxisMap& ymap, OutT* out, float* scratch,
                           const float alpha[3], const float beta[3],
                           const float pad_norm[3], const ComputeContext& ctx,
                           int64_t slots)
{
    switch (attrs.format) {
    case RawImageFormat::RGB8:
        resize_rows_nhwc_fmt<RawImageFormat::RGB8, OutT, SwapRB>(
            frame, attrs, row_stride, xmap, ymap, out, scratch, alpha, beta,
            pad_norm, ctx, slots);
        break;
    case RawImageFormat::RGBA8:
        resize_rows_nhwc_fmt<RawImageFormat::RGBA8, OutT, SwapRB>(
            frame, attrs, row_stride, xmap, ymap, out, scratch, alpha, beta,
            pad_norm, ctx, slots);
        break;
    case RawImageFormat::GRAY8:
        resize_rows_nhwc_fmt<RawImageFormat::GRAY8, OutT, SwapRB>(
            frame, attrs, row_stride, xmap, ymap, out, scratch, alpha, beta,
            pad_norm, ctx, slots);
        break;
    case RawImageFormat::GRAY_ALPHA8:
        resize_rows_nhwc_fmt<RawImageFormat::GRAY_ALPHA8, OutT, SwapRB>(
            frame, attrs, row_stride, xmap, ymap, out, scratch, alpha, beta,
            pad_norm, ctx, slots);
        break;
    case RawImageFormat::NV12:
        resize_rows_nhwc_fmt<RawImageFormat::NV12, OutT, SwapRB>(
            frame, attrs, row_stride, xmap, ymap, out, scratch, alpha, beta,
            pad_norm, ctx, slots);
        break;
    case RawImageFormat::YUV420P:
        resize_rows_nhwc_fmt<RawImageFormat::YUV420P, OutT, SwapRB>(
            frame, attrs, row_stride, xmap, ymap, out, scratch, alpha, beta,
            pad_norm, ctx, slots);
        break;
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
    const int64_t channels =
        attrs.mode == ImagePreprocessMode::Tensor ? attrs.output_channels : 3;
    float alpha[4] = {}, beta[4] = {}, pad_norm[4] = {};
    for (int64_t c = 0; c < channels; ++c) {
        float mean_c = 0.0f;
        float std_c = 1.0f;
        if (channels == 4 && c == 3) {
            mean_c = attrs.alpha_mean;
            std_c = attrs.alpha_std;
        } else {
            mean_c = attrs.mean[static_cast<size_t>(c)];
            std_c = attrs.std[static_cast<size_t>(c)];
        }
        alpha[c] = 1.0f / (255.0f * std_c);
        beta[c] = -mean_c / std_c;
        pad_norm[c] = (attrs.pad_value / 255.0f) / std_c - mean_c / std_c;
    }
    const bool f16 = out.data_type() == DataType::f16;
    uint8_t* out_begin = out.ptr<uint8_t>();
    const bool parallel = ctx.cpu.parallel_for != nullptr &&
                          ctx.cpu.thread_slot_count() > 0;
    const int64_t slots = parallel ? std::max<int64_t>(1, ctx.cpu.worker_count()) : 1;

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
            static_cast<size_t>(slots * 2 * channels * out_w) * sizeof(float);
        AxisMap xmap{xtaps.data(), out_w};
        AxisMap ymap{ytaps.data(), out_h};
        const bool nchw = attrs.output_layout == TensorLayout::Dense;
        if (nchw) {
            // NCHW output matches the internal [3][H][W] planar layout: write
            // the vertical blend directly into the output tensor (f32/f16,
            // optional R/B swap), no scratch tensor or copy.
            ScratchPtr scratch(ctx, hrow_bytes + 64);
            if (!scratch) {
                return Status::out_of_memory;
            }
            auto* hrows = reinterpret_cast<float*>(
                (reinterpret_cast<uintptr_t>(scratch.get()) + 15u) &
                ~uintptr_t{15});
            if (f16) {
                if (attrs.swap_rb) {
                    resize_frame_planar_out<half, true>(
                        raw, attrs, row_stride, xmap, ymap,
                        reinterpret_cast<half*>(out_begin), hrows, alpha, beta,
                        pad_norm, ctx, slots, 0, out_h);
                } else {
                    resize_frame_planar_out<half, false>(
                        raw, attrs, row_stride, xmap, ymap,
                        reinterpret_cast<half*>(out_begin), hrows, alpha, beta,
                        pad_norm, ctx, slots, 0, out_h);
                }
            } else if (attrs.swap_rb) {
                resize_frame_planar_out<float, true>(
                    raw, attrs, row_stride, xmap, ymap,
                    reinterpret_cast<float*>(out_begin), hrows, alpha, beta,
                    pad_norm, ctx, slots, 0, out_h);
            } else {
                resize_frame_planar_out<float, false>(
                    raw, attrs, row_stride, xmap, ymap,
                    reinterpret_cast<float*>(out_begin), hrows, alpha, beta,
                    pad_norm, ctx, slots, 0, out_h);
            }
            return Status::ok;
        }
        // NHWC output: blend rows into a small row buffer and write interleaved
        // [1,H,W,3] directly (f32/f16, optional R/B swap), no planar scratch.
        const size_t nhwc_scratch_bytes =
            static_cast<size_t>(slots * 3 * channels * out_w) * sizeof(float) + 64;
        ScratchPtr scratch(ctx, nhwc_scratch_bytes);
        if (!scratch) {
            return Status::out_of_memory;
        }
        auto* row_scratch = reinterpret_cast<float*>(
            (reinterpret_cast<uintptr_t>(scratch.get()) + 15u) & ~uintptr_t{15});
        if (f16) {
            if (attrs.swap_rb) {
                resize_frame_nhwc_out<half, true>(
                    raw, attrs, row_stride, xmap, ymap,
                    reinterpret_cast<half*>(out_begin), row_scratch, alpha,
                    beta, pad_norm, ctx, slots);
            } else {
                resize_frame_nhwc_out<half, false>(
                    raw, attrs, row_stride, xmap, ymap,
                    reinterpret_cast<half*>(out_begin), row_scratch, alpha,
                    beta, pad_norm, ctx, slots);
            }
        } else if (attrs.swap_rb) {
            resize_frame_nhwc_out<float, true>(
                raw, attrs, row_stride, xmap, ymap,
                reinterpret_cast<float*>(out_begin), row_scratch, alpha, beta,
                pad_norm, ctx, slots);
        } else {
            resize_frame_nhwc_out<float, false>(
                raw, attrs, row_stride, xmap, ymap,
                reinterpret_cast<float*>(out_begin), row_scratch, alpha, beta,
                pad_norm, ctx, slots);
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
        static_cast<size_t>(slots * 2 * 3 * out_w) * sizeof(float);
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
                resize_frame_planar_out<float>(
                    raw + frames[tt] * frame_stride, attrs, row_stride, xmap,
                    ymap, plane_ptr, hrows, alpha, beta, pad_norm, ctx, slots,
                    0, out_h);
                slot_plane[tt] = plane_ptr;
                ++distinct;
            }
        }
        const int64_t patch_count = gh * gw;
        auto patchify_one = [&](int64_t idx) {
            const int64_t gy = idx / gw;
            const int64_t gx = idx - gy * gw;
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
        };
        if (slots > 1 && patch_count >= 8) {
            ctx.cpu.run(0, patch_count, patchify_one);
        } else {
            for (int64_t idx = 0; idx < patch_count; ++idx) {
                patchify_one(idx);
            }
        }
    }
    return Status::ok;
}

}  // namespace nnops::backend::cpu
