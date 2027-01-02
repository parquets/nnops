/// @file image_preprocess.cu
/// @brief CUDA raw image/video preprocess: one block per output patch row.

#include "backend/cuda/cuda_common.cuh"
#include "nnops/ops/image_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace nnops::backend::cuda {

namespace {

__device__ inline float clamp_byte_dev(float v)
{
    return v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v);
}

__device__ inline void decode_pixel_dev(const uint8_t* frame,
                                        const ImagePreprocessAttributes& a,
                                        int64_t row_stride, int64_t x, int64_t y,
                                        float* rgba)
{
    switch (a.format) {
    case RawImageFormat::RGB8: {
        const uint8_t* p = frame + y * row_stride + x * 3;
        rgba[0] = static_cast<float>(p[0]);
        rgba[1] = static_cast<float>(p[1]);
        rgba[2] = static_cast<float>(p[2]);
        rgba[3] = 255.0f;
        break;
    }
    case RawImageFormat::RGBA8: {
        const uint8_t* p = frame + y * row_stride + x * 4;
        rgba[0] = static_cast<float>(p[0]);
        rgba[1] = static_cast<float>(p[1]);
        rgba[2] = static_cast<float>(p[2]);
        rgba[3] = static_cast<float>(p[3]);
        break;
    }
    case RawImageFormat::GRAY8: {
        const float v = static_cast<float>(frame[y * row_stride + x]);
        rgba[0] = rgba[1] = rgba[2] = v;
        rgba[3] = 255.0f;
        break;
    }
    case RawImageFormat::GRAY_ALPHA8: {
        const uint8_t* p = frame + y * row_stride + x * 2;
        const float v = static_cast<float>(p[0]);
        rgba[0] = rgba[1] = rgba[2] = v;
        rgba[3] = static_cast<float>(p[1]);
        break;
    }
    case RawImageFormat::NV12: {
        const float Y = static_cast<float>(frame[y * row_stride + x]);
        const int64_t uv_off = row_stride * a.height + (y / 2) * row_stride +
                               (x & ~int64_t{1});
        const uint8_t* uv = frame + uv_off;
        const float U = static_cast<float>(uv[0]) - 128.0f;
        const float V = static_cast<float>(uv[1]) - 128.0f;
        rgba[0] = clamp_byte_dev(Y + 1.402f * V);
        rgba[1] = clamp_byte_dev(Y - 0.344136f * U - 0.714136f * V);
        rgba[2] = clamp_byte_dev(Y + 1.772f * U);
        rgba[3] = 255.0f;
        break;
    }
    case RawImageFormat::YUV420P: {
        const int64_t c_stride = (a.width + 1) / 2;
        const int64_t c_height = (a.height + 1) / 2;
        const int64_t y_plane = row_stride * a.height;
        const float Y = static_cast<float>(frame[y * row_stride + x]);
        const float U = static_cast<float>(
            frame[y_plane + (y / 2) * c_stride + x / 2]) - 128.0f;
        const float V = static_cast<float>(
            frame[y_plane + c_height * c_stride + (y / 2) * c_stride + x / 2]) -
                        128.0f;
        rgba[0] = clamp_byte_dev(Y + 1.402f * V);
        rgba[1] = clamp_byte_dev(Y - 0.344136f * U - 0.714136f * V);
        rgba[2] = clamp_byte_dev(Y + 1.772f * U);
        rgba[3] = 255.0f;
        break;
    }
    }
}

__device__ inline int64_t swapped_channel_dev(int64_t c, int64_t channels)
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

__device__ inline float luma_dev(const float* rgba)
{
    return 0.299f * rgba[0] + 0.587f * rgba[1] + 0.114f * rgba[2];
}

__device__ inline void compute_tap(int64_t o, int64_t in_size, int64_t out_size,
                                   int64_t& i0, int64_t& i1, float& w)
{
    if (in_size == out_size) {
        i0 = i1 = o;
        w = 0.0f;
        return;
    }
    const float scale = static_cast<float>(in_size) / static_cast<float>(out_size);
    const float src = (static_cast<float>(o) + 0.5f) * scale - 0.5f;
    const float floored = floorf(src);
    const int64_t base = static_cast<int64_t>(floored);
    i0 = base < 0 ? 0 : (base >= in_size ? in_size - 1 : base);
    const int64_t b1 = base + 1;
    i1 = b1 < 0 ? 0 : (b1 >= in_size ? in_size - 1 : b1);
    w = src - floored;
}


struct TensorGeom {
    int64_t resize_mode;
    int64_t crop_x, crop_y, crop_w, crop_h;
    int64_t lb_w, lb_h, pad_l, pad_t;
};

__device__ inline bool axis_map(int64_t out_coord, int64_t src_min, int64_t src_len,
                                int64_t out_size, int64_t content_begin,
                                int64_t content_len, int64_t& i0, int64_t& i1,
                                float& w)
{
    if (out_coord < content_begin || out_coord >= content_begin + content_len) {
        return false;
    }
    const int64_t local = out_coord - content_begin;
    if (src_len == content_len) {
        i0 = i1 = src_min + local;
        w = 0.0f;
        return true;
    }
    const float scale = static_cast<float>(src_len) / static_cast<float>(content_len);
    const float src = (static_cast<float>(local) + 0.5f) * scale - 0.5f;
    const float floored = floorf(src);
    const int64_t base = static_cast<int64_t>(floored);
    const int64_t lo = src_min;
    const int64_t hi = src_min + src_len - 1;
    i0 = src_min + base < lo ? lo : (src_min + base > hi ? hi : src_min + base);
    const int64_t b1 = src_min + base + 1;
    i1 = b1 < lo ? lo : (b1 > hi ? hi : b1);
    w = src - floored;
    return true;
}

template <typename OutT>
__global__ void image_tensor_kernel(const ImagePreprocessAttributes attrs,
                                    const TensorGeom g,
                                    const uint8_t* __restrict__ raw,
                                    OutT* __restrict__ out,
                                    int64_t row_stride)
{
    const int64_t out_w = attrs.out_width;
    const int64_t out_h = attrs.out_height;
    const int64_t C = attrs.output_channels;
    const int64_t plane = out_h * out_w;
    float alpha[4], beta[4], pad_norm[4];
    for (int64_t c = 0; c < C; ++c) {
        float mean_c = 0.0f;
        float std_c = 1.0f;
        if (C == 4 && c == 3) {
            mean_c = attrs.alpha_mean;
            std_c = attrs.alpha_std;
        } else {
            mean_c = attrs.mean[c];
            std_c = attrs.std[c];
        }
        alpha[c] = 1.0f / (255.0f * std_c);
        beta[c] = -mean_c / std_c;
        pad_norm[c] = (attrs.pad_value / 255.0f) / std_c - mean_c / std_c;
    }
    for (int64_t p = blockIdx.x * blockDim.x + threadIdx.x; p < plane;
         p += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t px = p % out_w;
        const int64_t py = p / out_w;
        int64_t x0 = 0, x1 = 0, y0 = 0, y1 = 0;
        float wx = 0.0f, wy = 0.0f;
        bool inside = true;
        if (g.resize_mode == 0) {
            inside = axis_map(px, 0, attrs.width, out_w, 0, out_w, x0, x1, wx) &&
                     axis_map(py, 0, attrs.height, out_h, 0, out_h, y0, y1, wy);
        } else if (g.resize_mode == 1) {
            inside = axis_map(px, 0, attrs.width, out_w, g.pad_l, g.lb_w, x0, x1, wx) &&
                     axis_map(py, 0, attrs.height, out_h, g.pad_t, g.lb_h, y0, y1, wy);
        } else {
            inside = axis_map(px, g.crop_x, g.crop_w, out_w, 0, out_w, x0, x1, wx) &&
                     axis_map(py, g.crop_y, g.crop_h, out_h, 0, out_h, y0, y1, wy);
        }
        float vals[4];
        if (!inside) {
            for (int64_t c = 0; c < C; ++c) {
                vals[c] = pad_norm[c];
            }
        } else {
            float p00[4], p10[4], p01[4], p11[4];
            decode_pixel_dev(raw, attrs, row_stride, x0, y0, p00);
            decode_pixel_dev(raw, attrs, row_stride, x1, y0, p10);
            decode_pixel_dev(raw, attrs, row_stride, x0, y1, p01);
            decode_pixel_dev(raw, attrs, row_stride, x1, y1, p11);
            float v[4] = {};
            for (int c = 0; c < 4; ++c) {
                const float top = p00[c] + (p10[c] - p00[c]) * wx;
                const float bot = p01[c] + (p11[c] - p01[c]) * wx;
                v[c] = top + (bot - top) * wy;
            }
            float mapped[4] = {};
            if (C == 1) {
                mapped[0] = luma_dev(v);
            } else if (C == 2) {
                mapped[0] = luma_dev(v);
                mapped[1] = v[3];
            } else {
                for (int64_t c = 0; c < C; ++c) {
                    mapped[c] = v[c];
                }
            }
            for (int64_t c = 0; c < C; ++c) {
                vals[c] = mapped[c] * alpha[c] + beta[c];
            }
        }
        if (attrs.output_layout == TensorLayout::Dense) {
            for (int64_t c = 0; c < C; ++c) {
                const int64_t oc = attrs.swap_rb
                                       ? swapped_channel_dev(c, C) : c;
                const int64_t idx = oc * plane + p;
                if constexpr (sizeof(OutT) == 4) {
                    out[idx] = vals[c];
                } else {
                    out[idx] = float_to_elem<OutT>(vals[c]);
                }
            }
        } else {
            const int64_t base = p * C;
            for (int64_t c = 0; c < C; ++c) {
                const int64_t oc = attrs.swap_rb
                                       ? swapped_channel_dev(c, C) : c;
                if constexpr (sizeof(OutT) == 4) {
                    out[base + oc] = vals[c];
                } else {
                    out[base + oc] = float_to_elem<OutT>(vals[c]);
                }
            }
        }
    }
}

template <typename OutT>
__global__ void image_preprocess_single_kernel(const ImagePreprocessAttributes attrs,
                                               const uint8_t* __restrict__ raw,
                                               OutT* __restrict__ out,
                                               int64_t row_stride)
{
    const int64_t P = attrs.patch_size;
    const int64_t T = attrs.temporal_patch_size;
    const int64_t out_h = attrs.out_height;
    const int64_t out_w = attrs.out_width;
    const int64_t gh = out_h / P;
    const int64_t gw = out_w / P;
    const int64_t tpp = P * P;
    const int64_t patch_dim = 3 * T * tpp;
    const int64_t rows = attrs.temporal_chunks * gh * gw;
    float alpha[3], beta[3];
    for (int c = 0; c < 3; ++c) {
        const float sd = attrs.std[c];
        alpha[c] = 1.0f / (255.0f * sd);
        beta[c] = -attrs.mean[c] / sd;
    }
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t tc = row / (gh * gw);
        const int64_t rem = row - tc * (gh * gw);
        const int64_t gy = rem / gw;
        const int64_t gx = rem - gy * gw;
        OutT* dst = out + row * patch_dim;
        const int64_t samples = 3 * tpp;
        for (int64_t s = threadIdx.x; s < samples; s += blockDim.x) {
            const int64_t c = s / tpp;
            const int64_t pix = s - c * tpp;
            const int64_t py = pix / P;
            const int64_t px = pix - py * P;
            const int64_t fx = gx * P + px;
            const int64_t fy = gy * P + py;
            int64_t x0, x1, y0, y1;
            float wx, wy;
            compute_tap(fx, attrs.width, attrs.out_width, x0, x1, wx);
            compute_tap(fy, attrs.height, attrs.out_height, y0, y1, wy);
            float p00[4], p10[4], p01[4], p11[4];
            decode_pixel_dev(raw, attrs, row_stride, x0, y0, p00);
            decode_pixel_dev(raw, attrs, row_stride, x1, y0, p10);
            decode_pixel_dev(raw, attrs, row_stride, x0, y1, p01);
            decode_pixel_dev(raw, attrs, row_stride, x1, y1, p11);
            const float top = p00[c] + (p10[c] - p00[c]) * wx;
            const float bot = p01[c] + (p11[c] - p01[c]) * wx;
            const float n = (top + (bot - top) * wy) * alpha[c] + beta[c];
            const int64_t base = c * T * tpp + pix;
            for (int64_t tt = 0; tt < T; ++tt) {
                const int64_t idx = base + tt * tpp;
                if constexpr (sizeof(OutT) == 4) {
                    dst[idx] = n;
                } else {
                    dst[idx] = float_to_elem<OutT>(n);
                }
            }
        }
    }
}

template <typename OutT>
__global__ void image_preprocess_kernel(const ImagePreprocessAttributes attrs,
                                        const uint8_t* __restrict__ raw,
                                        OutT* __restrict__ out,
                                        int64_t row_stride, int64_t frame_stride)
{
    const int64_t P = attrs.patch_size;
    const int64_t T = attrs.temporal_patch_size;
    const int64_t out_h = attrs.out_height;
    const int64_t out_w = attrs.out_width;
    const int64_t gh = out_h / P;
    const int64_t gw = out_w / P;
    const int64_t patch_dim = 3 * T * P * P;
    const int64_t rows = attrs.temporal_chunks * gh * gw;
    const int64_t tpp = P * P;
    float alpha[3], beta[3];
    for (int c = 0; c < 3; ++c) {
        const float sd = attrs.std[c];
        alpha[c] = 1.0f / (255.0f * sd);
        beta[c] = -attrs.mean[c] / sd;
    }
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t tc = row / (gh * gw);
        const int64_t rem = row - tc * (gh * gw);
        const int64_t gy = rem / gw;
        const int64_t gx = rem - gy * gw;
        OutT* dst = out + row * patch_dim;
        for (int64_t col = threadIdx.x; col < patch_dim; col += blockDim.x) {
            int64_t r = col;
            const int64_t c = r / (T * tpp);
            r -= c * (T * tpp);
            const int64_t tt = r / tpp;
            r -= tt * tpp;
            const int64_t py = r / P;
            const int64_t px = r - py * P;
            const int64_t fy = gy * P + py;
            const int64_t fx = gx * P + px;
            const int64_t want = tc * T + tt;
            const int64_t frame = want < attrs.frame_count ? want : attrs.frame_count - 1;
            const uint8_t* frame_ptr = raw + frame * frame_stride;
            int64_t x0, x1, y0, y1;
            float wx, wy;
            compute_tap(fx, attrs.width, attrs.out_width, x0, x1, wx);
            compute_tap(fy, attrs.height, attrs.out_height, y0, y1, wy);
            float p00[4], p10[4], p01[4], p11[4];
            decode_pixel_dev(frame_ptr, attrs, row_stride, x0, y0, p00);
            decode_pixel_dev(frame_ptr, attrs, row_stride, x1, y0, p10);
            decode_pixel_dev(frame_ptr, attrs, row_stride, x0, y1, p01);
            decode_pixel_dev(frame_ptr, attrs, row_stride, x1, y1, p11);
            const float top = p00[c] + (p10[c] - p00[c]) * wx;
            const float bot = p01[c] + (p11[c] - p01[c]) * wx;
            const float v = top + (bot - top) * wy;
            const float n = v * alpha[c] + beta[c];
            if constexpr (sizeof(OutT) == 4) {
                dst[col] = n;
            } else {
                dst[col] = float_to_elem<OutT>(n);
            }
        }
    }
}

}  // namespace

Status image_preprocess_cuda(const ImagePreprocessAttributes& attrs,
                             TensorView& out, std::span<const TensorView> inputs,
                             const ComputeContext& ctx)
{
    const CudaScratchScope scope(ctx);
    const uint8_t* raw = inputs[0].ptr<uint8_t>();
    const int64_t row_stride = attrs.row_stride != 0
                                   ? attrs.row_stride
                                   : attrs.width *
                                         (attrs.format == RawImageFormat::RGBA8 ? 4
                                          : attrs.format == RawImageFormat::RGB8 ? 3
                                          : attrs.format == RawImageFormat::GRAY_ALPHA8 ? 2
                                          : 1);
    int64_t frame_bytes = 0;
    switch (attrs.format) {
    case RawImageFormat::RGB8:
        frame_bytes = (attrs.height - 1) * row_stride + attrs.width * 3;
        break;
    case RawImageFormat::RGBA8:
        frame_bytes = (attrs.height - 1) * row_stride + attrs.width * 4;
        break;
    case RawImageFormat::GRAY8:
        frame_bytes = (attrs.height - 1) * row_stride + attrs.width;
        break;
    case RawImageFormat::GRAY_ALPHA8:
        frame_bytes = (attrs.height - 1) * row_stride + attrs.width * 2;
        break;
    case RawImageFormat::NV12:
        frame_bytes = row_stride * attrs.height +
                      row_stride * ((attrs.height + 1) / 2);
        break;
    case RawImageFormat::YUV420P:
        frame_bytes = row_stride * attrs.height +
                      2 * ((attrs.width + 1) / 2) * ((attrs.height + 1) / 2);
        break;
    }
    const int64_t frame_stride =
        attrs.frame_stride_bytes != 0 ? attrs.frame_stride_bytes : frame_bytes;
    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    if (attrs.mode == ImagePreprocessMode::Tensor) {
        TensorGeom g{};
        g.resize_mode = static_cast<int64_t>(attrs.resize_mode);
        if (attrs.resize_mode == ImageResizeMode::Letterbox) {
            const ImageLetterboxGeometry lb = image_letterbox_geometry(attrs);
            g.lb_w = lb.resized_width;
            g.lb_h = lb.resized_height;
            g.pad_l = lb.pad_left;
            g.pad_t = lb.pad_top;
        } else if (attrs.resize_mode == ImageResizeMode::CenterCrop) {
            const ImageCenterCropGeometry cc = image_center_crop_geometry(attrs);
            g.crop_x = cc.x;
            g.crop_y = cc.y;
            g.crop_w = cc.width;
            g.crop_h = cc.height;
        }
        const int64_t pixels = attrs.out_height * attrs.out_width;
        const int64_t blocks = std::min<int64_t>(
            std::max<int64_t>(1, (pixels + 255) / 256), 65535);
        if (out.data_type() == DataType::f32) {
            image_tensor_kernel<float><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
                attrs, g, raw, out.ptr<float>(), row_stride);
        } else if (out.data_type() == DataType::f16) {
            image_tensor_kernel<__half><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
                attrs, g, raw, reinterpret_cast<__half*>(out.ptr<uint16_t>()),
                row_stride);
        } else {
            return Status::unsupported;
        }
        return cuda_launch_status();
    }
    const int64_t rows = out.shape(0);
    const int64_t blocks = rows < 65535 ? rows : 65535;
    if (attrs.frame_count == 1) {
        if (out.data_type() == DataType::f32) {
            image_preprocess_single_kernel<float><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
                attrs, raw, out.ptr<float>(), row_stride);
        } else if (out.data_type() == DataType::f16) {
            image_preprocess_single_kernel<__half><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
                attrs, raw, reinterpret_cast<__half*>(out.ptr<uint16_t>()),
                row_stride);
        } else {
            return Status::unsupported;
        }
        return cuda_launch_status();
    }
    if (out.data_type() == DataType::f32) {
        image_preprocess_kernel<float><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            attrs, raw, out.ptr<float>(), row_stride, frame_stride);
    } else if (out.data_type() == DataType::f16) {
        image_preprocess_kernel<__half><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            attrs, raw, reinterpret_cast<__half*>(out.ptr<uint16_t>()),
            row_stride, frame_stride);
    } else {
        return Status::unsupported;
    }
    return cuda_launch_status();
}

}  // namespace nnops::backend::cuda
