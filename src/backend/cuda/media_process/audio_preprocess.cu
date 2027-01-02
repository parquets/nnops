/// @file audio_preprocess.cu
/// @brief CUDA PCM resample and log-mel preprocessing.

#include "backend/cuda/cuda_common.cuh"
#include "backend/cuda/common/workspace.hpp"
#include "nnops/ops/audio_preprocess.hpp"

#include <cmath>
#include <cstdint>

namespace nnops::backend::cuda {

namespace {

// ---- PCM resample ---------------------------------------------------------

template <PcmFormat Fmt>
__device__ inline float decode_pcm_dev(const uint8_t* ptr)
{
    if constexpr (Fmt == PcmFormat::f32) {
        float v;
        memcpy(&v, ptr, sizeof(v));
        return v;
    } else if constexpr (Fmt == PcmFormat::f16) {
        uint16_t bits;
        memcpy(&bits, ptr, sizeof(bits));
        return __half2float(*reinterpret_cast<__half*>(&bits));
    } else if constexpr (Fmt == PcmFormat::s16) {
        int16_t v;
        memcpy(&v, ptr, sizeof(v));
        return static_cast<float>(v) / 32768.0f;
    } else {
        int32_t v;
        memcpy(&v, ptr, sizeof(v));
        return static_cast<float>(v / 2147483648.0);
    }
}

template <PcmFormat Fmt>
__global__ void audio_resample_kernel(const AudioResampleAttributes attrs,
                                      const uint8_t* __restrict__ src,
                                      float* __restrict__ dst,
                                      int64_t resampled_len,
                                      int64_t out_samples)
{
    const int64_t total = out_samples;
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (i >= resampled_len) {
            dst[i] = 0.0f;
            continue;
        }
        auto mono_at = [&](int64_t f) -> float {
            constexpr size_t sz = Fmt == PcmFormat::f32 || Fmt == PcmFormat::s32
                                      ? 4 : 2;
            if (attrs.channels == 1) {
                return decode_pcm_dev<Fmt>(src + static_cast<size_t>(f) * sz);
            }
            float sum = 0.0f;
            for (int64_t c = 0; c < attrs.channels; ++c) {
                const size_t idx = static_cast<size_t>(f * attrs.channels + c);
                sum += decode_pcm_dev<Fmt>(src + idx * sz);
            }
            return sum / static_cast<float>(attrs.channels);
        };
        if (attrs.sample_rate == attrs.target_sample_rate) {
            dst[i] = mono_at(i);
            continue;
        }
        const double scale = static_cast<double>(attrs.sample_rate) /
                             static_cast<double>(attrs.target_sample_rate);
        const double pos = static_cast<double>(i) * scale;
        const int64_t i0 = static_cast<int64_t>(floor(pos));
        const int64_t i1 = i0 + 1 < attrs.frames ? i0 + 1 : attrs.frames - 1;
        const float frac = static_cast<float>(pos - static_cast<double>(i0));
        const int64_t c0 = i0 < 0 ? 0 : (i0 >= attrs.frames ? attrs.frames - 1 : i0);
        const float a = mono_at(c0);
        const float b = mono_at(i1);
        dst[i] = a + (b - a) * frac;
    }
}

// ---- log-mel --------------------------------------------------------------

__device__ double hz_to_mel_dev(double hz, bool slaney)
{
    if (slaney) {
        constexpr double f_sp = 200.0 / 3.0;
        constexpr double min_log_hz = 1000.0;
        const double min_log_step = log(6.4) / 27.0;
        if (hz < min_log_hz) {
            return hz / f_sp;
        }
        return 15.0 + log(hz / min_log_hz) / min_log_step;
    }
    return 2595.0 * log10(1.0 + hz / 700.0);
}

__device__ double mel_to_hz_dev(double mel, bool slaney)
{
    if (slaney) {
        constexpr double f_sp = 200.0 / 3.0;
        constexpr double min_log_hz = 1000.0;
        const double min_log_step = log(6.4) / 27.0;
        if (mel < 15.0) {
            return mel * f_sp;
        }
        return min_log_hz * exp(min_log_step * (mel - 15.0));
    }
    return 700.0 * (pow(10.0, mel / 2595.0) - 1.0);
}

__global__ void mel_setup_kernel(const AudioLogMelAttributes attrs,
                                 float* __restrict__ tw_cos,
                                 float* __restrict__ tw_sin,
                                 float* __restrict__ window,
                                 float* __restrict__ mel_filters)
{
    const int64_t n_fft = attrs.n_fft;
    if (blockIdx.x == 0) {
        for (int64_t n = threadIdx.x; n < n_fft; n += blockDim.x) {
            const double angle = -2.0 * 3.14159265358979323846 *
                                 static_cast<double>(n) /
                                 static_cast<double>(n_fft);
            tw_cos[n] = static_cast<float>(cos(angle));
            tw_sin[n] = static_cast<float>(sin(angle));
            window[n] = 0.0f;
        }
        __syncthreads();
        for (int64_t i = threadIdx.x; i < attrs.win_length; i += blockDim.x) {
            const int64_t off = (n_fft - attrs.win_length) / 2;
            const double phase = 2.0 * 3.14159265358979323846 *
                                 static_cast<double>(i) /
                                 static_cast<double>(attrs.win_length);
            window[off + i] = static_cast<float>(0.5 - 0.5 * cos(phase));
        }
    }
    const int64_t bins = n_fft / 2 + 1;
    const int64_t count = attrs.num_mel_bins * bins;
    const double mel_min = hz_to_mel_dev(attrs.mel_min_hz, attrs.slaney_mel);
    const double mel_max = hz_to_mel_dev(attrs.mel_max_hz, attrs.slaney_mel);
    for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < count;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t m = idx / bins;
        const int64_t k = idx - m * bins;
        const double mel_l = mel_min + (mel_max - mel_min) *
                                          static_cast<double>(m) /
                                          static_cast<double>(attrs.num_mel_bins + 1);
        const double mel_c = mel_min + (mel_max - mel_min) *
                                          static_cast<double>(m + 1) /
                                          static_cast<double>(attrs.num_mel_bins + 1);
        const double mel_r = mel_min + (mel_max - mel_min) *
                                          static_cast<double>(m + 2) /
                                          static_cast<double>(attrs.num_mel_bins + 1);
        const double l = mel_to_hz_dev(mel_l, attrs.slaney_mel);
        const double c = mel_to_hz_dev(mel_c, attrs.slaney_mel);
        const double r = mel_to_hz_dev(mel_r, attrs.slaney_mel);
        const double norm = attrs.slaney_norm && r > l ? 2.0 / (r - l) : 1.0;
        const double hz = static_cast<double>(k) *
                          static_cast<double>(attrs.sample_rate) /
                          static_cast<double>(n_fft);
        double w = 0.0;
        if (hz > l && hz < c && c > l) {
            w = (hz - l) / (c - l);
        } else if (hz >= c && hz < r && r > c) {
            w = (r - hz) / (r - c);
        }
        mel_filters[idx] = static_cast<float>(w * norm);
    }
}

__device__ inline float mel_sample_at(const float* input, int64_t samples,
                                      int64_t pad, bool reflect, int64_t p)
{
    if (p < pad) {
        if (reflect && samples > pad) {
            return input[pad - p];
        }
        return 0.0f;
    }
    if (p >= pad + samples) {
        const int64_t j = p - (pad + samples);
        if (reflect && samples > pad) {
            const int64_t idx = samples - 2 - j;
            return idx >= 0 ? input[idx] : 0.0f;
        }
        return 0.0f;
    }
    return input[p - pad];
}

__global__ void mel_frame_kernel(const AudioLogMelAttributes attrs,
                                 const float* __restrict__ input,
                                 int64_t samples,
                                 const float* __restrict__ tw_cos,
                                 const float* __restrict__ tw_sin,
                                 const float* __restrict__ window,
                                 const float* __restrict__ mel_filters,
                                 float* __restrict__ raw_log,
                                 float* __restrict__ frame_max,
                                 int64_t frames)
{
    extern __shared__ float smem[];
    const int64_t n_fft = attrs.n_fft;
    const int64_t bins = n_fft / 2 + 1;
    float* xw = smem;
    float* spec = xw + n_fft;
    float* twc = spec + bins;
    float* tws = twc + n_fft;
    float* red = tws + n_fft;
    const int64_t frame = blockIdx.x;
    if (frame >= frames) {
        return;
    }
    const int64_t pad = attrs.center ? n_fft / 2 : 0;
    const int64_t start = frame * attrs.hop_length;
    for (int64_t n = threadIdx.x; n < n_fft; n += blockDim.x) {
        const float s = mel_sample_at(input, samples, pad, attrs.reflect_pad, start + n);
        xw[n] = s * window[n];
        twc[n] = tw_cos[n];
        tws[n] = tw_sin[n];
    }
    __syncthreads();
    for (int64_t k = threadIdx.x; k < bins; k += blockDim.x) {
        float re = 0.0f;
        float im = 0.0f;
        int64_t idx = 0;
        for (int64_t n = 0; n < n_fft; ++n) {
            const float v = xw[n];
            re += v * twc[idx];
            im += v * tws[idx];
            idx += k;
            if (idx >= n_fft) {
                idx -= n_fft;
            }
        }
        const float p = re * re + im * im;
        spec[k] = attrs.use_power ? p : sqrtf(p);
    }
    __syncthreads();
    const int64_t mel_bins = attrs.num_mel_bins;
    float local_max = -INFINITY;
    for (int64_t m = threadIdx.x; m < mel_bins; m += blockDim.x) {
        float acc = 0.0f;
        const float* row = mel_filters + m * bins;
        for (int64_t k = 0; k < bins; ++k) {
            acc += row[k] * spec[k];
        }
        acc = acc > attrs.log_floor ? acc : attrs.log_floor;
        const float logv = attrs.log10_scale ? log10f(acc) : logf(acc);
        raw_log[m * frames + frame] = logv;
        local_max = logv > local_max ? logv : local_max;
    }
    red[threadIdx.x] = local_max;
    __syncthreads();
    for (int64_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (static_cast<int64_t>(threadIdx.x) < stride) {
            red[threadIdx.x] = red[threadIdx.x] > red[threadIdx.x + stride]
                                   ? red[threadIdx.x]
                                   : red[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        frame_max[frame] = red[0];
    }
}

__global__ void mel_max_kernel(const float* __restrict__ frame_max,
                               int64_t frames, float* __restrict__ global_max)
{
    __shared__ float red[256];
    float local = -INFINITY;
    for (int64_t i = threadIdx.x; i < frames; i += blockDim.x) {
        local = frame_max[i] > local ? frame_max[i] : local;
    }
    red[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            red[threadIdx.x] = red[threadIdx.x] > red[threadIdx.x + stride]
                                   ? red[threadIdx.x]
                                   : red[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        global_max[0] = red[0];
    }
}

template <typename OutT>
__global__ void mel_normalize_kernel(const AudioLogMelAttributes attrs,
                                     const float* __restrict__ raw_log,
                                     const float* __restrict__ global_max,
                                     OutT* __restrict__ out, int64_t elems)
{
    const float gmax = attrs.whisper_normalize ? global_max[0] : 0.0f;
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < elems;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float v = raw_log[i];
        if (attrs.whisper_normalize) {
            const float floor_v = gmax - 8.0f;
            v = v > floor_v ? v : floor_v;
            v = (v + 4.0f) / 4.0f;
        }
        if constexpr (sizeof(OutT) == 4) {
            out[i] = v;
        } else {
            out[i] = float_to_elem<OutT>(v);
        }
    }
}

}  // namespace

Status audio_resample_cuda(const AudioResampleAttributes& attrs, TensorView& out,
                           std::span<const TensorView> inputs,
                           const ComputeContext& ctx)
{
    const CudaScratchScope scope(ctx);
    const uint8_t* src = inputs[0].ptr<uint8_t>();
    const int64_t out_samples = out.shape(0);
    const int64_t frames = attrs.frames;
    int64_t resampled_len = frames;
    if (attrs.sample_rate != attrs.target_sample_rate) {
        const double scale = static_cast<double>(attrs.sample_rate) /
                             static_cast<double>(attrs.target_sample_rate);
        resampled_len = static_cast<int64_t>(llround(static_cast<double>(frames) / scale));
        if (resampled_len < 1) {
            resampled_len = 1;
        }
    }
    const int64_t blocks = std::min<int64_t>(
        (out_samples + 255) / 256, 65535);
    const int64_t grid = blocks > 0 ? blocks : 1;
    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    switch (attrs.format) {
    case PcmFormat::f32:
        audio_resample_kernel<PcmFormat::f32><<<static_cast<unsigned>(grid), 256, 0, stream>>>(
            attrs, src, out.ptr<float>(), resampled_len, out_samples);
        break;
    case PcmFormat::f16:
        audio_resample_kernel<PcmFormat::f16><<<static_cast<unsigned>(grid), 256, 0, stream>>>(
            attrs, src, out.ptr<float>(), resampled_len, out_samples);
        break;
    case PcmFormat::s16:
        audio_resample_kernel<PcmFormat::s16><<<static_cast<unsigned>(grid), 256, 0, stream>>>(
            attrs, src, out.ptr<float>(), resampled_len, out_samples);
        break;
    case PcmFormat::s32:
        audio_resample_kernel<PcmFormat::s32><<<static_cast<unsigned>(grid), 256, 0, stream>>>(
            attrs, src, out.ptr<float>(), resampled_len, out_samples);
        break;
    default:
        return Status::unsupported;
    }
    return cuda_launch_status();
}

Status audio_log_mel_cuda(const AudioLogMelAttributes& attrs, TensorView& out,
                          std::span<const TensorView> inputs,
                          const ComputeContext& ctx)
{
    const CudaScratchScope scope(ctx);
    const float* input = inputs[0].ptr<float>();
    const int64_t samples = inputs[0].shape(0);
    const int64_t n_fft = attrs.n_fft;
    const int64_t bins = n_fft / 2 + 1;
    const int64_t mel_bins = attrs.num_mel_bins;
    const int64_t frames = out.shape(2);
    const int64_t elems = mel_bins * frames;
    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);

    auto align_up = [](size_t v) { return (v + 255u) & ~size_t{255}; };
    const size_t tw_bytes = align_up(static_cast<size_t>(n_fft) * sizeof(float));
    const size_t win_bytes = align_up(static_cast<size_t>(n_fft) * sizeof(float));
    const size_t filter_bytes =
        align_up(static_cast<size_t>(mel_bins) * static_cast<size_t>(bins) * sizeof(float));
    const size_t frame_max_bytes =
        align_up(static_cast<size_t>(frames) * sizeof(float));
    const size_t raw_bytes = align_up(static_cast<size_t>(elems) * sizeof(float));
    const size_t total = 2 * tw_bytes + win_bytes + filter_bytes +
                         frame_max_bytes + raw_bytes + 256;
    if (total > static_cast<size_t>(INT64_MAX)) {
        return Status::invalid_argument;
    }
    const DeviceWorkspace ws = workspace_alloc(static_cast<int64_t>(total), stream);
    if (ws.ptr == nullptr) {
        return Status::out_of_memory;
    }
    uint8_t* base = static_cast<uint8_t*>(ws.ptr);
    auto* tw_cos = reinterpret_cast<float*>(base);
    auto* tw_sin = reinterpret_cast<float*>(base + tw_bytes);
    auto* window = reinterpret_cast<float*>(base + 2 * tw_bytes);
    auto* filters = reinterpret_cast<float*>(base + 2 * tw_bytes + win_bytes);
    auto* frame_max = reinterpret_cast<float*>(
        base + 2 * tw_bytes + win_bytes + filter_bytes);
    auto* global_max = reinterpret_cast<float*>(
        base + 2 * tw_bytes + win_bytes + filter_bytes + frame_max_bytes);
    auto* raw_log = reinterpret_cast<float*>(
        base + 2 * tw_bytes + win_bytes + filter_bytes + frame_max_bytes + 32);
    const int64_t filter_count = mel_bins * bins;
    const int64_t setup_blocks = std::max<int64_t>(
        1, (filter_count + 255) / 256);
    mel_setup_kernel<<<static_cast<unsigned>(std::min<int64_t>(setup_blocks, 65535)),
                       256, 0, stream>>>(attrs, tw_cos, tw_sin, window, filters);
    if (Status st = cuda_launch_status(); is_error(st)) {
        workspace_free(ws, stream);
        return st;
    }
    const size_t smem =
        static_cast<size_t>(3 * n_fft + bins + 256) * sizeof(float);
    if (smem > 48 * 1024) {
        workspace_free(ws, stream);
        return Status::unsupported;
    }
    mel_frame_kernel<<<static_cast<unsigned>(frames), 256, smem, stream>>>(
        attrs, input, samples, tw_cos, tw_sin, window, filters, raw_log,
        frame_max, frames);
    if (Status st = cuda_launch_status(); is_error(st)) {
        workspace_free(ws, stream);
        return st;
    }
    if (attrs.whisper_normalize) {
        mel_max_kernel<<<1, 256, 0, stream>>>(frame_max, frames, global_max);
        if (Status st = cuda_launch_status(); is_error(st)) {
            workspace_free(ws, stream);
            return st;
        }
    }
    const int64_t norm_blocks = std::min<int64_t>(
        std::max<int64_t>(1, (elems + 255) / 256), 65535);
    if (out.data_type() == DataType::f32) {
        mel_normalize_kernel<float><<<static_cast<unsigned>(norm_blocks), 256, 0, stream>>>(
            attrs, raw_log, global_max, out.ptr<float>(), elems);
    } else if (out.data_type() == DataType::f16) {
        mel_normalize_kernel<__half><<<static_cast<unsigned>(norm_blocks), 256, 0, stream>>>(
            attrs, raw_log, global_max,
            reinterpret_cast<__half*>(out.ptr<uint16_t>()), elems);
    } else {
        workspace_free(ws, stream);
        return Status::unsupported;
    }
    const Status st = cuda_launch_status();
    workspace_free(ws, stream);
    return st;
}

}  // namespace nnops::backend::cuda
