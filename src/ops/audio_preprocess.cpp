/// @file audio_preprocess.cpp
/// @brief PCM resample and log-mel dispatch and descriptor rules.

#include "nnops/ops/audio_preprocess.hpp"

#include "dispatch.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/detail/validate.hpp"

#include <cmath>
#include <limits>
#include <math.h>

namespace nnops {

NNOPS_DECLARE_CPU(AudioResampleAttributes, audio_resample_cpu)
NNOPS_DECLARE_CUDA(AudioResampleAttributes, audio_resample_cuda)
NNOPS_DECLARE_CPU(AudioLogMelAttributes, audio_log_mel_cpu)
NNOPS_DECLARE_CUDA(AudioLogMelAttributes, audio_log_mel_cuda)

namespace {

size_t pcm_size(PcmFormat format) noexcept
{
    switch (format) {
    case PcmFormat::f32: return 4;
    case PcmFormat::f16: return 2;
    case PcmFormat::s16: return 2;
    case PcmFormat::s32: return 4;
    }
    return 0;
}

Status validate_resample(const AudioResampleAttributes& attrs,
                         int64_t& required_bytes, int64_t& out_samples)
{
    if (static_cast<uint8_t>(attrs.format) > static_cast<uint8_t>(PcmFormat::s32) ||
        attrs.frames <= 0 || attrs.channels <= 0 || attrs.sample_rate <= 0 ||
        attrs.target_sample_rate <= 0 || attrs.max_samples < 0) {
        return Status::invalid_argument;
    }
    const uint64_t sz = pcm_size(attrs.format);
    const uint64_t frames = static_cast<uint64_t>(attrs.frames);
    const uint64_t channels = static_cast<uint64_t>(attrs.channels);
    if (frames > std::numeric_limits<uint64_t>::max() / channels ||
        frames * channels > std::numeric_limits<uint64_t>::max() / sz ||
        frames * channels * sz >
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return Status::invalid_argument;
    }
    required_bytes = static_cast<int64_t>(frames * channels * sz);
    int64_t len = attrs.frames;
    if (attrs.sample_rate != attrs.target_sample_rate) {
        const double ratio = static_cast<double>(attrs.target_sample_rate) /
                             static_cast<double>(attrs.sample_rate);
        const double d = static_cast<double>(attrs.frames) * ratio;
        if (!std::isfinite(d) || d > 1e15) {
            return Status::invalid_argument;
        }
        len = std::max<int64_t>(1, static_cast<int64_t>(std::llround(d)));
    }
    if (attrs.max_samples > 0) {
        if (len > attrs.max_samples) {
            len = attrs.max_samples;
        } else if (attrs.pad_to_max_samples && len < attrs.max_samples) {
            len = attrs.max_samples;
        }
    }
    if (len <= 0) {
        return Status::invalid_argument;
    }
    out_samples = len;
    return Status::ok;
}

Status validate_log_mel_attrs(const AudioLogMelAttributes& attrs)
{
    if (attrs.sample_rate <= 0 || attrs.num_mel_bins <= 0 || attrs.n_fft < 2 ||
        attrs.n_fft > 4096 || attrs.win_length <= 0 ||
        attrs.win_length > attrs.n_fft || attrs.hop_length <= 0 ||
        attrs.num_mel_bins > 4096 ||
        attrs.mel_max_hz <= attrs.mel_min_hz || attrs.mel_min_hz < 0.0 ||
        attrs.mel_max_hz > attrs.sample_rate * 0.5 + 1e-6 ||
        !(attrs.log_floor > 0.0f) || !std::isfinite(attrs.log_floor) ||
        (attrs.output_dtype != DataType::f32 &&
         attrs.output_dtype != DataType::f16)) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

}  // namespace

Status audio_resample_output_desc(const AudioResampleAttributes& attrs,
                                  const TensorDesc& input, TensorDesc& out)
{
    if (input.dtype != DataType::u8 || input.layout != TensorLayout::Dense ||
        input.rank < 1) {
        return Status::unsupported;
    }
    int64_t required = 0;
    int64_t out_samples = 0;
    NNOPS_TRY(validate_resample(attrs, required, out_samples));
    if (input.numel() < required) {
        return Status::invalid_argument;
    }
    out = TensorDesc{};
    out.rank = 1;
    out.dims = {out_samples};
    out.dtype = DataType::f32;
    out.layout = TensorLayout::Dense;
    return Status::ok;
}

Status audio_resample(const AudioResampleAttributes& attrs, TensorView& out,
                      TensorView input, const ComputeContext& ctx)
{
    TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::check_views(ctx.backend, std::span<TensorView>(outs, 1),
                                  std::span<const TensorView>(ins, 1), 1, 1, 1));
    if (input.data_type() != DataType::u8 ||
        input.layout() != TensorLayout::Dense || input.rank() < 1) {
        return Status::unsupported;
    }
    if (out.data_type() != DataType::f32 || out.layout() != TensorLayout::Dense ||
        out.rank() != 1) {
        return Status::invalid_argument;
    }
    int64_t required = 0;
    int64_t out_samples = 0;
    NNOPS_TRY(validate_resample(attrs, required, out_samples));
    if (input.numel() < required || out.shape(0) != out_samples) {
        return Status::invalid_argument;
    }
    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::audio_resample_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::audio_resample_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

int64_t audio_log_mel_frame_count(const AudioLogMelAttributes& attrs,
                                  int64_t samples) noexcept
{
    if (samples <= 0 || attrs.n_fft < 2 || attrs.hop_length <= 0) {
        return 0;
    }
    const int64_t pad = attrs.center ? attrs.n_fft / 2 : 0;
    const int64_t padded = samples + 2 * pad;
    if (padded < attrs.n_fft) {
        return 0;
    }
    int64_t frames = 1 + (padded - attrs.n_fft) / attrs.hop_length;
    if (attrs.drop_last_frame && frames > 0) {
        --frames;
    }
    return frames;
}

Status audio_log_mel_output_desc(const AudioLogMelAttributes& attrs,
                                 const TensorDesc& input, TensorDesc& out)
{
    if (input.dtype != DataType::f32 || input.layout != TensorLayout::Dense ||
        input.rank != 1) {
        return Status::unsupported;
    }
    NNOPS_TRY(validate_log_mel_attrs(attrs));
    const int64_t frames = audio_log_mel_frame_count(attrs, input.dims[0]);
    if (frames <= 0) {
        return Status::invalid_argument;
    }
    out = TensorDesc{};
    out.rank = 3;
    out.dims = {1, attrs.num_mel_bins, frames};
    out.dtype = attrs.output_dtype;
    out.layout = TensorLayout::Dense;
    return Status::ok;
}

Status audio_log_mel(const AudioLogMelAttributes& attrs, TensorView& out,
                     TensorView input, const ComputeContext& ctx)
{
    TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::check_views(ctx.backend, std::span<TensorView>(outs, 1),
                                  std::span<const TensorView>(ins, 1), 1, 1, 1));
    if (input.data_type() != DataType::f32 ||
        input.layout() != TensorLayout::Dense || input.rank() != 1) {
        return Status::unsupported;
    }
    NNOPS_TRY(validate_log_mel_attrs(attrs));
    if (out.data_type() != attrs.output_dtype ||
        out.layout() != TensorLayout::Dense || out.rank() != 3 ||
        out.shape(0) != 1 || out.shape(1) != attrs.num_mel_bins) {
        return Status::invalid_argument;
    }
    const int64_t frames = audio_log_mel_frame_count(attrs, input.shape(0));
    if (frames <= 0 || out.shape(2) != frames) {
        return Status::invalid_argument;
    }
    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::audio_log_mel_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::audio_log_mel_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

}  // namespace nnops
