/// @file audio_resample.cpp
/// @brief CPU raw PCM decode, mono mix and linear resample.

#include "nnops/ops/audio_preprocess.hpp"

#include "backend/cpu/common/scratch.hpp"
#include "nnops/detail/half.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace nnops::backend::cpu {

namespace {

inline float decode_pcm(const uint8_t* ptr, PcmFormat format)
{
    switch (format) {
    case PcmFormat::f32: {
        float v;
        std::memcpy(&v, ptr, sizeof(v));
        return v;
    }
    case PcmFormat::f16: {
        uint16_t bits;
        std::memcpy(&bits, ptr, sizeof(bits));
        return half_to_float(half_from_bits(bits));
    }
    case PcmFormat::s16: {
        int16_t v;
        std::memcpy(&v, ptr, sizeof(v));
        return static_cast<float>(v) / 32768.0f;
    }
    case PcmFormat::s32: {
        int32_t v;
        std::memcpy(&v, ptr, sizeof(v));
        return static_cast<float>(v / 2147483648.0);
    }
    }
    return 0.0f;
}

}  // namespace

Status audio_resample_cpu(const AudioResampleAttributes& attrs, TensorView& out,
                          std::span<const TensorView> inputs,
                          const ComputeContext& ctx)
{
    const uint8_t* src = inputs[0].ptr<uint8_t>();
    const size_t sample_size = attrs.format == PcmFormat::f32 ||
                                       attrs.format == PcmFormat::s32
                                   ? 4
                                   : 2;
    const int64_t frames = attrs.frames;
    const int64_t channels = attrs.channels;
    float* dst = out.ptr<float>();
    const int64_t out_samples = out.shape(0);

    // Fast path: mono f32 at the target rate needs no conversion or
    // resampling; copy directly into the output.
    if (channels == 1 && attrs.format == PcmFormat::f32 &&
        attrs.sample_rate == attrs.target_sample_rate) {
        const int64_t copy = std::min(out_samples, frames);
        std::memcpy(dst, src, static_cast<size_t>(copy) * sizeof(float));
        for (int64_t i = copy; i < out_samples; ++i) {
            dst[i] = 0.0f;
        }
        return Status::ok;
    }

    // Decode and mix down to mono.
    ScratchPtr mono_guard(ctx, static_cast<size_t>(frames) * sizeof(float));
    if (!mono_guard) {
        return Status::out_of_memory;
    }
    auto* mono = mono_guard.as<float>();
    if (channels == 1) {
        switch (attrs.format) {
        case PcmFormat::f32:
            std::memcpy(mono, src, static_cast<size_t>(frames) * sizeof(float));
            break;
        case PcmFormat::f16:
            for (int64_t f = 0; f < frames; ++f) {
                uint16_t bits;
                std::memcpy(&bits, src + static_cast<size_t>(f) * 2, 2);
                mono[f] = half_to_float(half_from_bits(bits));
            }
            break;
        case PcmFormat::s16:
            for (int64_t f = 0; f < frames; ++f) {
                int16_t v;
                std::memcpy(&v, src + static_cast<size_t>(f) * 2, 2);
                mono[f] = static_cast<float>(v) * (1.0f / 32768.0f);
            }
            break;
        case PcmFormat::s32:
            for (int64_t f = 0; f < frames; ++f) {
                int32_t v;
                std::memcpy(&v, src + static_cast<size_t>(f) * 4, 4);
                mono[f] = static_cast<float>(v / 2147483648.0);
            }
            break;
        }
    } else {
        for (int64_t f = 0; f < frames; ++f) {
            float sum = 0.0f;
            for (int64_t c = 0; c < channels; ++c) {
                const size_t idx = static_cast<size_t>(f * channels + c);
                sum += decode_pcm(src + idx * sample_size, attrs.format);
            }
            mono[f] = sum / static_cast<float>(channels);
        }
    }

    int64_t resampled_len = frames;
    double scale = 1.0;
    if (attrs.sample_rate != attrs.target_sample_rate) {
        scale = static_cast<double>(attrs.sample_rate) /
                static_cast<double>(attrs.target_sample_rate);
        resampled_len = std::max<int64_t>(
            1, static_cast<int64_t>(
                   std::llround(static_cast<double>(frames) / scale)));
    }
    if (attrs.sample_rate == attrs.target_sample_rate) {
        const int64_t copy = std::min(out_samples, resampled_len);
        std::memcpy(dst, mono, static_cast<size_t>(copy) * sizeof(float));
        for (int64_t i = copy; i < out_samples; ++i) {
            dst[i] = 0.0f;
        }
        return Status::ok;
    }
    for (int64_t i = 0; i < out_samples; ++i) {
        if (i >= resampled_len) {
            dst[i] = 0.0f;
            continue;
        }
        const double pos = static_cast<double>(i) * scale;
        const int64_t i0 = static_cast<int64_t>(std::floor(pos));
        const int64_t i1 = std::min<int64_t>(i0 + 1, frames - 1);
        const float frac = static_cast<float>(pos - static_cast<double>(i0));
        const int64_t clamped0 = std::clamp<int64_t>(i0, 0, frames - 1);
        const float a = mono[clamped0];
        const float b = mono[i1];
        dst[i] = a + (b - a) * frac;
    }
    return Status::ok;
}

}  // namespace nnops::backend::cpu
