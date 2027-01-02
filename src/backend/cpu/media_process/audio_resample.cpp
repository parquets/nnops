/// @file audio_resample.cpp
/// @brief CPU raw PCM decode, mono mix and linear resample.
///
/// The decode and the resample are index-independent, so both run in
/// cache-sized chunks across the injected pool (ctx.cpu.run); a call always
/// produces the same bits as the serial loop because every element evaluates
/// the same expression at the same index. The mono f16/s16/s32 decode
/// vectorizes through the SIMD layer, scaling by the exact power of two the
/// scalar path divides by.

#include "nnops/ops/audio_preprocess.hpp"

#include "backend/cpu/common/scratch.hpp"
#include "nnops/detail/half.hpp"
#include "nnops/detail/simd/simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace nnops::backend::cpu {

using namespace nnops::simd;

namespace {

constexpr int64_t kChunk = int64_t{1} << 15;
/// Below this much work the serial loop wins: a per-call pool submission costs
/// more than the work itself for short clips.
constexpr int64_t kPoolMinSamples = int64_t{1} << 21;
constexpr int64_t kPoolMinOutSamples = int64_t{1} << 20;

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

/// Decode frames [f0, f1) of a mono stream into f32.
inline void decode_mono_range(const uint8_t* src, float* mono, int64_t f0, int64_t f1,
                              PcmFormat format)
{
    switch (format) {
    case PcmFormat::f32:
        std::memcpy(mono + f0, src + static_cast<size_t>(f0) * 4,
                    static_cast<size_t>(f1 - f0) * sizeof(float));
        break;
    case PcmFormat::f16: {
        const int64_t n = f1 - f0;
        const auto* p = reinterpret_cast<const half*>(src + static_cast<size_t>(f0) * 2);
        int64_t i = 0;
        for (; i + 8 <= n; i += 8) {
            v_store(mono + f0 + i, v_cvt_f16_to_f32(p + i));
        }
        for (; i < n; ++i) {
            uint16_t bits;
            std::memcpy(&bits, src + static_cast<size_t>(f0 + i) * 2, 2);
            mono[f0 + i] = half_to_float(half_from_bits(bits));
        }
        break;
    }
    case PcmFormat::s16: {
        const int64_t n = f1 - f0;
        const auto* p = reinterpret_cast<const int16_t*>(src + static_cast<size_t>(f0) * 2);
        const v_f32x8 scale = v_set1_f32x8(1.0f / 32768.0f);
        int64_t i = 0;
        for (; i + 8 <= n; i += 8) {
            v_store(mono + f0 + i, v_mul(v_cvt_s16_to_f32(p + i), scale));
        }
        for (; i < n; ++i) {
            int16_t v;
            std::memcpy(&v, src + static_cast<size_t>(f0 + i) * 2, 2);
            mono[f0 + i] = static_cast<float>(v) * (1.0f / 32768.0f);
        }
        break;
    }
    case PcmFormat::s32: {
        const int64_t n = f1 - f0;
        const auto* p = reinterpret_cast<const int32_t*>(src + static_cast<size_t>(f0) * 4);
        const v_f32x8 scale = v_set1_f32x8(1.0f / 2147483648.0f);
        int64_t i = 0;
        for (; i + 8 <= n; i += 8) {
            v_store(mono + f0 + i, v_mul(v_cvt_s32_to_f32(p + i), scale));
        }
        for (; i < n; ++i) {
            int32_t v;
            std::memcpy(&v, src + static_cast<size_t>(f0 + i) * 4, 4);
            mono[f0 + i] = static_cast<float>(v / 2147483648.0);
        }
        break;
    }
    }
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

    const auto copy_parallel = [&](float* d, const float* s, int64_t count, int64_t total) {
        const auto body = [&](int64_t b, int64_t e) {
            const int64_t cb = std::max(b, std::min(e, count));
            if (cb > b) {
                std::memcpy(d + b, s + b, static_cast<size_t>(cb - b) * sizeof(float));
            }
            for (int64_t i = cb; i < e; ++i) {
                d[i] = 0.0f;
            }
        };
        const int64_t chunks = (total + kChunk - 1) / kChunk;
        if (!ctx.cpu.parallel_for || chunks <= 1 || total < kPoolMinOutSamples) {
            body(0, total);
        } else {
            ctx.cpu.run(0, chunks, [&](int64_t c) {
                const int64_t b = c * kChunk;
                body(b, std::min(total, b + kChunk));
            });
        }
    };

    // Mono at the target rate needs no resampling: decode straight into the
    // output (the f32 form of this is a plain copy), padding zeros after the
    // clip. No intermediate mono buffer or second pass.
    if (channels == 1 && attrs.sample_rate == attrs.target_sample_rate) {
        const int64_t copy = std::min(out_samples, frames);
        const auto body = [&](int64_t b, int64_t e) {
            const int64_t cb = std::max(b, std::min(e, copy));
            if (cb > b) {
                decode_mono_range(src, dst, b, cb, attrs.format);
            }
            for (int64_t i = cb; i < e; ++i) {
                dst[i] = 0.0f;
            }
        };
        const int64_t chunks = (out_samples + kChunk - 1) / kChunk;
        if (!ctx.cpu.parallel_for || chunks <= 1 || out_samples < kPoolMinOutSamples) {
            body(0, out_samples);
        } else {
            ctx.cpu.run(0, chunks, [&](int64_t c) {
                const int64_t b = c * kChunk;
                body(b, std::min(out_samples, b + kChunk));
            });
        }
        return Status::ok;
    }

    // Decode and mix down to mono.
    ScratchPtr mono_guard(ctx, static_cast<size_t>(frames) * sizeof(float));
    if (!mono_guard) {
        return Status::out_of_memory;
    }
    auto* mono = mono_guard.as<float>();
    const bool pool_decode = frames * channels >= kPoolMinSamples;
    const int64_t frame_chunks = (frames + kChunk - 1) / kChunk;
    if (channels == 1) {
        const auto body = [&](int64_t b, int64_t e) {
            decode_mono_range(src, mono, b, e, attrs.format);
        };
        if (!ctx.cpu.parallel_for || frame_chunks <= 1 || frames < kPoolMinSamples) {
            body(0, frames);
        } else {
            ctx.cpu.run(0, frame_chunks, [&](int64_t c) {
                const int64_t b = c * kChunk;
                body(b, std::min(frames, b + kChunk));
            });
        }
    } else {
        const auto body = [&](int64_t b, int64_t e) {
            for (int64_t f = b; f < e; ++f) {
                float sum = 0.0f;
                for (int64_t ch = 0; ch < channels; ++ch) {
                    const size_t idx = static_cast<size_t>(f * channels + ch);
                    sum += decode_pcm(src + idx * sample_size, attrs.format);
                }
                mono[f] = sum / static_cast<float>(channels);
            }
        };
        if (!ctx.cpu.parallel_for || frame_chunks <= 1 || !pool_decode) {
            body(0, frames);
        } else {
            ctx.cpu.run(0, frame_chunks, [&](int64_t c) {
                const int64_t b = c * kChunk;
                body(b, std::min(frames, b + kChunk));
            });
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
        copy_parallel(dst, mono, std::min(out_samples, resampled_len), out_samples);
        return Status::ok;
    }
    const auto resample_body = [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) {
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
            const float bval = mono[i1];
            dst[i] = a + (bval - a) * frac;
        }
    };
    const int64_t out_chunks = (out_samples + kChunk - 1) / kChunk;
    if (!ctx.cpu.parallel_for || out_chunks <= 1 || out_samples < kPoolMinOutSamples) {
        resample_body(0, out_samples);
    } else {
        ctx.cpu.run(0, out_chunks, [&](int64_t c) {
            const int64_t b = c * kChunk;
            resample_body(b, std::min(out_samples, b + kChunk));
        });
    }
    return Status::ok;
}

}  // namespace nnops::backend::cpu
