/// @file test_audio_preprocess.cpp
/// @brief CPU tests for PCM resample and log-mel preprocessing.

#include "nnops/ops/audio_preprocess.hpp"
#include "common/test_harness.hpp"
#include "common/cpu_pool.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace nnops;

namespace {
TensorView u8_view(const std::vector<uint8_t>& bytes)
{
    const int64_t shape[1] = {static_cast<int64_t>(bytes.size())};
    return TensorView(std::span<const int64_t>(shape, 1), DataType::u8,
                      const_cast<uint8_t*>(bytes.data()));
}
}  // namespace

NNOPS_TEST(audio_resample_basic)
{
    constexpr int64_t frames = 400;
    std::vector<int16_t> pcm(static_cast<size_t>(frames * 2));
    for (int64_t i = 0; i < frames; ++i) {
        const int16_t v = static_cast<int16_t>(
            std::sin(2.0 * 3.141592653589793 * 440.0 * double(i) / 8000.0) *
            16000.0);
        pcm[static_cast<size_t>(i * 2 + 0)] = v;
        pcm[static_cast<size_t>(i * 2 + 1)] = v;
    }
    std::vector<uint8_t> bytes(pcm.size() * sizeof(int16_t));
    std::memcpy(bytes.data(), pcm.data(), bytes.size());
    TensorView in = u8_view(bytes);
    AudioResampleAttributes attrs;
    attrs.format = PcmFormat::s16;
    attrs.frames = frames;
    attrs.channels = 2;
    attrs.sample_rate = 8000;
    attrs.target_sample_rate = 16000;
    TensorDesc desc;
    NNOPS_EXPECT_EQ(audio_resample_output_desc(attrs, in.desc(), desc), Status::ok);
    NNOPS_EXPECT_EQ(desc.rank, 1);
    NNOPS_EXPECT_EQ(desc.dims[0], 800);
    std::vector<float> out(static_cast<size_t>(desc.dims[0]));
    TensorView out_view(std::span<const int64_t>(desc.dims.data(), desc.rank), DataType::f32, out.data());
    ComputeContext ctx;
    NNOPS_EXPECT_EQ(audio_resample(attrs, out_view, in, ctx), Status::ok);
    for (size_t i = 0; i < out.size(); ++i) {
        NNOPS_EXPECT_TRUE(std::isfinite(out[i]));
        NNOPS_EXPECT_TRUE(std::fabs(out[i]) <= 1.0f);
    }
    NNOPS_EXPECT_TRUE(std::fabs(out[1]) > 1e-5f);

    // Fixed-length padding + truncation.
    attrs.max_samples = 900;
    attrs.pad_to_max_samples = true;
    NNOPS_EXPECT_EQ(audio_resample_output_desc(attrs, in.desc(), desc), Status::ok);
    NNOPS_EXPECT_EQ(desc.dims[0], 900);
    attrs.max_samples = 200;
    attrs.pad_to_max_samples = true;
    NNOPS_EXPECT_EQ(audio_resample_output_desc(attrs, in.desc(), desc), Status::ok);
    NNOPS_EXPECT_EQ(desc.dims[0], 200);
    // Truncated input.
    std::vector<uint8_t> bad(4);
    TensorView bad_in = u8_view(bad);
    NNOPS_EXPECT_EQ(audio_resample_output_desc(attrs, bad_in.desc(), desc),
                    Status::invalid_argument);
}

NNOPS_TEST(audio_log_mel_bluestein_matches_dft)
{
    // n_fft = 40 (non power of two) exercises the Bluestein path.
    constexpr int64_t samples = 200;
    constexpr int64_t n_fft = 40;
    constexpr int64_t hop = 10;
    constexpr int64_t mel_bins = 8;
    std::vector<float> wave(samples);
    for (int64_t i = 0; i < samples; ++i) {
        wave[static_cast<size_t>(i)] =
            0.5f * std::sin(2.0f * 3.141592653589793f * 440.0f *
                            static_cast<float>(i) / 16000.0f);
    }
    AudioLogMelAttributes attrs;
    attrs.sample_rate = 16000;
    attrs.num_mel_bins = mel_bins;
    attrs.n_fft = n_fft;
    attrs.win_length = n_fft;
    attrs.hop_length = hop;
    attrs.mel_max_hz = 8000.0;
    attrs.whisper_normalize = false;
    NNOPS_EXPECT_EQ(audio_log_mel_frame_count(attrs, samples), 21);
    TensorDesc in_desc;
    in_desc.rank = 1;
    in_desc.dims = {samples};
    in_desc.dtype = DataType::f32;
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(audio_log_mel_output_desc(attrs, in_desc, out_desc), Status::ok);
    NNOPS_EXPECT_EQ(out_desc.rank, 3);
    NNOPS_EXPECT_EQ(out_desc.dims[0], 1);
    NNOPS_EXPECT_EQ(out_desc.dims[1], mel_bins);
    NNOPS_EXPECT_EQ(out_desc.dims[2], 21);
    std::vector<float> out(static_cast<size_t>(out_desc.numel()));
    TensorView in(std::span<const int64_t>(in_desc.dims.data(), 1), DataType::f32,
                  wave.data());
    TensorView out_view(std::span<const int64_t>(out_desc.dims.data(), out_desc.rank), DataType::f32, out.data());
    ComputeContext ctx;
    NNOPS_EXPECT_EQ(audio_log_mel(attrs, out_view, in, ctx), Status::ok);
    for (float v : out) {
        NNOPS_EXPECT_TRUE(std::isfinite(v));
    }
    // Scalar reference for frame 0: direct DFT, Slaney mel, log10.
    auto hz2mel = [](double hz) {
        constexpr double f_sp = 200.0 / 3.0;
        constexpr double min_log_hz = 1000.0;
        const double step = std::log(6.4) / 27.0;
        return hz < min_log_hz ? hz / f_sp
                               : 15.0 + std::log(hz / min_log_hz) / step;
    };
    auto mel2hz = [](double mel) {
        constexpr double f_sp = 200.0 / 3.0;
        constexpr double min_log_hz = 1000.0;
        const double step = std::log(6.4) / 27.0;
        return mel < 15.0 ? mel * f_sp
                          : min_log_hz * std::exp(step * (mel - 15.0));
    };
    const int64_t bins = n_fft / 2 + 1;
    const int64_t pad = n_fft / 2;
    std::vector<float> win(static_cast<size_t>(n_fft));
    for (int64_t i = 0; i < n_fft; ++i) {
        win[static_cast<size_t>(i)] = static_cast<float>(
            0.5 - 0.5 * std::cos(2.0 * 3.141592653589793 * double(i) / n_fft));
    }
    auto sample_at = [&](int64_t p) -> float {
        if (p < pad) {
            return samples > pad ? wave[static_cast<size_t>(pad - p)] : 0.0f;
        }
        if (p >= pad + samples) {
            const int64_t j = p - (pad + samples);
            return samples > pad ? wave[static_cast<size_t>(samples - 2 - j)] : 0.0f;
        }
        return wave[static_cast<size_t>(p - pad)];
    };
    std::vector<float> seg(static_cast<size_t>(n_fft));
    for (int64_t n = 0; n < n_fft; ++n) {
        seg[static_cast<size_t>(n)] = sample_at(n) * win[static_cast<size_t>(n)];
    }
    std::vector<double> spec(static_cast<size_t>(bins), 0.0);
    for (int64_t k = 0; k < bins; ++k) {
        double re = 0.0, im = 0.0;
        for (int64_t n = 0; n < n_fft; ++n) {
            const double ang = -2.0 * 3.141592653589793 * double(k) * double(n) / n_fft;
            re += double(seg[static_cast<size_t>(n)]) * std::cos(ang);
            im += double(seg[static_cast<size_t>(n)]) * std::sin(ang);
        }
        spec[static_cast<size_t>(k)] = re * re + im * im;
    }
    const double mel_min = hz2mel(attrs.mel_min_hz);
    const double mel_max = hz2mel(attrs.mel_max_hz);
    for (int64_t m = 0; m < mel_bins; ++m) {
        const double mel_l = mel_min + (mel_max - mel_min) * double(m) /
                                              double(mel_bins + 1);
        const double mel_c = mel_min + (mel_max - mel_min) * double(m + 1) /
                                              double(mel_bins + 1);
        const double mel_r = mel_min + (mel_max - mel_min) * double(m + 2) /
                                              double(mel_bins + 1);
        const double l = mel2hz(mel_l);
        const double c = mel2hz(mel_c);
        const double r = mel2hz(mel_r);
        const double norm = r > l ? 2.0 / (r - l) : 1.0;
        double acc = 0.0;
        for (int64_t k = 0; k < bins; ++k) {
            const double hz = double(k) * attrs.sample_rate / n_fft;
            double w = 0.0;
            if (hz > l && hz < c) {
                w = (hz - l) / (c - l);
            } else if (hz >= c && hz < r) {
                w = (r - hz) / (r - c);
            }
            acc += w * norm * spec[static_cast<size_t>(k)];
        }
        const float expected = std::log10(
            static_cast<float>(acc > 1e-10 ? acc : 1e-10));
        NNOPS_EXPECT_NEAR(out[static_cast<size_t>(m * 21 + 0)], expected, 1e-3f);
    }
    // Fixed f16 output descriptor.
    attrs.output_dtype = DataType::f16;
    TensorDesc f16_desc;
    NNOPS_EXPECT_EQ(audio_log_mel_output_desc(attrs, in_desc, f16_desc), Status::ok);
    NNOPS_EXPECT_EQ(f16_desc.dtype, DataType::f16);
}

NNOPS_TEST(audio_resample_parallel_matches_serial)
{
    // Long enough to cross the per-call chunk size in every stage (decode,
    // mix, resample); a pooled call must be bit-identical to the serial one.
    constexpr int64_t frames = 70000;
    constexpr int64_t channels = 2;
    std::vector<int16_t> pcm(static_cast<size_t>(frames * channels));
    for (int64_t i = 0; i < frames; ++i) {
        const int16_t v = static_cast<int16_t>(
            std::sin(2.0 * 3.141592653589793 * 440.0 * double(i) / 8000.0) * 16000.0);
        pcm[static_cast<size_t>(i * channels + 0)] = v;
        pcm[static_cast<size_t>(i * channels + 1)] = static_cast<int16_t>(v / 2);
    }
    std::vector<uint8_t> bytes(pcm.size() * sizeof(int16_t));
    std::memcpy(bytes.data(), pcm.data(), bytes.size());
    TensorView in = u8_view(bytes);

    AudioResampleAttributes attrs;
    attrs.format = PcmFormat::s16;
    attrs.frames = frames;
    attrs.channels = channels;
    attrs.sample_rate = 8000;
    attrs.target_sample_rate = 16000;
    TensorDesc desc;
    NNOPS_EXPECT_EQ(audio_resample_output_desc(attrs, in.desc(), desc), Status::ok);
    const int64_t out_len = desc.dims[0];
    std::vector<float> serial(static_cast<size_t>(out_len));
    std::vector<float> par(static_cast<size_t>(out_len));
    const int64_t shape[1] = {out_len};
    TensorView sv(shape, DataType::f32, serial.data());
    TensorView pv(shape, DataType::f32, par.data());
    NNOPS_EXPECT_EQ(audio_resample(attrs, sv, in, ComputeContext{}), Status::ok);
    test::SimplePool pool(4);
    NNOPS_EXPECT_EQ(audio_resample(attrs, pv, in, pool.context()), Status::ok);
    NNOPS_EXPECT_TRUE(std::memcmp(serial.data(), par.data(),
                                  serial.size() * sizeof(float)) == 0);

    // Mono s16, downsampled: the SIMD decode path, chunked.
    attrs.channels = 1;
    attrs.target_sample_rate = 8000;
    NNOPS_EXPECT_EQ(audio_resample_output_desc(attrs, in.desc(), desc), Status::ok);
    const int64_t mono_len = desc.dims[0];
    std::vector<float> ms(static_cast<size_t>(mono_len)), mp(static_cast<size_t>(mono_len));
    const int64_t mshape[1] = {mono_len};
    TensorView msv(mshape, DataType::f32, ms.data());
    TensorView mpv(mshape, DataType::f32, mp.data());
    NNOPS_EXPECT_EQ(audio_resample(attrs, msv, in, ComputeContext{}), Status::ok);
    NNOPS_EXPECT_EQ(audio_resample(attrs, mpv, in, pool.context()), Status::ok);
    NNOPS_EXPECT_TRUE(std::memcmp(ms.data(), mp.data(), ms.size() * sizeof(float)) == 0);
}
