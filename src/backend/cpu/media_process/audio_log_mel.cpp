/// @file audio_log_mel.cpp
/// @brief CPU STFT + mel + log/Whisper normalization.
///
/// Uses an iterative radix-2 FFT for power-of-two n_fft and Bluestein for
/// arbitrary n_fft (e.g. 400). Frames run through ctx.cpu.run with per-worker
/// scratch; mel weights are sparse per row.

#include "nnops/ops/audio_preprocess.hpp"

#include "backend/cpu/common/scratch.hpp"
#include "nnops/detail/half.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace nnops::backend::cpu {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct ComplexF {
    float re;
    float im;
};

inline bool is_pow2(int64_t n) { return n > 0 && (n & (n - 1)) == 0; }

inline int64_t next_pow2(int64_t n)
{
    int64_t p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

void fft_radix2(ComplexF* a, int64_t n, const float* tw_re,
                const float* tw_im, bool inverse)
{
    for (int64_t i = 1, j = 0; i < n; ++i) {
        int64_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(a[i], a[j]);
        }
    }
    for (int64_t len = 2; len <= n; len <<= 1) {
        const int64_t half = len >> 1;
        const int64_t step = n / len;
        for (int64_t i = 0; i < n; i += len) {
            for (int64_t j = 0; j < half; ++j) {
                const int64_t idx = j * step;
                const float wr = tw_re[idx];
                const float wi = inverse ? -tw_im[idx] : tw_im[idx];
                const ComplexF u = a[i + j];
                const ComplexF v = a[i + j + half];
                const ComplexF t{v.re * wr - v.im * wi, v.re * wi + v.im * wr};
                a[i + j] = {u.re + t.re, u.im + t.im};
                a[i + j + half] = {u.re - t.re, u.im - t.im};
            }
        }
    }
    if (inverse) {
        const float inv = 1.0f / static_cast<float>(n);
        for (int64_t i = 0; i < n; ++i) {
            a[i].re *= inv;
            a[i].im *= inv;
        }
    }
}

double hz_to_mel(double hz, bool slaney)
{
    if (slaney) {
        constexpr double f_sp = 200.0 / 3.0;
        constexpr double min_log_hz = 1000.0;
        const double min_log_step = std::log(6.4) / 27.0;
        if (hz < min_log_hz) {
            return hz / f_sp;
        }
        return 15.0 + std::log(hz / min_log_hz) / min_log_step;
    }
    return 2595.0 * std::log10(1.0 + hz / 700.0);
}

double mel_to_hz(double mel, bool slaney)
{
    if (slaney) {
        constexpr double f_sp = 200.0 / 3.0;
        constexpr double min_log_hz = 1000.0;
        const double min_log_step = std::log(6.4) / 27.0;
        if (mel < 15.0) {
            return mel * f_sp;
        }
        return min_log_hz * std::exp(min_log_step * (mel - 15.0));
    }
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

struct MelPlan {
    int64_t mel_bins = 0;
    int64_t bins = 0;
    int64_t* start = nullptr;
    int64_t* end = nullptr;
    float* weights = nullptr;  // dense [mel_bins, bins], read only in [start,end)

    void build(const AudioLogMelAttributes& attrs, float* storage)
    {
        mel_bins = attrs.num_mel_bins;
        bins = attrs.n_fft / 2 + 1;
        start = reinterpret_cast<int64_t*>(storage);
        end = start + mel_bins;
        const size_t weights_off =
            (static_cast<size_t>(mel_bins) * 2 * sizeof(int64_t) + 15u) &
            ~size_t{15};
        weights = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(storage) + weights_off);
        const double mel_min = hz_to_mel(attrs.mel_min_hz, attrs.slaney_mel);
        const double mel_max = hz_to_mel(attrs.mel_max_hz, attrs.slaney_mel);
        for (int64_t m = 0; m < mel_bins; ++m) {
            const double mel_l = mel_min + (mel_max - mel_min) *
                                              static_cast<double>(m) /
                                              static_cast<double>(mel_bins + 1);
            const double mel_c = mel_min + (mel_max - mel_min) *
                                              static_cast<double>(m + 1) /
                                              static_cast<double>(mel_bins + 1);
            const double mel_r = mel_min + (mel_max - mel_min) *
                                              static_cast<double>(m + 2) /
                                              static_cast<double>(mel_bins + 1);
            const double l = mel_to_hz(mel_l, attrs.slaney_mel);
            const double c = mel_to_hz(mel_c, attrs.slaney_mel);
            const double r = mel_to_hz(mel_r, attrs.slaney_mel);
            const double norm = attrs.slaney_norm && r > l ? 2.0 / (r - l) : 1.0;
            int64_t first = bins;
            int64_t last = 0;
            float* row = weights + m * bins;
            for (int64_t k = 0; k < bins; ++k) {
                const double hz_k = static_cast<double>(k) *
                                    static_cast<double>(attrs.sample_rate) /
                                    static_cast<double>(attrs.n_fft);
                double w = 0.0;
                if (hz_k > l && hz_k < c && c > l) {
                    w = (hz_k - l) / (c - l);
                } else if (hz_k >= c && hz_k < r && r > c) {
                    w = (r - hz_k) / (r - c);
                }
                row[k] = static_cast<float>(w * norm);
                if (row[k] != 0.0f) {
                    first = std::min(first, k);
                    last = k + 1;
                }
            }
            start[m] = first < last ? first : 0;
            end[m] = first < last ? last : 0;
        }
    }
};

}  // namespace

Status audio_log_mel_cpu(const AudioLogMelAttributes& attrs, TensorView& out,
                         std::span<const TensorView> inputs,
                         const ComputeContext& ctx)
{
    const float* input = inputs[0].ptr<float>();
    const int64_t samples = inputs[0].shape(0);
    const int64_t mel_bins = attrs.num_mel_bins;
    const int64_t n_fft = attrs.n_fft;
    const int64_t bins = n_fft / 2 + 1;
    const int64_t hop = attrs.hop_length;
    const int64_t pad = attrs.center ? n_fft / 2 : 0;
    const int64_t frames = out.shape(2);
    const int64_t out_elems = mel_bins * frames;

    const bool use_bluestein = !is_pow2(n_fft);
    const int64_t fft_len = use_bluestein ? next_pow2(2 * n_fft - 1) : n_fft;
    const int64_t half_fft = fft_len / 2;
    const int64_t full_bins = bins;

    // Determine worker slots for per-frame scratch.
    const bool parallel = ctx.cpu.parallel_for != nullptr &&
                          ctx.cpu.thread_slot_count() > 0;
    const int64_t slots = parallel ? ctx.cpu.worker_count() : 1;

    const size_t tw_bytes = static_cast<size_t>(half_fft) * 2 * sizeof(float);
    const size_t chirp_bytes = use_bluestein
        ? static_cast<size_t>(n_fft) * 2 * sizeof(float) : 0;
    const size_t bfft_bytes = use_bluestein
        ? static_cast<size_t>(fft_len) * 2 * sizeof(float) : 0;
    const size_t window_bytes = static_cast<size_t>(n_fft) * sizeof(float);
    const size_t mel_bytes =
        (static_cast<size_t>(mel_bins) * 2 * sizeof(int64_t) + 15u) +
        static_cast<size_t>(mel_bins) * static_cast<size_t>(bins) * sizeof(float);
    const size_t work_bytes =
        static_cast<size_t>(slots) * static_cast<size_t>(fft_len) * 2 * sizeof(float);
    const size_t raw_bytes = static_cast<size_t>(out_elems) * sizeof(float);
    const size_t total = tw_bytes + chirp_bytes + bfft_bytes + window_bytes +
                         mel_bytes + work_bytes + raw_bytes + 512;

    ScratchPtr scratch(ctx, total);
    if (!scratch) {
        return Status::out_of_memory;
    }
    uint8_t* cursor = static_cast<uint8_t*>(scratch.get());
    auto carve = [&](size_t bytes) -> void* {
        cursor = reinterpret_cast<uint8_t*>(
            (reinterpret_cast<uintptr_t>(cursor) + 31u) & ~uintptr_t{31});
        void* p = cursor;
        cursor += bytes;
        return p;
    };

    auto* tw_re = static_cast<float*>(carve(static_cast<size_t>(half_fft) * sizeof(float)));
    auto* tw_im = static_cast<float*>(carve(static_cast<size_t>(half_fft) * sizeof(float)));
    for (int64_t k = 0; k < half_fft; ++k) {
        const double angle = -2.0 * kPi * static_cast<double>(k) /
                             static_cast<double>(fft_len);
        tw_re[k] = static_cast<float>(std::cos(angle));
        tw_im[k] = static_cast<float>(std::sin(angle));
    }
    ComplexF* chirp = nullptr;
    if (use_bluestein) {
        chirp = static_cast<ComplexF*>(carve(static_cast<size_t>(n_fft) * sizeof(ComplexF)));
        for (int64_t n = 0; n < n_fft; ++n) {
            const double phase = -kPi * static_cast<double>(n) *
                                 static_cast<double>(n) /
                                 static_cast<double>(n_fft);
            chirp[n] = {static_cast<float>(std::cos(phase)),
                        static_cast<float>(std::sin(phase))};
        }
    }
    ComplexF* bfft = nullptr;
    if (use_bluestein) {
        bfft = static_cast<ComplexF*>(carve(static_cast<size_t>(fft_len) * sizeof(ComplexF)));
        for (int64_t i = 0; i < fft_len; ++i) {
            bfft[i] = {0.0f, 0.0f};
        }
        for (int64_t n = 0; n < n_fft; ++n) {
            const ComplexF b{chirp[n].re, -chirp[n].im};
            bfft[n] = b;
            if (n > 0) {
                bfft[fft_len - n] = b;
            }
        }
        fft_radix2(bfft, fft_len, tw_re, tw_im, false);
    }
    auto* window = static_cast<float*>(carve(static_cast<size_t>(n_fft) * sizeof(float)));
    for (int64_t i = 0; i < n_fft; ++i) {
        window[i] = 0.0f;
    }
    const int64_t win_offset = (n_fft - attrs.win_length) / 2;
    for (int64_t i = 0; i < attrs.win_length; ++i) {
        const double phase = 2.0 * kPi * static_cast<double>(i) /
                             static_cast<double>(attrs.win_length);
        window[win_offset + i] =
            static_cast<float>(0.5 - 0.5 * std::cos(phase));
    }
    void* mel_storage = carve(mel_bytes);
    MelPlan mel;
    mel.build(attrs, static_cast<float*>(mel_storage));
    ComplexF* work = static_cast<ComplexF*>(carve(work_bytes));
    auto* raw_log = static_cast<float*>(carve(raw_bytes));
    std::vector<float> local_max(static_cast<size_t>(slots),
                                 -std::numeric_limits<float>::infinity());

    auto sample_at = [&](int64_t p) -> float {
        if (p < pad) {
            if (attrs.reflect_pad && samples > pad) {
                return input[pad - p];
            }
            return 0.0f;
        }
        if (p >= pad + samples) {
            const int64_t j = p - (pad + samples);
            if (attrs.reflect_pad && samples > pad) {
                const int64_t idx = samples - 2 - j;
                return idx >= 0 ? input[idx] : 0.0f;
            }
            return 0.0f;
        }
        return input[p - pad];
    };

    auto process_frame = [&](int64_t frame, int64_t slot) {
        ComplexF* buf = work + slot * fft_len;
        for (int64_t i = 0; i < fft_len; ++i) {
            buf[i] = {0.0f, 0.0f};
        }
        const int64_t start = frame * hop;
        if (use_bluestein) {
            for (int64_t n = 0; n < n_fft; ++n) {
                const float x = sample_at(start + n) * window[n];
                buf[n] = {x * chirp[n].re, x * chirp[n].im};
            }
            fft_radix2(buf, fft_len, tw_re, tw_im, false);
            for (int64_t i = 0; i < fft_len; ++i) {
                const ComplexF a = buf[i];
                const ComplexF b = bfft[i];
                buf[i] = {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
            }
            fft_radix2(buf, fft_len, tw_re, tw_im, true);
            for (int64_t k = 0; k < full_bins; ++k) {
                const ComplexF a = buf[k];
                const ComplexF c = chirp[k];
                buf[k] = {a.re * c.re - a.im * c.im, a.re * c.im + a.im * c.re};
            }
        } else {
            for (int64_t n = 0; n < n_fft; ++n) {
                buf[n] = {sample_at(start + n) * window[n], 0.0f};
            }
            fft_radix2(buf, fft_len, tw_re, tw_im, false);
        }
        // Reuse buf[k].re for the spectrum after FFT.
        for (int64_t k = 0; k < full_bins; ++k) {
            const float p = buf[k].re * buf[k].re + buf[k].im * buf[k].im;
            buf[k].re = attrs.use_power ? p : std::sqrt(p);
            buf[k].im = 0.0f;
        }
        float local = -std::numeric_limits<float>::infinity();
        for (int64_t m = 0; m < mel_bins; ++m) {
            float acc = 0.0f;
            const float* row = mel.weights + m * bins;
            for (int64_t k = mel.start[m]; k < mel.end[m]; ++k) {
                acc += row[k] * buf[k].re;
            }
            acc = std::max(acc, attrs.log_floor);
            const float logv = attrs.log10_scale ? std::log10(acc) : std::log(acc);
            raw_log[m * frames + frame] = logv;
            local = std::max(local, logv);
        }
        local_max[static_cast<size_t>(slot)] =
            std::max(local_max[static_cast<size_t>(slot)], local);
    };

    if (parallel) {
        ctx.cpu.run(0, frames, [&](int64_t frame) {
            process_frame(frame, ctx.cpu.current_thread_id());
        });
    } else {
        for (int64_t frame = 0; frame < frames; ++frame) {
            process_frame(frame, 0);
        }
    }
    float global_max = -std::numeric_limits<float>::infinity();
    for (float v : local_max) {
        global_max = std::max(global_max, v);
    }
    const bool f16 = out.data_type() == DataType::f16;
    float* out32 = f16 ? nullptr : out.ptr<float>();
    half* out16 = f16 ? out.ptr<half>() : nullptr;
    for (int64_t i = 0; i < out_elems; ++i) {
        float v = raw_log[i];
        if (attrs.whisper_normalize) {
            v = std::max(v, global_max - 8.0f);
            v = (v + 4.0f) / 4.0f;
        }
        if (f16) {
            out16[i] = float_to_half(v);
        } else {
            out32[i] = v;
        }
    }
    return Status::ok;
}

}  // namespace nnops::backend::cpu
