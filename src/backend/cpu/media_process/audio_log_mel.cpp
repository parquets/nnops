/// @file audio_log_mel.cpp
/// @brief CPU STFT + mel + log/Whisper normalization.
///
/// Real-input FFT for even n_fft (pack even/odd samples into a complex FFT of
/// length n_fft/2, then unpack). Complex transforms use an iterative radix-2
/// FFT with precomputed per-stage twiddles and SIMD butterflies for a power of
/// two, a recursive radix-2/5 mixed DFT for other 2^a·5^b lengths (e.g.
/// n_fft=400 packs to 200), and Bluestein padded to the next power of two for
/// arbitrary lengths. Mel filters are stored as one dense row per bin but only
/// each row's [start, end) non-zero span is read. Frames are independent and
/// run over the pool with per-worker scratch.

#include "nnops/ops/audio_preprocess.hpp"

#include "backend/cpu/common/scratch.hpp"
#include "nnops/detail/half.hpp"
#include "nnops/detail/simd/simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace nnops::backend::cpu {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline bool is_pow2(int64_t n) { return n > 0 && (n & (n - 1)) == 0; }

inline int64_t next_pow2(int64_t n)
{
    int64_t p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

/// Iterative radix-2 complex FFT on split re/im arrays. `stage_re/im` hold the
/// twiddles laid out stage by stage (sizes 1, 2, 4, ... n/2, total n-1).
void fft_radix2(float* re, float* im, int64_t n, const float* stage_re,
                const float* stage_im, bool inverse)
{
    for (int64_t i = 1, j = 0; i < n; ++i) {
        int64_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    using namespace nnops::simd;
    const float inv_n = 1.0f / static_cast<float>(n);
    const v_f32x8 vsign = v_set1_f32x8(inverse ? -1.0f : 1.0f);
    int64_t off = 0;
    for (int64_t len = 2; len <= n; len <<= 1) {
        const int64_t half = len >> 1;
        const float* wrp = stage_re + off;
        const float* wip = stage_im + off;
        for (int64_t i = 0; i < n; i += len) {
            const int64_t base_a = i;
            const int64_t base_b = i + half;
            int64_t j = 0;
            if (half >= 8) {
                for (; j + 8 <= half; j += 8) {
                    const v_f32x8 ar = v_load(re + base_a + j);
                    const v_f32x8 ai = v_load(im + base_a + j);
                    const v_f32x8 br = v_load(re + base_b + j);
                    const v_f32x8 bi = v_load(im + base_b + j);
                    const v_f32x8 wr = v_load(wrp + j);
                    const v_f32x8 wi = v_mul(v_load(wip + j), vsign);
                    const v_f32x8 tr = v_sub(v_mul(br, wr), v_mul(bi, wi));
                    const v_f32x8 ti = v_fmadd(br, wi, v_mul(bi, wr));
                    v_store(re + base_a + j, v_add(ar, tr));
                    v_store(im + base_a + j, v_add(ai, ti));
                    v_store(re + base_b + j, v_sub(ar, tr));
                    v_store(im + base_b + j, v_sub(ai, ti));
                }
            }
            for (; j < half; ++j) {
                const float wr = wrp[j];
                const float wi = inverse ? -wip[j] : wip[j];
                const float ar = re[base_a + j];
                const float ai = im[base_a + j];
                const float br = re[base_b + j];
                const float bi = im[base_b + j];
                const float tr = br * wr - bi * wi;
                const float ti = br * wi + bi * wr;
                re[base_a + j] = ar + tr;
                im[base_a + j] = ai + ti;
                re[base_b + j] = ar - tr;
                im[base_b + j] = ai - ti;
            }
        }
        off += half;
    }
    if (inverse) {
        const v_f32x8 vinv = v_set1_f32x8(inv_n);
        int64_t i = 0;
        for (; i + 8 <= n; i += 8) {
            v_store(re + i, v_mul(v_load(re + i), vinv));
            v_store(im + i, v_mul(v_load(im + i), vinv));
        }
        for (; i < n; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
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

inline bool is_smooth_25(int64_t n)
{
    if (n <= 0) {
        return false;
    }
    while (n % 2 == 0) {
        n /= 2;
    }
    while (n % 5 == 0) {
        n /= 5;
    }
    return n == 1;
}

int64_t mixed_root_count(int64_t n)
{
    int64_t total = 0;
    while (n > 1) {
        total += n;
        n /= (n % 5 == 0) ? 5 : 2;
    }
    return total;
}

struct MixedPlan {
    static constexpr int kMaxLevels = 64;
    int levels = 0;
    int64_t n[kMaxLevels] = {};
    int64_t radix[kMaxLevels] = {};
    int64_t m[kMaxLevels] = {};
    int64_t root_off[kMaxLevels] = {};
    const float* root_re = nullptr;
    const float* root_im = nullptr;
};

void build_mixed_plan(int64_t n, MixedPlan& plan, float* root_re, float* root_im)
{
    int64_t off = 0;
    int level = 0;
    while (n > 1 && level < MixedPlan::kMaxLevels) {
        const int64_t r = (n % 5 == 0) ? 5 : 2;
        plan.n[level] = n;
        plan.radix[level] = r;
        plan.m[level] = n / r;
        plan.root_off[level] = off;
        for (int64_t t = 0; t < n; ++t) {
            const double angle = -2.0 * kPi * static_cast<double>(t) /
                                 static_cast<double>(n);
            root_re[off + t] = static_cast<float>(std::cos(angle));
            root_im[off + t] = static_cast<float>(std::sin(angle));
        }
        off += n;
        n /= r;
        ++level;
    }
    plan.levels = level;
    plan.root_re = root_re;
    plan.root_im = root_im;
}

inline void dft5(const float ur[5], const float ui[5], float* out_r,
                 float* out_i, int64_t stride)
{
    constexpr float c1 = 0.30901699437494745f;
    constexpr float s1 = 0.9510565162951535f;
    constexpr float c2 = -0.8090169943749475f;
    constexpr float s2 = 0.5877852522924731f;
    const float x0r = ur[0], x0i = ui[0];
    const float ur1 = ur[1] + ur[4], ui1 = ui[1] + ui[4];
    const float vr2 = ur[2] + ur[3], vi2 = ui[2] + ui[3];
    const float d1r = ur[1] - ur[4], d1i = ui[1] - ui[4];
    const float d2r = ur[2] - ur[3], d2i = ui[2] - ui[3];
    out_r[0] = x0r + ur1 + vr2;
    out_i[0] = x0i + ui1 + vi2;
    const float ar = x0r + c1 * ur1 + c2 * vr2;
    const float ai = x0i + c1 * ui1 + c2 * vi2;
    const float br = s1 * d1r + s2 * d2r;
    const float bi = s1 * d1i + s2 * d2i;
    const float cr = x0r + c2 * ur1 + c1 * vr2;
    const float ci = x0i + c2 * ui1 + c1 * vi2;
    const float dr = s2 * d1r - s1 * d2r;
    const float di = s2 * d1i - s1 * d2i;
    out_r[stride] = ar + bi;
    out_i[stride] = ai - br;
    out_r[4 * stride] = ar - bi;
    out_i[4 * stride] = ai + br;
    out_r[2 * stride] = cr + di;
    out_i[2 * stride] = ci - dr;
    out_r[3 * stride] = cr - di;
    out_i[3 * stride] = ci + dr;
}

void mixed_dft_rec(const float* src_r, const float* src_i, int64_t src_stride,
                   float* dst_r, float* dst_i, const MixedPlan& plan,
                   int depth, int64_t n, float* scratch_r, float* scratch_i)
{
    if (n == 1) {
        dst_r[0] = src_r[0];
        dst_i[0] = src_i[0];
        return;
    }
    if (n == 2) {
        const float x0r = src_r[0];
        const float x0i = src_i[0];
        const float x1r = src_r[src_stride];
        const float x1i = src_i[src_stride];
        dst_r[0] = x0r + x1r;
        dst_i[0] = x0i + x1i;
        dst_r[1] = x0r - x1r;
        dst_i[1] = x0i - x1i;
        return;
    }
    if (n == 4) {
        const int64_t s2 = 2 * src_stride;
        const int64_t s3 = 3 * src_stride;
        const float x0r = src_r[0], x0i = src_i[0];
        const float x1r = src_r[src_stride], x1i = src_i[src_stride];
        const float x2r = src_r[s2], x2i = src_i[s2];
        const float x3r = src_r[s3], x3i = src_i[s3];
        const float ar = x0r + x2r, ai = x0i + x2i;
        const float br = x0r - x2r, bi = x0i - x2i;
        const float cr = x1r + x3r, ci = x1i + x3i;
        const float dr = x1r - x3r, di = x1i - x3i;
        dst_r[0] = ar + cr;
        dst_i[0] = ai + ci;
        dst_r[2] = ar - cr;
        dst_i[2] = ai - ci;
        dst_r[1] = br + di;
        dst_i[1] = bi - dr;
        dst_r[3] = br - di;
        dst_i[3] = bi + dr;
        return;
    }
    const int64_t r = plan.radix[depth];
    const int64_t m = plan.m[depth];
    float* tmp_r = scratch_r;
    float* tmp_i = scratch_i;
    float* sub_r = scratch_r + n;
    float* sub_i = scratch_i + n;
    if (m == 1) {
        for (int64_t n1 = 0; n1 < r; ++n1) {
            tmp_r[n1] = src_r[n1 * src_stride];
            tmp_i[n1] = src_i[n1 * src_stride];
        }
    } else {
        for (int64_t n1 = 0; n1 < r; ++n1) {
            mixed_dft_rec(src_r + n1 * src_stride, src_i + n1 * src_stride,
                          src_stride * r, tmp_r + n1 * m, tmp_i + n1 * m, plan,
                          depth + 1, m, sub_r, sub_i);
        }
    }
    const float* root_r = plan.root_re + plan.root_off[depth];
    const float* root_i = plan.root_im + plan.root_off[depth];
    if (r == 2) {
        for (int64_t k2 = 0; k2 < m; ++k2) {
            const float a0r = tmp_r[k2];
            const float a0i = tmp_i[k2];
            const float y1r = tmp_r[m + k2];
            const float y1i = tmp_i[m + k2];
            const float wr = root_r[k2];
            const float wi = root_i[k2];
            const float u1r = y1r * wr - y1i * wi;
            const float u1i = y1r * wi + y1i * wr;
            dst_r[k2] = a0r + u1r;
            dst_i[k2] = a0i + u1i;
            dst_r[m + k2] = a0r - u1r;
            dst_i[m + k2] = a0i - u1i;
        }
    } else {
        for (int64_t k2 = 0; k2 < m; ++k2) {
            float ur[5], ui[5];
            ur[0] = tmp_r[k2];
            ui[0] = tmp_i[k2];
            for (int64_t n1 = 1; n1 < 5; ++n1) {
                const float yr = tmp_r[n1 * m + k2];
                const float yi = tmp_i[n1 * m + k2];
                const int64_t idx = n1 * k2;
                const float wr = root_r[idx];
                const float wi = root_i[idx];
                ur[n1] = yr * wr - yi * wi;
                ui[n1] = yr * wi + yi * wr;
            }
            dft5(ur, ui, dst_r + k2, dst_i + k2, m);
        }
    }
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

    const bool real_even = (n_fft % 2) == 0;
    const int64_t complex_n = real_even ? n_fft / 2 : n_fft;
    const bool pow2 = is_pow2(complex_n);
    const bool mixed = !pow2 && is_smooth_25(complex_n);
    const bool use_bluestein = !pow2 && !mixed;
    const int64_t fft_len =
        use_bluestein ? next_pow2(2 * complex_n - 1) : complex_n;
    const int64_t full_bins = bins;

    const bool parallel = ctx.cpu.parallel_for != nullptr &&
                          ctx.cpu.thread_slot_count() > 0;
    const int64_t slots = parallel ? ctx.cpu.worker_count() : 1;

    const int64_t tw_entries =
        (pow2 || use_bluestein) && fft_len > 0 ? fft_len - 1 : 0;
    const size_t stage_tw_bytes =
        2 * static_cast<size_t>(tw_entries) * sizeof(float);
    const int64_t mixed_root_total =
        mixed ? mixed_root_count(complex_n) : 0;
    const size_t mixed_root_bytes =
        2 * static_cast<size_t>(mixed_root_total) * sizeof(float);
    const size_t chirp_bytes = use_bluestein
        ? 2 * static_cast<size_t>(complex_n) * sizeof(float) : 0;
    const size_t bfft_bytes = use_bluestein
        ? 2 * static_cast<size_t>(fft_len) * sizeof(float) : 0;
    const size_t rfft_tw_bytes = real_even
        ? 2 * static_cast<size_t>(complex_n) * sizeof(float) : 0;
    const size_t window_bytes = static_cast<size_t>(n_fft) * sizeof(float);
    const size_t mel_bytes =
        (static_cast<size_t>(mel_bins) * 2 * sizeof(int64_t) + 15u) +
        static_cast<size_t>(mel_bins) * static_cast<size_t>(bins) * sizeof(float);
    const int64_t work_slot_floats =
        mixed ? 8 * complex_n : 2 * fft_len;
    const size_t work_bytes = static_cast<size_t>(slots) *
                              static_cast<size_t>(work_slot_floats) * sizeof(float);
    const size_t spec_bytes =
        static_cast<size_t>(slots) * static_cast<size_t>(bins) * sizeof(float);
    const size_t mel_tmp_bytes =
        static_cast<size_t>(slots) * static_cast<size_t>(mel_bins) * sizeof(float);
    const size_t raw_bytes = static_cast<size_t>(out_elems) * sizeof(float);
    const size_t total = stage_tw_bytes + mixed_root_bytes + chirp_bytes +
                         bfft_bytes + rfft_tw_bytes + window_bytes + mel_bytes +
                         work_bytes + spec_bytes + mel_tmp_bytes + raw_bytes + 512;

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

    auto* stage_re = static_cast<float*>(
        carve(static_cast<size_t>(tw_entries) * sizeof(float)));
    auto* stage_im = static_cast<float*>(
        carve(static_cast<size_t>(tw_entries) * sizeof(float)));
    if (tw_entries > 0) {
        int64_t off = 0;
        for (int64_t len = 2; len <= fft_len; len <<= 1) {
            const int64_t half = len >> 1;
            const int64_t step = fft_len / len;
            for (int64_t j = 0; j < half; ++j) {
                const double angle = -2.0 * kPi *
                                     static_cast<double>(j * step) /
                                     static_cast<double>(fft_len);
                stage_re[off + j] = static_cast<float>(std::cos(angle));
                stage_im[off + j] = static_cast<float>(std::sin(angle));
            }
            off += half;
        }
    }
    MixedPlan mixed_plan;
    if (mixed) {
        float* root_re = static_cast<float*>(
            carve(static_cast<size_t>(mixed_root_total) * sizeof(float)));
        float* root_im = static_cast<float*>(
            carve(static_cast<size_t>(mixed_root_total) * sizeof(float)));
        build_mixed_plan(complex_n, mixed_plan, root_re, root_im);
    }
    float* chirp_re = nullptr;
    float* chirp_im = nullptr;
    if (use_bluestein) {
        chirp_re = static_cast<float*>(
            carve(static_cast<size_t>(complex_n) * sizeof(float)));
        chirp_im = static_cast<float*>(
            carve(static_cast<size_t>(complex_n) * sizeof(float)));
        for (int64_t n = 0; n < complex_n; ++n) {
            const double phase = -kPi * static_cast<double>(n) *
                                 static_cast<double>(n) /
                                 static_cast<double>(complex_n);
            chirp_re[n] = static_cast<float>(std::cos(phase));
            chirp_im[n] = static_cast<float>(std::sin(phase));
        }
    }
    float* bfft_re = nullptr;
    float* bfft_im = nullptr;
    if (use_bluestein) {
        bfft_re = static_cast<float*>(
            carve(static_cast<size_t>(fft_len) * sizeof(float)));
        bfft_im = static_cast<float*>(
            carve(static_cast<size_t>(fft_len) * sizeof(float)));
        for (int64_t i = 0; i < fft_len; ++i) {
            bfft_re[i] = 0.0f;
            bfft_im[i] = 0.0f;
        }
        for (int64_t n = 0; n < complex_n; ++n) {
            const float br = chirp_re[n];
            const float bi = -chirp_im[n];
            bfft_re[n] = br;
            bfft_im[n] = bi;
            if (n > 0) {
                bfft_re[fft_len - n] = br;
                bfft_im[fft_len - n] = bi;
            }
        }
        fft_radix2(bfft_re, bfft_im, fft_len, stage_re, stage_im, false);
    }
    float* rfft_tw_re = nullptr;
    float* rfft_tw_im = nullptr;
    if (real_even) {
        rfft_tw_re = static_cast<float*>(
            carve(static_cast<size_t>(complex_n) * sizeof(float)));
        rfft_tw_im = static_cast<float*>(
            carve(static_cast<size_t>(complex_n) * sizeof(float)));
        for (int64_t k = 0; k < complex_n; ++k) {
            const double angle = -kPi * static_cast<double>(k) /
                                 static_cast<double>(complex_n);
            rfft_tw_re[k] = static_cast<float>(std::cos(angle));
            rfft_tw_im[k] = static_cast<float>(std::sin(angle));
        }
    }
    auto* window = static_cast<float*>(
        carve(static_cast<size_t>(n_fft) * sizeof(float)));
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
    auto* work = static_cast<float*>(carve(work_bytes));
    auto* spec_work = static_cast<float*>(carve(spec_bytes));
    auto* mel_tmp_work = static_cast<float*>(carve(mel_tmp_bytes));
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
        const int64_t M = complex_n;
        float* spec = spec_work + slot * bins;
        const int64_t start = frame * hop;
        float* zr = nullptr;
        float* zi = nullptr;

        if (mixed) {
            float* base = work + slot * work_slot_floats;
            float* in_r = base;
            float* in_i = in_r + M;
            float* out_r = in_i + M;
            float* out_i = out_r + M;
            float* scr_r = out_i + M;
            float* scr_i = scr_r + 2 * M;
            if (real_even) {
                for (int64_t k = 0; k < M; ++k) {
                    in_r[k] = sample_at(start + 2 * k) * window[2 * k];
                    in_i[k] = sample_at(start + 2 * k + 1) * window[2 * k + 1];
                }
            } else {
                for (int64_t n = 0; n < n_fft; ++n) {
                    in_r[n] = sample_at(start + n) * window[n];
                    in_i[n] = 0.0f;
                }
            }
            mixed_dft_rec(in_r, in_i, 1, out_r, out_i, mixed_plan, 0, M,
                          scr_r, scr_i);
            zr = out_r;
            zi = out_i;
        } else {
            float* wre = work + slot * work_slot_floats;
            float* wim = wre + fft_len;
            if (use_bluestein) {
                for (int64_t i = 0; i < fft_len; ++i) {
                    wre[i] = 0.0f;
                    wim[i] = 0.0f;
                }
                if (real_even) {
                    for (int64_t k = 0; k < M; ++k) {
                        const float x0 = sample_at(start + 2 * k) * window[2 * k];
                        const float x1 = sample_at(start + 2 * k + 1) * window[2 * k + 1];
                        const float cr = chirp_re[k];
                        const float ci = chirp_im[k];
                        wre[k] = x0 * cr - x1 * ci;
                        wim[k] = x0 * ci + x1 * cr;
                    }
                } else {
                    for (int64_t n = 0; n < n_fft; ++n) {
                        const float x = sample_at(start + n) * window[n];
                        wre[n] = x * chirp_re[n];
                        wim[n] = x * chirp_im[n];
                    }
                }
                fft_radix2(wre, wim, fft_len, stage_re, stage_im, false);
                for (int64_t i = 0; i < fft_len; ++i) {
                    const float ar = wre[i];
                    const float ai = wim[i];
                    const float br = bfft_re[i];
                    const float bi = bfft_im[i];
                    wre[i] = ar * br - ai * bi;
                    wim[i] = ar * bi + ai * br;
                }
                fft_radix2(wre, wim, fft_len, stage_re, stage_im, true);
                const int64_t count = real_even ? M : full_bins;
                for (int64_t k = 0; k < count; ++k) {
                    const float ar = wre[k];
                    const float ai = wim[k];
                    const float cr = chirp_re[k];
                    const float ci = chirp_im[k];
                    wre[k] = ar * cr - ai * ci;
                    wim[k] = ar * ci + ai * cr;
                }
            } else {
                if (real_even) {
                    for (int64_t k = 0; k < M; ++k) {
                        wre[k] = sample_at(start + 2 * k) * window[2 * k];
                        wim[k] = sample_at(start + 2 * k + 1) * window[2 * k + 1];
                    }
                } else {
                    for (int64_t n = 0; n < n_fft; ++n) {
                        wre[n] = sample_at(start + n) * window[n];
                        wim[n] = 0.0f;
                    }
                }
                fft_radix2(wre, wim, fft_len, stage_re, stage_im, false);
            }
            zr = wre;
            zi = wim;
        }

        if (real_even) {
            for (int64_t k = 0; k < M; ++k) {
                const float zkr = zr[k];
                const float zki = zi[k];
                const int64_t mk = (M - k) % M;
                const float zmkr = zr[mk];
                const float zmki = zi[mk];
                const float er = 0.5f * (zkr + zmkr);
                const float ei = 0.5f * (zki - zmki);
                const float d_r = zmkr - zkr;
                const float d_i = -zmki - zki;
                const float orr = -0.5f * d_i;
                const float ori = 0.5f * d_r;
                const float wr = rfft_tw_re[k];
                const float wi = rfft_tw_im[k];
                const float xr = er + wr * orr - wi * ori;
                const float xi = ei + wr * ori + wi * orr;
                const float p = xr * xr + xi * xi;
                spec[k] = attrs.use_power ? p : std::sqrt(p);
            }
            {
                const float edge = zr[0] - zi[0];
                const float p = edge * edge;
                spec[M] = attrs.use_power ? p : std::fabs(edge);
            }
        } else {
            for (int64_t k = 0; k < full_bins; ++k) {
                const float p = zr[k] * zr[k] + zi[k] * zi[k];
                spec[k] = attrs.use_power ? p : std::sqrt(p);
            }
        }
        float* mel_tmp = mel_tmp_work + slot * mel_bins;
        for (int64_t m = 0; m < mel_bins; ++m) {
            float acc = 0.0f;
            const float* row = mel.weights + m * bins;
            for (int64_t k = mel.start[m]; k < mel.end[m]; ++k) {
                acc += row[k] * spec[k];
            }
            mel_tmp[m] = std::max(acc, attrs.log_floor);
        }
        float local = -std::numeric_limits<float>::infinity();
        for (int64_t mm = 0; mm < mel_bins; ++mm) {
            const float logv = attrs.log10_scale
                                   ? std::log10(mel_tmp[mm])
                                   : std::log(mel_tmp[mm]);
            raw_log[frame * mel_bins + mm] = logv;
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
    // raw_log is frame-major [frames, mel_bins]; output is mel-major
    // [mel_bins, frames]. Normalize + transpose in cache-sized tiles.
    constexpr int64_t kTile = 32;
    float tile[kTile * kTile];
    for (int64_t f0 = 0; f0 < frames; f0 += kTile) {
        const int64_t fcount = std::min<int64_t>(kTile, frames - f0);
        for (int64_t m0 = 0; m0 < mel_bins; m0 += kTile) {
            const int64_t mcount = std::min<int64_t>(kTile, mel_bins - m0);
            for (int64_t f = 0; f < fcount; ++f) {
                std::memcpy(tile + f * kTile,
                            raw_log + (f0 + f) * mel_bins + m0,
                            static_cast<size_t>(mcount) * sizeof(float));
            }
            for (int64_t m = 0; m < mcount; ++m) {
                const int64_t out_base = (m0 + m) * frames + f0;
                if (f16) {
                    half* dst = out16 + out_base;
                    for (int64_t f = 0; f < fcount; ++f) {
                        float v = tile[f * kTile + m];
                        if (attrs.whisper_normalize) {
                            v = std::max(v, global_max - 8.0f);
                            v = (v + 4.0f) / 4.0f;
                        }
                        dst[f] = float_to_half(v);
                    }
                } else {
                    float* dst = out32 + out_base;
                    for (int64_t f = 0; f < fcount; ++f) {
                        float v = tile[f * kTile + m];
                        if (attrs.whisper_normalize) {
                            v = std::max(v, global_max - 8.0f);
                            v = (v + 4.0f) / 4.0f;
                        }
                        dst[f] = v;
                    }
                }
            }
        }
    }
    return Status::ok;
}

}  // namespace nnops::backend::cpu
