#pragma once
/// @file audio_preprocess.hpp
/// @brief Raw PCM resampling and log-mel spectrogram preprocessing.
///
/// audio_resample: raw interleaved PCM (u8 byte buffer) -> mono f32 samples at
/// the target rate, with optional truncation/zero padding.
/// audio_log_mel: mono f32 samples -> Whisper/Qwen2-Audio style
/// [1, num_mel_bins, frames] log-mel features.

#include "nnops/core/compute_context.hpp"
#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"

#include <cstdint>
#include <span>

namespace nnops {

enum class PcmFormat : uint8_t {
    f32 = 0,
    f16 = 1,
    s16 = 2,
    s32 = 3,
};

struct AudioResampleAttributes {
    PcmFormat format = PcmFormat::f32;
    int64_t frames = 0;  ///< input sample frames (not bytes)
    int64_t channels = 1;
    int64_t sample_rate = 16000;
    int64_t target_sample_rate = 16000;
    int64_t max_samples = 0;  ///< 0 = no truncation/padding
    bool pad_to_max_samples = false;
};

/// Output desc: f32 [samples_out] (mono).
Status audio_resample_output_desc(const AudioResampleAttributes& attrs,
                                  const TensorDesc& input, TensorDesc& out);

Status audio_resample(const AudioResampleAttributes& attrs, TensorView& out,
                      TensorView input, const ComputeContext& ctx = {});

struct AudioLogMelAttributes {
    int64_t sample_rate = 16000;
    int64_t num_mel_bins = 128;
    int64_t n_fft = 400;
    int64_t win_length = 400;
    int64_t hop_length = 160;
    double mel_min_hz = 0.0;
    double mel_max_hz = 8000.0;
    bool slaney_mel = true;
    bool slaney_norm = true;
    bool use_power = true;
    bool log10_scale = true;
    float log_floor = 1e-10f;
    bool whisper_normalize = true;
    bool center = true;
    bool reflect_pad = true;
    bool drop_last_frame = false;
    DataType output_dtype = DataType::f32;  ///< f32 / f16
};

/// STFT frame count for `samples` input samples under attrs; 0 when too short.
int64_t audio_log_mel_frame_count(const AudioLogMelAttributes& attrs,
                                  int64_t samples) noexcept;

/// Output desc: [1, num_mel_bins, frames].
Status audio_log_mel_output_desc(const AudioLogMelAttributes& attrs,
                                 const TensorDesc& input, TensorDesc& out);

Status audio_log_mel(const AudioLogMelAttributes& attrs, TensorView& out,
                     TensorView input, const ComputeContext& ctx = {});

}  // namespace nnops
