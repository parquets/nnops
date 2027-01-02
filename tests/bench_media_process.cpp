/// @file bench_media_process.cpp
/// @brief CPU throughput benchmarks for image/audio preprocessing.

#include "nnops/ops/audio_preprocess.hpp"
#include "nnops/ops/image_preprocess.hpp"
#include "common/bench_harness.hpp"
#include "pool_arena.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef NNOPS_HAS_CUDA
#include <cuda_runtime.h>
#endif

using namespace nnops;
using namespace nnops::test;

NNOPS_BENCH(image_patch_448)
{
    std::vector<uint8_t> rgb(1024 * 768 * 3, 100);
    const int64_t in_shape[1] = {static_cast<int64_t>(rgb.size())};
    TensorView in(std::span<const int64_t>(in_shape, 1), DataType::u8,
                  rgb.data());
    ImagePreprocessAttributes attrs;
    attrs.format = RawImageFormat::RGB8;
    attrs.width = 1024;
    attrs.height = 768;
    attrs.out_height = 448;
    attrs.out_width = 448;
    attrs.patch_size = 14;
    attrs.temporal_patch_size = 2;
    attrs.temporal_chunks = 1;
    attrs.mean = {0.48145466f, 0.4578275f, 0.40821073f};
    attrs.std = {0.26862954f, 0.26130258f, 0.27577711f};
    TensorDesc desc;
    check_ok(image_preprocess_output_desc(attrs, in.desc(), desc),
             "image_preprocess_output_desc");
    std::vector<float> out(static_cast<size_t>(desc.numel()));
    TensorView out_view(std::span<const int64_t>(desc.dims.data(), desc.rank), DataType::f32, out.data());
    ComputeContext ctx = bench_context();
    /* warm */ check_ok(image_preprocess(attrs, out_view, in, ctx), "image");
    const int iters = 20;
    const double ms = time_ms([&] {
        check_ok(image_preprocess(attrs, out_view, in, ctx), "image");
    }, iters);
    std::printf("  image_patch 1024x768 RGB -> 448x448 P14/T2 f32: %.4f ms (%d iters)\n",
                ms, iters);
}

NNOPS_BENCH(image_tensor_224_letterbox)
{
    std::vector<uint8_t> rgb(1920 * 1080 * 3, 100);
    const int64_t in_shape[1] = {static_cast<int64_t>(rgb.size())};
    TensorView in(std::span<const int64_t>(in_shape, 1), DataType::u8,
                  rgb.data());
    ImagePreprocessAttributes attrs;
    attrs.format = RawImageFormat::RGB8;
    attrs.width = 1920;
    attrs.height = 1080;
    attrs.out_height = 640;
    attrs.out_width = 640;
    attrs.mode = ImagePreprocessMode::Tensor;
    attrs.resize_mode = ImageResizeMode::Letterbox;
    attrs.output_layout = TensorLayout::Dense;
    attrs.pad_value = 114.0f;
    attrs.mean = {0.485f, 0.456f, 0.406f};
    attrs.std = {0.229f, 0.224f, 0.225f};
    TensorDesc desc;
    check_ok(image_preprocess_output_desc(attrs, in.desc(), desc),
             "image_tensor_output_desc");
    std::vector<float> out(static_cast<size_t>(desc.numel()));
    TensorView out_view(std::span<const int64_t>(desc.dims.data(), desc.rank), DataType::f32, out.data());
    ComputeContext ctx = bench_context();
    check_ok(image_preprocess(attrs, out_view, in, ctx), "image_tensor");
    const int iters = 20;
    const double ms = time_ms([&] {
        check_ok(image_preprocess(attrs, out_view, in, ctx), "image_tensor");
    }, iters);
    std::printf("  image_tensor 1920x1080 RGB -> letterbox 640x640 f32: %.4f ms (%d iters)\n",
                ms, iters);
}

NNOPS_BENCH(audio_log_mel_30s)
{
    constexpr int64_t samples = 480000;  // 30 s @ 16 kHz
    std::vector<float> wave(static_cast<size_t>(samples));
    for (int64_t i = 0; i < samples; ++i) {
        wave[static_cast<size_t>(i)] =
            0.25f * std::sin(2.0f * 3.141592653589793f * 440.0f *
                             static_cast<float>(i) / 16000.0f);
    }
    AudioLogMelAttributes attrs;
    attrs.sample_rate = 16000;
    attrs.num_mel_bins = 128;
    attrs.n_fft = 400;
    attrs.win_length = 400;
    attrs.hop_length = 160;
    // Whisper 30 s: 3001 frames before dropping the last frame.
    attrs.drop_last_frame = true;
    const int64_t in_shape[1] = {samples};
    TensorDesc in_desc;
    in_desc.rank = 1;
    in_desc.dims = {samples};
    in_desc.dtype = DataType::f32;
    TensorDesc out_desc;
    check_ok(audio_log_mel_output_desc(attrs, in_desc, out_desc),
             "audio_log_mel_output_desc");
    std::printf("  audio_log_mel frames=%lld\n", (long long)out_desc.dims[2]);
    std::vector<float> out(static_cast<size_t>(out_desc.numel()));
    TensorView in(std::span<const int64_t>(in_shape, 1), DataType::f32,
                  wave.data());
    TensorView out_view(std::span<const int64_t>(out_desc.dims.data(), out_desc.rank), DataType::f32, out.data());
    ComputeContext ctx = bench_context();
    check_ok(audio_log_mel(attrs, out_view, in, ctx), "audio_log_mel");
    const int iters = 3;
    const double ms = time_ms([&] {
        check_ok(audio_log_mel(attrs, out_view, in, ctx), "audio_log_mel");
    }, iters);
    std::printf("  audio_log_mel 30s 16k n_fft=400 mel=128: %.4f ms (%d iters)\n",
                ms, iters);
}

#ifdef NNOPS_HAS_CUDA
namespace {
double cuda_bench_ms(const std::function<void()>& fn, int iters)
{
    fn();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    cudaDeviceSynchronize();
    const auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}
}  // namespace

NNOPS_BENCH(cuda_image_patch_448)
{
    std::vector<uint8_t> rgb(1024 * 768 * 3, 100);
    void* d_in = nullptr;
    void* d_out = nullptr;
    const int64_t in_shape[1] = {static_cast<int64_t>(rgb.size())};
    ImagePreprocessAttributes attrs;
    attrs.format = RawImageFormat::RGB8;
    attrs.width = 1024;
    attrs.height = 768;
    attrs.out_height = 448;
    attrs.out_width = 448;
    attrs.patch_size = 14;
    attrs.temporal_patch_size = 2;
    attrs.temporal_chunks = 1;
    attrs.mean = {0.48145466f, 0.4578275f, 0.40821073f};
    attrs.std = {0.26862954f, 0.26130258f, 0.27577711f};
    TensorDesc in_desc;
    in_desc.rank = 1;
    in_desc.dims = {static_cast<int64_t>(rgb.size())};
    in_desc.dtype = DataType::u8;
    TensorDesc out_desc;
    check_ok(image_preprocess_output_desc(attrs, in_desc, out_desc),
             "cuda image desc");
    const size_t out_bytes = static_cast<size_t>(out_desc.numel()) * sizeof(float);
    cudaMalloc(&d_in, rgb.size());
    cudaMalloc(&d_out, out_bytes);
    cudaMemcpy(d_in, rgb.data(), rgb.size(), cudaMemcpyHostToDevice);
    TensorView in(std::span<const int64_t>(in_shape, 1), DataType::u8, d_in);
    TensorView out(std::span<const int64_t>(out_desc.dims.data(), out_desc.rank),
                   DataType::f32, d_out);
    ComputeContext ctx;
    ctx.backend = Backend::CUDA;
    check_ok(image_preprocess(attrs, out, in, ctx), "cuda image");
    const double ms = cuda_bench_ms([&] {
        check_ok(image_preprocess(attrs, out, in, ctx), "cuda image");
    }, 50);
    std::printf("  cuda image_patch 1024x768 RGB -> 448x448 f32: %.4f ms (50 iters)\n", ms);
    cudaFree(d_in);
    cudaFree(d_out);
}

NNOPS_BENCH(cuda_audio_log_mel_30s)
{
    constexpr int64_t samples = 480000;
    std::vector<float> wave(static_cast<size_t>(samples));
    for (int64_t i = 0; i < samples; ++i) {
        wave[static_cast<size_t>(i)] =
            0.25f * std::sin(2.0f * 3.141592653589793f * 440.0f *
                             static_cast<float>(i) / 16000.0f);
    }
    AudioLogMelAttributes attrs;
    attrs.sample_rate = 16000;
    attrs.num_mel_bins = 128;
    attrs.n_fft = 400;
    attrs.win_length = 400;
    attrs.hop_length = 160;
    attrs.drop_last_frame = true;
    TensorDesc in_desc;
    in_desc.rank = 1;
    in_desc.dims = {samples};
    in_desc.dtype = DataType::f32;
    TensorDesc out_desc;
    check_ok(audio_log_mel_output_desc(attrs, in_desc, out_desc),
             "cuda audio desc");
    float* d_in = nullptr;
    float* d_out = nullptr;
    cudaMalloc(&d_in, wave.size() * sizeof(float));
    cudaMalloc(&d_out, static_cast<size_t>(out_desc.numel()) * sizeof(float));
    cudaMemcpy(d_in, wave.data(), wave.size() * sizeof(float), cudaMemcpyHostToDevice);
    const int64_t in_shape[1] = {samples};
    TensorView in(std::span<const int64_t>(in_shape, 1), DataType::f32, d_in);
    TensorView out(std::span<const int64_t>(out_desc.dims.data(), out_desc.rank),
                   DataType::f32, d_out);
    ComputeContext ctx;
    ctx.backend = Backend::CUDA;
    check_ok(audio_log_mel(attrs, out, in, ctx), "cuda audio");
    const double ms = cuda_bench_ms([&] {
        check_ok(audio_log_mel(attrs, out, in, ctx), "cuda audio");
    }, 10);
    std::printf("  cuda audio_log_mel 30s 16k n_fft=400 mel=128: %.4f ms (10 iters)\n", ms);
    cudaFree(d_in);
    cudaFree(d_out);
}
#endif
