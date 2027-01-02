# nnops 预处理（preprocess）能力规划与设计

目标：把图像/视频和音频预处理的计算 kernel 下沉到 nnops，CPU 侧使用统一
SIMD 抽象并支持 CUDA 后端；nninfer 只保留媒体语义编排、会话状态和模型执行。
这样预处理能力可以被 nninfer、ONNX 自定义算子或其他调用方复用，而不是在
nninfer 的 `src/media/` 里维护一份独立的标量实现。

## 1. 现状与问题

| 模块 | 当前实现 | 问题 |
|---|---|---|
| `nninfer::MediaProcessor` | 标量逐像素 bilinear + format switch，`double` 计算；每个输出像素重复解码；patchify 逐元素分支写 f32/f16 | 4 次像素读取/输出像素；中间 resized 图像是 `vector<vector<float>>`；patchify 内层每元素判断 dtype；仅 CPU |
| `nninfer::AudioProcessor` | 标量 PCM 解码/重采样；naive DFT；dense mel 点积；全 host | 30 s 16 kHz/400 FFT/128 mel/3000 帧约 2.4 亿次 DFT 标量 MAC；dense mel 额外约 7700 万次乘加；仅 CPU |
| 媒体后端衔接 | 预处理输出在 host，`VisionEncoder` 对 CUDA 模型先 host stage 再上传 | 大模型图像/音频在端侧产生额外 H2D/D2H 以及 host 峰值内存 |

nnops 已有可复用的基础：

- CPU SIMD 抽象 `include/nnops/detail/simd/` 和运行时 feature dispatch；
- `ComputeContext` 的 `Backend`、CPU `ScratchAllocator`、CUDA
  `CudaScratchAllocator`/stream、`parallel_for`；
- CUDA workspace 机制（`src/backend/cuda/common/workspace.hpp`）；
- 现有 `resize` 算子已实现 NHWC f32/f16 的 CPU SIMD 与 CUDA kernel
  （bf16 在 aarch64 CPU 与 CUDA 路径上随 fp 路线一并支持），
  但其输入是已解码的浮点 NHWC 张量，不能直接处理 raw RGB/NV12/PCM。

因此 preprocess 应作为 nnops 的独立算子族，而不是继续在 nninfer 中写循环。

## 2. 职责边界

### nnops 负责

- raw 像素/PCM 解码、resize、normalize、patchify、STFT、mel、log 归一化等
  纯数值计算；
- `*_output_desc` 形状推导、descriptor 级校验、属性合法性检查；
- CPU SIMD 实现、CUDA kernel 实现，其他后端返回 `unsupported`；
- 通过 `ComputeContext` 使用调用方的并行、scratch、stream，不持有全局线程池
  或私有内存池（CUDA workspace 使用 nnops 既有约定）。

### nninfer 负责

- `smart_resize` 几何决策、`ImageGrid`/token 数/`MediaSpan` 计算；
- `RawImage`/`RawAudio` 输入校验、原始格式的公开类型；
- 把原始缓冲区包装成 `u8` TensorView、为输出分配 `Tensor`（host 或 device）；
- 选择 CPU/CUDA 后端并传入 `ComputeContext`；
- Vision/Audio encoder 的模型执行、Projector、embedding override、M-RoPE、
  MultimodalSession 等模型语义；
- 保持现有 `MediaProcessor`/`AudioProcessor`/`MultimodalSession` 公共 API
  兼容（只新增可选 backend/device 选项）。

预处理算子不进入 `Graph` IR，也不需要注册 `Layer`/protobuf；如果未来需要从
ONNX 自定义算子构图，再由 nninfer 增加薄 Layer 转调同一组 nnops 函数。

## 3. 公共 API 设计

新增两个头文件（并加入 `include/nnops/nnops.hpp`）：

- `include/nnops/ops/image_preprocess.hpp`
- `include/nnops/ops/audio_preprocess.hpp`

通用约定：

- 原始字节输入统一为 `u8`、Dense、一维 `[bytes]` 的 `TensorView`（实现只
  要求 rank ≥ 1 且 `numel()` 足够）；实际 payload 的长度由 attributes 中的
  几何信息计算并校验；
- `output_dtype` 仅允许 `f32`/`f16`（`audio_resample` 固定输出 f32），由
  `*_output_desc` 写入输出描述符；
- patch/音频输出为 Dense 行主序；图像 Tensor 模式支持 `Dense`（NCHW）与
  `NHWC` 输出（由 `output_layout` 选择）；不做 in-place；
- 无属性 prepack；临时数据使用 `ComputeContext` 的 CPU scratch（`ctx.allocate`）
  与 CUDA scratch（`workspace_alloc`：调用方 `CudaScratchAllocator` 或私有
  stream-ordered pool）；
- 错误语义：属性/输入长度/输出描述符非法返回 `invalid_argument`；输入 dtype
  或 layout 不支持（非 `u8` Dense，或 log-mel 的非 f32 输入）返回
  `unsupported`；scratch/workspace 分配失败返回 `out_of_memory`；CUDA
  launch/runtime 错误经 `cuda_error_status` 分类返回（多数为
  `device_error`，另有 `invalid_argument`/`unsupported`/`not_initialized`/
  `out_of_memory`），`internal` 只保留给库自身不变量失败；
- 不依赖 `NNOPS_ARCH_X86_64`/`NNOPS_ARCH_AARCH64` 之类的平台存在性宏；
  SIMD 使用 nnops 的 `simd` 抽象，CUDA 走 `NNOPS_HAS_CUDA`/`NNOPS_DECLARE_CUDA`。

### 3.1 图像/视频预处理：`image_preprocess`

推荐先提供一个融合算子：raw 帧缓冲区 → resize → normalize → temporal
patchify，输出 ONNX/Qwen2-VL 视觉塔可直接消费的 patches。融合的收益是单次
调用、单次调度（CUDA 单次 launch）、无中间图像内存，且 CUDA 输出可直接留在
device 上。

```cpp
namespace nnops {

enum class RawImageFormat : uint8_t {
    RGB8 = 0,       // interleaved R,G,B
    RGBA8 = 1,      // interleaved R,G,B,A
    GRAY8 = 2,      // 单通道，复制到 RGB 三通道
    NV12 = 3,       // Y plane + interleaved UV plane
    YUV420P = 4,    // Y + U + V 三个平面
    GRAY_ALPHA8 = 5, // interleaved gray/alpha bytes
};

enum class ImagePreprocessMode : uint8_t {
    PatchTensor = 0,  ///< VLM patches [num_patches, 3*T*P*P]
    Tensor = 1,       ///< classification/detection tensor [1,C,H,W] / [1,H,W,C]
};

enum class ImageResizeMode : uint8_t {
    Stretch = 0,
    Letterbox = 1,
    CenterCrop = 2,
};

struct ImagePreprocessAttributes {
    RawImageFormat format = RawImageFormat::RGBA8;

    // 单帧几何；YUV 的 row_stride 是 Y plane 行跨度，UV 沿用同一 stride。
    int64_t width = 0;
    int64_t height = 0;
    int64_t row_stride = 0;       // 0 = tight packed

    // 视频帧：缓冲区含 frame_count 帧，相邻帧间隔 frame_stride_bytes。
    int64_t frame_count = 1;
    int64_t frame_stride_bytes = 0;  // 0 = 按单帧实际字节数连续排列

    // nninfer 的 smart_resize 结果（必须能被 patch_size 整除）
    int64_t out_height = 0;
    int64_t out_width = 0;
    int64_t patch_size = 0;
    int64_t temporal_patch_size = 1;
    int64_t temporal_chunks = 0;     // nninfer 计算：ceil(frame_count / temporal_patch_size)

    std::array<float, 3> mean = {0.0f, 0.0f, 0.0f};
    std::array<float, 3> std = {1.0f, 1.0f, 1.0f};
    /// Tensor 模式输出通道数：1 luma / 2 luma+alpha / 3 RGB / 4 RGBA；
    /// Patch 模式必须为 3。
    int64_t output_channels = 3;
    float alpha_mean = 0.0f;             ///< 第 4 通道（alpha）归一化
    float alpha_std = 1.0f;
    DataType output_dtype = DataType::f32;  // f32 / f16

    // ---- Tensor mode（传统分类/检测预处理）----
    ImagePreprocessMode mode = ImagePreprocessMode::PatchTensor;
    /// 复用 nnops TensorLayout：Dense = NCHW [1,C,H,W]，
    /// NHWC = [1,H,W,C]。
    TensorLayout output_layout = TensorLayout::Dense;
    ImageResizeMode resize_mode = ImageResizeMode::Stretch;
    float pad_value = 0.0f;              ///< letterbox 原始像素填充值 0..255
    float center_crop_fraction = 1.0f;   ///< Resize(256)+CenterCrop(224): 0.875
    bool swap_rb = false;
};

struct ImageLetterboxGeometry { int64_t resized_width, resized_height, pad_left, pad_top; };
struct ImageCenterCropGeometry  { int64_t x, y, width, height; };
ImageLetterboxGeometry image_letterbox_geometry(const ImagePreprocessAttributes&) noexcept;
ImageCenterCropGeometry image_center_crop_geometry(const ImagePreprocessAttributes&) noexcept;

/// 输出：[temporal_chunks * (out_h/P) * (out_w/P),
///        3 * temporal_patch_size * P * P]
/// （Tensor 模式为输出 desc，见下）
/// 同时校验输入 u8 字节数是否覆盖所有帧。
Status image_preprocess_output_desc(const ImagePreprocessAttributes& attrs,
                                    const TensorDesc& input,
                                    TensorDesc& out);

Status image_preprocess(const ImagePreprocessAttributes& attrs,
                        TensorView& out, TensorView input,
                        const ComputeContext& ctx = {});

}  // namespace nnops
```

语义与现有 `MediaProcessor` 对齐，并作为数值契约：

1. 坐标映射（half-pixel）：
   `src = (dst + 0.5) * (in_size / out_size) - 0.5`；floor 得到两个 tap，
   tap 索引各自 clamp 到边界，权重取未 clamp 的小数部分；
2. 源帧选择：对 `temporal_chunks` 中第 `tc` 块的 `tt` 槽，
   `frame = min(tc * T + tt, frame_count - 1)`（与 `MediaProcessor` 当前
   视频末帧补齐一致）；
3. 像素解码公式保持现有实现（RGB/RGBA/GRAY/GRAY_ALPHA 直接取通道；
   NV12/YUV420P 按 `R=Y+1.402(V-128)` 等公式并 clamp 到 [0,255]）；
4. 归一化：`(pixel/255 - mean[c]) / std[c]`；输出 f16 时在最后一次 store
   转换；
5. 输出 patch 顺序：外层次序 `(tc, gy, gx)`，patch 内列顺序
   `[c][tt][py][px]`；
6. `output_desc` 依赖 `input.numel()` 校验字节长度：按格式计算 `frame_bytes`
   和总需求，允许输入缓冲区比需求大；长度不足返回 `invalid_argument`。
   `row_stride` 是不小于 packed 行宽的行跨度，`frame_stride_bytes` 不小于
   单帧字节数。
7. Tensor 模式的输出 desc：`Dense` 为 `[1,C,H,W]`、`NHWC` 为 `[1,H,W,C]`，
   `C = output_channels`（1..4）；`PatchTensor` 模式要求
   `output_channels == 3`、`resize_mode == Stretch`、`output_layout == Dense`、
   `swap_rb == false`。

说明：现有 `resize` 仍保留给已解码的 NHWC f32/f16 张量（bf16 在支持它的
后端上随 fp 路线），本算子用于 raw 媒体前端。`image_decode`/`patchify` 拆分
仍是可选的后续重构。

#### Tensor 模式（传统图像分类 / 检测预处理）

`mode = Tensor` 提供 `color convert -> resize -> padding -> normalize`：

- 输入 raw 图像（RGB8/RGBA8/GRAY8/GRAY_ALPHA8/NV12/YUV420P），
  `frame_count == 1`；
- 颜色转换：NV12/YUV420P 按 BT.601 公式转 RGB；`swap_rb` 输出 BGR 或把
  BGR 源换回 RGB；
- resize 策略：
  - `Stretch`：整图 resize 到 `out_height × out_width`；
  - `Letterbox`：等比缩放并居中 pad，`pad_value` 以原始像素值填充后参与
    同一归一化；`image_letterbox_geometry()` 返回 `resized/pad`；
  - `CenterCrop`：按输出宽高比居中裁剪源图的 `center_crop_fraction`
    （默认 1.0；Resize(256)+CenterCrop(224) 用 0.875），再 resize；
    `image_center_crop_geometry()` 返回裁剪框；
- normalize：`(pixel/255 - mean[c]) / std[c]`（letterbox pad 同样处理）；
- 输出通道数支持 1/2/3/4：
  - 1 = luma（GRAY/GRAY_ALPHA 源直接用灰度，彩色源按 Rec.601 luma）；
  - 2 = luma + alpha；
  - 3 = RGB（支持 `swap_rb`）；
  - 4 = RGBA（`alpha_mean/alpha_std` 归一化第 4 通道）；
  - 输入新增 `GRAY_ALPHA8`；`row_stride` 支持带 padding 的行（NV12/YUV
    的 Y/UV 行跨度沿用 `row_stride`）；
- 输出布局复用现有 `TensorLayout`：`Dense` = NCHW `[1,C,H,W]`，
  `NHWC` = `[1,H,W,C]`，dtype 为 f32/f16；
- nninfer 对应入口：`MediaProcessor::process_image_tensor()` +
  `ImageTensorOptions`；`image_tensor_options_for_input(TensorInfo)` 从
  ONNX/Model 输入元数据自动推导 layout/dtype/通道/静态尺寸，batch 不做限制。

### 3.2 音频预处理：拆成 PCM 重采样与 log-mel 两个算子

音频前端拆成两步更容易复用（流式/实时只重采样、已有单声道波形直接算 mel、
不同模型共享同一 log-mel），同时避免一个超大 attributes 结构：

#### `audio_resample`

```cpp
enum class PcmFormat : uint8_t {
    f32 = 0,
    f16 = 1,
    s16 = 2,
    s32 = 3,
};

struct AudioResampleAttributes {
    PcmFormat format = PcmFormat::f32;
    int64_t frames = 0;          // 输入采样帧数
    int64_t channels = 1;        // 交织声道数
    int64_t sample_rate = 16000;
    int64_t target_sample_rate = 16000;

    // 0 = 不截断/不补零；>0 时重采样后截断，pad_to_max_samples 为真时补零。
    int64_t max_samples = 0;
    bool pad_to_max_samples = false;
};

/// 输入：u8 [bytes]，raw interleaved PCM
/// 输出：f32 [samples_out]，单声道
/// samples_out 由重采样比例与 max_samples/pad 决定。
Status audio_resample_output_desc(const AudioResampleAttributes& attrs,
                                  const TensorDesc& input, TensorDesc& out);

Status audio_resample(const AudioResampleAttributes& attrs,
                      TensorView& out, TensorView input,
                      const ComputeContext& ctx = {});
```

重采样 Phase 1 沿用线性插值
`out_len = max(1, round(frames * target / src))`，与现有
`AudioProcessor` 一致；Phase 2 如需高质量可加 windowed-sinc/多相滤波器，
作为属性选项，不改变 API。

#### `audio_log_mel`

```cpp
struct AudioLogMelAttributes {
    int64_t sample_rate = 16000;
    int64_t num_mel_bins = 128;
    int64_t n_fft = 400;
    int64_t win_length = 400;
    int64_t hop_length = 160;

    double mel_min_hz = 0.0;
    double mel_max_hz = 8000.0;
    bool slaney_mel = true;       // Slaney vs HTK mel
    bool slaney_norm = true;      // 2 / (right - left)
    bool use_power = true;        // |X|^2 vs |X|
    bool log10_scale = true;      // log10 vs ln
    float log_floor = 1e-10f;
    bool whisper_normalize = true; // clamp(max-8), (x+4)/4
    bool center = true;           // 两侧各 pad n_fft/2
    bool reflect_pad = true;
    bool drop_last_frame = false;
    DataType output_dtype = DataType::f32;  // f32 / f16
};

/// 输入：f32 [samples]，mono
/// 输出：[1, num_mel_bins, frames]
Status audio_log_mel_output_desc(const AudioLogMelAttributes& attrs,
                                 const TensorDesc& input, TensorDesc& out);

Status audio_log_mel(const AudioLogMelAttributes& attrs,
                     TensorView& out, TensorView input,
                     const ComputeContext& ctx = {});
```

帧数/语义与现有 `AudioProcessor` 一致：

- `pad = center ? n_fft/2 : 0`；
  `frames = 1 + (samples + 2*pad - n_fft) / hop_length`（中心 padding 时
  即 `1 + samples / hop_length`，对奇数 n_fft 按整数除法同样成立）；
  `drop_last_frame` 时再减 1，且必须 >=1；
- reflect padding 仅在 `reflect_pad && samples > pad` 时镜像，否则补零；
- 周期 Hann 窗，`win_length < n_fft` 时居中放置；
- `whisper_normalize` 使用整个 clip 的所有 mel/帧的全局最大值：
  `log_mel = max(log_mel, max-8)`，再 `(log_mel + 4) / 4`；
- 所有浮点中间计算用 f32/f64 按实现固定；参考实现为当前标量算法，测试允许
  FFT 带来的合理误差（建议绝对/相对容差 1e-4 量级）。

## 4. 实现方案

### 4.1 文件布局

```text
include/nnops/ops/
    image_preprocess.hpp
    audio_preprocess.hpp
src/ops/
    image_preprocess.cpp        # output_desc / validate / dispatch
    audio_preprocess.cpp        # 两个算子的 dispatch 与校验
src/backend/cpu/media_process/
    image_preprocess.cpp        # resize+normalize+patchify / NCHW-NHWC tensor
    audio_resample.cpp          # PCM 解码/混单声道/线性重采样
    audio_log_mel.cpp           # 窗、混合基/radix-2/Bluestein FFT、稀疏 mel、归一化
src/backend/cuda/media_process/
    image_preprocess.cu         # patch/tensor kernels
    audio_preprocess.cu         # resample kernel + STFT/mel/normalize kernels
tests/
    test_image_preprocess.cpp
    test_audio_preprocess.cpp
    bench_media_process.cpp     # 基准
```

（实现把标量参考写在测试文件内部，没有独立的
`tests/reference/*_preprocess_ref.cpp`。）

- `src/CMakeLists.txt` 显式加入 CPU/CUDA 源文件（沿用当前“禁止 glob”约定）；
- `nnops.hpp` 增加两个 ops 头文件；
- `tests/CMakeLists.txt` 加入两个测试 demo（另含 `bench_media_process`）；测试
  同时覆盖 CPU 和 `NNOPS_BUILD_CUDA` 时的 CUDA 路径。

### 4.2 图像 CPU 实现

已落地为「坐标表 + 可分离 bilinear + 直接写输出」：

1. **resize + normalize**
   - 预计算 `out_w` 和 `out_h` 的 tap 表（`i0/i1/weight/pad`），避免每个像素
     重复 `floor`/clamp；letterbox/center-crop 通过内容区间与 pad 标记统一
     处理；
   - 按输出行处理：对 `y0`/`y1` 两行做水平插值到临时行缓冲，再垂直混合
     （`v_f32x8` SIMD 混合 + 归一化）；scratch 只保留每 worker 的行缓冲；
   - RGB/RGBA/GRAY8/GRAY_ALPHA8/NV12/YUV420P 在行内解码后参与插值；YUV 颜色
     转换目前是标量解码（未来可向量化）；
   - Tensor 模式按 `output_channels` 1..4 生成 luma / luma+alpha / RGB / RGBA，
     `Dense` 输出直接把垂直混合结果写入 NCHW 张量（f32/f16，可选 `swap_rb`），
     `NHWC` 输出交织写出，均不分配整张 planar 临时缓冲；
   - 使用 f32 计算并保留与参考实现的误差测试容差（1e-5）。
2. **patchify（`PatchTensor` 模式）**
   - 每个 temporal chunk 内，相同源帧只重采样一次，复用 planar 缓冲
     `[3, out_h, out_w]`；输出按 `(tc, gy, gx)` 行、`[c][tt][py][px]` 列
     写出，f32 用 SIMD 拷贝、f16 批量转换；
   - scratch 峰值只保留 chunk 内去重后的帧数（最多 `temporal_patch_size`，
     通常 2）的 planar 缓冲，而不是全部视频帧。

内存：输入帧缓冲区由调用方提供；坐标表、行缓冲和 planar 缓冲通过
`ctx.allocate` 用 scratch 管理；不引入全局状态。并行：Tensor 模式按输出行、
patchify 按 patch 行使用 `ctx.cpu.run`（由 `cpu.worker_count()` 切分
scratch 槽），CPU 单线程路径保持连续循环。

### 4.3 图像 CUDA 实现

- `PatchTensor` 模式一个 block 对应一个输出 patch 行（`grid ≤ 65535`），
  写连续 `patch_dim` 元素，写回 coalesced；
- `frame_count == 1`（单图/重复帧）走 single kernel：同一像素只算一次并写
  `temporal_patch_size` 个槽；多帧走通用 kernel，每列按
  `min(tc*T + tt, frame_count-1)` 选帧；
- Tensor 模式线程按像素计算并直接写 NCHW/NHWC 输出，支持 1..4 通道、
  letterbox/center-crop/stretch；
- 输出张量在 device 上分配，kernel 通过 `ctx.cuda_stream` 启动；
  `CudaScratchScope` 安装 scratch context；图像路径不需要 workspace；
- 不支持的格式/布局返回 `unsupported`；attributes 通过 POD 传值。

### 4.4 音频 CPU 实现

1. **PCM 解码 + 重采样**
   - 按格式分支到无内层 switch 的模板循环；s16/s32/f16 解码、多声道混单声道
     线性重采样按输出索引预计算 `i0/i1/frac`，以 cache 大小的块并行
     （`ctx.cpu.run`；工作较小时退化到串行）；
   - 单声道 f32 同采样率直通路径走 `memcpy`；截断/补零后输出连续 f32 张量。
2. **STFT + mel + log**
   - 计算一次窗函数和 mel 滤波器的**稀疏行**（每个 mel 三角滤波只覆盖
     `[k_begin, k_end)` 少数频点），存入 scratch；
   - FFT：偶数 `n_fft` 用实输入半长打包（`n_fft/2` 复序列）；Power-of-two
     用 iterative radix-2 复 FFT；其他 2^a·5^b 光滑长度（如 `n_fft=400`
     打包为 200）走递归 radix-2/5 混合基 DFT（5 点对称化蝶形）；其余长度
     用 split re/im + 预计算逐级 twiddle 的 Bluestein 补到 2 的幂；
   - `ctx.cpu.run` 按帧并行；每帧：加窗 → FFT → power/magnitude → 稀疏 mel
     点积 → `log_floor`/log → 写入 raw log-mel 输出，并记录局部最大；
   - 归并各线程最大值得全局最大值；`whisper_normalize` 时为真的情况下再做
     一遍并行归一化写回；否则在第一次写回时直接完成；
   - 每线程/每调用的 FFT 和滤波器 scratch 通过 `ctx.allocate` 获取；避免在
     帧循环内分配内存。

复杂度：30 s 16 kHz、n_fft=400、3000 帧从当前 ~2.4 亿标量 DFT MAC 降到
混合基/FFT 蝶形（SIMD/并行），mel 从 7700 万点积降到约 3000 × 128 × 4 ≈
150 万次乘加。

### 4.5 音频 CUDA 实现

- `audio_resample`：一维 grid 覆盖输出采样，线程直接读取/解码交织源样本做
  线性插值；多声道时按样本读 `channels` 个值求平均；截断/补零用输出索引
  判断；
- `audio_log_mel`（当前实现仍为 Phase 1 的 DFT frame kernel）：
  1. **setup kernel/workspace**：在 device workspace 上生成 twiddle
     `(cos,sin)`、窗函数和 dense mel 滤波器 `[mel_bins, bins]`；workspace
     通过 `workspace_alloc` 分配（调用方 `CudaScratchAllocator` 优先，否则
     私有 stream-ordered pool；捕获且无 allocator 时分配失败返回
     `out_of_memory`）；
  2. **frame kernel**：每个 block 处理一帧；把带 reflect padding 的加窗帧与
     twiddle 缓存进 shared memory；每线程计算频点的直接 DFT（按
     `k*n % n_fft` 索引 twiddle），spectrum 放 shared；`__syncthreads` 后
     每个 mel 线程做 dense 点积 + log，写出 raw log-mel，并 block reduce 得到
     该帧最大值写到 workspace `frame_max[frame]`；shared memory 超过 48 KB
     返回 `unsupported`；
  3. **max kernel**：对 `frame_max[frames]` 归约得到全局最大值；
     `whisper_normalize=false` 时跳过；
  4. **normalize kernel**：对输出逐元素做 clamp/scale，写出 f32 或 f16。
- 所有 kernel 使用 `ctx.cuda_stream`；launch 错误经 `cuda_launch_status` →
  `cuda_error_status` 映射为 Status；workspace 走 `workspace_alloc` 的
  graph-capture 约定；`CudaScratchScope` 安装调用方 scratch context。

## 5. nninfer 接入

### 5.1 MediaProcessor / AudioProcessor 变薄

- `MediaProcessor`：
  - 保留 `smart_resize`、`ImageGrid`、tokens、`MediaSpan`、视频帧几何校验；
  - 新增 `ImagePreprocessOptions::backend`（`Backend` 或
    `std::optional<Backend>`，默认 CPU）和 `device_index`；
  - 把单帧/视频帧原始缓冲区包装为 `u8` TensorView（视频帧不连续时先把帧
    连续拷贝到 staging buffer），调用 `image_preprocess`；
  - 输出 `Tensor` 在 CPU 或 CUDA device 上分配（`Tensor::allocate(..., Device)`）；
    `ProcessedVisionInput::pixel_values` 的设备位置由选项决定。
- `AudioProcessor`：
  - 保留输入校验和 `ProcessedAudioInput` 元数据；
  - 调用 `audio_resample` → `audio_log_mel`；CPU 下两个中间/输出 Tensor 在
    host，CUDA 下 raw PCM/中间/输出在 device；
  - `AudioPreprocessOptions` 同样增加 backend/device 选项；
  - `MultimodalSession` 根据 encoder 后端自动选择预处理后端（或使用调用方
    显式指定的 backend），使 `prepare_image`/`prepare_audio` 在 CUDA 会话
    下默认走 GPU 预处理，输出直接留在 device。
- `VisionEncoder`/`AudioEncoder` 的 `materialize_input`：
  - 当输入已经是目标 device、目标 dtype 时直接共享/使用该 device Tensor，
    不再 D2H staging 再 H2D；
  - CPU 输入到 CUDA 模型保持原有上传路径；CUDA 输入到 CPU 模型保持 D2H。

### 5.2 兼容性

- 默认（CPU 预处理）数值/形状与当前 `test_vlm` 保持一致；f32 输出允许现有
  1e-5 容差，f16 输出按量化误差放宽；
- 现有公共 API 只增加可选字段/默认行为不变；
- 不增加 nninfer 侧 kernel；nninfer 不直接 include CUDA 头文件（仅通过
  `Tensor::device()` / `ComputeContext::backend`）。

## 6. 测试与基准计划

### 6.1 nnops 单元测试

- `test_image_preprocess`：
  - CPU reference（标量）vs CPU fast path：RGB8/RGBA8/GRAY8/NV12/YUV420P、
    f32/f16 输出、单图与视频 temporal_chunks、非紧 stride、非默认 mean/std；
  - CUDA vs CPU（`NNOPS_BUILD_CUDA`）：同输入同属性，比较形状和最大误差；
  - 非法属性/截断输入/U8 之外输入/不匹配输出 descriptor 的错误码；
  - shape 推导与当前 `MediaProcessor` 规则一致；
- `test_audio_preprocess`：
  - FFT 与直接标量 DFT 参考在随机/正弦信号上的结果对比（log-mel 容差）；
  - `audio_resample` 对 f32/f16/s16/s32、单/多声道、8k→16k、截断/补零；
  - 与当前 `AudioProcessor` 的 Whisper 窗口/帧数/归一化结果对齐；
  - CUDA vs CPU 在 30 s 和短 clip 上对比；
- 测试文件按 nnops 约定注册到 `tests/CMakeLists.txt`；CUDA 测试在没有 GPU
  时走现有测试 harness 的跳过逻辑。

### 6.2 nninfer 回归

- `test_vlm` 现有 media/audio/m-rope/session 测试全部通过；
- 增加可选 CUDA 预处理路径的 session 测试（如果环境有 CUDA），验证
  `pixel_values`/`input_features` 在 device 上进入 encoder；
- 运行现有完整 ctest 回归。

### 6.3 基准

- 图像：例如 1024×768 RGBA/RGB 输入 → Qwen 14px patch / merge 2 的
  resize+patchify；测 CPU 标量旧实现 vs nnops CPU SIMD vs CUDA；
- 音频：30 s 16 kHz mono → 128 mel、n_fft=400、hop=160（Whisper/Qwen2-Audio
  典型输入）；分别测 decode/resample、log-mel 和总计；
- 指标：单次耗时、峰值 scratch、CPU 多线程扩展；端侧关注 scratch 峰值和
  单次调用分配次数（目标：算子在正确性路径上零额外分配，除 ctx scratch）。

## 7. 分阶段实施

### 实现状态（当前已落地）
- nnops：`image_preprocess`（PatchTensor + Tensor）、`audio_resample`、
  `audio_log_mel` 的 descriptor/CPU/CUDA 实现；backend 实现位于
  `src/backend/cpu/media_process/` 与 `src/backend/cuda/media_process/`；
- CPU 优化：坐标表 + 可分离 bilinear（两行水平重采样缓存）+ `v_f32x8`
  垂直混合 SIMD + planar patchify / SIMD f16 转换，并可按输出行与 patch
  行用 `ctx.cpu.parallel_for` 并行；NCHW Tensor 模式直接把垂直混合结果写进
  输出张量（f32/f16），不再分配/拷贝整张 planar 临时缓冲；音频用实输入半长复 FFT（偶数 `n_fft` 打包
  even/odd 样本），对 2/5 光滑长度（如 `n_fft=400` → 复长度 200 =
  2^3×5^2）走 mixed-radix 2/5 递归 FFT（n=2/n=4 直接基例、5 点 DFT
  用对称化蝶形，减少递归调用/scratch 开销），其他长度
  fallback 到 split re/im + 预计算逐级 twiddle + `v_f32x8` SIMD 蝶形
  Bluestein，配合稀疏 mel 行、按帧并行和两阶段 max 归一化；
  nninfer 预处理接入共享 `ThreadPool` 的 `CpuBackend` hooks；
- CUDA 优化：单帧 patch kernel 每像素只算一次并写多个 temporal 槽；block
  写连续 patch 行；Tensor 模式线程按像素计算并写 NCHW/NHWC；音频 frame
  kernel 把 twiddle 缓存到 shared memory、block 内归约帧 max；
- nninfer：`MediaProcessor`/`AudioProcessor` 已改调 nnops；新增
  `process_image_tensor`；session 按 encoder device 自动选择 CUDA 预处理并
  支持 device 输入直通 encoder。

### Phase 1：CPU 路径与 nninfer 接入（已完成）
1. 新增 nnops `image_preprocess`（descriptor + CPU SIMD + 测试）；
2. 新增 nnops `audio_resample`、`audio_log_mel`（descriptor + CPU FFT/
   稀疏 mel + 测试）；
3. nninfer `MediaProcessor`/`AudioProcessor` 改调 nnops，保持 `test_vlm` 与
   全量 ctest 通过；补基准对比。

### Phase 2：CUDA 路径（已完成）
1. nnops `image_preprocess` CUDA kernel（按 patch 组织 block，输出 device
   patch）；
2. nnops `audio_resample` + `audio_log_mel` CUDA kernel/workspace（含全局
   max 归一化两阶段）；
3. nnops CUDA 单测与 benchmark；nninfer 预处理选项接入 CUDA device 输出，
   优化 encoder 的 device 输入直通。

### Phase 3：扩展（按需求）
- NHWC Tensor 输出、GRAY_ALPHA8、1..4 输出通道与 padded `row_stride` 已
  落地；bf16 输出/输入、`image_decode`/`patchify` 拆分仍待按需实现；
- 音频高质量重采样、流式/chunk 处理、f16 log-mel 输入（`audio_resample`
  已支持 f16 PCM）仍待按需实现；
- 其他像素格式（NV21/BGR/RGBP）或后端（Vulkan/Metal）按需实现。

### 验收标准
- CPU 图像预处理相对当前实现显著加速（目标 >=3x，且 f32 数值误差 <1e-5）；
- CPU 30 s 音频 log-mel 相对当前 naive DFT 显著加速（目标 >=10x）；
- CUDA 路径与 CPU 参考输出在对齐容差内一致，输出可直接被 CUDA 模型消费；
- nnops 单测、nninfer 全量 ctest、VLM/audio 示例全部通过；无全局状态、
  无算子内私有内存分配（workspace 依 nnops 约定）。
