# 项目描述

这是一个多后端的算子库，基于现代 C++23 标准，旨在提供高性能、可扩展的计算算子和工具，支持多种硬件后端（CPU、CUDA、Vulkan、Metal、Hexagon 等），以满足不同的模型推理应用场景的需求。

# 项目目录

代码的组织结构如下

```
docs/                    # 算子参考（README.md）、预处理设计（preprocess-plan.md）
skills/                  # 开发/调优技能文档
memory/                  # 项目记忆笔记
include/nnops/
  ├── nnops.hpp          # 聚合头文件
  ├── hexagon.hpp        # Hexagon host helper（可选）
  ├── core/              # DataType / TensorView / TensorLayout / Backend /
  │                      # ComputeContext / Epilogue / Status / QuantParams ...
  ├── ops/               # 每个算子一个头文件（attributes + 自由函数）
  │                      # conv2d.hpp, matmul.hpp, linear.hpp, attention.hpp, ...
  ├── cuda/              # workspace_pool.hpp（CUDA 私有工作区池）
  └── detail/            # SmallVector、SIMD 抽象与 ISel、half/bf16/q4、validate 等
src/
  ├── ops/               # 每个算子的入口：契约校验、prepack、后端分发
  ├── detail/            # CPU 特性检测实现（cpu_features.cpp）
  ├── backend/
  │   ├── common/        # CPU/CUDA 共享的 attention/recurrent 配置、rope plan 等
  │   ├── cpu/           # SIMD 内核（common、simd_kernel、x86_64、aarch64、
  │   │                  # matmul、conv、attention、rnn、media_process）
  │   ├── cuda/          # CUDA 内核（common、matmul、conv、attention、rnn、media_process）
  │   ├── vulkan/        # Vulkan 后端（elementwise/unary，可选）
  │   ├── metal/         # Metal 后端（elementwise/unary，可选）
  │   └── hexagon/       # Hexagon DSP 后端（eltwise，可选）
tests/
  ├── test_<op>.cpp      # 单算子测试 demo（每个文件一个可执行文件）
  ├── bench_<family>.cpp # 基准测试 demo
  ├── reference/         # 多数算子/内核的朴素 CPU 参考实现（测试用）
  ├── common/            # 测试/基准 harness、随机数、比较工具
  ├── extras/            # 测试辅助（pool arena 等）
  └── models/            # 端到端模型测试（ResNet-18/MobileNetV2、Qwen2 LLM demo）
```

# 项目特性

+ 项目的 namespace 为 nnops
+ 算子内部使用模板、`constexpr`、`if constexpr`、`requires` 表达式等现代 C++ 特性来实现高性能和类型安全。
+ 支持多种数据类型（`f32`、`f16`、`bf16`、`s8`、`u8`、`s32`、`s64`、`f8_e4m3`、`f8_e5m2`、`s4`、`u4`，以及 llama.cpp 块格式 q4_0/q4_1/q8_0）；`bf16` 由各后端能力门控（AArch64 CPU 与 CUDA 支持，其余后端返回 `unsupported`）。空间算子使用 NHWC/NDHWC 通道末尾布局，扁平算子使用 Dense 行主序。
+ 支持多种硬件后端，包括 CPU（x86_64/aarch64）、CUDA、Vulkan、Metal 和 Hexagon，并提供统一的接口通过 `ComputeContext::backend` 调用不同后端的实现。
+ 提供丰富的算子集合，覆盖卷积（conv1d/2d/3d、depthwise、transpose、deformable）、GEMM/Linear/MoE、attention 家族（attention/causal_attention/MLA/linear_attention/rope/softmax）、recurrent（rnn/lstm/gru）、norm、element-wise/selection、indexing/movement、reduction、detection/ROI、resize/resize 预处理（image_preprocess/audio_resample/audio_log_mel）等。
+ 算子只提供自由函数调用方式（没有任何算子类/句柄）；Layer/Module/Graph 属于框架层。
+ 提供单元测试和基准测试，确保算子的正确性和性能。
+ 提供详细的文档和示例代码，帮助用户快速上手和集成到自己的项目中。
+ 算子从不分配输出张量；临时缓冲（scratch）通过 `ComputeContext` 使用调用方提供的分配器（CPU `ScratchAllocator` / CUDA `CudaScratchAllocator`）；未安装时 CPU 回退到 64 字节对齐的 new/delete，CUDA 回退到私有 stream-ordered 工作区池（graph capture 需要调用方 arena）。
+ 算子不自己定义线程池，通过外部提供的 `parallel_for` 钩子（`CpuBackend`）实现 CPU 侧的多线程；未安装时串行执行。
+ CPU 路径不依赖第三方库；CUDA/Vulkan/Metal/Hexagon 后端分别依赖对应 SDK 的运行时。内核均为自包含实现（CUDA 不依赖 cuBLAS/cuDNN）。
+ 多数算子在 `tests/reference/` 有朴素 CPU 参考实现（以及部分 naive 回退路径）作为正确性基线；并非每个算子都有独立的参考文件。

# 相关接口

列出部分关键接口

+ `<op>(attrs, out, ins..., ctx)`: 纯函数接口，对算子做一次前向计算并返回 `Status`（失败时不写输出）；cuda 走 `ctx.cuda_stream`，CPU 走 `ctx.cpu`。部分算子使用命名输入结构（如 `attention`、`causal_attention`、`multi_latent_attention`、`linear_attention`、`rope`、`norm`、`moe`、`recurrent`、`non_max_suppression`），并提供对应的 `<op>_descs(inputs)` 生成匹配的描述符包。
+ `<op>_output_desc(attrs, in_descs, out)`: 只读描述符的输出形状推导，不分配、不读数据。
+ `<op>_prepack_weight_desc` / `<op>_prepack_weight`: 可选的两段式权重预打包（卷积、GEMM/Linear、循环层），调用方拥有缓冲区；不支持 packed 形式的 dtype/路线返回 `unsupported`。
+ 后端由 `ComputeContext::backend` 决定（CPU/CUDA/Vulkan/Metal/Hexagon）；临时缓存由 `ComputeContext::scratch`（CPU）与 `ComputeContext::cuda_scratch`（CUDA）提供；CUDA Gather/Scatter 的越界校验由 `cuda_validate_indices` 控制。

# 相关数据结构

+ `TensorView` 类，不持有数据的所有权，但是包含张量数据的描述、数据指针，描述包含 shape（内联，rank ≤ 8 不堆分配）、pitch（行字节跨度，类似 OpenCV cv::Mat::step[0]）、layout、data_type、`QuantParams` 等基本信息。行内元素连续存储；高维 stride 通过 `stride_elems(dim)` 从 pitch 推导；提供 `ptr<T>()` / `ptr<T>(row_id)`、`is_empty()`、`row_stride_elems()`。不再支持显式多维 strides 传入。
+ `ComputeContext`：携带 `backend`、CPU 钩子（`parallel_for` / `parallel_for_threads` / `num_threads` / `thread_id` / `thread_slots`）、`scratch`、`cuda_scratch`、`cuda_stream`、`cuda_validate_indices`，以及 Vulkan/Metal/Hexagon 的后端句柄。

# 参考项目 

在实现项目前需要对下面的项目相关算子的接口与实现有大致的了解：

+ onnxruntime: 如果没有，请询问 onnxruntime 项目的目录
+ TensorRT: 如果没有，请询问 TensorRT 项目的目录
+ ComputeLibrary: 如果没有，请询问 ComputeLibrary 项目的目录
+ OpenCV: 如果没有，请询问 OpenCV 项目的目录。主要参考 OpenCV 的 Universal Intrinsics (modules/core/include/opencv2/core/hal/intrin*.hpp) — 一套跨平台的 SIMD 指令封装，将 SSE/AVX/NEON 等不同 ISA 统一为类型安全的 vector 类型 (v_float32x4, v_float32x8 等)，提供 load/store/arithmetic/comparison/FMA 等通用操作。nnops 的 SIMD 抽象层（include/nnops/detail/simd/）借鉴了 OpenCV 的这一设计模式。

如果不能准确的获取上面的目录，不要开始写代码或者重构项目。额外的，需要确保算子能够很方便的接入 onnxruntime 和 TensorRT 的自定义算子。

# 构建方式

+ 项目使用现代 CMake 构建（CMake ≥ 3.21，C++23）
+ CPU 相关算子必须构建
+ 可选构建 CUDA/Vulkan/Metal/Hexagon 算子（`NNOPS_BUILD_CUDA` / `NNOPS_BUILD_VULKAN` / `NNOPS_BUILD_METAL` / `NNOPS_BUILD_HEXAGON`）
+ CMake 需要明确指定源文件，不使用 glob 等搜索方式（CUDA 头文件依赖检测除外）
+ CMake 的写法尽量现代，规范

# 语言风格

+ 项目使用 C++23 标准，尽量使用现代 C++ 特性

# 额外的

如果你有更好的想法，可以直接询问并确认后实现
