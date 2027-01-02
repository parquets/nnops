# CUDA Runtime API 接口参考

## 概述

CUDA Runtime API 是 NVIDIA CUDA 平台的核心宿主端（host-side）接口，提供设备管理、内存管理、流控制、图捕获、事件同步等功能。本文档整理所有常用接口及其在 nnops 项目中的实际使用方式。

nnops 的 CUDA 后端依赖的 CUDA 头文件（按 `src/backend/cuda/` + `include/` 中的引用文件计）：
- `<cuda_runtime.h>` — 运行时 API（stream, malloc/free, memcpy, mempool, 等），25 个源/头文件引用
- `<cuda_runtime_api.h>` — 仅宿主侧声明，4 个 `*_host.hpp` 引用：`matmul/matmul_f32_host.hpp`、`matmul_f16_host.hpp`、`matmul_q4_host.hpp`、`attention/linear_attention_wy_host.hpp`
- `<cuda_fp16.h>` — 半精度浮点支持（`__half`, `__half2float`, `__float2half`），14 个文件引用
- `<cuda_bf16.h>` — bfloat16 支持（`__nv_bfloat16`, `__bfloat162float`, `__float2bfloat16`），11 个文件引用

**不依赖** cuBLAS、cuDNN、CUTLASS/CuTe 或任何其他 NVIDIA 库；GEMM/Conv 的 CUDA 内核全部是手写 PTX 与 CUDA（只有基准的 cuBLAS 对比臂 `tests/bench_cuda_matmul.cpp` 包含 `<cublas_v2.h>`）。

---

## 1. 错误处理

### API

```cpp
typedef enum {
    cudaSuccess                    =  0,
    cudaErrorInvalidValue          =  1,
    cudaErrorMemoryAllocation      =  2,
    cudaErrorInitializationError   =  3,
    cudaErrorLaunchFailure         =  4,
    cudaErrorLaunchTimeout         =  6,
    cudaErrorLaunchOutOfResources  =  7,
    cudaErrorInvalidDeviceFunction =  8,
    cudaErrorInvalidConfiguration  =  9,
    cudaErrorInvalidDevice         = 10,
    cudaErrorInvalidMemcpyDirection= 12,
    cudaErrorUnknown               = 30,
    cudaErrorNotReady              = 34,  // event query: not yet complete
    // ... 共 100+ 错误码
} cudaError_t;

const char* cudaGetErrorString(cudaError_t error);   // 错误码 → 可读字符串
const char* cudaGetErrorName(cudaError_t error);      // 错误码 → 枚举名
```

### nnops 实现

旧的 `CUDA_CHECK` 仍是一个 no-op 占位符：

```cpp
// cuda_common.cuh:413
inline void cuda_check(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        // In a real implementation this would log + abort.
        // For now, no-op (project doesn't use exceptions).
        (void)file; (void)line;
    }
}
#define CUDA_CHECK(err) cuda_check(err, __FILE__, __LINE__)
```

它仍残留在 `concat.cu`、`flatten.cu`、`move_common.cuh`、`permute.cu`、`rope.cu`、`slice.cu` 的 `cudaMemcpyAsync`/`cudaStreamSynchronize` 调用上——这些调用同步返回的错误目前会被吞掉，是已知的遗留缺口。

**真正的错误处理走 `Status`。** 算子的 CUDA 入口返回 `Status`，内核启动后用 `cuda_launch_status()` 取 `cudaGetLastError()`，再由 `cuda_error_status()` 映射：

```cpp
// cuda_common.cuh:83
inline Status cuda_launch_status() {
    return cuda_error_status(cudaGetLastError());
}

// common/cuda_status.hpp:20 — cudaError_t → Status
cudaSuccess                                        → Status::ok
cudaErrorMemoryAllocation                          → Status::out_of_memory
cudaErrorInvalidValue / InvalidConfiguration / ... → Status::invalid_argument
cudaErrorNotSupported / InvalidDeviceFunction / LaunchOutOfResources / ... → Status::unsupported
cudaErrorInitializationError / InsufficientDriver / NoDevice / ... → Status::not_initialized
其他（异步故障、launch failure、unknown 等）       → Status::device_error
```

`Status::device_error` 专指“调用合法、库自身不变量未破，但设备/驱动报错”（见 `include/nnops/core/status.hpp`）；`internal` 留给库自身的 bug。66 个含 `<<<` 的源/头文件中有 61 个直接调用 `cuda_launch_status()`；其余 5 个（`matmul_f32_reduce.cu`、`matmul_f16_reduce.cu`、`matmul_narrow.cuh`、`matmul_splitk.cuh`、`quant_activation.cuh`）是被调用方，由启动它们的启动器统一检查。少数直接调用 `cudaMemsetAsync`/`cudaMemcpyAsync`/`cudaStreamSynchronize` 的地方（如 `index_check.cuh`、`non_max_suppression.cu`、`attention.cu` 的 varlen 路径）用 `cuda_error_status(err)` 把返回码转成 `Status`。

**典型用法：**
```cpp
kernel<<<grid, block, shared, stream>>>(...);
return cuda_launch_status();   // cudaGetLastError() → cuda_error_status() → Status
```

**注意：** 内核启动（`kernel<<<...>>>`）不返回 `cudaError_t`，必须用 `cudaGetLastError()`（或这里的 `cuda_launch_status()`）取启动错误；异步执行错误只有在同步（`cudaStreamSynchronize` / 查询 / 设备同步）时才会暴露，nnops 只在确实需要回读的路径上同步并报告（见 §8）。

---

## 2. 流管理 (Stream)

### API

```cpp
typedef struct CUstream_st* cudaStream_t;  // 不透明指针

// 创建/销毁
cudaError_t cudaStreamCreate(cudaStream_t* pStream);              // 默认流（同步）
cudaError_t cudaStreamCreateWithFlags(
    cudaStream_t* pStream, unsigned int flags);
cudaError_t cudaStreamDestroy(cudaStream_t stream);

// flags:
#define cudaStreamDefault    0x0   // 默认流
#define cudaStreamNonBlocking 0x1  // 非阻塞流

// 同步
cudaError_t cudaStreamSynchronize(cudaStream_t stream);  // 阻塞直到 stream 完成
cudaError_t cudaStreamQuery(cudaStream_t stream);        // 非阻塞查询（cudaSuccess/cudaErrorNotReady）

// 等待
cudaError_t cudaStreamWaitEvent(
    cudaStream_t stream, cudaEvent_t event, unsigned int flags);

// 优先级
cudaError_t cudaStreamCreateWithPriority(
    cudaStream_t* pStream, unsigned int flags, int priority);
```

### nnops 使用方式

**外部传入，不自行创建（RNN 双向除外）：** 绝大多数 CUDA 算子从 `ComputeContext::cuda_stream` 获取 stream，由调用者管理生命周期；需要临时设备内存的算子通过同一上下文的 `cuda_scratch` 取分配器，Gather/Scatter 还可以关闭索引校验：

```cpp
struct ComputeContext {
    // ... 其他字段 ...
    CudaScratchAllocator* cuda_scratch = nullptr;  // 可选；CUDA Graph 捕获必需
    void* cuda_stream = nullptr;                   // cudaStream_t，外部传入，不透明指针
    bool cuda_validate_indices = true;             // Gather/Scatter 越界校验（会 host 同步）
    // 另有 cuda_scratch_alignment = 256 与 cuda_allocate()/cuda_deallocate()
};
```

**算子的统一模式：**
```cpp
Status activation_cuda_impl(...) {
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx); // 安装 thread-local ctx
    cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    kernel<<<grid, block, shared, stream>>>(...);
    return cuda_launch_status();
}
```

`CudaScratchScope`（`include/nnops/core/compute_context.hpp:218`）把 `ctx` 安装到 thread-local 槽位，使只拿到裸 stream 的 helper（`DeviceScratch::alloc`、`workspace_alloc`）也能找到 `ComputeContext::cuda_scratch`。唯一会自建 CUDA 资源的是 RNN 双向融合（`rnn/recurrent.cu:829`、`1592`）：按设备惰性创建一条非阻塞辅助 stream 和两个 `cudaEventDisableTiming` event 让两个方向并发；处于捕获状态或安装了 `cuda_scratch` 时退回调用者 stream 串行。

**设计理由：** nnops 不管 stream 生命周期。调用者负责创建/销毁 stream，保证所有算子在同一 stream 上按序执行。这是典型的推理引擎模式（如 onnxruntime、TensorRT）。

**非阻塞流场景：** nnops 不做任何关于 `cudaStreamNonBlocking` 的假设。只要调用者传入正确的 stream，算子本身无状态、无隐式同步（索引校验与少数 host 回读路径除外，见 §8）。

---

## 3. 内存管理 (Memory)

### API

```cpp
// 设备内存分配/释放
cudaError_t cudaMalloc(void** devPtr, size_t size);
cudaError_t cudaFree(void* devPtr);
cudaError_t cudaMemset(void* devPtr, int value, size_t count);              // 同步
cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count,
                             cudaStream_t stream);                           // 异步

// 页锁定主机内存（DMA 加速）
cudaError_t cudaMallocHost(void** ptr, size_t size);            // 页锁定
cudaError_t cudaFreeHost(void* ptr);
cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned int flags);
cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags);

// 统一内存（CUDA 6.0+）
cudaError_t cudaMallocManaged(void** devPtr, size_t size, unsigned int flags);

// 3D 分配（纹理/3D 数组）
cudaError_t cudaMalloc3D(cudaPitchedPtr* pitchedDevPtr, cudaExtent extent);
cudaError_t cudaMallocArray(cudaArray_t* array,
                             const cudaChannelFormatDesc* desc,
                             size_t width, size_t height, unsigned int flags);

// 内存拷贝
cudaError_t cudaMemcpy(void* dst, const void* src,
                        size_t count, cudaMemcpyKind kind);      // 同步
cudaError_t cudaMemcpyAsync(void* dst, const void* src,
                             size_t count, cudaMemcpyKind kind,
                             cudaStream_t stream);               // 异步
cudaError_t cudaMemcpy2D(void* dst, size_t dpitch,
                          const void* src, size_t spitch,
                          size_t width, size_t height,
                          cudaMemcpyKind kind);                  // 同步 2D
cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch,
                                const void* src, size_t spitch,
                                size_t width, size_t height,
                                cudaMemcpyKind kind,
                                cudaStream_t stream);            // 异步 2D

// cudaMemcpyKind:
enum cudaMemcpyKind {
    cudaMemcpyHostToHost     = 0,
    cudaMemcpyHostToDevice   = 1,
    cudaMemcpyDeviceToHost   = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault         = 4   // CUDA 6.0+: 从指针自动推断方向
};

// Pinned memory 的异步拷贝可以不指定 stream
```

### nnops 使用方式

**原则：算子不申请持久设备内存；临时设备缓冲统一走 `common/workspace.hpp`。** `DeviceScratch`（可移动的 RAII 单缓冲）与 `workspace_alloc()`/`workspace_free()` 的分配顺序：

1. `ComputeContext::cuda_scratch` 非空时，调用 `CudaScratchAllocator::allocate(bytes, stream)`（调用者拥有的持久 arena，图捕获安全）；
2. 否则若 stream 正在捕获，分配直接失败（返回 false / 空指针），不记录 graph memory node；
3. 否则优先从按设备缓存的私有 mempool 用 `cudaMallocFromPoolAsync` 分配（release threshold 默认 128 MiB，避免 WDDM 上每次释放都把页还给 OS），用 `cudaFreeAsync` 释放；
4. 回退 `cudaMallocAsync`/`cudaMalloc`，释放用 `cudaFreeAsync`/`cudaFree`。

私有 pool 的阈值由 `nnops::cuda::set_workspace_pool_release_threshold(bytes)`（`include/nnops/cuda/workspace_pool.hpp`）控制，`trim_workspace_pool()` 归还空闲页。

使用临时缓冲的路径（`src/backend/cuda/` 下 30+ 文件）：

| 路径 | 临时分配 | 用途 |
|---|---|---|
| MatMul / Linear / Conv / Attention 的 split-K、chunked f16 累加、Q4/w4a16 | `gemm_workspace_alloc`（→ `workspace_alloc`） | partial 累加平面 / f16 累加平面 / 量化行表 / 打包权重 |
| 量化激活、量化逐元素、Norm 量化 / 多 entry epilogue 量化表 | `DeviceScratch` | 每行（per-channel）scale/zp 表的上传与暂存 |
| RoPE | `DeviceScratch` | 旋转表与 per-batch 起始位置表 |
| Embed（量化） | `DeviceScratch` | vocab 的 per-row scale/zp 暂存 |
| NonMaxSuppression | `DeviceScratch` | 候选/输出缓冲与可选标量回读 |
| Gather/Scatter 索引校验 | `DeviceScratch` | 4 字节越界标志（`index_check.cuh`） |
| Conv3D / TransposeConv / DepthwiseTransposeConv / audio_preprocess 等 | `workspace_alloc` | 激活/重排临时平面 |

**生命周期模式：**
```cpp
DeviceScratch d_offsets;
if (!d_offsets.alloc(bytes, stream)) return Status::out_of_memory;
if (!d_offsets.upload(h.data(), bytes, stream)) ...;  // cudaMemcpyAsync(H2D, stream)
kernel<<<grid, block, shared, stream>>>(..., d_offsets.ptr);
// ~DeviceScratch(): 有 caller allocator 时回调 ctx->cuda_deallocate，
// 否则按 stream 排序 cudaFreeAsync / cudaFree
```

**`getWorkspaceSize()` 设计：** 没有公开的 workspace size 查询。临时内存由算子在 `compute()` 内按上述机制取得；`MatMulPlan::workspace_size` 等 plan 字段只是内部 scratch 尺寸，交给 CPU 的 `ScratchPtr` 或 CUDA 的 `DeviceScratch` 使用。调用者要接管分配（尤其是 CUDA Graph 捕获）时安装 `ComputeContext::cuda_scratch` / `scratch`。

---

## 4. 内核启动 (Kernel Launch)

### API

```cpp
// 三重尖括号语法 (host-side)
kernel_name<<<gridDim, blockDim, sharedMemBytes, stream>>>(args...);

// gridDim:  dim3,  {x, y=1, z=1} — 1D/2D/3D 网格
// blockDim: dim3,  {x, y=1, z=1} — 1D/2D/3D 线程块
// sharedMemBytes: size_t, 动态共享内存字节数
// stream: cudaStream_t, 关联的流（0 = 默认流/legacy）

// 配合使用的 API
cudaError_t cudaFuncSetAttribute(const void* func,
                                  cudaFuncAttribute attr, int value);
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr,
                                   const void* func);

// cudaFuncAttributes:
struct cudaFuncAttributes {
    size_t sharedSizeBytes;    // 静态共享内存
    size_t constSizeBytes;
    size_t localSizeBytes;     // 每线程局部内存
    int maxThreadsPerBlock;
    int numRegs;               // 每线程寄存器数
    int ptxVersion;
    int binaryVersion;
};

// For kernel attributes:
enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize,  // 最大动态共享内存
    cudaFuncAttributePreferredSharedMemoryCarveout, // 首选共享/L1 比例
};
```

### nnops 使用方式

```cpp
// 逐元素/归约类算子的典型启动
const int block_size = std::min(static_cast<int>(dim_size), kCudaBlockSize);  // ≤ 256
cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
kernel<<<grid, block_size, shared_bytes, stream>>>(...);
return cuda_launch_status();

// 计算密集型算子按设备属性定 grid/split，并对 >48 KB 动态共享内存做 opt-in
const int sm = detail::device_sm_count();                    // common/device.hpp
if (!detail::device_set_dyn_smem(fn, bytes)) return false;   // cudaFuncSetAttribute
```

**常量定义：**
| 符号 | 值 | 出处 |
|---|---|---|
| `kCudaBlockSize` | 256 | `cuda_common.cuh:33` |
| `kCudaWarpSize` | 32 | `cuda_common.cuh:34` |
| `kCudaSmemBudget` | 48 * 1024 | `cuda_common.cuh:51`（row-resident 路径的共享内存预算） |

**Grid/Block 选择策略：**
- **Flat kernel**（Activation, Eltwise, Unary 的平坦路径）：grid 覆盖元素数（`ceil_div(N, 256)` 或按行），256 线程跨步处理。
- **Row kernel**（Softmax、LayerNorm/RMSNorm、BatchNorm、Reduce 的按行路径）：每个 block 处理一行/一组；长行可把整行留在共享内存（`row_resident_worth`，`cuda_common.cuh:63`）。
- **计算密集型算子**（MatMul、Conv2D/3D、Attention、Pooling、Resize、Depthwise 等）：grid/split 由 plan 与 `common/device.hpp` 的设备属性（SM 数、L2、opt-in 共享内存）决定；大量内核通过 `device_set_dyn_smem()` 申请超过 48 KB 的动态共享内存。
- 含 `<<<` 的 66 个源/头文件中 61 个在启动后用 `cuda_launch_status()` 报告启动错误；其余 5 个（`matmul_f32_reduce.cu`、`matmul_f16_reduce.cu`、`matmul_narrow.cuh`、`matmul_splitk.cuh`、`quant_activation.cuh`）是被调用方，由外层启动器统一检查。

> ⚠️ **已知不一致：** `CUDA_CHECK`（`cuda_common.cuh:413` 的 `cuda_check` / 423 行的宏）仍是 no-op，且仍在 `concat.cu`、`flatten.cu`、`move_common.cuh`、`permute.cu`、`rope.cu`、`slice.cu` 的拷贝/同步调用上使用，这些调用同步返回的错误会被丢弃。`reduce.cu` 已不再分配 offset 表（见其文件头：直接用 view 的 strides 解码分组）。

---

## 5. 设备管理 (Device)

### API

```cpp
// 设备计数与选择
cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaGetDevice(int* device);                        // 当前设备
cudaError_t cudaSetDevice(int device);                         // 切换设备
cudaError_t cudaDeviceGetAttribute(int* value,
                                    cudaDeviceAttr attr,
                                    int device);               // 查询单个属性

// 设备属性
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device);

struct cudaDeviceProp {
    char   name[256];               // GPU 名称（如 "NVIDIA GeForce RTX 4080"）
    size_t totalGlobalMem;          // 总全局内存（bytes）
    size_t sharedMemPerBlock;       // 每 block 共享内存（bytes）
    size_t sharedMemPerBlockOptin;  // opt-in 最大共享内存
    int    regsPerBlock;            // 每 block 32-bit 寄存器数
    int    warpSize;                // 线程束大小（当前全部 = 32）
    int    maxThreadsPerBlock;      // 每 block 最大线程数（当前全部 ≥ 1024）
    int    maxThreadsDim[3];        // 每维最大线程数
    int    maxGridSize[3];          // 每维最大网格数
    int    maxThreadsPerMultiProcessor;
    int    multiProcessorCount;     // SM 数量
    int    clockRate;               // KHz
    int    memoryClockRate;         // KHz
    int    memoryBusWidth;          // bits
    int    totalConstMem;           // 常量内存
    int    major, minor;            // 计算能力 (major.minor)
    int    pciBusID, pciDeviceID;
    int    maxTexture1D;
    int    unifiedAddressing;       // 是否支持统一寻址
    int    computeMode;             // cudaComputeModeDefault/Exclusive/Prohibited/etc
    int    concurrentKernels;       // 是否支持多 kernel 并发
    int    canMapHostMemory;        // 是否支持 host memory mapping
    int    asyncEngineCount;        // DMA engine 数量
    int    deviceOverlap;           // 是否支持 device 和 memory 拷贝重叠
    // ... 更多字段
};

// cudaDeviceAttr 枚举（部分常用）：
cudaDevAttrMaxThreadsPerBlock      // = 1
cudaDevAttrMaxBlockDimX            // = 2
cudaDevAttrMaxGridDimX             // = 5
cudaDevAttrMaxSharedMemoryPerBlock // = 8
cudaDevAttrWarpSize                // = 10
cudaDevAttrMaxRegistersPerBlock    // = 12
cudaDevAttrMultiProcessorCount     // = 16
cudaDevAttrComputeCapabilityMajor  // = 75
cudaDevAttrMaxSharedMemoryPerBlockOptin  // = 97

// 设备间通信（multi-GPU）
cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags);
cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer,
                                     int device, int peerDevice);
```

### nnops 使用方式

**设备选择仍由调用者完成，但运行时会查询并缓存少量设备属性。** `src/backend/cuda/common/device.hpp` 按设备（最多 64 个）缓存：
- `device_sm_count()` / `device_sm_count_or_one()` — `cudaDeviceGetAttribute(cudaDevAttrMultiProcessorCount)`；
- `device_l2_bytes()` — `cudaDevAttrL2CacheSize`（split-K 平面与 L2 上限）；
- `device_max_smem_optin()` / `device_smem_budget(cap=96KB)` — `cudaDevAttrMaxSharedMemoryPerBlockOptin`（失败回退 48 KB）；
- `device_set_dyn_smem(fn, bytes, max_carveout)` — 按 (kernel, device) 缓存 `cudaFuncSetAttribute(MaxDynamicSharedMemorySize / PreferredSharedMemoryCarveout)`，避免 decode 循环每次启动都调 driver；
- `current_device()` — `cudaGetDevice`；`workspace.hpp` 按设备建 pool，`rnn/recurrent.cu` 还会查询 `cudaDevAttrCooperativeLaunch`；`matmul/matmul_epilogue_lut.cu` 也按设备建表。

仍然**不调用** `cudaSetDevice`、`cudaGetDeviceProperties`、`cudaDeviceEnablePeerAccess`——当前设备由调用者设置。

**隐含约束：**
- Grid：x 维用 `unsigned` 计算（部分 kernel 另用 `min(..., 65535)` 截断），GEMM 的 grouped launch 等在启动前检查 y/z 维 `> 65535`（如 `matmul_f32_kernel.cuh:428`）；不再假设所有网格 ≤ 65535。
- Block size 不是固定的：逐元素/归约 kernel 用 `kCudaBlockSize = 256`，GEMM/Attention 等用 128/256/512 线程并配合 `__launch_bounds__(threads, min_blocks)`。
- 动态共享内存可以超过 48 KB：需要的内核经 `device_set_dyn_smem()` 调 `cudaFuncSetAttribute`，上限取设备 opt-in 值；`kCudaSmemBudget = 48 KB` 只是 row-resident 路径的预算。
- CMake 目标：`src/CMakeLists.txt:194` 默认 `CMAKE_CUDA_ARCHITECTURES 80`（Ampere）；本地构建脚本 `scripts/build_cuda_ninja.bat` 传 `-DCMAKE_CUDA_ARCHITECTURES=86`。

**仍留给未来的查询：** `totalGlobalMem`（异构多卡切分）、peer access、按设备并发度自动选 block size。

---

## 6. CUDA Graph（图捕获与重放）

### API

```cpp
// Graph 对象
cudaError_t cudaGraphCreate(cudaGraph_t* pGraph, unsigned int flags);
cudaError_t cudaGraphDestroy(cudaGraph_t graph);

// 实例化
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec,
                                  cudaGraph_t graph,
                                  unsigned int flags);         // launch 后自动释放
cudaError_t cudaGraphInstantiateWithFlags(
    cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
    unsigned long long flags);                                 // 更多控制

// 图执行
cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec,
                             cudaStream_t stream);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec);

// 更新参数（无需重新实例化）
cudaError_t cudaGraphExecUpdate(cudaGraphExec_t graphExec,
                                 cudaGraph_t graph,
                                 cudaGraphNode_t* errorNode,
                                 cudaGraphExecUpdateResult* updateResult_out);

// 捕获
cudaError_t cudaStreamBeginCapture(cudaStream_t stream,
                                    cudaStreamCaptureMode mode);
cudaError_t cudaStreamEndCapture(cudaStream_t stream,
                                  cudaGraph_t* pGraph);
cudaError_t cudaStreamIsCapturing(cudaStream_t stream,
                                   cudaStreamCaptureStatus* pCaptureStatus);

// 调试/导出
cudaError_t cudaGraphDebugDotPrint(cudaGraph_t graph,
                                    const char* path, unsigned int flags);

// 图节点（手动构建，不用 capture）
cudaError_t cudaGraphAddKernelNode(cudaGraphNode_t* pGraphNode,
                                    cudaGraph_t graph,
                                    const cudaGraphNode_t* pDependencies,
                                    size_t numDependencies,
                                    const cudaKernelNodeParams* pNodeParams);
cudaError_t cudaGraphAddMemcpyNode(...);
cudaError_t cudaGraphAddMemsetNode(...);
cudaError_t cudaGraphAddHostNode(...);
cudaError_t cudaGraphAddEmptyNode(...);
cudaError_t cudaGraphAddEventRecordNode(...);
cudaError_t cudaGraphAddEventWaitNode(...);

// 上传/下载（跨进程传输）
cudaError_t cudaGraphUpload(cudaGraph_t graph, cudaStream_t stream);
```

### nnops 图捕获兼容性

nnops 不创建或提交 CUDA Graph（库内不调用 `cudaGraph*`），只在运行时感知捕获状态（`cuda_common.cuh:39` 的 `stream_is_capturing()`、`workspace.hpp:43` 的 `cuda_stream_capturing()`），因此算子可以被调用者捕获进自己的 graph。当前契约：

1. **需要临时设备内存的路径必须提供 `ComputeContext::cuda_scratch` arena。** 凡走 `DeviceScratch` / `workspace_alloc` 的路径（split-K/chunked f16 累加平面、量化激活平面与行表、RoPE 表、NMS 缓冲、Gather/Scatter 校验标志、Q4 打包等），装了 arena 时按 stream 排序分配/释放（不产生 graph memory node，可跨 replay 复用）；没有 arena 时捕获期间的分配直接失败，算子要么返回错误，要么退化到无 scratch 分支（f32/f16 split-K 把 `splits` 置 1、chunked f16 关闭 fold、RNN 双向退回单 stream 串行、`linear_attention` 的 WY 路由关闭）。
2. **host 回读/同步路径在捕获中显式拒绝或降级：**
   - varlen attention（`attention.cu:1194`）、带设备标量可选输入的 NMS（`non_max_suppression.cu:267`）、RoPE Dynamic 缩放（`rope.cu:459`）返回 `Status::unsupported`；
   - Gather/Scatter 默认的索引范围校验（`cuda_validate_indices=true`）会 D2H 并 `cudaStreamSynchronize`；捕获中（或显式关闭时）自动跳过校验与同步，内核把越界索引 clamp 到 `[0, dim-1]`（`index_check.cuh:81`）；
   - `linear_attention` 的 WY 分段 kernel 含一次峰值回读（`linear_attention_wy.cu:937`），捕获中不走该路由（`linear_attention.cu:1335`）。
3. **没有 workspace 查询**：`ComputeContext` 没有 `getWorkspaceSize`，临时内存走 `cuda_scratch` 或私有 pool。
4. **捕获建议**：先安装 `cuda_scratch` arena，再 warmup 一次（触发 pipeline/表初始化与私有 pool 建立），然后 `cudaStreamBeginCapture` / `cudaStreamEndCapture`；调用者在 replay 后自行同步并读取结果。

**捕获行为（无 caller arena 时）：**

| 算子/路径 | 捕获中行为 |
|---|---|
| Activation / Eltwise / Unary（无 per-channel epilogue 量化表） | 不分配设备 scratch，可直接捕获；量化输入/输出、多 entry epilogue 表 staging → 需 arena |
| Softmax / CumSum / Reduce / Pooling / Resize | 不分配设备 scratch，可直接捕获 |
| Norm（无多 entry epilogue 量化表）/ DepthwiseConv2D（fp） | 不需设备 scratch；量化路径或多 entry epilogue 表 staging → 需 arena |
| MatMul / Linear / Conv2D / Conv3D / Attention | 稠密路径可捕获；split-K / chunk 平面 / 量化平面等需 arena，否则退化或失败 |
| Gather / Scatter | 跳过索引校验并 clamp，不 host 同步 |
| NMS（无设备标量可选输入） | 需 arena；带标量阈值时拒绝 |
| RoPE（非 Dynamic） | 表/plan 需 arena；Dynamic 缩放拒绝 |
| RNN / GRU / LSTM | 双向退回单 stream 串行；其他 scratch 需 arena |
| varlen attention / linear_attention WY | 拒绝或跳过该路由 |

---

## 7. 事件 (Event)

### API

```cpp
typedef struct CUevent_st* cudaEvent_t;  // 不透明指针

// 创建/销毁
cudaError_t cudaEventCreate(cudaEvent_t* event);                // 默认
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags);
cudaError_t cudaEventDestroy(cudaEvent_t event);

// flags:
#define cudaEventDefault      0x0
#define cudaEventBlockingSync 0x1  // event 同步使用阻塞而非轮询（减少 CPU 占用）
#define cudaEventDisableTiming 0x2 // 禁止计时（减少开销）
#define cudaEventInterprocess  0x4 // 跨进程共享 event

// 操作
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream);
cudaError_t cudaEventSynchronize(cudaEvent_t event);        // 阻塞等待
cudaError_t cudaEventQuery(cudaEvent_t event);              // cudaSuccess/cudaErrorNotReady
cudaError_t cudaEventElapsedTime(float* ms,
                                  cudaEvent_t start, cudaEvent_t stop);

// 流间依赖
cudaError_t cudaStreamWaitEvent(cudaStream_t stream,
                                 cudaEvent_t event, unsigned int flags);
```

### nnops 使用方式

**除 RNN 双向融合外，nnops 不创建或不使用 Event。** 所有算子间依赖通过共享同一 `cudaStream_t` 实现（FIFO 语义）。

唯一例外是 `rnn/recurrent.cu`（约 800-870、1580-1620 行）：双向 RNN/GRU/LSTM 的 `concurrent` 路径按设备惰性创建一条非阻塞辅助 stream 和两个 `cudaEventDisableTiming` event（`ready`/`done`），把两个方向放到两条 stream 并发，返回前让主 stream 等辅助 stream，并在析构时销毁它们。处于捕获状态或安装了 `cuda_scratch` 时不做这个并发，退回调用者 stream 串行。

**典型调用者场景（不在 nnops 内部）：**
```cpp
// 推理引擎中：测量延迟
cudaEventRecord(start_event, stream);
const Status st = eltwise(attrs, out, a, b, ctx);   // 自由函数 API
cudaEventRecord(stop_event, stream);
cudaEventSynchronize(stop_event);
cudaEventElapsedTime(&ms, start_event, stop_event);

// 流间同步：stream2 等待 stream1 完成
cudaEventRecord(cross_event, stream1);
cudaStreamWaitEvent(stream2, cross_event, 0);
```

---

## 8. 同步 (Synchronization)

### API

```cpp
// 设备级同步（全局屏障）
cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaDeviceReset(void);                            // 销毁所有分配 + 重置设备

// 流级同步
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaStreamQuery(cudaStream_t stream);             // 非阻塞

// Event 级同步
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventQuery(cudaEvent_t event);
```

### nnops 使用方式

**多数 `compute()` 调用异步，不主动同步；少数需要 host 回读的路径会同步。** 例如：
- Gather/Scatter 默认 `cuda_validate_indices=true`：设备端检查越界后拷回标志并 `cudaStreamSynchronize(stream)`（`index_check.cuh:131`），越界返回 `Status::invalid_argument`；关闭该选项或处于捕获中时跳过同步，改为 clamp 索引。
- NonMaxSuppression 带可选设备标量（`max_output_boxes` / `iou_threshold` / `score_threshold`）时读回并同步一次（`non_max_suppression.cu:292`）。
- varlen attention 读回段偏移并同步（`attention.cu:1239`）；RoPE Dynamic 缩放读回首行位置并同步（`rope.cu:469`）；`linear_attention` 的 WY 路由做峰值回读并同步（`linear_attention_wy.cu:937`）。
- 其余 kernel 启动路径不同步；`cudaDeviceSynchronize` 在整个 CUDA 后端未使用。

**调用者负责在需要结果时同步：**

```cpp
// 典型推理流程（自由函数 API）
const Status s1 = eltwise(eattrs, o1, i1a, i1b, ctx);   // 异步
const Status s2 = unary(uattrs, o2, o1, ctx);           // 同一 stream，按序执行

// 需要结果时
cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.cuda_stream));
// 或: cudaDeviceSynchronize();
```

---

## 9. 设备属性查询 (cudaDeviceAttr)

### 常用属性清单

调用模式：
```cpp
int value;
cudaDeviceGetAttribute(&value, cudaDevAttrMaxThreadsPerBlock, device);
```

| 属性 | 类型 | 说明 | 典型值 (A100) |
|---|---|---|---|
| `cudaDevAttrMaxThreadsPerBlock` | int | 每 block 最大线程数 | 1024 |
| `cudaDevAttrMaxBlockDimX/Y/Z` | int | 各维最大 block 大小 | 1024 |
| `cudaDevAttrMaxGridDimX/Y/Z` | int | 各维最大 grid 大小 | 2147483647 (2^31-1) |
| `cudaDevAttrMaxSharedMemoryPerBlock` | int | 每 block 最大共享内存 (bytes) | 49152 (48KB) |
| `cudaDevAttrMaxSharedMemoryPerBlockOptin` | int | opt-in 最大共享内存 | 163840 (160KB) |
| `cudaDevAttrWarpSize` | int | 线程束大小 | 32 |
| `cudaDevAttrMaxRegistersPerBlock` | int | 每 block 最大 32-bit 寄存器数 | 65536 |
| `cudaDevAttrMultiProcessorCount` | int | SM 数量 | 108 |
| `cudaDevAttrMaxRegistersPerMultiprocessor` | int | 每 SM 寄存器数 | 65536 |
| `cudaDevAttrComputeCapabilityMajor/Minor` | int | 计算能力 | 8.0 |
| `cudaDevAttrUnifiedAddressing` | int | 是否统一寻址 | 1 |
| `cudaDevAttrConcurrentKernels` | int | 是否支持 kernel 并发 | 1 |
| `cudaDevAttrMaxThreadsPerMultiProcessor` | int | 每 SM 最大线程数 | 2048 |
| `cudaDevAttrMemoryClockRate` | int | 显存频率 (KHz) | 1215000 |
| `cudaDevAttrGlobalMemoryBusWidth` | int | 显存总线位宽 (bits) | 5120 (HBM2e) |
| `cudaDevAttrAsyncEngineCount` | int | 异步引擎数 | 2 |
| `cudaDevAttrDeviceOverlap` | int | 是否支持计算与拷贝重叠 | 1 |
| `cudaDevAttrCooperativeLaunch` | int | 是否支持协作式启动 | 1 |

---

## 10. nnops 中的 CUDA API 使用矩阵

CUDA 后端当前有 81 个 `.cu` 文件（另有若干 `.cuh`/`.hpp`）。按实现统计：

| API | 使用位置 | 频率 |
|---|---|---|
| `cudaStream_t` (来自 ctx) | 52 个文件引用 `ctx.cuda_stream`（全部算子入口与 helper） | 每算子 1 次 |
| `cudaGetLastError` / `cuda_launch_status` | 61 个含 `<<<` 的源/头文件；其余 5 个 helper 由启动器统一检查 | 每次启动后 |
| `cudaMallocFromPoolAsync` / `cudaFreeAsync` | `common/workspace.hpp` 的私有 pool 主路径 | 需要 scratch 的调用 |
| `cudaMallocAsync` / `cudaMalloc` / `cudaFree` | `common/workspace.hpp` 回退路径（无 pool 或旧 CUDA） | 回退 |
| `cudaMemcpyAsync` | 表上传（量化 scale/zp、RoPE、varlen 偏移）与若干拷贝路径 | 按需 |
| `cudaMemsetAsync` | 索引校验标志、`linear_attention_wy` 等 | 按需 |
| `cudaStreamCreateWithFlags` / `cudaEventCreateWithFlags` / `cudaEventRecord` / `cudaStreamWaitEvent` | 仅 `rnn/recurrent.cu` 的 RNN 双向辅助 channel | 首次/每调用 |
| `cudaStreamSynchronize` | `index_check.cuh`、`non_max_suppression.cu`、`attention.cu`（varlen）、`linear_attention_wy.cu`、`rope.cu`（Dynamic） | host 回读路径 |
| `cudaGetDevice` / `cudaDeviceGetAttribute` | `common/device.hpp`、`common/workspace.hpp`、`rnn/recurrent.cu`、`matmul/matmul_epilogue_lut.cu` | 首次/按设备缓存 |
| `cudaFuncSetAttribute` | `common/device.hpp` 的 `device_set_dyn_smem`（按 kernel/device 缓存） | opt-in 共享内存 |
| `cudaStreamIsCapturing` | `cuda_common.cuh`、`common/workspace.hpp`、`attention`、`rope`、`index_check.cuh`、`non_max_suppression.cu` | 捕获感知分支 |
| `cudaDeviceSynchronize` | 当前未使用 | — |
| `cudaSetDevice` / `cudaGetDeviceProperties` | 当前未使用（设备由调用者设置） | — |
| CUDA Graphs (`cudaGraph*` / `cudaStreamBeginCapture`) | 库内未创建/启动；算子可被调用者捕获（见 §6） | — |

---

## 11. 关键设计决策

1. **Stream 外部管理** — 绝大多数算子不创建/销毁 stream，不假设 stream 类型（default/non-blocking），由推理引擎统一调度；唯一例外是 RNN 双向的按设备辅助 stream（捕获或安装 `cuda_scratch` 时退回串行）。
2. **临时内存内部分配，统一走 `DeviceScratch` / `workspace_alloc`** — 没有 workspace 查询或参数；优先 `ComputeContext::cuda_scratch`（图捕获必需），否则按设备私有 mempool（stream-ordered，默认缓存 128 MiB），最后回退 `cudaMallocAsync`/`cudaMalloc`。
3. **统一内核入口模式** — 算子入口返回 `Status`、以 `CudaScratchScope(ctx)` 安装上下文，内部 `*_cuda_impl<T>()` 从 `ctx.cuda_stream` 取 stream，启动后 `return cuda_launch_status();`。
4. **错误处理以 `Status` 为准，`CUDA_CHECK` 仍是遗留 no-op** — 内核启动错误经 `cuda_launch_status()` → `cuda_error_status()` 映射为 `out_of_memory` / `invalid_argument` / `unsupported` / `not_initialized` / `device_error`；`CUDA_CHECK` 仅在少量拷贝/同步调用上残留，会吞掉错误。
5. **运行时设备属性查询（按设备缓存）** — SM 数、L2 字节数、opt-in 共享内存由 `common/device.hpp` 缓存；动态共享内存经 `cudaFuncSetAttribute` opt-in（上限取设备值，`kCudaSmemBudget = 48 KB` 仅用于 row-resident 预算）；`kCudaBlockSize = 256` 仍用于逐元素/归约 kernel。
6. **Graph 兼容性分层** — 无 scratch 的路径可直接捕获；有 scratch 的路径必须有 `cuda_scratch` arena，否则退化或失败；varlen attention / NMS 设备标量 / RoPE Dynamic 在捕获中返回 `unsupported`；Gather/Scatter 跳过校验并 clamp。
7. **以 float 为中心的宽 dtype 支持** — f32/f16/bf16/s8/u8 全覆盖：逐元素/归约 kernel 仍将 f16/bf16 经 `s_load`/`s_store` 或 `elem_to_float` 提升到 f32 计算；GEMM/Conv/Attention 另外使用原生 PTX 半精度/整数 MMA（`matmul_f16_kernel.cuh`、`ptx.h`、`matmul_i8_kernel.cuh`）、bf16（`cuda_bf16.h`，复用 f16 路线）以及 Q4 w4a16。

---

## 12. 参考资源

- [CUDA Runtime API 官方文档](https://docs.nvidia.com/cuda/cuda-runtime-api/)
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- nnops CUDA 基础设施文档：`memory/cuda-infrastructure.md`
- nnops 公共头文件：`src/backend/cuda/cuda_common.cuh`
- 错误映射与状态码：`src/backend/cuda/common/cuda_status.hpp`、`include/nnops/core/status.hpp`
- 临时设备内存与私有 pool：`src/backend/cuda/common/workspace.hpp`、`include/nnops/cuda/workspace_pool.hpp`
- 设备属性缓存：`src/backend/cuda/common/device.hpp`
