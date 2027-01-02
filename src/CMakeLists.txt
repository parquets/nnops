# ---- CPU implementation library (always built) ----
add_library(nnops_cpu STATIC)
target_link_libraries(nnops_cpu PUBLIC nnops)

# Gather CPU sources explicitly (no file(GLOB))
set(NNOPS_CPU_SOURCES
    # Operator dispatch layer
    ops/clamp.cpp
    ops/cast.cpp
    ops/conv2d.cpp
    ops/activation.cpp
    ops/pooling.cpp
    ops/linear.cpp
    ops/matmul.cpp
    ops/softmax.cpp
    ops/cumsum.cpp
    ops/norm.cpp
    ops/conv3d.cpp
    ops/depthwise_conv.cpp
    ops/depthwise_transpose_conv.cpp
    ops/eltwise.cpp
    ops/embed.cpp
    ops/permute.cpp
    ops/slice.cpp
    ops/image_preprocess.cpp
    ops/audio_preprocess.cpp
    ops/unary.cpp
    ops/reduce.cpp
    ops/resize.cpp
    ops/grid_sample.cpp
    ops/linear_attention.cpp
    ops/attention.cpp
    ops/multi_latent_attention.cpp
    ops/quant_linear.cpp
    ops/concat.cpp
    ops/channel_shuffle.cpp
    ops/argminmax.cpp
    ops/topk.cpp
    ops/rope.cpp
    ops/flatten.cpp
    ops/transpose_conv2d.cpp
    ops/transpose_conv3d.cpp
    ops/conv1d.cpp
    ops/pool1d.cpp
    ops/moe.cpp
    ops/rnn.cpp
    ops/gru.cpp
    ops/lstm.cpp
    ops/pad.cpp
    ops/gather.cpp
    ops/scatter.cpp
    ops/split.cpp
    ops/tile.cpp
    ops/where.cpp
    ops/compare.cpp
    ops/roi_align.cpp
    ops/non_max_suppression.cpp
    ops/pixel_shuffle.cpp
    ops/deformable_conv2d.cpp

    # CPU feature detection (runtime CPUID / NEON probing)
    detail/cpu_features.cpp

    # CPU optimized kernels (SIMD-accelerated)
    backend/cpu/activation.cpp
    backend/cpu/clamp.cpp
    backend/cpu/cast.cpp
    backend/cpu/norm.cpp
    backend/cpu/softmax.cpp
    backend/cpu/eltwise.cpp
    backend/cpu/embed.cpp
    backend/cpu/permute.cpp
    backend/cpu/slice.cpp
    backend/cpu/unary.cpp
    backend/cpu/reduce.cpp
    backend/cpu/resize.cpp
    backend/cpu/media_process/image_preprocess.cpp
    backend/cpu/media_process/audio_resample.cpp
    backend/cpu/media_process/audio_log_mel.cpp
    backend/cpu/grid_sample.cpp
    backend/cpu/quant_linear.cpp
    backend/cpu/concat.cpp
    backend/cpu/channel_shuffle.cpp
    backend/cpu/argminmax.cpp
    backend/cpu/topk.cpp
    backend/cpu/rope.cpp
    backend/cpu/flatten.cpp
    backend/cpu/pad.cpp
    backend/cpu/gather.cpp
    backend/cpu/scatter.cpp
    backend/cpu/split.cpp
    backend/cpu/tile.cpp
    backend/cpu/where.cpp
    backend/cpu/compare.cpp
    backend/cpu/roi_align.cpp
    backend/cpu/non_max_suppression.cpp
    backend/cpu/pixel_shuffle.cpp
    backend/cpu/deformable_conv2d.cpp

    # CPU tiled matmul kernel (NKM loop with pack + MMA), split one file per
    # arithmetic family — the float routes with the classifier, the quantized
    # routes — plus the routes that bypass the plan (small naive / GEMV, fused
    # Q4_1). matmul_helper is the shared pack/MMA layer that conv2d and
    # attention also drive.
    backend/cpu/matmul/matmul.cpp
    backend/cpu/matmul/matmul_i8.cpp
    backend/cpu/matmul/matmul_helper_i8.cpp
    backend/cpu/matmul/matmul_helper.cpp
    backend/cpu/matmul/matmul_small.cpp
    backend/cpu/matmul/matmul_qblock_fused.cpp
    backend/cpu/matmul/matmul_q4_dot.cpp
    backend/cpu/matmul/matmul_q4_decode.cpp
    backend/cpu/matmul/matmul_q4_packed.cpp
    backend/cpu/matmul/matmul_q4_packed_smma.cpp

    # Linear is the MatMul GEMM with a transposed weight, a per-column bias and
    # an fp output for quantized operands; it drives matmul.cpp above. MoE is
    # the routed FFN on top of the same GEMM — per-expert MatMul calls, one
    # output-channel block per task — so it lives with them.
    backend/cpu/matmul/linear.cpp
    backend/cpu/matmul/moe.cpp

    # CPU convolution kernels: the implicit-GEMM route (NHWC) split one file per
    # arithmetic family — the float route with the plan, scratch layout and
    # driver both families share, and the quantized route with the s8 panels'
    # prepack — then the Winograd F(2x2,3x3) route, the depthwise kernel and
    # pooling (which sweeps the same windows the two above do, and shares their
    # channel-lane / width-lane split).
    backend/cpu/conv/conv2d_implicit_gemm.cpp
    backend/cpu/conv/conv2d_implicit_gemm_i8.cpp
    backend/cpu/conv/conv2d_winograd.cpp
    backend/cpu/conv/conv2d_winograd_i8.cpp
    backend/cpu/conv/depthwise_conv.cpp
    backend/cpu/conv/depthwise_conv_i8.cpp
    backend/cpu/conv/depthwise_transpose_conv.cpp
    backend/cpu/conv/depthwise_transpose_conv_i8.cpp
    backend/cpu/conv/transpose_conv2d.cpp
    backend/cpu/conv/transpose_conv2d_i8.cpp
    backend/cpu/conv/transpose_conv3d.cpp
    backend/cpu/conv/pooling.cpp
    backend/cpu/conv/pooling_i8.cpp
    backend/cpu/conv/conv3d_implicit_gemm.cpp
    backend/cpu/conv/conv3d_implicit_gemm_i8.cpp

    # Conv1D is the 2D GEMM kernel on a rank-4 lift (conv_util.h), so this
    # file only translates attributes; Pool1D lives with pooling.cpp.
    backend/cpu/conv/conv1d.cpp

    # CPU tiled attention kernels (fused QK^T + softmax + AV) — one core shared
    # by GroupQueryAttention (which covers ordinary MHA at H_kv == H) and
    # MultiLatentAttention, split one file per route (standard / flash /
    # decode), with the plan that picks between them in attention_plan.cpp;
    # linear attention lives alongside it.
    backend/cpu/attention/attention.cpp
    backend/cpu/attention/attention_plan.cpp
    backend/cpu/attention/attention_standard.cpp
    backend/cpu/attention/attention_flash.cpp
    backend/cpu/attention/attention_decode.cpp
    backend/cpu/attention/linear_attention.cpp

    # The recurrent family: one driver for RNN, GRU and LSTM — split into the
    # plan (tile grid, chunk, q8 scratch), the packed-weight blob, the fp step
    # kernels and their int8 twin; recurrent.cpp walks the timeline.
    backend/cpu/rnn/recurrent.cpp
    backend/cpu/rnn/recurrent_plan.cpp
    backend/cpu/rnn/recurrent_pack.cpp
    backend/cpu/rnn/recurrent_step.cpp
    backend/cpu/rnn/recurrent_q8.cpp

    backend/cpu/cumsum.cpp
)

target_sources(nnops_cpu PRIVATE ${NNOPS_CPU_SOURCES})
target_include_directories(nnops_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if(NNOPS_ENABLE_SME)
    # The kernels are header-only and carry their own target("+sme2") attribute,
    # so the library stays baseline AArch64 and only the emitted bodies use SME.
    target_compile_definitions(nnops_cpu PUBLIC NNOPS_ARCH_SME=1)
endif()

if(NNOPS_ENABLE_I8MM)
    # Same deal for SMMLA: header-only bodies carrying target("i8mm"). Off, the
    # two i8mm headers compile to nothing and every route query is SDOT.
    target_compile_definitions(nnops_cpu PUBLIC NNOPS_ARCH_I8MM=1)
endif()

# ---- CUDA backend (optional) ----
if(NNOPS_BUILD_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 80)
    endif()

    set(NNOPS_CUDA_SOURCES
        backend/cuda/softmax.cu
        backend/cuda/workspace_pool.cu
        backend/cuda/activation.cu
        backend/cuda/cumsum.cu
        backend/cuda/eltwise.cu
        backend/cuda/unary.cu
        backend/cuda/reduce.cu
        backend/cuda/argminmax.cu
        backend/cuda/resize.cu
        backend/cuda/media_process/image_preprocess.cu
        backend/cuda/media_process/audio_preprocess.cu
        backend/cuda/norm.cu
        backend/cuda/topk.cu
        # The pure-movement family: an index walk with no arithmetic in it, one
        # file per operator over the layout copy engine in move_common.cuh.
        backend/cuda/permute.cu
        backend/cuda/slice.cu
        backend/cuda/tile.cu
        backend/cuda/concat.cu
        backend/cuda/channel_shuffle.cu
        backend/cuda/split.cu
        backend/cuda/pad.cu
        # Index-driven movement, where a layout cannot describe the mapping:
        # one index lookup per row or per element.
        backend/cuda/gather.cu
        backend/cuda/scatter.cu
        # Convolutions and the pooling that goes with them, one file an
        # operator family: Conv2D (the PTX implicit GEMM, split one file per
        # arithmetic family with the shared geometry in conv2d_common.cuh),
        # depthwise, and spatial pooling.
        backend/cuda/matmul/matmul.cu
        backend/cuda/matmul/linear.cu
        # Linear's gated form and MoE share the gate×value combine (one kernel
        # set for the two layouts); MoE's experts are routed FFNs over the same
        # dense engines.
        backend/cuda/matmul/gate_combine.cu
        backend/cuda/matmul/moe.cu
        backend/cuda/matmul/matmul_f16.cu
        backend/cuda/matmul/matmul_f16_reduce.cu
        backend/cuda/matmul/matmul_f16_tile_plain.cu
        backend/cuda/matmul/matmul_f16_tile_raster.cu
        backend/cuda/matmul/matmul_f16_tile_deep.cu
        backend/cuda/matmul/matmul_f16_tile_wide.cu
        backend/cuda/matmul/matmul_f16_tile_narrow.cu
        backend/cuda/matmul/matmul_f16_tile_mega.cu
        backend/cuda/matmul/matmul_f16_tile_thin16.cu
        backend/cuda/matmul/matmul_bf16_tile_plain.cu
        backend/cuda/matmul/matmul_bf16_tile_raster.cu
        backend/cuda/matmul/matmul_bf16_tile_deep.cu
        backend/cuda/matmul/matmul_bf16_tile_narrow.cu
        # w4a16: the same 16-bit tile with the weight panel decoded from a
        # llama.cpp Q4_0/Q4_1/Q8_0 block stream.
        backend/cuda/matmul/matmul_q4.cu
        backend/cuda/matmul/matmul_f32.cu
        backend/cuda/matmul/matmul_f32_reduce.cu
        backend/cuda/matmul/matmul_f32_tile9.cu
        backend/cuda/matmul/matmul_f32_tile1.cu
        backend/cuda/matmul/matmul_f32_tile2.cu
        backend/cuda/matmul/matmul_f32_tile_thin.cu
        backend/cuda/matmul/matmul_i8.cu
        backend/cuda/matmul/matmul_i8_narrow.cu
        backend/cuda/matmul/matmul_i8_tiles_s8_fp.cu
        backend/cuda/matmul/matmul_i8_tiles_s8_dq.cu
        backend/cuda/matmul/matmul_i8_tiles_u8_fp.cu
        backend/cuda/matmul/matmul_i8_tiles_u8_dq.cu
        # The exact-GELU Phi table, one definition for every engine.
        backend/cuda/matmul/matmul_epilogue_lut.cu
        backend/cuda/conv/conv2d.cu
        backend/cuda/conv/conv2d_i8.cu
        # DeformableConv2D: the Conv2D implicit-GEMM tiles with the bilinear
        # deformation gather and its prepacked per-group weight.
        backend/cuda/conv/deformable_conv2d.cu
        backend/cuda/conv/transpose_conv2d.cu
        # Conv1D is a rank-4 lift onto conv2d.cu; the 3-D pair shares one
        # implicit GEMM whose only difference is the activation gather
        # (conv3d_common.cuh).
        backend/cuda/conv/conv1d.cu
        backend/cuda/conv/conv3d.cu
        backend/cuda/conv/transpose_conv3d.cu
        # The transposed pose's depthwise geometry is its own kernel: one channel
        # a group leaves the GEMM one live column.
        backend/cuda/conv/depthwise_transpose_conv3d.cu
        backend/cuda/conv/depthwise_transpose_conv.cu
        backend/cuda/conv/depthwise_conv.cu
        # The quantized twin: the grouped int8 GEMM prices a depthwise window as
        # one live column per group, so the codes are accumulated per channel
        # vector here instead.
        backend/cuda/conv/depthwise_conv_i8.cu
        backend/cuda/conv/pooling.cu
        # The recurrent family: one timeline driver shared by RNN, GRU and
        # LSTM — the chunked input projection and the per-step product both run
        # on the dense GEMM engine, and one elementwise kernel does the gates.
        backend/cuda/rnn/recurrent.cu
        # Attention: one tiled online-softmax kernel behind GroupQueryAttention
        # (MHA at H_kv == H) and MultiLatentAttention, both forms — see
        # backend/common/attention_config.hpp for the shared description — plus
        # the per-dtype prefill tiles (FFMA, m16n8k16, m16n8k32) and the
        # absorbed-MLA tile, where one latent row serves sixteen query heads and
        # the value comes out of the key panel.
        backend/cuda/attention/attention.cu
        # LinearAttention: the gated delta recurrence with the state slab in
        # registers, one launch for the whole sequence, and the chunked-WY route
        # the same operator takes on a long f16 prefill (a chunk-local panel
        # kernel, then the recurrence over them).
        backend/cuda/attention/linear_attention.cu
        backend/cuda/attention/linear_attention_wy.cu
        # The general elementwise and movement family: conversions, clamp,
        # compare/logical, where, flatten, the pixel-shuffle pair, embedding
        # lookup and the quantize/dequantize pair.
        backend/cuda/cast.cu
        backend/cuda/clamp.cu
        backend/cuda/compare.cu
        backend/cuda/where.cu
        backend/cuda/flatten.cu
        backend/cuda/pixel_shuffle.cu
        backend/cuda/embed.cu
        backend/cuda/quant_linear.cu
        backend/cuda/grid_sample.cu
        backend/cuda/roi_align.cu
        backend/cuda/rope.cu
        backend/cuda/non_max_suppression.cu
    )

    # The elementwise/movement translation units are small and cicc fails to
    # read its own intermediate bitcode for them under the target-wide
    # --split-compile=0 (the flag that keeps the fat GEMM TU tractable). They
    # take split-compile=1 instead; it is a compile-time knob only. Every TU
    # that inlines the movement odometer (move_common.cuh) needs it too.
    set_source_files_properties(
        backend/cuda/cast.cu
        backend/cuda/compare.cu
        backend/cuda/where.cu
        backend/cuda/quant_linear.cu
        backend/cuda/grid_sample.cu
        backend/cuda/roi_align.cu
        backend/cuda/rope.cu
        backend/cuda/non_max_suppression.cu
        backend/cuda/permute.cu
        backend/cuda/slice.cu
        backend/cuda/tile.cu
        backend/cuda/concat.cu
        backend/cuda/channel_shuffle.cu
        backend/cuda/split.cu
        backend/cuda/flatten.cu
        backend/cuda/gather.cu
        backend/cuda/pad.cu
        backend/cuda/scatter.cu
        backend/cuda/attention/attention.cu
        PROPERTIES COMPILE_OPTIONS "--split-compile=1")

    # The 256x256 megatile (menu row 3) never won a measured shape -- it is
    # 51-57 TFLOPS against the deep row's 58-65 -- and it is the most expensive
    # instantiation in the tree: its 64x128 warp tile expands twelve epilogue
    # tags per pose, which took the tail TU from ~3 min to 18 and grew its
    # object to 33 MB. Off by default; turn it on to re-run its sweep.
    option(NNOPS_CUDA_F16_MEGA "Compile the 256x256 f16 megatile row" OFF)
    add_library(nnops_cuda STATIC ${NNOPS_CUDA_SOURCES})

    # Header dependencies the compiler's depfile does not deliver on Windows:
    # nvcc's `-MD` output is parsed to zero deps by Ninja here, so an edit to a
    # .cuh never rebuilt the translation units that inline it (matmul_f32.cu.obj
    # was 13 s older than matmul_epilogue.cuh at one point). Declare every CUDA
    # header as an object dependency; a header edit then rebuilds the backend,
    # which is coarse but correct.
    file(GLOB_RECURSE NNOPS_CUDA_HEADER_DEPS CONFIGURE_DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/backend/cuda/*.cuh
        ${CMAKE_CURRENT_SOURCE_DIR}/backend/cuda/*.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/backend/common/*.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/detail/*.hpp
        ${CMAKE_SOURCE_DIR}/include/nnops/*.hpp)
    set_property(SOURCE ${NNOPS_CUDA_SOURCES} APPEND PROPERTY
        OBJECT_DEPENDS ${NNOPS_CUDA_HEADER_DEPS})

    target_link_libraries(nnops_cuda PUBLIC nnops)
    target_include_directories(nnops_cuda PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/include)
    target_compile_options(nnops_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --expt-extended-lambda>)
    # A fat translation unit -- matmul_i8.cu carries three tiles x four poses
    # x two element types x two destination families -- spends nearly all of its
    # wall clock in cicc's optimizer, which split compilation spreads over the
    # machine. Four threads, not 0 (all CPUs): the build runs several TUs at once
    # (MSBuild --parallel) on a 20-thread, 32 GB host, and 0 both oversubscribes
    # eight nvcc's at once and is what makes the memory peak dangerous.
    # nvcc documents the knob as having no effect on the emitted code.
    target_compile_options(nnops_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--split-compile=4>)
    # The megatile's kernels are compiled only when the option asks; its menu
    # row otherwise reports unsupported.
    target_compile_definitions(nnops_cuda PRIVATE
        $<$<BOOL:${NNOPS_CUDA_F16_MEGA}>:NNOPS_F16_MEGA=1>)
    # The sources are UTF-8 (the comments use ×, −, ² …); without this the host
    # pass reads them as the ANSI code page and prints a C4819 per file per
    # translation unit — thousands of warnings, and a real hazard for a byte
    # that ends in a backslash.
    if(MSVC)
        target_compile_options(nnops_cuda PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    endif()
    target_compile_definitions(nnops_cpu PUBLIC NNOPS_HAS_CUDA)
    target_link_libraries(nnops_cpu PUBLIC nnops_cuda)
endif()

# ---- Vulkan backend (optional) ----
if(NNOPS_BUILD_VULKAN)
    find_package(Vulkan REQUIRED)

    # Find Python for the SPIR-V → header conversion script (needed early)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)

    # ---- Find glslc for shader compilation ----
    find_program(GLSLC_EXECUTABLE glslc
        HINTS "${Vulkan_GLSLC_EXECUTABLE}"
              "$ENV{VULKAN_SDK}/Bin"
              "$ENV{VK_SDK_PATH}/Bin")
    if(NOT GLSLC_EXECUTABLE)
        message(FATAL_ERROR "glslc not found (part of Vulkan SDK shaderc tools). "
                            "Set VULKAN_SDK or VK_SDK_PATH environment variable.")
    endif()

    # ---- Shader compilation: .comp → .spv ----
    set(VULKAN_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/backend/vulkan/shaders")
    set(VULKAN_SHADER_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/vulkan_shaders")

    # List of shaders to compile
    set(VULKAN_SHADERS eltwise_f32 unary_f32 eltwise_f16 unary_f16)
    set(VULKAN_SPV_FILES "")
    set(VULKAN_SPV_HEADERS "")

    foreach(shader ${VULKAN_SHADERS})
        set(SHADER_SRC  "${VULKAN_SHADER_DIR}/${shader}.comp")
        set(SHADER_SPV  "${VULKAN_SHADER_OUT_DIR}/${shader}.spv")
        set(SHADER_HDR  "${CMAKE_CURRENT_SOURCE_DIR}/backend/vulkan/${shader}_spv.h")

        add_custom_command(
            OUTPUT ${SHADER_SPV}
            COMMAND ${GLSLC_EXECUTABLE} --target-env=vulkan1.2 -o ${SHADER_SPV} ${SHADER_SRC}
            DEPENDS ${SHADER_SRC}
            COMMENT "Compiling Vulkan shader: ${shader}.comp → ${shader}.spv"
        )

        # Generate C header from SPIR-V (runs after .spv is produced)
        add_custom_command(
            OUTPUT ${SHADER_HDR}
            COMMAND Python3::Interpreter
                "${CMAKE_CURRENT_SOURCE_DIR}/backend/vulkan/spv_to_header.py"
                --name "g_${shader}" --spv ${SHADER_SPV} --out ${SHADER_HDR}
            DEPENDS ${SHADER_SPV} "${CMAKE_CURRENT_SOURCE_DIR}/backend/vulkan/spv_to_header.py"
            COMMENT "Generating SPIR-V header: ${shader}_spv.h"
        )

        list(APPEND VULKAN_SPV_FILES ${SHADER_SPV})
        list(APPEND VULKAN_SPV_HEADERS ${SHADER_HDR})
    endforeach()

    # Custom target to ensure shaders are built before the library
    add_custom_target(vulkan_shaders DEPENDS ${VULKAN_SPV_HEADERS})

    # ---- Vulkan backend sources ----
    set(NNOPS_VULKAN_SOURCES
        backend/vulkan/vulkan_common.cpp
        backend/vulkan/eltwise_vulkan.cpp
        backend/vulkan/unary_vulkan.cpp
    )

    add_library(nnops_vulkan STATIC
        ${NNOPS_VULKAN_SOURCES}
        ${VULKAN_SPV_FILES}
    )
    add_dependencies(nnops_vulkan vulkan_shaders)

    target_link_libraries(nnops_vulkan PUBLIC nnops Vulkan::Vulkan)
    target_include_directories(nnops_vulkan PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/include
    )
    target_compile_definitions(nnops_cpu PUBLIC NNOPS_HAS_VULKAN)
    target_link_libraries(nnops_cpu PUBLIC nnops_vulkan)
endif()

# ---- Metal backend (Apple only) ----
if(NNOPS_BUILD_METAL)
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)

    set(NNOPS_METAL_SOURCES
        backend/metal/metal_common.mm
        backend/metal/unary.mm
        backend/metal/eltwise.mm
    )
    add_library(nnops_metal STATIC ${NNOPS_METAL_SOURCES})
    target_link_libraries(nnops_metal PUBLIC nnops
        ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
    target_include_directories(nnops_metal PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/include
    )
    target_compile_options(nnops_metal PRIVATE
        $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)

    # The op dispatch layer lives in nnops_cpu and resolves the Metal entry
    # points; the definition is PUBLIC so the dispatch table is compiled with
    # them and consumers inherit the link.
    target_compile_definitions(nnops_cpu PUBLIC NNOPS_HAS_METAL)
    target_link_libraries(nnops_cpu PUBLIC nnops_metal)
endif()

# ---- Hexagon backend (optional, Android aarch64 + Hexagon SDK) ----
if(NNOPS_BUILD_HEXAGON)
    set(HEXAGON_TOOLS_ROOT "${HEXAGON_SDK_ROOT}/tools/HEXAGON_Tools/19.0.04")
    if(NOT IS_DIRECTORY "${HEXAGON_TOOLS_ROOT}")
        message(FATAL_ERROR "Hexagon tools not found under ${HEXAGON_TOOLS_ROOT}")
    endif()
    find_program(HEXAGON_QAIC
        NAMES qaic
        HINTS "${HEXAGON_SDK_ROOT}/ipc/fastrpc/qaic/Ubuntu"
              "${HEXAGON_SDK_ROOT}/ipc/fastrpc/qaic/Ubuntu20_deprecated"
        REQUIRED)
    set(HEXAGON_HCC "${HEXAGON_TOOLS_ROOT}/Tools/bin/hexagon-clang")
    if(NOT EXISTS "${HEXAGON_HCC}")
        message(FATAL_ERROR "hexagon-clang not found at ${HEXAGON_HCC}")
    endif()

    set(HEXAGON_ARCHS "v81" CACHE STRING "Hexagon DSP architectures to build (semicolon list)")
    set(HEXAGON_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/hexagon_gen")
    file(MAKE_DIRECTORY "${HEXAGON_GEN_DIR}")

    set(HEXAGON_IDL "${CMAKE_CURRENT_SOURCE_DIR}/backend/hexagon/dsp/nnops_htp.idl")
    set(HEXAGON_GEN_HDR "${HEXAGON_GEN_DIR}/nnops_htp.h")
    set(HEXAGON_GEN_STUB "${HEXAGON_GEN_DIR}/nnops_htp_stub.c")
    set(HEXAGON_GEN_SKEL "${HEXAGON_GEN_DIR}/nnops_htp_skel.c")
    # Single stamp output: with the Makefile generator a multi-OUTPUT custom
    # command can run once per output in parallel, clobbering qaic's files.
    set(HEXAGON_IDL_STAMP "${HEXAGON_GEN_DIR}/nnops_htp_idl.stamp")

    add_custom_command(
        OUTPUT ${HEXAGON_IDL_STAMP}
        COMMAND ${HEXAGON_QAIC} -mdll
                -I ${HEXAGON_SDK_ROOT}/incs
                -I ${HEXAGON_SDK_ROOT}/incs/stddef
                ${HEXAGON_IDL} -o ${HEXAGON_GEN_DIR}
        COMMAND ${CMAKE_COMMAND} -E touch ${HEXAGON_IDL_STAMP}
        BYPRODUCTS ${HEXAGON_GEN_HDR} ${HEXAGON_GEN_STUB} ${HEXAGON_GEN_SKEL}
        DEPENDS ${HEXAGON_IDL}
        COMMENT "Generating FastRPC stub/skel from nnops_htp.idl")
    add_custom_target(nnops_hexagon_idl DEPENDS ${HEXAGON_IDL_STAMP})

    set(NNOPS_HEXAGON_DSP_LIBS "")
    foreach(ARCH ${HEXAGON_ARCHS})
        set(ARCH_DIR "${HEXAGON_SDK_ROOT}/rtos/qurt/compute${ARCH}")
        if(NOT IS_DIRECTORY "${ARCH_DIR}")
            message(FATAL_ERROR "Hexagon QURT headers not found for ${ARCH}: ${ARCH_DIR}")
        endif()
        set(DSP_LIB "${CMAKE_CURRENT_BINARY_DIR}/libnnops-htp-${ARCH}.so")
        add_custom_command(
            OUTPUT ${DSP_LIB}
            COMMAND ${HEXAGON_HCC}
                    -m${ARCH} -O2 -G0 -fPIC -shared -mhvx -mhvx-length=128B -mhmx
                    -I ${HEXAGON_SDK_ROOT}/incs
                    -I ${HEXAGON_SDK_ROOT}/incs/stddef
                    -I ${ARCH_DIR}/include
                    -I ${ARCH_DIR}/include/qurt
                    -I ${CMAKE_CURRENT_SOURCE_DIR}/backend/hexagon
                    -I ${CMAKE_CURRENT_SOURCE_DIR}/backend/hexagon/dsp
                    -I ${HEXAGON_GEN_DIR}
                    ${HEXAGON_GEN_SKEL}
                    ${CMAKE_CURRENT_SOURCE_DIR}/backend/hexagon/dsp/nnops_htp_dsp.c
                    -o ${DSP_LIB}
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/backend/hexagon/hexagon_protocol.h
                    ${CMAKE_CURRENT_SOURCE_DIR}/backend/hexagon/dsp/nnops_htp_dsp.c
                    ${CMAKE_CURRENT_SOURCE_DIR}/backend/hexagon/dsp/hvx_eltwise.h
            COMMENT "Building Hexagon DSP library for ${ARCH}")
        list(APPEND NNOPS_HEXAGON_DSP_LIBS ${DSP_LIB})
    endforeach()
    add_custom_target(nnops_hexagon_dsp ALL DEPENDS ${NNOPS_HEXAGON_DSP_LIBS})
    add_dependencies(nnops_hexagon_dsp nnops_hexagon_idl)

    set(NNOPS_HEXAGON_SOURCES
        backend/hexagon/hexagon_common.cpp
        backend/hexagon/eltwise_hexagon.cpp
        ${HEXAGON_GEN_STUB}
    )
    add_library(nnops_hexagon STATIC ${NNOPS_HEXAGON_SOURCES})
    add_dependencies(nnops_hexagon nnops_hexagon_idl nnops_hexagon_dsp)
    target_compile_definitions(nnops_hexagon PUBLIC NNOPS_HAS_HEXAGON)
    target_include_directories(nnops_hexagon PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/include
        ${HEXAGON_GEN_DIR}
        ${HEXAGON_SDK_ROOT}/incs
        ${HEXAGON_SDK_ROOT}/incs/stddef
        ${HEXAGON_SDK_ROOT}/ipc/fastrpc/rpcmem/inc
        ${HEXAGON_SDK_ROOT}/ipc/fastrpc/incs
    )
    target_link_libraries(nnops_hexagon PUBLIC
        nnops
        ${HEXAGON_SDK_ROOT}/ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so
        ${HEXAGON_SDK_ROOT}/ipc/fastrpc/rpcmem/prebuilt/android_aarch64/rpcmem.a
    )
    target_link_libraries(nnops_cpu PUBLIC nnops_hexagon)
    # The CPU kernels' NEON fp16 paths need fullfp16, which the NDK's default
    # arm64-v8a target does not enable. Devices with a CDSP are ARMv8.2+.
    target_compile_options(nnops_cpu PUBLIC
        $<$<COMPILE_LANGUAGE:CXX>:-march=armv8.2-a+fp16+dotprod+bf16>)

    install(FILES ${NNOPS_HEXAGON_DSP_LIBS} DESTINATION lib)
endif()

# ---- Alias targets for unified consumption ----
add_library(nnops::nnops ALIAS nnops)
add_library(nnops::cpu   ALIAS nnops_cpu)
