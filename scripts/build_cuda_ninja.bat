@echo off
rem Ninja build of the CUDA tree: correct header dependencies and real
rem parallelism. The Visual Studio generator compiles the CUDA sources one at a
rem time unless `--parallel` is passed, and its nvcc dependency tracking misses
rem header-only changes -- a failed or killed build then leaves objects "up to
rem date" that the next link silently reuses. Ninja reads nvcc's own depfile
rem (-MD, written by the rule in rules.ninja), so a header edit rebuilds exactly
rem the translation units that include it, and it keeps every core busy: a full
rem nnops_cuda build measured 616 s against 10-20 min for partial serial ones.
rem
rem Usage: scripts\build_cuda_ninja.bat [target ...]   (no target builds all)
rem The tree is configured once into build_cuda_ninja\ beside the VS one; the two
rem do not share objects and can coexist.
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0.."
if not exist build_cuda_ninja\CMakeCache.txt (
    echo Configuring build_cuda_ninja ...
    cmake -S . -B build_cuda_ninja -G Ninja ^
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 ^
        -DNNOPS_BUILD_CUDA=ON -DNNOPS_BUILD_TESTS=ON -DNNOPS_BUILD_BENCHMARKS=ON ^
        -DNNOPS_BUILD_LLM=ON -DNNOPS_BUILD_MODELS=ON ^
        -DNNOPS_BUILD_VULKAN=OFF -DNNOPS_BUILD_METAL=OFF || exit /b 1
)
if "%~1"=="" (
    cmake --build build_cuda_ninja
) else (
    cmake --build build_cuda_ninja --target %*
)
