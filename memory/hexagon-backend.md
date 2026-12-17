---
name: hexagon-backend
description: Hexagon DSP backend architecture — host FastRPC/dspqueue session + DSP HVX skel, build integration, wire protocol
metadata:
  node_type: memory
  type: project
---

# Hexagon Backend

Optional backend (`-DNNOPS_BUILD_HEXAGON=ON`, Android aarch64 + Hexagon SDK) that
runs nnops operators on the Qualcomm CDSP. Modeled on llama.cpp's ggml-hexagon
and the hexagon-tutorial dspqueue/hvx chapters.

**Why:** Hexagon is a remote coprocessor: host tasks encode requests into
dspqueue messages, DSP executes HVX/HMX kernels on rpcmem shared memory. The
caller-facing API mirrors the Vulkan backend (caller supplies handles).

**How to apply:**
- Core: `Backend::Hexagon = 4` in `include/nnops/core/backend.hpp`;
  `ComputeContext` carries `hexagon_session`, `hexagon_buffers`,
  `hexagon_buffers_count`; POD `HexagonBuffer {fd, flags, ptr, dsp_va, size}`.
- Buffer order is inputs first, output last (same as Vulkan). The backend reads
  only `ctx.hexagon_buffers`; `TensorView` data pointers are ignored.
- bf16 is intentionally unsupported on Hexagon — `validate.hpp`'s
  `backend_has_bf16` already returns false for it, so `check_views` returns
  `unsupported`.
- Host helper: `include/nnops/hexagon.hpp` (`nnops::hexagon::Session`,
  `Buffer`) wraps FastRPC `nnops_htp_open/start/stop/close`, `dspqueue_create`,
  rpcmem allocation + `fastrpc_mmap`, and synchronous submit/response wait.
- DSP side: `src/backend/hexagon/dsp/nnops_htp_dsp.c` (FastRPC lifecycle,
  dspqueue callback, DCVS_v3 PERF vote + HVX power-up, dispatch) and
  `hvx_eltwise.h` (128B HVX kernels: aligned `HVX_Vector` fast path, `HVX_UVector`
  fallback, scalar tail; f32 uses qf32 on arch < 79, f16 native on >= 79).
- VTCM + UDMA eltwise path: for >= 2 chunks (256 KB chunk), the DSP acquires
  2 MB VTCM lazily on the dspqueue callback thread (mapping is thread-local;
  timeout 1 ms so a busy VTCM falls back to direct HVX) and runs two VTCM slots
  (A/B/O per slot). Each iteration starts one UDMA type0 descriptor chain
  (store previous output from the other slot + prefetch next chunk) and
  overlaps HVX compute of the current chunk; `dstbypass`/`srcbypass` = 1.
  `NNOPS_HEX_OP_SHUTDOWN` releases VTCM on the same callback thread from
  `Session::close()`.
- Wire protocol: `src/backend/hexagon/hexagon_protocol.h` (pure C POD; op code,
  flags, attrs, tensor descriptors with `buf_index` into the unique buffer list).
  `add_to`, scalar broadcast (one operand numel == 1) supported; general NumPy
  broadcast returns `unsupported`.
- Build: `scripts/build_hexagon.sh` (NDK r27c toolchain, `HEXAGON_ARCHS=v81`),
  `scripts/run_hexagon_tests.sh` (push binary + `libnnops-htp-vXX.so` + `.farf`
  mask). DSP libs are built by `hexagon-clang -m<arch> ... -mhvx -mhvx-length=128B -mhmx`
  through custom commands, IDL stub/skel via `qaic -mdll`.
- Device notes (SM8845 / CDSP V81): compile `-mv81`, push
  `test_eltwise_hexagon.farf` (`0x1f`) into `ADSP_LIBRARY_PATH` to see FARF logs,
  DCVS_v3 PERF vote needed for full 1862 MHz HVX clock.
- Phase 0 operators implemented: `eltwise` (f32/f16: Add/Sub/Mul/Div/Min/Max/Pow,
  `add_to`, scalar broadcast). Other ops still return `unsupported`.
- Build note: Android NDK arm64-v8a needs `-march=armv8.2-a+fp16+dotprod+bf16`
  for `nnops_cpu` (NEON fp16 / dotprod / bf16); added in the
  `NNOPS_BUILD_HEXAGON` CMake block.
- Verified on SM8845 / V81: all 8 tests pass (f32/f16 ops, add_to, scalar
  broadcast, contracts, VTCM pipeline, session reopen, perf). Perf probe before
  VTCM: 1M f32 Add = ~1.7 ms/op (~7.2 GB/s effective; DSP ~1.2 ms). With
  VTCM+UDMA double buffering: 1M f32 Add = ~0.51-0.59 ms/op (~21-24 GB/s
  effective, DSP ~0.31-0.35 ms); 2M f16 Add ~0.58-0.62 ms/op (~20-22 GB/s).
  Host-side dspqueue/cache-maintenance overhead is ~0.2-0.25 ms of the total.
- `HexagonBuffer::kOutputOnly` lets a write-only output skip flush/invalidate
  on the host request; the DSP response always flushes/invalidates the output.
  `Session::last_cycles()` reports the DSP-measured op time (microseconds).

Related: [[project-architecture]], [[simd-infrastructure]].
