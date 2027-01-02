# How to Optimize GEMM — Design Notes for the Tiled MatMul Backend

A record of the optimization decisions, constraints, and trade-offs that shaped the
tiled GEMM implementation. The plan-driven skeleton is one body for every route and
lives in [matmul_tile_impl.h](../src/backend/cpu/matmul/matmul_tile_impl.h); the
float routes (and the classifier) are in [matmul.cpp](../src/backend/cpu/matmul/matmul.cpp),
the quantized routes in [matmul_i8.cpp](../src/backend/cpu/matmul/matmul_i8.cpp),
and the shared pack/MMA helpers in
[matmul_helper.h](../src/backend/cpu/matmul/matmul_helper.h),
[matmul_helper.cpp](../src/backend/cpu/matmul/matmul_helper.cpp) (float, plus the
geometry and plan every dtype shares), [matmul_helper_i8.cpp](../src/backend/cpu/matmul/matmul_helper_i8.cpp) (int8)
and [matmul_pack_walk.h](../src/backend/cpu/matmul/matmul_pack_walk.h) (the M-panel decomposition both layers walk).
The routes that bypass the plan — the small-GEMM / GEMV paths (rules 3 and 4
below), the fused small-M block-quant decode, and the Q4 prefill/decode/dot routes
— are self-contained and live beside it in
[matmul_small.cpp](../src/backend/cpu/matmul/matmul_small.cpp),
[matmul_qblock_fused.cpp](../src/backend/cpu/matmul/matmul_qblock_fused.cpp),
[matmul_q4_decode.cpp](../src/backend/cpu/matmul/matmul_q4_decode.cpp),
[matmul_q4_dot.cpp](../src/backend/cpu/matmul/matmul_q4_dot.cpp),
[matmul_q4_packed.cpp](../src/backend/cpu/matmul/matmul_q4_packed.cpp) and
[matmul_q4_packed_smma.cpp](../src/backend/cpu/matmul/matmul_q4_packed_smma.cpp); what they share with
the driver (dims, batch walk, epilogue predicates) is in
[matmul_internal.h](../src/backend/cpu/matmul/matmul_internal.h). The Q4 routes are
described in §1.3.

---

## 1. High-Level Architecture

### 1.1 Loop Order: NKM or MKN, fixed by the split direction

There is no routing table. `get_matmul_plan` splits the GEMM on its **larger
dimension** (`split_n = (N > M)`) and the block-level loop order follows the
split, mirroring onnxruntime's MLAS `sgemm.cpp`. B is packed per call (or walked in
place from a caller-prepacked blob, or decoded into panels in the RHS pack for a
block-packed weight).

```text
N-split (N > M):  NKM        M-split (M >= N):  MKN
for n-block:                 for m-block:
  for k in [0..K, step Kc]:    for k in [0..K, step Kc]:
    for m in [0..M, step Mc]:    for n in [0..N, step Nc]:
```

**Why NKM on the N-split?** B is packed once per Kc×Nc block in the K-loop and
reused across all M panels. Putting N outermost means packed_B stays live in L2
across the entire M sweep, maximizing reuse of the packed RHS.

**Why an M-split at all?** The split dimension is the parallel dimension
(`ctx.cpu.run` walks the blocks). Splitting on the larger dimension is what gives
a small-M, large-N GEMM enough blocks to fill the pool. The cost is that each
m-block needs its **own** full-N packed-B slice, since the blocks run
concurrently and each packs its B per k-block — see §7 for how the scratch is
sized against that.

### 1.2 Packing Strategy — always-pack-B, threshold-pack-A

The decision is two trivial rules (see `PACK_A_K_THRESHOLD`, the `MatmulGeom`
table and `gemm_is_small` in matmul_helper.h, applied in `get_matmul_plan`):

```text
pack_b = true                                         // rhs always packed
pack_a = geom.packs_a_always || transpose_a || (K > PACK_A_K_THRESHOLD)   // 1024 elements
// packs_a_always: int8 (all arches), and aarch64 bf16 (no direct-A route)
```

Rules, in order:

1. **B is always packed.** The packed RHS is what the micro-kernel consumes
   (`tile_mma_pack(..., -1)` / `tile_mma_direct(..., -1)`); packing it is the
   RHS-reuse win and is never skipped for the planned route. Exceptions: a caller
   prepacked blob (`TensorLayout::PackedB` / `PackedBSme`) is walked in place, and
   the plan-free routes below (small/GEMV, block-quant fused, Q4 prefill/decode/dot)
   never touch the pack at all.
2. **A packs on correctness, dtype or depth.** int8 has no direct-A route at all
   (`tile_pack_lhs_i8` is unconditional) and aarch64 bf16 has none either
   (`GEOM_BF16.packs_a_always`); `transpose_a` forces packing (the micro-kernel
   wants A as `[m][k]` panels); otherwise A packs only when the reduction depth
   exceeds 1024 elements, where a panel's direct row reads no longer stay inside a
   page and packing turns them sequential. Otherwise A is read directly via
   `tile_mma_direct`. The row *pitch* never enters the decision.
3. **Small-GEMM path (f32 and f16).** GEMMs with `M*N*K < 1024` MACs never reach
   the plan: each batch element runs the arch's naive SIMD kernel
   (`x86_64/matmul_naive.hpp`, `aarch64/matmul_naive.hpp`) plus one epilogue
   pass. It has no pack, no tiles and no scratch, and the pool is only used once
   `batch × M×N×K ≥ 32768`. Two loop shapes keep it vectorized at every N:
   wide N sweeps eight (four on NEON) columns per row of A; narrow N switches to
   one vectorized-over-K dot product per output. Operands stored the other way
   round are transposed into a 1024-element stack scratch (an operand past
   `scratch_elems` drops to the scalar fallback). Unsupported dtype pairs return
   `Status::unsupported` from the dispatcher — there is no reference fallback on
   the CPU path. `matmul_small_fp` is the whole driver interface to this rule and
   the next; both live in `matmul_small.cpp`.
4. **GEMV path (f32 and f16, M ≤ 4 at any size).** Above the small-GEMM budget
   the packed route is the wrong trade for a handful of output rows: it sweeps
   all of B twice (write the packed copy, read it back) and reads it a third
   time in the micro-kernel, while a direct kernel reads B once. So at
   `M <= GEMV_M_MAX` (4) the driver calls the arch's `matmul_gemv` and skips the
   plan. Two traversals, picked by B's byte size against `gemv_stream_bytes`
   (24 MiB): cached B keeps a register tile and sweeps N in `gemv_block = 1024`
   slices; a B larger than the cache streams with **k outer** and a wider N slice
   (`gemv_stream_cap` = 8192 at M=1, 4096 otherwise, so the accumulator stays an
   L1-resident 32-64 KB slab). A `[N][K]` B gets the dot-product twin
   (`gemv_tn`) that reads B once in order and keeps one k-vector accumulator per
   output row. `transpose_a && transpose_b` is the one layout pair the direct
   kernel declines, and the packed route answers it. Blocks give the pool
   N-parallel work; a batch > 1 parallelizes over the batch instead.

### 1.3 Block-quant (Q4_0 / Q4_1 / Q8_0) routes

Block-packed weights (`is_block_packed_dtype`: Q4_0/Q4_1/Q8_0, 32 values/block;
`is_q4_block_dtype` excludes Q8_0) take their own routes before the plan. The
prefill/decode/dot routes share the generic 32-byte int8 SIMD layer
(`vec_i8x32.hpp`) on the x86/NEON targets; the small-M fused route has its own
per-arch kernels (`x86_64/mma_qblock.hpp`, `aarch64/mma_qblock.hpp`):

- **Q4 prefill GEMM** — `matmul_q4_packed` (`matmul_q4_packed.cpp`, `kMR = 4`): the
  raw stream is repacked once per call into 8-column interleaved signed bytes
  (32-byte groups + a small scale/bias header), then 8 output columns are computed
  per vector. On aarch64 with FEAT_I8MM (and `NNOPS_ARCH_I8MM`) `matmul_q4_packed`
  first asks `matmul_q4_packed_smma` (`matmul_q4_packed_smma.cpp`, `kMR = 6`,
  SMMLA 2x2 fragments); `NNOPS_DISABLE_SMMA=1` or a non-i8mm core falls back to
  SDOT. It accepts f32/f16 activations, a raw transposed B (`N % 8 == 0` for a
  packed blob) with `alpha == 1`, `beta == 0`, `K % 32 == 0`, K ≥ 256 raw, and
  runs for the prefill shape (M ≥ 16 when called from the raw path). Only Q4_0/Q4_1
  — Q8_0 goes through the planned RHS pack / fused route.
- **q8 activation dot** — `matmul_q4_dot` (`matmul_q4_dot.cpp`): quantizes the
  activation to q8 per 32-value block once per call and dots against the raw Q4
  weight blocks in place; f32/f16 activations, transposed B, `K % 32 == 0`, `K ≥ 256`.
- **M = 1 column decode** — `matmul_q4_decode` (`matmul_q4_decode.cpp`, `kBlock =
  32`): reads 8 output columns' nibble blocks, transposes in registers, dots q8
  activation; f32/f16 activations; accepts raw blocks (`K ≥ 256`) or the compact
  packed decode blob (`TensorLayout::PackedB`, `N % 8 == 0`, packed by
  `matmul_q4_decode_pack`).
- **Small-M fused block-quant** — `matmul_qblock_fused`
  (`matmul_qblock_fused.cpp`, `QBLOCK_FUSED_NTILE = 64`, transposed tile 8): decodes
  straight into the product with no packed B/workspace/k-blocking, for Q4_0, Q4_1
  and Q8_0, f32/f16 (plus bf16 on aarch64), per-layout M limits from
  `arch::Q4Block` / `Q4_1Block` (`fused_max_m_trans/_trans_f16/_copy`), adjustable
  via `qblock_fused_max_m_override` (benchmark knob: negative = policy, 0 =
  disable, > 0 = cap M).
- **Planned route** — everything else with a block-packed B (e.g. non-transposed
  (copy) B beyond the fused limits, any Q8_0 prefill) reaches `get_matmul_plan`,
  where `tile_pack_rhs_q4` fuses unpack+dequantize into the uniform panels (or the
  BFMMLA layout for bf16 on aarch64). On an M-split the block-packed B is hoisted
  (one full-N slice, `num_slots = 1`) because its pack is a decode, not a copy.
  On aarch64 SME the ZA route runs before the fused route and decodes Q4 straight
  into ZA panels (`tile_pack_rhs_q4_sme`).

### 1.4 Workspace Model (caller arena + plan-sized scratch)

The original design followed TensorRT's `IPluginV2DynamicExt::getWorkspaceSize`,
but there is **no public workspace-size query or parameter today**. Scratch
follows the library-wide policy:

- `TensorDesc` carries metadata only (dims, dtype, layout, `row_stride_elems`) —
  no data pointer.
- Operators take scratch from `ComputeContext::scratch` (a caller-supplied
  `ScratchAllocator`, thread-safe); with none installed they fall back to
  64-byte aligned new/delete (`ScratchPtr` / `ScratchArray` in
  `backend/cpu/common/scratch.hpp`).
- Internally `get_matmul_plan` still returns a `MatMulPlan` with
  `workspace_size`, `pack_a_offset`, `ldd_b`, `ldd_a`, `np_slice`, `np_a`,
  `num_slots`, `num_slots_a`; the dispatcher allocates `workspace_size +
  R::extra_workspace(output)` (`extra_workspace` is the compact int32 accumulator
  or dequant buffer for int8 output passes, `M·N·4`). Scratch of a failed
  allocation returns `Status::out_of_memory` (fp route) or is caught by the
  route's null checks.
- **Scratch holds packed B and, on the packed-A route, packed A.** Packed A is
  per-m-block and takes its own region after the packed-B region
  (`pack_a_offset`); `np_a = num_panels_max(mc, mr_levels)` panels per slot,
  because the panel decomposition is not monotonic in `mc` (see §4.3), so the
  region is sized for the worst height in `[1, mc]`, not for `mc` itself.
  Only a caller-prepacked B **and** direct A has zero scratch; a direct-A path
  still packs B unless the caller supplied a blob.
- `TensorDesc.row_stride_elems` only describes the input's actual row pitch;
  the pack decision for A is `K`-based (§1.2), and kernels read rows by that
  pitch either way. It does not affect the scratch size, which depends on the
  plan's `mc`/`nc`/`kc`, dtype geometry (`esz`, `ldd_*`, panel list), and the slot
  counts (a function of the split, `num_threads` and whether the backend reports
  worker ids) — not on the input pitch.
- **Sizing follows the split, and comes from the plan.** Panels are uniform
  `nr_max`-wide slots (`panel_count(n) = ceil(n / nr_max)`), each at a
  64-byte-aligned full-Kc stride `ldd_b`:
  - N-split: `np_slice = panel_count(nc)`, `num_slots = ceil(N/nc)` (one per
    n-block).
  - M-split: `np_slice = panel_count(N)`; `num_slots = 1` when the route hoists
    its B pack (int8 always, and any block-packed B on the fp route);
    otherwise one per concurrent m-block, or `min(nt, num_m_blocks)` slots when
    the backend reports worker ids (`use_thread_slots`). `num_slots_a` has its
    own predicate because int8 hoists B (`num_slots = 1`) yet still packs A per
    block.
  Neither the dispatch nor the workspace test recomputes these — `np_slice` is
  carried in the plan for exactly that reason. Each k-block packs at its actual
  `kc` stride (≤ the sizing stride `ldd_b`). A segmented prepacked blob (int8
  always, f32/f16 when `K` has a usable divisor) pins `kc` to one segment so a
  segment's panels read exactly like a per-call pack; a whole-K blob is walked
  one panel per call at its explicit pitch. See §7 for what a slot maps onto in
  each split.

---

## 2. Tiling Parameters

### 2.1 One rule for Mc, Nc and Kc

`choose_matmul_tile` in
[matmul_helper.h](../src/backend/cpu/matmul/matmul_helper.h) picks all three together:
it maximises the tile's arithmetic intensity

```text
AI = 2·mc·nc·kc / (mc·kc + nc·kc + mc·nc)
```

subject to four constraints on the tile itself:

1. **Aggregate L2** — the `num_threads` concurrent blocks' packed A and B fit
   half of the shared L2:
   ```text
   C = l2_shared / (2 · nt · esz)          kc · (mc + nc) ≤ C
   ```
2. **L1 prefetch residency** — the running `mr_max` rows of A plus the current and
   next `nr_max` columns of B fit L1, so the next B panel can be prefetched while
   the current one is consumed:
   ```text
   kc_l1 = snap32( l1 / ((mr_max + 2·nr_max) · esz) )
   ```
3. **Ceiling** — `mc ≤ MC_MAX = 768`, `nc ≤ NC_MAX = 768`.
4. **Panel grids** — `mc` on `MC_ALIGN = 24`, `nc` on `NC_ALIGN = 48`,
   `kc` on `KC_ALIGN = 32`.

Spending the L2 budget fully, the unconstrained optimum is closed-form:

```text
mc = nc = √C ,  kc = √C / 2
```

so the rule is `s = 2·isqrt(C)` for the total `mc + nc`, capped at `2·MC_MAX`
and floored at `MC_ALIGN + NC_ALIGN`, then split and snapped to the grids:

```text
mc_t = max(snap24(min(s/2, MC_MAX)), 24)
nc_t = max(snap48(min(s - mc_t, NC_MAX)), 48)
block_nt = 2 · nt
split_n :  mc = max(snap24(min(mc_t, max(M,1))), 1)
           nc_raw = balance_tile(N, nc_t, 48, block_nt)
else    :  mc = balance_tile(M, mc_t, 24, block_nt)
           nc_raw = min(nc_t, N)
nc = clamp_nc(round_nc_target(nc_raw, nr_max), nr_max, N)
```

The split side is the one the pool divides, so it is the one balanced; the other
spans whole and is only bounded by the ceiling and the shape. Both branches then
finish `nc` the same way: `round_nc_target` (down to a 48 multiple when the tile
is at least that wide, else to an `nr_max` multiple — that alone is already exact
for the panel grid) and `clamp_nc` into `[nr_max, N]`.

`balance_tile` is the fifth constraint, and the one that only exists because
blocks are handed out to a pool:

```text
cap_a = max(snap_down(min(cap, dim), align), align)  // largest legal tile
n_min = ceil(dim / cap_a)                    // fewest blocks the cap allows
n_blk = ceil(n_min / nt) · nt                // round the count up to the pool
tile  = round_up(ceil(dim / n_blk), align)   // the even share, on the grid
tile  = min(tile, cap_a)
tile  = max(tile, min(2·align, cap_a))       // efficiency floor
tile  = clamp(tile, 1, dim)
```

The pool target passed in is `block_nt = 2 · nt`, not `nt`: every worker gets
roughly two blocks — one to stay busy, a second to cover the tail when someone
finishes early (on a hybrid part an E-core worker always does). The residency
budget `C` above still uses `nt`, because only `nt` blocks are live at once. The
`nt <= 1` early return in `balance_tile` is API-level; the plan always calls it
with `block_nt >= 2`. The `2·align` floor stops a huge pool from shrinking `mc`
below its efficiency floor (header comment: on 1024×512×1024 at 20 workers, `mc`
48 runs 0.64 TFLOP/s and `mc` 24 runs 0.33, with the extra 21 blocks the whole
difference); it yields to `cap_a` when a very large pool cannot fit two alignment
units in the residency budget.

Rounding the block count up can pull the tile below what the budget allows —
on 8192 rows at 8 workers the budget's `mc_t = 504` becomes 32 blocks
(2 per worker) and `mc = 264`; at 4 workers `mc_t = 720` becomes 16 blocks and
`mc = 528` — so balancing trades some AI for even work distribution. What the
rule is *for* is the block count tracking the pool: 12/12/16/32 blocks for
1/2/4/8 workers on the 8192×8192×4096 table below, instead of the old 57.

With `kc` pinned (attention's path) the same code runs with `s = C / kc` in place
of `2·isqrt(C)` — capped at `2·MC_MAX` and floored at `MC_ALIGN + NC_ALIGN` as
above; the objective is monotonic once `kc` is fixed, so the tile takes the whole
budget — and the re-derivation below is skipped.

`kc` is re-derived from the `mc + nc` the routing actually produced — so a shape
that shrinks `mc` gets the freed budget back into `kc` — and clamped to the L1
bound, the dtype cap, and `K`:

```text
kc = snap32(clamp(min(C/(mc+nc), kc_l1, kc_cap, K), KC_MIN, K))
```

On the M4 (f32, `l2_shared` = 16 MiB, `l1` = 64 KiB), for M = N = 8192, K = 4096:

| nt | C | mc_t | mc | nc | kc | blocks | AI |
|---|---|---|---|---|---|---|---|
| 1 | 2 097 152 | 768 | 696 | 768 | 128 | 12 | 190 |
| 2 | 1 048 576 | 768 | 696 | 768 | 128 | 12 | 190 |
| 4 | 524 288 | 720 | 528 | 720 | 128 | 16 | 180 |
| 8 | 262 144 | 504 | 264 | 480 | 128 | 32 | 146 |

The 768 ceiling binds at `nt = 1`–`2` (via `mc_t`/`nc_t`); above that the L2
budget does, and from 8T the block balancing pulls `mc` down to 264.
**`kc` never leaves `KC_CAP_F32 = 128`** — `C/(mc+nc)` is 1432 at 1T and still 352
at 8T, so the unconstrained optimum is unreachable and the cap, not the budget,
decides `kc`. That is the deliberate cost of the shorter k-block (§2.2): the
three-heuristic scheme this replaced sat at a flat **AI 169** on every f32 shape
(`nc` pinned below its L2 target by a 1024 cap, `mc` a fixed 144), and the new
rule's AI beats that comfortably at 1T–4T but not at 8T, where the 2-blocks-per-
worker target pulls `mc` from 504 to 264. (`mc_t` is the budget target before
balancing; the table shows both so the block-rounding loss is visible.)

**Alignment.** `NC_ALIGN = 48 = lcm(12, 16)` is the `nr_max` grid across both
arches, so a 48-aligned `nc` decomposes into whole B panels; `MC_ALIGN = 24 =
lcm(6, 8)` is the `mr_max` grid, so a 24-aligned `mc` leaves no partial A panel
either way. The two differ because the panel lists do: 48 is the widest `nr_max`
the fp pack can be handed, while `mc` decomposes into `mr_max` panels — aligning
`mc` to 48 would only coarsen the even share `balance_tile` is trying to hit.

### 2.2 Per-dtype Kc cap

The formula above asks for `kc` in the high hundreds to thousands on every dtype,
because `esz` makes the model see more room than the kernel can actually use:

| dtype | `kc_cap` | Why the cap |
|-------|----------|-------------|
| f32   | 128 | Not a budget limit but a length limit — kept equal to f16's for one rule. The budget would allow 1432 here (§2.1), and `kc_l1` 512 on Apple. |
| f16   | 128 | Bounds the per-k-block fp16 accumulation error — **the aarch64 f16 kernel accumulates in f16** (x86 f16 accumulates in f32), so a longer k-block means a longer rounding chain before the f32 C read-modify-write. At K = 4096, kc 128 → 256 moved the worst deviation 0.183% → 0.230% of the output magnitude. |
| bf16  | 128 | aarch64 only; uses the f16 limit (the BFMMLA kernel accumulates in f32), `KC_CAP_BF16`. |
| s8    | 512 | Not a precision limit — the accumulator is int32, so `kc` cannot round. The formula predicts 1344–2048 here (`esz = 1` makes the model see 8× the room), and below this cap the budget term is what decides `kc`, so on a host where it never binds (a large shared L2) the plan reports the host's L2 rather than the rule's answer — at 1024² K=4096 s8, 16 MiB asks for 512 at every worker count while 2 MiB asks for 512 at 1–2T, 416 at 4T and 320 at 8T. Capping at 256 would make `kc` host-invariant; measured, it cost 3–13% on the s8 GEMM (worst at 10 threads on a deep K, where the shorter k-block buys a second C read-modify-write), so the cap stays at the tuned value. |

`KC_MIN = 128` is the floor: a shape too small to fill the budget still gets a
full 128-wide k-block (or `K` when `K < 128`). `kc = min(kc, K)` always holds, so
short reductions never pad.

`KC_F16I4 = 256` is declared as a placeholder for a future fp16×int4 path; nothing
reads it.

**On aarch64 (Apple M4: `l1` = 64 KiB) the L1 bound (§2.1 constraint 2) is
slack for every dtype**: the caps (128 fp / 512 s8) all sit below their own bound
(f32 would need 512, f16/bf16 800, s8 2048). It only binds on x86_64, where a
32 KiB L1D gives f32 `kc_l1 = 192`. It is kept as the prefetch-residency guard it
was specified as, not as the term that drives the choice.

**Attention shares the rule.** `resolve_tile_sizes` — which attention's
non-flash path calls for both GEMM1 and GEMM2 — wraps the same
`choose_tile_impl` (`matmul_helper.h:562`), passing attention's fixed kc
(`KC_F32`/`KC_F16` = 128) as `kc_fixed`; it passes `split_n = (N > M)` and the
same `block_nt = 2·nt` target as matmul. Flash attention is not affected: the
flash branch sizes its `Br`/`Bc` from `resolve_flash_tile_sizes`, which does not
read `NC_MAX`. Attention's `nc1` moved 1008 → 768 with the ceiling.

### 2.3 Mc, Nc and Kc are all derived

There is no fixed `MC_TARGET` any more. Every one of the three comes out of the
rule in §2.1; the only per-dtype inputs are `mr_max`, `nr_max`, `esz` and
`kc_cap`, and the only machine inputs are `l1_cache_size()` and
`l2_shared_cache_size()` (§3).

---

## 3. Runtime Cache Detection

The tile rule (§2.1) has exactly two machine inputs, both read here:
`l1_cache_size()` for the prefetch bound and `l2_shared_cache_size()` for the
residency budget.

### 3.1 x86_64: CPUID Leaf 4

Intel/AMD CPUs report deterministic cache parameters via CPUID leaf 4.
We iterate sub-leaves looking for the L1D (Level 1, type Data) and the L2
(Level 2, type Data or Unified):

```text
Size = Ways × Partitions × LineSize × Sets
```

Each field is decoded:
- Line size: `(EBX[11:0] + 1)`
- Partitions: `(EBX[21:12] + 1)`
- Ways: `(EBX[31:22] + 1)`
- Sets: `(ECX + 1)`

### 3.2 aarch64 — OS Queries

AArch64 has no CPUID, so [cpu_features.cpp](../src/detail/cpu_features.cpp) asks
the OS, per platform:

- **Linux:** L1D from `getauxval(AT_L1D_CACHESIZE)`, else
  `sysconf(_SC_LEVEL1_DCACHE_SIZE)`, else the sysfs cacheinfo entry at level 1
  with type `Data`; L2 from `getauxval(AT_L2_CACHESIZE)`, else
  `sysconf(_SC_LEVEL2_CACHE_SIZE)`, else sysfs cacheinfo level 2 (parsing the
  K/M/G suffix from the `size` file).
- **Windows ARM64:** `GetLogicalProcessorInformation`, first matching
  `RelationCache` with `Level == 1 && Type == CacheData` for L1 and `Level == 2`
  for L2 (a single pass, because the list is not guaranteed to be level-ordered).
- **macOS:** `sysctlbyname("hw.l2cachesize")`, plus `hw.l1dcachesize` for the L1
  and `hw.perflevel0.l2cachesize` for the shared L2 (below).

**Apple's `hw.l2cachesize` is the efficiency cluster's L2** — 4 MiB on an M4,
against 16 MiB on the performance cluster — so the residency budget would size
itself against a cache four times smaller than the one the work runs in.
`l2_shared_cache_size()` is the accessor that asks for the P cluster explicitly
(`hw.perflevel0.l2cachesize`) and falls back to `l2_cache_size()` where the two
cannot differ. `hw.l1dcachesize` has the mirror-image property: it reports the
*E* cluster's L1D (64 KiB vs the P cluster's 128 KiB), which is the useful one
because workers land on either cluster and a working set sized for the bigger
one overflows on the E cores.

Two fallbacks, both deliberately conservative: 32 KB for the L1 (typical x86 L1D)
and 256 KB for the L2 when every query fails; on the AArch64/Linux path that
detects no L1 at all (some Android kernels hide the hierarchy and answer 0 from
sysconf) the L1 floor is raised to 48 KiB, while L2 keeps 256 KiB. Under-
provisioning only costs reuse; it never over-subscribes the scratch.

---

## 4. Cross-Platform Micro-Kernel Panel Sizes

`MR_LEVELS = 4` in `matmul_helper.h`: every M ladder has four rungs, with a `0`
terminator where an arch stops early (aarch64 float) or a live rung (x86's
2-row level). `mr_max` / `nr_max` are the head of each ladder and feed §2's tile
rule.

### 4.1 x86_64 (AVX2 / FMA / F16C)

| dtype | mr (largest→1) | nr (largest→1) | Rationale |
|-------|---------------|---------------|-----------|
| f32   | {6, 4, 2, 1}  | {16, 8, 1}    | 16 YMM regs; at nr=16 the 6-row tile holds 12 accumulators + 2 B + 2 A vectors — all 16 ymm, so a taller rung would spill. The 2-row rung is what a batch of 2 rides. |
| f16   | {6, 4, 2, 1}  | {16, 8, 1}    | Same YMM budget; F16C converts on load, accumulation/clamp/C add are fp32. |

### 4.2 aarch64 (NEON)

| dtype | mr (largest→1) | nr (largest→1) | Rationale |
|-------|---------------|---------------|-----------|
| f32   | {8, 4, 1, 0}  | {12, 4, 1}    | 32 NEON regs; mr=8, nr=12. |
| f16   | {8, 4, 1, 0}  | {16, 8, 1}    | Accumulation, clamp and C add are all in f16, so nr is wider (16). |
| bf16  | {8, 4, 1, 0}  | {16, 8, 1}    | aarch64 only (`GEOM_BF16`); same rungs/panel width as f16, B uses the BFMMLA k-group layout. `packs_a_always` — no direct-A route. |

### 4.3 Panel decomposition — panel count first

The N side is uniform `nr_max`-wide panels walked by `for_each_n_panel` in
`matmul_helper.cpp` / `matmul_helper_i8.cpp`; the packer takes the live width, so
a partial last panel zero-fills the dead columns. When `nc` is a multiple of
`NC_ALIGN = 48 = lcm(12, 16)` every `nr_max` (16 on x86, 12 or 16 on aarch64)
divides it and all panels are full.

The M side is `walk_levels` in
[matmul_pack_walk.h](../src/backend/cpu/matmul/matmul_pack_walk.h) (int8 uses the
same walk through `walk_levels_exact`). It is no longer a greedy largest-first
loop; it minimizes three costs in order:

1. **Panel count** — each M panel re-streams the whole B side, an order of
   magnitude above any row cost;
2. **Duplicate rows** — the float kernels alias rows past the live count onto the
   last live row, so a short panel costs at most one redundant row;
3. **Widest kernel** — ties go to the wider kernel.

Only the level-0 count is searched, and only a couple of steps below greedy; the
tail is built largest-first, exact for int8 (`walk_levels_exact`) and folded for
the float packers (`tail_panels`): 4+1 becomes one 6-row panel, 1+1+1 one 4-row
panel, so 8 rows is 4+4 rather than 6+1+1, and 3 rows rides the 4-wide kernel
(one B pass instead of two/three). On the x86 `{6,4,2,1}` ladder the walk yields
1, 2, 4/3, 4, 6/5, 6, 6+1, 4+4 for 1..8 rows (panel width / live rows).

`num_panels_max()` in `matmul_helper.h` is the sizing primitive for packed A
(§1.4), because the quotient-chain decomposition is not monotonic in `mc`: with
the aarch64 `{8,4,1}` ladder, 24k − 1 rows need 3k + 3 panels while 24k need 3k.
`num_panels()` remains as its closed-form unit-test comparator.

---

## 5. Micro-Kernel Dispatch

Two dispatch families per dtype:

### 5.1 mma_direct (A unpacked)

```text
C[mr][nr] += A[mr][Kc] × B[Kc][nr]
```

A is row-major with stride `lda`; B follows the `ldb` convention below. The kernel
broadcasts a single A element per K-step and multiplies it against a vector of B,
accumulating into registers. Used when A does not need packing (int8 and aarch64
bf16 have no direct-A route).

### 5.2 mma_pack (A packed)

```text
C[mr][nr] += A[mr][Kc] × B[Kc][nr]
```

A is interleaved (`A[k × mr + m]`, i.e. `A[m + k × mr]`); B is packed contiguous
(or raw via `ldb`). Both inputs are contiguous in the k-dimension when B is packed,
enabling fully vectorized inner loops with no strided access.

**B's `ldb` has three forms** for both entry points (see `matmul_helper.h`):
- `ldb == -1`: the panels this call packed — the kernel walks the whole N side
  itself, slots advancing by the aligned stride;
- `ldb < -1`: a caller-prepacked blob, one panel per call, panels `-ldb` apart
  (only the 1-row rung takes two panels per call and reads the caller's stride);
- `ldb > 0`: the caller's own row-major matrix (`K` rows `ldb` apart, N
  contiguous), read in place; the partial last panel is packed into `stage` for
  the float packers (aarch64 bf16 handles the tail directly).

**Bias seeding.** `tile_mma_pack` / `tile_mma_direct` take `bias` (one value per
M row) or `col_bias` (one per N column), which seed the accumulator instead of
reading C; the caller passes them only on the first k-block (`zero_mode` is
ignored and the tile is built). The M kernels are templated on
`<MR, zero_mode, seed>` with `seed` 0 = none, 1 = row bias, 2 = column bias.

### 5.3 Kernel Selection — Dispatch Tables

`matmul_helper.cpp` holds no macro-generated kernel names. Each micro-kernel is a
plain named function template in its arch header (e.g.
`mma_pack_mr_nr16_mrxncxkc_f32<6, Z, Seed>`, `pack_trans_n6_f32`), and the file
selects between them with `constexpr std::array` **dispatch tables** of function
pointers: LHS `pack_trans_*_fn` / `pack_copy_*_fn`, per dtype (plus bf16 on
aarch64), each a `std::array<PackFn<T>, MR_LEVELS>` per presentation:

```cpp
constexpr std::array<std::array<PackFn<float>, MR_LEVELS>, 2> pack_trans_f32_fn = {{
#ifdef NNOPS_ARCH_X86_64
    {pack_trans_n6_f32, pack_trans_n4_f32, pack_trans_n2_f32, pack_trans_n1_f32},
    {pack_trans_n16_f32, pack_trans_n8_f32, nullptr, pack_trans_n1_f32},
#elif defined(NNOPS_ARCH_AARCH64)
    {pack_trans_n8_f32, pack_trans_n4_f32, pack_trans_n1_f32, nullptr},
    {pack_trans_n12_f32, pack_trans_n4_f32, nullptr, pack_trans_n1_f32},
#endif
}};
```

The RHS packer is the single widest panel entry (`[1][0]`, `nr_max`-wide, called
with the live width); the LHS tables are indexed by the panel level from
`walk_levels` (§4.3). `zero_mode` and `seed` are compile-time template arguments:
`dispatch_mma_pack` / `dispatch_mma_direct` pick among the instantiated
`mma_pack_fns_*<Z, S>` / `mma_direct_fns_*<Z, S>` tables at the outer call, never
inside the k loop. int8 has the same structure in `matmul_helper_i8.cpp`
(`pack_trans_i8_lhs` etc., 3 rungs, `walk_levels_exact`).

Because the tables are per-arch, the `#ifdef NNOPS_ARCH_*` blocks appear
**throughout** matmul_helper.cpp (one per table initializer), not only at the top
of the file.

---

## 6. Epilogue Handling

| Epilogue Type | Implementation |
|---------------|---------------|
| None | Clamp to `(-inf, +inf)` — the `min_clip`/`max_clip` defaults, folded into the MMA kernel (no-op clamp). |
| Relu | `min_clip = max(min_clip, 0)` — folded into the MMA kernel when no in-place pass runs. |
| Relu6 | `min_clip = max(min_clip, 0)`, `max_clip = min(max_clip, 6)` (composes with the descriptor's own bounds) — folded into the MMA kernel when no in-place pass runs. |
| Gelu / GeluExact / Sigmoid / Tanh / Silu / HardSwish / LeakyRelu / Elu (+ Q→DQ round trip, clip, qdq) | Applied in place per tile by `epilogue_inplace`, once that tile's last k-block has completed; `epilogue_inplace_fast` specializes HardSwish and Silu. |

`matmul_dispatch_impl` (not `matmul_cpu`) folds the two pure-clamp activations
into `min_clip`/`max_clip` before dispatching, so the kernel never branches per
element for them. `kblock_clamp` returns `±inf` for every k-block except the last,
and also returns `±inf` whenever `has_inplace_epilogue()` says the in-place pass
owns the epilogue — so the clip is never applied twice: partial sums accumulate
unclamped, and only the finished tile is clamped/activated once.

`has_inplace_epilogue` skips the in-place pass only for `None` and for a plain
`Relu` with no QDQ round trip (`epilogue_is_active` false, or `type == Relu &&
qdq_scale <= 0`). `Relu6` is active and therefore *always* runs the in-place pass
(it clamps there once, with the MMA clamp disabled for that tile); the earlier
"folded and clamped again" redundancy is gone because `kblock_clamp` now returns
`±inf` whenever the in-place pass is scheduled. A `Relu` carrying a QDQ round
trip also runs the pass (the store cannot express the round trip).

Everything else runs through `apply_epilogue` / `apply_epilogue_vec` in
[simd_epilogue.hpp](../src/backend/cpu/simd_kernel/simd_epilogue.hpp). This is not
a second pass over C: it happens inside the same tile loop, per `(m, n)` tile, at
`last_k`, so the values are still hot.

Beta scaling (`C = A×B + beta×C`) is fused too: `tile_scale` applies `beta` at
`k == 0` for `beta ∉ {0, 1}`, and `zero_mode` lets the first k-block skip the C
load entirely when `beta == 0`. An optional fp `[N]` bias is folded into the same
first k-block: when `beta == 0` and `N` is panel-aligned it becomes the
accumulator seed (`col_bias`, passed on the first k-block only), otherwise
`tile_scale_add_bias` primes the tile with `beta·C + bias`. `residual_pre_activation`
substitutes `beta = 1` (the pre-activation residual order) and primes the bias on
top of the old C.

The int8 integer route folds only the epilogues expressible on the int32
accumulate (`int_domain_epilogue` in `matmul_i8.cpp`): identity, or `Relu` as a
max on the int32 pre-activation (no upper clip, no QDQ round trip). Any other
epilogue (a real clip, Relu6, a folded activation, a QDQ round trip, an f32 bias
on an s8/u8 destination) routes to the dequantizing `DqRoute`, whose fp write-back
requantizes on the store. On the integer path, the output pass is fused exactly
like fp's: `int8_epilogue_tile` runs inside `matmul_tile` at `last_k`, on the tile
the last k-block just produced, and does compensation, the int32 bias, `Relu` and
(for an s8/u8 output) requantization in one vectorized row walk
(`int8_epilogue_row_s32`, `int8_epilogue_row_bias`, `int8_epilogue_row_quant<TOut>`
in [simd_epilogue.hpp](../src/backend/cpu/simd_kernel/simd_epilogue.hpp)). The bias
is `int32` on an integer destination — the same units as the compensated
accumulate — which is also the reason it fuses here rather than in a separate
sweep: there is nothing to dequantize twice. Ops can supply a row bias
(`Int8EpilogueParams::bias`, also used for the folded per-tensor-zp row term) or a
per-column bias (`col_bias`, MatMul's `[N]` bias / Conv2D's `[OC]`). Only the
destination pointer moves per batch element, so the parameters
(`Int8EpilogueParams`) are built once per call; Conv2D reuses the same tile
function by passing its oc-block as the row range.

The one thing that cannot be tile-local is the **reduction** input: the
compensation needs `r_a[m] = Σ_k A[m,k]` and `r_b[n] = Σ_k B[k,n]` over the
*full* K, so they must be complete before the first tile finishes. They stay a
pre-pass (`compute_int8_reductions`, kernels in
[simd_int8_reduce.hpp](../src/backend/cpu/simd_kernel/simd_int8_reduce.hpp)),
one sweep of A and B, 0.03 ms of a 2.6 ms call at 1024×512×1024. Folding them
into the packers is the only way to remove that sweep, and it would either
duplicate the A sum across every N-block task or need per-task scratch.

Both passes are **skipped whenever they are the identity** — no A shift left to
withdraw and zero points of zero (`matmul_int8_compensate` then returns the raw
accumulator unchanged); an integer destination or an activation does not stop
them being the identity. In the tiled skeleton the gates are two independent
flags, `sweep_a` (row half, from `zp_b`) and `sweep_b`/`col_term` (column half,
from `a_bias_offset + zp_a`), plus `fold_row` when a per-tensor `zp_b` folds the
row half into a per-row int32; `int8_ep` only says the output pass runs (always
true on the dequantizing route). Before that gate existed they were a separate
sweep of A and B plus a scalar pass over all of C, and at shallow K they dominated
the call (K=128 was 111 of the kernel's ~570 GOPS). Worth checking the same
recursion whenever an epilogue grows a branch that is a no-op for the default
attributes.

The output pass and the reduction sweep are gated separately, because a bias is
its own reason to run the first and no reason at all to run the second: an s32
output with a bias and no zero points runs `int8_epilogue_row_bias` — add the
bias in place, no reductions, no recompute of the compensation. The sweep asks
the same question the dq route asks (`dq_needs_compensation`): an integer
destination alone is not a reason to sweep, so a symmetric s8 W8A8 setup
requantizes straight from the raw accumulate. Measured on `matmul_i8_out_decode`
(8×4096×4096, 1T): 65.6 → 83.5 GOPS, and `linear_int8_int_out` M=1 went
23.8 → 29.1 GOPS for the s32 destination, i.e. the sweep had been paying for a
full extra read of B on every call whose zero points were all zero.

Conv2D's int8 route applies the same split one step further, and it is worth
copying wherever a compensation is available in pieces. Of its two products,
only `−(a_bias_offset + zp_a[m])·r_b[n]` is per column; `−zp_b·r_a[m]` and
`k·zp_a[m]·zp_b` are per output channel, so they are computed once per call and
folded — into the bias on an integer destination, into an int32 row offset
(`DqEpilogueParams::row_off`) on the fp one, whose bias is fp and cannot carry
them. That is what MLAS does at prepack time
(`column_sums_[oc] = bias[oc] − ΣW[oc]·zp_fixup`, qlinearconv.cc:207), and it
leaves the integer epilogue as `raw + bias`, `Relu`, requant: no per-element
compensation, and `r_b` swept only when the weight's zero point is asymmetric
(`conv2d_i8_act_zp_ab`, activation zp 128 vs 120, is the guard). Measured on
`conv2d_i8_out_*` (u8 act, symmetric weights), the s8 destination went from
1.18x/1.53x/1.77x the f32 one at 1/4/8T to 1.00x/1.00x/1.01x — the destination
type had been paying for a full `r_b` pass over the im2col matrix per oc-block,
which is bandwidth every worker competes for, so the gap grew with the pool.

MatMul's dq and integer routes now do the same, with the halves as separate
flags instead of one gate: `DqEpilogueParams::compensate` is
`−(r_a − k·zp_a)·zp_b[n]` and reads only `r_a`, `col_term` is
`−(a_bias_offset + zp_a)·r_b[n]` and reads only `r_b`, and each reduction is
swept only for its own half (`compute_int8_reductions` skips a null
destination, which also drops that dispatch). Which halves are live is a
property of the zero points, not of the destination type: a u8 activation
against symmetric weights has `col_term` alone, an s8 activation against
asymmetric weights has the row half alone, and a fully symmetric W8A8 setup has
neither — that last one is unchanged (it never swept), but the middle cases used
to read the whole other operand for nothing. Where `zp_b` is per-tensor the row
half is a row constant, so it is folded once per row into `row_off` (fp
destination) or into the per-row `bias` slot (integer destination, whose own
bias is per column) and `compensate` is cleared; a per-channel `zp_b` cannot
fold and keeps the per-element term. Interleaved medians of 3 rounds,
`matmul_dq_weight_zp_ab`: the u8/symmetric arm 363 → 375 GFLOPS at 256³ 1T,
453.6 → 463.8 at 1024×512×1024 1T and 814 → 827 at 4T (dropping the `r_a`
sweep); the s8 + per-channel-asymmetric arm 447.4 → 456.9 at 1T and
812.5 → 891.5 at 4T (dropping the `r_b` sweep, +9.7%); the per-tensor-zp arm
450.9 → 455.4 at 1T (the fold), with null controls ≤ 1.5% except the 4T rows.
Note the per-tensor fold only applies when B carries no per-channel zp *array* —
a checkpoint that stores one zp per channel, even all equal, keeps the
per-element path, and scanning for uniformity is not worth it.

**A second `ctx.cpu.run` for a small reduction is expensive.** `r_a` (one SIMD
pass over the weight panel) used to run on the pool, on top of the tile
dispatch. With a pool that spawns per `parallel_for` that dispatch grows with
the thread count: the same 3x3 convolution read 0.678 ms at 1T either way, but
1.18x at 2T and 1.9x at 20T versus the same call with the zero point the packer
already removes (`conv2d_i8_act_zp_ab`). It is serial now — the pass is a
fraction of the panel traffic the A pack already streams — and the arms match at
every thread count. Anything sized like this (a few hundred KB, a few tens of
microseconds) belongs in the caller's thread, not in a dispatch of its own.

The fusion's measured value is modest: on s8→s8 with per-tensor scales, 256³
went 0.120 → 0.108 ms/call at 1T and 1024×512×1024 was flat (2.59 → 2.60 ms).
The pass was compute-bound on the requant, not on the C re-read, so removing
the second sweep of C did not buy much; the win is structural — one dispatch
instead of two, no full-M×N pass.

The requant itself is **f32, not f64** (`matmul_int8_requant` in
`simd_epilogue.hpp`): convert, multiply by `(s_a · s_b) / s_out` (the association
ORT's `QLinearConv` uses; folding the scales differently rounds differently at a
tie), clamp inside `[min − zp_out, max − zp_out]`, round to **nearest-even** (ONNX
`QuantizeLinear` order: round the quotient, then add `zp_out`), add `zp_out`, and
saturate through the two packs (`_mm_packs_epi32` + `_mm_packs_epi16` /
`_mm_packus_epi16` on x86; `vcvtnq_s32_f32` + `vqmovn`/`vqmovun` on aarch64).
The f64 form needed half the vector width per instruction and a
seven-instruction `std::round` emulation, and cost ~1 ns per output element —
more than the GEMM itself at 256³. Measured after the f64→f32 switch: 256³
0.68 → 0.92 of the s32 rate, 1024×512×1024 0.79 → 0.96, Conv2D 3x3 1.27 → 1.15x
an f32 destination, pointwise 1.37 → 1.11x. (Rounding was later moved from
half-away-from-zero to nearest-even to match the ONNX QDQ contract across every
integer path; the f32 product is exact below 2^24 and the mantissa above it only
shifts the result inside one output step.)

### 6.1 fp activations → int8 GEMM → fp output (W8A8, offline parameters)

The deployment shape: the activation quantization parameters are calibrated
offline, A arrives as f32/f16 carrying them in its `QuantParams` (PerTensor or
PerToken), B is s8 with a per-output-channel scale, and C must come back in A's
dtype. `is_fp_quant_matmul(a, b, a_qp)` is the predicate (`include/nnops/ops/matmul.hpp`);
`matmul_dispatch_impl` sends the pair to `matmul_dispatch_quant` →
`matmul_dq_from_fp` → `matmul_dq<T>` (`matmul_i8.cpp`).

```text
A_q[m,k] = clamp(rne(A[m,k] · (1/s_a[m]) + zp_a[m]), qmin, qmax)   // s8 or u8
acc      = Σ_k (A_q[m,k] + u8_shift) · B[k,n]                     // the int8 MMA
C[m,n]   = ep(clamp(acc · s_a[m] · s_b[n], min_clip, max_clip))   // f32 math
```

Three pieces, and only the first is new machinery:

1. **The quantize pass** (`quantize_activation<T>`) reuses
   `quant_kernel::quantization` — per-row scale, per-row-or-null zero, multiply
   by `1/scale`, round nearest-even, add zero, saturating pack (ONNX
   `QuantizeLinear` order; f32 and f16/bf16 overloads on both arches). It
   slab-splits rows over `ctx.cpu.run`, so it costs 0.031 ms of a 2.3 ms call at
   1024×512×1024 (1.3%) and ~17 Gvalues/s at 1T.
2. **The GEMM is the existing int8 route.** The trick that makes this free:
   `matmul_dq` describes A_q as a compact s8/u8 `TensorView` with *A's shape and
   A's QuantParams* — the same view shape it hands to the plan, and the same one
   it materializes when the pack has to read it. `get_matmul_plan`, the batch
   walk, `lda`, `compute_int8_reductions` and — critically —
   `a_biased`/`a_bias_offset`, which come from the *target* dtype, are then all
   correct with **zero plan changes**. Never derive the pack bias from the
   original fp A: on x86 that loses an XOR and on aarch64 adds one, and every
   output is wrong. That is what `R::a_eff_type(attrs, a)` exists for: on the
   fused route it answers `attrs.act_quant_dtype`, everywhere else
   `a.data_type()`.
3. **The epilogue** is `dq_epilogue_tile<TOut>` (in
   [simd_epilogue.hpp](../src/backend/cpu/simd_kernel/simd_epilogue.hpp)),
   modelled on `int8_epilogue_tile`: same compensation, then
   `float(acc) · (s_a·s_b)` in f32, then clip, then `apply_epilogue`. All
   indices are absolute columns, so it works unchanged for the N-split.

The order matters: **clip cannot be folded into the MMA clamp**, because the MMA
clamps the int32 accumulate while the clip applies after dequantization — even
`Relu` has to run in the epilogue. `DqRoute<TOut, AIn> : I8Route`
(`matmul_i8.cpp`) therefore sets `always_epilogue = true`, `c_base()` always
returns the int32 accumulator (the output is fp, so it cannot accumulate in
place), and `extra_workspace` is `M·N·4` unconditionally.

Per-token arrays are indexed by A's **global** row, so the per-batch refresh uses
`row_base = a_offset / lda` (batch strides are whole rows). A broadcast A lands
at row 0 of the array, which is what the reference does too.

The same route serves the "A is already quantized, give me fp out" case
(`output_dtype = f32/f16` on an s8/u8 A): no quantize pass, everything else
identical.

Measured (Release, 20 logical cores, `bench_matmul matmul_dq_*`). The point
cases pin one shape each; `matmul_dq_size_sweep` / `_tb_size_sweep` /
`_f16_size_sweep` / `_rect_sweep` replay the same square ladder as
`matmul_i8_size_sweep` (plus the N-split, deep-K and 1-row corners) so the two
tables read side by side, and `matmul_dq_vs_fp_sweep` prints dq/dense per size:

At 1024×512×1024, 1 thread:

- dq, per-token, f32 activations: **~460 GFLOPS** (457.9 median of the A/B rows)
- same-shape `matmul_i8_nn_large`: 540 GOPS — dq is **85%** of int8
- dense f32 B over the same A: 142 GFLOPS — **dq/dense = 3.2**
- dense f16 B at 4T: 293 GFLOPS against dq's 957 — **dq/dense = 3.3**; a B that
  is only half as wide saves less on paper, but the f16 dense route scales
  worse across threads, so the measured ratio holds
- the quantize pass on its own: 1.3% of the call

**The reduction sweep is conditional.** The compensation is the identity when
`a_bias_offset + zp_a == 0` for every row and every `zp_b == 0`, which is the
ordinary symmetric s8 W8A8 setup; `dq_needs_compensation()` answers exactly this
question for the fused-A gate, and in the tiled skeleton both sweep flags stay
false (`sweep_a` from `zp_b`, `sweep_b`/`col_term` from
`a_bias_offset + zp_a`), so `compute_int8_reductions` is skipped entirely while
`int8_ep` keeps the dequant output pass running, and the row pass drops both
loads. Measured on the same instrument by flipping that one condition: **+3%** at
1024×512×1024 and **+13%** at 256³ on one thread, and one fewer `ctx.cpu.run`
per call, which in the bench harness is worth another ~20-30% at 4T because
`SimplePool` re-spawns its workers every call. A u8 activation with `zp_a = 128`
keeps the column sweep on x86 (`a_bias_offset = 0`, `coef_rb = 128`); on aarch64
the A-pack shift is −128 (`a_bias_offset = −128`), so `a_bias_offset + zp_a == 0`
and the sweep is skipped there too.

The m-ladder (K=N=2048, dq/dense) goes 1.9, 1.5, 3.1, 3.2, 3.6, 3.5 at M = 1, 4,
16, 64, 256, 1024. At M ≤ 4 both routes are weight-streaming bound and the dq
side wins only on B's width — 4 MB against 16 MB — because it has no GEMV
kernel and runs the tiled GEMM for a handful of rows; that is also where
dropping the reduction sweep helps most. From M=16 up the int8 FLOP rate takes
over and the ratio settles near 3.5. High-thread columns sag for *every* route
in that harness (SimplePool spawns workers per call); read the 1T column.

One more harness trap, measured while writing this: under sustained 4T load this
host enters throttled episodes lasting seconds, during which **both** routes in
an A/B read 4-5x slow, so whichever row happens to be in flight takes the hit.
With all four A/B rows in one process the f16 row (last) read dense 55 / dq 145
in three consecutive runs; moved to the front it read 241 / 646, and the row
that ended up last sagged instead. That is why `matmul_dq_vs_fp_ab_nn`, `_tb`
and `_f16` are separate registrations — run each in its own process when the
multi-threaded numbers matter. 1T rows are stable in any layout.

**The quantize pass is fused into the A pack** when nothing else needs A_q: no
compensation (`dq_needs_compensation() == false`), an M-split (`!plan.split_n`),
and an untransposed A. Then `DqRoute<TOut, AIn>` is instantiated with
`AIn = float/half` (`DqRoute<T, T>`), `matmul_dq` passes the *fp* `a` to the
dispatcher, and `pack_a` calls `tile_pack_quant_lhs_i8`: each panel row is
quantized into a ~4 KB stack buffer (`MR_MAX_I8 × (KC_CAP_I8 + 8)`, ≤ 8 × 520
bytes; `pack_quant_lhs_i8_impl`) and then handed to the ordinary
`pack_trans_i8_lhs[level]` kernel, so the panel bytes and the rounding are
identical to quantize-then-pack — every dq test compares bit for bit
against `reference::matmul_dq_ref`, and `matmul_dq_shape_sweep_symmetric` runs
the whole tiling-boundary table through this route (the non-symmetric sweeps pin
the materialized one). The stack copy stays in L1; what disappears is the full
M×K write plus its read, the scratch block for A_q, and the `ctx.cpu.run` that
used to carry the pass.

Three gates, each with a reason:

- **no compensation** — the sweep is the only other reader of A_q, and the pack
  cannot accumulate `r_a` per row without per-task scratch. A non-zero `zp_a`
  or `zp_b` keeps the materialized route.
- **M-split** — under `split_n` the same A row is packed by every N-block task,
  so the fusion would quantize it `nt` times instead of once.
- **untransposed A** — the transposing pack is the one that maps M×K to panels;
  `matmul_dq_from_fp` returns `Status::unsupported` for `transpose_a` outright
  (the dq route has no transposed-A kernel; it does not fall back to the
  reference).

Measured with the same instrument (an interleaved A/B, 8 rounds per config,
1024×512×1024 f32): **1T 455→461 (+1%)**, 2T 710→740 (+4%), 4T 978→1115
(+14%), 8T 936→1119 (+20%). At 256³ on one thread it is a wash (±1%). The
shape of that curve is the point: the arithmetic saved is small (1.3% of the
call), but the extra `ctx.cpu.run` is not, and `SimplePool` re-spawns workers
per call — so the fusion is worth about one run's worth of overhead, which only
multi-threaded measurement shows.

### 6.2 Quantized Conv2D — implicit GEMM over NHWC

Conv2D is channel-last only (`NHWC` activations, TensorFlow `HWIO` weights); the
old channel-first route is gone. The quantized route is the same implicit-GEMM
product as the float route — **M = pixels, N = oc block, K = karea × ic block,
tap-major; A = the activation tile, B = the packed s8 weight** — in
[conv2d_implicit_gemm_i8.cpp](../src/backend/cpu/conv/conv2d_implicit_gemm_i8.cpp).
`conv2d_implicit_gemm_kernel` calls the shared `conv2d_gemm_run` driver in
[conv2d_implicit_gemm.cpp](../src/backend/cpu/conv/conv2d_implicit_gemm.cpp);
the plan (`Conv2DGemmPlan`, built by `make_plan` in the shared file) and the
scratch arena (`gemm_scratch_layout`) are shared with the float leaf
(`conv2d_fp_impl` vs `conv2d_quant_impl`). For a quantized weight the plan grows
per-slot fields: `acc_size` (the int32 accumulator tile set), `pack_size` /
`stage_size` (per-slot B panels / tap-major staging), `orig_size` (add_to
residual), plus the shared `quant_size` (activation plane), `shared_elems`
(shared packed B) and `a_pack_stride` | `a_size` (packed-A panels at the front
of the slot's A region). The decomposition is `(batch, group) × oh_chunks ×
oc_chunks`; output tiles are disjoint, so the route is bit-identical to serial.

Activation handling (`I8ConvCtx::kFpAct` = f32/f16 activations, `kU8` = u8;
`c.d = u8a ? -128 : 0`, `c.xr = u8a ? 0x80 : 0`):

| activation | built by | byte plane | gather |
|---|---|---|---|
| s8 | no plane (`quant_size == 0`) | read in place | pointwise reads the row directly; else `tiled_im2col_i8` (copy) |
| u8 | plane when pointwise or SME (`quant_size > 0`); else none | `materialize_plane`: XOR 0x80, `zp_x + d` | `tiled_im2col_i8` (plane: `xr = 0`, pad = `zp_x + d`; no plane: `xr = 0x80`, pad = `zp_x`) |
| f32 / f16 | `materialize_plane<TAct>` once per call (`quant_kernel::quantization` with `zero = zp_x + d`) | dense `[N][IH][IW][IC]` s8 plane at the arena head | `tiled_im2col_i8` (copy) |

`materialize_plane` (in `conv2d_implicit_gemm_i8.cpp`) writes the dense
`[N][IH][IW][IC]` byte plane at the front of the scratch (`plan.quant_size`,
shared across slots). The first attempt quantized inside the im2col gather
instead and measured badly: the gather runs once per pixel tile and again per oc
block in the fallback nest, so the conversion repeated with the tiling while a
single linear pass does not, and with no dense plane in hand a 1x1 conv could not
take the pointwise route. Materializing made the fp route **indistinguishable
from u8** (`f32act/u8` = 0.98–1.05 below) where the gather-time version ran
1.3–3.7x the u8 time.

Two costs remain, and both are visible only in the multithreaded numbers:

- the plane is a second memory pass (read 4 bytes, write 1, read 1 back). At 1T
  it is ~0.3% of a layer; the GEMM hides it.
- the pass is not free at 4T: planes up to `kInlineMax = 1 << 19` elements run on
  the calling thread, because a second `ctx.cpu.run` on this host is ~100 µs (the
  pool re-spawns its workers per run) against ~10 µs for a 200k-element pass;
  only larger planes split over the pool (`materialize_plane`). Measured in the
  earlier `conv2d_i8_fpact_vs_fp_sweep`, `f32act/u8` sums to 1.00x at 1T and
  1.04x at 4T (worst layer 1.14x) — every plane the sweep produces is below the
  split, so those rows are the inline cost.

Conv still differs from MatMul here in *where* the conversion happens: MatMul's
A is the original tensor, so its pack fuses the quantize
(`tile_pack_quant_lhs_i8`); Conv's A is the gathered im2col tile, and quantizing
inside the pack would mean materializing the fp tile at 4 bytes/element for every
(pixel tile, oc block). The gather instead reads the pre-shifted byte plane (or
shifts a pre-quantized u8 source on the way in).

**Kernel-side traps**, in the order they bite:

- **The column-inner fast path requires the whole K in one ic block and B panels
  in hand.** A quantized weight normally computes its whole K in one `icn_block`
  (`conv_packed_weight`: `(unit_1x1 || quant) ? ic_per_group`, except a huge
  multi-tap group with `ic_per_group·karea > 6144` splits K to keep a B panel
  near L2), so `run_i8_task` has two nests: when `icn_block >= ic_per_group` and
  the packed B panels exist (a prepacked or shared pack), it loops pixel tiles
  outermost, packs A once per tile (`i8_pack_a`) and runs every oc block of the
  task against that one tile; otherwise it falls back to the oc-chunk-outer /
  ic-block-inner / pixel-inner nest, which packs B per (oc, ic) block
  (`pick_i8_b`) and accumulates the per-tile `acc_buf` across ic blocks. Do not
  move the A gather into the oc loop of the fast nest — it would redo the gather
  and pack for every oc block.
- **`tile_mma_pack_i8` now takes `zero_mode`** (`true` only on the first ic
  block; the fast path's single-K call is `icn == 0`), so the accumulator is
  built rather than read on the first block.
- **`dq_epilogue_tile`'s `p.k` is the full K** (`ic_per_group·karea`, `c.k_full`),
  never the last ic-block's `kdim` — the compensation is a multiple of it; the
  per-pixel row sum `r_a` likewise comes from `compute_i8_ra` over the full K
  (the gather's shift comes back out).
- **The fused store covers only the simplest epilogues.** `epi_i8_kern` (NEON/x86)
  uses `tile_mma_pack_i8_epi` when the destination is integer, there is one ic
  block, `groups == 1`, no compensation/column term, no residual and a per-tensor
  epilogue (None/Relu; x86 adds HardSwish + QDQ tail); SME uses
  `tile_mma_pack_i8_sme_epi(_i8)`. Everything else runs `i8_epilogue`, which calls
  `int8_epilogue_tile` (integer destination not needing the value domain) or
  `dq_epilogue_tile` (fp destination, or `fp_stage`: an integer destination whose
  epilogue needs fp or that carries an f32 bias). The pass indexes **rows as
  pixels and columns as output channels**: `m0 = 0`, `ldc = ocn_block`, `mc` rows
  × `ocnc` columns, `ldc_out = OC`. Activation scale/zero point are per-tensor
  scalars (`s_a_scalar = s_x`, `zp_a_scalar = zp_x`); weight `s_b`/`zp_b` and the
  int32/fp bias pointers are pre-offset by `g·oc_per_group + ocn`; `r_a` is the
  per-pixel tile from `compute_i8_ra`, and `r_b` is the per-output-channel sum
  (`r_b_all` + offset; see `i8_epilogue` / `i8_build_oc_cols`).
- **u8 is coordinated through `d` and `xr`**: `c.u8a` (from the quantization
  target: `act_quant_dtype` for an fp activation, the activation's own dtype when
  pre-quantized) sets `d = -128` and the raw-input gather `xr = 0x80`;
  `materialize_plane` carries the shift when a plane is built and
  `prepare_i8_input` then resets `xr = 0` (the plane bytes are already shifted);
  the epilogue gets `a_bias_offset = d`; and `col_term = (d + zp_x) != 0` decides
  whether the `r_b` column term is live (a symmetric u8, `zp_x = 128`, has
  `d + zp_x == 0` and skips it). The u8 cases exercise zp ∈ {0, 127, 128}.
- **`a_biased = arch::mma_i8_folds_a_bias`** (true on x86, false on aarch64) is a
  property of the arch's int8 kernels, not of the activation; the A-side shift
  itself comes from the quantization target above, while the B-side correction
  block carries the x86 folding.

The measurements below were recorded on the earlier `conv2d_i8_*` bench
registrations; today `tests/bench_conv2d.cpp` registers
`conv2d_i8_layer1_probe`, `conv2d_i8_deeplab_shapes`,
`conv2d_i8_pointwise_model_shapes` and `conv2d_i8_layer1_folded_probe` (and
`tests/test_conv2d.cpp` has `conv2d_i8_shape_sweep_matches_ref`), with the same
conventions.

Measured (Release, 1T, earlier `bench_conv2d conv2d_i8_*` runs):

| case | GOPS | vs the fp route |
|---|---|---|
| 64ch 3x3 56x56, u8 act | 273 | 0.41x the fp32 time (2.4x faster) |
| 64ch 3x3 56x56, f32 act | 275 | 1.00x the u8 time |
| 64ch 3x3 56x56, f16 act + f16 out | 276 | |
| 128ch 3x3 28x28, u8 act | 303 | |
| 128ch 3x3 56x56 g4, u8 act | 183 | |
| 256ch 1x1 28x28, u8 act (pointwise) | 405 | |
| 256ch 1x1 28x28, f32 act | 401 | 1.01x the u8 time |

The grouped row is the same MACs split into four smaller GEMMs (K = 288 instead
of 576, an oc-block of 32 instead of 64), so the per-tile pack and epilogue
overheads rise faster than the GEMM shrinks. The A/B rows (`conv2d_i8_vs_fp_ab`,
`conv2d_i8_fp_act_overhead_ab`) are interleaved with the null control described
above; 1T numbers are stable, multi-threaded ones need their own process.

**In-kernel quantization against fp32** (`conv2d_i8_fpact_vs_fp_sweep`): an fp32
activation through the int8 route costs **0.34x–0.58x** the fp32 route per layer,
**0.44x** summed at 1T (2.3x faster) and **0.54x** at 4T (1.8x). Per layer, the
worst case is the 7x7 stride-2 first layer (0.58x) — its gather is most of the
work, and the fp32 route's GEMM is small enough that the im2col dominates both.
Everything the plane pass adds is nearly inside the noise: `f32act/u8` runs
0.99–1.10 summed 1.00x at 1T (1.00–1.14, 1.04x at 4T), so an fp activation that
is quantized on the fly is essentially the same call as one that arrived
quantized.

Getting there took three attempts, and the first two were the wrong shape:

- quantizing inside the im2col gather, in place of the plane, *repeated* the
  conversion once per oh-block and again per oc-block (`oc_per_group > 128`),
  and kept fp 1x1 off the pointwise route. Measured: 0.52x–1.41x fp32 per layer,
  0.80x summed at 1T. The `f32/u8` ratio tracked the oc-block count — 1.3x at
  one, 2.3x at two, 3.7x at four — while the pre-quantized route stayed flat,
  because there the repetition is only a byte copy.
- with the plane, the remaining 4T cost was the dispatch, not the conversion: a
  200k-element plane took 118 µs (a ~10 µs pass plus a ~100 µs pool re-spawn),
  so fp 1x1 was 1.63x the u8 time. Running the pass inline brought it to 1.09x
  and the summed 4T figure from 0.69x to 0.55x of fp32.
- quantizing *per task* — each task materializing only the input rows it reads —
  was the memory question, and it loses: the halo rows at every oh-chunk
  boundary get converted twice, so with thread slots the scratch is
  `num_slots × (blocks_max·oh_block + dil_h)` rows against the shared plane's
  `IH`. On the bench's single-image shapes that is 1.1–1.4x *more* (the `plane
  KB` column), bought with only 3–4% at 4T and nothing at 1T. It only pays when the
  pool spreads a call over batches or groups with fewer slots than
  (batch · group) pairs — not the shapes inference actually runs.

The lesson generalizes: when a conversion pass is cheaper than a dispatch, the
pass is not the cost — scheduling it is. And once the pass is that cheap, the
smallest buffer wins over the cleverest partition.

---

## 7. Multithreading

The tiled kernel is parallelized through `ctx.cpu.run` at **tile-block**
granularity (not bare rows). The split dimension is the larger one, so the block
count is `ceil(N/nc)` on the N-split and `split_block_count(M, mc) = ceil(M/mc)` on
the M-split.

- **Split dimension** is the larger dimension: N when `N > M`, else M. The M-split
  exists precisely so a small-M / large-N GEMM still fills the pool.
- **No barriers, no reductions.** Each block writes a disjoint C tile; the k-loop is
  independent per thread. The result is **bit-identical to serial** — the thread
  count does not change any output value (asserted by `matmul_threaded_matches_serial`).
- **The block count targets a multiple of `2·nt`.** The split side's tile is
  `balance_tile`'s even share of a block count rounded *up* to `2·nt` (§2.1): two
  blocks per worker, one to keep the worker busy and one for the tail, instead of
  some idling while others run double. This is the constraint that made the 768
  ceiling affordable: without it, M = 1024 resolved to `mc = 768` and 2 blocks at
  *any* pool size. The alignment round-up can still hand back one block fewer
  than targeted, so the count is a target, not a guarantee.
- **Workspace slicing.** The packed-B slice footprint is
  `panel_count(N) × ldd_b × elem` on an M-split and
  `panel_count(nc) × ldd_b × elem` on an N-split (uniform `nr_max` panels, see
  §1.4), and what a slice maps onto differs by split:
  - *N-split:* the n-blocks tile the single full-N slice. Block `blk` writes at
    `workspace + blk × np_slice × ldd_b × elem`; the panel ranges are disjoint and
    the last block takes the remainder.
  - *M-split:* every m-block needs its **own** full-N slice, because the blocks run
    concurrently and each packs its B per k-block. When the backend reports worker
    ids (`use_thread_slots`), the scratch is instead one slot per worker thread
    (`plan.num_slots = min(nt, num_m_blocks) < num_blocks`), reused across every
    block a thread claims — a thread packs one slice at a time, so this is safe.
  - *M-split, hoisted B:* int8 always hoists its B pack out of the parallel region
    (one pack per k-block, then M is partitioned), and the fp route hoists a
    block-packed B (its pack is a decode, not a copy): every m-block reads the same
    slice and `num_slots` is 1. Packed A still has its own `num_slots_a` (one when
    `nt <= 1`, else `min(nt, num_blocks)` with worker ids or `num_blocks`).
- **Batched matmul** iterates batch elements serially, parallelizing *within* each
  element. A batched A against a batch-free B is folded into one taller GEMM first
  (`batch_flattenable` in `matmul.cpp`, e.g. `[B, M, K] × [K, N]` becomes
  `[B·M, K] × [K, N]`); the general case keeps the per-batch loop.
- **L2 contention.** With T threads, T hot working sets may exceed L2 and spill to
  L3 — consistent with BLIS/OpenBLAS. Shrinking `nc` per-thread would change the
  plan's `np_slice` and scratch sizing; noted as a future tuning point.

### 7.1 The scheduler is part of the measurement

`ctx.cpu.run` is the only parallelism the kernels see; nnops owns no pool, so how
fast a short call is depends on what the caller installs. Two providers were
compared in one binary (`NNOPS_BENCH_OMP` picks; OpenMP requires the optional
`-DNNOPS_OPENMP=ON` build, default OFF, else the row falls back to the spawn
pool): a pool that spawns and joins its workers inside every `parallel_for`, and
`nnops::openmp_backend(n)` (`include/nnops/core/openmp_backend.hpp`), a
persistent team. Up to the fast-core count `openmp_backend` runs one contiguous
`#pragma omp parallel for schedule(static) num_threads(team)` share per worker;
past it, `auto_items(team) = ceil(team / fast_cores)` over-subscribes the grid
and uses `schedule(dynamic, 1)`, because an equal share across slow E-cores ends
on the slowest finisher (the header records 3.2x at 8T / 5.3x at 20T versus 9.2x
with four items per worker on a 6P+8E part). Operators see the item count through
`num_threads()` and the real worker count through `thread_slots()`.

On the i5-13600KF this was written on (6 P-cores with SMT + 8 E-cores, 20 logical),
interleaved A/B, medians of 3 rounds, spawn-pool / OpenMP:

| case | 1T | 2T | 4T | 8T | 20T |
| --- | --- | --- | --- | --- | --- |
| int8 1024x512x1024 (15 blocks) | 538 / 539 | 826 / 921 | 1171 / **1573** | 1221 / 823 | 479 / **1256** |
| dq f32 1024x512x1024 | 477 / 466 | 746 / 862 | 1091 / **1515** | 1125 / 787 | 477 / **1184** |
| f32 1024x512x1024 | 144 / 144 | 272 / 282 | 492 / 535 | 560 / 383 | 639 / 572 |
| attention f32 B2 S128 H8 D64 | 108 / 105 | 170 / 218 | 221 / **432** | 232 / 279 | 121 / **525** |
| conv i8 u8 3x3 56x56 -> 64 | 341 / 334 | 532 / 683 | 726 / **1152** | 716 / 645 | 413 / **988** |
| Linear 128x4096x4096 | 121 / 122 | 228 / 206 | 385 / 394 | 599 / 425 | 805 / 552 |

Two findings, both bigger than most kernel tuning:

1. **Short calls at high thread counts are spawn-bound, not kernel-bound.** At
   20T the spawn pool pays ~450 us of `CreateThread`/`join` inside every `run`;
   on the 15-block int8 GEMM that is the whole call (479 GFLOPS vs 1256). The
   attention decode-shaped rows — many small regions per call — gain 4.3x. This
   is the same effect that made the Conv2D `r_a` sweep serial (§6.2): a second
   `run` cost more than the pass.
2. **`schedule(static)` beat `schedule(dynamic)` by 10-20% on conv** with OpenMP:
   the operators already balance blocks against the worker count, so a contiguous
   chunk keeps a worker's scratch and its operand slice local, and dynamic buys
   nothing back at or below the fast-core count. (The adapter now switches itself
   to `schedule(dynamic, 1)` only once the team exceeds the fast cores and the
   grid is over-subscribed — see the `openmp_backend.hpp` note above.)

**MSVC's vcomp spins between regions**, and on this hybrid part that costs about
half the throughput at 8T (int8: 823 GFLOPS vs 1506 for the spawn pool's 1221).
`OMP_WAIT_POLICY=PASSIVE` restores it (8T becomes 1.26-1.32x over the spawn pool);
1T/4T/20T were unaffected. That is an embedder-side setting — an application that
calls in continuously may want the spin back for wake-up latency. Note also that
nothing past 8T scales on this chip: the 8 E-cores are much slower than the 6 P-cores,
so the 20T column is 20 logical threads over 14 physical cores, and the best cells
sit at 4-8T.

---

## 8. Key Design Decisions

1. **2D + batched.** Rank-2 runs the plan-driven tiled kernels; rank > 2 runs the
   same kernels per batch element with numpy-style broadcast (a batched A against a
   batch-free B folds into one taller GEMM first, `batch_flattenable`). Fused tiled
   kernels exist for f32, f16, s8×s8 (and u8×s8) → s32/s8/u8/fp, bf16 and the SME
   tiles on aarch64 (`matmul_dispatch_fp` / `matmul_dispatch_quant`); the plan-free
   routes are the naive small kernel (§1.2 rule 3), the GEMV kernel (§1.2 rule 4),
   the Q4/Q8 block-quant routes (§1.3) and the fp-activation dequantizing route
   (§6.1). Every other dtype/layout combination returns `Status::unsupported` — the
   CPU backend has no reference fallback.

2. **Multi-threading is now in.** Parallel decomposition is block-granularity and
   bit-identical to serial; see §7.

3. **Scratch via the caller's allocator.** Operators never keep persistent
   buffers; temporary space comes from `ComputeContext::scratch` (a
   `ScratchAllocator`) and falls back to 64-byte aligned new/delete when none is
   installed. There is no public `getWorkspaceSize()`; the plan's
   `workspace_size` is internal (see §1.4).

4. **Architecture constants: shared for float, restated by hand for int8.** The
   float panel sizes are single-sourced: `matmul_helper.h` builds `MR_F32`/`NR_F32`/
   `MR_F16`/`NR_F16` (and aarch64 `MR_BF16`/`NR_BF16`) out of `arch::mr_f32` /
   `nr_f32` / `mr_f16` / `nr_f16` / `mr_bf16` / `nr_bf16`, which each arch header
   defines exactly once; the ladders are `{6,4,2,1}`×`{16,8,1}` on x86_64 and
   `{8,4,1,0}`×`{12,4,1}` (f32) / `{16,8,1}` (f16, bf16) on aarch64. int8 has no
   `arch::` array: `MR_I8` is a literal in an `#ifdef` block in `matmul_helper.h`
   (`{6,4,1,0}` x86_64, `{8,4,1,0}` aarch64), while its B width is
   `NR_MAX_I8 = arch::mma_i8_nr_max` (16 on x86_64, 12 on aarch64, uniform panels).
   These must stay in sync with the hand-written `mma_pack_mr_nr16_mrxncxkc_i8`
   (x86) / `mma_pack_mr_nr12_mrxncxkc_i8` (aarch64) kernels, which are templated
   over the rung `MR` and take the live `mr`. The panel lists are also restated in
   prose in each pack/MMA file's header comment — they are ISA facts, so each file
   stays readable without cross-referencing.

5. **Runtime cache detection, not compile-time.** Hardcoding a cache size to a
   lowest-common denominator wastes cache on larger CPUs, and on a hybrid part the
   *wrong cluster's* size is worse than a conservative one: Apple's
   `hw.l2cachesize` is the efficiency cluster's 4 MiB, a quarter of the 16 MiB the
   work runs in. The CPUID path adds ~10 lines of code and pays for itself on any
   CPU with > 256 KB L2.

6. **Mc/Nc/Kc are one derivation, not three heuristics.** Earlier the three came
   from separate rules that shared an L2 budget without knowing about each other:
   `nc` from a single-block working set capped at 1024, `kc` from a
   `num_threads`-blocks-in-half-of-L2 rule capped at 256, and `mc` a flat 144.
   They are now picked together by `choose_matmul_tile` (§2.1) to maximise the
   tile's arithmetic intensity subject to the aggregate-L2, L1-prefetch, ceiling
   and alignment constraints — plus `balance_tile`, which targets a block count of
   `2·nt` and is what makes a large tile affordable. The packed-A region is sized
   `num_panels_max(mc, mr) × ldd_a` from the plan's own `mc` — worst-case panel
   counts can exceed `num_panels(mc, mr)` because the quotient-chain decomposition
   is not monotonic in `mc` (with the aarch64 `{8,4,1}` ladder, 24k − 1 needs
   3k + 3 panels while 24k needs 3k).

---

## 9. References

- onnxruntime: `cpuid_info.h` / `cpuid_info.cc` — CPUID singleton pattern
- TensorRT: `IPluginV2DynamicExt::getWorkspaceSize` — the original workspace-sizing idea; nnops now uses `ComputeContext::scratch` / `MatMulPlan` internal sizing (§1.4)
- nn_compute: `mma_direct_f32.hpp`, `pack_f32.hpp` — micro-kernel and pack design
- ComputeLibrary: GEMM assembly kernels — mr/nr panel size selection
- GotoBLAS: the original tiled GEMM loop design and packing model
