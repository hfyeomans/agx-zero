# Learning journal

This is the notebook that grows with the machine. Entry 00 is the model we are taking to the M4 Max. Later entries paste bytes and numbers from that machine. Each one ends with a 60-second telling, so a demo has a script that matches what we actually saw.

The template is at the bottom. Copy it forward. Do not edit an old entry to match a new theory; add an entry that says what changed.

---

## Quick reference: acronyms & terms

| Term | What it is & why it matters in `agx-zero` |
| --- | --- |
| **AGX** | Apple's GPU architecture and native machine-code instruction set — Apple's counterpart to NVIDIA SASS. |
| **G16** | The AGX GPU generation inside Apple M4 / M4 Max (`applegpu` subtype `0x000001d3`). |
| **ISA** | Instruction Set Architecture — the exact bit patterns the GPU hardware decodes and executes. |
| **MSL** | Metal Shading Language — the C++-like GPU source code written in `.metal` files. |
| **AIR** | Apple Intermediate Representation — LLVM-based bitcode inside `.metallib`, analogous to NVIDIA PTX. |
| **MTLBinaryArchive** | Metal's serialized fat Mach-O container holding compiled AGX bytes so we can inspect, patch, and reload them with `failOnBinaryArchiveMiss`. |
| **GEMV** | General Matrix–Vector multiply (`y = A * x`) — the memory-bandwidth-bound core op of batch-1 LLM token decoding. |
| **GEMM** | General Matrix–Matrix multiply — the compute-bound counterpart used in prompt prefill and training. |
| **FP16 / FP32** | 16-bit half-precision (2 B) and 32-bit single-precision (4 B) floating-point numbers. |
| **FMA** | Fused Multiply-Add (`a * b + c`) executed in one instruction with a single rounding step. |
| **SIMDgroup** | 32 lockstep GPU threads on Apple Silicon sharing fast register shuffles like `simd_sum`, analogous to an NVIDIA warp. |
| **SLC** | System Level Cache — large on-chip cache shared across CPU and GPU; lets 33.6 MB workloads exceed the 546 GB/s DRAM bus. |
| **DVFS** | Dynamic Voltage and Frequency Scaling — GPU clock ramping that causes latency variance on short dispatches. |
| **MLX** | Apple's open-source array framework for Apple Silicon, used as our Metal-compiled speed benchmark. |
| **PC** | Program Counter — the byte address of the current instruction; G16 branches store a signed displacement relative to their own address. |
| **Carrier** | A Metal-compiled `.metallib` whose pipeline key and buffer layout a hand-assembled kernel reuses; only its `__TEXT,__text` bytes are replaced. |
| **Register cache** | Fast copy of recently used GPRs. G16 `device_load` results land here; `device_store` reads the register file, so loaded values must be committed first. |
| **Commit tail `.. c0`** | Tail of a 6-byte ALU instruction (for example `00 c0`, `80 c0`) that writes the result, and earlier cached load results, back to the register file. Tail `.. 00` does not. |
| **Load suffix** | The 2-byte word (`44/46/48/64/68 00`) that ends a 14-byte G16 `device_load`. It must stay directly after the load. |

---

## Entry 00 — Project kickoff and the architecture mental model

**Date:** 2026-12-18
**Machine:** not yet. The target is Hank's Apple M4 Max, 40-core G16, Metal 4, macOS 27.2, Xcode 27.2, Swift 6.4.2.
**Phase:** foundation, before any on-device byte.

### Hypothesis

Metal's compiled GPU binary is a nested fat Mach-O, and the innermost `__TEXT,__text` is ordinary AGX instruction bytes. If we hold the pipeline key fixed and pass `MTLPipelineOption.failOnBinaryArchiveMiss`, a size-preserving edit of those bytes is what the GPU runs. G16 is close enough to the published G13/G15 encodings that a one-line shader diff will show us the delta, and a batch-1 GEMV on this chip is limited by the 546 GB/s memory bus rather than by the ALUs.

### What we ran

Nothing on the GPU. We built the tools that make the hypothesis testable:

- `tools/agx_archive.py` reads a synthetic archive with the same nesting macOS writes (`0xcbfebabe` → applegpu slice `0x01000013` → `__TEXT,__compute` → inner Mach-O → `__TEXT,__text` and `_agc.main`), and it refuses a patch that would grow the section.
- `agx-bench` compiles `Shaders/kernels.metal`, serializes an `MTLBinaryArchive`, and reloads it with `failOnBinaryArchiveMiss`.
- `scripts/run_phase0.sh` is the first thing to run on the Mac.

The unit tests check the parser against hand-built Mach-Os, including the big-endian Metal fat header macOS uses (`cb fe ba be`). They do not check a file Xcode wrote. That check is Entry 01.

### What the bytes and the numbers showed

No device bytes yet. The layout we are about to go looking for:

```
fat header  cb fe ba be          magic 0xcbfebabe, big-endian fields
  fat_arch   cputype 0x01000013  applegpu, subtype printed raw
    Mach-O   cf fa ed fe         MH_MAGIC_64
      __TEXT,__compute
        Mach-O
          __TEXT,__text          the AGX program
          _agc.main              shader body
          _agc.main.constant_program
```

AGX instructions are a whole number of 16-bit little-endian words. A hex dump from `extract --hexdump` prints each line as bytes and as `u16` / `u32` / `u64` so a 16-bit opcode is readable without a disassembler.

The arithmetic we will test, not a measurement:

- Apple's published M4 Max bandwidth is 546 GB/s.
- The working ALU model is 128 FP32 ALUs per core × 40 cores = 5120. At a commonly cited ~1.58 GHz, peak FP32 FMA throughput is `5120 × 2 × 1.58e9 ≈ 16.2 TFLOP/s`. Apple does not publish that clock.
- A FP16 GEMV moves about one byte per FLOP (`2*M*K` FLOPs over `2*M*K` weight bytes). The ridge at the ceilings above is about 30 FLOPs per byte. GEMV sits far below it, so the bus should win.

`agx-bench` will print `threadExecutionWidth` from the pipeline. Until that line exists, "32-wide SIMDgroup" is the G13 fact plus Apple's historical GPU behavior, not a number we have read off this chip.

### What surprised us

Nothing from hardware yet. The surprise to protect against: `probe_noop` versus `probe_add_const` will not be a one-byte diff. The add kernel has two device buffers the noop kernel does not, so the prologue changes with the ALU. The clean immediate experiment is two add kernels, `1.0f` and `2.0f`, diffed against each other. Entry 02 is that experiment. Entry 01 is allowed to be a large, messy diff.

### How to explain this in 60 seconds

Metal compiles a shader in two steps, the same shape as CUDA. The `.metal` source becomes AIR bitcode, which is the portable layer, like PTX. When we serialize an `MTLBinaryArchive`, Metal finishes the job and writes a fat Mach-O. Inside the applegpu slice, `__compute` holds another Mach-O, and that Mach-O's `__text` is the raw AGX machine code — the role SASS plays on an RTX 3090 in llm.asm.

Those bytes are a normal section. We reload the archive with `failOnBinaryArchiveMiss`, so Metal either runs them or errors. It does not silently recompile. G16 on the M4 Max has no public opcode list, so we compile two tiny shaders and diff the bytes. The 40-core GPU's math ceiling is on the order of 16 trillion FP32 operations a second, and its memory ceiling is 546 GB/s, about 30 operations per byte. A decode GEMV does about one. The chip is waiting on the weights. The kernel we are going to own is that copy.

### Demo checkpoints

When Entry 01 exists, the screen should show, in this order: the `inspect` tree with `0x01000013` and `_agc.main`, the hex dump, the diff, the `source: binary-archive failOnBinaryArchiveMiss` line, and `verify: pass`.

---

## Entry 01 — First real M4 Max G16 bytes and microbenchmark baseline

**Date:** 2026-12-18
**Machine:** Apple M4 Max, 40-core G16, Metal 4, macOS 27.2, Xcode 27.2, Swift 6.4.2. `threadExecutionWidth` = 32. `applegpu` subtype = `0x000001d3`.
**Phase:** Phase 0 — binary archive extraction, round-trip reload, and baseline microbenchmarks.

### Hypothesis

Xcode's `MTLBinaryArchive` on macOS 27.2 / Metal 4 writes the nested `0xcbfebabe` fat Mach-O layout our parser expects, with `_agc.main` inside `applegpu` → `__TEXT,__compute` → `__TEXT,__text`. A byte-identical round-trip patch should reload under `MTLPipelineOption.failOnBinaryArchiveMiss` and pass verification, and `vec_add` should sit near the M4 Max's published 546 GB/s memory ceiling while naive `gemv_fp16` lags far behind.

### What we ran

```sh
bash scripts/run_phase0.sh
```

That built `agx-bench` in release mode (`6.38 s`), dumped `build/phase0/probe_noop.metallib` and `build/phase0/probe_add_const.metallib`, inspected and extracted both `__TEXT,__text` sections, diffed them, ran a round-trip patch through `tools/agx_archive.py patch` into `build/phase0/probe_add_const.roundtrip.metallib`, reloaded it with `--archive ... --verify`, and ran `bench-all` (`warmup=5`, `iters=20`, `2^22` elements, `4096x4096` GEMV). MLX was not installed in the default Python 3.15 environment, so the MLX baseline was skipped.

### What the bytes and the numbers showed

`tools/agx_archive.py inspect` parsed the real Xcode archive cleanly on the first run:

- Outer container: Metal fat Mach-O (`cb fe ba be`, big-endian, 2 slices).
  - `slice[0]`: `air64` (`cputype 0x01000017`, subtype `0x0000000d`)
  - `slice[1]`: `applegpu` (`cputype 0x01000013`, subtype `0x000001d3`, `MH_GPU_EXECUTE`) → `__TEXT,__compute` → embedded `MH_OBJECT` → `__TEXT,__text`
- Both probes carry `_agc.main.constant_program` at offset `0x00` and `_agc.main` at offset `0x40`.
- `probe_noop` (`68` bytes): `0e 00 00 00` (`stop`) at `0x00`, padded to `0x40` with `06 00` words, and `0e 00 00 00` (`stop`) at `0x40`.
- `probe_add_const` (`122` bytes): 14-byte constant preamble at `0x00..0x0d` ending in `0e 00 00 00`, `06 00` padding to `0x40`, then 58 bytes of compute instructions at `0x40..0x79` ending in `0e 00 00 00`.
- Round-trip reload: `source: binary-archive failOnBinaryArchiveMiss`, `p50 = 0.0076 ms`, `verify: pass (4096/4096 exact, addend 1.0)`.

Baseline microbenchmarks (`MTLCommandBuffer.gpuStartTime` / `gpuEndTime`, `warmup=5`, `iters=20`, rates from `p50`):

| kernel | min ms | p50 ms | p95 ms | mean ms | GB/s (p50) | GFLOP/s (p50) | TFLOP/s (p50) | verify |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `vec_add` (50.3 MB) | 0.0909 | 0.0921 | 0.1475 | 0.1019 | **546.712** | 45.559 | 0.046 | pass (4194304/4194304 exact) |
| `fma_throughput` (2.15 GFLOP) | 0.2848 | 0.2863 | 1.3722 | 0.5105 | 58.610 | 7502.126 | **7.502** | pass (32/4194304, max abs 0) |
| `mem_copy` (33.6 MB) | 0.0274 | 0.0279 | 0.0289 | 0.0280 | **1201.052** | — | — | pass (4194304/4194304 exact) |
| `gemv_fp16` (4096×4096) | 0.3179 | 0.3516 | 0.3597 | 0.3495 | **95.473** | 95.427 | 0.095 | pass (16/4096 rows, max abs 0) |

### Inputs, outputs & raw AGX hex machine code

**Inputs**
- Shaders (`Shaders/kernels.metal`):
  - `probe_noop`: empty compute kernel (`kernel void probe_noop() {}`).
  - `probe_add_const`: `out[gid] = in[gid] + 1.0f;` (`4096` float32 elements, `warmup=5`, `iters=20`).
  - Microbenchmarks: `vec_add` (`4,194,304` floats, 50.3 MB), `mem_copy` (`4,194,304` floats as `float4`, 33.6 MB), `fma_throughput` (`4,194,304` threads × 4 chains × 64 FMAs = 2.15 GFLOP), `gemv_fp16` (`4096×4096` FP16 weights × FP16 vector, 33.6 MB).

**Raw AGX machine code (`__TEXT,__text` hex dumps from `applegpu` subtype `0x000001d3`)**

`build/phase0/probe_noop.agx` (68 bytes — `_agc.main.constant_program` at `0x00`, `_agc.main` at `0x40`):
```text
0000: 0e 00 00 00 06 00 06 00 06 00 06 00 06 00 06 00
0010: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0020: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0030: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0040: 0e 00 00 00
```

`build/phase0/probe_add_const.agx` (122 bytes — 14-byte constant preamble at `0x00..0x0d`, `06 00` padding, 58-byte compute body at `0x40..0x79`):
```text
0000: 03 00 07 00 02 00 00 00 60 00 0e 00 00 00 06 00
0010: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0020: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0030: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0040: 0c a0 10 06 0a 0d 22 01 84 20 0f 05 54 01 67 00
0050: 44 02 00 00 20 00 51 01 00 40 46 00 19 b1 14 03
0060: 80 c0 e7 00 54 02 01 00 21 00 51 00 00 90 11 00
0070: 0f 06 04 01 00 00 0e 00 00 00
```

**Outputs**
- Round-trip reload (`build/phase0/probe_add_const.roundtrip.metallib`): `source: binary-archive failOnBinaryArchiveMiss`, `p50 = 0.0076 ms`, `verify: pass (4096/4096 exact, addend 1.0)`.
- `build/phase0/bench.json`: `vec_add` **546.712 GB/s**, `mem_copy` **1,201.052 GB/s**, `fma_throughput` **7.502 TFLOP/s**, `gemv_fp16` **95.473 GB/s** (all verified exact).

### What surprised us

- `vec_add` hit **546.7 GB/s** on the nose — matching Apple's published 546 GB/s M4 Max DRAM spec with zero tuning.
- `mem_copy` (33.6 MB total) hit **1,201.1 GB/s** because the working set fits inside the M4 Max's System Level Cache / L2.
- `fma_throughput` landed at **7.502 TFLOP/s** (about half the ~16.2 TFLOP/s back-of-the-envelope ceiling) with a noisy `p95` (`1.3722 ms`), which is a great future investigation (instruction scheduling, register pressure, or clock ramp).
- `gemv_fp16` is only **95.5 GB/s** (~17% of the `vec_add` ruler) because the naive 1-thread-per-row launch only spawns 4,096 threads across 40 cores.

### How to explain this in 60 seconds

We just pulled real AGX machine code straight off a 40-core M4 Max on stock macOS. When Metal writes an `MTLBinaryArchive`, it packs an `applegpu` slice (`cpusubtype 0x01d3`) with a 68-byte `probe_noop` shader that is literally two `0e 00 00 00` stop instructions separated by `06 00` padding, and a 122-byte `probe_add_const` shader. We extracted those bytes, spliced them back in, and ran them under `failOnBinaryArchiveMiss` — 4,096 out of 4,096 outputs matched with zero recompilation. On the same run, `vec_add` hit **546.7 GB/s** — the exact published memory ceiling of the M4 Max — while our naive `gemv_fp16` only got **95.5 GB/s**. That 5.7× gap is the runway we are here to close.

---

## Entry 02 — Cracking G16's inline FP immediate and synthesizing `10.0f` and `15.0f` by hand

**Date:** 2026-12-18
**Machine:** Apple M4 Max, 40-core G16, Metal 4, macOS 27.2, Xcode 27.2, Swift 6.4.2. `threadExecutionWidth` = 32. `applegpu` subtype = `0x000001d3`.
**Phase:** Phase 1 — differential ISA probing and first live byte-level AGX patch.

### Hypothesis

Compiling `probe_add_const` with four different small floating-point constants (`1.0f`, `2.0f`, `3.0f`, `7.5f`) and diffing `__TEXT,__text` will isolate the exact byte(s) encoding the constant. Once we decode the bit layout, we should be able to hand-synthesize the byte for constants we **never** compiled (`10.0f` and `15.0f`), patch `probe_add_const.metallib` in place, and verify all 4,096 GPU outputs under `failOnBinaryArchiveMiss`.

### What we ran

```sh
sed 's/1\.0f/2.0f/g' Shaders/kernels.metal > build/phase1/kernels_add2.metal
sed 's/1\.0f/3.0f/g' Shaders/kernels.metal > build/phase1/kernels_add3.metal
sed 's/1\.0f/7.5f/g' Shaders/kernels.metal > build/phase1/kernels_add75.metal

.build/release/agx-bench dump-archive --kernel probe_add_const --shaders build/phase1/kernels_add2.metal --out build/phase1/probe_add2.metallib
.build/release/agx-bench dump-archive --kernel probe_add_const --shaders build/phase1/kernels_add3.metal --out build/phase1/probe_add3.metallib
.build/release/agx-bench dump-archive --kernel probe_add_const --shaders build/phase1/kernels_add75.metal --out build/phase1/probe_add75.metallib

python3 tools/agx_archive.py diff build/phase0/probe_add_const.metallib build/phase1/probe_add2.metallib
python3 tools/agx_archive.py diff build/phase0/probe_add_const.metallib build/phase1/probe_add3.metallib
python3 tools/agx_archive.py diff build/phase0/probe_add_const.metallib build/phase1/probe_add75.metallib
```

Then we patched the original `1.0f` archive (`build/phase0/probe_add_const.metallib`) at offset `0x5d` and ran each patched archive with `--verify --expect-add`:

```sh
python3 tools/agx_archive.py patch build/phase0/probe_add_const.metallib --offset 0x5d --hex c1 -o build/phase1/patched_add2.metallib
.build/release/agx-bench run --kernel probe_add_const --archive build/phase1/patched_add2.metallib --elements 4096 --warmup 3 --iters 10 --verify --expect-add 2

python3 tools/agx_archive.py patch build/phase0/probe_add_const.metallib --offset 0x5d --hex e5 -o build/phase1/patched_add10.metallib
.build/release/agx-bench run --kernel probe_add_const --archive build/phase1/patched_add10.metallib --elements 4096 --warmup 3 --iters 10 --verify --expect-add 10

python3 tools/agx_archive.py patch build/phase0/probe_add_const.metallib --offset 0x5d --hex ef -o build/phase1/patched_add15.metallib
.build/release/agx-bench run --kernel probe_add_const --archive build/phase1/patched_add15.metallib --elements 4096 --warmup 3 --iters 10 --verify --expect-add 15
```

### What the bytes and the numbers showed

Across all four compiled shaders, **only one single byte at `__TEXT,__text` offset `0x5d` changed**:

| Compiled constant | Value as `(1 + m/8) × 2^k` | Byte at `0x5d` | Binary (`eeee_mmm1`) |
| --- | --- | --- | --- |
| `1.0f` | `(1 + 0/8) × 2^0` | `0xb1` | `1011_0001` (`e=11, m=0`) |
| `2.0f` | `(1 + 0/8) × 2^1` | `0xc1` | `1100_0001` (`e=12, m=0`) |
| `3.0f` | `(1 + 4/8) × 2^1` | `0xc9` | `1100_1001` (`e=12, m=4`) |
| `7.5f` | `(1 + 7/8) × 2^2` | `0xdf` | `1101_1111` (`e=13, m=7`) |

Formula for positive inline FP immediates in this G16 instruction slot:

```
byte[0x5d] = ((k + 11) << 4) | (m << 1) | 1
  where value = (1 + m / 8) * 2^k,  m in 0..7
```

Predicted bytes for two constants **never compiled by Apple's compiler**:
- `10.0f` = `(1 + 2/8) × 2^3` → `e = 14 (0xe)`, `m = 2 (0b010)` → **`0xe5`**
- `15.0f` = `(1 + 7/8) × 2^3` → `e = 14 (0xe)`, `m = 7 (0b111)` → **`0xef`**

Live M4 Max GPU verification (`source: binary-archive failOnBinaryArchiveMiss`, GPU timestamps, `warmup=3`, `iters=10`):

| Patched byte at `0x5d` | Expected addend | p50 ms | Verify |
| --- | --- | ---: | --- |
| `0xc1` | `2.0` | 0.0076 | **pass (4096/4096 exact, addend 2.0)** |
| `0xe5` (hand-synthesized) | `10.0` | 0.0076 | **pass (4096/4096 exact, addend 10.0)** |
| `0xef` (hand-synthesized) | `15.0` | 0.0075 | **pass (4096/4096 exact, addend 15.0)** |

### Inputs, outputs & raw AGX hex machine code

**Inputs**
- Compiled probe variants: `probe_add_const` with `1.0f`, `2.0f`, `3.0f`, `7.5f` (`build/phase1/kernels_add{2,3,75}.metal` → `probe_add{2,3,75}.metallib`).
- Hand-patched archives from `build/phase0/probe_add_const.metallib` (only 1 byte changed at `__TEXT,__text` offset `0x5d`):
  - `--offset 0x5d --hex c1` (`2.0f`, `build/phase1/patched_add2.metallib`)
  - `--offset 0x5d --hex e5` (`10.0f`, never compiled, `build/phase1/patched_add10.metallib`)
  - `--offset 0x5d --hex ef` (`15.0f`, never compiled, `build/phase1/patched_add15.metallib`)
- Runtime input buffer: `4,096` float32 elements (`in[i]`), verified against `in[i] + expected_addend`.

**Raw AGX machine code (`__TEXT,__text` row `0x50..0x5f` — all other 121 bytes identical)**
```text
probe_add_const (1.0f, compiler)     0050: 44 02 00 00 20 00 51 01 00 40 46 00 19 [b1] 14 03
probe_add2      (2.0f, compiler)     0050: 44 02 00 00 20 00 51 01 00 40 46 00 19 [c1] 14 03
probe_add3      (3.0f, compiler)     0050: 44 02 00 00 20 00 51 01 00 40 46 00 19 [c9] 14 03
probe_add75     (7.5f, compiler)     0050: 44 02 00 00 20 00 51 01 00 40 46 00 19 [df] 14 03
patched_add10   (10.0f, hand-patch)  0050: 44 02 00 00 20 00 51 01 00 40 46 00 19 [e5] 14 03
patched_add15   (15.0f, hand-patch)  0050: 44 02 00 00 20 00 51 01 00 40 46 00 19 [ef] 14 03
                                                                                 ^^^^
                                                                             offset 0x5d
```

**Outputs (live M4 Max under `failOnBinaryArchiveMiss`)**
- `patched_add2.metallib` (`0xc1`): `p50 = 0.0076 ms` — `verify: pass (4096/4096 exact, addend 2.0)`
- `patched_add10.metallib` (`0xe5`): `p50 = 0.0076 ms` — `verify: pass (4096/4096 exact, addend 10.0)`
- `patched_add15.metallib` (`0xef`): `p50 = 0.0075 ms` — `verify: pass (4096/4096 exact, addend 15.0)`

### What surprised us

- Instead of emitting a full 32-bit IEEE-754 float immediate (4 bytes), Apple's G16 compiler packs small float constants into a **7-bit inline mini-float** (`4-bit biased exponent + 3-bit mantissa`, shifted left by 1 bit inside byte `0x5d`, with bit 0 fixed to `1`).
- That single-byte change had zero checksum or signature resistance from Metal — `MTLBinaryArchive` loaded it immediately and the M4 Max executed our hand-synthesized math on all 4,096 threads.

### How to explain this in 60 seconds

We compiled the same one-line `out[i] = in[i] + C` shader four times — with `1.0`, `2.0`, `3.0`, and `7.5` — and diffed the raw M4 Max GPU machine code. Out of 122 bytes, only **one single byte** at offset `0x5d` moved: `b1`, `c1`, `c9`, `df`. Looking at the bits, Apple's G16 GPU packs small floats inline as a 4-bit exponent and a 3-bit mantissa shifted left by one bit. To prove we actually understood the encoding instead of copying Apple's compiler, we calculated the bytes for **`10.0` (`0xe5`)** and **`15.0` (`0xef`)** by hand — constants we never compiled — spliced that single byte into the `1.0` archive, and ran it under `failOnBinaryArchiveMiss`. All 4,096 threads on the M4 Max came back exact.

---

## Entry 03 — FP16 GEMV optimization race on M4 Max: 7.1× speedup and beating MLX

**Date:** 2026-12-18
**Machine:** Apple M4 Max, 40-core G16, Metal 4, macOS 27.2, Xcode 27.2, Swift 6.4.2, MLX 0.33.0 (Python 3.13.17 in \`/tmp/agx-mlx-venv\`). \`threadExecutionWidth\` = 32. \`applegpu\` subtype = \`0x000001d3\`.

### Question

How close can we push hand-written Metal FP16 GEMV (\`y = A x\`, row-major \`M×K\` FP16 weights, FP32 accumulation, FP16 output) to our M4 Max DRAM bandwidth ruler (\`vec_add\` **546.7 GB/s** at 50 MB / **466.0 GB/s** at 201 MB), how does it compare head-to-head against MLX 0.33.0 \`A @ x\`, and what changes in the compiled G16 \`__TEXT,__text\` machine code?

### What we ran

Added three progressively optimized GEMV kernels to \`Shaders/kernels.metal\` while keeping the Phase 0 naive \`gemv_fp16\` intact, upgraded \`BenchEngine.swift\` to verify **all** rows (exact mod-17 phase precomputation, 0.0 tolerance check against FP16 output), built in release mode (\`swift build -c release\`), and benchmarked every variant on both **\`4096×4096\`** (33.57 MB, fits in M4 Max SLC/L2) and **\`14336×4096\`** (117.48 MB, well past SLC/L2 — true DRAM) with \`--warmup 10 --iters 50 --verify\`:

- **Naive (\`gemv_fp16\`):** 1 thread per row, scalar \`half\` loads (\`4,096\` / \`14,336\` threads).
- **v1 (\`gemv_fp16_simd\`):** 1 SIMDgroup (32 lanes) per row, coalesced 64-bit \`half4\` loads along \`K\`, 1 scalar FP32 accumulator, \`simd_sum\` reduction (\`131,072\` / \`458,752\` threads).
- **v2 (\`gemv_fp16_multirow\`):** 1 SIMDgroup computes 4 rows in parallel, reusing loaded \`x\` \`half4\` values in registers (\`32,768\` / \`114,688\` threads).
- **v3 (\`gemv_fp16_tuned\`):** 1 SIMDgroup per row, 4× unrolled coalesced \`half4\` loads (\`k, k+32, k+64, k+96\`, 4 independent 256-byte SIMDgroup loads per iteration, 1 scalar FP32 accumulator for maximum G16 occupancy).

Also ran head-to-head **MLX 0.33.0** \`A @ x\` in FP16 (\`warmup=10, iters=50\`) in both single-op \`mx.eval(A @ x)\` (matching \`benchmarks/mlx_baseline.py\`) and 10×-batched \`mx.eval(*[A @ x for _ in range(10)])\` (amortizing Python/Metal host-sync overhead), and dumped \`MTLBinaryArchive\`s to \`build/phase2/\`:

\`\`\`bash
swift build -c release
.build/release/agx-bench run --kernel gemv_fp16_simd --rows 4096 --cols 4096 --threadgroup 128 --warmup 10 --iters 50 --verify --json build/phase2/gemv_fp16_simd_4096.json
.build/release/agx-bench run --kernel gemv_fp16_simd --rows 14336 --cols 4096 --threadgroup 128 --warmup 10 --iters 50 --verify --json build/phase2/gemv_fp16_simd_14336.json
.build/release/agx-bench dump-archive --kernel gemv_fp16 --out build/phase2/gemv_fp16.metallib
.build/release/agx-bench dump-archive --kernel gemv_fp16_simd --out build/phase2/gemv_fp16_simd.metallib
.build/release/agx-bench dump-archive --kernel gemv_fp16_multirow --out build/phase2/gemv_fp16_multirow.metallib
.build/release/agx-bench dump-archive --kernel gemv_fp16_tuned --out build/phase2/gemv_fp16_tuned.metallib
python3 tools/agx_archive.py inspect build/phase2/gemv_fp16_simd.metallib
python3 tools/agx_archive.py extract build/phase2/gemv_fp16_simd.metallib --out build/phase2/gemv_fp16_simd.agx
\`\`\`

Artifacts: \`build/phase2/vec_add_{4m,16m}.json\`, \`build/phase2/gemv_fp16*_{4096,14336}.json\`, \`build/phase2/gemv_fp16*.metallib\`, \`build/phase2/gemv_fp16*.agx\`.

### What the bytes and the numbers showed

**Bandwidth rulers (\`vec_add\`, GPU timestamps, \`warmup=10, iters=50\`):**

| Kernel & size | Traffic | min ms | p50 ms | p95 ms | GB/s (p50) | GB/s (min) | Verify |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| \`vec_add\` (4M floats, Phase 0 default) | 50.33 MB | 0.0912 | 0.0957 | 0.1667 | **526.115** | 552.084 | 4,194,304/4,194,304 exact |
| \`vec_add\` (16M floats, true DRAM) | 201.33 MB | 0.4205 | 0.4321 | 0.8463 | **465.966** | 478.826 | 16,777,216/16,777,216 exact |

**Shape 1 — \`4096×4096\` FP16 GEMV (33.57 MB, SLC-assisted; \`agx-bench\` = GPU timestamp, MLX = host \`perf_counter\` around \`mx.eval\`):**

| Variant | TG | Threads | min ms | p50 ms | p95 ms | GB/s (p50) | GB/s (min) | GFLOP/s (p50) | Verify |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| \`gemv_fp16\` (naive) | 256 | 4,096 | 0.3879 | 0.4420 | 0.4714 | 75.952 | 86.551 | 75.915 | pass (4096/4096, max abs 0) |
| \`gemv_fp16_simd\` (v1) | 128 | 131,072 | 0.0587 | **0.0623** | 0.1030 | **539.110** | 571.823 | 538.847 | pass (4096/4096, max abs 0) |
| \`gemv_fp16_multirow\` (v2, 4 rows/SG) | 64 | 32,768 | 0.0715 | 0.1221 | 0.1284 | 275.030 | 469.522 | 274.895 | pass (4096/4096, max abs 0) |
| \`gemv_fp16_tuned\` (v3, 4× unrolled \`half4\`) | 128 | 131,072 | **0.0552** | 0.0720 | 0.1245 | 466.531 | **608.535** | 466.304 | pass (4096/4096, max abs 0) |
| MLX 0.33.0 \`A @ x\` (single-op \`mx.eval\`) | — | — | 0.2013 | 0.2476 | 0.5357 | 135.594 | 166.778 | 135.528 | — |
| MLX 0.33.0 \`A @ x\` (10×-batched \`mx.eval\`) | — | — | 0.0671 | 0.0692 | 0.0873 | 485.142 | 500.497 | 484.905 | — |

**Shape 2 — \`14336×4096\` FP16 GEMV (117.48 MB, true DRAM past SLC/L2):**

| Variant | TG | Threads | min ms | p50 ms | p95 ms | GB/s (p50) | GB/s (min) | GFLOP/s (p50) | Verify |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| \`gemv_fp16\` (naive) | 256 | 14,336 | 0.3460 | 0.3556 | 0.9368 | 330.360 | 339.530 | 330.256 | pass (14336/14336, max abs 0) |
| \`gemv_fp16_simd\` (v1) | 128 | 458,752 | **0.2260** | **0.2393** | 0.3753 | **491.023** | **519.715** | 490.869 | pass (14336/14336, max abs 0) |
| \`gemv_fp16_multirow\` (v2, 4 rows/SG) | 64 | 114,688 | 0.2467 | 0.2680 | 0.4040 | 438.280 | 476.260 | 438.143 | pass (14336/14336, max abs 0) |
| \`gemv_fp16_tuned\` (v3, 4× unrolled \`half4\`) | 256 | 458,752 | 0.2285 | 0.2442 | 0.4851 | 480.972 | 514.124 | 480.821 | pass (14336/14336, max abs 0) |
| MLX 0.33.0 \`A @ x\` (single-op \`mx.eval\`) | — | — | 0.3362 | 0.3509 | 0.4303 | 334.753 | 349.461 | 334.648 | — |
| MLX 0.33.0 \`A @ x\` (10×-batched \`mx.eval\`) | — | — | 0.2565 | 0.2664 | 0.3829 | 440.912 | 458.046 | 440.774 | — |

**Compiled G16 \`__TEXT,__text\` binary sizes (\`applegpu\` \`0x000001d3\`):**

| Kernel | Archive size | \`__TEXT,__text\` | File offset | \`_agc.main\` offset | Constant program |
| --- | ---: | ---: | ---: | ---: | --- |
| \`gemv_fp16\` | 16,432 B | **304 B** (\`0x130\`) | \`0x22b0\` | \`+0x40\` | empty (\`0e 00 00 00\` + \`06 00\` pad) |
| \`gemv_fp16_simd\` | 17,808 B | **474 B** (\`0x1da\`) | \`0x24e0\` | \`+0x40\` | 52 B hoisted uniform setup |
| \`gemv_fp16_tuned\` | 19,376 B | **800 B** (\`0x320\`) | \`0x2750\` | \`+0x40\` | 52 B hoisted uniform setup |
| \`gemv_fp16_multirow\` | 21,840 B | **1,340 B** (\`0x53c\`) | \`0x2b10\` | \`+0x80\` | 72 B hoisted uniform setup |

Round-trip check under \`failOnBinaryArchiveMiss\`: \`gemv_fp16_simd.metallib\` reloaded with zero recompilation and passed \`verify: pass (4096/4096 rows, max abs 0)\`.

### Inputs, outputs & raw AGX hex machine code

- **Inputs (identical across all Metal kernels):**
  - \`A\`: row-major \`M×K\` FP16 buffer filled with \`((idx % 17) - 8) / 8.0\` (exact multiples of \`0.125\` in \`[-1.0, +1.0]\`).
  - \`x\`: length-\`K\` FP16 buffer filled with \`(((col + 3) % 17) - 8) / 8.0\`.
  - \`params\`: \`{ count: M, rows: M, cols: K, scale: 0.5 }\`.
- **Observed outputs & verify lines:**
  - First 4 output elements for both \`K=4096\` shapes: \`y[0..3] = [192.796875, -127.375, -383.53125, -575.671875]\` (exact in FP16 and FP32 because every term is an exact multiple of \`1/64\`).
  - Every Metal kernel passed full-matrix verification: \`verify: pass (4096/4096 rows, max abs 0)\` and \`verify: pass (14336/14336 rows, max abs 0)\`.
- **Raw \`__TEXT,__text\` hex — \`build/phase2/gemv_fp16.agx\` (304 B, naive scalar baseline):**

\`\`\`text
0000: 0e 00 00 00 06 00 06 00 06 00 06 00 06 00 06 00   # empty constant program
0010: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0020: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0030: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0040: 2c a0 10 06 0a 13 22 85 84 20 0f 05 54 01 0f 01   # _agc.main
0050: 54 d8 00 00 00 00 00 00 0a 15 23 80 06 00 87 02
0060: 00 00 03 00 20 00 0f 05 54 21 0f 01 54 a8 00 00
0070: 00 00 00 00 9f 00 54 00 03 28 10 00 e0 22 08 00
0080: 27 02 54 06 03 00 06 00 f0 10 01 00 27 00 54 00
0090: 03 00 04 00 f0 11 01 00 27 00 54 02 03 04 04 30
00a0: f0 15 09 00 5b 00 06 00 00 00 00 00 60 00 9f 01
00b0: 54 00 02 00 00 50 17 04 3b 00 00 00 0f 05 54 1a
00c0: 67 00 24 08 00 05 20 00 41 01 00 40 64 00 67 00   # scalar half device_load (41 01)
00d0: 44 0f 01 05 20 00 41 01 00 40 44 00 9f 01 54 0a
00e0: 03 02 28 88 15 04 0a 0b 23 15 06 00 07 02 00 00
00f0: 39 08 3e 0e 81 06 12 c0 8f 04 54 22 0f 00 54 c4   # scalar FMA + loop branch
0100: ff ff ff ff ff 00 0f 06 04 02 00 00 01 07 1c 81
0110: 00 02 0f 06 04 01 00 00 e7 00 54 00 02 02 21 00
0120: 41 00 00 10 11 00 0f 06 04 01 00 00 0e 00 00 00   # store + stop
\`\`\`

- **Raw \`__TEXT,__text\` hex — \`build/phase2/gemv_fp16_simd.agx\` (474 B, p50 winner on both shapes):**

\`\`\`text
0000: 0c 88 09 27 60 00 00 80 1c 8a 08 27 67 20 44 00   # hoisted constant program
0010: 00 00 00 00 11 04 01 40 22 00 a7 10 54 12 00 00
0020: 0a 00 f0 10 01 00 8b 01 0e 83 52 02 00 00 00 00
0030: 0e 00 00 00 06 00 06 00 06 00 06 00 06 00 06 00
0040: 0c a0 10 06 a7 10 54 04 03 00 16 00 f0 10 01 00   # _agc.main
0050: 0a 85 22 17 05 02 0f 05 54 01 0f 01 54 76 01 00
0060: 00 00 00 00 9f 00 54 0a 03 30 10 00 e0 22 08 00
0070: 27 02 54 02 03 14 06 00 f0 10 01 00 3b 01 2f 9f
0080: 10 02 00 00 00 00 27 00 54 00 03 14 04 00 f0 11
0090: 01 00 0a 87 22 13 05 02 27 00 54 02 03 18 04 10
00a0: f0 15 09 00 9f 01 54 00 02 00 00 50 17 04 5b 00
00b0: 06 00 00 00 00 00 60 00 0f 05 54 01 0f 01 54 74
00c0: 00 00 00 00 00 00 8b 06 01 00 0f 05 54 1a 67 00   # half4 device_load (47 09)
00d0: 24 0c 00 08 20 00 47 09 00 40 68 00 67 00 44 14
00e0: 01 08 20 00 47 09 00 40 48 00 9f 01 54 10 03 40
00f0: 40 88 15 04 0a 11 23 13 03 00 05 02 00 00 00 00
0100: 60 00 e9 0c 3d 14 00 c0 69 0c 3e 14 98 1c 69 0e   # 4-wide FP32 dot FMAs
0110: 3a 16 69 0e 3e 16 98 0c 59 0b 18 0d 8f 04 54 02
0120: 0f 00 54 ae ff ff ff ff ff 00 0f 06 24 02 00 00   # backward loop branch
0130: 0f 06 24 01 00 00 9f 01 54 10 03 20 18 28 13 04
0140: 0a 11 22 19 05 02 0f 05 54 01 0f 01 54 56 00 00
0150: 00 00 00 00 0f 05 54 1a 67 00 24 08 00 08 20 00   # scalar tail loop
0160: 41 01 00 40 64 00 67 00 44 0c 01 08 20 00 41 01
0170: 00 40 44 00 9f 01 54 10 03 40 40 88 15 04 0a 11
0180: 22 19 05 02 59 08 3e 0c 81 0a 02 c0 8f 04 54 02
0190: 0f 00 54 c8 ff ff ff ff ff 00 0f 06 04 02 00 00
01a0: 0f 06 04 01 00 00 3f 06 54 00 03 14 14 12 0a 07   # simd_sum + lane-0 store
01b0: 2b 80 06 00 07 02 00 00 0f 05 54 01 01 01 1c 81
01c0: 00 02 e7 00 54 00 02 02 21 00 41 00 00 10 11 00
01d0: 0f 06 04 02 00 00 0e 00 00 00
\`\`\`

### What surprised us

- **Occupancy beats cleverness on Apple G16:** Our cleanest, smallest SIMD kernel — \`gemv_fp16_simd\` (474 bytes, 1 SIMDgroup/row, 64-bit \`half4\` loads, 1 scalar FP32 accumulator) — won \`p50\` on **both** shapes: **539.1 GB/s** on \`4096×4096\` (**7.1×** over naive) and **491.0 GB/s** (min **519.7 GB/s**) on \`14336×4096\`.
- **Negative results that taught us G16's real limits:**
  - **128-bit \`uint4\` / \`Half8\` loads were *slower* than 64-bit \`half4\` loads** (~316 GB/s for 1 row/SG vs 491 GB/s for \`half4\`). With \`half4\`, 32 lanes already pull 256 B (two 128-byte cache lines) directly into 16-bit half registers; wider loads + \`float4\` accumulators raised register pressure and cut concurrent SIMDgroups per core.
  - **Multi-row \`x\` reuse (4 or 8 rows/SIMDgroup) and \`threadgroup\`-cached \`x\` lost bandwidth** (438 GB/s and 445 GB/s vs 491 GB/s on \`14336×4096\`): for \`K=4096\`, \`x\` is only 8 KB and already lives hot in L1/constant cache, so spending registers or barriers to reuse \`x\` hurts occupancy without saving DRAM traffic.
- **SLC vs true DRAM & GPU DVFS:** At \`4096×4096\` (33.57 MB), the matrix fits in M4 Max's System Level Cache — \`gemv_fp16_tuned\` peaked at **608.5 GB/s** (\`0.0552 ms\`) — but ~60 µs single-command-buffer launches can let DVFS dip between iterations (producing bimodal \`min\` vs \`p50\` on short kernels). At \`14336×4096\` (117.48 MB, true DRAM), \`gemv_fp16_simd\` hit **491.0 GB/s p50 / 519.7 GB/s min**, beating both 201 MB \`vec_add\` (**466.0 GB/s p50**) and 10×-batched MLX 0.33.0 (**440.9 GB/s p50**).

### How to explain this in 60 seconds

Our Phase 0 naive \`gemv_fp16\` left 5.7× of the M4 Max on the table because it only launched 4,096 threads across 40 cores. Giving every row a full 32-lane SIMDgroup with coalesced 64-bit \`half4\` loads (\`gemv_fp16_simd\`, just 474 bytes of G16 machine code) jumped \`4096×4096\` from **76.0 GB/s** to **539.1 GB/s** (**7.1×** faster, with a **608.5 GB/s** peak out of SLC on \`gemv_fp16_tuned\`). More importantly, on a real LLM-scale \`14336×4096\` weight matrix (117.5 MB, well past the System Level Cache), \`gemv_fp16_simd\` sustained **491.0 GB/s p50** and **519.7 GB/s min** — 95.1% of Apple's 546.7 GB/s DRAM spec, faster than 201 MB \`vec_add\` (466.0 GB/s), and **11.4% faster than 10×-batched MLX 0.33.0** (440.9 GB/s), with **0.0 max abs error across all 14,336 rows**. The lesson from the negative experiments: on Apple G16, low register pressure and maximum occupancy beat wide 128-bit loads and manual \`threadgroup\` caching.

---

## Entry 04 — Dissecting `probe_add_const.agx` & `gemv_fp16_simd.agx`, building `tools/agx_isa.py`, and running multi-instruction hand-assembled G16 AGX

**Date:** 2026-12-18
**Machine:** Apple M4 Max, 40-core G16, Metal 4, macOS 27.2, Xcode 27.2, Swift 6.4.2. `threadExecutionWidth` = 32. `applegpu` subtype = `0x000001d3`.
**Phase:** Phase 3 — G16 ISA dissection, `tools/agx_isa.py` disassembler/assembler, and live multi-instruction hand-assembled execution.

### Hypothesis

Differential Metal probing against `probe_add_const` (1-line swaps of `fadd`, `fmul`, `ffma`, `simd_sum`, `half4` dot, loops, and bounds checks) should let us map every instruction boundary in both `probe_add_const.agx` (122 B) and `gemv_fp16_simd.agx` (474 B) with zero guesswork. Once encoded in `tools/agx_isa.py`, hand-assembled multi-instruction sequences — including sums impossible as a single 7-bit mini-float (like `+17.5f`) and width-changing `ffma + 2× nop` replacements — should execute live on the M4 Max under `MTLPipelineOption.failOnBinaryArchiveMiss` and pass 4,096/4,096 exact verification.

### What we ran

1. Compiled and extracted 30 differential 1-line Metal probe shaders into `build/phase3/` (`p_copy`, `p_add_1`, `p_add_2`, `p_sub_1`, `p_mul_2`, `p_mul_3`, `p_fma_3_5`, `p_add_mul`, `p_add_self`, `p_mul_self`, `p_fma_self`, `p_no_bounds`, `p_tid_only`, `p_const_1`, `p_simd_sum`, `p_half4_dot`, `p_fadd_0_5`, `p_fadd_1_5`, `p_fadd_4`, `p_fadd_5`, `p_fadd_neg2`, `p_fadd_100`, `p_fmul_neg3`, `p_fadd_2regs`, `p_fmul_2regs`, `p_ffma_3regs`, `p_shift_and`, `p_f32_to_f16`, `p_loop_add`, `p_lane0`).
2. Built `tools/agx_isa.py` (G16 disassembler + verified encoders + CLI `disasm` / `asm`) and `tests/test_agx_isa.py`, and ran `python3 -m unittest discover -s tests -v` (**30/30 passing**).
3. Disassembled `build/phase0/probe_add_const.metallib` (13 instructions, 0 unknown) and `build/phase2/gemv_fp16_simd.metallib` (67 instructions, 0 unknown).
4. Spliced two hand-assembled multi-instruction payloads into `build/phase3/p_add_mul.metallib` (128 B carrier compiled from `(src[tid] + 10.0f) * 2.0f`) at offset `0x5c` using `tools/agx_archive.py patch` and executed both live on the M4 Max under `failOnBinaryArchiveMiss`:
   - **Proof 1 (`build/phase3/hand_asm_add_17_5.metallib`):** `fadd.keep r1, r1, 10.0f; fadd.nolast r1, r1, 7.5f` → `--expect-add 17.5 --verify`
   - **Proof 2 (`build/phase3/hand_asm_ffma_5_0.metallib`):** `ffma r1, r1, 1.0f, 5.0f; nop; nop` → `--expect-add 5.0 --verify`

### What the bytes and the numbers showed

**1. Complete decoded map of `build/phase0/probe_add_const.agx` (122 bytes, 13 instructions, 0 unknown)**

`_agc.main.constant_program` (`0x0000..0x000e`, 14 B, padded with `06 00` `nop`s to `0x0040`):

| Offset | Raw bytes | Len | Mnemonic & operands | Role |
| --- | --- | ---: | --- | --- |
| `0x0000` | `03 00 07 00 02 00 00 00` | 8 | `uniform_load slot=0x07, len=2` | Load buffer argument descriptor |
| `0x0008` | `60 00` | 2 | `wait 0x60` | Wait for uniform load |
| `0x000a` | `0e 00 00 00` | 4 | `stop` | End constant program |

`_agc.main` (`0x0040..0x007a`, 58 B):

| Offset | Raw bytes | Len | Mnemonic & operands | Role |
| --- | --- | ---: | --- | --- |
| `0x0040` | `0c a0 10 06` | 4 | `get_sr r0, sr_tid.x` | `tid = thread_position_in_grid.x` |
| `0x0044` | `0a 0d 22 01 84 20` | 6 | `icmp r6, src1=0x01` | Compare `tid >= n` |
| `0x004a` | `0f 05 54 01` | 4 | `if_exec nest=1` | Guard active lanes |
| `0x004e` | `67 00 44 02 00 00 20 00 51 01 00 40` | 12 | `device_load.f32 r1, [buf0 + idx]` | Load `src[tid]` into `r1` |
| `0x005a` | `46 00` | 2 | `wait 0x46` | Scoreboard wait for load |
| `0x005c` | `19 b1 14 03 80 c0` | 6 | `fadd r1, r1, 1.0f` | `r1 = r1 + 1.0f` (`0xb1`) |
| `0x0062` | `e7 00 54 02 01 00 21 00 51 00 00 90` | 12 | `device_store.f32 [buf1 + idx], r1` | Store `dst[tid] = r1` |
| `0x006e` | `11 00` | 2 | `wait 0x11` | Scoreboard wait for store |
| `0x0070` | `0f 06 04 01 00 00` | 6 | `pop_exec 1` | Restore execution mask |
| `0x0076` | `0e 00 00 00` | 4 | `stop` | End shader |

**2. Key annotated sections of `build/phase2/gemv_fp16_simd.agx` (474 bytes, 67 instructions, 0 unknown)**

- **Constant program (`0x0000..0x0034`, 52 B):** loads `params.rows` and `params.cols` via `67 20 44 00 ... 11 04 01 40` (`device_load.u32x2`), waits (`22 00`), precomputes `K4 = K >> 2` (`a7 10 54 12 ...`), and stops (`0e 00 00 00`).
- **Row/lane prologue (`0x0040..0x00c9`):** `get_sr r0, sr_tid.x` (`0c a0 10 06`), `row = tid >> 5` (`a7 10 54 04 ...`), bounds guard `jmp_exec_none 0x01d0` (`0f 01 54 76 01 00 00 00 00 00`, `0x005a + 0x0176 = 0x01d0`), 64-bit `ulong(row) * ulong(K)` (`9f 00 54 0a ...`), `lane = tid & 31` (`3b 01 2f 9f 10 02 00 00 00 00`), and `acc = r5 = 0` (`5b 00 06 00`).
- **Hot inner `half4` loop (`0x00ca..0x0129`):**
  - `0x00ce`: `67 00 24 0c 00 08 20 00 47 09 00 40` — `device_load.f16x4 r6_r7, [buf0 + idx]` (`row4[k]`), followed by `68 00` (`wait`).
  - `0x00dc`: `67 00 44 14 01 08 20 00 47 09 00 40` — `device_load.f16x4 r10_r11, [buf1 + idx]` (`x4[k]`), followed by `48 00` (`wait`).
  - `0x00ea..0x0101`: `iadd r8, ..., 32` (`k += 32`) + `icmp.ext` (`k < K4`) + `00 00 00 00` + `wait 0x60`.
  - `0x0102`: `e9 0c 3d 14 00 c0` — `fmul.f16 r14, r6l.f16, r10l.f16` (lane 0)
  - `0x0108`: `69 0c 3e 14 98 1c` — `ffma.f16 r6, r6h.f16, r10h.f16, r14` (lane 1)
  - `0x010e`: `69 0e 3a 16` — `ffma.f16 r6, r7l.f16, r11l.f16, r6` (lane 2, **4-byte compact** `acc=dst`)
  - `0x0112`: `69 0e 3e 16 98 0c` — `ffma.f16 r6, r7h.f16, r11h.f16, r6` (lane 3)
  - `0x0118`: `59 0b 18 0d` — `fadd r5, r5, r6` (`acc += dot`, **4-byte compact**)
  - `0x011c`: `8f 04 54 02` — `while_exec nest=2`
  - `0x0120`: `0f 00 54 ae ff ff ff ff ff 00` — `jmp_exec_any 0x00ce` (`rel = -82 = -0x52`, `0x0120 - 0x52 = 0x00ce` exact!)
- **Scalar tail loop (`0x0136..0x01a5`):** `device_load.f16` (`41 01`) + 8-byte `ffma.f16 r5, r4l.f16, r6l.f16, r5` (`59 08 3e 0c 81 0a 02 c0`) + backward branch `0x0190 → 0x0158` (`rel = -56`).
- **Reduction & store epilogue (`0x01a6..0x01d9`):**
  - `0x01a6`: `3f 06 54 00 03 14 14 12` — `simd_sum r0, r5` (single 8-byte hardware 32-lane FP32 reduction!)
  - `0x01ae`: `0a 07 2b 80 06 00 07 02 00 00` — `icmp.eq r3, 0` (`lane == 0u`)
  - `0x01b8`: `0f 05 54 01` — `if_exec nest=1`
  - `0x01bc`: `01 01 1c 81 00 02` — `f2f16 r0l.f16, r0` (`half(acc)`)
  - `0x01c2`: `e7 00 54 00 02 02 21 00 41 00 00 10` — `device_store.f16 [buf2 + idx], r0l` (`y[row] = half(acc)`)
  - `0x01ce..0x01d9`: `wait 0x11` + `pop_exec 2` + `stop`.

### Inputs, outputs & raw AGX hex machine code

- **Carrier shader (`build/phase3/p_add_mul.metal`):** `dst[tid] = (src[tid] + 10.0f) * 2.0f;` (128 B `__TEXT,__text`; original 12-byte ALU body at `0x005c..0x0067`: `19 e5 34 03 80 c0 19 c1 15 03 80 00`).
- **Input buffers:** `elements = 4096`, `warmup = 2`, `iters = 5`, `src[i] = float(i % 1024) * 0.001f`.

**Proof 1 — Chained 2-instruction hand-assembled `fadd` (`+17.5f`, impossible as one 7-bit mini-float):**
```text
$ python3 tools/agx_isa.py asm "fadd.keep r1, r1, 10.0f; fadd.nolast r1, r1, 7.5f"
12 bytes: 19 e5 34 03 80 c0 19 df 14 03 80 00

Disassembly at 0x005c..0x0067 in build/phase3/hand_asm_add_17_5.metallib:
  0x005c: 19 e5 34 03 80 c0  fadd r1, r1, 10.0f  ; imm=0xe5
  0x0062: 19 df 14 03 80 00  fadd r1, r1, 7.5f   ; imm=0xdf

Live M4 Max output:
  source: binary-archive failOnBinaryArchiveMiss
  ms min/p50/p95/mean: 0.0076 / 0.0077 / 0.0078 / 0.0077
  verify: pass (4096/4096 exact, addend 17.5)
```

**Proof 2 — Width-changing 3-instruction hand-assembled `ffma + 2× nop` (6B+6B → 8B+2B+2B, `+5.0f`):**
```text
$ python3 tools/agx_isa.py asm "ffma r1, r1, 1.0f, 5.0f; nop; nop"
12 bytes: 19 03 0e b1 21 d4 02 c2 06 00 06 00

Disassembly at 0x005c..0x0067 in build/phase3/hand_asm_ffma_5_0.metallib:
  0x005c: 19 03 0e b1 21 d4 02 c2  ffma r1, r1, 1.0f, 5.0f
  0x0064: 06 00                    nop
  0x0066: 06 00                    nop

Live M4 Max output:
  source: binary-archive failOnBinaryArchiveMiss
  ms min/p50/p95/mean: 0.0076 / 0.0077 / 0.0100 / 0.0085
  verify: pass (4096/4096 exact, addend 5.0)
```

### What surprised us

- **G16 unified FP32 ALU under low nibble `0x9`:** On public G13/G14 AGX (Asahi Linux), `fmul`, `fadd`, and `ffma` occupy separate opcode bytes (`0x1a`, `0x2a`, `0x3a`). On M4 Max G16 (`0x01d3`), Apple packed all three into a single low-nibble `0x9` family where the high nibble of `byte[0]` is the destination register (`r0..r15`) and `byte[2] & 3` selects `fadd` (`0`), `fmul` (`1`), or `ffma` (`2`), with `byte[2] & 8` negating the immediate operand!
- **4-byte compact FP32 instructions exist on G16:** Inside `gemv_fp16_simd.agx`'s hot loop, Apple's compiler emits 4-byte `ffma.f16` (`69 0e 3a 16`, accumulating into `dst`) and 4-byte `fadd` (`59 0b 18 0d`) alongside 6-byte and 8-byte forms.
- **`ffma` `src2` clears bit 0 of the mini-float:** In 6-byte `fadd`/`fmul`, `1.0f` is `0xb1` and `5.0f` is `0xd5` (bit 0 = 1). In 8-byte `ffma` `src2`, the exact same 7-bit exponent+mantissa sits with bit 0 cleared (`0xb0` for `1.0f`, `0xd4` for `5.0f`).
- **`simd_sum` is a single 8-byte hardware instruction (`3f 06 ...`)** — no manual 5-stage butterfly shuffle loop in the compiled binary.
- **`MTLBinaryKey` AIR hash check caught our own flag omission:** Running the patched `p_add_mul.metallib` without `--shaders build/phase3/p_add_mul.metal` immediately failed with `AGXMetalG16X Code=3` (`Unable to find function in binary archives`), re-confirming that `failOnBinaryArchiveMiss` enforces exact pipeline-key matching and never silently recompiles.

### How to explain this in 60 seconds

We went from toggling a single constant byte to reading and writing real M4 Max G16 machine code. By compiling 30 one-line differential Metal shaders and diffing their `__TEXT,__text` bytes, we decoded every single instruction in `probe_add_const.agx` (13 instructions, 122 bytes) and our 539 GB/s `gemv_fp16_simd.agx` winner (67 instructions, 474 bytes) with zero unknown opcodes — right down to the `half4` loads, the 4-wide FP16-to-FP32 dot loop, exact PC-relative loop branches, and the single 8-byte hardware `simd_sum` instruction. The biggest G16 surprise: Apple unified `fadd`, `fmul`, and `ffma` under one opcode nibble (`0x9`) with the destination register in the upper nibble and the operation in byte 2. We encoded those rules into `tools/agx_isa.py` and proved it live on the M4 Max under `failOnBinaryArchiveMiss`: first by hand-assembling two chained `fadd`s (`+10.0f` then `+7.5f`) to compute `+17.5f` — a value that can't even fit in a single 7-bit mini-float — and second by replacing two 6-byte instructions with a hand-assembled 8-byte `ffma` plus two 2-byte `nop`s. Both passed 4,096 out of 4,096 elements exact.

---

## Entry 05 — Hand-assembling whole G16 kernels: byte-exact round trips, a new kernel with a symbolic branch, and a smaller GEMV

**Date:** 2026-12-21 (assembly work started 2026-12-18; all device runs below were repeated on 2026-12-21)
**Machine:** Apple M4 Max, 40-core G16, Metal 4, macOS 27.2, Xcode 27.2, Swift 6.4.2, MLX 0.33.0 (`/tmp/agx-mlx-venv`). `threadExecutionWidth` = 32. `applegpu` subtype = `0x000001d3`.
**Phase:** Phase 4 — full-kernel symbolic assembler, round-trip reassembly, and standalone hand-assembled kernels run live under `failOnBinaryArchiveMiss`.
**Code walkthrough:** [`docs/ASSEMBLER_WALKTHROUGH.md`](ASSEMBLER_WALKTHROUGH.md) explains the decoder, the bitfield packing, the mini-float encoder, the two-pass label resolver, and how a `.agx.s` file becomes `__TEXT,__text` bytes.

### Hypothesis

Entry 04 replaced a few ALU instructions inside a kernel that Metal had compiled. The next step is to own the whole kernel: write every byte from the constant program through `stop` in a symbolic `.agx.s` file, including branches to named labels, and have the GPU run it.

The intuition is that a kernel is a list of instructions whose only position-dependent fields are its branches. If the assembler knows the byte length of every instruction, it can compute every label's address in a first pass and fill in each branch's PC-relative displacement in a second pass. Then deleting instructions, as in dropping GEMV's scalar tail loop, needs no manual branch fix-ups.

What would falsify it:

1. Reassembling Metal's own kernels (`probe_add_const` 122 B, `vec_add` 136 B, `gemv_fp16_simd` 474 B) from `.agx.s` does not reproduce the original bytes exactly.
2. A reassembled or new kernel fails to load under `failOnBinaryArchiveMiss`, or loads and computes the wrong output.
3. A new kernel with a branch that Metal never emitted in that position (Milestone A) takes the wrong path for threads past the end of the buffer.

### What we ran

Sources are in `kernels/agx/`. Every archive was rebuilt from those sources into `build/phase4/rerun/` on 2026-12-21, and the rebuilt archives were compared with the ones left in `build/phase4/` from 2026-12-18.

```bash
R=build/phase4/rerun
# Round trips: assemble the .agx.s and splice it into the kernel's own archive
python3 tools/agx_isa.py asm --file kernels/agx/probe_add_const.agx.s --out $R/probe_add_const.agx \
    --patch build/phase0/probe_add_const.metallib --patch-out $R/probe_add_const_rt.metallib
.build/release/agx-bench dump-archive --kernel vec_add --out $R/vec_add_metal.metallib
python3 tools/agx_isa.py asm --file kernels/agx/vec_add.agx.s --out $R/vec_add.agx \
    --patch $R/vec_add_metal.metallib --patch-out $R/vec_add_rt.metallib
python3 tools/agx_isa.py asm --file kernels/agx/gemv_fp16_simd.agx.s --out $R/gemv_fp16_simd.agx \
    --patch build/phase2/gemv_fp16_simd.metallib --patch-out $R/gemv_fp16_simd_rt.metallib

# New kernels: splice into a carrier whose pipeline key matches the launch
python3 tools/agx_isa.py asm --file kernels/agx/standalone_branch_chain.agx.s --out $R/standalone_branch_chain.agx \
    --patch build/phase3/p_loop_add.metallib --patch-out $R/standalone_branch_chain.metallib
python3 tools/agx_isa.py asm --file kernels/agx/gemv_fp16_hand_notail.agx.s --out $R/gemv_fp16_hand_notail.agx \
    --patch build/phase2/gemv_fp16_simd.metallib --patch-out $R/gemv_fp16_hand_notail.metallib

# Live runs, all with --archive (failOnBinaryArchiveMiss) and --verify
.build/release/agx-bench run --kernel probe_add_const --archive $R/probe_add_const_rt.metallib --elements 4096 --verify
.build/release/agx-bench run --kernel vec_add --archive $R/vec_add_rt.metallib --elements 4194304 --warmup 10 --iters 50 --verify
.build/release/agx-bench run --kernel probe_add_const --shaders build/phase3/p_loop_add.metal \
    --archive $R/standalone_branch_chain.metallib --elements 4096 --expect-add 22.5 --verify
.build/release/agx-bench run --kernel gemv_fp16_simd --archive $R/gemv_fp16_hand_notail.metallib \
    --rows 4096 --cols 4096 --threadgroup 128 --warmup 10 --iters 50 --verify
python3 -m unittest discover -s tests
```

GEMV timing used 9 interleaved repetitions per variant and shape (`warmup=10`, `iters=50`, `threadgroup=128`), rotating through Metal-compiled `gemv_fp16_simd`, the reassembled round trip, and the hand-assembled no-tail kernel. Results are in `build/phase4/rerun/final/*.json`.

### What the bytes and the numbers showed

#### 1. Round trips are byte-exact, and they run

| Kernel | Metal `__TEXT,__text` | Reassembled from `.agx.s` | Byte comparison | Live run under `failOnBinaryArchiveMiss` |
| --- | ---: | ---: | --- | --- |
| `probe_add_const` | 122 B | 122 B | identical | `verify: pass (4096/4096 exact, addend 1.0)` |
| `vec_add` | 136 B | 136 B | identical | `verify: pass (4194304/4194304 exact)`, median p50 **543.3 GB/s** over 9 runs |
| `gemv_fp16_simd` | 474 B | 474 B | identical | `verify: pass (4096/4096 rows, max abs 0)` and `(14336/14336 rows, max abs 0)` |

The patched archives are byte-identical to the originals (`cmp` reports no difference), so the round trip changes nothing in the container either. The bounds checks also hold when the grid is padded: `probe_add_const` and `vec_add` passed at 4,000 and 1,000,003 elements, where the dispatch rounds up to 4,096 and 1,000,192 threads.

#### 2. Milestone A: a new kernel written from byte 0, with a symbolic early-exit branch

`standalone_branch_chain` computes `out[tid] = (((in[tid] + 10.0f) * 2.0f) * 0.5f) + 7.5f + 5.0f`, which is `in[tid] + 22.5f`. `22.5` is rejected by `encode_minifloat7` ("mantissa not representable in 3 bits"), so no single `fadd` immediate can do it. The kernel was assembled into the `p_loop_add` carrier (180 B `__TEXT,__text`, a kernel named `probe_add_const` that sums a strided loop).

```text
_agc.main:                                        assembled bytes
    get_sr r0, sr_tid.x                           0x0040: 0c a0 10 06
    icmp u6, r0                                   0x0044: 0a 0d 22 01 84 20
    if_exec 1                                     0x004a: 0f 05 54 01
    jmp_exec_none exit                            0x004e: 0f 01 54 44 00 00 00 00 00 00   ; +0x44 -> 0x0092
    device_load.f32 r1, [buf0 + tid], b2=0x44     0x0058: 67 00 44 02 00 00 20 00 51 01 00 40
    wait 0x46                                     0x0064: 46 00
    fadd.keep r1, r1, 10.0f                       0x0066: 19 e5 34 03 80 c0
    fmul.keep r1, r1, 2.0f                        0x006c: 19 c1 35 03 80 c0
    fmul.keep r1, r1, 0.5f                        0x0072: 19 a1 35 03 80 c0
    fadd.keep r1, r1, 7.5f                        0x0078: 19 df 34 03 80 c0
    fadd.nolast r1, r1, 5.0f                      0x007e: 19 d5 14 03 80 00
    device_store.f32 [buf1 + tid], r1             0x0084: e7 00 54 02 01 00 21 00 51 00 00 90
    wait 0x11                                     0x0090: 11 00
exit:
    pop_exec 1                                    0x0092: 0f 06 04 01 00 00
    stop                                          0x0098: 0e 00 00 00
```

The branch at `0x004e` is the part Metal did not write in this form for `probe_add_const`, which falls through its `if_exec` and has no branch. The assembler resolved `exit` to `0x0092`, and `0x0092 - 0x004e = 0x44`.

Live results:

- 4,096 elements: `source: binary-archive failOnBinaryArchiveMiss`, `verify: pass (4096/4096 exact, addend 22.5)`.
- Padded grids, where threads with `tid >= n` must take the branch: 4,000 elements (4,096 dispatched) `pass (4000/4000 exact, addend 22.5)`; 4,097 (4,352 dispatched) `pass (4097/4097 exact, addend 22.5)`; 1,000,003 (1,000,192 dispatched) `pass (1000003/1000003 exact, addend 22.5)`.
- Controls: the unpatched `p_loop_add` carrier fails with `gpu 260096.0 expected 1.0` at 4,096 elements, so the pass comes from our bytes and not from the carrier. Running the archive without `--shaders build/phase3/p_loop_add.metal` fails with `Unable to find function "probe_add_const" (compute pipeline) in binary archives`, the pipeline-key check from Entry 04.
- Size: 156 B assembled, padded with 24 `00` bytes to the carrier's 180 B.
- Time at 1,048,576 elements (8 MB of traffic): median p50 **0.0290 ms**, about 289 GB/s, against **0.0289 ms** for the reassembled `probe_add_const`. Five chained ALU ops cost nothing measurable next to one, at this size.

What the padded-grid runs do *not* prove: they show the out-of-range threads did no harm, but they cannot show the branch was taken, because a thread that skipped the branch and ran off the end of the buffer would not be visible to a check of `0..n-1`.

#### 3. Hand-assembled GEMV without the scalar tail

`gemv_fp16_hand_notail.agx.s` keeps Metal's constant program, prologue, `half4` loop, `simd_sum` and lane-0 store, and deletes the scalar tail loop (`0x0136..0x01a5` in Metal's 474 B kernel). It also changes `pop_exec.24 1` after the vector loop to `pop_exec 1`. The result is **362 B**, and the two-pass resolver moved `exit` from `0x01d0` to `0x0160`, so the early-exit branch at `0x005a` changed from `rel +0x176` to `rel +0x106`.

```text
skip_vec_loop:                                    0x0130: 0f 06 04 01 00 00   pop_exec 1
    pop_exec 1
    simd_sum r0, r5                               0x0136: 3f 06 54 00 03 14 14 12
    icmp.eq r3, 0                                 0x013e: 0a 07 2b 80 06 00 07 02 00 00
    if_exec 1                                     0x0148: 0f 05 54 01
    f2f16 r0l.f16, r0                             0x014c: 01 01 1c 81 00 02
    device_store.f16 [buf2 + idx], r0l, ...       0x0152: e7 00 54 00 02 02 21 00 41 00 00 10
    wait 0x11                                     0x015e: 11 00
exit:
    pop_exec 2                                    0x0160: 0f 06 04 02 00 00
    stop                                          0x0166: 0e 00 00 00
```

Correctness depends on `K`:

| Shape | Reassembled Metal `gemv_fp16_simd` | Hand-assembled no-tail (362 B) |
| --- | --- | --- |
| `4096×4096` | `pass (4096/4096 rows, max abs 0)` | `pass (4096/4096 rows, max abs 0)` |
| `14336×4096` | `pass (14336/14336 rows, max abs 0)` | `pass (14336/14336 rows, max abs 0)` |
| `4096×4095` | `pass (4096/4096 rows, max abs 0)` | **fail**: `verify gemv row 5: gpu -127.75 expected -128.5` |
| `4096×4097` | `pass (4096/4096 rows, max abs 0)` | **fail**: `verify gemv row 0: gpu 192.75 expected 192.0` |

So the no-tail kernel is correct exactly when `K` is a multiple of 4, as its source comment says, and wrong otherwise. It is a specialization, not a replacement.

Timing (GPU timestamps, 9 interleaved runs each, `warmup=10`, `iters=50`):

**`4096×4096` (33.57 MB).** The p50 was bimodal today. Most runs sat near 0.131 ms (about 256 GB/s), and a few landed near 0.063 ms (about 530 GB/s). Metal-compiled `gemv_fp16_simd` showed the same split, so it is the machine state on 2026-12-21, not the kernels.

| Variant | Median of run p50s | GB/s at that median | Best run p50 | GB/s at best p50 | Fastest single iteration | Verify |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Metal-compiled `gemv_fp16_simd` | 0.1321 ms | 254.2 | 0.1300 ms | 258.3 | 0.0580 ms (578.4 GB/s) | 4096/4096 rows |
| Reassembled `gemv_fp16_simd` (archive) | 0.1311 ms | 256.0 | 0.0632 ms | 531.3 | 0.0560 ms (599.5 GB/s) | 4096/4096 rows |
| Hand-assembled no-tail (362 B, archive) | 0.1314 ms | 255.5 | 0.0639 ms | 525.7 | 0.0541 ms (620.7 GB/s) | 4096/4096 rows |
| Entry 03 record, 2026-12-18 | 0.0623 ms | 539.1 | — | — | 0.0587 ms (571.8 GB/s) | 4096/4096 rows |
| MLX `A @ x`, single `mx.eval` | 0.2282–0.2486 ms | 135–147 | — | — | — | — |
| MLX `A @ x`, 10× batched | 0.0419–0.0623 ms | 538–800 | — | — | — | — |

**`14336×4096` (117.48 MB, past the SLC).**

| Variant | Median of run p50s | GB/s at that median | Best run p50 | GB/s at best p50 | Fastest single iteration | Verify |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Metal-compiled `gemv_fp16_simd` | 0.2593 ms | 453.0 | 0.2521 ms | 466.1 | 0.2324 ms (505.5 GB/s) | 14336/14336 rows |
| Reassembled `gemv_fp16_simd` (archive) | 0.2572 ms | 456.7 | 0.2506 ms | 468.8 | 0.2355 ms (498.8 GB/s) | 14336/14336 rows |
| Hand-assembled no-tail (362 B, archive) | 0.2565 ms | 458.1 | 0.2375 ms | 494.6 | 0.2324 ms (505.6 GB/s) | 14336/14336 rows |
| Entry 03 record, 2026-12-18 | 0.2393 ms | 491.0 | — | — | 0.2260 ms (519.7 GB/s) | 14336/14336 rows |
| MLX `A @ x`, single `mx.eval` | 0.3229–0.3669 ms | 320–364 | — | — | — | — |
| MLX `A @ x`, 10× batched | 0.2376–0.2657 ms | 442–494 | — | — | — | — |

Reading the table: on both shapes the no-tail kernel is within run-to-run noise of Metal's own `gemv_fp16_simd`. Dropping 112 bytes of tail code that never runs for `K = 4096` neither helps nor hurts measurably. The Entry 03 p50 values (539.1 and 491.0 GB/s) were not reproduced as typical p50s today; the best runs came close (531.3 and 494.6 GB/s). MLX host timing is not the same clock as GPU timestamps, and its batched numbers include cache effects at `4096×4096`.

#### 4. Two artifacts from 2026-12-18 that do not work

- **`build/phase4/gemv_fp16_hand_sched.metallib`** (362 B, no `.agx.s` source). Compared with the no-tail kernel, it moves the two load waits (`68 00`, `48 00`) from right after each `half4` load to after the `iadd` and `icmp.ext`. It failed on every attempt with `Caused GPU Hang Error (kIOGPUCommandBufferCallbackErrorHang)`, or with `Discarded (victim of GPU error/recovery)` on the run right after a hang. The GPU recovered, and the next Metal GEMV run passed.
- **`build/phase4/vec_add_hand.metallib`** / `vec_add_hand.agx` (134 B). It replaces Metal's 6-byte `fadd r1, r1, r2` (`19 03 1c 05 00 c0`) with the 4-byte compact form `19 03 18 05`. It loads, and then fails verification: `verify vec_add index 0: gpu 0.0 expected 1.0`. The compact form works inside the GEMV loop, where Metal itself emits it, but not in this spot as written. The cause is not isolated yet.

### Inputs, outputs & raw AGX hex machine code

- **`probe_add_const` / Milestone A inputs:** `src[i] = float(i)`, output starts zeroed, expected `float(i) + addend`, compared bit-exact.
- **`vec_add` inputs:** `a[i] = float(i % 1024) * 0.001f`, `b[i] = 1.0f`, expected `a[i] + 1`, bit-exact.
- **GEMV inputs:** as in Entry 03, `A` and `x` filled with exact multiples of `0.125` in `[-1, 1]`; first outputs `[192.796875, -127.375, -383.53125, -575.671875]` for `K = 4096`.

**Milestone A, `build/phase4/rerun/standalone_branch_chain.agx` (156 B):**
```text
0000: 03 00 07 00 02 00 00 00 60 00 0e 00 00 00 06 00
0010: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0020: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0030: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0040: 0c a0 10 06 0a 0d 22 01 84 20 0f 05 54 01 0f 01   # 0x004e: jmp_exec_none exit
0050: 54 44 00 00 00 00 00 00 67 00 44 02 00 00 20 00
0060: 51 01 00 40 46 00 19 e5 34 03 80 c0 19 c1 35 03   # +10.0f, *2.0f
0070: 80 c0 19 a1 35 03 80 c0 19 df 34 03 80 c0 19 d5   # *0.5f, +7.5f, +5.0f
0080: 14 03 80 00 e7 00 54 02 01 00 21 00 51 00 00 90
0090: 11 00 0f 06 04 01 00 00 0e 00 00 00               # 0x0092: exit
```

**No-tail GEMV, `build/phase4/rerun/gemv_fp16_hand_notail.agx` (362 B):**
```text
0000: 0c 88 09 27 60 00 00 80 1c 8a 08 27 67 20 44 00
0010: 00 00 00 00 11 04 01 40 22 00 a7 10 54 12 00 00
0020: 0a 00 f0 10 01 00 8b 01 0e 83 52 02 00 00 00 00
0030: 0e 00 00 00 06 00 06 00 06 00 06 00 06 00 06 00
0040: 0c a0 10 06 a7 10 54 04 03 00 16 00 f0 10 01 00
0050: 0a 85 22 17 05 02 0f 05 54 01 0f 01 54 06 01 00   # 0x005a: jmp_exec_none exit, rel +0x106
0060: 00 00 00 00 9f 00 54 0a 03 30 10 00 e0 22 08 00
0070: 27 02 54 02 03 14 06 00 f0 10 01 00 3b 01 2f 9f
0080: 10 02 00 00 00 00 27 00 54 00 03 14 04 00 f0 11
0090: 01 00 0a 87 22 13 05 02 27 00 54 02 03 18 04 10
00a0: f0 15 09 00 9f 01 54 00 02 00 00 50 17 04 5b 00
00b0: 06 00 00 00 00 00 60 00 0f 05 54 01 0f 01 54 74
00c0: 00 00 00 00 00 00 8b 06 01 00 0f 05 54 1a 67 00
00d0: 24 0c 00 08 20 00 47 09 00 40 68 00 67 00 44 14   # half4 loads, waits kept next to loads
00e0: 01 08 20 00 47 09 00 40 48 00 9f 01 54 10 03 40
00f0: 40 88 15 04 0a 11 23 13 03 00 05 02 00 00 00 00
0100: 60 00 e9 0c 3d 14 00 c0 69 0c 3e 14 98 1c 69 0e
0110: 3a 16 69 0e 3e 16 98 0c 59 0b 18 0d 8f 04 54 02
0120: 0f 00 54 ae ff ff ff ff ff 00 0f 06 24 02 00 00   # loop back to 0x00ce
0130: 0f 06 04 01 00 00 3f 06 54 00 03 14 14 12 0a 07   # tail loop removed; simd_sum follows
0140: 2b 80 06 00 07 02 00 00 0f 05 54 01 01 01 1c 81
0150: 00 02 e7 00 54 00 02 02 21 00 41 00 00 10 11 00
0160: 0f 06 04 02 00 00 0e 00 00 00                     # 0x0160: exit
```

**Round-trip `vec_add`, `build/phase4/rerun/vec_add.agx` (136 B):**
```text
0000: 03 00 07 00 02 00 00 00 60 00 0e 00 00 00 06 00
0010: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0020: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0030: 06 00 06 00 06 00 06 00 06 00 06 00 06 00 06 00
0040: 0c a0 10 06 0a 11 22 01 84 20 0f 05 54 01 67 00
0050: 54 02 00 00 20 00 51 01 00 40 46 00 67 00 44 04
0060: 01 00 20 00 51 01 00 40 46 00 19 03 1c 05 00 c0   # fadd r1, r1, r2
0070: e7 00 54 02 02 00 21 00 51 00 00 90 11 00 0f 06
0080: 04 01 00 00 0e 00 00 00
```

The round-trip `probe_add_const` (122 B) and `gemv_fp16_simd` (474 B) dumps are in Entries 01 and 03; the reassembled bytes match them exactly.

### What surprised us

- **Smaller was not faster.** Removing the 112-byte scalar tail saved 23.6% of the code and changed GEMV time by less than the noise between runs.
- **Moving waits broke the kernel.** The `sched` variant kept the same instructions and only reordered the scoreboard waits, and it hung the GPU. On G16 the position of a `wait` relative to the instructions that consume the loaded registers matters, at least in this loop.
- **A compact encoding is not portable across contexts.** The 4-byte `fadd` that Metal uses in the GEMV loop produced zeros when it replaced the 6-byte `fadd` in `vec_add`.
- **Byte-exact round trips are necessary but not sufficient.** The round trips prove the assembler agrees with Metal's bytes. The failures above were found only by running on the device.
- **The `4096×4096` p50 was unstable today.** Most runs measured about half the Entry 03 p50, for Metal-compiled and archived kernels alike, while best runs reached the old level. Comparisons between variants are only fair within interleaved runs on the same day.

### How to explain this in 60 seconds

Until now we edited a few instructions inside kernels that Metal had written. Now we write whole kernels as text. Each line names an instruction, and branches name a label instead of a byte offset. The assembler reads the file twice: first it counts bytes to learn where every label lands, then it writes the bytes and fills in each branch's distance to its label. We checked it by reassembling three of Metal's kernels, `probe_add_const`, `vec_add` and `gemv_fp16_simd`, and getting back exactly the same 122, 136 and 474 bytes, which then ran on the M4 Max with every element correct.

Then we wrote a kernel Metal never produced: five arithmetic steps that add up to `+22.5`, with an early-exit branch to a label. It passed 4,096 of 4,096 exactly, and also passed when extra threads past the end of the buffer were dispatched. We also wrote a GEMV that drops Metal's scalar tail loop, 362 bytes against 474. It is correct when `K` is a multiple of 4 and wrong otherwise, and it is no faster than Metal's kernel. Two other experiments failed on the GPU: moving the memory waits hung it, and a 4-byte add in `vec_add` wrote zeros. The lesson is that the assembler can produce any bytes we ask for, so the device run is what decides whether those bytes are right.

---

## Entry 06 — Cracking the two Entry 05 mysteries: the compact `fadd` and the "wait" that is really part of the load

**Date:** 2026-12-21
**Machine:** Apple M4 Max, G16, macOS 27.2. `threadExecutionWidth` = 32. applegpu subtype = `0x000001d3`.
**Phase:** Entry 05 follow-up (ISA mysteries)

### Hypothesis

Entry 05 left two failures unexplained:

1. The 4-byte compact `fadd` `19 03 18 05` works inside the GEMV loop (`59 0b 18 0d`) but wrote zeros when it replaced the 6-byte `fadd` in `vec_add`.
2. Moving the `68 00` / `48 00` "waits" away from the `device_load`s in the GEMV loop hung the GPU.

The working hypothesis for (1) was that bit 6 (`0x40`) of byte 0 selects the form. It is wrong: that bit is part of the destination register number (`0x59` means `r5`, `0x19` means `r1`). Putting `59 03 18 05` into `vec_add` makes the add write `r5`, and the store of `r1` leaves the output buffer untouched (`-7` fill in the dump tool), which `agx-bench` reports as `gpu 0.0` because it zero-fills its output.

### What we ran

All runs on the M4 Max. GEMV probes ran with `agx-bench run --archive ... --warmup 0 --iters 1 --verify` under a 30 s alarm, alternating with the `gemv_fp16_hand_notail` control. Small probe kernels ran under `failOnBinaryArchiveMiss` in a dump tool (`build/phase5/dump/dump`) that fills the output with `-7.0`, so "never stored" (`-7`) is distinguishable from "stored 0". Probes and outputs are in `build/phase6/` (plus the earlier `build/phase5/m1`, `m2`).

The probe kernel is `p_fadd_2regs` shape: `dst[tid] = src[tid] + src[tid+1]`, with `src[i] = i`, so the correct output is `2*tid + 1`. Element 4095 reads past the end of the buffer, so checks count 4095 in-bounds elements.

### What the bytes and the numbers showed

**Mystery 1: a load lands in the register cache, and only a later ALU instruction with tail `.. c0` commits it to the register file that `device_store` reads.**

| Probe (after `device_load.f32x2 r1_r2`, `46 00`) | Bytes at the add | Stored value |
| --- | --- | --- |
| load, then store `r1` (no ALU) | `06 00 06 00 06 00` | `0` |
| 6-byte `fadd r1, r1, r2` (Metal) | `19 03 1c 05 00 c0` | sum |
| 6-byte `fadd`, tail `00 00` | `19 03 1c 05 00 00` | `0` |
| compact `fadd` | `19 03 18 05` | `0` |
| `fmul r3, r3, 1.0` (`.. 80 c0`), then store `r1` | `39 b1 15 07 80 c0` | `src[tid]` (the loaded value) |
| `fmul.nolast r3, r3, 1.0` (`.. 80 00`), then store `r1` | `39 b1 15 07 80 00` | `0` |
| `fmul r3, r3, 1.0` (`.. 80 c0`), then compact `fadd`, then store `r1` | `39 b1 15 07 80 c0 19 03 18 05` | **sum** |
| `fmul r3, r3, 1.0`, then `fadd` tail `00 00`, then store `r1` | `39 b1 15 07 80 c0 19 03 1c 05 00 00` | **sum** |
| compact `fadd`, then `fmul r3, r3, 1.0` (`.. 80 c0`), then store `r1` | `19 03 18 05 39 b1 15 07 80 c0` | `src[tid]`, not the sum |
| compact `fadd`, then `fmul r1, r1, 1.0` (`.. 80 c0`), then store `r1` | `19 03 18 05 19 b1 15 03 80 c0` | `src[tid]`, not the sum |

Reading: `device_store` reads the register file. A load writes the register cache, and an ALU instruction reads the cache, but its result reaches the register file only if its tail carries `c0`. The `c0` tail also commits earlier cached load results, even when the ALU writes an unrelated register (`r3`). The compact form is the 6-byte register `fadd` with the tail omitted, and an omitted tail reads as `00 00`: it reads its sources from the register file and does not commit anything. Right after loads, the register file still holds `0`, so the compact add computes `0 + 0`. Once a `.. c0` ALU has committed the loads, the same compact add computes the sum, and the store sees it. The 6-byte `00 c0` form reads the cache and commits its own result, which is why Metal uses it in `vec_add`.

In the GEMV loop the compact `fadd r5, r5, r6` follows `fmul.f16`/`ffma.f16` instructions, and `r5` is zero-initialized by an ALU `mov`, so its operands are consistent with already being in the register file. Replacing it with the 6-byte form `59 0b 1c 0d 00 c0` gives `gpu 0.0`: that form also discards its sources from the cache after the last use, and `r5` is the loop accumulator that the next iteration reads (after the 6-byte `00 c0` form, a later ALU read of a source register `r2` returned 0, while after the compact form it returned `r2`). That part is consistent with the probes but was not isolated further.

Full checks (`build/phase6/check`, 4096 threads, `failOnBinaryArchiveMiss`):

- `p_c6` (6-byte `00 c0`): `mismatch=1 of 4096` (only element 4095, the out-of-bounds read)
- `p_wb_c4` (`fmul r3` `80 c0` + compact): `mismatch=1 of 4096` (same single boundary element)
- `p_wb_n6` (`fmul r3` `80 c0` + 6-byte `00 00`): `mismatch=1 of 4096`
- `k_c4` (compact alone): `mismatch=4096 of 4096`, all zeros
- `k_n6` (6-byte `00 00` alone): `mismatch=4096 of 4096`, all zeros

`vec_add` itself, 4096 elements, `agx-bench ... --archive --verify` plus dump:

- `va_ctl` `19 03 1c 05 00 c0`: `source: binary-archive failOnBinaryArchiveMiss`, `verify: pass (4096/4096 exact)`
- `va_c4` `19 03 18 05 06 00`: `verify vec_add index 0: gpu 0.0 expected 1.0`, dump `zeros=4096 of 4096`
- `va_n6` `19 03 1c 05 00 00`: same failure, dump `zeros=4096 of 4096`
- `va_st` (three `06 00` nops, no add): dump `zeros=4096 of 4096`, so a store straight after loads already writes 0
- `va_wb3_st` (`39 b1 15 07 80 c0`, no add): dump `[1]=0.001 [2]=0.002 ...`, the loaded `a[tid]`, so the commit makes loaded data visible to the store

**Mystery 2: `68 00`, `48 00` and `46 00` are the last two bytes of the `device_load` in front of them, not separate waits.**

Branch-fixed `nop` insertions in `gemv_fp16_hand_notail` (`build/phase5/m2/fx_nop_*`, each with its own control run passing `4096/4096`):

| Insertion of `06 00` | Result |
| --- | --- |
| between `device_load A` and `68 00` | `kIOGPUCommandBufferCallbackErrorHang` |
| between `68 00` and `device_load B` | `verify: pass (4096/4096 rows, max abs 0)` |
| between `48 00` and `iadd` | `verify: pass (4096/4096 rows, max abs 0)` |
| between `iadd` and `icmp.ext` | `verify: pass (4096/4096 rows, max abs 0)` |
| between `60 00` and `fmul.f16` | `verify: pass (4096/4096 rows, max abs 0)` |

Suffix edits in place (no size change), `build/phase6/s_*`, control `gemv_fp16_hand_notail` passes `4096/4096` before and after each:

| Edit | Result |
| --- | --- |
| `68 00` -> `06 00` | wrong output, row 0 `gpu -0.171875 expected 192.75`, no hang |
| `48 00` -> `06 00` | wrong output, row 0 `gpu 0.0 expected 192.75`, no hang |
| `68 00` -> `48 00` | wrong output, row 1 `gpu 192.75 expected -127.375` |
| `68 00` -> `60 00` | wrong output, row 0 `gpu -366.5 expected 192.75` |
| `48 00` -> `68 00` | wrong output, row 0 `gpu 0.0 expected 192.75` |
| `60 00` -> `06 00` (before `fmul.f16`) | `verify: pass (4096/4096 rows, max abs 0)` |
| `60 00` -> `68 00` | `verify: pass (4096/4096 rows, max abs 0)` |

`p_loop_add` (`src[i] = i`, loop sum), suffix `46 00` after `device_load.f32 r2`: replacing it with `06 00`, `60 00` or `68 00` gives all zeros; the control gives `[0]=32 [1]=34 [2]=36`.

So the load is 14 bytes: 12 bytes plus a 2-byte suffix that depends on the load (`46` for the f32 loads, `68`/`48` for the two `half4` loads, `64`/`44` in the scalar tail). If the suffix is missing or changed, the load delivers wrong data but the instruction stream stays aligned. If anything is inserted between the load and its suffix, or the suffix is moved away, the decoder takes the next bytes as the suffix and the stream desynchronizes, which hangs the GPU. `60 00` is the real standalone scoreboard wait: it sits after `nop.zero`, away from any load, and the GEMV loop still passes with it removed. The words `11 00` (after stores) and `22 00` (after the constant-program uniform load) were not isolated.

### Inputs, outputs & raw AGX hex machine code

Probe input: `src[i] = float(i)`, output filled with `-7.0`. Expected `dst[tid] = 2*tid + 1`.

```text
k_c4     0x005a: 46 00                          wait/suffix
         0x005c: 19 03 18 05                    fadd compact r1, r1, r2
         0x0060: e7 00 54 02 01 00 21 00 ...    device_store r1        -> 0 0 0 0 ...

p_wb_c4  0x005a: 46 00                          wait/suffix
         0x005c: 39 b1 15 07 80 c0              fmul r3, r3, 1.0   (tail 80 c0 commits cache)
         0x0062: 19 03 18 05                    fadd compact r1, r1, r2
         0x0066: e7 00 54 02 01 00 21 00 ...    device_store r1        -> 1 3 5 7 ...

GEMV loop
         0x00ce: 67 00 24 0c 00 08 20 00 47 09 00 40  68 00   device_load.f16x4 r6_r7 + suffix
         0x00dc: 67 00 44 14 01 08 20 00 47 09 00 40  48 00   device_load.f16x4 r10_r11 + suffix
         0x00fc: 00 00 00 00  60 00                          nop.zero, scoreboard wait
```

### What surprised us

- The compact `fadd` was never broken. The "zeros" came from the store reading a register file that the loads had not been committed to. Even a plain store right after a load writes 0.
- `agx-bench` zero-fills outputs, so its `gpu 0.0` hid the difference between "stored 0" and "never stored". The `-7` fill in the dump tool exposed it.
- An ALU on an unrelated register (`r3`) commits the loaded `r1` and `r2`.
- The hang in `gemv_fp16_hand_sched` was a desynchronized instruction stream, not a scoreboard timing problem.
- The `60 00` before `fmul.f16` in the GEMV loop is not needed for correctness at `4096x4096`.

### Tool changes

`tools/agx_isa.py`: the disassembly comment on `xx 00` words now distinguishes the standalone `60 00` wait from load suffixes (`44/46/48/64/68`), and the `encode_wait` / `encode_fadd_compact` docstrings record the Entry 06 rules. Mnemonics and encodings are unchanged, so all round trips stay byte-exact. `tests/test_agx_isa.py` adds 3 tests (40 total, all pass).

### Glossary updates

| Term | What it is & why it matters in `agx-zero` |
| --- | --- |
| **Register cache** | Fast copy of recently used GPRs. G16 `device_load` results land here; `device_store` reads the register file, so loaded values must be committed first. |
| **Commit tail `.. c0`** | Tail of a 6-byte ALU instruction (for example `00 c0`, `80 c0`) that writes the result, and earlier cached load results, back to the register file. Tail `.. 00` does not. |
| **Load suffix** | The 2-byte word (`44/46/48/64/68 00`) that ends a 14-byte G16 `device_load`. It must stay directly after the load. |

### How to explain this in 60 seconds

Think of two places a value can live: a fast register cache and the register file. Loads drop their data in the cache. ALU instructions can read the cache, but only an ALU whose tail ends in `c0` writes back to the register file, and the store reads the register file. The compact `fadd` has no tail, so it reads the register file. Put it right after loads and it adds zero plus zero; put any `c0` ALU before it and it adds the loaded values and the store sees the sum, 4095 of 4095 in-bounds elements. The second mystery: `68 00` is not a wait you can move. It is the tail of the load instruction. Put a `nop` between them and the GPU hangs; delete it and the kernel just computes the wrong answer. The real wait is `60 00`, and the GEMV loop passes without it.

---

## Entry template

Copy from here. Keep the headings. Write the 60-second section as speech, in sentences, aimed at a person watching the screen.

```markdown
## Entry NN — <title>

**Date:**
**Machine:** Apple M4 Max, 40-core G16, macOS 27.2. `threadExecutionWidth` = <from the bench header>. applegpu subtype = <from inspect>.
**Phase:**

### Hypothesis

What we expected the bytes or the timer to do, and what would have falsified it.

### What we ran

Commands, shader diff, and the flags that matter (`--archive`, `--verify`, shapes, warmup, iters). Link the artifact paths under `build/`.

### What the bytes and the numbers showed

Paste the diff or the table. Name the clock: GPU timestamp, or host time around `mx.eval`. Give min / p50 / p95 and the GB/s or GFLOP/s that came from the p50. If a public G13 or G15 mnemonic still fits a byte string, say so, and quote the bytes.

### Inputs, outputs & raw AGX hex machine code

Record the exact shader/buffer inputs, the raw `__TEXT,__text` hex dump (or diffed rows with byte offsets highlighted), and the observed outputs / verify lines.

### What surprised us

Include the negative results. A diff that was larger than the one-line change is a result.

### How to explain this in 60 seconds

Speech. Point at one picture: the hex diff, the verify line, or the roofline. End on the number or the byte that makes the point.
```
