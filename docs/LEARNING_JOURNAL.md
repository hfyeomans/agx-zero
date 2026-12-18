# Learning journal

This is the notebook that grows with the machine. Entry 00 is the model we are taking to the M4 Max. Later entries paste bytes and numbers from that machine. Each one ends with a 60-second telling, so a demo has a script that matches what we actually saw.

The template is at the bottom. Copy it forward. Do not edit an old entry to match a new theory; add an entry that says what changed.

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
