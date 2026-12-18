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

### What surprised us

Include the negative results. A diff that was larger than the one-line change is a result.

### How to explain this in 60 seconds

Speech. Point at one picture: the hex diff, the verify line, or the roofline. End on the number or the byte that makes the point.
```
