# Concepts

How a Metal shader becomes bytes on the M4 Max, why those bytes can be patched from userspace, and why a token of LLM decode is a memory problem. This is the document to read before the first demo. The 60-second spoken version lives in [LEARNING_JOURNAL.md](LEARNING_JOURNAL.md) as Entry 00. The engineering rules live in [SCOPING.md](../SCOPING.md).

## The two stacks, side by side

A GPU does not run the source you type. It runs a binary scheduled onto its own cores. NVIDIA and Apple each insert a portable intermediate language in the middle, then a chip-specific machine code at the end.

| Step | This repo, Apple M4 Max | NVIDIA RTX 3090, as llm.asm does it |
| --- | --- | --- |
| What a person writes | MSL in `Shaders/kernels.metal` | CUDA C++, or SASS directly |
| Portable IR | AIR bitcode, held in an `MTLLibrary` | PTX |
| Machine code | AGX instructions in `__TEXT,__text` | SASS for SM86 (Ampere GA102) |
| Who emits the machine code | Apple's Metal compiler, when the pipeline state is created | `ptxas`, or the hand-written SASS in [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) |
| What launches it | An `MTLCommandBuffer` on the Metal runtime | The CUDA driver, or llm.asm's own channel setup with no CUDA |

AIR is Apple's GPU IR, built on LLVM. It still has types, buffer bindings, and control flow. It does not yet know the G16 register allocator or the G16 opcodes. PTX is the same kind of object: a stable virtual ISA that a later pass lowers onto SM86, SM90, or whatever the card is. SASS is the 128-bit instruction stream the Ampere SM fetches. AGX machine code is the variable-length stream the Apple shader core fetches. Both are the last language before the hardware.

llm.asm's sharp edge is that the SASS was assembled by the project, and the host that submits it is a few hundred kilobytes with no CUDA runtime. `agx-zero` walks the same direction in two steps. First we take the machine code Apple already emitted and we learn to read and replace it, while Metal still submits the work. That is Phases 0–3. Then a small host loads weights and submits command buffers around kernels whose bytes we own. That is Phase 4. It is still a Metal host. [AGXForge](https://github.com/sbryngelson/AGXForge) is the public project that goes further and talks to IOGPU itself. We do not claim that layer until a measurement says the command-buffer path is the bottleneck.

```mermaid
flowchart TD
  subgraph apple [Apple M4 Max]
    MSL["Shaders/kernels.metal<br/>MSL"] --> AIR["MTLLibrary<br/>AIR bitcode"]
    AIR --> PSO["MTLComputePipelineState"]
    PSO --> ARC["MTLBinaryArchive<br/>fat Mach-O 0xcbfebabe"]
    ARC --> AGX["__TEXT,__text<br/>AGX machine code"]
    AGX --> GPU["G16 shader cores"]
  end
  subgraph nvidia [NVIDIA RTX 3090]
    CU["CUDA C++ or hand SASS"] --> PTX["PTX"]
    PTX --> SASS["SM86 SASS"]
    SASS --> SM["Ampere SM"]
  end
```

## One kernel, four containers

Take `probe_add_const`. The source is small on purpose.

```metal
out[tid] = in[tid] + 1.0f;
```

**MSL.** The function is a `kernel`. `in` and `out` are `device` pointers with buffer indices. `tid` is `thread_position_in_grid`. The literal `1.0f` is a 32-bit immediate. This is the only form a person should have to edit.

**AIR.** `device.makeLibrary(source:options:)` compiles that text to bitcode and returns an `MTLFunction` named `probe_add_const`. The function still describes bindings and types. It is the key we will use later to look the GPU binary back up. `agx-bench` compiles with `MTLMathMode.safe` and fast math off, so the compiler leaves the add of `1.0f` as an add of a constant instead of folding it into a surrounding multiply.

**Pipeline state.** `addComputePipelineFunctions` is where Metal lowers AIR onto this GPU. The output is an `MTLComputePipelineState`: a handle, plus a binary the archive can store. Creating the pipeline is the expensive compile. Running it is a dispatch.

**The archive.** `serialize(to:)` writes the binary as a fat Mach-O. macOS uses the Metal magic, big-endian fields, so the first four bytes are `cb fe ba be`. A little-endian read of those bytes is `0xbebafecb`. Classic metallibs use `ca fe ba be` (`0xcafebabe`) the same way. `tools/agx_archive.py` accepts both orientations, plus thin Mach-Os.

```
file
├─ fat_header            magic 0xcbfebabe, nfat_arch
├─ fat_arch  air64       cputype 0x01000017     (bitcode slice, ignored for AGX)
└─ fat_arch  applegpu    cputype 0x01000013     subtype left raw
   └─ Mach-O MH_MAGIC_64 filetype 0xd  MH_GPU_EXECUTE
      └─ segment __TEXT
         └─ section __TEXT,__compute
            └─ Mach-O MH_MAGIC_64
               ├─ section __TEXT,__text     ← fetchable AGX instructions
               ├─ symbol  _agc.main.constant_program
               └─ symbol  _agc.main         ← shader body
```

The applegpu CPU type `0x01000013` is the public value used by metal-profiler, go-macos/metallib, and the applegpu archive extractor. The subtype is printed in hex and not mapped to "G16". The first time we see the M4 Max's subtype, it goes in the journal as a fact about that file.

`_agc.main.constant_program` is the prologue: it materializes uniforms such as buffer base addresses and the grid size. `_agc.main` is the body. Both names come from the public extractors. `inspect` prints whatever symbols are actually there, with the file offset of each one, so a patch can aim at `section_off` inside `__TEXT,__text`.

AGX instructions are a whole number of 16-bit words, little-endian. `extract --hexdump` prints each 16 bytes as raw bytes and as `u16`, `u32`, and `u64` in that endian. On G13 the 16-bit word `08 00` disassembles as `trap`, and the compiler pads with it. We do not assume G16 still does that until a dump shows the word. The patcher's default pad is `00`. `--pad` repeats raw file bytes, so the little-endian trap word `0x0008` (bytes `08 00`) is `--pad 0800`, once a dump shows G16 still uses that pad.

`section.offset` in a Mach-O is a file position relative to the start of that Mach-O image. It is not `segment.fileoff + section.offset`. The parser uses the section's own offset. The tests lock this with a thin image whose `__TEXT,__text` begins at byte 208 (`32 + 72 + 80 + 24`) and whose segment `fileoff` field is deliberately a different number. The extracted bytes still match.

## Why a byte patch survives

Two different objects get called "the shader," and mixing them up is how a patch appears to do nothing.

The **key** is the `MTLFunction` plus a few pipeline-descriptor fields. `agx-bench` keeps those in one function used by both `dump-archive` and `run`:

- the function compiled from `Shaders/kernels.metal` with safe math
- `threadGroupSizeIsMultipleOfThreadExecutionWidth = true`
- `maxTotalThreadsPerThreadgroup = 1024`

The **payload** is the AGX instruction stream in the inner `__TEXT,__text`. The archive stores the payload under the key. Editing the payload does not edit the key. Reloading with the same source and the same descriptor fields hits the same entry, and the bytes that come back are the ones in the file.

`MTLPipelineOption.failOnBinaryArchiveMiss` is what makes a hit observable. With the flag set, a miss is a failed `makeComputePipelineState`. The line `source: binary-archive failOnBinaryArchiveMiss` in the bench output means the pipeline was created under that flag. A green `--verify` on top of it means those bytes produced `in[i] + 1`.

```mermaid
sequenceDiagram
  participant Host
  participant Metal
  participant Archive
  participant GPU
  Host->>Metal: makeLibrary(source) → MTLFunction key
  Host->>Metal: makeBinaryArchive(url of patched file)
  Host->>Metal: makeComputePipelineState(key, binaryArchives, failOnBinaryArchiveMiss)
  alt key hits
    Metal->>Archive: read stored GPU binary
    Archive-->>Metal: __TEXT,__text bytes, edited or not
    Metal-->>Host: pipeline
    Host->>GPU: dispatch
    GPU-->>Host: results from those bytes
  else key misses
    Metal-->>Host: error, no recompile
  end
```

The reason this is possible on stock macOS is that the archive is a Mach-O container of shader binaries, and the inner instruction bytes are not covered by a cryptographic signature check. That is the layout the public extractors already treat as ordinary file bytes, and it is the property Phase 1 re-checks on this M4 Max. It is not a documented compiler feature. Treat it as an observed property of the container.

The safe control is a round trip: `extract`, then `patch --code` of those same bytes, then `run --archive --verify`. The file is the same length, the load commands are untouched, and the GPU output matches a fresh compile. The proof is smaller. Compile the add kernel twice, once with `1.0f` and once with `2.0f`. Diff. The bytes that flipped are candidates for the immediate: some bits of a field can stay put, and the compiler can move other bytes at the same time. Patch one candidate, reload under the miss flag, and require `--verify --expect-add 2`. A pass means that edit changed the numeric result. An unchanged result means the experiment failed. It does not, by itself, say whether the GPU fetched the edited bytes or whether the candidate was the wrong field. A second constant, such as `3.0f`, is what separates the field from a coincidence. Record an encoding only after more than one constant agrees.

A patch longer than `__TEXT,__text` is refused. Growing the section would slide every later offset, including the symbol table, and the Mach-O would lie. A shorter patch is padded in place to the original length. A random byte inside a real encoding can fault the process. The experiments stay inside a diff we can explain.

## How the M4 Max runs a dispatch

Metal's launch hierarchy, and the CUDA names for the same ideas:

| Metal | CUDA | What it shares |
| --- | --- | --- |
| grid | grid | nothing across groups |
| threadgroup | thread block | threadgroup memory, and a barrier |
| simdgroup | warp | the instruction stream, and shuffle |
| thread | thread | its own registers |

```
        grid          many threadgroups, queued onto cores
        ┌──────────────────────────────────────────────┐
        │ threadgroup     lives on one GPU core        │
        │ ┌──────────────────────────────────────────┐ │
        │ │ simdgroup   32 threads, one PC           │ │
        │ │ simdgroup                                │ │
        │ └──────────────────────────────────────────┘ │
        │ threadgroup memory   scratch on that core    │
        └──────────────────────────────────────────────┘
                 40 of these cores on this M4 Max
                 one unified memory, shared with the CPU
```

A threadgroup is pinned to one core for its lifetime, which is why its threads can share scratch memory and why two threadgroups cannot barrier with each other. The grid is larger than the chip. Cores pull threadgroups as they free up. Inside a core the scheduler issues simdgroups, not individual threads.

On G13, Dougall Johnson's notes describe a simdgroup of 32 threads, a program counter, an execution mask, and up to 128 architectural 32-bit registers (`r0`–`r127`), with the real allocation smaller so more simdgroups fit in the physical register file. Uniforms that are identical across the group live in a separate uniform file. Using fewer registers raises occupancy. That is the model we start from. It is a G13 document. `agx-bench` prints `threadExecutionWidth` from the pipeline it just created, and that printed value is the width we cite for this chip. If it is 32, the G13 width still holds. If it is not, the journal wins.

`agx-bench` promises Metal that every threadgroup is a multiple of that width (`threadGroupSizeIsMultipleOfThreadExecutionWidth`), then rounds the grid up so the last group is full. Threads past the real problem size return before they touch memory. The byte and FLOP counts use the logical problem. `dispatched_threads` shows when rounding added idle lanes. The default shapes divide evenly, so the two numbers match.

Buffers are `MTLStorageModeShared`. On this machine the CPU and the GPU see the same physical pages. There is no upload step and no `didModifyRange`. The 3090 does not have this. Weights live in GDDR6X, and somebody has to put them there. llm.asm spends real code on that path. Our equivalent cost is smaller, and it is not zero: command-buffer encoding, residency, and the prologue that loads buffer bases into uniform registers. Phase 4 exists to find out how much of the token time that host work is.

### Two ceilings, and a GEMV under both of them

Apple publishes the memory number. The 40-core M4 Max's unified LPDDR5X interface is **546 GB/s**. That is a peak on the pins, not a kernel result.

The ALU number is a model, not a spec. From M1 onward the public accounting is 4 SIMD-32 ALUs per GPU core, which is 128 FP32 ALUs per core. Forty cores are 5120 ALUs. Each FMA is two FLOPs. A clock figure that shows up in third-party tables is about 1.58 GHz. Apple does not publish the GPU clock. The product of those three numbers:

```
5120 ALUs × 2 FLOP/FMA × 1.58×10^9 Hz ≈ 1.62×10^13 FLOP/s ≈ 16.2 TFLOP/s
```

Call that a ceiling to compare a measurement against. `fma_throughput` is how this repo measures the achieved number. Four independent chains of 64 `fma`s, 512 FLOPs of inner-loop work per thread, so the pipeline has independent work to overlap. The chains are independent on purpose: a single dependency chain measures latency, not issue rate.

FP16 packing is a real feature of the G13 ISA (a 32-bit register splits into `rNl` and `rNh`). Whether a G16 core retires twice as many FP16 FMAs as FP32 FMAs per clock is a measurement. The GEMV argument below does not need the answer.

Arithmetic intensity is FLOPs divided by bytes moved.

For `y = A x` with A an `M×K` FP16 matrix, one byte of traffic per element of A, and a multiply plus an add per element:

```
FLOPs  = 2 · M · K
bytes  ≈ 2 · M · K          (the matrix; x and y are small next to it)
intensity ≈ (2·M·K) / (2·M·K) = 1 FLOP/byte
```

The ridge is the intensity where the ALU ceiling and the bandwidth ceiling meet.

```
ridge ≈ (16.2×10^12 FLOP/s) / (546×10^9 B/s) ≈ 30 FLOP/byte
```

A kernel below the ridge is bandwidth-bound even if the compiler is perfect. GEMV at about 1 FLOP/byte is roughly thirty times below the ridge. Give FP16 a generous extra factor of four on the ALU side and the ridge moves to about 120 FLOP/byte. GEMV is still far below it. The ALUs finish and wait.

```
FLOP/byte
  120 ┤                         FP16 ceiling, if it is really 4×
      │
   30 ┤ - - - - - - - - - - -   FP32 ceiling at the 1.58 GHz model
      │
    1 ┤ *                       FP16 GEMV
      └─────────────────────────────────── achieved?  we measure this
        mem_copy and vec_add tell us how close a kernel gets to 546 GB/s
```

That is why token decode is a GEMV problem. One new token multiplies the weight matrices by a single vector. Each weight is touched once and then unused until the next token. There is nothing to reuse in cache except a matrix so small it already fits. The speed limit is bytes of weight per second.

A concrete ceiling, again from the published bandwidth and not from a benchmark: FP16 weights are 2 bytes each, so 546 GB/s is `546e9 / 2 = 2.73×10^11` parameters per second if a kernel hits the pin peak. A 7 billion parameter FP16 model is 14 GB. `546 / 14 ≈ 39` tokens/s if every weight is streamed once per token and the bus is saturated. Real kernels land lower. `mem_copy` and `vec_add` exist to measure how close a streaming kernel gets, so `gemv_fp16` has a fair number to be compared with. A GEMV that is far below `mem_copy` is leaving bandwidth on the table and is a kernel problem. A GEMV that matches `mem_copy` is done; more ALUs will not make tokens faster.

KV cache and attention change the byte count as the context grows. They do not change the shape of the conclusion for the weight GEMV, which dominates at short and medium contexts for a wide model. Phase 3 times attention on its own so that sentence can be checked.

## Differential probing

G13 is documented twice, by dougallj and by Mesa. G15 is documented once, partially, by the M3 branch and by Asahi's compiler. G16 is the chip in this machine, and nobody has published its opcode map. go-macos/metallib says so in its own README. We are not going to guess one.

The method is a controlled diff.

1. Hold the compile options and the pipeline descriptor fixed. They live in one Swift function so the two dumps cannot drift.
2. Change one thing in the source.
3. `dump-archive` both, `extract` both, `diff` the `__TEXT,__text` bytes.
4. The bytes that moved are the effect of that one change, including a prologue change if the change added a buffer.
5. When the moved bytes may include an immediate, change only the literal and diff again. Bytes that flip are candidates. Bytes that stay can still be part of the field. A second literal is what makes the split convincing.
6. Patch the field, reload with `failOnBinaryArchiveMiss`, and `--verify --expect-add 2`. The GPU result has to move, or we have not learned an encoding. We have learned that something else is going on.

`probe_noop` against `probe_add_const` is step 3 with a coarse input. The add kernel has device loads and a store. Expect a large diff. That diff is still the right first artifact, because it proves the extractor is pointed at the shader and not at a header. The fine experiment is `+ 1.0f` against `+ 2.0f`, which should be a small diff in a field we can name after we see it.

```
probe_noop          probe_add_const         probe_add_const
(no device memory)  (… + 1.0f)              (… + 2.0f)
─────────────────   ─────────────────       ─────────────────
prologue            prologue + buffers      same prologue
return              load, add #1.0, store   load, add #2.0, store
                    ^^^^^^^^^^^^^^^^        ^^^^^^^^^^^^
                    large diff vs noop      small diff vs +1.0
                                            these bytes are the immediate
```

Do not read a G13 mnemonic onto a G16 byte string and stop. If a published G13 or G15 encoding predicts the bytes and the patched immediate changes the output, write both the bytes and the mnemonic down. If the bytes disagree, the diff is the result. Straight-line probes will not tell us how G16 lowers branches. Public notes on G15 describe user-level `if`s lowered to predication and masked stores. That is a later probe, after the add and the load are boring.

The order of probes in the roadmap is the order of questions: `nop`, `fadd`, `ffma`, a device load, a device store, a barrier, a threadgroup-memory round trip. One source token at a time. Fast math stays off so the compiler does not rewrite the operation into a different one before we see it.

## How to read a number from this repo

`agx-bench` puts one dispatch in one command buffer, drops the warmup, and records `gpuEndTime - gpuStartTime`. The headline rate uses the median. min, p50, p95, and mean are all printed. A single fast sample is the min, and it is labeled as a peak, not as the result.

`benchmarks/mlx_baseline.py` prints the same four times, measured on the host around `mx.eval`. Launch and allocation sit inside that interval. On a `2^22`-element `vec_add` the kernel should dominate. On a 4096-element probe it will not, and the two tools are not racing.

When a table compares Metal, a patched archive, and MLX, each column names its clock. A patched kernel that matches Metal's p50 on `gemv_fp16` means our bytes are as good as the compiler on that shape. A patched kernel that beats it is a result worth an entry. A patched kernel that loses is also a result: the compiler knew something about G16 we have not put in the bytes yet.

## Where the code is

| Idea in this document | Where it lives |
| --- | --- |
| The four containers and the file offsets | `tools/agx_archive.py`, `inspect` |
| The refusal to grow `__TEXT,__text` | `patch`, tested in `tests/test_agx_archive.py` |
| The pipeline key and `failOnBinaryArchiveMiss` | `Sources/agx-bench/BenchEngine.swift` |
| The `1.0f` patch target and the FMA chains | `Shaders/kernels.metal` |
| The same math under MLX | `benchmarks/mlx_baseline.py` |
| The first on-device run | `scripts/run_phase0.sh`, then Entry 01 |
