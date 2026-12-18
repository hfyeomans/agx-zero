# Scoping

Engineering contract for `agx-zero`. The teaching version, with the diagrams, is [docs/CONCEPTS.md](docs/CONCEPTS.md). The lab notebook is [docs/LEARNING_JOURNAL.md](docs/LEARNING_JOURNAL.md).

## Architecture

One compute kernel moves through four representations. Each one is a real file or a real buffer we can point at.

```
.metal  (MSL)
  │  device.makeLibrary(source:options:)
  ▼
AIR bitcode inside an MTLLibrary
  │  MTLBinaryArchive.addComputePipelineFunctions + serialize(to:)
  ▼
fat Mach-O, magic 0xcbfebabe on disk as  cb fe ba be
  └─ fat_arch  cputype 0x01000013 (applegpu), subtype raw
       └─ Mach-O  MH_MAGIC_64, filetype MH_GPU_EXECUTE (0xd)
            └─ __TEXT,__compute          (also __vertex / __fragment)
                 └─ Mach-O  MH_MAGIC_64
                      ├─ __TEXT,__text   raw AGX instructions
                      ├─ _agc.main.constant_program
                      └─ _agc.main
```

`0xcafebabe` is the classic fat magic and shows up in some metallibs. `0xcbfebabe` is the Metal binary-archive magic. Both are big-endian field headers when macOS writes them. The Mach-O slices themselves are little-endian on Apple Silicon (`0xfeedfacf` on disk as `cf fa ed fe`). AGX instructions are a variable number of 16-bit little-endian words. The public G13 disassembler treats `08 00` as `trap`, and the compiler uses that word as padding. This repo's patcher does not invent a NOP. A short replacement is padded with `00` unless a raw byte pattern is passed. The little-endian trap word `0x0008` is the file bytes `08 00`, which is `--pad 0800`.

`tools/agx_archive.py` walks that tree and records absolute file offsets. `extract` writes the `__TEXT,__text` bytes. `diff` compares them. `patch` replaces bytes inside that range and refuses a replacement longer than the section, so load-command offsets stay valid.

The Swift side never hand-rolls a pipeline descriptor twice. `dump-archive` and `run --archive` both go through one function that sets:

- the `MTLFunction` compiled from `Shaders/kernels.metal`
- `MTLCompileOptions.mathMode = .safe` and `fastMathEnabled = false`
- `threadGroupSizeIsMultipleOfThreadExecutionWidth = true`
- `maxTotalThreadsPerThreadgroup = 1024`

Those are the lookup key. The AGX bytes are the payload. `binaryArchives` is set only on the reload path. On reload the options include `MTLPipelineOption.failOnBinaryArchiveMiss`.

## Why patching works on stock macOS

`MTLBinaryArchive` stores a GPU binary keyed by the compute function and the pipeline descriptor. Reloading with that same key returns the stored binary. The inner `__TEXT,__text` bytes are ordinary Mach-O section contents. Public extractors (metal-profiler, the applegpu archive extractor, go-macos/metallib) read and write them as file bytes. Nothing in that container layout is a cryptographic signature over the instruction stream, and Metal accepts a size-preserving edit when the pipeline is rebuilt with the same key.

`failOnBinaryArchiveMiss` is the guarantee we can see from userspace: if the key misses, pipeline creation fails. A pipeline that comes back was served from the archive. Metal did not quietly compile a fresh one.

That is a property of the container and of the reload flag, observed by the tools above and re-checked on this machine by Phase 1. It is not an Apple-supported compiler API. The control is a round trip of the unmodified bytes plus `--verify`. The proof is a one-field edit (the `1.0f` in `probe_add_const` changed to `2.0f`) whose GPU output changes with it. A random stomp can fault the GPU process. Patches stay the same length, and they stay inside an encoding we have a reason to believe.

## Knowns and unknowns on M4 Max (G16)

| | Known from public work | Open on this machine |
| --- | --- | --- |
| Container | Fat Mach-O, applegpu `cputype 0x01000013`, nested `__TEXT,__compute` → `__TEXT,__text`, symbols `_agc.main` and `_agc.main.constant_program` | The exact subtype word the M4 Max writes. `agx_archive.py` prints it raw and does not name it G16. |
| G13 / M1 | dougallj's ISA and Mesa's `AGX2.xml`. 32-thread SIMDgroup, up to 128 architectural registers, uniform registers, `trap` = `08 00`. | Which of those encodings G16 still uses bit-for-bit. |
| G15 / M3 | TellowKrinkle's M3 branch and Asahi/Valve's Mesa bring-up. A partial opcode set (`ffma`, integer ALU, a length table). | The deltas between that set and G16. |
| G16 / M4 | Apple ships it. Metal compiles it. go-macos/metallib lists G16 as "no public ISA." | Every encoding we care about. Learned by differential compilation, then checked by a patch that changes a numeric output. |
| Execution width | Metal's `threadExecutionWidth` on Apple GPUs has been 32 since G13. | Printed by `agx-bench` from the pipeline it just built. That printed number is the one we cite. |
| Memory | Unified LPDDR5X. Apple publishes 546 GB/s for the 40-core M4 Max. | Achieved GB/s of `mem_copy`, `vec_add`, and `gemv_fp16` on this chip. |
| FP32 peak | Analyst model, stable since M1: 4×32-wide ALUs = 128 FP32 ALUs per core. 40 × 128 = 5120. At a commonly cited ~1.58 GHz that is about 16.2 TFLOP/s. Apple does not publish the clock or the TFLOP/s. | `fma_throughput` measured GFLOP/s. The formula above is a ceiling to beat against, not a result. |

The differential method is the whole of Phase 1. Compile two shaders that differ by one operation, with the compile options and the pipeline descriptor held fixed. Diff `__TEXT,__text`. The bytes that appear are that operation plus whatever prologue the extra buffer forced. To isolate an immediate, change only `1.0f` to `2.0f` and diff again. Patch those bytes, reload with `failOnBinaryArchiveMiss`, and require the GPU output to move from `+1` to `+2`.

`probe_noop` versus `probe_add_const` is the coarse pair. It is supposed to be a large diff. The fine pair is two copies of `probe_add_const` that differ only in the literal.

## Benchmark methodology

One dispatch per command buffer. Warmup iterations are discarded. Recorded iterations each call `waitUntilCompleted()` and then read `gpuEndTime - gpuStartTime`. The report is min, median (p50), p95, and mean, in milliseconds. Rates use the median. The min is also reported as a peak.

| Kernel | Bytes | FLOPs |
| --- | --- | --- |
| `probe_add_const` | `2 * N * 4` | `N` |
| `vec_add` | `3 * N * 4` | `N` (one add) |
| `fma_throughput` | `N * 4` (the store) | `N * 4 * 64 * 2` (inner FMAs only) |
| `mem_copy` | `2 * N * 4` | 0 |
| `gemv_fp16` | `2 * (M*K + K + M)` | `2 * M * K` |

`GB/s = bytes / p50_seconds / 1e9`. `GFLOP/s = flops / p50_seconds / 1e9`. `TFLOP/s` is that quantity over `1e12`.

The host rounds the grid up to a whole threadgroup so the pipeline's "multiple of the execution width" promise holds. FLOPs and bytes count the logical problem, and the report prints `work_threads` and `dispatched_threads` when rounding added idle lanes. The bench defaults (`2^22` elements, 4096×4096 GEMV, threadgroup 256) divide evenly.

`--verify` checks `probe_add_const`, `vec_add`, and `mem_copy` bit-exactly. `fma_throughput` checks the first 32 lanes against `fma` on the CPU. `gemv_fp16` checks every row when `M*K <= 2^20`, otherwise 16 rows, against a FP32 accumulation of the FP16 inputs.

MLX (`benchmarks/mlx_baseline.py`) runs the same three math kernels through `mx.fast.metal_kernel`. Its clock is host time around `mx.eval`. Cite it next to the Metal numbers on the same shape, and say which clock is which.

## Trajectory

Phase 0 and 1 produce a trusted way to see and replace G16 bytes. Phase 2 says whether a hand-patched kernel is in the same band as Metal and MLX for bandwidth, FMA issue rate, and FP16 GEMV. Phase 3 fuses the decode-shaped pieces (RMSNorm, RoPE, Q4/FP16 GEMV, a small attention score) and times them as kernels, still launched by Metal. Phase 4 is a small host: load weights, bind buffers, submit command buffers, print tokens/s. That host is the first thing in this repo that looks like llm.asm's engine. It still speaks Metal. A later decision, informed by AGXForge, is whether the submission path itself moves down to IOGPU. The journal records that decision when there is a measurement that forces it.
