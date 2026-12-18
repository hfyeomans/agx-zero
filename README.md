# agx-zero

Extract the raw Apple GPU (AGX) machine code that Metal hides inside an `MTLBinaryArchive`, patch those bytes in place, and measure the result on Hank's M4 Max. The long arc is a small host that runs inference kernels we control, in the same spirit as [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm): own the instruction stream, keep the runtime thin, and publish the tokens per second.

Today the path is still Metal. A `.metal` file becomes AIR bitcode, then a nested fat Mach-O whose innermost `__TEXT,__text` is the AGX program. We diff those bytes across tiny shaders to learn the undocumented G16 encoding, and we time the same kernels against Apple's compiler and against MLX.

## Start here

Read these before running anything on the machine. They are the demo script as much as the design.

- [docs/CONCEPTS.md](docs/CONCEPTS.md) — the pipeline, why a byte patch can stick, how the 40-core GPU actually runs a kernel, and how a two-shader diff becomes an encoding.
- [docs/LEARNING_JOURNAL.md](docs/LEARNING_JOURNAL.md) — the lab notebook. Entry 00 is the kickoff. Each later entry has a 60-second explanation for the demo.
- [SCOPING.md](SCOPING.md) — architecture, knowns versus unknowns on G16, and the benchmark rules.
- [TODO.md](TODO.md) — the phased roadmap, including the journal entries and the explainer videos.

## Target

| | |
| --- | --- |
| Machine | Apple M4 Max |
| GPU | 40 cores, AGX G16 |
| API | Metal 4 |
| OS | macOS 27.2 |
| Toolchain | Xcode 27.2, Swift 6.4.2 |
| Memory | Unified LPDDR5X, Apple's published peak 546 GB/s |

G16 encodings are not in any public ISA document. G13 (M1) and a slice of G15 (M3) are. This repo treats G16 as "G15 until a diff says otherwise," and it records the diffs.

## Quickstart

The parser and its tests run on Linux or macOS. The Metal tool runs only on the Mac.

```sh
python3 -m unittest discover -s tests -v
python3 -m pytest tests -q
```

On the M4 Max, one script does Phase 0, the safe Phase 1 reload, and the Phase 2 suite:

```sh
scripts/run_phase0.sh
```

Or the same steps by hand, from the repo root.

Phase 0 — compile two probes into binary archives and print the AGX bytes:

```sh
swift build -c release --product agx-bench
BIN="$(swift build -c release --product agx-bench --show-bin-path)/agx-bench"
mkdir -p build/phase0

"$BIN" dump-archive --kernel probe_noop --out build/phase0/probe_noop.metallib
"$BIN" dump-archive --kernel probe_add_const --out build/phase0/probe_add_const.metallib

python3 tools/agx_archive.py inspect build/phase0/probe_noop.metallib
python3 tools/agx_archive.py extract build/phase0/probe_noop.metallib \
  -o build/phase0/probe_noop.agx --hexdump
python3 tools/agx_archive.py extract build/phase0/probe_add_const.metallib \
  -o build/phase0/probe_add_const.agx --hexdump
python3 tools/agx_archive.py diff \
  build/phase0/probe_noop.metallib build/phase0/probe_add_const.metallib
```

Phase 1 — write those bytes back unchanged, then reload with `failOnBinaryArchiveMiss`. A passing `--verify` means Metal ran the archive. The output of `probe_add_const` is `in[i] + 1`. Changing the `1.0f` to `2.0f`, diffing again, and patching only the bytes that moved is the first real encoding experiment. Re-run with `--expect-add 2` so verification demands the patched result. Do that after the control, and write it up as Entry 02.

```sh
python3 tools/agx_archive.py patch build/phase0/probe_add_const.metallib \
  --code build/phase0/probe_add_const.agx \
  -o build/phase0/probe_add_const.roundtrip.metallib

"$BIN" run --kernel probe_add_const \
  --archive build/phase0/probe_add_const.roundtrip.metallib \
  --elements 4096 --verify
```

Phase 2 — GPU timestamps for the suite, then the MLX host-timed baseline on the same shapes:

```sh
"$BIN" bench-all --elements $((1 << 22)) --rows 4096 --cols 4096 \
  --warmup 5 --iters 20 --json build/phase0/bench.json

python3 benchmarks/mlx_baseline.py \
  --elements $((1 << 22)) --rows 4096 --cols 4096 --warmup 5 --iters 20
```

`agx-bench` reports min / p50 / p95 / mean from `gpuEndTime - gpuStartTime`, plus GB/s and GFLOP/s (and TFLOP/s) on the median. MLX reports the same shape of numbers from the host clock around `mx.eval`. Compare them on these large shapes. A tiny grid measures launch overhead.

## Layout

| Path | Role |
| --- | --- |
| `Shaders/kernels.metal` | `probe_noop`, `probe_add_const`, `vec_add`, `fma_throughput`, `mem_copy`, `gemv_fp16` |
| `Sources/agx-bench/` | Swift 6 CLI: `dump-archive`, `run`, `bench-all` |
| `tools/agx_archive.py` | Stdlib-only inspect / extract / diff / patch |
| `tests/test_agx_archive.py` | Synthetic nested fat Mach-O fixtures |
| `benchmarks/mlx_baseline.py` | `mx.fast.metal_kernel` versions of the same math |
| `scripts/run_phase0.sh` | The Mac entry point |

`tools/agx_archive.py` accepts the Metal fat magic `0xcbfebabe` / `0xbebafecb`, classic fat `0xcafebabe` / `0xbebafeca`, 64-bit fat headers `0xcafebabf` / `0xbfbafeca`, and thin Mach-O `0xfeedfacf` / `0xcffaedfe`, in either field endian. A patch that would grow `__TEXT,__text` is refused, because that would move every later file offset.

## Prior art

- [dougallj/applegpu](https://dougallj.github.io/applegpu/) — G13/M1 ISA, disassembler, assembler, and `metallib_replacer.py`. The architecture notes there are the register and SIMDgroup model this repo starts from.
- [imperatormk/metal-profiler](https://github.com/imperatormk/metal-profiler) — `.metal` to `MTLBinaryArchive` to a raw AGX hex dump. The nested slice walk in `metal_profiler/extract.py` is the layout we parse.
- [go-macos/metallib](https://github.com/go-macos/metallib) — Go reader for the same container, plus `agxdis` for the public G13 and partial G15 encodings. It says outright that G16 has no public ISA.
- [sbryngelson/AGXForge](https://github.com/sbryngelson/AGXForge) — an M5/G17 compiler and runtime that talks to Metal and to IOGPU. The reference for a later host that does not stop at `MTLCommandBuffer`.
- [Asahi Linux](https://asahilinux.org/) and the Mesa AGX compiler ([`src/asahi/isa`](https://gitlab.freedesktop.org/mesa/mesa/-/tree/main/src/asahi/isa)) — the hardware bring-up and the G13 ISA tables. Valve's M3 / G15 reverse engineering is carried by Asahi's G15 work and by [TellowKrinkle/applegpu, branch `M3`](https://github.com/TellowKrinkle/applegpu/tree/M3).
- [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) — bare-metal RTX 3090 inference written as SM86 SASS. The target we are walking toward: a measured decode loop whose kernels are machine code we can read.

## What is not claimed yet

No G16 opcode table lives in this repo. No token/s number lives here either. Those show up when the M4 Max has run `scripts/run_phase0.sh` and the journal has an entry with the bytes and the table pasted in.
