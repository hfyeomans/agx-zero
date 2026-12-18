# Roadmap

Checked items are in the tree. Unchecked items need the M4 Max, or a later design that the journal has earned.

## Foundation (this tree)

- [x] Vision, target table, and quickstart in `README.md`
- [x] Architecture, patching model, G16 knowns/unknowns, and benchmark rules in `SCOPING.md`
- [x] Teaching guide in `docs/CONCEPTS.md`
- [x] Lab notebook with Entry 00 and the entry template in `docs/LEARNING_JOURNAL.md`
- [x] Stdlib `tools/agx_archive.py` (`inspect`, `extract`, `diff`, `patch`) and `tests/test_agx_archive.py`
- [x] SwiftPM `agx-bench` (`dump-archive`, `run`, `bench-all`) and `Shaders/kernels.metal`
- [x] `benchmarks/mlx_baseline.py` and `scripts/run_phase0.sh`

## Phase 0 — Binary archive extraction on M4 Max (G16)

- [ ] Run `scripts/run_phase0.sh` and keep `build/phase0/`
- [ ] Record the applegpu `cpusubtype` the M4 Max actually writes
- [ ] Record `threadExecutionWidth` from the bench header
- [ ] Paste `inspect` of `probe_noop` and the `diff` against `probe_add_const` into Entry 01
- [ ] Confirm the round-trip archive reloads with `failOnBinaryArchiveMiss` and `--verify` passes

## Phase 1 — Differential ISA probing and byte-level patching

- [ ] Add `probe_add_const` twins that differ only by the literal (`1.0f` vs `2.0f`) and diff them
- [ ] Isolate the immediate field from the opcode bytes
- [ ] Patch that field, reload, and require the GPU output to move from `+1` to `+2`
- [ ] Probe shaders, one change at a time, for `nop`, `fadd`, `ffma`, `device_load`, `device_store`, a barrier, and a threadgroup-memory round trip
- [ ] For each probe: which bytes moved, which public G13/G15 mnemonic still fits, which bytes disagree
- [ ] Keep a `notes/isa-g16.md` (created when the first real diff exists) of encodings we have confirmed with a numeric check
- [ ] Journal Entry 02: the mutation proof, including the 60-second telling

## Phase 2 — Byte-level microbenchmarks

- [ ] `vec_add`, `fma_throughput`, `mem_copy`, `gemv_fp16` on the 40-core GPU, median of GPU timestamps
- [ ] Same shapes through `benchmarks/mlx_baseline.py`
- [ ] A hand-patched variant of one kernel (start with the GEMV or the FMA loop) racing the Metal-compiled original
- [ ] Table: Metal compiler vs patched AGX vs MLX, with GB/s and GFLOP/s, and the clock each column used
- [ ] Journal Entry 03: the roofline, with the measured points drawn on it

## Phase 3 — Fused transformer primitives

- [ ] RMSNorm kernel, timed and verified
- [ ] RoPE kernel, timed and verified
- [ ] Q4 and FP16 GEMV, same harness as `gemv_fp16`
- [ ] Attention score + softmax microbenchmark at decode widths (one query row)
- [ ] Decide, from the numbers, which of these are worth fusing and which are already memory-bound as separate dispatches
- [ ] Journal Entry 04

## Phase 4 — Minimal Metal/AGX inference host

- [ ] Weight loader for one small model (shape and dtype written down before any kernel work)
- [ ] One command-buffer submission path per token, no framework beyond Metal
- [ ] Decode loop: embed → the fused kernels → logits → sample
- [ ] tokens/s harness with warmup, median, and a fixed prompt
- [ ] Write down what is still Metal (command buffers, residency) and what is our bytes (the kernels)
- [ ] Journal Entry 05, and a decision about whether IOGPU is justified yet

## Learning and visual explainers

The journal grows one entry per phase. Each entry keeps the template in `docs/LEARNING_JOURNAL.md`: hypothesis, what we ran, what the bytes or the numbers showed, what surprised us, and a 60-second explanation.

- [x] Entry 00 — project kickoff and the architecture mental model
- [ ] Entry 01 — Phase 0, first real M4 Max archive, inspect / extract / diff
- [ ] Entry 02 — Phase 1, the `1.0f` → `2.0f` patch that changes the GPU output
- [ ] Entry 03 — Phase 2, measured roofline against Metal and MLX
- [ ] Entry 04 — Phase 3, fused primitives and which ones were actually bandwidth-bound
- [ ] Entry 05 — Phase 4, the small host and its tokens/s

Once Entry 03 has real numbers, record short 3Blue1Brown-style explainers. Motion should show the thing changing, not a slide being read. Capture them from the Mac screen or from a small animation driven by the pasted tables.

- [ ] Pipeline nesting: a shader falling through MSL, AIR, the fat Mach-O, and into `__TEXT,__text`, beside CUDA → PTX → SM86 SASS
- [ ] The patch: highlight the immediate bytes, write them, reload, and show `+1` become `+2` under `failOnBinaryArchiveMiss`
- [ ] Roofline: the 546 GB/s ceiling and the FMA ceiling as two lines, then drop the measured `mem_copy`, `fma_throughput`, and `gemv_fp16` points onto them, Metal and MLX as two marks
- [ ] Decode: one token streaming a weight matrix once, the ALU sitting idle, the bus full

Do not animate a G16 opcode we have not confirmed with a numeric patch.
