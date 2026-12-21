# Assembler walkthrough: `tools/agx_isa.py`

This is a code walkthrough of the G16 AGX disassembler and full-kernel assembler in `tools/agx_isa.py` as it stands after Entry 05. It follows one `.agx.s` file from text to the `__TEXT,__text` bytes that the M4 Max executes, and it points at the functions that do each step. Every encoding named here was checked against bytes the Metal compiler produced on the M4 Max, or against a hand-assembled kernel that ran live under `failOnBinaryArchiveMiss` (see `docs/LEARNING_JOURNAL.md`, Entries 02, 04 and 05).

The file has five parts, in this order:

1. The 7-bit mini-float codec (`encode_minifloat7`, `decode_minifloat7`).
2. One `encode_*` function per verified instruction form. Each one packs bitfields into a fixed-length byte string.
3. The disassembler: `_decode_one` walks a byte stream and returns `Instruction` records; `disasm_binary` splits the stream at the symbols in the archive.
4. The assembler: `assemble_line` turns one line into bytes, and `assemble_kernel` runs the two-pass label resolution over a whole `.agx.s` file.
5. `main`: the `disasm` and `asm` CLI, including `--patch`, which splices assembled bytes into a carrier `.metallib`.

## 1. The instruction table is code, not data

There is no separate opcode table. The decoder is a chain of `if` guards, ordered from the most specific pattern to the most general, and each encoder is the inverse of one guard. Instruction length is not stored anywhere either: each guard knows its own length and returns that many bytes, and the walker advances by `ins.size`.

```python
def _decode_one(data: bytes, off: int, end: int) -> Instruction:
    rem = end - off
    b0 = data[off]
    b1 = data[off + 1] if rem >= 2 else 0

    if rem >= 2 and b0 == 0x06 and b1 == 0x00:
        return Instruction(off, data[off:off + 2], "nop", "", "pad/nop")
    ...
    if rem >= 10 and b0 == 0x0F and b1 == 0x01 and data[off + 2] == 0x54:
        rel = struct.unpack_from("<i", data, off + 3)[0]
        target = off + rel
        return Instruction(off, data[off:off + 10], "jmp_exec_none", f"0x{target:04x}", f"rel={rel:+#x}")
```

Two things are worth noticing.

- **Length is decided by the prefix.** `06 00` is a 2-byte `nop`; `0f 01 54` starts a 10-byte branch; `67` starts a 12-byte `device_load`. The `rem >= N` checks keep a truncated tail from reading past the end.
- **Unknown bytes are reported, not guessed.** If no guard matches, the decoder emits `unknown` for a 2-byte word and moves on:

```python
    step = 2 if rem >= 2 else rem
    return Instruction(off, data[off:off + step], "unknown", f"0x{int.from_bytes(data[off:off+step], 'little'):04x}")
```

A branch prints its absolute target. The displacement is a signed little-endian value stored in bytes 3..8 of the 10-byte instruction, and it is relative to the address of the branch itself, so `target = off + rel`. Only the low 32 bits are read (`"<i"`); every branch we have seen fits easily.

`disasm_binary` decides where programs start. If the caller passes symbols from the archive (`_agc.main.constant_program` at `0x0`, `_agc.main` at `0x40`), it decodes each region separately and trims the trailing `06 00` padding between them. With no symbols, it uses the same split when bytes `0x3e..0x40` are `06 00`.

## 2. Bitfield packing

Each encoder writes whole bytes with shifts and ORs. The FP32 ALU family is the clearest example. Its first byte holds the destination register in the high nibble and the family tag `0x9` in the low nibble:

```python
def encode_fadd_imm(
    dst: int,
    src: int,
    imm: float,
    *,
    keep: bool = False,
    last_use: bool = True,
) -> bytes:
    """6-byte G16 FP32 fadd r<dst>, r<src>, <imm>."""
    _check_reg(dst, "dst")
    _check_reg(src, "src", 63)
    imm_b, neg = encode_minifloat7(imm)
    b0 = ((dst & 0xF) << 4) | 0x09
    b2 = 0x14 | (0x08 if neg else 0x00) | (0x20 if keep else 0x00)
    b3 = ((src & 0x7F) << 1) | 1
    b4 = 0x80
    b5 = 0xC0 if last_use else 0x00
    return bytes([b0, imm_b, b2, b3, b4, b5])
```

Reading `fadd r1, r1, 1.0f` = `19 b1 14 03 80 c0` from `probe_add_const`:

| Byte | Value | Fields |
| --- | --- | --- |
| 0 | `19` | dst `r1` (`1 << 4`) + ALU family `0x9` |
| 1 | `b1` | 7-bit mini-float `1.0f` |
| 2 | `14` | `fadd` with an immediate; bit 3 = negate immediate, bit 5 = `.keep` |
| 3 | `03` | src `r1` as `(1 << 1) | 1` |
| 4 | `80` | immediate-operand marker (`00` means a register or uniform operand) |
| 5 | `c0` | last-use flag (`00` for `.nolast`) |

Registers are stored shifted left by one in most operand bytes, which leaves bit 0 free as a tag. `_reg32` decodes that convention: an odd code is a 32-bit register `r{code >> 1}`, and an even code is the low 16-bit half `r{code >> 1}l.f16`. That is how the FP16 dot-product instructions in `gemv_fp16_simd` name half registers (`e9 0c 3d 14 00 c0` = `fmul.f16 r14, r6l.f16, r10l.f16`).

Some operands are still opaque. `ushr_bfi`, `shl_addr`, `imad64`, `iadd` and `and_mask` take a `raw=` hex payload that is copied through unchanged:

```python
def encode_iadd(dst: int, raw: bytes) -> bytes:
    """10-byte G16 integer add / loop stride iadd r<dst>, <6B payload>."""
    _check_reg(dst, "dst", 63)
    _check_bytes(raw, 6, "raw")
    return bytes([0x9F, 0x01, 0x54, (dst & 0x7F) << 1]) + raw
```

That is deliberate. Those payloads were copied from Metal's output and have not been split into fields, so the assembler reproduces them exactly instead of pretending to understand them. The `.agx.s` files carry them as `raw=03 40 40 88 15 04`.

### The 7-bit mini-float

Small float immediates are not IEEE floats. G16 stores them as a 7-bit value `eeee_mmm` with value `(1 + m/8) * 2^(e - 11)`, placed in bits 7..1 of a byte whose bit 0 is `1` in `fadd`/`fmul` immediates:

```python
    mant, exp = math.frexp(mag)
    norm_m = mant * 2.0
    unbiased_e = exp - 1
    e_field = unbiased_e + 11
    if not (0 <= e_field <= 15):
        raise ValueError(f"{value!r} exponent {unbiased_e} out of mini-float range [-11, 4]")
    scaled = (norm_m - 1.0) * 8.0
    m_field = round(scaled)
    if abs(scaled - m_field) > 1e-9 or not (0 <= m_field <= 7):
        raise ValueError(f"{value!r} mantissa not representable in 3 bits")
    byte_val = (e_field << 4) | (m_field << 1) | 1
    return byte_val, neg
```

- `math.frexp` splits the magnitude into a mantissa in `[0.5, 1)` and an exponent. Doubling the mantissa gives the usual `1.m` form.
- The 4-bit exponent field is biased by 11, so the unbiased exponent runs from `-11` to `4`. The largest magnitude is `(1 + 7/8) * 2^4 = 30`, but only values whose significand fits in 3 fractional bits exist. `17.5` and `22.5` are rejected, which is why Entry 04 built `+17.5f` and Entry 05 built `+22.5f` from several instructions.
- The sign is not in this byte. It comes back separately and is placed in bit 3 of byte 2 (`b2 = 0x14 | (0x08 if neg else 0x00) ...`).
- In 8-byte `ffma`, the `src2` mini-float is stored with bit 0 cleared (`imm2_b & ~1`), which is why `5.0f` is `d5` in an `fadd` but `d4` in `ffma r1, r1, 1.0f, 5.0f`.

## 3. Parsing a line

`assemble_line` strips comments (`;`, `//`, `#`), splits the mnemonic from its comma-separated arguments, and separates `key=value` arguments from positional ones:

```python
def _split_pos_and_kw(args: list[str]) -> tuple[list[str], dict[str, str]]:
    pos: list[str] = []
    kw: dict[str, str] = {}
    for a in args:
        if "=" in a:
            k, v = a.split("=", 1)
            kw[k.strip().lower()] = v.strip()
        else:
            pos.append(a.strip())
    return pos, kw
```

The keyword arguments are how the opaque fields are written: `b1=`, `b2=`, `addr=` and `cache=` on memory instructions, `tail=` on `mov_imm.zero`, and `raw=` on the integer and address instructions. Anything left at its default reproduces the most common Metal form. A mnemonic the assembler does not know raises `ValueError`; it never emits a placeholder.

Instruction suffixes pick encoding variants. `fadd.keep` sets the keep bit, `fadd.nolast` clears the last-use flag, `fadd.compact` selects the 4-byte form, and `pop_exec.24` selects flag byte `0x24` instead of `0x04`.

## 4. Two-pass symbolic label resolution

A branch displacement depends on where its target ends up, and a forward target is not known when the branch is read. The assembler therefore reads the file twice.

**Parsing.** `assemble_kernel` turns the source into a flat list of `("label", name)`, `("directive", ...)` and `("insn", ...)` items. A label may share a line with an instruction, and the loop peels labels off the front until none remain.

**Pass 1: assign addresses.** Walk the items and count bytes. Labels record the current offset. Directives move the offset: `.align N` rounds up to a multiple of `N`, and `.org X` jumps forward to `X`. Instructions are assembled with `labels=None` only to learn their length:

```python
        else:
            encoded = assemble_line(text, offset=off, labels=None)
            off += len(encoded)
```

With `labels=None`, a branch to a name encodes a zero displacement, which is fine because only the length matters, and every branch is 10 bytes whatever its target.

**Pass 2: emit.** Walk the same items again. Padding for `.align` and `.org` is filled with 2-byte `06 00` nops, and each instruction is assembled with the full label table and the current output length as its address:

```python
    if mnem in ("jmp_exec_none", "jmp_exec_any"):
        target_tok = pos[0]
        if labels is not None and target_tok in labels:
            rel = labels[target_tok] - offset
        else:
            try:
                rel = int(target_tok, 0)
            except ValueError:
                if labels is None:
                    rel = 0
                else:
                    raise ValueError(f"undefined branch target label: {target_tok!r}")
        return encode_jmp_exec_none(rel) if mnem == "jmp_exec_none" else encode_jmp_exec_any(rel)
```

The displacement is `target - address_of_branch`, the same convention the decoder uses. The encoder stores it as a signed 48-bit little-endian field:

```python
def encode_jmp_exec_none(rel_bytes: int) -> bytes:
    """10-byte G16 conditional branch jmp_exec_none <rel> (signed 48-bit PC-relative)."""
    return b"\x0f\x01\x54" + struct.pack("<q", rel_bytes)[:6] + b"\x00"
```

Worked examples from the kernels in `kernels/agx/`:

| Kernel | Branch | Address | Target label | Displacement | Bytes |
| --- | --- | ---: | --- | ---: | --- |
| `standalone_branch_chain` | `jmp_exec_none exit` | `0x004e` | `exit` = `0x0092` | `+0x44` | `0f 01 54 44 00 00 00 00 00 00` |
| `gemv_fp16_hand_notail` | `jmp_exec_none exit` | `0x005a` | `exit` = `0x0160` | `+0x106` | `0f 01 54 06 01 00 00 00 00 00` |
| `gemv_fp16_simd` | `jmp_exec_none exit` | `0x005a` | `exit` = `0x01d0` | `+0x176` | `0f 01 54 76 01 00 00 00 00 00` |
| `gemv_fp16_simd` | `jmp_exec_any vec_loop` | `0x0120` | `vec_loop` = `0x00ce` | `-0x52` | `0f 00 54 ae ff ff ff ff ff 00` |

The middle two rows show why labels matter. The same source line, `jmp_exec_none exit`, sits at the same address in both GEMV kernels, but the no-tail kernel is 112 bytes shorter after it, so the assembler computes a different displacement (`+0x106` instead of `+0x176`) with no manual fix-up. Backward branches are negative and show up as `ff` bytes.

Errors are caught rather than encoded: a duplicate label, an undefined target in pass 2, an odd `.align`, or an `.org` that moves backward all raise `ValueError`.

## 5. From `.agx.s` to `__TEXT,__text`

The assembler only produces raw AGX bytes. Metal will not load raw bytes; it loads an `MTLBinaryArchive`, and it finds a pipeline in that archive by a key built from the compiled function and the pipeline descriptor. So a hand-assembled kernel rides inside a *carrier* archive that Metal compiled for a function with the same name, buffers and pipeline options.

```python
        if args.patch:
            if not args.patch_out:
                raise SystemExit("--patch requires --patch-out")
            arch = agx_archive.load(args.patch)
            if not arch.blobs:
                raise SystemExit(f"no AGX code blob found in {args.patch}")
            blob = arch.blobs[0]
            pad_bytes = bytes.fromhex(args.pad)
            if len(encoded) > len(blob.data):
                raise SystemExit(f"assembled code ({len(encoded)} B) exceeds carrier __TEXT,__text ({len(blob.data)} B)")
            if len(encoded) < len(blob.data):
                rem = len(blob.data) - len(encoded)
                padded = encoded + (pad_bytes * ((rem + len(pad_bytes) - 1) // len(pad_bytes)))[:rem]
            else:
                padded = encoded
            patched = agx_archive.splice_patch(blob, arch, padded)
```

Step by step:

1. `agx_archive.load` walks the nested container (`0xcbfebabe` fat header → `applegpu` slice → `__TEXT,__compute` → embedded Mach-O) and returns the `__TEXT,__text` blob with its file offset.
2. If the assembled kernel is shorter than the carrier section, the remainder is filled with the pad byte (`00` by default). The section cannot grow, and `splice_patch` refuses a replacement whose length differs from the section.
3. `splice_patch` overwrites exactly those bytes in a copy of the archive. Nothing else changes: the AIR slice, the pipeline key, and the section size all stay as Metal wrote them.
4. `agx-bench run --archive out.metallib --kernel NAME` loads the archive with `MTLPipelineOption.failOnBinaryArchiveMiss`. A key mismatch is an error, not a recompile, so a completed run executed our bytes.

The carriers used in Entry 05:

| Kernel | Carrier | Carrier `__TEXT,__text` | Assembled | Run as |
| --- | --- | ---: | ---: | --- |
| `probe_add_const` round trip | `build/phase0/probe_add_const.metallib` | 122 B | 122 B | `--kernel probe_add_const` |
| `vec_add` round trip | `vec_add` archive | 136 B | 136 B | `--kernel vec_add` |
| `gemv_fp16_simd` round trip | `build/phase2/gemv_fp16_simd.metallib` | 474 B | 474 B | `--kernel gemv_fp16_simd` |
| `standalone_branch_chain` | `build/phase3/p_loop_add.metallib` | 180 B | 156 B (+24 B `00`) | `--kernel probe_add_const --shaders build/phase3/p_loop_add.metal` |
| `gemv_fp16_hand_notail` | `build/phase2/gemv_fp16_simd.metallib` | 474 B | 362 B (+112 B `00`) | `--kernel gemv_fp16_simd` |

The carrier's own program does not matter, only its key and its buffer layout. `p_loop_add` computes a loop sum, and its unpatched archive fails the `+1.0` check, but after the splice the GPU runs `standalone_branch_chain`. The function is still named `probe_add_const`, so the run needs `--shaders` pointing at the carrier's source to rebuild the same key.

Commands:

```bash
python3 tools/agx_isa.py asm --file kernels/agx/standalone_branch_chain.agx.s \
    --out build/phase4/standalone_branch_chain.agx \
    --patch build/phase3/p_loop_add.metallib --patch-out build/phase4/standalone_branch_chain.metallib
.build/release/agx-bench run --kernel probe_add_const --shaders build/phase3/p_loop_add.metal \
    --archive build/phase4/standalone_branch_chain.metallib --elements 4096 --expect-add 22.5 --verify
```

## 6. Limits worth knowing

- **Opaque payloads.** `raw=`, `addr=`, `cache=` and the `b1`/`b2` bytes are copied, not generated. Writing a new kernel that needs different addressing means finding those bytes in a Metal-compiled example first.
- **Padding after `stop`.** A shorter kernel leaves `00` bytes after its final `stop`. The kernels in Entry 05 ran correctly with that padding, but nothing checks that the GPU ignores it in general.
- **The carrier fixes the launch.** Buffer bindings, the thread count and the verification all come from the carrier's kernel name in `agx-bench`, so a hand-assembled kernel must keep the carrier's ABI.
- **Round trip is a byte check, not a run check.** Assembling a disassembly back to identical bytes shows the encoder and decoder agree. Only a live run under `failOnBinaryArchiveMiss` shows the GPU agrees, and Entry 05 has one case where a byte-level variant (`vec_add_hand`) failed on the device.
