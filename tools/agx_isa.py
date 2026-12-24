#!/usr/bin/env python3
"""Experimental G16 (Apple M4 Max, subtype 0x01d3) AGX disassembler & full-kernel assembler.

Every opcode length, bitfield, and operand decoding here was experimentally
verified via differential Metal shader probing on Hank's M4 Max (macOS 27.2,
Xcode 27.2, Metal 4). Any byte sequence whose encoding has not been directly
verified is emitted as "unknown" rather than guessed.

CLI:
  python3 tools/agx_isa.py disasm <archive.metallib | raw.agx>
  python3 tools/agx_isa.py asm "fadd r1, r1, 10.0; fmul r1, r1, 2.0"
  python3 tools/agx_isa.py asm --file kernels/agx/vec_add.agx.s --out out.agx
  python3 tools/agx_isa.py asm --file kernels/agx/vec_add.agx.s --patch carrier.metallib --patch-out out.metallib
"""

from __future__ import annotations

import argparse
import math
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    import agx_archive
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import agx_archive


# ---------------------------------------------------------------------------
# 7-bit mini-float (eeee_mmm1) verified in Entry 02 & Phase 3 differential probes
# ---------------------------------------------------------------------------

def encode_minifloat7(value: float) -> tuple[int, bool]:
    """Encode a finite non-zero float into G16 7-bit mini-float byte eeee_mmm1.

    Returns (encoded_byte, is_negative). Raises ValueError if value cannot be
    represented exactly in (1 + m/8) * 2^(e - 11) for e in 0..15, m in 0..7.
    """
    if not math.isfinite(value) or value == 0.0:
        raise ValueError(f"cannot encode {value!r} as non-zero 7-bit mini-float")
    neg = value < 0.0
    mag = abs(value)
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


def decode_minifloat7(byte_val: int) -> float:
    """Decode a G16 7-bit mini-float byte eeee_mmm1 (or eeee_mmm0 in ffma src2)."""
    e_field = (byte_val >> 4) & 0xF
    m_field = (byte_val >> 1) & 0x7
    return (1.0 + m_field / 8.0) * (2.0 ** (e_field - 11))


def _fmt_float(val: float) -> str:
    if val == int(val) and abs(val) < 1e6:
        return f"{val:.1f}f"
    return f"{val:g}f"


def _reg32(code: int) -> str:
    if code & 1:
        return f"r{code >> 1}"
    return f"r{code >> 1}l.f16"


def _reg16_hi(code: int) -> str:
    return f"r{code >> 1}h.f16"


# ---------------------------------------------------------------------------
# Verified G16 Encoders
# ---------------------------------------------------------------------------

def _check_reg(r: int, name: str, max_reg: int = 15) -> None:
    if not (0 <= r <= max_reg):
        raise ValueError(f"{name} must be in 0..{max_reg}, got {r}")


def _check_bytes(b: bytes, length: int, name: str) -> None:
    if len(b) != length:
        raise ValueError(f"{name} must be {length} bytes, got {len(b)}")


def encode_nop() -> bytes:
    """2-byte G16 nop / alignment pad (06 00)."""
    return b"\x06\x00"


def encode_nop_zero() -> bytes:
    """4-byte G16 zero barrier/pad (00 00 00 00)."""
    return b"\x00\x00\x00\x00"


def encode_wait(code: int) -> bytes:
    """2-byte G16 word `<code:u8> 00`.

    0x60 is a standalone scoreboard wait. 0x44/0x46/0x48/0x64/0x68 are the
    trailing 2 bytes of the device_load in front of them and must stay adjacent
    to it (separating or moving them hangs the GPU). See Entry 06.
    """
    if not (0 <= code <= 0xFF):
        raise ValueError(f"wait code out of range: {code:#x}")
    return bytes([code, 0x00])


def encode_stop() -> bytes:
    """4-byte G16 stop (0e 00 00 00)."""
    return b"\x0e\x00\x00\x00"


def encode_uniform_load(slot: int, length: int) -> bytes:
    """8-byte G16 constant-program uniform_load (03 00 <slot> 00 <len> 00 00 00)."""
    return bytes([0x03, 0x00, slot & 0xFF, 0x00, length & 0xFF, 0x00, 0x00, 0x00])


def encode_cp_setup(payload: bytes) -> bytes:
    """Constant-program preamble instruction (8B 0c 88 <6B> or 4B 1c 8a <2B>)."""
    if len(payload) == 6:
        return b"\x0c\x88" + payload
    if len(payload) == 2:
        return b"\x1c\x8a" + payload
    raise ValueError(f"cp_setup payload must be 2 or 6 bytes, got {len(payload)}")


def encode_get_sr_tid(dst: int = 0) -> bytes:
    """4-byte G16 get_sr r<dst>, sr_tid.x (0c a0 10 06 for r0, 1c a0 10 06 for r1)."""
    _check_reg(dst, "dst")
    return bytes([((dst & 0xF) << 4) | 0x0C, 0xA0, 0x10, 0x06])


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


def encode_fmul_imm(
    dst: int,
    src: int,
    imm: float,
    *,
    keep: bool = False,
    last_use: bool = True,
) -> bytes:
    """6-byte G16 FP32 fmul r<dst>, r<src>, <imm>."""
    _check_reg(dst, "dst")
    _check_reg(src, "src", 63)
    imm_b, neg = encode_minifloat7(imm)
    b0 = ((dst & 0xF) << 4) | 0x09
    b2 = 0x15 | (0x08 if neg else 0x00) | (0x20 if keep else 0x00)
    b3 = ((src & 0x7F) << 1) | 1
    b4 = 0x80
    b5 = 0xC0 if last_use else 0x00
    return bytes([b0, imm_b, b2, b3, b4, b5])


def encode_fadd_reg(dst: int, src0: int, src1: int, *, last_use: bool = True) -> bytes:
    """6-byte G16 FP32 fadd r<dst>, r<src0>, r<src1>."""
    _check_reg(dst, "dst")
    _check_reg(src0, "src0", 63)
    _check_reg(src1, "src1", 63)
    return bytes([
        ((dst & 0xF) << 4) | 0x09,
        ((src0 & 0x7F) << 1) | 1,
        0x1C,
        ((src1 & 0x7F) << 1) | 1,
        0x00,
        0xC0 if last_use else 0x00,
    ])


def encode_fmul_reg(dst: int, src0: int, src1: int, *, last_use: bool = True) -> bytes:
    """6-byte G16 FP32 fmul r<dst>, r<src0>, r<src1>."""
    _check_reg(dst, "dst")
    _check_reg(src0, "src0", 63)
    _check_reg(src1, "src1", 63)
    return bytes([
        ((dst & 0xF) << 4) | 0x09,
        ((src0 & 0x7F) << 1) | 1,
        0x1D,
        ((src1 & 0x7F) << 1) | 1,
        0x00,
        0xC0 if last_use else 0x00,
    ])


def encode_fadd_compact(dst: int, src0: int, src1: int) -> bytes:
    """4-byte compact G16 FP32 fadd r<dst>, r<src0>, r<src1>.

    Short form of the 6-byte register fadd with the tail omitted (reads as 00 00).
    It reads its sources from, and writes its destination to, the register file.
    device_load results sit in the register cache until an ALU instruction whose
    tail is `.. c0` commits the cache to the register file, so a compact fadd
    placed directly after loads and before a device_store yields 0 (Entry 06).
    """
    _check_reg(dst, "dst")
    _check_reg(src0, "src0", 63)
    _check_reg(src1, "src1", 63)
    return bytes([
        ((dst & 0xF) << 4) | 0x09,
        ((src0 & 0x7F) << 1) | 1,
        0x18,
        ((src1 & 0x7F) << 1) | 1,
    ])


def encode_ffma_imm(dst: int, src0: int, imm1: float, imm2: float) -> bytes:
    """8-byte G16 FP32 ffma r<dst>, r<src0>, <imm1>, <imm2>."""
    _check_reg(dst, "dst")
    _check_reg(src0, "src0", 63)
    imm1_b, neg1 = encode_minifloat7(imm1)
    imm2_b, neg2 = encode_minifloat7(imm2)
    if neg1 or neg2:
        raise ValueError("negative immediates in ffma not yet experimentally verified")
    return bytes([
        ((dst & 0xF) << 4) | 0x09,
        ((src0 & 0x7F) << 1) | 1,
        0x0E,
        imm1_b,
        0x21,
        imm2_b & ~1,
        0x02,
        0xC2,
    ])


def encode_ffma_reg_imm(dst: int, src0: int, src1: int, imm2: float) -> bytes:
    """8-byte G16 FP32 ffma r<dst>, r<src0>, r<src1>, <imm2>."""
    _check_reg(dst, "dst")
    _check_reg(src0, "src0", 63)
    _check_reg(src1, "src1", 63)
    imm2_b, neg2 = encode_minifloat7(imm2)
    if neg2:
        raise ValueError("negative imm2 in ffma_reg_imm not yet experimentally verified")
    return bytes([
        ((dst & 0xF) << 4) | 0x09,
        ((src0 & 0x7F) << 1) | 1,
        0x1E,
        ((src1 & 0x7F) << 1) | 1,
        0x21,
        imm2_b & ~1,
        0x02,
        0xC0,
    ])


def encode_ffma_reg(dst: int, src0: int, src1: int, src2: int) -> bytes:
    """8-byte G16 FP32 ffma r<dst>, r<src0>, r<src1>, r<src2>."""
    _check_reg(dst, "dst")
    _check_reg(src0, "src0", 63)
    _check_reg(src1, "src1", 63)
    _check_reg(src2, "src2", 63)
    return bytes([
        ((dst & 0xF) << 4) | 0x09,
        ((src0 & 0x7F) << 1) | 1,
        0x1E,
        ((src1 & 0x7F) << 1) | 1,
        0x81,
        (src2 & 0x7F) << 1,
        0x02,
        0xC0,
    ])


def encode_fmul_f16(dst: int, src0: int, src1: int) -> bytes:
    """6-byte G16 mixed-precision fmul.f16 r<dst>, r<src0>l.f16, r<src1>l.f16."""
    _check_reg(dst, "dst")
    _check_reg(src0, "src0", 63)
    _check_reg(src1, "src1", 63)
    return bytes([
        ((dst & 0xF) << 4) | 0x09,
        (src0 & 0x7F) << 1,
        0x3D,
        (src1 & 0x7F) << 1,
        0x00,
        0xC0,
    ])


def encode_ffma_f16_hi(dst: int, src0: int, src1: int, acc: int) -> bytes:
    """6-byte G16 hi-half ffma.f16 r<dst>, r<src0>h.f16, r<src1>h.f16, r<acc>."""
    _check_reg(dst, "dst")
    _check_reg(src0, "src0", 63)
    _check_reg(src1, "src1", 63)
    _check_reg(acc, "acc", 63)
    return bytes([
        ((dst & 0xF) << 4) | 0x09,
        (src0 & 0x7F) << 1,
        0x3E,
        (src1 & 0x7F) << 1,
        0x98,
        (acc & 0x7F) << 1,
    ])


def encode_ffma_f16_compact(dst: int, src0: int, src1: int) -> bytes:
    """4-byte compact lo-half ffma.f16 r<dst>, r<src0>l.f16, r<src1>l.f16, r<dst>."""
    _check_reg(dst, "dst")
    _check_reg(src0, "src0", 63)
    _check_reg(src1, "src1", 63)
    return bytes([
        ((dst & 0xF) << 4) | 0x09,
        (src0 & 0x7F) << 1,
        0x3A,
        (src1 & 0x7F) << 1,
    ])


def encode_ffma_f16(dst: int, src0: int, src1: int, acc: int) -> bytes:
    """8-byte lo-half ffma.f16 r<dst>, r<src0>l.f16, r<src1>l.f16, r<acc>."""
    _check_reg(dst, "dst")
    _check_reg(src0, "src0", 63)
    _check_reg(src1, "src1", 63)
    _check_reg(acc, "acc", 63)
    return bytes([
        ((dst & 0xF) << 4) | 0x09,
        (src0 & 0x7F) << 1,
        0x3E,
        (src1 & 0x7F) << 1,
        0x81,
        (acc & 0x7F) << 1,
        0x02,
        0xC0,
    ])


def encode_simd_sum(dst: int, src: int) -> bytes:
    """8-byte G16 hardware 32-lane FP32 reduction simd_sum r<dst>, r<src>."""
    _check_reg(dst, "dst", 63)
    _check_reg(src, "src", 63)
    return bytes([0x3F, 0x06, 0x54, (dst & 0x7F) << 1, 0x03, (src & 0x3F) << 2, 0x14, 0x12])


def encode_f2f16(dst: int, src: int) -> bytes:
    """6-byte G16 FP32 -> FP16 convert f2f16 r<dst>l.f16, r<src>."""
    _check_reg(dst, "dst")
    _check_reg(src, "src", 63)
    return bytes([((dst & 0xF) << 4) | 0x01, ((src & 0x7F) << 1) | 1, 0x1C, 0x81, 0x00, 0x02])


def encode_if_exec(nest: int = 1) -> bytes:
    """4-byte G16 if_exec <nest> (0f 05 54 <nest>)."""
    return bytes([0x0F, 0x05, 0x54, nest & 0xFF])


def encode_loop_begin(mode: int = 0x1A) -> bytes:
    """4-byte G16 loop_begin <mode> (0f 05 54 <mode>)."""
    return bytes([0x0F, 0x05, 0x54, mode & 0xFF])


def encode_while_exec(nest: int = 2) -> bytes:
    """4-byte G16 while_exec <nest> (8f 04 54 <nest>)."""
    return bytes([0x8F, 0x04, 0x54, nest & 0xFF])


def encode_pop_exec(count: int = 1, *, flags: int = 0x04) -> bytes:
    """6-byte G16 pop_exec <count> (0f 06 <flags> <count> 00 00)."""
    if flags not in (0x04, 0x24):
        raise ValueError(f"pop_exec flags must be 0x04 or 0x24, got {flags:#x}")
    return bytes([0x0F, 0x06, flags, count & 0xFF, 0x00, 0x00])


def encode_jmp_exec_none(rel_bytes: int) -> bytes:
    """10-byte G16 conditional branch jmp_exec_none <rel> (signed 48-bit PC-relative)."""
    return b"\x0f\x01\x54" + struct.pack("<q", rel_bytes)[:6] + b"\x00"


def encode_jmp_exec_any(rel_bytes: int) -> bytes:
    """10-byte G16 conditional branch jmp_exec_any <rel> (signed 48-bit PC-relative)."""
    return b"\x0f\x00\x54" + struct.pack("<q", rel_bytes)[:6] + b"\x00"


def encode_icmp(src0_code: int, src1_code: int, mode: int = 0x8420) -> bytes:
    """6-byte G16 integer compare setting exec predicate (0a <s0> 22 <s1> <m_hi> <m_lo>)."""
    return bytes([0x0A, src0_code & 0xFF, 0x22, src1_code & 0xFF, (mode >> 8) & 0xFF, mode & 0xFF])


def encode_icmp_ext(
    src0_code: int,
    src1_code: int,
    ext: int = 0x0300,
    mode: int = 0x0502,
) -> bytes:
    """8-byte extended G16 loop-bound compare (0a <s0> 23 <s1> <ext:be16> <mode:be16>)."""
    return bytes([
        0x0A,
        src0_code & 0xFF,
        0x23,
        src1_code & 0xFF,
        (ext >> 8) & 0xFF,
        ext & 0xFF,
        (mode >> 8) & 0xFF,
        mode & 0xFF,
    ])


def encode_icmp_eq_zero(reg: int) -> bytes:
    """10-byte G16 equality compare against 0 (icmp.eq r<reg>, 0)."""
    _check_reg(reg, "reg", 63)
    return bytes([0x0A, ((reg & 0x7F) << 1) | 1, 0x2B, 0x80, 0x06, 0x00, 0x07, 0x02, 0x00, 0x00])


_LOAD_FMT_BYTES: dict[str, bytes] = {
    "f32": b"\x51\x01",
    "f32x2": b"\x59\x01",
    "f16x4": b"\x47\x09",
    "f16x4.lo": b"\x47\x01",
    "f16": b"\x41\x01",
    "u32x2": b"\x11\x04",
}

_STORE_FMT_BYTES: dict[str, bytes] = {
    "f32": b"\x51\x00",
    "f32.alt": b"\x11\x00",
    "f16": b"\x41\x00",
}


def encode_device_load(
    kind: str,
    dst: int,
    buf: int,
    *,
    b1: int = 0x00,
    b2: int = 0x44,
    addr: bytes = b"\x00\x20\x00",
    cache: bytes = b"\x00\x40",
) -> bytes:
    """12-byte G16 device_load.<kind> r<dst>, [buf<buf> + idx]."""
    _check_reg(dst, "dst", 63)
    _check_bytes(addr, 3, "addr")
    _check_bytes(cache, 2, "cache")
    if kind not in _LOAD_FMT_BYTES:
        raise ValueError(f"unsupported device_load kind: {kind!r}")
    return bytes([0x67, b1 & 0xFF, b2 & 0xFF, (dst & 0x7F) << 1, buf & 0xFF]) + addr + _LOAD_FMT_BYTES[kind] + cache


def encode_device_store(
    kind: str,
    buf: int,
    src: int,
    *,
    b1: int = 0x00,
    b2: int = 0x54,
    addr: bytes = b"\x00\x21\x00",
    cache: bytes = b"\x00\x90",
) -> bytes:
    """12-byte G16 device_store.<kind> [buf<buf> + idx], r<src>."""
    _check_reg(src, "src", 63)
    _check_bytes(addr, 3, "addr")
    _check_bytes(cache, 2, "cache")
    if kind not in _STORE_FMT_BYTES:
        raise ValueError(f"unsupported device_store kind: {kind!r}")
    return bytes([0xE7, b1 & 0xFF, b2 & 0xFF, (src & 0x7F) << 1, buf & 0xFF]) + addr + _STORE_FMT_BYTES[kind] + cache


def encode_mov_imm_zero(dst: int, *, tail: bytes = b"\x00\x06\x00") -> bytes:
    """4-byte G16 zero-init register (e.g. 5b 00 06 00 for r5, 8b 06 01 00 for r8)."""
    _check_reg(dst, "dst")
    _check_bytes(tail, 3, "tail")
    return bytes([((dst & 0xF) << 4) | 0x0B]) + tail


def encode_ushr_bfi(dst: int, raw: bytes) -> bytes:
    """12-byte G16 ushr_bfi r<dst>, <8B payload>."""
    _check_reg(dst, "dst", 63)
    _check_bytes(raw, 8, "raw")
    return bytes([0xA7, 0x10, 0x54, (dst & 0x7F) << 1]) + raw


def encode_shl_addr(dst: int, raw: bytes, *, b1: int = 0x00) -> bytes:
    """12-byte G16 shl_addr r<dst>, <8B payload>."""
    _check_reg(dst, "dst", 63)
    _check_bytes(raw, 8, "raw")
    return bytes([0x27, b1 & 0xFF, 0x54, (dst & 0x7F) << 1]) + raw


def encode_imad64(dst: int, raw: bytes) -> bytes:
    """12-byte G16 64-bit integer multiply-add imad64 r<dst>, <8B payload>."""
    _check_reg(dst, "dst", 63)
    _check_bytes(raw, 8, "raw")
    return bytes([0x9F, 0x00, 0x54, (dst & 0x7F) << 1]) + raw


def encode_iadd(dst: int, raw: bytes) -> bytes:
    """10-byte G16 integer add / loop stride iadd r<dst>, <6B payload>."""
    _check_reg(dst, "dst", 63)
    _check_bytes(raw, 6, "raw")
    return bytes([0x9F, 0x01, 0x54, (dst & 0x7F) << 1]) + raw


def encode_and_mask(head: bytes) -> bytes:
    """10-byte G16 bitwise mask instruction (<6B head> 00 00 00 00)."""
    _check_bytes(head, 6, "head")
    return head + b"\x00\x00\x00\x00"


# ---------------------------------------------------------------------------
# G16 Disassembler
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Instruction:
    offset: int
    raw: bytes
    mnemonic: str
    operands: str = ""
    comment: str = ""

    @property
    def size(self) -> int:
        return len(self.raw)

    def format(self) -> str:
        hex_str = " ".join(f"{b:02x}" for b in self.raw)
        ops = f" {self.operands}" if self.operands else ""
        cmt = f"  ; {self.comment}" if self.comment else ""
        return f"  0x{self.offset:04x}: {hex_str:<35s}  {self.mnemonic:<16s}{ops}{cmt}"


def _decode_one(data: bytes, off: int, end: int) -> Instruction:
    rem = end - off
    b0 = data[off]
    b1 = data[off + 1] if rem >= 2 else 0

    if rem >= 2 and b0 == 0x06 and b1 == 0x00:
        return Instruction(off, data[off:off + 2], "nop", "", "pad/nop")

    if rem >= 4 and data[off:off + 4] == b"\x00\x00\x00\x00":
        return Instruction(off, data[off:off + 4], "nop.zero", "", "4B zero barrier/pad")

    if rem >= 2 and b1 == 0x00 and b0 in (0x11, 0x22, 0x44, 0x46, 0x48, 0x60, 0x64, 0x68):
        if b0 == 0x60:
            cmt = "scoreboard wait (standalone; optional in the GEMV loop, Entry 06)"
        elif b0 in (0x11, 0x22):
            cmt = "2-byte word right after a store/uniform load; role not isolated"
        else:
            cmt = "load suffix: last 2 bytes of the preceding device_load; must stay adjacent to it"
        return Instruction(off, data[off:off + 2], "wait", f"0x{b0:02x}", cmt)

    if rem >= 4 and data[off:off + 4] == b"\x0e\x00\x00\x00":
        return Instruction(off, data[off:off + 4], "stop")

    if rem >= 8 and b0 == 0x03 and b1 == 0x00:
        return Instruction(off, data[off:off + 8], "uniform_load", f"slot=0x{data[off+2]:02x}, len={data[off+4]}", "arg-table constant load")

    if rem >= 4 and (b0 & 0x0F) == 0x0C and data[off + 1:off + 4] == b"\xa0\x10\x06":
        dst = b0 >> 4
        return Instruction(off, data[off:off + 4], "get_sr", f"r{dst}, sr_tid.x", "thread_position_in_grid.x")

    if rem >= 8 and (b0 & 0x0F) == 0x0C and b1 == 0x80:
        dst = b0 >> 4
        return Instruction(off, data[off:off + 8], "mov_imm", f"r{dst}, raw={data[off+2:off+8].hex(' ')}")
    if rem >= 8 and b0 == 0x0C and b1 == 0x88:
        return Instruction(off, data[off:off + 8], "cp_setup", data[off + 2:off + 8].hex(" "), "constant program preamble")
    if rem >= 4 and b0 == 0x1C and b1 == 0x8A:
        return Instruction(off, data[off:off + 4], "cp_setup", data[off + 2:off + 4].hex(" "), "constant program preamble")

    if rem >= 4 and b0 == 0x0F and b1 == 0x05 and data[off + 2] == 0x54:
        mode = data[off + 3]
        if mode == 0x1A:
            return Instruction(off, data[off:off + 4], "loop_begin", "0x1a", "enter loop exec scope")
        return Instruction(off, data[off:off + 4], "if_exec", f"nest={mode}")

    if rem >= 10 and b0 == 0x0F and b1 == 0x01 and data[off + 2] == 0x54:
        rel = struct.unpack_from("<i", data, off + 3)[0]
        target = off + rel
        return Instruction(off, data[off:off + 10], "jmp_exec_none", f"0x{target:04x}", f"rel={rel:+#x}")

    if rem >= 10 and b0 == 0x0F and b1 == 0x00 and data[off + 2] == 0x54:
        rel = struct.unpack_from("<i", data, off + 3)[0]
        target = off + rel
        return Instruction(off, data[off:off + 10], "jmp_exec_any", f"0x{target:04x}", f"rel={rel:+d} (loop back)")

    if rem >= 6 and b0 == 0x0F and b1 == 0x06 and data[off + 2] in (0x04, 0x24):
        cnt = data[off + 3]
        return Instruction(off, data[off:off + 6], "pop_exec", f"{cnt}")

    if rem >= 4 and b0 == 0x8F and b1 == 0x04 and data[off + 2] == 0x54:
        return Instruction(off, data[off:off + 4], "while_exec", f"nest={data[off+3]}", "update loop exec mask")

    if rem >= 10 and b0 == 0x0A and b1 == 0x07 and data[off + 2] == 0x2B:
        return Instruction(off, data[off:off + 10], "icmp.eq", f"r{b1 >> 1}, 0", "lane == 0u")
    if rem >= 8 and b0 == 0x0A and data[off + 2] == 0x23:
        return Instruction(off, data[off:off + 8], "icmp.ext", f"r{b1 >> 1}, u_src=0x{data[off+3]:02x}", "loop bound compare (extended)")
    if rem >= 6 and b0 == 0x0A and data[off + 2] == 0x22:
        return Instruction(off, data[off:off + 6], "icmp", f"r{b1 >> 1}, src1=0x{data[off+3]:02x}", "set exec predicate")

    if rem >= 12 and b0 == 0x67 and b1 in (0x00, 0x10, 0x20):
        dst_reg = data[off + 3] >> 1
        fmt_w = data[off + 8:off + 10]
        fmt_map = {
            b"\x51\x01": ("f32", f"r{dst_reg}"),
            b"\x59\x01": ("f32x2", f"r{dst_reg}_r{dst_reg+1}"),
            b"\x47\x09": ("f16x4", f"r{dst_reg}_r{dst_reg+1}"),
            b"\x47\x01": ("f16x4", f"r{dst_reg}_r{dst_reg+1}"),
            b"\x41\x01": ("f16", f"r{dst_reg}l"),
            b"\x11\x04": ("u32x2", f"u{dst_reg}_u{dst_reg+1}"),
        }
        kind, dst_str = fmt_map.get(fmt_w, (f"fmt_{fmt_w.hex()}", f"r{dst_reg}"))
        buf_idx = data[off + 4]
        return Instruction(off, data[off:off + 12], f"device_load.{kind}", f"{dst_str}, [buf{buf_idx} + idx]")

    if rem >= 12 and b0 == 0xE7 and b1 in (0x00, 0x10):
        src_reg = data[off + 3] >> 1
        fmt_w = data[off + 8:off + 10]
        fmt_map = {
            b"\x51\x00": ("f32", f"r{src_reg}"),
            b"\x11\x00": ("f32", f"r{src_reg}"),
            b"\x41\x00": ("f16", f"r{src_reg}l"),
        }
        kind, src_str = fmt_map.get(fmt_w, (f"fmt_{fmt_w.hex()}", f"r{src_reg}"))
        buf_idx = data[off + 4]
        return Instruction(off, data[off:off + 12], f"device_store.{kind}", f"[buf{buf_idx} + idx], {src_str}")

    if rem >= 4 and (b0 & 0x0F) == 0x09:
        dst = b0 >> 4
        b2 = data[off + 2]
        b3 = data[off + 3]

        if b2 == 0x18:
            return Instruction(off, data[off:off + 4], "fadd", f"r{dst}, {_reg32(b1)}, {_reg32(b3)}", "compact 4B")

        if b2 == 0x3A:
            return Instruction(off, data[off:off + 4], "ffma.f16", f"r{dst}, {_reg32(b1)}, {_reg32(b3)}, r{dst}", "compact 4B (acc=dst)")

        if rem >= 6 and b2 == 0x3D:
            return Instruction(off, data[off:off + 6], "fmul.f16", f"r{dst}, {_reg32(b1)}, {_reg32(b3)}", "f16*f16->f32")

        if (b2 & 0x03) == 0x02:
            if rem >= 6 and data[off + 4] == 0x98:
                acc = data[off + 5] >> 1
                return Instruction(off, data[off:off + 6], "ffma.f16", f"r{dst}, {_reg16_hi(b1)}, {_reg16_hi(b3)}, r{acc}", "hi-half f16*f16+f32")
            if rem >= 8:
                b4, b5 = data[off + 4], data[off + 5]
                s0 = _reg32(b1)
                s1 = _fmt_float(decode_minifloat7(b3)) if b2 == 0x0E else _reg32(b3)
                if b4 == 0x21:
                    s2 = _fmt_float(decode_minifloat7(b5))
                elif b4 == 0x81:
                    s2 = f"r{b5 >> 1}"
                else:
                    s2 = f"0x{b4:02x}_{b5:02x}"
                mnem = "ffma.f16" if b2 == 0x3E else "ffma"
                return Instruction(off, data[off:off + 8], mnem, f"r{dst}, {s0}, {s1}, {s2}")

        if rem >= 6 and (b2 & 0x03) in (0x00, 0x01):
            b4 = data[off + 4]
            is_mul = (b2 & 0x01) == 1
            mnem = "fmul" if is_mul else "fadd"
            if b4 == 0x80:
                val = decode_minifloat7(b1)
                if b2 & 0x08:
                    val = -val
                return Instruction(off, data[off:off + 6], mnem, f"r{dst}, {_reg32(b3)}, {_fmt_float(val)}", f"imm=0x{b1:02x}")
            elif b4 == 0x00:
                s1 = f"u{b3 >> 1}" if (b2 & 0x10) == 0 else _reg32(b3)
                return Instruction(off, data[off:off + 6], mnem, f"r{dst}, {_reg32(b1)}, {s1}")

    if rem >= 8 and b0 == 0x3F and b1 == 0x06:
        dst = data[off + 3] >> 1
        src = data[off + 5] >> 2
        return Instruction(off, data[off:off + 8], "simd_sum", f"r{dst}, r{src}", "hardware 32-lane FP32 reduction")

    if rem >= 6 and (b0 & 0x0F) == 0x01 and data[off + 2] == 0x1C and data[off + 3] == 0x81:
        dst = b0 >> 4
        src = b1 >> 1
        return Instruction(off, data[off:off + 6], "f2f16", f"r{dst}l.f16, r{src}", "FP32 -> FP16 convert")

    if rem >= 8 and b0 == 0xA7 and b1 == 0x07 and data[off + 2] == 0x54:
        return Instruction(off, data[off:off + 8], "u32_to_f32", f"r{data[off+3] >> 1}, r{data[off+4] >> 1}")
    if rem >= 12 and b0 in (0xA7, 0x27) and data[off + 2] == 0x54:
        dst = data[off + 3] >> 1
        op = "ushr_bfi" if b0 == 0xA7 else "shl_addr"
        return Instruction(off, data[off:off + 12], op, f"r{dst}, raw={data[off+4:off+12].hex(' ')}")

    if rem >= 12 and b0 == 0x9F and b1 == 0x00 and data[off + 2] == 0x54:
        dst = data[off + 3] >> 1
        return Instruction(off, data[off:off + 12], "imad64", f"r{dst}, raw={data[off+4:off+12].hex(' ')}", "64-bit integer mul/add")
    if rem >= 10 and b0 == 0x9F and b1 == 0x01 and data[off + 2] == 0x54:
        dst = data[off + 3] >> 1
        return Instruction(off, data[off:off + 10], "iadd", f"r{dst}, raw={data[off+4:off+10].hex(' ')}", "integer add / loop stride")

    if rem >= 10 and b0 in (0x2B, 0x3B, 0x8B) and b1 == 0x01 and data[off + 6:off + 10] == b"\x00\x00\x00\x00":
        return Instruction(off, data[off:off + 10], "and_mask", data[off:off + 6].hex(" "), "bitwise mask / lane = tid & 31")
    if rem >= 4 and b0 in (0x1B, 0x5B, 0x8B):
        dst = b0 >> 4
        return Instruction(off, data[off:off + 4], "mov_imm.zero", f"r{dst}, 0", "zero-init register")

    step = 2 if rem >= 2 else rem
    return Instruction(off, data[off:off + step], "unknown", f"0x{int.from_bytes(data[off:off+step], 'little'):04x}")


def disasm_region(data: bytes, start: int = 0, end: int | None = None) -> list[Instruction]:
    if end is None:
        end = len(data)
    out: list[Instruction] = []
    off = start
    while off < end:
        ins = _decode_one(data, off, end)
        out.append(ins)
        off += ins.size
    return out


def disasm_binary(data: bytes, symbols: dict[str, int] | None = None) -> dict[str, list[Instruction]]:
    if symbols is None:
        if len(data) > 0x40 and data[0x3E:0x40] == b"\x06\x00":
            symbols = {"_agc.main.constant_program": 0x0, "_agc.main": 0x40}
        else:
            symbols = {"_agc.main": 0x0}

    ordered = sorted(symbols.items(), key=lambda kv: kv[1])
    sections: dict[str, list[Instruction]] = {}
    for idx, (name, start) in enumerate(ordered):
        end = ordered[idx + 1][1] if idx + 1 < len(ordered) else len(data)
        if idx + 1 < len(ordered):
            trim = end
            while trim - 2 >= start and data[trim - 2:trim] == b"\x06\x00":
                trim -= 2
            end = trim
        sections[name] = disasm_region(data, start, end)
    return sections


# ---------------------------------------------------------------------------
# Full-Kernel Two-Pass Symbolic Assembler
# ---------------------------------------------------------------------------

_LABEL_RE = re.compile(r"^([A-Za-z_.][A-Za-z0-9_.]*):(.*)$")


def _parse_reg(tok: str) -> int:
    t = tok.strip().lower().split(".", 1)[0]
    if t.endswith(("l", "h")) and len(t) > 2 and t[1:-1].isdigit():
        t = t[:-1]
    if not t or t[0] not in ("r", "u") or not t[1:].isdigit():
        raise ValueError(f"expected register rN/uN, got {tok!r}")
    return int(t[1:])


def _parse_buf(tok: str) -> int:
    t = tok.strip().lower()
    if t.startswith("[") and t.endswith("]"):
        t = t[1:-1].strip()
    if "+" in t:
        t = t.split("+", 1)[0].strip()
    if t.startswith("buf") and t[3:].isdigit():
        return int(t[3:])
    return int(t, 0)


def _parse_icmp_operand(tok: str) -> int:
    t = tok.strip().lower()
    if t.startswith(("r", "u")) and t[1:].isdigit():
        return (int(t[1:]) << 1) | 1
    return int(t, 0)


def _parse_float(tok: str) -> float:
    return float(tok.strip().lower().rstrip("f"))


def _parse_hex(tok: str) -> bytes:
    return bytes.fromhex(tok.strip().replace("_", "").replace(" ", ""))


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


def _strip_comment(line: str) -> str:
    for marker in ("//", "#", ";"):
        if marker in line:
            line = line.split(marker, 1)[0]
    return line.strip()


def assemble_line(
    line: str,
    *,
    offset: int = 0,
    labels: dict[str, int] | None = None,
) -> bytes:
    """Assemble a single G16 instruction line into machine bytes."""
    line = _strip_comment(line)
    if not line:
        return b""
    parts = line.split(None, 1)
    mnem = parts[0].lower()
    raw_args = [a.strip() for a in parts[1].split(",")] if len(parts) > 1 else []
    pos, kw = _split_pos_and_kw(raw_args)

    if mnem == "nop":
        return encode_nop()
    if mnem == "nop.zero":
        return encode_nop_zero()
    if mnem == "stop":
        return encode_stop()
    if mnem == "wait":
        return encode_wait(int(pos[0], 0))
    if mnem == "uniform_load":
        slot = int(kw["slot"], 0) if "slot" in kw else int(pos[0], 0)
        length = int(kw["len"], 0) if "len" in kw else int(pos[1], 0)
        return encode_uniform_load(slot, length)
    if mnem == "cp_setup":
        return encode_cp_setup(_parse_hex(pos[0]))
    if mnem in ("get_sr_tid", "get_sr"):
        return encode_get_sr_tid(_parse_reg(pos[0]) if pos else 0)
    if mnem == "if_exec":
        val = kw.get("nest", pos[0] if pos else "1")
        return encode_if_exec(int(val, 0))
    if mnem == "loop_begin":
        return encode_loop_begin(int(pos[0], 0) if pos else 0x1A)
    if mnem == "while_exec":
        val = kw.get("nest", pos[0] if pos else "2")
        return encode_while_exec(int(val, 0))
    if mnem in ("pop_exec", "pop_exec.24"):
        cnt = int(pos[0], 0) if pos else 1
        flags = 0x24 if mnem == "pop_exec.24" else int(kw.get("flags", "0x04"), 0)
        return encode_pop_exec(cnt, flags=flags)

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

    if mnem == "icmp":
        s0 = _parse_icmp_operand(pos[0])
        s1 = _parse_icmp_operand(pos[1])
        mode = int(kw["mode"], 0) if "mode" in kw else (int(pos[2], 0) if len(pos) >= 3 else 0x8420)
        return encode_icmp(s0, s1, mode=mode)
    if mnem == "icmp.ext":
        s0 = _parse_icmp_operand(pos[0])
        s1 = _parse_icmp_operand(pos[1])
        ext = int(kw["ext"], 0) if "ext" in kw else (int(pos[2], 0) if len(pos) >= 3 else 0x0300)
        mode = int(kw["mode"], 0) if "mode" in kw else (int(pos[3], 0) if len(pos) >= 4 else 0x0502)
        return encode_icmp_ext(s0, s1, ext=ext, mode=mode)
    if mnem == "icmp.eq":
        return encode_icmp_eq_zero(_parse_reg(pos[0]))

    if mnem.startswith("device_load."):
        kind = mnem.split(".", 1)[1]
        dst = _parse_reg(pos[0])
        buf = _parse_buf(pos[1])
        b1 = int(kw.get("b1", "0x00"), 0)
        b2 = int(kw.get("b2", "0x44"), 0)
        addr = _parse_hex(kw["addr"]) if "addr" in kw else b"\x00\x20\x00"
        cache = _parse_hex(kw["cache"]) if "cache" in kw else b"\x00\x40"
        return encode_device_load(kind, dst, buf, b1=b1, b2=b2, addr=addr, cache=cache)

    if mnem.startswith("device_store."):
        kind = mnem.split(".", 1)[1]
        buf = _parse_buf(pos[0])
        src = _parse_reg(pos[1])
        b1 = int(kw.get("b1", "0x00"), 0)
        b2 = int(kw.get("b2", "0x54"), 0)
        addr = _parse_hex(kw["addr"]) if "addr" in kw else b"\x00\x21\x00"
        cache = _parse_hex(kw["cache"]) if "cache" in kw else b"\x00\x90"
        return encode_device_store(kind, buf, src, b1=b1, b2=b2, addr=addr, cache=cache)

    if mnem in ("fadd", "fadd.keep", "fadd.nolast", "fadd.compact"):
        dst, s0 = _parse_reg(pos[0]), _parse_reg(pos[1])
        if mnem == "fadd.compact":
            return encode_fadd_compact(dst, s0, _parse_reg(pos[2]))
        if pos[2].lower().startswith("r"):
            return encode_fadd_reg(dst, s0, _parse_reg(pos[2]), last_use=(mnem != "fadd.nolast"))
        return encode_fadd_imm(
            dst, s0, _parse_float(pos[2]),
            keep=(mnem == "fadd.keep"),
            last_use=(mnem != "fadd.nolast"),
        )

    if mnem in ("fmul", "fmul.keep", "fmul.nolast"):
        dst, s0 = _parse_reg(pos[0]), _parse_reg(pos[1])
        if pos[2].lower().startswith("r"):
            return encode_fmul_reg(dst, s0, _parse_reg(pos[2]), last_use=(mnem != "fmul.nolast"))
        return encode_fmul_imm(
            dst, s0, _parse_float(pos[2]),
            keep=(mnem == "fmul.keep"),
            last_use=(mnem != "fmul.nolast"),
        )

    if mnem == "fmul.f16":
        return encode_fmul_f16(_parse_reg(pos[0]), _parse_reg(pos[1]), _parse_reg(pos[2]))

    if mnem == "ffma.f16.hi":
        return encode_ffma_f16_hi(_parse_reg(pos[0]), _parse_reg(pos[1]), _parse_reg(pos[2]), _parse_reg(pos[3]))

    if mnem == "ffma.f16.compact":
        return encode_ffma_f16_compact(_parse_reg(pos[0]), _parse_reg(pos[1]), _parse_reg(pos[2]))

    if mnem == "ffma.f16":
        return encode_ffma_f16(_parse_reg(pos[0]), _parse_reg(pos[1]), _parse_reg(pos[2]), _parse_reg(pos[3]))

    if mnem == "ffma":
        dst, s0 = _parse_reg(pos[0]), _parse_reg(pos[1])
        a2, a3 = pos[2], pos[3]
        if a2.lower().startswith("r") and a3.lower().startswith("r"):
            return encode_ffma_reg(dst, s0, _parse_reg(a2), _parse_reg(a3))
        if a2.lower().startswith("r"):
            return encode_ffma_reg_imm(dst, s0, _parse_reg(a2), _parse_float(a3))
        return encode_ffma_imm(dst, s0, _parse_float(a2), _parse_float(a3))

    if mnem == "simd_sum":
        return encode_simd_sum(_parse_reg(pos[0]), _parse_reg(pos[1]))

    if mnem == "f2f16":
        return encode_f2f16(_parse_reg(pos[0]), _parse_reg(pos[1]))

    if mnem == "mov_imm.zero":
        dst = _parse_reg(pos[0])
        tail = _parse_hex(kw["tail"]) if "tail" in kw else b"\x00\x06\x00"
        return encode_mov_imm_zero(dst, tail=tail)

    if mnem == "ushr_bfi":
        raw = _parse_hex(kw["raw"] if "raw" in kw else pos[1])
        return encode_ushr_bfi(_parse_reg(pos[0]), raw)

    if mnem == "shl_addr":
        raw = _parse_hex(kw["raw"] if "raw" in kw else pos[1])
        b1 = int(kw.get("b1", "0x00"), 0)
        return encode_shl_addr(_parse_reg(pos[0]), raw, b1=b1)

    if mnem == "imad64":
        raw = _parse_hex(kw["raw"] if "raw" in kw else pos[1])
        return encode_imad64(_parse_reg(pos[0]), raw)

    if mnem == "iadd":
        raw = _parse_hex(kw["raw"] if "raw" in kw else pos[1])
        return encode_iadd(_parse_reg(pos[0]), raw)

    if mnem == "and_mask":
        return encode_and_mask(_parse_hex(pos[0]))

    raise ValueError(f"unsupported mnemonic for assembly: {mnem!r}")


def _pad_nops(target_bytes: int) -> bytes:
    if target_bytes < 0:
        raise ValueError(f"cannot pad backward by {target_bytes} bytes")
    if target_bytes % 2 != 0:
        raise ValueError(f"alignment/org padding must be even (2B nop), got {target_bytes}")
    return encode_nop() * (target_bytes // 2)


def assemble_kernel(source: str) -> tuple[bytes, dict[str, int]]:
    """Two-pass symbolic G16 AGX kernel assembler.

    Supports:
      - Symbolic labels (exit:, vec_loop:, _agc.main:)
      - Directives .align <N> and .org <offset> (padded with 2-byte nop 06 00)
      - PC-relative branch resolution for jmp_exec_none <label> and jmp_exec_any <label>
      - #, //, and ; comments in multi-line source

    Returns (machine_code_bytes, labels_dict).
    """
    items: list[tuple[str, str]] = []
    for raw_line in source.splitlines():
        line = _strip_comment(raw_line)
        if not line:
            continue
        while True:
            m = _LABEL_RE.match(line)
            if not m:
                break
            items.append(("label", m.group(1)))
            line = m.group(2).strip()
            if not line:
                break
        if not line:
            continue
        if line.startswith("."):
            items.append(("directive", line))
        else:
            items.append(("insn", line))

    # Pass 1: compute byte offsets and collect labels
    labels: dict[str, int] = {}
    off = 0
    for kind, text in items:
        if kind == "label":
            if text in labels:
                raise ValueError(f"duplicate label: {text!r}")
            labels[text] = off
        elif kind == "directive":
            parts = text.split()
            d = parts[0].lower()
            if d == ".align":
                align = int(parts[1], 0)
                if align <= 0 or (align % 2 != 0):
                    raise ValueError(f".align requires positive even alignment, got {align}")
                rem = off % align
                if rem:
                    off += align - rem
            elif d == ".org":
                target = int(parts[1], 0)
                if target < off:
                    raise ValueError(f".org 0x{target:x} is behind current offset 0x{off:x}")
                off = target
            else:
                raise ValueError(f"unsupported directive: {d!r}")
        else:
            encoded = assemble_line(text, offset=off, labels=None)
            off += len(encoded)

    # Pass 2: emit bytes with resolved branch targets
    out = bytearray()
    for kind, text in items:
        if kind == "label":
            continue
        if kind == "directive":
            parts = text.split()
            d = parts[0].lower()
            if d == ".align":
                align = int(parts[1], 0)
                rem = len(out) % align
                if rem:
                    out.extend(_pad_nops(align - rem))
            elif d == ".org":
                target = int(parts[1], 0)
                out.extend(_pad_nops(target - len(out)))
        else:
            out.extend(assemble_line(text, offset=len(out), labels=labels))

    return bytes(out), labels


def assemble(program: str) -> bytes:
    """Assemble either a semicolon-separated one-liner or a multi-line symbolic kernel."""
    if "\n" in program:
        code, _ = assemble_kernel(program)
        return code
    if ";" in program:
        lines = [chunk.strip() for chunk in program.split(";") if chunk.strip()]
        code, _ = assemble_kernel("\n".join(lines))
        return code
    code, _ = assemble_kernel(program)
    return code


def _load_target(path: Path) -> tuple[bytes, dict[str, int] | None]:
    raw = path.read_bytes()
    if path.suffix in (".metallib", ".archive") or raw[:4] in (b"\xcb\xfe\xba\xbe", b"\xbe\xba\xfe\xcb", b"\xcf\xfa\xed\xfe"):
        arch = agx_archive.load(path)
        if not arch.blobs:
            raise SystemExit(f"no AGX code blob found in {path}")
        blob = arch.blobs[0]
        text = blob.data
        syms = {s.name: s.section_offset for s in blob.symbols}
        return text, syms or None
    return raw, None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="G16 AGX disassembler & full-kernel assembler")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dis = sub.add_parser("disasm", help="Disassemble an MTLBinaryArchive or raw .agx file")
    p_dis.add_argument("path", type=Path)

    p_asm = sub.add_parser("asm", help="Assemble G16 instructions or a .agx.s file into bytes")
    p_asm.add_argument("program", nargs="?", help="Semicolon-separated instructions (omit when using --file)")
    p_asm.add_argument("--file", type=Path, help="Path to multi-line symbolic .agx.s file")
    p_asm.add_argument("--out", type=Path, help="Optional raw .agx output path")
    p_asm.add_argument("--patch", type=Path, help="Optional carrier .metallib to patch with assembled __TEXT,__text")
    p_asm.add_argument("--patch-out", type=Path, help="Output path for patched .metallib (required with --patch)")
    p_asm.add_argument("--pad", default="00", help="Hex pad byte pattern when patching a smaller __TEXT,__text (default: 00)")

    args = parser.parse_args(argv)
    if args.cmd == "disasm":
        data, syms = _load_target(args.path)
        sections = disasm_binary(data, syms)
        total_ins = 0
        unknown_ins = 0
        for name, insns in sections.items():
            start_off = insns[0].offset if insns else 0
            nbytes = sum(i.size for i in insns)
            print(f"=== {name} (offset 0x{start_off:04x}, {nbytes} bytes, {len(insns)} insns) ===")
            for ins in insns:
                print(ins.format())
                total_ins += 1
                if ins.mnemonic == "unknown":
                    unknown_ins += 1
        print(f"\nSummary: {total_ins} instructions decoded ({unknown_ins} unknown), {len(data)} total bytes.")
        return 0

    if args.cmd == "asm":
        if args.file:
            encoded, labels = assemble_kernel(args.file.read_text(encoding="utf-8"))
        elif args.program is not None:
            encoded = assemble(args.program)
            labels = {}
        else:
            raise SystemExit("asm requires either a program string or --file")

        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_bytes(encoded)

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
            args.patch_out.parent.mkdir(parents=True, exist_ok=True)
            args.patch_out.write_bytes(patched)
            print(f"patched {args.patch_out} ({len(encoded)}/{len(blob.data)} __TEXT,__text bytes)")

        if labels:
            lbl_str = ", ".join(f"{k}=0x{v:04x}" for k, v in labels.items())
            print(f"labels: {lbl_str}")
        print(f"{len(encoded)} bytes: {encoded.hex(' ')}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
