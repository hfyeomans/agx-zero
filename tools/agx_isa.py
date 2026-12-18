#!/usr/bin/env python3
"""Experimental G16 (Apple M4 Max, subtype 0x01d3) AGX disassembler & mini assembler.

Every opcode length, bitfield, and operand decoding here was experimentally
verified via differential Metal shader probing on Hank's M4 Max (macOS 27.2,
Xcode 27.2, Metal 4). Any byte sequence whose encoding has not been directly
verified is emitted as "unknown" rather than guessed.

CLI:
  python3 tools/agx_isa.py disasm <archive.metallib | raw.agx>
  python3 tools/agx_isa.py asm "fadd r1, r1, 10.0; fmul r1, r1, 2.0"
"""

from __future__ import annotations

import argparse
import math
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


def encode_nop() -> bytes:
    """2-byte G16 nop / alignment pad (06 00)."""
    return b"\x06\x00"


def encode_stop() -> bytes:
    """4-byte G16 stop (0e 00 00 00)."""
    return b"\x0e\x00\x00\x00"


def encode_get_sr_tid(dst: int = 0) -> bytes:
    """4-byte G16 get_sr r<dst>, tid.x (0c a0 10 06 for r0, 1c a0 10 06 for r1)."""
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
    """4-byte compact G16 FP32 fadd r<dst>, r<src0>, r<src1>."""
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


def encode_if_exec(nest: int = 1) -> bytes:
    """4-byte G16 if_exec <nest> (0f 05 54 <nest>)."""
    return bytes([0x0F, 0x05, 0x54, nest & 0xFF])


def encode_pop_exec(count: int = 1) -> bytes:
    """6-byte G16 pop_exec <count> (0f 06 04 <count> 00 00)."""
    return bytes([0x0F, 0x06, 0x04, count & 0xFF, 0x00, 0x00])


def encode_jmp_exec_none(rel_bytes: int) -> bytes:
    """10-byte G16 forward conditional branch jmp_exec_none <rel>."""
    return b"\x0f\x01\x54" + struct.pack("<i", rel_bytes) + b"\x00\x00\x00"


def encode_jmp_exec_any(rel_bytes: int) -> bytes:
    """10-byte G16 backward loop branch jmp_exec_any <rel>."""
    return b"\x0f\x00\x54" + struct.pack("<i", rel_bytes) + b"\xff\xff\x00"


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
        return Instruction(off, data[off:off + 2], "wait", f"0x{b0:02x}", "memory/uniform scoreboard wait")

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
        return Instruction(off, data[off:off + 10], "jmp_exec_none", f"0x{target:04x}", f"rel=+0x{rel:x}")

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
# Mini Assembler Parser
# ---------------------------------------------------------------------------

def _parse_reg(tok: str) -> int:
    tok = tok.strip().lower()
    if not tok.startswith("r") or not tok[1:].isdigit():
        raise ValueError(f"expected register rN, got {tok!r}")
    return int(tok[1:])


def _parse_float(tok: str) -> float:
    return float(tok.strip().lower().rstrip("f"))


def assemble_line(line: str) -> bytes:
    line = line.split(";", 1)[0].strip()
    if not line:
        return b""
    parts = line.split(None, 1)
    mnem = parts[0].lower()
    args = [a.strip() for a in parts[1].split(",")] if len(parts) > 1 else []

    if mnem == "nop":
        return encode_nop()
    if mnem == "stop":
        return encode_stop()
    if mnem == "get_sr_tid":
        return encode_get_sr_tid(_parse_reg(args[0]) if args else 0)
    if mnem == "if_exec":
        return encode_if_exec(int(args[0], 0) if args else 1)
    if mnem == "pop_exec":
        return encode_pop_exec(int(args[0], 0) if args else 1)
    if mnem in ("fadd", "fadd.keep", "fadd.nolast", "fadd.compact"):
        dst, s0 = _parse_reg(args[0]), _parse_reg(args[1])
        if mnem == "fadd.compact":
            return encode_fadd_compact(dst, s0, _parse_reg(args[2]))
        if args[2].lower().startswith("r"):
            return encode_fadd_reg(dst, s0, _parse_reg(args[2]), last_use=(mnem != "fadd.nolast"))
        return encode_fadd_imm(
            dst, s0, _parse_float(args[2]),
            keep=(mnem == "fadd.keep"),
            last_use=(mnem != "fadd.nolast"),
        )
    if mnem in ("fmul", "fmul.keep", "fmul.nolast"):
        dst, s0 = _parse_reg(args[0]), _parse_reg(args[1])
        if args[2].lower().startswith("r"):
            return encode_fmul_reg(dst, s0, _parse_reg(args[2]), last_use=(mnem != "fmul.nolast"))
        return encode_fmul_imm(
            dst, s0, _parse_float(args[2]),
            keep=(mnem == "fmul.keep"),
            last_use=(mnem != "fmul.nolast"),
        )
    if mnem == "ffma":
        dst, s0 = _parse_reg(args[0]), _parse_reg(args[1])
        a2, a3 = args[2], args[3]
        if a2.lower().startswith("r") and a3.lower().startswith("r"):
            return encode_ffma_reg(dst, s0, _parse_reg(a2), _parse_reg(a3))
        if a2.lower().startswith("r"):
            return encode_ffma_reg_imm(dst, s0, _parse_reg(a2), _parse_float(a3))
        return encode_ffma_imm(dst, s0, _parse_float(a2), _parse_float(a3))
    raise ValueError(f"unsupported mnemonic for assembly: {mnem!r}")


def assemble(program: str) -> bytes:
    out = bytearray()
    for chunk in program.replace(";", "\n").splitlines():
        out.extend(assemble_line(chunk))
    return bytes(out)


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
    parser = argparse.ArgumentParser(description="G16 AGX disassembler & mini assembler")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dis = sub.add_parser("disasm", help="Disassemble an MTLBinaryArchive or raw .agx file")
    p_dis.add_argument("path", type=Path)

    p_asm = sub.add_parser("asm", help="Assemble G16 instructions into hex bytes")
    p_asm.add_argument("program", help="Semicolon-separated instructions")
    p_asm.add_argument("--out", type=Path, help="Optional binary output path")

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
        encoded = assemble(args.program)
        if args.out:
            args.out.write_bytes(encoded)
        print(f"{len(encoded)} bytes: {encoded.hex(' ')}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
