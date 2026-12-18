#!/usr/bin/env python3
"""Synthetic nested-archive tests for tools/agx_archive.py.

Fixtures are hand-built fat and thin Mach-Os. A thin 64-bit image with one
section and a symbol table places __TEXT,__text at file offset 208:

    mach_header_64  32
    LC_SEGMENT_64   72
    section_64      80
    LC_SYMTAB       24
    --------------------
    208, already a multiple of 16

A 32-bit image with the same shape places it at 176. Those two literals are
the check that section.offset is used as a file position and that
segment.fileoff is not added to it.
"""

from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import agx_archive as agx  # noqa: E402

CPU_APPLEGPU = 0x01000013
CPU_AIR64 = 0x01000017
TEXT_OFF_64 = 208
TEXT_OFF_32 = 176


def align(value: int, boundary: int) -> int:
    return (value + boundary - 1) & ~(boundary - 1)


def name16(text: str) -> bytes:
    raw = text.encode("ascii")
    if len(raw) > 16:
        raise ValueError(text)
    return raw + b"\0" * (16 - len(raw))


def string_table(names: list[str]) -> tuple[bytes, list[int]]:
    buf = bytearray(b"\0")
    indexes: list[int] = []
    for name in names:
        indexes.append(len(buf))
        buf += name.encode("ascii") + b"\0"
    return bytes(buf), indexes


@dataclass
class SecSpec:
    seg: str
    sect: str
    payload: bytes
    addr: int
    flags: int = 0


@dataclass
class BuiltImage:
    data: bytes
    section_offsets: dict[tuple[str, str], int]


def build_macho(
    sections: list[SecSpec],
    symbols: list[tuple[str, int, int]],
    *,
    bits: int = 64,
    endian: str = "<",
    cputype: int = CPU_APPLEGPU,
    cpusubtype: int = 0,
    filetype: int = 0x1,
    segment_fileoff: int = 0,
    symtab_first: bool = False,
) -> BuiltImage:
    """Build one thin Mach-O. ``symbols`` is (name, n_sect, offset-in-section)."""
    if bits not in (32, 64):
        raise ValueError(bits)
    is64 = bits == 64
    header_size = 32 if is64 else 28
    seg_size = 72 if is64 else 56
    sect_size = 80 if is64 else 68
    nlist_size = 16 if is64 else 12
    nsects = len(sections)
    sizeofcmds = seg_size + sect_size * nsects + 24
    cursor = align(header_size + sizeofcmds, 16)
    offsets: dict[tuple[str, str], int] = {}
    for spec in sections:
        offsets[(spec.seg, spec.sect)] = cursor
        cursor += len(spec.payload)
    symoff = align(cursor, 8)
    names = [sym[0] for sym in symbols]
    strings, strx = string_table(names) if names else (b"\0", [])
    stroff = symoff + len(symbols) * nlist_size
    total = stroff + len(strings)

    def p(fmt: str, *values: int) -> bytes:
        return struct.pack(endian + fmt, *values)

    buf = bytearray()
    magic = 0xFEEDFACF if is64 else 0xFEEDFACE
    if is64:
        buf += p("IIIIIIII", magic, cputype, cpusubtype, filetype, 2, sizeofcmds, 0, 0)
    else:
        buf += p("IIIIIII", magic, cputype, cpusubtype, filetype, 2, sizeofcmds, 0)
    assert len(buf) == header_size

    seg_cmd = 0x19 if is64 else 0x1
    seg_cmdsize = seg_size + sect_size * nsects
    segment = bytearray()
    segment += p("II", seg_cmd, seg_cmdsize)
    segment += name16("__TEXT")
    if is64:
        segment += p("QQQQ", 0, total, segment_fileoff, total)
        segment += p("IIII", 7, 5, nsects, 0)
    else:
        segment += p("IIII", 0, total, segment_fileoff, total)
        segment += p("IIII", 7, 5, nsects, 0)
    for spec in sections:
        section_start = len(segment)
        segment += name16(spec.sect)
        segment += name16(spec.seg)
        off = offsets[(spec.seg, spec.sect)]
        if is64:
            segment += p("QQ", spec.addr, len(spec.payload))
            segment += p("IIIIIIII", off, 4, 0, 0, spec.flags, 0, 0, 0)
        else:
            segment += p("II", spec.addr, len(spec.payload))
            # offset, align, reloff, nreloc, flags, reserved1, reserved2
            segment += p("IIIIIII", off, 4, 0, 0, spec.flags, 0, 0)
        assert len(segment) - section_start == sect_size
    assert len(segment) == seg_cmdsize
    symtab = p("IIIIII", 0x2, 24, symoff, len(symbols), stroff, len(strings))
    # Command order is not significant. Putting LC_SYMTAB first must still
    # resolve n_sect after the segment has been read.
    buf += symtab + segment if symtab_first else segment + symtab
    assert len(buf) == header_size + sizeofcmds

    if len(buf) < offsets[next(iter(offsets))]:
        buf += b"\0" * (offsets[next(iter(offsets))] - len(buf))
    for spec in sections:
        off = offsets[(spec.seg, spec.sect)]
        assert len(buf) == off
        buf += spec.payload
    if len(buf) < symoff:
        buf += b"\0" * (symoff - len(buf))
    for index, (name, nsect, sym_off) in enumerate(symbols):
        spec = sections[nsect - 1]
        value = spec.addr + sym_off
        buf += p("I", strx[index])
        buf += p("BBH", 0x0F, nsect, 0)
        buf += p("Q" if is64 else "I", value)
    assert len(buf) == stroff
    buf += strings
    assert len(buf) == total
    return BuiltImage(bytes(buf), offsets)


def build_fat(
    slices: list[tuple[int, int, bytes]],
    *,
    magic: int = 0xCBFEBABE,
    endian: str = ">",
    fat64: bool = False,
) -> tuple[bytes, list[int]]:
    n = len(slices)
    arch_size = 32 if fat64 else 20
    header_len = 8 + n * arch_size
    blob = bytearray(b"\0" * align(header_len, 64))
    starts: list[int] = []
    for cputype, subtype, payload in slices:
        start = align(len(blob), 64)
        if start > len(blob):
            blob += b"\0" * (start - len(blob))
        starts.append(len(blob))
        blob += payload
    struct.pack_into(endian + "II", blob, 0, magic, n)
    off = 8
    for (cputype, subtype, payload), start in zip(slices, starts):
        if fat64:
            struct.pack_into(
                endian + "IIQQII", blob, off, cputype, subtype, start, len(payload), 6, 0
            )
            off += 32
        else:
            struct.pack_into(
                endian + "IIIII", blob, off, cputype, subtype, start, len(payload), 6
            )
            off += 20
    return bytes(blob), starts


@dataclass
class Nested:
    data: bytes
    code: bytes
    gpu_slice: int
    preamble: int


def nested_archive(
    code: bytes,
    *,
    symbols: list[tuple[str, int, int]] | None = None,
    magic: int = 0xCBFEBABE,
    fat_endian: str = ">",
    fat64: bool = False,
    inner_endian: str = "<",
    outer_endian: str = "<",
    inner_bits: int = 64,
    preamble: bytes = b"",
    segment_fileoff: int = 0,
    outer_subtype: int = 0x21,
    inner_subtype: int = 0x2,
    include_air: bool = True,
    extra_inner: bytes | None = None,
) -> Nested:
    if symbols is None:
        symbols = [("_agc.main.constant_program", 1, 0), ("_agc.main", 1, 8)]
    inner = build_macho(
        [SecSpec("__TEXT", "__text", code, 0x1000, 0x80000400)],
        symbols,
        bits=inner_bits,
        endian=inner_endian,
        cputype=CPU_APPLEGPU,
        cpusubtype=inner_subtype,
        filetype=0x1,
        segment_fileoff=segment_fileoff,
    )
    payload = preamble + inner.data
    if extra_inner is not None:
        payload += extra_inner
    outer = build_macho(
        [SecSpec("__TEXT", "__compute", payload, 0)],
        [],
        endian=outer_endian,
        cputype=CPU_APPLEGPU,
        cpusubtype=outer_subtype,
        filetype=0xD,
    )
    slices: list[tuple[int, int, bytes]] = []
    if include_air:
        air = build_macho(
            [SecSpec("__TEXT", "__const", b"\x11\x22\x33\x44", 0)],
            [],
            cputype=CPU_AIR64,
            cpusubtype=0,
            filetype=0x1,
        )
        slices.append((CPU_AIR64, 0, air.data))
    slices.append((CPU_APPLEGPU, outer_subtype, outer.data))
    data, starts = build_fat(slices, magic=magic, endian=fat_endian, fat64=fat64)
    return Nested(data=data, code=code, gpu_slice=len(slices) - 1, preamble=len(preamble))


class ArchiveTests(unittest.TestCase):
    def test_thin_le64_text_sits_at_208_and_ignores_segment_fileoff(self) -> None:
        code = bytes(range(32))
        image = build_macho(
            [SecSpec("__TEXT", "__text", code, 0x1000, 0x80000400)],
            [("_agc.main.constant_program", 1, 0), ("_agc.main", 1, 8)],
            segment_fileoff=0x40,
        )
        self.assertEqual(image.section_offsets[("__TEXT", "__text")], TEXT_OFF_64)
        arch = agx.parse(image.data)
        blob = arch.select_code(symbol="_agc.main", index=0)
        self.assertEqual(blob.file_offset, TEXT_OFF_64)
        self.assertEqual(blob.data, code)
        main = next(sym for sym in blob.symbols if sym.name == "_agc.main")
        self.assertEqual(main.section_offset, 8)
        self.assertEqual(main.n_value, 0x1000 + 8)
        prolog = next(sym for sym in blob.symbols if sym.name == "_agc.main.constant_program")
        self.assertEqual(prolog.section_offset, 0)

    def test_thin_be64_and_le32_keep_code_bytes(self) -> None:
        code = bytes(range(32))
        be = build_macho(
            [SecSpec("__TEXT", "__text", code, 0x1000)],
            [("_agc.main", 1, 8)],
            endian=">",
        )
        self.assertEqual(be.data[:4], bytes.fromhex("feedfacf"))
        arch = agx.parse(be.data)
        blob = arch.select_code(symbol="_agc.main", index=0)
        self.assertEqual(blob.file_offset, TEXT_OFF_64)
        self.assertEqual(blob.data, code)
        self.assertEqual(arch.slices[0].image.endian, ">")

        le32 = build_macho(
            [SecSpec("__TEXT", "__text", code, 0x1000)],
            [("_agc.main", 1, 8)],
            bits=32,
        )
        self.assertEqual(le32.section_offsets[("__TEXT", "__text")], TEXT_OFF_32)
        self.assertEqual(le32.data[:4], bytes.fromhex("cefaedfe"))
        blob32 = agx.parse(le32.data).select_code(symbol="_agc.main", index=0)
        self.assertEqual(blob32.file_offset, TEXT_OFF_32)
        self.assertEqual(blob32.data, code)

    def test_nested_metal_fat_picks_applegpu_not_the_air_slice(self) -> None:
        code = bytes(range(32))
        built = nested_archive(code)
        self.assertEqual(built.data[:4], bytes.fromhex("cbfebabe"))
        arch = agx.parse(built.data)
        self.assertEqual(arch.kind, "fat")
        self.assertEqual(arch.fat_magic, 0xCBFEBABE)
        self.assertEqual(arch.fat_endian, ">")
        self.assertFalse(arch.fat64)
        self.assertEqual(len(arch.slices), 2)
        self.assertEqual(arch.slices[0].cputype, CPU_AIR64)
        self.assertEqual(arch.slices[1].cputype, CPU_APPLEGPU)
        self.assertEqual(arch.slices[1].cpusubtype, 0x21)
        self.assertEqual(len(arch.blobs), 1)
        blob = arch.select_code(symbol="_agc.main", index=0)
        self.assertEqual(blob.data, code)

        gpu = arch.slices[1]
        assert gpu.image is not None
        compute = next(sec for sec in gpu.image.sections if sec.sectname == "__compute")
        self.assertEqual(len(compute.embedded), 1)
        inner = compute.embedded[0]
        text = next(sec for sec in inner.sections if sec.sectname == "__text")
        self.assertEqual(text.offset, TEXT_OFF_64)
        self.assertEqual(blob.file_offset, gpu.offset + compute.offset + text.offset)
        self.assertEqual(blob.file_offset, text.file_offset)
        self.assertEqual(inner.filetype, 0x1)
        self.assertEqual(gpu.image.filetype, 0xD)

        text_out = agx.format_archive(arch, "probe.metallib")
        for needle in (
            "Metal fat Mach-O",
            "0x01000013 applegpu",
            "0x00000021",
            "__TEXT,__compute",
            "__TEXT,__text",
            "_agc.main",
            "section_off=0x8",
            "MH_GPU_EXECUTE",
            "MH_OBJECT",
            "air64",
            "cpusubtype is raw",
        ):
            self.assertIn(needle, text_out)

    def test_preamble_before_inner_macho_is_skipped(self) -> None:
        code = bytes(range(32))
        preamble = b"\x00" * 8
        built = nested_archive(code, preamble=preamble)
        arch = agx.parse(built.data)
        gpu = arch.slices[built.gpu_slice]
        assert gpu.image is not None
        compute = next(sec for sec in gpu.image.sections if sec.sectname == "__compute")
        inner = compute.embedded[0]
        self.assertEqual(inner.base, compute.file_offset + len(preamble))
        blob = arch.select_code(symbol="_agc.main", index=0)
        self.assertEqual(blob.data, code)
        self.assertEqual(blob.file_offset, inner.base + TEXT_OFF_64)

    def test_inner_big_endian_and_inner_32bit(self) -> None:
        code = bytes([0x10, 0x20, 0x30, 0x40]) + bytes(range(28))
        be = nested_archive(code, inner_endian=">")
        arch = agx.parse(be.data)
        gpu = arch.slices[be.gpu_slice]
        assert gpu.image is not None
        inner = next(sec for sec in gpu.image.sections if sec.sectname == "__compute").embedded[0]
        self.assertEqual(be.data[inner.base : inner.base + 4], bytes.fromhex("feedfacf"))
        self.assertEqual(arch.select_code(symbol="_agc.main", index=0).data, code)

        narrow = nested_archive(code, inner_bits=32)
        arch32 = agx.parse(narrow.data)
        gpu32 = arch32.slices[narrow.gpu_slice]
        assert gpu32.image is not None
        inner32 = next(
            sec for sec in gpu32.image.sections if sec.sectname == "__compute"
        ).embedded[0]
        self.assertEqual(narrow.data[inner32.base : inner32.base + 4], bytes.fromhex("cefaedfe"))
        text = next(sec for sec in inner32.sections if sec.sectname == "__text")
        self.assertEqual(text.offset, TEXT_OFF_32)
        self.assertEqual(arch32.select_code(symbol="_agc.main", index=0).data, code)

    def test_fat_magic_and_endian_matrix(self) -> None:
        code = bytes(range(32))
        cases = [
            (0xCBFEBABE, ">", False, "cbfebabe", "Metal fat Mach-O"),
            (0xCBFEBABE, "<", False, "bebafecb", "Metal fat Mach-O"),
            (0xCAFEBABE, ">", False, "cafebabe", "fat Mach-O"),
            (0xCAFEBABE, "<", False, "bebafeca", "fat Mach-O"),
            (0xCAFEBABF, ">", True, "cafebabf", "64-bit fat_arch"),
            (0xCAFEBABF, "<", True, "bfbafeca", "64-bit fat_arch"),
        ]
        for magic, endian, fat64, disk, label in cases:
            with self.subTest(disk=disk):
                built = nested_archive(code, magic=magic, fat_endian=endian, fat64=fat64)
                self.assertEqual(built.data[:4].hex(), disk)
                arch = agx.parse(built.data)
                self.assertEqual(arch.fat64, fat64)
                self.assertEqual(arch.fat_endian, endian)
                self.assertEqual(arch.select_code(symbol="_agc.main", index=0).data, code)
                rendered = agx.format_archive(arch)
                self.assertIn(label, rendered)
                self.assertIn("yes" if fat64 else "no", rendered.split("fat64:", 1)[1][:8])

    def test_two_embedded_images_are_indexed_independently(self) -> None:
        first = bytes(range(32))
        second = bytes(range(32, 64))
        other = build_macho(
            [SecSpec("__TEXT", "__text", second, 0x1000, 0x80000400)],
            [("_agc.main.constant_program", 1, 0), ("_agc.main", 1, 8)],
        )
        # The first inner image is not a multiple of 4. Place the second
        # Mach-O on a 64-byte boundary so the scanner cannot step over it.
        first_image = build_macho(
            [SecSpec("__TEXT", "__text", first, 0x1000, 0x80000400)],
            [("_agc.main.constant_program", 1, 0), ("_agc.main", 1, 8)],
        )
        gap = align(len(first_image.data), 64) - len(first_image.data)
        if gap == 0:
            gap = 64
        built = nested_archive(first, extra_inner=b"\0" * gap + other.data)
        arch = agx.parse(built.data)
        self.assertEqual(len(arch.blobs), 2)
        self.assertEqual(arch.select_code(symbol="_agc.main", index=0).data, first)
        self.assertEqual(arch.select_code(symbol="_agc.main", index=1).data, second)
        blob = arch.select_code(symbol="_agc.main", index=1)
        replacement = bytes([0xAB]) * len(blob.data)
        updated = agx.splice_patch(blob, arch, replacement)
        again = agx.parse(updated)
        self.assertEqual(again.select_code(symbol="_agc.main", index=0).data, first)
        self.assertEqual(again.select_code(symbol="_agc.main", index=1).data, replacement)
        for index, (old, new) in enumerate(zip(arch.data, updated)):
            if blob.file_offset <= index < blob.file_offset + len(blob.data):
                continue
            self.assertEqual(old, new)

    def test_symbol_must_match_exactly_and_reports_what_exists(self) -> None:
        code = bytes(range(32))
        built = nested_archive(
            code, symbols=[("_agc.main.constant_program", 1, 0)]
        )
        arch = agx.parse(built.data)
        with self.assertRaises(agx.ArchiveError) as caught:
            arch.select_code(symbol="_agc.main", index=0)
        self.assertIn("_agc.main.constant_program", str(caught.exception))
        blob = arch.select_code(symbol=None, index=0)
        self.assertEqual(blob.data, code)

    def test_second_section_symbol_uses_n_sect(self) -> None:
        code = bytes(range(32))
        image = build_macho(
            [
                SecSpec("__TEXT", "__const", b"\x01\x02\x03\x04", 0x2000),
                SecSpec("__TEXT", "__text", code, 0x1000, 0x80000400),
            ],
            [("_agc.main", 2, 8)],
        )
        arch = agx.parse(image.data)
        blob = arch.select_code(symbol="_agc.main", index=0)
        self.assertEqual(blob.data, code)
        self.assertEqual(blob.symbols[0].n_sect, 2)
        self.assertEqual(blob.symbols[0].section_offset, 8)
        self.assertEqual(
            blob.file_offset,
            image.section_offsets[("__TEXT", "__text")],
        )

    def test_air_only_archive_has_no_agx_text(self) -> None:
        air = build_macho(
            [SecSpec("__TEXT", "__const", b"\x00\x00\x00\x00", 0)],
            [],
            cputype=CPU_AIR64,
        )
        data, _starts = build_fat([(CPU_AIR64, 0, air.data)])
        arch = agx.parse(data)
        self.assertEqual(arch.blobs, [])
        with self.assertRaises(agx.ArchiveError) as caught:
            arch.select_code(symbol="_agc.main", index=0)
        self.assertIn("__TEXT,__text", str(caught.exception))

    def test_round_trip_patch_is_identical_and_short_pad_stays_in_place(self) -> None:
        code = bytes(range(32))
        arch = agx.parse(nested_archive(code).data)
        blob = arch.select_code(symbol="_agc.main", index=0)
        self.assertEqual(agx.splice_patch(blob, arch, blob.data), arch.data)
        short = code[:10]
        fitted = agx.fit_code(short, len(code), b"\x00")
        self.assertEqual(fitted[:10], short)
        self.assertEqual(fitted[10:], b"\x00" * (len(code) - 10))
        self.assertEqual(len(fitted), len(code))
        updated = agx.splice_patch(blob, arch, fitted)
        self.assertEqual(len(updated), len(arch.data))
        again = agx.parse(updated)
        self.assertEqual(again.select_code(symbol="_agc.main", index=0).data, fitted)
        trap = agx.fit_code(b"\x11\x22", 6, bytes.fromhex("0008"))
        self.assertEqual(trap, bytes.fromhex("112200080008"))

    def test_oversized_patch_and_offset_bounds(self) -> None:
        code = bytes(range(32))
        with self.assertRaises(agx.ArchiveError) as caught:
            agx.fit_code(code + b"\xff", len(code), b"\x00")
        self.assertIn("refusing", str(caught.exception))
        self.assertIn("load-command", str(caught.exception))
        arch = agx.parse(nested_archive(code).data)
        blob = arch.select_code(symbol="_agc.main", index=0)
        frag = bytes.fromhex("aabb")
        patched = bytearray(blob.data)
        patched[4:6] = frag
        updated = agx.splice_patch(blob, arch, bytes(patched))
        self.assertEqual(agx.parse(updated).select_code(symbol="_agc.main", index=0).data[4:6], frag)
        self.assertEqual(agx.parse_hex_bytes("aa bb"), b"\xaa\xbb")
        self.assertEqual(agx.parse_hex_bytes("aabb"), b"\xaa\xbb")
        self.assertEqual(agx.parse_hex_bytes("0xaa,0xbb"), b"\xaa\xbb")
        with self.assertRaises(agx.ArchiveError):
            agx.parse_hex_bytes("abc")

    def test_diff_reports_bytes_and_identical_streams(self) -> None:
        left_code = bytes(range(32))
        right_code = bytearray(left_code)
        right_code[4] = 0xAB
        left = agx.parse(nested_archive(left_code).data).select_code(symbol="_agc.main", index=0)
        right = agx.parse(nested_archive(bytes(right_code)).data).select_code(
            symbol="_agc.main", index=0
        )
        text = agx.format_diff(left, right, max_lines=128)
        self.assertIn("00000004  04 -> ab", text)
        self.assertIn("1 byte(s) differ", text)
        same = agx.format_diff(left, left, max_lines=128)
        self.assertIn("identical __TEXT,__text (32 bytes)", same)
        noisy = agx.format_diff(left, right, max_lines=0)
        self.assertIn("00000004", noisy)

    def test_diff_hides_lines_past_the_cap(self) -> None:
        left = agx.parse(nested_archive(bytes(range(32))).data).select_code(
            symbol="_agc.main", index=0
        )
        right_code = bytes(b ^ 0xFF for b in range(32))
        right = agx.parse(nested_archive(right_code).data).select_code(
            symbol="_agc.main", index=0
        )
        text = agx.format_diff(left, right, max_lines=2)
        self.assertIn("30 more differing byte(s) not shown", text)

    def test_hexdump_annotates_16_32_and_64_bit_words(self) -> None:
        text = agx.format_hexdump(bytes.fromhex("08001e0000000000"))
        self.assertIn("00000000", text)
        self.assertIn("u16 0008 001e 0000 0000", text)
        self.assertIn("u32 001e0008 00000000", text)
        self.assertIn("u64 00000000001e0008", text)
        self.assertEqual(agx.format_hexdump(b""), "(empty)\n")

    def test_malformed_headers_are_refused(self) -> None:
        with self.assertRaises(agx.ArchiveError) as caught:
            agx.parse(b"")
        self.assertIn("truncated", str(caught.exception))
        with self.assertRaises(agx.ArchiveError):
            agx.parse(b"\x00\x01\x02\x03\x04\x05\x06\x07")

        short_fat = struct.pack(">II", 0xCBFEBABE, 1)
        with self.assertRaises(agx.ArchiveError) as caught:
            agx.parse(short_fat)
        self.assertIn("truncated", str(caught.exception))

        huge = struct.pack(">II", 0xCBFEBABE, 1000)
        with self.assertRaises(agx.ArchiveError) as caught:
            agx.parse(huge)
        self.assertIn("nfat_arch", str(caught.exception))

        buf = bytearray(64)
        struct.pack_into("<IIIIII", buf, 0, 0xFEEDFACF, CPU_APPLEGPU, 0, 1, 1, 8)
        struct.pack_into("<II", buf, 32, 0x19, 0)
        with self.assertRaises(agx.ArchiveError) as caught:
            agx.parse(bytes(buf))
        self.assertIn("cmdsize", str(caught.exception))

    def test_symtab_before_segment_still_selects_agc_main(self) -> None:
        code = bytes(range(32))
        image = build_macho(
            [SecSpec("__TEXT", "__text", code, 0x1000, 0x80000400)],
            [("_agc.main.constant_program", 1, 0), ("_agc.main", 1, 8)],
            symtab_first=True,
        )
        # LC_SYMTAB is 24 bytes and now sits where the segment used to start.
        self.assertEqual(struct.unpack_from("<I", image.data, 32)[0], 0x2)
        arch = agx.parse(image.data)
        blob = arch.select_code(symbol="_agc.main", index=0)
        self.assertEqual(blob.data, code)
        self.assertEqual(blob.file_offset, TEXT_OFF_64)
        main = next(sym for sym in blob.symbols if sym.name == "_agc.main")
        self.assertEqual(main.section_offset, 8)

    def test_image_budget_stops_a_runaway_walk(self) -> None:
        code = bytes(range(32))
        built = nested_archive(code)
        with self.assertRaises(agx.ImageBudgetExceeded) as caught:
            agx.parse(built.data, max_images=2)
        self.assertIn("Mach-O images", str(caught.exception))
        self.assertEqual(
            agx.parse(built.data, max_images=8).select_code(symbol="_agc.main", index=0).data,
            code,
        )
        # A preamble puts the inner image at a non-zero section offset. The
        # scanner must not treat the budget error as a malformed candidate.
        padded = nested_archive(code, preamble=b"\x00" * 8)
        with self.assertRaises(agx.ImageBudgetExceeded):
            agx.parse(padded.data, max_images=2)

    def test_extract_refuses_to_replace_its_input(self) -> None:
        built = nested_archive(bytes(range(32)))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "probe.metallib"
            src.write_bytes(built.data)
            refused = _cli("extract", str(src), "-o", str(src))
            self.assertEqual(refused.returncode, 2)
            self.assertIn("refusing to extract", refused.stderr)
            self.assertEqual(src.read_bytes(), built.data)

    def test_subtype_capability_byte_is_shown_raw(self) -> None:
        self.assertIn("low24=0x000021", agx.subtype_label(0x80000021))
        self.assertEqual(agx.subtype_label(0x21), "0x00000021")

    def test_cli_inspect_extract_diff_and_patch(self) -> None:
        code = bytes(range(32))
        built = nested_archive(code)
        other = bytearray(code)
        other[7] = 0x7F
        changed = nested_archive(bytes(other))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "probe.metallib"
            src.write_bytes(built.data)
            alt = root / "other.metallib"
            alt.write_bytes(changed.data)
            inspect = _cli("inspect", str(src))
            self.assertEqual(inspect.returncode, 0, inspect.stderr)
            self.assertIn("_agc.main", inspect.stdout)
            self.assertIn("0x01000013", inspect.stdout)
            extracted = root / "code.bin"
            extract = _cli(
                "extract", str(src), "-o", str(extracted), "--hexdump"
            )
            self.assertEqual(extract.returncode, 0, extract.stderr)
            self.assertEqual(extracted.read_bytes(), code)
            self.assertIn("u16", extract.stdout)
            self.assertIn("u64", extract.stdout)

            diff = _cli("diff", str(src), str(alt))
            self.assertEqual(diff.returncode, 0, diff.stderr)
            self.assertIn("00000007  07 -> 7f", diff.stdout)

            same = _cli("diff", str(src), str(src))
            self.assertIn("identical", same.stdout)

            roundtrip = root / "round.metallib"
            patched = _cli("patch", str(src), "--code", str(extracted), "-o", str(roundtrip))
            self.assertEqual(patched.returncode, 0, patched.stderr)
            self.assertEqual(roundtrip.read_bytes(), built.data)

            short = root / "short.bin"
            short.write_bytes(code[:6])
            padded = root / "padded.metallib"
            pad = _cli(
                "patch",
                str(src),
                "--code",
                str(short),
                "--pad",
                "0008",
                "-o",
                str(padded),
            )
            self.assertEqual(pad.returncode, 0, pad.stderr)
            padded_arch = agx.parse(padded.read_bytes())
            got = padded_arch.select_code(symbol="_agc.main", index=0).data
            self.assertEqual(got[:6], code[:6])
            self.assertEqual(got[6:], bytes.fromhex("0008") * ((32 - 6) // 2))
            self.assertEqual(len(padded.read_bytes()), len(built.data))

            surgical = root / "surgical.metallib"
            one = _cli(
                "patch",
                str(src),
                "--offset",
                "0x4",
                "--hex",
                "aa bb",
                "-o",
                str(surgical),
            )
            self.assertEqual(one.returncode, 0, one.stderr)
            got = agx.parse(surgical.read_bytes()).select_code(symbol="_agc.main", index=0).data
            self.assertEqual(got[4:6], b"\xaa\xbb")
            self.assertEqual(got[:4], code[:4])
            self.assertEqual(got[6:], code[6:])

            big = root / "big.bin"
            big.write_bytes(code + b"\xff")
            refused = _cli("patch", str(src), "--code", str(big), "-o", str(root / "nope.metallib"))
            self.assertEqual(refused.returncode, 2)
            self.assertIn("refusing", refused.stderr)

            past = _cli(
                "patch",
                str(src),
                "--offset",
                "0x1f",
                "--hex",
                "01 02",
                "-o",
                str(root / "past.metallib"),
            )
            self.assertEqual(past.returncode, 2)
            self.assertIn("exceeds", past.stderr)

            both = _cli(
                "patch",
                str(src),
                "--code",
                str(extracted),
                "--offset",
                "0",
                "--hex",
                "00",
                "-o",
                str(root / "both.metallib"),
            )
            self.assertEqual(both.returncode, 2)

            missing = _cli("inspect", str(root / "missing.metallib"))
            self.assertEqual(missing.returncode, 2)

    def test_repo_shaders_benchmarks_and_script_stay_wired(self) -> None:
        metal = (ROOT / "Shaders" / "kernels.metal").read_text(encoding="utf-8")
        swift = "\n".join(
            path.read_text(encoding="utf-8")
            for path in (ROOT / "Sources" / "agx-bench").glob("*.swift")
        )
        mlx = (ROOT / "benchmarks" / "mlx_baseline.py").read_text(encoding="utf-8")
        script = (ROOT / "scripts" / "run_phase0.sh").read_text(encoding="utf-8")
        for name in (
            "probe_noop",
            "probe_add_const",
            "vec_add",
            "fma_throughput",
            "mem_copy",
            "gemv_fp16",
        ):
            self.assertIn(f"kernel void {name}", metal)
            self.assertIn(name, swift)
        for token in ("1.25f", "0.125f", "0.0009765625f"):
            self.assertIn(token, metal)
            self.assertIn(token, mlx)
        self.assertIn("for (int i = 0; i < 64; ++i)", metal)
        self.assertIn("i < 64u", mlx)
        self.assertIn("failOnBinaryArchiveMiss", swift)
        self.assertIn("gpuStartTime", swift)
        self.assertIn("gpuEndTime", swift)
        self.assertIn("probe_add_const", script)
        self.assertIn("bench-all", script)
        self.assertIn("agx_archive.py", script)


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "tools" / "agx_archive.py"), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


if __name__ == "__main__":
    unittest.main()
