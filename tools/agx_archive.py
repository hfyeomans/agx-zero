#!/usr/bin/env python3
"""Read, diff, and byte-patch the AGX machine code inside an MTLBinaryArchive.

The container macOS writes is a fat Mach-O. One slice has cputype
``0x01000013`` (applegpu). That slice is a 64-bit Mach-O whose
``__TEXT,__compute`` (or ``__vertex`` / ``__fragment``) section holds
another Mach-O, and that inner image's ``__TEXT,__text`` is the raw AGX
instruction stream. ``_agc.main`` is the shader body. Instructions are a
variable number of 16-bit words, little-endian.

Fat field endian is not the Mach-O endian. macOS writes the Metal magic
``0xcbfebabe`` as big-endian fields, so the first four bytes on disk are
``cb fe ba be``. Reading those same bytes as a little-endian word yields
``0xbebafecb``. Both orientations, plus classic ``0xcafebabe`` /
``0xcafebabf`` fat headers and thin ``0xfeedfacf`` / ``0xcffaedfe``
Mach-Os, are accepted.

Patching never moves a load command. A replacement longer than
``__TEXT,__text`` is refused. A shorter one is padded in place.

See docs/CONCEPTS.md for the pipeline this file walks.
"""

from __future__ import annotations

import argparse
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

CPU_APPLEGPU = 0x01000013
CPU_AMDGPU = 0x01000014
CPU_INTELGPU = 0x01000015
CPU_AIR64 = 0x01000017

CPU_NAMES = {
    0x00000007: "x86",
    0x01000007: "x86_64",
    0x0000000C: "arm",
    0x0100000C: "arm64",
    0x01000013: "applegpu",
    0x01000014: "amdgpu",
    0x01000015: "intelgpu",
    0x01000017: "air64",
}

# 0xd / 0xe are the GPU filetypes used by the public archive readers
# (go-macos/metallib, TellowKrinkle's metal-archive-extractor). They are
# not in the documented MH_* list from the oldest loader.h.
FILETYPE_NAMES = {
    0x1: "MH_OBJECT",
    0x2: "MH_EXECUTE",
    0x6: "MH_DYLIB",
    0x8: "MH_BUNDLE",
    0xB: "MH_KEXT_BUNDLE",
    0xD: "MH_GPU_EXECUTE",
    0xE: "MH_GPU_DYLIB",
}

# First-word value when the four magic bytes are decoded little-endian.
# The field endian is a property of that word, matching mach-o/fat.h:
# FAT_MAGIC means "fields are already little-endian", FAT_CIGAM means
# "fields are big-endian, swap them".
#
#   on-disk bytes   LE word      fields   container
#   cb fe ba be     0xbebafecb   big      Metal fat (what macOS writes)
#   be ba fe cb     0xcbfebabe   little   Metal fat, swapped
#   ca fe ba be     0xbebafeca   big      classic fat
#   be ba fe ca     0xcafebabe   little   classic fat, swapped
#   ca fe ba bf     0xbfbafeca   big      classic fat, 64-bit fat_arch
#   bf ba fe ca     0xcafebabf   little   classic fat64, swapped
FAT_BY_LE_WORD = {
    0xCAFEBABE: ("<", False, 0xCAFEBABE),
    0xBEBAFECA: (">", False, 0xCAFEBABE),
    0xCAFEBABF: ("<", True, 0xCAFEBABF),
    0xBFBAFECA: (">", True, 0xCAFEBABF),
    0xCBFEBABE: ("<", False, 0xCBFEBABE),
    0xBEBAFECB: (">", False, 0xCBFEBABE),
}

# Mach-O magics are defined as the little-endian decoding of the first word.
MACHO_BY_LE_WORD = {
    0xFEEDFACF: ("<", True),   # MH_MAGIC_64
    0xCFFAEDFE: (">", True),   # MH_CIGAM_64
    0xFEEDFACE: ("<", False),  # MH_MAGIC
    0xCEFAEDFE: (">", False),  # MH_CIGAM
}

LC_SEGMENT = 0x1
LC_SYMTAB = 0x2
LC_SEGMENT_64 = 0x19

CONTAINER_SECTIONS = ("__compute", "__vertex", "__fragment")
MAX_NESTING = 4
MAX_NFAT = 64
MAX_NCMDS = 4096
MAX_NSECTS = 256
MAX_NSYMS = 100_000
MAX_IMAGES = 4096


class ArchiveError(Exception):
    """The file is truncated, inconsistent, or the patch does not fit."""


class ImageBudgetExceeded(ArchiveError):
    """The walk hit the Mach-O image cap. Callers must not treat this as a bad candidate."""


class _ImageBudget:
    """Caps how many Mach-O images one parse will walk.

    A container section can embed another image that itself has container
    sections. Depth alone does not bound that fan-out.
    """

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ArchiveError("image budget must be at least 1")
        self.limit = limit
        self.used = 0

    def charge(self) -> None:
        self.used += 1
        if self.used > self.limit:
            raise ImageBudgetExceeded(
                f"refusing to parse more than {self.limit} Mach-O images"
            )


@dataclass(slots=True)
class Symbol:
    name: str
    n_type: int
    n_sect: int
    n_desc: int
    n_value: int
    section_offset: int | None = None
    section_name: str | None = None


@dataclass(slots=True)
class Segment:
    name: str
    vmaddr: int
    vmsize: int
    fileoff: int
    filesize: int
    nsects: int
    flags: int


@dataclass(slots=True)
class Section:
    sectname: str
    segname: str
    addr: int
    size: int
    offset: int  # relative to the start of this Mach-O, not the segment
    align: int
    flags: int
    file_offset: int = 0
    zerofill: bool = False
    embedded: list[MachImage] = field(default_factory=list)


@dataclass(slots=True)
class MachImage:
    base: int
    limit: int
    endian: str
    is64: bool
    cputype: int
    cpusubtype: int
    filetype: int
    ncmds: int
    sizeofcmds: int
    flags: int
    segments: list[Segment]
    sections: list[Section]
    symbols: list[Symbol]
    span: int


@dataclass(slots=True)
class FatSlice:
    index: int
    cputype: int
    cpusubtype: int
    offset: int
    size: int
    align: int
    reserved: int
    image: MachImage | None
    note: str = ""


@dataclass(slots=True)
class CodeBlob:
    file_offset: int
    data: bytes
    where: str
    symbol_names: list[str]
    symbols: list[Symbol]
    section_addr: int
    section_size: int


@dataclass(slots=True)
class Archive:
    data: bytes
    kind: str  # "fat" or "thin"
    fat_magic: int | None
    fat_endian: str | None
    fat64: bool
    slices: list[FatSlice]
    blobs: list[CodeBlob]

    def select_code(self, *, symbol: str | None, index: int) -> CodeBlob:
        blobs = self.blobs
        if not blobs:
            raise ArchiveError(
                "no __TEXT,__text in an applegpu image "
                "(looked inside __compute/__vertex/__fragment and at a flat __text)"
            )
        if symbol is not None:
            matched = [b for b in blobs if symbol in b.symbol_names]
            if not matched:
                have: list[str] = []
                for blob in blobs:
                    have.extend(blob.symbol_names)
                shown = ", ".join(have) if have else "(none)"
                raise ArchiveError(
                    f"symbol {symbol!r} not in any AGX __TEXT,__text; symbols: {shown}"
                )
            pool = matched
        else:
            pool = blobs
        if index < 0 or index >= len(pool):
            raise ArchiveError(
                f"code index {index} out of range; "
                f"{len(pool)} AGX __TEXT,__text section(s) match"
            )
        return pool[index]


def load(path: Path) -> Archive:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ArchiveError(str(exc)) from exc
    return parse(data)


def _parse_fat(data: bytes, endian: str, fat64: bool, budget: _ImageBudget) -> list[FatSlice]:
    nfat = _u32_at(data, 4, endian, len(data), "fat nfat_arch")
    if nfat < 1 or nfat > MAX_NFAT:
        raise ArchiveError(f"nfat_arch {nfat} is outside 1..{MAX_NFAT}")
    arch_size = 32 if fat64 else 20
    table = 8 + nfat * arch_size
    if table > len(data):
        raise ArchiveError(
            f"truncated: fat header needs {table} bytes, file is {len(data)}"
        )
    slices: list[FatSlice] = []
    for i in range(nfat):
        off = 8 + i * arch_size
        cputype = _u32_at(data, off, endian, len(data), "cputype")
        subtype = _u32_at(data, off + 4, endian, len(data), "cpusubtype")
        if fat64:
            slice_off = _u64_at(data, off + 8, endian, len(data), "slice offset")
            slice_size = _u64_at(data, off + 16, endian, len(data), "slice size")
            align = _u32_at(data, off + 24, endian, len(data), "slice align")
            reserved = _u32_at(data, off + 28, endian, len(data), "slice reserved")
        else:
            slice_off = _u32_at(data, off + 8, endian, len(data), "slice offset")
            slice_size = _u32_at(data, off + 12, endian, len(data), "slice size")
            align = _u32_at(data, off + 16, endian, len(data), "slice align")
            reserved = 0
        end = slice_off + slice_size
        if slice_off > len(data) or slice_size > len(data) or end > len(data):
            raise ArchiveError(
                f"slice[{i}] offset 0x{slice_off:x} size 0x{slice_size:x} "
                f"extends past EOF ({len(data)} bytes)"
            )
        claimed_gpu = cputype == CPU_APPLEGPU
        note = ""
        image: MachImage | None = None
        if slice_size >= 4:
            try:
                image = _parse_macho(data, base=slice_off, limit=end, depth=0, budget=budget)
            except ImageBudgetExceeded:
                raise
            except ArchiveError as exc:
                if claimed_gpu or _looks_like_macho(data, slice_off):
                    raise ArchiveError(f"slice[{i}] at 0x{slice_off:x}: {exc}") from exc
                note = str(exc)
        else:
            note = "empty slice"
        if image is not None and image.cputype == CPU_APPLEGPU:
            claimed_gpu = True
        slices.append(
            FatSlice(
                index=i,
                cputype=cputype,
                cpusubtype=subtype,
                offset=slice_off,
                size=slice_size,
                align=align,
                reserved=reserved,
                image=image,
                note=note,
            )
        )
    return slices


def _looks_like_macho(data: bytes, off: int) -> bool:
    if off + 4 > len(data):
        return False
    word = struct.unpack_from("<I", data, off)[0]
    return word in MACHO_BY_LE_WORD


def _parse_macho(
    data: bytes, base: int, limit: int, depth: int, budget: _ImageBudget
) -> MachImage:
    if depth > MAX_NESTING:
        raise ArchiveError(f"Mach-O nesting deeper than {MAX_NESTING}")
    budget.charge()
    if base < 0 or limit > len(data) or base + 8 > limit:
        raise ArchiveError(f"truncated Mach-O at 0x{base:x}")
    word = struct.unpack_from("<I", data, base)[0]
    if word not in MACHO_BY_LE_WORD:
        raise ArchiveError(f"not a Mach-O at 0x{base:x} (word 0x{word:08x})")
    endian, is64 = MACHO_BY_LE_WORD[word]
    header_size = 32 if is64 else 28
    if base + header_size > limit:
        raise ArchiveError(f"truncated Mach-O header at 0x{base:x}")

    def u32(rel: int) -> int:
        return _u32_at(data, base + rel, endian, limit, f"Mach-O+0x{rel:x}")

    def u64(rel: int) -> int:
        return _u64_at(data, base + rel, endian, limit, f"Mach-O+0x{rel:x}")

    cputype = u32(4)
    cpusubtype = u32(8)
    filetype = u32(12)
    ncmds = u32(16)
    sizeofcmds = u32(20)
    flags = u32(24)
    if ncmds > MAX_NCMDS:
        raise ArchiveError(f"ncmds {ncmds} exceeds {MAX_NCMDS}")
    cmds_end_rel = header_size + sizeofcmds
    if cmds_end_rel < header_size or base + cmds_end_rel > limit:
        raise ArchiveError(
            f"truncated: load commands need {cmds_end_rel} bytes at 0x{base:x}"
        )

    segments: list[Segment] = []
    sections: list[Section] = []
    symbols: list[Symbol] = []
    sym_seen = False
    span = cmds_end_rel
    rel = header_size
    for cmd_index in range(ncmds):
        if rel + 8 > cmds_end_rel:
            raise ArchiveError(f"truncated load command {cmd_index} at 0x{base:x}")
        cmd = u32(rel)
        cmdsize = u32(rel + 4)
        if cmdsize < 8 or rel + cmdsize > cmds_end_rel:
            raise ArchiveError(
                f"cmdsize {cmdsize} of command {cmd_index} (cmd 0x{cmd:x}) "
                f"is outside the load-command region"
            )
        align = 8 if is64 else 4
        if cmdsize % align != 0:
            raise ArchiveError(
                f"cmdsize {cmdsize} of command {cmd_index} is not a multiple of {align}"
            )
        if cmd == LC_SEGMENT_64 or cmd == LC_SEGMENT:
            if cmd == LC_SEGMENT_64 and not is64:
                raise ArchiveError("LC_SEGMENT_64 inside a 32-bit Mach-O")
            if cmd == LC_SEGMENT and is64:
                raise ArchiveError("LC_SEGMENT inside a 64-bit Mach-O")
            segs, sects, seg_span = _parse_segment(
                data, base, limit, rel, cmdsize, endian, is64, u32, u64
            )
            segments.extend(segs)
            sections.extend(sects)
            span = max(span, seg_span)
        elif cmd == LC_SYMTAB:
            if sym_seen:
                raise ArchiveError("more than one LC_SYMTAB")
            sym_seen = True
            syms, sym_span = _parse_symtab(
                data, base, limit, rel, cmdsize, endian, is64, u32
            )
            symbols.extend(syms)
            span = max(span, sym_span)
        rel += cmdsize

    # LC_SYMTAB may precede the segment that defines n_sect. Bind symbols
    # only after every section in this image is known.
    _bind_symbols(symbols, sections)

    image = MachImage(
        base=base,
        limit=limit,
        endian=endian,
        is64=is64,
        cputype=cputype,
        cpusubtype=cpusubtype,
        filetype=filetype,
        ncmds=ncmds,
        sizeofcmds=sizeofcmds,
        flags=flags,
        segments=segments,
        sections=sections,
        symbols=symbols,
        span=span,
    )
    for sec in sections:
        if sec.segname == "__TEXT" and sec.sectname in CONTAINER_SECTIONS:
            _attach_embedded(data, sec, depth, budget)
    return image


def _parse_segment(
    data: bytes,
    base: int,
    limit: int,
    rel: int,
    cmdsize: int,
    endian: str,
    is64: bool,
    u32,
    u64,
) -> tuple[list[Segment], list[Section], int]:
    if is64:
        if cmdsize < 72:
            raise ArchiveError("truncated LC_SEGMENT_64")
        name = _name_at(data, base + rel + 8)
        vmaddr = u64(rel + 24)
        vmsize = u64(rel + 32)
        fileoff = u64(rel + 40)
        filesize = u64(rel + 48)
        nsects = u32(rel + 64)
        seg_flags = u32(rel + 68)
        sect_size = 80
        sect_rel0 = rel + 72
    else:
        if cmdsize < 56:
            raise ArchiveError("truncated LC_SEGMENT")
        name = _name_at(data, base + rel + 8)
        vmaddr = u32(rel + 24)
        vmsize = u32(rel + 28)
        fileoff = u32(rel + 32)
        filesize = u32(rel + 36)
        nsects = u32(rel + 48)
        seg_flags = u32(rel + 52)
        sect_size = 68
        sect_rel0 = rel + 56
    if nsects > MAX_NSECTS:
        raise ArchiveError(f"nsects {nsects} exceeds {MAX_NSECTS}")
    need = (72 if is64 else 56) + nsects * sect_size
    if cmdsize < need:
        raise ArchiveError(
            f"segment {name!r} cmdsize {cmdsize} is too small for {nsects} sections"
        )
    segment = Segment(
        name=name,
        vmaddr=vmaddr,
        vmsize=vmsize,
        fileoff=fileoff,
        filesize=filesize,
        nsects=nsects,
        flags=seg_flags,
    )
    sections: list[Section] = []
    span = 0
    image_len = limit - base
    for i in range(nsects):
        srel = sect_rel0 + i * sect_size
        sectname = _name_at(data, base + srel)
        segname = _name_at(data, base + srel + 16)
        if is64:
            addr = u64(srel + 32)
            size = u64(srel + 40)
            offset = u32(srel + 48)
            align = u32(srel + 52)
            flags = u32(srel + 64)
        else:
            addr = u32(srel + 32)
            size = u32(srel + 36)
            offset = u32(srel + 40)
            align = u32(srel + 44)
            flags = u32(srel + 56)
        zerofill = (flags & 0xFF) in (1, 12, 18)
        if not zerofill and size:
            end = offset + size
            if end < offset or end > image_len:
                raise ArchiveError(
                    f"section {segname},{sectname} offset 0x{offset:x} "
                    f"size 0x{size:x} is outside the image "
                    f"(0x{image_len:x} bytes at 0x{base:x})"
                )
            span = max(span, end)
        # section.offset is relative to this Mach-O image. Do not add
        # segment.fileoff: a segment can describe a VM range whose fileoff
        # is unrelated to where the section bytes sit.
        sections.append(
            Section(
                sectname=sectname,
                segname=segname,
                addr=addr,
                size=size,
                offset=offset,
                align=align,
                flags=flags,
                file_offset=base + offset,
                zerofill=zerofill,
            )
        )
    return [segment], sections, span


def _parse_symtab(
    data: bytes,
    base: int,
    limit: int,
    rel: int,
    cmdsize: int,
    endian: str,
    is64: bool,
    u32,
) -> tuple[list[Symbol], int]:
    if cmdsize < 24:
        raise ArchiveError("truncated LC_SYMTAB")
    symoff = u32(rel + 8)
    nsyms = u32(rel + 12)
    stroff = u32(rel + 16)
    strsize = u32(rel + 20)
    if nsyms > MAX_NSYMS:
        raise ArchiveError(f"nsyms {nsyms} exceeds {MAX_NSYMS}")
    nlist = 16 if is64 else 12
    image_len = limit - base
    sym_bytes = nsyms * nlist
    if symoff + sym_bytes < symoff or symoff + sym_bytes > image_len:
        raise ArchiveError(
            f"symbol table offset 0x{symoff:x} ({nsyms} entries) is outside the image"
        )
    if stroff + strsize < stroff or stroff + strsize > image_len:
        raise ArchiveError(
            f"string table offset 0x{stroff:x} size 0x{strsize:x} is outside the image"
        )
    strings = data[base + stroff : base + stroff + strsize]
    symbols: list[Symbol] = []
    for i in range(nsyms):
        off = base + symoff + i * nlist
        strx = _u32_at(data, off, endian, limit, "n_strx")
        n_type = data[off + 4]
        n_sect = data[off + 5]
        n_desc = _u16_at(data, off + 6, endian, limit, "n_desc")
        if is64:
            n_value = _u64_at(data, off + 8, endian, limit, "n_value")
        else:
            n_value = _u32_at(data, off + 8, endian, limit, "n_value")
        if strx >= len(strings):
            raise ArchiveError(f"symbol {i} string index {strx} is outside the string table")
        end = strings.find(b"\0", strx)
        if end < 0:
            raise ArchiveError(f"symbol {i} name is not NUL-terminated")
        name = strings[strx:end].decode("utf-8", errors="replace")
        symbols.append(
            Symbol(
                name=name,
                n_type=n_type,
                n_sect=n_sect,
                n_desc=n_desc,
                n_value=n_value,
            )
        )
    return symbols, max(symoff + sym_bytes, stroff + strsize)


def _bind_symbols(symbols: list[Symbol], sections: list[Section]) -> None:
    for sym in symbols:
        sym.section_offset = None
        sym.section_name = None
        if not 1 <= sym.n_sect <= len(sections):
            continue
        sec = sections[sym.n_sect - 1]
        sym.section_name = f"{sec.segname},{sec.sectname}"
        if sec.size and sec.addr <= sym.n_value < sec.addr + sec.size:
            sym.section_offset = sym.n_value - sec.addr


def _attach_embedded(data: bytes, sec: Section, depth: int, budget: _ImageBudget) -> None:
    if sec.zerofill or sec.size < 4:
        return
    payload_end = sec.file_offset + sec.size
    local = 0
    while local + 32 <= sec.size:
        abs_off = sec.file_offset + local
        if not _looks_like_macho(data, abs_off):
            local += 4
            continue
        try:
            image = _parse_macho(
                data, base=abs_off, limit=payload_end, depth=depth + 1, budget=budget
            )
        except ImageBudgetExceeded:
            raise
        except ArchiveError as exc:
            if local == 0:
                raise ArchiveError(
                    f"embedded Mach-O in {sec.segname},{sec.sectname} "
                    f"at file 0x{abs_off:x}: {exc}"
                ) from exc
            local += 4
            continue
        sec.embedded.append(image)
        step = max(image.span, 32)
        local += step
        local = (local + 3) & ~3


def _collect_blobs(slices: list[FatSlice]) -> list[CodeBlob]:
    blobs: list[CodeBlob] = []
    for sl in slices:
        if sl.image is None:
            continue
        gpu = sl.cputype == CPU_APPLEGPU or sl.image.cputype == CPU_APPLEGPU
        if not gpu:
            continue
        _walk_image(sl.image, prefix=f"slice[{sl.index}]", blobs=blobs)
    return blobs


def _walk_image(image: MachImage, prefix: str, blobs: list[CodeBlob]) -> None:
    for sec in image.sections:
        if sec.segname == "__TEXT" and sec.sectname in CONTAINER_SECTIONS:
            for j, embedded in enumerate(sec.embedded):
                child = f"{prefix} {sec.segname},{sec.sectname} embedded[{j}]"
                _walk_image(embedded, prefix=child, blobs=blobs)
    for sec_index, sec in enumerate(image.sections, start=1):
        if sec.zerofill or sec.size == 0:
            continue
        if sec.segname != "__TEXT" or sec.sectname != "__text":
            continue
        start = sec.file_offset
        blob_end = start + sec.size
        if blob_end > image.limit:
            raise ArchiveError(
                f"{prefix} __TEXT,__text extends past its image "
                f"(file 0x{start:x} size 0x{sec.size:x})"
            )
        syms = [
            sym
            for sym in image.symbols
            if sym.n_sect == sec_index and sym.section_offset is not None
        ]
        blobs.append(
            CodeBlob(
                file_offset=start,
                data=b"",
                where=f"{prefix} __TEXT,__text",
                symbol_names=[sym.name for sym in syms],
                symbols=syms,
                section_addr=sec.addr,
                section_size=sec.size,
            )
        )


def _collect_blobs_from_file(data: bytes, slices: list[FatSlice]) -> list[CodeBlob]:
    blobs = _collect_blobs(slices)
    for blob in blobs:
        end = blob.file_offset + blob.section_size
        if blob.file_offset < 0 or end > len(data):
            raise ArchiveError(
                f"{blob.where} file range 0x{blob.file_offset:x}+0x{blob.section_size:x} "
                "is outside the archive"
            )
        blob.data = data[blob.file_offset:end]
    return blobs


# The walk above leaves blob.data empty so the range check and the copy
# share one place. parse() uses the wrapper below; _collect_blobs is the
# tree walk. Rebind parse's call.


def _fill_blobs(data: bytes, slices: list[FatSlice]) -> list[CodeBlob]:
    return _collect_blobs_from_file(data, slices)


def parse(data: bytes, max_images: int = MAX_IMAGES) -> Archive:
    if len(data) < 8:
        raise ArchiveError("truncated: file is too small to be a Mach-O or fat archive")
    budget = _ImageBudget(max_images)
    le_word = struct.unpack_from("<I", data, 0)[0]
    if le_word in FAT_BY_LE_WORD:
        endian, fat64, canonical = FAT_BY_LE_WORD[le_word]
        slices = _parse_fat(data, endian, fat64, budget)
        blobs = _fill_blobs(data, slices)
        return Archive(
            data=data,
            kind="fat",
            fat_magic=canonical,
            fat_endian=endian,
            fat64=fat64,
            slices=slices,
            blobs=blobs,
        )
    if le_word in MACHO_BY_LE_WORD:
        image = _parse_macho(data, base=0, limit=len(data), depth=0, budget=budget)
        slice_ = FatSlice(
            index=0,
            cputype=image.cputype,
            cpusubtype=image.cpusubtype,
            offset=0,
            size=len(data),
            align=0,
            reserved=0,
            image=image,
        )
        blobs = _fill_blobs(data, [slice_])
        return Archive(
            data=data,
            kind="thin",
            fat_magic=None,
            fat_endian=None,
            fat64=False,
            slices=[slice_],
            blobs=blobs,
        )
    raise ArchiveError(
        f"unrecognized magic 0x{le_word:08x} "
        f"(on-disk {' '.join(f'{b:02x}' for b in data[:4])})"
    )


def _u32_at(data: bytes, off: int, endian: str, limit: int, what: str) -> int:
    if off < 0 or off + 4 > limit:
        raise ArchiveError(f"truncated {what}")
    return struct.unpack_from(endian + "I", data, off)[0]


def _u64_at(data: bytes, off: int, endian: str, limit: int, what: str) -> int:
    if off < 0 or off + 8 > limit:
        raise ArchiveError(f"truncated {what}")
    return struct.unpack_from(endian + "Q", data, off)[0]


def _u16_at(data: bytes, off: int, endian: str, limit: int, what: str) -> int:
    if off < 0 or off + 2 > limit:
        raise ArchiveError(f"truncated {what}")
    return struct.unpack_from(endian + "H", data, off)[0]


def _name_at(data: bytes, off: int) -> str:
    raw = data[off : off + 16]
    return raw.split(b"\0", 1)[0].decode("ascii", errors="replace")


def cpu_label(cputype: int) -> str:
    name = CPU_NAMES.get(cputype)
    if name:
        return f"0x{cputype:08x} {name}"
    return f"0x{cputype:08x}"


def subtype_label(value: int) -> str:
    raw = value & 0xFFFFFFFF
    hi = (raw >> 24) & 0xFF
    if hi:
        return f"0x{raw:08x} (low24=0x{raw & 0x00FFFFFF:06x})"
    return f"0x{raw:08x}"


def filetype_label(filetype: int) -> str:
    name = FILETYPE_NAMES.get(filetype)
    if name:
        return f"0x{filetype:x} {name}"
    return f"0x{filetype:x}"


def container_label(magic: int | None) -> str:
    if magic == 0xCBFEBABE:
        return "Metal fat Mach-O"
    if magic == 0xCAFEBABE:
        return "fat Mach-O"
    if magic == 0xCAFEBABF:
        return "fat Mach-O (64-bit fat_arch)"
    return "thin Mach-O"


def format_archive(arch: Archive, path: str | None = None) -> str:
    lines: list[str] = []
    if path:
        lines.append(f"agx-archive: {path}")
    else:
        lines.append("agx-archive")
    lines.append(f"container: {container_label(arch.fat_magic)}")
    disk = " ".join(f"{b:02x}" for b in arch.data[:4])
    lines.append(f"on-disk: {disk}")
    if arch.kind == "fat":
        assert arch.fat_magic is not None and arch.fat_endian is not None
        fields = "big-endian" if arch.fat_endian == ">" else "little-endian"
        lines.append(f"magic: 0x{arch.fat_magic:08x}")
        lines.append(f"fields: {fields}")
        lines.append(f"fat64: {'yes' if arch.fat64 else 'no'}")
        lines.append(f"nfat_arch: {len(arch.slices)}")
    else:
        lines.append("magic: (thin Mach-O, no fat header)")
        lines.append("fat64: no")
        lines.append("nfat_arch: 1")
    lines.append(
        "note: cpusubtype is raw. This tool does not map a value onto G16/M4."
    )
    for sl in arch.slices:
        lines.append("")
        lines.append(f"slice[{sl.index}]")
        if arch.kind == "fat":
            lines.append(f"  fat.cputype: {cpu_label(sl.cputype)}")
            lines.append(f"  fat.cpusubtype: {subtype_label(sl.cpusubtype)}")
            lines.append(f"  fat.offset: 0x{sl.offset:x}")
            lines.append(f"  fat.size: 0x{sl.size:x}")
            lines.append(f"  fat.align: 2^{sl.align}")
        if sl.image is None:
            lines.append(f"  macho: (not parsed) {sl.note}")
            continue
        _format_image(sl.image, lines, indent=2)
    lines.append("")
    if not arch.blobs:
        lines.append("agx __TEXT,__text: (none)")
    for i, blob in enumerate(arch.blobs):
        names = ", ".join(blob.symbol_names) if blob.symbol_names else "(no symbols)"
        lines.append(
            f"agx[{i}] {len(blob.data)} bytes at file 0x{blob.file_offset:x}  "
            f"{blob.where}  symbols: {names}"
        )
    lines.append("")
    return "\n".join(lines)


def _format_image(image: MachImage, lines: list[str], indent: int) -> None:
    pad = " " * indent
    endian = "little-endian" if image.endian == "<" else "big-endian"
    bits = 64 if image.is64 else 32
    lines.append(f"{pad}macho: {bits}-bit {endian} at file 0x{image.base:x}")
    lines.append(f"{pad}header.cputype: {cpu_label(image.cputype)}")
    lines.append(f"{pad}header.cpusubtype: {subtype_label(image.cpusubtype)}")
    lines.append(f"{pad}header.filetype: {filetype_label(image.filetype)}")
    lines.append(f"{pad}header.ncmds: {image.ncmds}")
    lines.append(f"{pad}header.sizeofcmds: 0x{image.sizeofcmds:x}")
    lines.append(f"{pad}header.flags: 0x{image.flags:x}")
    lines.append(f"{pad}image_span: 0x{image.span:x}")
    for seg in image.segments:
        lines.append(
            f"{pad}segment {seg.name} vmaddr=0x{seg.vmaddr:x} vmsize=0x{seg.vmsize:x} "
            f"fileoff=0x{seg.fileoff:x} filesize=0x{seg.filesize:x} nsects={seg.nsects}"
        )
    for sec in image.sections:
        lines.append(
            f"{pad}section {sec.segname},{sec.sectname} addr=0x{sec.addr:x} "
            f"size=0x{sec.size:x} offset=0x{sec.offset:x} file=0x{sec.file_offset:x} "
            f"align=2^{sec.align} flags=0x{sec.flags:x}"
        )
        for j, embedded in enumerate(sec.embedded):
            local = embedded.base - sec.file_offset
            lines.append(
                f"{pad}  embedded[{j}] at section+0x{local:x} file=0x{embedded.base:x}"
            )
            _format_image(embedded, lines, indent + 4)
    if image.symbols:
        for sym in image.symbols:
            extra = ""
            if sym.section_offset is not None and sym.section_name == "__TEXT,__text":
                # file of the symbol byte, relative to this image's __text.
                text = next(
                    (
                        sec
                        for sec in image.sections
                        if sec.segname == "__TEXT" and sec.sectname == "__text"
                    ),
                    None,
                )
                if text is not None:
                    file_off = text.file_offset + sym.section_offset
                    extra = (
                        f" section_off=0x{sym.section_offset:x} file=0x{file_off:x}"
                    )
            lines.append(
                f"{pad}symbol {sym.name} value=0x{sym.n_value:x} "
                f"sect={sym.n_sect}{extra}"
            )
    elif not any(sec.embedded for sec in image.sections):
        lines.append(f"{pad}symbols: (none)")


def format_hexdump(data: bytes, base: int = 0) -> str:
    """Annotated dump. AGX instructions are little-endian 16-bit quanta."""
    if not data:
        return "(empty)\n"
    lines: list[str] = []
    for off in range(0, len(data), 16):
        chunk = data[off : off + 16]
        hexbytes = " ".join(f"{b:02x}" for b in chunk)
        lines.append(f"{base + off:08x}  {hexbytes}")
        u16s = [
            f"{struct.unpack_from('<H', chunk, i)[0]:04x}"
            for i in range(0, len(chunk) - 1, 2)
        ]
        u32s = [
            f"{struct.unpack_from('<I', chunk, i)[0]:08x}"
            for i in range(0, len(chunk) - 3, 4)
        ]
        u64s = [
            f"{struct.unpack_from('<Q', chunk, i)[0]:016x}"
            for i in range(0, len(chunk) - 7, 8)
        ]
        if u16s:
            lines.append("          u16 " + " ".join(u16s))
        if u32s:
            lines.append("          u32 " + " ".join(u32s))
        if u64s:
            lines.append("          u64 " + " ".join(u64s))
    return "\n".join(lines) + "\n"


def format_diff(left: CodeBlob, right: CodeBlob, max_lines: int) -> str:
    lines = [
        "diff __TEXT,__text",
        f"  a: {len(left.data)} bytes at file 0x{left.file_offset:x}  {left.where}",
        f"  b: {len(right.data)} bytes at file 0x{right.file_offset:x}  {right.where}",
    ]
    n = min(len(left.data), len(right.data))
    shown = 0
    differ = 0
    for i in range(n):
        if left.data[i] != right.data[i]:
            differ += 1
            if max_lines == 0 or shown < max_lines:
                lines.append(
                    f"  {i:08x}  {left.data[i]:02x} -> {right.data[i]:02x}"
                )
                shown += 1
    if len(left.data) != len(right.data):
        lines.append(f"  length {len(left.data)} vs {len(right.data)}")
        longer = right.data if len(right.data) > len(left.data) else left.data
        lines.append(f"  tail: {abs(len(right.data) - len(left.data))} extra byte(s)")
        _ = longer
    if differ == 0 and len(left.data) == len(right.data):
        names = ", ".join(left.symbol_names) if left.symbol_names else "(no symbols)"
        return (
            f"identical __TEXT,__text ({len(left.data)} bytes)  "
            f"{left.where}  symbols: {names}\n"
        )
    hidden = differ - shown
    lines.append(f"  {differ} byte(s) differ in the common prefix")
    if hidden > 0:
        lines.append(f"  ... {hidden} more differing byte(s) not shown")
    lines.append("")
    return "\n".join(lines)


def parse_hex_bytes(text: str) -> bytes:
    raw = text.strip().replace(",", " ").replace("_", "")
    if not raw:
        raise ArchiveError("hex string is empty")
    parts = raw.split()
    out = bytearray()
    if len(parts) == 1 and not parts[0].lower().startswith("0x"):
        token = parts[0]
        if len(token) % 2 != 0:
            raise ArchiveError(f"odd hex length in {token!r}")
        try:
            return bytes.fromhex(token)
        except ValueError as exc:
            raise ArchiveError(f"invalid hex {token!r}") from exc
    for part in parts:
        token = part[2:] if part.lower().startswith("0x") else part
        if not token:
            raise ArchiveError(f"invalid hex {part!r}")
        if len(token) <= 2:
            try:
                out.append(int(token, 16))
            except ValueError as exc:
                raise ArchiveError(f"invalid hex {part!r}") from exc
        else:
            if len(token) % 2 != 0:
                raise ArchiveError(f"odd hex length in {part!r}")
            try:
                out += bytes.fromhex(token)
            except ValueError as exc:
                raise ArchiveError(f"invalid hex {part!r}") from exc
    return bytes(out)


def parse_pad(text: str) -> bytes:
    pad = parse_hex_bytes(text)
    if not pad:
        raise ArchiveError("pad pattern is empty")
    return pad


def fit_code(new_code: bytes, size: int, pad: bytes) -> bytes:
    """Return exactly ``size`` bytes, or refuse to grow the section."""
    if size < 0:
        raise ArchiveError(f"__TEXT,__text size {size} is negative")
    if not pad:
        raise ArchiveError("pad pattern is empty")
    if len(new_code) > size:
        raise ArchiveError(
            f"patch is {len(new_code)} bytes but __TEXT,__text is {size} bytes; "
            "refusing to grow the section because load-command offsets would move"
        )
    if len(new_code) == size:
        return new_code
    need = size - len(new_code)
    reps = (need + len(pad) - 1) // len(pad)
    return new_code + (pad * reps)[:need]


def apply_in_place(data: bytes, file_offset: int, replacement: bytes) -> bytes:
    end = file_offset + len(replacement)
    if file_offset < 0 or end > len(data):
        raise ArchiveError(
            f"patch file range 0x{file_offset:x}+0x{len(replacement):x} "
            f"is outside the archive ({len(data)} bytes)"
        )
    out = bytearray(data)
    out[file_offset:end] = replacement
    return bytes(out)


def splice_patch(blob: CodeBlob, arch: Archive, replacement: bytes) -> bytes:
    if len(replacement) != len(blob.data):
        raise ArchiveError(
            f"internal: replacement is {len(replacement)} bytes, "
            f"section is {len(blob.data)}"
        )
    return apply_in_place(arch.data, blob.file_offset, replacement)


def _write_out(path: Path, data: bytes) -> None:
    if path.parent and str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _selection_from_args(args: argparse.Namespace) -> tuple[str | None, int]:
    if args.any and args.symbol != "_agc.main":
        raise ArchiveError("--any and --symbol are mutually exclusive")
    symbol = None if args.any else args.symbol
    return symbol, args.index


def cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.archive)
    arch = load(path)
    sys.stdout.write(format_archive(arch, str(path)))
    return 0


def _same_file(left: Path, right: Path) -> bool:
    try:
        return left.exists() and right.exists() and left.samefile(right)
    except OSError:
        return False


def cmd_extract(args: argparse.Namespace) -> int:
    path = Path(args.archive)
    out = Path(args.out)
    if _same_file(path, out):
        raise ArchiveError(
            f"refusing to extract over the input archive {path}; "
            "choose a different -o so the Mach-O is not replaced by raw bytes"
        )
    arch = load(path)
    symbol, index = _selection_from_args(args)
    blob = arch.select_code(symbol=symbol, index=index)
    _write_out(out, blob.data)
    sys.stdout.write(
        f"extracted {len(blob.data)} bytes from file 0x{blob.file_offset:x} "
        f"({blob.where}) -> {out}\n"
    )
    if args.hexdump:
        sys.stdout.write(format_hexdump(blob.data))
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    left_arch = load(Path(args.left))
    right_arch = load(Path(args.right))
    symbol, index = _selection_from_args(args)
    left = left_arch.select_code(symbol=symbol, index=index)
    right = right_arch.select_code(symbol=symbol, index=index)
    sys.stdout.write(format_diff(left, right, max_lines=args.max_lines))
    return 0


def cmd_patch(args: argparse.Namespace) -> int:
    if args.code and args.hex is not None:
        raise ArchiveError("pass either --code or --offset/--hex, not both")
    if args.code is None and args.hex is None:
        raise ArchiveError("patch needs --code FILE or --offset and --hex")
    if args.hex is not None and args.offset is None:
        raise ArchiveError("--hex requires --offset (a byte offset inside __TEXT,__text)")
    if args.code is not None and args.offset is not None:
        raise ArchiveError("--offset applies to --hex, not to --code")
    path = Path(args.archive)
    arch = load(path)
    symbol, index = _selection_from_args(args)
    blob = arch.select_code(symbol=symbol, index=index)
    pad = parse_pad(args.pad)
    if args.code is not None:
        try:
            incoming = Path(args.code).read_bytes()
        except OSError as exc:
            raise ArchiveError(str(exc)) from exc
        replacement = fit_code(incoming, len(blob.data), pad)
    else:
        assert args.offset is not None and args.hex is not None
        frag = parse_hex_bytes(args.hex)
        offset = args.offset
        if offset < 0 or offset + len(frag) > len(blob.data):
            raise ArchiveError(
                f"offset 0x{offset:x} length {len(frag)} exceeds "
                f"__TEXT,__text size {len(blob.data)}"
            )
        patched = bytearray(blob.data)
        patched[offset : offset + len(frag)] = frag
        replacement = bytes(patched)
    updated = splice_patch(blob, arch, replacement)
    out = Path(args.out)
    _write_out(out, updated)
    sys.stdout.write(
        f"patched {len(blob.data)} bytes at file 0x{blob.file_offset:x} "
        f"({blob.where}) -> {out}\n"
    )
    return 0


def _add_select_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--symbol",
        default="_agc.main",
        help="symbol that selects the __TEXT,__text (default: _agc.main)",
    )
    parser.add_argument(
        "--any",
        action="store_true",
        help="do not require a symbol; use the first AGX __TEXT,__text",
    )
    parser.add_argument(
        "--index",
        type=lambda text: int(text, 0),
        default=0,
        help="which matching __TEXT,__text to use, when several exist",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agx_archive.py",
        description=(
            "Inspect, extract, diff, and byte-patch AGX machine code "
            "inside an MTLBinaryArchive or a nested Mach-O."
        ),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    inspect_p = sub.add_parser("inspect", help="print the fat and nested Mach-O layout")
    inspect_p.add_argument("archive")
    inspect_p.set_defaults(func=cmd_inspect)

    extract_p = sub.add_parser("extract", help="write raw __TEXT,__text bytes")
    extract_p.add_argument("archive")
    extract_p.add_argument("-o", "--out", required=True, help="output .bin path")
    extract_p.add_argument(
        "-x",
        "--hexdump",
        action="store_true",
        help="also print a u16/u32/u64 little-endian hex dump",
    )
    _add_select_args(extract_p)
    extract_p.set_defaults(func=cmd_extract)

    diff_p = sub.add_parser("diff", help="diff two archives' AGX __TEXT,__text")
    diff_p.add_argument("left")
    diff_p.add_argument("right")
    diff_p.add_argument(
        "--max-lines",
        type=int,
        default=128,
        help="max differing bytes to print (0 = all)",
    )
    _add_select_args(diff_p)
    diff_p.set_defaults(func=cmd_diff)

    patch_p = sub.add_parser(
        "patch",
        help="splice bytes into __TEXT,__text without moving load commands",
    )
    patch_p.add_argument("archive")
    patch_p.add_argument("-o", "--out", required=True, help="output archive path")
    patch_p.add_argument("--code", help="replacement __TEXT,__text image")
    patch_p.add_argument(
        "--offset",
        type=lambda text: int(text, 0),
        help="byte offset inside __TEXT,__text for --hex",
    )
    patch_p.add_argument("--hex", help="bytes to write at --offset (hex)")
    patch_p.add_argument(
        "--pad",
        default="00",
        help="hex pattern used to pad a short --code (default: 00). "
        "raw file bytes, repeated. The G13 trap word 0x0008 is the bytes 08 00, "
        "which is --pad 0800. The default 00 does not assume that encoding.",
    )
    _add_select_args(patch_p)
    patch_p.set_defaults(func=cmd_patch)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        return int(args.func(args))
    except ArchiveError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
