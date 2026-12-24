#!/usr/bin/env python3
"""Unit tests for tools/agx_isa.py (G16 AGX disassembler & full-kernel assembler)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import agx_archive
import agx_isa


class TestMiniFloat7(unittest.TestCase):
    def test_verified_m4_max_values(self) -> None:
        expected = {
            0.5: (0xA1, False),
            1.0: (0xB1, False),
            1.5: (0xB9, False),
            2.0: (0xC1, False),
            3.0: (0xC9, False),
            4.0: (0xD1, False),
            5.0: (0xD5, False),
            7.5: (0xDF, False),
            10.0: (0xE5, False),
            15.0: (0xEF, False),
            -1.0: (0xB1, True),
            -2.0: (0xC1, True),
            -3.0: (0xC9, True),
        }
        for val, (exp_byte, exp_neg) in expected.items():
            b, neg = agx_isa.encode_minifloat7(val)
            self.assertEqual((b, neg), (exp_byte, exp_neg), f"value={val}")
            decoded = agx_isa.decode_minifloat7(b)
            self.assertAlmostEqual(-decoded if neg else decoded, val, places=6)

    def test_unrepresentable_values_rejected(self) -> None:
        for bad in (0.0, 17.5, 22.5, 100.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad}"):
                agx_isa.encode_minifloat7(bad)


class TestEncodersMatchM4Max(unittest.TestCase):
    def test_fp32_alu_encoders_match_compiled_probes(self) -> None:
        self.assertEqual(agx_isa.encode_fadd_imm(1, 1, 1.0), bytes.fromhex("19 b1 14 03 80 c0"))
        self.assertEqual(agx_isa.encode_fadd_imm(1, 1, 2.0), bytes.fromhex("19 c1 14 03 80 c0"))
        self.assertEqual(agx_isa.encode_fadd_imm(1, 1, -1.0), bytes.fromhex("19 b1 1c 03 80 c0"))
        self.assertEqual(agx_isa.encode_fadd_imm(0, 0, 1.0), bytes.fromhex("09 b1 14 01 80 c0"))
        self.assertEqual(agx_isa.encode_fadd_imm(1, 1, 10.0, keep=True), bytes.fromhex("19 e5 34 03 80 c0"))
        self.assertEqual(agx_isa.encode_fmul_imm(1, 1, 2.0), bytes.fromhex("19 c1 15 03 80 c0"))
        self.assertEqual(agx_isa.encode_fmul_imm(1, 1, 3.0), bytes.fromhex("19 c9 15 03 80 c0"))
        self.assertEqual(agx_isa.encode_fmul_imm(1, 1, -3.0), bytes.fromhex("19 c9 1d 03 80 c0"))
        self.assertEqual(agx_isa.encode_fmul_imm(1, 1, 2.0, last_use=False), bytes.fromhex("19 c1 15 03 80 00"))
        self.assertEqual(agx_isa.encode_fadd_reg(1, 1, 1), bytes.fromhex("19 03 1c 03 00 c0"))
        self.assertEqual(agx_isa.encode_fadd_reg(1, 1, 2), bytes.fromhex("19 03 1c 05 00 c0"))
        self.assertEqual(agx_isa.encode_fmul_reg(1, 1, 2), bytes.fromhex("19 03 1d 05 00 c0"))
        self.assertEqual(agx_isa.encode_fadd_compact(5, 5, 6), bytes.fromhex("59 0b 18 0d"))
        self.assertEqual(agx_isa.encode_ffma_imm(1, 1, 3.0, 5.0), bytes.fromhex("19 03 0e c9 21 d4 02 c2"))
        self.assertEqual(agx_isa.encode_ffma_reg_imm(1, 1, 1, 1.0), bytes.fromhex("19 03 1e 03 21 b0 02 c0"))
        self.assertEqual(agx_isa.encode_ffma_reg(1, 1, 2, 3), bytes.fromhex("19 03 1e 05 81 06 02 c0"))

    def test_fp16_simd_and_memory_encoders_match_m4_max(self) -> None:
        self.assertEqual(agx_isa.encode_fmul_f16(14, 6, 10), bytes.fromhex("e9 0c 3d 14 00 c0"))
        self.assertEqual(agx_isa.encode_ffma_f16_hi(6, 6, 10, 14), bytes.fromhex("69 0c 3e 14 98 1c"))
        self.assertEqual(agx_isa.encode_ffma_f16_compact(6, 7, 11), bytes.fromhex("69 0e 3a 16"))
        self.assertEqual(agx_isa.encode_ffma_f16_hi(6, 7, 11, 6), bytes.fromhex("69 0e 3e 16 98 0c"))
        self.assertEqual(agx_isa.encode_ffma_f16(5, 4, 6, 5), bytes.fromhex("59 08 3e 0c 81 0a 02 c0"))
        self.assertEqual(agx_isa.encode_simd_sum(0, 5), bytes.fromhex("3f 06 54 00 03 14 14 12"))
        self.assertEqual(agx_isa.encode_f2f16(0, 0), bytes.fromhex("01 01 1c 81 00 02"))
        self.assertEqual(
            agx_isa.encode_device_load("f32", 1, 0, b2=0x44),
            bytes.fromhex("67 00 44 02 00 00 20 00 51 01 00 40"),
        )
        self.assertEqual(
            agx_isa.encode_device_load("f16x4", 6, 0, b2=0x24, addr=bytes.fromhex("082000")),
            bytes.fromhex("67 00 24 0c 00 08 20 00 47 09 00 40"),
        )
        self.assertEqual(
            agx_isa.encode_device_store("f32", 1, 1),
            bytes.fromhex("e7 00 54 02 01 00 21 00 51 00 00 90"),
        )
        self.assertEqual(
            agx_isa.encode_device_store("f16", 2, 0, addr=bytes.fromhex("022100"), cache=bytes.fromhex("0010")),
            bytes.fromhex("e7 00 54 00 02 02 21 00 41 00 00 10"),
        )

    def test_control_and_misc_encoders(self) -> None:
        self.assertEqual(agx_isa.encode_nop(), bytes.fromhex("06 00"))
        self.assertEqual(agx_isa.encode_nop_zero(), bytes.fromhex("00 00 00 00"))
        self.assertEqual(agx_isa.encode_wait(0x46), bytes.fromhex("46 00"))
        self.assertEqual(agx_isa.encode_stop(), bytes.fromhex("0e 00 00 00"))
        self.assertEqual(agx_isa.encode_uniform_load(0x07, 2), bytes.fromhex("03 00 07 00 02 00 00 00"))
        self.assertEqual(agx_isa.encode_get_sr_tid(0), bytes.fromhex("0c a0 10 06"))
        self.assertEqual(agx_isa.encode_get_sr_tid(1), bytes.fromhex("1c a0 10 06"))
        self.assertEqual(agx_isa.encode_if_exec(1), bytes.fromhex("0f 05 54 01"))
        self.assertEqual(agx_isa.encode_loop_begin(0x1A), bytes.fromhex("0f 05 54 1a"))
        self.assertEqual(agx_isa.encode_while_exec(2), bytes.fromhex("8f 04 54 02"))
        self.assertEqual(agx_isa.encode_pop_exec(1), bytes.fromhex("0f 06 04 01 00 00"))
        self.assertEqual(agx_isa.encode_pop_exec(2, flags=0x24), bytes.fromhex("0f 06 24 02 00 00"))
        self.assertEqual(agx_isa.encode_jmp_exec_none(0x176), bytes.fromhex("0f 01 54 76 01 00 00 00 00 00"))
        self.assertEqual(agx_isa.encode_jmp_exec_any(-0x52), bytes.fromhex("0f 00 54 ae ff ff ff ff ff 00"))
        self.assertEqual(agx_isa.encode_icmp(0x0D, 0x01), bytes.fromhex("0a 0d 22 01 84 20"))
        self.assertEqual(agx_isa.encode_icmp_ext(0x11, 0x13), bytes.fromhex("0a 11 23 13 03 00 05 02"))
        self.assertEqual(agx_isa.encode_icmp_eq_zero(3), bytes.fromhex("0a 07 2b 80 06 00 07 02 00 00"))

    def test_assemble_multi_instruction_proofs_and_roundtrip(self) -> None:
        p1 = agx_isa.assemble("fadd.keep r1, r1, 10.0f; fadd.nolast r1, r1, 7.5f")
        self.assertEqual(p1, bytes.fromhex("19 e5 34 03 80 c0 19 df 14 03 80 00"))
        ins1 = agx_isa.disasm_region(p1)
        self.assertEqual([i.mnemonic for i in ins1], ["fadd", "fadd"])
        self.assertIn("10.0f", ins1[0].operands)
        self.assertIn("7.5f", ins1[1].operands)

        p2 = agx_isa.assemble("ffma r1, r1, 1.0f, 5.0f; nop; nop")
        self.assertEqual(p2, bytes.fromhex("19 03 0e b1 21 d4 02 c2 06 00 06 00"))
        ins2 = agx_isa.disasm_region(p2)
        self.assertEqual([i.mnemonic for i in ins2], ["ffma", "nop", "nop"])
        self.assertIn("5.0f", ins2[0].operands)


class TestSymbolicFullKernelAssembler(unittest.TestCase):
    def test_two_pass_forward_and_backward_labels_with_align(self) -> None:
        src = """
        start:
            get_sr r0, sr_tid.x
            if_exec 1
            jmp_exec_none done
        loop:
            fadd r1, r1, 1.0f
            jmp_exec_any loop
            .align 0x20
        done:
            pop_exec 1
            stop
        """
        code, labels = agx_isa.assemble_kernel(src)
        self.assertEqual(labels, {"start": 0x00, "loop": 0x12, "done": 0x40})
        insns = agx_isa.disasm_region(code)
        jumps = {i.mnemonic: i.operands for i in insns if i.mnemonic.startswith("jmp_exec_")}
        self.assertEqual(jumps, {"jmp_exec_none": "0x0040", "jmp_exec_any": "0x0012"})

    def test_duplicate_and_undefined_labels_raise(self) -> None:
        with self.assertRaises(ValueError):
            agx_isa.assemble_kernel("a:\n nop\n a:\n stop")
        with self.assertRaises(ValueError):
            agx_isa.assemble_kernel("jmp_exec_none missing\n stop")

    def test_roundtrip_probe_add_const_byte_for_byte(self) -> None:
        ref_path = REPO_ROOT / "build/phase0/probe_add_const.agx"
        src_path = REPO_ROOT / "kernels/agx/probe_add_const.agx.s"
        if not ref_path.exists():
            self.skipTest("build/phase0/probe_add_const.agx not present")
        code, labels = agx_isa.assemble_kernel(src_path.read_text(encoding="utf-8"))
        self.assertEqual(code, ref_path.read_bytes())
        self.assertEqual(len(code), 122)
        self.assertEqual(labels["_agc.main"], 0x40)

    def test_roundtrip_vec_add_byte_for_byte(self) -> None:
        ref_path = REPO_ROOT / "build/phase4/vec_add.metallib"
        src_path = REPO_ROOT / "kernels/agx/vec_add.agx.s"
        if not ref_path.exists():
            self.skipTest("build/phase4/vec_add.metallib not present")
        ref = agx_archive.load(ref_path).blobs[0].data
        code, labels = agx_isa.assemble_kernel(src_path.read_text(encoding="utf-8"))
        self.assertEqual(code, ref)
        self.assertEqual(len(code), 136)
        self.assertEqual(labels["_agc.main"], 0x40)

    def test_roundtrip_gemv_fp16_simd_byte_for_byte(self) -> None:
        ref_path = REPO_ROOT / "build/phase2/gemv_fp16_simd.agx"
        src_path = REPO_ROOT / "kernels/agx/gemv_fp16_simd.agx.s"
        if not ref_path.exists():
            self.skipTest("build/phase2/gemv_fp16_simd.agx not present")
        code, labels = agx_isa.assemble_kernel(src_path.read_text(encoding="utf-8"))
        self.assertEqual(code, ref_path.read_bytes())
        self.assertEqual(len(code), 474)
        self.assertEqual(labels["vec_loop"], 0x00CE)
        self.assertEqual(labels["exit"], 0x01D0)

    def test_standalone_hand_assembled_kernels_decode_cleanly(self) -> None:
        bc_code, bc_labels = agx_isa.assemble_kernel(
            (REPO_ROOT / "kernels/agx/standalone_branch_chain.agx.s").read_text(encoding="utf-8")
        )
        self.assertEqual(len(bc_code), 156)
        self.assertEqual(bc_labels["exit"], 0x0092)
        bc_insns = [i for lst in agx_isa.disasm_binary(bc_code).values() for i in lst]
        self.assertEqual([i for i in bc_insns if i.mnemonic == "unknown"], [])

        gm_code, gm_labels = agx_isa.assemble_kernel(
            (REPO_ROOT / "kernels/agx/gemv_fp16_hand_notail.agx.s").read_text(encoding="utf-8")
        )
        self.assertEqual(len(gm_code), 362)
        self.assertEqual(gm_labels["vec_loop"], 0x00CE)
        self.assertEqual(gm_labels["exit"], 0x0160)
        gm_insns = [i for lst in agx_isa.disasm_binary(gm_code).values() for i in lst]
        self.assertEqual([i for i in gm_insns if i.mnemonic == "unknown"], [])


class TestDisassembler(unittest.TestCase):
    def test_unknown_opcode_never_fabricates(self) -> None:
        insns = agx_isa.disasm_region(bytes.fromhex("fe ca 0e 00 00 00"))
        self.assertEqual(len(insns), 2)
        self.assertEqual(insns[0].mnemonic, "unknown")
        self.assertEqual(insns[0].operands, "0xcafe")
        self.assertEqual(insns[1].mnemonic, "stop")

    def test_probe_add_const_on_device_binary(self) -> None:
        path = REPO_ROOT / "build/phase0/probe_add_const.agx"
        if not path.exists():
            self.skipTest("build/phase0/probe_add_const.agx not present")
        sections = agx_isa.disasm_binary(path.read_bytes())
        self.assertIn("_agc.main.constant_program", sections)
        self.assertIn("_agc.main", sections)
        all_insns = [i for lst in sections.values() for i in lst]
        self.assertEqual(len(all_insns), 13)
        self.assertEqual([i for i in all_insns if i.mnemonic == "unknown"], [])
        main_mnems = [i.mnemonic for i in sections["_agc.main"]]
        self.assertEqual(main_mnems, [
            "get_sr", "icmp", "if_exec", "device_load.f32", "wait",
            "fadd", "device_store.f32", "wait", "pop_exec", "stop",
        ])

    def test_gemv_fp16_simd_on_device_binary(self) -> None:
        path = REPO_ROOT / "build/phase2/gemv_fp16_simd.agx"
        if not path.exists():
            self.skipTest("build/phase2/gemv_fp16_simd.agx not present")
        sections = agx_isa.disasm_binary(path.read_bytes())
        all_insns = [i for lst in sections.values() for i in lst]
        self.assertEqual(len(all_insns), 67)
        self.assertEqual([i for i in all_insns if i.mnemonic == "unknown"], [])
        main = sections["_agc.main"]
        jumps = {i.offset: i.operands for i in main if i.mnemonic.startswith("jmp_exec_")}
        self.assertEqual(jumps, {
            0x005A: "0x01d0",
            0x00BC: "0x0130",
            0x0120: "0x00ce",
            0x014A: "0x01a0",
            0x0190: "0x0158",
        })
        self.assertTrue(any(i.mnemonic == "simd_sum" for i in main))
        self.assertTrue(any(i.mnemonic == "device_load.f16x4" for i in main))


class TestEntry06Rules(unittest.TestCase):
    def test_load_suffix_and_scoreboard_wait_comments(self) -> None:
        def cmt(hexs: str) -> str:
            return agx_isa.disasm_region(bytes.fromhex(hexs))[0].comment
        self.assertIn("load suffix", cmt("6800"))
        self.assertIn("load suffix", cmt("4600"))
        self.assertIn("scoreboard wait", cmt("6000"))

    def test_compact_fadd_is_short_form_of_register_fadd(self) -> None:
        compact = agx_isa.encode_fadd_compact(1, 1, 2)
        long_nolast = agx_isa.encode_fadd_reg(1, 1, 2, last_use=False)
        self.assertEqual(compact, bytes.fromhex("19031805"))
        self.assertEqual(long_nolast, compact[:2] + bytes([compact[2] | 0x04]) + compact[3:] + b"\x00\x00")
        self.assertEqual(agx_isa.encode_fadd_compact(5, 5, 6), bytes.fromhex("590b180d"))
        ins = agx_isa.disasm_region(compact)[0]
        self.assertEqual((ins.mnemonic, ins.size), ("fadd", 4))

    def test_gemv_load_suffixes_immediately_follow_loads(self) -> None:
        path = REPO_ROOT / "build/phase2/gemv_fp16_simd.agx"
        if not path.exists():
            self.skipTest("build/phase2/gemv_fp16_simd.agx not present")
        main = agx_isa.disasm_binary(path.read_bytes())["_agc.main"]
        for prev, cur in zip(main, main[1:]):
            if cur.mnemonic == "wait" and cur.raw[0] in (0x44, 0x46, 0x48, 0x64, 0x68):
                self.assertTrue(prev.mnemonic.startswith("device_load"), hex(cur.offset))


if __name__ == "__main__":
    unittest.main()
