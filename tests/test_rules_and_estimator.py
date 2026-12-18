"""Tests for SG101-SG204 rules, target profiles, contracts, --fail-on, and estimate-savings."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

from splatgate.auditor import audit_asset
from splatgate.errors import UnableError
from splatgate.vram import estimate_savings_file, estimate_vram_breakdown

ROOT = Path(__file__).resolve().parent.parent


def _write_ply(path: Path, rows: list[tuple[float, ...]], *, sh_degree: int = 0) -> None:
    f_rest_cnt = {0: 0, 1: 9, 2: 24, 3: 45}[sh_degree]
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(rows)}",
        "property float x",
        "property float y",
        "property float z",
        "property float f_dc_0",
        "property float f_dc_1",
        "property float f_dc_2",
    ] + [f"property float f_rest_{i}" for i in range(f_rest_cnt)] + [
        "property float opacity",
        "property float scale_0",
        "property float scale_1",
        "property float scale_2",
        "property float rot_0",
        "property float rot_1",
        "property float rot_2",
        "property float rot_3",
        "end_header",
    ]
    fmt = struct.Struct("<" + "f" * (14 + f_rest_cnt))
    body = b"".join(fmt.pack(*(r[:6] + (0.0,) * f_rest_cnt + r[6:])) for r in rows)
    path.write_bytes(("\n".join(header) + "\n").encode("ascii") + body)


class TestRulesAndEstimator(unittest.TestCase):
    def test_bundled_broken_ply_triggers_all_8_rules_with_custom_contract(self) -> None:
        rep = audit_asset(
            ROOT / "examples" / "broken-splat.ply",
            target="mobile-webgpu",
            contract_path=ROOT / "examples" / "custom-contract.json",
        )
        self.assertEqual(rep["exit_code"], 1)
        expected = {"SG101", "SG102", "SG103", "SG104", "SG201", "SG202", "SG203", "SG204"}
        self.assertEqual(set(rep["summary"]["counts_by_rule"].keys()), expected)

    def test_bundled_mixed_misuse_glb_and_clean_spz(self) -> None:
        mixed = audit_asset(ROOT / "examples" / "mixed-misuse.glb", target="mobile-webgpu")
        self.assertEqual(mixed["exit_code"], 1)
        self.assertEqual(mixed["summary"]["counts_by_rule"]["SG204"], 2)
        self.assertEqual(mixed["summary"]["counts_by_rule"]["SG203"], 1)
        self.assertEqual(mixed["summary"]["counts_by_rule"]["SG102"], 1)

        clean = audit_asset(ROOT / "examples" / "clean-splat.spz", target="mobile-webgpu")
        self.assertEqual(clean["exit_code"], 0)
        self.assertEqual(clean["summary"]["finding_count"], 0)

    def test_target_profile_sh_caps_differ_across_xr_mobile_desktop(self) -> None:
        clean_row = (0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, -3.9, -3.9, -3.9, 1.0, 0.0, 0.0, 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            p_sh1 = Path(tmp) / "sh1.ply"
            _write_ply(p_sh1, [clean_row] * 8, sh_degree=1)
            # xr-standalone caps SH at 0 -> fails SG203
            r_xr = audit_asset(p_sh1, target="xr-standalone")
            self.assertEqual(r_xr["exit_code"], 1)
            self.assertIn("SG203", r_xr["summary"]["counts_by_rule"])
            # mobile-webgpu allows SH-1 -> passes
            r_mob = audit_asset(p_sh1, target="mobile-webgpu")
            self.assertEqual(r_mob["exit_code"], 0)

            p_sh3 = Path(tmp) / "sh3.ply"
            _write_ply(p_sh3, [clean_row] * 8, sh_degree=3)
            # mobile-webgpu fails SG203 (high), desktop-webgpu allows SH-3 -> passes
            r_mob3 = audit_asset(p_sh3, target="mobile-webgpu")
            self.assertEqual(r_mob3["exit_code"], 1)
            self.assertIn("SG203", r_mob3["summary"]["counts_by_rule"])
            r_desk3 = audit_asset(p_sh3, target="desktop-webgpu")
            self.assertEqual(r_desk3["exit_code"], 0)

    def test_fail_on_severity_threshold(self) -> None:
        # SG104 alone has medium severity -> passes under --fail-on high, fails under --fail-on medium
        shifted_row = (120.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, -3.9, -3.9, -3.9, 1.0, 0.0, 0.0, 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "shifted.ply"
            _write_ply(p, [shifted_row] * 4, sh_degree=0)
            rep_med = audit_asset(p, target="mobile-webgpu", fail_on="medium")
            self.assertEqual(rep_med["exit_code"], 1)
            self.assertEqual(list(rep_med["summary"]["counts_by_rule"].keys()), ["SG104"])

            rep_high = audit_asset(p, target="mobile-webgpu", fail_on="high")
            self.assertEqual(rep_high["exit_code"], 0)
            self.assertEqual(rep_high["summary"]["finding_count"], 1)
            self.assertEqual(rep_high["summary"]["blocking_count"], 0)

    def test_sg103_needle_only_vs_exploded_scale(self) -> None:
        needle = (0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, -1.0, -6.5, -6.5, 1.0, 0.0, 0.0, 0.0)  # ratio exp(5.5)=244.7x
        exploded = (0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 60.0, 60.0, 60.0, 1.0, 0.0, 0.0, 0.0)  # overflow-safe log=60
        with tempfile.TemporaryDirectory() as tmp:
            p_n = Path(tmp) / "needle.ply"
            _write_ply(p_n, [needle], sh_degree=0)
            rep_n = audit_asset(p_n, target="mobile-webgpu")
            self.assertEqual(rep_n["findings"][0]["rule_id"], "SG103")
            self.assertEqual(rep_n["findings"][0]["severity"], "medium")

            p_e = Path(tmp) / "exploded.ply"
            _write_ply(p_e, [exploded], sh_degree=0)
            rep_e = audit_asset(p_e, target="mobile-webgpu")
            self.assertEqual(rep_e["findings"][0]["rule_id"], "SG103")
            self.assertEqual(rep_e["findings"][0]["severity"], "high")
            self.assertEqual(rep_e["health"]["scale_max_linear_m"], "inf")

    def test_invalid_contract_exits_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps({"schema_version": 1, "unknown_key": 123}), encoding="utf-8")
            with self.assertRaises(UnableError) as ctx:
                audit_asset(ROOT / "examples" / "clean-splat.spz", contract_path=bad)
            self.assertEqual(ctx.exception.exit_code, 2)
            self.assertEqual(ctx.exception.code, "E_INVALID_CONTRACT")

    def test_vram_breakdown_and_estimate_savings_math(self) -> None:
        v3 = estimate_vram_breakdown(250_000, 3)
        v0 = estimate_vram_breakdown(250_000, 0)
        self.assertEqual(v3["base_splat_buffer_bytes"], 250_000 * 64)
        self.assertEqual(v3["sh_rest_buffer_bytes"], 250_000 * 180)
        self.assertEqual(v0["sh_rest_buffer_bytes"], 0)
        self.assertGreater(v3["total_vram_bytes"], 64 * 1024 * 1024)
        self.assertLess(v0["total_vram_bytes"], 64 * 1024 * 1024)

        sav = estimate_savings_file(ROOT / "examples" / "broken-splat.ply", strip_sh_degree=0)
        self.assertEqual(sav["exit_code"], 0)
        self.assertEqual(sav["current"]["sh_degree"], 3)
        self.assertEqual(sav["projected"]["effective_sh_degree"], 0)
        self.assertEqual(sav["projected"]["vram_saved_bytes"], 120 * 180)
        self.assertGreater(sav["projected"]["payload_saved_spz_stripped_pct"], 80.0)

        sav1 = estimate_savings_file(ROOT / "examples" / "broken-splat.ply", strip_sh_degree=1)
        self.assertEqual(sav1["projected"]["vram_saved_bytes"], 120 * (180 - 36))


if __name__ == "__main__":
    unittest.main()
