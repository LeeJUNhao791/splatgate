"""Tests for splatgate v0.2.0 features: SPZ v4 header/TOC, SH-4, SPZ overflow, --fast, strip, hints, action.yml."""

from __future__ import annotations

import ast
import gzip
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from splatgate import __version__
from splatgate.auditor import audit_asset
from splatgate.cli import main as cli_main
from splatgate.errors import UnableError
from splatgate.parsers.spz import SPZ_MAGIC, parse_spz_v4_header_and_toc
from splatgate.vram import estimate_vram_breakdown

_ENV_SRC = str(SRC)


def _make_spz_v4(
    *,
    num_points: int = 100,
    sh_degree: int = 4,
    fractional_bits: int = 12,
    flags: int = 0x3,
    num_streams: int = 6,
    extensions: list[tuple[int, bytes]] | None = None,
    stream_entries: list[tuple[bytes, int]] | None = None,
    reserved: bytes = b"\x00" * 12,
    toc_offset_override: int | None = None,
) -> bytes:
    ext_blob = b"".join(struct.pack("<II", etype, len(epay)) + epay for etype, epay in (extensions or []))
    toc_offset = 32 + len(ext_blob) if toc_offset_override is None else toc_offset_override
    if stream_entries is None:
        stream_entries = [(b"zstd_dummy", 100) for _ in range(num_streams)]
    header = struct.pack(
        "<IIIBBBBI12s",
        SPZ_MAGIC,
        4,
        num_points,
        sh_degree,
        fractional_bits,
        flags,
        num_streams,
        toc_offset,
        reserved,
    )
    toc = b"".join(struct.pack("<QQ", len(cbytes), usz) for cbytes, usz in stream_entries)
    payload = b"".join(cbytes for cbytes, _ in stream_entries)
    return header + ext_blob + toc + payload


def _make_spz_v2_overflow(*, rot_bytes: tuple[int, int, int], scale_bytes: tuple[int, int, int] = (112, 112, 112)) -> bytes:
    header = struct.pack("<IIIBBBB", SPZ_MAGIC, 2, 1, 0, 12, 0, 0)
    pos = b"\x00" * 9
    alpha = bytes([255])
    color = bytes([128, 128, 128])
    scale = bytes(scale_bytes)
    rot = bytes(rot_bytes)
    return gzip.compress(header + pos + alpha + color + scale + rot)


def _pack_v3_rot_overflow(m0: int, n0: int, m1: int, n1: int, m2: int, n2: int, largest_idx: int = 3) -> int:
    c0 = (n0 << 9) | m0
    c1 = (n1 << 9) | m1
    c2 = (n2 << 9) | m2
    return (largest_idx << 30) | (c0 << 20) | (c1 << 10) | c2


def _make_spz_v3_overflow(packed_rot: int) -> bytes:
    header = struct.pack("<IIIBBBB", SPZ_MAGIC, 3, 1, 0, 12, 0, 0)
    pos = b"\x00" * 9
    alpha = bytes([255])
    color = bytes([128, 128, 128])
    scale = bytes([112, 112, 112])
    rot = struct.pack("<I", packed_rot)
    return gzip.compress(header + pos + alpha + color + scale + rot)


def _make_ply_binary(
    rows: list[tuple[float, ...]],
    *,
    sh_degree: int = 0,
    big_endian: bool = False,
) -> bytes:
    f_rest_n = {0: 0, 1: 9, 2: 24, 3: 45, 4: 72}[sh_degree]
    props = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
    props += [f"f_rest_{i}" for i in range(f_rest_n)]
    props += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    fmt = "binary_big_endian" if big_endian else "binary_little_endian"
    endian = ">" if big_endian else "<"
    hdr = (
        "\n".join(
            [
                "ply",
                f"format {fmt} 1.0",
                f"element vertex {len(rows)}",
                *[f"property float {p}" for p in props],
                "end_header",
            ]
        )
        + "\n"
    )
    packer = struct.Struct(endian + "f" * len(props))
    body = b"".join(packer.pack(*r) for r in rows)
    return hdr.encode("ascii") + body


class TestV020Features(unittest.TestCase):
    def test_version_is_at_least_020(self) -> None:
        parts = tuple(int(p) for p in __version__.split(".")[:3])
        self.assertGreaterEqual(parts, (0, 2, 0))

    def test_pure_stdlib_imports_only(self) -> None:
        stdlib = set(sys.stdlib_module_names)
        for py in (SRC / "splatgate").rglob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top not in ("splatgate", "compression", "zstandard"):
                            self.assertIn(top, stdlib, f"Non-stdlib import `{top}` in {py}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if top not in ("splatgate", "compression", "zstandard"):
                        self.assertIn(top, stdlib, f"Non-stdlib import `{top}` in {py}")

    def test_spz_v4_header_ilv_toc_and_fail_closed_exit_2(self) -> None:
        blob = _make_spz_v4(
            num_points=500,
            sh_degree=4,
            extensions=[(0x00010002, b"extdata"), (0x00020001, b"abc")],
            stream_entries=[(b"a" * 20, 40), (b"b" * 30, 60)],
            num_streams=2,
        )
        meta = parse_spz_v4_header_and_toc(blob)
        self.assertEqual(meta["spz_version"], 4)
        self.assertEqual(meta["num_points"], 500)
        self.assertEqual(meta["sh_degree"], 4)
        self.assertEqual(meta["num_streams"], 2)
        self.assertEqual(meta["extension_count"], 2)
        self.assertEqual(meta["total_compressed_stream_bytes"], 50)
        self.assertEqual(meta["decompressed_bytes"], 100)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "scene-v4.spz"
            p.write_bytes(blob)
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc = cli_main(["check", str(p), "--format", "json"])
            self.assertEqual(rc, 2)
            payload = json.loads(out_buf.getvalue())
            self.assertEqual(payload["error"]["code"], "E_ZSTD_UNAVAILABLE")
            self.assertIn("500 points", payload["error"]["message"])
            self.assertIn("SH-4", payload["error"]["message"])

        # Corrupt reserved bytes & decompression-bomb TOC
        with self.assertRaises(UnableError) as ctx:
            parse_spz_v4_header_and_toc(_make_spz_v4(reserved=b"\x01" + b"\x00" * 11))
        self.assertEqual(ctx.exception.code, "E_CORRUPT_SPZ")

        with self.assertRaises(UnableError) as ctx2:
            parse_spz_v4_header_and_toc(_make_spz_v4(num_streams=1, stream_entries=[(b"x", 1024 * 1024 * 1024)]))
        self.assertEqual(ctx2.exception.code, "E_DECOMPRESSED_TOO_LARGE")

        with self.assertRaises(UnableError) as ctx3:
            parse_spz_v4_header_and_toc(_make_spz_v4(toc_offset_override=99999))
        self.assertEqual(ctx3.exception.code, "E_CORRUPT_SPZ")

    def test_spz_v2_and_v3_quat_overflow_and_scale_saturation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # v2: (255, 255, 255) -> qx=qy=qz=+1.0 -> sum_sq=3.0 (massive overflow!) + scale sat 0 & 255
            p2 = Path(td) / "bad-v2.spz"
            p2.write_bytes(_make_spz_v2_overflow(rot_bytes=(255, 255, 255), scale_bytes=(0, 112, 255)))
            rep2 = audit_asset(p2, target="mobile-webgpu")
            self.assertEqual(rep2["exit_code"], 1)
            rules2 = {f["rule_id"] for f in rep2["findings"]}
            self.assertIn("SG102", rules2)
            self.assertIn("SG103", rules2)
            self.assertEqual(rep2["asset"]["metadata"]["spz_quat_overflow_count"], 1)
            self.assertGreater(rep2["asset"]["metadata"]["spz_quat_max_sum_sq"], 2.9)
            self.assertEqual(rep2["asset"]["metadata"]["spz_scale_sat_zero_count"], 1)
            self.assertEqual(rep2["asset"]["metadata"]["spz_scale_sat_max_count"], 1)
            self.assertTrue(any("spz_overflow" in s for s in rep2["health"]["quat_samples"]))

            # v3: three components near +0.7071 -> sum_sq ~ 1.5 -> norm ~ 1.2247 > 1.05
            p3 = Path(td) / "bad-v3.spz"
            p3.write_bytes(_make_spz_v3_overflow(_pack_v3_rot_overflow(511, 0, 511, 0, 511, 0)))
            rep3 = audit_asset(p3, target="mobile-webgpu")
            self.assertEqual(rep3["exit_code"], 1)
            self.assertIn("SG102", {f["rule_id"] for f in rep3["findings"]})
            self.assertEqual(rep3["asset"]["metadata"]["spz_quat_overflow_count"], 1)

    def test_sh4_ply_and_vram_accounting(self) -> None:
        vram4 = estimate_vram_breakdown(1000, 4)
        self.assertEqual(vram4["sh_rest_buffer_bytes"], 1000 * 72 * 4)

        row = (0.0, 0.0, 0.0, 0.5, 0.5, 0.5) + (0.01,) * 72 + (1.0, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sh4.ply"
            p.write_bytes(_make_ply_binary([row], sh_degree=4))
            rep = audit_asset(p, target="desktop-webgpu")
            self.assertEqual(rep["asset"]["sh_degree"], 4)
            self.assertEqual(rep["exit_code"], 1)
            self.assertIn("SG203", {f["rule_id"] for f in rep["findings"]})
            # Check exact negative log-scale max linear_m = exp(-3.0)
            self.assertAlmostEqual(rep["health"]["scale_max_linear_m"], 0.049787, places=5)
            self.assertAlmostEqual(rep["health"]["scale_max_aspect_ratio"], 1.0, places=4)

            # Custom contract allowing max_sh_degree=4 passes!
            c = Path(td) / "c-sh4.json"
            c.write_text(json.dumps({"target": "desktop-webgpu", "max_sh_degree": 4}), encoding="utf-8")
            rep_ok = audit_asset(p, contract_path=c)
            self.assertEqual(rep_ok["exit_code"], 0)

    def test_fast_sampled_mode_and_report_disclosure(self) -> None:
        good_row = (0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "big.ply"
            p.write_bytes(_make_ply_binary([good_row] * 2500, sh_degree=0))
            out_dir = Path(td) / "rep"
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc = cli_main(["check", str(p), "--fast", "--sample-cap", "250", "--out", str(out_dir), "--format", "json"])
            self.assertEqual(rc, 0)
            rep = json.loads(out_buf.getvalue())
            self.assertEqual(rep["scan_mode"], "fast_sampled")
            self.assertEqual(rep["sampled_splats"], 250)
            self.assertEqual(rep["sample_stride"], 10)
            self.assertIn("fast_sampled", (out_dir / "report.md").read_text(encoding="utf-8"))
            self.assertIn("fast_sampled", (out_dir / "report.html").read_text(encoding="utf-8"))

            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_bad = cli_main(["check", str(p), "--fast", "--sample-cap", "0"])
            self.assertEqual(rc_bad, 2)

    def test_strip_channel_major_sh_repair_and_guards(self) -> None:
        # Channel-major SH-3: R=[100..114], G=[200..214], B=[300..314]
        r_ch = [100.0 + i for i in range(15)]
        g_ch = [200.0 + i for i in range(15)]
        b_ch = [300.0 + i for i in range(15)]
        sh3_vals = tuple(r_ch + g_ch + b_ch)

        row_unnorm = (0.0, 0.0, 0.0, 0.5, 0.5, 0.5) + sh3_vals + (1.0, -3.0, -3.0, -3.0, 2.0, 0.0, 0.0, 0.0)
        row_nan = (float("nan"), 0.0, 0.0, 0.5, 0.5, 0.5) + sh3_vals + (1.0, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0)
        row_zero_q = (0.0, 0.0, 0.0, 0.5, 0.5, 0.5) + sh3_vals + (1.0, -3.0, -3.0, -3.0, 0.0, 0.0, 0.0, 0.0)
        row_big_scale = (0.0, 0.0, 0.0, 0.5, 0.5, 0.5) + sh3_vals + (1.0, 4.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0)

        with tempfile.TemporaryDirectory() as td:
            src_be = Path(td) / "dirty-be.ply"
            src_be.write_bytes(_make_ply_binary([row_unnorm, row_nan, row_zero_q, row_big_scale], sh_degree=3, big_endian=True))
            dst = Path(td) / "clean-sh1.ply"

            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc = cli_main(
                    [
                        "strip",
                        str(src_be),
                        "--out",
                        str(dst),
                        "--sh-degree",
                        "1",
                        "--drop-nan",
                        "--drop-zero-quat",
                        "--normalize-quats",
                        "--max-scale-m",
                        "10.0",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            res = json.loads(out_buf.getvalue())
            self.assertEqual(res["output"]["num_splats"], 1)
            self.assertEqual(res["output"]["sh_degree"], 1)
            self.assertEqual(res["actions"]["dropped_nan"], 1)
            self.assertEqual(res["actions"]["dropped_zero_quat"], 1)
            self.assertEqual(res["actions"]["dropped_scale"], 1)
            self.assertEqual(res["actions"]["normalized_quats"], 1)

            # Verify channel-major SH-1 slice kept EXACTLY R[0:3], G[0:3], B[0:3] and normalized quat!
            raw = dst.read_bytes()
            marker = b"end_header\n"
            body = raw[raw.index(marker) + len(marker) :]
            vals = struct.unpack("<" + "f" * (6 + 9 + 1 + 3 + 4), body)
            self.assertEqual(vals[6:15], (100.0, 101.0, 102.0, 200.0, 201.0, 202.0, 300.0, 301.0, 302.0))
            self.assertAlmostEqual(vals[-4], 1.0, places=5)

            # Re-auditing stripped output MUST PASS (exit 0)!
            self.assertEqual(audit_asset(dst, target="mobile-webgpu")["exit_code"], 0)

            # Create-only refusal on existing --out (exit 2)
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_exists = cli_main(["strip", str(src_be), "--out", str(dst)])
            self.assertEqual(rc_exists, 2)
            self.assertIn("E_OUTPUT_EXISTS", err_buf.getvalue())

            # All splats dropped -> E_EMPTY_OUTPUT (exit 2) and output NOT created
            dst_empty = Path(td) / "empty.ply"
            err_empty = io.StringIO()
            with redirect_stderr(err_empty):
                rc_empty = cli_main(["strip", str(src_be), "--out", str(dst_empty), "--max-scale-m", "0.0001"])
            self.assertEqual(rc_empty, 2)
            self.assertIn("E_EMPTY_OUTPUT", err_empty.getvalue())
            self.assertFalse(dst_empty.exists())

            # Non-.ply input refused (exit 2)
            err_fmt = io.StringIO()
            with redirect_stderr(err_fmt):
                rc_fmt = cli_main(["strip", str(ROOT / "examples" / "clean-splat.spz"), "--out", str(Path(td) / "x.ply")])
            self.assertEqual(rc_fmt, 2)

            # Strip bundled ASCII broken-splat.ply -> clean binary LE SH-0
            dst_ascii = Path(td) / "from-ascii.ply"
            rc_ascii = cli_main(
                [
                    "strip",
                    str(ROOT / "examples" / "broken-splat.ply"),
                    "--out",
                    str(dst_ascii),
                    "--sh-degree",
                    "0",
                    "--drop-nan",
                    "--drop-zero-quat",
                    "--normalize-quats",
                    "--max-scale-m",
                    "10.0",
                ]
            )
            self.assertEqual(rc_ascii, 0)
            self.assertTrue(dst_ascii.exists())
            self.assertLess(dst_ascii.stat().st_size, (ROOT / "examples" / "broken-splat.ply").stat().st_size)

    def test_known_unsupported_format_hints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for ext in (".splat", ".ksplat", ".sog"):
                p = Path(td) / f"sample{ext}"
                p.write_bytes(b"\x00" * 64)
                err_buf = io.StringIO()
                with redirect_stderr(err_buf):
                    rc = cli_main(["check", str(p)])
                self.assertEqual(rc, 2)
                self.assertIn(ext, err_buf.getvalue())
                self.assertIn("E_UNSUPPORTED_FORMAT", err_buf.getvalue())

    def test_action_yml_present_and_well_formed(self) -> None:
        action = (ROOT / "action.yml").read_text(encoding="utf-8")
        self.assertIn('using: "composite"', action)
        self.assertIn("actions/setup-python@v5", action)
        self.assertIn("python -B -m splatgate", action)
        self.assertIn("GITHUB_STEP_SUMMARY", action)
        self.assertIn("mktemp", action)
        home_user = Path.home().name.lower()
        if len(home_user) >= 3:
            self.assertNotIn(home_user, action.lower())


if __name__ == "__main__":
    unittest.main()
