"""Tests for splatgate v0.3.0 features: `pack-glb` (KHR_gaussian_splatting) and `hybrid-budget` (SG301-SG303)."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock
import zlib

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from splatgate import __version__
from splatgate.auditor import audit_asset
from splatgate.cli import main as cli_main
from splatgate.hybrid import (
    MIPMAP_MULTIPLIER,
    audit_hybrid_budget,
    render_hybrid_card_svg,
    render_hybrid_html,
    render_hybrid_json,
    render_hybrid_markdown,
)
from splatgate.packer import pack_ply_to_glb
from splatgate.parsers.gltf import GLB_CHUNK_BIN, GLB_CHUNK_JSON, GLB_MAGIC, _decode_glb
from splatgate.reporter import CSP_POLICY


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli_main(args)
    return rc, out.getvalue(), err.getvalue()


def _pad4(raw: bytes, pad: bytes = b"\x00") -> bytes:
    rem = len(raw) % 4
    return raw if rem == 0 else raw + pad * (4 - rem)


def _make_ply(
    rows: list[tuple[float, ...]],
    *,
    sh_degree: int = 0,
    fmt: str = "binary_little_endian",
) -> bytes:
    f_rest_n = {0: 0, 1: 9, 2: 24, 3: 45}[sh_degree]
    props = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
    props += [f"f_rest_{i}" for i in range(f_rest_n)]
    props += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    hdr_lines = [
        "ply",
        f"format {fmt} 1.0",
        f"element vertex {len(rows)}",
        *[f"property float {p}" for p in props],
        "end_header",
    ]
    hdr = ("\n".join(hdr_lines) + "\n").encode("ascii")
    if fmt == "ascii":
        body = ("\n".join(" ".join(str(v) for v in r) for r in rows) + "\n").encode("ascii")
        return hdr + body
    endian = "<" if fmt == "binary_little_endian" else ">"
    packer = struct.Struct(endian + "f" * len(props))
    return hdr + b"".join(packer.pack(*r) for r in rows)


def _make_png(width: int, height: int) -> bytes:
    def chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress((b"\x00" + b"\x80\x80\x80\xff" * width) * height, level=1)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _make_jpeg_sof0(width: int, height: int) -> bytes:
    # Minimal valid SOI + APP0 + SOF0 + EOI byte stream for header dimension decoding
    app0 = b"\xff\xe0" + struct.pack(">H", 7) + b"JFIF\x00"
    sof0_payload = struct.pack(">BHHB", 8, height, width, 3) + b"\x01\x11\x00\x02\x11\x00\x03\x11\x00"
    sof0 = b"\xff\xc0" + struct.pack(">H", len(sof0_payload) + 2) + sof0_payload
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


def _make_ktx2_header(width: int, height: int) -> bytes:
    # 12-byte identifier + 17 uint32 header fields (vkFormat=37 RGBA8, typeSize=1, pixelWidth, pixelHeight)
    return b"\xabKTX 20\xbb\r\n\x1a\n" + struct.pack("<IIII", 37, 1, width, height) + b"\x00" * 52


def _make_pbr_glb(
    *,
    min_pt: tuple[float, float, float] = (-0.5, 0.0, -0.5),
    max_pt: tuple[float, float, float] = (0.5, 1.0, 0.5),
    node_extra: dict | None = None,
    images_raw: list[tuple[str, str, bytes]] | None = None,
    include_minmax: bool = True,
) -> bytes:
    verts = [min_pt, (max_pt[0], min_pt[1], min_pt[2]), max_pt]
    pos_bytes = b"".join(struct.pack("<3f", *v) for v in verts)
    bin_parts: list[bytes] = []
    bvs: list[dict] = []

    def add_bv(raw: bytes) -> int:
        off = sum(len(p) for p in bin_parts)
        bin_parts.append(_pad4(raw, b"\x00"))
        idx = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        return idx

    bv_pos = add_bv(pos_bytes)
    images_json: list[dict] = []
    for name, mime, img_bytes in (images_raw or []):
        bv_img = add_bv(img_bytes)
        images_json.append({"name": name, "mimeType": mime, "bufferView": bv_img})

    pos_acc: dict = {"bufferView": bv_pos, "componentType": 5126, "count": 3, "type": "VEC3"}
    if include_minmax:
        pos_acc["min"] = list(min_pt)
        pos_acc["max"] = list(max_pt)

    node = {"name": "prop", "mesh": 0}
    if node_extra:
        node.update(node_extra)

    bin_blob = b"".join(bin_parts)
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node],
        "meshes": [{"name": "prop_mesh", "primitives": [{"mode": 4, "attributes": {"POSITION": 0}}]}],
        "accessors": [pos_acc],
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(bin_blob)}],
    }
    if images_json:
        doc["images"] = images_json

    j = _pad4(json.dumps(doc, separators=(",", ":")).encode("utf-8"), b" ")
    b = _pad4(bin_blob, b"\x00")
    total = 12 + 8 + len(j) + 8 + len(b)
    return (
        struct.pack("<4sII", GLB_MAGIC, 2, total)
        + struct.pack("<II", len(j), GLB_CHUNK_JSON)
        + j
        + struct.pack("<II", len(b), GLB_CHUNK_BIN)
        + b
    )


class TestV030Features(unittest.TestCase):
    def test_version_is_at_least_030(self) -> None:
        parts = tuple(int(p) for p in __version__.split(".")[:3])
        self.assertGreaterEqual(parts, (0, 3, 0))
        rc, out, _ = _run_cli(["--version"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.strip(), f"splatgate {__version__}")

    def test_pack_glb_structure_alignment_schema_and_round_trip_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_glb = Path(td) / "hero-sh0.glb"
            rc, out_json, err = _run_cli(
                [
                    "pack-glb",
                    str(ROOT / "examples" / "hero-splat-raw.ply"),
                    "--out",
                    str(out_glb),
                    "--sh-degree",
                    "0",
                    "--drop-nan",
                    "--drop-zero-quat",
                    "--normalize-quats",
                    "--max-scale-m",
                    "10",
                    "--format",
                    "json",
                ]
            )
            self.assertEqual(rc, 0, err)
            rep = json.loads(out_json)
            self.assertEqual(rep["command"], "pack-glb")
            self.assertEqual(rep["output"]["num_splats"], 156)
            self.assertEqual(rep["output"]["sh_degree"], 0)
            self.assertEqual(rep["actions"]["dropped_nan"], 2)
            self.assertEqual(rep["actions"]["dropped_zero_quat"], 1)
            self.assertEqual(rep["actions"]["dropped_scale"], 1)
            self.assertEqual(rep["actions"]["normalized_quats"], 2)
            self.assertGreater(rep["savings"]["pct_saved"], 70.0)

            # Verify raw GLB 2.0 container headers, 4-byte chunk alignment, and padding bytes
            raw = out_glb.read_bytes()
            self.assertEqual(raw[:4], b"glTF")
            ver, total_len = struct.unpack_from("<II", raw, 4)
            self.assertEqual(ver, 2)
            self.assertEqual(total_len, len(raw))
            self.assertEqual(len(raw) % 4, 0)

            j_len, j_type = struct.unpack_from("<II", raw, 12)
            self.assertEqual(j_type, GLB_CHUNK_JSON)
            self.assertEqual(j_len % 4, 0)
            b_off = 20 + j_len
            b_len, b_type = struct.unpack_from("<II", raw, b_off)
            self.assertEqual(b_type, GLB_CHUNK_BIN)
            self.assertEqual(b_len % 4, 0)
            self.assertEqual(b_off + 8 + b_len, total_len)

            # Verify KHR_gaussian_splatting schema & exact POSITION min/max bounds
            doc, _ = _decode_glb(raw)
            self.assertEqual(doc["extensionsUsed"], ["KHR_gaussian_splatting"])
            self.assertEqual(doc["extensionsRequired"], ["KHR_gaussian_splatting"])
            prim = doc["meshes"][0]["primitives"][0]
            self.assertEqual(prim["mode"], 0)
            self.assertIn("KHR_gaussian_splatting", prim["extensions"])
            attrs = prim["attributes"]
            for req in (
                "POSITION",
                "KHR_gaussian_splatting:ROTATION",
                "KHR_gaussian_splatting:SCALE",
                "KHR_gaussian_splatting:OPACITY",
                "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0",
            ):
                self.assertIn(req, attrs)
            pos_acc = doc["accessors"][attrs["POSITION"]]
            self.assertEqual(len(pos_acc["min"]), 3)
            self.assertEqual(len(pos_acc["max"]), 3)
            self.assertLess(pos_acc["min"][0], pos_acc["max"][0])
            for bv in doc["bufferViews"]:
                self.assertEqual(bv["byteOffset"] % 4, 0)

            # Round-trip splatgate check MUST pass cleanly with exit 0 and 0 findings!
            chk = audit_asset(out_glb, target="mobile-webgpu")
            self.assertEqual(chk["exit_code"], 0, chk)
            self.assertEqual(chk["summary"]["finding_count"], 0)
            self.assertEqual(chk["asset"]["num_splats"], 156)
            self.assertEqual(chk["asset"]["metadata"]["missing_position_bounds_count"], 0)

    def test_pack_glb_channel_major_sh_degrees_and_ply_variants(self) -> None:
        # Distinct channel-major SH-3: R=[10..24], G=[110..124], B=[210..224]
        r_ch = [10.0 + i for i in range(15)]
        g_ch = [110.0 + i for i in range(15)]
        b_ch = [210.0 + i for i in range(15)]
        sh3 = tuple(r_ch + g_ch + b_ch)
        row = (1.0, 2.0, -0.5, 0.25, 0.5, 0.75) + sh3 + (0.0, -3.5, -3.5, -3.5, 1.0, 0.0, 0.0, 0.0)

        with tempfile.TemporaryDirectory() as td:
            for fmt_name in ("ascii", "binary_little_endian", "binary_big_endian"):
                src = Path(td) / f"in_{fmt_name}.ply"
                src.write_bytes(_make_ply([row], sh_degree=3, fmt=fmt_name))

                dst_sh2 = Path(td) / f"out_{fmt_name}_sh2.glb"
                rep = pack_ply_to_glb(src, dst_sh2, sh_degree=2, normalize_quats=True)
                self.assertEqual(rep["output"]["sh_degree"], 2)
                doc, bin_blob = _decode_glb(dst_sh2.read_bytes())
                attrs = doc["meshes"][0]["primitives"][0]["attributes"]
                # SH-2 has 3 deg-1 + 5 deg-2 = 8 higher-order coefs
                self.assertIn("KHR_gaussian_splatting:SH_DEGREE_1_COEF_0", attrs)
                self.assertIn("KHR_gaussian_splatting:SH_DEGREE_1_COEF_2", attrs)
                self.assertIn("KHR_gaussian_splatting:SH_DEGREE_2_COEF_4", attrs)
                self.assertNotIn("KHR_gaussian_splatting:SH_DEGREE_3_COEF_0", attrs)

                # Verify channel-major RGB unpacking of SH_DEGREE_2_COEF_4 (basis idx 7 -> R=17, G=117, B=217)
                acc_idx = attrs["KHR_gaussian_splatting:SH_DEGREE_2_COEF_4"]
                bv = doc["bufferViews"][doc["accessors"][acc_idx]["bufferView"]]
                rgb = struct.unpack_from("<3f", bin_blob, bv["byteOffset"])
                self.assertEqual(rgb, (17.0, 117.0, 217.0))

                # Round-trip check against desktop-webgpu passes cleanly
                chk = audit_asset(dst_sh2, target="desktop-webgpu")
                self.assertEqual(chk["exit_code"], 0, chk)
                self.assertEqual(chk["asset"]["sh_degree"], 2)

            # Verify --format markdown & text on pack-glb
            src_le = Path(td) / "in_binary_little_endian.ply"
            rc_md, out_md, _ = _run_cli(["pack-glb", str(src_le), "--out", str(Path(td) / "m.glb"), "--sh-degree", "1", "--format", "markdown"])
            self.assertEqual(rc_md, 0)
            self.assertIn("# splatgate pack-glb Summary", out_md)
            rc_tx, out_tx, _ = _run_cli(["pack-glb", str(src_le), "--out", str(Path(td) / "t.glb"), "--sh-degree", "3", "--format", "text"])
            self.assertEqual(rc_tx, 0)
            self.assertIn("[PACKED]", out_tx)

    def test_pack_glb_create_only_refusal_and_fail_closed_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = ROOT / "examples" / "hero-splat-raw.ply"
            existing_file = Path(td) / "exists.glb"
            existing_file.write_bytes(b"SENTINEL")
            rc_f, _, err_f = _run_cli(["pack-glb", str(src), "--out", str(existing_file)])
            self.assertEqual(rc_f, 2)
            self.assertIn("E_OUTPUT_EXISTS", err_f)
            self.assertEqual(existing_file.read_bytes(), b"SENTINEL")

            existing_dir = Path(td) / "exists_dir.glb"
            existing_dir.mkdir()
            rc_d, _, err_d = _run_cli(["pack-glb", str(src), "--out", str(existing_dir)])
            self.assertEqual(rc_d, 2)
            self.assertIn("E_OUTPUT_EXISTS", err_d)

            # Empty output refused without creating file
            empty_glb = Path(td) / "empty.glb"
            rc_e, _, err_e = _run_cli(["pack-glb", str(src), "--out", str(empty_glb), "--max-scale-m", "0.0001"])
            self.assertEqual(rc_e, 2)
            self.assertIn("E_EMPTY_OUTPUT", err_e)
            self.assertFalse(empty_glb.exists())

            # Path traversal & symlink refusal -> exit 2
            rc_t, _, err_t = _run_cli(["pack-glb", "examples/../examples/hero-splat-raw.ply", "--out", str(Path(td) / "x.glb")])
            self.assertEqual(rc_t, 2)
            self.assertIn("E_PATH_TRAVERSAL", err_t)

            with mock.patch("splatgate.safety.is_symlink_or_reparse_point", return_value=True):
                rc_s, _, err_s = _run_cli(["pack-glb", str(src), "--out", str(Path(td) / "sym.glb")])
                self.assertEqual(rc_s, 2)
                self.assertIn("E_SYMLINK_REJECTED", err_s)

            # Non-.glb output or non-.ply input -> exit 2
            rc_ext1, _, _ = _run_cli(["pack-glb", str(src), "--out", str(Path(td) / "wrong.ply")])
            self.assertEqual(rc_ext1, 2)
            rc_ext2, _, _ = _run_cli(["pack-glb", str(ROOT / "examples" / "clean-splat.spz"), "--out", str(Path(td) / "x.glb")])
            self.assertEqual(rc_ext2, 2)

    def test_hybrid_budget_sg301_sg302_sg303_and_clean_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            packed = Path(td) / "hero-sh0.glb"
            pack_ply_to_glb(
                ROOT / "examples" / "hero-splat-raw.ply",
                packed,
                sh_degree=0,
                drop_nan=True,
                drop_zero_quat=True,
                normalize_quats=True,
                max_scale_m=10.0,
            )

            # 1. Clean pass with prop-aligned.glb on all 3 profiles
            for prof_name in ("mobile-webgpu-128m", "mobile-webgpu-256m", "desktop-webgpu"):
                rep_ok = audit_hybrid_budget(packed, ROOT / "examples" / "prop-aligned.glb", profile=prof_name)
                self.assertEqual(rep_ok["exit_code"], 0, rep_ok)
                self.assertEqual(rep_ok["summary"]["finding_count"], 0)
                self.assertEqual(rep_ok["pbr"]["texture_count"], 1)
                self.assertEqual(rep_ok["pbr"]["textures"][0]["width"], 512)
                self.assertEqual(rep_ok["pbr"]["textures"][0]["height"], 512)

            # Also passes with .spz splat input
            rep_spz = audit_hybrid_budget(ROOT / "examples" / "clean-splat.spz", ROOT / "examples" / "prop-aligned.glb")
            self.assertEqual(rep_spz["exit_code"], 0, rep_spz)

            # 2. SG302 on 1000x mm-vs-m prop-1000x.glb
            rep_1000x = audit_hybrid_budget(packed, ROOT / "examples" / "prop-1000x.glb", profile="mobile-webgpu-128m")
            self.assertEqual(rep_1000x["exit_code"], 1)
            self.assertEqual(list(rep_1000x["summary"]["counts_by_rule"].keys()), ["SG302"])
            self.assertGreater(rep_1000x["parity"]["scale_ratio"], 900.0)
            self.assertIn("1000x", rep_1000x["findings"][0]["message"])

            # 3. SG301 storage buffer cap breach & combined VRAM breach
            rep_stor = audit_hybrid_budget(
                packed,
                ROOT / "examples" / "prop-aligned.glb",
                max_storage_buffer_mib=0.05,  # packed splat storage is ~0.079 MiB
            )
            self.assertEqual(rep_stor["exit_code"], 1)
            self.assertIn("SG301", rep_stor["summary"]["counts_by_rule"])
            self.assertTrue(rep_stor["findings"][0]["measured"]["storage_over"])

            # 4. All three SG301 + SG302 + SG303 triggered together (mixed-misuse.glb lacks POSITION min/max)
            rep_all3 = audit_hybrid_budget(
                ROOT / "examples" / "mixed-misuse.glb",
                ROOT / "examples" / "prop-1000x.glb",
                max_total_vram_mib=4.0,
            )
            self.assertEqual(rep_all3["exit_code"], 1)
            self.assertEqual(set(rep_all3["summary"]["counts_by_rule"].keys()), {"SG301", "SG302", "SG303"})

            # 5. SG302 origin/center displacement & node matrix scale
            far_pbr = Path(td) / "far-pbr.glb"
            far_pbr.write_bytes(_make_pbr_glb(node_extra={"translation": [250.0, 0.0, 0.0]}))
            rep_far = audit_hybrid_budget(packed, far_pbr)
            self.assertEqual(rep_far["exit_code"], 1)
            self.assertIn("SG302", rep_far["summary"]["counts_by_rule"])
            self.assertGreater(rep_far["parity"]["center_offset_m"], 200.0)

            mat100_pbr = Path(td) / "mat100-pbr.glb"
            mat100 = [
                100.0, 0.0, 0.0, 0.0,
                0.0, 100.0, 0.0, 0.0,
                0.0, 0.0, 100.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ]
            mat100_pbr.write_bytes(_make_pbr_glb(node_extra={"matrix": mat100}))
            rep_mat = audit_hybrid_budget(packed, mat100_pbr)
            self.assertEqual(rep_mat["exit_code"], 1)
            self.assertIn("SG302", rep_mat["summary"]["counts_by_rule"])

    def test_hybrid_pbr_texture_decoders_png_jpeg_ktx2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pbr_multi = Path(td) / "multi-tex.glb"
            pbr_multi.write_bytes(
                _make_pbr_glb(
                    images_raw=[
                        ("albedo.png", "image/png", _make_png(256, 256)),
                        ("roughness.jpg", "image/jpeg", _make_jpeg_sof0(512, 256)),
                        ("normal.ktx2", "image/ktx2", _make_ktx2_header(1024, 512)),
                    ],
                    include_minmax=False,  # also tests fallback binary POSITION reading for PBR AABB!
                )
            )
            rep = audit_hybrid_budget(ROOT / "examples" / "clean-splat.spz", pbr_multi)
            self.assertEqual(rep["exit_code"], 0, rep)
            texs = rep["pbr"]["textures"]
            self.assertEqual(len(texs), 3)
            self.assertEqual((texs[0]["format"], texs[0]["width"], texs[0]["height"]), ("png", 256, 256))
            self.assertEqual((texs[1]["format"], texs[1]["width"], texs[1]["height"]), ("jpeg", 512, 256))
            self.assertEqual((texs[2]["format"], texs[2]["width"], texs[2]["height"]), ("ktx2", 1024, 512))
            expected_vram = (
                int(round(256 * 256 * 4 * MIPMAP_MULTIPLIER))
                + int(round(512 * 256 * 4 * MIPMAP_MULTIPLIER))
                + int(round(1024 * 512 * 4 * MIPMAP_MULTIPLIER))
            )
            self.assertEqual(rep["pbr"]["texture_vram_bytes"], expected_vram)

    def test_hybrid_budget_reports_csp_html_redaction_and_create_only_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "hybrid-out"
            rc, out_txt, err = _run_cli(
                [
                    "hybrid-budget",
                    str(ROOT / "examples" / "clean-splat.spz"),
                    "--pbr",
                    str(ROOT / "examples" / "prop-1000x.glb"),
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 1, err)
            self.assertIn("hybrid-budget-card.svg", out_txt)

            for fname in ("report.json", "report.md", "report.html", "hybrid-budget-card.svg"):
                self.assertTrue((out_dir / fname).is_file(), f"Missing {fname}")

            html_text = (out_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn(CSP_POLICY, html_text)
            self.assertNotIn("<script", html_text.lower())

            svg_text = (out_dir / "hybrid-budget-card.svg").read_text(encoding="utf-8")
            self.assertIn("<svg", svg_text)
            self.assertNotIn("<script", svg_text.lower())

            # Create-only refusal on existing --out directory -> exit 2
            rc_dup, _, err_dup = _run_cli(
                [
                    "hybrid-budget",
                    str(ROOT / "examples" / "clean-splat.spz"),
                    "--pbr",
                    str(ROOT / "examples" / "prop-aligned.glb"),
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc_dup, 2)
            self.assertIn("E_OUTPUT_EXISTS", err_dup)

            # Test --format markdown & --format html directly on stdout
            rc_md, out_md, _ = _run_cli(
                [
                    "hybrid-budget",
                    str(ROOT / "examples" / "clean-splat.spz"),
                    "--pbr",
                    str(ROOT / "examples" / "prop-aligned.glb"),
                    "--format",
                    "markdown",
                ]
            )
            self.assertEqual(rc_md, 0)
            self.assertIn("# splatgate Hybrid WebGPU Budget Report", out_md)

            rc_ht, out_ht, _ = _run_cli(
                [
                    "hybrid-budget",
                    str(ROOT / "examples" / "clean-splat.spz"),
                    "--pbr",
                    str(ROOT / "examples" / "prop-aligned.glb"),
                    "--format",
                    "html",
                ]
            )
            self.assertEqual(rc_ht, 0)
            self.assertIn(CSP_POLICY, out_ht)
            self.assertNotIn("<script", out_ht.lower())

            # Test host-path & secret redaction + XSS escaping across all 4 hybrid renderers
            tok_sk = "sk" + "-syntheticHybridKey987654"
            tok_ghp = "ghp" + "_syntheticHybridToken98765"
            rep = audit_hybrid_budget(ROOT / "examples" / "clean-splat.spz", ROOT / "examples" / "prop-1000x.glb")
            rep["splat"]["path"] = r"C:\Users\alice\\" + tok_sk + r"\<script>x</script>.spz"
            rep["pbr"]["path"] = "/home/bob/" + tok_ghp + "/prop.glb"

            for label, rendered in (
                ("json", render_hybrid_json(rep)),
                ("md", render_hybrid_markdown(rep)),
                ("html", render_hybrid_html(rep)),
                ("svg", render_hybrid_card_svg(rep)),
            ):
                self.assertNotIn("alice", rendered, label)
                self.assertNotIn("bob", rendered, label)
                self.assertNotIn("sk-synthetic", rendered, label)
                self.assertNotIn("ghp_synthetic", rendered, label)
                expected_home = "&lt;USER_HOME&gt;" if label in ("html", "svg") else "<USER_HOME>"
                expected_sec = "&lt;REDACTED_SECRET&gt;" if label in ("html", "svg") else "<REDACTED_SECRET>"
                self.assertIn(expected_home, rendered, label)
                self.assertIn(expected_sec, rendered, label)
                if label in ("html", "svg"):
                    self.assertNotIn("<script>", rendered, label)

    def test_hybrid_budget_unable_exit_2_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Non-.glb --pbr -> exit 2
            bad_pbr = Path(td) / "prop.obj"
            bad_pbr.write_text("v 0 0 0\n", encoding="utf-8")
            rc1, _, err1 = _run_cli(["hybrid-budget", str(ROOT / "examples" / "clean-splat.spz"), "--pbr", str(bad_pbr)])
            self.assertEqual(rc1, 2)
            self.assertIn("E_UNSUPPORTED_FORMAT", err1)

            # Invalid --max-scale-ratio (< 1.0) -> exit 2
            rc2, _, err2 = _run_cli(
                [
                    "hybrid-budget",
                    str(ROOT / "examples" / "clean-splat.spz"),
                    "--pbr",
                    str(ROOT / "examples" / "prop-aligned.glb"),
                    "--max-scale-ratio",
                    "0.5",
                ]
            )
            self.assertEqual(rc2, 2)
            self.assertIn("E_INVALID_ARGS", err2)

            # Empty PBR GLB (no meshes) -> E_NO_PBR_GEOMETRY exit 2
            empty_doc = {"asset": {"version": "2.0"}, "meshes": []}
            j = _pad4(json.dumps(empty_doc, separators=(",", ":")).encode("utf-8"), b" ")
            empty_glb = Path(td) / "empty.glb"
            empty_glb.write_bytes(
                struct.pack("<4sII", GLB_MAGIC, 2, 20 + len(j))
                + struct.pack("<II", len(j), GLB_CHUNK_JSON)
                + j
            )
            rc3, _, err3 = _run_cli(
                ["hybrid-budget", str(ROOT / "examples" / "clean-splat.spz"), "--pbr", str(empty_glb)]
            )
            self.assertEqual(rc3, 2)
            self.assertIn("E_NO_PBR_GEOMETRY", err3)


if __name__ == "__main__":
    unittest.main()
