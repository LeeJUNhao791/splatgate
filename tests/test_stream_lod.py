"""Comprehensive unit tests for splatgate v0.4.0 `stream-lod` (SG401-SG403)."""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import tomllib
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from splatgate import __version__
from splatgate.cli import main as cli_main
from splatgate.packer import pack_ply_to_glb
from splatgate.reporter import CSP_POLICY
from splatgate.stream_lod import (
    STREAM_LOD_PROFILES,
    audit_stream_lod,
    render_stream_lod_card_svg,
    render_stream_lod_html,
    render_stream_lod_json,
    render_stream_lod_markdown,
)


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli_main(args)
    return rc, out.getvalue(), err.getvalue()


def _make_ply_bytes(
    count: int,
    *,
    sh_degree: int = 0,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    half_extent: float = 0.4,
    inject_nan: bool = False,
) -> bytes:
    f_rest_n = {0: 0, 1: 9, 2: 24, 3: 45}[sh_degree]
    props = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
    props += [f"f_rest_{i}" for i in range(f_rest_n)]
    props += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    hdr = (
        "\n".join(
            [
                "ply",
                "format binary_little_endian 1.0",
                f"element vertex {count}",
                *[f"property float {p}" for p in props],
                "end_header",
            ]
        )
        + "\n"
    ).encode("ascii")
    packer = struct.Struct("<" + "f" * len(props))
    rest = (0.01,) * f_rest_n
    cx, cy, cz = center

    if count > 500 and not inject_nan:
        r0 = packer.pack(
            cx - half_extent, cy - half_extent, cz - half_extent, 0.4, 0.5, 0.6, *rest, 1.5, -3.9, -3.9, -3.9, 1.0, 0.0, 0.0, 0.0
        )
        r1 = packer.pack(
            cx + half_extent, cy + half_extent, cz + half_extent, 0.4, 0.5, 0.6, *rest, 1.5, -3.9, -3.9, -3.9, 1.0, 0.0, 0.0, 0.0
        )
        h = count // 2
        return hdr + r0 * h + r1 * (count - h)

    buf = bytearray()
    for i in range(count):
        t = (i / float(max(count - 1, 1))) * 2.0 - 1.0
        x = float("nan") if (inject_nan and i == 0) else (cx + t * half_extent)
        y = cy + t * half_extent * 0.5
        z = cz - t * half_extent * 0.5
        row = (x, y, z, 0.4, 0.5, 0.6) + rest + (1.5, -3.9, -3.9, -3.9, 1.0, 0.0, 0.0, 0.0)
        buf.extend(packer.pack(*row))
    return hdr + bytes(buf)


def _make_spz_v2_bytes(count: int, *, radius: float = 0.8) -> bytes:
    fb = 12
    sf = float(1 << fb)
    header = struct.pack("<IIIBBBB", 0x5053474E, 2, count, 0, fb, 1, 0)
    pos = bytearray(count * 9)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(count):
        y = 1.0 - (i / float(max(count - 1, 1))) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        th = golden * i
        coords = (math.cos(th) * r * radius, y * radius, math.sin(th) * r * radius)
        base = i * 9
        for axis, val in enumerate(coords):
            iv = max(-0x800000, min(0x7FFFFF, int(round(val * sf))))
            uv = iv & 0xFFFFFF
            pos[base + axis * 3] = uv & 0xFF
            pos[base + axis * 3 + 1] = (uv >> 8) & 0xFF
            pos[base + axis * 3 + 2] = (uv >> 16) & 0xFF
    raw = (
        header
        + bytes(pos)
        + bytes([220] * count)
        + bytes([140, 180, 210] * count)
        + bytes([98, 98, 98] * count)
        + bytes([128, 128, 128] * count)
    )
    return gzip.compress(raw, compresslevel=6, mtime=0)


class TestStreamLodV040(unittest.TestCase):
    def test_version_040_synced_across_package_cli_and_pyproject(self) -> None:
        self.assertEqual(__version__, "0.4.0")
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(pyproject["project"]["version"], "0.4.0")
        rc, out, _ = _run_cli(["--version"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.strip(), "splatgate 0.4.0")

    def test_bundled_stream_ready_and_broken_tilesets(self) -> None:
        rc_ok, out_ok, err_ok = _run_cli(
            ["stream-lod", str(ROOT / "examples" / "stream-ready-tileset.json"), "--format", "json"]
        )
        self.assertEqual(rc_ok, 0, err_ok)
        rep_ok = json.loads(out_ok)
        self.assertEqual(rep_ok["status"], "pass")
        self.assertEqual(rep_ok["manifest"]["schema"], "tileset_3dtiles")
        self.assertEqual(rep_ok["summary"]["finding_count"], 0)

        rc_bad, out_bad, _ = _run_cli(
            [
                "stream-lod",
                str(ROOT / "examples" / "stream-broken-tileset.json"),
                "--max-entry-mb",
                "0.02",
                "--vram-budget-mb",
                "0.05",
                "--format",
                "json",
            ]
        )
        self.assertEqual(rc_bad, 1)
        rep_bad = json.loads(out_bad)
        self.assertEqual(set(rep_bad["summary"]["counts_by_rule"].keys()), {"SG401", "SG402", "SG403"})

    def test_3dtiles_directory_discovery_ply_spz_glb_and_box_sphere_aabb_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            scene = Path(td) / "scene"
            chunks_dir = scene / "chunks"
            chunks_dir.mkdir(parents=True)

            # Tier 0: SPZ v2 (100 splats, SH-0, sphere radius 0.8 <= declared sphere 0.85)
            (chunks_dir / "lod0.spz").write_bytes(_make_spz_v2_bytes(100, radius=0.80))

            # Tier 1: 1 PLY (120 splats, SH-0) + 1 packed GLB (140 splats, SH-1) = 260 > 100
            (chunks_dir / "lod1_a.ply").write_bytes(_make_ply_bytes(120, sh_degree=0, center=(-0.3, 0.0, 0.0), half_extent=0.35))
            tmp_ply = Path(td) / "src_glb.ply"
            tmp_ply.write_bytes(_make_ply_bytes(140, sh_degree=1, center=(0.3, 0.0, 0.0), half_extent=0.35))
            pack_ply_to_glb(tmp_ply, chunks_dir / "lod1_b.glb", sh_degree=1)

            tileset = {
                "asset": {"version": "1.1"},
                "geometricError": 16.0,
                "root": {
                    "id": "root_spz",
                    "geometricError": 4.0,
                    "boundingVolume": {"sphere": [0.0, 0.0, 0.0, 0.85]},
                    "content": {"uri": "chunks/lod0.spz"},
                    "children": [
                        {
                            "id": "child_ply",
                            "geometricError": 0.5,
                            "boundingVolume": {"box": [-0.3, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.4]},
                            "content": {"uri": "chunks/lod1_a.ply"},
                        },
                        {
                            "id": "child_glb",
                            "geometricError": 0.5,
                            "boundingVolume": {"aabb": {"min": [-0.1, -0.4, -0.4], "max": [0.7, 0.4, 0.4]}},
                            "content": {"uri": "chunks/lod1_b.glb"},
                        },
                    ],
                },
            }
            (scene / "tileset.json").write_text(json.dumps(tileset), encoding="utf-8")

            # Pass directory directly -> auto-discovers tileset.json
            rep = audit_stream_lod(scene, profile="mobile-webgpu-128m")
            self.assertEqual(rep["exit_code"], 0, rep["findings"])
            self.assertEqual(rep["manifest"]["tier_count"], 2)
            self.assertEqual(rep["manifest"]["chunk_count"], 3)
            # 1 SH-0 leaf (1 buffer) + 1 SH-1 leaf (2 buffers) = 3 StorageBuffers
            self.assertEqual(rep["concurrent"]["concurrent_storage_buffers"], 3)

            # Desktop profile defaults check
            self.assertEqual(STREAM_LOD_PROFILES["desktop-webgpu-256m"].max_entry_mb, 16.0)
            self.assertEqual(STREAM_LOD_PROFILES["desktop-webgpu-256m"].max_entry_splats, 750_000)
            self.assertEqual(STREAM_LOD_PROFILES["desktop-webgpu-256m"].vram_budget_mb, 256.0)
            rep_desk = audit_stream_lod(scene, profile="desktop-webgpu-256m")
            self.assertEqual(rep_desk["exit_code"], 0)

    def test_sg401_entry_bloat_and_intra_tier_splat_and_byte_skew(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "c_small.ply").write_bytes(_make_ply_bytes(300, sh_degree=0))
            (d / "c_fat_splats.ply").write_bytes(_make_ply_bytes(52_000, sh_degree=0))

            # 1. Entry splat cap breach (--max-entry-splats 200)
            m_entry_splats = {"chunks": [{"id": "entry0", "lod": 0, "uri": "c_small.ply"}]}
            p1 = d / "m1.json"
            p1.write_text(json.dumps(m_entry_splats), encoding="utf-8")
            rep1 = audit_stream_lod(p1, max_entry_splats=200)
            self.assertEqual(rep1["exit_code"], 1)
            self.assertIn("SG401", rep1["summary"]["counts_by_rule"])
            self.assertTrue(rep1["findings"][0]["measured"]["entry_splats_over"])

            # 2. Intra-tier fat-tail splat skew (> 3x median and > 50,000 splats)
            m_skew_splats = {
                "levels": [
                    {"level": 0, "chunks": [{"id": "l0", "uri": "c_small.ply"}]},
                    {
                        "level": 1,
                        "chunks": [
                            {"id": "l1_0", "uri": "c_small.ply"},
                            {"id": "l1_1", "uri": "c_small.ply"},
                            {"id": "l1_2", "uri": "c_small.ply"},
                            {"id": "l1_fat", "uri": "c_fat_splats.ply"},
                        ],
                    },
                ]
            }
            (d / "stream-manifest.json").write_text(json.dumps(m_skew_splats), encoding="utf-8")
            # Auto-discover stream-manifest.json from directory
            rep2 = audit_stream_lod(d)
            self.assertEqual(rep2["exit_code"], 1)
            self.assertEqual(list(rep2["summary"]["counts_by_rule"].keys()), ["SG401"])
            sk = rep2["findings"][0]["measured"]["skewed_tiers"][0]
            self.assertTrue(sk["splats_skew_triggered"])
            self.assertEqual(sk["fat_chunk_id"], "l1_fat")

            # 3. Intra-tier fat-tail byte skew (> 3x median and > 2 MiB, while splats <= 50,000 via SH-3 236B/splat)
            # 10,000 SH-3 splats = ~2.36 MB (> 2 MiB) while <= 50,000 splats!
            (d / "c_fat_bytes_sh3.ply").write_bytes(_make_ply_bytes(10_000, sh_degree=3))
            m_skew_bytes = {
                "chunks": [
                    {"id": "t0_a", "lod": 0, "uri": "c_small.ply"},
                    {"id": "t1_a", "lod": 1, "uri": "c_small.ply"},
                    {"id": "t1_b", "lod": 1, "uri": "c_small.ply"},
                    {"id": "t1_fat_b", "lod": 1, "uri": "c_fat_bytes_sh3.ply"},
                ]
            }
            p3 = d / "m3.json"
            p3.write_text(json.dumps(m_skew_bytes), encoding="utf-8")
            rep3 = audit_stream_lod(p3)
            self.assertEqual(rep3["exit_code"], 1)
            self.assertIn("SG401", rep3["summary"]["counts_by_rule"])
            sk3 = rep3["findings"][0]["measured"]["skewed_tiers"][0]
            self.assertTrue(sk3["bytes_skew_triggered"])
            self.assertFalse(sk3["splats_skew_triggered"])

            # 4. Small unbalanced tier (100 vs 500 splats, < 50k & < 2 MiB) must NOT false-positive on skew
            (d / "c_100.ply").write_bytes(_make_ply_bytes(100, sh_degree=0))
            m_no_false_skew = {
                "chunks": [
                    {"id": "a", "lod": 0, "uri": "c_100.ply"},
                    {"id": "b", "lod": 0, "uri": "c_100.ply"},
                    {"id": "c", "lod": 0, "uri": "c_small.ply"},
                ]
            }
            p4 = d / "m4.json"
            p4.write_text(json.dumps(m_no_false_skew), encoding="utf-8")
            rep4 = audit_stream_lod(p4)
            self.assertEqual(rep4["exit_code"], 0, rep4["findings"])

    def test_sg402_hierarchy_inversion_bounds_escape_far_sh_and_nan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "coarse_200.ply").write_bytes(_make_ply_bytes(200, sh_degree=0, half_extent=0.4))
            (d / "child_80.ply").write_bytes(_make_ply_bytes(80, sh_degree=0, half_extent=0.4))
            (d / "coarse_sh2.ply").write_bytes(_make_ply_bytes(80, sh_degree=2, half_extent=0.4))
            (d / "fine_300_sh3.ply").write_bytes(_make_ply_bytes(300, sh_degree=3, half_extent=0.4))
            (d / "nan_chunk.ply").write_bytes(_make_ply_bytes(50, sh_degree=0, inject_nan=True))

            # 1. Tiered manifest splat-count inversion (child 80 < parent 200)
            p_inv = d / "inv.json"
            p_inv.write_text(
                json.dumps(
                    {
                        "chunks": [
                            {"id": "p", "lod": 0, "uri": "coarse_200.ply", "geometric_error": 2.0},
                            {"id": "c", "lod": 1, "uri": "child_80.ply", "geometric_error": 4.0},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            r_inv = audit_stream_lod(p_inv)
            self.assertEqual(r_inv["exit_code"], 1)
            self.assertEqual(list(r_inv["summary"]["counts_by_rule"].keys()), ["SG402"])
            m402 = r_inv["findings"][0]["measured"]
            self.assertEqual(len(m402["splat_count_inversions"]), 1)
            self.assertEqual(len(m402["geometric_error_inversions"]), 1)

            # 2. Far-LOD SH>=2 waste on coarse tier fails, while SH-3 on finest leaf tier alone passes!
            p_sh_bad = d / "sh_bad.json"
            p_sh_bad.write_text(
                json.dumps(
                    {
                        "chunks": [
                            {"id": "coarse_sh2", "lod": 0, "uri": "coarse_sh2.ply"},
                            {"id": "fine_sh3", "lod": 1, "uri": "fine_300_sh3.ply"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            r_sh_bad = audit_stream_lod(p_sh_bad)
            self.assertEqual(r_sh_bad["exit_code"], 1)
            self.assertEqual(len(r_sh_bad["findings"][0]["measured"]["far_lod_sh_waste"]), 1)

            p_sh_ok = d / "sh_ok.json"
            p_sh_ok.write_text(
                json.dumps(
                    {
                        "chunks": [
                            {"id": "coarse_sh0", "lod": 0, "uri": "coarse_200.ply"},
                            {"id": "fine_sh3", "lod": 1, "uri": "fine_300_sh3.ply"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(audit_stream_lod(p_sh_ok)["exit_code"], 0)

            # 3. Spatial bounding-volume escape (child escaping parent's box & sphere bounds_epsilon control)
            p_esc = d / "esc.json"
            p_esc.write_text(
                json.dumps(
                    {
                        "root": {
                            "id": "root",
                            "geometricError": 4.0,
                            "boundingVolume": {"sphere": [0.0, 0.0, 0.0, 0.25]},
                            "children": [
                                {
                                    "id": "leaf",
                                    "geometricError": 0.0,
                                    "content": {"uri": "coarse_200.ply"},  # half_extent=0.40 -> escapes 0.25 sphere by 0.15m
                                }
                            ],
                        }
                    }
                ),
                encoding="utf-8",
            )
            r_esc = audit_stream_lod(p_esc, bounds_epsilon=0.05)
            self.assertEqual(r_esc["exit_code"], 1)
            self.assertIn("SG402", r_esc["summary"]["counts_by_rule"])
            # Raising --bounds-epsilon to 0.25 allows the 0.15m escape cleanly
            self.assertEqual(audit_stream_lod(p_esc, bounds_epsilon=0.25)["exit_code"], 0)

            # 4. NaN splat in chunk caught by SG402
            p_nan = d / "nan.json"
            p_nan.write_text(json.dumps({"chunks": [{"id": "bad_nan", "lod": 0, "uri": "nan_chunk.ply"}]}), encoding="utf-8")
            r_nan = audit_stream_lod(p_nan)
            self.assertEqual(r_nan["exit_code"], 1)
            self.assertIn("SG402", r_nan["summary"]["counts_by_rule"])
            self.assertEqual(r_nan["findings"][0]["measured"]["non_finite_chunks"][0]["chunk_id"], "bad_nan")

    def test_sg403_concurrent_views_storage_buffers_and_vram_overrun(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "leaf_sh0.ply").write_bytes(_make_ply_bytes(100, sh_degree=0))
            (d / "leaf_sh1.ply").write_bytes(_make_ply_bytes(100, sh_degree=1))

            # 5 SH-1 leaf chunks: each binds 2 StorageBuffers (base + SH).
            # View A has 3 chunks (6 buffers <= 8), View B has 5 chunks (10 buffers > 8) -> SG403 catches View B!
            manifest = {
                "chunks": [
                    {"id": "root", "lod": 0, "uri": "leaf_sh0.ply"},
                    *[
                        {"id": f"leaf_{i}", "lod": 1, "uri": "leaf_sh1.ply"}
                        for i in range(5)
                    ],
                ],
                "concurrent_views": [
                    {"name": "safe_frustum", "chunks": ["leaf_0", "leaf_1", "leaf_2"]},
                    {"name": "dense_frustum", "chunks": ["leaf_0", "leaf_1", "leaf_2", "leaf_3", "leaf_4"]},
                ],
            }
            m_path = d / "views.json"
            m_path.write_text(json.dumps(manifest), encoding="utf-8")

            rep = audit_stream_lod(m_path)
            self.assertEqual(rep["exit_code"], 1)
            self.assertEqual(list(rep["summary"]["counts_by_rule"].keys()), ["SG403"])
            self.assertEqual(rep["concurrent"]["view_name"], "dense_frustum")
            self.assertEqual(rep["concurrent"]["concurrent_storage_buffers"], 10)

            # Packing base+SH into 1 StorageBuffer per chunk (--buffers-per-chunk 1) -> 5/8 buffers -> PASS!
            rep_packed = audit_stream_lod(m_path, buffers_per_chunk=1)
            self.assertEqual(rep_packed["exit_code"], 0)
            self.assertEqual(rep_packed["concurrent"]["concurrent_storage_buffers"], 5)

            # Capping --max-active-chunks 4 -> 8/8 buffers -> PASS!
            rep_capped = audit_stream_lod(m_path, max_active_chunks=4)
            self.assertEqual(rep_capped["exit_code"], 0)
            self.assertEqual(rep_capped["concurrent"]["concurrent_storage_buffers"], 8)

            # Tight --vram-budget-mb 0.05 -> SG403 VRAM overrun!
            rep_vram = audit_stream_lod(m_path, buffers_per_chunk=1, vram_budget_mb=0.05)
            self.assertEqual(rep_vram["exit_code"], 1)
            self.assertTrue(rep_vram["findings"][0]["measured"]["vram_over"])

    def test_security_guards_traversal_symlinks_corrupt_and_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "ok.ply").write_bytes(_make_ply_bytes(32, sh_degree=0))

            # 1. Chunk URI traversal (`..` and URL-encoded `%2e%2e`)
            for bad_uri in ("../outside.ply", "sub/../../outside.ply", "%2e%2e/outside.ply"):
                p = d / "trav.json"
                p.write_text(json.dumps({"chunks": [{"id": "x", "uri": bad_uri}]}), encoding="utf-8")
                rc, _, err = _run_cli(["stream-lod", str(p)])
                self.assertEqual(rc, 2, bad_uri)
                self.assertIn("E_PATH_TRAVERSAL", err)

            # 2. Absolute / UNC / drive-letter / remote chunk URIs
            for ext_uri, expected_code in (
                ("/etc/passwd", "E_PATH_TRAVERSAL"),
                ("\\\\server\\share\\a.ply", "E_PATH_TRAVERSAL"),
                ("C:/temp/a.ply", "E_PATH_TRAVERSAL"),
                ("https://example.com/chunk.glb", "E_UNSUPPORTED_URI"),
                ("data:application/octet-stream;base64,AAAA", "E_UNSUPPORTED_URI"),
            ):
                p = d / "ext.json"
                p.write_text(json.dumps({"chunks": [{"id": "x", "uri": ext_uri}]}), encoding="utf-8")
                rc, _, err = _run_cli(["stream-lod", str(p)])
                self.assertEqual(rc, 2, ext_uri)
                self.assertIn(expected_code, err)

            # 3. Symlink / Windows reparse point rejection on chunk resolution
            ok_manifest = d / "ok.json"
            ok_manifest.write_text(json.dumps({"chunks": [{"id": "c0", "uri": "ok.ply"}]}), encoding="utf-8")
            with mock.patch("splatgate.stream_lod.is_symlink_or_reparse_point", return_value=True):
                rc_sym, _, err_sym = _run_cli(["stream-lod", str(ok_manifest)])
                self.assertEqual(rc_sym, 2)
                self.assertIn("E_SYMLINK_REJECTED", err_sym)

            # 4. Empty directory without manifest, corrupt JSON, empty chunks, missing chunk, oversized file, bad CLI args
            empty_dir = d / "empty_dir"
            empty_dir.mkdir()
            rc_nm, _, err_nm = _run_cli(["stream-lod", str(empty_dir)])
            self.assertEqual(rc_nm, 2)
            self.assertIn("E_MANIFEST_NOT_FOUND", err_nm)

            bad_json = d / "corrupt.json"
            bad_json.write_text("{not-json", encoding="utf-8")
            rc_cj, _, err_cj = _run_cli(["stream-lod", str(bad_json)])
            self.assertEqual(rc_cj, 2)
            self.assertIn("E_INVALID_MANIFEST", err_cj)

            empty_m = d / "empty_chunks.json"
            empty_m.write_text(json.dumps({"chunks": []}), encoding="utf-8")
            rc_em, _, err_em = _run_cli(["stream-lod", str(empty_m)])
            self.assertEqual(rc_em, 2)
            self.assertIn("E_EMPTY_MANIFEST", err_em)

            miss_m = d / "missing_chunk.json"
            miss_m.write_text(json.dumps({"chunks": [{"id": "m", "uri": "nope.ply"}]}), encoding="utf-8")
            rc_mc, _, err_mc = _run_cli(["stream-lod", str(miss_m)])
            self.assertEqual(rc_mc, 2)
            self.assertIn("E_FILE_NOT_FOUND", err_mc)

            rc_sz, _, err_sz = _run_cli(["stream-lod", str(ok_manifest), "--max-file-bytes", "32"])
            self.assertEqual(rc_sz, 2)
            self.assertIn("E_FILE_TOO_LARGE", err_sz)

            rc_arg, _, err_arg = _run_cli(["stream-lod", str(ok_manifest), "--max-storage-buffers", "0"])
            self.assertEqual(rc_arg, 2)
            self.assertIn("E_INVALID_ARGS", err_arg)

    def test_reports_csp_html_svg_card_redaction_and_create_only_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "stream-out"
            rc, out_txt, err = _run_cli(
                [
                    "stream-lod",
                    str(ROOT / "examples" / "stream-ready-tileset.json"),
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0, err)
            self.assertIn("stream-lod-card.svg", out_txt)

            for fname in ("report.json", "report.md", "report.html", "stream-lod-card.svg"):
                self.assertTrue((out_dir / fname).is_file(), f"Missing {fname}")

            html_text = (out_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn(CSP_POLICY, html_text)
            self.assertIn("script-src 'none'", html_text)
            self.assertNotIn("<script", html_text.lower())

            svg_text = (out_dir / "stream-lod-card.svg").read_text(encoding="utf-8")
            self.assertIn("<svg", svg_text)
            self.assertIn("LOD PYRAMID", svg_text)
            self.assertNotIn("<script", svg_text.lower())

            # Create-only --out refusal on existing directory -> E_OUTPUT_EXISTS (exit 2)
            rc_dup, _, err_dup = _run_cli(
                [
                    "stream-lod",
                    str(ROOT / "examples" / "stream-ready-tileset.json"),
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc_dup, 2)
            self.assertIn("E_OUTPUT_EXISTS", err_dup)

            # Test --format markdown & --format html on stdout
            rc_md, out_md, _ = _run_cli(
                ["stream-lod", str(ROOT / "examples" / "stream-ready-tileset.json"), "--format", "markdown"]
            )
            self.assertEqual(rc_md, 0)
            self.assertIn("# splatgate Multi-Chunk Stream-LOD Report", out_md)

            rc_ht, out_ht, _ = _run_cli(
                ["stream-lod", str(ROOT / "examples" / "stream-ready-tileset.json"), "--format", "html"]
            )
            self.assertEqual(rc_ht, 0)
            self.assertIn(CSP_POLICY, out_ht)
            self.assertNotIn("<script", out_ht.lower())

            # Redaction & XSS escaping across all 4 renderers
            tok_sk = "sk" + "-syntheticStreamKey987654"
            tok_ghp = "ghp" + "_syntheticStreamToken98765"
            rep = audit_stream_lod(ROOT / "examples" / "stream-ready-tileset.json")
            rep["manifest"]["path"] = r"C:\Users\alice\\" + tok_sk + r"\<script>x</script>\tileset.json"
            rep["findings"] = [
                {
                    "rule_id": "SG401",
                    "rule_name": "entry-chunk-bloat-or-skew",
                    "family": "SG4xx",
                    "severity": "high",
                    "message": f"Leaked /home/bob/{tok_ghp}/chunk.glb",
                    "detail": "detail",
                    "remediation": "fix",
                    "measured": {},
                }
            ]
            for label, rendered in (
                ("json", render_stream_lod_json(rep)),
                ("md", render_stream_lod_markdown(rep)),
                ("html", render_stream_lod_html(rep)),
                ("svg", render_stream_lod_card_svg(rep)),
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

    def test_v04_demo_assets_exist_and_gif89a_valid(self) -> None:
        gif_path = ROOT / "docs" / "assets" / "stream-lod-demo.gif"
        svg_path = ROOT / "docs" / "assets" / "stream-lod-demo.svg"
        txt_path = ROOT / "docs" / "assets" / "stream-lod-demo-transcript.txt"
        hyb_gif = ROOT / "docs" / "assets" / "hybrid-pack-demo.gif"
        for p in (gif_path, svg_path, txt_path, hyb_gif):
            self.assertTrue(p.is_file(), f"Missing asset {p}")
            self.assertGreater(p.stat().st_size, 500)

        gif_raw = gif_path.read_bytes()
        self.assertEqual(gif_raw[:6], b"GIF89a")
        self.assertEqual(gif_raw[-1], 0x3B)
        w, h = struct.unpack_from("<HH", gif_raw, 6)
        self.assertEqual((w, h), (960, 440))


if __name__ == "__main__":
    unittest.main()
