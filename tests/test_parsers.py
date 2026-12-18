"""Tests for PLY (ASCII/binary), SPZ (v1/v2/v3), and glTF/GLB KHR_gaussian_splatting parsers."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

from splatgate.auditor import audit_asset
from splatgate.errors import UnableError


def _make_binary_ply(
    splats: list[tuple[float, ...]],
    *,
    sh_degree: int = 0,
    big_endian: bool = False,
) -> bytes:
    f_rest_cnt = {0: 0, 1: 9, 2: 24, 3: 45}[sh_degree]
    fmt_name = "binary_big_endian" if big_endian else "binary_little_endian"
    endian = ">" if big_endian else "<"
    header = [
        "ply",
        f"format {fmt_name} 1.0",
        f"element vertex {len(splats)}",
        "property float x",
        "property float y",
        "property float z",
        "property float f_dc_0",
        "property float f_dc_1",
        "property float f_dc_2",
    ]
    for i in range(f_rest_cnt):
        header.append(f"property float f_rest_{i}")
    header.extend(
        [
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
    )
    head_bytes = ("\n".join(header) + "\n").encode("ascii")
    row_fmt = struct.Struct(endian + "f" * (14 + f_rest_cnt))
    body = bytearray()
    for base in splats:
        # base = (x,y,z, dc0,dc1,dc2, op, s0,s1,s2, r0,r1,r2,r3)
        full = base[:6] + (0.0,) * f_rest_cnt + base[6:]
        body.extend(row_fmt.pack(*full))
    return head_bytes + bytes(body)


def _make_spz_v1(positions: list[tuple[float, float, float]], *, sh_degree: int = 0) -> bytes:
    n = len(positions)
    header = struct.pack("<IIIBBBB", 0x5053474E, 1, n, sh_degree, 0, 0, 0)
    pos = b"".join(struct.pack("<eee", *p) for p in positions)
    alphas = bytes([200] * n)
    colors = bytes([128, 128, 128] * n)
    scales = bytes([97, 97, 97] * n)  # log ~ -3.9375 -> 0.0195m
    rots = bytes([128, 128, 128] * n)  # near identity
    sh_dim = {0: 0, 1: 3, 2: 8, 3: 15}[sh_degree]
    sh = bytes([128] * (n * sh_dim * 3))
    return gzip.compress(header + pos + alphas + colors + scales + rots + sh, mtime=0)


def _make_spz_v3(n: int = 16, *, sh_degree: int = 0) -> bytes:
    header = struct.pack("<IIIBBBB", 0x5053474E, 3, n, sh_degree, 12, 1, 0)
    pos = bytearray(n * 9)
    for i in range(n):
        iv = int(round((i * 0.05) * (1 << 12))) & 0xFFFFFF
        pos[i * 9] = iv & 0xFF
        pos[i * 9 + 1] = (iv >> 8) & 0xFF
        pos[i * 9 + 2] = (iv >> 16) & 0xFF
    alphas = bytes([210] * n)
    colors = bytes([150, 160, 170] * n)
    scales = bytes([97, 97, 97] * n)
    # Packed smallest-three quaternion with largest_idx = 0 (w=1, x=y=z=0) -> packed = 0
    rots = struct.pack("<I", 0) * n
    sh_dim = {0: 0, 1: 3, 2: 8, 3: 15}[sh_degree]
    sh = bytes([128] * (n * sh_dim * 3))
    return gzip.compress(header + bytes(pos) + alphas + colors + scales + rots + sh, mtime=0)


def _pack_glb(doc: dict, bin_blob: bytes) -> bytes:
    def pad4(b: bytes, ch: bytes) -> bytes:
        r = len(b) % 4
        return b if r == 0 else b + ch * (4 - r)

    j = pad4(json.dumps(doc, separators=(",", ":")).encode("utf-8"), b" ")
    b = pad4(bin_blob, b"\x00")
    total = 12 + 8 + len(j) + 8 + len(b)
    return (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<II", len(j), 0x4E4F534A)
        + j
        + struct.pack("<II", len(b), 0x004E4942)
        + b
    )


class TestParsers(unittest.TestCase):
    def test_binary_le_and_be_ply_clean_pass(self) -> None:
        splats = [(0.1 * i, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, -3.9, -3.9, -3.9, 1.0, 0.0, 0.0, 0.0) for i in range(16)]
        with tempfile.TemporaryDirectory() as tmp:
            p_le = Path(tmp) / "clean_le.ply"
            p_le.write_bytes(_make_binary_ply(splats, sh_degree=0, big_endian=False))
            rep_le = audit_asset(p_le, target="mobile-webgpu")
            self.assertEqual(rep_le["exit_code"], 0)
            self.assertEqual(rep_le["asset"]["format_variant"], "ply_binary_le")
            self.assertEqual(rep_le["asset"]["num_splats"], 16)
            self.assertEqual(rep_le["asset"]["sh_degree"], 0)

            p_be = Path(tmp) / "clean_be.ply"
            p_be.write_bytes(_make_binary_ply(splats, sh_degree=1, big_endian=True))
            rep_be = audit_asset(p_be, target="mobile-webgpu")
            self.assertEqual(rep_be["exit_code"], 0)
            self.assertEqual(rep_be["asset"]["format_variant"], "ply_binary_be")
            self.assertEqual(rep_be["asset"]["sh_degree"], 1)

    def test_corrupt_and_non_3dgs_ply_fail_closed_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Truncated binary PLY
            splats = [(0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, -4.0, -4.0, -4.0, 1.0, 0.0, 0.0, 0.0)] * 4
            raw = _make_binary_ply(splats)
            p_trunc = Path(tmp) / "trunc.ply"
            p_trunc.write_bytes(raw[:-20])
            with self.assertRaises(UnableError) as ctx:
                audit_asset(p_trunc)
            self.assertEqual(ctx.exception.exit_code, 2)
            self.assertEqual(ctx.exception.code, "E_TRUNCATED_PLY")

            # Generic non-3DGS point cloud PLY
            p_plain = Path(tmp) / "plain.ply"
            p_plain.write_text(
                "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n",
                encoding="utf-8",
            )
            with self.assertRaises(UnableError) as ctx2:
                audit_asset(p_plain)
            self.assertEqual(ctx2.exception.code, "E_NOT_3DGS_PLY")

    def test_spz_v1_v2_v3_and_corrupt_gzip_bomb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # SPZ v1 with NaN float16 position triggers SG101
            p_v1 = Path(tmp) / "v1_nan.spz"
            p_v1.write_bytes(_make_spz_v1([(0.0, 0.0, 0.0), (float("nan"), 0.1, 0.2)]))
            rep_v1 = audit_asset(p_v1, target="mobile-webgpu")
            self.assertEqual(rep_v1["exit_code"], 1)
            self.assertEqual(rep_v1["asset"]["format_variant"], "spz_v1")
            self.assertIn("SG101", rep_v1["summary"]["counts_by_rule"])

            # SPZ v3 clean pass
            p_v3 = Path(tmp) / "v3_clean.spz"
            p_v3.write_bytes(_make_spz_v3(20, sh_degree=0))
            rep_v3 = audit_asset(p_v3, target="xr-standalone")
            self.assertEqual(rep_v3["exit_code"], 0)
            self.assertEqual(rep_v3["asset"]["format_variant"], "spz_v3")

            # Invalid SPZ magic -> exit 2
            p_bad = Path(tmp) / "bad.spz"
            p_bad.write_bytes(gzip.compress(struct.pack("<IIIBBBB", 0xDEADBEEF, 2, 1, 0, 12, 0, 0) + b"\x00" * 32))
            with self.assertRaises(UnableError) as ctx:
                audit_asset(p_bad)
            self.assertEqual(ctx.exception.code, "E_CORRUPT_SPZ")

            # Corrupt non-gzip bytes -> exit 2
            p_nogz = Path(tmp) / "nogz.spz"
            p_nogz.write_bytes(b"not a gzip stream at all")
            with self.assertRaises(UnableError) as ctx2:
                audit_asset(p_nogz)
            self.assertEqual(ctx2.exception.code, "E_CORRUPT_SPZ")

            # SPZ v2 bad quaternion (255, 255, 255 -> norm = sqrt(3) = 1.732) triggers SG102
            n = 2
            hdr = struct.pack("<IIIBBBB", 0x5053474E, 2, n, 0, 12, 0, 0)
            bad_v2 = gzip.compress(
                hdr
                + bytes(n * 9)  # positions (0,0,0)
                + bytes([200] * n)  # alphas
                + bytes([128, 128, 128] * n)  # colors
                + bytes([97, 97, 97] * n)  # scales
                + bytes([128, 128, 128, 255, 255, 255]),  # rot 0 ok, rot 1 bad
                mtime=0,
            )
            p_badq = Path(tmp) / "v2_badq.spz"
            p_badq.write_bytes(bad_v2)
            rep_badq = audit_asset(p_badq, target="mobile-webgpu")
            self.assertEqual(rep_badq["exit_code"], 1)
            self.assertIn("SG102", rep_badq["summary"]["counts_by_rule"])

            # Bounded gzip-bomb protection
            from splatgate.safety import decompress_gzip_bounded

            bomb = gzip.compress(b"\x00" * (2 * 1024 * 1024), compresslevel=9, mtime=0)
            with self.assertRaises(UnableError) as ctx3:
                decompress_gzip_bounded(bomb, max_decompressed_bytes=4096)
            self.assertEqual(ctx3.exception.code, "E_DECOMPRESSED_TOO_LARGE")

    def test_valid_mixed_pbr_and_embedded_spz_glb_passes_cleanly(self) -> None:
        """PBR mesh using Draco + KTX2 alongside clean KHR_gaussian_splatting_compression_spz MUST pass."""
        spz_blob = _make_spz_v3(32, sh_degree=0)
        tri_pos = struct.pack("<9f", -1.0, 0.0, -1.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0)
        ktx2_stub = b"\xabKTX 20\xbb\r\n\x1a\n" + b"\x00" * 52

        off0 = 0
        off1 = len(tri_pos)
        pad1 = (4 - (off1 % 4)) % 4
        off1 += pad1
        off2 = off1 + len(spz_blob)
        pad2 = (4 - (off2 % 4)) % 4
        off2 += pad2
        bin_blob = tri_pos + b"\x00" * pad1 + spz_blob + b"\x00" * pad2 + ktx2_stub

        doc = {
            "asset": {"version": "2.0"},
            "extensionsUsed": [
                "KHR_gaussian_splatting",
                "KHR_gaussian_splatting_compression_spz",
                "KHR_draco_mesh_compression",
                "KHR_texture_basisu",
            ],
            "scenes": [{"nodes": [0, 1]}],
            "nodes": [{"mesh": 0}, {"mesh": 1}],
            "images": [{"name": "floor_albedo.ktx2", "mimeType": "image/ktx2", "bufferView": 2}],
            "textures": [{"name": "floor_albedo", "extensions": {"KHR_texture_basisu": {"source": 0}}}],
            "materials": [{"name": "pbr_floor", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
            "meshes": [
                {
                    "name": "pbr_mesh",
                    "primitives": [
                        {
                            "mode": 4,
                            "material": 0,
                            "attributes": {"POSITION": 0},
                            "extensions": {"KHR_draco_mesh_compression": {"bufferView": 0, "attributes": {"POSITION": 0}}},
                        }
                    ],
                },
                {
                    "name": "splat_mesh",
                    "primitives": [
                        {
                            "mode": 0,
                            "extensions": {
                                "KHR_gaussian_splatting": {
                                    "extensions": {"KHR_gaussian_splatting_compression_spz": {"bufferView": 1}}
                                }
                            },
                        }
                    ],
                },
            ],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": off0, "byteLength": len(tri_pos)},
                {"buffer": 0, "byteOffset": off1, "byteLength": len(spz_blob)},
                {"buffer": 0, "byteOffset": off2, "byteLength": len(ktx2_stub)},
            ],
            "buffers": [{"byteLength": len(bin_blob)}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "valid_mixed.glb"
            p.write_bytes(_pack_glb(doc, bin_blob))
            rep = audit_asset(p, target="mobile-webgpu")
            self.assertEqual(rep["exit_code"], 0, rep)
            self.assertEqual(rep["asset"]["format_variant"], "glb_khr_gaussian_splatting_spz")
            self.assertEqual(rep["asset"]["num_splats"], 32)
            self.assertEqual(rep["asset"]["metadata"]["gltf_pbr_primitives"], 1)
            self.assertEqual(rep["asset"]["metadata"]["gltf_splat_primitives"], 1)

    def test_gltf_external_bin_and_traversal_rejection(self) -> None:
        spz_blob = _make_spz_v3(8, sh_degree=0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sub").mkdir()
            (root / "outside.bin").write_bytes(spz_blob)
            (root / "sub" / "data.bin").write_bytes(spz_blob)

            valid_doc = {
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_gaussian_splatting", "KHR_gaussian_splatting_compression_spz"],
                "meshes": [
                    {
                        "primitives": [
                            {
                                "mode": 0,
                                "extensions": {
                                    "KHR_gaussian_splatting": {},
                                    "KHR_gaussian_splatting_compression_spz": {"bufferView": 0},
                                },
                            }
                        ]
                    }
                ],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(spz_blob)}],
                "buffers": [{"uri": "data.bin", "byteLength": len(spz_blob)}],
            }
            p_ok = root / "sub" / "ok.gltf"
            p_ok.write_text(json.dumps(valid_doc), encoding="utf-8")
            rep = audit_asset(p_ok, target="mobile-webgpu")
            self.assertEqual(rep["exit_code"], 0)
            self.assertEqual(rep["asset"]["num_splats"], 8)

            # Traversal URI `../outside.bin` must fail closed with exit 2
            bad_doc = dict(valid_doc)
            bad_doc["buffers"] = [{"uri": "../outside.bin", "byteLength": len(spz_blob)}]
            p_bad = root / "sub" / "escape.gltf"
            p_bad.write_text(json.dumps(bad_doc), encoding="utf-8")
            with self.assertRaises(UnableError) as ctx:
                audit_asset(p_bad)
            self.assertEqual(ctx.exception.exit_code, 2)
            self.assertEqual(ctx.exception.code, "E_PATH_TRAVERSAL")

    def test_non_splat_glb_exits_2_and_node_scale_1000x_triggers_sg104(self) -> None:
        tri_pos = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        plain_doc = {
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": 4}]}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(tri_pos)}],
            "buffers": [{"byteLength": len(tri_pos)}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p_plain = Path(tmp) / "plain.glb"
            p_plain.write_bytes(_pack_glb(plain_doc, tri_pos))
            with self.assertRaises(UnableError) as ctx:
                audit_asset(p_plain)
            self.assertEqual(ctx.exception.code, "E_NO_SPLAT_DATA")

            # Node 1000x scale on an otherwise clean SPZ GLB triggers SG104
            spz_blob = _make_spz_v3(16, sh_degree=0)
            scaled_doc = {
                "asset": {"version": "2.0"},
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0, "scale": [1000.0, 1000.0, 1000.0]}],
                "meshes": [
                    {
                        "primitives": [
                            {
                                "mode": 0,
                                "extensions": {
                                    "KHR_gaussian_splatting": {},
                                    "KHR_gaussian_splatting_compression_spz": {"bufferView": 0},
                                },
                            }
                        ]
                    }
                ],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(spz_blob)}],
                "buffers": [{"byteLength": len(spz_blob)}],
            }
            p_scaled = Path(tmp) / "scaled_1000x.glb"
            p_scaled.write_bytes(_pack_glb(scaled_doc, spz_blob))
            rep = audit_asset(p_scaled, target="mobile-webgpu")
            self.assertEqual(rep["exit_code"], 1)
            self.assertIn("SG104", rep["summary"]["counts_by_rule"])
            self.assertGreater(rep["health"]["bounding_radius_m"], 100.0)


if __name__ == "__main__":
    unittest.main()
