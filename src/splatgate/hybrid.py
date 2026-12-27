"""Offline joint WebGPU hybrid budget & scale parity gate (`splatgate hybrid-budget`).

Combines a Gaussian Splat asset (`.ply`, `.spz`, or `KHR_gaussian_splatting` `.glb`/`.gltf`)
with a companion traditional PBR `.glb` scene/prop using pure Python 3.11+ stdlib:
  - Decodes PBR `.glb` geometry buffer footprints and world-space AABBs (honoring node transforms)
  - Decodes embedded PNG (`IHDR`), JPEG (`SOF`), KTX2, and WebP texture headers for RGBA8 + 1.33x mipmap VRAM
  - Evaluates deterministic `SG3xx` rules:
      * SG301: WebGPU `maxStorageBufferBindingSize` & Combined Hybrid Total VRAM gate
      * SG302: Hybrid Physical Scale & Coordinate-Frame Parity gate (catches 100x/1000x mm-vs-m & origin drift)
      * SG303: Missing `POSITION` `min`/`max` bounds on `.glb`/`.gltf` splat primitives
  - Emits redacted text / JSON / Markdown / zero-script CSP HTML and create-only `--out` bundle
    (`report.json`, `report.md`, `report.html`, `hybrid-budget-card.svg`).
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, replace
import html
import json
import math
from pathlib import Path
import struct
import time
from typing import Any
from urllib.parse import unquote

from splatgate import __version__
from splatgate.contracts import TARGET_PROFILES
from splatgate.errors import UnableError
from splatgate.models import Finding
from splatgate.parsers import parse_asset
from splatgate.parsers.gltf import (
    _COMPONENT_FORMAT,
    _IDENTITY_MAT4,
    _TYPE_COMPONENTS,
    _decode_glb,
    _is_splat_primitive,
    _load_buffers,
    _mesh_world_matrices,
    _read_accessor_floats,
    _slice_buffer_view,
    _transform_point,
)
from splatgate.reporter import CSP_POLICY
from splatgate.safety import (
    DEFAULT_MAX_FILE_BYTES,
    create_output_dir,
    format_display_path,
    read_bytes_bounded,
    redact_data,
    redact_text,
    write_create_only_file,
)
from splatgate.vram import estimate_vram_breakdown, format_bytes

MIB = 1024 * 1024
MIPMAP_MULTIPLIER = 4.0 / 3.0  # RGBA8 base + full mipmap chain (~1.333x)
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_KTX2_SIG = b"\xabKTX 20\xbb\r\n\x1a\n"
_JPEG_SOF_MARKERS = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)


@dataclass(frozen=True)
class HybridProfile:
    """Explicit WebGPU hybrid scene budget & scale-parity thresholds."""

    name: str
    max_storage_buffer_mib: float
    max_total_vram_mib: float
    max_scale_ratio: float = 25.0
    min_center_offset_allowance_m: float = 50.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


HYBRID_PROFILES: dict[str, HybridProfile] = {
    "mobile-webgpu-128m": HybridProfile(
        name="mobile-webgpu-128m",
        max_storage_buffer_mib=128.0,
        max_total_vram_mib=256.0,
        max_scale_ratio=25.0,
        min_center_offset_allowance_m=50.0,
    ),
    "mobile-webgpu-256m": HybridProfile(
        name="mobile-webgpu-256m",
        max_storage_buffer_mib=256.0,
        max_total_vram_mib=512.0,
        max_scale_ratio=25.0,
        min_center_offset_allowance_m=50.0,
    ),
    "desktop-webgpu": HybridProfile(
        name="desktop-webgpu",
        max_storage_buffer_mib=1024.0,
        max_total_vram_mib=2048.0,
        max_scale_ratio=50.0,
        min_center_offset_allowance_m=100.0,
    ),
}


def _esc(val: Any) -> str:
    return html.escape(redact_text(str(val), scrub_secret_tokens=True), quote=True)


def _decode_image_dimensions(raw: bytes) -> tuple[str, int, int] | None:
    """Decode `(format_name, width, height)` from PNG, JPEG, KTX2, or WebP headers using pure stdlib."""
    n = len(raw)
    # 1. PNG IHDR
    if n >= 24 and raw[:8] == _PNG_SIG and raw[12:16] == b"IHDR":
        w, h = struct.unpack_from(">II", raw, 16)
        if w > 0 and h > 0:
            return ("png", w, h)
        return None

    # 2. KTX2 header
    if n >= 28 and raw[:12] == _KTX2_SIG:
        w, h = struct.unpack_from("<II", raw, 20)
        if w > 0:
            return ("ktx2", w, h if h > 0 else 1)
        return None

    # 3. JPEG SOF
    if n >= 4 and raw[:2] == b"\xff\xd8":
        pos = 2
        while pos < n - 1:
            if raw[pos] != 0xFF:
                pos += 1
                continue
            while pos < n and raw[pos] == 0xFF:
                pos += 1
            if pos >= n:
                break
            marker = raw[pos]
            pos += 1
            if marker in (0xD9, 0xDA):  # EOI or SOS
                break
            if marker == 0x01 or 0xD0 <= marker <= 0xD8:
                continue
            if pos + 2 > n:
                break
            seg_len = struct.unpack_from(">H", raw, pos)[0]
            if seg_len < 2 or pos + seg_len > n:
                break
            if marker in _JPEG_SOF_MARKERS and seg_len >= 7:
                h, w = struct.unpack_from(">HH", raw, pos + 3)
                if w > 0 and h > 0:
                    return ("jpeg", w, h)
                return None
            pos += seg_len
        return None

    # 4. WebP (VP8X / VP8 / VP8L)
    if n >= 30 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        chunk = raw[12:16]
        if chunk == b"VP8X":
            w = 1 + (raw[24] | (raw[25] << 8) | (raw[26] << 16))
            h = 1 + (raw[27] | (raw[28] << 8) | (raw[29] << 16))
            if w > 0 and h > 0:
                return ("webp", w, h)
        elif chunk == b"VP8 " and raw[23:26] == b"\x9d\x01\x2a":
            w16, h16 = struct.unpack_from("<HH", raw, 26)
            w, h = w16 & 0x3FFF, h16 & 0x3FFF
            if w > 0 and h > 0:
                return ("webp", w, h)
        elif chunk == b"VP8L" and raw[20] == 0x2F:
            bits = struct.unpack_from("<I", raw, 21)[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            if w > 0 and h > 0:
                return ("webp", w, h)
    return None


def _extract_image_bytes(doc: dict[str, Any], buffers: list[bytes], img: dict[str, Any]) -> bytes:
    if "bufferView" in img and isinstance(img["bufferView"], int):
        mem, _ = _slice_buffer_view(doc, buffers, img["bufferView"])
        return mem.tobytes()
    uri = img.get("uri")
    if isinstance(uri, str) and uri.startswith("data:"):
        comma = uri.find(",")
        if comma == -1:
            return b""
        header = uri[:comma]
        payload = uri[comma + 1 :]
        if ";base64" in header:
            try:
                return base64.b64decode(payload, validate=True)
            except Exception:
                return b""
        return unquote(payload).encode("utf-8")
    return b""


def parse_pbr_glb(
    pbr_path: str | Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> dict[str, Any]:
    """Parse a companion PBR `.glb` using pure stdlib: world AABB, mesh VRAM, and texture VRAM."""
    path, data = read_bytes_bounded(pbr_path, max_bytes=max_file_bytes, label="companion PBR GLB")
    display = format_display_path(path)
    if path.suffix.lower() != ".glb":
        raise UnableError(
            "E_UNSUPPORTED_FORMAT",
            f"`--pbr` requires a binary `.glb` model (got `{path.suffix.lower() or '(none)'}` for {display}).",
        )

    doc, bin_chunk = _decode_glb(data)
    buffers, external_bytes = _load_buffers(
        doc,
        bin_chunk=bin_chunk,
        base_dir=path.parent,
        max_file_bytes=max_file_bytes,
    )

    meshes = doc.get("meshes", [])
    accessors = doc.get("accessors", [])
    buffer_views = doc.get("bufferViews", [])
    if not isinstance(meshes, list):
        raise UnableError("E_CORRUPT_GLB", f"PBR GLB `{display}` has non-list `meshes` field.")
    if not isinstance(accessors, list):
        raise UnableError("E_CORRUPT_GLB", f"PBR GLB `{display}` has non-list `accessors` field.")
    if not isinstance(buffer_views, list):
        raise UnableError("E_CORRUPT_GLB", f"PBR GLB `{display}` has non-list `bufferViews` field.")

    world_mats = _mesh_world_matrices(doc)

    min_x = math.inf
    min_y = math.inf
    min_z = math.inf
    max_x = -math.inf
    max_y = -math.inf
    max_z = -math.inf
    has_bounds = False

    pbr_primitives = 0
    total_vertices = 0
    total_triangles = 0
    mesh_bv_indices: set[int] = set()
    mesh_fallback_bytes = 0
    missing_pbr_pos_bounds: list[str] = []

    def expand_aabb(x: float, y: float, z: float) -> None:
        nonlocal min_x, min_y, min_z, max_x, max_y, max_z, has_bounds
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return
        has_bounds = True
        if x < min_x:
            min_x = x
        if y < min_y:
            min_y = y
        if z < min_z:
            min_z = z
        if x > max_x:
            max_x = x
        if y > max_y:
            max_y = y
        if z > max_z:
            max_z = z

    def account_accessor(acc_idx: int) -> None:
        nonlocal mesh_fallback_bytes
        if not (0 <= acc_idx < len(accessors)):
            raise UnableError("E_CORRUPT_GLB", f"Invalid accessor index {acc_idx} in PBR GLB `{display}`.")
        acc_def = accessors[acc_idx]
        if not isinstance(acc_def, dict):
            return
        bv_idx = acc_def.get("bufferView")
        if isinstance(bv_idx, int) and 0 <= bv_idx < len(buffer_views):
            mesh_bv_indices.add(bv_idx)
        else:
            cnt = int(acc_def.get("count", 0))
            comp = _COMPONENT_FORMAT.get(int(acc_def.get("componentType", 0)), ("f", 4))[1]
            ncomp = _TYPE_COMPONENTS.get(str(acc_def.get("type", "SCALAR")), 1)
            mesh_fallback_bytes += max(0, cnt * comp * ncomp)

    for m_idx, mesh in enumerate(meshes):
        if not isinstance(mesh, dict):
            continue
        mesh_name = str(mesh.get("name", f"mesh[{m_idx}]"))
        matrices = world_mats.get(m_idx, [_IDENTITY_MAT4])
        prims = mesh.get("primitives", [])
        if not isinstance(prims, list):
            continue

        for p_idx, prim in enumerate(prims):
            if not isinstance(prim, dict) or _is_splat_primitive(prim):
                continue
            attrs = prim.get("attributes")
            if not isinstance(attrs, dict) or "POSITION" not in attrs:
                continue

            pbr_primitives += 1
            for acc_val in attrs.values():
                if isinstance(acc_val, int):
                    account_accessor(acc_val)

            idx_acc = prim.get("indices")
            mode = int(prim.get("mode", 4))
            pos_idx = int(attrs["POSITION"])
            pos_acc = accessors[pos_idx]
            vert_cnt = int(pos_acc.get("count", 0))
            total_vertices += max(0, vert_cnt)

            if isinstance(idx_acc, int):
                account_accessor(idx_acc)
                idx_cnt = int(accessors[idx_acc].get("count", 0))
                if mode == 4:  # TRIANGLES
                    total_triangles += idx_cnt // 3
                elif mode in (5, 6) and idx_cnt >= 3:
                    total_triangles += idx_cnt - 2
            elif mode == 4:
                total_triangles += vert_cnt // 3

            raw_min = pos_acc.get("min")
            raw_max = pos_acc.get("max")
            valid_minmax = (
                isinstance(raw_min, list)
                and len(raw_min) == 3
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in raw_min)
                and isinstance(raw_max, list)
                and len(raw_max) == 3
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in raw_max)
            )
            if valid_minmax:
                xs = (float(raw_min[0]), float(raw_max[0]))
                ys = (float(raw_min[1]), float(raw_max[1]))
                zs = (float(raw_min[2]), float(raw_max[2]))
                for world_m in matrices:
                    for cx in xs:
                        for cy in ys:
                            for cz in zs:
                                tx, ty, tz = _transform_point(world_m, cx, cy, cz)
                                expand_aabb(tx, ty, tz)
            else:
                missing_pbr_pos_bounds.append(f"{mesh_name}.primitive[{p_idx}]")
                pts = _read_accessor_floats(doc, buffers, pos_idx)
                if pts:
                    for world_m in matrices:
                        for pt in pts:
                            tx, ty, tz = _transform_point(world_m, pt[0], pt[1], pt[2])
                            expand_aabb(tx, ty, tz)

    if pbr_primitives == 0 or not has_bounds:
        raise UnableError(
            "E_NO_PBR_GEOMETRY",
            f"No PBR mesh geometry with finite positions found in companion GLB `{display}`.",
        )

    pbr_mesh_vram_bytes = mesh_fallback_bytes
    for bv_idx in sorted(mesh_bv_indices):
        bv = buffer_views[bv_idx]
        if isinstance(bv, dict):
            pbr_mesh_vram_bytes += max(0, int(bv.get("byteLength", 0)))

    # Decode embedded images for RGBA8 + 1.33x mipmap VRAM estimation
    images = doc.get("images", [])
    texture_items: list[dict[str, Any]] = []
    pbr_texture_vram_bytes = 0
    if isinstance(images, list):
        for img_idx, img in enumerate(images):
            if not isinstance(img, dict):
                continue
            raw_img = _extract_image_bytes(doc, buffers, img)
            decoded = _decode_image_dimensions(raw_img) if raw_img else None
            img_name = str(img.get("name") or f"image[{img_idx}]")
            if decoded is not None:
                fmt_name, w, h = decoded
                tex_vram = int(round(w * h * 4 * MIPMAP_MULTIPLIER))
                pbr_texture_vram_bytes += tex_vram
                texture_items.append(
                    {
                        "index": img_idx,
                        "name": img_name,
                        "format": fmt_name,
                        "width": w,
                        "height": h,
                        "encoded_bytes": len(raw_img),
                        "vram_bytes": tex_vram,
                        "vram_human": format_bytes(tex_vram),
                        "dimension_decoded": True,
                    }
                )
            else:
                fallback_bytes = len(raw_img)
                pbr_texture_vram_bytes += fallback_bytes
                texture_items.append(
                    {
                        "index": img_idx,
                        "name": img_name,
                        "format": str(img.get("mimeType") or "unknown"),
                        "width": None,
                        "height": None,
                        "encoded_bytes": len(raw_img),
                        "vram_bytes": fallback_bytes,
                        "vram_human": format_bytes(fallback_bytes),
                        "dimension_decoded": False,
                    }
                )

    dx = max_x - min_x
    dy = max_y - min_y
    dz = max_z - min_z
    diagonal_m = math.sqrt(dx * dx + dy * dy + dz * dz)
    max_extent_m = max(dx, dy, dz)
    center = [(min_x + max_x) * 0.5, (min_y + max_y) * 0.5, (min_z + max_z) * 0.5]

    return {
        "path": display,
        "file_bytes": len(data) + external_bytes,
        "file_human": format_bytes(len(data) + external_bytes),
        "pbr_primitives": pbr_primitives,
        "total_vertices": total_vertices,
        "total_triangles": total_triangles,
        "mesh_vram_bytes": pbr_mesh_vram_bytes,
        "mesh_vram_human": format_bytes(pbr_mesh_vram_bytes),
        "texture_count": len(texture_items),
        "texture_vram_bytes": pbr_texture_vram_bytes,
        "texture_vram_human": format_bytes(pbr_texture_vram_bytes),
        "textures": texture_items,
        "aabb_min": [round(min_x, 6), round(min_y, 6), round(min_z, 6)],
        "aabb_max": [round(max_x, 6), round(max_y, 6), round(max_z, 6)],
        "aabb_size": [round(dx, 6), round(dy, 6), round(dz, 6)],
        "aabb_center": [round(c, 6) for c in center],
        "diagonal_m": round(diagonal_m, 6),
        "max_extent_m": round(max_extent_m, 6),
        "missing_position_bounds_locations": missing_pbr_pos_bounds,
    }


def _resolve_hybrid_profile(
    profile_name: str,
    *,
    max_storage_buffer_mib: float | None = None,
    max_total_vram_mib: float | None = None,
    max_scale_ratio: float | None = None,
) -> HybridProfile:
    if profile_name not in HYBRID_PROFILES:
        raise UnableError(
            "E_INVALID_ARGS",
            f"Unsupported hybrid profile `{profile_name}`; expected one of {', '.join(sorted(HYBRID_PROFILES))}.",
        )
    prof = HYBRID_PROFILES[profile_name]
    updates: dict[str, Any] = {}
    if max_storage_buffer_mib is not None:
        if not math.isfinite(max_storage_buffer_mib) or max_storage_buffer_mib <= 0.0:
            raise UnableError("E_INVALID_ARGS", "--max-storage-buffer-mib must be a finite positive number.")
        updates["max_storage_buffer_mib"] = float(max_storage_buffer_mib)
    if max_total_vram_mib is not None:
        if not math.isfinite(max_total_vram_mib) or max_total_vram_mib <= 0.0:
            raise UnableError("E_INVALID_ARGS", "--max-total-vram-mib must be a finite positive number.")
        updates["max_total_vram_mib"] = float(max_total_vram_mib)
    if max_scale_ratio is not None:
        if not math.isfinite(max_scale_ratio) or max_scale_ratio < 1.0:
            raise UnableError("E_INVALID_ARGS", "--max-scale-ratio must be a finite number >= 1.0.")
        updates["max_scale_ratio"] = float(max_scale_ratio)
    return replace(prof, **updates)


def audit_hybrid_budget(
    splat_path: str | Path,
    pbr_path: str | Path,
    *,
    profile: str = "mobile-webgpu-128m",
    max_storage_buffer_mib: float | None = None,
    max_total_vram_mib: float | None = None,
    max_scale_ratio: float | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> dict[str, Any]:
    """Run offline joint WebGPU VRAM & physical scale-parity gate for a Splat + PBR GLB pair."""
    hprof = _resolve_hybrid_profile(
        profile,
        max_storage_buffer_mib=max_storage_buffer_mib,
        max_total_vram_mib=max_total_vram_mib,
        max_scale_ratio=max_scale_ratio,
    )
    t0 = time.perf_counter()

    splat_asset = parse_asset(
        splat_path,
        profile=TARGET_PROFILES["mobile-webgpu"],
        max_file_bytes=max_file_bytes,
    )
    pbr = parse_pbr_glb(pbr_path, max_file_bytes=max_file_bytes)

    splat_vram = estimate_vram_breakdown(splat_asset.num_splats, splat_asset.sh_degree)
    splat_storage_bytes = splat_vram["total_vram_bytes"]
    splat_storage_mib = splat_storage_bytes / float(MIB)

    pbr_mesh_bytes = int(pbr["mesh_vram_bytes"])
    pbr_tex_bytes = int(pbr["texture_vram_bytes"])
    total_hybrid_bytes = splat_storage_bytes + pbr_mesh_bytes + pbr_tex_bytes
    total_hybrid_mib = total_hybrid_bytes / float(MIB)

    max_storage_bytes = int(round(hprof.max_storage_buffer_mib * MIB))
    max_total_bytes = int(round(hprof.max_total_vram_mib * MIB))

    findings: list[Finding] = []

    # --- SG301: WebGPU Storage Buffer Binding & Combined Hybrid Total VRAM Gate ---
    storage_over = splat_storage_bytes > max_storage_bytes
    total_over = total_hybrid_bytes > max_total_bytes
    if storage_over or total_over:
        parts: list[str] = []
        if storage_over:
            parts.append(
                f"splat WebGPU storage buffer {splat_storage_mib:.2f} MiB ({format_bytes(splat_storage_bytes)}) "
                f"exceeds maxStorageBufferBindingSize cap {hprof.max_storage_buffer_mib:.2f} MiB"
            )
        if total_over:
            parts.append(
                f"combined hybrid VRAM {total_hybrid_mib:.2f} MiB "
                f"(splat {splat_storage_mib:.2f} + PBR mesh {pbr_mesh_bytes / MIB:.2f} "
                f"+ PBR textures {pbr_tex_bytes / MIB:.2f} MiB) "
                f"exceeds {hprof.max_total_vram_mib:.2f} MiB"
            )
        findings.append(
            Finding(
                rule_id="SG301",
                rule_name="hybrid-vram-storage-budget",
                family="SG3xx",
                severity="high",
                message=f"Hybrid WebGPU VRAM/storage budget exceeded for `{hprof.name}`: " + "; ".join(parts) + ".",
                detail=(
                    f"splat_storage={splat_storage_mib:.2f} MiB (limit {hprof.max_storage_buffer_mib:.2f} MiB) | "
                    f"total_hybrid={total_hybrid_mib:.2f} MiB (limit {hprof.max_total_vram_mib:.2f} MiB) | "
                    f"pbr_mesh={format_bytes(pbr_mesh_bytes)}, pbr_textures={format_bytes(pbr_tex_bytes)} ({pbr['texture_count']} image(s))"
                ),
                remediation=(
                    "Strip higher-order SH (`splatgate pack-glb --sh-degree 0` or `splatgate strip --sh-degree 0`), "
                    "prune low-opacity splats below the WebGPU maxStorageBufferBindingSize cap, and downscale or "
                    "KTX2-compress oversized PBR textures."
                ),
                measured={
                    "splat_storage_bytes": splat_storage_bytes,
                    "splat_storage_mib": round(splat_storage_mib, 4),
                    "max_storage_buffer_mib": hprof.max_storage_buffer_mib,
                    "storage_over": storage_over,
                    "pbr_mesh_vram_bytes": pbr_mesh_bytes,
                    "pbr_texture_vram_bytes": pbr_tex_bytes,
                    "total_hybrid_vram_bytes": total_hybrid_bytes,
                    "total_hybrid_vram_mib": round(total_hybrid_mib, 4),
                    "max_total_vram_mib": hprof.max_total_vram_mib,
                    "total_over": total_over,
                },
            )
        )

    # --- SG302: Hybrid Physical Scale & Coordinate-Frame Parity Gate ---
    sh = splat_asset.health
    splat_aabb_min = sh.aabb_min
    splat_aabb_max = sh.aabb_max
    splat_aabb_size = sh.aabb_size
    if splat_aabb_min and splat_aabb_max and splat_aabb_size:
        sdx, sdy, sdz = splat_aabb_size
        splat_diag = math.sqrt(sdx * sdx + sdy * sdy + sdz * sdz)
        splat_max_ext = max(sdx, sdy, sdz)
        splat_center = [(splat_aabb_min[i] + splat_aabb_max[i]) * 0.5 for i in range(3)]
    else:
        splat_diag = 0.0
        splat_max_ext = 0.0
        splat_center = None

    pbr_diag = float(pbr["diagonal_m"])
    pbr_max_ext = float(pbr["max_extent_m"])
    pbr_center = list(pbr["aabb_center"])

    scale_ratio: float | None = None
    pbr_to_splat_ratio: float | None = None
    center_offset_m: float | None = None
    parity_issues: list[str] = []

    if splat_diag > 1e-6 and pbr_diag > 1e-6:
        scale_ratio = max(splat_diag, pbr_diag) / min(splat_diag, pbr_diag)
        pbr_to_splat_ratio = pbr_diag / splat_diag
        if scale_ratio > hprof.max_scale_ratio:
            larger = "PBR GLB" if pbr_diag >= splat_diag else "Splat cloud"
            smaller = "Splat cloud" if pbr_diag >= splat_diag else "PBR GLB"
            unit_hint = ""
            if 80.0 <= scale_ratio <= 125.0:
                unit_hint = " (likely 100x cm-vs-m unit mismatch)"
            elif 800.0 <= scale_ratio <= 1250.0:
                unit_hint = " (likely 1000x mm-vs-m unit mismatch)"
            parity_issues.append(
                f"{larger} diagonal ({max(splat_diag, pbr_diag):.2f}m) is {scale_ratio:.1f}x larger than "
                f"{smaller} ({min(splat_diag, pbr_diag):.2f}m) > max ratio {hprof.max_scale_ratio:.1f}x{unit_hint}"
            )
    elif splat_diag <= 1e-6 or pbr_diag <= 1e-6:
        parity_issues.append(
            f"degenerate zero-extent AABB detected (splat_diag={splat_diag:.4f}m, pbr_diag={pbr_diag:.4f}m)"
        )

    if splat_center is not None:
        ox = splat_center[0] - pbr_center[0]
        oy = splat_center[1] - pbr_center[1]
        oz = splat_center[2] - pbr_center[2]
        center_offset_m = math.sqrt(ox * ox + oy * oy + oz * oz)
        ref_extent = max(splat_diag, pbr_diag, 1.0)
        allowed_offset = max(hprof.min_center_offset_allowance_m, ref_extent * hprof.max_scale_ratio)
        if center_offset_m > allowed_offset:
            parity_issues.append(
                f"center displacement {center_offset_m:.2f}m between Splat and PBR origins exceeds "
                f"{allowed_offset:.2f}m (coordinate-frame mismatch)"
            )

    if parity_issues:
        findings.append(
            Finding(
                rule_id="SG302",
                rule_name="hybrid-scale-frame-parity",
                family="SG3xx",
                severity="high",
                message="Hybrid physical scale / coordinate-frame mismatch: " + "; ".join(parity_issues) + ".",
                detail=(
                    f"splat_diag={splat_diag:.3f}m (max_ext={splat_max_ext:.3f}m, center={splat_center and [round(v, 3) for v in splat_center]}) | "
                    f"pbr_diag={pbr_diag:.3f}m (max_ext={pbr_max_ext:.3f}m, center={[round(v, 3) for v in pbr_center]}) | "
                    f"ratio={f'{scale_ratio:.2f}x' if scale_ratio is not None else 'n/a'} | "
                    f"center_offset={f'{center_offset_m:.2f}m' if center_offset_m is not None else 'n/a'}"
                ),
                remediation=(
                    "Normalize both the Gaussian Splat and companion PBR `.glb` to meters (1 unit = 1m) with a shared "
                    "world origin and apply/bake node transforms (removing stray 100x cm or 1000x mm node scales)."
                ),
                measured={
                    "splat_diagonal_m": round(splat_diag, 6),
                    "pbr_diagonal_m": round(pbr_diag, 6),
                    "scale_ratio": round(scale_ratio, 3) if scale_ratio is not None else None,
                    "pbr_to_splat_ratio": round(pbr_to_splat_ratio, 4) if pbr_to_splat_ratio is not None else None,
                    "max_scale_ratio": hprof.max_scale_ratio,
                    "center_offset_m": round(center_offset_m, 4) if center_offset_m is not None else None,
                },
            )
        )

    # --- SG303: Missing POSITION min/max bounds on .glb/.gltf splat asset ---
    missing_bounds_cnt = int(splat_asset.metadata.get("missing_position_bounds_count", 0))
    missing_bounds_locs = list(splat_asset.metadata.get("missing_position_bounds_locations", []))
    if splat_asset.container in ("glb", "gltf") and missing_bounds_cnt > 0:
        findings.append(
            Finding(
                rule_id="SG303",
                rule_name="missing-glb-position-bounds",
                family="SG3xx",
                severity="medium",
                message=(
                    f"Splat `{splat_asset.container}` has {missing_bounds_cnt} `KHR_gaussian_splatting` primitive(s) "
                    "missing required `POSITION` accessor `min`/`max` bounds."
                ),
                detail=f"Missing bounds at: {', '.join(missing_bounds_locs)}",
                remediation=(
                    "Repack with `splatgate pack-glb <input.ply> --out <new.glb>` or compute exact float32 "
                    "`min`/`max` arrays on every `POSITION` accessor for glTF 2.0 frustum culling."
                ),
                measured={
                    "missing_position_bounds_count": missing_bounds_cnt,
                    "locations": missing_bounds_locs,
                },
            )
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    exit_code = 1 if findings else 0
    status = "fail" if findings else "pass"

    counts_by_rule: dict[str, int] = {}
    counts_by_severity: dict[str, int] = {"high": 0, "medium": 0, "low": 0}
    for f in findings:
        counts_by_rule[f.rule_id] = counts_by_rule.get(f.rule_id, 0) + 1
        counts_by_severity[f.severity] = counts_by_severity.get(f.severity, 0) + 1

    report: dict[str, Any] = {
        "splatgate_version": __version__,
        "command": "hybrid-budget",
        "read_only": True,
        "status": status,
        "exit_code": exit_code,
        "profile": hprof.to_dict(),
        "elapsed_ms": elapsed_ms,
        "splat": {
            "path": splat_asset.display_path,
            "container": splat_asset.container,
            "format_variant": splat_asset.format_variant,
            "file_bytes": splat_asset.file_bytes,
            "file_human": format_bytes(splat_asset.file_bytes),
            "num_splats": splat_asset.num_splats,
            "sh_degree": splat_asset.sh_degree,
            "aabb_min": [round(v, 6) for v in splat_aabb_min] if splat_aabb_min else None,
            "aabb_max": [round(v, 6) for v in splat_aabb_max] if splat_aabb_max else None,
            "aabb_size": [round(v, 6) for v in splat_aabb_size] if splat_aabb_size else None,
            "aabb_center": [round(v, 6) for v in splat_center] if splat_center else None,
            "diagonal_m": round(splat_diag, 6),
            "max_extent_m": round(splat_max_ext, 6),
            "missing_position_bounds_count": missing_bounds_cnt,
        },
        "pbr": pbr,
        "vram": {
            "splat_base_bytes": splat_vram["base_splat_buffer_bytes"],
            "splat_sh_bytes": splat_vram["sh_rest_buffer_bytes"],
            "splat_radix_scratch_bytes": splat_vram["radix_sort_scratch_bytes"],
            "splat_storage_bytes": splat_storage_bytes,
            "splat_storage_mib": round(splat_storage_mib, 4),
            "splat_storage_human": format_bytes(splat_storage_bytes),
            "pbr_mesh_vram_bytes": pbr_mesh_bytes,
            "pbr_mesh_vram_mib": round(pbr_mesh_bytes / float(MIB), 4),
            "pbr_mesh_vram_human": format_bytes(pbr_mesh_bytes),
            "pbr_texture_vram_bytes": pbr_tex_bytes,
            "pbr_texture_vram_mib": round(pbr_tex_bytes / float(MIB), 4),
            "pbr_texture_vram_human": format_bytes(pbr_tex_bytes),
            "total_hybrid_vram_bytes": total_hybrid_bytes,
            "total_hybrid_vram_mib": round(total_hybrid_mib, 4),
            "total_hybrid_vram_human": format_bytes(total_hybrid_bytes),
            "max_storage_buffer_mib": hprof.max_storage_buffer_mib,
            "max_total_vram_mib": hprof.max_total_vram_mib,
        },
        "parity": {
            "splat_diagonal_m": round(splat_diag, 6),
            "pbr_diagonal_m": round(pbr_diag, 6),
            "scale_ratio": round(scale_ratio, 3) if scale_ratio is not None else None,
            "pbr_to_splat_ratio": round(pbr_to_splat_ratio, 4) if pbr_to_splat_ratio is not None else None,
            "max_scale_ratio": hprof.max_scale_ratio,
            "center_offset_m": round(center_offset_m, 4) if center_offset_m is not None else None,
        },
        "summary": {
            "finding_count": len(findings),
            "blocking_count": len(findings),
            "counts_by_rule": dict(sorted(counts_by_rule.items())),
            "counts_by_severity": counts_by_severity,
        },
        "findings": [f.to_dict() for f in findings],
    }
    return redact_data(report, scrub_secret_tokens=True)


def render_hybrid_json(report: dict[str, Any]) -> str:
    safe = redact_data(report, scrub_secret_tokens=True)
    return json.dumps(safe, indent=2, sort_keys=False, ensure_ascii=False) + "\n"


def render_hybrid_markdown(report: dict[str, Any]) -> str:
    safe = redact_data(report, scrub_secret_tokens=True)
    sp = safe["splat"]
    pbr = safe["pbr"]
    v = safe["vram"]
    par = safe["parity"]
    prof = safe["profile"]
    summary = safe["summary"]
    status = str(safe["status"]).upper()
    ratio_str = f"{par['scale_ratio']:.2f}x" if par["scale_ratio"] is not None else "n/a"
    offset_str = f"{par['center_offset_m']:.2f} m" if par["center_offset_m"] is not None else "n/a"

    lines = [
        f"# splatgate Hybrid WebGPU Budget Report — {status}",
        "",
        f"- **Version**: `splatgate {safe['splatgate_version']}` (`{safe['elapsed_ms']} ms`)",
        f"- **Profile**: `{prof['name']}` (storage cap `{prof['max_storage_buffer_mib']:.1f} MiB`, total VRAM cap `{prof['max_total_vram_mib']:.1f} MiB`, max scale ratio `{prof['max_scale_ratio']:.1f}x`)",
        f"- **Status**: `{safe['status']}` (exit `{safe['exit_code']}`, findings `{summary['finding_count']}`)",
        f"- **Splat Asset**: `{sp['path']}` (`{sp['format_variant']}`, `{sp['num_splats']:,}` splats, `SH-{sp['sh_degree']}`, `{sp['file_human']}`)",
        f"- **Companion PBR GLB**: `{pbr['path']}` (`{pbr['pbr_primitives']}` prims, `{pbr['total_triangles']:,}` tris, `{pbr['texture_count']}` textures, `{pbr['file_human']}`)",
        "",
        "## Joint WebGPU VRAM Breakdown",
        "",
        "| Component | Bytes | Human | Share |",
        "| :--- | ---: | ---: | ---: |",
    ]
    tot = max(1, int(v["total_hybrid_vram_bytes"]))
    rows = [
        ("Splat Base Storage", v["splat_base_bytes"]),
        ("Splat Higher-Order SH", v["splat_sh_bytes"]),
        ("Splat Radix-Sort Scratch", v["splat_radix_scratch_bytes"]),
        ("PBR Mesh Buffers", v["pbr_mesh_vram_bytes"]),
        ("PBR Textures (RGBA8 + 1.33x mips)", v["pbr_texture_vram_bytes"]),
        ("**Total Hybrid VRAM**", v["total_hybrid_vram_bytes"]),
    ]
    for label, bval in rows:
        pct = (int(bval) / tot) * 100.0 if v["total_hybrid_vram_bytes"] else 0.0
        lines.append(f"| {label} | `{int(bval):,}` | `{format_bytes(int(bval))}` | `{pct:.1f}%` |")

    lines.extend(
        [
            "",
            "## Physical Scale & Frame Parity",
            "",
            f"- **Splat AABB Diagonal**: `{par['splat_diagonal_m']:.3f} m` (`size={sp['aabb_size']}`)",
            f"- **PBR GLB AABB Diagonal**: `{par['pbr_diagonal_m']:.3f} m` (`size={pbr['aabb_size']}`)",
            f"- **Extent Scale Ratio**: `{ratio_str}` (limit `{par['max_scale_ratio']:.1f}x`)",
            f"- **Origin Center Displacement**: `{offset_str}`",
            "",
        ]
    )

    findings = safe.get("findings", [])
    if not findings:
        lines.extend(
            [
                "## Findings",
                "",
                "All hybrid WebGPU budget (`SG301`), physical scale/frame parity (`SG302`), and GLB bounds (`SG303`) checks passed.",
                "",
            ]
        )
    else:
        lines.extend(["## Findings", ""])
        for idx, item in enumerate(findings, start=1):
            lines.append(
                f"### {idx}. `{item['rule_id']}` ({item['rule_name']}) — `{item['severity'].upper()}`"
            )
            lines.append("")
            lines.append(item["message"])
            lines.append("")
            lines.append(f"- **Detail**: `{item['detail']}`")
            lines.append(f"- **Remediation**: {item['remediation']}")
            lines.append("")

    return redact_text("\n".join(lines), scrub_secret_tokens=True)


def render_hybrid_html(report: dict[str, Any]) -> str:
    """Render a zero-script, CSP-hardened standalone HTML hybrid budget report."""
    safe = redact_data(report, scrub_secret_tokens=True)
    sp = safe["splat"]
    pbr = safe["pbr"]
    v = safe["vram"]
    par = safe["parity"]
    prof = safe["profile"]
    summary = safe["summary"]
    is_pass = str(safe["status"]).lower() == "pass"
    badge_bg = "#065f46" if is_pass else "#7f1d1d"
    badge_fg = "#6ee7b7" if is_pass else "#fca5a5"
    status_label = "PASS (EXIT 0)" if is_pass else "FAIL (EXIT 1)"
    ratio_str = f"{par['scale_ratio']:.2f}x" if par["scale_ratio"] is not None else "n/a"

    finding_blocks: list[str] = []
    for item in safe.get("findings", []):
        sev = str(item.get("severity", "medium")).lower()
        sev_color = "#f87171" if sev == "high" else ("#fbbf24" if sev == "medium" else "#38bdf8")
        finding_blocks.append(
            '<section class="finding">'
            '<div class="finding-head">'
            f'<span class="rule">{_esc(item["rule_id"])}</span>'
            f'<span class="rname">{_esc(item["rule_name"])}</span>'
            f'<span class="sev" style="color:{sev_color}">{_esc(sev.upper())}</span>'
            f'<span class="fam">{_esc(item["family"])}</span>'
            "</div>"
            f'<p class="msg">{_esc(item["message"])}</p>'
            f'<pre class="detail">{_esc(item["detail"])}</pre>'
            f'<p class="remedy"><strong>Remediation:</strong> {_esc(item["remediation"])}</p>'
            "</section>"
        )

    findings_section = (
        "\n".join(finding_blocks)
        if finding_blocks
        else '<section class="finding"><p class="msg">Zero SG3xx hybrid VRAM, storage-buffer, scale-parity, or GLB bounds issues detected.</p></section>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta http-equiv="Content-Security-Policy" content="{html.escape(CSP_POLICY, quote=False)}">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>splatgate Hybrid Budget Report — {_esc(safe['status'].upper())}</title>
  <style>
    body {{
      margin: 0;
      padding: 28px;
      background: #0b1020;
      color: #e2e8f0;
      font-family: system-ui, -apple-system, Segoe UI, sans-serif;
      line-height: 1.5;
    }}
    .wrap {{ max-width: 980px; margin: 0 auto; }}
    .header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 20px 24px;
      background: #0f172a;
      border: 1px solid #1e293b;
      border-radius: 12px;
      margin-bottom: 20px;
    }}
    h1 {{ margin: 0; font-size: 22px; font-family: ui-monospace, Consolas, monospace; }}
    .badge {{
      padding: 6px 14px;
      border-radius: 999px;
      font-family: ui-monospace, Consolas, monospace;
      font-weight: 700;
      font-size: 13px;
      background: {badge_bg};
      color: {badge_fg};
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }}
    .card {{
      background: #0f172a;
      border: 1px solid #1e293b;
      border-radius: 10px;
      padding: 14px 16px;
    }}
    .label {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }}
    .value {{ font-size: 18px; font-weight: 700; font-family: ui-monospace, Consolas, monospace; margin-top: 4px; }}
    .sub {{ font-size: 11px; color: #64748b; font-family: ui-monospace, Consolas, monospace; margin-top: 2px; }}
    .finding {{
      background: #0f172a;
      border: 1px solid #334155;
      border-radius: 10px;
      padding: 16px 18px;
      margin-bottom: 14px;
    }}
    .finding-head {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      margin-bottom: 8px;
      font-family: ui-monospace, Consolas, monospace;
      font-size: 13px;
    }}
    .rule {{ background: #1e293b; color: #38bdf8; padding: 2px 8px; border-radius: 6px; font-weight: 700; }}
    .rname {{ color: #f8fafc; font-weight: 600; }}
    .fam {{ color: #94a3b8; margin-left: auto; }}
    .msg {{ margin: 6px 0 8px; color: #cbd5e1; }}
    .remedy {{ margin: 8px 0 0; font-size: 13px; color: #93c5fd; }}
    .mono {{ font-family: ui-monospace, Consolas, monospace; font-size: 12px; color: #94a3b8; }}
    .detail {{
      background: #020617;
      border: 1px solid #1e293b;
      border-radius: 8px;
      padding: 10px 12px;
      overflow-x: auto;
      font-family: ui-monospace, Consolas, monospace;
      font-size: 12px;
      color: #fca5a5;
      margin: 6px 0 0;
    }}
    .footer {{ margin-top: 24px; font-size: 12px; color: #64748b; font-family: ui-monospace, Consolas, monospace; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <div>
        <h1>splatgate Hybrid WebGPU Budget &amp; Scale Gate</h1>
        <div class="mono">splatgate {_esc(safe['splatgate_version'])} &middot; splat={_esc(sp['path'])} &middot; pbr={_esc(pbr['path'])} &middot; profile={_esc(prof['name'])} &middot; {_esc(safe['elapsed_ms'])} ms</div>
      </div>
      <div class="badge">{_esc(status_label)}</div>
    </div>
    <div class="grid">
      <div class="card"><div class="label">Splat Storage</div><div class="value">{_esc(v['splat_storage_human'])}</div><div class="sub">cap {_esc(f"{prof['max_storage_buffer_mib']:.1f} MiB")}</div></div>
      <div class="card"><div class="label">Total Hybrid VRAM</div><div class="value">{_esc(v['total_hybrid_vram_human'])}</div><div class="sub">cap {_esc(f"{prof['max_total_vram_mib']:.1f} MiB")}</div></div>
      <div class="card"><div class="label">PBR Mesh + Tex</div><div class="value">{_esc(format_bytes(int(v['pbr_mesh_vram_bytes']) + int(v['pbr_texture_vram_bytes'])))}</div><div class="sub">{_esc(pbr['texture_count'])} tex ({_esc(v['pbr_texture_vram_human'])})</div></div>
      <div class="card"><div class="label">Scale Ratio</div><div class="value">{_esc(ratio_str)}</div><div class="sub">cap {_esc(f"{prof['max_scale_ratio']:.1f}x")} &middot; hits {_esc(summary['finding_count'])}</div></div>
    </div>
    {findings_section}
    <div class="footer">Generated offline by splatgate (zero scripts, CSP-hardened, host paths redacted to &lt;USER_HOME&gt;, secrets scrubbed to &lt;REDACTED_SECRET&gt;).</div>
  </div>
</body>
</html>
"""


def render_hybrid_card_svg(report: dict[str, Any]) -> str:
    """Render a self-contained, zero-script, redacted `hybrid-budget-card.svg` visual breakdown."""
    safe = redact_data(report, scrub_secret_tokens=True)
    sp = safe["splat"]
    pbr = safe["pbr"]
    v = safe["vram"]
    par = safe["parity"]
    prof = safe["profile"]
    summary = safe["summary"]
    is_pass = str(safe["status"]).lower() == "pass"

    accent = "#34d399" if is_pass else "#f87171"
    pill_bg = "#065f46" if is_pass else "#7f1d1d"
    pill_fg = "#ecfdf5" if is_pass else "#fee2e2"
    verdict = f"PASS (exit {safe['exit_code']})" if is_pass else f"FAIL (exit {safe['exit_code']})"

    max_bar_w = 340
    storage_cap_b = max(1.0, prof["max_storage_buffer_mib"] * MIB)
    total_cap_b = max(1.0, prof["max_total_vram_mib"] * MIB)

    stor_ratio = float(v["splat_storage_bytes"]) / storage_cap_b
    stor_w = max(8, min(max_bar_w, int(round(min(stor_ratio, 1.0) * max_bar_w))))
    stor_c = "#ef4444" if stor_ratio > 1.0 else ("#f59e0b" if stor_ratio > 0.8 else "#38bdf8")

    # Stacked segments for total hybrid VRAM (splat vs PBR mesh vs PBR textures)
    tot_b = float(v["total_hybrid_vram_bytes"])
    tot_ratio = tot_b / total_cap_b
    tot_w = max(8, min(max_bar_w, int(round(min(tot_ratio, 1.0) * max_bar_w))))
    if tot_b > 0:
        w_splat = int(round(tot_w * (float(v["splat_storage_bytes"]) / tot_b)))
        w_pbr_m = int(round(tot_w * (float(v["pbr_mesh_vram_bytes"]) / tot_b)))
        w_pbr_t = max(0, tot_w - w_splat - w_pbr_m)
    else:
        w_splat, w_pbr_m, w_pbr_t = 4, 2, 2

    ratio_val = par["scale_ratio"] if par["scale_ratio"] is not None else 1.0
    scale_ratio_frac = ratio_val / max(1.0, float(prof["max_scale_ratio"]))
    scale_w = max(8, min(max_bar_w, int(round(min(scale_ratio_frac, 1.0) * max_bar_w))))
    scale_c = "#ef4444" if ratio_val > prof["max_scale_ratio"] else "#10b981"

    rule_summary = (
        ", ".join(f"{k}:{cnt}" for k, cnt in sorted(summary["counts_by_rule"].items()))
        if summary["counts_by_rule"]
        else "All SG301-SG303 hybrid WebGPU checks passed"
    )
    if len(rule_summary) > 74:
        rule_summary = rule_summary[:71] + "..."

    def _trim(s: str, lim: int = 38) -> str:
        if len(s) <= lim:
            return s
        prefix = "<USER_HOME>/..." if s.startswith("<USER_HOME>") else "..."
        tail_len = max(8, lim - len(prefix))
        tail = s[-tail_len:]
        marker = "<REDACTED_SECRET>"
        if marker in s and marker not in tail:
            tail = f"{marker}/{Path(s.replace(chr(92), '/')).name}"
        return prefix + tail

    pair_label = f"{_trim(str(sp['path']))} + {_trim(str(pbr['path']))}"
    ratio_txt = f"{par['scale_ratio']:.2f}x" if par["scale_ratio"] is not None else "n/a"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="760" height="340" viewBox="0 0 760 340" role="img" aria-label="splatgate hybrid WebGPU budget card">
  <rect width="760" height="340" rx="14" fill="#0b1020"/>
  <rect x="1.5" y="1.5" width="757" height="337" rx="13" fill="none" stroke="#253252" stroke-width="2"/>

  <text x="28" y="40" fill="#f8fafc" font-family="ui-monospace, Consolas, monospace" font-size="20" font-weight="700">splatgate hybrid budget card</text>
  <rect x="576" y="18" width="156" height="30" rx="15" fill="{pill_bg}"/>
  <text x="654" y="38" text-anchor="middle" fill="{pill_fg}" font-family="ui-monospace, Consolas, monospace" font-size="13" font-weight="700">{_esc(verdict)}</text>

  <text x="28" y="66" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="12">{_esc(pair_label)} | {_esc(prof['name'])} | {_esc(safe['elapsed_ms'])} ms</text>

  <!-- Splat Storage Buffer Binding -->
  <text x="28" y="106" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="13">Splat Buffer</text>
  <rect x="170" y="94" width="{max_bar_w}" height="14" rx="7" fill="#1e293b"/>
  <rect x="170" y="94" width="{stor_w}" height="14" rx="7" fill="{stor_c}"/>
  <text x="526" y="106" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">{_esc(v['splat_storage_human'])} / {_esc(f"{prof['max_storage_buffer_mib']:.0f} MiB")}</text>

  <!-- Combined Hybrid VRAM (stacked: Splat + PBR Mesh + PBR Textures) -->
  <text x="28" y="146" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="13">Hybrid VRAM</text>
  <rect x="170" y="134" width="{max_bar_w}" height="14" rx="7" fill="#1e293b"/>
  <rect x="170" y="134" width="{w_splat}" height="14" rx="4" fill="#38bdf8"/>
  <rect x="{170 + w_splat}" y="134" width="{w_pbr_m}" height="14" rx="2" fill="#10b981"/>
  <rect x="{170 + w_splat + w_pbr_m}" y="134" width="{w_pbr_t}" height="14" rx="4" fill="#f59e0b"/>
  <text x="526" y="146" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">{_esc(v['total_hybrid_vram_human'])} / {_esc(f"{prof['max_total_vram_mib']:.0f} MiB")}</text>

  <!-- Legend -->
  <rect x="170" y="156" width="10" height="8" rx="2" fill="#38bdf8"/>
  <text x="186" y="164" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="11">Splat {_esc(v['splat_storage_human'])}</text>
  <rect x="300" y="156" width="10" height="8" rx="2" fill="#10b981"/>
  <text x="316" y="164" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="11">PBR Mesh {_esc(v['pbr_mesh_vram_human'])}</text>
  <rect x="444" y="156" width="10" height="8" rx="2" fill="#f59e0b"/>
  <text x="460" y="164" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="11">PBR Tex {_esc(v['pbr_texture_vram_human'])}</text>

  <!-- Physical Scale Parity -->
  <text x="28" y="202" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="13">Scale Parity</text>
  <rect x="170" y="190" width="{max_bar_w}" height="14" rx="7" fill="#1e293b"/>
  <rect x="170" y="190" width="{scale_w}" height="14" rx="7" fill="{scale_c}"/>
  <text x="526" y="202" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">{_esc(ratio_txt)} (cap {_esc(f"{prof['max_scale_ratio']:.0f}x")})</text>
  <text x="170" y="220" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="11">Splat diag {_esc(f"{par['splat_diagonal_m']:.2f}m")} vs PBR diag {_esc(f"{par['pbr_diagonal_m']:.2f}m")}</text>

  <!-- SG3xx Findings Strip -->
  <rect x="28" y="240" width="704" height="44" rx="8" fill="#0f172a" stroke="#1e293b"/>
  <text x="42" y="267" fill="{accent}" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="600">SG3xx Hits ({_esc(summary['finding_count'])}): {_esc(rule_summary)}</text>

  <text x="28" y="314" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="11">splatgate v{_esc(safe['splatgate_version'])} | offline joint Splat + PBR WebGPU gate | RGBA8+1.33x mipmap texture VRAM</text>
</svg>
"""


def write_hybrid_report_bundle(report: dict[str, Any], out_dir: str | Path) -> dict[str, str]:
    """Create a brand-new output directory and emit report.json, report.md, report.html, and hybrid-budget-card.svg."""
    created = create_output_dir(out_dir)
    json_path = write_create_only_file(created / "report.json", render_hybrid_json(report))
    md_path = write_create_only_file(created / "report.md", render_hybrid_markdown(report))
    html_path = write_create_only_file(created / "report.html", render_hybrid_html(report))
    svg_path = write_create_only_file(created / "hybrid-budget-card.svg", render_hybrid_card_svg(report))
    return {
        "report_json": redact_text(json_path.as_posix(), scrub_secret_tokens=True),
        "report_md": redact_text(md_path.as_posix(), scrub_secret_tokens=True),
        "report_html": redact_text(html_path.as_posix(), scrub_secret_tokens=True),
        "hybrid_budget_card_svg": redact_text(svg_path.as_posix(), scrub_secret_tokens=True),
    }
