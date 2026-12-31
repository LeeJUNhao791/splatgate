"""Offline 3DGS / `KHR_gaussian_splatting` Multi-Chunk Streaming LOD Pyramid & WebGPU Storage-Buffer Gate.

Implements `splatgate stream-lod <manifest-or-dir>` using pure Python 3.11+ stdlib (zero third-party deps,
strictly read-only on inputs, create-only on `--out`):
  - Supports both 3D Tiles hierarchical `tileset.json` (`root` tree with `geometricError`, `boundingVolume`
    `box` / `sphere` / `aabb`, optional `transform`, `content.uri`, `children`) and Tiered LOD / Chunk
    manifests (`levels` or `chunks` with `id`, `lod`/`level`, `uri`, `geometric_error`, `aabb`/`bounding_box`,
    `active_group`/`frustum_group`, `max_active_chunks`, `concurrent_views`).
  - Strictly resolves relative chunk URIs within the manifest's base directory, failing closed (exit 2) on
    `..` traversal, absolute/UNC/remote URIs, POSIX symlinks / Windows reparse points, missing/corrupt files,
    or oversized manifests/chunks.
  - Evaluates deterministic `SG4xx` rules:
      * SG401: First-Paint Entry Chunk Bloat & Intra-Tier Fat-Tail Chunk Skew
      * SG402: LOD Hierarchy Inversion, Spatial Bounding-Volume Escape & Far-LOD SH Waste
      * SG403: Worst-Case Concurrent WebGPU `StorageBuffer` Bindings, Single-Chunk Binding & Sort-Scratch VRAM Overrun
  - Emits redacted text / JSON / Markdown / zero-script CSP HTML and create-only `--out` bundle
    (`report.json`, `report.md`, `report.html`, `stream-lod-card.svg`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import html
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
from typing import Any
from urllib.parse import unquote

from splatgate import __version__
from splatgate.contracts import TARGET_PROFILES
from splatgate.errors import UnableError
from splatgate.models import Finding, ParsedAsset
from splatgate.parsers import parse_asset
from splatgate.parsers.gltf import _IDENTITY_MAT4, _mat4_mul, _transform_point
from splatgate.reporter import CSP_POLICY
from splatgate.safety import (
    DEFAULT_MAX_FILE_BYTES,
    check_not_symlink,
    create_output_dir,
    format_display_path,
    is_symlink_or_reparse_point,
    is_within_root,
    read_bytes_bounded,
    redact_data,
    redact_text,
    reject_path_traversal,
    write_create_only_file,
)
from splatgate.vram import (
    RADIX_HISTOGRAM_MIN_BYTES,
    RADIX_SORT_PER_SPLAT_BYTES,
    estimate_vram_breakdown,
    format_bytes,
)

MIB = 1024 * 1024
DEFAULT_MAX_MANIFEST_BYTES = 16 * 1024 * 1024  # 16 MiB cap for manifest JSON
MAX_MANIFEST_TREE_DEPTH = 64
MAX_MANIFEST_NODES = 4096
SKEW_RATIO_THRESHOLD = 3.0
SKEW_MIN_BYTES = 2 * MIB  # 2 MiB floor before byte skew flags frame-pacing stalls
SKEW_MIN_SPLATS = 50_000  # 50k splats floor before splat-count skew flags stalls
FAR_LOD_MAX_SH_DEGREE = 1  # sh_degree >= 2 in non-finest tiers is flagged by SG402

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True)
class StreamLodProfile:
    """Explicit multi-chunk streaming LOD & concurrent WebGPU thresholds."""

    name: str
    max_entry_mb: float
    max_entry_splats: int
    vram_budget_mb: float
    max_storage_buffers: int = 8
    max_storage_binding_mb: float = 128.0
    bounds_epsilon_m: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


STREAM_LOD_PROFILES: dict[str, StreamLodProfile] = {
    "mobile-webgpu-128m": StreamLodProfile(
        name="mobile-webgpu-128m",
        max_entry_mb=8.0,
        max_entry_splats=300_000,
        vram_budget_mb=128.0,
        max_storage_buffers=8,
        max_storage_binding_mb=128.0,
        bounds_epsilon_m=0.05,
    ),
    "desktop-webgpu-256m": StreamLodProfile(
        name="desktop-webgpu-256m",
        max_entry_mb=16.0,
        max_entry_splats=750_000,
        vram_budget_mb=256.0,
        max_storage_buffers=8,
        max_storage_binding_mb=256.0,
        bounds_epsilon_m=0.05,
    ),
}


@dataclass(frozen=True)
class DeclaredBounds:
    """Normalized spatial bounding volume declared in a streaming manifest."""

    kind: str  # "box" | "sphere" | "aabb"
    aabb_min: tuple[float, float, float]
    aabb_max: tuple[float, float, float]
    sphere_center: tuple[float, float, float] | None = None
    sphere_radius: float | None = None
    box_raw: tuple[float, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "aabb_min": [round(v, 6) for v in self.aabb_min],
            "aabb_max": [round(v, 6) for v in self.aabb_max],
        }
        if self.kind == "sphere" and self.sphere_center is not None and self.sphere_radius is not None:
            out["sphere_center"] = [round(v, 6) for v in self.sphere_center]
            out["sphere_radius"] = round(self.sphere_radius, 6)
        return out


@dataclass
class ChunkRecord:
    """Inspected splat chunk within a streaming LOD hierarchy."""

    chunk_id: str
    uri: str
    display_path: str
    tier: int
    is_entry: bool
    is_finest: bool
    parent_id: str | None
    geometric_error: float | None
    declared_bounds: DeclaredBounds | None
    ancestor_bounds: list[tuple[str, DeclaredBounds]]
    active_groups: list[str]
    additive_ancestors: list[str]
    container: str
    format_variant: str
    file_bytes: int
    num_splats: int
    sh_degree: int
    storage_buffers: int
    base_splat_buffer_bytes: int
    sh_rest_buffer_bytes: int
    static_gpu_bytes: int
    max_single_binding_bytes: int
    nan_inf_total: int
    actual_aabb_min: list[float] | None
    actual_aabb_max: list[float] | None
    missing_position_bounds_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.chunk_id,
            "uri": self.uri,
            "path": self.display_path,
            "tier": self.tier,
            "is_entry": self.is_entry,
            "is_finest": self.is_finest,
            "parent_id": self.parent_id,
            "geometric_error": round(self.geometric_error, 6) if self.geometric_error is not None else None,
            "declared_bounds": self.declared_bounds.to_dict() if self.declared_bounds is not None else None,
            "active_groups": list(self.active_groups),
            "container": self.container,
            "format_variant": self.format_variant,
            "file_bytes": self.file_bytes,
            "file_human": format_bytes(self.file_bytes),
            "num_splats": self.num_splats,
            "sh_degree": self.sh_degree,
            "storage_buffers": self.storage_buffers,
            "base_splat_buffer_bytes": self.base_splat_buffer_bytes,
            "sh_rest_buffer_bytes": self.sh_rest_buffer_bytes,
            "static_gpu_bytes": self.static_gpu_bytes,
            "static_gpu_human": format_bytes(self.static_gpu_bytes),
            "max_single_binding_bytes": self.max_single_binding_bytes,
            "nan_inf_total": self.nan_inf_total,
            "actual_aabb_min": [round(v, 6) for v in self.actual_aabb_min] if self.actual_aabb_min else None,
            "actual_aabb_max": [round(v, 6) for v in self.actual_aabb_max] if self.actual_aabb_max else None,
            "missing_position_bounds_count": self.missing_position_bounds_count,
        }


def _esc(val: Any) -> str:
    return html.escape(redact_text(str(val), scrub_secret_tokens=True), quote=True)


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _require_num_list(val: Any, expected_len: int, context: str) -> list[float]:
    if not isinstance(val, list) or len(val) != expected_len or not all(_is_finite_num(x) for x in val):
        raise UnableError(
            "E_INVALID_MANIFEST",
            f"Expected list of {expected_len} finite numbers for {context}.",
        )
    return [float(x) for x in val]


def _parse_aabb_value(raw: Any, context: str) -> DeclaredBounds:
    if isinstance(raw, dict):
        if "min" not in raw or "max" not in raw:
            raise UnableError("E_INVALID_MANIFEST", f"AABB object in {context} must define `min` and `max`.")
        lo = _require_num_list(raw["min"], 3, f"{context}.min")
        hi = _require_num_list(raw["max"], 3, f"{context}.max")
    elif isinstance(raw, list) and len(raw) == 2 and isinstance(raw[0], list) and isinstance(raw[1], list):
        lo = _require_num_list(raw[0], 3, f"{context}[0]")
        hi = _require_num_list(raw[1], 3, f"{context}[1]")
    elif isinstance(raw, list) and len(raw) == 6:
        vals = _require_num_list(raw, 6, context)
        lo, hi = vals[:3], vals[3:]
    else:
        raise UnableError(
            "E_INVALID_MANIFEST",
            f"Unsupported AABB format in {context}; expected `{{min, max}}`, `[[min], [max]]`, or 6 numbers.",
        )

    if lo[0] > hi[0] or lo[1] > hi[1] or lo[2] > hi[2]:
        raise UnableError(
            "E_INVALID_MANIFEST",
            f"Inverted AABB (`min > max`) in {context}: min={lo}, max={hi}.",
        )
    return DeclaredBounds(
        kind="aabb",
        aabb_min=(lo[0], lo[1], lo[2]),
        aabb_max=(hi[0], hi[1], hi[2]),
    )


def _parse_bounding_volume(obj: dict[str, Any], context: str) -> DeclaredBounds | None:
    """Parse `boundingVolume` (`box` / `sphere` / `aabb`) or `aabb` / `bounding_box` from a manifest dict."""
    bv = obj.get("boundingVolume")
    if bv is None and "bounding_volume" in obj:
        bv = obj.get("bounding_volume")

    if bv is not None:
        if not isinstance(bv, dict):
            raise UnableError("E_INVALID_MANIFEST", f"`boundingVolume` in {context} must be an object.")
        if "box" in bv:
            vals = _require_num_list(bv["box"], 12, f"{context}.boundingVolume.box")
            cx, cy, cz = vals[0], vals[1], vals[2]
            ux, uy, uz = vals[3], vals[4], vals[5]
            vx, vy, vz = vals[6], vals[7], vals[8]
            wx, wy, wz = vals[9], vals[10], vals[11]
            hx = abs(ux) + abs(vx) + abs(wx)
            hy = abs(uy) + abs(vy) + abs(wy)
            hz = abs(uz) + abs(vz) + abs(wz)
            return DeclaredBounds(
                kind="box",
                aabb_min=(cx - hx, cy - hy, cz - hz),
                aabb_max=(cx + hx, cy + hy, cz + hz),
                box_raw=tuple(vals),
            )
        if "sphere" in bv:
            vals = _require_num_list(bv["sphere"], 4, f"{context}.boundingVolume.sphere")
            cx, cy, cz, r = vals
            if r < 0.0:
                raise UnableError(
                    "E_INVALID_MANIFEST",
                    f"Negative sphere radius ({r}) in {context}.boundingVolume.sphere.",
                )
            return DeclaredBounds(
                kind="sphere",
                aabb_min=(cx - r, cy - r, cz - r),
                aabb_max=(cx + r, cy + r, cz + r),
                sphere_center=(cx, cy, cz),
                sphere_radius=r,
            )
        if "aabb" in bv:
            return _parse_aabb_value(bv["aabb"], f"{context}.boundingVolume.aabb")
        raise UnableError(
            "E_INVALID_MANIFEST",
            f"`boundingVolume` in {context} must contain `box`, `sphere`, or `aabb`.",
        )

    for key in ("aabb", "bounding_box"):
        if key in obj and obj[key] is not None:
            raw_bb = obj[key]
            if isinstance(raw_bb, dict) and ("box" in raw_bb or "sphere" in raw_bb):
                return _parse_bounding_volume({"boundingVolume": raw_bb}, f"{context}.{key}")
            return _parse_aabb_value(raw_bb, f"{context}.{key}")

    return None


def _transform_aabb_corners(
    aabb_min: list[float] | tuple[float, float, float],
    aabb_max: list[float] | tuple[float, float, float],
    mat4: tuple[float, ...],
) -> tuple[list[float], list[float]]:
    if mat4 == _IDENTITY_MAT4:
        return [float(aabb_min[0]), float(aabb_min[1]), float(aabb_min[2])], [
            float(aabb_max[0]),
            float(aabb_max[1]),
            float(aabb_max[2]),
        ]
    xs = (float(aabb_min[0]), float(aabb_max[0]))
    ys = (float(aabb_min[1]), float(aabb_max[1]))
    zs = (float(aabb_min[2]), float(aabb_max[2]))
    min_x = min_y = min_z = math.inf
    max_x = max_y = max_z = -math.inf
    for cx in xs:
        for cy in ys:
            for cz in zs:
                tx, ty, tz = _transform_point(mat4, cx, cy, cz)
                min_x = min(min_x, tx)
                min_y = min(min_y, ty)
                min_z = min(min_z, tz)
                max_x = max(max_x, tx)
                max_y = max(max_y, ty)
                max_z = max(max_z, tz)
    return [min_x, min_y, min_z], [max_x, max_y, max_z]


def _transform_declared_bounds(bounds: DeclaredBounds, mat4: tuple[float, ...]) -> DeclaredBounds:
    if mat4 == _IDENTITY_MAT4:
        return bounds
    if bounds.kind == "box" and bounds.box_raw is not None:
        cx, cy, cz = _transform_point(mat4, bounds.box_raw[0], bounds.box_raw[1], bounds.box_raw[2])
        axes: list[tuple[float, float, float]] = []
        for off in (3, 6, 9):
            ax, ay, az = bounds.box_raw[off], bounds.box_raw[off + 1], bounds.box_raw[off + 2]
            tx = mat4[0] * ax + mat4[4] * ay + mat4[8] * az
            ty = mat4[1] * ax + mat4[5] * ay + mat4[9] * az
            tz = mat4[2] * ax + mat4[6] * ay + mat4[10] * az
            axes.append((tx, ty, tz))
        hx = sum(abs(a[0]) for a in axes)
        hy = sum(abs(a[1]) for a in axes)
        hz = sum(abs(a[2]) for a in axes)
        return DeclaredBounds(
            kind="box",
            aabb_min=(cx - hx, cy - hy, cz - hz),
            aabb_max=(cx + hx, cy + hy, cz + hz),
        )
    if bounds.kind == "sphere" and bounds.sphere_center is not None and bounds.sphere_radius is not None:
        tc = _transform_point(mat4, *bounds.sphere_center)
        s0 = math.sqrt(mat4[0] ** 2 + mat4[1] ** 2 + mat4[2] ** 2)
        s1 = math.sqrt(mat4[4] ** 2 + mat4[5] ** 2 + mat4[6] ** 2)
        s2 = math.sqrt(mat4[8] ** 2 + mat4[9] ** 2 + mat4[10] ** 2)
        tr = bounds.sphere_radius * max(s0, s1, s2)
        return DeclaredBounds(
            kind="sphere",
            aabb_min=(tc[0] - tr, tc[1] - tr, tc[2] - tr),
            aabb_max=(tc[0] + tr, tc[1] + tr, tc[2] + tr),
            sphere_center=tc,
            sphere_radius=tr,
        )
    lo, hi = _transform_aabb_corners(bounds.aabb_min, bounds.aabb_max, mat4)
    return DeclaredBounds(
        kind=bounds.kind,
        aabb_min=(lo[0], lo[1], lo[2]),
        aabb_max=(hi[0], hi[1], hi[2]),
    )


def _measure_bounds_escape(
    actual_min: list[float],
    actual_max: list[float],
    decl: DeclaredBounds,
) -> tuple[float, list[str]]:
    """Return `(max_escape_m, violation_axis_descriptions)` with zero false positives on spheres."""
    axes = ("x", "y", "z")
    details: list[str] = []

    if decl.kind == "sphere" and decl.sphere_center is not None and decl.sphere_radius is not None:
        cx, cy, cz = decl.sphere_center
        centers = (cx, cy, cz)
        r = decl.sphere_radius
        d_out = [
            max(0.0, actual_min[0] - cx, cx - actual_max[0]),
            max(0.0, actual_min[1] - cy, cy - actual_max[1]),
            max(0.0, actual_min[2] - cz, cz - actual_max[2]),
        ]
        max_esc = max(0.0, math.sqrt(d_out[0] ** 2 + d_out[1] ** 2 + d_out[2] ** 2) - r)
        for i, ax in enumerate(axes):
            other_sq = sum(d_out[j] ** 2 for j in range(3) if j != i)
            for label, face_val in ((f"-{ax}", actual_min[i]), (f"+{ax}", actual_max[i])):
                if (label.startswith("-") and face_val < centers[i] - r) or (
                    label.startswith("+") and face_val > centers[i] + r
                ):
                    face_dist = math.sqrt((face_val - centers[i]) ** 2 + other_sq)
                    esc = max(0.0, face_dist - r)
                    if esc > 0.0:
                        max_esc = max(max_esc, esc)
                        details.append(f"{label} by {esc:.3f}m")
        if max_esc > 0.0 and not details:
            details.append(f"radial distance by {max_esc:.3f}m")
        return max_esc, details

    max_esc = 0.0
    for i, ax in enumerate(axes):
        low_esc = max(0.0, decl.aabb_min[i] - actual_min[i])
        high_esc = max(0.0, actual_max[i] - decl.aabb_max[i])
        if low_esc > 0.0:
            max_esc = max(max_esc, low_esc)
            details.append(f"-{ax} ({actual_min[i]:.3f} < {decl.aabb_min[i]:.3f} by {low_esc:.3f}m)")
        if high_esc > 0.0:
            max_esc = max(max_esc, high_esc)
            details.append(f"+{ax} ({actual_max[i]:.3f} > {decl.aabb_max[i]:.3f} by {high_esc:.3f}m)")
    return max_esc, details


def _resolve_manifest_input(raw_input: str | Path) -> tuple[Path, Path]:
    """Resolve `<manifest-or-dir>` safely into `(manifest_path, base_dir)`."""
    candidate = reject_path_traversal(raw_input, label="manifest path")
    check_not_symlink(candidate, label="manifest path")
    if not os.path.lexists(candidate):
        raise UnableError("E_FILE_NOT_FOUND", f"Missing manifest or directory: {format_display_path(candidate)}")

    if candidate.is_dir():
        base_dir = candidate
        for candidate_name in ("tileset.json", "stream-manifest.json"):
            m_path = base_dir / candidate_name
            if os.path.lexists(m_path):
                check_not_symlink(m_path, label=candidate_name)
                if not m_path.is_file():
                    raise UnableError(
                        "E_NOT_A_FILE",
                        f"Expected regular manifest file: {format_display_path(m_path)}",
                    )
                return m_path, base_dir
        raise UnableError(
            "E_MANIFEST_NOT_FOUND",
            f"Directory contains neither `tileset.json` nor `stream-manifest.json`: {format_display_path(base_dir)}",
        )

    if not candidate.is_file():
        raise UnableError("E_NOT_A_FILE", f"Expected manifest file or directory: {format_display_path(candidate)}")
    return candidate, candidate.parent


def _resolve_chunk_uri(raw_uri: Any, *, base_dir: Path, context: str) -> tuple[str, Path]:
    """Strictly validate and resolve a relative chunk URI inside `base_dir`."""
    if not isinstance(raw_uri, str) or not raw_uri.strip():
        raise UnableError("E_INVALID_MANIFEST", f"Missing or non-string chunk `uri` in {context}.")
    uri = raw_uri.strip()
    if "\x00" in uri:
        raise UnableError("E_PATH_TRAVERSAL", f"NUL byte in chunk URI in {context}.")

    lower_uri = uri.lower()
    if "://" in uri or lower_uri.startswith(("http:", "https:", "file:", "ftp:", "data:")):
        raise UnableError(
            "E_UNSUPPORTED_URI",
            f"Remote or data chunk URI is disallowed in offline mode ({context}): {format_display_path(uri)}",
        )

    decoded = unquote(uri)
    if "\x00" in decoded:
        raise UnableError("E_PATH_TRAVERSAL", f"Encoded NUL byte in chunk URI in {context}.")

    for candidate_str in (uri, decoded):
        if (
            candidate_str.startswith(("/", "\\"))
            or _DRIVE_PREFIX_RE.match(candidate_str)
            or Path(candidate_str).is_absolute()
        ):
            raise UnableError(
                "E_PATH_TRAVERSAL",
                f"Refusing absolute or UNC chunk URI in {context}: {format_display_path(uri)}",
            )
        segs = [s for s in re.split(r"[\\/]+", candidate_str) if s]
        if not segs:
            raise UnableError("E_INVALID_MANIFEST", f"Empty relative chunk URI in {context}.")
        if ".." in segs:
            raise UnableError(
                "E_PATH_TRAVERSAL",
                f"Refusing path traversal (`..`) in chunk URI ({context}): {format_display_path(uri)}",
            )

    clean_parts = [s for s in re.split(r"[\\/]+", decoded) if s and s != "."]
    if not clean_parts:
        raise UnableError("E_INVALID_MANIFEST", f"Chunk URI resolves to directory root in {context}: {uri}")

    cur = base_dir
    for part in clean_parts:
        cur = cur / part
        if is_symlink_or_reparse_point(cur):
            raise UnableError(
                "E_SYMLINK_REJECTED",
                f"Refusing symlink or reparse point in chunk URI ({context}): {format_display_path(cur)}",
            )

    if not is_within_root(cur, base_dir):
        raise UnableError(
            "E_PATH_TRAVERSAL",
            f"Refusing chunk URI escaping manifest base directory ({context}): {format_display_path(uri)}",
        )
    return uri, cur


def _parse_optional_geom_error(obj: dict[str, Any], context: str) -> float | None:
    for key in ("geometricError", "geometric_error"):
        if key in obj and obj[key] is not None:
            val = obj[key]
            if not _is_finite_num(val) or float(val) < 0.0:
                raise UnableError(
                    "E_INVALID_MANIFEST",
                    f"`{key}` in {context} must be a finite non-negative number.",
                )
            return float(val)
    return None


def _parse_optional_storage_buffers(obj: dict[str, Any], context: str) -> int | None:
    for key in ("storage_buffers", "buffers_per_chunk"):
        if key in obj and obj[key] is not None:
            val = obj[key]
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise UnableError(
                    "E_INVALID_MANIFEST",
                    f"`{key}` in {context} must be a positive integer.",
                )
            return val
    return None


def _parse_active_groups(obj: dict[str, Any], context: str) -> list[str]:
    groups: list[str] = []
    for key in ("active_group", "frustum_group"):
        if key in obj and obj[key] is not None:
            val = obj[key]
            if not isinstance(val, str) or not val.strip():
                raise UnableError("E_INVALID_MANIFEST", f"`{key}` in {context} must be a non-empty string.")
            if val.strip() not in groups:
                groups.append(val.strip())
    for list_key in ("active_groups", "frustum_groups"):
        if list_key in obj and obj[list_key] is not None:
            raw = obj[list_key]
            if not isinstance(raw, list) or not all(isinstance(x, str) and x.strip() for x in raw):
                raise UnableError("E_INVALID_MANIFEST", f"`{list_key}` in {context} must be a list of strings.")
            for item in raw:
                if item.strip() not in groups:
                    groups.append(item.strip())
    return groups


def _build_chunk_record(
    *,
    chunk_id: str,
    uri: str,
    chunk_path: Path,
    tier: int,
    is_entry: bool,
    is_finest: bool,
    parent_id: str | None,
    geometric_error: float | None,
    declared_bounds: DeclaredBounds | None,
    ancestor_bounds: list[tuple[str, DeclaredBounds]],
    active_groups: list[str],
    additive_ancestors: list[str],
    explicit_storage_buffers: int | None,
    cli_buffers_per_chunk: int | None,
    world_transform: tuple[float, ...],
    asset_cache: dict[str, ParsedAsset],
    max_file_bytes: int,
) -> ChunkRecord:
    cache_key = os.path.normcase(os.path.abspath(str(chunk_path)))
    asset = asset_cache.get(cache_key)
    if asset is None:
        asset = parse_asset(
            chunk_path,
            profile=TARGET_PROFILES["desktop-webgpu"],
            max_file_bytes=max_file_bytes,
        )
        asset_cache[cache_key] = asset

    vram = estimate_vram_breakdown(asset.num_splats, asset.sh_degree)
    base_bytes = int(vram["base_splat_buffer_bytes"])
    sh_bytes = int(vram["sh_rest_buffer_bytes"])
    static_gpu = base_bytes + sh_bytes

    if cli_buffers_per_chunk is not None:
        sb_count = cli_buffers_per_chunk
    elif explicit_storage_buffers is not None:
        sb_count = explicit_storage_buffers
    else:
        sb_count = 1 if asset.sh_degree == 0 else 2

    max_single_binding = static_gpu if sb_count == 1 else max(base_bytes, sh_bytes)

    aabb_min = asset.health.aabb_min
    aabb_max = asset.health.aabb_max
    if aabb_min is not None and aabb_max is not None and world_transform != _IDENTITY_MAT4:
        aabb_min, aabb_max = _transform_aabb_corners(aabb_min, aabb_max, world_transform)

    return ChunkRecord(
        chunk_id=chunk_id,
        uri=uri,
        display_path=format_display_path(chunk_path),
        tier=tier,
        is_entry=is_entry,
        is_finest=is_finest,
        parent_id=parent_id,
        geometric_error=geometric_error,
        declared_bounds=declared_bounds,
        ancestor_bounds=list(ancestor_bounds),
        active_groups=list(active_groups),
        additive_ancestors=list(additive_ancestors),
        container=asset.container,
        format_variant=asset.format_variant,
        file_bytes=asset.file_bytes,
        num_splats=asset.num_splats,
        sh_degree=asset.sh_degree,
        storage_buffers=sb_count,
        base_splat_buffer_bytes=base_bytes,
        sh_rest_buffer_bytes=sh_bytes,
        static_gpu_bytes=static_gpu,
        max_single_binding_bytes=max_single_binding,
        nan_inf_total=asset.health.nan_inf_total,
        actual_aabb_min=list(aabb_min) if aabb_min is not None else None,
        actual_aabb_max=list(aabb_max) if aabb_max is not None else None,
        missing_position_bounds_count=int(asset.metadata.get("missing_position_bounds_count", 0)),
    )


def _extract_tile_uris(node: dict[str, Any], context: str) -> list[str]:
    uris: list[str] = []
    if "content" in node and node["content"] is not None:
        content = node["content"]
        if not isinstance(content, dict):
            raise UnableError("E_INVALID_MANIFEST", f"`content` in {context} must be an object.")
        raw_u = content.get("uri") if "uri" in content else content.get("url")
        if raw_u is None:
            raise UnableError("E_INVALID_MANIFEST", f"`content` in {context} must specify `uri` (or `url`).")
        if not isinstance(raw_u, str) or not raw_u.strip():
            raise UnableError("E_INVALID_MANIFEST", f"`content.uri` in {context} must be a non-empty string.")
        uris.append(raw_u)
    if "contents" in node and node["contents"] is not None:
        contents = node["contents"]
        if not isinstance(contents, list):
            raise UnableError("E_INVALID_MANIFEST", f"`contents` in {context} must be a list.")
        for idx, item in enumerate(contents):
            if not isinstance(item, dict):
                raise UnableError("E_INVALID_MANIFEST", f"`contents[{idx}]` in {context} must be an object.")
            raw_u = item.get("uri") if "uri" in item else item.get("url")
            if not isinstance(raw_u, str) or not raw_u.strip():
                raise UnableError("E_INVALID_MANIFEST", f"`contents[{idx}].uri` in {context} must be a non-empty string.")
            uris.append(raw_u)
    if not uris and "uri" in node and node["uri"] is not None:
        if not isinstance(node["uri"], str) or not node["uri"].strip():
            raise UnableError("E_INVALID_MANIFEST", f"`uri` in {context} must be a non-empty string.")
        uris.append(node["uri"])
    return uris


def _parse_tileset_hierarchy(
    doc: dict[str, Any],
    *,
    base_dir: Path,
    cli_buffers_per_chunk: int | None,
    max_file_bytes: int,
) -> tuple[list[ChunkRecord], list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse a 3D Tiles `tileset.json` hierarchy into chunks, geomError inversions, and splat inversions."""
    root_node = doc.get("root")
    if not isinstance(root_node, dict):
        raise UnableError("E_INVALID_MANIFEST", "`root` in 3D Tiles manifest must be a JSON object.")

    chunks: list[ChunkRecord] = []
    geom_error_inversions: list[dict[str, Any]] = []
    splat_count_inversions: list[dict[str, Any]] = []
    asset_cache: dict[str, ParsedAsset] = {}
    seen_ids: set[str] = set()
    node_counter = 0

    def unique_id(base_id: str) -> str:
        if base_id not in seen_ids:
            seen_ids.add(base_id)
            return base_id
        k = 2
        while f"{base_id}#{k}" in seen_ids:
            k += 1
        uid = f"{base_id}#{k}"
        seen_ids.add(uid)
        return uid

    def walk(
        node: dict[str, Any],
        *,
        path_label: str,
        depth: int,
        parent_id: str | None,
        nearest_geom_err: tuple[str, float] | None,
        ancestor_bounds: list[tuple[str, DeclaredBounds]],
        parent_refine: str,
        additive_chain: list[str],
        parent_world: tuple[float, ...],
    ) -> list[ChunkRecord]:
        """Walk subtree and return the first-tier content chunks representing this subtree."""
        nonlocal node_counter
        if depth > MAX_MANIFEST_TREE_DEPTH:
            raise UnableError("E_INVALID_MANIFEST", f"3D Tiles tree exceeds maximum depth ({MAX_MANIFEST_TREE_DEPTH}).")
        node_counter += 1
        if node_counter > MAX_MANIFEST_NODES:
            raise UnableError("E_INVALID_MANIFEST", f"3D Tiles tree exceeds maximum node cap ({MAX_MANIFEST_NODES}).")

        raw_id = node.get("id") or node.get("name") or path_label
        node_id = unique_id(str(raw_id))

        # Optional 3D Tiles 4x4 column-major transform
        if "transform" in node and node["transform"] is not None:
            local_m = tuple(_require_num_list(node["transform"], 16, f"{path_label}.transform"))
            world_m = _mat4_mul(parent_world, local_m)
        else:
            world_m = parent_world

        refine_raw = node.get("refine")
        if refine_raw is not None:
            if not isinstance(refine_raw, str) or refine_raw.upper() not in ("REPLACE", "ADD"):
                raise UnableError("E_INVALID_MANIFEST", f"Invalid `refine` mode in {path_label}: {refine_raw}")
            refine_mode = refine_raw.upper()
        else:
            refine_mode = parent_refine

        geom_err = _parse_optional_geom_error(node, path_label)
        if geom_err is not None and nearest_geom_err is not None:
            anc_id, anc_err = nearest_geom_err
            if geom_err >= anc_err:
                geom_error_inversions.append(
                    {
                        "parent_id": anc_id,
                        "parent_geometric_error": anc_err,
                        "child_id": node_id,
                        "child_geometric_error": geom_err,
                    }
                )
        next_geom_err = (node_id, geom_err) if geom_err is not None else nearest_geom_err

        local_bounds = _parse_bounding_volume(node, path_label)
        world_bounds = _transform_declared_bounds(local_bounds, world_m) if local_bounds is not None else None

        children_raw = node.get("children", [])
        if children_raw is None:
            children_raw = []
        if not isinstance(children_raw, list):
            raise UnableError("E_INVALID_MANIFEST", f"`children` in {path_label} must be a list.")

        uris = _extract_tile_uris(node, path_label)
        active_groups = _parse_active_groups(node, path_label)
        explicit_sb = _parse_optional_storage_buffers(node, path_label)

        has_children = len(children_raw) > 0
        own_chunks: list[ChunkRecord] = []
        for u_idx, raw_u in enumerate(uris):
            cid = node_id if len(uris) == 1 else unique_id(f"{node_id}[{u_idx}]")
            clean_u, chunk_path = _resolve_chunk_uri(raw_u, base_dir=base_dir, context=path_label)
            rec = _build_chunk_record(
                chunk_id=cid,
                uri=clean_u,
                chunk_path=chunk_path,
                tier=depth,
                is_entry=False,  # assigned globally once all chunks are discovered
                is_finest=not has_children,
                parent_id=parent_id,
                geometric_error=geom_err,
                declared_bounds=world_bounds,
                ancestor_bounds=ancestor_bounds,
                active_groups=active_groups,
                additive_ancestors=additive_chain,
                explicit_storage_buffers=explicit_sb,
                cli_buffers_per_chunk=cli_buffers_per_chunk,
                world_transform=world_m,
                asset_cache=asset_cache,
                max_file_bytes=max_file_bytes,
            )
            chunks.append(rec)
            own_chunks.append(rec)

        next_anc_bounds = list(ancestor_bounds)
        if world_bounds is not None:
            next_anc_bounds.append((node_id, world_bounds))

        next_additive = list(additive_chain)
        if refine_mode == "ADD" and own_chunks:
            next_additive.extend(c.chunk_id for c in own_chunks)

        child_first_content: list[ChunkRecord] = []
        for c_idx, child_obj in enumerate(children_raw):
            if not isinstance(child_obj, dict):
                raise UnableError("E_INVALID_MANIFEST", f"`{path_label}.children[{c_idx}]` must be an object.")
            child_reps = walk(
                child_obj,
                path_label=f"{path_label}.children[{c_idx}]",
                depth=depth + 1,
                parent_id=node_id,
                nearest_geom_err=next_geom_err,
                ancestor_bounds=next_anc_bounds,
                parent_refine=refine_mode,
                additive_chain=next_additive,
                parent_world=world_m,
            )
            child_first_content.extend(child_reps)

        # If a non-leaf node actually had zero content in all descendants, treat own_chunks as finest leaves
        if own_chunks and has_children and not child_first_content:
            for c in own_chunks:
                c.is_finest = True

        # Check parent-to-child splat count inversion under REPLACE refinement
        if own_chunks and child_first_content and refine_mode == "REPLACE":
            parent_splats = sum(c.num_splats for c in own_chunks)
            child_splats = sum(c.num_splats for c in child_first_content)
            if child_splats < parent_splats:
                splat_count_inversions.append(
                    {
                        "parent_label": node_id,
                        "parent_splats": parent_splats,
                        "child_label": f"{node_id}.children({len(child_first_content)})",
                        "child_splats": child_splats,
                    }
                )

        return own_chunks if own_chunks else child_first_content

    # Optional top-level tileset geometricError (must be >= root.geometricError if root declares one)
    top_geom_err = _parse_optional_geom_error(doc, "tileset")
    walk(
        root_node,
        path_label="root",
        depth=0,
        parent_id=None,
        nearest_geom_err=None if top_geom_err is None else ("tileset", top_geom_err),
        ancestor_bounds=[],
        parent_refine="REPLACE",
        additive_chain=[],
        parent_world=_IDENTITY_MAT4,
    )

    if not chunks:
        raise UnableError("E_EMPTY_MANIFEST", "3D Tiles `tileset.json` declares zero splat content chunks.")

    min_tier = min(c.tier for c in chunks)
    for c in chunks:
        c.is_entry = c.tier == min_tier

    return chunks, geom_error_inversions, splat_count_inversions


def _parse_tier_int(obj: dict[str, Any], default_tier: int, context: str) -> int:
    for key in ("lod", "level", "tier"):
        if key in obj and obj[key] is not None:
            val = obj[key]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise UnableError("E_INVALID_MANIFEST", f"`{key}` in {context} must be a non-negative integer.")
            return val
    return default_tier


def _parse_tiered_manifest(
    doc: dict[str, Any],
    *,
    base_dir: Path,
    cli_buffers_per_chunk: int | None,
    max_file_bytes: int,
) -> tuple[list[ChunkRecord], list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse a Tiered LOD / Chunk manifest (`levels` or `chunks`)."""
    if "levels" in doc and "chunks" in doc:
        raise UnableError(
            "E_INVALID_MANIFEST",
            "Manifest cannot specify both top-level `levels` and `chunks`; use one schema.",
        )

    lod_order = str(doc.get("lod_order", "coarse_to_fine")).strip().lower()
    if lod_order not in ("coarse_to_fine", "fine_to_coarse"):
        raise UnableError(
            "E_INVALID_MANIFEST",
            f"Unsupported `lod_order` `{lod_order}`; expected `coarse_to_fine` or `fine_to_coarse`.",
        )

    scene_bounds = _parse_bounding_volume(doc, "manifest")
    raw_entries: list[tuple[int, dict[str, Any], str, float | None, DeclaredBounds | None]] = []

    if "levels" in doc:
        levels = doc["levels"]
        if not isinstance(levels, list) or not levels:
            raise UnableError("E_EMPTY_MANIFEST", "Manifest `levels` must be a non-empty list.")
        for l_idx, lvl in enumerate(levels):
            ctx = f"levels[{l_idx}]"
            if not isinstance(lvl, dict):
                raise UnableError("E_INVALID_MANIFEST", f"`{ctx}` must be an object.")
            tier_num = _parse_tier_int(lvl, l_idx, ctx)
            lvl_err = _parse_optional_geom_error(lvl, ctx)
            lvl_bounds = _parse_bounding_volume(lvl, ctx)
            if "chunks" in lvl and lvl["chunks"] is not None:
                lvl_chunks = lvl["chunks"]
                if not isinstance(lvl_chunks, list) or not lvl_chunks:
                    raise UnableError("E_EMPTY_MANIFEST", f"`{ctx}.chunks` must be a non-empty list.")
                for c_idx, ch in enumerate(lvl_chunks):
                    c_ctx = f"{ctx}.chunks[{c_idx}]"
                    if not isinstance(ch, dict):
                        raise UnableError("E_INVALID_MANIFEST", f"`{c_ctx}` must be an object.")
                    c_tier = _parse_tier_int(ch, tier_num, c_ctx)
                    raw_entries.append((c_tier, ch, c_ctx, lvl_err, lvl_bounds))
            elif "uri" in lvl:
                raw_entries.append((tier_num, lvl, ctx, lvl_err, lvl_bounds))
            else:
                raise UnableError("E_INVALID_MANIFEST", f"`{ctx}` must define `chunks` or `uri`.")
    else:
        raw_chunks = doc["chunks"]
        if not isinstance(raw_chunks, list) or not raw_chunks:
            raise UnableError("E_EMPTY_MANIFEST", "Manifest `chunks` must be a non-empty list.")
        for c_idx, ch in enumerate(raw_chunks):
            c_ctx = f"chunks[{c_idx}]"
            if not isinstance(ch, dict):
                raise UnableError("E_INVALID_MANIFEST", f"`{c_ctx}` must be an object.")
            c_tier = _parse_tier_int(ch, 0, c_ctx)
            raw_entries.append((c_tier, ch, c_ctx, None, None))

    if len(raw_entries) > MAX_MANIFEST_NODES:
        raise UnableError("E_INVALID_MANIFEST", f"Manifest exceeds maximum chunk cap ({MAX_MANIFEST_NODES}).")

    # Normalize raw tier numbers into 0..K-1 from coarsest (0) to finest (K-1)
    distinct_raw_tiers = sorted({t for t, *_ in raw_entries}, reverse=(lod_order == "fine_to_coarse"))
    tier_rank_map = {raw_t: idx for idx, raw_t in enumerate(distinct_raw_tiers)}
    max_norm_tier = len(distinct_raw_tiers) - 1

    asset_cache: dict[str, ParsedAsset] = {}
    seen_ids: set[str] = set()
    chunks_by_id: dict[str, ChunkRecord] = {}
    chunks: list[ChunkRecord] = []

    for idx, (raw_t, ch, c_ctx, lvl_err, lvl_bounds) in enumerate(raw_entries):
        norm_tier = tier_rank_map[raw_t]
        raw_id = ch.get("id") or ch.get("name") or f"lod{raw_t}_chunk{idx}"
        cid = str(raw_id).strip()
        if not cid:
            raise UnableError("E_INVALID_MANIFEST", f"Empty chunk `id` in {c_ctx}.")
        if cid in seen_ids:
            raise UnableError("E_INVALID_MANIFEST", f"Duplicate chunk `id` `{cid}` in {c_ctx}.")
        seen_ids.add(cid)

        clean_u, chunk_path = _resolve_chunk_uri(ch.get("uri"), base_dir=base_dir, context=c_ctx)
        c_err = _parse_optional_geom_error(ch, c_ctx)
        eff_err = c_err if c_err is not None else lvl_err

        c_bounds = _parse_bounding_volume(ch, c_ctx)
        eff_bounds = c_bounds if c_bounds is not None else lvl_bounds

        anc_bounds: list[tuple[str, DeclaredBounds]] = []
        if scene_bounds is not None:
            anc_bounds.append(("manifest", scene_bounds))
        if lvl_bounds is not None and c_bounds is not None:
            anc_bounds.append((f"level_{raw_t}", lvl_bounds))

        parent_ref = ch.get("parent_id") or ch.get("parent")
        if parent_ref is not None and (not isinstance(parent_ref, str) or not parent_ref.strip()):
            raise UnableError("E_INVALID_MANIFEST", f"`parent_id` in {c_ctx} must be a non-empty string.")
        parent_id = parent_ref.strip() if isinstance(parent_ref, str) else None

        explicit_entry = ch.get("entry")
        if explicit_entry is not None and not isinstance(explicit_entry, bool):
            raise UnableError("E_INVALID_MANIFEST", f"`entry` in {c_ctx} must be a boolean.")
        is_entry = bool(explicit_entry) if explicit_entry is not None else (norm_tier == 0)

        explicit_leaf = ch.get("is_leaf")
        if explicit_leaf is not None and not isinstance(explicit_leaf, bool):
            raise UnableError("E_INVALID_MANIFEST", f"`is_leaf` in {c_ctx} must be a boolean.")
        is_finest = bool(explicit_leaf) if explicit_leaf is not None else (norm_tier == max_norm_tier)

        rec = _build_chunk_record(
            chunk_id=cid,
            uri=clean_u,
            chunk_path=chunk_path,
            tier=norm_tier,
            is_entry=is_entry,
            is_finest=is_finest,
            parent_id=parent_id,
            geometric_error=eff_err,
            declared_bounds=eff_bounds,
            ancestor_bounds=anc_bounds,
            active_groups=_parse_active_groups(ch, c_ctx),
            additive_ancestors=[],
            explicit_storage_buffers=_parse_optional_storage_buffers(ch, c_ctx),
            cli_buffers_per_chunk=cli_buffers_per_chunk,
            world_transform=_IDENTITY_MAT4,
            asset_cache=asset_cache,
            max_file_bytes=max_file_bytes,
        )
        chunks.append(rec)
        chunks_by_id[cid] = rec

    # Wire explicit parent_id bounds & geometric_error checks if provided
    geom_error_inversions: list[dict[str, Any]] = []
    for c in chunks:
        if c.parent_id is not None:
            if c.parent_id not in chunks_by_id:
                raise UnableError("E_INVALID_MANIFEST", f"Chunk `{c.chunk_id}` references unknown parent `{c.parent_id}`.")
            p_rec = chunks_by_id[c.parent_id]
            if p_rec.declared_bounds is not None:
                c.ancestor_bounds.append((p_rec.chunk_id, p_rec.declared_bounds))
            if c.geometric_error is not None and p_rec.geometric_error is not None:
                if c.geometric_error >= p_rec.geometric_error:
                    geom_error_inversions.append(
                        {
                            "parent_id": p_rec.chunk_id,
                            "parent_geometric_error": p_rec.geometric_error,
                            "child_id": c.chunk_id,
                            "child_geometric_error": c.geometric_error,
                        }
                    )

    # Check tier-to-tier progression (coarse tier t -> refined child tier t+1)
    splat_count_inversions: list[dict[str, Any]] = []
    tiers_grouped: dict[int, list[ChunkRecord]] = {}
    for c in chunks:
        tiers_grouped.setdefault(c.tier, []).append(c)

    sorted_tiers = sorted(tiers_grouped.keys())
    for idx in range(len(sorted_tiers) - 1):
        t_parent = sorted_tiers[idx]
        t_child = sorted_tiers[idx + 1]
        p_list = tiers_grouped[t_parent]
        c_list = tiers_grouped[t_child]
        p_splats = sum(x.num_splats for x in p_list)
        c_splats = sum(x.num_splats for x in c_list)
        raw_p_label = f"tier_{distinct_raw_tiers[t_parent]}"
        raw_c_label = f"tier_{distinct_raw_tiers[t_child]}"
        if c_splats < p_splats:
            splat_count_inversions.append(
                {
                    "parent_label": raw_p_label,
                    "parent_splats": p_splats,
                    "child_label": raw_c_label,
                    "child_splats": c_splats,
                }
            )
        p_errs = [x.geometric_error for x in p_list if x.geometric_error is not None]
        c_errs = [x.geometric_error for x in c_list if x.geometric_error is not None]
        if p_errs and c_errs and not geom_error_inversions:
            max_c_err = max(c_errs)
            min_p_err = min(p_errs)
            if max_c_err >= min_p_err:
                geom_error_inversions.append(
                    {
                        "parent_id": raw_p_label,
                        "parent_geometric_error": min_p_err,
                        "child_id": raw_c_label,
                        "child_geometric_error": max_c_err,
                    }
                )

    if not any(c.is_entry for c in chunks):
        for c in chunks:
            if c.tier == 0:
                c.is_entry = True

    return chunks, geom_error_inversions, splat_count_inversions


def _compute_concurrent_set_metrics(label: str, active_chunks: list[ChunkRecord]) -> dict[str, Any]:
    total_splats = sum(c.num_splats for c in active_chunks)
    base_bytes = sum(c.base_splat_buffer_bytes for c in active_chunks)
    sh_bytes = sum(c.sh_rest_buffer_bytes for c in active_chunks)
    if total_splats > 0:
        hist_bytes = max(RADIX_HISTOGRAM_MIN_BYTES, ((total_splats + 255) // 256) * 1024)
        sort_bytes = total_splats * RADIX_SORT_PER_SPLAT_BYTES + hist_bytes
    else:
        sort_bytes = 0
    total_vram_bytes = base_bytes + sh_bytes + sort_bytes
    storage_buffers = sum(c.storage_buffers for c in active_chunks)
    return {
        "view_name": label,
        "active_chunk_count": len(active_chunks),
        "active_chunk_ids": [c.chunk_id for c in active_chunks],
        "active_splats": total_splats,
        "concurrent_storage_buffers": storage_buffers,
        "base_splat_buffer_bytes": base_bytes,
        "sh_rest_buffer_bytes": sh_bytes,
        "radix_sort_scratch_bytes": sort_bytes,
        "total_concurrent_vram_bytes": total_vram_bytes,
        "total_concurrent_vram_mib": round(total_vram_bytes / float(MIB), 4),
        "total_concurrent_vram_human": format_bytes(total_vram_bytes),
    }


def _select_worst_case_concurrent_set(
    doc: dict[str, Any],
    chunks: list[ChunkRecord],
    *,
    cli_max_active_chunks: int | None,
    profile: StreamLodProfile,
) -> tuple[dict[str, Any], str]:
    """Determine worst-case concurrent active chunk set and selection source."""
    chunks_by_id = {c.chunk_id: c for c in chunks}

    def expand_with_additive(selected: list[ChunkRecord]) -> list[ChunkRecord]:
        out: list[ChunkRecord] = []
        seen: set[str] = set()
        for c in selected:
            for anc_id in c.additive_ancestors:
                if anc_id in chunks_by_id and anc_id not in seen:
                    seen.add(anc_id)
                    out.append(chunks_by_id[anc_id])
            if c.chunk_id not in seen:
                seen.add(c.chunk_id)
                out.append(c)
        return out

    def parse_view_list(raw_views: Any, field_name: str) -> list[tuple[str, list[ChunkRecord]]]:
        views: list[tuple[str, list[ChunkRecord]]] = []
        if isinstance(raw_views, dict):
            for v_name, id_list in raw_views.items():
                if not isinstance(id_list, list) or not id_list:
                    raise UnableError("E_INVALID_MANIFEST", f"`{field_name}.{v_name}` must be a non-empty list of chunk IDs.")
                v_chunks: list[ChunkRecord] = []
                seen_v: set[str] = set()
                for cid in id_list:
                    if not isinstance(cid, str) or cid not in chunks_by_id:
                        raise UnableError("E_INVALID_MANIFEST", f"Unknown chunk ID `{cid}` in `{field_name}.{v_name}`.")
                    if cid not in seen_v:
                        seen_v.add(cid)
                        v_chunks.append(chunks_by_id[cid])
                views.append((str(v_name), expand_with_additive(v_chunks)))
            return views

        if not isinstance(raw_views, list) or not raw_views:
            raise UnableError("E_INVALID_MANIFEST", f"`{field_name}` must be a non-empty list or object.")
        for idx, item in enumerate(raw_views):
            if isinstance(item, list):
                v_name = f"{field_name}[{idx}]"
                id_list = item
            elif isinstance(item, dict):
                v_name = str(item.get("name") or item.get("id") or f"{field_name}[{idx}]")
                id_list = item.get("chunks")
            else:
                raise UnableError("E_INVALID_MANIFEST", f"`{field_name}[{idx}]` must be a list of IDs or `{{\"name\", \"chunks\"}}`.")
            if not isinstance(id_list, list) or not id_list:
                raise UnableError("E_INVALID_MANIFEST", f"`{field_name}[{idx}]` must contain a non-empty chunk ID list.")
            v_chunks = []
            seen_v = set()
            for cid in id_list:
                if not isinstance(cid, str) or cid not in chunks_by_id:
                    raise UnableError("E_INVALID_MANIFEST", f"Unknown chunk ID `{cid}` in `{v_name}`.")
                if cid not in seen_v:
                    seen_v.add(cid)
                    v_chunks.append(chunks_by_id[cid])
            views.append((v_name, expand_with_additive(v_chunks)))
        return views

    max_vram_bytes = int(round(profile.vram_budget_mb * MIB))
    max_sb = profile.max_storage_buffers

    def rank_key(m: dict[str, Any]) -> tuple[int, float, int, int]:
        over_vram = 1 if m["total_concurrent_vram_bytes"] > max_vram_bytes else 0
        over_sb = 1 if m["concurrent_storage_buffers"] > max_sb else 0
        max_ratio = max(
            m["total_concurrent_vram_bytes"] / float(max(1, max_vram_bytes)),
            m["concurrent_storage_buffers"] / float(max(1, max_sb)),
        )
        return (
            over_vram + over_sb,
            max_ratio,
            int(m["total_concurrent_vram_bytes"]),
            int(m["concurrent_storage_buffers"]),
        )

    # Read manifest-level max_active_chunks / concurrent_views / frustum_groups
    manifest_max_active: int | None = None
    for container_obj in (doc, doc.get("extras") if isinstance(doc.get("extras"), dict) else {}):
        if isinstance(container_obj, dict) and "max_active_chunks" in container_obj and container_obj["max_active_chunks"] is not None:
            val = container_obj["max_active_chunks"]
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise UnableError("E_INVALID_MANIFEST", "`max_active_chunks` in manifest must be a positive integer.")
            manifest_max_active = val
            break

    candidate_views: list[tuple[str, list[ChunkRecord]]] = []
    source_mode = "all_finest_leaves"

    if cli_max_active_chunks is None:
        if "concurrent_views" in doc and doc["concurrent_views"] is not None:
            candidate_views = parse_view_list(doc["concurrent_views"], "concurrent_views")
            source_mode = "concurrent_views"
        elif "frustum_groups" in doc and doc["frustum_groups"] is not None:
            candidate_views = parse_view_list(doc["frustum_groups"], "frustum_groups")
            source_mode = "frustum_groups"
        else:
            grouped: dict[str, list[ChunkRecord]] = {}
            for c in chunks:
                for g in c.active_groups:
                    grouped.setdefault(g, []).append(c)
            if grouped:
                candidate_views = [(f"group:{g}", expand_with_additive(clist)) for g, clist in sorted(grouped.items())]
                source_mode = "chunk_frustum_groups"

    if candidate_views:
        evaluated = [_compute_concurrent_set_metrics(name, clist) for name, clist in candidate_views]
        worst = max(evaluated, key=rank_key)
        return worst, source_mode

    leaf_pool = [c for c in chunks if c.is_finest] or list(chunks)
    cap = cli_max_active_chunks if cli_max_active_chunks is not None else manifest_max_active
    if cap is not None:
        source_mode = "cli_max_active_chunks" if cli_max_active_chunks is not None else "manifest_max_active_chunks"
        k = min(cap, len(leaf_pool))
        by_vram = sorted(
            leaf_pool,
            key=lambda c: (c.static_gpu_bytes + c.num_splats * RADIX_SORT_PER_SPLAT_BYTES, c.storage_buffers, c.chunk_id),
            reverse=True,
        )[:k]
        by_sb = sorted(
            leaf_pool,
            key=lambda c: (c.storage_buffers, c.static_gpu_bytes + c.num_splats * RADIX_SORT_PER_SPLAT_BYTES, c.chunk_id),
            reverse=True,
        )[:k]
        m_vram = _compute_concurrent_set_metrics(f"top_{k}_by_vram", expand_with_additive(by_vram))
        m_sb = _compute_concurrent_set_metrics(f"top_{k}_by_buffers", expand_with_additive(by_sb))
        worst = max((m_vram, m_sb), key=rank_key)
        return worst, source_mode

    all_active = expand_with_additive(leaf_pool)
    return _compute_concurrent_set_metrics("all_finest_leaves", all_active), source_mode


def _resolve_stream_profile(
    profile_name: str,
    *,
    max_storage_buffers: int | None = None,
    max_entry_mb: float | None = None,
    max_entry_splats: int | None = None,
    vram_budget_mb: float | None = None,
    bounds_epsilon: float | None = None,
) -> StreamLodProfile:
    if profile_name not in STREAM_LOD_PROFILES:
        raise UnableError(
            "E_INVALID_ARGS",
            f"Unsupported stream-lod profile `{profile_name}`; expected one of {', '.join(sorted(STREAM_LOD_PROFILES))}.",
        )
    prof = STREAM_LOD_PROFILES[profile_name]
    updates: dict[str, Any] = {}

    if max_storage_buffers is not None:
        if isinstance(max_storage_buffers, bool) or max_storage_buffers <= 0:
            raise UnableError("E_INVALID_ARGS", "--max-storage-buffers must be a positive integer.")
        updates["max_storage_buffers"] = int(max_storage_buffers)

    if max_entry_mb is not None:
        if not _is_finite_num(max_entry_mb) or float(max_entry_mb) <= 0.0:
            raise UnableError("E_INVALID_ARGS", "--max-entry-mb must be a finite positive number.")
        updates["max_entry_mb"] = float(max_entry_mb)

    if max_entry_splats is not None:
        if isinstance(max_entry_splats, bool) or max_entry_splats <= 0:
            raise UnableError("E_INVALID_ARGS", "--max-entry-splats must be a positive integer.")
        updates["max_entry_splats"] = int(max_entry_splats)

    if vram_budget_mb is not None:
        if not _is_finite_num(vram_budget_mb) or float(vram_budget_mb) <= 0.0:
            raise UnableError("E_INVALID_ARGS", "--vram-budget-mb must be a finite positive number.")
        updates["vram_budget_mb"] = float(vram_budget_mb)

    if bounds_epsilon is not None:
        if not _is_finite_num(bounds_epsilon) or float(bounds_epsilon) < 0.0:
            raise UnableError("E_INVALID_ARGS", "--bounds-epsilon must be a finite non-negative number.")
        updates["bounds_epsilon_m"] = float(bounds_epsilon)

    return replace(prof, **updates)


def audit_stream_lod(
    manifest_or_dir: str | Path,
    *,
    profile: str = "mobile-webgpu-128m",
    max_storage_buffers: int | None = None,
    buffers_per_chunk: int | None = None,
    max_active_chunks: int | None = None,
    max_entry_mb: float | None = None,
    max_entry_splats: int | None = None,
    vram_budget_mb: float | None = None,
    bounds_epsilon: float | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> dict[str, Any]:
    """Run offline 3DGS multi-chunk streaming LOD pyramid & WebGPU storage-buffer gate."""
    sprof = _resolve_stream_profile(
        profile,
        max_storage_buffers=max_storage_buffers,
        max_entry_mb=max_entry_mb,
        max_entry_splats=max_entry_splats,
        vram_budget_mb=vram_budget_mb,
        bounds_epsilon=bounds_epsilon,
    )
    if buffers_per_chunk is not None and (isinstance(buffers_per_chunk, bool) or buffers_per_chunk <= 0):
        raise UnableError("E_INVALID_ARGS", "--buffers-per-chunk must be a positive integer.")
    if max_active_chunks is not None and (isinstance(max_active_chunks, bool) or max_active_chunks <= 0):
        raise UnableError("E_INVALID_ARGS", "--max-active-chunks must be a positive integer.")
    if max_file_bytes <= 0:
        raise UnableError("E_INVALID_ARGS", f"--max-file-bytes must be positive, got {max_file_bytes}.")

    t0 = time.perf_counter()
    manifest_path, base_dir = _resolve_manifest_input(manifest_or_dir)
    manifest_cap = min(max_file_bytes, DEFAULT_MAX_MANIFEST_BYTES)
    _, raw_manifest = read_bytes_bounded(
        manifest_path,
        max_bytes=manifest_cap,
        label="streaming manifest",
    )
    try:
        doc = json.loads(raw_manifest.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UnableError(
            "E_INVALID_MANIFEST",
            f"Invalid UTF-8 JSON in manifest {format_display_path(manifest_path)}: {exc}",
        ) from exc

    if not isinstance(doc, dict):
        raise UnableError("E_INVALID_MANIFEST", "Streaming manifest JSON root must be an object.")

    if "root" in doc:
        schema_kind = "tileset_3dtiles"
        chunks, geom_err_inversions, splat_inversions = _parse_tileset_hierarchy(
            doc,
            base_dir=base_dir,
            cli_buffers_per_chunk=buffers_per_chunk,
            max_file_bytes=max_file_bytes,
        )
    elif "levels" in doc or "chunks" in doc:
        schema_kind = "tiered_chunks"
        chunks, geom_err_inversions, splat_inversions = _parse_tiered_manifest(
            doc,
            base_dir=base_dir,
            cli_buffers_per_chunk=buffers_per_chunk,
            max_file_bytes=max_file_bytes,
        )
    else:
        raise UnableError(
            "E_INVALID_MANIFEST",
            "Unsupported manifest schema: expected `root` (3D Tiles hierarchy) or `levels` / `chunks` (tiered manifest).",
        )

    # Summarize tiers
    tiers_map: dict[int, list[ChunkRecord]] = {}
    for c in chunks:
        tiers_map.setdefault(c.tier, []).append(c)

    tier_summaries: list[dict[str, Any]] = []
    for t_idx in sorted(tiers_map.keys()):
        t_chunks = tiers_map[t_idx]
        t_bytes = [x.file_bytes for x in t_chunks]
        t_splats = [x.num_splats for x in t_chunks]
        med_bytes = float(statistics.median(t_bytes))
        med_splats = float(statistics.median(t_splats))
        max_b = max(t_bytes)
        max_s = max(t_splats)
        tier_summaries.append(
            {
                "tier": t_idx,
                "chunk_count": len(t_chunks),
                "is_entry_tier": any(x.is_entry for x in t_chunks),
                "is_finest_tier": all(x.is_finest for x in t_chunks),
                "total_splats": sum(t_splats),
                "total_payload_bytes": sum(t_bytes),
                "total_payload_human": format_bytes(sum(t_bytes)),
                "max_sh_degree": max(x.sh_degree for x in t_chunks),
                "median_chunk_bytes": round(med_bytes, 2),
                "max_chunk_bytes": max_b,
                "byte_skew_ratio": round(max_b / max(1.0, med_bytes), 2),
                "median_chunk_splats": round(med_splats, 2),
                "max_chunk_splats": max_s,
                "splat_skew_ratio": round(max_s / max(1.0, med_splats), 2),
            }
        )

    findings: list[Finding] = []

    # =========================================================================
    # SG401: First-Paint Entry Chunk Bloat & Fat-Tail Chunk Skew
    # =========================================================================
    entry_chunks = [c for c in chunks if c.is_entry]
    entry_payload_bytes = sum(c.file_bytes for c in entry_chunks)
    entry_payload_mib = entry_payload_bytes / float(MIB)
    entry_splats = sum(c.num_splats for c in entry_chunks)
    max_entry_bytes = int(round(sprof.max_entry_mb * MIB))

    entry_bytes_over = entry_payload_bytes > max_entry_bytes
    entry_splats_over = entry_splats > sprof.max_entry_splats

    skewed_tiers: list[dict[str, Any]] = []
    for t_idx in sorted(tiers_map.keys()):
        t_chunks = tiers_map[t_idx]
        if len(t_chunks) < 2:
            continue
        t_bytes = [x.file_bytes for x in t_chunks]
        t_splats = [x.num_splats for x in t_chunks]
        med_b = float(statistics.median(t_bytes))
        max_b = max(t_bytes)
        med_s = float(statistics.median(t_splats))
        max_s = max(t_splats)

        b_skew = (max_b > SKEW_RATIO_THRESHOLD * med_b) and (max_b > SKEW_MIN_BYTES)
        s_skew = (max_s > SKEW_RATIO_THRESHOLD * med_s) and (max_s > SKEW_MIN_SPLATS)
        if b_skew or s_skew:
            fat_chunk = max(t_chunks, key=lambda c: (c.file_bytes if b_skew else 0, c.num_splats))
            skewed_tiers.append(
                {
                    "tier": t_idx,
                    "chunk_count": len(t_chunks),
                    "fat_chunk_id": fat_chunk.chunk_id,
                    "max_chunk_bytes": max_b,
                    "median_chunk_bytes": round(med_b, 2),
                    "byte_skew_ratio": round(max_b / max(1.0, med_b), 2),
                    "bytes_skew_triggered": b_skew,
                    "max_chunk_splats": max_s,
                    "median_chunk_splats": round(med_s, 2),
                    "splat_skew_ratio": round(max_s / max(1.0, med_s), 2),
                    "splats_skew_triggered": s_skew,
                }
            )

    if entry_bytes_over or entry_splats_over or skewed_tiers:
        sg401_msgs: list[str] = []
        sg401_details: list[str] = []
        if entry_bytes_over:
            sg401_msgs.append(
                f"entry LOD payload {entry_payload_mib:.2f} MiB ({format_bytes(entry_payload_bytes)}) "
                f"exceeds first-paint budget {sprof.max_entry_mb:.2f} MiB"
            )
        if entry_splats_over:
            sg401_msgs.append(
                f"entry LOD splat count {entry_splats:,} exceeds first-paint cap {sprof.max_entry_splats:,}"
            )
        if entry_bytes_over or entry_splats_over:
            sg401_details.append(
                f"entry_chunks={[c.chunk_id for c in entry_chunks]} | "
                f"payload={format_bytes(entry_payload_bytes)} (cap {sprof.max_entry_mb:.2f} MiB) | "
                f"splats={entry_splats:,} (cap {sprof.max_entry_splats:,})"
            )
        for sk in skewed_tiers:
            reasons: list[str] = []
            if sk["bytes_skew_triggered"]:
                reasons.append(
                    f"max {format_bytes(sk['max_chunk_bytes'])} = {sk['byte_skew_ratio']:.2f}x median "
                    f"{format_bytes(int(round(sk['median_chunk_bytes'])))} (>3.0x & >2 MiB)"
                )
            if sk["splats_skew_triggered"]:
                reasons.append(
                    f"max {sk['max_chunk_splats']:,} splats = {sk['splat_skew_ratio']:.2f}x median "
                    f"{int(round(sk['median_chunk_splats'])):,} (>3.0x & >50k)"
                )
            sg401_msgs.append(
                f"tier {sk['tier']} fat-tail chunk skew on `{sk['fat_chunk_id']}` ({'; '.join(reasons)})"
            )
            sg401_details.append(
                f"tier[{sk['tier']}] fat_chunk={sk['fat_chunk_id']} ({sk['chunk_count']} chunks): " + ", ".join(reasons)
            )

        sev_401 = "high" if (entry_bytes_over or entry_splats_over) else "medium"
        findings.append(
            Finding(
                rule_id="SG401",
                rule_name="entry-chunk-bloat-or-skew",
                family="SG4xx",
                severity=sev_401,
                message="First-paint entry bloat / fat-tail streaming skew: " + "; ".join(sg401_msgs) + ".",
                detail=" || ".join(sg401_details),
                remediation=(
                    "Decimate coarse entry LOD chunks below `--max-entry-mb` / `--max-entry-splats` (strip to SH-0 and "
                    "quantize to `.spz`), and spatially subdivide oversized fat-tail tiles so intra-tier chunks stay "
                    "within <= 3x median payload and splat count."
                ),
                measured={
                    "entry_chunk_ids": [c.chunk_id for c in entry_chunks],
                    "entry_payload_bytes": entry_payload_bytes,
                    "entry_payload_mib": round(entry_payload_mib, 4),
                    "max_entry_mb": sprof.max_entry_mb,
                    "entry_bytes_over": entry_bytes_over,
                    "entry_splats": entry_splats,
                    "max_entry_splats": sprof.max_entry_splats,
                    "entry_splats_over": entry_splats_over,
                    "skewed_tiers": skewed_tiers,
                },
            )
        )

    # =========================================================================
    # SG402: LOD Hierarchy Inversion, Bounding-Volume Escape & Far-LOD SH Waste
    # =========================================================================
    bounds_escapes: list[dict[str, Any]] = []
    non_finite_chunks: list[dict[str, Any]] = []
    far_lod_sh_waste: list[dict[str, Any]] = []
    eps = sprof.bounds_epsilon_m

    for c in chunks:
        if c.nan_inf_total > 0 or c.actual_aabb_min is None or c.actual_aabb_max is None:
            non_finite_chunks.append(
                {
                    "chunk_id": c.chunk_id,
                    "nan_inf_total": c.nan_inf_total,
                }
            )
        if c.actual_aabb_min is not None and c.actual_aabb_max is not None:
            if c.declared_bounds is not None:
                esc_m, ax_desc = _measure_bounds_escape(c.actual_aabb_min, c.actual_aabb_max, c.declared_bounds)
                if esc_m > eps:
                    bounds_escapes.append(
                        {
                            "chunk_id": c.chunk_id,
                            "target": f"self({c.declared_bounds.kind})",
                            "max_escape_m": round(esc_m, 6),
                            "axes": ax_desc,
                        }
                    )
            for anc_id, anc_b in c.ancestor_bounds:
                esc_m, ax_desc = _measure_bounds_escape(c.actual_aabb_min, c.actual_aabb_max, anc_b)
                if esc_m > eps:
                    bounds_escapes.append(
                        {
                            "chunk_id": c.chunk_id,
                            "target": f"parent:{anc_id}({anc_b.kind})",
                            "max_escape_m": round(esc_m, 6),
                            "axes": ax_desc,
                        }
                    )

        if not c.is_finest and c.sh_degree > FAR_LOD_MAX_SH_DEGREE:
            far_lod_sh_waste.append(
                {
                    "chunk_id": c.chunk_id,
                    "tier": c.tier,
                    "sh_degree": c.sh_degree,
                    "wasted_sh_vram_bytes": c.sh_rest_buffer_bytes,
                    "wasted_sh_vram_human": format_bytes(c.sh_rest_buffer_bytes),
                }
            )

    if splat_inversions or geom_err_inversions or bounds_escapes or non_finite_chunks or far_lod_sh_waste:
        sg402_msgs: list[str] = []
        sg402_details: list[str] = []

        for inv in splat_inversions:
            sg402_msgs.append(
                f"LOD splat inversion ({inv['child_label']} has {inv['child_splats']:,} splats < "
                f"coarse {inv['parent_label']} {inv['parent_splats']:,} splats)"
            )
            sg402_details.append(
                f"splat_inversion: {inv['parent_label']}={inv['parent_splats']:,} -> "
                f"{inv['child_label']}={inv['child_splats']:,}"
            )

        for ginv in geom_err_inversions:
            sg402_msgs.append(
                f"geometricError inversion (`{ginv['child_id']}` {ginv['child_geometric_error']:.4g} >= "
                f"`{ginv['parent_id']}` {ginv['parent_geometric_error']:.4g})"
            )
            sg402_details.append(
                f"geometric_error_inversion: {ginv['parent_id']}={ginv['parent_geometric_error']:.4g} -> "
                f"{ginv['child_id']}={ginv['child_geometric_error']:.4g}"
            )

        for esc in bounds_escapes:
            sg402_msgs.append(
                f"chunk `{esc['chunk_id']}` escapes {esc['target']} boundingVolume by "
                f"{esc['max_escape_m']:.3f}m (> eps {eps:.3f}m)"
            )
            sg402_details.append(
                f"bounds_escape: {esc['chunk_id']} vs {esc['target']} max={esc['max_escape_m']:.3f}m ({', '.join(esc['axes'])})"
            )

        for nf in non_finite_chunks:
            sg402_msgs.append(
                f"chunk `{nf['chunk_id']}` contains {nf['nan_inf_total']} NaN/Inf splat attribute(s) corrupting bounds"
            )
            sg402_details.append(f"non_finite: {nf['chunk_id']} nan_inf_total={nf['nan_inf_total']}")

        if far_lod_sh_waste:
            wasted_total = sum(w["wasted_sh_vram_bytes"] for w in far_lod_sh_waste)
            ids_str = ", ".join(f"{w['chunk_id']}(SH-{w['sh_degree']})" for w in far_lod_sh_waste[:5])
            sg402_msgs.append(
                f"{len(far_lod_sh_waste)} non-finest far-LOD chunk(s) carry SH >= 2 ({ids_str}, "
                f"wasting {format_bytes(wasted_total)} GPU SH buffer)"
            )
            sg402_details.append(
                f"far_lod_sh_waste: {ids_str} (wasted_sh_vram={format_bytes(wasted_total)})"
            )

        sev_402 = (
            "high"
            if (splat_inversions or geom_err_inversions or bounds_escapes or non_finite_chunks)
            else "medium"
        )
        findings.append(
            Finding(
                rule_id="SG402",
                rule_name="lod-hierarchy-bounds-or-sh-waste",
                family="SG4xx",
                severity=sev_402,
                message="LOD pyramid hierarchy / spatial bounds / far-LOD SH violation: " + "; ".join(sg402_msgs) + ".",
                detail=" || ".join(sg402_details),
                remediation=(
                    "Ensure monotonically decreasing `geometricError` and increasing splat density from coarse parent "
                    "to refined child tiers, refit manifest `boundingVolume`s to tightly enclose decoded splat `POSITION` "
                    "extents (and sanitize NaNs), and strip coarse/intermediate LOD chunks to `SH-0` (`--sh-degree 0`)."
                ),
                measured={
                    "splat_count_inversions": splat_inversions,
                    "geometric_error_inversions": geom_err_inversions,
                    "bounds_escapes": bounds_escapes,
                    "bounds_epsilon_m": eps,
                    "non_finite_chunks": non_finite_chunks,
                    "far_lod_sh_waste": far_lod_sh_waste,
                },
            )
        )

    # =========================================================================
    # SG403: Worst-Case Concurrent WebGPU StorageBuffer & Sort-Scratch VRAM Gate
    # =========================================================================
    concurrent, active_source = _select_worst_case_concurrent_set(
        doc,
        chunks,
        cli_max_active_chunks=max_active_chunks,
        profile=sprof,
    )

    max_vram_bytes = int(round(sprof.vram_budget_mb * MIB))
    max_single_binding_cap_bytes = int(round(sprof.max_storage_binding_mb * MIB))

    sb_over = int(concurrent["concurrent_storage_buffers"]) > sprof.max_storage_buffers
    vram_over = int(concurrent["total_concurrent_vram_bytes"]) > max_vram_bytes

    oversized_binding_chunks = [
        {
            "chunk_id": c.chunk_id,
            "max_single_binding_bytes": c.max_single_binding_bytes,
            "max_single_binding_mib": round(c.max_single_binding_bytes / float(MIB), 4),
        }
        for c in chunks
        if c.max_single_binding_bytes > max_single_binding_cap_bytes
    ]

    if sb_over or vram_over or oversized_binding_chunks:
        sg403_msgs: list[str] = []
        if sb_over:
            sg403_msgs.append(
                f"concurrent view `{concurrent['view_name']}` binds {concurrent['concurrent_storage_buffers']} "
                f"StorageBuffers across {concurrent['active_chunk_count']} active chunks > WebGPU stage limit "
                f"{sprof.max_storage_buffers} (`maxStorageBuffersPerShaderStage`)"
            )
        if oversized_binding_chunks:
            bad_b = ", ".join(
                f"{x['chunk_id']} ({x['max_single_binding_mib']:.2f} MiB)" for x in oversized_binding_chunks[:4]
            )
            sg403_msgs.append(
                f"{len(oversized_binding_chunks)} chunk(s) exceed single-buffer `maxStorageBufferBindingSize` "
                f"{sprof.max_storage_binding_mb:.1f} MiB: {bad_b}"
            )
        if vram_over:
            sg403_msgs.append(
                f"concurrent active WebGPU VRAM {concurrent['total_concurrent_vram_mib']:.2f} MiB "
                f"({concurrent['total_concurrent_vram_human']}: base {format_bytes(concurrent['base_splat_buffer_bytes'])} "
                f"+ SH {format_bytes(concurrent['sh_rest_buffer_bytes'])} "
                f"+ radix-sort scratch {format_bytes(concurrent['radix_sort_scratch_bytes'])}) "
                f"exceeds `{sprof.name}` budget {sprof.vram_budget_mb:.2f} MiB"
            )

        findings.append(
            Finding(
                rule_id="SG403",
                rule_name="concurrent-webgpu-storage-vram-overrun",
                family="SG4xx",
                severity="high",
                message="Concurrent WebGPU StorageBuffer / VRAM overrun: " + "; ".join(sg403_msgs) + ".",
                detail=(
                    f"view={concurrent['view_name']} ({active_source}) | "
                    f"active_chunks={concurrent['active_chunk_count']} ({concurrent['active_chunk_ids']}) | "
                    f"active_splats={concurrent['active_splats']:,} | "
                    f"storage_buffers={concurrent['concurrent_storage_buffers']}/{sprof.max_storage_buffers} | "
                    f"concurrent_vram={concurrent['total_concurrent_vram_human']}/{sprof.vram_budget_mb:.1f} MiB"
                ),
                remediation=(
                    "Batch or compact visible leaf chunks into a shared atlas/compacted GPU storage buffer to stay "
                    f"<= {sprof.max_storage_buffers} `maxStorageBuffersPerShaderStage`, strip leaf SH bands (`SH-0`/`SH-1`), "
                    "or lower concurrent visible splats via aggressive screen-space error (`geometricError`) culling."
                ),
                measured={
                    "view_name": concurrent["view_name"],
                    "selection_mode": active_source,
                    "active_chunk_count": concurrent["active_chunk_count"],
                    "active_chunk_ids": concurrent["active_chunk_ids"],
                    "active_splats": concurrent["active_splats"],
                    "concurrent_storage_buffers": concurrent["concurrent_storage_buffers"],
                    "max_storage_buffers": sprof.max_storage_buffers,
                    "storage_buffers_over": sb_over,
                    "total_concurrent_vram_bytes": concurrent["total_concurrent_vram_bytes"],
                    "total_concurrent_vram_mib": concurrent["total_concurrent_vram_mib"],
                    "vram_budget_mb": sprof.vram_budget_mb,
                    "vram_over": vram_over,
                    "max_storage_binding_mb": sprof.max_storage_binding_mb,
                    "oversized_binding_chunks": oversized_binding_chunks,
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

    total_scene_bytes = sum(c.file_bytes for c in chunks)
    total_scene_splats = sum(c.num_splats for c in chunks)

    report: dict[str, Any] = {
        "splatgate_version": __version__,
        "command": "stream-lod",
        "read_only": True,
        "status": status,
        "exit_code": exit_code,
        "elapsed_ms": elapsed_ms,
        "profile": sprof.to_dict(),
        "manifest": {
            "path": format_display_path(manifest_path),
            "base_dir": format_display_path(base_dir),
            "schema": schema_kind,
            "tier_count": len(tier_summaries),
            "chunk_count": len(chunks),
            "total_scene_splats": total_scene_splats,
            "total_scene_payload_bytes": total_scene_bytes,
            "total_scene_payload_human": format_bytes(total_scene_bytes),
        },
        "entry": {
            "chunk_ids": [c.chunk_id for c in entry_chunks],
            "chunk_count": len(entry_chunks),
            "payload_bytes": entry_payload_bytes,
            "payload_mib": round(entry_payload_mib, 4),
            "payload_human": format_bytes(entry_payload_bytes),
            "max_entry_mb": sprof.max_entry_mb,
            "splats": entry_splats,
            "max_entry_splats": sprof.max_entry_splats,
        },
        "concurrent": {
            **concurrent,
            "selection_mode": active_source,
            "max_storage_buffers": sprof.max_storage_buffers,
            "vram_budget_mb": sprof.vram_budget_mb,
            "max_storage_binding_mb": sprof.max_storage_binding_mb,
        },
        "tiers": tier_summaries,
        "chunks": [c.to_dict() for c in chunks],
        "summary": {
            "finding_count": len(findings),
            "blocking_count": len(findings),
            "counts_by_rule": dict(sorted(counts_by_rule.items())),
            "counts_by_severity": counts_by_severity,
        },
        "findings": [f.to_dict() for f in findings],
    }
    return redact_data(report, scrub_secret_tokens=True)


def render_stream_lod_json(report: dict[str, Any]) -> str:
    """Render canonical redacted JSON report for `splatgate stream-lod`."""
    safe = redact_data(report, scrub_secret_tokens=True)
    return json.dumps(safe, indent=2, sort_keys=False, ensure_ascii=False) + "\n"


def render_stream_lod_markdown(report: dict[str, Any]) -> str:
    """Render redacted GitHub-flavored Markdown report for `splatgate stream-lod`."""
    safe = redact_data(report, scrub_secret_tokens=True)
    man = safe["manifest"]
    ent = safe["entry"]
    con = safe["concurrent"]
    prof = safe["profile"]
    summary = safe["summary"]
    status = str(safe["status"]).upper()

    lines = [
        f"# splatgate Multi-Chunk Stream-LOD Report — {status}",
        "",
        f"- **Version**: `splatgate {safe['splatgate_version']}` (`{safe['elapsed_ms']} ms`)",
        f"- **Manifest**: `{man['path']}` (`{man['schema']}`, `{man['tier_count']}` tier(s), `{man['chunk_count']}` chunk(s))",
        f"- **Profile**: `{prof['name']}` (entry cap `{prof['max_entry_mb']:.1f} MiB` / `{prof['max_entry_splats']:,}` splats, stage buffers `{prof['max_storage_buffers']}`, VRAM cap `{prof['vram_budget_mb']:.1f} MiB`)",
        f"- **Status**: `{safe['status']}` (exit `{safe['exit_code']}`, findings `{summary['finding_count']}`)",
        f"- **First-Paint Entry LOD**: `{ent['payload_human']}` / `{prof['max_entry_mb']:.1f} MiB` (`{ent['splats']:,}` / `{prof['max_entry_splats']:,}` splats across `{ent['chunk_count']}` chunk(s))",
        f"- **Worst-Case Concurrent View (`{con['view_name']}`)**: `{con['active_chunk_count']}` chunk(s), `{con['active_splats']:,}` splats, `{con['concurrent_storage_buffers']}` / `{prof['max_storage_buffers']}` `StorageBuffer`s, `{con['total_concurrent_vram_human']}` / `{prof['vram_budget_mb']:.1f} MiB` VRAM",
        "",
        "## LOD Pyramid Tiers",
        "",
        "| Tier | Role | Chunks | Total Splats | Payload | Max SH | Max / Median Skew |",
        "| :---: | :---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for t in safe.get("tiers", []):
        role = "entry+leaf" if (t["is_entry_tier"] and t["is_finest_tier"]) else (
            "entry" if t["is_entry_tier"] else ("finest" if t["is_finest_tier"] else "mid")
        )
        lines.append(
            f"| `{t['tier']}` | `{role}` | `{t['chunk_count']}` | `{t['total_splats']:,}` | "
            f"`{t['total_payload_human']}` | `SH-{t['max_sh_degree']}` | "
            f"`{t['byte_skew_ratio']:.2f}x` B / `{t['splat_skew_ratio']:.2f}x` pts |"
        )

    lines.extend(
        [
            "",
            "## Concurrent Active WebGPU Memory Breakdown",
            "",
            "| Component | Bytes | Human |",
            "| :--- | ---: | ---: |",
            f"| Active Base Splat Buffers (`64 B/splat`) | `{int(con['base_splat_buffer_bytes']):,}` | `{format_bytes(int(con['base_splat_buffer_bytes']))}` |",
            f"| Active Higher-Order SH Buffers | `{int(con['sh_rest_buffer_bytes']):,}` | `{format_bytes(int(con['sh_rest_buffer_bytes']))}` |",
            f"| Global Depth Radix-Sort & Projection Scratch | `{int(con['radix_sort_scratch_bytes']):,}` | `{format_bytes(int(con['radix_sort_scratch_bytes']))}` |",
            f"| **Total Concurrent WebGPU VRAM** | `{int(con['total_concurrent_vram_bytes']):,}` | **`{con['total_concurrent_vram_human']}`** |",
            "",
        ]
    )

    findings = safe.get("findings", [])
    if not findings:
        lines.extend(
            [
                "## Findings",
                "",
                "All multi-chunk first-paint (`SG401`), LOD pyramid & spatial bounds (`SG402`), and concurrent WebGPU `StorageBuffer`/VRAM (`SG403`) checks passed.",
                "",
            ]
        )
    else:
        lines.extend(["## Findings", ""])
        for idx, item in enumerate(findings, start=1):
            lines.append(f"### {idx}. `{item['rule_id']}` ({item['rule_name']}) — `{item['severity'].upper()}`")
            lines.append("")
            lines.append(item["message"])
            lines.append("")
            lines.append(f"- **Detail**: `{item['detail']}`")
            lines.append(f"- **Remediation**: {item['remediation']}")
            lines.append("")

    return redact_text("\n".join(lines), scrub_secret_tokens=True)


def render_stream_lod_html(report: dict[str, Any]) -> str:
    """Render a zero-script, CSP-hardened standalone HTML report for `splatgate stream-lod`."""
    safe = redact_data(report, scrub_secret_tokens=True)
    man = safe["manifest"]
    ent = safe["entry"]
    con = safe["concurrent"]
    prof = safe["profile"]
    summary = safe["summary"]
    is_pass = str(safe["status"]).lower() == "pass"
    badge_bg = "#065f46" if is_pass else "#7f1d1d"
    badge_fg = "#6ee7b7" if is_pass else "#fca5a5"
    status_label = "PASS (EXIT 0)" if is_pass else "FAIL (EXIT 1)"

    tier_rows: list[str] = []
    for t in safe.get("tiers", []):
        role = "entry+leaf" if (t["is_entry_tier"] and t["is_finest_tier"]) else (
            "entry" if t["is_entry_tier"] else ("finest" if t["is_finest_tier"] else "mid")
        )
        t_splats_str = f"{int(t['total_splats']):,}"
        b_skew_str = f"{float(t['byte_skew_ratio']):.2f}x"
        s_skew_str = f"{float(t['splat_skew_ratio']):.2f}x"
        tier_rows.append(
            "<tr>"
            f"<td>{_esc(t['tier'])}</td>"
            f"<td>{_esc(role)}</td>"
            f"<td>{_esc(t['chunk_count'])}</td>"
            f"<td>{_esc(t_splats_str)}</td>"
            f"<td>{_esc(t['total_payload_human'])}</td>"
            f"<td>SH-{_esc(t['max_sh_degree'])}</td>"
            f"<td>{_esc(b_skew_str)} / {_esc(s_skew_str)}</td>"
            "</tr>"
        )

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
        else '<section class="finding"><p class="msg">Zero SG4xx multi-chunk entry, LOD hierarchy, spatial bounds, or concurrent WebGPU StorageBuffer/VRAM issues detected.</p></section>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta http-equiv="Content-Security-Policy" content="{html.escape(CSP_POLICY, quote=False)}">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>splatgate Stream-LOD Report — {_esc(safe['status'].upper())}</title>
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
    table {{
      width: 100%;
      border-collapse: collapse;
      background: #0f172a;
      border: 1px solid #1e293b;
      border-radius: 10px;
      overflow: hidden;
      margin-bottom: 20px;
      font-family: ui-monospace, Consolas, monospace;
      font-size: 12px;
    }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #1e293b; text-align: left; }}
    th {{ background: #111933; color: #94a3b8; text-transform: uppercase; font-size: 11px; }}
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
        <h1>splatgate Multi-Chunk Streaming LOD &amp; WebGPU Gate</h1>
        <div class="mono">splatgate {_esc(safe['splatgate_version'])} &middot; manifest={_esc(man['path'])} ({_esc(man['schema'])}) &middot; profile={_esc(prof['name'])} &middot; {_esc(safe['elapsed_ms'])} ms</div>
      </div>
      <div class="badge">{_esc(status_label)}</div>
    </div>
    <div class="grid">
      <div class="card"><div class="label">First-Paint Entry</div><div class="value">{_esc(ent['payload_human'])}</div><div class="sub">cap {_esc(f"{prof['max_entry_mb']:.1f} MiB")} &middot; {_esc(f"{ent['splats']:,}")} pts</div></div>
      <div class="card"><div class="label">Storage Buffers</div><div class="value">{_esc(con['concurrent_storage_buffers'])} / {_esc(prof['max_storage_buffers'])}</div><div class="sub">{_esc(con['active_chunk_count'])} active chunks ({_esc(con['view_name'])})</div></div>
      <div class="card"><div class="label">Concurrent VRAM</div><div class="value">{_esc(con['total_concurrent_vram_human'])}</div><div class="sub">cap {_esc(f"{prof['vram_budget_mb']:.1f} MiB")} &middot; {_esc(f"{con['active_splats']:,}")} pts</div></div>
      <div class="card"><div class="label">Pyramid / Hits</div><div class="value">{_esc(man['tier_count'])}T / {_esc(man['chunk_count'])}C</div><div class="sub">hits {_esc(summary['finding_count'])} (exit {_esc(safe['exit_code'])})</div></div>
    </div>
    <table>
      <thead><tr><th>Tier</th><th>Role</th><th>Chunks</th><th>Splats</th><th>Payload</th><th>Max SH</th><th>Byte / Splat Skew</th></tr></thead>
      <tbody>{"".join(tier_rows)}</tbody>
    </table>
    {findings_section}
    <div class="footer">Generated offline by splatgate (zero scripts, CSP-hardened, host paths redacted to &lt;USER_HOME&gt;, secrets scrubbed to &lt;REDACTED_SECRET&gt;).</div>
  </div>
</body>
</html>
"""


def render_stream_lod_card_svg(report: dict[str, Any]) -> str:
    """Render a self-contained, zero-script, redacted `stream-lod-card.svg` visual pyramid & WebGPU card."""
    safe = redact_data(report, scrub_secret_tokens=True)
    man = safe["manifest"]
    ent = safe["entry"]
    con = safe["concurrent"]
    prof = safe["profile"]
    tiers = safe.get("tiers", [])
    summary = safe["summary"]
    is_pass = str(safe["status"]).lower() == "pass"

    accent = "#34d399" if is_pass else "#f87171"
    pill_bg = "#065f46" if is_pass else "#7f1d1d"
    pill_fg = "#ecfdf5" if is_pass else "#fee2e2"
    verdict = f"PASS (exit {safe['exit_code']})" if is_pass else f"FAIL (exit {safe['exit_code']})"

    def _trim(s: str, lim: int = 44) -> str:
        if len(s) <= lim:
            return s
        prefix = "<USER_HOME>/..." if s.startswith("<USER_HOME>") else "..."
        tail_len = max(8, lim - len(prefix))
        tail = s[-tail_len:]
        marker = "<REDACTED_SECRET>"
        if marker in s and marker not in tail:
            tail = f"{marker}/{Path(s.replace(chr(92), '/')).name}"
        return prefix + tail

    # Left pyramid tiers (show up to 4 tiers cleanly)
    disp_tiers = tiers[:4] if len(tiers) <= 4 else (tiers[:3] + [tiers[-1]])
    pyramid_svg_parts: list[str] = []
    n_disp = max(1, len(disp_tiers))
    pyr_cx = 152
    for idx, t in enumerate(disp_tiers):
        frac = (idx + 1) / float(n_disp)
        w = int(round(108 + frac * 132))
        x = pyr_cx - w // 2
        y = 114 + idx * 34
        is_bad_sh = (not t["is_finest_tier"]) and int(t["max_sh_degree"]) >= 2
        fill = "#3b1728" if is_bad_sh else ("#0c4a6e" if t["is_entry_tier"] else "#112240")
        stroke = "#f87171" if is_bad_sh else ("#38bdf8" if t["is_entry_tier"] else "#34d399")
        lbl = f"L{t['tier']}: {t['chunk_count']}c | {t['total_splats']:,} | SH-{t['max_sh_degree']}"
        if len(lbl) > 28:
            lbl = lbl[:25] + "..."
        pyramid_svg_parts.append(
            f'  <rect x="{x}" y="{y}" width="{w}" height="26" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'
        )
        pyramid_svg_parts.append(
            f'  <text x="{pyr_cx}" y="{y + 17}" text-anchor="middle" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="10.5">{_esc(lbl)}</text>'
        )

    max_bar_w = 220
    # 1. Entry bar
    ent_cap_b = max(1.0, float(prof["max_entry_mb"]) * MIB)
    ent_ratio = max(
        float(ent["payload_bytes"]) / ent_cap_b,
        float(ent["splats"]) / float(max(1, int(prof["max_entry_splats"]))),
    )
    ent_w = max(8, min(max_bar_w, int(round(min(ent_ratio, 1.0) * max_bar_w))))
    ent_c = "#ef4444" if ent_ratio > 1.0 else ("#f59e0b" if ent_ratio > 0.8 else "#10b981")

    # 2. StorageBuffer bindings bar
    sb_cap = max(1, int(prof["max_storage_buffers"]))
    sb_ratio = float(con["concurrent_storage_buffers"]) / float(sb_cap)
    sb_w = max(8, min(max_bar_w, int(round(min(sb_ratio, 1.0) * max_bar_w))))
    sb_c = "#ef4444" if sb_ratio > 1.0 else ("#f59e0b" if sb_ratio > 0.8 else "#38bdf8")

    # 3. Concurrent VRAM stacked bar (Base + SH + Sort)
    vram_cap_b = max(1.0, float(prof["vram_budget_mb"]) * MIB)
    tot_b = float(con["total_concurrent_vram_bytes"])
    vram_ratio = tot_b / vram_cap_b
    tot_w = max(8, min(max_bar_w, int(round(min(vram_ratio, 1.0) * max_bar_w))))
    if tot_b > 0:
        w_base = int(round(tot_w * (float(con["base_splat_buffer_bytes"]) / tot_b)))
        w_sh = int(round(tot_w * (float(con["sh_rest_buffer_bytes"]) / tot_b)))
        w_sort = max(0, tot_w - w_base - w_sh)
    else:
        w_base, w_sh, w_sort = 4, 2, 2

    rule_summary = (
        ", ".join(f"{k}:{cnt}" for k, cnt in sorted(summary["counts_by_rule"].items()))
        if summary["counts_by_rule"]
        else "All SG401-SG403 streaming LOD & WebGPU StorageBuffer checks passed"
    )
    if len(rule_summary) > 76:
        rule_summary = rule_summary[:73] + "..."

    manifest_label = _trim(str(man["path"]))
    pyramid_block = "\n".join(pyramid_svg_parts)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="780" height="360" viewBox="0 0 780 360" role="img" aria-label="splatgate stream-lod WebGPU pyramid card">
  <rect width="780" height="360" rx="14" fill="#0b1020"/>
  <rect x="1.5" y="1.5" width="777" height="357" rx="13" fill="none" stroke="#253252" stroke-width="2"/>

  <text x="28" y="40" fill="#f8fafc" font-family="ui-monospace, Consolas, monospace" font-size="20" font-weight="700">splatgate stream-lod pyramid card</text>
  <rect x="596" y="18" width="156" height="30" rx="15" fill="{pill_bg}"/>
  <text x="674" y="38" text-anchor="middle" fill="{pill_fg}" font-family="ui-monospace, Consolas, monospace" font-size="13" font-weight="700">{_esc(verdict)}</text>

  <text x="28" y="66" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="12">{_esc(manifest_label)} ({_esc(man['schema'])}) | {_esc(prof['name'])} | {_esc(man['tier_count'])}T/{_esc(man['chunk_count'])}C | {_esc(safe['elapsed_ms'])} ms</text>

  <!-- Left: LOD Pyramid Visual -->
  <rect x="28" y="84" width="248" height="172" rx="10" fill="#0f172a" stroke="#1e293b"/>
  <text x="152" y="103" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="11" font-weight="700">LOD PYRAMID (COARSE -&gt; FINE)</text>
{pyramid_block}

  <!-- Right: WebGPU Concurrent Gate Bars -->
  <text x="296" y="110" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="12.5">Entry LOD</text>
  <rect x="392" y="98" width="{max_bar_w}" height="14" rx="7" fill="#1e293b"/>
  <rect x="392" y="98" width="{ent_w}" height="14" rx="7" fill="{ent_c}"/>
  <text x="622" y="110" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="11.5">{_esc(ent['payload_human'])} / {_esc(f"{prof['max_entry_mb']:.0f}M")}</text>

  <text x="296" y="154" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="12.5">Stage Bufs</text>
  <rect x="392" y="142" width="{max_bar_w}" height="14" rx="7" fill="#1e293b"/>
  <rect x="392" y="142" width="{sb_w}" height="14" rx="7" fill="{sb_c}"/>
  <text x="622" y="154" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="11.5">{_esc(con['concurrent_storage_buffers'])} / {_esc(prof['max_storage_buffers'])} ({_esc(con['active_chunk_count'])} chunks)</text>

  <text x="296" y="198" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="12.5">Active VRAM</text>
  <rect x="392" y="186" width="{max_bar_w}" height="14" rx="7" fill="#1e293b"/>
  <rect x="392" y="186" width="{w_base}" height="14" rx="4" fill="#38bdf8"/>
  <rect x="{392 + w_base}" y="186" width="{w_sh}" height="14" rx="2" fill="#f59e0b"/>
  <rect x="{392 + w_base + w_sh}" y="186" width="{w_sort}" height="14" rx="4" fill="#a855f7"/>
  <text x="622" y="198" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="11.5">{_esc(con['total_concurrent_vram_human'])} / {_esc(f"{prof['vram_budget_mb']:.0f}M")}</text>

  <!-- Legend -->
  <rect x="392" y="214" width="10" height="8" rx="2" fill="#38bdf8"/>
  <text x="406" y="222" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="10.5">Base {_esc(format_bytes(int(con['base_splat_buffer_bytes'])))}</text>
  <rect x="514" y="214" width="10" height="8" rx="2" fill="#f59e0b"/>
  <text x="528" y="222" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="10.5">SH {_esc(format_bytes(int(con['sh_rest_buffer_bytes'])))}</text>
  <rect x="616" y="214" width="10" height="8" rx="2" fill="#a855f7"/>
  <text x="630" y="222" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="10.5">Sort {_esc(format_bytes(int(con['radix_sort_scratch_bytes'])))}</text>

  <!-- SG4xx Findings Strip -->
  <rect x="28" y="270" width="724" height="44" rx="8" fill="#0f172a" stroke="#1e293b"/>
  <text x="42" y="297" fill="{accent}" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="600">SG4xx Hits ({_esc(summary['finding_count'])}): {_esc(rule_summary)}</text>

  <text x="28" y="338" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="11">splatgate v{_esc(safe['splatgate_version'])} | offline 3DGS multi-chunk LOD pyramid &amp; WebGPU StorageBuffer gate</text>
</svg>
"""


def write_stream_lod_report_bundle(report: dict[str, Any], out_dir: str | Path) -> dict[str, str]:
    """Create a brand-new output directory and emit report.json, report.md, report.html, and stream-lod-card.svg."""
    created = create_output_dir(out_dir)
    json_path = write_create_only_file(created / "report.json", render_stream_lod_json(report))
    md_path = write_create_only_file(created / "report.md", render_stream_lod_markdown(report))
    html_path = write_create_only_file(created / "report.html", render_stream_lod_html(report))
    svg_path = write_create_only_file(created / "stream-lod-card.svg", render_stream_lod_card_svg(report))
    return {
        "report_json": redact_text(json_path.as_posix(), scrub_secret_tokens=True),
        "report_md": redact_text(md_path.as_posix(), scrub_secret_tokens=True),
        "report_html": redact_text(html_path.as_posix(), scrub_secret_tokens=True),
        "stream_lod_card_svg": redact_text(svg_path.as_posix(), scrub_secret_tokens=True),
    }
