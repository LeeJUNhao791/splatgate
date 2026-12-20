"""Deterministic WebGPU VRAM, radix sort scratch, SH stripping, and SPZ quantization estimator."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from splatgate import __version__
from splatgate.contracts import TARGET_PROFILES
from splatgate.errors import UnableError
from splatgate.models import ParsedAsset, SH_REST_COEFFS_PER_CHANNEL, SH_REST_FLOATS_BY_DEGREE
from splatgate.parsers import parse_asset
from splatgate.safety import DEFAULT_MAX_FILE_BYTES, redact_data

# Aligned WebGPU storage layout (f32 uncompressed runtime buffers):
# - Base splat geometry/appearance: pos+opacity (16B) + scale+pad (16B) + rot (16B) + sh_dc+pad (16B) = 64 B/splat
BASE_SPLAT_GPU_BYTES = 64
# - WebGPU per-frame radix sort + 2D screen projection scratch:
#   double-buffered depth keys (8B) + double-buffered indices (8B) + 2D projected conic/color/center (32B) = 48 B/splat
RADIX_SORT_PER_SPLAT_BYTES = 48
RADIX_HISTOGRAM_MIN_BYTES = 64 * 1024  # 64 KiB minimum workgroup prefix-sum buffer
# Conservative empirical gzip ratio for SPZ v1-v3 payload projections (not a hard guarantee).
SPZ_GZIP_CONSERVATIVE_RATIO = 0.65


def format_bytes(num_bytes: int) -> str:
    """Human-readable deterministic IEC/binary size formatting."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.2f} KiB"
    return f"{num_bytes / (1024.0 * 1024.0):.2f} MiB"


def estimate_vram_breakdown(num_splats: int, sh_degree: int) -> dict[str, int]:
    """Compute uncompressed WebGPU GPU buffer VRAM + radix sort scratch bytes."""
    rest_floats = SH_REST_FLOATS_BY_DEGREE.get(sh_degree, 0)
    base_bytes = num_splats * BASE_SPLAT_GPU_BYTES
    sh_rest_bytes = num_splats * rest_floats * 4
    histogram_bytes = max(RADIX_HISTOGRAM_MIN_BYTES, ((num_splats + 255) // 256) * 1024)
    radix_scratch_bytes = num_splats * RADIX_SORT_PER_SPLAT_BYTES + histogram_bytes
    total_bytes = base_bytes + sh_rest_bytes + radix_scratch_bytes
    return {
        "base_splat_buffer_bytes": base_bytes,
        "sh_rest_buffer_bytes": sh_rest_bytes,
        "radix_sort_scratch_bytes": radix_scratch_bytes,
        "total_vram_bytes": total_bytes,
    }


def estimate_spz_payload_bytes(num_splats: int, sh_degree: int, *, spz_version: int = 2) -> tuple[int, int]:
    """Return (uncompressed_spz_bytes, projected_gzip_spz_bytes) for Niantic SPZ quantization."""
    pos_stride = 6 if spz_version == 1 else 9
    rot_stride = 3 if spz_version in (1, 2) else 4
    sh_stride = SH_REST_COEFFS_PER_CHANNEL.get(sh_degree, 0) * 3
    raw_bytes = 16 + num_splats * (pos_stride + 1 + 3 + 3 + rot_stride + sh_stride)
    gzip_est = max(64, int(round(raw_bytes * SPZ_GZIP_CONSERVATIVE_RATIO)))
    return raw_bytes, gzip_est


def estimate_binary_ply_bytes(num_splats: int, sh_degree: int) -> int:
    """Return exact binary little-endian 3DGS PLY byte size (x,y,z + f_dc + f_rest + opacity + scale + rot)."""
    floats_per_splat = 3 + 3 + SH_REST_FLOATS_BY_DEGREE.get(sh_degree, 0) + 1 + 3 + 4
    approx_header_bytes = 320 + SH_REST_FLOATS_BY_DEGREE.get(sh_degree, 0) * 24
    return approx_header_bytes + num_splats * floats_per_splat * 4


def compute_asset_savings(asset: ParsedAsset, *, strip_sh_degree: int = 0) -> dict[str, Any]:
    """Compute deterministic VRAM and transfer payload savings for a parsed 3DGS asset."""
    if strip_sh_degree not in (0, 1, 2, 3):
        raise UnableError("E_INVALID_ARGS", f"--strip-sh-degree must be 0, 1, 2, or 3 (got {strip_sh_degree}).")

    n = asset.num_splats
    cur_sh = asset.sh_degree
    eff_sh = min(strip_sh_degree, cur_sh)

    cur_vram = estimate_vram_breakdown(n, cur_sh)
    stripped_vram = estimate_vram_breakdown(n, eff_sh)

    vram_saved = max(0, cur_vram["total_vram_bytes"] - stripped_vram["total_vram_bytes"])
    vram_saved_pct = round((vram_saved / cur_vram["total_vram_bytes"]) * 100.0, 2) if cur_vram["total_vram_bytes"] else 0.0

    # Exact static splat-only GPU savings (excluding radix sort scratch)
    cur_static_gpu = cur_vram["base_splat_buffer_bytes"] + cur_vram["sh_rest_buffer_bytes"]
    stripped_static_gpu = stripped_vram["base_splat_buffer_bytes"] + stripped_vram["sh_rest_buffer_bytes"]
    static_gpu_saved = max(0, cur_static_gpu - stripped_static_gpu)
    static_gpu_saved_pct = round((static_gpu_saved / cur_static_gpu) * 100.0, 2) if cur_static_gpu else 0.0

    # Projected transfer sizes
    ply_stripped_bytes = estimate_binary_ply_bytes(n, eff_sh)
    spz_raw_cur, spz_gz_cur = estimate_spz_payload_bytes(n, cur_sh, spz_version=2)
    spz_raw_stripped, spz_gz_stripped = estimate_spz_payload_bytes(n, eff_sh, spz_version=2)

    if asset.container == "spz" and eff_sh == cur_sh:
        spz_gz_cur = asset.file_bytes
        spz_gz_stripped = asset.file_bytes

    payload_saved_sh_ply = max(0, asset.file_bytes - ply_stripped_bytes) if asset.container == "ply" else 0
    payload_saved_spz_same_sh = max(0, asset.file_bytes - spz_gz_cur)
    payload_saved_spz_stripped = max(0, asset.file_bytes - spz_gz_stripped)
    payload_saved_spz_stripped_pct = (
        round((payload_saved_spz_stripped / asset.file_bytes) * 100.0, 2) if asset.file_bytes else 0.0
    )

    return {
        "current": {
            "container": asset.container,
            "format_variant": asset.format_variant,
            "num_splats": n,
            "sh_degree": cur_sh,
            "payload_bytes": asset.file_bytes,
            "payload_human": format_bytes(asset.file_bytes),
            "vram": cur_vram,
            "total_vram_human": format_bytes(cur_vram["total_vram_bytes"]),
        },
        "projected": {
            "requested_sh_degree": strip_sh_degree,
            "effective_sh_degree": eff_sh,
            "vram_after_sh_strip": stripped_vram,
            "vram_after_sh_strip_human": format_bytes(stripped_vram["total_vram_bytes"]),
            "vram_saved_bytes": vram_saved,
            "vram_saved_human": format_bytes(vram_saved),
            "vram_saved_pct": vram_saved_pct,
            "static_splat_buffer_saved_bytes": static_gpu_saved,
            "static_splat_buffer_saved_pct": static_gpu_saved_pct,
            "binary_ply_after_sh_strip_bytes": ply_stripped_bytes,
            "payload_saved_sh_ply_bytes": payload_saved_sh_ply,
            "spz_uncompressed_current_sh_bytes": spz_raw_cur,
            "spz_estimated_current_sh_bytes": spz_gz_cur,
            "spz_uncompressed_stripped_sh_bytes": spz_raw_stripped,
            "spz_estimated_stripped_sh_bytes": spz_gz_stripped,
            "spz_estimated_stripped_sh_human": format_bytes(spz_gz_stripped),
            "payload_saved_spz_same_sh_bytes": payload_saved_spz_same_sh,
            "payload_saved_spz_stripped_bytes": payload_saved_spz_stripped,
            "payload_saved_spz_stripped_human": format_bytes(payload_saved_spz_stripped),
            "payload_saved_spz_stripped_pct": payload_saved_spz_stripped_pct,
            "spz_compression_note": (
                "SPZ gzip payload estimate uses a deterministic 0.65x heuristic over exact uncompressed SPZ v2 byte layout."
            ),
        },
    }


def estimate_savings_file(
    asset_path: str | Path,
    *,
    strip_sh_degree: int = 0,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> dict[str, Any]:
    """Read-only CLI backend for `splatgate estimate-savings`."""
    if strip_sh_degree not in (0, 1, 2):
        raise UnableError("E_INVALID_ARGS", f"--strip-sh-degree must be 0, 1, or 2 (got {strip_sh_degree}).")
    t0 = time.perf_counter()
    asset = parse_asset(
        asset_path,
        profile=TARGET_PROFILES["mobile-webgpu"],
        max_file_bytes=max_file_bytes,
    )
    savings = compute_asset_savings(asset, strip_sh_degree=strip_sh_degree)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload = {
        "splatgate_version": __version__,
        "command": "estimate-savings",
        "read_only": True,
        "status": "ok",
        "exit_code": 0,
        "asset": asset.display_path,
        "elapsed_ms": elapsed_ms,
        **savings,
    }
    return redact_data(payload, scrub_secret_tokens=True)
