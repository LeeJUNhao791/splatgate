"""Format dispatch for `.ply`, `.spz`, `.glb`, and `.gltf` 3D Gaussian Splatting assets."""

from __future__ import annotations

from pathlib import Path

from splatgate import __version__
from splatgate.contracts import BudgetProfile
from splatgate.errors import UnableError
from splatgate.models import ParsedAsset
from splatgate.parsers.gltf import parse_gltf_or_glb
from splatgate.parsers.ply import parse_ply_bytes
from splatgate.parsers.spz import parse_spz_bytes
from splatgate.safety import DEFAULT_MAX_FILE_BYTES, format_display_path, read_bytes_bounded

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".ply", ".spz", ".glb", ".gltf")
_KNOWN_UNSUPPORTED_HINTS: dict[str, str] = {
    ".splat": "Raw headerless antimatter15 `.splat` (32 B/splat) has no magic header; convert to `.ply`, `.spz`, or KHR_gaussian_splatting `.glb` to audit safely without false parses.",
    ".ksplat": f"GaussianSplats3D `.ksplat` is not parsed directly in splatgate {__version__}; export or convert to `.ply`, `.spz`, or KHR_gaussian_splatting `.glb`.",
    ".sog": f"PlayCanvas `.sog` (Spatially Ordered Gaussians) is not parsed directly in splatgate {__version__}; export or convert to `.ply`, `.spz`, or KHR_gaussian_splatting `.glb`.",
}


def parse_asset(
    raw_path: str | Path,
    *,
    profile: BudgetProfile,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    fast_sample_cap: int | None = None,
) -> ParsedAsset:
    """Safely read and parse a `.ply`, `.spz`, `.glb`, or `.gltf` 3DGS asset."""
    path, data = read_bytes_bounded(raw_path, max_bytes=max_file_bytes, label="input asset")
    display = format_display_path(path)
    ext = path.suffix.lower()

    if ext == ".ply":
        return parse_ply_bytes(
            data,
            display_path=display,
            profile=profile,
            fast_sample_cap=fast_sample_cap,
        )
    if ext == ".spz":
        return parse_spz_bytes(
            data,
            display_path=display,
            profile=profile,
            fast_sample_cap=fast_sample_cap,
        )
    if ext == ".glb":
        return parse_gltf_or_glb(
            data,
            asset_path=path,
            display_path=display,
            is_glb=True,
            profile=profile,
            max_file_bytes=max_file_bytes,
        )
    if ext == ".gltf":
        return parse_gltf_or_glb(
            data,
            asset_path=path,
            display_path=display,
            is_glb=False,
            profile=profile,
            max_file_bytes=max_file_bytes,
        )

    hint = _KNOWN_UNSUPPORTED_HINTS.get(ext)
    if hint:
        raise UnableError("E_UNSUPPORTED_FORMAT", f"Unsupported 3DGS extension `{ext}` for {display}. {hint}")

    raise UnableError(
        "E_UNSUPPORTED_FORMAT",
        f"Unsupported file extension `{ext or '(none)'}` for {display}; supported: {', '.join(SUPPORTED_EXTENSIONS)}.",
    )
