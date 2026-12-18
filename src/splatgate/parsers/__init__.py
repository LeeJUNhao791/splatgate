"""Format dispatch for `.ply`, `.spz`, `.glb`, and `.gltf` 3D Gaussian Splatting assets."""

from __future__ import annotations

from pathlib import Path

from splatgate.contracts import BudgetProfile
from splatgate.errors import UnableError
from splatgate.models import ParsedAsset
from splatgate.parsers.gltf import parse_gltf_or_glb
from splatgate.parsers.ply import parse_ply_bytes
from splatgate.parsers.spz import parse_spz_bytes
from splatgate.safety import DEFAULT_MAX_FILE_BYTES, format_display_path, read_bytes_bounded

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".ply", ".spz", ".glb", ".gltf")


def parse_asset(
    raw_path: str | Path,
    *,
    profile: BudgetProfile,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> ParsedAsset:
    """Safely read and parse a `.ply`, `.spz`, `.glb`, or `.gltf` 3DGS asset."""
    path, data = read_bytes_bounded(raw_path, max_bytes=max_file_bytes, label="input asset")
    display = format_display_path(path)
    ext = path.suffix.lower()

    if ext == ".ply":
        return parse_ply_bytes(data, display_path=display, profile=profile)
    if ext == ".spz":
        return parse_spz_bytes(data, display_path=display, profile=profile)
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

    raise UnableError(
        "E_UNSUPPORTED_FORMAT",
        f"Unsupported file extension `{ext or '(none)'}` for {display}; supported: {', '.join(SUPPORTED_EXTENSIONS)}.",
    )
