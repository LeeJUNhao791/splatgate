"""Target WebGPU budget profiles and explicit JSON contract overrides."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Any

from splatgate.errors import UnableError
from splatgate.safety import DEFAULT_MAX_CONTRACT_BYTES, format_display_path, read_bytes_bounded


@dataclass(frozen=True)
class BudgetProfile:
    """Explicit numerical health and WebGPU budget thresholds."""

    target: str
    max_splats: int
    max_vram_bytes: int
    max_payload_bytes: int
    max_sh_degree: int
    quat_norm_tolerance: float = 0.05
    max_scale_aspect_ratio: float = 100.0
    max_splat_scale_m: float = 10.0
    min_log_scale: float = -15.0
    max_scene_radius_m: float = 100.0
    max_centroid_offset_m: float = 50.0
    disallow_ascii_ply: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


TARGET_PROFILES: dict[str, BudgetProfile] = {
    "mobile-webgpu": BudgetProfile(
        target="mobile-webgpu",
        max_splats=250_000,
        max_vram_bytes=64 * 1024 * 1024,  # 64 MiB
        max_payload_bytes=25 * 1024 * 1024,  # 25 MiB
        max_sh_degree=1,
        quat_norm_tolerance=0.05,
        max_scale_aspect_ratio=100.0,
        max_splat_scale_m=10.0,
        min_log_scale=-15.0,
        max_scene_radius_m=100.0,
        max_centroid_offset_m=50.0,
        disallow_ascii_ply=True,
    ),
    "xr-standalone": BudgetProfile(
        target="xr-standalone",
        max_splats=150_000,
        max_vram_bytes=48 * 1024 * 1024,  # 48 MiB
        max_payload_bytes=15 * 1024 * 1024,  # 15 MiB
        max_sh_degree=0,
        quat_norm_tolerance=0.05,
        max_scale_aspect_ratio=100.0,
        max_splat_scale_m=8.0,
        min_log_scale=-15.0,
        max_scene_radius_m=100.0,
        max_centroid_offset_m=50.0,
        disallow_ascii_ply=True,
    ),
    "desktop-webgpu": BudgetProfile(
        target="desktop-webgpu",
        max_splats=1_500_000,
        max_vram_bytes=512 * 1024 * 1024,  # 512 MiB
        max_payload_bytes=150 * 1024 * 1024,  # 150 MiB
        max_sh_degree=3,
        quat_norm_tolerance=0.05,
        max_scale_aspect_ratio=100.0,
        max_splat_scale_m=15.0,
        min_log_scale=-15.0,
        max_scene_radius_m=250.0,
        max_centroid_offset_m=100.0,
        disallow_ascii_ply=True,
    ),
}

_ALLOWED_CONTRACT_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "description",
        "target",
        "max_splats",
        "max_vram_bytes",
        "max_payload_bytes",
        "max_sh_degree",
        "quat_norm_tolerance",
        "max_scale_aspect_ratio",
        "max_splat_scale_m",
        "min_log_scale",
        "max_scene_radius_m",
        "max_centroid_offset_m",
        "disallow_ascii_ply",
    }
)


def _require_pos_int(raw: dict[str, Any], key: str) -> int:
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise UnableError("E_INVALID_CONTRACT", f"Contract field `{key}` must be a positive integer.")
    return val


def _require_pos_float(raw: dict[str, Any], key: str) -> float:
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) <= 0.0:
        raise UnableError("E_INVALID_CONTRACT", f"Contract field `{key}` must be a positive number.")
    return float(val)


def load_profile(target: str = "mobile-webgpu", contract_path: Path | str | None = None) -> BudgetProfile:
    """Resolve a built-in target profile and optionally apply a JSON contract override."""
    if target not in TARGET_PROFILES:
        raise UnableError(
            "E_INVALID_TARGET",
            f"Unsupported target `{target}`; expected one of {', '.join(sorted(TARGET_PROFILES))}.",
        )
    profile = TARGET_PROFILES[target]
    if contract_path is None:
        return profile

    path, raw_bytes = read_bytes_bounded(
        contract_path,
        max_bytes=DEFAULT_MAX_CONTRACT_BYTES,
        label="contract file",
    )
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UnableError(
            "E_INVALID_CONTRACT",
            f"Invalid UTF-8 JSON in contract {format_display_path(path)}: {exc}",
        ) from exc

    if not isinstance(doc, dict):
        raise UnableError("E_INVALID_CONTRACT", "Contract JSON root must be an object.")

    unknown = sorted(set(doc.keys()) - _ALLOWED_CONTRACT_KEYS)
    if unknown:
        raise UnableError(
            "E_INVALID_CONTRACT",
            f"Unknown contract key(s): {', '.join(unknown)}.",
        )

    if "schema_version" in doc and doc["schema_version"] != 1:
        raise UnableError(
            "E_INVALID_CONTRACT",
            f"Unsupported contract schema_version `{doc['schema_version']}`; expected 1.",
        )

    if "target" in doc:
        ct = doc["target"]
        if not isinstance(ct, str) or ct not in TARGET_PROFILES:
            raise UnableError("E_INVALID_CONTRACT", f"Invalid contract target `{ct}`.")
        profile = TARGET_PROFILES[ct]

    updates: dict[str, Any] = {}
    for int_key in ("max_splats", "max_vram_bytes", "max_payload_bytes"):
        if int_key in doc:
            updates[int_key] = _require_pos_int(doc, int_key)

    if "max_sh_degree" in doc:
        sh = doc["max_sh_degree"]
        if isinstance(sh, bool) or not isinstance(sh, int) or sh not in (0, 1, 2, 3, 4):
            raise UnableError("E_INVALID_CONTRACT", "Contract field `max_sh_degree` must be 0, 1, 2, 3, or 4.")
        updates["max_sh_degree"] = sh

    for flt_key in (
        "quat_norm_tolerance",
        "max_scale_aspect_ratio",
        "max_splat_scale_m",
        "max_scene_radius_m",
        "max_centroid_offset_m",
    ):
        if flt_key in doc:
            updates[flt_key] = _require_pos_float(doc, flt_key)

    if "min_log_scale" in doc:
        mls = doc["min_log_scale"]
        if isinstance(mls, bool) or not isinstance(mls, (int, float)):
            raise UnableError("E_INVALID_CONTRACT", "Contract field `min_log_scale` must be a number.")
        updates["min_log_scale"] = float(mls)

    if "disallow_ascii_ply" in doc:
        dap = doc["disallow_ascii_ply"]
        if not isinstance(dap, bool):
            raise UnableError("E_INVALID_CONTRACT", "Contract field `disallow_ascii_ply` must be a boolean.")
        updates["disallow_ascii_ply"] = dap

    return replace(profile, **updates)
