"""Data models and streaming O(1)-memory geometry/numerical accumulator for 3DGS assets."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from splatgate.contracts import BudgetProfile

SAMPLE_LIMIT = 8
SH_REST_FLOATS_BY_DEGREE: dict[int, int] = {0: 0, 1: 9, 2: 24, 3: 45, 4: 72}
SH_REST_COEFFS_PER_CHANNEL: dict[int, int] = {0: 0, 1: 3, 2: 8, 3: 15, 4: 24}


@dataclass
class PipelineMisuse:
    """Detected container/compression misuse (mapped to SG204)."""

    kind: str  # "ascii_ply" | "draco_on_splat" | "ktx2_lossy_on_splat"
    location: str
    message: str
    detail: str
    remediation: str


@dataclass
class Finding:
    """Deterministic rule finding emitted by splatgate check."""

    rule_id: str
    rule_name: str
    family: str
    severity: str  # "high" | "medium" | "low"
    message: str
    detail: str
    remediation: str
    measured: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "family": self.family,
            "severity": self.severity,
            "message": self.message,
            "detail": self.detail,
            "remediation": self.remediation,
            "measured": self.measured,
        }


@dataclass
class GeometryHealthStats:
    """Aggregated numerical and geometric health metrics across all splats."""

    num_splats: int
    finite_position_count: int
    nan_inf_total: int
    nan_inf_by_channel: dict[str, int]
    nan_inf_samples: list[str]
    quat_zero_count: int
    quat_unnorm_count: int
    quat_max_norm_err: float
    quat_samples: list[str]
    scale_exploded_count: int
    scale_degenerate_count: int
    scale_aspect_count: int
    scale_max_linear_m: float
    scale_max_aspect_ratio: float
    scale_samples: list[str]
    aabb_min: list[float] | None
    aabb_max: list[float] | None
    aabb_size: list[float] | None
    centroid: list[float] | None
    bounding_radius_m: float | None
    centroid_offset_m: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_splats": self.num_splats,
            "finite_position_count": self.finite_position_count,
            "nan_inf_total": self.nan_inf_total,
            "nan_inf_by_channel": self.nan_inf_by_channel,
            "nan_inf_samples": self.nan_inf_samples,
            "quat_zero_count": self.quat_zero_count,
            "quat_unnorm_count": self.quat_unnorm_count,
            "quat_max_norm_err": round(self.quat_max_norm_err, 6),
            "quat_samples": self.quat_samples,
            "scale_exploded_count": self.scale_exploded_count,
            "scale_degenerate_count": self.scale_degenerate_count,
            "scale_aspect_count": self.scale_aspect_count,
            "scale_max_linear_m": round(self.scale_max_linear_m, 6)
            if math.isfinite(self.scale_max_linear_m)
            else "inf",
            "scale_max_aspect_ratio": round(self.scale_max_aspect_ratio, 3)
            if math.isfinite(self.scale_max_aspect_ratio)
            else "inf",
            "scale_samples": self.scale_samples,
            "aabb_min": [round(v, 6) for v in self.aabb_min] if self.aabb_min else None,
            "aabb_max": [round(v, 6) for v in self.aabb_max] if self.aabb_max else None,
            "aabb_size": [round(v, 6) for v in self.aabb_size] if self.aabb_size else None,
            "centroid": [round(v, 6) for v in self.centroid] if self.centroid else None,
            "bounding_radius_m": round(self.bounding_radius_m, 6)
            if self.bounding_radius_m is not None
            else None,
            "centroid_offset_m": round(self.centroid_offset_m, 6)
            if self.centroid_offset_m is not None
            else None,
        }


@dataclass
class ParsedAsset:
    """Normalized representation of a parsed .ply, .spz, or .gltf/.glb 3DGS asset."""

    display_path: str
    container: str  # "ply" | "spz" | "glb" | "gltf"
    format_variant: str
    file_bytes: int
    decompressed_bytes: int
    num_splats: int
    sh_degree: int
    health: GeometryHealthStats
    pipeline_misuses: list[PipelineMisuse] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    scan_mode: str = "full"  # "full" | "fast_sampled"
    sampled_splats: int = 0
    sample_stride: int = 1


class SplatAccumulator:
    """Single-pass streaming accumulator for numerical & geometry health stats."""

    def __init__(self, profile: BudgetProfile) -> None:
        self._quat_tol = profile.quat_norm_tolerance
        self._max_aspect = profile.max_scale_aspect_ratio
        self._log_max_aspect = math.log(max(profile.max_scale_aspect_ratio, 1.0001))
        self._max_scale_m = profile.max_splat_scale_m
        self._min_log_scale = profile.min_log_scale

        self.num_splats = 0
        self.finite_position_count = 0
        self.nan_inf_by_channel: dict[str, int] = {}
        self.nan_inf_samples: list[str] = []

        self.quat_zero_count = 0
        self.quat_unnorm_count = 0
        self.quat_max_norm_err = 0.0
        self.quat_samples: list[str] = []

        self.scale_exploded_count = 0
        self.scale_degenerate_count = 0
        self.scale_aspect_count = 0
        self.scale_max_linear_m = 0.0
        self.scale_max_aspect_ratio = 1.0
        self.scale_samples: list[str] = []

        self._min_x = math.inf
        self._min_y = math.inf
        self._min_z = math.inf
        self._max_x = -math.inf
        self._max_y = -math.inf
        self._max_z = -math.inf
        self._sum_x = 0.0
        self._sum_y = 0.0
        self._sum_z = 0.0

    def record_non_finite(self, splat_idx: int, channel: str, count: int = 1) -> None:
        self.nan_inf_by_channel[channel] = self.nan_inf_by_channel.get(channel, 0) + count
        if len(self.nan_inf_samples) < SAMPLE_LIMIT:
            self.nan_inf_samples.append(f"splat[{splat_idx}].{channel}")

    def add_position(self, splat_idx: int, x: float, y: float, z: float) -> None:
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            bad = (0 if math.isfinite(x) else 1) + (0 if math.isfinite(y) else 1) + (0 if math.isfinite(z) else 1)
            self.record_non_finite(splat_idx, "position", bad)
            return
        self.finite_position_count += 1
        if x < self._min_x:
            self._min_x = x
        if y < self._min_y:
            self._min_y = y
        if z < self._min_z:
            self._min_z = z
        if x > self._max_x:
            self._max_x = x
        if y > self._max_y:
            self._max_y = y
        if z > self._max_z:
            self._max_z = z
        self._sum_x += x
        self._sum_y += y
        self._sum_z += z

    def add_rotation(self, splat_idx: int, r0: float, r1: float, r2: float, r3: float) -> None:
        if not (math.isfinite(r0) and math.isfinite(r1) and math.isfinite(r2) and math.isfinite(r3)):
            bad = sum(0 if math.isfinite(v) else 1 for v in (r0, r1, r2, r3))
            self.record_non_finite(splat_idx, "rotation", bad)
            return
        norm = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3)
        if norm <= 1e-6:
            self.quat_zero_count += 1
            if 1.0 > self.quat_max_norm_err:
                self.quat_max_norm_err = 1.0
            if len(self.quat_samples) < SAMPLE_LIMIT:
                self.quat_samples.append(f"splat[{splat_idx}]:norm=0.0000")
            return
        err = abs(norm - 1.0)
        if err > self.quat_max_norm_err:
            self.quat_max_norm_err = err
        if err > self._quat_tol:
            self.quat_unnorm_count += 1
            if len(self.quat_samples) < SAMPLE_LIMIT:
                self.quat_samples.append(f"splat[{splat_idx}]:norm={norm:.4f}")

    def add_log_scale(self, splat_idx: int, s0: float, s1: float, s2: float) -> None:
        if not (math.isfinite(s0) and math.isfinite(s1) and math.isfinite(s2)):
            bad = sum(0 if math.isfinite(v) else 1 for v in (s0, s1, s2))
            self.record_non_finite(splat_idx, "scale", bad)
            return
        max_l = max(s0, s1, s2)
        min_l = min(s0, s1, s2)
        if max_l > 50.0:
            self.scale_exploded_count += 1
            self.scale_max_linear_m = math.inf
            if len(self.scale_samples) < SAMPLE_LIMIT:
                self.scale_samples.append(f"splat[{splat_idx}]:exploded_log={max_l:.2f}")
        else:
            lin_max = math.exp(max_l)
            if lin_max > self.scale_max_linear_m:
                self.scale_max_linear_m = lin_max
            if lin_max > self._max_scale_m:
                self.scale_exploded_count += 1
                if len(self.scale_samples) < SAMPLE_LIMIT:
                    self.scale_samples.append(f"splat[{splat_idx}]:linear={lin_max:.2f}m")

        if min_l < self._min_log_scale:
            self.scale_degenerate_count += 1
            if len(self.scale_samples) < SAMPLE_LIMIT:
                self.scale_samples.append(f"splat[{splat_idx}]:collapsed_log={min_l:.2f}")

        log_diff = max_l - min_l
        if log_diff > 50.0:
            self.scale_aspect_count += 1
            self.scale_max_aspect_ratio = math.inf
            if len(self.scale_samples) < SAMPLE_LIMIT:
                self.scale_samples.append(f"splat[{splat_idx}]:aspect=inf")
        else:
            ratio = math.exp(log_diff)
            if ratio > self.scale_max_aspect_ratio:
                self.scale_max_aspect_ratio = ratio
            if log_diff > self._log_max_aspect:
                self.scale_aspect_count += 1
                if len(self.scale_samples) < SAMPLE_LIMIT:
                    self.scale_samples.append(f"splat[{splat_idx}]:aspect={ratio:.1f}x")

    def add_linear_scale(self, splat_idx: int, s0: float, s1: float, s2: float) -> None:
        if not (math.isfinite(s0) and math.isfinite(s1) and math.isfinite(s2)):
            bad = sum(0 if math.isfinite(v) else 1 for v in (s0, s1, s2))
            self.record_non_finite(splat_idx, "scale", bad)
            return
        max_s = max(s0, s1, s2)
        min_s = min(s0, s1, s2)
        if min_s <= 0.0:
            self.scale_degenerate_count += 1
            if len(self.scale_samples) < SAMPLE_LIMIT:
                self.scale_samples.append(f"splat[{splat_idx}]:non_positive={min_s:.4g}")
        if max_s > self.scale_max_linear_m:
            self.scale_max_linear_m = max_s
        if max_s > self._max_scale_m:
            self.scale_exploded_count += 1
            if len(self.scale_samples) < SAMPLE_LIMIT:
                self.scale_samples.append(f"splat[{splat_idx}]:linear={max_s:.2f}m")
        if min_s > 0.0:
            ratio = max_s / min_s
            if ratio > self.scale_max_aspect_ratio:
                self.scale_max_aspect_ratio = ratio
            if ratio > self._max_aspect:
                self.scale_aspect_count += 1
                if len(self.scale_samples) < SAMPLE_LIMIT:
                    self.scale_samples.append(f"splat[{splat_idx}]:aspect={ratio:.1f}x")

    def add_opacity(self, splat_idx: int, opacity: float) -> None:
        if not math.isfinite(opacity):
            self.record_non_finite(splat_idx, "opacity", 1)

    def add_sh_values(self, splat_idx: int, values: tuple[float, ...] | list[float], channel: str) -> None:
        bad = 0
        for v in values:
            if not math.isfinite(v):
                bad += 1
        if bad:
            self.record_non_finite(splat_idx, channel, bad)

    def finalize(self) -> GeometryHealthStats:
        if self.finite_position_count > 0:
            aabb_min = [self._min_x, self._min_y, self._min_z]
            aabb_max = [self._max_x, self._max_y, self._max_z]
            dx = self._max_x - self._min_x
            dy = self._max_y - self._min_y
            dz = self._max_z - self._min_z
            aabb_size = [dx, dy, dz]
            cx = self._sum_x / self.finite_position_count
            cy = self._sum_y / self.finite_position_count
            cz = self._sum_z / self.finite_position_count
            centroid = [cx, cy, cz]
            bounding_radius_m = 0.5 * math.sqrt(dx * dx + dy * dy + dz * dz)
            centroid_offset_m = math.sqrt(cx * cx + cy * cy + cz * cz)
        else:
            aabb_min = None
            aabb_max = None
            aabb_size = None
            centroid = None
            bounding_radius_m = None
            centroid_offset_m = None

        return GeometryHealthStats(
            num_splats=self.num_splats,
            finite_position_count=self.finite_position_count,
            nan_inf_total=sum(self.nan_inf_by_channel.values()),
            nan_inf_by_channel=dict(sorted(self.nan_inf_by_channel.items())),
            nan_inf_samples=list(self.nan_inf_samples),
            quat_zero_count=self.quat_zero_count,
            quat_unnorm_count=self.quat_unnorm_count,
            quat_max_norm_err=self.quat_max_norm_err,
            quat_samples=list(self.quat_samples),
            scale_exploded_count=self.scale_exploded_count,
            scale_degenerate_count=self.scale_degenerate_count,
            scale_aspect_count=self.scale_aspect_count,
            scale_max_linear_m=self.scale_max_linear_m,
            scale_max_aspect_ratio=self.scale_max_aspect_ratio,
            scale_samples=list(self.scale_samples),
            aabb_min=aabb_min,
            aabb_max=aabb_max,
            aabb_size=aabb_size,
            centroid=centroid,
            bounding_radius_m=bounding_radius_m,
            centroid_offset_m=centroid_offset_m,
        )
