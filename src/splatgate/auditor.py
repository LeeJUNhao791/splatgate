"""Deterministic SG1xx (Geometry & Numerical Health) and SG2xx (WebGPU Budget & Pipeline Misuse) auditor."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

from splatgate import __version__
from splatgate.contracts import BudgetProfile, load_profile
from splatgate.errors import UnableError
from splatgate.models import Finding, ParsedAsset
from splatgate.parsers import parse_asset
from splatgate.safety import DEFAULT_MAX_FILE_BYTES, format_display_path, redact_data
from splatgate.vram import compute_asset_savings, estimate_vram_breakdown, format_bytes

SEVERITY_RANK: dict[str, int] = {"low": 1, "medium": 2, "high": 3}
DEFAULT_FAST_SAMPLE_CAP = 20_000


def evaluate_rules(asset: ParsedAsset, profile: BudgetProfile) -> tuple[list[Finding], dict[str, int]]:
    """Evaluate all SG1xx and SG2xx rules against a parsed 3DGS asset and budget profile."""
    findings: list[Finding] = []
    h = asset.health
    vram = estimate_vram_breakdown(asset.num_splats, asset.sh_degree)

    # --- SG101: NaN / Inf values ---
    if h.nan_inf_total > 0:
        channels_str = ", ".join(f"{k}={v}" for k, v in h.nan_inf_by_channel.items())
        findings.append(
            Finding(
                rule_id="SG101",
                rule_name="non-finite-values",
                family="SG1xx",
                severity="high",
                message=(
                    f"Detected {h.nan_inf_total} non-finite (NaN/Inf) value(s) across splat attributes ({channels_str})."
                ),
                detail=f"Samples: {', '.join(h.nan_inf_samples)}",
                remediation=(
                    "Filter or repair NaN/Inf splats during training export before packing; non-finite coordinates "
                    "or scales corrupt WebGPU radix sort keys and crash mobile tile rasterizers."
                ),
                measured={
                    "nan_inf_total": h.nan_inf_total,
                    "by_channel": h.nan_inf_by_channel,
                    "samples": h.nan_inf_samples,
                },
            )
        )

    # --- SG102: Non-normalized / degenerate quaternions ---
    bad_quats = h.quat_zero_count + h.quat_unnorm_count
    if bad_quats > 0:
        findings.append(
            Finding(
                rule_id="SG102",
                rule_name="invalid-quaternion",
                family="SG1xx",
                severity="high",
                message=(
                    f"Detected {bad_quats} non-normalized or zero-length quaternion(s) "
                    f"(zero={h.quat_zero_count}, unnormalized={h.quat_unnorm_count}, "
                    f"max |norm-1|={h.quat_max_norm_err:.4f} > tol {profile.quat_norm_tolerance})."
                ),
                detail=f"Samples: {', '.join(h.quat_samples)}",
                remediation=(
                    "Normalize all rotation quaternions to unit length (||q|| = 1) and drop or replace zero-length "
                    "quaternions with identity (1, 0, 0, 0) prior to 3D covariance projection."
                ),
                measured={
                    "quat_zero_count": h.quat_zero_count,
                    "quat_unnorm_count": h.quat_unnorm_count,
                    "quat_max_norm_err": round(h.quat_max_norm_err, 6),
                    "tolerance": profile.quat_norm_tolerance,
                    "samples": h.quat_samples,
                },
            )
        )

    # --- SG103: Scale anomalies (needle/pancake aspect ratio or exploded/degenerate scales) ---
    bad_scales = h.scale_exploded_count + h.scale_degenerate_count + h.scale_aspect_count
    if bad_scales > 0:
        sev = (
            "high"
            if (
                h.scale_exploded_count > 0
                or h.scale_degenerate_count > 0
                or not math.isfinite(h.scale_max_aspect_ratio)
                or h.scale_max_aspect_ratio > profile.max_scale_aspect_ratio * 10.0
            )
            else "medium"
        )
        max_lin_str = f"{h.scale_max_linear_m:.2f}m" if math.isfinite(h.scale_max_linear_m) else "inf"
        max_asp_str = f"{h.scale_max_aspect_ratio:.1f}x" if math.isfinite(h.scale_max_aspect_ratio) else "inf"
        findings.append(
            Finding(
                rule_id="SG103",
                rule_name="scale-anomalies",
                family="SG1xx",
                severity=sev,
                message=(
                    f"Scale anomalies detected: exploded={h.scale_exploded_count} (max {max_lin_str} > "
                    f"{profile.max_splat_scale_m:.2f}m), needle/pancake={h.scale_aspect_count} "
                    f"(max aspect {max_asp_str} > {profile.max_scale_aspect_ratio:.1f}x), "
                    f"degenerate={h.scale_degenerate_count}."
                ),
                detail=f"Samples: {', '.join(h.scale_samples)}",
                remediation=(
                    "Prune oversized floaters and clamp needle/pancake scale ratios during post-processing; "
                    "huge screen-space splat footprints cause severe WebGPU overdraw and tile-binning stalls."
                ),
                measured={
                    "scale_exploded_count": h.scale_exploded_count,
                    "scale_aspect_count": h.scale_aspect_count,
                    "scale_degenerate_count": h.scale_degenerate_count,
                    "scale_max_linear_m": round(h.scale_max_linear_m, 6)
                    if math.isfinite(h.scale_max_linear_m)
                    else "inf",
                    "scale_max_aspect_ratio": round(h.scale_max_aspect_ratio, 3)
                    if math.isfinite(h.scale_max_aspect_ratio)
                    else "inf",
                    "max_splat_scale_m": profile.max_splat_scale_m,
                    "max_scale_aspect_ratio": profile.max_scale_aspect_ratio,
                },
            )
        )

    # --- SG104: AABB / scale-unit / ground-origin anomalies ---
    bounds_issues: list[str] = []
    if h.bounding_radius_m is not None and h.bounding_radius_m > profile.max_scene_radius_m:
        bounds_issues.append(
            f"bounding radius {h.bounding_radius_m:.2f}m exceeds {profile.max_scene_radius_m:.2f}m "
            "(possible 1000x mm-vs-m unit explosion or unclipped background floaters)"
        )
    if h.centroid_offset_m is not None and h.centroid_offset_m > profile.max_centroid_offset_m:
        bounds_issues.append(
            f"centroid offset {h.centroid_offset_m:.2f}m from origin exceeds {profile.max_centroid_offset_m:.2f}m "
            "(risks FP32/FP16 jitter in WebGPU shaders)"
        )
    if bounds_issues:
        findings.append(
            Finding(
                rule_id="SG104",
                rule_name="scene-bounds-anomaly",
                family="SG1xx",
                severity="medium",
                message="Scene bounds/origin anomaly: " + "; ".join(bounds_issues) + ".",
                detail=(
                    f"AABB min={h.aabb_min and [round(v, 3) for v in h.aabb_min]}, "
                    f"max={h.aabb_max and [round(v, 3) for v in h.aabb_max]}, "
                    f"centroid={h.centroid and [round(v, 3) for v in h.centroid]}"
                ),
                remediation=(
                    "Normalize scene units to meters, recenter the splat cloud near world origin (0, 0, 0), "
                    "and trim far-field outlier floaters before shipping."
                ),
                measured={
                    "bounding_radius_m": round(h.bounding_radius_m, 6) if h.bounding_radius_m is not None else None,
                    "max_scene_radius_m": profile.max_scene_radius_m,
                    "centroid_offset_m": round(h.centroid_offset_m, 6) if h.centroid_offset_m is not None else None,
                    "max_centroid_offset_m": profile.max_centroid_offset_m,
                },
            )
        )

    # --- SG201: Splat count exceeds target profile budget ---
    if asset.num_splats > profile.max_splats:
        findings.append(
            Finding(
                rule_id="SG201",
                rule_name="splat-count-budget",
                family="SG2xx",
                severity="high",
                message=(
                    f"Splat count {asset.num_splats:,} exceeds `{profile.target}` budget of {profile.max_splats:,} splats."
                ),
                detail=f"Over budget by {asset.num_splats - profile.max_splats:,} splats.",
                remediation=(
                    f"Prune low-opacity/micro splats or re-train with a max-Gaussian cap <= {profile.max_splats:,} "
                    f"for `{profile.target}`."
                ),
                measured={
                    "num_splats": asset.num_splats,
                    "max_splats": profile.max_splats,
                },
            )
        )

    # --- SG202: Estimated GPU VRAM or transfer payload exceeds target budget ---
    vram_over = vram["total_vram_bytes"] > profile.max_vram_bytes
    payload_over = asset.file_bytes > profile.max_payload_bytes
    if vram_over or payload_over:
        parts: list[str] = []
        if vram_over:
            parts.append(
                f"estimated GPU VRAM {format_bytes(vram['total_vram_bytes'])} "
                f"(base {format_bytes(vram['base_splat_buffer_bytes'])} + SH {format_bytes(vram['sh_rest_buffer_bytes'])} "
                f"+ radix sort scratch {format_bytes(vram['radix_sort_scratch_bytes'])}) "
                f"> {format_bytes(profile.max_vram_bytes)}"
            )
        if payload_over:
            parts.append(
                f"transfer payload {format_bytes(asset.file_bytes)} > {format_bytes(profile.max_payload_bytes)}"
            )
        findings.append(
            Finding(
                rule_id="SG202",
                rule_name="vram-or-payload-budget",
                family="SG2xx",
                severity="high",
                message=f"Memory/payload budget exceeded for `{profile.target}`: " + "; ".join(parts) + ".",
                detail=(
                    f"VRAM={vram['total_vram_bytes']} B (limit {profile.max_vram_bytes} B) | "
                    f"Payload={asset.file_bytes} B (limit {profile.max_payload_bytes} B)"
                ),
                remediation=(
                    "Strip higher-order SH coefficients (e.g. SH-3 -> SH-0/SH-1), prune low-contribution splats, "
                    "and quantize `.ply` to `.spz` (`splatgate estimate-savings` shows exact projected savings)."
                ),
                measured={
                    "total_vram_bytes": vram["total_vram_bytes"],
                    "max_vram_bytes": profile.max_vram_bytes,
                    "payload_bytes": asset.file_bytes,
                    "max_payload_bytes": profile.max_payload_bytes,
                    "vram_breakdown": vram,
                },
            )
        )

    # --- SG203: SH degree bloat ---
    if asset.sh_degree > profile.max_sh_degree:
        sav = compute_asset_savings(asset, strip_sh_degree=profile.max_sh_degree)
        proj = sav["projected"]
        sev = "high" if (asset.sh_degree >= 3 and profile.max_sh_degree <= 1) or (asset.sh_degree - profile.max_sh_degree >= 2) else "medium"
        findings.append(
            Finding(
                rule_id="SG203",
                rule_name="sh-degree-bloat",
                family="SG2xx",
                severity=sev,
                message=(
                    f"SH degree {asset.sh_degree} exceeds `{profile.target}` cap of SH-{profile.max_sh_degree}; "
                    f"stripping SH-{asset.sh_degree} -> SH-{profile.max_sh_degree} saves "
                    f"{proj['vram_saved_human']} GPU VRAM ({proj['vram_saved_pct']}%) and "
                    f"{proj['static_splat_buffer_saved_pct']}% of static splat buffer memory."
                ),
                detail=(
                    f"Current SH rest buffer={format_bytes(vram['sh_rest_buffer_bytes'])}; "
                    f"projected SPZ@SH-{profile.max_sh_degree}={proj['spz_estimated_stripped_sh_human']} "
                    f"(saves {proj['payload_saved_spz_stripped_human']} / {proj['payload_saved_spz_stripped_pct']}% transfer)."
                ),
                remediation=(
                    f"Strip SH coefficients down to degree {profile.max_sh_degree} (or SH-0 for diffuse mobile scenes) "
                    "before packaging for WebGPU."
                ),
                measured={
                    "sh_degree": asset.sh_degree,
                    "max_sh_degree": profile.max_sh_degree,
                    "vram_saved_bytes": proj["vram_saved_bytes"],
                    "vram_saved_pct": proj["vram_saved_pct"],
                    "static_splat_buffer_saved_pct": proj["static_splat_buffer_saved_pct"],
                },
            )
        )

    # --- SG204: Pipeline compression misuse ---
    if asset.format_variant == "ply_ascii" and profile.disallow_ascii_ply:
        sav_spz = compute_asset_savings(asset, strip_sh_degree=min(asset.sh_degree, profile.max_sh_degree))
        findings.append(
            Finding(
                rule_id="SG204",
                rule_name="pipeline-compression-misuse",
                family="SG2xx",
                severity="high",
                message=(
                    f"Raw uncompressed ASCII `.ply` ({format_bytes(asset.file_bytes)}) shipped directly for `{profile.target}`."
                ),
                detail=(
                    "ASCII PLY incurs massive text payload inflation and slow JS/WASM float parsing; "
                    f"quantizing to `.spz` projects ~{sav_spz['projected']['spz_estimated_stripped_sh_human']} "
                    f"({sav_spz['projected']['payload_saved_spz_stripped_pct']}% smaller)."
                ),
                remediation=(
                    "Convert ASCII `.ply` to quantized `.spz` (`KHR_gaussian_splatting_compression_spz`) "
                    "or at minimum binary little-endian `.ply` before WebGPU delivery."
                ),
                measured={
                    "misuse_kind": "ascii_ply",
                    "payload_bytes": asset.file_bytes,
                    "projected_spz_bytes": sav_spz["projected"]["spz_estimated_stripped_sh_bytes"],
                },
            )
        )

    for misuse in asset.pipeline_misuses:
        findings.append(
            Finding(
                rule_id="SG204",
                rule_name="pipeline-compression-misuse",
                family="SG2xx",
                severity="high",
                message=misuse.message,
                detail=f"{misuse.location}: {misuse.detail}",
                remediation=misuse.remediation,
                measured={
                    "misuse_kind": misuse.kind,
                    "location": misuse.location,
                },
            )
        )

    return findings, vram


def audit_asset(
    asset_path: str | Path,
    *,
    target: str = "mobile-webgpu",
    contract_path: str | Path | None = None,
    fail_on: str = "medium",
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    fast: bool = False,
    sample_cap: int = DEFAULT_FAST_SAMPLE_CAP,
) -> dict[str, Any]:
    """Run a complete deterministic 3DGS audit and return a redacted structured report dict."""
    if fail_on not in SEVERITY_RANK:
        raise UnableError("E_INVALID_ARGS", f"Invalid --fail-on value `{fail_on}`; expected high, medium, or low.")
    if fast and sample_cap <= 0:
        raise UnableError("E_INVALID_ARGS", "--sample-cap must be a positive integer.")

    t0 = time.perf_counter()
    profile = load_profile(target=target, contract_path=contract_path)
    asset = parse_asset(
        asset_path,
        profile=profile,
        max_file_bytes=max_file_bytes,
        fast_sample_cap=sample_cap if fast else None,
    )
    findings, vram = evaluate_rules(asset, profile)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    min_rank = SEVERITY_RANK[fail_on]
    blocking = [f for f in findings if SEVERITY_RANK[f.severity] >= min_rank]
    exit_code = 1 if blocking else 0
    status = "fail" if blocking else "pass"

    counts_by_rule: dict[str, int] = {}
    counts_by_severity: dict[str, int] = {"high": 0, "medium": 0, "low": 0}
    for f in findings:
        counts_by_rule[f.rule_id] = counts_by_rule.get(f.rule_id, 0) + 1
        counts_by_severity[f.severity] = counts_by_severity.get(f.severity, 0) + 1

    savings_sh0 = compute_asset_savings(asset, strip_sh_degree=0)["projected"]
    sampled_splats = asset.sampled_splats if asset.sampled_splats > 0 else asset.num_splats

    report: dict[str, Any] = {
        "splatgate_version": __version__,
        "command": "check",
        "status": status,
        "exit_code": exit_code,
        "target": profile.target,
        "contract": format_display_path(contract_path) if contract_path is not None else None,
        "fail_on": fail_on,
        "scan_mode": asset.scan_mode,
        "sampled_splats": sampled_splats,
        "sample_stride": asset.sample_stride,
        "elapsed_ms": elapsed_ms,
        "asset": {
            "path": asset.display_path,
            "container": asset.container,
            "format_variant": asset.format_variant,
            "file_bytes": asset.file_bytes,
            "file_human": format_bytes(asset.file_bytes),
            "decompressed_bytes": asset.decompressed_bytes,
            "num_splats": asset.num_splats,
            "sh_degree": asset.sh_degree,
            "metadata": asset.metadata,
        },
        "vram": {
            **vram,
            "total_vram_human": format_bytes(vram["total_vram_bytes"]),
        },
        "health": asset.health.to_dict(),
        "profile": profile.to_dict(),
        "savings_preview_sh0": {
            "vram_saved_bytes": savings_sh0["vram_saved_bytes"],
            "vram_saved_human": savings_sh0["vram_saved_human"],
            "vram_saved_pct": savings_sh0["vram_saved_pct"],
            "spz_estimated_sh0_bytes": savings_sh0["spz_estimated_stripped_sh_bytes"],
            "spz_estimated_sh0_human": savings_sh0["spz_estimated_stripped_sh_human"],
            "payload_saved_spz_sh0_pct": savings_sh0["payload_saved_spz_stripped_pct"],
        },
        "summary": {
            "finding_count": len(findings),
            "blocking_count": len(blocking),
            "counts_by_rule": dict(sorted(counts_by_rule.items())),
            "counts_by_severity": counts_by_severity,
        },
        "findings": [f.to_dict() for f in findings],
    }
    return redact_data(report, scrub_secret_tokens=True)
