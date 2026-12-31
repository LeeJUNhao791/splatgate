"""Command-line interface for splatgate with strict 3-state exit contract (0 / 1 / 2)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from splatgate import __version__
from splatgate.auditor import DEFAULT_FAST_SAMPLE_CAP, audit_asset
from splatgate.contracts import TARGET_PROFILES
from splatgate.errors import SplatgateError, UnableError
from splatgate.hybrid import (
    HYBRID_PROFILES,
    audit_hybrid_budget,
    render_hybrid_html,
    render_hybrid_markdown,
    write_hybrid_report_bundle,
)
from splatgate.packer import pack_ply_to_glb, render_pack_glb_markdown
from splatgate.reporter import write_report_bundle
from splatgate.safety import DEFAULT_MAX_FILE_BYTES, redact_data, redact_text
from splatgate.stream_lod import (
    STREAM_LOD_PROFILES,
    audit_stream_lod,
    render_stream_lod_html,
    render_stream_lod_markdown,
    write_stream_lod_report_bundle,
)
from splatgate.stripper import strip_ply_file
from splatgate.vram import estimate_savings_file, format_bytes


class _StrictArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises UnableError so CLI usage errors strictly return exit code 2."""

    def error(self, message: str) -> None:  # type: ignore[override]
        raise UnableError("E_INVALID_ARGS", message)


def _build_parser() -> _StrictArgumentParser:
    parser = _StrictArgumentParser(
        prog="splatgate",
        description=(
            "Audit .ply, .spz (v1-v3 + v4 header/TOC), and KHR_gaussian_splatting glTFs, strip .ply files, "
            "pack .ply into KHR_gaussian_splatting .glb, enforce joint Splat + PBR hybrid WebGPU budgets, "
            "and gate multi-chunk 3DGS streaming LOD pyramids & WebGPU StorageBuffer limits."
        ),
    )
    parser.add_argument("--version", action="version", version=f"splatgate {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # 1. check
    p_check = sub.add_parser(
        "check",
        help="Audit a .ply, .spz, or KHR_gaussian_splatting .gltf/.glb asset against WebGPU budgets & SG1xx/SG2xx rules.",
    )
    p_check.add_argument("asset_path", help="Path to a .ply, .spz, .glb, or .gltf 3DGS asset.")
    p_check.add_argument(
        "--target",
        choices=tuple(sorted(TARGET_PROFILES.keys())),
        default="mobile-webgpu",
        help="Built-in WebGPU target profile (default: mobile-webgpu).",
    )
    p_check.add_argument(
        "--contract",
        default=None,
        help="Optional JSON contract file overriding profile budgets and geometry thresholds.",
    )
    p_check.add_argument(
        "--out",
        default=None,
        help="Create-only directory for report.json, report.md, zero-script CSP report.html, and budget-card.svg.",
    )
    p_check.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format on stdout (default: text).",
    )
    p_check.add_argument(
        "--fail-on",
        choices=("high", "medium", "low"),
        default="medium",
        help="Minimum severity that causes exit code 1 (default: medium).",
    )
    p_check.add_argument(
        "--fast",
        action="store_true",
        help=(
            f"Deterministic stride sampling (up to {DEFAULT_FAST_SAMPLE_CAP:,} splats) for fast geometry checks "
            "on large .ply/.spz files while preserving exact header/VRAM/payload/SH checks."
        ),
    )
    p_check.add_argument(
        "--sample-cap",
        type=int,
        default=DEFAULT_FAST_SAMPLE_CAP,
        help=f"Maximum sampled splats when --fast is enabled (default: {DEFAULT_FAST_SAMPLE_CAP}).",
    )
    p_check.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help=f"Maximum allowed input file size in bytes (default: {DEFAULT_MAX_FILE_BYTES}).",
    )

    # 2. estimate-savings
    p_est = sub.add_parser(
        "estimate-savings",
        help="Read-only estimator for payload size, GPU VRAM + radix sort scratch, SH stripping, and .spz quantization savings.",
    )
    p_est.add_argument("asset_path", help="Path to a .ply, .spz, .glb, or .gltf 3DGS asset.")
    p_est.add_argument(
        "--strip-sh-degree",
        type=int,
        choices=(0, 1, 2, 3),
        default=0,
        help="Target SH degree after stripping higher-order SH bands (0, 1, 2, or 3; default: 0).",
    )
    p_est.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format on stdout (default: text).",
    )
    p_est.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help=f"Maximum allowed input file size in bytes (default: {DEFAULT_MAX_FILE_BYTES}).",
    )

    # 3. strip
    p_strip = sub.add_parser(
        "strip",
        help="Create-only 3DGS .ply repair & SH stripping tool emitting compact binary little-endian .ply.",
    )
    p_strip.add_argument("input_path", help="Input 3DGS .ply file (ASCII, binary LE, or binary BE).")
    p_strip.add_argument(
        "--out",
        required=True,
        help="Brand-new output .ply file path (strictly refuses overwriting existing files).",
    )
    p_strip.add_argument(
        "--sh-degree",
        type=int,
        choices=(0, 1, 2, 3, 4),
        default=None,
        help="Strip higher-order channel-major SH bands down to this degree (0..4; default: keep current).",
    )
    p_strip.add_argument(
        "--drop-nan",
        action="store_true",
        help="Drop splats containing NaN/Inf in any retained attribute.",
    )
    p_strip.add_argument(
        "--drop-zero-quat",
        action="store_true",
        help="Drop splats whose rotation quaternion norm is <= 1e-6.",
    )
    p_strip.add_argument(
        "--normalize-quats",
        action="store_true",
        help="Normalize non-zero rotation quaternions to unit length (||q|| = 1).",
    )
    p_strip.add_argument(
        "--max-scale-m",
        type=float,
        default=None,
        help="Drop exploded floaters whose max linear scale exp(scale_i) exceeds this threshold in meters.",
    )
    p_strip.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format on stdout (default: text).",
    )
    p_strip.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help=f"Maximum allowed input file size in bytes (default: {DEFAULT_MAX_FILE_BYTES}).",
    )

    # 4. pack-glb
    p_pack = sub.add_parser(
        "pack-glb",
        help="Create-only pure-stdlib packer converting 3DGS .ply into a KHR_gaussian_splatting glTF 2.0 .glb.",
    )
    p_pack.add_argument("input_path", help="Input 3DGS .ply file (ASCII, binary LE, or binary BE).")
    p_pack.add_argument(
        "--out",
        required=True,
        help="Brand-new output .glb file path (strictly refuses overwriting existing files or directories).",
    )
    p_pack.add_argument(
        "--sh-degree",
        type=int,
        choices=(0, 1, 2, 3),
        default=None,
        help="Target KHR_gaussian_splatting SH degree (0..3; default: keep current up to 3).",
    )
    p_pack.add_argument(
        "--drop-nan",
        action="store_true",
        help="Drop splats containing NaN/Inf in any retained attribute.",
    )
    p_pack.add_argument(
        "--drop-zero-quat",
        action="store_true",
        help="Drop splats whose rotation quaternion norm is <= 1e-6.",
    )
    p_pack.add_argument(
        "--normalize-quats",
        action="store_true",
        help="Normalize non-zero rotation quaternions to unit length (||q|| = 1).",
    )
    p_pack.add_argument(
        "--max-scale-m",
        type=float,
        default=None,
        help="Drop exploded floaters whose max linear scale exp(scale_i) exceeds this threshold in meters.",
    )
    p_pack.add_argument(
        "--format",
        choices=("text", "json", "markdown"),
        default="text",
        help="Output format on stdout (default: text).",
    )
    p_pack.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help=f"Maximum allowed input file size in bytes (default: {DEFAULT_MAX_FILE_BYTES}).",
    )

    # 5. hybrid-budget
    p_hyb = sub.add_parser(
        "hybrid-budget",
        help="Read-only joint WebGPU VRAM & physical scale-parity gate for a Gaussian Splat + companion PBR .glb.",
    )
    p_hyb.add_argument("splat_path", help="Path to a .ply, .spz, .glb, or .gltf 3DGS asset.")
    p_hyb.add_argument(
        "--pbr",
        required=True,
        help="Path to companion traditional PBR binary .glb scene/prop.",
    )
    p_hyb.add_argument(
        "--profile",
        choices=tuple(HYBRID_PROFILES.keys()),
        default="mobile-webgpu-128m",
        help="Built-in WebGPU hybrid budget profile (default: mobile-webgpu-128m).",
    )
    p_hyb.add_argument(
        "--max-storage-buffer-mib",
        type=float,
        default=None,
        help="Override WebGPU maxStorageBufferBindingSize cap for splat GPU storage buffer (in MiB).",
    )
    p_hyb.add_argument(
        "--max-total-vram-mib",
        type=float,
        default=None,
        help="Override combined Splat + PBR mesh + PBR texture VRAM budget (in MiB).",
    )
    p_hyb.add_argument(
        "--max-scale-ratio",
        type=float,
        default=None,
        help="Override max allowed physical AABB diagonal ratio between Splat and PBR (default: 25.0).",
    )
    p_hyb.add_argument(
        "--format",
        choices=("text", "json", "markdown", "html"),
        default="text",
        help="Output format on stdout (default: text).",
    )
    p_hyb.add_argument(
        "--out",
        default=None,
        help="Create-only directory for report.json, report.md, zero-script CSP report.html, and hybrid-budget-card.svg.",
    )
    p_hyb.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help=f"Maximum allowed input file size in bytes (default: {DEFAULT_MAX_FILE_BYTES}).",
    )

    # 6. stream-lod
    p_stream = sub.add_parser(
        "stream-lod",
        help=(
            "Read-only multi-chunk 3DGS / KHR_gaussian_splatting streaming LOD pyramid & "
            "concurrent WebGPU StorageBuffer/VRAM gate (SG401-SG403)."
        ),
    )
    p_stream.add_argument(
        "manifest_or_dir",
        help="Path to a streaming LOD JSON manifest (tileset.json / stream-manifest.json) or directory containing one.",
    )
    p_stream.add_argument(
        "--profile",
        choices=tuple(STREAM_LOD_PROFILES.keys()),
        default="mobile-webgpu-128m",
        help="Built-in WebGPU streaming LOD budget profile (default: mobile-webgpu-128m).",
    )
    p_stream.add_argument(
        "--max-storage-buffers",
        type=int,
        default=8,
        help="WebGPU maxStorageBuffersPerShaderStage cap for concurrent active chunks (default: 8).",
    )
    p_stream.add_argument(
        "--buffers-per-chunk",
        type=int,
        default=None,
        help="Override StorageBuffer bindings per active chunk (default: auto 1 for SH-0, 2 for SH>=1, or manifest count).",
    )
    p_stream.add_argument(
        "--max-active-chunks",
        type=int,
        default=None,
        help="Override worst-case simultaneously active leaf chunk count when concurrent_views is not specified.",
    )
    p_stream.add_argument(
        "--max-entry-mb",
        type=float,
        default=None,
        help="Override first-paint entry LOD payload budget in MiB (default: 8.0 mobile / 16.0 desktop).",
    )
    p_stream.add_argument(
        "--max-entry-splats",
        type=int,
        default=None,
        help="Override first-paint entry LOD splat count cap (default: 300,000 mobile / 750,000 desktop).",
    )
    p_stream.add_argument(
        "--vram-budget-mb",
        type=float,
        default=None,
        help="Override concurrent active WebGPU VRAM budget in MiB (default: 128.0 mobile / 256.0 desktop).",
    )
    p_stream.add_argument(
        "--bounds-epsilon",
        type=float,
        default=0.05,
        help="Spatial bounding-volume escape tolerance in meters for SG402 (default: 0.05).",
    )
    p_stream.add_argument(
        "--format",
        choices=("text", "json", "markdown", "html"),
        default="text",
        help="Output format on stdout (default: text).",
    )
    p_stream.add_argument(
        "--out",
        default=None,
        help="Create-only directory for report.json, report.md, zero-script CSP report.html, and stream-lod-card.svg.",
    )
    p_stream.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help=f"Maximum allowed chunk/manifest file size in bytes (default: {DEFAULT_MAX_FILE_BYTES}).",
    )

    return parser


def _print_json(obj: dict[str, Any], stream: Any = None) -> None:
    target = sys.stdout if stream is None else stream
    safe = redact_data(obj, scrub_secret_tokens=True)
    target.write(json.dumps(safe, indent=2, ensure_ascii=False) + "\n")


def _print_check_text(report: dict[str, Any], written_files: dict[str, str] | None) -> None:
    asset = report["asset"]
    vram = report["vram"]
    profile = report["profile"]
    summary = report["summary"]
    tag = "PASS" if report["exit_code"] == 0 else "FAIL"
    scan_label = (
        f" | mode=fast_sampled({report['sampled_splats']:,}/{asset['num_splats']:,}, stride={report['sample_stride']})"
        if report.get("scan_mode") == "fast_sampled"
        else ""
    )

    lines = [
        (
            f"[{tag}] splatgate check ({report['elapsed_ms']} ms) | "
            f"asset={asset['path']} ({asset['format_variant']}) | target={report['target']} | "
            f"splats={asset['num_splats']:,} | SH-{asset['sh_degree']} | "
            f"payload={asset['file_human']} | VRAM={vram['total_vram_human']} | "
            f"blocking={summary['blocking_count']}/{summary['finding_count']} (fail-on={report['fail_on']})"
            f"{scan_label}"
        ),
        (
            f"  [BUDGET] splats {asset['num_splats']:,}/{profile['max_splats']:,} | "
            f"VRAM {vram['total_vram_human']}/{format_bytes(profile['max_vram_bytes'])} "
            f"(base {format_bytes(vram['base_splat_buffer_bytes'])} + SH {format_bytes(vram['sh_rest_buffer_bytes'])} "
            f"+ sort {format_bytes(vram['radix_sort_scratch_bytes'])}) | "
            f"payload {asset['file_human']}/{format_bytes(profile['max_payload_bytes'])}"
        ),
    ]
    for item in report.get("findings", []):
        lines.append(f"  - {item['rule_id']} [{item['severity'].upper()}] ({item['rule_name']}) — {item['message']}")
        lines.append(f"      detail: {item['detail']}")
        lines.append(f"      fix   : {item['remediation']}")
    if written_files:
        lines.append(f"  [REPORT] Create-only reports written: {', '.join(written_files.values())}")
    sys.stdout.write(redact_text("\n".join(lines) + "\n", scrub_secret_tokens=True))


def _print_savings_text(payload: dict[str, Any]) -> None:
    cur = payload["current"]
    proj = payload["projected"]
    v = cur["vram"]
    lines = [
        (
            f"[ESTIMATE] splatgate estimate-savings ({payload['elapsed_ms']} ms) | "
            f"asset={payload['asset']} ({cur['format_variant']})"
        ),
        (
            f"  Current   : {cur['num_splats']:,} splats | SH-{cur['sh_degree']} | "
            f"payload={cur['payload_human']} | total WebGPU VRAM={cur['total_vram_human']}"
        ),
        (
            f"  VRAM Split: base={format_bytes(v['base_splat_buffer_bytes'])} | "
            f"SH-rest={format_bytes(v['sh_rest_buffer_bytes'])} | "
            f"radix-sort scratch={format_bytes(v['radix_sort_scratch_bytes'])}"
        ),
        (
            f"  Strip SH  : SH-{cur['sh_degree']} -> SH-{proj['effective_sh_degree']} | "
            f"VRAM -> {proj['vram_after_sh_strip_human']} "
            f"(saves {proj['vram_saved_human']} / {proj['vram_saved_pct']}% total VRAM, "
            f"{proj['static_splat_buffer_saved_pct']}% static splat GPU buffer)"
        ),
        (
            f"  To .spz   : est. {proj['spz_estimated_stripped_sh_human']} @ SH-{proj['effective_sh_degree']} "
            f"(saves {proj['payload_saved_spz_stripped_human']} / {proj['payload_saved_spz_stripped_pct']}% transfer)"
        ),
    ]
    sys.stdout.write(redact_text("\n".join(lines) + "\n", scrub_secret_tokens=True))


def _print_strip_text(report: dict[str, Any]) -> None:
    inp = report["input"]
    out = report["output"]
    sav = report["savings"]
    act = report["actions"]
    lines = [
        (
            f"[STRIPPED] splatgate strip ({report['elapsed_ms']} ms) | "
            f"{inp['path']} ({inp['format']}) -> {out['path']} ({out['format']})"
        ),
        (
            f"  Splats : {inp['num_splats']:,} -> {out['num_splats']:,} "
            f"(dropped nan={act['dropped_nan']}, zero_quat={act['dropped_zero_quat']}, "
            f"scale={act['dropped_scale']}; normalized_quats={act['normalized_quats']})"
        ),
        (
            f"  SH/Size: SH-{inp['sh_degree']} -> SH-{out['sh_degree']} | "
            f"{inp['human']} -> {out['human']} (saved {sav['bytes_saved_human']} / {sav['pct_saved']}%)"
        ),
    ]
    sys.stdout.write(redact_text("\n".join(lines) + "\n", scrub_secret_tokens=True))


def _print_pack_glb_text(report: dict[str, Any]) -> None:
    inp = report["input"]
    out = report["output"]
    sav = report["savings"]
    act = report["actions"]
    lines = [
        (
            f"[PACKED] splatgate pack-glb ({report['elapsed_ms']} ms) | "
            f"{inp['path']} ({inp['format']}) -> {out['path']} ({out['format']})"
        ),
        (
            f"  Splats : {inp['num_splats']:,} -> {out['num_splats']:,} "
            f"(dropped={act['dropped_total']}: nan={act['dropped_nan']}, zero_quat={act['dropped_zero_quat']}, "
            f"scale={act['dropped_scale']}; normalized_quats={act['normalized_quats']})"
        ),
        (
            f"  SH/Size: SH-{inp['sh_degree']} -> SH-{out['sh_degree']} | "
            f"{inp['human']} -> {out['human']} (saved {sav['bytes_saved_human']} / {sav['pct_saved']}%)"
        ),
        (
            f"  Bounds : AABB min={out['aabb_min']} max={out['aabb_max']} | "
            f"ext={','.join(out['extensions_used'])}"
        ),
    ]
    sys.stdout.write(redact_text("\n".join(lines) + "\n", scrub_secret_tokens=True))


def _print_hybrid_text(report: dict[str, Any], written_files: dict[str, str] | None) -> None:
    sp = report["splat"]
    pbr = report["pbr"]
    v = report["vram"]
    par = report["parity"]
    prof = report["profile"]
    summary = report["summary"]
    tag = "PASS" if report["exit_code"] == 0 else "FAIL"
    ratio_str = f"{par['scale_ratio']:.2f}x" if par["scale_ratio"] is not None else "n/a"
    offset_str = f"{par['center_offset_m']:.2f}m" if par["center_offset_m"] is not None else "n/a"

    lines = [
        (
            f"[{tag}] splatgate hybrid-budget ({report['elapsed_ms']} ms) | "
            f"profile={prof['name']} | splat={sp['path']} ({sp['num_splats']:,} splats, SH-{sp['sh_degree']}) + "
            f"pbr={pbr['path']} ({pbr['total_triangles']:,} tris, {pbr['texture_count']} tex) | "
            f"hits={summary['finding_count']} (exit {report['exit_code']})"
        ),
        (
            f"  [VRAM]   splat_storage={v['splat_storage_human']}/{prof['max_storage_buffer_mib']:.0f} MiB | "
            f"hybrid_total={v['total_hybrid_vram_human']}/{prof['max_total_vram_mib']:.0f} MiB "
            f"(splat {v['splat_storage_human']} + pbr_mesh {v['pbr_mesh_vram_human']} + pbr_tex {v['pbr_texture_vram_human']})"
        ),
        (
            f"  [PARITY] splat_diag={par['splat_diagonal_m']:.2f}m vs pbr_diag={par['pbr_diagonal_m']:.2f}m | "
            f"scale_ratio={ratio_str} (cap {prof['max_scale_ratio']:.1f}x) | center_offset={offset_str}"
        ),
    ]
    for item in report.get("findings", []):
        lines.append(f"  - {item['rule_id']} [{item['severity'].upper()}] ({item['rule_name']}) — {item['message']}")
        lines.append(f"      detail: {item['detail']}")
        lines.append(f"      fix   : {item['remediation']}")
    if written_files:
        lines.append(f"  [REPORT] Create-only reports written: {', '.join(written_files.values())}")
    sys.stdout.write(redact_text("\n".join(lines) + "\n", scrub_secret_tokens=True))


def _print_stream_lod_text(report: dict[str, Any], written_files: dict[str, str] | None) -> None:
    man = report["manifest"]
    ent = report["entry"]
    con = report["concurrent"]
    prof = report["profile"]
    summary = report["summary"]
    tag = "PASS" if report["exit_code"] == 0 else "FAIL"

    lines = [
        (
            f"[{tag}] splatgate stream-lod ({report['elapsed_ms']} ms) | "
            f"profile={prof['name']} | manifest={man['path']} ({man['schema']}, "
            f"{man['tier_count']} tiers, {man['chunk_count']} chunks, {man['total_scene_splats']:,} splats) | "
            f"hits={summary['finding_count']} (exit {report['exit_code']})"
        ),
        (
            f"  [ENTRY]  chunks={ent['chunk_count']} | payload={ent['payload_human']}/{prof['max_entry_mb']:.1f} MiB | "
            f"splats={ent['splats']:,}/{prof['max_entry_splats']:,}"
        ),
        (
            f"  [WEBGPU] view={con['view_name']} ({con['active_chunk_count']} chunks, {con['active_splats']:,} splats) | "
            f"storage_buffers={con['concurrent_storage_buffers']}/{prof['max_storage_buffers']} | "
            f"concurrent_vram={con['total_concurrent_vram_human']}/{prof['vram_budget_mb']:.1f} MiB "
            f"(base {format_bytes(con['base_splat_buffer_bytes'])} + SH {format_bytes(con['sh_rest_buffer_bytes'])} "
            f"+ sort {format_bytes(con['radix_sort_scratch_bytes'])})"
        ),
    ]
    for item in report.get("findings", []):
        lines.append(f"  - {item['rule_id']} [{item['severity'].upper()}] ({item['rule_name']}) — {item['message']}")
        lines.append(f"      detail: {item['detail']}")
        lines.append(f"      fix   : {item['remediation']}")
    if written_files:
        lines.append(f"  [REPORT] Create-only reports written: {', '.join(written_files.values())}")
    sys.stdout.write(redact_text("\n".join(lines) + "\n", scrub_secret_tokens=True))


def _cmd_check(args: argparse.Namespace) -> int:
    report = audit_asset(
        args.asset_path,
        target=args.target,
        contract_path=args.contract,
        fail_on=args.fail_on,
        max_file_bytes=args.max_file_bytes,
        fast=args.fast,
        sample_cap=args.sample_cap,
    )
    written_files: dict[str, str] | None = None
    if args.out is not None:
        written_files = write_report_bundle(report, args.out)
        report["written_reports"] = written_files

    if args.format == "json":
        _print_json(report)
    else:
        _print_check_text(report, written_files)
    return int(report["exit_code"])


def _cmd_estimate_savings(args: argparse.Namespace) -> int:
    payload = estimate_savings_file(
        args.asset_path,
        strip_sh_degree=args.strip_sh_degree,
        max_file_bytes=args.max_file_bytes,
    )
    if args.format == "json":
        _print_json(payload)
    else:
        _print_savings_text(payload)
    return 0


def _cmd_strip(args: argparse.Namespace) -> int:
    report = strip_ply_file(
        args.input_path,
        args.out,
        sh_degree=args.sh_degree,
        drop_nan=args.drop_nan,
        drop_zero_quat=args.drop_zero_quat,
        normalize_quats=args.normalize_quats,
        max_scale_m=args.max_scale_m,
        max_file_bytes=args.max_file_bytes,
    )
    if args.format == "json":
        _print_json(report)
    else:
        _print_strip_text(report)
    return 0


def _cmd_pack_glb(args: argparse.Namespace) -> int:
    report = pack_ply_to_glb(
        args.input_path,
        args.out,
        sh_degree=args.sh_degree,
        drop_nan=args.drop_nan,
        drop_zero_quat=args.drop_zero_quat,
        normalize_quats=args.normalize_quats,
        max_scale_m=args.max_scale_m,
        max_file_bytes=args.max_file_bytes,
    )
    if args.format == "json":
        _print_json(report)
    elif args.format == "markdown":
        sys.stdout.write(render_pack_glb_markdown(report))
    else:
        _print_pack_glb_text(report)
    return 0


def _cmd_hybrid_budget(args: argparse.Namespace) -> int:
    report = audit_hybrid_budget(
        args.splat_path,
        args.pbr,
        profile=args.profile,
        max_storage_buffer_mib=args.max_storage_buffer_mib,
        max_total_vram_mib=args.max_total_vram_mib,
        max_scale_ratio=args.max_scale_ratio,
        max_file_bytes=args.max_file_bytes,
    )
    written_files: dict[str, str] | None = None
    if args.out is not None:
        written_files = write_hybrid_report_bundle(report, args.out)
        report["written_reports"] = written_files

    if args.format == "json":
        _print_json(report)
    elif args.format == "markdown":
        sys.stdout.write(render_hybrid_markdown(report))
    elif args.format == "html":
        sys.stdout.write(render_hybrid_html(report))
    else:
        _print_hybrid_text(report, written_files)
    return int(report["exit_code"])


def _cmd_stream_lod(args: argparse.Namespace) -> int:
    report = audit_stream_lod(
        args.manifest_or_dir,
        profile=args.profile,
        max_storage_buffers=args.max_storage_buffers,
        buffers_per_chunk=args.buffers_per_chunk,
        max_active_chunks=args.max_active_chunks,
        max_entry_mb=args.max_entry_mb,
        max_entry_splats=args.max_entry_splats,
        vram_budget_mb=args.vram_budget_mb,
        bounds_epsilon=args.bounds_epsilon,
        max_file_bytes=args.max_file_bytes,
    )
    written_files: dict[str, str] | None = None
    if args.out is not None:
        written_files = write_stream_lod_report_bundle(report, args.out)
        report["written_reports"] = written_files

    if args.format == "json":
        _print_json(report)
    elif args.format == "markdown":
        sys.stdout.write(render_stream_lod_markdown(report))
    elif args.format == "html":
        sys.stdout.write(render_stream_lod_html(report))
    else:
        _print_stream_lod_text(report, written_files)
    return int(report["exit_code"])


def _wants_json(arg_list: list[str]) -> bool:
    for idx, tok in enumerate(arg_list):
        if tok == "--format=json":
            return True
        if tok == "--format" and idx + 1 < len(arg_list) and arg_list[idx + 1] == "json":
            return True
    return False


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 (pass/ok), 1 (audit fail), or 2 (unable)."""
    arg_list = list(sys.argv[1:] if argv is None else argv)
    want_json = _wants_json(arg_list)
    parser = _build_parser()

    try:
        args = parser.parse_args(arg_list)
        if args.command == "check":
            return _cmd_check(args)
        if args.command == "estimate-savings":
            return _cmd_estimate_savings(args)
        if args.command == "strip":
            return _cmd_strip(args)
        if args.command == "pack-glb":
            return _cmd_pack_glb(args)
        if args.command == "hybrid-budget":
            return _cmd_hybrid_budget(args)
        if args.command == "stream-lod":
            return _cmd_stream_lod(args)
        raise UnableError("E_UNKNOWN_COMMAND", f"Unknown command: {args.command}")
    except SplatgateError as exc:
        err_payload = {
            "status": "unable",
            "exit_code": exc.exit_code,
            "error": {
                "code": exc.code,
                "message": redact_text(exc.message, scrub_secret_tokens=True),
            },
        }
        if want_json:
            _print_json(err_payload, stream=sys.stdout)
        else:
            sys.stderr.write(f"[UNABLE] {exc.code}: {err_payload['error']['message']}\n")
        return exc.exit_code
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        return 0 if code == 0 else 2
