"""Command-line interface for splatgate with strict 3-state exit contract (0 / 1 / 2)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from splatgate import __version__
from splatgate.auditor import audit_asset
from splatgate.contracts import TARGET_PROFILES
from splatgate.errors import SplatgateError, UnableError
from splatgate.reporter import write_report_bundle
from splatgate.safety import DEFAULT_MAX_FILE_BYTES, redact_data, redact_text
from splatgate.vram import estimate_savings_file, format_bytes


class _StrictArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises UnableError so CLI usage errors strictly return exit code 2."""

    def error(self, message: str) -> None:  # type: ignore[override]
        raise UnableError("E_INVALID_ARGS", message)


def _build_parser() -> _StrictArgumentParser:
    parser = _StrictArgumentParser(
        prog="splatgate",
        description=(
            "Don't ship 200MB NaN-exploded Gaussian Splats to mobile WebGPU: audit .ply, .spz, and "
            "KHR_gaussian_splatting glTFs for SH bloat, scale anomalies, and VRAM budgets in 50ms."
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
        choices=(0, 1, 2),
        default=0,
        help="Target SH degree after stripping higher-order SH bands (0, 1, or 2; default: 0).",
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

    lines = [
        (
            f"[{tag}] splatgate check ({report['elapsed_ms']} ms) | "
            f"asset={asset['path']} ({asset['format_variant']}) | target={report['target']} | "
            f"splats={asset['num_splats']:,} | SH-{asset['sh_degree']} | "
            f"payload={asset['file_human']} | VRAM={vram['total_vram_human']} | "
            f"blocking={summary['blocking_count']}/{summary['finding_count']} (fail-on={report['fail_on']})"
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


def _cmd_check(args: argparse.Namespace) -> int:
    report = audit_asset(
        args.asset_path,
        target=args.target,
        contract_path=args.contract,
        fail_on=args.fail_on,
        max_file_bytes=args.max_file_bytes,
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


if __name__ == "__main__":
    raise SystemExit(main())
