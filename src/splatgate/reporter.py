"""Create-only report emitters: report.json, report.md, zero-script CSP report.html, and budget-card.svg."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from splatgate.safety import (
    create_output_dir,
    redact_data,
    redact_text,
    write_create_only_file,
)
from splatgate.vram import format_bytes

CSP_POLICY = (
    "default-src 'none'; "
    "style-src 'unsafe-inline'; "
    "script-src 'none'; "
    "img-src 'none'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'none';"
)


def _esc(val: Any) -> str:
    return html.escape(redact_text(str(val), scrub_secret_tokens=True), quote=True)


def render_report_json(report: dict[str, Any]) -> str:
    """Render canonical redacted JSON report."""
    safe = redact_data(report, scrub_secret_tokens=True)
    return json.dumps(safe, indent=2, sort_keys=False, ensure_ascii=False) + "\n"


def render_report_markdown(report: dict[str, Any]) -> str:
    """Render concise, redacted GitHub-flavored Markdown report."""
    safe = redact_data(report, scrub_secret_tokens=True)
    asset = safe["asset"]
    vram = safe["vram"]
    profile = safe["profile"]
    summary = safe["summary"]
    status = str(safe["status"]).upper()

    lines: list[str] = [
        f"# splatgate Audit Report — {status}",
        "",
        f"- **Version**: `splatgate {safe['splatgate_version']}`",
        f"- **Asset**: `{asset['path']}` (`{asset['format_variant']}`)",
        f"- **Target Profile**: `{safe['target']}`"
        + (f" (contract: `{safe['contract']}`)" if safe.get("contract") else ""),
        f"- **Status**: `{safe['status']}` (exit `{safe['exit_code']}`, fail-on `{safe['fail_on']}`)",
        f"- **Elapsed**: `{safe['elapsed_ms']} ms` | **Scan Mode**: `{safe.get('scan_mode', 'full')}`"
        + (
            f" (sampled `{safe.get('sampled_splats', asset['num_splats']):,}` / `{asset['num_splats']:,}`, stride `{safe.get('sample_stride', 1)}`)"
            if safe.get("scan_mode") == "fast_sampled"
            else ""
        ),
        f"- **Splats**: `{asset['num_splats']:,}` / `{profile['max_splats']:,}` | **SH Degree**: `SH-{asset['sh_degree']}` (cap `SH-{profile['max_sh_degree']}`)",
        f"- **Transfer Payload**: `{asset['file_human']}` / `{format_bytes(profile['max_payload_bytes'])}`",
        f"- **Estimated WebGPU VRAM**: `{vram['total_vram_human']}` / `{format_bytes(profile['max_vram_bytes'])}` "
        f"(base `{format_bytes(vram['base_splat_buffer_bytes'])}` + SH `{format_bytes(vram['sh_rest_buffer_bytes'])}` "
        f"+ radix sort `{format_bytes(vram['radix_sort_scratch_bytes'])}`)",
        f"- **Findings (blocking / total)**: `{summary['blocking_count']} / {summary['finding_count']}`",
        "",
    ]

    if summary["counts_by_rule"]:
        lines.extend(
            [
                "## Findings by Rule",
                "",
                "| Rule | Count |",
                "| :--- | :---: |",
            ]
        )
        for rid, cnt in sorted(summary["counts_by_rule"].items()):
            lines.append(f"| `{rid}` | {cnt} |")
        lines.append("")

    findings = safe.get("findings", [])
    if not findings:
        lines.extend(
            [
                "## Findings",
                "",
                "All geometry/numerical health (`SG1xx`) and WebGPU budget/pipeline (`SG2xx`) checks passed.",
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


def render_report_html(report: dict[str, Any]) -> str:
    """Render a zero-script, CSP-hardened standalone HTML audit report."""
    safe = redact_data(report, scrub_secret_tokens=True)
    asset = safe["asset"]
    vram = safe["vram"]
    profile = safe["profile"]
    summary = safe["summary"]
    status = str(safe["status"]).lower()
    is_pass = status == "pass"
    badge_bg = "#065f46" if is_pass else "#7f1d1d"
    badge_fg = "#6ee7b7" if is_pass else "#fca5a5"
    status_label = "PASS (EXIT 0)" if is_pass else "FAIL (EXIT 1)"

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
        else '<section class="finding"><p class="msg">Zero SG1xx numerical anomalies or SG2xx WebGPU budget/pipeline issues detected.</p></section>'
    )

    contract_note = f" &middot; contract={_esc(safe['contract'])}" if safe.get("contract") else ""
    sampled_fmt = f"{int(safe.get('sampled_splats', asset['num_splats'])):,}"
    total_fmt = f"{int(asset['num_splats']):,}"
    scan_note = (
        f" &middot; fast_sampled {_esc(sampled_fmt)}/{_esc(total_fmt)} "
        f"(stride {_esc(safe.get('sample_stride', 1))})"
        if safe.get("scan_mode") == "fast_sampled"
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta http-equiv="Content-Security-Policy" content="{html.escape(CSP_POLICY, quote=False)}">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>splatgate Audit Report — {_esc(status.upper())}</title>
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
        <h1>splatgate WebGPU Budget &amp; Health Gate</h1>
        <div class="mono">splatgate {_esc(safe['splatgate_version'])} &middot; asset={_esc(asset['path'])} ({_esc(asset['format_variant'])}) &middot; target={_esc(safe['target'])}{contract_note}{scan_note} &middot; {_esc(safe['elapsed_ms'])} ms</div>
      </div>
      <div class="badge">{_esc(status_label)}</div>
    </div>
    <div class="grid">
      <div class="card"><div class="label">Splats</div><div class="value">{_esc(f"{asset['num_splats']:,}")}</div><div class="sub">cap {_esc(f"{profile['max_splats']:,}")}</div></div>
      <div class="card"><div class="label">Est. WebGPU VRAM</div><div class="value">{_esc(vram['total_vram_human'])}</div><div class="sub">cap {_esc(format_bytes(profile['max_vram_bytes']))}</div></div>
      <div class="card"><div class="label">Transfer / SH</div><div class="value">{_esc(asset['file_human'])}</div><div class="sub">SH-{_esc(asset['sh_degree'])} (cap SH-{_esc(profile['max_sh_degree'])})</div></div>
      <div class="card"><div class="label">Blocking Hits</div><div class="value">{_esc(summary['blocking_count'])} / {_esc(summary['finding_count'])}</div><div class="sub">exit {_esc(safe['exit_code'])} (fail-on {_esc(safe['fail_on'])})</div></div>
    </div>
    {findings_section}
    <div class="footer">Generated offline by splatgate (zero scripts, CSP-hardened, host paths redacted to &lt;USER_HOME&gt;, secrets scrubbed to &lt;REDACTED_SECRET&gt;).</div>
  </div>
</body>
</html>
"""


def render_budget_card_svg(report: dict[str, Any]) -> str:
    """Render a self-contained, zero-script, redacted WebGPU budget-card.svg."""
    safe = redact_data(report, scrub_secret_tokens=True)
    asset = safe["asset"]
    vram = safe["vram"]
    profile = safe["profile"]
    summary = safe["summary"]
    is_pass = str(safe["status"]).lower() == "pass"

    accent = "#34d399" if is_pass else "#f87171"
    pill_bg = "#065f46" if is_pass else "#7f1d1d"
    pill_fg = "#ecfdf5" if is_pass else "#fee2e2"
    verdict = f"PASS (exit {safe['exit_code']})" if is_pass else f"FAIL (exit {safe['exit_code']})"

    def bar_width(val: float, cap: float, max_w: int = 340) -> tuple[int, str]:
        if cap <= 0:
            return max_w, "#ef4444"
        ratio = val / cap
        w = max(8, min(max_w, int(round(min(ratio, 1.0) * max_w))))
        color = "#ef4444" if ratio > 1.0 else ("#f59e0b" if ratio > 0.8 else "#10b981")
        return w, color

    splat_w, splat_c = bar_width(asset["num_splats"], profile["max_splats"])
    vram_w, vram_c = bar_width(vram["total_vram_bytes"], profile["max_vram_bytes"])
    pay_w, pay_c = bar_width(asset["file_bytes"], profile["max_payload_bytes"])

    rule_summary = (
        ", ".join(f"{k}:{v}" for k, v in sorted(summary["counts_by_rule"].items()))
        if summary["counts_by_rule"]
        else "All SG1xx + SG2xx checks passed"
    )
    if len(rule_summary) > 74:
        rule_summary = rule_summary[:71] + "..."

    asset_label = str(asset["path"])
    if len(asset_label) > 64:
        if asset_label.startswith("<USER_HOME>"):
            asset_label = "<USER_HOME>/..." + asset_label[-49:]
        else:
            asset_label = "..." + asset_label[-61:]

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="760" height="310" viewBox="0 0 760 310" role="img" aria-label="splatgate WebGPU budget card">
  <rect width="760" height="310" rx="14" fill="#0b1020"/>
  <rect x="1.5" y="1.5" width="757" height="307" rx="13" fill="none" stroke="#253252" stroke-width="2"/>

  <text x="28" y="40" fill="#f8fafc" font-family="ui-monospace, Consolas, monospace" font-size="20" font-weight="700">splatgate budget card</text>
  <rect x="576" y="18" width="156" height="30" rx="15" fill="{pill_bg}"/>
  <text x="654" y="38" text-anchor="middle" fill="{pill_fg}" font-family="ui-monospace, Consolas, monospace" font-size="13" font-weight="700">{_esc(verdict)}</text>

  <text x="28" y="66" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="12">Asset: {_esc(asset_label)} ({_esc(asset['format_variant'])}) | Target: {_esc(safe['target'])} | {_esc(safe['elapsed_ms'])} ms</text>

  <!-- Splats Bar -->
  <text x="28" y="106" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="13">Splats</text>
  <rect x="170" y="94" width="340" height="14" rx="7" fill="#1e293b"/>
  <rect x="170" y="94" width="{splat_w}" height="14" rx="7" fill="{splat_c}"/>
  <text x="526" y="106" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">{_esc(f"{asset['num_splats']:,}")} / {_esc(f"{profile['max_splats']:,}")}</text>

  <!-- VRAM Bar -->
  <text x="28" y="144" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="13">Est. VRAM</text>
  <rect x="170" y="132" width="340" height="14" rx="7" fill="#1e293b"/>
  <rect x="170" y="132" width="{vram_w}" height="14" rx="7" fill="{vram_c}"/>
  <text x="526" y="144" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">{_esc(vram['total_vram_human'])} / {_esc(format_bytes(profile['max_vram_bytes']))}</text>

  <!-- Payload Bar -->
  <text x="28" y="182" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="13">Payload</text>
  <rect x="170" y="170" width="340" height="14" rx="7" fill="#1e293b"/>
  <rect x="170" y="170" width="{pay_w}" height="14" rx="7" fill="{pay_c}"/>
  <text x="526" y="182" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">{_esc(asset['file_human'])} / {_esc(format_bytes(profile['max_payload_bytes']))}</text>

  <!-- SH & Rules -->
  <rect x="28" y="206" width="704" height="44" rx="8" fill="#0f172a" stroke="#1e293b"/>
  <text x="42" y="233" fill="{accent}" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="600">SH-{_esc(asset['sh_degree'])} (cap SH-{_esc(profile['max_sh_degree'])}) | Hits ({_esc(summary['blocking_count'])}/{_esc(summary['finding_count'])}): {_esc(rule_summary)}</text>

  <text x="28" y="284" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="11">splatgate v{_esc(safe['splatgate_version'])} | offline static WebGPU budget gate | base+SH+radix-sort VRAM estimate</text>
</svg>
"""


def write_report_bundle(report: dict[str, Any], out_dir: str | Path) -> dict[str, str]:
    """Create a brand-new output directory and emit report.json, report.md, report.html, and budget-card.svg."""
    created = create_output_dir(out_dir)
    json_path = write_create_only_file(created / "report.json", render_report_json(report))
    md_path = write_create_only_file(created / "report.md", render_report_markdown(report))
    html_path = write_create_only_file(created / "report.html", render_report_html(report))
    svg_path = write_create_only_file(created / "budget-card.svg", render_budget_card_svg(report))
    return {
        "report_json": redact_text(json_path.as_posix(), scrub_secret_tokens=True),
        "report_md": redact_text(md_path.as_posix(), scrub_secret_tokens=True),
        "report_html": redact_text(html_path.as_posix(), scrub_secret_tokens=True),
        "budget_card_svg": redact_text(svg_path.as_posix(), scrub_secret_tokens=True),
    }
