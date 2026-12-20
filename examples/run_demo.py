#!/usr/bin/env python3
"""Offline end-to-end demo for splatgate.

Demonstrates:
  1. `splatgate check examples/broken-splat.ply --target mobile-webgpu --contract examples/custom-contract.json --out <new-dir>`
     catching all 8 deterministic rules (`SG101`-`SG204`) and writing create-only reports
  2. `splatgate check examples/mixed-misuse.glb --target mobile-webgpu`
     catching Draco + KTX2/ETC1S misuse on a mixed PBR + KHR_gaussian_splatting GLB
  3. `splatgate estimate-savings examples/broken-splat.ply --strip-sh-degree 0`
     projecting exact GPU VRAM and `.ply` -> `.spz` transfer savings
  4. `splatgate check examples/clean-splat.spz --target mobile-webgpu`
     passing cleanly (exit 0)

Pass `--write-assets` (requires Pillow locally) to refresh docs/assets/splatgate-demo-*.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from splatgate import __version__
from splatgate.auditor import audit_asset
from splatgate.reporter import write_report_bundle
from splatgate.stripper import strip_ply_file
from splatgate.vram import estimate_savings_file


def _build_svg(
    broken_rep: dict[str, Any],
    mixed_rep: dict[str, Any],
    savings_rep: dict[str, Any],
    clean_rep: dict[str, Any],
) -> str:
    b_hits = broken_rep["summary"]["finding_count"]
    b_ms = broken_rep["elapsed_ms"]
    m_ms = mixed_rep["elapsed_ms"]
    c_ms = clean_rep["elapsed_ms"]
    c_splats = clean_rep["asset"]["num_splats"]
    c_size = clean_rep["asset"]["file_human"]
    c_vram = clean_rep["vram"]["total_vram_human"]
    sav_pct = savings_rep["projected"]["payload_saved_spz_stripped_pct"]
    vram_pct = savings_rep["projected"]["static_splat_buffer_saved_pct"]

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="960" height="440" viewBox="0 0 960 440" role="img" aria-label="splatgate broken PLY and mixed GLB fail vs clean SPZ pass overview">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0b1020"/>
      <stop offset="100%" stop-color="#111933"/>
    </linearGradient>
    <linearGradient id="accentGreen" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#10b981"/>
      <stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <linearGradient id="accentRed" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#ef4444"/>
      <stop offset="100%" stop-color="#f97316"/>
    </linearGradient>
  </defs>

  <rect width="960" height="440" rx="16" fill="url(#bg)"/>
  <rect x="1.5" y="1.5" width="957" height="437" rx="15" fill="none" stroke="#253252" stroke-width="2"/>

  <!-- Header -->
  <text x="36" y="48" fill="#f8fafc" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="24" font-weight="700">splatgate</text>
  <rect x="180" y="27" width="138" height="26" rx="13" fill="#1e293b" stroke="#334155"/>
  <text x="249" y="44" text-anchor="middle" fill="#38bdf8" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="12" font-weight="600">v{__version__}</text>
  <text x="36" y="76" fill="#94a3b8" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="14">Audit .ply, .spz, and KHR_gaussian_splatting glTFs for NaNs, SH bloat, scale anomalies, and WebGPU VRAM budgets</text>

  <!-- Left Panel: Broken PLY + Mixed GLB -->
  <rect x="36" y="102" width="420" height="248" rx="12" fill="#0f172a" stroke="#7f1d1d" stroke-width="1.5"/>
  <rect x="52" y="118" width="234" height="24" rx="6" fill="#450a0a"/>
  <text x="169" y="134" text-anchor="middle" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">BROKEN PLY &amp; MIXED GLB</text>
  <text x="52" y="170" fill="#f87171" font-family="ui-monospace, Consolas, monospace" font-size="22" font-weight="700">FAIL (exit 1)</text>
  <rect x="292" y="146" width="148" height="28" rx="8" fill="#7f1d1d"/>
  <text x="366" y="165" text-anchor="middle" fill="#fee2e2" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">{b_hits} rules (SG101-204)</text>
  <text x="52" y="192" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="12">Audited PLY ({b_ms:.2f} ms) + GLB ({m_ms:.2f} ms) offline</text>

  <rect x="52" y="210" width="388" height="12" rx="6" fill="#1e293b"/>
  <rect x="52" y="210" width="388" height="12" rx="6" fill="url(#accentRed)"/>

  <text x="52" y="248" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="12">SG101-102: NaN/Inf coords &amp; zero/unnormalized quats</text>
  <text x="52" y="272" fill="#fde68a" font-family="ui-monospace, Consolas, monospace" font-size="12">SG103-104: 1808x needle, 90m scale, 1000x mm bounds</text>
  <text x="52" y="296" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="12">SG201-203: Count, VRAM/sort scratch &amp; SH-3 bloat</text>
  <text x="52" y="320" fill="#fde68a" font-family="ui-monospace, Consolas, monospace" font-size="12">SG204: ASCII PLY + Draco/KTX2 on splat primitives</text>

  <!-- Center Arrow -->
  <polygon points="468,214 494,226 468,238" fill="#38bdf8"/>

  <!-- Right Panel: Clean SPZ -->
  <rect x="504" y="102" width="420" height="248" rx="12" fill="#0f172a" stroke="#134e4a" stroke-width="1.5"/>
  <rect x="520" y="118" width="218" height="24" rx="6" fill="#064e3b"/>
  <text x="629" y="134" text-anchor="middle" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">CLEAN WEBGPU SPZ v2</text>
  <text x="520" y="170" fill="#34d399" font-family="ui-monospace, Consolas, monospace" font-size="22" font-weight="700">PASS (exit 0)</text>
  <rect x="772" y="146" width="136" height="28" rx="8" fill="#065f46"/>
  <text x="840" y="165" text-anchor="middle" fill="#ecfdf5" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">0 findings</text>
  <text x="520" y="192" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="12">{c_splats} splats | SH-0 | {c_size} | {c_ms:.2f} ms</text>

  <rect x="520" y="210" width="388" height="12" rx="6" fill="#1e293b"/>
  <rect x="520" y="210" width="388" height="12" rx="6" fill="url(#accentGreen)"/>

  <text x="520" y="248" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="12">Unit quats, 0.02m isotropic scales, origin-centered</text>
  <text x="520" y="272" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="12">Total WebGPU VRAM (incl. radix sort): {c_vram}</text>
  <text x="520" y="296" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="12">SH-3 -&gt; SH-0 + .spz saves {vram_pct:.1f}% splat GPU / {sav_pct:.1f}% wire</text>
  <text x="520" y="320" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="12">Create-only JSON / MD / CSP HTML / budget-card.svg</text>

  <!-- Footer Metrics Strip -->
  <rect x="36" y="370" width="888" height="46" rx="10" fill="#0f172a" stroke="#1e293b"/>
  <text x="56" y="398" fill="#38bdf8" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="600">Python 3.11+ stdlib only</text>
  <text x="242" y="398" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="260" y="398" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">100% offline deterministic</text>
  <text x="462" y="398" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="480" y="398" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">.ply / .spz / KHR_gs glTF</text>
  <text x="688" y="398" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="706" y="398" fill="#34d399" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="600">Exit codes: 0 / 1 / 2</text>
</svg>
"""


def _write_demo_gif(
    gif_path: Path,
    broken_rep: dict[str, Any],
    mixed_rep: dict[str, Any],
    savings_rep: dict[str, Any],
    clean_rep: dict[str, Any],
    strip_rep: dict[str, Any] | None = None,
) -> None:
    """Render a crisp 15-second terminal demo GIF (1000x460, 12 frames = 15,000 ms) using Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1000, 460
    font_candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ]
    bold_candidates = [
        "C:/Windows/Fonts/consolab.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ]

    def load_font(paths: list[str], size: int) -> Any:
        for fp in paths:
            if Path(fp).exists():
                return ImageFont.truetype(fp, size)
        return ImageFont.load_default()

    font = load_font(font_candidates, 15)
    font_bold = load_font(bold_candidates, 15)
    font_title = load_font(bold_candidates, 14)
    font_small = load_font(font_candidates, 13)

    b_ms = broken_rep["elapsed_ms"]
    b_hits = broken_rep["summary"]["finding_count"]
    b_h = broken_rep["health"]
    b_vram = broken_rep["vram"]["total_vram_human"]
    b_pay = broken_rep["asset"]["file_human"]
    b_splats = broken_rep["asset"]["num_splats"]
    b_cap_splats = broken_rep["profile"]["max_splats"]
    m_ms = mixed_rep["elapsed_ms"]
    m_hits = mixed_rep["summary"]["finding_count"]
    s_ms = savings_rep["elapsed_ms"]
    c_ms = clean_rep["elapsed_ms"]
    c_splats = clean_rep["asset"]["num_splats"]
    c_size = clean_rep["asset"]["file_human"]
    c_vram = clean_rep["vram"]["total_vram_human"]
    proj = savings_rep["projected"]
    cur = savings_rep["current"]

    c_bg = "#0b1020"
    c_chrome = "#111933"
    c_border = "#253252"
    c_text = "#e2e8f0"
    c_muted = "#94a3b8"
    c_cyan = "#38bdf8"
    c_green = "#34d399"
    c_red = "#f87171"
    c_amber = "#fbbf24"

    scene1_cmd: list[tuple[str, bool, str]] = [
        (c_cyan, True, "$ splatgate check examples/broken-splat.ply --contract examples/custom-contract.json --out ./rep"),
    ]
    scene1_body: list[tuple[str, bool, str]] = [
        (
            c_red,
            True,
            f"[FAIL] splatgate check ({b_ms:.2f} ms) | ply_ascii | {b_splats} splats | SH-3 | hits={b_hits}/{b_hits} (exit 1)",
        ),
        (
            c_red,
            False,
            f"  - SG101 [HIGH] non-finite-values   : {b_h['nan_inf_total']} NaN/Inf values (opacity=1, position=1)",
        ),
        (
            c_red,
            False,
            f"  - SG102 [HIGH] invalid-quaternion  : zero={b_h['quat_zero_count']}, unnorm={b_h['quat_unnorm_count']} (max |norm-1|={b_h['quat_max_norm_err']:.4f})",
        ),
        (
            c_red,
            False,
            f"  - SG103 [HIGH] scale-anomalies     : exploded={b_h['scale_exploded_count']} ({b_h['scale_max_linear_m']:.2f}m), needle={b_h['scale_aspect_count']} ({b_h['scale_max_aspect_ratio']:.1f}x)",
        ),
        (
            c_amber,
            False,
            f"  - SG104 [MED]  scene-bounds-anomaly: radius {b_h['bounding_radius_m']:.2f}m > 100m, centroid {b_h['centroid_offset_m']:.2f}m",
        ),
        (
            c_red,
            False,
            f"  - SG201 [HIGH] splat-count-budget  : {b_splats} splats > contract cap {b_cap_splats}",
        ),
        (
            c_red,
            False,
            f"  - SG202 [HIGH] vram-or-payload     : VRAM {b_vram} > 48.00 KiB; payload {b_pay} > 16.00 KiB",
        ),
        (
            c_red,
            False,
            f"  - SG203 [HIGH] sh-degree-bloat     : SH-3 > cap SH-1 (SH-3->SH-0 saves {proj['static_splat_buffer_saved_pct']:.1f}% splat GPU)",
        ),
        (c_red, False, f"  - SG204 [HIGH] compression-misuse  : Raw uncompressed ASCII .ply ({b_pay}) shipped for WebGPU"),
        (c_cyan, False, "  [REPORT] Create-only: report.json, report.md, report.html (CSP), budget-card.svg"),
        (c_red, True, "$ echo $?  -> 1  (Blocked broken asset before mobile WebGPU deploy!)"),
    ]

    scene2: list[tuple[str, bool, str]] = [
        (c_cyan, True, "$ splatgate check examples/mixed-misuse.glb --target mobile-webgpu"),
        (
            c_red,
            True,
            f"[FAIL] splatgate check ({m_ms:.2f} ms) | glb_khr_gaussian_splatting | 64 splats | hits={m_hits}/{m_hits} (exit 1)",
        ),
        (c_red, False, "  - SG102 [HIGH] invalid-quaternion : splat[4] norm=2.2000 (tol 0.05)"),
        (c_amber, False, "  - SG203 [MED]  sh-degree-bloat    : SH-2 exceeds mobile-webgpu cap SH-1"),
        (c_red, False, "  - SG204 [HIGH] compression-misuse : KHR_draco_mesh_compression on splat primitive"),
        (c_red, False, "  - SG204 [HIGH] compression-misuse : KTX2/ETC1S texture mapped onto splat SH/cov"),
        (c_muted, False, ""),
        (c_cyan, True, "$ splatgate estimate-savings examples/broken-splat.ply --strip-sh-degree 0"),
        (
            c_amber,
            False,
            f"  [ESTIMATE] ({s_ms:.2f} ms) SH-3 -> SH-0 saves {proj['vram_saved_human']} VRAM "
            f"({proj['static_splat_buffer_saved_pct']:.1f}% splat GPU)",
        ),
        (
            c_green,
            False,
            f"  [TO .SPZ]  {cur['payload_human']} -> est. {proj['spz_estimated_stripped_sh_human']} @ SH-0 "
            f"(saves {proj['payload_saved_spz_stripped_pct']:.1f}% transfer)",
        ),
    ]

    scene3: list[tuple[str, bool, str]] = [
        (c_cyan, True, "$ splatgate check examples/clean-splat.spz --target mobile-webgpu"),
        (
            c_green,
            True,
            f"[PASS] splatgate check ({c_ms:.2f} ms) | spz_v2 | {c_splats} splats | SH-0 | {c_size} | exit 0",
        ),
        (c_text, False, f"  [BUDGET] splats {c_splats}/250,000 | VRAM {c_vram}/64.00 MiB | payload {c_size}/25.00 MiB"),
        (c_text, False, "  - Zero SG1xx NaN/Inf, bad quats, scale explosions, or mm-vs-m bounds"),
    ]
    if strip_rep is not None:
        st_in = strip_rep["input"]
        st_out = strip_rep["output"]
        st_sav = strip_rep["savings"]
        st_act = strip_rep["actions"]
        scene3.extend(
            [
                (c_muted, False, ""),
                (c_cyan, True, "$ splatgate strip broken-splat.ply --out clean.ply --sh-degree 0 \\"),
                (c_cyan, True, "    --drop-nan --drop-zero-quat --normalize-quats --max-scale-m 10"),
                (
                    c_green,
                    True,
                    f"[STRIPPED] ({strip_rep['elapsed_ms']:.2f} ms) {st_in['num_splats']}->{st_out['num_splats']} splats | "
                    f"SH-3->SH-0 | {st_in['human']}->{st_out['human']} (-{st_sav['pct_saved']:.1f}%)",
                ),
                (
                    c_text,
                    False,
                    f"  dropped nan={st_act['dropped_nan']} zero_quat={st_act['dropped_zero_quat']} "
                    f"scale={st_act['dropped_scale']} | normalized_quats={st_act['normalized_quats']}",
                ),
            ]
        )
    scene3.extend(
        [
            (c_muted, False, ""),
            (c_green, True, "$ echo $?  -> 0  (WebGPU-ready asset verified / repaired)"),
            (c_cyan, False, "Synthetic offline fixtures | Pure Python 3.11+ stdlib | 0 deps | Exit 0 / 1 / 2"),
        ]
    )

    # 12 frames totaling exactly 15,000 ms
    frame_specs: list[tuple[str, list[tuple[str, bool, str]], int, float]] = [
        ("1/3 Auditing Broken PLY", scene1_cmd, 700, 0.08),
        ("1/3 Auditing Broken PLY", scene1_cmd + scene1_body[:3], 1000, 0.18),
        ("1/3 Auditing Broken PLY", scene1_cmd + scene1_body[:6], 1100, 0.30),
        ("1/3 Auditing Broken PLY", scene1_cmd + scene1_body[:9], 1200, 0.42),
        ("1/3 Auditing Broken PLY", scene1_cmd + scene1_body, 2500, 0.56),
        ("2/3 Mixed GLB + Savings", scene2[:2], 800, 0.64),
        ("2/3 Mixed GLB + Savings", scene2[:6], 1100, 0.72),
        ("2/3 Mixed GLB + Savings", scene2, 2100, 0.80),
        ("3/3 Verify SPZ & Strip", scene3[:1], 700, 0.86),
        ("3/3 Verify SPZ & Strip", scene3[:4], 900, 0.92),
        ("3/3 Verify SPZ & Strip", scene3[:7], 900, 0.96),
        ("3/3 Verify SPZ & Strip", scene3, 2000, 1.00),
    ]

    frames: list[Image.Image] = []
    durations: list[int] = []

    for stage_label, lines, duration_ms, progress in frame_specs:
        img = Image.new("RGB", (width, height), c_bg)
        draw = ImageDraw.Draw(img)

        draw.rounded_rectangle([(8, 8), (width - 9, height - 9)], radius=14, fill=c_bg, outline=c_border, width=2)
        draw.rounded_rectangle([(10, 10), (width - 11, 48)], radius=12, fill=c_chrome)
        draw.rectangle([(10, 34), (width - 11, 48)], fill=c_chrome)
        draw.line([(10, 48), (width - 11, 48)], fill=c_border, width=1)

        draw.ellipse([(26, 23), (38, 35)], fill="#ef4444")
        draw.ellipse([(46, 23), (58, 35)], fill="#f59e0b")
        draw.ellipse([(66, 23), (78, 35)], fill="#10b981")

        draw.text((96, 21), f"splatgate v{__version__} — 3DGS WebGPU Budget & Health Gate", fill=c_text, font=font_title)
        pill_w = 248
        draw.rounded_rectangle([(width - pill_w - 22, 17), (width - 22, 41)], radius=10, fill="#1e293b", outline="#334155")
        draw.text((width - pill_w - 10, 22), stage_label, fill=c_cyan, font=font_small)

        y = 64
        line_h = 27
        for color, is_bold, text in lines:
            fnt = font_bold if is_bold else font
            draw.text((28, y), text, fill=color, font=fnt)
            y += line_h

        bar_y = height - 28
        draw.rounded_rectangle([(28, bar_y), (width - 28, bar_y + 8)], radius=4, fill="#1e293b")
        fill_w = max(12, int((width - 56) * progress))
        bar_color = c_green if progress >= 0.85 else (c_amber if progress >= 0.60 else c_red)
        draw.rounded_rectangle([(28, bar_y), (28 + fill_w, bar_y + 8)], radius=4, fill=bar_color)

        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=64))
        durations.append(duration_ms)

    gif_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    write_assets = "--write-assets" in args
    custom_assets_dir: Path | None = None
    for idx, tok in enumerate(args):
        if tok == "--assets-dir" and idx + 1 < len(args):
            custom_assets_dir = Path(args[idx + 1])

    broken_ply = ROOT / "examples" / "broken-splat.ply"
    mixed_glb = ROOT / "examples" / "mixed-misuse.glb"
    clean_spz = ROOT / "examples" / "clean-splat.spz"
    contract_json = ROOT / "examples" / "custom-contract.json"

    out_lines: list[str] = []

    def emit(line: str = "") -> None:
        out_lines.append(line)
        print(line)

    emit("=== splatgate offline 3D Gaussian Splatting WebGPU budget & health demo ===\n")

    # 1. Broken PLY against custom contract -> exit 1, triggers all 8 rules SG101-SG204 + create-only reports
    with tempfile.TemporaryDirectory(prefix="splatgate_demo_") as tmp:
        report_dir = Path(tmp) / "splatgate-report"
        broken_rep = audit_asset(broken_ply, target="mobile-webgpu", contract_path=contract_json)
        written = write_report_bundle(broken_rep, report_dir)

        assert broken_rep["exit_code"] == 1, f"Expected broken PLY fail, got {broken_rep}"
        expected_rules = {"SG101", "SG102", "SG103", "SG104", "SG201", "SG202", "SG203", "SG204"}
        triggered = set(broken_rep["summary"]["counts_by_rule"].keys())
        assert expected_rules == triggered, f"Rule mismatch: missing={expected_rules - triggered}"

        emit(
            f"[1/5] check examples/broken-splat.ply --target mobile-webgpu --contract examples/custom-contract.json "
            f"--out <new-dir> ({broken_rep['elapsed_ms']:.2f} ms)"
        )
        emit(
            f"      Result          : FAIL (exit {broken_rep['exit_code']}) | format={broken_rep['asset']['format_variant']} | "
            f"splats={broken_rep['asset']['num_splats']} | SH-{broken_rep['asset']['sh_degree']} | "
            f"payload={broken_rep['asset']['file_human']} | VRAM={broken_rep['vram']['total_vram_human']}"
        )
        emit(f"      Rule counts     : {json.dumps(broken_rep['summary']['counts_by_rule'])}")
        for finding in broken_rep["findings"]:
            emit(f"      - {finding['rule_id']} [{finding['severity'].upper()}] ({finding['rule_name']}) — {finding['message']}")
        emit(
            f"      Reports written : {', '.join(Path(p).name for p in written.values())} "
            "(create-only, zero-script CSP HTML)\n"
        )

    # 2. Mixed PBR + KHR_gaussian_splatting GLB with Draco + KTX2 misuse -> exit 1
    mixed_rep = audit_asset(mixed_glb, target="mobile-webgpu")
    assert mixed_rep["exit_code"] == 1, f"Expected mixed GLB fail, got {mixed_rep}"
    assert {"SG102", "SG203", "SG204"}.issubset(set(mixed_rep["summary"]["counts_by_rule"].keys()))
    emit(f"[2/5] check examples/mixed-misuse.glb --target mobile-webgpu ({mixed_rep['elapsed_ms']:.2f} ms)")
    emit(
        f"      Result          : FAIL (exit {mixed_rep['exit_code']}) | format={mixed_rep['asset']['format_variant']} | "
        f"splat_prims={mixed_rep['asset']['metadata']['gltf_splat_primitives']} | "
        f"pbr_prims={mixed_rep['asset']['metadata']['gltf_pbr_primitives']} | "
        f"rules={json.dumps(mixed_rep['summary']['counts_by_rule'])}"
    )
    for finding in mixed_rep["findings"]:
        emit(f"      - {finding['rule_id']} [{finding['severity'].upper()}] — {finding['message']}")
    emit("")

    # 3. Estimate savings on broken-splat.ply -> exit 0
    savings_rep = estimate_savings_file(broken_ply, strip_sh_degree=0)
    assert savings_rep["exit_code"] == 0 and savings_rep["read_only"] is True
    cur = savings_rep["current"]
    proj = savings_rep["projected"]
    emit(f"[3/5] estimate-savings examples/broken-splat.ply --strip-sh-degree 0 ({savings_rep['elapsed_ms']:.2f} ms)")
    emit(
        f"      Current         : {cur['num_splats']} splats | SH-{cur['sh_degree']} | "
        f"payload={cur['payload_human']} | VRAM={cur['total_vram_human']}"
    )
    emit(
        f"      Strip SH-3->SH-0: saves {proj['vram_saved_human']} total VRAM ({proj['vram_saved_pct']}%) / "
        f"{proj['static_splat_buffer_saved_pct']}% static splat GPU buffer"
    )
    emit(
        f"      Quantize -> .spz: est. {proj['spz_estimated_stripped_sh_human']} @ SH-0 "
        f"(saves {proj['payload_saved_spz_stripped_human']} / {proj['payload_saved_spz_stripped_pct']}% transfer)\n"
    )

    # 4. Clean SPZ v2 -> exit 0
    clean_rep = audit_asset(clean_spz, target="mobile-webgpu")
    assert clean_rep["exit_code"] == 0 and clean_rep["summary"]["finding_count"] == 0
    emit(f"[4/5] check examples/clean-splat.spz --target mobile-webgpu ({clean_rep['elapsed_ms']:.2f} ms)")
    emit(
        f"      Result          : PASS (exit {clean_rep['exit_code']}) | format={clean_rep['asset']['format_variant']} | "
        f"splats={clean_rep['asset']['num_splats']} | SH-{clean_rep['asset']['sh_degree']} | "
        f"payload={clean_rep['asset']['file_human']} | VRAM={clean_rep['vram']['total_vram_human']} | findings=0"
    )

    # 5. Strip & repair broken ASCII PLY -> clean compact binary LE PLY (exit 0)
    with tempfile.TemporaryDirectory(prefix="splatgate_strip_demo_") as tmp_strip:
        stripped_out = Path(tmp_strip) / "clean-stripped.ply"
        strip_rep = strip_ply_file(
            broken_ply,
            stripped_out,
            sh_degree=0,
            drop_nan=True,
            drop_zero_quat=True,
            normalize_quats=True,
            max_scale_m=10.0,
        )
        assert strip_rep["exit_code"] == 0
        st_in = strip_rep["input"]
        st_out = strip_rep["output"]
        st_sav = strip_rep["savings"]
        st_act = strip_rep["actions"]
        emit(
            f"\n[5/5] strip examples/broken-splat.ply --out <new.ply> --sh-degree 0 --drop-nan "
            f"--drop-zero-quat --normalize-quats --max-scale-m 10 ({strip_rep['elapsed_ms']:.2f} ms)"
        )
        emit(
            f"      Result          : STRIPPED (exit 0) | {st_in['num_splats']} -> {st_out['num_splats']} splats | "
            f"SH-{st_in['sh_degree']} -> SH-{st_out['sh_degree']} | {st_in['human']} -> {st_out['human']} "
            f"(saved {st_sav['bytes_saved_human']} / {st_sav['pct_saved']}%)"
        )
        emit(
            f"      Actions         : dropped nan={st_act['dropped_nan']}, zero_quat={st_act['dropped_zero_quat']}, "
            f"scale={st_act['dropped_scale']}; normalized_quats={st_act['normalized_quats']}"
        )

    total_ms = (
        broken_rep["elapsed_ms"]
        + mixed_rep["elapsed_ms"]
        + savings_rep["elapsed_ms"]
        + clean_rep["elapsed_ms"]
        + strip_rep["elapsed_ms"]
    )
    emit(
        f"\nTotal offline pipeline time: {total_ms:.2f} ms "
        "(synthetic offline fixtures, zero network calls, zero third-party runtime deps)"
    )

    if write_assets:
        assets_dir = custom_assets_dir if custom_assets_dir is not None else (ROOT / "docs" / "assets")
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / "splatgate-demo-transcript.txt").write_text(
            "\n".join(out_lines) + "\n", encoding="utf-8", newline="\n"
        )
        (assets_dir / "splatgate-demo.svg").write_text(
            _build_svg(broken_rep, mixed_rep, savings_rep, clean_rep), encoding="utf-8", newline="\n"
        )
        _write_demo_gif(assets_dir / "splatgate-demo.gif", broken_rep, mixed_rep, savings_rep, clean_rep, strip_rep)
        print(f"\n[ASSETS] Refreshed transcript, SVG, and GIF in {assets_dir.as_posix()}/")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
