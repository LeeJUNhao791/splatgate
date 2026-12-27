#!/usr/bin/env python3
"""Offline end-to-end demo for splatgate v0.3.0 (`pack-glb` & `hybrid-budget`).

Demonstrates real offline CLI runs on synthetic bundled fixtures:
  1. `splatgate pack-glb examples/hero-splat-raw.ply --out <new.glb> --sh-degree 0
        --drop-nan --drop-zero-quat --normalize-quats --max-scale-m 10` (exit 0)
  2. `splatgate check <packed.glb> --target mobile-webgpu` round-trip verification (exit 0, 0 findings)
  3. `splatgate hybrid-budget <packed.glb> --pbr examples/prop-1000x.glb --profile mobile-webgpu-128m --out <new-dir>`
        catching SG302 (1000x mm-vs-m scale explosion) + writing create-only reports (exit 1)
  4. `splatgate hybrid-budget examples/mixed-misuse.glb --pbr examples/prop-1000x.glb --max-total-vram-mib 4.0`
        catching all three SG3xx rules (SG301, SG302, SG303) in one shot (exit 1)
  5. `splatgate hybrid-budget <packed.glb> --pbr examples/prop-aligned.glb --profile mobile-webgpu-128m`
        passing cleanly (exit 0)

Runs with pure Python 3.11+ stdlib by default (suitable for CI).
Pass `--write-assets` to refresh `docs/assets/hybrid-pack-demo-*`.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from splatgate import __version__
from splatgate.cli import main as cli_main
from splatgate.safety import redact_text


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli_main(args)
    return rc, out.getvalue(), err.getvalue()


def _sanitize_line(text: str, tmp_dir: Path | None = None) -> str:
    """Dynamically redact runtime host/workspace/temp paths without literal usernames or drive letters."""
    out = text
    if tmp_dir is not None:
        for variant in (str(tmp_dir), tmp_dir.as_posix()):
            if variant:
                out = out.replace(variant, "<tmp>")
    for variant in (str(ROOT), ROOT.as_posix()):
        if variant:
            out = out.replace(variant + "/", "").replace(variant + "\\", "").replace(variant, ".")
    return redact_text(out, scrub_secret_tokens=True)


def _build_svg(
    pack_rep: dict[str, Any],
    check_rep: dict[str, Any],
    fail_1000x: dict[str, Any],
    fail_all3: dict[str, Any],
    pass_aligned: dict[str, Any],
) -> str:
    p_in = pack_rep["input"]
    p_out = pack_rep["output"]
    p_sav = pack_rep["savings"]
    p_act = pack_rep["actions"]
    p_ms = pack_rep["elapsed_ms"]
    c_ms = check_rep["elapsed_ms"]

    f1_par = fail_1000x["parity"]
    f1_v = fail_1000x["vram"]
    f1_ms = fail_1000x["elapsed_ms"]
    f3_rules = ", ".join(sorted(fail_all3["summary"]["counts_by_rule"].keys()))

    ok_par = pass_aligned["parity"]
    ok_v = pass_aligned["vram"]
    ok_ms = pass_aligned["elapsed_ms"]

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="960" height="440" viewBox="0 0 960 440" role="img" aria-label="splatgate v{__version__} pack-glb and hybrid-budget overview">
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
    <linearGradient id="accentBlue" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0284c7"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
  </defs>

  <rect width="960" height="440" rx="16" fill="url(#bg)"/>
  <rect x="1.5" y="1.5" width="957" height="437" rx="15" fill="none" stroke="#253252" stroke-width="2"/>

  <!-- Header -->
  <text x="36" y="48" fill="#f8fafc" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="24" font-weight="700">splatgate</text>
  <rect x="178" y="27" width="268" height="26" rx="13" fill="#1e293b" stroke="#334155"/>
  <text x="312" y="44" text-anchor="middle" fill="#38bdf8" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="12" font-weight="600">v{__version__} pack-glb + hybrid-budget</text>
  <text x="36" y="76" fill="#94a3b8" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="14">Pack .ply into KHR_gaussian_splatting .glb and gate joint Splat + PBR WebGPU VRAM &amp; physical scale parity offline</text>

  <!-- Left Panel: pack-glb + hybrid-budget FAIL -->
  <rect x="36" y="102" width="420" height="248" rx="12" fill="#0f172a" stroke="#7f1d1d" stroke-width="1.5"/>
  <rect x="52" y="118" width="268" height="24" rx="6" fill="#450a0a"/>
  <text x="186" y="134" text-anchor="middle" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">HYBRID SPLAT + 1000x PBR GLB</text>
  <text x="52" y="170" fill="#f87171" font-family="ui-monospace, Consolas, monospace" font-size="22" font-weight="700">FAIL (exit 1)</text>
  <rect x="276" y="146" width="164" height="28" rx="8" fill="#7f1d1d"/>
  <text x="358" y="165" text-anchor="middle" fill="#fee2e2" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">{f3_rules}</text>
  <text x="52" y="192" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="12">hybrid-budget ({f1_ms:.2f} ms) | mobile-webgpu-128m</text>

  <rect x="52" y="210" width="388" height="12" rx="6" fill="#1e293b"/>
  <rect x="52" y="210" width="388" height="12" rx="6" fill="url(#accentRed)"/>

  <text x="52" y="248" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="12">SG301: Storage buffer (128 MiB) &amp; hybrid VRAM cap</text>
  <text x="52" y="272" fill="#fde68a" font-family="ui-monospace, Consolas, monospace" font-size="12">SG302: PBR diag {f1_par['pbr_diagonal_m']:.1f}m vs splat {f1_par['splat_diagonal_m']:.2f}m ({f1_par['scale_ratio']:.0f}x!)</text>
  <text x="52" y="296" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="12">SG303: Missing POSITION min/max bounds on .glb</text>
  <text x="52" y="320" fill="#fde68a" font-family="ui-monospace, Consolas, monospace" font-size="12">PBR PNG 1024x1024 decoded -&gt; {f1_v['pbr_texture_vram_human']} GPU VRAM</text>

  <!-- Center Arrow -->
  <polygon points="468,214 494,226 468,238" fill="#38bdf8"/>

  <!-- Right Panel: pack-glb + Aligned Hybrid PASS -->
  <rect x="504" y="102" width="420" height="248" rx="12" fill="#0f172a" stroke="#134e4a" stroke-width="1.5"/>
  <rect x="520" y="118" width="276" height="24" rx="6" fill="#064e3b"/>
  <text x="658" y="134" text-anchor="middle" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">PACK-GLB + ALIGNED HYBRID</text>
  <text x="520" y="170" fill="#34d399" font-family="ui-monospace, Consolas, monospace" font-size="22" font-weight="700">PASS (exit 0)</text>
  <rect x="772" y="146" width="136" height="28" rx="8" fill="#065f46"/>
  <text x="840" y="165" text-anchor="middle" fill="#ecfdf5" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">0 findings</text>
  <text x="520" y="192" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="12">pack {p_ms:.2f} ms | check {c_ms:.2f} ms | hybrid {ok_ms:.2f} ms</text>

  <rect x="520" y="210" width="388" height="12" rx="6" fill="#1e293b"/>
  <rect x="520" y="210" width="194" height="12" rx="6" fill="url(#accentBlue)"/>
  <rect x="714" y="210" width="194" height="12" rx="6" fill="url(#accentGreen)"/>

  <text x="520" y="248" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="12">pack-glb: {p_in['human']} -&gt; {p_out['human']} (-{p_sav['pct_saved']:.1f}%), SH-{p_in['sh_degree']}-&gt;SH-{p_out['sh_degree']}</text>
  <text x="520" y="272" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="12">Dropped {p_act['dropped_total']} bad splats, {p_act['normalized_quats']} quats unit-norm + AABB</text>
  <text x="520" y="296" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="12">Hybrid VRAM: {ok_v['total_hybrid_vram_human']} / 256 MiB | ratio {ok_par['scale_ratio']:.2f}x</text>
  <text x="520" y="320" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="12">Round-trip check PASS + CSP HTML / hybrid SVG card</text>

  <!-- Footer Metrics Strip -->
  <rect x="36" y="370" width="888" height="46" rx="10" fill="#0f172a" stroke="#1e293b"/>
  <text x="56" y="398" fill="#38bdf8" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="600">Python 3.11+ stdlib only</text>
  <text x="242" y="398" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="260" y="398" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">KHR_gaussian_splatting GLB</text>
  <text x="470" y="398" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="488" y="398" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">SG301-SG303 hybrid gate</text>
  <text x="688" y="398" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="706" y="398" fill="#34d399" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="600">Exit codes: 0 / 1 / 2</text>
</svg>
"""


def _locate_mono_fonts() -> tuple[list[Path], list[Path]]:
    """Dynamically locate system monospace fonts without hardcoding literal drive letters."""
    regular: list[Path] = []
    bold: list[Path] = []
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    if windir:
        fonts_dir = Path(windir) / "Fonts"
        regular.append(fonts_dir / "consola.ttf")
        bold.append(fonts_dir / "consolab.ttf")
    for p in (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
        Path("/System/Library/Fonts/Menlo.ttc"),
    ):
        regular.append(p)
    for p in (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
        Path("/System/Library/Fonts/Menlo.ttc"),
    ):
        bold.append(p)
    return regular, bold


def _write_demo_gif(
    gif_path: Path,
    pack_rep: dict[str, Any],
    check_rep: dict[str, Any],
    fail_1000x: dict[str, Any],
    fail_all3: dict[str, Any],
    pass_aligned: dict[str, Any],
) -> None:
    """Render a crisp 15-second terminal replay GIF (1000x460, 12 frames = 15,000 ms)."""
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1000, 460
    reg_paths, bold_paths = _locate_mono_fonts()

    def load_font(paths: list[Path], size: int) -> Any:
        for fp in paths:
            if fp.exists():
                return ImageFont.truetype(str(fp), size)
        return ImageFont.load_default()

    font = load_font(reg_paths, 15)
    font_bold = load_font(bold_paths, 15)
    font_title = load_font(bold_paths, 14)
    font_small = load_font(reg_paths, 13)

    p_in = pack_rep["input"]
    p_out = pack_rep["output"]
    p_sav = pack_rep["savings"]
    p_act = pack_rep["actions"]
    p_ms = pack_rep["elapsed_ms"]

    c_ms = check_rep["elapsed_ms"]
    c_splats = check_rep["asset"]["num_splats"]
    c_vram = check_rep["vram"]["total_vram_human"]

    f1_v = fail_1000x["vram"]
    f1_par = fail_1000x["parity"]
    f1_ms = fail_1000x["elapsed_ms"]

    f3_v = fail_all3["vram"]
    f3_ms = fail_all3["elapsed_ms"]

    ok_v = pass_aligned["vram"]
    ok_par = pass_aligned["parity"]
    ok_ms = pass_aligned["elapsed_ms"]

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
        (c_cyan, True, "$ splatgate pack-glb examples/hero-splat-raw.ply --out ./hero-sh0.glb \\"),
        (c_cyan, True, "    --sh-degree 0 --drop-nan --drop-zero-quat --normalize-quats --max-scale-m 10"),
    ]
    scene1_body: list[tuple[str, bool, str]] = [
        (
            c_green,
            True,
            f"[PACKED] splatgate pack-glb ({p_ms:.2f} ms) | {p_in['format']} -> glb_khr_gaussian_splatting",
        ),
        (
            c_text,
            False,
            f"  Splats : {p_in['num_splats']} -> {p_out['num_splats']} "
            f"(dropped nan={p_act['dropped_nan']}, zero_quat={p_act['dropped_zero_quat']}, "
            f"scale={p_act['dropped_scale']}; norm_quats={p_act['normalized_quats']})",
        ),
        (
            c_green,
            False,
            f"  SH/Size: SH-{p_in['sh_degree']} -> SH-{p_out['sh_degree']} | "
            f"{p_in['human']} -> {p_out['human']} (saved {p_sav['bytes_saved_human']} / {p_sav['pct_saved']}%)",
        ),
        (
            c_text,
            False,
            f"  Bounds : AABB min={[round(x, 2) for x in p_out['aabb_min']]} max={[round(x, 2) for x in p_out['aabb_max']]} | ext=KHR_gaussian_splatting",
        ),
        (c_muted, False, ""),
        (c_cyan, True, "$ splatgate check ./hero-sh0.glb --target mobile-webgpu"),
        (
            c_green,
            True,
            f"[PASS] splatgate check ({c_ms:.2f} ms) | {c_splats} splats | SH-0 | VRAM={c_vram} | blocking=0/0 (exit 0)",
        ),
        (c_green, False, "  Round-trip glTF 2.0 KHR_gaussian_splatting validation clean!"),
    ]

    scene2: list[tuple[str, bool, str]] = [
        (c_cyan, True, "$ splatgate hybrid-budget ./hero-sh0.glb --pbr examples/prop-1000x.glb --out ./hyb-rep"),
        (
            c_red,
            True,
            f"[FAIL] splatgate hybrid-budget ({f1_ms:.2f} ms) | mobile-webgpu-128m | hits=1 (exit 1)",
        ),
        (
            c_text,
            False,
            f"  [VRAM]   splat={f1_v['splat_storage_human']} + pbr_mesh={f1_v['pbr_mesh_vram_human']} + "
            f"pbr_tex={f1_v['pbr_texture_vram_human']} = {f1_v['total_hybrid_vram_human']} / 256 MiB",
        ),
        (
            c_red,
            False,
            f"  - SG302 [HIGH] hybrid-scale-frame-parity: PBR {f1_par['pbr_diagonal_m']:.1f}m is {f1_par['scale_ratio']:.0f}x larger than splat!",
        ),
        (c_cyan, False, "  [REPORT] Create-only: report.json, report.md, report.html (CSP), hybrid-budget-card.svg"),
        (c_muted, False, ""),
        (c_cyan, True, "$ splatgate hybrid-budget examples/mixed-misuse.glb --pbr examples/prop-1000x.glb --max-total-vram-mib 4"),
        (
            c_red,
            True,
            f"[FAIL] splatgate hybrid-budget ({f3_ms:.2f} ms) | hits=3: SG301 + SG302 + SG303 (exit 1)",
        ),
        (
            c_red,
            False,
            f"  - SG301 [HIGH] hybrid VRAM {f3_v['total_hybrid_vram_human']} exceeds 4.00 MiB cap",
        ),
        (c_amber, False, "  - SG303 [MED]  missing POSITION min/max bounds on .glb splat primitive"),
    ]

    scene3: list[tuple[str, bool, str]] = [
        (c_cyan, True, "$ splatgate hybrid-budget ./hero-sh0.glb --pbr examples/prop-aligned.glb \\"),
        (c_cyan, True, "    --profile mobile-webgpu-128m"),
        (
            c_green,
            True,
            f"[PASS] splatgate hybrid-budget ({ok_ms:.2f} ms) | mobile-webgpu-128m | hits=0 (exit 0)",
        ),
        (
            c_text,
            False,
            f"  [VRAM]   splat_storage={ok_v['splat_storage_human']}/128 MiB | "
            f"hybrid_total={ok_v['total_hybrid_vram_human']}/256 MiB",
        ),
        (
            c_text,
            False,
            f"  [BREAK]  splat={ok_v['splat_storage_human']} + pbr_mesh={ok_v['pbr_mesh_vram_human']} + "
            f"pbr_tex={ok_v['pbr_texture_vram_human']} (512x512 RGBA8+mips)",
        ),
        (
            c_green,
            False,
            f"  [PARITY] splat_diag={ok_par['splat_diagonal_m']:.2f}m vs pbr_diag={ok_par['pbr_diagonal_m']:.2f}m | "
            f"ratio={ok_par['scale_ratio']:.2f}x (cap 25.0x) | offset={ok_par['center_offset_m']:.2f}m",
        ),
        (c_muted, False, ""),
        (c_green, True, "$ echo $?  -> 0  (Packed KHR_gaussian_splatting GLB + aligned PBR verified!)"),
        (c_cyan, False, "Synthetic offline fixtures | Pure Python 3.11+ stdlib | 0 deps | Exit 0 / 1 / 2"),
    ]

    # 12 frames totaling exactly 15,000 ms
    frame_specs: list[tuple[str, list[tuple[str, bool, str]], int, float]] = [
        ("1/3 pack-glb + check", scene1_cmd, 800, 0.08),
        ("1/3 pack-glb + check", scene1_cmd + scene1_body[:3], 1100, 0.18),
        ("1/3 pack-glb + check", scene1_cmd + scene1_body[:6], 1100, 0.28),
        ("1/3 pack-glb + check", scene1_cmd + scene1_body, 2200, 0.42),
        ("2/3 hybrid-budget FAIL", scene2[:2], 800, 0.50),
        ("2/3 hybrid-budget FAIL", scene2[:5], 1300, 0.62),
        ("2/3 hybrid-budget FAIL", scene2[:8], 1200, 0.72),
        ("2/3 hybrid-budget FAIL", scene2, 2000, 0.80),
        ("3/3 hybrid-budget PASS", scene3[:2], 700, 0.86),
        ("3/3 hybrid-budget PASS", scene3[:4], 900, 0.92),
        ("3/3 hybrid-budget PASS", scene3[:6], 900, 0.96),
        ("3/3 hybrid-budget PASS", scene3, 2000, 1.00),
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

        draw.text(
            (96, 21),
            f"splatgate v{__version__} — pack-glb & Hybrid Splat+PBR WebGPU Gate",
            fill=c_text,
            font=font_title,
        )
        pill_w = 248
        draw.rounded_rectangle([(width - pill_w - 22, 17), (width - 22, 41)], radius=10, fill="#1e293b", outline="#334155")
        draw.text((width - pill_w - 10, 22), stage_label, fill=c_cyan, font=font_small)

        y = 64
        line_h = 28
        for color, is_bold, text in lines:
            fnt = font_bold if is_bold else font
            draw.text((28, y), text, fill=color, font=fnt)
            y += line_h

        bar_y = height - 28
        draw.rounded_rectangle([(28, bar_y), (width - 28, bar_y + 8)], radius=4, fill="#1e293b")
        fill_w = max(12, int((width - 56) * progress))
        bar_color = c_green if progress >= 0.85 else (c_red if progress >= 0.48 else c_cyan)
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

    hero_ply = ROOT / "examples" / "hero-splat-raw.ply"
    mixed_glb = ROOT / "examples" / "mixed-misuse.glb"
    prop_1000x = ROOT / "examples" / "prop-1000x.glb"
    prop_aligned = ROOT / "examples" / "prop-aligned.glb"

    out_lines: list[str] = []

    def emit(line: str = "", tmp_dir: Path | None = None) -> None:
        clean = _sanitize_line(line, tmp_dir=tmp_dir)
        out_lines.append(clean)
        print(clean)

    emit(f"=== splatgate v{__version__} offline pack-glb & hybrid-budget demo ===\n")

    with tempfile.TemporaryDirectory(prefix="splatgate_v03_demo_") as tmp:
        tmp_path = Path(tmp)
        packed_glb = tmp_path / "hero-sh0.glb"
        hyb_rep_dir = tmp_path / "hybrid-report"

        # 1. pack-glb: binary LE SH-3 PLY -> clean KHR_gaussian_splatting SH-0 GLB
        rc1, out1, err1 = _run_cli(
            [
                "pack-glb",
                str(hero_ply),
                "--out",
                str(packed_glb),
                "--sh-degree",
                "0",
                "--drop-nan",
                "--drop-zero-quat",
                "--normalize-quats",
                "--max-scale-m",
                "10",
                "--format",
                "json",
            ]
        )
        assert rc1 == 0, f"pack-glb failed ({rc1}): {err1}"
        pack_rep = json.loads(out1)
        p_in = pack_rep["input"]
        p_out = pack_rep["output"]
        p_sav = pack_rep["savings"]
        p_act = pack_rep["actions"]
        emit(
            f"[1/5] pack-glb examples/hero-splat-raw.ply --out <new.glb> --sh-degree 0 "
            f"--drop-nan --drop-zero-quat --normalize-quats --max-scale-m 10 ({pack_rep['elapsed_ms']:.2f} ms)",
            tmp_path,
        )
        emit(
            f"      Result          : PACKED (exit 0) | {p_in['format']} -> {p_out['format']} | "
            f"{p_in['num_splats']} -> {p_out['num_splats']} splats | SH-{p_in['sh_degree']} -> SH-{p_out['sh_degree']}",
            tmp_path,
        )
        emit(
            f"      Size & Actions  : {p_in['human']} -> {p_out['human']} (saved {p_sav['bytes_saved_human']} / {p_sav['pct_saved']}%) | "
            f"dropped nan={p_act['dropped_nan']}, zero_quat={p_act['dropped_zero_quat']}, scale={p_act['dropped_scale']}; "
            f"normalized_quats={p_act['normalized_quats']}",
            tmp_path,
        )
        emit(
            f"      glTF Bounds     : POSITION min={p_out['aabb_min']} max={p_out['aabb_max']} | "
            f"extensionsUsed={p_out['extensions_used']}\n",
            tmp_path,
        )

        # 2. Round-trip check on packed GLB -> exit 0, 0 findings
        rc2, out2, err2 = _run_cli(["check", str(packed_glb), "--target", "mobile-webgpu", "--format", "json"])
        assert rc2 == 0, f"Round-trip check failed ({rc2}): {out2} {err2}"
        check_rep = json.loads(out2)
        assert check_rep["summary"]["finding_count"] == 0, f"Unexpected findings: {check_rep['findings']}"
        emit(f"[2/5] check <packed.glb> --target mobile-webgpu ({check_rep['elapsed_ms']:.2f} ms)", tmp_path)
        emit(
            f"      Result          : PASS (exit 0) | format={check_rep['asset']['format_variant']} | "
            f"splats={check_rep['asset']['num_splats']} | SH-{check_rep['asset']['sh_degree']} | "
            f"VRAM={check_rep['vram']['total_vram_human']} | findings=0\n",
            tmp_path,
        )

        # 3. hybrid-budget FAIL on 1000x mm-vs-m companion PBR GLB + create-only report bundle
        rc3, out3, err3 = _run_cli(
            [
                "hybrid-budget",
                str(packed_glb),
                "--pbr",
                str(prop_1000x),
                "--profile",
                "mobile-webgpu-128m",
                "--out",
                str(hyb_rep_dir),
                "--format",
                "json",
            ]
        )
        assert rc3 == 1, f"Expected exit 1 on prop-1000x.glb, got {rc3}: {err3}"
        fail_1000x = json.loads(out3)
        assert "SG302" in fail_1000x["summary"]["counts_by_rule"], fail_1000x
        for fname in ("report.json", "report.md", "report.html", "hybrid-budget-card.svg"):
            assert (hyb_rep_dir / fname).is_file(), f"Missing hybrid report {fname}"
        f1_v = fail_1000x["vram"]
        f1_par = fail_1000x["parity"]
        emit(
            f"[3/5] hybrid-budget <packed.glb> --pbr examples/prop-1000x.glb --profile mobile-webgpu-128m "
            f"--out <new-dir> ({fail_1000x['elapsed_ms']:.2f} ms)",
            tmp_path,
        )
        emit(
            f"      Result          : FAIL (exit 1) | rules={json.dumps(fail_1000x['summary']['counts_by_rule'])} | "
            f"hybrid_vram={f1_v['total_hybrid_vram_human']} (splat {f1_v['splat_storage_human']} + "
            f"pbr_mesh {f1_v['pbr_mesh_vram_human']} + pbr_tex {f1_v['pbr_texture_vram_human']})",
            tmp_path,
        )
        emit(
            f"      Parity          : splat_diag={f1_par['splat_diagonal_m']:.2f}m vs pbr_diag={f1_par['pbr_diagonal_m']:.2f}m | "
            f"scale_ratio={f1_par['scale_ratio']:.1f}x (cap 25.0x)",
            tmp_path,
        )
        for finding in fail_1000x["findings"]:
            emit(f"      - {finding['rule_id']} [{finding['severity'].upper()}] — {finding['message']}", tmp_path)
        emit(
            "      Reports written : report.json, report.md, report.html, hybrid-budget-card.svg "
            "(create-only, zero-script CSP HTML)\n",
            tmp_path,
        )

        # 4. hybrid-budget FAIL catching SG301 + SG302 + SG303 together
        rc4, out4, err4 = _run_cli(
            [
                "hybrid-budget",
                str(mixed_glb),
                "--pbr",
                str(prop_1000x),
                "--max-total-vram-mib",
                "4.0",
                "--format",
                "json",
            ]
        )
        assert rc4 == 1, f"Expected exit 1 on mixed+prop-1000x, got {rc4}: {err4}"
        fail_all3 = json.loads(out4)
        assert {"SG301", "SG302", "SG303"} == set(fail_all3["summary"]["counts_by_rule"].keys()), fail_all3
        emit(
            f"[4/5] hybrid-budget examples/mixed-misuse.glb --pbr examples/prop-1000x.glb "
            f"--max-total-vram-mib 4.0 ({fail_all3['elapsed_ms']:.2f} ms)",
            tmp_path,
        )
        emit(
            f"      Result          : FAIL (exit 1) | rules={json.dumps(fail_all3['summary']['counts_by_rule'])}",
            tmp_path,
        )
        for finding in fail_all3["findings"]:
            emit(f"      - {finding['rule_id']} [{finding['severity'].upper()}] — {finding['message']}", tmp_path)
        emit("", tmp_path)

        # 5. hybrid-budget PASS on aligned companion PBR GLB -> exit 0
        rc5, out5, err5 = _run_cli(
            [
                "hybrid-budget",
                str(packed_glb),
                "--pbr",
                str(prop_aligned),
                "--profile",
                "mobile-webgpu-128m",
                "--format",
                "json",
            ]
        )
        assert rc5 == 0, f"Expected exit 0 on prop-aligned.glb, got {rc5}: {out5} {err5}"
        pass_aligned = json.loads(out5)
        assert pass_aligned["summary"]["finding_count"] == 0, pass_aligned
        ok_v = pass_aligned["vram"]
        ok_par = pass_aligned["parity"]
        emit(
            f"[5/5] hybrid-budget <packed.glb> --pbr examples/prop-aligned.glb --profile mobile-webgpu-128m "
            f"({pass_aligned['elapsed_ms']:.2f} ms)",
            tmp_path,
        )
        emit(
            f"      Result          : PASS (exit 0) | hybrid_vram={ok_v['total_hybrid_vram_human']}/256 MiB "
            f"(splat {ok_v['splat_storage_human']} + pbr_mesh {ok_v['pbr_mesh_vram_human']} + "
            f"pbr_tex {ok_v['pbr_texture_vram_human']}) | scale_ratio={ok_par['scale_ratio']:.2f}x | findings=0",
            tmp_path,
        )

    total_ms = (
        pack_rep["elapsed_ms"]
        + check_rep["elapsed_ms"]
        + fail_1000x["elapsed_ms"]
        + fail_all3["elapsed_ms"]
        + pass_aligned["elapsed_ms"]
    )
    emit(
        f"\nTotal offline v0.3.0 pipeline time: {total_ms:.2f} ms "
        "(synthetic offline fixtures, zero network calls, zero third-party runtime deps)"
    )

    if write_assets:
        assets_dir = custom_assets_dir if custom_assets_dir is not None else (ROOT / "docs" / "assets")
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / "hybrid-pack-demo-transcript.txt").write_text(
            "\n".join(out_lines) + "\n", encoding="utf-8", newline="\n"
        )
        (assets_dir / "hybrid-pack-demo.svg").write_text(
            _build_svg(pack_rep, check_rep, fail_1000x, fail_all3, pass_aligned),
            encoding="utf-8",
            newline="\n",
        )
        _write_demo_gif(
            assets_dir / "hybrid-pack-demo.gif",
            pack_rep,
            check_rep,
            fail_1000x,
            fail_all3,
            pass_aligned,
        )
        print(f"\n[ASSETS] Refreshed hybrid-pack-demo transcript, SVG, and GIF in {_sanitize_line(assets_dir.as_posix())}/")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
