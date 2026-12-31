#!/usr/bin/env python3
"""Offline end-to-end demo for splatgate v0.4.0 (`stream-lod` SG401-SG403).

Builds compact synthetic broken vs stream-ready multi-chunk `.ply` / `.spz` /
`KHR_gaussian_splatting` `.glb` + `tileset.json` / `stream-manifest.json` scenes
in a temporary directory and runs real offline `splatgate stream-lod` CLI checks:
  1. Broken 3D Tiles hierarchy (`tileset.json`) -> catches SG401 + SG402 + SG403 (exit 1)
     and writes create-only `report.json`, `report.md`, CSP `report.html`, `stream-lod-card.svg`
  2. Skewed tiered manifest (`stream-manifest.json`) -> catches SG401 fat-tail >50k splat skew (exit 1)
  3. Stream-ready 3-tier `.spz` + `KHR_gaussian_splatting` `.glb` pyramid -> PASS (exit 0)
  4. Bundled `examples/stream-ready-tileset.json` quickstart fixture -> PASS (exit 0)

100% pure Python 3.11+ standard library (including the built-in GIF89a LZW & 8x14
bitmap monospace terminal renderer when `--write-assets` is passed).
"""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from splatgate import __version__
from splatgate.cli import main as cli_main
from splatgate.packer import pack_ply_to_glb
from splatgate.safety import redact_text


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli_main(args)
    return rc, out.getvalue(), err.getvalue()


def _sanitize_line(text: str, tmp_dir: Path | None = None) -> str:
    """Redact runtime host/workspace/temp paths without literal usernames or drive letters."""
    out = text
    if tmp_dir is not None:
        for variant in (str(tmp_dir), tmp_dir.as_posix()):
            if variant:
                out = out.replace(variant, "<tmp>")
    for variant in (str(ROOT), ROOT.as_posix()):
        if variant:
            out = out.replace(variant + "/", "").replace(variant + "\\", "").replace(variant, ".")
    return redact_text(out, scrub_secret_tokens=True)


def _fib_point(
    idx: int,
    total: int,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radius: float = 0.45,
) -> tuple[float, float, float]:
    golden = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - (idx / float(max(total - 1, 1))) * 2.0
    r = math.sqrt(max(0.0, 1.0 - y * y))
    theta = golden * idx
    return (
        center[0] + math.cos(theta) * r * radius,
        center[1] + y * radius,
        center[2] + math.sin(theta) * r * radius,
    )


def _write_binary_ply(
    path: Path,
    count: int,
    *,
    sh_degree: int = 0,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radius: float = 0.45,
) -> None:
    f_rest_n = {0: 0, 1: 9, 2: 24, 3: 45}[sh_degree]
    props = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
    props += [f"f_rest_{i}" for i in range(f_rest_n)]
    props += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    hdr = (
        "\n".join(
            [
                "ply",
                "format binary_little_endian 1.0",
                f"element vertex {count}",
                *[f"property float {p}" for p in props],
                "end_header",
            ]
        )
        + "\n"
    ).encode("ascii")
    row_struct = struct.Struct("<" + "f" * len(props))
    rest = (0.01,) * f_rest_n

    # Fast deterministic row generation even for 52k skew chunk
    if count > 2000 and sh_degree == 0:
        cx, cy, cz = center
        p0 = row_struct.pack(cx - radius * 0.5, cy, cz, 0.4, 0.55, 0.7, 1.5, -3.9, -3.9, -3.9, 1.0, 0.0, 0.0, 0.0)
        p1 = row_struct.pack(cx + radius * 0.5, cy, cz, 0.4, 0.55, 0.7, 1.5, -3.9, -3.9, -3.9, 1.0, 0.0, 0.0, 0.0)
        half = count // 2
        body = p0 * half + p1 * (count - half)
        path.write_bytes(hdr + body)
        return

    buf = bytearray()
    for i in range(count):
        px, py, pz = _fib_point(i, count, center=center, radius=radius)
        row = (px, py, pz, 0.35, 0.55, 0.75) + rest + (1.6, -3.9, -3.9, -3.9, 1.0, 0.0, 0.0, 0.0)
        buf.extend(row_struct.pack(*row))
    path.write_bytes(hdr + bytes(buf))


def _write_spz_v2(
    path: Path,
    count: int,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radius: float = 0.8,
) -> None:
    fractional_bits = 12
    scale_factor = float(1 << fractional_bits)
    header = struct.pack("<IIIBBBB", 0x5053474E, 2, count, 0, fractional_bits, 1, 0)
    pos_buf = bytearray(count * 9)
    for i in range(count):
        px, py, pz = _fib_point(i, count, center=center, radius=radius)
        base = i * 9
        for axis, val in enumerate((px, py, pz)):
            iv = max(-0x800000, min(0x7FFFFF, int(round(val * scale_factor))))
            uv = iv & 0xFFFFFF
            pos_buf[base + axis * 3] = uv & 0xFF
            pos_buf[base + axis * 3 + 1] = (uv >> 8) & 0xFF
            pos_buf[base + axis * 3 + 2] = (uv >> 16) & 0xFF
    alphas = bytes([220] * count)
    colors = bytes([150, 185, 220] * count)
    scales = bytes([98, 98, 98] * count)
    rots = bytes([128, 128, 128] * count)
    raw = header + bytes(pos_buf) + alphas + colors + scales + rots
    path.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))


def _write_packed_glb(
    tmp_dir: Path,
    out_glb: Path,
    count: int,
    *,
    sh_degree: int,
    center: tuple[float, float, float],
    radius: float,
) -> None:
    scratch_ply = tmp_dir / f"_src_{out_glb.stem}.ply"
    _write_binary_ply(scratch_ply, count, sh_degree=sh_degree, center=center, radius=radius)
    pack_ply_to_glb(scratch_ply, out_glb, sh_degree=sh_degree, normalize_quats=True)
    scratch_ply.unlink()


# =============================================================================
# Pure Python Stdlib 5x7 -> 8x14 Bitmap Monospace Font & GIF89a LZW Encoder
# =============================================================================
# Each 5x7 glyph is encoded as 7 5-bit rows packed into a 35-bit integer (row0 << 30 | ... | row6).
_GLYPHS_5X7: dict[str, tuple[int, int, int, int, int, int, int]] = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
    "!": (0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04),
    '"': (0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00),
    "#": (0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00),
    "$": (0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04),
    "%": (0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03),
    "&": (0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D),
    "'": (0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "*": (0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00),
    "+": (0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00),
    ",": (0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08),
    "-": (0x00, 0x00, 0x00, 0x0E, 0x00, 0x00, 0x00),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C),
    "/": (0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    ":": (0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00),
    ";": (0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08),
    "<": (0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02),
    "=": (0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00),
    ">": (0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08),
    "?": (0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04),
    "@": (0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "[": (0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E),
    "\\": (0x10, 0x08, 0x08, 0x04, 0x02, 0x02, 0x01),
    "]": (0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E),
    "^": (0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00),
    "_": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F),
    "`": (0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00),
    "a": (0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F),
    "b": (0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E),
    "c": (0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E),
    "d": (0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F),
    "e": (0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E),
    "f": (0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08),
    "g": (0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E),
    "h": (0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11),
    "i": (0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E),
    "j": (0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C),
    "k": (0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12),
    "l": (0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "m": (0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11),
    "n": (0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11),
    "o": (0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E),
    "p": (0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10),
    "q": (0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01),
    "r": (0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10),
    "s": (0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E),
    "t": (0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06),
    "u": (0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D),
    "v": (0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "w": (0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A),
    "x": (0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11),
    "y": (0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E),
    "z": (0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F),
    "{": (0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02),
    "|": (0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "}": (0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08),
    "~": (0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00),
}

_GIF_PALETTE_16: tuple[tuple[int, int, int], ...] = (
    (0x0B, 0x10, 0x20),  # 0: bg
    (0x11, 0x19, 0x33),  # 1: chrome
    (0x25, 0x32, 0x52),  # 2: border
    (0x1E, 0x29, 0x3B),  # 3: track / pill
    (0x33, 0x41, 0x55),  # 4: pill border
    (0xE2, 0xE8, 0xF0),  # 5: text
    (0x94, 0xA3, 0xB8),  # 6: muted
    (0x38, 0xBD, 0xF8),  # 7: cyan
    (0x34, 0xD3, 0x99),  # 8: green
    (0xF8, 0x71, 0x71),  # 9: red
    (0xFB, 0xBF, 0x24),  # 10: amber
    (0xEF, 0x44, 0x44),  # 11: dot red
    (0xF5, 0x9E, 0x0B),  # 12: dot amber
    (0x10, 0xB9, 0x81),  # 13: dot green
    (0x0F, 0x17, 0x2A),  # 14: inner card
    (0xA8, 0x55, 0xF7),  # 15: purple
)


def _fill_rect(buf: bytearray, w: int, h: int, x0: int, y0: int, x1: int, y1: int, color: int) -> None:
    cx0 = max(0, x0)
    cy0 = max(0, y0)
    cx1 = min(w, x1)
    cy1 = min(h, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    span = bytes([color]) * (cx1 - cx0)
    for y in range(cy0, cy1):
        off = y * w + cx0
        buf[off : off + (cx1 - cx0)] = span


def _stroke_rect(buf: bytearray, w: int, h: int, x0: int, y0: int, x1: int, y1: int, color: int, thick: int = 1) -> None:
    _fill_rect(buf, w, h, x0, y0, x1, y0 + thick, color)
    _fill_rect(buf, w, h, x0, y1 - thick, x1, y1, color)
    _fill_rect(buf, w, h, x0, y0, x0 + thick, y1, color)
    _fill_rect(buf, w, h, x1 - thick, y0, x1, y1, color)


def _fill_circle(buf: bytearray, w: int, h: int, cx: int, cy: int, r: int, color: int) -> None:
    r2 = r * r
    for dy in range(-r, r + 1):
        py = cy + dy
        if 0 <= py < h:
            row_off = py * w
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r2:
                    px = cx + dx
                    if 0 <= px < w:
                        buf[row_off + px] = color


def _draw_text_8x14(
    buf: bytearray,
    w: int,
    h: int,
    x: int,
    y: int,
    text: str,
    color: int,
    *,
    bold: bool = False,
) -> None:
    """Render crisp 8x14 monospace bitmap text (5 cols scaled [2,1,2,1,2] x 7 rows scaled 2x)."""
    col_widths = (2, 1, 2, 1, 2)
    cur_x = x
    for ch in text:
        if cur_x + 8 >= w:
            break
        glyph = _GLYPHS_5X7.get(ch) or _GLYPHS_5X7["?"]
        for r_idx, row_bits in enumerate(glyph):
            if row_bits == 0:
                continue
            py0 = y + r_idx * 2
            if py0 < 0 or py0 + 1 >= h:
                continue
            gx = cur_x
            for bit_idx in range(5):
                cw = col_widths[bit_idx]
                if row_bits & (1 << (4 - bit_idx)):
                    bw = cw + (1 if bold and gx + cw + 1 < w else 0)
                    for py in (py0, py0 + 1):
                        off = py * w + gx
                        for k in range(bw):
                            buf[off + k] = color
                gx += cw
        cur_x += 9


def _lzw_encode_gif(indices: bytes, min_code_size: int = 4) -> bytes:
    """Standard GIF89a variable-length LSB-first LZW encoder using pure Python stdlib."""
    clear_code = 1 << min_code_size
    eoi_code = clear_code + 1

    # Fast table mapping byte-sequences -> code
    table: dict[bytes, int] = {bytes([i]): i for i in range(clear_code)}
    next_code = eoi_code + 1
    code_size = min_code_size + 1

    bit_buf = 0
    bit_cnt = 0
    raw_out = bytearray()

    # Emit initial clear code
    bit_buf |= clear_code << bit_cnt
    bit_cnt += code_size

    if indices:
        w_seq = indices[0:1]
        for b in indices[1:]:
            k_seq = w_seq + bytes([b])
            if k_seq in table:
                w_seq = k_seq
            else:
                code = table[w_seq]
                bit_buf |= code << bit_cnt
                bit_cnt += code_size
                while bit_cnt >= 8:
                    raw_out.append(bit_buf & 0xFF)
                    bit_buf >>= 8
                    bit_cnt -= 8

                if next_code < 4096:
                    table[k_seq] = next_code
                    next_code += 1
                    if next_code > (1 << code_size) and code_size < 12:
                        code_size += 1
                else:
                    bit_buf |= clear_code << bit_cnt
                    bit_cnt += code_size
                    while bit_cnt >= 8:
                        raw_out.append(bit_buf & 0xFF)
                        bit_buf >>= 8
                        bit_cnt -= 8
                    table = {bytes([i]): i for i in range(clear_code)}
                    next_code = eoi_code + 1
                    code_size = min_code_size + 1
                w_seq = bytes([b])

        bit_buf |= table[w_seq] << bit_cnt
        bit_cnt += code_size

    bit_buf |= eoi_code << bit_cnt
    bit_cnt += code_size
    while bit_cnt > 0:
        raw_out.append(bit_buf & 0xFF)
        bit_buf >>= 8
        bit_cnt -= 8

    blocks = bytearray([min_code_size])
    pos = 0
    n = len(raw_out)
    while pos < n:
        chunk = raw_out[pos : pos + 255]
        blocks.append(len(chunk))
        blocks.extend(chunk)
        pos += len(chunk)
    blocks.append(0)
    return bytes(blocks)


def _encode_gif89a(
    width: int,
    height: int,
    palette_16: tuple[tuple[int, int, int], ...],
    frames: list[tuple[bytes, int]],
) -> bytes:
    """Assemble a multi-frame looping GIF89a binary stream with pure Python stdlib."""
    out = bytearray(b"GIF89a")
    # Global color table flag=1, color res=7 (8-bit), sort=0, size=3 (2^(3+1)=16 entries) -> 0xF3
    out.extend(struct.pack("<HHBBB", width, height, 0xF3, 0, 0))
    for r, g, b in palette_16:
        out.extend(bytes((r, g, b)))
    # NETSCAPE2.0 infinite loop application extension
    out.extend(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00")

    for pixels, duration_ms in frames:
        delay_cs = max(1, int(round(duration_ms / 10.0)))
        out.extend(b"\x21\xF9\x04\x00" + struct.pack("<H", delay_cs) + b"\x00\x00")
        out.extend(b"\x2C" + struct.pack("<HHHHB", 0, 0, width, height, 0x00))
        out.extend(_lzw_encode_gif(pixels, min_code_size=4))

    out.append(0x3B)
    return bytes(out)


def _write_demo_gif_stdlib(
    gif_path: Path,
    broken_rep: dict[str, Any],
    skew_rep: dict[str, Any],
    ready_rep: dict[str, Any],
) -> None:
    """Render a 15-second terminal replay GIF (960x440, 12 frames = 15,000 ms) using pure stdlib."""
    width, height = 960, 440

    b_ms = broken_rep["elapsed_ms"]
    b_con = broken_rep["concurrent"]
    b_ent = broken_rep["entry"]

    sk_ms = skew_rep["elapsed_ms"]
    sk_info = skew_rep["findings"][0]["measured"]["skewed_tiers"][0]

    ok_ms = ready_rep["elapsed_ms"]
    ok_man = ready_rep["manifest"]
    ok_ent = ready_rep["entry"]
    ok_con = ready_rep["concurrent"]

    # Color indices into _GIF_PALETTE_16
    C_TEXT = 5
    C_MUTED = 6
    C_CYAN = 7
    C_GREEN = 8
    C_RED = 9
    C_AMBER = 10
    C_PURPLE = 15

    scene1_cmd = [
        (C_CYAN, True, "$ splatgate stream-lod ./broken-city --profile mobile-webgpu-128m \\"),
        (C_CYAN, True, "    --max-entry-mb 0.04 --vram-budget-mb 0.10 --out ./stream-report"),
    ]
    scene1_body = [
        (
            C_RED,
            True,
            f"[FAIL] splatgate stream-lod ({b_ms:.2f} ms) | tileset_3dtiles | 2T/6C | hits=3 (exit 1)",
        ),
        (
            C_RED,
            False,
            f"  - SG401 [HIGH] entry LOD {b_ent['payload_human']} > 0.04 MiB first-paint streaming cap",
        ),
        (
            C_RED,
            False,
            "  - SG402 [HIGH] child 200 < parent 240 splats; geomErr 6.0>=4.0; box escape 0.99m; SH-3",
        ),
        (
            C_RED,
            False,
            f"  - SG403 [HIGH] {b_con['concurrent_storage_buffers']}/8 StorageBuffers across {b_con['active_chunk_count']} active chunks; VRAM {b_con['total_concurrent_vram_human']}",
        ),
        (
            C_CYAN,
            False,
            "  [REPORT] Create-only: report.json, report.md, report.html (CSP), stream-lod-card.svg",
        ),
    ]

    scene2 = [
        (C_CYAN, True, "$ splatgate stream-lod ./skew-tiered/stream-manifest.json"),
        (
            C_RED,
            True,
            f"[FAIL] splatgate stream-lod ({sk_ms:.2f} ms) | tiered_chunks | hits=1: SG401 (exit 1)",
        ),
        (
            C_AMBER,
            False,
            f"  - SG401 [MED]  tier 1 fat-tail skew: `{sk_info['fat_chunk_id']}` has {sk_info['max_chunk_splats']:,} splats",
        ),
        (
            C_TEXT,
            False,
            f"      ({sk_info['splat_skew_ratio']:.1f}x median {int(sk_info['median_chunk_splats'])} splats > 3.0x & > 50,000 frame-pacing floor)",
        ),
        (C_MUTED, False, ""),
        (C_PURPLE, False, "  Supports both 3D Tiles `tileset.json` trees & tiered `stream-manifest.json`"),
        (C_TEXT, False, "  Fails closed (exit 2) on `..` traversal, external URIs, symlinks & E_OUTPUT_EXISTS"),
    ]

    scene3 = [
        (C_CYAN, True, "$ splatgate stream-lod ./ready-city --profile mobile-webgpu-128m"),
        (
            C_GREEN,
            True,
            f"[PASS] splatgate stream-lod ({ok_ms:.2f} ms) | {ok_man['tier_count']} tiers, {ok_man['chunk_count']} chunks, {ok_man['total_scene_splats']:,} splats | exit 0",
        ),
        (
            C_TEXT,
            False,
            f"  [ENTRY]  1 chunk (SH-0 .spz) | payload={ok_ent['payload_human']}/8.0 MiB | splats={ok_ent['splats']}/300,000",
        ),
        (
            C_TEXT,
            False,
            f"  [WEBGPU] view={ok_con['view_name']} ({ok_con['active_chunk_count']} leaf GLBs, {ok_con['active_splats']} splats)",
        ),
        (
            C_GREEN,
            False,
            f"  [LIMITS] StorageBuffers={ok_con['concurrent_storage_buffers']}/8 | Active VRAM={ok_con['total_concurrent_vram_human']}/128.0 MiB",
        ),
        (
            C_TEXT,
            False,
            f"  [SPLIT]  base={ok_con['base_splat_buffer_bytes'] // 1024} KiB + SH={ok_con['sh_rest_buffer_bytes'] // 1024} KiB + radix-sort={ok_con['radix_sort_scratch_bytes'] // 1024} KiB",
        ),
        (C_MUTED, False, ""),
        (C_GREEN, True, "$ echo $?  -> 0  (Multi-chunk 3DGS LOD pyramid & WebGPU StorageBuffers clean!)"),
        (C_CYAN, False, "Pure Python 3.11+ stdlib | 0 deps | SG401-SG403 | Exit codes 0 / 1 / 2"),
    ]

    # 12 frames totaling 15,000 ms
    specs: list[tuple[str, list[tuple[int, bool, str]], int, float]] = [
        ("1/3 Broken 3D Tiles FAIL", scene1_cmd, 800, 0.08),
        ("1/3 Broken 3D Tiles FAIL", scene1_cmd + scene1_body[:2], 1200, 0.20),
        ("1/3 Broken 3D Tiles FAIL", scene1_cmd + scene1_body[:4], 1300, 0.34),
        ("1/3 Broken 3D Tiles FAIL", scene1_cmd + scene1_body, 2200, 0.46),
        ("2/3 Tiered Skew & Guards", scene2[:2], 900, 0.56),
        ("2/3 Tiered Skew & Guards", scene2[:4], 1300, 0.66),
        ("2/3 Tiered Skew & Guards", scene2, 2000, 0.76),
        ("3/3 Stream-Ready PASS", scene3[:1], 700, 0.82),
        ("3/3 Stream-Ready PASS", scene3[:3], 900, 0.88),
        ("3/3 Stream-Ready PASS", scene3[:5], 900, 0.93),
        ("3/3 Stream-Ready PASS", scene3[:7], 800, 0.97),
        ("3/3 Stream-Ready PASS", scene3, 2000, 1.00),
    ]

    rendered_frames: list[tuple[bytes, int]] = []
    for stage_label, lines, duration_ms, progress in specs:
        canvas = bytearray(width * height)  # index 0 = #0b1020
        _stroke_rect(canvas, width, height, 6, 6, width - 6, height - 6, 2, thick=2)
        _fill_rect(canvas, width, height, 8, 8, width - 8, 46, 1)
        _fill_rect(canvas, width, height, 8, 46, width - 8, 47, 2)

        _fill_circle(canvas, width, height, 28, 27, 5, 11)
        _fill_circle(canvas, width, height, 46, 27, 5, 12)
        _fill_circle(canvas, width, height, 64, 27, 5, 13)

        _draw_text_8x14(
            canvas,
            width,
            height,
            86,
            20,
            f"splatgate v{__version__} - Multi-Chunk 3DGS Stream-LOD & WebGPU Gate",
            C_TEXT,
            bold=True,
        )

        pill_x0 = width - 256
        _fill_rect(canvas, width, height, pill_x0, 15, width - 18, 39, 3)
        _stroke_rect(canvas, width, height, pill_x0, 15, width - 18, 39, 4, thick=1)
        _draw_text_8x14(canvas, width, height, pill_x0 + 10, 20, stage_label, C_CYAN)

        y = 64
        for color, is_bold, txt in lines:
            _draw_text_8x14(canvas, width, height, 24, y, txt, color, bold=is_bold)
            y += 28

        bar_y = height - 26
        _fill_rect(canvas, width, height, 24, bar_y, width - 24, bar_y + 8, 3)
        fill_w = max(12, int((width - 48) * progress))
        bar_c = C_GREEN if progress >= 0.80 else (C_AMBER if progress >= 0.52 else C_RED)
        _fill_rect(canvas, width, height, 24, bar_y, 24 + fill_w, bar_y + 8, bar_c)

        rendered_frames.append((bytes(canvas), duration_ms))

    gif_path.parent.mkdir(parents=True, exist_ok=True)
    gif_path.write_bytes(_encode_gif89a(width, height, _GIF_PALETTE_16, rendered_frames))


def _build_svg(
    broken_rep: dict[str, Any],
    skew_rep: dict[str, Any],
    ready_rep: dict[str, Any],
) -> str:
    b_ms = broken_rep["elapsed_ms"]
    b_con = broken_rep["concurrent"]
    b_ent = broken_rep["entry"]
    sk_info = skew_rep["findings"][0]["measured"]["skewed_tiers"][0]

    ok_ms = ready_rep["elapsed_ms"]
    ok_man = ready_rep["manifest"]
    ok_ent = ready_rep["entry"]
    ok_con = ready_rep["concurrent"]

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="960" height="440" viewBox="0 0 960 440" role="img" aria-label="splatgate v{__version__} stream-lod multi-chunk pyramid and WebGPU StorageBuffer gate overview">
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
  <rect x="178" y="27" width="304" height="26" rx="13" fill="#1e293b" stroke="#334155"/>
  <text x="330" y="44" text-anchor="middle" fill="#38bdf8" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="12" font-weight="600">v{__version__} stream-lod (SG401-SG403)</text>
  <text x="36" y="76" fill="#94a3b8" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="14">Gate multi-chunk 3DGS / KHR_gaussian_splatting LOD pyramids, spatial bounds &amp; concurrent WebGPU StorageBuffers offline</text>

  <!-- Left Panel: Broken Multi-Chunk Tileset FAIL -->
  <rect x="36" y="102" width="420" height="248" rx="12" fill="#0f172a" stroke="#7f1d1d" stroke-width="1.5"/>
  <rect x="52" y="118" width="276" height="24" rx="6" fill="#450a0a"/>
  <text x="190" y="134" text-anchor="middle" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">BROKEN MULTI-CHUNK LOD TILESET</text>
  <text x="52" y="170" fill="#f87171" font-family="ui-monospace, Consolas, monospace" font-size="22" font-weight="700">FAIL (exit 1)</text>
  <rect x="272" y="146" width="168" height="28" rx="8" fill="#7f1d1d"/>
  <text x="356" y="165" text-anchor="middle" fill="#fee2e2" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">SG401, SG402, SG403</text>
  <text x="52" y="192" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="12">stream-lod ({b_ms:.2f} ms) | mobile-webgpu-128m</text>

  <rect x="52" y="210" width="388" height="12" rx="6" fill="#1e293b"/>
  <rect x="52" y="210" width="388" height="12" rx="6" fill="url(#accentRed)"/>

  <text x="52" y="246" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="12">SG401: Entry {b_ent['payload_human']} bloat + {sk_info['max_chunk_splats']:,}-pt ({sk_info['splat_skew_ratio']:.0f}x) skew</text>
  <text x="52" y="270" fill="#fde68a" font-family="ui-monospace, Consolas, monospace" font-size="12">SG402: Child 200 &lt; parent 240 pts &amp; geomErr 6.0 &gt;= 4.0</text>
  <text x="52" y="294" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="12">SG402: AABB escapes box by 0.99m + coarse SH-3 waste</text>
  <text x="52" y="318" fill="#fde68a" font-family="ui-monospace, Consolas, monospace" font-size="12">SG403: {b_con['concurrent_storage_buffers']}/8 stage StorageBuffers &amp; VRAM overrun</text>

  <!-- Center Arrow -->
  <polygon points="468,214 494,226 468,238" fill="#38bdf8"/>

  <!-- Right Panel: Stream-Ready 3-Tier Pyramid PASS -->
  <rect x="504" y="102" width="420" height="248" rx="12" fill="#0f172a" stroke="#134e4a" stroke-width="1.5"/>
  <rect x="520" y="118" width="286" height="24" rx="6" fill="#064e3b"/>
  <text x="663" y="134" text-anchor="middle" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">STREAM-READY 3-TIER LOD PYRAMID</text>
  <text x="520" y="170" fill="#34d399" font-family="ui-monospace, Consolas, monospace" font-size="22" font-weight="700">PASS (exit 0)</text>
  <rect x="772" y="146" width="136" height="28" rx="8" fill="#065f46"/>
  <text x="840" y="165" text-anchor="middle" fill="#ecfdf5" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">0 findings</text>
  <text x="520" y="192" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="12">{ok_man['tier_count']} tiers ({ok_man['chunk_count']} chunks, {ok_man['total_scene_splats']:,} pts) | {ok_ms:.2f} ms</text>

  <rect x="520" y="210" width="388" height="12" rx="6" fill="#1e293b"/>
  <rect x="520" y="210" width="194" height="12" rx="6" fill="url(#accentBlue)"/>
  <rect x="714" y="210" width="194" height="12" rx="6" fill="url(#accentGreen)"/>

  <text x="520" y="246" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="12">Entry L0 (.spz SH-0): {ok_ent['payload_human']} / 8.0 MiB ({ok_ent['splats']} pts)</text>
  <text x="520" y="270" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="12">Pyramid: L0 128 -&gt; L1 320 -&gt; L2 800 pts (SH-0 -&gt; SH-1)</text>
  <text x="520" y="294" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="12">WebGPU Stage: {ok_con['concurrent_storage_buffers']}/8 StorageBuffers | {ok_con['total_concurrent_vram_human']} / 128 MiB</text>
  <text x="520" y="318" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="12">Create-only JSON / MD / CSP HTML / stream-lod-card.svg</text>

  <!-- Footer Metrics Strip -->
  <rect x="36" y="370" width="888" height="46" rx="10" fill="#0f172a" stroke="#1e293b"/>
  <text x="56" y="398" fill="#38bdf8" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="600">Python 3.11+ stdlib only</text>
  <text x="242" y="398" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="258" y="398" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">3D Tiles &amp; Tiered Manifests</text>
  <text x="480" y="398" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="498" y="398" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">SG401-SG403 WebGPU gate</text>
  <text x="692" y="398" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="708" y="398" fill="#34d399" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="600">Exit codes: 0 / 1 / 2</text>
</svg>
"""


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    write_assets = "--write-assets" in args
    custom_assets_dir: Path | None = None
    for idx, tok in enumerate(args):
        if tok == "--assets-dir" and idx + 1 < len(args):
            custom_assets_dir = Path(args[idx + 1])

    out_lines: list[str] = []

    def emit(line: str = "", tmp_dir: Path | None = None) -> None:
        clean = _sanitize_line(line, tmp_dir=tmp_dir)
        out_lines.append(clean)
        print(clean)

    emit(f"=== splatgate v{__version__} offline multi-chunk stream-lod & WebGPU StorageBuffer demo ===\n")

    with tempfile.TemporaryDirectory(prefix="splatgate_v04_demo_") as tmp:
        tmp_path = Path(tmp)

        # ---------------------------------------------------------------------
        # 1. Build & audit Broken 3D Tiles Pyramid (triggers SG401, SG402, SG403)
        # ---------------------------------------------------------------------
        broken_dir = tmp_path / "broken-city"
        broken_dir.mkdir()
        _write_binary_ply(broken_dir / "lod0_entry_sh3.ply", 240, sh_degree=3, center=(0.0, 0.0, 0.0), radius=1.5)
        for q_idx in range(5):
            _write_packed_glb(
                tmp_path,
                broken_dir / f"lod1_leaf_{q_idx}.glb",
                40,
                sh_degree=2,
                center=(0.1 * q_idx, 0.0, 0.0),
                radius=0.35,
            )

        broken_tileset = {
            "asset": {"version": "1.1"},
            "geometricError": 12.0,
            "root": {
                "id": "lod0_entry",
                "geometricError": 4.0,
                "boundingVolume": {"box": [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5]},
                "content": {"uri": "lod0_entry_sh3.ply"},
                "children": [
                    {
                        "id": f"lod1_leaf_{q_idx}",
                        "geometricError": 6.0 if q_idx == 0 else 1.0,
                        "boundingVolume": {"box": [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5]},
                        "content": {"uri": f"lod1_leaf_{q_idx}.glb"},
                    }
                    for q_idx in range(5)
                ],
            },
        }
        (broken_dir / "tileset.json").write_text(json.dumps(broken_tileset, indent=2) + "\n", encoding="utf-8")

        broken_rep_dir = tmp_path / "stream-lod-report"
        rc1, out1, err1 = _run_cli(
            [
                "stream-lod",
                str(broken_dir),
                "--profile",
                "mobile-webgpu-128m",
                "--max-entry-mb",
                "0.04",
                "--vram-budget-mb",
                "0.10",
                "--out",
                str(broken_rep_dir),
                "--format",
                "json",
            ]
        )
        assert rc1 == 1, f"Expected exit 1 on broken-city, got {rc1}: {out1} {err1}"
        broken_rep = json.loads(out1)
        assert {"SG401", "SG402", "SG403"} == set(broken_rep["summary"]["counts_by_rule"].keys()), broken_rep
        for fname in ("report.json", "report.md", "report.html", "stream-lod-card.svg"):
            assert (broken_rep_dir / fname).is_file(), f"Missing report artifact {fname}"

        emit(
            f"[1/4] stream-lod <tmp>/broken-city --profile mobile-webgpu-128m --max-entry-mb 0.04 "
            f"--vram-budget-mb 0.10 --out <new-dir> ({broken_rep['elapsed_ms']:.2f} ms)",
            tmp_path,
        )
        emit(
            f"      Result          : FAIL (exit 1) | schema={broken_rep['manifest']['schema']} | "
            f"rules={json.dumps(broken_rep['summary']['counts_by_rule'])}",
            tmp_path,
        )
        for finding in broken_rep["findings"]:
            emit(f"      - {finding['rule_id']} [{finding['severity'].upper()}] — {finding['message']}", tmp_path)
        emit(
            "      Reports written : report.json, report.md, report.html, stream-lod-card.svg "
            "(create-only, zero-script CSP HTML)\n",
            tmp_path,
        )

        # ---------------------------------------------------------------------
        # 2. Build & audit Skewed Tiered Manifest (triggers SG401 >50k fat-tail skew)
        # ---------------------------------------------------------------------
        skew_dir = tmp_path / "skew-tiered"
        skew_dir.mkdir()
        _write_spz_v2(skew_dir / "lod0_coarse.spz", 200, radius=0.8)
        for i in range(3):
            _write_binary_ply(skew_dir / f"lod1_balanced_{i}.ply", 400, sh_degree=0, radius=0.5)
        _write_binary_ply(skew_dir / "lod1_fattail.ply", 52_000, sh_degree=0, radius=0.5)

        skew_manifest = {
            "levels": [
                {
                    "lod": 0,
                    "geometric_error": 8.0,
                    "chunks": [{"id": "lod0_coarse", "uri": "lod0_coarse.spz"}],
                },
                {
                    "lod": 1,
                    "geometric_error": 1.0,
                    "chunks": [
                        {"id": "lod1_b0", "uri": "lod1_balanced_0.ply", "frustum_group": "north"},
                        {"id": "lod1_b1", "uri": "lod1_balanced_1.ply", "frustum_group": "north"},
                        {"id": "lod1_b2", "uri": "lod1_balanced_2.ply", "frustum_group": "south"},
                        {"id": "lod1_fat_center", "uri": "lod1_fattail.ply", "frustum_group": "south"},
                    ],
                },
            ]
        }
        (skew_dir / "stream-manifest.json").write_text(json.dumps(skew_manifest, indent=2) + "\n", encoding="utf-8")

        rc2, out2, err2 = _run_cli(["stream-lod", str(skew_dir), "--profile", "mobile-webgpu-128m", "--format", "json"])
        assert rc2 == 1, f"Expected exit 1 on skew-tiered, got {rc2}: {out2} {err2}"
        skew_rep = json.loads(out2)
        assert list(skew_rep["summary"]["counts_by_rule"].keys()) == ["SG401"], skew_rep
        emit(f"[2/4] stream-lod <tmp>/skew-tiered --profile mobile-webgpu-128m ({skew_rep['elapsed_ms']:.2f} ms)", tmp_path)
        emit(
            f"      Result          : FAIL (exit 1) | schema={skew_rep['manifest']['schema']} | "
            f"rules={json.dumps(skew_rep['summary']['counts_by_rule'])}",
            tmp_path,
        )
        for finding in skew_rep["findings"]:
            emit(f"      - {finding['rule_id']} [{finding['severity'].upper()}] — {finding['message']}", tmp_path)
        emit("", tmp_path)

        # ---------------------------------------------------------------------
        # 3. Build & audit Stream-Ready 3-Tier Pyramid (.spz + KHR_gaussian_splatting .glb)
        # ---------------------------------------------------------------------
        ready_dir = tmp_path / "ready-city"
        ready_dir.mkdir()
        _write_spz_v2(ready_dir / "lod0_root.spz", 128, center=(0.0, 0.0, 0.0), radius=1.2)
        _write_packed_glb(tmp_path, ready_dir / "lod1_west.glb", 160, sh_degree=0, center=(-0.6, 0.0, 0.0), radius=0.6)
        _write_packed_glb(tmp_path, ready_dir / "lod1_east.glb", 160, sh_degree=0, center=(0.6, 0.0, 0.0), radius=0.6)
        quad_centers = [(-0.6, 0.0, -0.6), (0.6, 0.0, -0.6), (-0.6, 0.0, 0.6), (0.6, 0.0, 0.6)]
        for q_idx, q_center in enumerate(quad_centers):
            _write_packed_glb(
                tmp_path,
                ready_dir / f"lod2_q{q_idx}.glb",
                200,
                sh_degree=1,
                center=q_center,
                radius=0.45,
            )

        ready_tileset = {
            "asset": {"version": "1.1"},
            "geometricError": 16.0,
            "root": {
                "id": "lod0_root",
                "geometricError": 8.0,
                "boundingVolume": {"sphere": [0.0, 0.0, 0.0, 2.0]},
                "content": {"uri": "lod0_root.spz"},
                "children": [
                    {
                        "id": "lod1_west",
                        "geometricError": 2.5,
                        "boundingVolume": {"box": [-0.6, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 1.2]},
                        "content": {"uri": "lod1_west.glb"},
                        "children": [
                            {
                                "id": "lod2_nw",
                                "geometricError": 0.0,
                                "boundingVolume": {"box": [-0.6, 0.0, -0.6, 0.55, 0.0, 0.0, 0.0, 0.55, 0.0, 0.0, 0.0, 0.55]},
                                "content": {"uri": "lod2_q0.glb"},
                            },
                            {
                                "id": "lod2_sw",
                                "geometricError": 0.0,
                                "boundingVolume": {"box": [-0.6, 0.0, 0.6, 0.55, 0.0, 0.0, 0.0, 0.55, 0.0, 0.0, 0.0, 0.55]},
                                "content": {"uri": "lod2_q2.glb"},
                            },
                        ],
                    },
                    {
                        "id": "lod1_east",
                        "geometricError": 2.5,
                        "boundingVolume": {"box": [0.6, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 1.2]},
                        "content": {"uri": "lod1_east.glb"},
                        "children": [
                            {
                                "id": "lod2_ne",
                                "geometricError": 0.0,
                                "boundingVolume": {"box": [0.6, 0.0, -0.6, 0.55, 0.0, 0.0, 0.0, 0.55, 0.0, 0.0, 0.0, 0.55]},
                                "content": {"uri": "lod2_q1.glb"},
                            },
                            {
                                "id": "lod2_se",
                                "geometricError": 0.0,
                                "boundingVolume": {"box": [0.6, 0.0, 0.6, 0.55, 0.0, 0.0, 0.0, 0.55, 0.0, 0.0, 0.0, 0.55]},
                                "content": {"uri": "lod2_q3.glb"},
                            },
                        ],
                    },
                ],
            },
        }
        (ready_dir / "tileset.json").write_text(json.dumps(ready_tileset, indent=2) + "\n", encoding="utf-8")

        rc3, out3, err3 = _run_cli(["stream-lod", str(ready_dir), "--profile", "mobile-webgpu-128m", "--format", "json"])
        assert rc3 == 0, f"Expected exit 0 on ready-city, got {rc3}: {out3} {err3}"
        ready_rep = json.loads(out3)
        assert ready_rep["summary"]["finding_count"] == 0, ready_rep
        ok_con = ready_rep["concurrent"]
        ok_ent = ready_rep["entry"]
        emit(f"[3/4] stream-lod <tmp>/ready-city --profile mobile-webgpu-128m ({ready_rep['elapsed_ms']:.2f} ms)", tmp_path)
        emit(
            f"      Result          : PASS (exit 0) | 3 tiers, 7 chunks (1,248 total splats) | "
            f"entry={ok_ent['payload_human']} ({ok_ent['splats']} splats, SH-0) | "
            f"active_view={ok_con['active_chunk_count']} chunks ({ok_con['active_splats']} splats) | "
            f"storage_buffers={ok_con['concurrent_storage_buffers']}/8 | "
            f"concurrent_vram={ok_con['total_concurrent_vram_human']}/128.0 MiB | findings=0\n",
            tmp_path,
        )

        # ---------------------------------------------------------------------
        # 4. Bundled examples/stream-ready-tileset.json quickstart check
        # ---------------------------------------------------------------------
        bundled_tileset = ROOT / "examples" / "stream-ready-tileset.json"
        rc4, out4, err4 = _run_cli(
            ["stream-lod", str(bundled_tileset), "--profile", "mobile-webgpu-128m", "--format", "json"]
        )
        assert rc4 == 0, f"Expected exit 0 on bundled stream-ready-tileset.json, got {rc4}: {out4} {err4}"
        bundled_rep = json.loads(out4)
        emit(
            f"[4/4] stream-lod examples/stream-ready-tileset.json --profile mobile-webgpu-128m "
            f"({bundled_rep['elapsed_ms']:.2f} ms)",
            tmp_path,
        )
        emit(
            f"      Result          : PASS (exit 0) | chunks={bundled_rep['manifest']['chunk_count']} | "
            f"storage_buffers={bundled_rep['concurrent']['concurrent_storage_buffers']}/8 | "
            f"concurrent_vram={bundled_rep['concurrent']['total_concurrent_vram_human']}/128.0 MiB | findings=0",
            tmp_path,
        )

    total_ms = (
        broken_rep["elapsed_ms"]
        + skew_rep["elapsed_ms"]
        + ready_rep["elapsed_ms"]
        + bundled_rep["elapsed_ms"]
    )
    emit(
        f"\nTotal offline v0.4.0 stream-lod pipeline time: {total_ms:.2f} ms "
        "(synthetic offline multi-chunk pyramids, zero network calls, zero third-party runtime deps)"
    )

    if write_assets:
        assets_dir = custom_assets_dir if custom_assets_dir is not None else (ROOT / "docs" / "assets")
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / "stream-lod-demo-transcript.txt").write_text(
            "\n".join(out_lines) + "\n", encoding="utf-8", newline="\n"
        )
        (assets_dir / "stream-lod-demo.svg").write_text(
            _build_svg(broken_rep, skew_rep, ready_rep),
            encoding="utf-8",
            newline="\n",
        )
        _write_demo_gif_stdlib(
            assets_dir / "stream-lod-demo.gif",
            broken_rep,
            skew_rep,
            ready_rep,
        )
        print(f"\n[ASSETS] Refreshed stream-lod-demo transcript, SVG, and pure-stdlib GIF in {_sanitize_line(assets_dir.as_posix())}/")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
