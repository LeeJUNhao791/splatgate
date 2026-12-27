"""Create-only 3DGS `.ply` -> `KHR_gaussian_splatting` glTF 2.0 `.glb` packer (`splatgate pack-glb`).

Pure Python 3.11+ standard library, zero third-party runtime dependencies, 100% offline.
Reads ASCII, binary little-endian, or binary big-endian 3DGS `.ply` files, optionally strips
higher-order SH bands, drops NaN/Inf splats, drops zero quaternions, normalizes quaternions,
and prunes scale outliers, then emits a valid 4-byte-aligned glTF 2.0 binary `.glb` with:
  - `extensionsUsed` & `extensionsRequired`: `["KHR_gaussian_splatting"]`
  - Single `POINTS` (`mode: 0`) primitive with `KHR_gaussian_splatting` attributes
  - Accurate float32-aligned `POSITION` `min` / `max` bounds for frustum culling
  - Channel-major PLY `f_rest_*` unpacked into per-basis `VEC3` `SH_DEGREE_<d>_COEF_<k>` accessors
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import time
from typing import Any

from splatgate import __version__
from splatgate.errors import UnableError
from splatgate.models import SH_REST_COEFFS_PER_CHANNEL
from splatgate.parsers.gltf import GLB_CHUNK_BIN, GLB_CHUNK_JSON, GLB_MAGIC
from splatgate.parsers.ply import PLY_TYPE_MAP, parse_ply_header_and_layout
from splatgate.safety import (
    DEFAULT_MAX_FILE_BYTES,
    check_not_symlink,
    check_safe_parent,
    format_display_path,
    read_bytes_bounded,
    redact_data,
    redact_text,
    reject_path_traversal,
    write_create_only_bytes,
)
from splatgate.vram import format_bytes

_SH_BAND_SPEC: tuple[tuple[int, int, int], ...] = (
    # (degree, coef_count, basis_start_idx)
    (1, 3, 0),
    (2, 5, 3),
    (3, 7, 8),
)


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def _sigmoid_safe(val: float) -> float:
    if not math.isfinite(val):
        return val
    if val >= 0.0:
        if val > 88.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-val))
    if val < -88.0:
        return 0.0
    e = math.exp(val)
    return e / (1.0 + e)


def _exp_scale_safe(val: float) -> float:
    if not math.isfinite(val):
        return val
    if val > 88.0:
        return float("inf")
    if val < -88.0:
        return 1e-38
    return math.exp(val)


def _iter_ply_rows(
    data: bytes,
    layout: Any,
) -> Any:
    """Decode ASCII or binary PLY vertex rows lazily/safely (matching `stripper.py`)."""
    payload = data[layout.header_end :]
    if layout.ply_format == "ascii":
        try:
            text_body = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise UnableError("E_CORRUPT_PLY", f"Invalid UTF-8 in ASCII PLY body: {exc}") from exc
        expected_cols = len(layout.vertex_props)
        rows: list[list[float]] = []
        for raw_line in text_body.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if len(rows) >= layout.vertex_count:
                break
            tokens = line.split()
            if len(tokens) < expected_cols:
                raise UnableError(
                    "E_CORRUPT_PLY",
                    f"ASCII PLY vertex row {len(rows)} has {len(tokens)} columns, expected {expected_cols}.",
                )
            try:
                rows.append([float(tokens[c]) for c in range(expected_cols)])
            except ValueError as exc:
                raise UnableError(
                    "E_CORRUPT_PLY",
                    f"Non-numeric token in ASCII PLY vertex row {len(rows)}: {exc}",
                ) from exc
        if len(rows) < layout.vertex_count:
            raise UnableError(
                "E_TRUNCATED_PLY",
                f"ASCII PLY truncated: header declares {layout.vertex_count} vertices, found {len(rows)}.",
            )
        return rows

    endian = "<" if layout.ply_format == "binary_little_endian" else ">"
    in_fmt = endian + "".join(PLY_TYPE_MAP[pt][0] for pt, _ in layout.vertex_props)
    in_struct = struct.Struct(in_fmt)
    expected_bytes = layout.vertex_count * in_struct.size
    if len(payload) < expected_bytes:
        raise UnableError(
            "E_TRUNCATED_PLY",
            f"Binary PLY truncated: expected at least {expected_bytes} payload bytes, got {len(payload)}.",
        )
    return in_struct.iter_unpack(memoryview(payload)[:expected_bytes])


def pack_ply_to_glb(
    input_path: str | Path,
    output_path: str | Path,
    *,
    sh_degree: int | None = None,
    drop_nan: bool = False,
    drop_zero_quat: bool = False,
    normalize_quats: bool = False,
    max_scale_m: float | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> dict[str, Any]:
    """Pack a 3DGS `.ply` into a brand-new `KHR_gaussian_splatting` glTF 2.0 `.glb`."""
    if sh_degree is not None and sh_degree not in (0, 1, 2, 3):
        raise UnableError("E_INVALID_ARGS", f"--sh-degree must be 0, 1, 2, or 3 (got {sh_degree}).")
    if max_scale_m is not None and (not math.isfinite(max_scale_m) or max_scale_m <= 0.0):
        raise UnableError("E_INVALID_ARGS", "--max-scale-m must be a finite positive number.")

    out_path = reject_path_traversal(output_path, label="output GLB")
    check_not_symlink(out_path, label="output GLB")
    check_safe_parent(out_path, label="output GLB")
    if os.path.lexists(out_path):
        raise UnableError(
            "E_OUTPUT_EXISTS",
            f"Refusing to overwrite existing output path: {format_display_path(out_path)}",
        )
    if out_path.suffix.lower() != ".glb":
        raise UnableError(
            "E_UNSUPPORTED_FORMAT",
            "`splatgate pack-glb` writes binary glTF 2.0 `.glb` output; use a `.glb` output filename.",
        )

    t0 = time.perf_counter()
    in_path, data = read_bytes_bounded(input_path, max_bytes=max_file_bytes, label="input asset")
    in_ext = in_path.suffix.lower()
    if in_ext != ".ply":
        raise UnableError(
            "E_UNSUPPORTED_FORMAT",
            f"`splatgate pack-glb` supports `.ply` inputs only (got `{in_ext or '(none)'}`).",
        )

    display_in = format_display_path(in_path)
    display_out = format_display_path(out_path)
    layout = parse_ply_header_and_layout(data, display_path=display_in)

    # KHR_gaussian_splatting defines SH degrees 0..3
    requested_sh = 3 if sh_degree is None else sh_degree
    eff_sh = min(layout.sh_degree, requested_sh)

    prop_index = layout.prop_index
    ix, iy, iz = prop_index["x"], prop_index["y"], prop_index["z"]
    s0c, s1c, s2c = (
        (prop_index["scale_0"], prop_index["scale_1"], prop_index["scale_2"])
        if layout.has_scale
        else (-1, -1, -1)
    )
    r0c, r1c, r2c, r3c = (
        (prop_index["rot_0"], prop_index["rot_1"], prop_index["rot_2"], prop_index["rot_3"])
        if layout.has_rot
        else (-1, -1, -1, -1)
    )
    oc = prop_index["opacity"] if layout.has_opacity else -1
    dc0c, dc1c, dc2c = (
        (prop_index["f_dc_0"], prop_index["f_dc_1"], prop_index["f_dc_2"])
        if layout.has_dc
        else (-1, -1, -1)
    )

    # Precompute channel-major source column triples for each retained higher-order SH basis
    sh_attr_plan: list[tuple[str, int, int, int]] = []
    if eff_sh >= 1 and layout.f_rest_cols:
        cur_per_ch = SH_REST_COEFFS_PER_CHANNEL[layout.sh_degree]
        for deg, coef_cnt, basis_start in _SH_BAND_SPEC:
            if deg > eff_sh:
                break
            for k in range(coef_cnt):
                b = basis_start + k
                r_col = layout.f_rest_cols[b]
                g_col = layout.f_rest_cols[cur_per_ch + b]
                b_col = layout.f_rest_cols[2 * cur_per_ch + b]
                sh_attr_plan.append((f"KHR_gaussian_splatting:SH_DEGREE_{deg}_COEF_{k}", r_col, g_col, b_col))

    # Build column list to check for NaN/Inf when --drop-nan is active
    check_cols: list[int] = [ix, iy, iz]
    if s0c >= 0:
        check_cols.extend((s0c, s1c, s2c))
    if r0c >= 0:
        check_cols.extend((r0c, r1c, r2c, r3c))
    if oc >= 0:
        check_cols.append(oc)
    if dc0c >= 0:
        check_cols.extend((dc0c, dc1c, dc2c))
    for _, rc, gc, bc in sh_attr_plan:
        check_cols.extend((rc, gc, bc))
    check_cols_tuple = tuple(check_cols)

    pos_buf = bytearray()
    rot_buf = bytearray()
    scale_buf = bytearray()
    op_buf = bytearray()
    sh0_buf = bytearray()
    sh_rest_bufs = [bytearray() for _ in sh_attr_plan]

    pack_f1 = struct.Struct("<f").pack
    pack_f3 = struct.Struct("<3f").pack
    unpack_f3 = struct.Struct("<3f").unpack
    pack_f4 = struct.Struct("<4f").pack

    isfinite = math.isfinite
    sqrt = math.sqrt
    max_log_scale = math.log(max_scale_m) if max_scale_m is not None else None

    min_x = math.inf
    min_y = math.inf
    min_z = math.inf
    max_x = -math.inf
    max_y = -math.inf
    max_z = -math.inf
    finite_pos_count = 0

    dropped_nan = 0
    dropped_zero_quat = 0
    dropped_scale = 0
    normalized_quats = 0
    kept = 0

    row_iter = _iter_ply_rows(data, layout)
    for row in row_iter:
        if drop_nan:
            has_bad = False
            for col in check_cols_tuple:
                if not isfinite(row[col]):
                    has_bad = True
                    break
            if has_bad:
                dropped_nan += 1
                continue

        if drop_zero_quat and r0c >= 0:
            r0, r1, r2, r3 = row[r0c], row[r1c], row[r2c], row[r3c]
            nsq = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3
            if isfinite(nsq) and nsq <= 1e-12:
                dropped_zero_quat += 1
                continue

        if max_log_scale is not None and s0c >= 0:
            s0, s1, s2 = row[s0c], row[s1c], row[s2c]
            if isfinite(s0) and isfinite(s1) and isfinite(s2):
                max_l = max(s0, s1, s2)
                if max_l > 50.0 or max_l > max_log_scale:
                    dropped_scale += 1
                    continue

        # 1. Position (round-trip via float32 so JSON min/max matches BIN bytes exactly)
        px_raw, py_raw, pz_raw = float(row[ix]), float(row[iy]), float(row[iz])
        pos_packed = pack_f3(px_raw, py_raw, pz_raw)
        pos_buf.extend(pos_packed)
        px, py, pz = unpack_f3(pos_packed)
        if isfinite(px) and isfinite(py) and isfinite(pz):
            finite_pos_count += 1
            if px < min_x:
                min_x = px
            if py < min_y:
                min_y = py
            if pz < min_z:
                min_z = pz
            if px > max_x:
                max_x = px
            if py > max_y:
                max_y = py
            if pz > max_z:
                max_z = pz

        # 2. Rotation: PLY (rot_0=w, rot_1=x, rot_2=y, rot_3=z) -> glTF (x, y, z, w)
        if r0c >= 0:
            qw, qx, qy, qz = float(row[r0c]), float(row[r1c]), float(row[r2c]), float(row[r3c])
            if normalize_quats and isfinite(qw) and isfinite(qx) and isfinite(qy) and isfinite(qz):
                norm = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                if norm > 1e-6 and abs(norm - 1.0) > 1e-6:
                    inv = 1.0 / norm
                    qw *= inv
                    qx *= inv
                    qy *= inv
                    qz *= inv
                    normalized_quats += 1
            rot_buf.extend(pack_f4(qx, qy, qz, qw))
        else:
            rot_buf.extend(pack_f4(0.0, 0.0, 0.0, 1.0))

        # 3. Scale: PLY log-scale -> KHR_gaussian_splatting positive linear scale
        if s0c >= 0:
            scale_buf.extend(
                pack_f3(
                    _exp_scale_safe(float(row[s0c])),
                    _exp_scale_safe(float(row[s1c])),
                    _exp_scale_safe(float(row[s2c])),
                )
            )
        else:
            scale_buf.extend(pack_f3(0.01, 0.01, 0.01))

        # 4. Opacity: PLY logit -> linear [0, 1]
        if oc >= 0:
            op_buf.extend(pack_f1(_sigmoid_safe(float(row[oc]))))
        else:
            op_buf.extend(pack_f1(1.0))

        # 5. SH degree 0 (DC)
        if dc0c >= 0:
            sh0_buf.extend(pack_f3(float(row[dc0c]), float(row[dc1c]), float(row[dc2c])))
        else:
            sh0_buf.extend(pack_f3(0.0, 0.0, 0.0))

        # 6. Higher-order SH basis coefficients (VEC3 each)
        for idx_sh, (_, rc, gc, bc) in enumerate(sh_attr_plan):
            sh_rest_bufs[idx_sh].extend(pack_f3(float(row[rc]), float(row[gc]), float(row[bc])))

        kept += 1

    if kept == 0:
        raise UnableError(
            "E_EMPTY_OUTPUT",
            "All splats were filtered out; refusing to emit an empty `.glb` file.",
        )

    if finite_pos_count == 0:
        raise UnableError(
            "E_NON_FINITE_POSITION",
            "No finite POSITION vertices remain to compute valid glTF min/max bounds; re-run with `--drop-nan`.",
        )

    aabb_min = [float(min_x), float(min_y), float(min_z)]
    aabb_max = [float(max_x), float(max_y), float(max_z)]

    # Assemble 4-byte aligned binary buffer views and accessors
    bin_parts: list[bytes] = []
    buffer_views: list[dict[str, int]] = []
    accessors: list[dict[str, Any]] = []
    byte_cursor = 0

    def add_accessor(
        raw: bytes,
        *,
        acc_type: str,
        min_vals: list[float] | None = None,
        max_vals: list[float] | None = None,
    ) -> int:
        nonlocal byte_cursor
        bv_idx = len(buffer_views)
        padded = _pad4(raw, b"\x00")
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": byte_cursor,
                "byteLength": len(raw),
            }
        )
        bin_parts.append(padded)
        byte_cursor += len(padded)

        acc_def: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": 5126,  # FLOAT
            "count": kept,
            "type": acc_type,
        }
        if min_vals is not None and max_vals is not None:
            acc_def["min"] = min_vals
            acc_def["max"] = max_vals
        acc_idx = len(accessors)
        accessors.append(acc_def)
        return acc_idx

    attributes: dict[str, int] = {
        "POSITION": add_accessor(bytes(pos_buf), acc_type="VEC3", min_vals=aabb_min, max_vals=aabb_max),
        "KHR_gaussian_splatting:ROTATION": add_accessor(bytes(rot_buf), acc_type="VEC4"),
        "KHR_gaussian_splatting:SCALE": add_accessor(bytes(scale_buf), acc_type="VEC3"),
        "KHR_gaussian_splatting:OPACITY": add_accessor(bytes(op_buf), acc_type="SCALAR"),
        "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0": add_accessor(bytes(sh0_buf), acc_type="VEC3"),
    }
    for (attr_name, _, _, _), buf in zip(sh_attr_plan, sh_rest_bufs):
        attributes[attr_name] = add_accessor(bytes(buf), acc_type="VEC3")

    bin_blob = b"".join(bin_parts)
    bin_padded = _pad4(bin_blob, b"\x00")

    gltf_doc: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": f"splatgate {__version__}",
        },
        "extensionsUsed": ["KHR_gaussian_splatting"],
        "extensionsRequired": ["KHR_gaussian_splatting"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "gaussian_splats", "mesh": 0}],
        "meshes": [
            {
                "name": "gaussian_splats_mesh",
                "primitives": [
                    {
                        "mode": 0,  # POINTS
                        "attributes": attributes,
                        "extensions": {
                            "KHR_gaussian_splatting": {
                                "kernel": "ellipse",
                                "colorSpace": "srgb_rec709_display",
                                "sortingMethod": "cameraDistance",
                                "projection": "perspective",
                            }
                        },
                    }
                ],
            }
        ],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_blob)}],
    }

    json_raw = json.dumps(gltf_doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    json_padded = _pad4(json_raw, b" ")

    total_len = 12 + 8 + len(json_padded) + 8 + len(bin_padded)
    glb_bytes = (
        struct.pack("<4sII", GLB_MAGIC, 2, total_len)
        + struct.pack("<II", len(json_padded), GLB_CHUNK_JSON)
        + json_padded
        + struct.pack("<II", len(bin_padded), GLB_CHUNK_BIN)
        + bin_padded
    )

    write_create_only_bytes(out_path, glb_bytes, label="output GLB")
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    in_bytes = len(data)
    out_len = len(glb_bytes)
    saved_bytes = max(0, in_bytes - out_len)
    saved_pct = round(((in_bytes - out_len) / in_bytes) * 100.0, 2) if in_bytes else 0.0

    report: dict[str, Any] = {
        "splatgate_version": __version__,
        "command": "pack-glb",
        "status": "ok",
        "exit_code": 0,
        "elapsed_ms": elapsed_ms,
        "input": {
            "path": display_in,
            "format": layout.ply_format,
            "bytes": in_bytes,
            "human": format_bytes(in_bytes),
            "num_splats": layout.vertex_count,
            "sh_degree": layout.sh_degree,
        },
        "output": {
            "path": display_out,
            "format": "glb_khr_gaussian_splatting",
            "bytes": out_len,
            "human": format_bytes(out_len),
            "json_chunk_bytes": len(json_padded),
            "bin_chunk_bytes": len(bin_padded),
            "num_splats": kept,
            "sh_degree": eff_sh,
            "attribute_count": len(attributes),
            "extensions_used": ["KHR_gaussian_splatting"],
            "extensions_required": ["KHR_gaussian_splatting"],
            "aabb_min": [round(v, 6) for v in aabb_min],
            "aabb_max": [round(v, 6) for v in aabb_max],
            "aabb_size": [round(aabb_max[i] - aabb_min[i], 6) for i in range(3)],
        },
        "savings": {
            "bytes_delta": out_len - in_bytes,
            "bytes_saved": saved_bytes,
            "bytes_saved_human": format_bytes(saved_bytes),
            "pct_saved": saved_pct,
        },
        "actions": {
            "dropped_total": dropped_nan + dropped_zero_quat + dropped_scale,
            "dropped_nan": dropped_nan,
            "dropped_zero_quat": dropped_zero_quat,
            "dropped_scale": dropped_scale,
            "normalized_quats": normalized_quats,
        },
    }
    return redact_data(report, scrub_secret_tokens=True)


def render_pack_glb_markdown(report: dict[str, Any]) -> str:
    """Render concise redacted Markdown summary for `splatgate pack-glb`."""
    safe = redact_data(report, scrub_secret_tokens=True)
    inp = safe["input"]
    out = safe["output"]
    sav = safe["savings"]
    act = safe["actions"]
    lines = [
        "# splatgate pack-glb Summary",
        "",
        f"- **Version**: `splatgate {safe['splatgate_version']}` (`{safe['elapsed_ms']} ms`)",
        f"- **Input**: `{inp['path']}` (`{inp['format']}`, `{inp['human']}`, `{inp['num_splats']:,}` splats, `SH-{inp['sh_degree']}`)",
        f"- **Output**: `{out['path']}` (`{out['format']}`, `{out['human']}`, `{out['num_splats']:,}` splats, `SH-{out['sh_degree']}`)",
        f"- **Size Delta**: `{inp['human']}` -> `{out['human']}` (`{sav['pct_saved']}%` reduction, saved `{sav['bytes_saved_human']}`)",
        f"- **Actions**: dropped `{act['dropped_total']}` (`nan={act['dropped_nan']}`, `zero_quat={act['dropped_zero_quat']}`, `scale={act['dropped_scale']}`); `normalized_quats={act['normalized_quats']}`",
        f"- **glTF 2.0 Extensions**: `extensionsUsed={out['extensions_used']}`, `extensionsRequired={out['extensions_required']}`",
        f"- **POSITION Bounds (m)**: `min={out['aabb_min']}`, `max={out['aabb_max']}`, `size={out['aabb_size']}`",
        "",
    ]
    return redact_text("\n".join(lines), scrub_secret_tokens=True)
