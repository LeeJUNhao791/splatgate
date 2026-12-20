"""Create-only 3DGS `.ply` stripper & repairer (`splatgate strip`).

Supports ASCII, binary little-endian, and binary big-endian 3DGS `.ply` inputs and emits
a compact `binary_little_endian` `.ply` with:
  - Channel-major higher-order SH stripping (`f_rest_*` sliced per RGB channel!)
  - Optional NaN/Inf splat removal (`--drop-nan`)
  - Optional zero-length quaternion removal (`--drop-zero-quat`)
  - Optional quaternion unit normalization (`--normalize-quats`)
  - Optional exploded floater pruning (`--max-scale-m`)
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import struct
import time
from typing import Any

from splatgate import __version__
from splatgate.errors import UnableError
from splatgate.models import SH_REST_COEFFS_PER_CHANNEL
from splatgate.parsers.ply import PLY_TYPE_MAP, parse_ply_header_and_layout
from splatgate.safety import (
    DEFAULT_MAX_FILE_BYTES,
    check_not_symlink,
    check_safe_parent,
    format_display_path,
    read_bytes_bounded,
    redact_data,
    reject_path_traversal,
)
from splatgate.vram import format_bytes


def _select_retained_columns(
    layout_props: list[tuple[str, str]],
    f_rest_cols: tuple[int, ...],
    cur_sh: int,
    target_sh: int,
) -> tuple[list[tuple[int, str, str]], int]:
    """Return `(src_col_idx, prop_type, prop_name)` list keeping channel-major `f_rest_*` layout."""
    f_rest_set = set(f_rest_cols)
    keep_f_rest_src: list[tuple[int, int]] = []  # (new_f_rest_index, src_col_idx)

    if target_sh > 0 and cur_sh > 0:
        cur_per_ch = SH_REST_COEFFS_PER_CHANNEL[cur_sh]
        tgt_per_ch = SH_REST_COEFFS_PER_CHANNEL[target_sh]
        new_idx = 0
        for ch in range(3):
            base = ch * cur_per_ch
            for k in range(tgt_per_ch):
                keep_f_rest_src.append((new_idx, f_rest_cols[base + k]))
                new_idx += 1

    # Preserve non-f_rest columns in original order, then emit compact sequential f_rest_0..N-1
    selected: list[tuple[int, str, str]] = []
    inserted_frest = False
    for src_idx, (ptype, pname) in enumerate(layout_props):
        if src_idx in f_rest_set:
            if not inserted_frest:
                for new_idx, f_src in keep_f_rest_src:
                    f_type, _ = layout_props[f_src]
                    selected.append((f_src, f_type, f"f_rest_{new_idx}"))
                inserted_frest = True
            continue
        selected.append((src_idx, ptype, pname))

    eff_sh = min(cur_sh, target_sh)
    return selected, eff_sh


def _write_create_only_bytes(path: Path, payload: bytes) -> Path:
    """Atomically create a brand-new binary file; refuses traversal, symlinks, or existing paths."""
    check_not_symlink(path, label="output PLY")
    check_safe_parent(path, label="output PLY")
    if os.path.lexists(path):
        raise UnableError(
            "E_OUTPUT_EXISTS",
            f"Refusing to overwrite existing output file: {format_display_path(path)}",
        )
    if not path.parent.exists():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise UnableError(
                "E_OUTPUT_CREATE_FAILED",
                f"Failed to create parent directory {format_display_path(path.parent)}: {exc}",
            ) from exc

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    try:
        fd = os.open(str(path), flags, 0o644)
    except FileExistsError as exc:
        raise UnableError(
            "E_OUTPUT_EXISTS",
            f"Refusing to overwrite existing output file: {format_display_path(path)}",
        ) from exc
    except OSError as exc:
        raise UnableError(
            "E_OUTPUT_WRITE_FAILED",
            f"Failed to create output file {format_display_path(path)}: {exc}",
        ) from exc

    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
    except OSError as exc:
        raise UnableError(
            "E_OUTPUT_WRITE_FAILED",
            f"Failed to write output file {format_display_path(path)}: {exc}",
        ) from exc
    return path


def strip_ply_file(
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
    """Strip/repair a 3DGS `.ply` into a brand-new `binary_little_endian` `.ply` and return stats."""
    if sh_degree is not None and sh_degree not in (0, 1, 2, 3, 4):
        raise UnableError("E_INVALID_ARGS", f"--sh-degree must be 0, 1, 2, 3, or 4 (got {sh_degree}).")
    if max_scale_m is not None and (not math.isfinite(max_scale_m) or max_scale_m <= 0.0):
        raise UnableError("E_INVALID_ARGS", "--max-scale-m must be a finite positive number.")

    out_path = reject_path_traversal(output_path, label="output PLY")
    check_not_symlink(out_path, label="output PLY")
    check_safe_parent(out_path, label="output PLY")
    if os.path.lexists(out_path):
        raise UnableError(
            "E_OUTPUT_EXISTS",
            f"Refusing to overwrite existing output file: {format_display_path(out_path)}",
        )
    if out_path.suffix.lower() != ".ply":
        raise UnableError(
            "E_UNSUPPORTED_FORMAT",
            "splatgate strip writes binary little-endian `.ply` output; use a `.ply` output filename.",
        )

    t0 = time.perf_counter()
    in_path, data = read_bytes_bounded(input_path, max_bytes=max_file_bytes, label="input asset")
    in_ext = in_path.suffix.lower()
    if in_ext != ".ply":
        raise UnableError(
            "E_UNSUPPORTED_FORMAT",
            f"`splatgate strip` currently supports `.ply` inputs only (got `{in_ext or '(none)'}`). "
            "Export to `.ply` before stripping.",
        )

    display_in = format_display_path(in_path)
    display_out = format_display_path(out_path)
    layout = parse_ply_header_and_layout(data, display_path=display_in)

    target_sh = layout.sh_degree if sh_degree is None else min(layout.sh_degree, sh_degree)
    retained_cols, eff_sh = _select_retained_columns(
        layout.vertex_props,
        layout.f_rest_cols,
        layout.sh_degree,
        target_sh,
    )
    retained_src_indices = tuple(src_idx for src_idx, _, _ in retained_cols)
    out_fmt_chars = "<" + "".join(PLY_TYPE_MAP[pt][0] for _, pt, _ in retained_cols)
    out_struct = struct.Struct(out_fmt_chars)
    out_pack = out_struct.pack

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
    # Build mapping from source col -> output position for optional quaternion normalization
    src_to_out = {src_idx: out_idx for out_idx, (src_idx, _, _) in enumerate(retained_cols)}
    out_rot_indices = (
        (src_to_out[r0c], src_to_out[r1c], src_to_out[r2c], src_to_out[r3c])
        if layout.has_rot and all(c in src_to_out for c in (r0c, r1c, r2c, r3c))
        else None
    )

    # Map source column types for integer safety when converting ASCII
    int_src_cols = {
        idx
        for idx, (pt, _) in enumerate(layout.vertex_props)
        if pt not in ("float", "float32", "double", "float64")
    }
    max_log_scale = math.log(max_scale_m) if max_scale_m is not None else None
    isfinite = math.isfinite
    sqrt = math.sqrt

    payload = data[layout.header_end :]
    if layout.ply_format == "ascii":
        try:
            text_body = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise UnableError("E_CORRUPT_PLY", f"Invalid UTF-8 in ASCII PLY body: {exc}") from exc
        expected_cols = len(layout.vertex_props)
        rows: list[Any] = []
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
                row_vals = [
                    int(float(tokens[c])) if c in int_src_cols else float(tokens[c])
                    for c in range(expected_cols)
                ]
            except ValueError as exc:
                raise UnableError(
                    "E_CORRUPT_PLY",
                    f"Non-numeric token in ASCII PLY vertex row {len(rows)}: {exc}",
                ) from exc
            rows.append(row_vals)
        if len(rows) < layout.vertex_count:
            raise UnableError(
                "E_TRUNCATED_PLY",
                f"ASCII PLY truncated: header declares {layout.vertex_count} vertices, found {len(rows)}.",
            )
        row_iter: Any = rows
    else:
        endian = "<" if layout.ply_format == "binary_little_endian" else ">"
        in_fmt = endian + "".join(PLY_TYPE_MAP[pt][0] for pt, _ in layout.vertex_props)
        in_struct = struct.Struct(in_fmt)
        expected_bytes = layout.vertex_count * in_struct.size
        if len(payload) < expected_bytes:
            raise UnableError(
                "E_TRUNCATED_PLY",
                f"Binary PLY truncated: expected at least {expected_bytes} payload bytes, got {len(payload)}.",
            )
        row_iter = in_struct.iter_unpack(memoryview(payload)[:expected_bytes])

    dropped_nan = 0
    dropped_zero_quat = 0
    dropped_scale = 0
    normalized_quats = 0
    kept = 0
    out_chunks: list[bytes] = []

    for row in row_iter:
        if drop_nan:
            has_bad = False
            for src_idx in retained_src_indices:
                if not isfinite(row[src_idx]):
                    has_bad = True
                    break
            if has_bad:
                dropped_nan += 1
                continue
            # Also check position explicitly (even though position is always in retained_src_indices)
            if not (isfinite(row[ix]) and isfinite(row[iy]) and isfinite(row[iz])):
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

        out_vals = [row[src_idx] for src_idx in retained_src_indices]
        if normalize_quats and out_rot_indices is not None:
            o0, o1, o2, o3 = out_rot_indices
            q0, q1, q2, q3 = out_vals[o0], out_vals[o1], out_vals[o2], out_vals[o3]
            if isfinite(q0) and isfinite(q1) and isfinite(q2) and isfinite(q3):
                norm = sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
                if norm > 1e-6 and abs(norm - 1.0) > 1e-6:
                    inv = 1.0 / norm
                    out_vals[o0] = q0 * inv
                    out_vals[o1] = q1 * inv
                    out_vals[o2] = q2 * inv
                    out_vals[o3] = q3 * inv
                    normalized_quats += 1

        out_chunks.append(out_pack(*out_vals))
        kept += 1

    if kept == 0:
        raise UnableError(
            "E_EMPTY_OUTPUT",
            "All splats were filtered out; refusing to emit an empty `.ply` file.",
        )

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {kept}",
    ]
    for _, pt, pname in retained_cols:
        header_lines.append(f"property {pt} {pname}")
    header_lines.append("end_header")
    out_bytes = ("\n".join(header_lines) + "\n").encode("ascii") + b"".join(out_chunks)

    _write_create_only_bytes(out_path, out_bytes)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    in_bytes = len(data)
    out_len = len(out_bytes)
    saved_bytes = max(0, in_bytes - out_len)
    saved_pct = round((saved_bytes / in_bytes) * 100.0, 2) if in_bytes else 0.0

    report: dict[str, Any] = {
        "splatgate_version": __version__,
        "command": "strip",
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
            "format": "binary_little_endian",
            "bytes": out_len,
            "human": format_bytes(out_len),
            "num_splats": kept,
            "sh_degree": eff_sh,
        },
        "savings": {
            "bytes_saved": saved_bytes,
            "bytes_saved_human": format_bytes(saved_bytes),
            "pct_saved": saved_pct,
        },
        "actions": {
            "dropped_nan": dropped_nan,
            "dropped_zero_quat": dropped_zero_quat,
            "dropped_scale": dropped_scale,
            "normalized_quats": normalized_quats,
        },
    }
    return redact_data(report, scrub_secret_tokens=True)
