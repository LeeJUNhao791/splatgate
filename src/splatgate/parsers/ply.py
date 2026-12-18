"""Pure-stdlib parser for ASCII and binary 3D Gaussian Splatting `.ply` files."""

from __future__ import annotations

import math
import re
import struct
from typing import Any

from splatgate.contracts import BudgetProfile
from splatgate.errors import UnableError
from splatgate.models import ParsedAsset, SplatAccumulator

_MAX_HEADER_BYTES = 64 * 1024

_PLY_TYPE_MAP: dict[str, tuple[str, int]] = {
    "char": ("b", 1),
    "int8": ("b", 1),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "short": ("h", 2),
    "int16": ("h", 2),
    "ushort": ("H", 2),
    "uint16": ("H", 2),
    "int": ("i", 4),
    "int32": ("i", 4),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
}

_F_REST_RE = re.compile(r"^f_rest_(\d+)$")


def _infer_sh_degree(f_rest_count: int) -> int:
    if f_rest_count == 0:
        return 0
    if f_rest_count == 9:
        return 1
    if f_rest_count == 24:
        return 2
    if f_rest_count == 45:
        return 3
    if f_rest_count % 3 != 0:
        raise UnableError(
            "E_CORRUPT_PLY",
            f"Invalid 3DGS PLY SH coefficient count: {f_rest_count} `f_rest_*` properties (not divisible by 3).",
        )
    per_ch = f_rest_count // 3
    root = int(round(math.sqrt(per_ch + 1)))
    if root * root - 1 == per_ch and 1 <= root - 1 <= 3:
        return root - 1
    raise UnableError(
        "E_CORRUPT_PLY",
        f"Unsupported 3DGS PLY SH coefficient count: {f_rest_count} `f_rest_*` properties (expected 0, 9, 24, or 45).",
    )


def parse_ply_bytes(
    data: bytes,
    *,
    display_path: str,
    profile: BudgetProfile,
) -> ParsedAsset:
    """Parse an ASCII or binary 3DGS `.ply` payload into a ParsedAsset."""
    if not (data.startswith(b"ply\n") or data.startswith(b"ply\r\n")):
        raise UnableError("E_CORRUPT_PLY", f"Invalid PLY header magic in {display_path}.")

    search_window = data[:_MAX_HEADER_BYTES]
    end_marker_lf = b"\nend_header\n"
    end_marker_crlf = b"\nend_header\r\n"
    pos_lf = search_window.find(end_marker_lf)
    pos_crlf = search_window.find(end_marker_crlf)

    if pos_lf == -1 and pos_crlf == -1:
        raise UnableError("E_CORRUPT_PLY", f"Missing `end_header` within first 64 KiB of {display_path}.")

    if pos_crlf != -1 and (pos_lf == -1 or pos_crlf < pos_lf):
        header_end = pos_crlf + len(end_marker_crlf)
        header_bytes = data[:pos_crlf]
    else:
        header_end = pos_lf + len(end_marker_lf)
        header_bytes = data[:pos_lf]

    try:
        header_text = header_bytes.decode("ascii")
    except UnicodeDecodeError as exc:
        raise UnableError("E_CORRUPT_PLY", f"Non-ASCII bytes in PLY header of {display_path}: {exc}") from exc

    ply_format: str | None = None
    vertex_count: int | None = None
    in_vertex_element = False
    vertex_props: list[tuple[str, str]] = []  # (type_name, prop_name)

    for raw_line in header_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("comment") or line.startswith("obj_info") or line == "ply":
            continue
        parts = line.split()
        keyword = parts[0]
        if keyword == "format":
            if len(parts) < 3:
                raise UnableError("E_CORRUPT_PLY", f"Malformed PLY format line: {line}")
            ply_format = parts[1]
            if ply_format not in ("ascii", "binary_little_endian", "binary_big_endian"):
                raise UnableError("E_UNSUPPORTED_FORMAT", f"Unsupported PLY format `{ply_format}`.")
        elif keyword == "element":
            if len(parts) < 3:
                raise UnableError("E_CORRUPT_PLY", f"Malformed PLY element line: {line}")
            elem_name = parts[1]
            try:
                elem_count = int(parts[2])
            except ValueError as exc:
                raise UnableError("E_CORRUPT_PLY", f"Invalid PLY element count in `{line}`.") from exc
            if elem_count < 0:
                raise UnableError("E_CORRUPT_PLY", f"Negative PLY element count in `{line}`.")
            if elem_name == "vertex":
                vertex_count = elem_count
                in_vertex_element = True
            else:
                in_vertex_element = False
        elif keyword == "property":
            if not in_vertex_element:
                continue
            if len(parts) >= 2 and parts[1] == "list":
                raise UnableError(
                    "E_CORRUPT_PLY",
                    "List properties inside `element vertex` are not supported for 3DGS PLY.",
                )
            if len(parts) < 3:
                raise UnableError("E_CORRUPT_PLY", f"Malformed PLY property line: {line}")
            prop_type, prop_name = parts[1], parts[2]
            if prop_type not in _PLY_TYPE_MAP:
                raise UnableError("E_CORRUPT_PLY", f"Unsupported PLY scalar type `{prop_type}`.")
            vertex_props.append((prop_type, prop_name))

    if ply_format is None:
        raise UnableError("E_CORRUPT_PLY", f"Missing `format` declaration in PLY header of {display_path}.")
    if vertex_count is None or vertex_count <= 0:
        raise UnableError("E_CORRUPT_PLY", f"Missing or empty `element vertex` in PLY header of {display_path}.")

    prop_index: dict[str, int] = {name: idx for idx, (_, name) in enumerate(vertex_props)}
    for req in ("x", "y", "z"):
        if req not in prop_index:
            raise UnableError("E_CORRUPT_PLY", f"PLY missing required vertex coordinate `{req}`.")

    has_scale = all(f"scale_{i}" in prop_index for i in range(3))
    has_rot = all(f"rot_{i}" in prop_index for i in range(4))
    has_opacity = "opacity" in prop_index
    has_dc = all(f"f_dc_{i}" in prop_index for i in range(3))
    if not (has_scale or has_rot or has_opacity or has_dc):
        raise UnableError(
            "E_NOT_3DGS_PLY",
            "PLY has no 3D Gaussian Splatting attributes (`scale_0..2`, `rot_0..3`, `opacity`, `f_dc_0..2`).",
        )

    f_rest_indices: list[tuple[int, int]] = []
    for idx, (_, name) in enumerate(vertex_props):
        m = _F_REST_RE.match(name)
        if m:
            f_rest_indices.append((int(m.group(1)), idx))
    f_rest_indices.sort(key=lambda item: item[0])
    f_rest_cols = [col for _, col in f_rest_indices]
    sh_degree = _infer_sh_degree(len(f_rest_cols))

    ix, iy, iz = prop_index["x"], prop_index["y"], prop_index["z"]
    s_cols = (prop_index["scale_0"], prop_index["scale_1"], prop_index["scale_2"]) if has_scale else None
    r_cols = (
        prop_index["rot_0"],
        prop_index["rot_1"],
        prop_index["rot_2"],
        prop_index["rot_3"],
    ) if has_rot else None
    o_col = prop_index["opacity"] if has_opacity else None
    dc_cols = (prop_index["f_dc_0"], prop_index["f_dc_1"], prop_index["f_dc_2"]) if has_dc else None

    acc = SplatAccumulator(profile)
    acc.num_splats = vertex_count
    payload = data[header_end:]

    if ply_format == "ascii":
        try:
            text_body = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise UnableError("E_CORRUPT_PLY", f"Invalid UTF-8 in ASCII PLY body: {exc}") from exc

        expected_cols = len(vertex_props)
        parsed_rows = 0
        for raw_line in text_body.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if parsed_rows >= vertex_count:
                break
            tokens = line.split()
            if len(tokens) < expected_cols:
                raise UnableError(
                    "E_CORRUPT_PLY",
                    f"ASCII PLY vertex row {parsed_rows} has {len(tokens)} columns, expected {expected_cols}.",
                )
            try:
                vals = [float(tokens[c]) for c in range(expected_cols)]
            except ValueError as exc:
                raise UnableError(
                    "E_CORRUPT_PLY",
                    f"Non-numeric token in ASCII PLY vertex row {parsed_rows}: {exc}",
                ) from exc

            acc.add_position(parsed_rows, vals[ix], vals[iy], vals[iz])
            if s_cols is not None:
                acc.add_log_scale(parsed_rows, vals[s_cols[0]], vals[s_cols[1]], vals[s_cols[2]])
            if r_cols is not None:
                acc.add_rotation(parsed_rows, vals[r_cols[0]], vals[r_cols[1]], vals[r_cols[2]], vals[r_cols[3]])
            if o_col is not None:
                acc.add_opacity(parsed_rows, vals[o_col])
            if dc_cols is not None:
                acc.add_sh_values(parsed_rows, (vals[dc_cols[0]], vals[dc_cols[1]], vals[dc_cols[2]]), "sh_dc")
            if f_rest_cols:
                acc.add_sh_values(parsed_rows, [vals[c] for c in f_rest_cols], "sh_rest")
            parsed_rows += 1

        if parsed_rows < vertex_count:
            raise UnableError(
                "E_TRUNCATED_PLY",
                f"ASCII PLY truncated: header declares {vertex_count} vertices, found {parsed_rows}.",
            )
        format_variant = "ply_ascii"
    else:
        endian = "<" if ply_format == "binary_little_endian" else ">"
        fmt_chars = "".join(_PLY_TYPE_MAP[pt][0] for pt, _ in vertex_props)
        row_struct = struct.Struct(endian + fmt_chars)
        expected_bytes = vertex_count * row_struct.size
        if len(payload) < expected_bytes:
            raise UnableError(
                "E_TRUNCATED_PLY",
                f"Binary PLY truncated: expected at least {expected_bytes} payload bytes, got {len(payload)}.",
            )
        mv = memoryview(payload)[:expected_bytes]
        for idx, row in enumerate(row_struct.iter_unpack(mv)):
            acc.add_position(idx, float(row[ix]), float(row[iy]), float(row[iz]))
            if s_cols is not None:
                acc.add_log_scale(idx, float(row[s_cols[0]]), float(row[s_cols[1]]), float(row[s_cols[2]]))
            if r_cols is not None:
                acc.add_rotation(
                    idx,
                    float(row[r_cols[0]]),
                    float(row[r_cols[1]]),
                    float(row[r_cols[2]]),
                    float(row[r_cols[3]]),
                )
            if o_col is not None:
                acc.add_opacity(idx, float(row[o_col]))
            if dc_cols is not None:
                acc.add_sh_values(
                    idx,
                    (float(row[dc_cols[0]]), float(row[dc_cols[1]]), float(row[dc_cols[2]])),
                    "sh_dc",
                )
            if f_rest_cols:
                acc.add_sh_values(idx, [float(row[c]) for c in f_rest_cols], "sh_rest")
        format_variant = "ply_binary_le" if ply_format == "binary_little_endian" else "ply_binary_be"

    meta: dict[str, Any] = {
        "ply_format": ply_format,
        "header_bytes": header_end,
        "property_count": len(vertex_props),
        "has_scale": has_scale,
        "has_rotation": has_rot,
        "has_opacity": has_opacity,
        "has_sh_dc": has_dc,
        "f_rest_count": len(f_rest_cols),
    }
    return ParsedAsset(
        display_path=display_path,
        container="ply",
        format_variant=format_variant,
        file_bytes=len(data),
        decompressed_bytes=len(data),
        num_splats=vertex_count,
        sh_degree=sh_degree,
        health=acc.finalize(),
        pipeline_misuses=[],
        metadata=meta,
    )
