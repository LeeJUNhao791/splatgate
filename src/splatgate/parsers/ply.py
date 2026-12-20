"""Pure-stdlib high-throughput parser for ASCII and binary 3D Gaussian Splatting `.ply` files."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import struct
from typing import Any

from splatgate.contracts import BudgetProfile
from splatgate.errors import UnableError
from splatgate.models import ParsedAsset, SAMPLE_LIMIT, SplatAccumulator

_MAX_HEADER_BYTES = 64 * 1024

PLY_TYPE_MAP: dict[str, tuple[str, int]] = {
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


@dataclass(frozen=True)
class PlyHeaderLayout:
    """Validated 3DGS PLY header metadata shared by `check` and `strip`."""

    ply_format: str
    header_end: int
    vertex_count: int
    vertex_props: list[tuple[str, str]]
    prop_index: dict[str, int]
    has_scale: bool
    has_rot: bool
    has_opacity: bool
    has_dc: bool
    f_rest_indices: list[tuple[int, int]]  # sorted (coeff_num, column_idx)
    f_rest_cols: tuple[int, ...]
    sh_degree: int


def infer_sh_degree(f_rest_count: int) -> int:
    """Infer spherical harmonics degree (0..4) from `f_rest_*` property count."""
    if f_rest_count == 0:
        return 0
    if f_rest_count == 9:
        return 1
    if f_rest_count == 24:
        return 2
    if f_rest_count == 45:
        return 3
    if f_rest_count == 72:
        return 4
    if f_rest_count % 3 != 0:
        raise UnableError(
            "E_CORRUPT_PLY",
            f"Invalid 3DGS PLY SH coefficient count: {f_rest_count} `f_rest_*` properties (not divisible by 3).",
        )
    per_ch = f_rest_count // 3
    root = int(round(math.sqrt(per_ch + 1)))
    if root * root - 1 == per_ch and 1 <= root - 1 <= 4:
        return root - 1
    raise UnableError(
        "E_CORRUPT_PLY",
        f"Unsupported 3DGS PLY SH coefficient count: {f_rest_count} `f_rest_*` properties (expected 0, 9, 24, 45, or 72).",
    )


def parse_ply_header_and_layout(data: bytes, *, display_path: str) -> PlyHeaderLayout:
    """Validate and parse a 3DGS `.ply` header (ASCII, binary LE, or binary BE)."""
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
    vertex_props: list[tuple[str, str]] = []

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
            if prop_type not in PLY_TYPE_MAP:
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
    f_rest_cols = tuple(col for _, col in f_rest_indices)
    sh_degree = infer_sh_degree(len(f_rest_cols))

    return PlyHeaderLayout(
        ply_format=ply_format,
        header_end=header_end,
        vertex_count=vertex_count,
        vertex_props=vertex_props,
        prop_index=prop_index,
        has_scale=has_scale,
        has_rot=has_rot,
        has_opacity=has_opacity,
        has_dc=has_dc,
        f_rest_indices=f_rest_indices,
        f_rest_cols=f_rest_cols,
        sh_degree=sh_degree,
    )


def _accumulate_row_inlined(
    acc: SplatAccumulator,
    row: Any,
    idx: int,
    ix: int,
    iy: int,
    iz: int,
    s0c: int,
    s1c: int,
    s2c: int,
    r0c: int,
    r1c: int,
    r2c: int,
    r3c: int,
    oc: int,
    dc0c: int,
    dc1c: int,
    dc2c: int,
    f_rest_cols: tuple[int, ...],
    isfinite: Any,
    sqrt: Any,
    exp: Any,
    quat_tol: float,
    log_max_aspect: float,
    max_scale_m: float,
    min_log_scale: float,
) -> None:
    """Fast single-row check avoiding per-channel tuple/list allocations on the common valid path."""
    x = row[ix]
    y = row[iy]
    z = row[iz]
    if isfinite(x) and isfinite(y) and isfinite(z):
        acc.finite_position_count += 1
        if x < acc._min_x:
            acc._min_x = x
        if y < acc._min_y:
            acc._min_y = y
        if z < acc._min_z:
            acc._min_z = z
        if x > acc._max_x:
            acc._max_x = x
        if y > acc._max_y:
            acc._max_y = y
        if z > acc._max_z:
            acc._max_z = z
        acc._sum_x += x
        acc._sum_y += y
        acc._sum_z += z
    else:
        bad = (0 if isfinite(x) else 1) + (0 if isfinite(y) else 1) + (0 if isfinite(z) else 1)
        acc.record_non_finite(idx, "position", bad)

    if s0c >= 0:
        s0 = row[s0c]
        s1 = row[s1c]
        s2 = row[s2c]
        if isfinite(s0) and isfinite(s1) and isfinite(s2):
            max_l = s0 if s0 >= s1 else s1
            if s2 > max_l:
                max_l = s2
            min_l = s0 if s0 <= s1 else s1
            if s2 < min_l:
                min_l = s2
            if max_l > 50.0:
                acc.scale_exploded_count += 1
                acc.scale_max_linear_m = math.inf
                if len(acc.scale_samples) < SAMPLE_LIMIT:
                    acc.scale_samples.append(f"splat[{idx}]:exploded_log={max_l:.2f}")
            else:
                lin_max = exp(max_l)
                if lin_max > acc.scale_max_linear_m:
                    acc.scale_max_linear_m = lin_max
                if lin_max > max_scale_m:
                    acc.scale_exploded_count += 1
                    if len(acc.scale_samples) < SAMPLE_LIMIT:
                        acc.scale_samples.append(f"splat[{idx}]:linear={lin_max:.2f}m")
            if min_l < min_log_scale:
                acc.scale_degenerate_count += 1
                if len(acc.scale_samples) < SAMPLE_LIMIT:
                    acc.scale_samples.append(f"splat[{idx}]:collapsed_log={min_l:.2f}")
            log_diff = max_l - min_l
            if log_diff > 50.0:
                acc.scale_aspect_count += 1
                acc.scale_max_aspect_ratio = math.inf
                if len(acc.scale_samples) < SAMPLE_LIMIT:
                    acc.scale_samples.append(f"splat[{idx}]:aspect=inf")
            else:
                if log_diff > log_max_aspect:
                    ratio = exp(log_diff)
                    if ratio > acc.scale_max_aspect_ratio:
                        acc.scale_max_aspect_ratio = ratio
                    acc.scale_aspect_count += 1
                    if len(acc.scale_samples) < SAMPLE_LIMIT:
                        acc.scale_samples.append(f"splat[{idx}]:aspect={ratio:.1f}x")
                elif log_diff > 0.0:
                    ratio = exp(log_diff)
                    if ratio > acc.scale_max_aspect_ratio:
                        acc.scale_max_aspect_ratio = ratio
        else:
            bad = (0 if isfinite(s0) else 1) + (0 if isfinite(s1) else 1) + (0 if isfinite(s2) else 1)
            acc.record_non_finite(idx, "scale", bad)

    if r0c >= 0:
        r0 = row[r0c]
        r1 = row[r1c]
        r2 = row[r2c]
        r3 = row[r3c]
        if isfinite(r0) and isfinite(r1) and isfinite(r2) and isfinite(r3):
            norm = sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3)
            if norm <= 1e-6:
                acc.quat_zero_count += 1
                if 1.0 > acc.quat_max_norm_err:
                    acc.quat_max_norm_err = 1.0
                if len(acc.quat_samples) < SAMPLE_LIMIT:
                    acc.quat_samples.append(f"splat[{idx}]:norm=0.0000")
            else:
                err = norm - 1.0
                if err < 0.0:
                    err = -err
                if err > acc.quat_max_norm_err:
                    acc.quat_max_norm_err = err
                if err > quat_tol:
                    acc.quat_unnorm_count += 1
                    if len(acc.quat_samples) < SAMPLE_LIMIT:
                        acc.quat_samples.append(f"splat[{idx}]:norm={norm:.4f}")
        else:
            bad = (
                (0 if isfinite(r0) else 1)
                + (0 if isfinite(r1) else 1)
                + (0 if isfinite(r2) else 1)
                + (0 if isfinite(r3) else 1)
            )
            acc.record_non_finite(idx, "rotation", bad)

    if oc >= 0 and not isfinite(row[oc]):
        acc.record_non_finite(idx, "opacity", 1)

    if dc0c >= 0:
        d0 = row[dc0c]
        d1 = row[dc1c]
        d2 = row[dc2c]
        if not (isfinite(d0) and isfinite(d1) and isfinite(d2)):
            bad = (0 if isfinite(d0) else 1) + (0 if isfinite(d1) else 1) + (0 if isfinite(d2) else 1)
            acc.record_non_finite(idx, "sh_dc", bad)

    if f_rest_cols:
        bad = 0
        for c in f_rest_cols:
            if not isfinite(row[c]):
                bad += 1
        if bad:
            acc.record_non_finite(idx, "sh_rest", bad)


def parse_ply_bytes(
    data: bytes,
    *,
    display_path: str,
    profile: BudgetProfile,
    fast_sample_cap: int | None = None,
) -> ParsedAsset:
    """Parse an ASCII or binary 3DGS `.ply` payload into a ParsedAsset."""
    layout = parse_ply_header_and_layout(data, display_path=display_path)
    vertex_count = layout.vertex_count
    prop_index = layout.prop_index
    f_rest_cols = layout.f_rest_cols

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

    stride = 1
    if fast_sample_cap is not None and fast_sample_cap > 0 and vertex_count > fast_sample_cap:
        stride = max(1, (vertex_count + fast_sample_cap - 1) // fast_sample_cap)

    acc = SplatAccumulator(profile)
    acc.num_splats = vertex_count
    payload = data[layout.header_end :]

    isfinite = math.isfinite
    sqrt = math.sqrt
    exp = math.exp
    quat_tol = profile.quat_norm_tolerance
    log_max_aspect = math.log(max(profile.max_scale_aspect_ratio, 1.0001))
    max_scale_m = profile.max_splat_scale_m
    min_log_scale = profile.min_log_scale

    sampled_count = 0

    if layout.ply_format == "ascii":
        try:
            text_body = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise UnableError("E_CORRUPT_PLY", f"Invalid UTF-8 in ASCII PLY body: {exc}") from exc

        expected_cols = len(layout.vertex_props)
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
            if stride == 1 or (parsed_rows % stride == 0):
                try:
                    vals = [float(tokens[c]) for c in range(expected_cols)]
                except ValueError as exc:
                    raise UnableError(
                        "E_CORRUPT_PLY",
                        f"Non-numeric token in ASCII PLY vertex row {parsed_rows}: {exc}",
                    ) from exc
                _accumulate_row_inlined(
                    acc, vals, parsed_rows, ix, iy, iz,
                    s0c, s1c, s2c, r0c, r1c, r2c, r3c, oc, dc0c, dc1c, dc2c, f_rest_cols,
                    isfinite, sqrt, exp, quat_tol, log_max_aspect, max_scale_m, min_log_scale,
                )
                sampled_count += 1
            parsed_rows += 1

        if parsed_rows < vertex_count:
            raise UnableError(
                "E_TRUNCATED_PLY",
                f"ASCII PLY truncated: header declares {vertex_count} vertices, found {parsed_rows}.",
            )
        format_variant = "ply_ascii"
    else:
        endian = "<" if layout.ply_format == "binary_little_endian" else ">"
        fmt_chars = "".join(PLY_TYPE_MAP[pt][0] for pt, _ in layout.vertex_props)
        row_struct = struct.Struct(endian + fmt_chars)
        row_size = row_struct.size
        expected_bytes = vertex_count * row_size
        if len(payload) < expected_bytes:
            raise UnableError(
                "E_TRUNCATED_PLY",
                f"Binary PLY truncated: expected at least {expected_bytes} payload bytes, got {len(payload)}.",
            )
        mv = memoryview(payload)[:expected_bytes]

        # Hoist fast hot-loop locals for full-scan binary PLYs
        min_x = math.inf
        min_y = math.inf
        min_z = math.inf
        max_x = -math.inf
        max_y = -math.inf
        max_z = -math.inf
        sum_x = 0.0
        sum_y = 0.0
        sum_z = 0.0
        finite_pos = 0
        scale_max_lin = -math.inf
        scale_max_asp = 0.0
        quat_max_err = 0.0
        has_frest = bool(f_rest_cols)
        frest_start = f_rest_cols[0] if has_frest else 0
        frest_end = f_rest_cols[-1] + 1 if has_frest else 0
        # Fast contiguous slice path when f_rest_* columns are packed consecutively
        frest_contiguous = has_frest and (f_rest_cols == tuple(range(frest_start, frest_end)))
        # Precompute max_log_scale so exp() is skipped on clean common splats
        max_log_scale = math.log(max_scale_m)
        min_exp_bound = min_log_scale

        # Track whether we hit an anomaly infrequently so normal rows skip helper calls
        if stride > 1:
            unpack_from = row_struct.unpack_from
            row_iter = ((i, unpack_from(mv, i * row_size)) for i in range(0, vertex_count, stride))
        else:
            row_iter = enumerate(row_struct.iter_unpack(mv))

        # Check fast contiguous SH path using slice bounds
        for idx, row in row_iter:
            sampled_count += 1
            # Inline check if every column is finite in a single C-speed pass? For 59 floats, checking position+scale+rot+opacity+dc+f_rest directly:
            x = row[ix]
            y = row[iy]
            z = row[iz]
            if isfinite(x) and isfinite(y) and isfinite(z):
                finite_pos += 1
                if x < min_x:
                    min_x = x
                if y < min_y:
                    min_y = y
                if z < min_z:
                    min_z = z
                if x > max_x:
                    max_x = x
                if y > max_y:
                    max_y = y
                if z > max_z:
                    max_z = z
                sum_x += x
                sum_y += y
                sum_z += z
            else:
                bad = (0 if isfinite(x) else 1) + (0 if isfinite(y) else 1) + (0 if isfinite(z) else 1)
                acc.record_non_finite(idx, "position", bad)

            if s0c >= 0:
                s0 = row[s0c]
                s1 = row[s1c]
                s2 = row[s2c]
                if isfinite(s0) and isfinite(s1) and isfinite(s2):
                    max_l = s0 if s0 >= s1 else s1
                    if s2 > max_l:
                        max_l = s2
                    min_l = s0 if s0 <= s1 else s1
                    if s2 < min_l:
                        min_l = s2
                    if max_l > scale_max_lin:
                        # Temporarily store max log-scale or convert on demand; convert only when needed
                        if max_l > 50.0:
                            acc.scale_exploded_count += 1
                            acc.scale_max_linear_m = math.inf
                            if len(acc.scale_samples) < SAMPLE_LIMIT:
                                acc.scale_samples.append(f"splat[{idx}]:exploded_log={max_l:.2f}")
                            scale_max_lin = 51.0
                        else:
                            lin_max = exp(max_l)
                            if lin_max > acc.scale_max_linear_m:
                                acc.scale_max_linear_m = lin_max
                            if max_l > max_log_scale:
                                acc.scale_exploded_count += 1
                                if len(acc.scale_samples) < SAMPLE_LIMIT:
                                    acc.scale_samples.append(f"splat[{idx}]:linear={lin_max:.2f}m")
                            scale_max_lin = max_l
                    elif max_l > max_log_scale:
                        acc.scale_exploded_count += 1
                        if len(acc.scale_samples) < SAMPLE_LIMIT:
                            acc.scale_samples.append(f"splat[{idx}]:linear={exp(max_l):.2f}m")
                    if min_l < min_exp_bound:
                        acc.scale_degenerate_count += 1
                        if len(acc.scale_samples) < SAMPLE_LIMIT:
                            acc.scale_samples.append(f"splat[{idx}]:collapsed_log={min_l:.2f}")
                    log_diff = max_l - min_l
                    if log_diff > scale_max_asp:
                        if log_diff > 50.0:
                            acc.scale_aspect_count += 1
                            acc.scale_max_aspect_ratio = math.inf
                            if len(acc.scale_samples) < SAMPLE_LIMIT:
                                acc.scale_samples.append(f"splat[{idx}]:aspect=inf")
                            scale_max_asp = 51.0
                        else:
                            ratio = exp(log_diff)
                            if ratio > acc.scale_max_aspect_ratio:
                                acc.scale_max_aspect_ratio = ratio
                            if log_diff > log_max_aspect:
                                acc.scale_aspect_count += 1
                                if len(acc.scale_samples) < SAMPLE_LIMIT:
                                    acc.scale_samples.append(f"splat[{idx}]:aspect={ratio:.1f}x")
                            scale_max_asp = log_diff
                    elif log_diff > log_max_aspect:
                        acc.scale_aspect_count += 1
                        if len(acc.scale_samples) < SAMPLE_LIMIT:
                            acc.scale_samples.append(f"splat[{idx}]:aspect={exp(log_diff):.1f}x")
                else:
                    bad = (0 if isfinite(s0) else 1) + (0 if isfinite(s1) else 1) + (0 if isfinite(s2) else 1)
                    acc.record_non_finite(idx, "scale", bad)

            if r0c >= 0:
                r0 = row[r0c]
                r1 = row[r1c]
                r2 = row[r2c]
                r3 = row[r3c]
                norm_sq = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3
                if isfinite(norm_sq):
                    if norm_sq <= 1e-12:
                        acc.quat_zero_count += 1
                        if 1.0 > quat_max_err:
                            quat_max_err = 1.0
                        if len(acc.quat_samples) < SAMPLE_LIMIT:
                            acc.quat_samples.append(f"splat[{idx}]:norm=0.0000")
                    else:
                        norm = sqrt(norm_sq)
                        err = norm - 1.0
                        if err < 0.0:
                            err = -err
                        if err > quat_max_err:
                            quat_max_err = err
                        if err > quat_tol:
                            acc.quat_unnorm_count += 1
                            if len(acc.quat_samples) < SAMPLE_LIMIT:
                                acc.quat_samples.append(f"splat[{idx}]:norm={norm:.4f}")
                else:
                    bad = (
                        (0 if isfinite(r0) else 1)
                        + (0 if isfinite(r1) else 1)
                        + (0 if isfinite(r2) else 1)
                        + (0 if isfinite(r3) else 1)
                    )
                    acc.record_non_finite(idx, "rotation", bad)

            if oc >= 0 and not isfinite(row[oc]):
                acc.record_non_finite(idx, "opacity", 1)

            if dc0c >= 0:
                if not (isfinite(row[dc0c]) and isfinite(row[dc1c]) and isfinite(row[dc2c])):
                    bad = (
                        (0 if isfinite(row[dc0c]) else 1)
                        + (0 if isfinite(row[dc1c]) else 1)
                        + (0 if isfinite(row[dc2c]) else 1)
                    )
                    acc.record_non_finite(idx, "sh_dc", bad)

            if has_frest:
                if frest_contiguous:
                    # Fast C-level sum(row[frest_start:frest_end]) trick: NaN/Inf poisons sum -> non-finite!
                    if not isfinite(sum(row[frest_start:frest_end])):
                        bad = 0
                        for v in row[frest_start:frest_end]:
                            if not isfinite(v):
                                bad += 1
                        if bad:
                            acc.record_non_finite(idx, "sh_rest", bad)
                else:
                    bad = 0
                    for c in f_rest_cols:
                        if not isfinite(row[c]):
                            bad += 1
                    if bad:
                        acc.record_non_finite(idx, "sh_rest", bad)

        acc.finite_position_count = finite_pos
        acc._min_x = min_x
        acc._min_y = min_y
        acc._min_z = min_z
        acc._max_x = max_x
        acc._max_y = max_y
        acc._max_z = max_z
        acc._sum_x = sum_x
        acc._sum_y = sum_y
        acc._sum_z = sum_z
        acc.quat_max_norm_err = quat_max_err
        format_variant = "ply_binary_le" if layout.ply_format == "binary_little_endian" else "ply_binary_be"

    meta: dict[str, Any] = {
        "ply_format": layout.ply_format,
        "header_bytes": layout.header_end,
        "property_count": len(layout.vertex_props),
        "has_scale": layout.has_scale,
        "has_rotation": layout.has_rot,
        "has_opacity": layout.has_opacity,
        "has_sh_dc": layout.has_dc,
        "f_rest_count": len(f_rest_cols),
    }
    return ParsedAsset(
        display_path=display_path,
        container="ply",
        format_variant=format_variant,
        file_bytes=len(data),
        decompressed_bytes=len(data),
        num_splats=vertex_count,
        sh_degree=layout.sh_degree,
        health=acc.finalize(),
        pipeline_misuses=[],
        metadata=meta,
        scan_mode="fast_sampled" if stride > 1 else "full",
        sampled_splats=sampled_count,
        sample_stride=stride,
    )
