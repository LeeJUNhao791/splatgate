"""Pure-stdlib parser for Niantic `.spz` (versions 1, 2, and 3) Gaussian Splatting containers."""

from __future__ import annotations

import math
import struct
from typing import Any

from splatgate.contracts import BudgetProfile
from splatgate.errors import UnableError
from splatgate.models import (
    ParsedAsset,
    SH_REST_COEFFS_PER_CHANNEL,
    SplatAccumulator,
)
from splatgate.safety import (
    MAX_DECOMPRESSED_FLOOR_BYTES,
    MAX_DECOMPRESSED_RATIO,
    decompress_gzip_bounded,
)

SPZ_MAGIC = 0x5053474E  # Little-endian ASCII "NGSP"
_HEADER_STRUCT = struct.Struct("<IIIBBBB")
_INV_SQRT2_OVER_511 = (1.0 / math.sqrt(2.0)) / 511.0


def _apply_matrix(
    m: tuple[float, ...] | None,
    x: float,
    y: float,
    z: float,
) -> tuple[float, float, float]:
    if m is None:
        return x, y, z
    # Column-major glTF 4x4 matrix
    nx = m[0] * x + m[4] * y + m[8] * z + m[12]
    ny = m[1] * x + m[5] * y + m[9] * z + m[13]
    nz = m[2] * x + m[6] * y + m[10] * z + m[14]
    return nx, ny, nz


def decode_spz_into_accumulator(
    compressed_bytes: bytes,
    *,
    acc: SplatAccumulator,
    index_offset: int = 0,
    world_matrix: tuple[float, ...] | None = None,
) -> dict[str, Any]:
    """Decode a gzip-compressed Niantic SPZ blob into a SplatAccumulator and return header metadata."""
    max_decomp = max(MAX_DECOMPRESSED_FLOOR_BYTES, len(compressed_bytes) * MAX_DECOMPRESSED_RATIO)
    raw = decompress_gzip_bounded(compressed_bytes, max_decompressed_bytes=max_decomp)

    if len(raw) < _HEADER_STRUCT.size:
        raise UnableError("E_CORRUPT_SPZ", f"SPZ stream truncated before 16-byte header ({len(raw)} bytes).")

    magic, version, num_points, sh_degree, fractional_bits, flags, reserved = _HEADER_STRUCT.unpack_from(raw, 0)
    if magic != SPZ_MAGIC:
        raise UnableError(
            "E_CORRUPT_SPZ",
            f"Invalid SPZ magic 0x{magic:08X} (expected 0x{SPZ_MAGIC:08X} 'NGSP').",
        )
    if version not in (1, 2, 3):
        raise UnableError("E_UNSUPPORTED_FORMAT", f"Unsupported SPZ version {version} (supported: 1, 2, 3).")
    if num_points == 0:
        raise UnableError("E_CORRUPT_SPZ", "SPZ container declares 0 points.")
    if sh_degree not in (0, 1, 2, 3):
        raise UnableError("E_CORRUPT_SPZ", f"Invalid SPZ shDegree {sh_degree} (expected 0..3).")
    if reserved != 0:
        raise UnableError("E_CORRUPT_SPZ", f"Non-zero SPZ reserved header byte: {reserved}.")
    if version in (2, 3) and fractional_bits > 24:
        raise UnableError("E_CORRUPT_SPZ", f"Invalid SPZ fractionalBits {fractional_bits} (> 24).")

    pos_stride = 6 if version == 1 else 9
    rot_stride = 3 if version in (1, 2) else 4
    sh_dim = SH_REST_COEFFS_PER_CHANNEL[sh_degree]
    sh_stride = sh_dim * 3

    pos_len = num_points * pos_stride
    alpha_len = num_points
    color_len = num_points * 3
    scale_len = num_points * 3
    rot_len = num_points * rot_stride
    sh_len = num_points * sh_stride
    expected_len = _HEADER_STRUCT.size + pos_len + alpha_len + color_len + scale_len + rot_len + sh_len

    if len(raw) < expected_len:
        raise UnableError(
            "E_CORRUPT_SPZ",
            f"SPZ stream truncated: expected {expected_len} decompressed bytes for {num_points} points (v{version}, SH-{sh_degree}), got {len(raw)}.",
        )

    mv = memoryview(raw)
    off = _HEADER_STRUCT.size
    pos_view = mv[off : off + pos_len]
    off += pos_len
    alpha_view = mv[off : off + alpha_len]
    off += alpha_len
    # colors (3 bytes/point) are uint8 -> always finite
    off += color_len
    scale_view = mv[off : off + scale_len]
    off += scale_len
    rot_view = mv[off : off + rot_len]
    off += rot_len
    # sh bytes (uint8) -> always finite; validated length above

    acc.num_splats += num_points

    # 1. Positions
    if version == 1:
        pos_struct = struct.Struct("<eee")
        for i, (px, py, pz) in enumerate(pos_struct.iter_unpack(pos_view)):
            tx, ty, tz = _apply_matrix(world_matrix, float(px), float(py), float(pz))
            acc.add_position(index_offset + i, tx, ty, tz)
    else:
        inv_scale = 1.0 / float(1 << fractional_bits)
        raw_pos = pos_view.tobytes()
        for i in range(num_points):
            base = i * 9
            b0, b1, b2, b3, b4, b5, b6, b7, b8 = raw_pos[base : base + 9]
            ix = b0 | (b1 << 8) | (b2 << 16)
            if ix & 0x800000:
                ix -= 0x1000000
            iy = b3 | (b4 << 8) | (b5 << 16)
            if iy & 0x800000:
                iy -= 0x1000000
            iz = b6 | (b7 << 8) | (b8 << 16)
            if iz & 0x800000:
                iz -= 0x1000000
            tx, ty, tz = _apply_matrix(world_matrix, ix * inv_scale, iy * inv_scale, iz * inv_scale)
            acc.add_position(index_offset + i, tx, ty, tz)

    # 2. Alphas (uint8 -> always finite, still iterate bounds sanity via length check)
    _ = alpha_view

    # 3. Scales (log_scale = byte / 16.0 - 10.0)
    raw_scales = scale_view.tobytes()
    for i in range(num_points):
        base = i * 3
        s0 = raw_scales[base] / 16.0 - 10.0
        s1 = raw_scales[base + 1] / 16.0 - 10.0
        s2 = raw_scales[base + 2] / 16.0 - 10.0
        acc.add_log_scale(index_offset + i, s0, s1, s2)

    # 4. Rotations
    if version in (1, 2):
        raw_rot = rot_view.tobytes()
        for i in range(num_points):
            base = i * 3
            qx = raw_rot[base] / 127.5 - 1.0
            qy = raw_rot[base + 1] / 127.5 - 1.0
            qz = raw_rot[base + 2] / 127.5 - 1.0
            sum_sq = qx * qx + qy * qy + qz * qz
            qw = math.sqrt(max(0.0, 1.0 - sum_sq))
            acc.add_rotation(index_offset + i, qw, qx, qy, qz)
    else:
        rot_struct = struct.Struct("<I")
        for i, (packed,) in enumerate(rot_struct.iter_unpack(rot_view)):
            largest_idx = (packed >> 30) & 0x3
            comps = [0.0, 0.0, 0.0, 0.0]
            sum_sq = 0.0
            rem = packed
            for c_idx in range(3, -1, -1):
                if c_idx == largest_idx:
                    continue
                mag = rem & 0x1FF
                neg = (rem >> 9) & 0x1
                val = mag * _INV_SQRT2_OVER_511
                if neg:
                    val = -val
                comps[c_idx] = val
                sum_sq += val * val
                rem >>= 10
            comps[largest_idx] = math.sqrt(max(0.0, 1.0 - sum_sq))
            acc.add_rotation(index_offset + i, comps[0], comps[1], comps[2], comps[3])

    return {
        "spz_version": version,
        "num_points": num_points,
        "sh_degree": sh_degree,
        "fractional_bits": fractional_bits,
        "flags": flags,
        "antialiased": bool(flags & 0x1),
        "decompressed_bytes": len(raw),
        "expected_decompressed_bytes": expected_len,
    }


def parse_spz_bytes(
    data: bytes,
    *,
    display_path: str,
    profile: BudgetProfile,
) -> ParsedAsset:
    """Parse a standalone `.spz` container into a ParsedAsset."""
    acc = SplatAccumulator(profile)
    meta = decode_spz_into_accumulator(data, acc=acc, index_offset=0)
    return ParsedAsset(
        display_path=display_path,
        container="spz",
        format_variant=f"spz_v{meta['spz_version']}",
        file_bytes=len(data),
        decompressed_bytes=int(meta["decompressed_bytes"]),
        num_splats=int(meta["num_points"]),
        sh_degree=int(meta["sh_degree"]),
        health=acc.finalize(),
        pipeline_misuses=[],
        metadata=meta,
    )
