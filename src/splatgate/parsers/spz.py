"""Pure-stdlib parser for Niantic `.spz` (v1–v3 gzip streams + v4 plaintext header/TOC & extension ILVs)."""

from __future__ import annotations

import math
import struct
from typing import Any

from splatgate import __version__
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
SPZ_MAGIC_BYTES = b"NGSP"
_HEADER_STRUCT = struct.Struct("<IIIBBBB")  # v1-v3: 16 bytes
_HEADER_V4_STRUCT = struct.Struct("<IIIBBBBI12s")  # v4: 32 bytes
_EXT_ILV_STRUCT = struct.Struct("<II")  # v4 ILV: u32 type, u32 byteLength
_TOC_ENTRY_STRUCT = struct.Struct("<QQ")  # v4 TOC: u64 compressedSize, u64 uncompressedSize
_INV_SQRT2_OVER_511 = (1.0 / math.sqrt(2.0)) / 511.0
_QUAT_OVERFLOW_EPS = 1e-4  # Flag sum_sq > 1.0001 beyond tiny float rounding


def _apply_matrix(
    m: tuple[float, ...] | None,
    x: float,
    y: float,
    z: float,
) -> tuple[float, float, float]:
    if m is None:
        return x, y, z
    nx = m[0] * x + m[4] * y + m[8] * z + m[12]
    ny = m[1] * x + m[5] * y + m[9] * z + m[13]
    nz = m[2] * x + m[6] * y + m[10] * z + m[14]
    return nx, ny, nz


def _detect_zstd_backend() -> str | None:
    """Return 'stdlib' (Python 3.14+ compression.zstd), 'zstandard', or None."""
    try:
        from compression import zstd as _stdlib_zstd  # type: ignore[import-not-found]

        _ = _stdlib_zstd
        return "stdlib"
    except ImportError:
        pass
    try:
        import zstandard as _zstandard  # type: ignore[import-not-found]

        _ = _zstandard
        return "zstandard"
    except ImportError:
        return None


def parse_spz_v4_header_and_toc(data: bytes) -> dict[str, Any]:
    """Validate and extract the 32-byte SPZ v4 plaintext header, ILV extensions, and TOC."""
    if len(data) < _HEADER_V4_STRUCT.size:
        raise UnableError(
            "E_CORRUPT_SPZ",
            f"SPZ v4 file truncated before 32-byte header ({len(data)} bytes).",
        )
    magic, version, num_points, sh_degree, fractional_bits, flags, num_streams, toc_offset, reserved = (
        _HEADER_V4_STRUCT.unpack_from(data, 0)
    )
    if magic != SPZ_MAGIC:
        raise UnableError(
            "E_CORRUPT_SPZ",
            f"Invalid SPZ v4 magic 0x{magic:08X} (expected 0x{SPZ_MAGIC:08X} 'NGSP').",
        )
    if version != 4:
        raise UnableError("E_UNSUPPORTED_FORMAT", f"Expected SPZ v4 header, got version {version}.")
    if num_points == 0:
        raise UnableError("E_CORRUPT_SPZ", "SPZ v4 container declares 0 points.")
    if sh_degree not in (0, 1, 2, 3, 4):
        raise UnableError("E_CORRUPT_SPZ", f"Invalid SPZ v4 shDegree {sh_degree} (expected 0..4).")
    if fractional_bits > 24:
        raise UnableError("E_CORRUPT_SPZ", f"Invalid SPZ v4 fractionalBits {fractional_bits} (> 24).")
    if num_streams == 0 or num_streams > 64:
        raise UnableError("E_CORRUPT_SPZ", f"Invalid SPZ v4 numStreams {num_streams} (expected 1..64).")
    if any(b != 0 for b in reserved):
        raise UnableError("E_CORRUPT_SPZ", "Non-zero bytes found in SPZ v4 reserved header region.")
    if toc_offset < _HEADER_V4_STRUCT.size or toc_offset > len(data):
        raise UnableError(
            "E_CORRUPT_SPZ",
            f"Invalid SPZ v4 tocByteOffset {toc_offset} (file length {len(data)}).",
        )

    # Walk optional plaintext ILV extension records in [32, toc_offset)
    extensions: list[dict[str, int]] = []
    pos = _HEADER_V4_STRUCT.size
    while pos < toc_offset:
        if pos + _EXT_ILV_STRUCT.size > toc_offset:
            raise UnableError(
                "E_CORRUPT_SPZ",
                f"Truncated SPZ v4 ILV extension header at byte {pos} (tocByteOffset={toc_offset}).",
            )
        ext_type, ext_len = _EXT_ILV_STRUCT.unpack_from(data, pos)
        pos += _EXT_ILV_STRUCT.size
        if pos + ext_len > toc_offset:
            raise UnableError(
                "E_CORRUPT_SPZ",
                f"SPZ v4 ILV extension payload overflows tocByteOffset (end={pos + ext_len} > {toc_offset}).",
            )
        extensions.append({"type": ext_type, "byte_length": ext_len})
        pos += ext_len

    toc_size = num_streams * _TOC_ENTRY_STRUCT.size
    streams_start = toc_offset + toc_size
    if streams_start > len(data):
        raise UnableError(
            "E_CORRUPT_SPZ",
            f"SPZ v4 TOC truncated: expected {toc_size} bytes at offset {toc_offset}, file has {len(data)} bytes.",
        )

    toc_entries: list[dict[str, int]] = []
    total_compressed = 0
    total_uncompressed = 0
    for idx in range(num_streams):
        comp_sz, uncomp_sz = _TOC_ENTRY_STRUCT.unpack_from(data, toc_offset + idx * _TOC_ENTRY_STRUCT.size)
        toc_entries.append(
            {
                "stream_index": idx,
                "compressed_size": comp_sz,
                "uncompressed_size": uncomp_sz,
            }
        )
        total_compressed += comp_sz
        total_uncompressed += uncomp_sz

    if streams_start + total_compressed > len(data):
        raise UnableError(
            "E_CORRUPT_SPZ",
            f"SPZ v4 stream payloads truncated: TOC declares {total_compressed} compressed bytes "
            f"starting at {streams_start}, but file is only {len(data)} bytes.",
        )

    max_allowed = max(MAX_DECOMPRESSED_FLOOR_BYTES, len(data) * MAX_DECOMPRESSED_RATIO)
    if total_uncompressed > max_allowed:
        raise UnableError(
            "E_DECOMPRESSED_TOO_LARGE",
            f"SPZ v4 TOC declares {total_uncompressed} uncompressed bytes exceeding safety bound ({max_allowed} bytes).",
        )

    return {
        "spz_version": 4,
        "num_points": num_points,
        "sh_degree": sh_degree,
        "fractional_bits": fractional_bits,
        "flags": flags,
        "antialiased": bool(flags & 0x1),
        "has_extensions": bool(flags & 0x2) or bool(extensions),
        "num_streams": num_streams,
        "toc_byte_offset": toc_offset,
        "extension_count": len(extensions),
        "extensions": extensions,
        "toc_entries": toc_entries,
        "total_compressed_stream_bytes": total_compressed,
        "decompressed_bytes": total_uncompressed,
        "expected_decompressed_bytes": total_uncompressed,
    }


def decode_spz_into_accumulator(
    compressed_bytes: bytes,
    *,
    acc: SplatAccumulator,
    index_offset: int = 0,
    world_matrix: tuple[float, ...] | None = None,
    sample_stride: int = 1,
) -> dict[str, Any]:
    """Decode a gzip-compressed Niantic SPZ v1–v3 blob into a SplatAccumulator and return metadata.

    For plaintext-header SPZ v4 (ZSTD parallel streams), parses/validates header, ILV extensions,
    and TOC strictly, and fails closed with `E_ZSTD_UNAVAILABLE` (exit 2) when full ZSTD stream
    decoding is not available in the current pure-stdlib runtime.
    """
    if compressed_bytes[:4] == SPZ_MAGIC_BYTES:
        v4_meta = parse_spz_v4_header_and_toc(compressed_bytes)
        zstd_backend = _detect_zstd_backend()
        backend_note = (
            f"ZSTD codec `{zstd_backend}` detected, but SPZ v4 per-stream attribute decoding is not yet "
            f"enabled in splatgate {__version__}"
            if zstd_backend
            else "full SPZ v4 ZSTD stream decoding requires Python 3.14+ (`compression.zstd`) or optional `zstandard`"
        )
        raise UnableError(
            "E_ZSTD_UNAVAILABLE",
            f"Parsed valid SPZ v4 header & TOC ({v4_meta['num_points']:,} points, SH-{v4_meta['sh_degree']}, "
            f"{v4_meta['num_streams']} streams, {v4_meta['extension_count']} ext record(s), "
            f"{v4_meta['total_compressed_stream_bytes']:,} compressed / "
            f"{v4_meta['decompressed_bytes']:,} uncompressed stream bytes); "
            f"{backend_note}. Refusing to report PASS without inspecting splat geometry/rotations.",
        )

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
        raise UnableError("E_UNSUPPORTED_FORMAT", f"Unsupported SPZ version {version} (supported: 1, 2, 3; v4 header-only).")
    if num_points == 0:
        raise UnableError("E_CORRUPT_SPZ", "SPZ container declares 0 points.")
    if sh_degree not in (0, 1, 2, 3, 4):
        raise UnableError("E_CORRUPT_SPZ", f"Invalid SPZ shDegree {sh_degree} (expected 0..4).")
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
    off += color_len  # uint8 colors -> always finite
    scale_view = mv[off : off + scale_len]
    off += scale_len
    rot_view = mv[off : off + rot_len]
    off += rot_len
    _ = alpha_view

    acc.num_splats += num_points
    stride = max(1, sample_stride)
    indices = range(0, num_points, stride)
    sampled_count = len(indices)

    add_pos = acc.add_position
    add_log_scale = acc.add_log_scale
    add_rot = acc.add_rotation
    sqrt = math.sqrt

    # 1. Positions
    if version == 1:
        unpack_pos = struct.Struct("<eee").unpack_from
        for i in indices:
            px, py, pz = unpack_pos(pos_view, i * 6)
            if world_matrix is not None:
                px, py, pz = _apply_matrix(world_matrix, px, py, pz)
            add_pos(index_offset + i, px, py, pz)
    else:
        inv_scale = 1.0 / float(1 << fractional_bits)
        raw_pos = pos_view.tobytes()
        for i in indices:
            base = i * 9
            ix = raw_pos[base] | (raw_pos[base + 1] << 8) | (raw_pos[base + 2] << 16)
            if ix & 0x800000:
                ix -= 0x1000000
            iy = raw_pos[base + 3] | (raw_pos[base + 4] << 8) | (raw_pos[base + 5] << 16)
            if iy & 0x800000:
                iy -= 0x1000000
            iz = raw_pos[base + 6] | (raw_pos[base + 7] << 8) | (raw_pos[base + 8] << 16)
            if iz & 0x800000:
                iz -= 0x1000000
            px, py, pz = ix * inv_scale, iy * inv_scale, iz * inv_scale
            if world_matrix is not None:
                px, py, pz = _apply_matrix(world_matrix, px, py, pz)
            add_pos(index_offset + i, px, py, pz)

    # 2. Scales (log_scale = byte / 16.0 - 10.0) + saturation diagnostics
    raw_scales = scale_view.tobytes()
    scale_sat_zero = 0
    scale_sat_max = 0
    for i in indices:
        base = i * 3
        b0 = raw_scales[base]
        b1 = raw_scales[base + 1]
        b2 = raw_scales[base + 2]
        if b0 == 0 or b1 == 0 or b2 == 0:
            scale_sat_zero += 1
        if b0 == 255 or b1 == 255 or b2 == 255:
            scale_sat_max += 1
        add_log_scale(index_offset + i, b0 / 16.0 - 10.0, b1 / 16.0 - 10.0, b2 / 16.0 - 10.0)

    # 3. Rotations — track sum_sq > 1.0 packing overflows BEFORE clamping sqrt argument
    quat_overflow_count = 0
    quat_max_sum_sq = 0.0
    if version in (1, 2):
        raw_rot = rot_view.tobytes()
        for i in indices:
            base = i * 3
            qx = raw_rot[base] / 127.5 - 1.0
            qy = raw_rot[base + 1] / 127.5 - 1.0
            qz = raw_rot[base + 2] / 127.5 - 1.0
            sum_sq = qx * qx + qy * qy + qz * qz
            if sum_sq > quat_max_sum_sq:
                quat_max_sum_sq = sum_sq
            if sum_sq > 1.0 + _QUAT_OVERFLOW_EPS:
                quat_overflow_count += 1
                splat_id = index_offset + i
                # Pass qw=0.0 so norm=sqrt(sum_sq) exposes the true magnitude overflow to SG102
                if len(acc.quat_samples) < 8:
                    acc.quat_samples.append(f"splat[{splat_id}]:norm={sqrt(sum_sq):.4f}:spz_overflow(sum_sq={sum_sq:.4f})")
                add_rot(splat_id, 0.0, qx, qy, qz)
                # Deduplicate if add_rot also appended the same splat_id
                prefix = f"splat[{splat_id}]:norm={sqrt(sum_sq):.4f}"
                acc.quat_samples[:] = [s for s in acc.quat_samples if s != prefix]
            else:
                qw = sqrt(1.0 - sum_sq) if sum_sq < 1.0 else 0.0
                add_rot(index_offset + i, qw, qx, qy, qz)
    else:
        unpack_rot = struct.Struct("<I").unpack_from
        for i in indices:
            (packed,) = unpack_rot(rot_view, i * 4)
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
            if sum_sq > quat_max_sum_sq:
                quat_max_sum_sq = sum_sq
            if sum_sq > 1.0 + _QUAT_OVERFLOW_EPS:
                quat_overflow_count += 1
                splat_id = index_offset + i
                comps[largest_idx] = 0.0
                if len(acc.quat_samples) < 8:
                    acc.quat_samples.append(f"splat[{splat_id}]:norm={sqrt(sum_sq):.4f}:spz_overflow(sum_sq={sum_sq:.4f})")
                add_rot(splat_id, comps[0], comps[1], comps[2], comps[3])
                prefix = f"splat[{splat_id}]:norm={sqrt(sum_sq):.4f}"
                acc.quat_samples[:] = [s for s in acc.quat_samples if s != prefix]
            else:
                comps[largest_idx] = sqrt(1.0 - sum_sq) if sum_sq < 1.0 else 0.0
                add_rot(index_offset + i, comps[0], comps[1], comps[2], comps[3])

    return {
        "spz_version": version,
        "num_points": num_points,
        "sampled_points": sampled_count,
        "sample_stride": stride,
        "sh_degree": sh_degree,
        "fractional_bits": fractional_bits,
        "flags": flags,
        "antialiased": bool(flags & 0x1),
        "decompressed_bytes": len(raw),
        "expected_decompressed_bytes": expected_len,
        "spz_quat_overflow_count": quat_overflow_count,
        "spz_quat_max_sum_sq": round(quat_max_sum_sq, 6),
        "spz_scale_sat_zero_count": scale_sat_zero,
        "spz_scale_sat_max_count": scale_sat_max,
    }


def parse_spz_bytes(
    data: bytes,
    *,
    display_path: str,
    profile: BudgetProfile,
    fast_sample_cap: int | None = None,
) -> ParsedAsset:
    """Parse a standalone `.spz` container into a ParsedAsset."""
    if data[:4] == SPZ_MAGIC_BYTES:
        v4_meta = parse_spz_v4_header_and_toc(data)
        zstd_backend = _detect_zstd_backend()
        backend_note = (
            f"ZSTD codec `{zstd_backend}` detected, but SPZ v4 per-stream attribute decoding is not yet "
            f"enabled in splatgate {__version__}"
            if zstd_backend
            else "full SPZ v4 ZSTD stream decoding requires Python 3.14+ (`compression.zstd`) or optional `zstandard`"
        )
        raise UnableError(
            "E_ZSTD_UNAVAILABLE",
            f"Parsed valid SPZ v4 header & TOC ({v4_meta['num_points']:,} points, SH-{v4_meta['sh_degree']}, "
            f"{v4_meta['num_streams']} streams, {v4_meta['extension_count']} ext record(s), "
            f"{v4_meta['total_compressed_stream_bytes']:,} compressed / "
            f"{v4_meta['decompressed_bytes']:,} uncompressed stream bytes); "
            f"{backend_note}. Refusing to report PASS without inspecting splat geometry/rotations.",
        )

    # Peek num_points if fast_sample_cap requested (decompress once inside decode_spz_into_accumulator)
    stride = 1
    if fast_sample_cap is not None and fast_sample_cap > 0:
        # Read only header bytes safely to determine stride without decompressing twice
        import zlib

        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            head_raw = dec.decompress(data, _HEADER_STRUCT.size)
        except zlib.error:
            head_raw = b""
        if len(head_raw) >= _HEADER_STRUCT.size:
            _, _, peek_points, _, _, _, _ = _HEADER_STRUCT.unpack_from(head_raw, 0)
            if peek_points > fast_sample_cap:
                stride = max(1, (peek_points + fast_sample_cap - 1) // fast_sample_cap)

    acc = SplatAccumulator(profile)
    meta = decode_spz_into_accumulator(data, acc=acc, index_offset=0, sample_stride=stride)
    sampled = int(meta["sampled_points"])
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
        scan_mode="fast_sampled" if stride > 1 else "full",
        sampled_splats=sampled,
        sample_stride=stride,
    )
