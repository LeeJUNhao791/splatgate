"""Pure-stdlib parser for `.glb` and `.gltf` assets containing `KHR_gaussian_splatting`."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import re
import struct
from typing import Any
from urllib.parse import unquote

from splatgate.contracts import BudgetProfile
from splatgate.errors import UnableError
from splatgate.models import ParsedAsset, PipelineMisuse, SplatAccumulator
from splatgate.parsers.spz import decode_spz_into_accumulator
from splatgate.safety import DEFAULT_MAX_FILE_BYTES, read_bytes_bounded

GLB_MAGIC = b"glTF"
GLB_CHUNK_JSON = 0x4E4F534A
GLB_CHUNK_BIN = 0x004E4942

_COMPONENT_FORMAT: dict[int, tuple[str, int]] = {
    5120: ("b", 1),  # BYTE
    5121: ("B", 1),  # UNSIGNED_BYTE
    5122: ("h", 2),  # SHORT
    5123: ("H", 2),  # UNSIGNED_SHORT
    5125: ("I", 4),  # UNSIGNED_INT
    5126: ("f", 4),  # FLOAT
}

_TYPE_COMPONENTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

_SH_ATTR_RE = re.compile(r"^(?:KHR_gaussian_splatting:|_)?SH_DEGREE_([0-4])_COEF_(\d+)$")
_SPLAT_TEX_NAME_RE = re.compile(r"(?i)(?:^|[^a-z])(?:sh|spherical.?harm|cov|covariance|splat|gaussian|scale|rot)")
_LOSSY_MIME_OR_EXT = ("image/ktx2", "image/basis", "image/jpeg", "image/webp", ".ktx2", ".basis", ".jpg", ".jpeg", ".webp")

_IDENTITY_MAT4: tuple[float, ...] = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def _mat4_mul(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, ...]:
    out = [0.0] * 16
    for col in range(4):
        for row in range(4):
            out[col * 4 + row] = (
                a[0 * 4 + row] * b[col * 4 + 0]
                + a[1 * 4 + row] * b[col * 4 + 1]
                + a[2 * 4 + row] * b[col * 4 + 2]
                + a[3 * 4 + row] * b[col * 4 + 3]
            )
    return tuple(out)


def _node_local_matrix(node: dict[str, Any]) -> tuple[float, ...]:
    if "matrix" in node and isinstance(node["matrix"], list) and len(node["matrix"]) == 16:
        return tuple(float(v) for v in node["matrix"])
    tx, ty, tz = (float(v) for v in node.get("translation", [0.0, 0.0, 0.0]))
    rx, ry, rz, rw = (float(v) for v in node.get("rotation", [0.0, 0.0, 0.0, 1.0]))
    sx, sy, sz = (float(v) for v in node.get("scale", [1.0, 1.0, 1.0]))
    xx, yy, zz = rx * rx, ry * ry, rz * rz
    xy, xz, yz = rx * ry, rx * rz, ry * rz
    wx, wy, wz = rw * rx, rw * ry, rw * rz
    return (
        (1.0 - 2.0 * (yy + zz)) * sx,
        (2.0 * (xy + wz)) * sx,
        (2.0 * (xz - wy)) * sx,
        0.0,
        (2.0 * (xy - wz)) * sy,
        (1.0 - 2.0 * (xx + zz)) * sy,
        (2.0 * (yz + wx)) * sy,
        0.0,
        (2.0 * (xz + wy)) * sz,
        (2.0 * (yz - wx)) * sz,
        (1.0 - 2.0 * (xx + yy)) * sz,
        0.0,
        tx,
        ty,
        tz,
        1.0,
    )


def _mesh_world_matrices(doc: dict[str, Any]) -> dict[int, list[tuple[float, ...]]]:
    nodes = doc.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        return {}
    child_set: set[int] = set()
    for n in nodes:
        if isinstance(n, dict):
            for c in n.get("children", []):
                if isinstance(c, int):
                    child_set.add(c)

    scenes = doc.get("scenes")
    roots: list[int] = []
    if isinstance(scenes, list) and scenes:
        scene_idx = doc.get("scene", 0)
        if not isinstance(scene_idx, int) or not (0 <= scene_idx < len(scenes)):
            scene_idx = 0
        sc = scenes[scene_idx]
        if isinstance(sc, dict) and isinstance(sc.get("nodes"), list):
            roots = [i for i in sc["nodes"] if isinstance(i, int)]
    if not roots:
        roots = [i for i in range(len(nodes)) if i not in child_set]

    result: dict[int, list[tuple[float, ...]]] = {}

    def walk(idx: int, parent_m: tuple[float, ...], depth: int) -> None:
        if depth > 64 or not (0 <= idx < len(nodes)):
            return
        node = nodes[idx]
        if not isinstance(node, dict):
            return
        world = _mat4_mul(parent_m, _node_local_matrix(node))
        mesh_idx = node.get("mesh")
        if isinstance(mesh_idx, int):
            result.setdefault(mesh_idx, []).append(world)
        for child in node.get("children", []):
            if isinstance(child, int):
                walk(child, world, depth + 1)

    for r in roots:
        walk(r, _IDENTITY_MAT4, 0)
    return result


def _transform_point(m: tuple[float, ...], x: float, y: float, z: float) -> tuple[float, float, float]:
    return (
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
    )


def _decode_glb(data: bytes) -> tuple[dict[str, Any], bytes]:
    if len(data) < 20 or data[:4] != GLB_MAGIC:
        raise UnableError("E_CORRUPT_GLB", "Invalid GLB header magic (expected 'glTF').")
    version, total_len = struct.unpack_from("<II", data, 4)
    if version != 2:
        raise UnableError("E_UNSUPPORTED_FORMAT", f"Unsupported glTF version {version} (expected 2).")
    if total_len > len(data) or total_len < 20:
        raise UnableError("E_CORRUPT_GLB", f"Corrupt GLB length ({total_len} vs {len(data)} file bytes).")

    off = 12
    json_chunk: bytes | None = None
    bin_chunk = b""
    while off + 8 <= total_len:
        chunk_len, chunk_type = struct.unpack_from("<II", data, off)
        off += 8
        if off + chunk_len > total_len:
            raise UnableError("E_CORRUPT_GLB", "GLB chunk extends past container boundary.")
        chunk_data = data[off : off + chunk_len]
        off += chunk_len
        if chunk_type == GLB_CHUNK_JSON and json_chunk is None:
            json_chunk = chunk_data
        elif chunk_type == GLB_CHUNK_BIN and not bin_chunk:
            bin_chunk = chunk_data

    if json_chunk is None:
        raise UnableError("E_CORRUPT_GLB", "GLB container is missing JSON chunk.")
    try:
        doc = json.loads(json_chunk.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UnableError("E_CORRUPT_GLB", f"Invalid JSON chunk in GLB: {exc}") from exc
    if not isinstance(doc, dict):
        raise UnableError("E_CORRUPT_GLB", "GLB JSON root must be an object.")
    return doc, bin_chunk


def _load_buffers(
    doc: dict[str, Any],
    *,
    bin_chunk: bytes,
    base_dir: Path | None,
    max_file_bytes: int,
) -> tuple[list[bytes], int]:
    buffers_spec = doc.get("buffers", [])
    if not isinstance(buffers_spec, list):
        raise UnableError("E_CORRUPT_GLTF", "glTF `buffers` must be a list.")

    buffers: list[bytes] = []
    external_bytes = 0
    for idx, buf_def in enumerate(buffers_spec):
        if not isinstance(buf_def, dict):
            raise UnableError("E_CORRUPT_GLTF", f"Malformed glTF buffer entry {idx}.")
        uri = buf_def.get("uri")
        if uri is None:
            if idx == 0 and bin_chunk:
                buffers.append(bin_chunk)
            else:
                buffers.append(b"")
            continue
        if not isinstance(uri, str):
            raise UnableError("E_CORRUPT_GLTF", f"Invalid buffer[{idx}].uri type.")
        if uri.startswith("data:"):
            comma = uri.find(",")
            if comma == -1:
                raise UnableError("E_CORRUPT_GLTF", f"Malformed data URI in buffer[{idx}].")
            header = uri[:comma]
            payload = uri[comma + 1 :]
            if ";base64" in header:
                try:
                    raw = base64.b64decode(payload, validate=True)
                except Exception as exc:
                    raise UnableError("E_CORRUPT_GLTF", f"Invalid base64 buffer[{idx}]: {exc}") from exc
            else:
                raw = unquote(payload).encode("utf-8")
            buffers.append(raw)
        else:
            if "://" in uri:
                raise UnableError("E_UNSUPPORTED_URI", f"Remote buffer URI is disallowed in offline mode: {uri}")
            if base_dir is None:
                raise UnableError("E_CORRUPT_GLTF", f"External buffer URI `{uri}` cannot be resolved without a file directory.")
            decoded_uri = unquote(uri)
            if Path(decoded_uri).is_absolute():
                raise UnableError("E_PATH_TRAVERSAL", f"Absolute buffer URI disallowed in glTF: {decoded_uri}")
            buf_path = base_dir / decoded_uri
            _, raw = read_bytes_bounded(
                buf_path,
                max_bytes=max_file_bytes,
                root=base_dir,
                label=f"glTF external buffer[{idx}]",
            )
            external_bytes += len(raw)
            buffers.append(raw)
    return buffers, external_bytes


def _slice_buffer_view(doc: dict[str, Any], buffers: list[bytes], bv_idx: int) -> tuple[memoryview, int]:
    bvs = doc.get("bufferViews", [])
    if not isinstance(bvs, list) or not (0 <= bv_idx < len(bvs)):
        raise UnableError("E_CORRUPT_GLTF", f"Invalid bufferView index {bv_idx}.")
    bv = bvs[bv_idx]
    buf_idx = bv.get("buffer")
    if not isinstance(buf_idx, int) or not (0 <= buf_idx < len(buffers)):
        raise UnableError("E_CORRUPT_GLTF", f"Invalid buffer index {buf_idx} in bufferView[{bv_idx}].")
    buf = buffers[buf_idx]
    byte_offset = int(bv.get("byteOffset", 0))
    byte_length = int(bv.get("byteLength", 0))
    byte_stride = int(bv.get("byteStride", 0))
    if byte_offset < 0 or byte_length < 0 or byte_offset + byte_length > len(buf):
        raise UnableError("E_CORRUPT_GLTF", f"bufferView[{bv_idx}] out of buffer bounds.")
    return memoryview(buf)[byte_offset : byte_offset + byte_length], byte_stride


def _read_accessor_floats(
    doc: dict[str, Any],
    buffers: list[bytes],
    accessor_idx: int,
) -> list[tuple[float, ...]] | None:
    accessors = doc.get("accessors", [])
    if not isinstance(accessors, list) or not (0 <= accessor_idx < len(accessors)):
        raise UnableError("E_CORRUPT_GLTF", f"Invalid accessor index {accessor_idx}.")
    acc = accessors[accessor_idx]
    if "bufferView" not in acc:
        return None
    count = int(acc.get("count", 0))
    comp_type = int(acc.get("componentType", 0))
    acc_type = str(acc.get("type", ""))
    if comp_type not in _COMPONENT_FORMAT or acc_type not in _TYPE_COMPONENTS:
        raise UnableError("E_CORRUPT_GLTF", f"Unsupported accessor[{accessor_idx}] type/componentType.")
    fmt_char, comp_size = _COMPONENT_FORMAT[comp_type]
    num_comps = _TYPE_COMPONENTS[acc_type]
    elem_size = comp_size * num_comps

    bv_mem, stride = _slice_buffer_view(doc, buffers, int(acc["bufferView"]))
    acc_offset = int(acc.get("byteOffset", 0))
    if stride == 0:
        stride = elem_size
    if stride < elem_size or acc_offset < 0:
        raise UnableError("E_CORRUPT_GLTF", f"Invalid stride/offset in accessor[{accessor_idx}].")
    needed = acc_offset + (count - 1) * stride + elem_size if count > 0 else acc_offset
    if needed > len(bv_mem):
        raise UnableError("E_CORRUPT_GLTF", f"accessor[{accessor_idx}] exceeds bufferView bounds.")

    elem_struct = struct.Struct("<" + fmt_char * num_comps)
    normalized = bool(acc.get("normalized", False))

    def norm_val(v: float) -> float:
        if not normalized:
            return float(v)
        if comp_type == 5121:  # UNSIGNED_BYTE
            return float(v) / 255.0
        if comp_type == 5120:  # BYTE
            return max(float(v) / 127.0, -1.0)
        if comp_type == 5123:  # UNSIGNED_SHORT
            return float(v) / 65535.0
        if comp_type == 5122:  # SHORT
            return max(float(v) / 32767.0, -1.0)
        return float(v)

    if stride == elem_size and not normalized:
        view = bv_mem[acc_offset : acc_offset + count * elem_size]
        return [tuple(float(x) for x in tup) for tup in elem_struct.iter_unpack(view)]

    out: list[tuple[float, ...]] = []
    for i in range(count):
        pos = acc_offset + i * stride
        tup = elem_struct.unpack_from(bv_mem, pos)
        out.append(tuple(norm_val(x) for x in tup))
    return out


def _is_splat_primitive(prim: dict[str, Any]) -> bool:
    exts = prim.get("extensions")
    if isinstance(exts, dict):
        if (
            "KHR_gaussian_splatting" in exts
            or "KHR_gaussian_splatting_compression_spz" in exts
            or "KHR_gaussian_splatting_compression_spz_2" in exts
        ):
            return True
    attrs = prim.get("attributes")
    if isinstance(attrs, dict):
        for k in attrs:
            if k.startswith("KHR_gaussian_splatting:"):
                return True
        if "_SCALE" in attrs and "_ROTATION" in attrs:
            return True
    return False


def _find_spz_buffer_view(prim: dict[str, Any]) -> int | None:
    exts = prim.get("extensions")
    if not isinstance(exts, dict):
        return None
    for ext_name in ("KHR_gaussian_splatting_compression_spz", "KHR_gaussian_splatting_compression_spz_2"):
        if ext_name in exts and isinstance(exts[ext_name], dict) and "bufferView" in exts[ext_name]:
            return int(exts[ext_name]["bufferView"])
    khr = exts.get("KHR_gaussian_splatting")
    if isinstance(khr, dict):
        nested = khr.get("extensions")
        if isinstance(nested, dict):
            for ext_name in ("KHR_gaussian_splatting_compression_spz", "KHR_gaussian_splatting_compression_spz_2"):
                if ext_name in nested and isinstance(nested[ext_name], dict) and "bufferView" in nested[ext_name]:
                    return int(nested[ext_name]["bufferView"])
    return None


def _collect_texture_indices(obj: Any, out: set[int]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "index" and isinstance(v, int):
                out.add(v)
            else:
                _collect_texture_indices(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_texture_indices(item, out)


def _describe_lossy_texture(doc: dict[str, Any], tex_idx: int) -> str | None:
    textures = doc.get("textures", [])
    images = doc.get("images", [])
    if not isinstance(textures, list) or not (0 <= tex_idx < len(textures)):
        return None
    tex = textures[tex_idx]
    if not isinstance(tex, dict):
        return None
    tex_exts = tex.get("extensions", {})
    reasons: list[str] = []
    img_idx = tex.get("source")
    if isinstance(tex_exts, dict) and "KHR_texture_basisu" in tex_exts:
        reasons.append("KHR_texture_basisu (KTX2/ETC1S/UASTC)")
        basisu = tex_exts["KHR_texture_basisu"]
        if isinstance(basisu, dict) and isinstance(basisu.get("source"), int):
            img_idx = basisu["source"]

    img_label = tex.get("name", f"texture[{tex_idx}]")
    if isinstance(images, list) and isinstance(img_idx, int) and 0 <= img_idx < len(images):
        img = images[img_idx]
        if isinstance(img, dict):
            mime = str(img.get("mimeType", "")).lower()
            uri = str(img.get("uri", "")).lower()
            name = str(img.get("name", ""))
            if name:
                img_label = name
            elif uri and not uri.startswith("data:"):
                img_label = uri
            for marker in _LOSSY_MIME_OR_EXT:
                if marker in mime or uri.endswith(marker):
                    if marker not in " ".join(reasons).lower():
                        reasons.append(marker)
    if reasons:
        return f"{img_label} ({', '.join(reasons)})"
    return None


def parse_gltf_or_glb(
    data: bytes,
    *,
    asset_path: Path | None,
    display_path: str,
    is_glb: bool,
    profile: BudgetProfile,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> ParsedAsset:
    """Parse a `.glb` or `.gltf` asset with `KHR_gaussian_splatting` primitives."""
    if is_glb:
        doc, bin_chunk = _decode_glb(data)
    else:
        try:
            doc = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise UnableError("E_CORRUPT_GLTF", f"Invalid UTF-8 JSON in glTF asset: {exc}") from exc
        if not isinstance(doc, dict):
            raise UnableError("E_CORRUPT_GLTF", "glTF JSON root must be an object.")
        bin_chunk = b""

    base_dir = asset_path.parent if asset_path is not None else None
    buffers, external_bytes = _load_buffers(
        doc,
        bin_chunk=bin_chunk,
        base_dir=base_dir,
        max_file_bytes=max_file_bytes,
    )

    meshes = doc.get("meshes", [])
    if not isinstance(meshes, list):
        raise UnableError("E_CORRUPT_GLTF", "glTF `meshes` field must be a list.")

    world_mats = _mesh_world_matrices(doc)
    acc = SplatAccumulator(profile)
    misuses: list[PipelineMisuse] = []
    splat_prims = 0
    pbr_prims = 0
    max_sh_degree = 0
    used_embedded_spz = False
    total_decompressed = len(data) + external_bytes
    flagged_tex_indices: set[int] = set()
    missing_position_bounds_locs: list[str] = []

    for m_idx, mesh in enumerate(meshes):
        if not isinstance(mesh, dict):
            continue
        mesh_name = str(mesh.get("name", f"mesh[{m_idx}]"))
        matrices = world_mats.get(m_idx, [_IDENTITY_MAT4])
        # Use primary instance transform for geometry health stats to avoid double-counting shared mesh VRAM
        world_m = matrices[0]
        prims = mesh.get("primitives", [])
        if not isinstance(prims, list):
            continue

        for p_idx, prim in enumerate(prims):
            if not isinstance(prim, dict):
                continue
            if not _is_splat_primitive(prim):
                pbr_prims += 1
                continue

            splat_prims += 1
            loc = f"{mesh_name}.primitive[{p_idx}]"
            prim_exts = prim.get("extensions", {}) if isinstance(prim.get("extensions"), dict) else {}

            # SG204 check 1: KHR_draco_mesh_compression attached to a splat primitive
            if "KHR_draco_mesh_compression" in prim_exts:
                misuses.append(
                    PipelineMisuse(
                        kind="draco_on_splat",
                        location=loc,
                        message=(
                            f"`KHR_draco_mesh_compression` is attached to `KHR_gaussian_splatting` primitive `{loc}`."
                        ),
                        detail=(
                            "Draco triangle-mesh quantization/reordering corrupts Gaussian covariance, quaternion rotations, "
                            "and SH alignment."
                        ),
                        remediation=(
                            "Remove `KHR_draco_mesh_compression` from splat primitives (keep Draco for PBR meshes only) "
                            "and compress Gaussian splats with `KHR_gaussian_splatting_compression_spz` (`.spz`)."
                        ),
                    )
                )

            # SG204 check 2: KTX2/ETC1S/UASTC/lossy texture mapped onto a splat primitive or its material
            tex_refs: set[int] = set()
            mat_idx = prim.get("material")
            materials = doc.get("materials", [])
            if isinstance(mat_idx, int) and isinstance(materials, list) and 0 <= mat_idx < len(materials):
                _collect_texture_indices(materials[mat_idx], tex_refs)
            _collect_texture_indices(prim_exts.get("KHR_gaussian_splatting"), tex_refs)
            for t_idx in sorted(tex_refs):
                desc = _describe_lossy_texture(doc, t_idx)
                if desc:
                    flagged_tex_indices.add(t_idx)
                    misuses.append(
                        PipelineMisuse(
                            kind="ktx2_lossy_on_splat",
                            location=loc,
                            message=(
                                f"Lossy/KTX2 texture `{desc}` is mapped onto `KHR_gaussian_splatting` primitive `{loc}`."
                            ),
                            detail=(
                                "Block-compressed ETC1S/UASTC/KTX2 or lossy image textures introduce artifacts when "
                                "storing floating-point SH coefficients, scales, or covariance attributes."
                            ),
                            remediation=(
                                "Store Gaussian SH/covariance attributes in SPZ (`KHR_gaussian_splatting_compression_spz`) "
                                "or structured typed buffers; reserve KTX2/ETC1S textures for PBR mesh materials only."
                            ),
                        )
                    )

            # Decode embedded SPZ if present
            spz_bv = _find_spz_buffer_view(prim)
            if spz_bv is not None:
                used_embedded_spz = True
                bv_mem, _ = _slice_buffer_view(doc, buffers, spz_bv)
                spz_meta = decode_spz_into_accumulator(
                    bv_mem.tobytes(),
                    acc=acc,
                    index_offset=acc.num_splats,
                    world_matrix=world_m,
                )
                max_sh_degree = max(max_sh_degree, int(spz_meta["sh_degree"]))
                total_decompressed += int(spz_meta["decompressed_bytes"]) - len(bv_mem)
                continue

            # Otherwise parse uncompressed KHR_gaussian_splatting accessors
            attrs = prim.get("attributes", {})
            if not isinstance(attrs, dict) or "POSITION" not in attrs:
                raise UnableError(
                    "E_CORRUPT_GLTF",
                    f"Splat primitive `{loc}` has neither embedded SPZ nor `POSITION` attribute.",
                )

            pos_idx = int(attrs["POSITION"])
            accessors = doc.get("accessors", [])
            if not (0 <= pos_idx < len(accessors)):
                raise UnableError("E_CORRUPT_GLTF", f"Invalid POSITION accessor {pos_idx} in `{loc}`.")
            pos_acc_def = accessors[pos_idx]
            point_count = int(pos_acc_def.get("count", 0))
            if point_count <= 0:
                raise UnableError("E_CORRUPT_GLTF", f"Splat primitive `{loc}` declares 0 positions.")

            # Track whether uncompressed KHR_gaussian_splatting POSITION accessor declares valid min/max bounds
            raw_min = pos_acc_def.get("min")
            raw_max = pos_acc_def.get("max")
            has_valid_bounds = (
                isinstance(raw_min, list)
                and len(raw_min) == 3
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in raw_min)
                and isinstance(raw_max, list)
                and len(raw_max) == 3
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in raw_max)
            )
            if not has_valid_bounds:
                missing_position_bounds_locs.append(loc)

            # Determine SH degree from attribute keys
            sh_attr_indices: list[tuple[int, int]] = []
            for attr_key, attr_acc_idx in attrs.items():
                m_sh = _SH_ATTR_RE.match(attr_key)
                if m_sh:
                    deg = int(m_sh.group(1))
                    max_sh_degree = max(max_sh_degree, deg)
                    sh_attr_indices.append((deg, int(attr_acc_idx)))

            positions = _read_accessor_floats(doc, buffers, pos_idx)
            idx_base = acc.num_splats
            acc.num_splats += point_count

            if positions is None:
                # Accessor bufferView stripped (e.g. Draco-compressed primitive): inspect declared min/max bounds
                acc_min = pos_acc_def.get("min")
                acc_max = pos_acc_def.get("max")
                if isinstance(acc_min, list) and len(acc_min) == 3 and isinstance(acc_max, list) and len(acc_max) == 3:
                    tx0, ty0, tz0 = _transform_point(world_m, float(acc_min[0]), float(acc_min[1]), float(acc_min[2]))
                    tx1, ty1, tz1 = _transform_point(world_m, float(acc_max[0]), float(acc_max[1]), float(acc_max[2]))
                    acc.add_position(idx_base, tx0, ty0, tz0)
                    acc.add_position(idx_base + point_count - 1, tx1, ty1, tz1)
                continue

            for i, p in enumerate(positions):
                tx, ty, tz = _transform_point(world_m, p[0], p[1], p[2])
                acc.add_position(idx_base + i, tx, ty, tz)

            scale_key = (
                "KHR_gaussian_splatting:SCALE"
                if "KHR_gaussian_splatting:SCALE" in attrs
                else ("_SCALE" if "_SCALE" in attrs else None)
            )
            if scale_key is not None:
                scales = _read_accessor_floats(doc, buffers, int(attrs[scale_key]))
                if scales is not None:
                    # Determine log-space vs linear-space scales cleanly
                    finite_vals = [v for tup in scales for v in tup if math.isfinite(v)]
                    is_log = (scale_key == "_SCALE") or (
                        bool(finite_vals) and sum(1 for v in finite_vals if v < 0.0) > len(finite_vals) // 2
                    )
                    for i, s in enumerate(scales):
                        if is_log:
                            acc.add_log_scale(idx_base + i, s[0], s[1], s[2])
                        else:
                            acc.add_linear_scale(idx_base + i, s[0], s[1], s[2])

            rot_key = (
                "KHR_gaussian_splatting:ROTATION"
                if "KHR_gaussian_splatting:ROTATION" in attrs
                else ("_ROTATION" if "_ROTATION" in attrs else None)
            )
            if rot_key is not None:
                rots = _read_accessor_floats(doc, buffers, int(attrs[rot_key]))
                if rots is not None:
                    for i, r in enumerate(rots):
                        acc.add_rotation(idx_base + i, r[0], r[1], r[2], r[3])

            op_key = (
                "KHR_gaussian_splatting:OPACITY"
                if "KHR_gaussian_splatting:OPACITY" in attrs
                else ("_OPACITY" if "_OPACITY" in attrs else None)
            )
            if op_key is not None:
                ops = _read_accessor_floats(doc, buffers, int(attrs[op_key]))
                if ops is not None:
                    for i, o in enumerate(ops):
                        acc.add_opacity(idx_base + i, o[0])

            for deg, sh_acc_idx in sh_attr_indices:
                sh_vals = _read_accessor_floats(doc, buffers, sh_acc_idx)
                if sh_vals is not None:
                    ch = "sh_dc" if deg == 0 else "sh_rest"
                    for i, tup in enumerate(sh_vals):
                        acc.add_sh_values(idx_base + i, tup, ch)

    if splat_prims == 0:
        raise UnableError(
            "E_NO_SPLAT_DATA",
            f"No `KHR_gaussian_splatting` primitives found in {display_path}.",
        )

    # Secondary check: standalone KTX2/lossy textures explicitly targeting splat SH/covariance by name/extras
    textures = doc.get("textures", [])
    images = doc.get("images", [])
    if isinstance(textures, list):
        for t_idx, tex in enumerate(textures):
            if t_idx in flagged_tex_indices or not isinstance(tex, dict):
                continue
            desc = _describe_lossy_texture(doc, t_idx)
            if not desc:
                continue
            label_blob = str(tex.get("name", "")) + " " + json.dumps(tex.get("extras", {}))
            img_idx = tex.get("source")
            tex_exts = tex.get("extensions", {})
            if isinstance(tex_exts, dict) and isinstance(tex_exts.get("KHR_texture_basisu"), dict):
                b_src = tex_exts["KHR_texture_basisu"].get("source")
                if isinstance(b_src, int):
                    img_idx = b_src
            if isinstance(images, list) and isinstance(img_idx, int) and 0 <= img_idx < len(images):
                img = images[img_idx]
                if isinstance(img, dict):
                    label_blob += " " + str(img.get("name", "")) + " " + str(img.get("uri", ""))
            if _SPLAT_TEX_NAME_RE.search(label_blob):
                misuses.append(
                    PipelineMisuse(
                        kind="ktx2_lossy_on_splat",
                        location=f"textures[{t_idx}]",
                        message=f"Lossy/KTX2 texture `{desc}` appears to encode Gaussian splat SH/covariance data.",
                        detail="ETC1S/UASTC/KTX2 block compression corrupts high-precision SH and covariance channels.",
                        remediation="Use SPZ (`KHR_gaussian_splatting_compression_spz`) or typed buffers for splat attributes.",
                    )
                )

    container = "glb" if is_glb else "gltf"
    suffix = "_khr_gaussian_splatting_spz" if used_embedded_spz else "_khr_gaussian_splatting"
    return ParsedAsset(
        display_path=display_path,
        container=container,
        format_variant=f"{container}{suffix}",
        file_bytes=len(data) + external_bytes,
        decompressed_bytes=total_decompressed,
        num_splats=acc.num_splats,
        sh_degree=max_sh_degree,
        health=acc.finalize(),
        pipeline_misuses=misuses,
        metadata={
            "extensions_used": list(doc.get("extensionsUsed", [])),
            "extensions_required": list(doc.get("extensionsRequired", [])),
            "gltf_splat_primitives": splat_prims,
            "gltf_pbr_primitives": pbr_prims,
            "embedded_spz": used_embedded_spz,
            "missing_position_bounds_count": len(missing_position_bounds_locs),
            "missing_position_bounds_locations": missing_position_bounds_locs,
        },
    )
