# Changelog

All notable changes to `splatgate` are documented in this file.

## [0.4.0] - 2026-12-30

### Added
- **`splatgate stream-lod <manifest-or-dir>` (offline 3DGS / `KHR_gaussian_splatting` Multi-Chunk Streaming LOD Pyramid & WebGPU Concurrent Storage-Buffer Gate)**: pure Python 3.11+ stdlib (`json`, `struct`, `statistics`, `math`), strictly read-only on inputs, create-only on `--out`, with zero third-party runtime dependencies:
  - **Dual manifest schema support & directory auto-discovery**: accepts a manifest JSON path or a directory containing `tileset.json` or `stream-manifest.json`. Seamlessly parses **3D Tiles hierarchical trees** (`root` with `geometricError`, `boundingVolume` `box` [12 floats], `sphere` [4 floats], or `aabb`, optional 4×4 `transform`, `refine` `REPLACE`/`ADD`, `content.uri`, `children`) and **Tiered LOD / Chunk manifests** (`levels` or `chunks` with `id`, `lod`/`level`, `uri`, `geometric_error`, `aabb`/`bounding_box`, `active_group`/`frustum_group`, `max_active_chunks`, and `concurrent_views`).
  - **Fail-closed URI & filesystem safety**: resolves relative chunk `uri`s strictly within the manifest base directory, failing closed (`exit 2`) on `..` / `%2e%2e` path traversal, absolute/UNC/drive-letter/remote URIs, POSIX symlinks / Windows reparse points, missing/corrupt files, empty manifests, or oversized manifests/chunks.
  - **New deterministic `SG4xx` rule family**:
    - `SG401` (`entry-chunk-bloat-or-skew`): gates coarse/entry first-paint LOD chunks against `--max-entry-mb` (`8.0 MiB` on `mobile-webgpu-128m`, `16.0 MiB` on `desktop-webgpu-256m`) and `--max-entry-splats` (`300,000` mobile / `750,000` desktop), and flags intra-tier fat-tail chunk skew when a tier with `>= 2` chunks has `max_chunk_bytes > 3.0 * median_chunk_bytes` (`> 2 MiB`) or `max_chunk_splats > 3.0 * median_chunk_splats` (`> 50,000` splats).
    - `SG402` (`lod-hierarchy-bounds-or-sh-waste`): catches parent-to-child LOD splat-count inversions, `child.geometricError >= parent.geometricError` inversions, spatial `boundingVolume` escapes beyond `--bounds-epsilon` (default `0.05 m`, across chunk-to-self and child-to-parent bounds, plus non-finite `NaN`/`Inf` coordinates), and far-LOD Spherical Harmonics waste (`sh_degree >= 2` on non-finest coarse/intermediate LOD chunks).
    - `SG403` (`concurrent-webgpu-storage-vram-overrun`): evaluates worst-case concurrent active chunk views (`concurrent_views`, `frustum_groups`, or top `--max-active-chunks` / all finest leaf chunks) against WebGPU `maxStorageBuffersPerShaderStage` (`--max-storage-buffers`, default `8`; auto `1` binding for `SH-0`, `2` for `SH>=1`, or `--buffers-per-chunk`), single-chunk `maxStorageBufferBindingSize` (`128 MiB` mobile / `256 MiB` desktop), and total concurrent active WebGPU VRAM (`base + higher-order SH + global depth radix-sort scratch` vs `--vram-budget-mb`, `128 MiB` mobile / `256 MiB` desktop).
  - **Reports & visual pyramid card**: supports `--format text|json|markdown|html` and create-only `--out <new-dir>` emitting `report.json`, `report.md`, zero-script CSP-hardened `report.html` (`script-src 'none'`), and pure-SVG `stream-lod-card.svg` with `<USER_HOME>` and `<REDACTED_SECRET>` redaction.
- **Pure-stdlib `v0.4.0` synthetic streaming demo, GIF89a terminal renderer, visual assets, and tests**: added `examples/run_v04_demo.py` (with a 100% pure Python stdlib GIF89a LZW + 8×14 bitmap monospace renderer), `examples/stream-ready-tileset.json`, `examples/stream-broken-tileset.json`, `docs/assets/stream-lod-demo.gif`, `docs/assets/stream-lod-demo.svg`, `docs/assets/stream-lod-demo-transcript.txt`, and `tests/test_stream_lod.py`.

### Changed
- Version bumped to `0.4.0` across `pyproject.toml`, `splatgate.__version__`, bilingual READMEs, and CI (`examples/run_v04_demo.py` added alongside `run_demo.py` and `run_v03_demo.py`).

## [v0.3.0] - 2026-12-27

### Added
- **`splatgate pack-glb <input.ply> --out <new.glb>` (create-only `KHR_gaussian_splatting` glTF 2.0 `.glb` packer)**: pure Python 3.11+ stdlib (`struct`, `json`, `math`) with zero third-party runtime dependencies. Reads ASCII, binary little-endian, or binary big-endian `.ply` splats, optionally strips channel-major higher-order SH degrees (`--sh-degree 0..3`), drops NaNs/Infs (`--drop-nan`), drops zero-length quaternions (`--drop-zero-quat`), normalizes rotations (`--normalize-quats`), and filters scale floaters (`--max-scale-m`), then writes a valid 4-byte aligned binary `.glb` (`0x46546C67` v2, JSON chunk `0x4E4F534A` padded with `0x20`, BIN chunk `0x004E4942` padded with `0x00`):
  - Declares `"extensionsUsed": ["KHR_gaussian_splatting"]` and `"extensionsRequired": ["KHR_gaussian_splatting"]`.
  - Emits a single `POINTS` (`mode: 0`) mesh primitive with float32-exact `POSITION` `min`/`max` bounds for frustum culling, `KHR_gaussian_splatting:ROTATION` (`VEC4`, `(x, y, z, w)`), `KHR_gaussian_splatting:SCALE` (`VEC3`, positive linear scale), `KHR_gaussian_splatting:OPACITY` (`SCALAR`, linear `[0, 1]`), `KHR_gaussian_splatting:SH_DEGREE_0_COEF_0` (`VEC3`), and channel-major unpacked `KHR_gaussian_splatting:SH_DEGREE_<d>_COEF_<k>` (`VEC3`) accessors for SH-1..3.
  - Strictly create-only `--out` (refuses existing file/dir with `E_OUTPUT_EXISTS`, exit `2`) and passes round-trip `splatgate check <new.glb>` cleanly with exit `0`.
  - Supports `--format text|json|markdown` with automatic `<USER_HOME>` and `<REDACTED_SECRET>` redaction.
- **`splatgate hybrid-budget <splat-asset> --pbr <model.glb>` (offline joint Splat + PBR WebGPU budget & scale parity gate)**: pairs a `.ply`, `.spz`, or `KHR_gaussian_splatting` `.glb`/`.gltf` splat cloud with a companion traditional PBR `.glb` using pure stdlib:
  - Decodes PBR `.glb` mesh buffer footprints, full scene-graph world-space AABBs (honoring node `matrix`, `translation`, `rotation`, and `scale`), and embedded PNG (`IHDR`), JPEG (`SOF`), KTX2, and WebP texture headers for RGBA8 + 1.33× mipmap GPU VRAM estimation.
  - **Built-in hybrid profiles**: `mobile-webgpu-128m` (default: `128 MiB` storage buffer / `256 MiB` total VRAM / `25x` scale ratio), `mobile-webgpu-256m` (`256 MiB` / `512 MiB`), and `desktop-webgpu` (`1024 MiB` / `2048 MiB`), with explicit `--max-storage-buffer-mib`, `--max-total-vram-mib`, and `--max-scale-ratio` overrides.
  - **New deterministic `SG3xx` rule family**:
    - `SG301` (`hybrid-vram-storage-budget`): enforces WebGPU `maxStorageBufferBindingSize` on splat GPU storage buffers (base + SH + radix-sort scratch) AND combined `splat + pbr_mesh + pbr_textures` total VRAM budget.
    - `SG302` (`hybrid-scale-frame-parity`): compares physical AABB diagonals and world-origin centers between Splat and companion PBR `.glb`, flagging `100x` cm-vs-m and `1000x` mm-vs-m scale explosions plus extreme coordinate-frame origin displacement.
    - `SG303` (`missing-glb-position-bounds`): catches `.glb`/`.gltf` `KHR_gaussian_splatting` primitives missing required `POSITION` accessor `min`/`max` bounds.
  - Supports `--format text|json|markdown|html` and create-only `--out <new-dir>` emitting `report.json`, `report.md`, zero-script CSP-hardened `report.html`, and `hybrid-budget-card.svg`.
- **Synthetic `v0.3.0` fixtures, offline demo, visual assets, and tests**: added `examples/hero-splat-raw.ply`, `examples/prop-1000x.glb`, `examples/prop-aligned.glb`, `examples/run_v03_demo.py`, `docs/assets/hybrid-pack-demo-transcript.txt`, 15-second `docs/assets/hybrid-pack-demo.gif`, `docs/assets/hybrid-pack-demo.svg`, and comprehensive `tests/test_v030_features.py` (37 total unit tests).

### Changed
- Shared atomic binary create-only helper (`write_create_only_bytes`) consolidated into `src/splatgate/safety.py` and reused across `strip`, `pack-glb`, and report writers.
- `parsers/gltf.py` now records `missing_position_bounds_count` and `missing_position_bounds_locations` in `ParsedAsset.metadata` while preserving 100% backward compatibility with `check`, `estimate-savings`, and `strip`.
- Version bumped to `0.3.0` across `pyproject.toml`, `splatgate.__version__`, and CI runs both `examples/run_demo.py` and `examples/run_v03_demo.py`.

## [v0.2.0] - 2026-12-20

### Added
- **`splatgate strip` (create-only `.ply` repair & SH stripping)**: converts ASCII, binary little-endian, or binary big-endian 3DGS `.ply` files into compact `binary_little_endian` `.ply` with channel-major higher-order SH slicing (`--sh-degree 0..4`, slicing each R/G/B block cleanly rather than naive prefix truncation), `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, and `--max-scale-m` exploded-floater pruning. Refuses existing `--out` files (`E_OUTPUT_EXISTS`, exit `2`) and empty outputs (`E_EMPTY_OUTPUT`, exit `2`).
- **SPZ v4 plaintext header, ILV extension & TOC validation**: validates the 32-byte little-endian `NGSP` v4 header (`shDegree 0..4`, `numStreams`, `tocByteOffset`, zero reserved bytes), walks bounded plaintext ILV extension records in `[32, tocByteOffset)`, and validates TOC `<QQ` `(compressedSize, uncompressedSize)` stream bounds and decompression-bomb limits. Fails closed honestly with `E_ZSTD_UNAVAILABLE` (exit `2`, embedding parsed header/TOC stats) when full ZSTD stream decoding is unavailable in pure Python 3.11–3.13 stdlib.
- **SH-4 accounting across parsers, contracts, and estimator**: adds degree-4 spherical harmonics (`24` coeffs/channel = `72` `f_rest_*` floats = `288 B/splat` extra GPU VRAM) in `.ply`, `.spz`, `KHR_gaussian_splatting` `.gltf`/`.glb`, JSON contracts (`max_sh_degree: 4`), and `estimate-savings`.
- **`--fast` deterministic stride-sampling mode (`--sample-cap`, default `20,000`)**: skips full per-row geometry decoding on large `.ply`/`.spz` assets while keeping exact header/count/VRAM/payload/SH/pipeline checks, clearly labeled as `scan_mode: "fast_sampled"` across stdout, `report.json`, `report.md`, and `report.html`.
- **Reusable GitHub Action (`action.yml`)**: composite Action supporting `path`, `target`, `contract`, `fail-on`, `fast`, `report-dir`, and `python-version`, writing results to `$GITHUB_STEP_SUMMARY` with strict exit codes (`0`/`1`/`2`).
- **Explicit unsupported format hints**: recognizes `.splat` (raw headerless 32 B/splat), `.ksplat`, and `.sog` extensions with actionable `E_UNSUPPORTED_FORMAT` conversion guidance.

### Fixed & Improved
- **SPZ v1–v3 quaternion packing overflow detection (`SG102`)**: detects `sum_sq > 1.0 + 1e-4` **before** clamping `sqrt(1.0 - sum_sq)`, exposes true overflow magnitude (`norm=sqrt(sum_sq)` with `:spz_overflow(sum_sq=...)` samples), and records `spz_quat_overflow_count`, `spz_quat_max_sum_sq`, `spz_scale_sat_zero_count`, and `spz_scale_sat_max_count` in `asset.metadata`.
- **Binary `.ply` hot-loop speedup (`1.78×` full scan / `7.89×` `--fast`)**: inlined valid-row math and eliminated per-splat temporary `f_rest` list allocations; measured on a synthetic 250,000-splat SH-3 binary `.ply` (`56.27 MiB`): `979.1 ms` (`v0.1.0-preview.1`) → `550.1 ms` full scan / `124.1 ms` `--fast` (`v0.2.0`).
- **Transparent benchmark & empirical ratio documentation**: replaced blanket `"in 50ms"` claims with measured timings and explicitly documented `SPZ_GZIP_CONSERVATIVE_RATIO = 0.65` in `src/splatgate/vram.py` as an empirical SPZ v1–v3 estimate.
- **Version alignment**: synced `pyproject.toml` (`0.2.0`), `splatgate.__version__` (`0.2.0`), and GitHub release tag `v0.2.0`.

## [v0.1.0-preview.1] - 2026-12-18

### Added
- Pure Python 3.11+ standard-library CLI (`splatgate` / `python -m splatgate`) with zero third-party runtime dependencies, 100% offline deterministic core, and strict three-state exit contract (`0` pass, `1` fail, `2` unable).
- Native stdlib parsers (`struct`, `gzip`, `zlib`, `json`, `math`) for three 3D Gaussian Splatting asset formats:
  - **`.ply`**: ASCII and `binary_little_endian` / `binary_big_endian` standard 3DGS PLY headers (`x,y,z`, `scale_0..2`, `rot_0..3`, `opacity`, `f_dc_0..2`, `f_rest_0..44` for SH degrees 0–3).
  - **`.spz`**: Niantic SPZ gzip-compressed containers (validates `0x5053474E` `"NGSP"` magic, versions 1/2/3, bounded gzip decompression, `numPoints`, `shDegree`, `fractionalBits`, `flags`, and full geometry/scale/rotation/alpha/SH decoding).
  - **`.gltf` / `.glb`**: `KHR_gaussian_splatting` and `KHR_gaussian_splatting_compression_spz` containers, including mixed PBR + Splat scene inspection and BIN accessor / embedded SPZ decoding.
- `splatgate check <asset-path> [--target mobile-webgpu|desktop-webgpu|xr-standalone] [--contract <json>] [--out <new-dir>] [--format text|json] [--fail-on high|medium|low] [--max-file-bytes N]` covering 8 deterministic rules across two rule families (`SG101`–`SG204`).
- `splatgate estimate-savings <asset-path> [--strip-sh-degree 0|1|2] [--format text|json]`: read-only estimator for transfer payload, uncompressed GPU buffer VRAM, WebGPU radix sort scratch memory, and projected savings from stripping SH degrees and quantizing `.ply` to `.spz`.
- Fail-closed path traversal, symlink/reparse-point, gzip-bomb, and `--max-file-bytes` guards; mandatory redaction of OS user paths (`<USER_HOME>`) and secret tokens (`<REDACTED_SECRET>`) across stdout and create-only `--out` bundles (`report.json`, `report.md`, zero-script CSP-hardened `report.html`, and `budget-card.svg`).
- Deterministic synthetic asset builder (`examples/build_fixtures.py`), compact synthetic fixtures, `examples/run_demo.py`, 15-second terminal GIF, overview SVG, offline transcript, equal-line bilingual READMEs, comprehensive `unittest` suite, and cross-platform CI (Linux/macOS/Windows, Python 3.11–3.13).
