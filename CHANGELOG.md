# Changelog

All notable changes to `splatgate` are documented in this file.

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
