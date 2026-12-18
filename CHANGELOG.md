# Changelog

All notable changes to `splatgate` are documented in this file.

## [v0.1.0-preview.1] - 2026-12-18

### Added
- Pure Python 3.11+ standard-library CLI (`splatgate` / `python -m splatgate`) with zero third-party runtime dependencies, 100% offline deterministic core, and strict three-state exit contract (`0` pass, `1` fail, `2` unable).
- Native stdlib parsers (`struct`, `gzip`, `zlib`, `json`, `math`) for three 3D Gaussian Splatting asset formats:
  - **`.ply`**: ASCII and `binary_little_endian` / `binary_big_endian` standard 3DGS PLY headers (`x,y,z`, `scale_0..2`, `rot_0..3`, `opacity`, `f_dc_0..2`, `f_rest_0..44` for SH degrees 0–3).
  - **`.spz`**: Niantic SPZ gzip-compressed containers (validates `0x5053474E` `"NGSP"` magic, versions 1/2/3, bounded gzip decompression, `numPoints`, `shDegree`, `fractionalBits`, `flags`, and full geometry/scale/rotation/alpha/SH decoding).
  - **`.gltf` / `.glb`**: `KHR_gaussian_splatting` and `KHR_gaussian_splatting_compression_spz` containers, including mixed PBR + Splat scene inspection and BIN accessor / embedded SPZ decoding.
- `splatgate check <asset-path> [--target mobile-webgpu|desktop-webgpu|xr-standalone] [--contract <json>] [--out <new-dir>] [--format text|json] [--fail-on high|medium|low] [--max-file-bytes N]` covering 8 deterministic rules across two rule families (`SG101`–`SG204`):
  - `SG101`–`SG104`: Geometry & numerical health (`NaN`/`Inf` in coordinates/scales/rotations/opacity/SH, non-normalized or zero-length quaternions, needle/pancake aspect-ratio & exploded scale anomalies, and AABB/unit-explosion/centroid-offset anomalies).
  - `SG201`–`SG204`: WebGPU budget & pipeline misuse (splat count budgets, GPU VRAM + WebGPU radix sort scratch & transfer payload budgets, SH degree bloat with projected savings, and compression misuse: `KHR_draco_mesh_compression` on splats, KTX2/ETC1S/UASTC/lossy textures mapped to splat SH/covariance data, and raw ASCII `.ply` shipped for WebGPU).
- `splatgate estimate-savings <asset-path> [--strip-sh-degree 0|1|2] [--format text|json]`: read-only estimator for transfer payload, uncompressed GPU buffer VRAM, WebGPU radix sort scratch memory, and projected savings from stripping SH degrees and quantizing `.ply` to `.spz`.
- Fail-closed path traversal, symlink/reparse-point, gzip-bomb, and `--max-file-bytes` guards; mandatory redaction of OS user paths (`<USER_HOME>`) and secret tokens (`<REDACTED_SECRET>`) across stdout and create-only `--out` bundles (`report.json`, `report.md`, zero-script CSP-hardened `report.html`, and `budget-card.svg`).
- Deterministic synthetic asset builder (`examples/build_fixtures.py`), compact synthetic fixtures (`examples/broken-splat.ply`, `examples/clean-splat.spz`, `examples/mixed-misuse.glb`, `examples/custom-contract.json`), `examples/run_demo.py`, 15-second terminal GIF, overview SVG, offline transcript, equal-line bilingual READMEs, comprehensive `unittest` suite, and cross-platform CI (Linux/macOS/Windows, Python 3.11–3.13).
