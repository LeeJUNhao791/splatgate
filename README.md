# splatgate

[![CI](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LeeJUNhao791/splatgate?include_prereleases)](https://github.com/LeeJUNhao791/splatgate/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

**Don't ship 200MB NaN-exploded Gaussian Splats to mobile WebGPU: audit `.ply`, `.spz`, and `KHR_gaussian_splatting` glTFs for NaNs, SH bloat, and VRAM budgets — and repair `.ply` assets in one offline command.**

*Pure Python 3.11+ standard library &middot; Zero third-party runtime dependencies &middot; 100% offline deterministic core &middot; Cross-platform (Linux, macOS, Windows)*

[Offline demo output](docs/assets/splatgate-demo-transcript.txt) &middot; [Synthetic fixture builder](examples/build_fixtures.py) — *15-second terminal GIF and overview SVG are rendered from actual offline CLI runs on synthetic bundled fixtures, not a live browser WebGPU recording.*

![splatgate 15-second offline 3D Gaussian Splatting WebGPU budget, health audit, and strip demo](docs/assets/splatgate-demo.gif)

![splatgate broken PLY and mixed GLB fail vs clean SPZ pass overview](docs/assets/splatgate-demo.svg)

---

## Why `splatgate`?

3D Gaussian Splatting (3DGS) assets coming out of training pipelines frequently blow up mobile WebGPU and standalone WebXR budgets: raw ASCII or SH-3/SH-4 `.ply` exports ship 180–288 B/splat of unused higher-order Spherical Harmonics, single `NaN`/`Inf` positions or zero-length quaternions poison GPU radix sort keys, needle/pancake or exploded log-scale floaters stall mobile tile rasterizers, 1000x mm-vs-m coordinate explosions break camera frustums, and mixed PBR + Splat `.glb` pipelines accidentally attach `KHR_draco_mesh_compression` or lossy KTX2/ETC1S textures onto `KHR_gaussian_splatting` primitives.

`splatgate` v0.2.0 provides three deterministic, offline, zero-dependency commands:

1. **`check <asset-path>`** — Parses ASCII/binary `.ply` (SH-0..4), Niantic `.spz` (v1–v3 full decode with quaternion overflow detection + v4 plaintext header/ILV/TOC validation), and `KHR_gaussian_splatting` `.gltf`/`.glb` scenes; checks `SG101`–`SG204`, supports `--fast` stride sampling, enforces exit codes `0`/`1`/`2`, and writes create-only `report.json`, `report.md`, CSP-hardened `report.html`, and `budget-card.svg`.
2. **`estimate-savings <asset-path>`** — Read-only estimator reporting transfer payload, WebGPU VRAM (base splats + higher-order SH-0..4 + radix sort scratch), and projected savings from stripping SH degrees (`--strip-sh-degree 0|1|2|3`) and quantizing `.ply` to `.spz`.
3. **`strip <input.ply> --out <new.ply>`** — Create-only repair tool converting ASCII, binary LE, or binary BE `.ply` into compact `binary_little_endian` `.ply` with **channel-major SH slicing** (`--sh-degree 0..4`), `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, and `--max-scale-m`.

---

## 15-Second Quickstart

### Run without installing

```bash
PYTHONPATH=src python -B -m splatgate --version
python -B examples/run_demo.py
```

### Install from GitHub or editable checkout

```bash
python -m pip install --no-deps -e .
splatgate --version
```

### Core CLI Workflow

```bash
# 1. Audit a broken ASCII SH-3 PLY against a CI contract (exits 1) + create-only reports
splatgate check examples/broken-splat.ply --target mobile-webgpu --contract examples/custom-contract.json --out ./splatgate-report

# 2. Catch Draco & KTX2/ETC1S misuse on a mixed PBR + KHR_gaussian_splatting GLB (exits 1)
splatgate check examples/mixed-misuse.glb --target mobile-webgpu

# 3. Fast stride-sampled check on large 250k+ binary PLY/SPZ assets (clearly tagged fast_sampled)
splatgate check scene-250k.ply --target mobile-webgpu --fast

# 4. Repair & strip ASCII SH-3 PLY -> compact binary LE SH-0 PLY (create-only, exits 0)
splatgate strip examples/broken-splat.ply --out ./clean-sh0.ply --sh-degree 0 --drop-nan --drop-zero-quat --normalize-quats --max-scale-m 10

# 5. Estimate GPU VRAM & .ply -> .spz savings (exits 0) and verify clean SPZ v2 passes (exits 0)
splatgate estimate-savings examples/broken-splat.ply --strip-sh-degree 0
splatgate check examples/clean-splat.spz --target mobile-webgpu
```

### GitHub Action (`action.yml`)

```yaml
- uses: LeeJUNhao791/splatgate@v0.2.0
  with:
    path: assets/scene.spz
    target: mobile-webgpu
    fail-on: medium
    report-dir: splatgate-report
```

---

## Deterministic Rule Table (`SG101`–`SG204`)

| Rule ID | Family | Severity | What It Catches |
| :---: | :---: | :---: | :--- |
| `SG101` | `SG1xx` | high | `NaN` / `Inf` values in position, scale, rotation, opacity, or SH coefficients (`f_dc_*`, `f_rest_*`, `SH_DEGREE_*`). |
| `SG102` | `SG1xx` | high | Non-normalized/zero-length quaternions (`\|norm(q) - 1.0\| > tol` or `norm(q) <= 1e-6`), **including SPZ v1–v3 `sum_sq > 1.0` packing overflows** recorded before clamping. |
| `SG103` | `SG1xx` | high / medium | Scale anomalies: needle/pancake aspect ratio (`> 100x`), exploded log/linear scales (`> 10m` default), or collapsed/non-positive scales (plus SPZ `0`/`255` saturation counts in metadata). |
| `SG104` | `SG1xx` | medium | AABB / scale-unit / ground-origin anomalies: bounding radius `> 100m` (likely 1000x mm-vs-m explosion) or centroid offset `> 50m`. |
| `SG201` | `SG2xx` | high | Splat count exceeds target profile or `--contract` cap (`mobile-webgpu` 250k, `xr-standalone` 150k, `desktop-webgpu` 1.5M). |
| `SG202` | `SG2xx` | high | Estimated WebGPU VRAM (base + SH + radix sort scratch) or transfer payload exceeds profile/contract budget (`mobile-webgpu` 64 MiB VRAM / 25 MiB transfer). |
| `SG203` | `SG2xx` | high / medium | Spherical Harmonics degree bloat (`sh_degree > profile.max_sh_degree`, supporting SH-0..4) with exact VRAM & `.spz` savings estimate. |
| `SG204` | `SG2xx` | high | Pipeline misuse: `KHR_draco_mesh_compression` on a `KHR_gaussian_splatting` primitive, KTX2/ETC1S/UASTC/lossy texture on splat SH/covariance, or raw ASCII `.ply`. |

---

## Measured Performance Benchmark (250k SH-3 Binary `.ply`, 56.27 MiB)

Measured locally on Python 3.12.7 (Windows, zero third-party deps) against a dynamically generated 250,000-splat SH-3 binary little-endian `.ply` (`59,001,477 B`):

| Mode | Splat Coverage | v0.1.0-preview.1 | v0.2.0 | Speedup |
| :--- | :---: | ---: | ---: | ---: |
| `check` (full scan) | `250,000 / 250,000` (100%) | `979.1 ms` | **`550.1 ms`** | **1.78×** |
| `check --fast` (stride `13`) | `19,231 / 250,000` (sampled) | — | **`124.1 ms`** | **7.89×** |

*Note: Actual wall-clock time scales with disk I/O, CPU speed, and SH degree. Small bundled fixtures (`120`–`256` splats) finish in `1–4 ms`; `--fast` is transparently marked `scan_mode: "fast_sampled"` in all outputs.*

---

## Built-In WebGPU Profiles & VRAM Formula

| Profile (`--target`) | Max Splats | Max Est. VRAM | Max Payload | Max SH Degree |
| --- | ---: | ---: | ---: | :---: |
| `mobile-webgpu` (default) | 250,000 | 64 MiB | 25 MiB | SH-1 |
| `xr-standalone` | 150,000 | 48 MiB | 15 MiB | SH-0 |
| `desktop-webgpu` | 1,500,000 | 512 MiB | 150 MiB | SH-3 |

**Transparent VRAM model**: `Base Splat Buffer` (`64 B/splat`) + `Higher-Order SH Buffer` (`0 / 36 / 96 / 180 / 288 B/splat` for SH-0..4) + `WebGPU Radix Sort & 2D Projection Scratch` (`48 B/splat` + prefix-sum histogram, min 64 KiB). SPZ transfer projections use the empirical conservative ratio `0.65` for SPZ v1–v3 gzip sizing.

---

## CLI Reference & Three-State Exit Contract

| Command | Purpose | Key Flags |
| --- | --- | :--- |
| `splatgate check <asset-path>` | Read-only audit of `.ply`, `.spz`, `.glb`, or `.gltf` 3DGS assets | `--target`, `--contract <json>`, `--out <new-dir>`, `--format text\|json`, `--fail-on high\|medium\|low`, `--fast`, `--sample-cap N`, `--max-file-bytes N` |
| `splatgate estimate-savings <asset-path>` | Read-only VRAM, radix sort scratch, SH strip, and `.spz` savings estimator | `--strip-sh-degree 0\|1\|2\|3`, `--format text\|json`, `--max-file-bytes N` |
| `splatgate strip <input.ply> --out <new.ply>` | Create-only `.ply` repair & channel-major SH stripper (outputs binary LE) | `--sh-degree 0\|1\|2\|3\|4`, `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, `--max-scale-m X`, `--format text\|json`, `--max-file-bytes N` |
| `splatgate --version` | Print installed version (`splatgate 0.2.0`) and exit `0` | — |

| Exit | Status | Meaning |
| :---: | :---: | :--- |
| `0` | `pass` / `ok` | All blocking checks passed, or `estimate-savings` / `strip` / `--version` succeeded. |
| `1` | `fail` | Valid 3DGS asset parsed; at least one `SG101`–`SG204` rule failed at or above `--fail-on`. |
| `2` | `unable` | Invalid args, missing/corrupt/oversized/unsupported format (incl. `.splat`/`.ksplat`/`.sog` hints & SPZ v4 `E_ZSTD_UNAVAILABLE`), traversal/symlink, gzip-bomb, empty strip output, or existing `--out`. |

---

## Honest Boundaries & Format Support

- **SPZ v4 & ZSTD**: `splatgate` validates the 32-byte plaintext `NGSP` v4 header, ILV extension records, and TOC bounds offline with pure stdlib. Because Python 3.11–3.13 stdlib has no ZSTD codec, v4 files fail closed with `E_ZSTD_UNAVAILABLE` (exit `2`, reporting parsed header/TOC counts) instead of claiming a false `PASS`.
- **Synthetic demo fixtures**: `examples/` assets, transcript, SVG, and 15s GIF are generated locally via `examples/build_fixtures.py` and `examples/run_demo.py` from real CLI runs; real-world CC0/public dataset calibration is planned for the next release.
- **Fail-closed safety & redaction**: Rejects `..` traversal, symlinks/reparse points, oversized inputs, gzip bombs, and existing `--out` targets (`exit 2`). Redacts host user paths (`<USER_HOME>`) and secret prefixes (`<REDACTED_SECRET>`) across all outputs and emits zero-script CSP HTML (`script-src 'none'`).
- **Pairs with [`gltf-shipgate`](https://github.com/LeeJUNhao791/gltf-shipgate)** for static PBR/triangle GLBs (`v0.2.0`).

---

## Verification

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -v
python -B examples/run_demo.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [CHANGELOG.md](CHANGELOG.md), and [LICENSE](LICENSE).
