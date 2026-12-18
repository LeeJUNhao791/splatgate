# splatgate

[![CI](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LeeJUNhao791/splatgate?include_prereleases)](https://github.com/LeeJUNhao791/splatgate/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

**Don't ship 200MB NaN-exploded Gaussian Splats to mobile WebGPU: audit `.ply`, `.spz`, and `KHR_gaussian_splatting` glTFs for SH bloat, scale anomalies, and VRAM budgets in 50ms.**

> Install this GitHub preview in a fresh virtual environment.

*Pure Python 3.11+ standard library &middot; Zero third-party runtime dependencies &middot; 100% offline deterministic core &middot; Cross-platform (Linux, macOS, Windows)*

[Offline demo output](docs/assets/splatgate-demo-transcript.txt) &middot; [Synthetic fixture builder](examples/build_fixtures.py) — *15-second terminal GIF and overview SVG are rendered from actual offline CLI runs on synthetic bundled fixtures, not a live browser WebGPU recording.*

![splatgate 15-second offline 3D Gaussian Splatting WebGPU budget and health audit demo](docs/assets/splatgate-demo.gif)

![splatgate broken PLY and mixed GLB fail vs clean SPZ pass overview](docs/assets/splatgate-demo.svg)

---

## Why `splatgate`?

3D Gaussian Splatting (3DGS) assets coming out of training pipelines frequently blow up mobile WebGPU and standalone WebXR budgets: raw ASCII or SH-degree-3 `.ply` exports ship 180 bytes/splat of unused higher-order Spherical Harmonics (~73.8% of static GPU splat storage), single `NaN`/`Inf` positions or zero-length quaternions poison GPU radix sort keys, needle/pancake or exploded log-scale floaters stall mobile tile rasterizers, 1000x mm-vs-m coordinate explosions break camera frustums, and mixed PBR + Splat `.glb` pipelines accidentally attach `KHR_draco_mesh_compression` or lossy KTX2/ETC1S textures onto `KHR_gaussian_splatting` primitives.

`splatgate` runs a deterministic, read-only offline gate across `.ply`, `.spz`, and `KHR_gaussian_splatting` `.gltf`/`.glb` assets before deploy:

1. **`check <asset-path>`** — Parses ASCII/binary `.ply`, Niantic `.spz` (v1/v2/v3), and `KHR_gaussian_splatting` / `KHR_gaussian_splatting_compression_spz` `.gltf`/`.glb` scenes with pure Python stdlib (`struct`, `gzip`, `json`, `math`), checks 8 rules across `SG1xx` (geometry/numerical health) and `SG2xx` (WebGPU budget & pipeline misuse), enforces a strict three-state exit contract (`0` pass, `1` fail, `2` unable), and optionally writes create-only `report.json`, `report.md`, zero-script CSP-hardened `report.html`, and `budget-card.svg`.
2. **`estimate-savings <asset-path>`** — Read-only estimator reporting transfer payload, uncompressed WebGPU GPU buffer VRAM (base splats + higher-order SH + per-frame radix sort & projection scratch), and exact projected savings from stripping SH degrees (`--strip-sh-degree 0|1|2`) and quantizing `.ply` to `.spz`.

---

## 15-Second Quickstart

### Run without installing

```bash
PYTHONPATH=src python -B -m splatgate --version
python -B examples/run_demo.py
```

### Editable install (optional)

```bash
python -m pip install --no-deps -e .
splatgate --version
```

### Core CLI Workflow

```bash
# 1. Audit a broken synthetic ASCII SH-3 PLY against a custom CI contract (exits 1) + create-only reports
splatgate check examples/broken-splat.ply --target mobile-webgpu --contract examples/custom-contract.json --out ./splatgate-report

# 2. Catch Draco & KTX2/ETC1S misuse on a mixed PBR + KHR_gaussian_splatting GLB (exits 1)
splatgate check examples/mixed-misuse.glb --target mobile-webgpu

# 3. Estimate exact GPU VRAM and .ply -> .spz savings from stripping SH-3 to SH-0 (exits 0)
splatgate estimate-savings examples/broken-splat.ply --strip-sh-degree 0

# 4. Verify a clean WebGPU-ready SPZ v2 asset passes (exits 0)
splatgate check examples/clean-splat.spz --target mobile-webgpu
```

---

## Deterministic Rule Table (`SG101`–`SG204`)

| Rule ID | Family | Severity | What It Catches |
| :---: | :---: | :---: | :--- |
| `SG101` | `SG1xx` | high | `NaN` / `Inf` values in position (`x,y,z`), scale (`scale_0..2`), rotation (`rot_0..3`), opacity, or SH coefficients (`f_dc_*`, `f_rest_*`, `SH_DEGREE_*`). |
| `SG102` | `SG1xx` | high | Non-normalized or zero-length rotation quaternions (`\|norm(q) - 1.0\| > tolerance` or `norm(q) <= 1e-6`). |
| `SG103` | `SG1xx` | high / medium | Scale anomalies: needle/pancake splats (`max_scale / min_scale > 100x`), exploded log/linear scales (`> 10m` default), or collapsed/non-positive scales. |
| `SG104` | `SG1xx` | medium | AABB / scale-unit / ground-origin anomalies: bounding radius `> 100m` (likely 1000x mm-vs-m explosion) or centroid offset `> 50m` from origin. |
| `SG201` | `SG2xx` | high | Splat count exceeds target profile or `--contract` cap (`mobile-webgpu` 250k, `xr-standalone` 150k, `desktop-webgpu` 1.5M). |
| `SG202` | `SG2xx` | high | Estimated WebGPU VRAM (base splat buffer + SH + radix sort scratch) or transfer payload exceeds profile/contract budget (`mobile-webgpu` 64 MiB VRAM / 25 MiB transfer). |
| `SG203` | `SG2xx` | high / medium | Spherical Harmonics degree bloat (`sh_degree > profile.max_sh_degree`, e.g. SH-3 on `mobile-webgpu` where max is SH-1) with exact VRAM & `.spz` savings estimate. |
| `SG204` | `SG2xx` | high | Pipeline compression misuse: `KHR_draco_mesh_compression` on a `KHR_gaussian_splatting` primitive, KTX2/ETC1S/UASTC/lossy texture mapped onto splat SH/covariance, or raw ASCII `.ply` shipped for WebGPU. |

---

## Built-In WebGPU Profiles & VRAM Formula

| Profile (`--target`) | Max Splats | Max Est. VRAM | Max Payload | Max SH Degree |
| --- | ---: | ---: | ---: | :---: |
| `mobile-webgpu` (default) | 250,000 | 64 MiB | 25 MiB | SH-1 |
| `xr-standalone` | 150,000 | 48 MiB | 15 MiB | SH-0 |
| `desktop-webgpu` | 1,500,000 | 512 MiB | 150 MiB | SH-3 |

**Transparent VRAM model**: `Base Splat Buffer` (`64 B/splat` aligned storage: pos+opacity, scale, rot, SH-DC) + `Higher-Order SH Buffer` (`0 / 36 / 96 / 180 B/splat` for SH-0..3) + `WebGPU Radix Sort & 2D Projection Scratch` (`48 B/splat` + prefix-sum histogram scratch, min 64 KiB). Override any budget or geometry threshold via `--contract <json>`.

---

## CLI Reference & Three-State Exit Contract

| Command | Purpose | Key Flags |
| --- | --- | --- |
| `splatgate check <asset-path>` | Read-only audit of `.ply`, `.spz`, `.glb`, or `.gltf` 3DGS assets | `--target mobile-webgpu\|desktop-webgpu\|xr-standalone`, `--contract <json>`, `--out <new-dir>`, `--format text\|json`, `--fail-on high\|medium\|low`, `--max-file-bytes N` |
| `splatgate estimate-savings <asset-path>` | Read-only estimator for VRAM, radix sort scratch, SH stripping, and `.spz` savings | `--strip-sh-degree 0\|1\|2`, `--format text\|json`, `--max-file-bytes N` |
| `splatgate --version` | Print installed `splatgate` version (`splatgate 0.1.0-preview.1`) and exit `0` | — |

### Three-State Exit Contract

| Exit | Status | Meaning |
| :---: | :---: | :--- |
| `0` | `pass` | All checks meeting `--fail-on` (default `medium`) passed, or `estimate-savings` / `--version` succeeded. |
| `1` | `fail` | Valid 3DGS asset parsed; at least one `SG101`–`SG204` numerical, budget, or pipeline rule failed. |
| `2` | `unable` | Invalid args, missing/corrupt/oversized/non-3DGS input, unsupported format, path traversal/symlink rejected, gzip-bomb bound hit, or existing `--out` refused. |

---

## 3D WebGPU Asset Gate Matrix

`splatgate` pairs with [`gltf-shipgate`](https://github.com/LeeJUNhao791/gltf-shipgate) for complete zero-dependency static WebGPU 3D asset gating:

| Tool | Asset Domain | Primary Focus |
| --- | --- | --- |
| [`gltf-shipgate`](https://github.com/LeeJUNhao791/gltf-shipgate) | Static PBR / Triangle GLBs | Dimensions, ground/origin placement, triangles, draw calls, texture VRAM, KTX2/Meshopt/Draco readiness, and repair plans. |
| **`splatgate`** (this repo) | 3D Gaussian Splats (`.ply`, `.spz`, `KHR_gaussian_splatting` glTF/GLB) | NaN/Inf & quaternion health (`SG101`–`SG104`), splat/VRAM/radix-sort/SH budgets, and Draco/KTX2/ASCII-PLY misuse (`SG201`–`SG204`). |

---

## Honest Offline Provenance & Boundaries

`splatgate` is intentionally lightweight, offline, and deterministic. Understand its exact boundaries:

- **Synthetic bundled demo**: All assets in `examples/` (`broken-splat.ply`, `clean-splat.spz`, `mixed-misuse.glb`, `custom-contract.json`), the offline transcript, overview SVG, and 15-second GIF are generated locally via `examples/build_fixtures.py` and `examples/run_demo.py` from real CLI executions—never proprietary scans, private host paths, or network calls.
- **Static contract, not runtime FPS**: A `pass` (`exit 0`) verifies numerical health, pipeline compliance, and modeled GPU/wire budgets. It does not benchmark browser WebGPU frame times, shader compilation, or perceptual visual quality.
- **Fail-closed safety guards**: Rejects `..` path traversal, symlinks/Windows reparse points, files exceeding `--max-file-bytes`, gzip-bomb decompression amplification, non-3DGS files, and existing `--out` paths (`exit 2`).
- **Mandatory redaction & zero-script CSP HTML**: Automatically redacts host user paths (`C:\Users\*`, `D:/Users/*`, `/Users/*`, `/home/*`) to `<USER_HOME>` and secret prefixes (`sk-`, `ghp_`, `github_pat_`, `AKIA`, `AIza`, `xoxb-`) to `<REDACTED_SECRET>` across stdout, `report.json`, `report.md`, `report.html` (`Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; script-src 'none'`), and `budget-card.svg`.

---

## Verification

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -v
python -B examples/run_demo.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [CHANGELOG.md](CHANGELOG.md), and [LICENSE](LICENSE).
