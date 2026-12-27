# splatgate

[![CI](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LeeJUNhao791/splatgate)](https://github.com/LeeJUNhao791/splatgate/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

**Don't ship 200MB NaN-exploded Gaussian Splats or 1000x-misaligned hybrid scenes to mobile WebGPU: audit `.ply`/`.spz`/`KHR_gaussian_splatting` glTFs, pack `.ply` directly into `KHR_gaussian_splatting` `.glb`, and gate joint Splat + PBR VRAM & physical scale offline.**

*Pure Python 3.11+ standard library &middot; Zero third-party runtime dependencies &middot; 100% offline deterministic core &middot; Cross-platform (Linux, macOS, Windows)*

[v0.3.0 hybrid/pack transcript](docs/assets/hybrid-pack-demo-transcript.txt) &middot; [Core audit transcript](docs/assets/splatgate-demo-transcript.txt) &middot; [Synthetic fixture builder](examples/build_fixtures.py) — *The 15-second terminal GIF and overview SVGs are rendered from real offline CLI runs on synthetic bundled fixtures, not a live browser WebGPU recording.*

![splatgate v0.3.0 15-second offline pack-glb and hybrid-budget terminal demo](docs/assets/hybrid-pack-demo.gif)

![splatgate v0.3.0 pack-glb round-trip and hybrid Splat + PBR WebGPU gate overview](docs/assets/hybrid-pack-demo.svg)

---

## Why `splatgate`?

3D Gaussian Splatting (3DGS) assets coming out of training pipelines routinely break mobile WebGPU and standalone WebXR budgets: raw ASCII or SH-3/SH-4 `.ply` exports ship 180–288 B/splat of unused higher-order Spherical Harmonics, single `NaN`/`Inf` positions or zero-length quaternions poison GPU radix sort keys, needle/pancake or exploded log-scale floaters stall mobile tile rasterizers, mixed PBR + Splat pipelines accidentally attach `KHR_draco_mesh_compression` or lossy KTX2/ETC1S textures onto splats, and hybrid Splat + PBR scenes fail silently when splat storage buffers exceed WebGPU's `128 MiB` `maxStorageBufferBindingSize`, PBR textures push combined VRAM over budget, or a CAD prop exports at `1000x` mm-vs-m scale.

`splatgate` v0.3.0 provides five deterministic, offline, zero-dependency commands:

1. **`pack-glb <input.ply> --out <new.glb>`** *(New in v0.3.0)* — Create-only pure-stdlib packer converting ASCII, binary LE, or binary BE `.ply` into a 4-byte aligned glTF 2.0 `KHR_gaussian_splatting` `.glb` (`POINTS` primitive, accurate float32 `POSITION` `min`/`max` bounds, channel-major `--sh-degree 0..3`, `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, `--max-scale-m`) that passes round-trip `splatgate check`.
2. **`hybrid-budget <splat-asset> --pbr <model.glb>`** *(New in v0.3.0)* — Read-only joint WebGPU budget & alignment gate pairing a `.ply`/`.spz`/`.glb` splat with a companion PBR `.glb`, decoding PBR mesh buffers, world-space AABBs (with node `scale`/`matrix`), and embedded PNG (`IHDR`)/JPEG (`SOF`)/KTX2/WebP texture VRAM (RGBA8 + 1.33× mipmaps) against `SG301`–`SG303`, with `--format text|json|markdown|html` and create-only `--out` (`report.json`, `report.md`, CSP `report.html`, `hybrid-budget-card.svg`).
3. **`check <asset-path>`** — Parses ASCII/binary `.ply` (SH-0..4), Niantic `.spz` (v1–v3 full decode with quaternion overflow detection + v4 plaintext header/ILV/TOC validation), and `KHR_gaussian_splatting` `.gltf`/`.glb`; checks `SG101`–`SG204`, supports `--fast` stride sampling, enforces exit codes `0`/`1`/`2`, and writes create-only reports + `budget-card.svg`.
4. **`estimate-savings <asset-path>`** — Read-only estimator reporting transfer payload, WebGPU VRAM (base splats + higher-order SH-0..4 + radix sort scratch), and projected savings from stripping SH degrees (`--strip-sh-degree 0|1|2|3`) and quantizing `.ply` to `.spz`.
5. **`strip <input.ply> --out <new.ply>`** — Create-only repair tool converting ASCII, binary LE, or binary BE `.ply` into compact `binary_little_endian` `.ply` with **channel-major SH slicing** (`--sh-degree 0..4`), `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, and `--max-scale-m`.

---

## 15-Second Quickstart

### Run without installing

```bash
PYTHONPATH=src python -B -m splatgate --version
python -B examples/run_v03_demo.py
python -B examples/run_demo.py
```

### Install from GitHub or editable checkout

```bash
python -m pip install --no-deps -e .
splatgate --version
```

### Core CLI Workflow

```bash
# 1. Pack & sanitize SH-3 PLY -> KHR_gaussian_splatting SH-0 GLB (create-only, exits 0)
splatgate pack-glb examples/hero-splat-raw.ply --out ./hero-sh0.glb --sh-degree 0 --drop-nan --drop-zero-quat --normalize-quats --max-scale-m 10

# 2. Round-trip verify packed GLB passes mobile-webgpu check cleanly (exits 0)
splatgate check ./hero-sh0.glb --target mobile-webgpu

# 3. Catch 1000x mm-vs-m PBR scale mismatch (SG302, exits 1) + create-only hybrid report bundle
splatgate hybrid-budget ./hero-sh0.glb --pbr examples/prop-1000x.glb --profile mobile-webgpu-128m --out ./hybrid-report

# 4. Verify aligned Splat + PBR scene passes joint WebGPU budget & scale parity (exits 0)
splatgate hybrid-budget ./hero-sh0.glb --pbr examples/prop-aligned.glb --profile mobile-webgpu-128m

# 5. Audit broken PLY / mixed GLB (exits 1), strip PLY, or estimate .spz savings (exits 0)
splatgate check examples/broken-splat.ply --target mobile-webgpu --contract examples/custom-contract.json --out ./splatgate-report
splatgate check examples/mixed-misuse.glb --target mobile-webgpu
splatgate strip examples/broken-splat.ply --out ./clean-sh0.ply --sh-degree 0 --drop-nan --drop-zero-quat --normalize-quats --max-scale-m 10
splatgate estimate-savings examples/broken-splat.ply --strip-sh-degree 0
```

### GitHub Action (`action.yml`)

```yaml
- uses: LeeJUNhao791/splatgate@v0.3.0
  with:
    path: assets/scene.spz
    target: mobile-webgpu
    fail-on: medium
    report-dir: splatgate-report
```

---

## Deterministic Rule Table (`SG101`–`SG303`)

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
| `SG301` | `SG3xx` | high | **Hybrid WebGPU VRAM & storage cap**: splat GPU storage buffer (base + SH + sort scratch) exceeds `maxStorageBufferBindingSize` (128 MiB default), or combined `splat + PBR mesh + PBR texture (RGBA8+1.33× mips)` exceeds `--max-total-vram-mib`. |
| `SG302` | `SG3xx` | high | **Hybrid physical scale & coordinate-frame parity**: Splat vs companion PBR `.glb` AABB diagonal ratio exceeds `--max-scale-ratio` (default `25x`, flagging `100x` cm-vs-m / `1000x` mm-vs-m mismatches) or extreme origin center displacement. |
| `SG303` | `SG3xx` | medium | **Missing glTF `POSITION` bounds**: `.glb`/`.gltf` `KHR_gaussian_splatting` primitive lacks required `POSITION` accessor `min`/`max` bounds for frustum culling (repack with `splatgate pack-glb`). |

---

## Built-In WebGPU Profiles & Measured Performance

### Single-Asset (`check --target`) & Hybrid (`hybrid-budget --profile`) Profiles

| Command / Profile | Primary Limit | VRAM Cap | Secondary Cap |
| --- | ---: | ---: | :---: |
| `check --target mobile-webgpu` (default) | 250,000 splats | 64 MiB | 25 MiB / SH-1 |
| `check --target xr-standalone` | 150,000 splats | 48 MiB | 15 MiB / SH-0 |
| `check --target desktop-webgpu` | 1,500,000 splats | 512 MiB | 150 MiB / SH-3 |
| `hybrid-budget --profile mobile-webgpu-128m` (default) | 128 MiB storage buf | 256 MiB total | 25× scale ratio |
| `hybrid-budget --profile mobile-webgpu-256m` | 256 MiB storage buf | 512 MiB total | 25× scale ratio |
| `hybrid-budget --profile desktop-webgpu` | 1,024 MiB storage buf | 2,048 MiB total | 50× scale ratio |

**Transparent VRAM model**: `Base Splat Buffer` (`64 B/splat`) + `Higher-Order SH Buffer` (`0 / 36 / 96 / 180 / 288 B/splat` for SH-0..4) + `WebGPU Radix Sort & 2D Projection Scratch` (`48 B/splat` + prefix-sum histogram, min 64 KiB) + (in `hybrid-budget`) `PBR Mesh Buffers` + `PBR Textures` (`width × height × 4 × 4/3` RGBA8 + 1.33× mipmap chain decoded from PNG/JPEG/KTX2/WebP headers). SPZ transfer projections use the empirical conservative ratio `0.65` for SPZ v1–v3 gzip sizing.

### Measured Benchmark (250k SH-3 Binary `.ply`, 56.27 MiB)

Measured locally on Python 3.12.7 (Windows, zero third-party deps) against a dynamically generated 250,000-splat SH-3 binary little-endian `.ply` (`59,001,477 B`):

| Mode | Splat Coverage | v0.1.0-preview.1 | v0.2.0 / v0.3.0 | Speedup |
| :--- | :---: | ---: | ---: | ---: |
| `check` (full scan) | `250,000 / 250,000` (100%) | `979.1 ms` | **`550.1 ms`** | **1.78×** |
| `check --fast` (stride `13`) | `19,231 / 250,000` (sampled) | — | **`124.1 ms`** | **7.89×** |

*Note: Small bundled synthetic fixtures (`64`–`256` splats) finish `pack-glb`, `check`, and `hybrid-budget` in `3–10 ms` each; `--fast` is transparently marked `scan_mode: "fast_sampled"` in all outputs.*

---

## CLI Reference & Three-State Exit Contract

| Command | Purpose | Key Flags |
| --- | --- | :--- |
| `splatgate pack-glb <in.ply> --out <new.glb>` | Create-only `.ply` → `KHR_gaussian_splatting` `.glb` packer | `--sh-degree 0\|1\|2\|3`, `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, `--max-scale-m X`, `--format text\|json\|markdown`, `--max-file-bytes N` |
| `splatgate hybrid-budget <splat> --pbr <m.glb>` | Read-only joint Splat + PBR WebGPU VRAM & scale-parity gate | `--profile mobile-webgpu-128m\|mobile-webgpu-256m\|desktop-webgpu`, `--max-storage-buffer-mib X`, `--max-total-vram-mib X`, `--max-scale-ratio X`, `--format text\|json\|markdown\|html`, `--out <new-dir>`, `--max-file-bytes N` |
| `splatgate check <asset-path>` | Read-only audit of `.ply`, `.spz`, `.glb`, or `.gltf` 3DGS assets | `--target`, `--contract <json>`, `--out <new-dir>`, `--format text\|json`, `--fail-on high\|medium\|low`, `--fast`, `--sample-cap N`, `--max-file-bytes N` |
| `splatgate estimate-savings <asset-path>` | Read-only VRAM, radix sort scratch, SH strip, and `.spz` savings estimator | `--strip-sh-degree 0\|1\|2\|3`, `--format text\|json`, `--max-file-bytes N` |
| `splatgate strip <input.ply> --out <new.ply>` | Create-only `.ply` repair & channel-major SH stripper (outputs binary LE) | `--sh-degree 0\|1\|2\|3\|4`, `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, `--max-scale-m X`, `--format text\|json`, `--max-file-bytes N` |
| `splatgate --version` | Print installed version (`splatgate 0.3.0`) and exit `0` | — |

| Exit | Status | Meaning |
| :---: | :---: | :--- |
| `0` | `pass` / `ok` | All blocking `SG101`–`SG303` checks passed, or `pack-glb` / `estimate-savings` / `strip` / `--version` succeeded. |
| `1` | `fail` | Valid asset(s) parsed; at least one `SG101`–`SG204` rule (`check`) or `SG301`–`SG303` rule (`hybrid-budget`) failed. |
| `2` | `unable` | Invalid args, missing/corrupt/oversized/unsupported format (incl. `.splat`/`.ksplat`/`.sog` hints & SPZ v4 `E_ZSTD_UNAVAILABLE`), traversal/symlink, gzip-bomb, empty output, or existing `--out`. |

---

## Honest Boundaries & Format Support

- **SPZ v4 & ZSTD**: `splatgate` validates the 32-byte plaintext `NGSP` v4 header, ILV extension records, and TOC bounds offline with pure stdlib. Because Python 3.11–3.13 stdlib has no ZSTD codec, v4 files fail closed with `E_ZSTD_UNAVAILABLE` (exit `2`, reporting parsed header/TOC counts) instead of claiming a false `PASS`.
- **Synthetic demo fixtures**: `examples/` assets (`hero-splat-raw.ply`, `prop-1000x.glb`, `prop-aligned.glb`, `broken-splat.ply`, `mixed-misuse.glb`, `clean-splat.spz`), transcripts, SVGs, and 15s GIFs are generated locally via `examples/build_fixtures.py`, `examples/run_v03_demo.py`, and `examples/run_demo.py` from real CLI runs; real-world CC0 dataset calibration is planned for a future release.
- **Fail-closed safety & redaction**: Rejects `..` traversal, symlinks/reparse points, oversized inputs, gzip bombs, and existing `--out` files or directories (`exit 2`). Redacts host user paths (`<USER_HOME>`) and secret prefixes (`<REDACTED_SECRET>`) across all outputs and emits zero-script CSP HTML (`script-src 'none'`).
- **Pairs with [`gltf-shipgate`](https://github.com/LeeJUNhao791/gltf-shipgate)** for standalone PBR/triangle GLB CI gating; see also the [core single-asset audit overview](docs/assets/splatgate-demo.svg).

---

## Verification

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -v
python -B examples/run_demo.py
python -B examples/run_v03_demo.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [CHANGELOG.md](CHANGELOG.md), and [LICENSE](LICENSE).
