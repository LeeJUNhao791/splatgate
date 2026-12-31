# splatgate

[![CI](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LeeJUNhao791/splatgate)](https://github.com/LeeJUNhao791/splatgate/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

**Don't ship broken multi-chunk 3DGS LOD pyramids, 200MB NaN-exploded splats, or 1000x-misaligned hybrid scenes to mobile WebGPU: gate streaming `tileset.json` LOD pyramids & concurrent `StorageBuffer` limits, pack `.ply` into `KHR_gaussian_splatting` `.glb`, and audit `.ply`/`.spz`/glTF + PBR budgets offline.**

*Pure Python 3.11+ standard library &middot; Zero third-party runtime dependencies &middot; 100% offline deterministic core &middot; Cross-platform (Linux, macOS, Windows)*

[v0.4.0 stream-lod transcript](docs/assets/stream-lod-demo-transcript.txt) &middot; [v0.3.0 hybrid/pack transcript](docs/assets/hybrid-pack-demo-transcript.txt) &middot; [Core audit transcript](docs/assets/splatgate-demo-transcript.txt) &middot; [v0.4.0 demo builder](examples/run_v04_demo.py) — *The 15-second terminal GIFs and overview SVGs are rendered from real offline CLI runs on synthetic fixtures using pure Python stdlib, not a live browser WebGPU recording.*

![splatgate v0.4.0 15-second offline multi-chunk stream-lod and WebGPU StorageBuffer terminal demo](docs/assets/stream-lod-demo.gif)

![splatgate v0.4.0 multi-chunk 3DGS streaming LOD pyramid and concurrent WebGPU gate overview](docs/assets/stream-lod-demo.svg)

---

## Why `splatgate`?

3D Gaussian Splatting (3DGS) assets coming out of training and tiling pipelines routinely break mobile WebGPU and standalone WebXR limits: multi-chunk streaming `tileset.json` pyramids ship bloated `SH-3` root chunks that stall first paint, fat-tail chunk skew breaks streaming frame pacing, inverted LOD hierarchies or tight `boundingVolume` escapes cause severe frustum-culling pop-in, and active frustum views bind `> 8` concurrent `StorageBuffer`s (`maxStorageBuffersPerShaderStage`) or blow past `128 MiB` mobile VRAM once radix-sort scratch is allocated—on top of `NaN`/`Inf` positions, zero quaternions, needle/exploded floaters, Draco/KTX2 splat misuse, and `1000x` mm-vs-m PBR scale mismatches.

`splatgate` v0.4.0 provides six deterministic, offline, zero-dependency commands:

1. **`stream-lod <manifest-or-dir>`** *(New in v0.4.0)* — Strictly read-only multi-chunk 3DGS / `KHR_gaussian_splatting` streaming LOD pyramid & WebGPU `StorageBuffer` gate supporting 3D Tiles `tileset.json` hierarchies (`box`/`sphere`/`aabb`) and tiered `stream-manifest.json` (`levels`/`chunks`, `concurrent_views`, `frustum_group`) against `SG401`–`SG403`, with `--format text|json|markdown|html` and create-only `--out` (`report.json`, `report.md`, CSP `report.html`, `stream-lod-card.svg`).
2. **`pack-glb <input.ply> --out <new.glb>`** — Create-only pure-stdlib packer converting ASCII, binary LE, or binary BE `.ply` into a 4-byte aligned glTF 2.0 `KHR_gaussian_splatting` `.glb` (`POINTS` primitive, accurate float32 `POSITION` `min`/`max` bounds, channel-major `--sh-degree 0..3`, `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, `--max-scale-m`) that passes round-trip `splatgate check`.
3. **`hybrid-budget <splat-asset> --pbr <model.glb>`** — Read-only joint WebGPU budget & alignment gate pairing a `.ply`/`.spz`/`.glb` splat with a companion PBR `.glb`, decoding PBR mesh buffers, world-space AABBs (with node `scale`/`matrix`), and embedded PNG/JPEG/KTX2/WebP texture VRAM (RGBA8 + 1.33× mipmaps) against `SG301`–`SG303` + create-only `hybrid-budget-card.svg`.
4. **`check <asset-path>`** — Parses ASCII/binary `.ply` (SH-0..4), Niantic `.spz` (v1–v3 full decode with quaternion overflow detection + v4 plaintext header/ILV/TOC validation), and `KHR_gaussian_splatting` `.gltf`/`.glb`; checks `SG101`–`SG204`, supports `--fast` stride sampling, enforces exit codes `0`/`1`/`2`, and writes create-only reports + `budget-card.svg`.
5. **`estimate-savings <asset-path>`** — Read-only estimator reporting transfer payload, WebGPU VRAM (base splats + higher-order SH-0..4 + radix sort scratch), and projected savings from stripping SH degrees (`--strip-sh-degree 0|1|2|3`) and quantizing `.ply` to `.spz`.
6. **`strip <input.ply> --out <new.ply>`** — Create-only repair tool converting ASCII, binary LE, or binary BE `.ply` into compact `binary_little_endian` `.ply` with **channel-major SH slicing** (`--sh-degree 0..4`), `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, and `--max-scale-m`.

---

## 15-Second Quickstart

### Run without installing

```bash
PYTHONPATH=src python -B -m splatgate --version
python -B examples/run_v04_demo.py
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
# 1. Gate a multi-chunk 3D Tiles streaming LOD pyramid against mobile WebGPU limits (exits 0)
splatgate stream-lod examples/stream-ready-tileset.json --profile mobile-webgpu-128m --out ./stream-lod-report

# 2. Catch entry bloat (SG401), LOD/bounds/SH-3 violations (SG402) & >8 StorageBuffers (SG403, exits 1)
splatgate stream-lod examples/stream-broken-tileset.json --max-entry-mb 0.02 --vram-budget-mb 0.05

# 3. Pack & sanitize SH-3 PLY -> KHR_gaussian_splatting SH-0 GLB and round-trip verify (exits 0)
splatgate pack-glb examples/hero-splat-raw.ply --out ./hero-sh0.glb --sh-degree 0 --drop-nan --drop-zero-quat --normalize-quats --max-scale-m 10
splatgate check ./hero-sh0.glb --target mobile-webgpu

# 4. Gate joint Splat + companion PBR GLB VRAM & physical scale parity (exits 1 on 1000x, 0 on aligned)
splatgate hybrid-budget ./hero-sh0.glb --pbr examples/prop-1000x.glb --profile mobile-webgpu-128m
splatgate hybrid-budget ./hero-sh0.glb --pbr examples/prop-aligned.glb --profile mobile-webgpu-128m

# 5. Audit broken PLY / mixed GLB (exits 1), strip PLY, or estimate .spz savings (exits 0)
splatgate check examples/broken-splat.ply --target mobile-webgpu --contract examples/custom-contract.json
splatgate strip examples/broken-splat.ply --out ./clean-sh0.ply --sh-degree 0 --drop-nan --drop-zero-quat --normalize-quats --max-scale-m 10
splatgate estimate-savings examples/broken-splat.ply --strip-sh-degree 0
```

### GitHub Action (`action.yml`)

```yaml
- uses: LeeJUNhao791/splatgate@v0.4.0
  with:
    path: assets/scene.spz
    target: mobile-webgpu
    fail-on: medium
    report-dir: splatgate-report
```

---

## Deterministic Rule Table (`SG101`–`SG403`)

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
| `SG401` | `SG4xx` | high / medium | **Entry chunk bloat & fat-tail skew**: coarse first-paint LOD exceeds `--max-entry-mb` / `--max-entry-splats`, or intra-tier chunk skew exceeds `3.0×` median (`> 2 MiB` payload or `> 50,000` splats). |
| `SG402` | `SG4xx` | high / medium | **LOD hierarchy, spatial bounds & far-LOD SH waste**: child splats `<` parent splats, child `geometricError >= parent`, decoded splat AABB escaping self/parent `boundingVolume` beyond `--bounds-epsilon` (`0.05m`) or `NaN`/`Inf` coords, or non-finest LOD chunks carrying `SH >= 2`. |
| `SG403` | `SG4xx` | high | **Concurrent WebGPU `StorageBuffer` & VRAM overrun**: active chunk view exceeds `--max-storage-buffers` (`8` `maxStorageBuffersPerShaderStage`), single-chunk `maxStorageBufferBindingSize` (`128 MiB` mobile), or concurrent `base + SH + global radix-sort` VRAM budget. |

---

## Built-In WebGPU Profiles & Measured Performance

### Streaming (`stream-lod`), Hybrid (`hybrid-budget`) & Single-Asset (`check`) Profiles

| Command / Profile | Primary Limit | VRAM Cap | Secondary Cap |
| --- | ---: | ---: | :---: |
| `stream-lod --profile mobile-webgpu-128m` (default) | 8 MiB / 300k entry | 128 MiB active | 8 `StorageBuffer`s |
| `stream-lod --profile desktop-webgpu-256m` | 16 MiB / 750k entry | 256 MiB active | 8 `StorageBuffer`s |
| `hybrid-budget --profile mobile-webgpu-128m` (default) | 128 MiB storage buf | 256 MiB total | 25× scale ratio |
| `hybrid-budget --profile mobile-webgpu-256m` | 256 MiB storage buf | 512 MiB total | 25× scale ratio |
| `hybrid-budget --profile desktop-webgpu` | 1,024 MiB storage buf | 2,048 MiB total | 50× scale ratio |
| `check --target mobile-webgpu` (default) | 250,000 splats | 64 MiB | 25 MiB / SH-1 |
| `check --target xr-standalone` | 150,000 splats | 48 MiB | 15 MiB / SH-0 |
| `check --target desktop-webgpu` | 1,500,000 splats | 512 MiB | 150 MiB / SH-3 |

**Transparent VRAM & binding model**: `Base Splat Buffer` (`64 B/splat`, 1 `StorageBuffer`) + `Higher-Order SH Buffer` (`0 / 36 / 96 / 180 / 288 B/splat` for SH-0..4; +1 `StorageBuffer` when `SH >= 1` unless overridden by `--buffers-per-chunk`) + `WebGPU Radix Sort & 2D Projection Scratch` (`48 B/splat` + prefix-sum histogram, min 64 KiB, aggregated across concurrent active splats in `stream-lod`) + (in `hybrid-budget`) `PBR Mesh Buffers` + `PBR Textures` (`width × height × 4 × 4/3` RGBA8 + 1.33× mipmap chain).

### Measured Benchmark (250k SH-3 Binary `.ply`, 56.27 MiB)

Measured locally on Python 3.12.7 (Windows, zero third-party deps) against a dynamically generated 250,000-splat SH-3 binary little-endian `.ply` (`59,001,477 B`):

| Mode | Splat Coverage | v0.1.0-preview.1 | v0.2.0–v0.4.0 | Speedup |
| :--- | :---: | ---: | ---: | ---: |
| `check` (full scan) | `250,000 / 250,000` (100%) | `979.1 ms` | **`550.1 ms`** | **1.78×** |
| `check --fast` (stride `13`) | `19,231 / 250,000` (sampled) | — | **`124.1 ms`** | **7.89×** |

*Note: Multi-chunk synthetic `stream-lod` pyramids (`5`–`7` chunks) complete full offline audits in `20–150 ms`; `--fast` on `check` is transparently labeled `scan_mode: "fast_sampled"` in all outputs.*

---

## CLI Reference & Three-State Exit Contract

| Command | Purpose | Key Flags |
| --- | --- | :--- |
| `splatgate stream-lod <manifest-or-dir>` | Read-only multi-chunk 3DGS LOD pyramid & WebGPU `StorageBuffer`/VRAM gate | `--profile mobile-webgpu-128m\|desktop-webgpu-256m`, `--max-storage-buffers 8`, `--buffers-per-chunk N`, `--max-active-chunks N`, `--max-entry-mb X`, `--max-entry-splats N`, `--vram-budget-mb X`, `--bounds-epsilon M`, `--format text\|json\|markdown\|html`, `--out <new-dir>` |
| `splatgate pack-glb <in.ply> --out <new.glb>` | Create-only `.ply` → `KHR_gaussian_splatting` `.glb` packer | `--sh-degree 0\|1\|2\|3`, `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, `--max-scale-m X`, `--format text\|json\|markdown`, `--max-file-bytes N` |
| `splatgate hybrid-budget <splat> --pbr <m.glb>` | Read-only joint Splat + PBR WebGPU VRAM & scale-parity gate | `--profile mobile-webgpu-128m\|mobile-webgpu-256m\|desktop-webgpu`, `--max-storage-buffer-mib X`, `--max-total-vram-mib X`, `--max-scale-ratio X`, `--format text\|json\|markdown\|html`, `--out <new-dir>`, `--max-file-bytes N` |
| `splatgate check <asset-path>` | Read-only audit of `.ply`, `.spz`, `.glb`, or `.gltf` 3DGS assets | `--target`, `--contract <json>`, `--out <new-dir>`, `--format text\|json`, `--fail-on high\|medium\|low`, `--fast`, `--sample-cap N`, `--max-file-bytes N` |
| `splatgate estimate-savings <asset-path>` | Read-only VRAM, radix sort scratch, SH strip, and `.spz` savings estimator | `--strip-sh-degree 0\|1\|2\|3`, `--format text\|json`, `--max-file-bytes N` |
| `splatgate strip <input.ply> --out <new.ply>` | Create-only `.ply` repair & channel-major SH stripper (outputs binary LE) | `--sh-degree 0\|1\|2\|3\|4`, `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, `--max-scale-m X`, `--format text\|json`, `--max-file-bytes N` |
| `splatgate --version` | Print installed version (`splatgate 0.4.0`) and exit `0` | — |

| Exit | Status | Meaning |
| :---: | :---: | :--- |
| `0` | `pass` / `ok` | All blocking `SG101`–`SG403` checks passed, or `pack-glb` / `estimate-savings` / `strip` / `--version` succeeded. |
| `1` | `fail` | Valid asset/manifest parsed; at least one `SG101`–`SG204` (`check`), `SG301`–`SG303` (`hybrid-budget`), or `SG401`–`SG403` (`stream-lod`) rule failed. |
| `2` | `unable` | Invalid args, missing/corrupt/oversized/unsupported format (incl. `.splat`/`.ksplat`/`.sog` hints & SPZ v4 `E_ZSTD_UNAVAILABLE`), traversal/external URI/symlink, gzip-bomb, empty output, or existing `--out` (`E_OUTPUT_EXISTS`). |

---

## Honest Boundaries & Format Support

- **SPZ v4 & ZSTD**: `splatgate` validates the 32-byte plaintext `NGSP` v4 header, ILV extension records, and TOC bounds offline with pure stdlib. Because Python 3.11–3.13 stdlib has no ZSTD codec, v4 files fail closed with `E_ZSTD_UNAVAILABLE` (exit `2`, reporting parsed header/TOC counts) instead of claiming a false `PASS`.
- **Synthetic demo fixtures & companion visuals**: `examples/` fixtures (`stream-ready-tileset.json`, `stream-broken-tileset.json`, `hero-splat-raw.ply`, `prop-1000x.glb`, `prop-aligned.glb`, `broken-splat.ply`, `mixed-misuse.glb`, `clean-splat.spz`), [v0.3.0 hybrid GIF](docs/assets/hybrid-pack-demo.gif), [v0.3.0 hybrid SVG](docs/assets/hybrid-pack-demo.svg), and [core audit SVG](docs/assets/splatgate-demo.svg) are built via [`examples/build_fixtures.py`](examples/build_fixtures.py), `examples/run_v04_demo.py`, `examples/run_v03_demo.py`, and `examples/run_demo.py`.
- **Fail-closed safety & redaction**: Rejects `..` traversal, external/remote chunk URIs, symlinks/reparse points, oversized inputs, gzip bombs, and existing `--out` files or directories (`exit 2`). Redacts host user paths (`<USER_HOME>`) and secret prefixes (`<REDACTED_SECRET>`) across stdout, stderr, and all reports, and emits zero-script CSP HTML (`script-src 'none'`).
- **Pairs with [`gltf-shipgate`](https://github.com/LeeJUNhao791/gltf-shipgate)** for standalone PBR/triangle GLB CI gating across multi-asset WebGPU pipelines.

---

## Verification

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -v
python -B examples/run_demo.py
python -B examples/run_v03_demo.py
python -B examples/run_v04_demo.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [CHANGELOG.md](CHANGELOG.md), and [LICENSE](LICENSE).
