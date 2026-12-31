# splatgate

[![CI](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LeeJUNhao791/splatgate)](https://github.com/LeeJUNhao791/splatgate/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) | **简体中文**

**别把失控的多分块 3DGS 流式 LOD 金字塔、200MB 含 NaN 爆炸的高斯泼溅或 1000 倍比例错位的混合场景塞进移动端 WebGPU：离线门禁 `tileset.json` 流式 LOD 层级与并发 `StorageBuffer` 上限，一键将 `.ply` 打包为 `KHR_gaussian_splatting` `.glb`，并审计 `.ply`/`.spz`/glTF + PBR 预算。**

*纯 Python 3.11+ 标准库 &middot; 零第三方运行时依赖 &middot; 100% 离线确定性内核 &middot; 跨平台（Linux / macOS / Windows）*

[v0.4.0 流式 LOD 演示输出](docs/assets/stream-lod-demo-transcript.txt) &middot; [v0.3.0 混合打包演示输出](docs/assets/hybrid-pack-demo-transcript.txt) &middot; [核心审计演示输出](docs/assets/splatgate-demo-transcript.txt) &middot; [v0.4.0 演示生成脚本](examples/run_v04_demo.py) — *15 秒终端 GIF 与概览 SVG 均由本地合成样例的真实离线 CLI 运行结果以纯 Python 标准库渲染，并非浏览器实时 WebGPU 录屏。*

![splatgate v0.4.0 15 秒离线多分块 stream-lod 与 WebGPU StorageBuffer 终端演示](docs/assets/stream-lod-demo.gif)

![splatgate v0.4.0 多分块 3DGS 流式 LOD 金字塔与并发 WebGPU 门禁概览](docs/assets/stream-lod-demo.svg)

---

## 为什么需要 `splatgate`？

训练与分块管线导出的 3D 高斯泼溅（3DGS）资产常在移动端 WebGPU 与一体机 WebXR 上瞬间爆表：多分块流式 `tileset.json` 金字塔在根节点塞入臃肿 `SH-3` 块拖死首屏渲染，层内巨型长尾分块破坏流式帧率平滑，父子 LOD 点数/误差倒挂或包围盒越界导致视锥裁剪闪烁截断，并发可见分块绑定超过 `8` 个 `StorageBuffer`（`maxStorageBuffersPerShaderStage`）或叠加全局基数排序暂存后撑爆移动端 `128 MiB` 显存——此外还伴随 `NaN`/`Inf` 坐标、零四元数、细针/尺度爆炸噪点、Draco/KTX2 误套泼溅与 `1000x` 毫米当米的 PBR 尺度错位。

`splatgate` v0.4.0 提供六个确定性、离线、零依赖的核心命令：

1. **`stream-lod <manifest-or-dir>`** *（v0.4.0 新增）* — 严格只读的多分块 3DGS / `KHR_gaussian_splatting` 流式 LOD 金字塔与 WebGPU 并发 `StorageBuffer` 门禁，原生兼容 3D Tiles `tileset.json` 树（`box`/`sphere`/`aabb`）与分层 `stream-manifest.json`（`levels`/`chunks`、`concurrent_views`、`frustum_group`），执行 `SG401`–`SG403` 判定，支持 `--format text|json|markdown|html` 与只创建 `--out`（`report.json`、`report.md`、CSP `report.html`、`stream-lod-card.svg`）。
2. **`pack-glb <input.ply> --out <new.glb>`** — 只创建纯标准库打包器，将 ASCII/小端/大端 `.ply` 打包为 4 字节对齐的 glTF 2.0 `KHR_gaussian_splatting` `.glb`（`POINTS` 图元、精确 float32 `POSITION` `min`/`max` 包围盒、按通道块裁剪 `--sh-degree 0..3`、`--drop-nan`、`--drop-zero-quat`、`--normalize-quats`、`--max-scale-m`），且可直接通过 `splatgate check` 往返校验。
3. **`hybrid-budget <splat-asset> --pbr <model.glb>`** — 只读联合 WebGPU 显存与物理尺度门禁，将 `.ply`/`.spz`/`.glb` 泼溅与伴生 PBR `.glb` 联合分析：解码 PBR 网格缓冲、应用节点 `scale`/`matrix` 后的世界空间 AABB 与内嵌 PNG/JPEG/KTX2/WebP 纹理显存（RGBA8 + 1.33× mipmap），按 `SG301`–`SG303` 判定并输出 `hybrid-budget-card.svg`。
4. **`check <asset-path>`** — 解析 ASCII/二进制 `.ply`（SH-0..4）、Niantic `.spz`（v1–v3 完整解码并检测四元数超界溢出 + v4 明文头/ILV/TOC 校验）与 `KHR_gaussian_splatting` `.gltf`/`.glb`；检查 `SG101`–`SG204`，支持 `--fast` 步长采样，执行退出码 `0`/`1`/`2`，并支持只创建报告包与 `budget-card.svg`。
5. **`estimate-savings <asset-path>`** — 只读体量与显存估算器，给出传输体积、WebGPU 显存（基础高斯 + 高阶 SH-0..4 + 基数排序暂存）及剥离球谐（`--strip-sh-degree 0|1|2|3`）与转 `.spz` 预期节省。
6. **`strip <input.ply> --out <new.ply>`** — 只创建修复工具，将 ASCII、二进制小端或大端 `.ply` 输出为紧凑 `binary_little_endian` `.ply`，支持 **按通道块（channel-major）精准裁剪 SH**（`--sh-degree 0..4`）、`--drop-nan`、`--drop-zero-quat`、`--normalize-quats` 与 `--max-scale-m`。

---

## 15 秒快速上手

### 免安装直接运行

```bash
PYTHONPATH=src python -B -m splatgate --version
python -B examples/run_v04_demo.py
python -B examples/run_v03_demo.py
python -B examples/run_demo.py
```

### 从 GitHub 或可编辑模式本地安装

```bash
python -m pip install --no-deps -e .
splatgate --version
```

### 核心工作流示例

```bash
# 1. 按移动端 WebGPU 上限门禁多分块 3D Tiles 流式 LOD 金字塔（退出码 0，输出只创建报告包）
splatgate stream-lod examples/stream-ready-tileset.json --profile mobile-webgpu-128m --out ./stream-lod-report

# 2. 一键拦截首屏分块膨胀（SG401）、LOD/包围盒越界/远景 SH-3（SG402）与 >8 StorageBuffer 超限（SG403，退出码 1）
splatgate stream-lod examples/stream-broken-tileset.json --max-entry-mb 0.02 --vram-budget-mb 0.05

# 3. 清理并将 SH-3 PLY 打包为 KHR_gaussian_splatting SH-0 GLB 并完成往返校验（退出码 0）
splatgate pack-glb examples/hero-splat-raw.ply --out ./hero-sh0.glb --sh-degree 0 --drop-nan --drop-zero-quat --normalize-quats --max-scale-m 10
splatgate check ./hero-sh0.glb --target mobile-webgpu

# 4. 门禁 Splat + 伴生 PBR GLB 联合显存与物理尺度（1000x 错位返回 1，对齐场景返回 0）
splatgate hybrid-budget ./hero-sh0.glb --pbr examples/prop-1000x.glb --profile mobile-webgpu-128m
splatgate hybrid-budget ./hero-sh0.glb --pbr examples/prop-aligned.glb --profile mobile-webgpu-128m

# 5. 审计故障 PLY / 混合 GLB（退出码 1）、执行 PLY 剥离或估算 .spz 节省（退出码 0）
splatgate check examples/broken-splat.ply --target mobile-webgpu --contract examples/custom-contract.json
splatgate strip examples/broken-splat.ply --out ./clean-sh0.ply --sh-degree 0 --drop-nan --drop-zero-quat --normalize-quats --max-scale-m 10
splatgate estimate-savings examples/broken-splat.ply --strip-sh-degree 0
```

### GitHub Action（`action.yml`）

```yaml
- uses: LeeJUNhao791/splatgate@v0.4.0
  with:
    path: assets/scene.spz
    target: mobile-webgpu
    fail-on: medium
    report-dir: splatgate-report
```

---

## 确定性检测规则表（`SG101`–`SG403`）

| 规则编号 | 规则族 | 严重级别 | 检测内容 |
| :---: | :---: | :---: | :--- |
| `SG101` | `SG1xx` | high | 检测位置、尺度、旋转、不透明度或球谐系数（`f_dc_*`、`f_rest_*`、`SH_DEGREE_*`）中的 `NaN` / `Inf` 非有限数值。 |
| `SG102` | `SG1xx` | high | 检测未归一化/零长度四元数（`\|norm(q) - 1.0\| > 容差` 或 `norm(q) <= 1e-6`），**并在截断前捕获 SPZ v1–v3 的 `sum_sq > 1.0` 打包超界溢出**。 |
| `SG103` | `SG1xx` | high / medium | 检测尺度畸变：细针/扁片长宽比（`> 100x`）、对数/线性尺度爆炸（默认 `> 10m`）或坍塌/非正尺度（并在 metadata 记录 SPZ `0`/`255` 饱和计数）。 |
| `SG104` | `SG1xx` | medium | 检测 AABB / 单位量级 / 原点偏移异常：包围球半径 `> 100m`（疑似 mm 当 m 导出导致 1000 倍爆炸）或质心偏离原点 `> 50m`。 |
| `SG201` | `SG2xx` | high | 高斯数量超出目标档位或 `--contract` 上限（`mobile-webgpu` 250k、`xr-standalone` 150k、`desktop-webgpu` 1.5M）。 |
| `SG202` | `SG2xx` | high | 估算 WebGPU 显存（基础 + SH + 基数排序暂存）或传输体积超出目标档位/契约预算（`mobile-webgpu` 64 MiB 显存 / 25 MiB 传输）。 |
| `SG203` | `SG2xx` | high / medium | 球谐阶数膨胀（`sh_degree > profile.max_sh_degree`，完整支持 SH-0..4），并附精确显存与 `.spz` 节省估算。 |
| `SG204` | `SG2xx` | high | 管线误用：对 `KHR_gaussian_splatting` 图元附加 `KHR_draco_mesh_compression`、将 KTX2/ETC1S/UASTC/有损纹理映射到球谐/协方差，或直接交付 ASCII `.ply`。 |
| `SG301` | `SG3xx` | high | **混合 WebGPU 显存与存储缓冲门禁**：泼溅 GPU 存储缓冲（基础 + SH + 排序暂存）超出 `maxStorageBufferBindingSize`（默认 128 MiB），或 `splat + PBR 网格 + PBR 纹理（RGBA8+1.33× mipmap）` 联合显存超出 `--max-total-vram-mib`。 |
| `SG302` | `SG3xx` | high | **混合场景物理尺度与坐标系一致性门禁**：对比 Splat 与伴生 PBR `.glb` 世界空间 AABB 对角线比例，拦截超过 `--max-scale-ratio`（默认 `25x`，识别 `100x` cm-vs-m / `1000x` mm-vs-m 错位）或极端原点偏移。 |
| `SG303` | `SG3xx` | medium | **glTF `POSITION` 包围盒缺失**：`.glb`/`.gltf` 的 `KHR_gaussian_splatting` 图元缺失视锥裁剪必需的 `POSITION` `min`/`max` 边界（建议使用 `splatgate pack-glb` 重新打包）。 |
| `SG401` | `SG4xx` | high / medium | **首屏入口分块膨胀与长尾偏斜**：最粗首屏 LOD 超出 `--max-entry-mb` / `--max-entry-splats`，或同层分块最大体量超出中位数 `3.0×`（且 `> 2 MiB` 或 `> 50,000` 点）引发帧率卡顿。 |
| `SG402` | `SG4xx` | high / medium | **LOD 层级倒挂、空间包围盒越界与远景球谐浪费**：子层总点数 `<` 父层、子块 `geometricError >= 父块`、实际解码坐标越出自身/父节点 `boundingVolume` 超 `--bounds-epsilon`（`0.05m`）或含 `NaN`/`Inf`，或非最细预览层携带 `SH >= 2`。 |
| `SG403` | `SG4xx` | high | **并发 WebGPU `StorageBuffer` 与排序显存超限**：最坏并发视锥分块集超出 `--max-storage-buffers`（`8` 个 `maxStorageBuffersPerShaderStage`）、单块超出 `maxStorageBufferBindingSize`（移动端 `128 MiB`）或并发 `基础 + SH + 全局基数排序` 显存超限。 |

---

## 内置 WebGPU 档位与实测性能基准

### 流式金字塔（`stream-lod`）、混合场景（`hybrid-budget`）与单资产（`check`）档位

| 命令 / 档位 | 主预算上限 | 显存上限 | 次级上限 |
| --- | ---: | ---: | :---: |
| `stream-lod --profile mobile-webgpu-128m`（默认） | 首屏 8 MiB / 300k | 128 MiB 并发显存 | 8 个 `StorageBuffer` |
| `stream-lod --profile desktop-webgpu-256m` | 首屏 16 MiB / 750k | 256 MiB 并发显存 | 8 个 `StorageBuffer` |
| `hybrid-budget --profile mobile-webgpu-128m`（默认） | 128 MiB 存储缓冲 | 256 MiB 联合显存 | 25× 尺度比 |
| `hybrid-budget --profile mobile-webgpu-256m` | 256 MiB 存储缓冲 | 512 MiB 联合显存 | 25× 尺度比 |
| `hybrid-budget --profile desktop-webgpu` | 1,024 MiB 存储缓冲 | 2,048 MiB 联合显存 | 50× 尺度比 |
| `check --target mobile-webgpu`（默认） | 250,000 高斯 | 64 MiB | 25 MiB / SH-1 |
| `check --target xr-standalone` | 150,000 高斯 | 48 MiB | 15 MiB / SH-0 |
| `check --target desktop-webgpu` | 1,500,000 高斯 | 512 MiB | 150 MiB / SH-3 |

**透明显存与绑定槽位模型**：`基础高斯缓冲`（`64 B/高斯`，占 `1` 个 `StorageBuffer`）+ `高阶球谐缓冲`（SH-0..4 分别为 `0 / 36 / 96 / 180 / 288 B/高斯`；`SH >= 1` 时默认独立占 `+1` 个 `StorageBuffer`，亦可用 `--buffers-per-chunk` 覆盖）+ `WebGPU 基数排序与 2D 投影暂存`（`48 B/高斯` + 前缀和直方图，下限 64 KiB，`stream-lod` 按并发激活总点数统一汇总）+（`hybrid-budget` 下）`PBR 网格缓冲` + `PBR 纹理显存`（`宽 × 高 × 4 × 4/3` RGBA8 + 1.33× mipmap）。

### 实测性能基准（250k SH-3 二进制 `.ply`，56.27 MiB）

本地实测环境：Python 3.12.7（Windows，零第三方依赖），目标为动态生成的 250,000 点 SH-3 小端二进制 `.ply`（`59,001,477 B`）：

| 模式 | 点云覆盖率 | v0.1.0-preview.1 | v0.2.0–v0.4.0 | 加速比 |
| :--- | :---: | ---: | ---: | ---: |
| `check`（全量扫描） | `250,000 / 250,000` (100%) | `979.1 ms` | **`550.1 ms`** | **1.78×** |
| `check --fast`（步长 `13`） | `19,231 / 250,000` (采样) | — | **`124.1 ms`** | **7.89×** |

*说明：多分块合成 `stream-lod` 金字塔（`5`–`7` 个分块）完整离线审计仅需 `20–150 ms`；`check --fast` 在所有输出中均显式标注 `scan_mode: "fast_sampled"`。*

---

## CLI 参考与三态退出码契约

| 命令 | 用途 | 关键参数 |
| --- | --- | :--- |
| `splatgate stream-lod <manifest-or-dir>` | 只读多分块 3DGS LOD 金字塔与 WebGPU `StorageBuffer`/显存门禁 | `--profile mobile-webgpu-128m\|desktop-webgpu-256m`, `--max-storage-buffers 8`, `--buffers-per-chunk N`, `--max-active-chunks N`, `--max-entry-mb X`, `--max-entry-splats N`, `--vram-budget-mb X`, `--bounds-epsilon M`, `--format text\|json\|markdown\|html`, `--out <new-dir>` |
| `splatgate pack-glb <in.ply> --out <new.glb>` | 只创建 `.ply` → `KHR_gaussian_splatting` `.glb` 打包器 | `--sh-degree 0\|1\|2\|3`, `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, `--max-scale-m X`, `--format text\|json\|markdown`, `--max-file-bytes N` |
| `splatgate hybrid-budget <splat> --pbr <m.glb>` | 只读联合 Splat + PBR WebGPU 显存与物理尺度门禁 | `--profile mobile-webgpu-128m\|mobile-webgpu-256m\|desktop-webgpu`, `--max-storage-buffer-mib X`, `--max-total-vram-mib X`, `--max-scale-ratio X`, `--format text\|json\|markdown\|html`, `--out <new-dir>`, `--max-file-bytes N` |
| `splatgate check <asset-path>` | 只读审计 `.ply`、`.spz`、`.glb` 或 `.gltf` 3DGS 资产 | `--target`, `--contract <json>`, `--out <new-dir>`, `--format text\|json`, `--fail-on high\|medium\|low`, `--fast`, `--sample-cap N`, `--max-file-bytes N` |
| `splatgate estimate-savings <asset-path>` | 只读估算显存、基数排序暂存、剥离球谐与转 `.spz` 收益 | `--strip-sh-degree 0\|1\|2\|3`, `--format text\|json`, `--max-file-bytes N` |
| `splatgate strip <input.ply> --out <new.ply>` | 只创建 `.ply` 修复与按通道块 SH 剥离工具（输出小端二进制） | `--sh-degree 0\|1\|2\|3\|4`, `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, `--max-scale-m X`, `--format text\|json`, `--max-file-bytes N` |
| `splatgate --version` | 输出已安装版本号（`splatgate 0.4.0`）并退出 `0` | — |

| 退出码 | 状态 | 含义 |
| :---: | :---: | :--- |
| `0` | `pass` / `ok` | 所有阻断级 `SG101`–`SG403` 检查均通过，或 `pack-glb` / `estimate-savings` / `strip` / `--version` 执行成功。 |
| `1` | `fail` | 有效资产/清单已解析，但至少触发一条 `SG101`–`SG204`（`check`）、`SG301`–`SG303`（`hybrid-budget`）或 `SG401`–`SG403`（`stream-lod`）规则。 |
| `2` | `unable` | 参数无效、文件缺失/损坏/超限/格式不支持（含 `.splat`/`.ksplat`/`.sog` 转换提示与 SPZ v4 `E_ZSTD_UNAVAILABLE`）、路径穿越/外部 URI/软链接、gzip 炸弹、空输出或 `--out` 已存在（`E_OUTPUT_EXISTS`）。 |

---

## 诚实边界与格式支持说明

- **SPZ v4 与 ZSTD**：纯标准库离线完整校验 32 字节明文 `NGSP` v4 文件头、ILV 扩展记录与 TOC 边界。因 Python 3.11–3.13 标准库不含 ZSTD 解码器，遇到 v4 文件一律以 `E_ZSTD_UNAVAILABLE`（退出码 `2`，附带解析出的头/TOC 统计）失败关闭，绝不虚假通过。
- **合成演示样例与历史动图资产**：`examples/` 样例（`stream-ready-tileset.json`、`stream-broken-tileset.json`、`hero-splat-raw.ply`、`prop-1000x.glb`、`prop-aligned.glb`、`broken-splat.ply`、`mixed-misuse.glb`、`clean-splat.spz`）、[v0.3.0 混合门禁 GIF](docs/assets/hybrid-pack-demo.gif)、[v0.3.0 混合门禁 SVG](docs/assets/hybrid-pack-demo.svg) 与[单资产审计 SVG](docs/assets/splatgate-demo.svg) 均由 [`examples/build_fixtures.py`](examples/build_fixtures.py)、`examples/run_v04_demo.py`、`examples/run_v03_demo.py` 与 `examples/run_demo.py` 生成。
- **失败关闭安全与脱敏**：拒绝 `..` 路径穿越、外部/远程分块 URI、软链接/重解析点、超大文件、gzip 炸弹与已存在 `--out` 文件或目录（退出码 `2`）。跨 stdout、stderr 与全部报告自动脱敏宿主路径（`<USER_HOME>`）与密钥前缀（`<REDACTED_SECRET>`），并生成零脚本 CSP HTML（`script-src 'none'`）。
- **协同矩阵**：与 [`gltf-shipgate`](https://github.com/LeeJUNhao791/gltf-shipgate) 联合覆盖多资产 WebGPU 管线中的独立静态 PBR/三角网格 GLB 门禁。

---

## 本地验证

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -v
python -B examples/run_demo.py
python -B examples/run_v03_demo.py
python -B examples/run_v04_demo.py
```

另见 [CONTRIBUTING.md](CONTRIBUTING.md)、[SECURITY.md](SECURITY.md)、[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)、[CHANGELOG.md](CHANGELOG.md) 与 [LICENSE](LICENSE)。
