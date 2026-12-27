# splatgate

[![CI](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LeeJUNhao791/splatgate)](https://github.com/LeeJUNhao791/splatgate/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) | **简体中文**

**别把 200MB 含 NaN 爆炸的高斯泼溅或 1000 倍比例错位的混合场景塞进移动端 WebGPU：离线审计 `.ply`/`.spz`/`KHR_gaussian_splatting` glTF，一键将 `.ply` 打包为 `KHR_gaussian_splatting` `.glb`，并联合门禁 Splat + PBR 显存与物理尺度。**

*纯 Python 3.11+ 标准库 &middot; 零第三方运行时依赖 &middot; 100% 离线确定性内核 &middot; 跨平台（Linux / macOS / Windows）*

[v0.3.0 混合门禁与打包演示输出](docs/assets/hybrid-pack-demo-transcript.txt) &middot; [核心审计演示输出](docs/assets/splatgate-demo-transcript.txt) &middot; [合成样例生成脚本](examples/build_fixtures.py) — *15 秒终端 GIF 与概览 SVG 均由本地合成样例的真实离线 CLI 运行结果渲染，并非浏览器实时 WebGPU 录屏。*

![splatgate v0.3.0 15 秒离线 pack-glb 与 hybrid-budget 终端演示](docs/assets/hybrid-pack-demo.gif)

![splatgate v0.3.0 pack-glb 往返校验与 Splat + PBR 混合 WebGPU 门禁概览](docs/assets/hybrid-pack-demo.svg)

---

## 为什么需要 `splatgate`？

训练管线导出的 3D 高斯泼溅（3DGS）资产常在移动端 WebGPU 与一体机 WebXR 上瞬间爆表：原始 ASCII 或 SH-3/SH-4 `.ply` 为每个高斯携带 180–288 B 冗余高阶球谐；单个 `NaN`/`Inf` 坐标或零长度四元数就会污染 GPU 基数排序键值；细针/扁片或对数尺度爆炸的漂浮噪点拖垮分块光栅化；混合 PBR + Splat 管线常误将 `KHR_draco_mesh_compression` 或有损 KTX2/ETC1S 套在泼溅图元上；而混合场景落地时更常因泼溅存储缓冲超出 WebGPU 默认 `128 MiB` `maxStorageBufferBindingSize`、PBR 纹理撑爆联合显存或 CAD 道具毫米当米导出导致 `1000x` 比例错位而静默崩溃。

`splatgate` v0.3.0 提供五个确定性、离线、零依赖的核心命令：

1. **`pack-glb <input.ply> --out <new.glb>`** *（v0.3.0 新增）* — 只创建纯标准库打包器，将 ASCII/小端/大端 `.ply` 打包为 4 字节对齐的 glTF 2.0 `KHR_gaussian_splatting` `.glb`（`POINTS` 图元、精确 float32 `POSITION` `min`/`max` 包围盒、按通道块裁剪 `--sh-degree 0..3`、`--drop-nan`、`--drop-zero-quat`、`--normalize-quats`、`--max-scale-m`），且可直接通过 `splatgate check` 往返校验。
2. **`hybrid-budget <splat-asset> --pbr <model.glb>`** *（v0.3.0 新增）* — 只读联合 WebGPU 显存与物理尺度门禁，将 `.ply`/`.spz`/`.glb` 泼溅与伴生 PBR `.glb` 联合分析：纯标准库解析 PBR 网格缓冲、应用节点 `scale`/`matrix` 后的世界空间 AABB 以及内嵌 PNG（`IHDR`）/JPEG（`SOF`）/KTX2/WebP 纹理显存（RGBA8 + 1.33× mipmap），按 `SG301`–`SG303` 判定，支持 `--format text|json|markdown|html` 与只创建 `--out`（`report.json`、`report.md`、CSP `report.html`、`hybrid-budget-card.svg`）。
3. **`check <asset-path>`** — 解析 ASCII/二进制 `.ply`（SH-0..4）、Niantic `.spz`（v1–v3 完整解码并检测四元数超界溢出 + v4 明文头/ILV/TOC 校验）与 `KHR_gaussian_splatting` `.gltf`/`.glb`；检查 `SG101`–`SG204`，支持 `--fast` 步长采样，执行退出码 `0`/`1`/`2`，并支持只创建报告包与 `budget-card.svg`。
4. **`estimate-savings <asset-path>`** — 只读体量与显存估算器，给出传输体积、WebGPU 显存（基础高斯 + 高阶 SH-0..4 + 基数排序暂存）及剥离球谐（`--strip-sh-degree 0|1|2|3`）与转 `.spz` 预期节省。
5. **`strip <input.ply> --out <new.ply>`** — 只创建修复工具，将 ASCII、二进制小端或大端 `.ply` 输出为紧凑 `binary_little_endian` `.ply`，支持 **按通道块（channel-major）精准裁剪 SH**（`--sh-degree 0..4`）、`--drop-nan`、`--drop-zero-quat`、`--normalize-quats` 与 `--max-scale-m`。

---

## 15 秒快速上手

### 免安装直接运行

```bash
PYTHONPATH=src python -B -m splatgate --version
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
# 1. 清理并将 SH-3 PLY 打包为 KHR_gaussian_splatting SH-0 GLB（只创建输出，退出码 0）
splatgate pack-glb examples/hero-splat-raw.ply --out ./hero-sh0.glb --sh-degree 0 --drop-nan --drop-zero-quat --normalize-quats --max-scale-m 10

# 2. 往返验证打包后的 GLB 零告警通过 mobile-webgpu 门禁（退出码 0）
splatgate check ./hero-sh0.glb --target mobile-webgpu

# 3. 拦截 1000x mm-vs-m PBR 尺度爆炸（SG302，退出码 1）并输出只创建混合报告包
splatgate hybrid-budget ./hero-sh0.glb --pbr examples/prop-1000x.glb --profile mobile-webgpu-128m --out ./hybrid-report

# 4. 验证对齐后的 Splat + PBR 混合场景通过联合显存与尺度门禁（退出码 0）
splatgate hybrid-budget ./hero-sh0.glb --pbr examples/prop-aligned.glb --profile mobile-webgpu-128m

# 5. 审计故障 PLY / 混合 GLB（退出码 1）、执行 PLY 剥离或估算 .spz 节省（退出码 0）
splatgate check examples/broken-splat.ply --target mobile-webgpu --contract examples/custom-contract.json --out ./splatgate-report
splatgate check examples/mixed-misuse.glb --target mobile-webgpu
splatgate strip examples/broken-splat.ply --out ./clean-sh0.ply --sh-degree 0 --drop-nan --drop-zero-quat --normalize-quats --max-scale-m 10
splatgate estimate-savings examples/broken-splat.ply --strip-sh-degree 0
```

### GitHub Action（`action.yml`）

```yaml
- uses: LeeJUNhao791/splatgate@v0.3.0
  with:
    path: assets/scene.spz
    target: mobile-webgpu
    fail-on: medium
    report-dir: splatgate-report
```

---

## 确定性检测规则表（`SG101`–`SG303`）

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

---

## 内置 WebGPU 档位与实测性能基准

### 单资产（`check --target`）与混合场景（`hybrid-budget --profile`）档位

| 命令 / 档位 | 主预算上限 | 显存上限 | 次级上限 |
| --- | ---: | ---: | :---: |
| `check --target mobile-webgpu`（默认） | 250,000 高斯 | 64 MiB | 25 MiB / SH-1 |
| `check --target xr-standalone` | 150,000 高斯 | 48 MiB | 15 MiB / SH-0 |
| `check --target desktop-webgpu` | 1,500,000 高斯 | 512 MiB | 150 MiB / SH-3 |
| `hybrid-budget --profile mobile-webgpu-128m`（默认） | 128 MiB 存储缓冲 | 256 MiB 联合显存 | 25× 尺度比 |
| `hybrid-budget --profile mobile-webgpu-256m` | 256 MiB 存储缓冲 | 512 MiB 联合显存 | 25× 尺度比 |
| `hybrid-budget --profile desktop-webgpu` | 1,024 MiB 存储缓冲 | 2,048 MiB 联合显存 | 50× 尺度比 |

**透明显存模型**：`基础高斯缓冲`（`64 B/高斯`）+ `高阶球谐缓冲`（SH-0..4 分别为 `0 / 36 / 96 / 180 / 288 B/高斯`）+ `WebGPU 基数排序与 2D 投影暂存`（`48 B/高斯` + 前缀和直方图，下限 64 KiB）+（`hybrid-budget` 下）`PBR 网格缓冲` + `PBR 纹理显存`（按 PNG/JPEG/KTX2/WebP 图像头解码尺寸计算 `宽 × 高 × 4 × 4/3` RGBA8 + 1.33× mipmap）。SPZ 传输估算采用保守经验 gzip 系数 `0.65`（适用于 SPZ v1–v3 建模）。

### 实测性能基准（250k SH-3 二进制 `.ply`，56.27 MiB）

本地实测环境：Python 3.12.7（Windows，零第三方依赖），目标为动态生成的 250,000 点 SH-3 小端二进制 `.ply`（`59,001,477 B`）：

| 模式 | 点云覆盖率 | v0.1.0-preview.1 | v0.2.0 / v0.3.0 | 加速比 |
| :--- | :---: | ---: | ---: | ---: |
| `check`（全量扫描） | `250,000 / 250,000` (100%) | `979.1 ms` | **`550.1 ms`** | **1.78×** |
| `check --fast`（步长 `13`） | `19,231 / 250,000` (采样) | — | **`124.1 ms`** | **7.89×** |

*说明：内置小规模合成样例（`64`–`256` 点）执行 `pack-glb`、`check` 与 `hybrid-budget` 单步耗时约 `3–10 ms`；`--fast` 模式在所有输出中均显式标注 `scan_mode: "fast_sampled"`。*

---

## CLI 参考与三态退出码契约

| 命令 | 用途 | 关键参数 |
| --- | --- | :--- |
| `splatgate pack-glb <in.ply> --out <new.glb>` | 只创建 `.ply` → `KHR_gaussian_splatting` `.glb` 打包器 | `--sh-degree 0\|1\|2\|3`, `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, `--max-scale-m X`, `--format text\|json\|markdown`, `--max-file-bytes N` |
| `splatgate hybrid-budget <splat> --pbr <m.glb>` | 只读联合 Splat + PBR WebGPU 显存与物理尺度门禁 | `--profile mobile-webgpu-128m\|mobile-webgpu-256m\|desktop-webgpu`, `--max-storage-buffer-mib X`, `--max-total-vram-mib X`, `--max-scale-ratio X`, `--format text\|json\|markdown\|html`, `--out <new-dir>`, `--max-file-bytes N` |
| `splatgate check <asset-path>` | 只读审计 `.ply`、`.spz`、`.glb` 或 `.gltf` 3DGS 资产 | `--target`, `--contract <json>`, `--out <new-dir>`, `--format text\|json`, `--fail-on high\|medium\|low`, `--fast`, `--sample-cap N`, `--max-file-bytes N` |
| `splatgate estimate-savings <asset-path>` | 只读估算显存、基数排序暂存、剥离球谐与转 `.spz` 收益 | `--strip-sh-degree 0\|1\|2\|3`, `--format text\|json`, `--max-file-bytes N` |
| `splatgate strip <input.ply> --out <new.ply>` | 只创建 `.ply` 修复与按通道块 SH 剥离工具（输出小端二进制） | `--sh-degree 0\|1\|2\|3\|4`, `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, `--max-scale-m X`, `--format text\|json`, `--max-file-bytes N` |
| `splatgate --version` | 输出已安装版本号（`splatgate 0.3.0`）并退出 `0` | — |

| 退出码 | 状态 | 含义 |
| :---: | :---: | :--- |
| `0` | `pass` / `ok` | 所有阻断级 `SG101`–`SG303` 检查均通过，或 `pack-glb` / `estimate-savings` / `strip` / `--version` 执行成功。 |
| `1` | `fail` | 有效资产已解析，但至少触发一条 `SG101`–`SG204`（`check`）或 `SG301`–`SG303`（`hybrid-budget`）规则。 |
| `2` | `unable` | 参数无效、文件缺失/损坏/超限/格式不支持（含 `.splat`/`.ksplat`/`.sog` 转换提示与 SPZ v4 `E_ZSTD_UNAVAILABLE`）、路径穿越/软链接、gzip 炸弹、空输出或 `--out` 已存在。 |

---

## 诚实边界与格式支持说明

- **SPZ v4 与 ZSTD**：纯标准库离线完整校验 32 字节明文 `NGSP` v4 文件头、ILV 扩展记录与 TOC 边界。因 Python 3.11–3.13 标准库不含 ZSTD 解码器，遇到 v4 文件一律以 `E_ZSTD_UNAVAILABLE`（退出码 `2`，附带解析出的头/TOC 统计）失败关闭，绝不虚假通过。
- **合成演示样例**：`examples/` 样例（`hero-splat-raw.ply`、`prop-1000x.glb`、`prop-aligned.glb`、`broken-splat.ply`、`mixed-misuse.glb`、`clean-splat.spz`）、演示文本、SVG 与 15s GIF 均由 `examples/build_fixtures.py`、`examples/run_v03_demo.py` 与 `examples/run_demo.py` 在本地真实 CLI 运行生成；公开 CC0 真实数据集校准计划纳入后续版本。
- **失败关闭安全与脱敏**：拒绝 `..` 路径穿越、软链接/重解析点、超大文件、gzip 炸弹与已存在 `--out` 文件或目录（退出码 `2`）。跨全部输出自动脱敏宿主路径（`<USER_HOME>`）与密钥前缀（`<REDACTED_SECRET>`），并生成零脚本 CSP HTML（`script-src 'none'`）。
- **协同矩阵**：与 [`gltf-shipgate`](https://github.com/LeeJUNhao791/gltf-shipgate) 联合覆盖独立静态 PBR/三角网格 GLB 门禁；另可查看[单资产审计总览图](docs/assets/splatgate-demo.svg)。

---

## 本地验证

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -v
python -B examples/run_demo.py
python -B examples/run_v03_demo.py
```

另见 [CONTRIBUTING.md](CONTRIBUTING.md)、[SECURITY.md](SECURITY.md)、[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)、[CHANGELOG.md](CHANGELOG.md) 与 [LICENSE](LICENSE)。
