# splatgate

[![CI](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LeeJUNhao791/splatgate?include_prereleases)](https://github.com/LeeJUNhao791/splatgate/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) | **简体中文**

**别把 200MB 含 NaN 爆炸的高斯泼溅塞进移动端 WebGPU：离线审计 `.ply`、`.spz` 与 `KHR_gaussian_splatting` glTF 的 NaN、球谐膨胀与显存预算，并一条命令完成 `.ply` 瘦身修复。**

*纯 Python 3.11+ 标准库 &middot; 零第三方运行时依赖 &middot; 100% 离线确定性内核 &middot; 跨平台（Linux / macOS / Windows）*

[离线演示输出](docs/assets/splatgate-demo-transcript.txt) &middot; [合成样例生成脚本](examples/build_fixtures.py) — *15 秒终端 GIF 与概览 SVG 均由本地合成样例的真实离线 CLI 运行结果渲染，并非浏览器实时 WebGPU 录屏。*

![splatgate 15 秒离线 3D 高斯泼溅 WebGPU 预算、健康审计与 strip 修复演示](docs/assets/splatgate-demo.gif)

![splatgate 异常 PLY 与混用 GLB 拦截 vs 干净 SPZ 通过对比](docs/assets/splatgate-demo.svg)

---

## 为什么需要 `splatgate`？

训练管线导出的 3D 高斯泼溅（3DGS）资产常在移动端 WebGPU 与一体机 WebXR 上瞬间爆表：原始 ASCII 或 SH-3/SH-4 `.ply` 为每个高斯携带 180–288 B 冗余高阶球谐；单个 `NaN`/`Inf` 坐标或零长度四元数就会污染 GPU 基数排序键值；细针/扁片或对数尺度爆炸的漂浮噪点拖垮分块光栅化；毫米当米导出的 1000 倍包围盒爆炸破坏相机视锥；混合 PBR + Splat `.glb` 则常误将 `KHR_draco_mesh_compression` 或有损 KTX2/ETC1S 套在 `KHR_gaussian_splatting` 图元上。

`splatgate` v0.2.0 提供三个确定性、离线、零依赖的核心命令：

1. **`check <asset-path>`** — 解析 ASCII/二进制 `.ply`（SH-0..4）、Niantic `.spz`（v1–v3 完整解码并检测四元数超界溢出 + v4 明文头/ILV/TOC 校验）与 `KHR_gaussian_splatting` `.gltf`/`.glb`；检查 `SG101`–`SG204`，支持 `--fast` 步长采样，执行退出码 `0`/`1`/`2`，并支持只创建 `--out` 输出 `report.json`、`report.md`、CSP 加固版 `report.html` 与 `budget-card.svg`。
2. **`estimate-savings <asset-path>`** — 只读体量与显存估算器，给出传输体积、WebGPU 显存（基础高斯 + 高阶 SH-0..4 + 基数排序暂存）及剥离球谐（`--strip-sh-degree 0|1|2|3`）与转 `.spz` 预期节省。
3. **`strip <input.ply> --out <new.ply>`** — 只创建修复工具，将 ASCII、二进制小端或大端 `.ply` 输出为紧凑 `binary_little_endian` `.ply`，支持 **按通道块（channel-major）精准裁剪 SH**（`--sh-degree 0..4`）、`--drop-nan`、`--drop-zero-quat`、`--normalize-quats` 与 `--max-scale-m`。

---

## 15 秒快速上手

### 免安装直接运行

```bash
PYTHONPATH=src python -B -m splatgate --version
python -B examples/run_demo.py
```

### 从 GitHub 或可编辑模式本地安装

```bash
python -m pip install --no-deps -e .
splatgate --version
```

### 核心工作流示例

```bash
# 1. 使用自定义 CI 契约审计合成故障 ASCII SH-3 PLY（退出码 1）并写入只创建报告包
splatgate check examples/broken-splat.ply --target mobile-webgpu --contract examples/custom-contract.json --out ./splatgate-report

# 2. 在 PBR + KHR_gaussian_splatting 混合 GLB 中检出 Draco 与 KTX2/ETC1S 误用（退出码 1）
splatgate check examples/mixed-misuse.glb --target mobile-webgpu

# 3. 对 250k+ 大型二进制 PLY/SPZ 执行快速步长采样检查（报告中显式标记 fast_sampled）
splatgate check scene-250k.ply --target mobile-webgpu --fast

# 4. 将故障 ASCII SH-3 PLY 一键修复并剥离为紧凑小端 SH-0 PLY（只创建输出，退出码 0）
splatgate strip examples/broken-splat.ply --out ./clean-sh0.ply --sh-degree 0 --drop-nan --drop-zero-quat --normalize-quats --max-scale-m 10

# 5. 估算显存与转 .spz 节省（退出码 0），并验证干净 SPZ v2 资产通过门禁（退出码 0）
splatgate estimate-savings examples/broken-splat.ply --strip-sh-degree 0
splatgate check examples/clean-splat.spz --target mobile-webgpu
```

### GitHub Action（`action.yml`）

```yaml
- uses: LeeJUNhao791/splatgate@v0.2.0
  with:
    path: assets/scene.spz
    target: mobile-webgpu
    fail-on: medium
    report-dir: splatgate-report
```

---

## 确定性检测规则表（`SG101`–`SG204`）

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

---

## 实测性能基准（250k SH-3 二进制 `.ply`，56.27 MiB）

本地实测环境：Python 3.12.7（Windows，零第三方依赖），目标为动态生成的 250,000 点 SH-3 小端二进制 `.ply`（`59,001,477 B`）：

| 模式 | 点云覆盖率 | v0.1.0-preview.1 | v0.2.0 | 加速比 |
| :--- | :---: | ---: | ---: | ---: |
| `check`（全量扫描） | `250,000 / 250,000` (100%) | `979.1 ms` | **`550.1 ms`** | **1.78×** |
| `check --fast`（步长 `13`） | `19,231 / 250,000` (采样) | — | **`124.1 ms`** | **7.89×** |

*说明：实际耗时随磁盘 I/O、CPU 性能及 SH 阶数变化。内置小样例（`120`–`256` 点）耗时 `1–4 ms`；`--fast` 模式在所有输出中均显式标注 `scan_mode: "fast_sampled"`。*

---

## 内置 WebGPU 档位与显存估算模型

| 目标档位（`--target`） | 最大高斯数 | 最大估算显存 | 最大传输体积 | 最大球谐阶数 |
| --- | ---: | ---: | ---: | :---: |
| `mobile-webgpu`（默认） | 250,000 | 64 MiB | 25 MiB | SH-1 |
| `xr-standalone` | 150,000 | 48 MiB | 15 MiB | SH-0 |
| `desktop-webgpu` | 1,500,000 | 512 MiB | 150 MiB | SH-3 |

**透明显存模型**：`基础高斯缓冲`（`64 B/高斯`）+ `高阶球谐缓冲`（SH-0..4 分别为 `0 / 36 / 96 / 180 / 288 B/高斯`）+ `WebGPU 基数排序与 2D 投影暂存`（`48 B/高斯` + 前缀和直方图，下限 64 KiB）。SPZ 传输估算采用保守经验 gzip 系数 `0.65`（适用于 SPZ v1–v3 建模）。

---

## CLI 参考与三态退出码契约

| 命令 | 用途 | 关键参数 |
| --- | --- | :--- |
| `splatgate check <asset-path>` | 只读审计 `.ply`、`.spz`、`.glb` 或 `.gltf` 3DGS 资产 | `--target`, `--contract <json>`, `--out <new-dir>`, `--format text\|json`, `--fail-on high\|medium\|low`, `--fast`, `--sample-cap N`, `--max-file-bytes N` |
| `splatgate estimate-savings <asset-path>` | 只读估算显存、基数排序暂存、剥离球谐与转 `.spz` 收益 | `--strip-sh-degree 0\|1\|2\|3`, `--format text\|json`, `--max-file-bytes N` |
| `splatgate strip <input.ply> --out <new.ply>` | 只创建 `.ply` 修复与按通道块 SH 剥离工具（输出小端二进制） | `--sh-degree 0\|1\|2\|3\|4`, `--drop-nan`, `--drop-zero-quat`, `--normalize-quats`, `--max-scale-m X`, `--format text\|json`, `--max-file-bytes N` |
| `splatgate --version` | 输出已安装版本号（`splatgate 0.2.0`）并退出 `0` | — |

| 退出码 | 状态 | 含义 |
| :---: | :---: | :--- |
| `0` | `pass` / `ok` | 所有阻断级检查均通过，或 `estimate-savings` / `strip` / `--version` 执行成功。 |
| `1` | `fail` | 有效 3DGS 资产已解析，但至少触发一条达到 `--fail-on` 的 `SG101`–`SG204` 规则。 |
| `2` | `unable` | 参数无效、文件缺失/损坏/超限/格式不支持（含 `.splat`/`.ksplat`/`.sog` 转换提示与 SPZ v4 `E_ZSTD_UNAVAILABLE`）、路径穿越/软链接、gzip 炸弹、空剥离输出或 `--out` 已存在。 |

---

## 诚实边界与格式支持说明

- **SPZ v4 与 ZSTD**：纯标准库离线完整校验 32 字节明文 `NGSP` v4 文件头、ILV 扩展记录与 TOC 边界。因 Python 3.11–3.13 标准库不含 ZSTD 解码器，遇到 v4 文件一律以 `E_ZSTD_UNAVAILABLE`（退出码 `2`，附带解析出的头/TOC 统计）失败关闭，绝不虚假通过。
- **合成演示样例**：`examples/` 样例、演示文本、SVG 与 15s GIF 均由 `examples/build_fixtures.py` 与 `examples/run_demo.py` 在本地真实 CLI 运行生成；公开 CC0 真实数据集校准计划纳入下一版本。
- **失败关闭安全与脱敏**：拒绝 `..` 路径穿越、软链接/重解析点、超大文件、gzip 炸弹与已存在 `--out`（退出码 `2`）。跨全部输出自动脱敏宿主路径（`<USER_HOME>`）与密钥前缀（`<REDACTED_SECRET>`），并生成零脚本 CSP HTML（`script-src 'none'`）。
- **协同矩阵**：与 [`gltf-shipgate`](https://github.com/LeeJUNhao791/gltf-shipgate)（`v0.2.0`）联合覆盖静态 PBR/三角网格 GLB。

---

## 本地验证

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -v
python -B examples/run_demo.py
```

另见 [CONTRIBUTING.md](CONTRIBUTING.md)、[SECURITY.md](SECURITY.md)、[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)、[CHANGELOG.md](CHANGELOG.md) 与 [LICENSE](LICENSE)。
