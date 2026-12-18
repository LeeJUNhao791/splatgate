# splatgate

[![CI](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LeeJUNhao791/splatgate/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LeeJUNhao791/splatgate?include_prereleases)](https://github.com/LeeJUNhao791/splatgate/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) | **简体中文**

**别把 200MB 含 NaN 爆炸的高斯泼溅塞进移动端 WebGPU：50ms 离线审计 `.ply`、`.spz` 与 `KHR_gaussian_splatting` glTF 的球谐膨胀、尺度畸变与显存预算。**

> 请在全新虚拟环境中安装此 GitHub 预览版。

*纯 Python 3.11+ 标准库 &middot; 零第三方运行时依赖 &middot; 100% 离线确定性内核 &middot; 跨平台（Linux / macOS / Windows）*

[离线演示输出](docs/assets/splatgate-demo-transcript.txt) &middot; [合成样例生成脚本](examples/build_fixtures.py) — *15 秒终端 GIF 与概览 SVG 均由本地合成样例的真实离线 CLI 运行结果渲染，并非浏览器实时 WebGPU 录屏。*

![splatgate 15 秒离线 3D 高斯泼溅 WebGPU 预算与健康审计演示](docs/assets/splatgate-demo.gif)

![splatgate 异常 PLY 与混用 GLB 拦截 vs 干净 SPZ 通过对比](docs/assets/splatgate-demo.svg)

---

## 为什么需要 `splatgate`？

从训练管线直接导出的 3D 高斯泼溅（3DGS）资产常常在移动端 WebGPU 与一体机 WebXR 上瞬间爆表：原始 ASCII 或 3 阶球谐（SH-3）`.ply` 为每个高斯携带 180 字节冗余高阶球谐（占静态 GPU 泼溅缓冲约 73.8%）；单个 `NaN`/`Inf` 坐标或零长度四元数就会污染 GPU 基数排序键值；细针/扁片或对数尺度爆炸的漂浮噪点会拖垮移动端分块光栅化；毫米当米导出的 1000 倍包围盒爆炸会破坏相机视锥；而在 PBR + Splat 混合 `.glb` 场景中，常见管线误将 `KHR_draco_mesh_compression` 或有损 KTX2/ETC1S 纹理套在 `KHR_gaussian_splatting` 图元上。

`splatgate` 在上线前对 `.ply`、`.spz` 与 `KHR_gaussian_splatting` `.gltf`/`.glb` 资产执行只读、确定性的离线门禁检查：

1. **`check <asset-path>`** — 仅用 Python 标准库（`struct`、`gzip`、`json`、`math`）原生解析 ASCII/二进制 `.ply`、Niantic `.spz`（v1/v2/v3）以及 `KHR_gaussian_splatting` / `KHR_gaussian_splatting_compression_spz` `.gltf`/`.glb` 场景，运行 `SG1xx`（几何与数值健康）与 `SG2xx`（WebGPU 预算与管线误用）共 8 条规则，严格执行三态退出码契约（`0` 通过、`1` 失败、`2` 无法审计），并支持通过只创建 `--out` 输出 `report.json`、`report.md`、零脚本 CSP 加固版 `report.html` 与 `budget-card.svg`。
2. **`estimate-savings <asset-path>`** — 严格只读的体量与显存估算器，精确给出传输体积、未压缩 WebGPU GPU 缓冲显存（基础高斯 + 高阶球谐 + 每帧基数排序与投影暂存）以及剥离球谐阶数（`--strip-sh-degree 0|1|2`）与 `.ply` 量化转 `.spz` 后的预期节省量。

---

## 15 秒快速上手

### 免安装直接运行

```bash
PYTHONPATH=src python -B -m splatgate --version
python -B examples/run_demo.py
```

### 可选本地安装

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

# 3. 估算将 SH-3 剥离至 SH-0 并量化转 .spz 的 GPU 显存与传输节省（退出码 0）
splatgate estimate-savings examples/broken-splat.ply --strip-sh-degree 0

# 4. 验证干净的 WebGPU 就绪 SPZ v2 资产通过门禁（退出码 0）
splatgate check examples/clean-splat.spz --target mobile-webgpu
```

---

## 确定性检测规则表（`SG101`–`SG204`）

| 规则编号 | 规则族 | 严重级别 | 检测内容 |
| :---: | :---: | :---: | :--- |
| `SG101` | `SG1xx` | high | 检测位置（`x,y,z`）、尺度（`scale_0..2`）、旋转（`rot_0..3`）、不透明度或球谐系数（`f_dc_*`、`f_rest_*`、`SH_DEGREE_*`）中的 `NaN` / `Inf` 非有限数值。 |
| `SG102` | `SG1xx` | high | 检测未归一化或零长度旋转四元数（`\|norm(q) - 1.0\| > 容差` 或 `norm(q) <= 1e-6`）。 |
| `SG103` | `SG1xx` | high / medium | 检测尺度畸变：极端细针/扁片长宽比（`max_scale / min_scale > 100x`）、对数/线性尺度爆炸（默认 `> 10m`）或坍塌/非正尺度。 |
| `SG104` | `SG1xx` | medium | 检测 AABB / 单位量级 / 原点偏移异常：包围球半径 `> 100m`（疑似 mm 当 m 导出导致 1000 倍爆炸）或质心偏离原点 `> 50m`。 |
| `SG201` | `SG2xx` | high | 高斯数量超出目标档位或 `--contract` 上限（`mobile-webgpu` 250k、`xr-standalone` 150k、`desktop-webgpu` 1.5M）。 |
| `SG202` | `SG2xx` | high | 估算 WebGPU 显存（基础高斯缓冲 + 球谐 + 基数排序暂存）或传输体积超出目标档位/契约预算（`mobile-webgpu` 64 MiB 显存 / 25 MiB 传输）。 |
| `SG203` | `SG2xx` | high / medium | 球谐阶数膨胀（`sh_degree > profile.max_sh_degree`，如在上限 SH-1 的 `mobile-webgpu` 上发布 SH-3），并附精确显存与 `.spz` 节省估算。 |
| `SG204` | `SG2xx` | high | 管线压缩误用：对 `KHR_gaussian_splatting` 图元附加 `KHR_draco_mesh_compression`、将 KTX2/ETC1S/UASTC/有损纹理映射到高斯球谐/协方差，或直接面向 WebGPU 交付未压缩 ASCII `.ply`。 |

---

## 内置 WebGPU 档位与显存估算模型

| 目标档位（`--target`） | 最大高斯数 | 最大估算显存 | 最大传输体积 | 最大球谐阶数 |
| --- | ---: | ---: | ---: | :---: |
| `mobile-webgpu`（默认） | 250,000 | 64 MiB | 25 MiB | SH-1 |
| `xr-standalone` | 150,000 | 48 MiB | 15 MiB | SH-0 |
| `desktop-webgpu` | 1,500,000 | 512 MiB | 150 MiB | SH-3 |

**透明显存模型**：`基础高斯缓冲`（每高斯 `64 B` 对齐存储：位置+透明度、尺度、四元数、SH-DC）+ `高阶球谐缓冲`（SH-0..3 分别为 `0 / 36 / 96 / 180 B/高斯`）+ `WebGPU 基数排序与 2D 投影暂存`（每高斯 `48 B` + 前缀和直方图暂存，下限 64 KiB）。任意预算或几何阈值均可通过 `--contract <json>` 覆盖。

---

## CLI 参考与三态退出码契约

| 命令 | 用途 | 关键参数 |
| --- | --- | --- |
| `splatgate check <asset-path>` | 只读审计 `.ply`、`.spz`、`.glb` 或 `.gltf` 3DGS 资产 | `--target mobile-webgpu\|desktop-webgpu\|xr-standalone`, `--contract <json>`, `--out <new-dir>`, `--format text\|json`, `--fail-on high\|medium\|low`, `--max-file-bytes N` |
| `splatgate estimate-savings <asset-path>` | 只读估算显存、基数排序暂存、剥离球谐与量化转 `.spz` 的节省收益 | `--strip-sh-degree 0\|1\|2`, `--format text\|json`, `--max-file-bytes N` |
| `splatgate --version` | 输出已安装的 `splatgate` 版本号（`splatgate 0.1.0-preview.1`）并退出 `0` | — |

### 三态退出码契约

| 退出码 | 状态 | 含义 |
| :---: | :---: | :--- |
| `0` | `pass` | 所有达到 `--fail-on` 阈值（默认 `medium`）的检查均通过，或 `estimate-savings` / `--version` 执行成功。 |
| `1` | `fail` | 有效 3DGS 资产已完成解析，但至少触发一条 `SG101`–`SG204` 数值、预算或管线规则。 |
| `2` | `unable` | 参数无效、文件缺失/损坏/超限/非 3DGS、格式不支持、路径穿越/软链接被拒、命中 gzip 炸弹上限，或只创建 `--out` 已存在。 |

---

## 3D WebGPU 资产门禁矩阵

`splatgate` 与 [`gltf-shipgate`](https://github.com/LeeJUNhao791/gltf-shipgate) 协同覆盖零依赖静态 WebGPU 3D 资产门禁：

| 工具 | 资产领域 | 核心职责 |
| --- | --- | --- |
| [`gltf-shipgate`](https://github.com/LeeJUNhao791/gltf-shipgate) | 静态 PBR / 三角网格 GLB | 尺寸、接地/原点对齐、三角面、Draw Call、纹理显存、KTX2/Meshopt/Draco 就绪度与修复计划。 |
| **`splatgate`**（本仓库） | 3D 高斯泼溅（`.ply`、`.spz`、`KHR_gaussian_splatting` glTF/GLB） | NaN/Inf 与四元数健康（`SG101`–`SG104`）、点数/显存/基数排序/球谐预算与 Draco/KTX2/ASCII-PLY 误用（`SG201`–`SG204`）。 |

---

## 诚实离线来源说明与边界

`splatgate` 刻意保持轻量、离线与确定性，请了解其明确边界：

- **纯合成离线演示样例**：`examples/` 中的全部样例（`broken-splat.ply`、`clean-splat.spz`、`mixed-misuse.glb`、`custom-contract.json`）、离线演示文本、概览 SVG 与 15 秒终端 GIF 均通过 `examples/build_fixtures.py` 与 `examples/run_demo.py` 在本地真实 CLI 运行生成，不包含任何私有扫描资产、宿主机路径或外部网络请求。
- **静态契约而非运行时帧率基准**：通过（`exit 0`）仅代表数值健康、管线合规与显存/传输建模满足目标契约，不代表浏览器 WebGPU 实际帧率、着色器编译或主观画质验收。
- **失败关闭安全护栏**：对 `..` 路径穿越、软链接/Windows 重解析点、超出 `--max-file-bytes` 的大文件、gzip 炸弹解压膨胀、非 3DGS 文件以及已存在的 `--out` 路径一律以退出码 `2` 失败关闭。
- **强制脱敏与零脚本 CSP HTML**：跨 stdout、`report.json`、`report.md`、`report.html`（`Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; script-src 'none'`）与 `budget-card.svg` 自动将宿主机用户路径（`C:\Users\*`、`D:/Users/*`、`/Users/*`、`/home/*`）脱敏为 `<USER_HOME>`，并将密钥前缀（`sk-`、`ghp_`、`github_pat_`、`AKIA`、`AIza`、`xoxb-`）擦除为 `<REDACTED_SECRET>`。

---

## 本地验证

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -v
python -B examples/run_demo.py
```

另见 [CONTRIBUTING.md](CONTRIBUTING.md)、[SECURITY.md](SECURITY.md)、[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)、[CHANGELOG.md](CHANGELOG.md) 与 [LICENSE](LICENSE)。
