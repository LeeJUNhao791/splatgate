---
name: Feature request
about: Suggest a new 3DGS audit rule, format extension, or target profile aligned with splatgate's zero-dependency design
title: "[feat] "
labels: enhancement
---

## Problem Statement
Describe the 3D Gaussian Splatting geometry, numerical, WebGPU budget, or pipeline misuse gap.

## Proposed CLI / Rule Design
Include proposed rule ID (`SG1xx` / `SG2xx`), severity, target profile defaults, exit codes (`0` / `1` / `2`), and remediation wording.

## Scope Check
- [ ] Works 100% offline with Python 3.11+ standard library only (no third-party runtime dependencies).
- [ ] Preserves fail-closed bounds, symlink/traversal rejection, create-only `--out` safety, and `<USER_HOME>` + `<REDACTED_SECRET>` redaction.
