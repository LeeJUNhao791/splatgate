---
name: Bug report
about: Report a reproducible parser bug, false positive/negative, or safety issue in splatgate
title: "[bug] "
labels: bug
---

## Summary
A concise description of the unexpected behavior.

## Minimal Synthetic Reproduction
Provide a minimal synthetic `.ply`, `.spz`, or `.glb`/`.gltf` fixture (or generator script, no proprietary scans or private host paths) and exact `splatgate` command:

```bash
PYTHONPATH=src python -B -m splatgate check ...
```

## Expected vs Actual Behavior
- **Expected** (including exit code `0` / `1` / `2` and rule IDs `SG101`–`SG204`):
- **Actual**:

## Environment
- OS:
- Python version:
- `splatgate --version`:
