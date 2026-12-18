# Security Policy

## Scope

`splatgate` is an offline, deterministic static auditor for 3D Gaussian Splatting assets (`.ply`, `.spz`, and `KHR_gaussian_splatting` `.gltf`/`.glb`). It never executes embedded code, never mutates input assets, and makes zero network calls.

### Security Guarantees & Known Boundaries

- **Fail-closed input bounds**: All inputs enforce `--max-file-bytes` (default 256 MiB) before parsing. `.spz` gzip decompression uses bounded streaming decompression to block zip/gzip-bomb memory exhaustion; truncated headers or oversized payloads fail closed with exit code `2`.
- **Path traversal, symlink & create-only guards**: Input asset paths, `--contract` files, `.gltf` external buffer/image URIs, and `--out` directories reject `..` path traversal, symlinks, and Windows reparse points/junctions (`exit 2`). `--out <new-dir>` strictly refuses existing directories or files.
- **Mandatory redaction & zero-script CSP HTML**: All outputs (`stdout`, `report.json`, `report.md`, `report.html`, `budget-card.svg`) redact OS user home paths (`C:\Users\*`, `D:/Users/*`, `/Users/*`, `/home/*`) to `<USER_HOME>`, scrub secret prefixes (`sk-`, `ghp_`, `github_pat_`, `AKIA`, `AIza`, `xoxb-`) to `<REDACTED_SECRET>`, escape HTML/XML entities, and enforce `Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; script-src 'none'` in `report.html`.
- **Static audit boundary**: `splatgate` audits asset structure, numerical health (`SG101`–`SG104`), and WebGPU budgets/pipeline misuse (`SG201`–`SG204`). A `pass` does not benchmark runtime FPS, visual fidelity, or driver-specific WebGPU shader compilation.

## Reporting a Vulnerability

Please report parser crashes, memory-amplification bugs, path-traversal/symlink bypasses, or redaction leaks via GitHub Security Advisories with a minimal synthetic reproduction containing no private assets, credentials, or host paths.
