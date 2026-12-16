# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.2.x` | Yes |
| `< 0.2.5` | No (pre-release) |

## Reporting a Vulnerability

Please do not open a public GitHub issue for security vulnerabilities.

Report vulnerabilities privately via GitHub Security Advisories:
https://github.com/mhcurylo/ultrafine/security/advisories/new

Include a description of the issue, steps to reproduce (or a minimal Rust/Python test case), affected versions, and platform details.

## Scope

Security-relevant areas include:

- Memory safety (`unsafe` SIMD kernels, `mmap` handling, raw pointer offsets).
- Parsing and validation of untrusted on-disk store files (`manifest.json`, `UFW1`, `UFV3`, `UFP1`, `store_state.bin`, `UFS1`) and `FilterExpr` JSON.
- File locking, atomic writes, and symlink/path handling in `backup` and `snapshot`.
