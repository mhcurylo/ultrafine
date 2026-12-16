**Policy:** This repo only accepts PRs adding a minimal failing bug reproduction in `terrarium/tests/` (Rust `*.rs` or Python `test_*.py`).
Unsolicited production code PRs are closed without review—please open an Issue or Discussion instead.

### Bug specimen checklist
- [ ] Only added new file(s) under `terrarium/tests/` (no edits elsewhere)
- [ ] Tested locally with `cargo xtask bug test <name>` and confirmed it fails red

### What went wrong
<!-- Expected vs. actual behavior -->
