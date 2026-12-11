# AGENTS.md

Instructions for AI coding agents working in this repository (Claude Code reads them through `CLAUDE.md`).

## Project
BS-RoFormer Infer Studio: a Windows desktop app for AI stem separation (BS-RoFormer, Demucs, PyMSS), Model Hub, AI Audio Lab and mastering. Version 1.0.0 is released. The app is now becoming a DAW (JUCE + Tracktion Engine in a separate `bsr-engine` process, web frontend, one protocol for local and remote use).

- DAW plan, the source of truth for all DAW work: [docs/plans/DAW_ARCHITECTURE_PLAN.md](docs/plans/DAW_ARCHITECTURE_PLAN.md) (Russian). Requirements and architecture decisions: [docs/plans/DAW_REQUIREMENTS_AND_ARCHITECTURE.md](docs/plans/DAW_REQUIREMENTS_AND_ARCHITECTURE.md).
- License: AGPL-3.0-or-later. Every third-party code, sample or asset must have a compatible license (plan §2). Never copy code from a source without checking its license first.
- Third-party manuals and SDK sources live in `docs/vendor/` (gitignored, local only). Read them; never commit them.

## Layout
- `src/app/` — Python app: `main.py` entry, `webui/` (pywebview host, `bridge.py`, `static/` frontend in vanilla JS for now), `inference/` (worker process, adapters), `models/` (catalog, Model Hub), `audio_engine/`, `audio_lab/`, `ui_core/`, `core/` (paths, settings, `i18n.py`), `storage/`.
- `tests/` — pytest. GPU tests skip without CUDA; CI deselects `real_cuda`.
- `installer/setup.iss`, `build_windows.bat`, `.github/workflows/release.yml` — Windows release (tag `v*` publishes to GitHub Releases).
- Planned for DAW stage D0: `native/` (C++ engine, `dsp_core`), a TypeScript + Vite + React frontend. They do not exist yet.

## Commands
Python 3.12 via `uv` only (no pip, no requirements files).
```
uv sync --locked
uv run ruff check src tests
uv run basedpyright
uv run pytest -q -p no:cacheprovider -k "not real_cuda"
```
Run all three checks before saying a task is done. Full test run takes about 7 minutes.

## Rules
1. **Branches.** Agents work only on branches `agent/<short-task-name>` created from `develop`. Never push to `main` or `develop`, never force-push, never create tags or releases.
2. **Tests first.** Write or update the test that proves the change before the code. A task is done only when the checks above are green.
3. **Never weaken checks.** Do not edit golden fixtures, reference vectors, snapshots, tolerances, lint/type/test configs, CI workflows or `pyproject.toml` `[tool.*]` sections unless the task explicitly says so. Do not add `# type: ignore`, `# pyright: ignore`, `# noqa`, `pytest.skip`, `xfail` or `.skip` to make a check pass. If a check looks wrong, stop and report it.
4. **No new dependencies** (Python, npm, C++ `third_party/`) without the owner's approval.
5. **No audio processing in Python** for the DAW; DSP lives in C++ (`dsp_core`). Python runs offline AI inference and the host.
6. **Realtime code** (audio callback, `process`, anything it calls) has no allocation, locks, I/O, exceptions or `std::function`. Do not write new lock-free data structures.
7. **Security.** Treat file paths, project files, protocol messages and plugin state as untrusted input. No `shell=True`, `eval`, `pickle`. Never commit secrets, signing keys, `.env` files or copyrighted audio (`audio/` is gitignored).
8. **Small changes.** One task per branch; files under ~400 lines, functions under ~60 lines.
9. **Commits:** Conventional Commits (`feat(scope): ...`, `fix:`, `test:`, `docs:`, `ci:`, `chore:`), English, imperative.
10. **Docs:** plans and design docs in `docs/plans/` (Russian); code comments and commit messages in English.

## When you are unsure
Read the relevant plan section first. If the plan does not answer the question, stop and ask instead of guessing. Report what you did not verify.
