---
name: daw-task
description: Use when starting or finishing any implementation task for the DAW (stages D0–D8, DF1, DM, DC, DW, DN and others in the DAW plan). Covers picking the task, branch, test-first loop and the definition of done.
---

# DAW task workflow

1. **Find the task in the plan.** Open `docs/plans/DAW_ARCHITECTURE_PLAN.md`, §15 (stages) and §15.1 (D0 step list). Note the stage label (`D0`, `DF1`, …), the acceptance criteria and the sections the task refers to. Read those sections fully before writing code.
2. **Branch.** `git switch develop && git pull` then `git switch -c agent/<short-task-name>`. Never work on `main` or `develop`.
3. **Write the test first.**
   - Name the test so it maps to the acceptance criterion it proves.
   - C++ tests are registered in ctest with the stage label (`gtest_discover_tests(... PROPERTIES LABELS <STAGE>)`).
   - Python tests go to `tests/`; GPU-only tests skip without CUDA.
   - Run it and see it fail for the right reason.
4. **Implement the smallest change** that makes the test pass. Keep files under ~400 lines and functions under ~60.
5. **Run the checks** for every part you touched:
   - Python: `uv run ruff check src tests`, `uv run basedpyright`, `uv run pytest -q -p no:cacheprovider -k "not real_cuda"`.
   - C++ (when `native/` exists): `cmake --workflow --preset check` (plan §8.1).
   - Frontend (when the TS frontend exists): `pnpm check` (plan §10.9).
6. **Done means:** all checks green, the acceptance test passes, no new suppressions (`# type: ignore`, `# noqa`, `NOLINT`, `eslint-disable`, skips), no edits to protected files (fixtures, goldens, configs, CI) unless the task asked for it.
7. **Commit** with Conventional Commits and push the `agent/*` branch. Do not open a merge yourself unless asked.
8. **Report:** what changed, which tests prove it, what you could not verify (hardware, listening, GPU), and any plan ambiguity you hit.

If the plan and the code disagree, or the task needs a new dependency or a change to a protected file, stop and ask.
