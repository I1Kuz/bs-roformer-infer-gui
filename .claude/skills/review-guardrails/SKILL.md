---
name: review-guardrails
description: Use when reviewing a diff or branch written by an AI agent (or anyone) for this repository, before it is merged into develop. Checklist for correctness and for weakened or bypassed checks.
---

# Review checklist

Review only after the branch's checks are green. Read the diff against `develop` (`git diff develop...HEAD`) and the plan sections the task refers to.

## 1. Weakened checks (look for these first)
- Edited golden fixtures, reference vectors, snapshots, screenshots or tolerances.
- Edited lint/type/test configs, CI workflows, sanitizer suppressions, `pyproject.toml` `[tool.*]`, `.clang-tidy`, `tsconfig`, ESLint/Stylelint configs.
- New `# type: ignore`, `# pyright: ignore`, `# noqa`, `NOLINT`, `#pragma warning(disable)`, `eslint-disable`, `@ts-expect-error`, `@ts-ignore`.
- New skips: `pytest.skip`, `skipif`, `xfail`, `.skip`, `.only`, `DISABLED_`, `GTEST_SKIP`.
- Deleted or loosened assertions; tests that no longer assert the behaviour named in their title; tests that mock the unit under test.
- New dependencies or lockfile changes.
Any of these without an explicit request in the task → reject.

## 2. Correctness
- Does the test fail without the change and pass with it?
- Edge cases: empty input, block size 1 and odd sizes, offsets 0 and N−1, NaN/Inf, very long input, unicode paths, concurrent calls.
- Error paths return the documented error codes; no swallowed exceptions.
- Python async: no blocking calls in `async def`, every task owned, timeouts on IPC.
- C++ realtime path: no allocation, locks, I/O, exceptions; ownership via RAII.
- Protocol: changes go through the registry and the journal (§6.4); no direct `Edit` mutation outside `apply`.

## 3. Scope and licensing
- The change does only what the task asked. No drive-by refactors.
- No copied third-party code without a license check; AGPL compatibility (plan §2).
- No secrets, personal data or copyrighted media.

## Output
List findings ordered by severity with file:line, the concrete failure scenario, and a verdict: merge / fix first / reject.
