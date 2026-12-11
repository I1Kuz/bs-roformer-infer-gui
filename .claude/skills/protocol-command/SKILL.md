---
name: protocol-command
description: Use when adding or changing a command, event or message in the DAW protocol v1 (frontend ↔ Python host ↔ bsr-engine), its registry schema, or its handlers.
---

# Protocol v1 command

Source of truth: DAW plan §6 (protocol), §6.3 and §6.3.1 (command registry, canonicalization), §6.4 (delivery, journal, receipts), §7 (project model).

## Steps
1. **Registry first.** Add or change the command in the registry (JSON Schema 2020-12) with `scope`, `class`, `roles`, `modes` and `x-msgpack` as §6.3.1 requires. The registry is the single source of truth.
2. **Regenerate** Python, TypeScript and C++ types from the registry. Never hand-edit generated code; CI checks that regeneration gives an empty diff.
3. **Handler.** Python handlers validate input at the boundary, check the role, then go through the journal path (§6.4): engine `apply` → one SQL transaction (commit, receipt, head, undo) → `ack`/`patch` only after `COMMIT`.
4. **Edits to the Tracktion `Edit` happen only inside `apply`** (adapter rule, §6.4). Tracktion features that change `Edit` on their own must emit an intent to the host instead.
5. **Idempotency.** Same `cmd_id` + same content → stored result; different content → `E_ID_REUSE`; stale `base_rev` → `E_CONFLICT`.
6. **Remote access.** Mark `remote_allowed` only for commands that change the project, transport, jobs or playback target (§12b.7). Never for file-system, plugin install, device or settings commands.

## Tests (required)
- Canonical byte vectors: encode in every language gives identical bytes; decode(encode(x)) = x.
- Property test: patch then inverse = original state; replay of the journal = snapshot.
- Receipt cases: duplicate `cmd_id`, reused `cmd_id` with different content, stale `base_rev`.
- Role check: a role without permission gets the expected error.
- Oversized and malformed messages are rejected without crashing.
