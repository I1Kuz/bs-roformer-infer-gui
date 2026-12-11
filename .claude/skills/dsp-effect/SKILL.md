---
name: dsp-effect
description: Use when adding or changing a built-in audio effect, instrument or DSP block in native/dsp_core (stages D2, DF1, DF2, DM). Covers the effect card, realtime rules, golden fixtures and required tests.
---

# Built-in DSP effect

Source of truth: DAW plan §9a.6 (core contract and determinism), §9b.1 (effect card), §9b.2 (catalog), §8.1 (C++ checks).

## Rules
- One implementation in `native/dsp_core/fx/<id>/`, C++20, **no JUCE, no Tracktion**, no threads, no I/O, no `<iostream>`, `<random>`, `<chrono>`.
- Contract: `prepare(project_rate, max_frames, layout)`, `reset()`, `process(inputs, outputs, N, param_events)`. Parameter events apply from their sample offset.
- `process` and everything it calls: `noexcept`, `[[clang::nonblocking]]`, no allocation, no locks, no `std::function`, no `std::string`, no vector growth. Buffers are allocated in `prepare`.
- Determinism: `float` math, no `-ffast-math`, FMA contraction off, flush denormals explicitly, no `double` promotion. SIMD only after it matches the scalar reference.
- Functional reference only: Kilohearts docs in `docs/vendor/kilohearts/`. Do not copy names, UI or code. Borrowed algorithms need a license check (§9b.3).

## Effect card (required fields)
Stable parameter IDs, ranges, units, scales; `structural_params`; `latency_frames`; `tail`; `algo_version`; wet/dry and output gain where it makes sense; CPU budget per instance at 48 kHz (measured).

## Tests (all required)
1. Golden fixtures: impulse, sine, noise, silence, automation of every parameter at a block boundary; compared with tolerance from the card. NaN/Inf fails.
2. Block-size invariance: same output for N = 37, 64, 128, 256, 512 and random block splits.
3. Clicks: parameter jump on a block boundary ≤ −60 dBFS on a sine.
4. Latency: measured by impulse equals `latency_frames`.
5. Tail: declared tail is not cut on export.
6. Denormals: CPU per block does not grow more than 2× on decay to silence.
7. Aliasing (nonlinear effects): sweep test below the card threshold.
8. Native ↔ WASM ≤ −120 dBFS on controlled fixtures (from stage DW on).

Goldens are protected: generate them with the owner's command, never overwrite them to make a test pass. A new effect also needs the owner's A/B listening check before acceptance; say so in your report.
