# RDNA3 SQTT verification and submission record

Date: 9 December 2026. Source-only commit: `0c16bef7b167e077bd1617dbc5b6da964105d929`. Base: `b69c4b7a6ba838fba2d893a491ff6dd98e6193bb`.

## Source and publication

The supplied nine source files were applied unchanged, allowing CRLF/LF normalization, in an isolated checkout. Source hashes, environment, packages, commands and raw results are retained beside this report. The original code and supplied Linux logs in the user's package were not overwritten.

- Source-only draft PR on the user's fork: https://github.com/PrathameshMistry/tinygrad/pull/1
- Source branch: https://github.com/PrathameshMistry/tinygrad/tree/codex/rdna3-sqtt-validation
- Validation infrastructure: https://github.com/PrathameshMistry/tinygrad/tree/codex/rdna3-sqtt-evidence/validation/rdna3-sqtt
- Dedicated Ubuntu CPU workflow: https://github.com/PrathameshMistry/tinygrad/actions/runs/48298277780

## Native Windows checks

Lint and mypy passed. New tests: 25 top-level cases passed and 8 failed on the Linux-only fcntl dependency. The existing fixture suite had 9 setup errors; the emulator/profiler suites had collection errors, and the trace probe failed before executing. All error output is retained. Those blocked cases are not passes.

The generated runner's initial JUnit argument format was corrected; initial logs were retained and corrected results are under tests-retry/. In native-results.json, top-level cases are reported separately from pytest's reported total including subchecks. WSL reports disabled virtualization and no installed Linux distribution. No Windows features or firmware settings were changed.

## Fresh Linux software checks

Completed successfully on GitHub-hosted Ubuntu CPU hardware, Python 3.13.18. Run 48298277780 finished in 5 minutes 35 seconds. Its original artifact has 35 files, all verified against SHA256SUMS after download.

- Lint and configured mypy: passed.
- New encoder tests: 8 passed.
- New timing-model/replay tests: 25 passed.
- New mock emulator end-to-end tests: 7 passed, none skipped. These include AMD rocprof decoder agreement.
- Existing RDNA3 fixture checks: 9 passed.
- Existing mock profiler checks: 8 passed, 2 skipped (physical immediate-mask requirement and unsupported RDNA3 setprio coverage).
- Default AMD suite, pristine: 1,123 passed, 101 skipped; patched: 1,156 passed, 108 skipped.
- Mock AMD suite, pristine: 1,182 passed, 42 skipped; patched: 1,215 passed, 49 skipped.
- Paired profiler regression suite: 8 passed and 2 skipped on each tree.
- Both SQTT buffer probes and replay CLI: passed.
- No test failures or errors occurred in these Linux suites. The independent checker found no formerly passing case lost, skipped or failed.

The broad suites skip the new emulator's seven profiling cases when profiling is disabled; the separate profiling-enabled end-to-end suite runs all seven successfully. Skips elsewhere remain missing coverage and are recorded with reasons.

The baseline produced empty buffers; the patched probe generated trace packets, including 17 instruction tokens on a traced shader engine. The recorded patch SHA256 is cfa6661de3b9a1619c47774d155a6d39e53b09198daa02c1f6a09c5524f4c669, matching the supplied patch.

Replay still shows non-exact timing: the plus capture is 87.5% exact, sync 37.5% exact, and gemm about 31.5-33.3% exact in free-running mode, with errors up to 33 cycles on gemm. Off-chip events are pinned to existing capture timings. These regression thresholds are not a sponsor-agreed acceptance tolerance.

Raw artifacts are in linux-ci/ beside this report, with JUnit XML, per-step output, environment, replay comparisons and original SHA256SUMS. linux-workflow-console.log preserves the full workflow output. The supplied pipeline's pip-based package-list section was empty in the uv environment, so linux-installed-package-evidence.txt preserves actual package versions from the installation log. Non-failing runtime/cache warnings are retained in the full log.

Fresh installed packages include hypothesis 6.170.35, mypy 2.3.1, numpy 2.5.5, pytest 9.2.0, pytest-xdist 3.8.0 and ruff 0.16.4. This was CPU-only remote Linux validation; no RDNA3 GPU was used.

## The fourteen guide cases

- Case 1, hardware/scope gate: blocked. No RDNA3 hardware, confirmed eligibility or agreed timing tolerance/corpus.
- Case 2, paired baseline: software comparison is in the dedicated pipeline; physical paired capture remains blocked.
- Cases 3-8, fixture loading/packet/wave/reference decoder checks: measured in guide_cases_3_to_8. These validate existing captures/decoders, not emulator cycle accuracy.
- Case 9, profiler integration: measured on the mock device only.
- Case 10, physical immediate-mask test: blocked on real hardware. Its mock analogue cannot replace it; the existing physical test skips on MOCK.
- Cases 11-13, dependency/LDS/multi-wave timing: new model tests and replay score existing fixtures. Fresh independent/held-out hardware comparisons remain blocked; the timing model is documented as non-exact.
- Case 14, completion/regressions: software verdict comes from the finished dedicated pipeline and independent checker. Hardware acceptance, personal review and sponsor acceptance remain unresolved.

No fixed count of passing tests automatically earns the bounty.

## Remaining bounty requirements

The supplied README documents inaccurate cycle predictions, fixed off-chip timing, limited calibration and unsupported behavior. A green software run cannot remove those limitations. Sponsor agreement on eligibility and distinct scope, an accepted real RDNA3 capture arrangement, an agreed corpus/tolerance, fresh held-out comparisons, personal understanding of every line and maintainer acceptance are still required before representing this as a completed bounty solution.

No upstream PR, bounty reservation, payment request or acceptance has been made. This is a fork-only draft. General repository workflows auto-triggered by that draft were recorded and redundant runs were cancelled while the dedicated full AMD pristine/patched validation continued. Canceled, skipped or startup-failed checks are not passes.

Implementation supplied by the user; test orchestration, validation infrastructure and reporting assisted by Codex. No independent claim of non-AI authorship is made.

Bounty source and rules: https://docs.google.com/spreadsheets/d/1WKHbT-7KOgjEawq5h5Ic1qUWzpfAzuD_J06N1JwOCGs/edit
Overlapping contributions reviewed: https://github.com/tinygrad/tinygrad/pull/19670 and https://github.com/tinygrad/tinygrad/pull/19627
