# Native Windows validation, 9 December 2026

Source-only commit: 0c16bef7b167e077bd1617dbc5b6da964105d929
Base: b69c4b7a6ba838fba2d893a491ff6dd98e6193bb
The supplied nine files match the applied implementation after Windows line-ending normalization. No implementation code was changed during validation.

- Repository lint: passed (ruff 0.16.4).
- Type check of tinygrad/: passed, 218 source files (mypy 2.3.1).
- New encoder tests: 6 passed, 2 failed because importing captured AMD events requires Linux fcntl.
- New model tests: 19 passed, 6 failed on the same Linux dependency.
- Existing RDNA3 fixture suite: 9 setup errors, all importing fcntl.
- New emulator suite and existing profiler suite: collection errors importing fcntl. They did not execute their test cases.
- Paired-trace probe: failed importing fcntl before it could run a kernel.
- WSL2 cannot start: virtualization/Virtual Machine Platform is not enabled. No Linux distribution is installed. No firmware or Windows optional features were changed.

The first test attempt also had an argument-format error in the generated PowerShell runner; those logs remain in this directory. The corrected tests and JUnit files are in tests-retry/. Neither attempt is described as fully passing. native-results.json records the corrected JUnit totals.

The older logs/ directory supplied with the package came from a separate Linux environment. They are preserved and are not results newly produced on this PC. The independent checker rejects those older broad-suite failures despite the supplied summarizer's PIPELINE PASS.

A separate GitHub-hosted Ubuntu workflow is running the paired pristine/patched pipeline with LLVM 21, AMD comgr and the rocprof decoder. This is remote CPU software validation, not local Linux or physical RDNA3 validation.

No new hardware captures, agreed timing corpus/tolerance, maintainer acceptance, eligibility confirmation, upstream bounty submission or payment claim has occurred. The implementation's documented non-exact timing remains a material bounty gap.

Implementation supplied by the user; test orchestration and reporting assisted by Codex. No certification of non-AI origin is made.
