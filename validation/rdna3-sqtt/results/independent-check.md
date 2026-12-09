# Independent software validation check

CPU/mock results only; hardware acceptance and payout remain unverified.

- guide_cases_3_to_8: 9 passed, 0 failed, 0 errors, 0 skipped; exit 0
- guide_cases_9_10: 8 passed, 0 failed, 0 errors, 2 skipped; exit 0
- lint_ruff: exit 0, 1s
- new_emu_end_to_end: 7 passed, 0 failed, 0 errors, 0 skipped; exit 0
- new_encoder: 8 passed, 0 failed, 0 errors, 0 skipped; exit 0
- new_model_and_replay: 25 passed, 0 failed, 0 errors, 0 skipped; exit 0
- probe_blobs_patched: exit 0, 2s
- probe_blobs_pristine: exit 0, 13s
- regression_amd_mock_patched: 1215 passed, 0 failed, 0 errors, 49 skipped; exit 0
- regression_amd_mock_pristine: 1182 passed, 0 failed, 0 errors, 42 skipped; exit 0
- regression_amd_patched: 1156 passed, 0 failed, 0 errors, 108 skipped; exit 0
- regression_amd_pristine: 1123 passed, 0 failed, 0 errors, 101 skipped; exit 0
- regression_profiler_patched: 8 passed, 0 failed, 0 errors, 2 skipped; exit 0
- regression_profiler_pristine: 8 passed, 0 failed, 0 errors, 2 skipped; exit 0
- replay_report: exit 0, 0s
- typecheck_mypy: exit 0, 19s

## Verdict

SOFTWARE CHECKS PASS

This verdict does not establish cycle-exact agreement, eligibility, maintainer acceptance or payment.
