# RDNA3 SQTT validation evidence

The source-only implementation is commit `0c16bef7b167e077bd1617dbc5b6da964105d929`, based on tinygrad `b69c4b7a6ba838fba2d893a491ff6dd98e6193bb`. Its nine files match the user-supplied package after CRLF/LF normalization. The submitted implementation was supplied by the user; validation setup and reporting were automated with Codex. This is not an independent certification of non-AI authorship.

This evidence branch adds infrastructure separately from the implementation. The original patch and three pipeline scripts are retained unchanged. The workflow runs the supplied paired pristine/patched pipeline on a fresh GitHub-hosted Ubuntu CPU runner and uploads raw logs, JUnit XML, environment details, hashes and replay output. An additional checker rejects missing suites, nonzero exits, missing XML, skipped new tests and formerly passing cases that become skipped, failed or absent. The original PIPELINE PASS verdict alone is insufficient.

Native Windows validation is stored on the user's computer under `E:\CodingBounties\b2\rdna3-sqtt-emulator\validation`. Lint and type checking passed; Linux-dependent tests are blocked by `fcntl`. WSL reports that virtualization is disabled. Supplied older Linux logs are retained separately and are not described as fresh runs on this PC.

No physical RDNA3 hardware or new captures are available. The implementation documents timing inaccuracies, fixed off-chip latencies, limited fixture calibration and unsupported packet/timing behavior. Software checks cannot establish the bounty's hardware timing requirement. Eligibility, competing contributions, agreed scope/tolerance, personal line-by-line understanding, maintainer acceptance and payment remain unresolved. No upstream PR or payment claim should describe this package as a completed bounty fix.

Bounty board: https://docs.google.com/spreadsheets/d/1WKHbT-7KOgjEawq5h5Ic1qUWzpfAzuD_J06N1JwOCGs/edit
Repository: https://github.com/tinygrad/tinygrad
Related open contributions: https://github.com/tinygrad/tinygrad/pull/19670 and https://github.com/tinygrad/tinygrad/pull/19627