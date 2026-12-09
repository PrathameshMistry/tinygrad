#!/usr/bin/env bash
# RDNA3 (gfx1100) cycle model + SQTT output for tinygrad's AMD emulator: apply the patch to a clean checkout and run every check.
#
# usage:   scripts/run_pipeline.sh [WORKDIR]            WORKDIR defaults to ./work, logs go to WORKDIR/logs
# env:     TINYGRAD_REPO  git url or local clone to fetch from (default https://github.com/tinygrad/tinygrad.git)
#          JOBS           pytest-xdist workers for the regression suites (default 2)
#          SKIP_INSTALL=1 use the python packages already installed
#          SKIP_MOCK_REGRESSION=1  skip the slow DEV=MOCKKFD+AMD run of test/amd on both trees
#
# The run ends with "PIPELINE PASS" (exit 0) only if lint, type check and every required suite pass, and no test that passes on the
# pristine commit fails with the patch. Tests that fail on both trees are listed as pre-existing, with their errors, in logs/summary.md.
set -uo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
BASE_SHA=$(tr -d '[:space:]' < "$HERE/PATCH_BASE.txt")
PATCH="$HERE/patch/rdna3_sqtt_emulator.patch"
WORK=$(realpath -m "${1:-$PWD/work}")
REPO=${TINYGRAD_REPO:-https://github.com/tinygrad/tinygrad.git}
JOBS=${JOBS:-2}
LOGS="$WORK/logs"
PATCHED="$WORK/tinygrad"
PRISTINE="$WORK/pristine"
mkdir -p "$LOGS/junit"
: > "$LOGS/steps.tsv"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGS/pipeline.log"; }

# run one step: name, kind (required|regression), directory, command... ; output to logs/<name>.log, exit code to steps.tsv
step() {
  local name=$1 kind=$2 dir=$3; shift 3
  log "step $name ($kind) in $dir: $*"
  local start=$SECONDS
  (cd "$dir" && "$@") > "$LOGS/$name.log" 2>&1
  local code=$?
  printf '%s\t%s\t%s\t%s\n' "$name" "$kind" "$code" "$((SECONDS - start))" >> "$LOGS/steps.tsv"
  log "  -> exit $code in $((SECONDS - start))s"
  return 0
}

pytest_step() {  # name kind dir [ENV=VAL ...] -- pytest args
  local name=$1 kind=$2 dir=$3; shift 3
  local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done
  shift
  step "$name" "$kind" "$dir" env PYTHONPATH="$dir" "${envs[@]}" python -m pytest -p no:cacheprovider -ra --junitxml="$LOGS/junit/$name.xml" "$@"
}

# ── 1. sources ─────────────────────────────────────────────────────────────────
log "work dir $WORK, base $BASE_SHA, patch $PATCH"
if [ ! -d "$PATCHED/.git" ]; then
  git clone --filter=blob:none "$REPO" "$PATCHED" >> "$LOGS/pipeline.log" 2>&1 || { log "clone failed"; exit 2; }
fi
git -C "$PATCHED" fetch -q origin "$BASE_SHA" 2>/dev/null || true
git -C "$PATCHED" checkout -q -f "$BASE_SHA" && git -C "$PATCHED" clean -qfd || { log "checkout of $BASE_SHA failed"; exit 2; }
[ -d "$PRISTINE" ] || git -C "$PATCHED" worktree add -q -f "$PRISTINE" "$BASE_SHA" >> "$LOGS/pipeline.log" 2>&1
git -C "$PRISTINE" checkout -q -f "$BASE_SHA" && git -C "$PRISTINE" clean -qfd
git -C "$PATCHED" apply --check "$PATCH" && git -C "$PATCHED" apply "$PATCH" || { log "patch does not apply to $BASE_SHA"; exit 2; }
log "patch applied: $(git -C "$PATCHED" status --short | wc -l) files changed"

# ── 2. dependencies ────────────────────────────────────────────────────────────
pipi() { python -m pip install -q "$@" 2>/dev/null || python -m pip install -q --break-system-packages "$@"; }
if [ "${SKIP_INSTALL:-0}" != 1 ]; then
  log "installing python packages"
  pipi -e "$PATCHED" pytest pytest-xdist "hypothesis>=6.148.9" ruff mypy numpy >> "$LOGS/pipeline.log" 2>&1 || log "pip install failed, continuing"
fi
# both trees are imported through PYTHONPATH, so the editable install only provides the dependencies
if [ ! -f /usr/local/lib/librocprof-trace-decoder.so ]; then
  log "installing rocprof-trace-decoder (AMD's decoder, an independent check of the trace format)"
  (cd "$PATCHED" && PYTHONPATH=. python extra/sqtt/install_rocprof_decoder.py) >> "$LOGS/pipeline.log" 2>&1 || log "rocprof install failed: its tests will skip"
fi

# ── 3. environment record ──────────────────────────────────────────────────────
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host: $(uname -srm), cpus $(nproc)"
  echo "python: $(python --version 2>&1)"
  echo "base commit: $(git -C "$PATCHED" rev-parse HEAD)"
  echo "patch sha256: $(sha256sum "$PATCH" | cut -d' ' -f1)"
  echo "changed files:"; git -C "$PATCHED" status --short | sed 's/^/  /'
  echo "packages:"; python -m pip list 2>/dev/null | grep -iE "^(pytest|pytest-xdist|hypothesis|numpy|ruff|mypy|tinygrad) " | sed 's/^/  /'
  echo "rocprof-trace-decoder: $(sha256sum /usr/local/lib/librocprof-trace-decoder.so 2>/dev/null | cut -d' ' -f1 || echo missing)"
  echo "libLLVM: $(ldconfig -p 2>/dev/null | grep -o 'libLLVM[^ ]*' | sort -u | tr '\n' ' ')"
  echo "tinygrad imported by the patched tree:  $(cd "$PATCHED" && PYTHONPATH="$PATCHED" python -c 'import tinygrad; print(tinygrad.__file__)')"
  echo "tinygrad imported by the pristine tree: $(cd "$PRISTINE" && PYTHONPATH="$PRISTINE" python -c 'import tinygrad; print(tinygrad.__file__)')"
  echo "GPU: none used. Every hardware comparison uses the stored captures in extra/sqtt/examples/gfx1100"
} > "$LOGS/environment.txt"

# ── 4. case 2: what the mock writes into the SQTT buffers, before and after the patch ─
step probe_blobs_pristine required "$PRISTINE" env PYTHONPATH="$PRISTINE" DEV=MOCKKFD+AMD SQTT_BUFFER_SIZE=16 VIZ=-2 \
  python "$HERE/scripts/probe_sqtt_blobs.py"
step probe_blobs_patched required "$PATCHED" env PYTHONPATH="$PATCHED" DEV=MOCKKFD+AMD SQTT_BUFFER_SIZE=16 VIZ=-2 \
  python "$HERE/scripts/probe_sqtt_blobs.py" --expect-trace

# ── 5. lint and types ──────────────────────────────────────────────────────────
step lint_ruff required "$PATCHED" python -m ruff check .
step typecheck_mypy required "$PATCHED" python -m mypy

# ── 6. new tests ───────────────────────────────────────────────────────────────
pytest_step new_encoder required "$PATCHED" -- test/amd/test_sqtt_encoder.py -v
pytest_step new_model_and_replay required "$PATCHED" -- test/amd/test_sqtt_model.py -v
pytest_step new_emu_end_to_end required "$PATCHED" DEV=MOCKKFD+AMD SQTT_BUFFER_SIZE=16 VIZ=-2 -- test/amd/test_sqtt_emu.py -v

# ── 7. the guide's existing checks (cases 3-10) ────────────────────────────────
pytest_step guide_cases_3_to_8 required "$PATCHED" -- "test/amd/test_sqtt_examples.py::TestSQTTExamplesRDNA3" -v
pytest_step guide_cases_9_10 required "$PATCHED" DEV=MOCKKFD+AMD SQTT_BUFFER_SIZE=16 VIZ=-2 -- test/amd/test_sqtt_profiler.py -v

# ── 8. regressions: the same suites on the pristine commit and with the patch ─
pytest_step regression_amd_pristine regression "$PRISTINE" -- -n "$JOBS" test/amd/ -q
pytest_step regression_amd_patched regression "$PATCHED" -- -n "$JOBS" test/amd/ -q
pytest_step regression_profiler_pristine regression "$PRISTINE" DEV=MOCKKFD+AMD SQTT_BUFFER_SIZE=16 VIZ=-2 -- test/amd/test_sqtt_profiler.py -q
pytest_step regression_profiler_patched regression "$PATCHED" DEV=MOCKKFD+AMD SQTT_BUFFER_SIZE=16 VIZ=-2 -- test/amd/test_sqtt_profiler.py -q
if [ "${SKIP_MOCK_REGRESSION:-0}" != 1 ]; then
  pytest_step regression_amd_mock_pristine regression "$PRISTINE" DEV=MOCKKFD+AMD -- -n "$JOBS" test/amd/ -q
  pytest_step regression_amd_mock_patched regression "$PATCHED" DEV=MOCKKFD+AMD -- -n "$JOBS" test/amd/ -q
fi

# ── 9. accuracy report against the stored hardware captures ────────────────────
# the glob is expanded inside the tree: bash -c runs after step's cd
step replay_report required "$PATCHED" env PYTHONPATH="$PATCHED" bash -c 'python -m test.mockgpu.amd.sqtt_replay extra/sqtt/examples/gfx1100/*.pkl'
grep -q "free-running" "$LOGS/replay_report.log" || { log "replay report is empty"; printf 'replay_report_content\trequired\t1\t0\n' >> "$LOGS/steps.tsv"; }

# ── 10. summary and verdict ─────────────────────────────────────────────────────
python "$HERE/scripts/summarize.py" "$LOGS" | tee -a "$LOGS/pipeline.log"
exit "${PIPESTATUS[0]}"
