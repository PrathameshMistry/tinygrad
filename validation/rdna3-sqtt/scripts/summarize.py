#!/usr/bin/env python3
"""Turn a pipeline run (logs/steps.tsv + logs/junit/*.xml) into logs/summary.md and a verdict.

A required step passes when its command exits 0. Regression steps come in pristine/patched pairs: the patch fails the pipeline if a test that
passes on the pristine commit does not pass with the patch. Tests failing on both trees are reported as pre-existing, with their messages.
usage: summarize.py LOGS_DIR   (exit 0 on PIPELINE PASS, 1 otherwise)"""
import sys, xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

def junit(path:Path) -> dict[str, tuple[str, str]]:
  """test id -> (outcome, message), outcome is passed, failed, error or skipped"""
  out: dict[str, tuple[str, str]] = {}
  if not path.exists(): return out
  for case in ET.parse(path).getroot().iter("testcase"):
    tid = f"{case.get('classname')}::{case.get('name')}"
    outcome, msg = "passed", ""
    for kind in ("failure", "error", "skipped"):
      if (el:=case.find(kind)) is not None:
        text = (el.get("message") or el.text or "").strip()
        outcome, msg = {"failure": "failed"}.get(kind, kind), text.splitlines()[0][:160] if text else ""
        break
    # a test reported twice (a crashed xdist worker) keeps its worst outcome
    if tid not in out or out[tid][0] == "passed": out[tid] = (outcome, msg)
  return out

def main(logs:Path) -> int:
  steps = [line.split("\t") for line in (logs / "steps.tsv").read_text().splitlines() if line.strip()]
  results = {name: junit(logs / "junit" / f"{name}.xml") for name, *_ in steps}
  lines, ok = ["# Pipeline summary", "", (logs / "environment.txt").read_text() if (logs / "environment.txt").exists() else "", "",
               "| step | kind | exit | seconds | passed | failed | errors | skipped |", "|---|---|---|---|---|---|---|---|"], True
  for name, kind, code, secs in steps:
    c = Counter(o for o, _ in results[name].values())
    lines.append(f"| {name} | {kind} | {code} | {secs} | {c['passed']} | {c['failed']} | {c['error']} | {c['skipped']} |")
    if kind != "regression" and code != "0": ok = False  # every step but the pristine/patched pairs must exit 0
  # skip reasons of the required suites: a skip is missing evidence, not a pass
  lines += ["", "## Skips in required suites", ""]
  for name, kind, *_ in steps:
    if kind != "required": continue
    for reason, n in Counter(m for o, m in results[name].values() if o == "skipped").items(): lines.append(f"- {name}: {n} x {reason}")
  # regressions
  lines += ["", "## Regressions (pristine commit vs patch)", ""]
  for name, kind, *_ in steps:
    if kind != "regression" or not name.endswith("_patched"): continue
    base, new = results.get(name.replace("_patched", "_pristine"), {}), results[name]
    regressed = sorted(t for t, (o, _) in new.items() if o not in ("passed", "skipped") and base.get(t, ("passed",))[0] == "passed")
    regressed += sorted(t for t, (o, _) in base.items() if o == "passed" and t not in new)  # a test that disappeared
    both = sorted(t for t, (o, _) in new.items() if o in ("failed", "error") and base.get(t, ("passed",))[0] in ("failed", "error"))
    fixed = sorted(t for t, (o, _) in new.items() if o == "passed" and base.get(t, ("passed",))[0] in ("failed", "error"))
    lines.append(f"### {name.removesuffix('_patched')}: {len(base)} tests before, {len(new)} with the patch")
    lines.append(f"- regressions: {len(regressed)}" + "".join(f"\n  - {t}: {new.get(t, ('missing', ''))}" for t in regressed))
    lines.append(f"- failing on both trees (pre-existing, not caused by the patch): {len(both)}"
                 + "".join(f"\n  - {t}: {new[t][1]}" for t in both))
    if fixed: lines.append(f"- fixed by the patch: {len(fixed)}" + "".join(f"\n  - {t}" for t in fixed))
    if regressed: ok = False
  for name in ("probe_blobs_pristine", "probe_blobs_patched"):
    if (probe:=logs / f"{name}.log").exists():
      lines += ["", f"## {name}: SQTT buffers of one kernel on the mock gfx1100", "", "```",
                *[l for l in probe.read_text().splitlines() if l.startswith(("device", "SE "))], "```"]
  if (rep:=logs / "replay_report.log").exists():
    lines += ["", "## Model vs stored gfx1100 hardware captures", "", "```", *[l for l in rep.read_text().splitlines() if "one step:" not in l], "```"]
  lines += ["", f"**PIPELINE {'PASS' if ok else 'FAIL'}**"]
  (logs / "summary.md").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))
  return 0 if ok else 1

if __name__ == "__main__":
  sys.exit(main(Path(sys.argv[1])))
