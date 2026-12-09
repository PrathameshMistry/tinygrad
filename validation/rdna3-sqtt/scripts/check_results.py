"""Check run completeness independently of the supplied summary; never certify bounty completion."""
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


def main(logs):
    required = {'probe_blobs_pristine', 'probe_blobs_patched', 'lint_ruff', 'typecheck_mypy', 'replay_report'}
    suites = {'new_encoder': 8, 'new_model_and_replay': 25, 'new_emu_end_to_end': 7,
              'guide_cases_3_to_8': 9, 'guide_cases_9_10': 1,
              'regression_amd_pristine': 1, 'regression_amd_patched': 1,
              'regression_profiler_pristine': 1, 'regression_profiler_patched': 1,
              'regression_amd_mock_pristine': 1, 'regression_amd_mock_patched': 1}
    expected = required | suites.keys()
    issues, rows, cases = [], {}, {}
    lines = ['# Independent software validation check', '', 'CPU/mock results only; hardware acceptance and payout remain unverified.', '']
    steps_file = logs / 'steps.tsv'
    if steps_file.exists():
        for line in steps_file.read_text().splitlines():
            name, kind, code, seconds = line.split('\t')
            if name in rows:
                issues.append(f'duplicate step: {name}')
            rows[name] = (kind, int(code), seconds)
    for name in sorted(expected):
        if name not in rows:
            issues.append(f'missing step: {name}')
            continue
        kind, code, seconds = rows[name]
        if code:
            issues.append(f'{name}: exit {code}')
        if name not in suites:
            lines.append(f'- {name}: exit {code}, {seconds}s')
            continue
        path = logs / 'junit' / f'{name}.xml'
        if not path.exists():
            issues.append(f'{name}: missing JUnit XML')
            continue
        results = {}
        try:
            for case in ET.parse(path).getroot().iter('testcase'):
                ident = f"{case.get('classname')}::{case.get('name')}"
                outcome = next((tag for tag in ('error', 'failure', 'skipped') if case.find(tag) is not None), 'passed')
                if ident not in results or results[ident] == 'passed':
                    results[ident] = outcome
        except ET.ParseError as error:
            issues.append(f'{name}: invalid XML: {error}')
            continue
        cases[name] = results
        counts = Counter(results.values())
        lines.append(f'- {name}: {counts["passed"]} passed, {counts["failure"]} failed, {counts["error"]} errors, {counts["skipped"]} skipped; exit {code}')
        if len(results) < suites[name]:
            issues.append(f'{name}: expected at least {suites[name]} tests, found {len(results)}')
        if counts['failure'] or counts['error']:
            issues.append(f'{name}: test failures/errors present')
        if name.startswith('new_') and counts['skipped']:
            issues.append(f'{name}: new implementation tests skipped')
    for prefix in ('regression_amd', 'regression_profiler', 'regression_amd_mock'):
        old, new = cases.get(prefix + '_pristine', {}), cases.get(prefix + '_patched', {})
        lost = [name for name, outcome in old.items() if outcome == 'passed' and new.get(name) != 'passed']
        if lost:
            issues.append(f'{prefix}: {len(lost)} formerly passing cases lost, skipped or failed')
            lines.extend('- Regression: ' + name for name in sorted(lost))
    lines += ['', '## Verdict', '']
    lines += ['SOFTWARE CHECKS PASS' if not issues else 'SOFTWARE CHECKS INCOMPLETE OR FAILED']
    lines += ['- ' + issue for issue in issues]
    lines += ['', 'This verdict does not establish cycle-exact agreement, eligibility, maintainer acceptance or payment.']
    logs.mkdir(parents=True, exist_ok=True)
    (logs / 'independent-check.md').write_text('\n'.join(lines) + '\n')
    (logs / 'independent-check.json').write_text(json.dumps({'software_pass': not issues, 'issues': issues}, indent=2) + '\n')
    print('\n'.join(lines))
    return bool(issues)


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1])))