"""Create and probe a separate arithmetic candidate; never edit the winning package."""
import importlib.util
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v106_overnight_20261019'


def load(name, p):
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    source = ROOT / 'dist/submission_v106_derivegated_candidate/arith_check.py'
    dest = OUT / 'arithmetic_candidate.py'
    s = source.read_text(encoding='utf-8')
    # Unit exponents are not multiplicands. Split factors before extracting numbers.
    s = s.replace('    fixes = []', '    fixes = []\n    replacements = []')
    s = s.replace('nums = re.findall(_NUM, chain)',
                  "nums = [re.match(rf'\\s*({_NUM})', factor).group(1) for factor in re.split(_OP, chain)]")
    s = s.replace("if written == 0 or abs(value - written) / abs(value) <= tol:",
                  "if not math.isfinite(value) or value == 0 or written == 0 or abs(value - written) / abs(value) <= tol:")
    s = s.replace("new = _fmt(value, result)", "new = _fmt(value, result)\n        replacements.append((result, new))")
    start = s.index('    for f in fixes:')
    end = s.index('    return out, fixes', start)
    s = s[:start] + '''    for old, new in replacements:
        if len(re.sub(r'\\D', '', old)) >= 3:
            out = re.sub(r'(?<![\\d.,])' + re.escape(old) + r'(?![\\d.,])', new, out)
''' + s[end:]
    dest.write_text(s, encoding='utf-8')
    base, candidate = load('baseline_arith', source), load('candidate_arith', dest)
    cases = {
        '2 m2 x 3 m2 = 6 m4': '2 m2 x 3 m2 = 6 m4',
        '0 x 5 = 1': '0 x 5 = 1',
        '137 m x 111 m x 40.5 m = 410 419 m3. Answer: 410 419 m3':
        '137 m x 111 m x 40.5 m = 615,883.5 m3. Answer: 615,883.5 m3',
        '20 x 30 = 500; another quantity is 5000': '20 x 30 = 600; another quantity is 5000',
        '2.4 x 10^10 n/cm2/s = 5': '2.4 x 10^10 n/cm2/s = 5',
    }
    checks = []
    for question, expected in cases.items():
        actual = candidate.check(question)[0]
        assert actual == expected, (question, actual, expected)
        try:
            old = base.check(question)[0]
        except Exception as e:
            old = type(e).__name__
        checks.append(dict(input=question, baseline=old, candidate=actual))
    rows = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))['rows']
    changes = []
    t = time.perf_counter()
    for row in rows:
        answer, fixes = candidate.check(row['answer'])
        if answer != row['answer']:
            changes.append(dict(id=row['id'], suite=row['suite'], before=row['answer'], after=answer, fixes=fixes))
    result = dict(regressions=checks, answer_count=len(rows), changed_answers=changes,
                  elapsed_seconds=time.perf_counter()-t,
                  limitation='Historical answers already passed baseline arithmetic processing; this replay cannot recover earlier corrupted raw outputs. No new inference or score claim.')
    (OUT / 'arithmetic_probe.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(dict(tests=len(checks), answers=len(rows), changed=len(changes), seconds=result['elapsed_seconds'])))


if __name__ == '__main__':
    main()
