"""Isolated technical-abbreviation guard and spelling-correction regression audit."""
import importlib.util
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v106_overnight_20261019'
SRC = ROOT / 'dist/submission_v106_derivegated_candidate'
DST = OUT / 'acronym_candidate'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    if DST.exists():
        raise FileExistsError(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('__pycache__'))
    p = DST / 'typo_fix.py'
    s = p.read_text(encoding='utf-8')
    old = '        low = word.lower()'
    assert s.count(old) == 1
    s = s.replace(old, '''        # Multiple capitals mark scientific abbreviations/model names, including plural CAPTCHAs.
        # Ordinary sentence-initial capitalization is still eligible for correction.
        if sum(c.isupper() for c in word) >= 2:
            return None
''' + old)
    p.write_text(s, encoding='utf-8')
    counts = json.loads((SRC / 'vocabulary_counts.json').read_text(encoding='utf-8'))
    a = load('typo_base', SRC / 'typo_fix.py').TypoFixer(counts)
    b = load('typo_candidate', p).TypoFixer(counts)
    checks = []
    for w in ['CAPTCHAs', 'CAPTCHA', 'MSANet', 'DONES', 'volumen']:
        checks.append(dict(word=w, baseline=a.fix(w), candidate=b.fix(w)))
    assert b.fix('CAPTCHAs')[0] == 'CAPTCHAs'
    clean = json.loads((ROOT / 'results/hh/questions_typo_clean.json').read_text(encoding='utf-8'))
    broken = json.loads((ROOT / 'results/hh/questions_typo.json').read_text(encoding='utf-8'))
    metrics = {}
    for label, fixer in [('baseline', a), ('candidate', b)]:
        restored = total = false = 0
        for c, t in zip(clean, broken):
            cw = {w.lower() for w in re.findall(r'[A-Za-z]{5,}', c['question'])}
            bw = set(re.findall(r'[A-Za-z]{5,}', t['question'])) - set(re.findall(r'[A-Za-z]{5,}', c['question']))
            fixes = fixer.fix(t['question'])[1]
            total += len(bw)
            restored += sum(o in bw and n.lower() in cw for o, n in fixes)
            false += len(fixer.fix(c['question'])[1])
        metrics[label] = dict(restored=restored, total=total, clean_corrections=false)
    rows = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))['rows']
    changes = [dict(id=r['id'], baseline=a.fix(r['question']), candidate=b.fix(r['question'])) for r in rows if a.fix(r['question']) != b.fix(r['question'])]
    (OUT / 'acronym_probe.json').write_text(json.dumps(dict(checks=checks, typo_metrics=metrics, changes_without_extra_corpus_vocabulary=changes), indent=2), encoding='utf-8')
    qs = json.loads((ROOT / 'results/evaluator_v2_20261014/dev_scidqa60.json').read_text(encoding='utf-8'))
    (OUT / 'acronym_questions.json').write_text(json.dumps([r for r in qs if r['id'] in {x['id'] for x in changes}]), encoding='utf-8')
    print(json.dumps(dict(metrics=metrics, changed_ids=[r['id'] for r in changes])))


if __name__ == '__main__':
    main()
