"""Read-only baseline integrity and question/answer inventory for the overnight audit."""
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v106_overnight_20261019'
PKG = ROOT / 'dist/submission_v106_derivegated_candidate'


def main():
    OUT.mkdir(exist_ok=True)
    mismatches = []
    with zipfile.ZipFile(ROOT / 'dist/SUBMIT_THIS_v106.zip') as z:
        files = [i for i in z.infolist() if not i.is_dir()]
        for item in files:
            p = PKG / item.filename
            if not p.exists() or hashlib.sha256(p.read_bytes()).digest() != hashlib.sha256(z.read(item)).digest():
                mismatches.append(item.filename)
    spec = importlib.util.spec_from_file_location('v106_intent', PKG / 'answer_intent.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = []
    for suite in ('samples25', 'dones', 'spiqaB60', 'scidqa60'):
        folder = ROOT / 'results/package_eval' / suite
        result_file = folder / 'results_base_gated.json'
        if result_file.exists():
            results = json.loads(result_file.read_text(encoding='utf-8'))['gated']
        else:
            result_file = folder / 'results_base_routed.json'
            results = json.loads(result_file.read_text(encoding='utf-8'))['base']
        # Original baseline context: v100 for facility/public; v93 for AI suites.
        context_file = ROOT / 'results/evaluator_v2_20261014' / ('v100' if suite in ('samples25', 'dones') else 'v93') / f'contexts_{suite}.json'
        items = json.loads(context_file.read_text(encoding='utf-8'))
        for it in items:
            ans = results['answers'][it['id']]
            intent = mod.intent(it['question'])
            if 'gated' not in result_file.name and intent == 'compute':
                raise ValueError('Cannot substitute ungated baseline on compute question')
            rows.append(dict(suite=suite, id=it['id'], domain=it.get('domain'), intent=intent,
                             question=it['question'], reference=it['reference'], **ans,
                             result_file=str(result_file.relative_to(ROOT)),
                             context_file=str(context_file.relative_to(ROOT))))
    (OUT / 'inventory.json').write_text(json.dumps(dict(archive_files=len(files), mismatches=mismatches, rows=rows), indent=2, ensure_ascii=False), encoding='utf-8')
    lines = ['# Baseline answer audit', '', f'Archive files: {len(files)}; mismatches: {mismatches}', '',
             'Verdicts are historical local strict-judge labels, not hidden competition outcomes.', '']
    for suite in ('samples25', 'dones', 'spiqaB60', 'scidqa60'):
        group = [r for r in rows if r['suite'] == suite]
        lines += [f'## {suite}: {sum(r["ok"] for r in group)}/{len(group)} local passes', '']
        for r in group:
            if r['ok'] and r['intent'] != 'compute':
                continue
            lines += [f'### {r["id"]}: {r["intent"]}; pass={r["ok"]}; tokens={r["tokens"]}', '',
                      r['question'], '', '**Reference:** ' + str(r['reference']), '', '**Answer:** ' + r['answer'], '']
    (OUT / 'answer_audit.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(dict(files=len(files), mismatches=mismatches, questions=len(rows),
                         passes=sum(r['ok'] for r in rows), compute=[r['id'] for r in rows if r['intent']=='compute'])))


if __name__ == '__main__':
    main()
