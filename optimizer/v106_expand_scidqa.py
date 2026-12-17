"""Freeze source-disjoint development/holdout slices without examining their answers.

Benchmark papers are task data, not research evidence for new methods. No model is run.
"""
import hashlib
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'optimizer'))
from make_scidqa_dev import load


def key(t):
    return re.sub(r'[^a-z0-9]', '', t.lower())


def main():
    out = ROOT / 'results/v106_goal/expanded_scidqa'
    if out.exists():
        raise FileExistsError(out)
    src = ROOT / 'data/benchmarks/scidqa'
    tabs = load(src / 'osf/relevant_ptabs.pkl')
    full = load(src / 'osf/papers_fulltext_nougat.pkl')['final']
    old_files = list((ROOT / 'data/eval_corpus/scidqa').glob('*.md'))
    excluded_ids = {p.stem for p in old_files}
    excluded_titles = {key(p.read_text(encoding='utf-8').splitlines()[0].lstrip('# ')) for p in old_files}
    inventory = json.loads((ROOT / 'results/v106_overnight_20261019/inventory.json').read_text(encoding='utf-8'))['rows']
    for r in inventory:
        m = re.search(r"In the paper '(.*?)',", r['question'])
        if m:
            excluded_titles.add(key(m[1]))
    by = {}
    for line in (src / 'test.jsonl').read_text(encoding='utf-8').splitlines():
        q = json.loads(line)
        pid = q['pid']
        if pid not in tabs or pid in excluded_ids or not full.get(pid):
            continue
        title = ' '.join(str(tabs[pid]['title']).split())
        if key(title) in excluded_titles:
            continue
        answer = re.sub(r'^\s*A:\s*', '', q['ans']).strip()
        draft_only = re.search(r'\b(lines?|l\.)\s*\d|\btypos?\b|\bmisprint', q['que'], re.I)
        if len(answer) > 40 and len(q['que']) > 25 and not draft_only:
            by.setdefault(pid, []).append((q, answer))
    rng = random.Random(20261019)
    ids = sorted(pid for pid, qs in by.items() if len(qs) >= 2)
    rng.shuffle(ids)
    # Duplicate titles or full texts may have different provider IDs.
    unique, titles, hashes = [], set(excluded_titles), {hashlib.sha256(full[p].encode()).hexdigest() for p in excluded_ids if p in full}
    for pid in ids:
        title = key(str(tabs[pid]['title']))
        digest = hashlib.sha256(full[pid].encode()).hexdigest()
        if title in titles or digest in hashes:
            continue
        titles.add(title)
        hashes.add(digest)
        unique.append(pid)
    assert len(unique) >= 60, len(unique)
    out.mkdir(parents=True)
    manifest = dict(seed=20261019, prior_corpus_ids_excluded=len(excluded_ids), eligible_unique_papers=len(unique),
                    source_disjoint=True, raw_dataset_sha256=hashlib.sha256((src/'test.jsonl').read_bytes()).hexdigest(),
                    limitation='Disjoint from inventoried 190 questions and prior 100-paper SciDQA corpus, not proof of absence from pretraining or every historical project file.', splits={})
    for name, pids in [('development',unique[:20]), ('holdout',unique[20:40])]:
        corpus = out / name / 'corpus'
        corpus.mkdir(parents=True)
        rows = []
        for pid in pids:
            title = ' '.join(str(tabs[pid]['title']).split())
            (corpus / f'{pid}.md').write_text(f'# {title}\n\n{full[pid]}',encoding='utf-8')
            for q,a in rng.sample(by[pid],2):
                rows.append(dict(id=f'scidqa_{q["id"]}',paper_id=pid,family='scidqa',domain='AI',question=f"In the paper '{title}', {q['que'][0].lower()+q['que'][1:]}",reference=a))
        # Shared distractors are excluded from target papers in either split.
        for pid in unique[40:60]:
            title = ' '.join(str(tabs[pid]['title']).split())
            (corpus / f'{pid}.md').write_text(f'# {title}\n\n{full[pid]}',encoding='utf-8')
        payload = json.dumps(rows,indent=2,ensure_ascii=False)
        (out / name / 'questions.json').write_text(payload,encoding='utf-8')
        manifest['splits'][name] = dict(target_paper_ids=pids,n_questions=len(rows),distractors=20,questions_sha256=hashlib.sha256(payload.encode()).hexdigest())
    manifest['holdout_policy']='Do not inspect holdout reference answers or tune on holdout results before choosing a candidate on development data. Evaluate the locked baseline and chosen candidate together.'
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({k:dict(n_questions=v['n_questions'],target_papers=len(v['target_paper_ids']),distractors=v['distractors']) for k,v in manifest['splits'].items()}))


if __name__ == '__main__':
    main()
