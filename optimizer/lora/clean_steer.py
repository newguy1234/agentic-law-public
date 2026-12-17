"""Re-steer with cleaner labels: rebuild the v159 reader-steering direction (steer_star.pt: 108 STaR pairs + 67
past-version right/wrong pairs on AI dev questions) from only the pairs whose labels survive judge v2.

The pairs' right/wrong labels came from single routed-judge verdicts, which flip on ~15 of 145 questions between
builds and fail outright on 9 ungradeable dev questions (results/judge_stress). A pair is kept only when a 3-sample
vote of binary_judge.grade_v2 passes its right answer and fails its wrong one, and its question is gradeable.
The saved contrasts (steer_star_contrasts.pt) are reused, so no GPU work: the direction is rebuilt on the CPU.

    python optimizer/lora/clean_steer.py label      # needs the experiment server; writes results/lora/clean/labels.json
    python optimizer/lora/clean_steer.py build      # CPU; writes results/lora/clean/steer_clean.pt and the folds
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
L = ROOT / 'results/lora'
OUT = L / 'clean'
sys.path.insert(0, str(ROOT / 'optimizer'))
sys.path.insert(0, str(ROOT / 'optimizer/lora'))


def pairs():
    """The 175 pairs in the order of steer_star_contrasts.pt: STaR pairs, then dev_flip_pairs.jsonl."""
    base = {json.loads(l)['id']: json.loads(l)['answer'] for l in open(L / 'self/dev_answers_base.jsonl', encoding='utf-8')}
    items = {it['id']: it for it in json.loads((ROOT / 'results/judge_stress/items.json').read_text(encoding='utf-8'))}
    out = []
    for r in map(json.loads, open(L / 'train_star.jsonl', encoding='utf-8')):
        if r.get('star') and base.get(r['id']):
            out.append(dict(id=r['id'], set='star', question=r['question'], reference=r['reference'], domain='AI',
                            good=r['answer'], bad=base[r['id']]))
    for r in map(json.loads, open(L / 'dev_flip_pairs.jsonl', encoding='utf-8')):
        it = items[r['id']]
        out.append(dict(id=r['id'], set=r['set'], question=it['question'], reference=it['reference'],
                        domain=it['domain'], good=r['good'], bad=r['bad']))
    return out


def label():
    import binary_judge as bj
    import judge_v2_rank
    OUT.mkdir(exist_ok=True)
    bj.VERDICTS = bj.ev.Store(L / 'verdicts.jsonl')
    drop, _ = judge_v2_rank.ungradeable()
    rows = []
    for n, p in enumerate(pairs()):
        g = bj.grade_v2_vote(p['question'], p['reference'], p['good'], p['domain'])
        b = bj.grade_v2_vote(p['question'], p['reference'], p['bad'], p['domain'])
        keep = bool(g['correct']) and not b['correct'] and p['id'] not in drop
        rows.append(dict(i=n, id=p['id'], set=p['set'], good_votes=g['votes'], bad_votes=b['votes'],
                         ungradeable=p['id'] in drop, keep=keep))
        if n % 25 == 0:
            print(f'  {n} pairs, kept {sum(r["keep"] for r in rows)}', flush=True)
    (OUT / 'labels.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    from collections import Counter
    print('kept by set:', dict(Counter(r['set'] for r in rows if r['keep'])), 'of', dict(Counter(r['set'] for r in rows)))
    print(f'LABEL_DONE kept {sum(r["keep"] for r in rows)}/{len(rows)}')


def build():
    import torch
    from steer_vector import direction
    rows = json.loads((OUT / 'labels.json').read_text(encoding='utf-8'))
    c = torch.load(L / 'steer_star_contrasts.pt')
    D, ids = c['D'].float(), [tuple(x) for x in c['ids']]
    assert len(ids) == len(rows) and all(ids[r['i']][0] == r['id'] for r in rows), 'pair order mismatch'
    keep = [r['i'] for r in rows if r['keep']]
    D, ids = D[keep], [ids[i] for i in keep]
    k, gamma, lo, hi = 16, 3.0, 10, 56  # steer_vector.py defaults, as for v159
    for sets in ('scidqa60', 'samples25,spiqaB60'):
        sel = [i for i, (_, s) in enumerate(ids) if s not in sets.split(',')]
        pk, v, nm, _ = direction(D[sel], k, gamma, lo, hi)
        path = OUT / f'steer_clean_no_{sets.replace(",", "_")}.pt'
        torch.save(dict(layers=pk, vectors=v[pk].to(torch.bfloat16), norms=nm[pk].float(), pairs=len(sel), gamma=gamma), path)
        print(f'fold without {sets}: {len(sel)} pairs, layers {pk} -> {path.name}')
    pick, vec, norms, cos = direction(D, k, gamma, lo, hi)
    order = list(range(len(D)))
    random.Random(5).shuffle(order)
    h1, h2 = D[order[:len(D) // 2]], D[order[len(D) // 2:]]
    _, v1, _, _ = direction(h1, k, gamma, lo, hi)
    _, v2, _, _ = direction(h2, k, gamma, lo, hi)
    agree = [float(v1[l] @ v2[l]) for l in pick]
    held = [float(((h2[:, l] @ v1[l]) > 0).float().mean()) for l in pick]
    print('steered layers:', pick)
    print(f'split-half agreement {sum(agree) / len(agree):.2f}; held-out pairs on the correct side {sum(held) / len(held):.0%}')
    torch.save(dict(layers=pick, vectors=vec[pick].to(torch.bfloat16), norms=norms[pick].float(), ids=ids, gamma=gamma,
                    split_half=agree, held_out=held), OUT / 'steer_clean.pt')
    print(f'BUILD_DONE {len(ids)} pairs')


if __name__ == '__main__':
    {'label': label, 'build': build}[sys.argv[1]]()
