"""Deep per-output failure analysis across packages (algorithms) and prompts.

For every answer in results/package_eval/<set>/results_*.json it computes, model-free:
  ctx_cov      share of the reference's key facts (numbers + rarity-weighted terms, hh_policy) present in the context
  ans_cov      the same share in the answer
  truncated    the answer hit its token cap and does not end a sentence
  support      share of the answer's content words found in the context (low = written from priors)
  named_share  share of the context that comes from the paper the question names (if any)
  intent       question type (answer_intent.intent) and demand (number of asks)
and classes each wrong answer by the first matching cause:
  truncated -> retrieval (facts not in context) -> not_used (in context, not in answer) -> generic (unsupported)
  -> off_source (question names a paper that is a minor part of the context) -> judgement (facts used, still wrong).
It then prints, per package and domain, accuracy, class counts and length/cap statistics; question-level flips
between two packages with their causes; and the literature cards (optimizer/kb.py) that target each class.

    python optimizer/failure_atlas.py [--sets samples25 dones] [--compare v84 v91] [--out results/failure_atlas.md]
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh_policy  # noqa: E402
from answer_intent import demand, intent  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
_W = re.compile(r'[a-z][a-z\-]{3,}')
STOP = set('that this with from have been were which their there these those also into such than then them they what when where while would could should about after before other only over under more most much many some very just like each both upon within without between because'.split())
DEFAULT_CTX = {'samples25': 'v90', 'dones': 'v90', 'spiqaB60': 'v88', 'scidqa60': 'v88'}
CAP = {'v84': 800, 'v91len': 800}


def caps(name, q):
    if name in CAP:
        return CAP[name]
    if name in ('v90', 'v91', 'v92'):
        from answer_intent import length_budget
        return length_budget(q)[1]
    return 160


def load_runs(sets):
    runs = defaultdict(dict)  # (set, package) -> {id: row}
    for s in sets:
        for f in sorted((ROOT / 'results/package_eval' / s).glob('results*.json')):
            for name, r in json.loads(f.read_text(encoding='utf-8')).items():
                ctx = r.get('contexts') or (name if (E / name / f'contexts_{s}.json').exists() else DEFAULT_CTX.get(s, 'v90'))
                runs[(s, name)] = dict(ctx=ctx, answers=r['answers'])
    return runs


def analyse(sets):
    runs = load_runs(sets)
    rows = []
    ctx_cache = {}
    for (s, name), run in runs.items():
        key = (s, run['ctx'])
        if key not in ctx_cache:
            p = E / run['ctx'] / f'contexts_{s}.json'
            if not p.exists():
                continue
            items = {it['id']: it for it in json.loads(p.read_text(encoding='utf-8'))}
            df = Counter()
            for it in items.values():
                df.update(set(_W.findall(it['contexts']['candidate'].lower())))
            ctx_cache[key] = (items, df)
        items, df = ctx_cache[key]
        for qid, a in run['answers'].items():
            it = items.get(qid)
            if not it:
                continue
            ctx, ans, q = it['contexts']['candidate'], a['answer'], it['question']
            nums, terms = hh_policy.targets(it, df, len(items))
            ctx_cov = hh_policy.coverage([ctx], nums, terms)
            ans_cov = hh_policy.coverage([ans], nums, terms)
            cap = caps(name, q)
            truncated = a['tokens'] >= cap - 3 and not re.search(r'[.!?)\]]\s*$', ans.strip())
            words = [w for w in _W.findall(ans.lower()) if w not in STOP]
            lc = ctx.lower()
            support = sum(w in lc for w in words) / max(1, len(words))
            m = re.search(r"(?:paper|article)\s*['\"â€˜â€œ]([^'\"â€™â€]{8,200})", q)
            named_share = None
            if m:
                key_t = re.sub(r'[^a-z0-9]', '', m.group(1).lower())[:30]
                blocks = re.split(r'\n(?=\[D\d+\])', ctx)
                tot = sum(len(b) for b in blocks) or 1
                own = sum(len(b) for b in blocks if key_t and key_t in re.sub(r'[^a-z0-9]', '', b.split('\n', 1)[0].lower()))
                named_share = own / tot
            cls = 'correct'
            if not a['ok']:
                if named_share is not None and named_share < 0.05:
                    cls = 'named_missing'  # the paper the question names is not in the context at all
                elif truncated and ans_cov < 0.8 * ctx_cov:
                    cls = 'truncated'
                elif ctx_cov < 0.5:
                    cls = 'retrieval'
                elif ans_cov < 0.6 * ctx_cov:
                    cls = 'not_used'
                elif support < 0.72:  # below the 10th percentile of correct answers (0.754)
                    cls = 'generic'
                elif named_share is not None and named_share < 0.3:
                    cls = 'off_source'
                else:
                    cls = 'judgement'
            rows.append(dict(set=s, pkg=name, id=qid, domain=it.get('domain', 'AI'), ok=bool(a['ok']), cls=cls,
                             tokens=a['tokens'], cap=cap, truncated=truncated, ctx_cov=round(ctx_cov, 3),
                             ans_cov=round(ans_cov, 3), support=round(support, 3), named_share=named_share,
                             intent=intent(q) or 'plain', demand=demand(q), ref_words=len(it['reference'].split()),
                             answer=ans, question=q, reference=it['reference']))
    return rows


def report(rows, compare):
    out = []
    pk = sorted({(r['set'], r['pkg']) for r in rows})
    out.append('## Per package and domain\n')
    out.append('| set | package | domain | n | acc | truncated(all) | ' + ' | '.join(
        ['named_missing', 'truncated', 'retrieval', 'not_used', 'generic', 'off_source', 'judgement']) + ' | mean tokens | ctx_cov | ans_cov |')
    out.append('|' + '---|' * 16)
    for s, p in pk:
        for dom in ('DONES', 'AI'):
            rs = [r for r in rows if r['set'] == s and r['pkg'] == p and r['domain'] == dom]
            if not rs:
                continue
            c = Counter(r['cls'] for r in rs)
            mean = lambda k: round(sum(r[k] for r in rs) / len(rs), 3)
            out.append(f"| {s} | {p} | {dom} | {len(rs)} | {sum(r['ok'] for r in rs) / len(rs):.3f} | "
                       f"{sum(r['truncated'] for r in rs)} | " + ' | '.join(str(c.get(k, 0)) for k in
                       ['named_missing', 'truncated', 'retrieval', 'not_used', 'generic', 'off_source', 'judgement']) +
                       f" | {mean('tokens'):.0f} | {mean('ctx_cov')} | {mean('ans_cov')} |")
    if compare:
        a, b = compare
        out.append(f'\n## Flips {a} -> {b}\n')
        by = defaultdict(dict)
        for r in rows:
            by[(r['set'], r['id'])][r['pkg']] = r
        lost, won = Counter(), Counter()
        for (s, qid), d in sorted(by.items()):
            if a in d and b in d and d[a]['ok'] != d[b]['ok']:
                ra, rb = d[a], d[b]
                if ra['ok']:
                    lost[(rb['domain'], rb['cls'])] += 1
                else:
                    won[(ra['domain'], ra['cls'])] += 1
                out.append(f"- **{s}/{qid}** [{ra['domain']}, {ra['intent']}] {a} {'ok' if ra['ok'] else ra['cls']} "
                           f"({ra['tokens']} tok) -> {b} {'ok' if rb['ok'] else rb['cls']} ({rb['tokens']} tok, cap {rb['cap']}"
                           f"{', TRUNCATED' if rb['truncated'] else ''}); ctx_cov {ra['ctx_cov']}->{rb['ctx_cov']}, "
                           f"ans_cov {ra['ans_cov']}->{rb['ans_cov']}")
        out.append(f'\nLost by {b} (domain, cause): {dict(lost)}\nWon by {b} (domain, former cause): {dict(won)}')
    try:
        import kb
        out.append('\n## Literature cards per failure class (optimizer/kb.py)\n')
        cmap = {'truncated': 'usage', 'not_used': 'usage', 'generic': 'judgement', 'off_source': 'judgement',
                'judgement': 'judgement', 'retrieval': 'retrieval'}
        totals = Counter(r['cls'] for r in rows if not r['ok'])
        for cls, n in totals.most_common():
            cards = [c['name'] for c in kb.CARDS if cmap.get(cls) in c['targets']]
            out.append(f'- {cls} ({n} wrong answers): {", ".join(cards[:8])}')
    except Exception as e:
        out.append(f'(kb cards unavailable: {e!r})')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', nargs='+', default=['samples25', 'dones', 'spiqaB60', 'scidqa60'])
    ap.add_argument('--compare', nargs=2)
    ap.add_argument('--out', default='results/failure_atlas.md')
    args = ap.parse_args()
    rows = analyse(args.sets)
    text = report(rows, args.compare)
    Path(args.out).write_text(text, encoding='utf-8')
    (Path(args.out).with_suffix('.json')).write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()

