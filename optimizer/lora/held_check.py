"""Early held-set check of the best answer-search prompt against v156 (both through the Ollama path)."""
import json
import sys
import answer_search as s
import prompt_ga as g

rows, items, search, held, base = s.load()
sc = [json.loads(l) for l in open(s.OUT / 'search.jsonl', encoding='utf-8')]
best = max(sc, key=lambda r: r['score'])['prompt'] if len(sys.argv) < 2 else sys.argv[1]
evl = s.Evaluator(rows, items)
r = evl.run([g.join(base), best], held)
B, N = r[g.join(base)], r[best]
gains = [k for k in held if N[k][0] and not B[k][0]]
losses = [k for k in held if B[k][0] and not N[k][0]]
mw = lambda d: sum(len(a.split()) for _, a in d.values()) / len(d)
print('prompt:', best)
print(f'HELD v156 {sum(v[0] for v in B.values())}/{len(held)}  cand {sum(v[0] for v in N.values())}/{len(held)}  '
      f'+{len(gains)} -{len(losses)}  words {mw(B):.0f} -> {mw(N):.0f}')
print('gains', gains)
print('losses', losses)
json.dump(dict(prompt=best, gains=gains, losses=losses), open(s.OUT / 'held_check.json', 'w', encoding='utf-8'), indent=1)
