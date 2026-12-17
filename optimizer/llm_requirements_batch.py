"""Run the guided question-only requirement extractor over the feature-store questions (for distillation and per-node retrieval)."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev
from llm_requirements import extract
from requirements import load_predictor
out = Path('results/requirements_llm_v3')
store = ev.Store(out / 'calls.jsonl')
predictor = load_predictor()
qs = json.load(open('results/hh/questions.json', encoding='utf-8')) + json.load(open('results/hh/questions_accel.json', encoding='utf-8'))
started = time.monotonic()
with ThreadPoolExecutor(ev.PARALLEL) as pool:
    rows = list(pool.map(lambda q: dict(id=q['id'], question=q['question'], **extract(q['question'], predictor, store)), qs))
json.dump(rows, open(out / 'feature_questions.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=list)
print(f'{len(rows)} questions, {sum(not r["llm"] for r in rows)} invalid, {time.monotonic()-started:.0f}s')
