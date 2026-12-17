"""Run ONE complete submission package end to end: its own main.answer() over the sample questions.

    python e2e_one.py <package_dir> <corpus_dir> <model_dir> <questions.json> <out.json> <ollama_model>

Generation goes through optimizer/ollama_shim.py (same rendered prompts, quantised model on Ollama).
"""

import json
import os
import sys
import time

pkg, corpus, model_dir, qfile, out, ollama_model = sys.argv[1:7]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ollama_shim  # noqa: E402

ollama_shim.install(ollama_model, num_ctx=int(os.environ.get("E2E_NUM_CTX", "20480")))
os.chdir(pkg)
sys.path.insert(0, pkg)
t_import = time.time()
import main  # noqa: E402  (the package's own main.py)

questions = json.load(open(qfile, encoding="utf-8"))
questions = questions if isinstance(questions, list) else next(v for v in questions.values() if isinstance(v, list))
results, t0 = [], time.time()
for i, q in enumerate(questions):
    before = dict(ollama_shim.STATS)
    t = time.time()
    try:
        ans = main.answer(q["question"], corpus, model_dir)
    except Exception as e:  # a crash here is a submission failure: record it
        ans = f"__CRASH__ {e!r}"
    took = time.time() - t
    delta = {k: ollama_shim.STATS[k] - before[k] for k in before}
    results.append({"id": q["id"], "domain": q["domain"], "question_type": q.get("question_type"),
                    "answer": ans if isinstance(ans, str) else "", "seconds": took, "llm": delta})
    print(f"[{os.path.basename(pkg)}] {i + 1}/{len(questions)} {took:.0f}s calls={delta['calls']} "
          f"prompt_tok={delta['prompt_tokens']} gen_tok={delta['generated_tokens']} words={len(str(ans).split())}",
          flush=True)
    json.dump({"package": os.path.basename(pkg), "total_seconds": time.time() - t0, "results": results},
              open(out, "w", encoding="utf-8"), indent=1)
print(f"[{os.path.basename(pkg)}] done in {time.time() - t_import:.0f}s (first call includes indexing)", flush=True)
