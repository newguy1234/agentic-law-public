"""Grade end-to-end answers like the leaderboard: binary correctness vs the reference, domain-balanced.

    python e2e_judge.py <questions.json> <out_dir> <ollama_model>   (reads <out_dir>/answers_*.json)
"""

import glob
import hashlib
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import requests

qfile, out_dir, model = sys.argv[1:4]
OLLAMA_URL = os.environ.get("E2E_JUDGE_OLLAMA_URL", "http://localhost:11434").rstrip("/")
HF_MODEL = os.environ.get("E2E_JUDGE_HF_MODEL", "allenai/Olmo-3-7B-Instruct")
_JUDGE_TOKENIZER = None
_TOKENIZER_LOCK = threading.Lock()
_QUESTION_DATA = json.load(open(qfile, encoding="utf-8"))
# Accept both the keyed format used by older evaluation files and the list format
# emitted by lean_prompt_ab.py. Normalize IDs to strings because answer files store
# them as strings even when a source dataset used numeric IDs.
if isinstance(_QUESTION_DATA, list):
    Q = {str(question["id"]): question for question in _QUESTION_DATA}
elif isinstance(_QUESTION_DATA, dict):
    _question_rows = next(
        (value for value in _QUESTION_DATA.values() if isinstance(value, list)),
        None,
    )
    if _question_rows is not None:
        Q = {str(question["id"]): question for question in _question_rows}
    else:
        Q = {
            str(question.get("id", key)): question
            for key, question in _QUESTION_DATA.items()
            if isinstance(question, dict)
        }
else:
    raise TypeError(f"Unsupported questions file format: {type(_QUESTION_DATA).__name__}")

RUBRIC = """You are grading a question-answering benchmark. Decide if the candidate answer is CORRECT.

Question:
{question}

Reference answer:
{gold}

Candidate answer:
{pred}

Work in three steps, one line each:
REFERENCE SAYS: the core answer the reference gives to this question, in a few words.
CANDIDATE SAYS: the core answer the candidate gives to this question, in a few words (or "does not answer it").
MATCH: do these agree on the key facts and conclusion? Numbers may be rounded and wording may differ; extra
correct detail is fine. The candidate is INCORRECT if it answers a different question or topic (even with
true statements), gives a different answer, contradicts the reference, misses the key point, refuses, or is
empty. Ignore citation markers like [D12] and any Sources list.
Then a final line: VERDICT: CORRECT or VERDICT: INCORRECT"""

# strict2: the strict judge plus an explicit claim check, aimed at "nearly right" answers (right topic, a wrong
# number / mechanism / direction, or a missing part the question explicitly asks for). Kept only if it still
# ranks Simple RAG above our submitted setup (leaderboard order) and still accepts the reference answers.
RUBRIC_STRICT2 = """You are grading a question-answering benchmark. Decide if the candidate answer is CORRECT.

Question:
{question}

Reference answer:
{gold}

Candidate answer:
{pred}

Work in four steps, one line each:
REFERENCE SAYS: the core answer the reference gives to this question, in a few words.
CANDIDATE SAYS: the core answer the candidate gives to this question, in a few words (or "does not answer it").
CONFLICTS: any specific claim in the candidate (number, unit, name, mechanism, direction of an effect, which
option is chosen) that contradicts the reference, and any part the question explicitly asks for that the
candidate leaves out; or "none". Wording, rounding, extra correct detail and claims the reference does not
address are not conflicts.
MATCH: the candidate is CORRECT only if its core answer agrees with the reference and CONFLICTS is "none". It
is INCORRECT if it answers a different question or topic (even with true statements), gives a different
answer, contradicts the reference, misses the key point, refuses, or is empty. Ignore citation markers like
[D12] and any Sources list.
Then a final line: VERDICT: CORRECT or VERDICT: INCORRECT"""


# Fast mode (E2E_JUDGE_MODE=fast): the judge outputs a single integer, 1 = correct, 0 = incorrect.
# ~1-2 generated tokens instead of ~80, so a verdict costs little more than reading the prompt. Must pass
# judge_regression.py (calibration + leaderboard order + agreement with the reasoning judge) before use.
# Score mode (E2E_JUDGE_MODE=score): same one-digit rubric, but the verdict is read from the token
# probabilities: score = P("1") / (P("1") + P("0")), a 0-1 accuracy score at the cost of one token.
# Correct = score >= E2E_JUDGE_THRESHOLD (default 0.7); the score itself is a smooth GA fitness.
MODE = os.environ.get("E2E_JUDGE_MODE", "score")  # score (1 token, default) | fast (digit) | strict | strict2 (reasoning)
FAST = MODE in ("fast", "score")
THRESHOLD = float(os.environ.get("E2E_JUDGE_THRESHOLD", "0.7"))  # chosen on OLMo-32B by judge_fast_run.py (Kaggle v9)
RUBRIC_FAST = """You are grading a question-answering benchmark.

Question:
{question}

Reference answer:
{gold}

Candidate answer:
{pred}

Output 1 if the candidate's main answer agrees with the reference's key facts and conclusion (numbers may be
rounded, wording may differ, extra correct detail is fine). Output 0 if it answers a different question or
topic, gives a different answer, contradicts the reference, misses the key point, refuses, or is empty.
Ignore citation markers like [D12] and any Sources list. Output only the single digit 1 or 0."""


def strip(a: str) -> str:
    a = re.sub(r"\n+\**\s*Sources?\s*:?.*\Z", "", a or "", flags=re.I | re.S)
    return re.sub(r"\s*\[D\d+\]", "", a).strip()


# Speed: verdicts are cached on disk by (model, mode, rubric, question, answer), so unchanged answers are
# never re-judged (regression runs and GA generations re-use them), and judge_many() runs requests in
# parallel (set OLLAMA_NUM_PARALLEL on the server to the same number).
CACHE_FILE = os.environ.get("E2E_JUDGE_CACHE", os.path.join(os.path.dirname(os.path.abspath(qfile)), "judge_cache.json"))
WORKERS = int(os.environ.get("E2E_JUDGE_WORKERS", "4"))
try:
    _CACHE = json.load(open(CACHE_FILE, encoding="utf-8"))
except Exception:
    _CACHE = {}
_LOCK = threading.Lock()


def verdict(q, pred):
    if not pred.strip() or pred.startswith("__CRASH__"):
        return False, "empty or crashed"
    rubric_text = RUBRIC_FAST if FAST else (RUBRIC_STRICT2 if MODE == "strict2" else RUBRIC)
    key = hashlib.md5("|".join([model, OLLAMA_URL, HF_MODEL, "raw-hf-template-v1", MODE,
                                str(THRESHOLD), rubric_text, q["question"], q["answer"], pred]).encode()).hexdigest()
    with _LOCK:
        if key in _CACHE:
            return tuple(_CACHE[key])
    out = _verdict(q, pred)
    with _LOCK:
        _CACHE[key] = list(out)
    return out


def judge_many(pairs):
    """[(question_dict, answer), ...] -> [(ok, why), ...] in order, WORKERS requests at a time; saves the cache."""
    with ThreadPoolExecutor(WORKERS) as ex:
        out = list(ex.map(lambda qa: verdict(*qa), pairs))
    with _LOCK:
        tmp = CACHE_FILE + ".tmp"
        json.dump(_CACHE, open(tmp, "w", encoding="utf-8"))
        os.replace(tmp, CACHE_FILE)
    return out


def _verdict(q, pred):
    rubric, budget = (RUBRIC_FAST, 1 if MODE == "score" else 4) if FAST else (RUBRIC_STRICT2, 320) if MODE == "strict2" else (RUBRIC, 220)
    global _JUDGE_TOKENIZER
    if _JUDGE_TOKENIZER is None:
        with _TOKENIZER_LOCK:
            if _JUDGE_TOKENIZER is None:
                from transformers import AutoTokenizer
                _JUDGE_TOKENIZER = AutoTokenizer.from_pretrained(HF_MODEL)
    messages = [
        {"role": "system", "content": "You are a strict scientific question-answering benchmark judge. Follow the user rubric exactly."},
        {"role": "user", "content": rubric.format(question=q["question"], gold=q["answer"][:3000],
                                                        pred=strip(pred)[:3000])},
    ]
    prompt = _JUDGE_TOKENIZER.apply_chat_template(
        messages, tools=None, add_generation_prompt=True, tokenize=False)
    response = requests.post(f"{OLLAMA_URL}/api/generate", timeout=1800, json={
        **({"logprobs": True, "top_logprobs": 5} if MODE == "score" else {}), "model": model, "stream": False, "options": {"temperature": 0, "num_predict": budget, "num_ctx": int(os.environ.get("E2E_JUDGE_NUM_CTX", 4096 if FAST else 8192))},
        "prompt": prompt, "raw": True}).json()
    if response.get("error"):
        raise RuntimeError(f"Ollama judge request failed: {response['error']}")
    text = response.get("response", "")
    if MODE == "score":
        top = {t["token"].strip(): t["logprob"] for t in (response.get("logprobs") or [{}])[0].get("top_logprobs", [])}
        import math
        p1, p0 = math.exp(top.get("1", -99)), math.exp(top.get("0", -99))
        score = p1 / (p1 + p0) if p1 + p0 > 0 else 0.0
        return score >= THRESHOLD, f"score {score:.3f}"
    if FAST:
        digit = re.search(r"[01]", text)
        return (bool(digit) and digit.group(0) == "1"), f"fast verdict: {text.strip()[:20]!r}"
    m = re.findall(r"VERDICT\s*:\s*(CORRECT|INCORRECT)", text, re.I)
    return (bool(m) and m[-1].upper() == "CORRECT"), text.strip().replace("\n", " ")[:300]


def calibrate() -> dict:
    """Judge sanity checks that need no model answers: every reference answer, offered as the candidate,
    should be judged CORRECT (~100%); another question's reference should be judged INCORRECT (~0%)."""
    qs = list(Q.values())
    v = [ok for ok, _ in judge_many([(q, q["answer"]) for q in qs] + [(q, qs[(i + 7) % len(qs)]["answer"]) for i, q in enumerate(qs)])]
    gold, wrong = v[:len(qs)], v[len(qs):]
    res = {"reference_as_answer_correct": sum(gold) / len(gold), "other_reference_correct": sum(wrong) / len(wrong)}
    print(f"JUDGE CALIBRATION: reference answers judged correct {100 * res['reference_as_answer_correct']:.0f}% "
          f"(want ~100) | wrong references judged correct {100 * res['other_reference_correct']:.0f}% (want ~0)",
          flush=True)
    return res


report = {"_calibration": calibrate()} if "--calibrate" in sys.argv else {}
for f in sorted(glob.glob(os.path.join(out_dir, "answers_*.json"))):
    data = json.load(open(f, encoding="utf-8"))
    rows = [{**r, "correct": ok, "why": why} for r, (ok, why) in
            zip(data["results"], judge_many([(Q[r["id"]], r["answer"]) for r in data["results"]]))]
    by_dom = {}
    for r in rows:
        by_dom.setdefault(r["domain"], []).append(r["correct"])
    dba = sum(sum(v) / len(v) for v in by_dom.values()) / len(by_dom)
    name = data["package"].removeprefix("pkg_")
    if data.get("context_order"):
        name = f"{name}_{data['context_order']}"
    report[name] = {"domain_balanced_accuracy": dba, "per_domain": {d: sum(v) / len(v) for d, v in by_dom.items()},
                    "total_seconds": data["total_seconds"],
                    "mean_answer_words": sum(len(strip(r["answer"]).split()) for r in rows) / len(rows),
                    "mean_llm_calls": sum(r["llm"]["calls"] for r in rows) / len(rows),
                    "mean_generated_tokens": sum(r["llm"]["generated_tokens"] for r in rows) / len(rows),
                    "mean_prompt_tokens": sum(r["llm"]["prompt_tokens"] for r in rows) / len(rows),
                    "rows": rows}
    x = report[name]
    print(f"{name:10s} domain-balanced accuracy {100 * dba:5.1f} | " + " ".join(f"{d} {100 * a:.0f}" for d, a in x["per_domain"].items())
          + f" | {x['mean_answer_words']:.0f} words | {x['mean_llm_calls']:.1f} LLM calls | {x['mean_prompt_tokens']:.0f} prompt tok"
          f" | {x['mean_generated_tokens']:.0f} gen tok | {x['total_seconds']:.0f}s", flush=True)

names = [n for n in report if not n.startswith("_")]
if {"rag_base", "v51"} <= set(names):  # the leaderboard says Simple RAG (57.14) > v51 (51.43)
    agrees = report["rag_base"]["domain_balanced_accuracy"] > report["v51"]["domain_balanced_accuracy"]
    print(f"RANKING CHECK vs leaderboard (rag_base > v51): {'AGREES' if agrees else 'DISAGREES'}", flush=True)
print("\nper question (C = correct):")
print("id  type          " + "  ".join(f"{n[:8]:8s}" for n in names))
for i, qid in enumerate(r["id"] for r in (report[names[0]]["rows"] if names else [])):
    marks = ["C" if report[n]["rows"][i]["correct"] else "." for n in names]
    print(f"{str(qid):3s} {Q[qid].get('question_type', ''):13s} " + "  ".join(f"{m:8s}" for m in marks))
json.dump(report, open(os.path.join(out_dir, "e2e_report.json"), "w", encoding="utf-8"), indent=1)
