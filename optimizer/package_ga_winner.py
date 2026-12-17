"""Package a prompt-GA result as a submission: v76 code + the individual's system prompt + its context genes
(lossless dedup keeping headers, reranker-scored passage pruning) + an answer-length cap.

    python optimizer/package_ga_winner.py --key 9c3c5b3804 --name v82 [--max-new-tokens 512]
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'dist/submission_v76_v73_more_notes_candidate'

PRUNE_CODE = '''

def _prune_context(question: str, context: str) -> str:
    """Drop the CONTEXT_PRUNE fraction of passages the bundled cross-encoder scores least relevant to the question
    (extractive pruning; whole passages with their headers are kept or dropped, order is preserved)."""
    if not CONTEXT_PRUNE:
        return context
    try:
        from context_compact import _blocks
        from reranker import rerank_texts
        blocks = _blocks(context)
        if len(blocks) <= 4:
            return context
        scores = rerank_texts(question, [(h + ". " + b)[:1500] for h, b in blocks], DEVICE)
        n_drop = int(len(blocks) * CONTEXT_PRUNE)
        drop = set(sorted(range(len(blocks)), key=lambda i: scores[i])[:n_drop])
        return "\\n\\n".join((h + "\\n" if h else "") + b for i, (h, b) in enumerate(blocks) if i not in drop)
    except Exception as e:
        print(f"[rag] context pruning skipped: {e!r}")
        return context
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--key', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--max-new-tokens', type=int, default=512)
    args = ap.parse_args()
    recs = {json.loads(l)['key']: json.loads(l) for l in (ROOT / 'results/prompt_ga/ledger.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()}
    rec = recs[args.key]
    dst = ROOT / f'dist/submission_{args.name}_short_answers_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(BASE, dst, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy(ROOT / 'optimizer/context_compact.py', dst / 'context_compact.py')
    (dst / 'system_prompt.txt').write_text(rec['prompt'] + '\n', encoding='utf-8')
    main_py = dst / 'main.py'
    s = main_py.read_text(encoding='utf-8-sig')
    ctx = rec.get('ctx') or {}
    flags = (f"\nCONTEXT_DEDUP = {bool(ctx.get('ctx_dedup'))!r}  # lossless repeated-sentence removal, headers kept"
             f"\nCONTEXT_PRUNE = {float(ctx.get('ctx_prune', 0.0))!r}  # fraction of least relevant passages dropped"
             f"\n# prompt GA individual {args.key}: accuracy {rec['accuracy']:.4f}, mean answer tokens {rec['mean_tokens']:.0f}")
    anchor = 'FIGURE_NOTES = True  # verified pre-written figure descriptions (figure_notes.json)'
    assert anchor in s
    s = s.replace(anchor, anchor + flags)
    s, n = re.subn(r'^MAX_NEW_TOKENS = .*$', f'MAX_NEW_TOKENS = {args.max_new_tokens}  # short-answer prompt; cap bounds runaway answers', s, count=1, flags=re.M)
    assert n == 1
    old = '    return format_hits(selected, max_chars=10_000, label=toolbox.label)'
    new = ('    context = format_hits(selected, max_chars=10_000, label=toolbox.label)\n'
           '    context = _prune_context(question, context)\n'
           '    if CONTEXT_DEDUP:\n'
           '        try:\n'
           '            from context_compact import compact_context\n'
           '            context = compact_context(context, keep_headers=True)\n'
           '        except Exception as e:\n'
           '            print(f"[rag] context dedup skipped: {e!r}")\n'
           '    return context')
    assert s.count(old) == 1
    s = s.replace(old, new)
    s = s.replace('\ndef _build_context(', PRUNE_CODE + '\n\ndef _build_context(', 1)
    main_py.write_text(s, encoding='utf-8')
    z = dst.with_suffix('.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(dst.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                zf.write(p, p.relative_to(dst).as_posix())
    pre = ROOT / f'results/preflight_{args.name}.json'
    subprocess.run([sys.executable, str(ROOT / 'optimizer/submission_preflight.py'), str(z), '--folder', str(dst), '--out', str(pre)],
                   cwd=ROOT, capture_output=True)
    r = json.loads(pre.read_text(encoding='utf-8'))
    print(f"{z.name}: preflight passed {r.get('passed')}, sha256 {r.get('sha256')}")


if __name__ == '__main__':
    main()
