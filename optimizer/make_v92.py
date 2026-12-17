"""v92 = v91 + two speed-ups that leave the model and its greedy answers unchanged:

1. Self-checking compiled decoding: the first answers use the current path (prompt lookup) and are timed; then a
   static KV cache is tried (transformers compiles the decode step automatically on CUDA); it is kept only if it is
   >= 15% faster in tokens/s after warm-up, otherwise the run falls back to prompt lookup for good. Any error, a slow
   warm-up (> 300 s) or a late start (> 30 min into the run) also falls back.
2. GPU search maths: the dense similarity (fp16 matrix x query) and the rank sorts of the hybrid fusion run on the
   GPU when the knowledge/corpus index lives on CUDA (numpy has no fast fp16 kernel and sorted ~200k rows per query).
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GEN = '''

_GEN = {"phase": "probe", "lookup": [], "compiled": [], "cache": None, "warm_s": None}
COMPILE_MAX_LEN = 12288


def _tps(fn, n_prompt):
    t0 = time.time()
    out = fn()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    dt = max(1e-6, time.time() - t0)
    return out, (out.shape[-1] - n_prompt) / dt, dt


def _median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else 0.0


def _static_cache(model):
    from transformers import StaticCache
    if _GEN["cache"] is None:
        _GEN["cache"] = StaticCache(config=model.config, max_cache_len=COMPILE_MAX_LEN)
    else:
        _GEN["cache"].reset()
    return _GEN["cache"]


def _update_phase():
    if _GEN["phase"] == "probe" and len(_GEN["lookup"]) >= 3:
        late = _RUN_START is not None and time.time() - _RUN_START > 30 * 60
        _GEN["phase"] = "trial" if (TORCH_COMPILE and DEVICE == "cuda" and not late) else "off"
    elif _GEN["phase"] == "trial" and len(_GEN["compiled"]) >= 3:
        fast = _median(_GEN["compiled"]) >= 1.15 * _median(_GEN["lookup"])
        _GEN["phase"] = "compiled" if fast else "off"
        print(f"[answer] compiled decoding {'kept' if fast else 'dropped'}: {_median(_GEN['compiled']):.1f} vs "
              f"{_median(_GEN['lookup']):.1f} tok/s (warm-up {_GEN['warm_s'] or 0:.0f}s)")
'''

OLD_GEN = ('    kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,\n'
           '                  pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)\n'
           '    with torch.no_grad():\n'
           '        output = None\n'
           '        if PROMPT_LOOKUP:\n'
           '            try:  # draft tokens copied from the context, verified in one forward pass (lossless)\n'
           '                output = model.generate(**inputs, prompt_lookup_num_tokens=PROMPT_LOOKUP, **kwargs)\n'
           '            except Exception as e:\n'
           '                print(f"[answer] prompt lookup unavailable ({e!r}); plain greedy decoding")\n')
NEW_GEN = ('    kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,\n'
           '                  pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)\n'
           '    n_prompt = inputs["input_ids"].shape[-1]\n'
           '    with torch.no_grad():\n'
           '        output = None\n'
           '        if _GEN["phase"] in ("trial", "compiled") and n_prompt + max_new_tokens <= COMPILE_MAX_LEN:\n'
           '            try:  # static KV cache: transformers compiles the decode step (same greedy tokens)\n'
           '                cache = _static_cache(model)\n'
           '                output, tps, dt = _tps(lambda: model.generate(**inputs, past_key_values=cache, **kwargs), n_prompt)\n'
           '                if _GEN["phase"] == "trial":\n'
           '                    if _GEN["warm_s"] is None:\n'
           '                        _GEN["warm_s"] = dt  # first compiled call includes compilation: not a speed sample\n'
           '                        if dt > 300:\n'
           '                            _GEN["phase"] = "off"\n'
           '                    else:\n'
           '                        _GEN["compiled"].append(tps)\n'
           '                    _update_phase()\n'
           '            except Exception as e:\n'
           '                print(f"[answer] compiled decoding unavailable ({e!r}); using prompt lookup")\n'
           '                _GEN["phase"] = "off"\n'
           '                output = None\n'
           '        if output is None and PROMPT_LOOKUP:\n'
           '            try:  # draft tokens copied from the context, verified in one forward pass (lossless)\n'
           '                output, tps, _ = _tps(lambda: model.generate(**inputs, prompt_lookup_num_tokens=PROMPT_LOOKUP, **kwargs), n_prompt)\n'
           '                if _GEN["phase"] == "probe":\n'
           '                    _GEN["lookup"].append(tps)\n'
           '                    _update_phase()\n'
           '            except Exception as e:\n'
           '                print(f"[answer] prompt lookup unavailable ({e!r}); plain greedy decoding")\n')

OLD_SEARCH = ('        query_vector = self.embed([self.query_prefix + query])[0].astype(matrix.dtype, copy=False)\n'
              '        dense = (matrix @ query_vector).astype(np.float32, copy=False)\n'
              '        scores = dense\n'
              '        bm25 = self._load_bm25() if hybrid else False\n'
              '        if bm25:\n'
              '            rrf = np.zeros(len(ids))\n'
              '            rrf[np.argsort(-dense)] += 1 / (60 + np.arange(1, len(ids) + 1))\n'
              '            rrf[np.argsort(-bm25.get_scores(_tokens(query)))] += 1 / (60 + np.arange(1, len(ids) + 1))\n'
              '            scores = rrf\n')
NEW_SEARCH = ('        query_vector = self.embed([self.query_prefix + query])[0].astype(matrix.dtype, copy=False)\n'
              '        gpu = self._gpu_index(matrix)\n'
              '        if gpu is not None:\n'
              '            # the expensive part -- the similarity product over every chunk -- on the GPU; rounded to\n'
              '            # float16 like the numpy product so the ranking below is unchanged\n'
              '            import torch\n'
              '            q = torch.from_numpy(np.ascontiguousarray(query_vector, dtype=np.float32)).to(gpu.device)\n'
              '            dense = (gpu @ q).cpu().numpy().astype(np.float16).astype(np.float32)\n'
              '        else:\n'
              '            dense = (matrix @ query_vector).astype(np.float32, copy=False)\n'
              '        scores = dense\n'
              '        bm25 = self._load_bm25() if hybrid else False\n'
              '        if bm25:\n'
              '            rrf = np.zeros(len(ids))\n'
              '            rrf[np.argsort(-dense)] += 1 / (60 + np.arange(1, len(ids) + 1))\n'
              '            rrf[np.argsort(-bm25.get_scores(_tokens(query)))] += 1 / (60 + np.arange(1, len(ids) + 1))\n'
              '            scores = rrf\n')
GPU_INDEX = '''
    def _gpu_index(self, matrix):
        """The dense index as a CUDA fp16 tensor (built once per index) when this db runs on CUDA, else None."""
        if not str(self.device or "").startswith("cuda") and not GPU_SEARCH_FORCE:
            return None
        try:
            import torch
            dev = "cuda" if torch.cuda.is_available() else ("cpu" if GPU_SEARCH_FORCE else None)
            if dev is None or not len(matrix):
                return None
            cached = getattr(self, "_gpu_cache", None)
            if cached is None or cached[0] is not matrix:
                self._gpu_cache = (matrix, torch.from_numpy(np.ascontiguousarray(matrix)).to(dev).float())
            return self._gpu_cache[1]
        except Exception as e:
            print(f"[search] GPU index unavailable: {e!r}")
            return None

    def search('''


def main():
    src, dst = ROOT / 'dist/submission_v91_colormap_candidate', ROOT / 'dist/submission_v92_fastgen_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    s = p.read_text(encoding='utf-8-sig')
    anchor = 'FIGURE_NOTES = True  # verified pre-written figure descriptions (figure_notes.json)'
    s = s.replace(anchor, anchor + '\nTORCH_COMPILE = True  # try static-cache compiled decoding; kept only if measurably faster')
    assert s.count(OLD_GEN) == 1, 'generate_plain'
    s = s.replace(OLD_GEN, NEW_GEN)
    s = s.replace('\n\ndef _generate_plain(', GEN + '\n\ndef _generate_plain(', 1)
    p.write_text(s, encoding='utf-8')
    q = dst / 'paperdb.py'
    t = q.read_text(encoding='utf-8-sig')
    assert t.count(OLD_SEARCH) == 1, 'search'
    t = t.replace(OLD_SEARCH, NEW_SEARCH)
    t = t.replace('\n    def search(', GPU_INDEX.rstrip('    def search(') + '\n\n    def search(', 1) if False else \
        t.replace('    def search(', GPU_INDEX.split('    def search(')[0].lstrip('\n') + '    def search(', 1)
    t = t.replace('\nclass SparseBM25', '\nGPU_SEARCH_FORCE = False  # tests only: run the torch search path on CPU\n\n\nclass SparseBM25', 1)
    q.write_text(t, encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(dst)], check=True)


if __name__ == '__main__':
    main()
