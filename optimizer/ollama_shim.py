"""Run a submission's own main.py unchanged, with generation served by Ollama instead of a local HF model.

The submission still loads the real tokenizer and renders its exact prompt with the real chat template;
`FakeCausalLM.generate` sends that rendered text verbatim (Ollama raw mode, no second template) to a
quantised copy of the same model, and returns the reply as token ids like `model.generate` would.
Used to evaluate complete submission packages end to end on Kaggle T4s, where the bf16 32B cannot load.

    import optimizer.ollama_shim as shim; shim.install("olmo-3.1:32b-instruct")
    import main            # the submission package's main.py
    main.answer(question, corpus_dir, "allenai/Olmo-3.1-32B-Instruct")
"""

import os
import time

import requests
import torch

STATS = {"calls": 0, "prompt_tokens": 0, "generated_tokens": 0, "seconds": 0.0}


class FakeCausalLM:
    def __init__(self, tokenizer, ollama_model: str, url: str, num_ctx: int, keep_alive: str,
                 num_batch: int | None = None):
        self.tokenizer, self.ollama_model, self.url, self.num_ctx = tokenizer, ollama_model, url, num_ctx
        self.keep_alive = keep_alive
        self.num_batch = num_batch
        self.device = torch.device("cpu")

    def _options(self, **values) -> dict:
        options = {**values, "num_ctx": self.num_ctx}
        if self.num_batch is not None:
            options["num_batch"] = self.num_batch
        return options

    def eval(self):
        return self

    def to(self, *a, **k):
        return self

    def _top(self, prompt: str, k: int = 20) -> dict:
        """Top-k next-token log-probs for a raw prompt (one generated token)."""
        r = requests.post(f"{self.url}/api/generate", timeout=3600, json={
            "model": self.ollama_model, "prompt": prompt, "raw": True, "stream": False, "logprobs": True,
            "top_logprobs": k, "keep_alive": self.keep_alive,
            "options": self._options(temperature=0, num_predict=1)}).json()
        lps = r.get("logprobs") or []
        return {t["token"]: t["logprob"] for t in lps[0].get("top_logprobs", [])} if lps else {}

    def _generate_cad(self, input_ids, proc, max_new_tokens):
        """Context-aware decoding through Ollama, token by token: argmax over plausible context tokens of
        (1 + a) log p(t | ctx) - a log p(t | no ctx), with log-probs from Ollama's top-k (tokens missing from the
        no-context top-k get its smallest log-prob, an upper bound). Needs OLLAMA_NUM_PARALLEL >= 2 so both
        prompts keep their KV cache. Text-space tokens: the chosen token's text is appended to both prompts."""
        ctx = self.tokenizer.decode(input_ids[0], skip_special_tokens=False)
        noctx = self.tokenizer.decode(proc.noctx[0], skip_special_tokens=False)
        out = ""
        for _ in range(int(max_new_tokens)):
            a, b = self._top(ctx + out), self._top(noctx + out)
            if not a:
                break
            best = max(a.values())
            floor = min(b.values()) if b else best - 20
            cand = {t: (1 + proc.alpha) * lp - proc.alpha * b.get(t, floor)
                    for t, lp in a.items() if lp >= best + proc.log_plausible}
            tok = max(cand, key=cand.get)
            if not tok or tok.startswith("<|"):  # end of turn
                break
            out += tok
        return out

    def generate(self, input_ids=None, attention_mask=None, max_new_tokens=512, do_sample=False, **kwargs):
        cad = [p for p in (kwargs.get("logits_processor") or []) if hasattr(p, "noctx") and hasattr(p, "alpha")]
        if cad:
            t0 = time.time()
            text = self._generate_cad(input_ids, cad[0], max_new_tokens)
            new = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
            STATS["calls"] += 1
            STATS["prompt_tokens"] += int(input_ids.shape[-1])
            STATS["generated_tokens"] += int(new.shape[-1])
            STATS["seconds"] += time.time() - t0
            return torch.cat([input_ids.to("cpu"), new], dim=-1)
        prompt = self.tokenizer.decode(input_ids[0], skip_special_tokens=False)
        t0 = time.time()
        r = requests.post(f"{self.url}/api/generate", timeout=3600, json={
            "model": self.ollama_model, "prompt": prompt, "raw": True, "stream": False,
            "keep_alive": self.keep_alive,
            "options": self._options(temperature=0, num_predict=int(max_new_tokens))}).json()
        if r.get("error"):
            raise RuntimeError(f"Ollama generation failed: {r['error']}")
        text = r.get("response") or ""
        if not isinstance(text, str):
            raise TypeError(f"Ollama returned non-text response: {type(text).__name__}")
        new = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
        STATS["calls"] += 1
        STATS["prompt_tokens"] += int(input_ids.shape[-1])
        STATS["generated_tokens"] += int(new.shape[-1])
        STATS["seconds"] += time.time() - t0
        return torch.cat([input_ids.to("cpu"), new], dim=-1)


def install(ollama_model: str, url: str = "http://localhost:11434", num_ctx: int = 16384,
            keep_alive: str = "1h", num_batch: int | None = None):
    """Patch transformers so AutoModelForCausalLM.from_pretrained returns the Ollama-backed model."""
    if os.environ.get("OLLAMA_NUM_CTX"):
        num_ctx = int(os.environ["OLLAMA_NUM_CTX"])
    if num_batch is None and os.environ.get("OLLAMA_NUM_BATCH"):
        num_batch = int(os.environ["OLLAMA_NUM_BATCH"])
    import transformers
    tokenizers = {}
    orig_tok = transformers.AutoTokenizer.from_pretrained.__func__

    def tok_from_pretrained(cls, model_id, *a, **k):
        tokenizers[model_id] = orig_tok(cls, model_id, *a, **k)
        return tokenizers[model_id]

    def model_from_pretrained(cls, model_id, *a, **k):
        tok = tokenizers.get(model_id) or orig_tok(transformers.AutoTokenizer, model_id)
        return FakeCausalLM(tok, ollama_model, url, num_ctx, keep_alive, num_batch)

    transformers.AutoTokenizer.from_pretrained = classmethod(tok_from_pretrained)
    transformers.AutoModelForCausalLM.from_pretrained = classmethod(model_from_pretrained)
