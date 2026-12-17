"""GCAD gated attention steering for the submission package (copied into the package by optimizer/make_v167.py).

Adds 2c * sigmoid(s * (d - mu) / sd) * delta to the post_attention_layernorm output (the attention contribution to the
residual) on the stored layers, where d is that output's projection on delta's direction. Vectors come from
optimizer/lora/gcad.py (mean attention contribution with the answer prompt minus a "use general knowledge" prompt).
Only answer positions are steered (positions >= the prompt length), as in the dev test, so the first answer token
comes from the unsteered prompt pass. Positions are taken from cache_position, or from the cache length, so
prompt-lookup verification passes (several tokens at once) are steered position by position. Any failure leaves
the model unsteered.
"""
from pathlib import Path

import torch


class GcadSteer:
    def __init__(self, model, path: Path, c: float, s: float = 1.5):
        d = torch.load(path, map_location='cpu')
        dev = next(model.parameters()).device
        self.c, self.s = float(c), float(s)
        self.layers = list(d['layers'])
        self.delta = {l: v.float().to(dev) for l, v in zip(self.layers, d['delta'])}
        self.unit = {l: v / v.norm() for l, v in self.delta.items()}
        self.mu = dict(zip(self.layers, map(float, d['mu'])))
        self.sd = dict(zip(self.layers, map(float, d['sd'])))
        self.active, self.prompt_len, self.pos = False, 0, None
        self.handles = [model.register_forward_pre_hook(self._pre, with_kwargs=True)]
        for l in self.layers:
            self.handles.append(model.model.layers[l].post_attention_layernorm.register_forward_hook(self._hook(l)))

    def _pre(self, _m, args, kwargs):
        self.pos = None
        if not self.active:
            return None
        ids = kwargs.get('input_ids', args[0] if args else None)
        if ids is None:
            return None
        cp = kwargs.get('cache_position')
        if cp is None:
            pkv = kwargs.get('past_key_values')
            start = pkv.get_seq_length() if pkv is not None and hasattr(pkv, 'get_seq_length') else 0
            cp = torch.arange(start, start + ids.shape[-1], device=ids.device)
        self.pos = cp.view(-1)
        return None

    def _hook(self, l):
        def f(_m, _inp, out):
            if not self.active or self.pos is None or out.dim() != 3 or out.shape[1] != self.pos.numel():
                return None
            mask = (self.pos >= self.prompt_len).to(out.device)
            if not bool(mask.any()):
                return None
            d = (out.float() @ self.unit[l]).unsqueeze(-1)  # [B, T, 1]
            gate = 2 * self.c * torch.sigmoid(self.s * (d - self.mu[l]) / self.sd[l])
            gate = gate * mask.view(1, -1, 1)
            return out + (gate * self.delta[l]).to(out.dtype)
        return f

    def remove(self):
        for h in self.handles:
            h.remove()
