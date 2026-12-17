"""Lossless context compaction: shorter prompts with every piece of evidence kept.

The retrieved context is a list of passages, each headed "[Dn] Title". Three kinds of redundancy are removed:
  1. repeated headers: consecutive passages of the same document share one header line;
  2. chunk overlap: when a passage starts with text the previous passage of the same document ended with
     (chunks overlap by ~200 characters), the repeated part is dropped and the two passages are joined;
  3. repeated sentences: a sentence of 40+ characters that already appeared earlier in the context is dropped.
Nothing else is changed: no words are removed from the text that remains.

`verify(original, compact)` checks the guarantee mechanically: every sentence fragment of the original (after
whitespace normalisation) must occur in the compacted text. `compact_context` falls back to the original if the
check fails, so a compaction can never lose evidence.

    python optimizer/context_compact.py <contexts.json>     # token/character savings and verification
"""
import re
import sys

_HEAD = re.compile(r'^\[D\d+\][^\n]*$')
_SENT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9(\[])')


def _norm(s):
    return ' '.join(s.split())


def _blocks(text):
    out = []
    for b in text.split('\n\n'):
        if not b.strip():
            continue
        first, _, rest = b.partition('\n')
        if _HEAD.match(first.strip()):
            out.append((first.strip(), rest.strip()))
        elif out:
            out[-1] = (out[-1][0], out[-1][1] + '\n\n' + b.strip())
        else:
            out.append(('', b.strip()))
    return out


def _overlap(prev, cur, min_len=30, max_len=600):
    """Length of the longest suffix of prev that is a prefix of cur (normalised whitespace)."""
    p, c = _norm(prev), _norm(cur)
    for k in range(min(len(p), len(c), max_len), min_len - 1, -1):
        if p.endswith(c[:k]):
            return k
    return 0


def compact_context(text, keep_headers=False):
    """keep_headers=True keeps every passage separate with its own [Dn] header (only overlap and repeated
    sentences are removed); False also merges consecutive passages of one document under one header."""
    blocks = _blocks(text)
    if not blocks:
        return text
    groups = []  # [header, [passages]]
    seen_sentences = set()
    for head, body in blocks:
        body = _norm(body)
        # 3. drop sentences already present earlier
        kept = []
        for s in _SENT.split(body):
            key = s.strip().lower()
            if len(key) >= 40 and key in seen_sentences:
                continue
            kept.append(s)
        body = ' '.join(kept)
        if not body:
            continue
        if keep_headers:
            # drop sentences (or leading sentence fragments of an overlapping chunk) that already occur verbatim
            # earlier in the context; never cut inside a sentence, every passage keeps its header
            earlier = ' '.join(' '.join(ps) for _, ps in groups).lower()
            parts = _SENT.split(body)
            # bracketed labels ("[Figure description: Fig.", "[Figure 2, page 9] Fig.") repeat by design and mark
            # what the passage is; never drop them
            kept = [x for x in parts if x.lstrip().startswith('[')
                    or not (len(x.strip()) >= 20 and x.strip().lower() in earlier)]
            body = ' '.join(kept)
            if body:
                groups.append([head, [body]])
        elif groups and groups[-1][0] == head:
            prev = groups[-1][1][-1]
            k = _overlap(prev, body)
            if k:  # 2. contiguous continuation: drop the overlap and join
                groups[-1][1][-1] = prev + ' ' + body[k:].lstrip() if body[k:].strip() else prev
            else:
                groups[-1][1].append(body)
        else:
            groups.append([head, [body]])  # 1. one header per run of passages from the same document
        for s in _SENT.split(body):
            key = s.strip().lower()
            if len(key) >= 40:
                seen_sentences.add(key)
    out = '\n\n'.join((h + '\n' if h else '') + '\n'.join(ps) for h, ps in groups)
    return out if verify(text, out) else text


def verify(original, compact):
    target = _norm(compact).lower()
    for head, body in _blocks(original):
        if head and _norm(head).lower() not in target:
            return False
        for s in _SENT.split(_norm(body)):
            frag = s.strip().lower()
            if frag and frag not in target:
                return False
    return True


if __name__ == '__main__':
    import json
    items = json.load(open(sys.argv[1], encoding='utf-8'))
    tok = None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    except Exception:
        pass
    a = b = ta = tb = ok = 0
    for it in items:
        c = it['contexts']['candidate']
        d = compact_context(c)
        a += len(c)
        b += len(d)
        ok += d != c
        if tok:
            ta += len(tok(c, add_special_tokens=False)['input_ids'])
            tb += len(tok(d, add_special_tokens=False)['input_ids'])
    print(f'{len(items)} contexts, compacted {ok} (others kept unchanged by the verifier)')
    print(f'characters {a} -> {b} ({1 - b / a:.1%} saved)')
    if tok:
        print(f'tokens {ta} -> {tb} ({1 - tb / ta:.1%} saved), mean {ta / len(items):.0f} -> {tb / len(items):.0f} per context')
