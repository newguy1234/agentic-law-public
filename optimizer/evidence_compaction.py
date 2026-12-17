"""Experimental lossless overlap removal before context-budget allocation."""


def compact_hit(hit, selected):
    """Only remove exact text already retained from this source's adjacent window.

    Never use original-but-discarded text as proof of coverage. Retain source/position;
    the caller keeps its usual order. No paraphrasing, unit editing or semantic merging.
    """
    out = dict(hit)
    text = out['text']
    position = out.get('position')
    source = out.get('source')
    for other in selected:
        if other.get('source') != source:
            continue
        if text == other['text']:
            out['text'] = ''
            return out
        previous = other.get('position')
        if position is None or previous is None or abs(position-previous) != 1:
            continue
        for size in range(min(400,len(text),len(other['text'])),39,-1):
            if previous < position and other['text'].endswith(text[:size]):
                text = text[size:].lstrip()
                break
            if previous > position and other['text'].startswith(text[-size:]):
                text = text[:-size].rstrip()
                break
    out['text'] = text
    return out


def install(module):
    """Patch only the experiment's imported frozen V57 selector; never rewrite its files."""
    import inspect
    source = inspect.getsource(module._select_context_hits)
    needle = '        cost = len(tokenizer(hit["text"], add_special_tokens=False)["input_ids"])'
    if source.count(needle) != 1:
        raise RuntimeError('Selector structure changed; inspect before applying experiment.')
    replacement = ('        if COMPACT_SELECTED:\n'
                   '            hit = compact_hit(hit, selected)\n'
                   '            if not hit["text"].strip():\n'
                   '                return False\n' + needle)
    module.compact_hit = compact_hit
    module.COMPACT_SELECTED = False
    exec(compile(source.replace(needle,replacement),'<experimental-compaction>','exec'),module.__dict__)


if __name__ == '__main__':
    overlap='One exact shared scientific qualification with units 5 MeV and a condition.'
    left=dict(source='paper:a',position=0,text='Introduction. '+overlap)
    right=dict(source='paper:a',position=1,text=overlap+' However, only at 300 K.')
    assert compact_hit(right,[left])['text']=='However, only at 300 K.'
    assert compact_hit(left,[right])['text']=='Introduction.'
    assert compact_hit(dict(right,source='paper:b'),[left])['text']==right['text']
    assert compact_hit(dict(right,position=4),[left])['text']==right['text']
    assert compact_hit(dict(right,text=overlap.replace('5 MeV','6 MeV')+' However.'),[left])['text'].startswith('One exact')
    assert compact_hit(left,[left])['text']==''
    assert right['text'].startswith(overlap)
    print('Seven deterministic compaction checks passed.')
