"""Lossless, deterministic evidence packing; no generated claims or confidence scores."""


def _overlap(left: str, right: str) -> int:
    # Only exact suffix/prefix matches: never collapse merely similar scientific statements.
    for size in range(min(len(left), len(right)), 39, -1):
        if left.endswith(right[:size]):
            return size
    return 0


def evidence_outline(hits: list[dict], label=None, preserve_source_order: bool = False) -> str:
    """Merge adjacent overlapping windows, then deduplicate identical complete blocks.

    Input order is relevance order. Keep every selected passage's text, even when it
    disagrees with another. Counts refer to distinct source files, not independent studies.
    """
    if not hits:
        return 'No matching results.'
    groups = {}
    for rank, hit in enumerate(hits, 1):
        source = hit.get('source', '')
        # Missing provenance must not cause unrelated passages to be merged.
        key = source or ('unknown', rank)
        groups.setdefault(key, []).append((rank, hit))

    blocks = []
    for items in groups.values():
        current = None
        for rank, hit in sorted(items, key=lambda item: item[1].get('position', 0)):
            text = hit['text']
            position = hit.get('position')
            overlap = 0
            if (current is not None and hit.get('kind') == 'text'
                    and current['kind'] == 'text' and position is not None
                    and current['last_position'] is not None
                    and position == current['last_position'] + 1):
                overlap = _overlap(current['text'], text)
            if overlap:
                current['text'] += text[overlap:]
                current['rank'] = min(current['rank'], rank)
                current['last_position'] = position
            else:
                current = {'text': text, 'rank': rank, 'kind': hit.get('kind'),
                           'last_position': position, 'hit': hit}
                blocks.append(current)

    unique = {}
    ordered_blocks = blocks if preserve_source_order else sorted(blocks, key=lambda b: b['rank'])
    for block in ordered_blocks:
        # Exact text only: punctuation, signs, values, and qualification all matter.
        text = block['text']
        if text not in unique:
            unique[text] = {'rank': block['rank'], 'sources': {}}
        hit = block['hit']
        source = hit.get('source') or ('unknown', block['rank'])
        doc = label(hit) if label else None
        title = hit.get('title') or str(source)
        unique[text]['sources'].setdefault(source, f'[{doc}] {title}' if doc else title)

    parts = [
        'Evidence outline. Retrieval rank measures relevance to the question, not truth. '
        'Repeated text appears once. Source-file counts do not establish independent '
        'confirmation. Keep differing values, conditions, and findings distinct; resolve '
        'them using the question and source context rather than repetition. '
        'Build the answer around the requested points; do not reproduce ranks or counts unless asked.'
    ]
    for text, block in unique.items():
        sources = list(block['sources'].values())
        parts.append(f"Retrieval rank: {block['rank']}; retrieved source files with this exact excerpt: {len(sources)}\n"
                     + '\n'.join(sources) + '\n' + text)
    return '\n\n'.join(parts)
