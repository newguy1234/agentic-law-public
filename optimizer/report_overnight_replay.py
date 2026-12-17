"""Render the saved three-way diagnostic; deliberately no automatic accuracy score."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'results/overnight_v58_20261012'
NEW = ROOT / 'results/olmo32b_overnight_replay_20261013'
GROUND = ROOT / 'results/olmo32b_overnight_replay_20261013_grounding'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    old = {a['id']: a for a in read(OLD / 'answers/answers_v57.json')['results']}
    new = {a['id']: a for a in read(NEW / 'answers.json')}
    ground = {a['id']: a for a in read(GROUND / 'answers.json')}
    if set(new) != set(ground) or len(new) != 8:
        raise RuntimeError('Both eight-question replays must finish before reporting')
    lines = ['# Overnight model comparison — 13 October 2026', '',
             'Frozen V57 contexts and the same eight inspected development questions. '
             'Historical 7B versus local 32B changes model, hardware, and batch settings. '
             '32B baseline versus grounding changes only the system instruction. '
             'Generation-only timings include cache and warmup effects. No independent accuracy score.', '',
             '| Question | Historical 7B seconds | 32B baseline seconds | 32B grounding seconds |',
             '|---|---:|---:|---:|']
    for qid, answer in new.items():
        lines.append(f"| {qid} | {old[qid]['seconds']:.2f} | {answer['seconds']:.2f} | {ground[qid]['seconds']:.2f} |")
    totals = [sum(group[qid]['seconds'] for qid in new) for group in (old, new, ground)]
    lines.extend([f'| Total | {totals[0]:.2f} | {totals[1]:.2f} | {totals[2]:.2f} |', '',
                  f'Historical/local baseline elapsed-time ratio: {totals[0]/totals[1]:.2f}x. '
                  'This does not isolate a hardware or model-size effect.', '',
                  '## Answers for manual review', ''])
    for qid in new:
        question = read(OLD / 'contexts_r2' / (qid + '.json'))['question']
        lines.extend([f'### {qid}', '', question['question'], '', '**Reference (review only)**', '', question['reference'], ''])
        for label, group in [('Historical 7B', old), ('32B baseline', new), ('32B grounding', ground)]:
            lines.extend([f'**{label}**', '', group[qid]['answer'], ''])
    (NEW / 'COMPARISON.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(dict(historical_seconds=totals[0], baseline_seconds=totals[1], grounding_seconds=totals[2],
                          ratio=totals[0]/totals[1]), indent=2))


if __name__ == '__main__':
    main()
