"""Write the final recommendation only after a complete, gated comparison."""
import json
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/submission_deadline_20261013'


def read(name):
    return json.loads((OUT / name).read_text(encoding='utf-8'))


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out.resolve()
    report = read('report.json')
    decision = report.get('decision')
    if decision not in {'candidate_proxy_pass', 'retain_v57_validation_not_won', 'retain_v57_holdout_not_won'}:
        raise SystemExit('Evaluation is unfinished; no recommendation written.')
    candidate = decision == 'candidate_proxy_pass'
    paired = None
    if candidate:
        paired = read('pair_audit.json')
        candidate = paired['calibration_passed'] and all(
            split in paired['splits'] and paired['splits'][split]['summary']['win'] >
            paired['splits'][split]['summary']['loss'] for split in ('val', 'holdout'))
        if not candidate:
            decision = 'retain_v57_paired_audit_not_won'
    preflight = read('candidate_preflight.json' if candidate else 'v57_preflight.json')
    assert preflight['passed'], 'Selected package failed preflight'
    smoke = read('retrieval_smoke.json')
    assert smoke['passed'], 'Retrieval smoke test failed'
    diff = read('package_diff.json')
    assert diff['same_file_set'] and diff['changed_members'] == ['system_prompt.txt']
    recommendation = dict(artifact=preflight['zip'], sha256=preflight['sha256'],
                          decision=decision, uploaded=False, zip_bytes=preflight['zip_bytes'])
    (OUT / 'recommendation.json').write_text(json.dumps(recommendation, indent=2), encoding='utf-8')
    lines = ['# Submission decision — 13 October 2026', '',
             f"Recommended ZIP: `{Path(preflight['zip']).name}`", '',
             ('The prompt-only candidate passed the prespecified local validation and holdout gates.' if candidate else
              'Keep the previously scored V57 package: the prompt-only candidate did not pass the prespecified local gate.'),
             '', '| Split | Questions | V57 mean credit | Candidate mean credit | Candidate wins / losses |',
             '|---|---:|---:|---:|---:|']
    for split, data in report['results'].items():
        lines.append(f"| {split} | {data['n']} | {data['mean_score']['baseline']:.3f} | "
                     f"{data['mean_score']['candidate']:.3f} | {data['wins']} / {data['losses']} |")
    if paired:
        lines += ['', 'The paired audit grades both answers together in both presentation orders. '
                  'Only wins or losses agreed by both orders count as stable. The candidate must have more '
                  'stable wins than losses on both validation and holdout.']
        for split, data in paired['splits'].items():
            s = data['summary']
            lines.append(f"- {split}: {s['win']} stable wins, {s['loss']} stable losses, {s['tie']} ties, {s['unstable']} order-sensitive comparisons.")
    lines += ['', 'Scores are local reference-based grades (0, 0.5 or 1), not competition accuracy. '
              'The generator and grader use the same quantized 32B model. The 12-question sets are '
              'deterministic domain-balanced subsets of the existing validation/holdout partitions. '
              'Public and synthetic questions are included; source independence across different dataset families '
              'has not been established. No hidden competition evaluation was run.', '',
              '## Package verification', '',
              f"- ZIP: {preflight['zip_bytes']:,} bytes; uncompressed: {preflight['checks']['uncompressed_bytes']:,} bytes.",
              '- CRC, Python syntax, root entry point, local model weights, byte equality to the extracted folder, and SQLite quick check passed.',
              '- CPU retrieval smoke test passed on a real SimCLR PDF, including table extraction, embedding and cross-encoder reranking.',
              '- The candidate changes only system_prompt.txt: code, database and model files are byte-identical to V57.',
              '- The local evaluation chat template matches the packaged tokenizer; generation uses a 2,048-token limit.',
              '- Full end-to-end inference in the competition environment and its one-hour runtime have not been remeasured.', '',
              f"SHA-256: `{preflight['sha256']}`", '',
              'The revised named-paper matcher remains a separate working change and is not part of this prompt-only package. '
              'Its component controls do not establish an answer-quality gain.', '',
              '## Local experiment speed fix', '',
              'Answer generation and grading now run in separate bounded phases. Server logs showed repeated 12,288/8,192-token '
              'runner reloads when these calls were interleaved. A regression test verifies every answer finishes before grading starts. '
              'The startup helper now defaults to the measured q8_0 KV cache configuration. No new speed percentage is claimed.', '',
              'No submission was uploaded.']
    (OUT / 'DECISION.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(recommendation, indent=2))


if __name__ == '__main__':
    main()
