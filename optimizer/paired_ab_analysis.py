"""Paired uncertainty analysis for the local lean prompt/context-order judge report."""

import argparse
import json
import math
import random
from pathlib import Path


PAIRS = (
    ("v52_baseline_edges", "v53_evidence_edges", "prompt_change_edges"),
    ("v52_baseline_source", "v53_evidence_source", "prompt_change_source"),
    ("v52_baseline_edges", "v52_baseline_source", "order_change_baseline"),
    ("v53_evidence_edges", "v53_evidence_source", "order_change_evidence_prompt"),
)


def wilson_interval(correct: int, total: int) -> tuple[float, float]:
    if not total:
        return (float("nan"), float("nan"))
    z = 1.959963984540054
    p = correct / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return center - half, center + half


def exact_mcnemar(gains: int, losses: int) -> float:
    discordant = gains + losses
    if not discordant:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(gains, losses) + 1)) / (2 ** discordant)
    return min(1.0, 2 * tail)


def analyze_pair(report: dict, first: str, second: str, label: str, seed: int, draws: int) -> dict:
    a_rows = {str(row["id"]): row for row in report[first]["rows"]}
    b_rows = {str(row["id"]): row for row in report[second]["rows"]}
    ids = [qid for qid in a_rows if qid in b_rows]
    if not ids:
        raise ValueError(f"No shared question IDs for {first} and {second}")
    a = [bool(a_rows[qid]["correct"]) for qid in ids]
    b = [bool(b_rows[qid]["correct"]) for qid in ids]
    gains = sum(not x and y for x, y in zip(a, b))
    losses = sum(x and not y for x, y in zip(a, b))
    diffs = [int(y) - int(x) for x, y in zip(a, b)]
    rng = random.Random(seed)
    bootstrap = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(draws))
    lo = bootstrap[int(0.025 * draws)]
    hi = bootstrap[min(draws - 1, int(0.975 * draws))]
    a_correct, b_correct = sum(a), sum(b)
    return {
        "comparison": label,
        "first": first,
        "second": second,
        "n_paired": len(ids),
        "first_correct": a_correct,
        "first_accuracy": a_correct / len(ids),
        "first_wilson_95": list(wilson_interval(a_correct, len(ids))),
        "second_correct": b_correct,
        "second_accuracy": b_correct / len(ids),
        "second_wilson_95": list(wilson_interval(b_correct, len(ids))),
        "second_only_correct": gains,
        "first_only_correct": losses,
        "paired_difference": (b_correct - a_correct) / len(ids),
        "paired_bootstrap_95": [lo, hi],
        "exact_mcnemar_p": exact_mcnemar(gains, losses),
        "question_ids": ids,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path, help="Path to e2e_report.json")
    parser.add_argument("--out", type=Path, help="Optional JSON output path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--draws", type=int, default=20000)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    results = [analyze_pair(report, *pair, seed=args.seed, draws=args.draws) for pair in PAIRS
               if pair[0] in report and pair[1] in report]
    payload = {"source_report": str(args.report), "results": results}
    rendered = json.dumps(payload, indent=2)
    if args.out:
        args.out.write_text(rendered + "\n", encoding="utf-8")
    for row in results:
        print(
            f"{row['comparison']}: n={row['n_paired']}, "
            f"{row['first_correct']}/{row['n_paired']} -> "
            f"{row['second_correct']}/{row['n_paired']}, "
            f"delta={100 * row['paired_difference']:+.1f}pp, "
            f"wins/losses={row['second_only_correct']}/{row['first_only_correct']}, "
            f"exact McNemar p={row['exact_mcnemar_p']:.4f}, "
            f"paired bootstrap 95%=[{100 * row['paired_bootstrap_95'][0]:+.1f}pp, "
            f"{100 * row['paired_bootstrap_95'][1]:+.1f}pp]"
        )


if __name__ == "__main__":
    main()
