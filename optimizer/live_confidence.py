"""Confidence of live leaderboard scores (210 questions).

1. Wilson 95% interval of each live score.
2. Paired comparison of two builds on the same 210 questions: with D questions answered differently (discordant),
   an exact two-sided sign test needs the net difference shown here before it is evidence (p < 0.05).
3. Selection: the best of N uploads that are truly equal is biased upward; simulated expected maximum.

    python optimizer/live_confidence.py
"""
import math
import random

N = 210
LIVE = {  # build: correct of 210 (score = correct / 210)
    "v62": 120, "v73": 127, "v91": 113, "v106": 137, "v114": 143, "v124": 112,
    "v135": 146, "v142": 132, "v156": 146, "v169": 126, "v171": 146,
}


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def sign_p(gains, losses):
    d = gains + losses
    k = min(gains, losses)
    tail = sum(math.comb(d, i) for i in range(k + 1)) / 2 ** d
    return min(1.0, 2 * tail)


def min_net(d):
    """Smallest net difference (gains - losses) with two-sided sign-test p < 0.05 among d discordant questions."""
    for g in range(d // 2 + 1, d + 1):
        if sign_p(g, d - g) < 0.05:
            return 2 * g - d
    return None


def main():
    print("build  score  95% CI (Wilson)")
    for b, k in LIVE.items():
        lo, hi = wilson(k, N)
        print(f"{b:6s} {100 * k / N:5.2f}  [{lo:5.2f}, {hi:5.2f}]  half-width {(hi - lo) / 2:.2f}")
    print("\npaired: discordant D -> net questions needed (points)")
    for d in (3, 5, 6, 8, 10, 15, 20, 25, 30, 40):
        m = min_net(d)
        print(f"D={d:3d}: {'never' if m is None else f'{m} ({100 * m / N:.2f} pts)'}")
    # expected noise-only discordance: dev measured ~1 flip per 8 changed contexts
    print("\nnoise-only discordance 0.12 x changed questions: 50 -> 6, 105 -> 13, 210 -> 25")
    rnd = random.Random(0)
    p = 137 / N  # regression level of builds one change away from the best
    for n_up in (5, 10, 20, 30):
        mx = [max(sum(rnd.random() < p for _ in range(N)) for _ in range(n_up)) for _ in range(2000)]
        print(f"best of {n_up:2d} equal builds (true 137/210): expected max {sum(mx) / len(mx):.1f}/210")
    print("note: uploads are correlated (they share most answers), so the independent-build maximum is an upper bound")


if __name__ == "__main__":
    main()
