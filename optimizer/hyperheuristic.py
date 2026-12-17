"""Adaptive allocation of offspring to optimiser LLMs / operators (a selection hyper-heuristic).

Credit assignment is discounted UCB (the scheduler family used for strategy selection in LLM-driven
evolutionary design, e.g. TIDE 2026), chosen over plain probability matching because the best
mutation LLM changes as the population improves:
  * every child's reward is its relative fitness improvement over its parent(s)
  * each generation, old evidence is discounted by `gamma`, so recent winners dominate
  * offspring slots go one by one to the arm with the highest  mean + c * sqrt(ln N / n)  where the
    counts include the slots already handed out this generation (so one arm cannot take everything
    unless it is clearly ahead), and every arm keeps a floor of `p_min` of the slots
  * after a generation with no improvement, exploration `c` is raised and the least-used arms get
    a bonus, so the search switches to the other LLMs; it decays back after an improvement
"""

import math
import random


class AdaptiveAllocator:
    def __init__(self, arms: list[str], p_min: float = 0.1, c: float = 0.08, gamma: float = 0.85, seed: int = 0):
        self.arms = list(arms)
        self.p_min = min(p_min, 1 / len(arms))
        self.c0 = self.c = c
        self.gamma = gamma
        self.reward_sum = {a: 0.0 for a in arms}
        self.count = {a: 0.0 for a in arms}
        self.uses = {a: 0 for a in arms}
        self.wins = {a: 0 for a in arms}
        self.bonus = {a: 0.0 for a in arms}
        self.rng = random.Random(seed)
        self._virtual = {a: 0 for a in arms}

    def _ucb(self, arm: str) -> float:
        n = self.count[arm] + self._virtual[arm]
        if n <= 0:
            return float("inf")  # try every arm at least once
        total = sum(self.count.values()) + sum(self._virtual.values())
        mean = self.reward_sum[arm] / max(self.count[arm], 1e-9) if self.count[arm] > 0 else 0.0
        return mean + self.c * math.sqrt(math.log(total + 1) / n) + self.bonus[arm]

    def choose(self) -> str:
        best = max(self.arms, key=lambda a: (self._ucb(a), self.rng.random()))
        self._virtual[best] += 1
        return best

    def allocate(self, slots: int) -> list[str]:
        floor = math.floor(self.p_min * slots)
        plan = [a for a in self.arms for _ in range(floor)][:slots]
        for a in plan:
            self._virtual[a] += 1
        while len(plan) < slots:
            plan.append(self.choose())
        self.rng.shuffle(plan)
        return plan

    def record(self, arm: str, reward: float) -> None:
        self.uses[arm] += 1
        self.reward_sum[arm] += reward
        self.count[arm] += 1
        if reward > 0:
            self.wins[arm] += 1

    def end_generation(self, improved: bool) -> None:
        for a in self.arms:
            self.reward_sum[a] *= self.gamma
            self.count[a] *= self.gamma
            self._virtual[a] = 0
            self.bonus[a] = 0.0
        if improved:
            self.c = max(self.c0, self.c * 0.7)
        else:  # stagnation: explore more, and favour the arms used least so far
            self.c = min(self.c0 * 4, self.c * 1.5)
            least = min(self.uses.values())
            for a in self.arms:
                if self.uses[a] == least:
                    self.bonus[a] = self.c

    def best_arm(self) -> str:
        """Arm with the highest mean (discounted) reward so far; ties broken by fewest uses."""
        return max(self.arms, key=lambda a: (self.reward_sum[a] / self.count[a] if self.count[a] else 0.0, -self.uses[a]))

    def probabilities(self) -> dict[str, float]:
        """Share of slots each arm would get next generation (for reporting)."""
        saved = dict(self._virtual)
        plan = self.allocate(100)
        self._virtual = saved
        return {a: plan.count(a) / 100 for a in self.arms}

    def report(self) -> dict:
        probs = self.probabilities()
        return {a: {"p": round(probs[a], 3),
                    "mean_reward": round(self.reward_sum[a] / self.count[a], 4) if self.count[a] else None,
                    "uses": self.uses[a], "wins": self.wins[a]} for a in self.arms}
