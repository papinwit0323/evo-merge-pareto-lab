"""Pure-NumPy NSGA-II multi-objective optimizer + entropy-guided subset selector for Evo-L2S."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class EvaluatedIndividual:
    genome: np.ndarray  # float64 [G] in [0, 1]
    accuracy: float  # maximize
    mean_tokens: float  # minimize
    generation: int = 0

    @property
    def objectives_max(self) -> tuple[float, float]:
        """Objectives formatted for simultaneous maximization: ``(accuracy, -mean_tokens)``."""
        return (self.accuracy, -self.mean_tokens)


def dominates(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return (a[0] >= b[0] and a[1] >= b[1]) and (a[0] > b[0] or a[1] > b[1])


def fast_non_dominated_sort(objectives_max: Sequence[tuple[float, float]]) -> list[list[int]]:
    """Return Pareto fronts ``[front_0, front_1, ...]`` of indices (all objectives maximized)."""
    n = len(objectives_max)
    if n == 0:
        return []
    dom_sets: list[list[int]] = [[] for _ in range(n)]
    dom_counts = [0] * n
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objectives_max[p], objectives_max[q]):
                dom_sets[p].append(q)
            elif dominates(objectives_max[q], objectives_max[p]):
                dom_counts[p] += 1
        if dom_counts[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in dom_sets[p]:
                dom_counts[q] -= 1
                if dom_counts[q] == 0:
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)
    return fronts


def crowding_distance(objectives_max: Sequence[tuple[float, float]], front: Sequence[int]) -> dict[int, float]:
    """Compute NSGA-II crowding distance for indices inside one Pareto front."""
    if not front:
        return {}
    if len(front) <= 2:
        return {idx: float("inf") for idx in front}
    dist = {idx: 0.0 for idx in front}
    for m in (0, 1):
        ordered = sorted(front, key=lambda idx: objectives_max[idx][m])
        dist[ordered[0]] = float("inf")
        dist[ordered[-1]] = float("inf")
        f_min = objectives_max[ordered[0]][m]
        f_max = objectives_max[ordered[-1]][m]
        span = f_max - f_min
        if span <= 1e-12:
            continue
        for pos in range(1, len(ordered) - 1):
            if math.isinf(dist[ordered[pos]]):
                continue
            dist[ordered[pos]] += (objectives_max[ordered[pos + 1]][m] - objectives_max[ordered[pos - 1]][m]) / span
    return dist


def select_next_generation(
    population: Sequence[EvaluatedIndividual],
    pop_size: int,
) -> list[EvaluatedIndividual]:
    """Elitist NSGA-II environmental selection keeping ``pop_size`` individuals."""
    if len(population) <= pop_size:
        return list(population)
    objs = [ind.objectives_max for ind in population]
    fronts = fast_non_dominated_sort(objs)
    chosen: list[EvaluatedIndividual] = []
    for front in fronts:
        if len(chosen) + len(front) <= pop_size:
            chosen.extend(population[i] for i in front)
        else:
            cd = crowding_distance(objs, front)
            ranked = sorted(front, key=lambda i: cd[i], reverse=True)
            need = pop_size - len(chosen)
            chosen.extend(population[i] for i in ranked[:need])
            break
    return chosen


def tournament_select(
    population: Sequence[EvaluatedIndividual],
    rng: np.random.Generator,
) -> EvaluatedIndividual:
    objs = [ind.objectives_max for ind in population]
    fronts = fast_non_dominated_sort(objs)
    rank: dict[int, int] = {}
    crowd: dict[int, float] = {}
    for r, front in enumerate(fronts):
        cd = crowding_distance(objs, front)
        for idx in front:
            rank[idx] = r
            crowd[idx] = cd[idx]
    a, b = int(rng.integers(0, len(population))), int(rng.integers(0, len(population)))
    if rank[a] < rank[b]:
        return population[a]
    if rank[b] < rank[a]:
        return population[b]
    return population[a] if crowd[a] >= crowd[b] else population[b]


def sbx_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    rng: np.random.Generator,
    *,
    prob: float = 0.85,
    eta: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulated Binary Crossover clipped safely to ``[0, 1]``."""
    c1 = p1.astype(np.float64, copy=True)
    c2 = p2.astype(np.float64, copy=True)
    if rng.random() > prob:
        return c1, c2
    for i in range(len(c1)):
        if rng.random() <= 0.5 and abs(c1[i] - c2[i]) > 1e-12:
            u = float(rng.random())
            beta = (2.0 * u) ** (1.0 / (eta + 1.0)) if u <= 0.5 else (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0))
            v1 = 0.5 * ((1.0 + beta) * c1[i] + (1.0 - beta) * c2[i])
            v2 = 0.5 * ((1.0 - beta) * c1[i] + (1.0 + beta) * c2[i])
            c1[i] = min(1.0, max(0.0, v1))
            c2[i] = min(1.0, max(0.0, v2))
    return c1, c2


def polynomial_mutation(
    genome: np.ndarray,
    rng: np.random.Generator,
    *,
    prob: float = 0.25,
    eta: float = 20.0,
) -> np.ndarray:
    out = genome.astype(np.float64, copy=True)
    for i in range(len(out)):
        if rng.random() <= prob:
            u = float(rng.random())
            delta = (2.0 * u) ** (1.0 / (eta + 1.0)) - 1.0 if u < 0.5 else 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta + 1.0))
            out[i] = min(1.0, max(0.0, out[i] + delta * 0.25))
    return out


def compute_hypervolume_2d(
    objectives_max: Sequence[tuple[float, float]],
    *,
    ref_point: tuple[float, float] = (0.0, -768.0),
) -> float:
    """Exact 2D Pareto hypervolume above ``ref_point = (min_acc, -max_tokens)``."""
    valid = [
        (float(a), float(t))
        for a, t in objectives_max
        if a > ref_point[0] and t > ref_point[1]
    ]
    if not valid:
        return 0.0
    fronts = fast_non_dominated_sort(valid)
    nd = sorted([valid[i] for i in fronts[0]], key=lambda p: p[0])
    hv = 0.0
    prev_acc = ref_point[0]
    for acc, neg_tok in nd:
        # In non-dominated order ascending by acc, neg_tok is non-increasing
        width = max(0.0, acc - prev_acc)
        height = max(0.0, neg_tok - ref_point[1])
        hv += width * height
        prev_acc = acc
    return round(float(hv), 4)


def select_entropy_subset(
    entropies: Sequence[float],
    subset_size: int,
    *,
    seed: int = 42,
) -> list[int]:
    """Select an informative stratified subset weighted toward upper-entropy calibration items.

    Splits calibration items into 4 entropy quartiles and allocates more slots to
    uncertain high-entropy questions (40% Q4, 30% Q3, 20% Q2, 10% Q1) so fitness
    evaluations separate strong vs weak merges efficiently (inspired by Evo-L2S).
    """
    n = len(entropies)
    if subset_size <= 0 or n == 0:
        return []
    if subset_size >= n:
        return list(range(n))

    order = np.argsort(np.asarray(entropies, dtype=np.float64), kind="stable")
    quartiles = np.array_split(order, 4)  # [Q1 low, Q2, Q3, Q4 high]
    weights = [0.10, 0.20, 0.30, 0.40]
    quotas = [int(round(subset_size * w)) for w in weights]
    quotas[3] += subset_size - sum(quotas)

    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    remaining_pool: list[int] = []
    for q_arr, quota in zip(quartiles, quotas):
        q_list = [int(x) for x in q_arr.tolist()]
        take = min(max(0, quota), len(q_list))
        if take > 0:
            picked = rng.choice(q_list, size=take, replace=False).tolist()
            picked_set = set(picked)
            chosen.extend(int(x) for x in picked)
            remaining_pool.extend(x for x in q_list if x not in picked_set)
        else:
            remaining_pool.extend(q_list)

    if len(chosen) < subset_size and remaining_pool:
        extra = rng.choice(remaining_pool, size=min(subset_size - len(chosen), len(remaining_pool)), replace=False).tolist()
        chosen.extend(int(x) for x in extra)
    return sorted(chosen[:subset_size])


def pick_pareto_representatives(
    population: Sequence[EvaluatedIndividual],
    *,
    max_tokens_scale: float = 768.0,
) -> dict[str, EvaluatedIndividual]:
    """Select ``evo_best_acc``, ``evo_balanced``, and ``evo_shortest`` from Pareto front 0."""
    if not population:
        raise ValueError("population must be non-empty.")
    objs = [ind.objectives_max for ind in population]
    front0 = [population[i] for i in fast_non_dominated_sort(objs)[0]]
    best_acc = max(front0, key=lambda x: (x.accuracy, -x.mean_tokens))
    shortest = min(front0, key=lambda x: (x.mean_tokens, -x.accuracy))
    balanced = max(front0, key=lambda x: x.accuracy - 0.35 * (x.mean_tokens / max(max_tokens_scale, 1.0)))
    return {
        "evo_best_acc": best_acc,
        "evo_balanced": balanced,
        "evo_shortest": shortest,
    }
