"""GL-ACO: Grouping & Lookahead. Феромон симметричен и относится к совместной упаковке."""
import time
import numpy as np
from task_1_model.model import n, capacity, weights
from task_1_model.quality import fitness, loads_of_packing, validate

W = np.asarray(weights)
LIM_LOW, LIM_HIGH = .05, 3.0
BETA = 18.0

def construct(tau, rng, lookahead):
    remaining = np.ones(n, dtype=bool)
    bins = []
    while remaining.any():
        # Начинаем с самого крупного оставшегося предмета.
        first = int(np.argmax(np.where(remaining, W, -1)))
        group = [first]
        remaining[first] = False
        rest = capacity - W[first]
        while True:
            choices = np.flatnonzero(remaining & (W <= rest))
            if not len(choices):
                break
            slack = rest - W[choices]
            delta = slack.copy()
            if lookahead:
                # Наилучший остаток после ещё одного ДРУГОГО предмета.
                others = np.flatnonzero(remaining)
                fits = (W[others][None, :] <= slack[:, None]) & (choices[:, None] != others[None, :])
                extra = np.max(np.where(fits, W[others][None, :], 0), axis=1)
                delta = slack - extra
            pheromone = tau[np.ix_(group, choices)].mean(axis=0)
            score = pheromone * np.exp(-BETA*(delta + .15*slack)/capacity)
            j = int(rng.choice(choices, p=score/score.sum()))
            group.append(j)
            remaining[j] = False
            rest -= W[j]
        bins.append([i+1 for i in group])
    return bins

def run_gl(method, size, parameter, seed, steps=25, observer=None):
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    tau = np.ones((n, n))
    best, best_score = None, np.inf
    stale, history = 0, []
    for t in range(steps):
        population = [construct(tau, rng, method == 'GL-ACO') for _ in range(size)]
        values = np.array([fitness(p) for p in population])
        winner = population[int(np.argmin(values))]
        if min(values) < best_score - 1e-12:
            best, best_score = winner, float(min(values))
            stale = 0
        else:
            stale += 1
        # Один лидер поколения; сильнее подкрепляем плотные группы.
        tau *= 1-parameter
        for b, load in zip(winner, loads_of_packing(winner)):
            ids = np.asarray(b)-1
            tau[np.ix_(ids, ids)] += parameter * LIM_HIGH * (load/capacity)**2
        np.clip(tau, LIM_LOW, LIM_HIGH, out=tau)
        # Частичное забывание истории после 5 поколений без прогресса.
        restart = int(stale > 0 and stale % 5 == 0 and t < steps-1)
        if restart:
            tau[:] = (tau + 1)/2
        np.fill_diagonal(tau, 1)
        history.append((len(best), [len(p) for p in population]))
        if observer is not None:
            observer(population, {'stale': stale, 'restart': restart,
                                  'tau_std': float(tau[np.triu_indices(n,1)].std())})
    validate(best)
    return history, [], time.perf_counter()-start, best

if __name__ == '__main__':
    for method in ('Pair-ACO', 'GL-ACO'):
        _, _, sec, best = run_gl(method, 16, .2, 1)
        print(method, len(best), fitness(best), sec)
