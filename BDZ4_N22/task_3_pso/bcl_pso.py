"""PSO-F и BCL-PSO: дополнительный критерий и обучение по контейнерам."""
import time
import numpy as np
from task_1_model.model import n, pack
from task_1_model.quality import fitness, item_fill, validate

def run_bcl(method, size, parameter, seed, steps=25, observer=None):
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    pos = rng.random((size, n))
    vel = rng.uniform(-.1, .1, (size, n))
    personal = pos.copy()
    personal_cost = np.full(size, np.inf)
    personal_fill = np.zeros((size, n))
    best_cost, best = np.inf, None
    stale = 0
    history, spread = [], []
    for t in range(steps):
        population = [pack(path) for path in np.argsort(-pos, axis=1, kind='stable')]
        costs = np.array([fitness(b) for b in population])
        fills = np.array([item_fill(b) for b in population])
        spread.append(float(pos.std(axis=0).mean()))
        improved = costs < personal_cost - 1e-12
        personal[improved] = pos[improved]
        personal_cost[improved] = costs[improved]
        personal_fill[improved] = fills[improved]
        j = int(np.argmin(costs))
        if costs[j] < best_cost - 1e-12:
            best_cost, best = costs[j], population[j]
            global_pos = pos[j].copy()
            stale = 0
        else:
            stale += 1
        target = np.broadcast_to(global_pos, pos.shape).copy()
        donors = 0
        active = method == 'BCL-PSO' and stale >= 5 and t < steps-1
        if active:
            for a, bins in enumerate(population):
                # Слабые контейнеры текущей, а не исторической упаковки.
                weak = sorted(bins, key=lambda b: fills[a, b[0]-1])[:2]
                for d in (i-1 for b in weak for i in b):
                    eligible = np.flatnonzero((personal_fill[:, d] > fills[a, d]+1e-12)
                                              & (np.arange(size) != a))
                    if len(eligible):
                        top = eligible[np.argsort(-personal_fill[eligible, d], kind='stable')[:3]]
                        donor = rng.choice(top)
                        target[a, d] = personal[donor, d]
                        donors += 1
        history.append((len(best), [len(b) for b in population]))
        if observer is not None:
            observer(population, {'spread': spread[-1], 'stale': stale,
                                  'active': int(active), 'donors': donors})
        if t < steps-1:
            vel = (parameter*vel + 1.5*rng.random(pos.shape)*(personal-pos)
                   + 1.5*rng.random(pos.shape)*(target-pos))
            pos = np.clip(pos+vel, 0, 1)
    validate(best)
    return history, spread, time.perf_counter()-start, best

if __name__ == '__main__':
    for method in ('PSO-F', 'BCL-PSO'):
        _, _, sec, best = run_bcl(method, 16, .7, 1)
        print(method, len(best), fitness(best), sec)
