import time
import numpy as np
from task_1_model.model import n, capacity, weights, pack


def run_pso(method, size, parameter, seed, steps=25, observer=None):
    rng = np.random.default_rng(seed)
    best = None
    history = []
    spread = []
    start = time.perf_counter()
    pos = rng.random((size,n))
    vel = rng.uniform(-0.1,0.1,(size,n))
    personal = pos.copy()
    costs = np.full(size,n+1)
    for t in range(steps):
        paths = np.argsort(-pos,axis=1,kind='stable')
        spread.append(float(pos.std(axis=0).mean()))
        values = []
        population = []
        for i,path in enumerate(paths):
            bins = pack(path)
            values.append(len(bins))
            population.append(bins)
            if best is None or len(bins)<len(best):
                best = bins
                global_pos = pos[i].copy()
        values = np.array(values)
        if observer is not None:
            observer(population, {})
        history.append((len(best), values.tolist()))
        improved = values<costs
        personal[improved] = pos[improved]
        costs = np.minimum(costs,values)
        if t == steps - 1:
            break
        c1 = c2 = 1.5
        if method == 'PSO+':
            fraction = t / (steps - 2)
            c1 = 2.5 - 2 * fraction
            c2 = 0.5 + 2 * fraction
        vel = (parameter*vel + c1*rng.random(pos.shape)*(personal-pos)
               + c2*rng.random(pos.shape)*(global_pos-pos))
        pos = np.clip(pos+vel,0,1)
    elapsed = time.perf_counter()-start
    assert sorted(i for b in best for i in b)==list(range(1,n+1))
    assert all(sum(weights[i-1] for i in b)<=capacity for b in best)
    return history,spread,elapsed,best


if __name__ == '__main__':
    for method in ('PSO','PSO+'):
        history, spread, seconds, bins = run_pso(method,16,0.7,1)
        print(method, 'K =',len(bins))
