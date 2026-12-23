import time
import numpy as np
from task_1_model.model import n, capacity, weights, relative, pack


def run_aco(method, size, parameter, seed, steps=25, observer=None):
    rng = np.random.default_rng(seed)
    best = None
    history = []
    start = time.perf_counter()
    tau = np.ones((n,n))
    for t in range(steps):
        paths = np.empty((size,n),dtype=int)
        paths[:,0] = rng.integers(n,size=size)
        ids = np.arange(size)
        available = np.ones((size,n),dtype=bool)
        for k in range(1,n):
            last = paths[:,k-1]
            available[ids,last] = False
            beta = 1 if method=='ACO' else 1+4*(n-1-k)/(n-2)
            score = tau[last] * relative**beta * available
            cumulative = np.cumsum(score,axis=1)
            draw = rng.random(size)*cumulative[:,-1]
            paths[:,k] = (cumulative<=draw[:,None]).sum(axis=1)
        values = []
        population = []
        for path in paths:
            bins = pack(path)
            values.append(len(bins))
            population.append(bins)
            if best is None or len(bins)<len(best):
                best = bins
        if observer is not None:
            observer(population, {})
        history.append((len(best), values))
        tau *= 1-parameter
        for path, cost in zip(paths,values):
            tau[path[:-1],path[1:]] += 1/cost
    elapsed = time.perf_counter()-start
    assert sorted(i for b in best for i in b)==list(range(1,n+1))
    assert all(sum(weights[i-1] for i in b)<=capacity for b in best)
    return history, [], elapsed, best


if __name__ == '__main__':
    for method in ('ACO','ACO+'):
        history, _, seconds, bins = run_aco(method,16,0.2,1)
        print(method, 'K =',len(bins))
