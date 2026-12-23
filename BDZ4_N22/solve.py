"""python solve.py (Python 3, numpy). Write CSV observations and best packings."""
from pathlib import Path
import csv
import json
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
n, capacity, *weights = map(int, (ROOT/'Waescher_TEST0014.txt').read_text().split())
assert len(weights) == n
relative = np.array(weights) / capacity
steps = 25

def pack(order):
    bins, space = [], []
    for item in order:
        item = int(item)
        for j, left in enumerate(space):
            if weights[item] <= left:
                break
        else:
            j = len(bins)
            bins.append([])
            space.append(capacity)
        bins[j].append(item + 1)
        space[j] -= weights[item]
    return bins

def run(method, size, parameter, seed):
    rng = np.random.default_rng(seed)
    best = None
    history = []
    spread = []
    start = time.perf_counter()
    if method.startswith('ACO'):
        tau = np.ones((n,n))
    else:
        pos = rng.random((size,n))
        vel = rng.uniform(-0.1,0.1,(size,n))
        personal = pos.copy()
        costs = np.full(size,n+1)
    for t in range(steps):
        if method.startswith('ACO'):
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
        else:
            paths = np.argsort(-pos,axis=1,kind='stable')
            spread.append(float(pos.std(axis=0).mean()))
        values = []
        for i,path in enumerate(paths):
            bins = pack(path)
            values.append(len(bins))
            if best is None or len(bins)<len(best):
                best = bins
                if method.startswith('PSO'):
                    global_pos = pos[i].copy()
        values = np.array(values)
        history.append((len(best), values.tolist()))
        if method.startswith('ACO'):
            tau *= 1-parameter
            for path, cost in zip(paths,values):
                tau[path[:-1],path[1:]] += 1/cost
        else:
            improved = values<costs
            personal[improved] = pos[improved]
            costs = np.minimum(costs,values)
            if t == steps - 1:
                break
            c1 = c2 = 1.5
            if method == 'PSO+':
                # 25 evaluated populations give 24 actual moves, indexed 0..23.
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

if __name__=='__main__':
    solutions = {}
    with (ROOT/'runs.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['method','size','parameter','seed','iteration','evaluations','gbest','seconds_per_run','spread','candidate_K'])
        for method in ('ACO','ACO+','PSO','PSO+'):
            base = .2 if method.startswith('ACO') else .7
            other = .5 if method.startswith('ACO') else .4
            for size,parameter in [(8,base),(16,base),(32,base),(16,other)]:
                for seed in range(1,7):
                    h,s,sec,bins = run(method,size,parameter,seed)
                    for t,(v,candidates) in enumerate(h):
                        writer.writerow([method,size,parameter,seed,t+1,size*(t+1),v,sec,s[t] if s else '',json.dumps(candidates)])
                    if size==16 and parameter==base and (method not in solutions or len(bins)<len(solutions[method])):
                        solutions[method]=bins
    (ROOT/'packings.json').write_text(json.dumps(solutions,indent=2))
