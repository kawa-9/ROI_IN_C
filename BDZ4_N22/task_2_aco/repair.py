"""Запуск: python -m task_2_aco.repair. Предметы в упаковках нумеруются с единицы."""
from pathlib import Path
import csv
import json
from time import perf_counter

import numpy as np
from task_1_model.model import capacity, n, pack, weights

METHODS = ('ACO', 'Переносы', 'Переносы и обмены')


def ant_packings(rng):
    """Базовый ACO: 16 муравьёв, rho=0.2, alpha=beta=1."""
    tau = np.ones((n, n))
    eta = np.array(weights) / capacity
    while True:
        paths = np.empty((16, n), dtype=int)
        paths[:, 0] = rng.integers(n, size=16)
        available = np.ones((16, n), dtype=bool)
        for k in range(1, n):
            last = paths[:, k-1]
            available[np.arange(16), last] = False
            cumulative = np.cumsum(tau[last] * eta * available, axis=1)
            draw = rng.random(16) * cumulative[:, -1]
            paths[:, k] = (cumulative <= draw[:, None]).sum(axis=1)
        costs = []
        for path in paths:
            bins = pack(path)
            costs.append(len(bins))
            yield bins
        tau *= 0.8
        for path, cost in zip(paths, costs):
            tau[path[:-1], path[1:]] += 1 / cost


def loads_of(bins):
    return [sum(weights[i-1] for i in group) for group in bins]


def overload(load):
    return max(0, load-capacity)


def improve(bins, swaps, deadline, stats, record):
    loads = loads_of(bins)
    for removed in sorted(range(len(bins)), key=loads.__getitem__):
        if perf_counter() >= deadline:
            break
        groups = [g.copy() for j,g in enumerate(bins) if j != removed]
        load = loads[:removed] + loads[removed+1:]
        for item in sorted(bins[removed], key=lambda i: weights[i-1], reverse=True):
            dest = min(range(len(load)), key=load.__getitem__)
            groups[dest].append(item)
            load[dest] += weights[item-1]
        energy = sum(map(overload,load))
        record(energy)
        while energy and perf_counter() < deadline:
            gain, action = 0, None
            for src, a in enumerate(load):
                if a <= capacity:
                    continue
                for item in groups[src]:
                    if perf_counter() >= deadline:
                        return None
                    w = weights[item-1]
                    for dest, b in enumerate(load):
                        if dest == src:
                            continue
                        before = overload(a) + overload(b)
                        delta = before-overload(a-w)-overload(b+w)
                        stats['moves'] += 1
                        if delta > gain:
                            gain, action = delta, (src,dest,item,None,w)
                        if swaps:
                            for other in groups[dest]:
                                change = w-weights[other-1]
                                delta = before-overload(a-change)-overload(b+change)
                                stats['swaps'] += 1
                                if delta > gain:
                                    gain, action = delta, (src,dest,item,other,change)
            if action is None:
                break
            src,dest,item,other,change = action
            groups[src].remove(item)
            groups[dest].append(item)
            if other is not None:
                groups[dest].remove(other)
                groups[src].append(other)
            load[src] -= change
            load[dest] += change
            energy -= gain
            assert energy == sum(map(overload,load))
            record(energy)
        if energy == 0:
            return [g for g in groups if g]
    return None


def experiment(seconds=1.5):
    rows, trace, packings = [], [], {}
    lower = (sum(weights)+capacity-1)//capacity
    for seed in range(1,7):
        for method in METHODS:
            stats = dict(moves=0,swaps=0)
            start = perf_counter()
            deadline = start+seconds
            best_e = None
            def record(energy):
                nonlocal best_e
                if best_e is None or energy < best_e:
                    best_e = energy
                    trace.append(dict(method=method,seed=seed,checks=sum(stats.values()),E=energy))
            best = None
            count = 0
            ants = ant_packings(np.random.default_rng(seed))
            while perf_counter() < deadline:
                bins = next(ants)
                count += 1
                if best is None or len(bins)<len(best):
                    best = bins
                if len(best)==lower:
                    break
                if method != 'ACO' and len(bins)==lower+1:
                    candidate = improve(bins,method==METHODS[2],deadline,stats,record)
                    if candidate is not None:
                        best = candidate
                        break
            elapsed = perf_counter()-start
            assert sorted(i for group in best for i in group)==list(range(1,n+1))
            assert max(loads_of(best))<=capacity
            rows.append(dict(method=method,seed=seed,K=len(best),E=best_e,ants=count,
                             **stats,seconds=round(elapsed,4)))
            packings[f'{method}-{seed}'] = best
    return rows,trace,packings


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    rows, trace, packings = experiment()
    for name,data in [('repair_runs',rows),('repair_trace',trace)]:
        with (root/f'{name}.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    (root/'repair_packings.json').write_text(json.dumps(packings,ensure_ascii=False))
