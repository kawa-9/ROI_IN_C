"""Pattern-ACO: муравей выбирает готовые допустимые группы, а не отдельные предметы."""
import time
from itertools import combinations
from functools import lru_cache
import numpy as np
from task_1_model.model import n, capacity, weights
from task_1_model.quality import fitness, loads_of_packing, validate
from task_2_aco.gl_aco import LIM_LOW, LIM_HIGH

W = np.asarray(weights)

@lru_cache(maxsize=1)
def pattern_library():
    """Группы 2–5 предметов, остаток 0–12. Перебор половин; эталон не используется."""
    pairs = np.array(list(combinations(range(n),2)), dtype=np.int16)
    triples = np.array(list(combinations(range(n),3)), dtype=np.int16)
    pair_w = W[pairs].sum(axis=1)
    triple_w = W[triples].sum(axis=1)
    perm = np.argsort(pair_w)
    pairs, pair_w = pairs[perm], pair_w[perm]
    patterns = [tuple(row) for row in pairs[(pair_w>=capacity-12)&(pair_w<=capacity)]]
    patterns += [tuple(row) for row in triples[(triple_w>=capacity-12)&(triple_w<=capacity)]]
    for half, sums in ((pairs,pair_w),(triples,triple_w)):
        feasible = np.flatnonzero(sums < capacity)
        lo = np.searchsorted(pair_w, capacity-12-sums[feasible])
        hi = np.searchsorted(pair_w, capacity-sums[feasible], side='right')
        for k,a,b in zip(feasible,lo,hi):
            if a==b: continue
            # Каноническое разбиение: первые 2/3 индекса, затем последние 2.
            for tail in pairs[a:b]:
                if half[k,-1] < tail[0]:
                    patterns.append(tuple(half[k])+tuple(tail))
    arr = np.full((len(patterns),5),n,dtype=np.int16)
    for k,p in enumerate(patterns):
        arr[k,:len(p)] = p
    values = np.append(W,0)
    slack = capacity-values[arr].sum(axis=1)
    by_item = [np.flatnonzero((arr==i).any(axis=1)) for i in range(n)]
    return arr, slack, by_item

def pattern_construct(tau, rng, library, scores):
    arr, slack, by_item = library
    available = np.ones(n+1,dtype=bool)
    bins = []
    while available[:n].any():
        first = int(np.argmax(np.where(available[:n],W,-1)))
        options = by_item[first]
        options = options[available[arr[options]].all(axis=1)]
        if len(options):
            # Случайный выбор целого шаблона.
            prob = scores[options]
            k = rng.choice(options,p=prob/prob.sum())
            group = arr[k][arr[k]<n].tolist()
            available[group] = False
        else:
            group = [first]
            available[first] = False
            rest = capacity-W[first]
            while True:
                options = np.flatnonzero(available[:n] & (W<=rest))
                if not len(options): break
                score = tau[np.ix_(group,options)].mean(axis=0)*np.exp(-8*(rest-W[options])/capacity)
                j = int(rng.choice(options,p=score/score.sum()))
                group.append(j)
                available[j] = False
                rest -= W[j]
        bins.append([i+1 for i in group])
    return bins

def run_pattern(method,size,parameter,seed,steps=25,observer=None):
    rng = np.random.default_rng(seed)
    start=time.perf_counter()
    library=pattern_library()
    arr,slack,_=library
    tau=np.ones((n,n))
    best,best_score=None,np.inf
    history=[];stale=0
    for t in range(steps):
        extended=np.pad(tau,((0,1),(0,1)),constant_values=0)
        pair_total=np.zeros(len(arr))
        pair_count=np.zeros(len(arr))
        for a,b in combinations(range(5),2):
            valid=(arr[:,a]<n)&(arr[:,b]<n)
            pair_total+=extended[arr[:,a],arr[:,b]]*valid
            pair_count+=valid
        scores=(pair_total/pair_count)*np.exp(-slack/5)
        population=[pattern_construct(tau,rng,library,scores) for _ in range(size)]
        values=np.array([fitness(p) for p in population])
        winner=population[int(np.argmin(values))]
        if min(values)<best_score-1e-12:
            best,best_score=winner,float(min(values));stale=0
        else: stale+=1
        tau *= 1-parameter
        for b,load in zip(winner,loads_of_packing(winner)):
            ix=np.asarray(b)-1
            tau[np.ix_(ix,ix)]+=parameter*LIM_HIGH*(load/capacity)**2
        np.clip(tau,LIM_LOW,LIM_HIGH,out=tau)
        restart=int(stale>0 and stale%5==0 and t<steps-1)
        if restart: tau[:]=(tau+1)/2
        np.fill_diagonal(tau,1)
        history.append((len(best),[len(p) for p in population]))
        if observer: observer(population,{'stale':stale,'restart':restart,
                                          'tau_std':float(tau[np.triu_indices(n,1)].std())})
    validate(best)
    return history,[],time.perf_counter()-start,best

if __name__=='__main__':
    print('Patterns:',len(pattern_library()[0]))
    for seed in range(1,4):
        _,_,sec,b=run_pattern('Pattern-ACO',16,.2,seed)
        print(seed,len(b),fitness(b),sec)
