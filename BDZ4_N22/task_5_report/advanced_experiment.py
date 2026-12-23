"""Эксперимент: равный бюджет полных упаковок; запуск из BDZ4_N22."""
from pathlib import Path
import concurrent.futures
import json
import time
import numpy as np
import pandas as pd
from task_1_model.quality import fitness, validate
from task_2_aco.aco import run_aco
from task_2_aco.gl_aco import run_gl
from task_2_aco.pattern_aco import run_pattern, pattern_library
from task_3_pso.pso import run_pso
from task_3_pso.bcl_pso import run_bcl

METHODS = {'ACO':run_aco, 'ACO+':run_aco, 'Pair-ACO':run_gl, 'GL-ACO':run_gl,
           'PSO':run_pso, 'PSO+':run_pso, 'PSO-F':run_bcl, 'BCL-PSO':run_bcl}
ACO_METHODS = ('ACO','ACO+','Pair-ACO','GL-ACO')
ROOT = Path(__file__).resolve().parent

def configs(method):
    base, other = (.2,.5) if method in ACO_METHODS else (.7,.4)
    return [(8,base),(16,base),(32,base),(16,other)]

def one_run(args):
    method, size, parameter, seed = args
    records, champion, best_f = [], None, np.inf
    def observe(population, extra):
        nonlocal champion, best_f
        for b in population:
            validate(b)
        fs = np.array([fitness(b) for b in population])
        ks = np.array([len(b) for b in population])
        j = int(np.argmin(fs))
        if fs[j] < best_f:
            best_f = float(fs[j])
            champion = population[j]
        records.append(dict(method=method,size=size,parameter=parameter,seed=seed,
             iteration=len(records)+1,evaluations=(len(records)+1)*size,
             best_K=len(champion),best_F=best_f,mean_K=float(ks.mean()),
             mean_F=float(fs.mean()),share24=float((ks==24).mean()),share23=float((ks==23).mean()),
             **extra))
    start = time.process_time()
    _, spread, _, best = (run_pattern if method == 'Pattern-ACO' else METHODS[method])(method,size,parameter,seed,steps=25,observer=observe)
    cpu = time.process_time()-start
    for ix,r in enumerate(records):
        r['cpu_seconds']=cpu
        if spread:
            r['spread']=spread[ix]
    assert len(best)==len(champion)
    return records, champion

def experiments(workers=1):
    tasks = [(m,s,p,r) for m in METHODS for s,p in configs(m) for r in range(1,7)]
    if workers == 1:
        results = list(map(one_run,tasks))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(one_run,tasks))
    rows, champions = [], {}
    for records, champion in results:
        rows.extend(records)
        r=records[0]
        if (r['size'],r['parameter']) == configs(r['method'])[1]:
            key=r['method']
            if key not in champions or fitness(champion)<fitness(champions[key]):
                champions[key]=champion
    return pd.DataFrame(rows), champions

def pattern_experiment():
    start=time.process_time()
    amount=len(pattern_library()[0])
    preparation=time.process_time()-start
    results=[one_run(('Pattern-ACO',16,.2,seed)) for seed in range(1,7)]
    rows=[row for run,_ in results for row in run]
    return pd.DataFrame(rows), min((p for _,p in results),key=fitness), amount, preparation

if __name__ == '__main__':
    data, champions = experiments(4)
    (ROOT/'results').mkdir(exist_ok=True)
    data.to_csv(ROOT/'results/advanced_runs.csv',index=False)
    (ROOT/'results/advanced_packings.json').write_text(json.dumps(champions,indent=2))
    print(data.shape)
    pattern, champion, amount, preparation = pattern_experiment()
    pattern.to_csv(ROOT/'results/pattern_runs.csv',index=False)
    (ROOT/'results/pattern_packing.json').write_text(json.dumps({'bins':champion,'patterns':amount,'preparation_cpu_s':preparation},indent=2))
