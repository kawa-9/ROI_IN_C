"""python -m task_5_report.solve — 96 экспериментов ACO и PSO."""
from pathlib import Path
import csv
import json
from task_2_aco.aco import run_aco
from task_3_pso.pso import run_pso

ROOT = Path(__file__).resolve().parent / 'results'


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
                    run = run_aco if method.startswith('ACO') else run_pso
                    h,s,sec,bins = run(method,size,parameter,seed)
                    for t,(v,candidates) in enumerate(h):
                        writer.writerow([method,size,parameter,seed,t+1,size*(t+1),v,sec,s[t] if s else '',json.dumps(candidates)])
                    if size==16 and parameter==base and (method not in solutions or len(bins)<len(solutions[method])):
                        solutions[method]=bins
    (ROOT/'packings.json').write_text(json.dumps(solutions,indent=2))
