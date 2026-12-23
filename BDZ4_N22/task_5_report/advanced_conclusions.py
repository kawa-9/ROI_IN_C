"""Итоговые числа и проверка лучших упаковок."""
import json
from pathlib import Path
import numpy as np
from task_5_report.advanced_charts import main_data, summary
from task_1_model.quality import fitness, loads_of_packing, validate

def explain_results(data, champions, pattern, pattern_meta):
    base = main_data(data)
    table=summary(data)
    final=base[base.iteration==25].pivot(index='seed',columns='method',values='best_F')
    print(table.round(5).to_string())
    print('\nЛучшие F по seed:')
    print(final.round(6).to_string())
    print('\nBCL-PSO vs PSO: лучших F по парным seed:',int((final['BCL-PSO']<final['PSO']).sum()),'/ 6')
    print('BCL-PSO vs PSO-F: лучших F:',int((final['BCL-PSO']<final['PSO-F']-1e-12).sum()),'/ 6')
    print('Замены образцов BCL-PSO:',int(base[base.method=='BCL-PSO'].donors.sum()))
    print('Pattern-ACO:',pattern_meta['patterns'],'шаблонов; CPU подготовки',round(pattern_meta['preparation_cpu_s'],3),'с')
    p=pattern[pattern.iteration==25]
    print('Pattern-ACO: K min/max',p.best_K.min(),p.best_K.max(),'среднее F',round(p.best_F.mean(),6),
          'K24 %',round(100*pattern.share24.mean(),2),'CPU',round(p.cpu_seconds.mean(),3))
    print('\nПроверка лучших упаковок (данные, независимо от эталона):')
    for method, bins in {**champions,'Pattern-ACO':pattern_meta['bins']}.items():
        validate(bins)
        loads=loads_of_packing(bins)
        q=np.mean((loads/10000)**2)
        print(f'{method}: K={len(bins)}, ΣL={loads.sum()}, ΣR={10000*len(bins)-loads.sum()}, Q={q:.8f}, F={fitness(bins):.8f}')
    bins=champions['BCL-PSO']
    loads=loads_of_packing(bins)
    print('\nBCL-PSO: нагрузки контейнеров',loads.tolist())
    print('ΣL² =',int((loads**2).sum()),'; Q = ΣL² /',len(bins)*10000**2)
