from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import json
import numpy as np
from matplotlib.ticker import MaxNLocator
ROOT = Path(__file__).resolve().parent
(ROOT / 'graphs').mkdir(exist_ok=True)
ACO = ROOT.parent / "task_2_aco"
d=pd.read_csv(ROOT / 'results' / 'runs.csv')
palette = {'ACO':'#00796b','ACO+':'#b25600','PSO':'#3363a0','PSO+':'#854998'}
candidate_values = d.candidate_K.map(json.loads)
d['share24'] = [np.mean(np.asarray(v)==24) for v in candidate_values]
base = d[(d['size']==16)&d.parameter.isin([.2,.7])]
end = d[d.iteration==25]
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False})
def save_chart(fig,name):
    fig.savefig(ROOT / 'graphs' / f'{name}.png',dpi=165)
    plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(10,6.6),layout='constrained',sharey=True)
for ax,(method,color) in zip(axes.flat,palette.items()):
    sample=base[base.method==method]
    vals=np.stack(sample.candidate_K.map(json.loads)).reshape(6,25,16)
    assert sample.seed.tolist()==np.repeat(range(1,7),25).tolist()
    # Sequential budget within each evaluated population, in candidate index order.
    best_by_eval=np.minimum.accumulate(vals.reshape(6,400),axis=1).mean(axis=0)
    it=np.arange(1,26)
    vals_by_generation=vals.transpose(1,0,2).reshape(25,-1)
    lo,hi=np.percentile(vals_by_generation,[10,90],axis=1,method='nearest')
    ax.fill_between(it,lo,hi,color=color,alpha=.16,step='mid',label='10–90 % решений')
    ax.plot(it,vals_by_generation.mean(axis=1),color=color,marker='o',ms=2.8,label='Среднее K')
    ax.step(np.arange(1,401)/16,best_by_eval,where='post',color='#202b35',lw=1.5,ls='--',label='Лучшее K, ср. по запускам')
    ax.set(title=method,xlim=(0,25.3),xlabel='Итерация',ylabel='Контейнеры, K',xticks=[1,5,10,15,20,25])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis='y',alpha=.2)
    top=ax.secondary_xaxis('top',functions=(lambda t:t*16,lambda e:e/16))
    top.set_xticks([16,80,160,240,320,400]);top.set_xlabel('Вычисления функции',fontsize=8)
    ax.title.set_fontweight('bold')
    ax.legend(loc='upper right',fontsize=7)
save_chart(fig,'dynamics')

fig,(ax,right)=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
default=d[d.parameter.isin([.2,.7])]
def quality_cells(ax,data,columns,labels):
    matrix=np.array([[data[(data.method==m)&(data[columns]==c)].share24.mean()
                      for c in labels] for m in data.method.unique()])
    ax.imshow(matrix,cmap='Blues',vmin=0,vmax=1,aspect='auto')
    ax.set_yticks(range(len(matrix)),data.method.unique())
    ax.set_xticks(range(len(labels)),labels)
    for i,row in enumerate(matrix):
        for j,value in enumerate(row):
            ax.text(j,i,f'{value:.0%}',ha='center',va='center',color='white' if value>.55 else '#102438')
quality_cells(ax,default,'size',[8,16,32])
ax.set(title='Упаковки в 24 контейнера',xlabel='Размер группы')
for m in ['PSO','PSO+']:
    g=base[base.method==m].groupby('iteration').spread
    right.plot(g.mean(),color=palette[m],label=m,lw=2)
    right.fill_between(g.mean().index,g.min(),g.max(),color=palette[m],alpha=.12)
right.set(title='Разброс позиций частиц',xlabel='Итерация',ylabel='Среднее отклонение координат')
right.legend();right.grid(alpha=.2)
save_chart(fig,'params')

fig,axes=plt.subplots(1,2,figsize=(10,2.7),layout='constrained')
for ax,prefix,caption in zip(axes,['ACO','PSO'],['Испарение ρ','Инерция ω']):
    sample=d[(d['size']==16)&d.method.str.startswith(prefix)]
    quality_cells(ax,sample,'parameter',sorted(sample.parameter.unique()))
    ax.set(title='Доля решений с K = 24',xlabel=caption)
save_chart(fig,'tuning')
from task_5_report.repair_chart import plot_repair

local_runs = pd.read_csv(ACO / 'repair_runs.csv')
local_trace = pd.read_csv(ACO / 'repair_trace.csv')
save_chart(plot_repair(local_runs, local_trace), 'repair')
