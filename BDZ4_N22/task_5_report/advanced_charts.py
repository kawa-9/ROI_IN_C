"""Графики нового исследования; читают advanced_runs.csv."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ORDER = ['ACO','ACO+','Pair-ACO','GL-ACO','PSO','PSO+','PSO-F','BCL-PSO']
GROUPS = [ORDER[:4],ORDER[4:]]
COLORS = dict(zip(ORDER,['#3d677e','#9a7951','#ba5794','#07936e','#426bb1','#ac7b2c','#7e65b3','#e05247']))

def main_data(data):
    return data[(data['size']==16)&(((data.method.isin(GROUPS[0]))&(data.parameter==.2))|
                                  ((data.method.isin(GROUPS[1]))&(data.parameter==.7)))]

def summary(data):
    base = main_data(data)
    last = base[base.iteration==25].groupby('method')
    table = last.agg(K_min=('best_K','min'), K_mean=('best_K','mean'),
                     K_max=('best_K','max'), F_mean=('best_F','mean'),
                     F_std=('best_F','std'), CPU_s=('cpu_seconds','mean'))
    table['K23_runs'] = last.best_K.apply(lambda x: (x==23).sum())
    table['share24_pct'] = 100*base.groupby('method').share24.mean()
    table['mean_K_candidates'] = base.groupby('method').mean_K.mean()
    return table.reindex(ORDER)

def graphs(data):
    base=main_data(data)
    fig, axes=plt.subplots(2,2,figsize=(10,6.6),layout='constrained')
    for row, methods in enumerate(GROUPS):
        for method in methods:
            s=base[base.method==method].groupby('iteration')
            x=s.best_F.mean().index
            y=s.best_F.mean()
            axes[row,0].plot(x,y,label=method,color=COLORS[method],lw=2)
            axes[row,1].plot(x*16,y,label=method,color=COLORS[method],lw=2)
        for ax,xlabel in zip(axes[row],['Поколение','Полные оценки упаковок']):
            ax.set(xlabel=xlabel,ylabel='Среднее лучшее F');ax.grid(alpha=.22);ax.legend(fontsize=8)
    fig.suptitle('Общий критерий F: динамика при равном бюджете')
    yield 'advanced_dynamics',fig

    fig, axes=plt.subplots(2,2,figsize=(10,6.5),layout='constrained')
    final=data[data.iteration==25]
    for row,methods in enumerate(GROUPS):
        baseparam=.2 if row==0 else .7
        other=.5 if row==0 else .4
        for method in methods:
            sub=final[final.method==method]
            a=sub[sub.parameter==baseparam].groupby('size').best_F.agg(['mean','std'])
            axes[row,0].errorbar(a.index,a['mean'],yerr=a['std'],marker='o',capsize=3,label=method,color=COLORS[method])
            b=sub[sub['size']==16].groupby('parameter').best_F.agg(['mean','std'])
            axes[row,1].errorbar(b.index,b['mean'],yerr=b['std'],marker='o',capsize=3,label=method,color=COLORS[method])
        axes[row,0].set(xlabel='Агенты (25 поколений)',xticks=[8,16,32],ylabel='Лучшее F ± SD')
        axes[row,1].set(xlabel='ρ' if row==0 else 'ω',xticks=sorted([baseparam,other]),ylabel='Лучшее F ± SD')
        for ax in axes[row]:
            ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Чувствительность и устойчивость (6 seed)')
    yield 'advanced_params',fig

    fig, axes=plt.subplots(2,2,figsize=(10,6.6),layout='constrained')
    table=summary(data)
    for row, methods in enumerate(GROUPS):
        for j,method in enumerate(methods):
            s=base[base.method==method].groupby('iteration').best_K.mean()
            axes[row,0].plot(s.index,s.values,label=method,color=COLORS[method],marker=['o','s','^','D'][j],markevery=(j,8),lw=1,ms=4)
        axes[row,0].set(xlabel='Поколение (16 × t оценок)',ylabel='Среднее gbest K',yticks=[23,24,25,26])
        axes[row,0].set_ylim(min(22.8, axes[row,0].get_ylim()[0]),max(25.2,axes[row,0].get_ylim()[1]))
        axes[row,0].axhline(23,color='gray',linestyle=':',lw=1)
        axes[row,0].grid(alpha=.2);axes[row,0].legend(fontsize=7)
        values=table.loc[methods,'share24_pct']
        axes[row,1].barh(methods,values,color=[COLORS[m] for m in methods])
        axes[row,1].set_xlim(0,110);axes[row,1].set_xlabel('Кандидаты с K=24, %')
        for j,v in enumerate(values): axes[row,1].text(v+1,j,f'{v:.1f}%',va='center',fontsize=8)
    fig.suptitle('Основная цель K и доля упаковок K=24')
    yield 'advanced_quality',fig

    fig, axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for method in GROUPS[1]:
        s=base[base.method==method].groupby('iteration').spread.mean()
        axes[0].plot(s.index,s,label=method,color=COLORS[method])
    axes[0].set(xlabel='Поколение',ylabel='Среднее SD координат');axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    s=base[base.method=='BCL-PSO'].groupby('iteration').donors.mean()
    axes[1].bar(s.index,s,color=COLORS['BCL-PSO'])
    axes[1].set(xlabel='Поколение',ylabel='Среднее число замен образца')
    fig.suptitle('Динамика роя и включение коллективного обучения')
    yield 'advanced_learning',fig

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    data=pd.read_csv(root/'results/advanced_runs.csv')
    for name,fig in graphs(data):
        fig.savefig(root/'graphs'/f'{name}.png',dpi=145)
        plt.close(fig)
    print(summary(data).round(5).to_string())
