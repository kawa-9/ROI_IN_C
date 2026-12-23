"""График лучшей перегрузки для каждой пары (метод, seed)."""
import matplotlib.pyplot as plt
import pandas as pd


def plot_repair(rows,trace):
    fig,axes = plt.subplots(1,2,figsize=(10,3.8),layout='constrained',sharey=True)
    for ax,method in zip(axes,['Переносы','Переносы и обмены']):
        for seed,curve in trace[trace['method']==method].groupby('seed'):
            run = rows[(rows['method']==method)&(rows.seed==seed)].iloc[0]
            x = [*curve.checks, run.moves+run.swaps]
            y = [*curve.E, curve.E.iloc[-1]]
            ax.step(x,y,where='post',label=f'{seed}',alpha=.85)
        ax.axhline(0,color='black',linestyle=':',lw=1)
        ax.set(xscale='symlog',yscale='symlog',title=method,xlabel='Проверено действий')
        ax.grid(alpha=.22)
        ax.legend(title='Seed',ncol=3,fontsize=8)
    axes[0].set_ylabel('Лучшая перегрузка E, ед.')
    return fig
