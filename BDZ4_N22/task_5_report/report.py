from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import collections,re,json
from task_1_model.model import weights,capacity
ROOT = Path(__file__).resolve().parent
(ROOT / 'graphs').mkdir(exist_ok=True)
MODEL = ROOT.parent / "task_1_model"
ACO = ROOT.parent / "task_2_aco"
d=pd.read_csv(ROOT / 'results' / 'runs.csv')
base=d[(d['size']==16)&d.parameter.isin([.2,.7])]
end=d[d.iteration==25]
methods=list(d.method.unique())
def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+str(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in r)+'</tr>' for r in rows)+'</tbody></table>'
import numpy as np
from matplotlib.ticker import PercentFormatter, MaxNLocator

palette = {'ACO':'#00796b','ACO+':'#b25600','PSO':'#3363a0','PSO+':'#854998'}
candidate_values = d.candidate_K.map(json.loads)
d['share24'] = [np.mean(np.asarray(v)==24) for v in candidate_values]
base = d[(d['size']==16)&d.parameter.isin([.2,.7])]
end = d[d.iteration==25]
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False})
def save_chart(fig,name):
    for suffix in ['png','svg']:
        fig.savefig(ROOT / 'graphs' / f'{name}.{suffix}',dpi=165)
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
types=sorted(set(weights),reverse=True)
ids=collections.defaultdict(list)
for i,w in enumerate(weights,1):ids[w].append(i)
exact=[]
for count,items in re.findall(r'^(\d+) x \[(.+?)\]',(MODEL / 'reference.txt').read_text(),re.M):
    for _ in range(int(count)):exact.append([ids[types[int(j)-1]].pop(0) for j in re.findall(r'i=(\d+)',items)])
loads=[sum(weights[i-1] for i in b) for b in exact]
assert len(exact)==23 and max(loads)<=10000 and sorted(sum(exact,[]))==list(range(1,97)) and sum(loads)==229971
(MODEL / 'optimal.json').write_text(json.dumps(exact,indent=2))
def pages(*pages):
    return ''.join('<section>'+p+'</section>' for p in pages)
p1="""<small>Роевой интеллект и эволюционные вычисления · БДЗ-4</small><h1>Упаковка 96 предметов<br>в одинаковые контейнеры</h1><p><b>N = 22.</b> Номер строки равен ((22 − 1) mod 12) + 1 = 9 + 1 = 10. Диапазон 21–30 задаёт два метода — ACO и PSO.</p><h2>1.1. Задача и исходные данные</h2><p>В экземпляре BPPLIB Waescher_TEST0014.txt первая строка задаёт число предметов n = 96, вторая — вместимость C = 10 000. Далее идут размеры wᵢ отдельных предметов. Размеры лежат между 64 и 4 990. Каждый предмет неделим, предметы одинакового размера имеют разные номера.</p><h2>1.2. Математическая постановка</h2><p>Возьмём 96 потенциальных контейнеров. Даже если класть по одному предмету в каждый, их хватит. Для i, j = 1, …, 96 введём бинарные переменные xᵢⱼ (предмет i лежит в контейнере j) и yⱼ (контейнер j используется). В обозначениях слайда 66 лекции 4, yⱼ = maxᵢ xᵢⱼ. В линейной модели ниже минимум автоматически исключает открытые пустые контейнеры. Всего 96² + 96 = 9 312 бинарных переменных.</p><div class="eq">Минимизировать F = ∑ⱼ yⱼ<br>∑ⱼ xᵢⱼ = 1 &nbsp; для каждого i<br>∑ᵢ wᵢ xᵢⱼ ≤ 10 000 yⱼ &nbsp; для каждого j</div><p>Первое ограничение назначает каждый предмет ровно один раз. Второе проверяет вместимость и запрещает назначать предметы в закрытый контейнер.</p><h2>Нижняя граница и точный результат</h2><p>Суммарный размер равен 229 971. В 22 контейнера помещается только 220 000. Следовательно, нужно как минимум ⌈229 971 / 10 000⌉ = 23 контейнера. На последней странице приведена проверенная упаковка в 23 контейнера из BPPLIB. Вместе с нижней границей она доказывает оптимальность.</p><p><b>Результат эксперимента.</b> Все четыре реализации получили 24 контейнера. Отклонение от оптимума равно (24 − 23) / 23 × 100 % ≈ 4,35 %.</p>"""
p2="""<small>Методы · построение допустимого решения</small><h2>2.1. Состояние, действия и поле феромона</h2><p>Муравей строит перестановку номеров предметов. Его состояние — построенный префикс, последний предмет i и множество U ещё не выбранных номеров. Первым равновероятно выбирается любой из 96 предметов. Следующее действие — добавить j ∈ U в конец префикса и удалить его из U.</p><p>Матрица феромона τ имеет размер 96 × 96. Элемент τᵢⱼ оценивает переход от предмета i к j. Изначально все значения равны 1. Привлекательность ηⱼ = wⱼ / C. При α = 1 вероятность выбора равна</p><div class="eq">P(i → j) = τᵢⱼ ηⱼ<sup>β</sup> / ∑<sub>ℓ ∈ U</sub> τᵢℓ ηℓ<sup>β</sup>.</div><p><b>Декодирование First Fit.</b> Обрабатываем предметы по порядку перестановки. Для очередного предмета просматриваем контейнеры с первого и кладём его в первый, где хватает места. Если такого нет, открываем новый. Итоговая стоимость K — число открытых контейнеров. Все 96 предметов размещаются ровно один раз.</p><div class="eq">τᵢⱼ ← (1 − ρ)τᵢⱼ + ∑<sub>a: муравей a прошёл i → j</sub> 1/Kₐ.</div><p><b>2.2. Модификация ACO+.</b> В исходном методе β = 1. В модификации на переходе k = 1, …, 95 берём β(k) = 1 + 4(95 − k)/94. На первом переходе β = 5, на последнем β = 1. В начале крупные предметы получают больший приоритет, а к концу построения влияние размера ослабевает.</p><p>Адаптация слайдов 31–33 лекции 3: вершина — отдельный предмет; список посещённых номеров J пополняется после каждого выбора, U — его дополнение. Стоимость перестановки задаёт First Fit. Обратный переход от последнего предмета к первому отсутствует. Выбор η и закона β(k) относится к данному решению BPP.</p>"""
pso="""<small>Метод роя частиц · лекция 4, слайды 7–12, 21, 66–69</small><h2>3.1. Представление решения и движение роя</h2><p>Позиция частицы — 96 ключей zᵢ ∈ [0,1]. Сортировка номеров по убыванию приоритетов даёт перестановку, а First Fit превращает её в упаковку. При равных ключах первым идёт предмет с меньшим номером. Целевая функция — K. Ограничения выполняются декодером.</p><div class="eq">v ← ωv + c₁ r₁ ⊙ (p − z) + c₂ r₂ ⊙ (g − z)<br>z ← clip(z + v, 0, 1).</div><p>p — лучшая позиция частицы, g — лучшая позиция роя. Компоненты случайных векторов r₁ и r₂ независимы и равномерны на [0,1). Умножение покоординатное. Лучшие позиции обновляются при строгом улучшении. Начальные ключи равномерны на [0,1), скорости — на [−0,1; 0,1).</p><p>Классический вариант использует c₁ = c₂ = 1,5. Коэффициенты задаются до запуска; r₁ и r₂ генерируются заново для каждой частицы и координаты. В коде np.argsort(-pos, axis=1, kind='stable') ставит наибольший приоритет первым.</p><h2>3.2. Модификация PSO+ (TVAC)</h2><p>По слайду 21 меняем вклад личного и коллективного опыта по линейному расписанию. Для 25 оценённых поколений совершаются 24 перехода. Нумеруем их t = 0, …, 23.</p><div class="eq">u = t / 23; &nbsp; c₁(t) = 2,5 − 2u; &nbsp; c₂(t) = 0,5 + 2u.</div><p>На первом переходе c₁ = 2,5 и c₂ = 0,5; на последнем c₁ = 0,5 и c₂ = 2,5. Так в ходе поиска усиливается притяжение к лучшей позиции роя. Обе версии используют одни и те же начальные позиции и скорости для соответствующего seed, одинаковый First Fit и одно правило оценки K.</p><h2>Пример декодирования</h2><p>Возьмём предметы № 1, 3 и 6 исходного файла: размеры 4 990, 4 919 и 4 640. Если приоритеты равны 0,2; 0,9; 0,5, порядок будет 3, 6, 1. После первых двух предметов загрузка равна 9 559, остаток 441. Предмет № 1 открывает второй контейнер. Для этой учебной тройки K = 2.</p><p>Лекция 5 (слайд 55) также описывает перестановку и среднюю плотность. При полной упаковке плотность равна 229 971 / (10 000 K), поэтому при одинаковом K она одинакова. По таблице БДЗ для N = 22 операторы GA не требуются.</p>"""
summary=[]
for m,g in base.groupby('method'):
    s=g[g.iteration==25]
    summary.append([m,' / '.join(map(str,s.gbest)),f'{s.gbest.mean():.1f}',f'{s.gbest.std():.1f}',f'{s.seconds_per_run.mean():.4f}'])
p3="""<small>Эксперимент · качество и вычислительные затраты</small><h2>5.1–5.5. Сравнение качества, устойчивости, времени и сходимости</h2><p>Для каждого метода проверены четыре конфигурации. В каждой выполнены шесть запусков с seed от 1 до 6. Каждый запуск включает 25 оценённых поколений, первое — инициализация. Один кандидат требует одного вычисления K. Основной режим — 16 агентов, ρ = 0,2 для ACO и ω = 0,7 для PSO. Бюджет на запуск равен 16 × 25 = 400 вычислений.</p>"""+table(['Метод','K по шести запускам','Среднее','Выб. σ','Время, с¹'],summary)+"""<p>¹ Среднее время одного запуска в данной реализации Python/NumPy. Оно включает построение, декодирование и обновление состояния. При одинаковом бюджете PSO работал быстрее: ACO выполняет 95 последовательных вероятностных выборов на одну перестановку.</p><p>gbest(t) — наименьшее K среди всех кандидатов, оценённых к концу поколения t. В основном режиме каждый метод во всех шести запусках получил 24 уже в первом поколении. На следующей странице методы показаны отдельно. Общая нижняя шкала обозначает номер поколения, верхняя — накопленный бюджет при 16 агентах.</p>"""
plots="""<h2>Как менялись решения внутри поколений</h2><img src="graphs/dynamics.svg"><p>Цветная кривая — среднее K по 96 упаковкам поколения (16 агентов × 6 запусков). Полоса охватывает значения от 10-го до 90-го процентиля. Пунктир — среднее по шести запускам лучшее K с начала поиска, пересчитанное после каждой оценки в порядке номеров агентов. Чем ниже K, тем лучше. Точный минимум равен 23.</p>"""
p3 += """<img src="graphs/params.svg"><p>При 8, 16 и 32 агентах бюджеты составили соответственно 200, 400 и 800 вычислений. Конечный минимум равен 24 во всех конфигурациях. Слева в каждой ячейке указана доля всех оценённых кандидатов с K = 24 за 25 поколений и шесть запусков. Справа показан средний по 96 координатам разброс позиций частиц (стандартное отклонение по рою), усреднённый по запускам; полоса показывает минимум и максимум по шести запускам. При 16 частицах и ω = 0,7 начальный разброс равен 0,278 для обеих версий. К концу он составил 0,185 для PSO и 0,134 для TVAC. В этих запусках позиции TVAC сильнее сблизились при том же K.</p>"""
rows=[]
for m,g in end.groupby('method'):
    for (s,p),a in g.groupby(['size','parameter']):
        rows.append([m,s,p,f'{a.gbest.min()}–{a.gbest.max()}',f'{a.seconds_per_run.mean():.4f}'])
p4="""<small>Эксперимент · параметры и выводы</small><h2>2.3–2.5 и 3.3–3.5. Исследование параметров</h2>"""+table(['Метод','Агентов','ρ или ω','Мин.–макс. K','Среднее время, с'],rows)+"""<img src="graphs/tuning.svg"><p>При 16 агентах увеличение испарения с 0,2 до 0,5 и снижение инерции с 0,7 до 0,4 дали тот же конечный результат во всех повторах. В ячейках показано, как часто кандидаты достигали K = 24 при каждом значении параметра (все 25 поколений, шесть запусков). Более тёмная ячейка означает более высокую долю.</p><p><b>5.6. Вывод.</b> Изменение β у ACO и расписание TVAC у PSO дали то же итоговое число контейнеров, что и их базовые версии. По конечному качеству и устойчивости все версии равны. Из проверенных размеров группы наиболее экономичны 8 агентов. Для достижения оптимума при K = 23 суммарный остаток всех контейнеров должен быть всего 29 единиц; при K = 24 он равен 10 029. Функция K присваивает одинаковую оценку всем упаковкам в 24 контейнера независимо от распределения свободного места.</p>"""
p5="""<small>Проверка точного результата · BPPLIB</small><h2>Оптимальная упаковка в 23 контейнера</h2><p>Номера предметов начинаются с 1 и соответствуют порядку строк с весами в исходном файле. Эталон VPS из BPPLIB задаёт типы размеров. Одинаковым экземплярам каждого типа назначены разные исходные номера.</p>"""+table(['Контейнер','Номера предметов','Загрузка','Остаток'],[[i,', '.join(map(str,b)),load,10000-load] for i,(b,load) in enumerate(zip(exact,loads),1)])+"""<p>Проверка: номера 1–96 встречаются по одному разу, загрузка каждого контейнера ≤ 10 000, сумма остатков равна 23 × 10 000 − 229 971 = 29.</p><p>Исходные данные и эталон: <a href="https://github.com/mdelorme2/BPPLIB/tree/main/Instances">BPPLIB, Instances</a>, архивы Benchmarks/3_Wäscher.rar и Solutions/Results_VPS.rar, таблица Solutions/Solutions.xlsx (лист Wäscher). В приложенном проекте packings.json содержит найденные эвристиками упаковки, optimal.json — эталон.</p>"""
from task_5_report.repair_chart import plot_repair
local_runs = pd.read_csv(ACO / 'repair_runs.csv')
local_trace = pd.read_csv(ACO / 'repair_trace.csv')
save_chart(plot_repair(local_runs,local_trace),'repair')
summary_local = []
for name, group in local_runs.groupby('method',sort=False):
    energy = '—' if group.E.isna().all() else ' / '.join(str(int(v)) for v in group.E)
    summary_local.append([name, f'{group.K.min()}–{group.K.max()}', energy,
                          round(group.ants.mean()), round(group.moves.mean()), round(group.swaps.mean())])
hybrid = """<small>Дополнительное исследование · устранение одного контейнера</small>
<h2>Может ли локальный поиск сократить 24 контейнера до 23?</h2>
<p>К базовому ACO добавлен этап улучшения готовой упаковки. Если муравей построил 24 контейнера, выбираем самый слабо заполненный. Удаляем его и распределяем предметы по убыванию веса, каждый раз выбирая наименее загруженный из оставшихся 23 контейнеров. Здесь временно допускается превышение вместимости.</p>
<div class="eq">E = ∑ⱼ max(0, Lⱼ − 10 000), где Lⱼ — загрузка контейнера j.</div>
<p>Проверяем перенос одного предмета из перегруженного контейнера. Во второй версии дополнительно проверяем обмен одного его предмета на предмет другого контейнера. Применяем действие с наибольшим строгим уменьшением E. Если улучшений нет, начинаем заново с другой удаляемой ёмкостью той же исходной упаковки, в порядке возрастания загрузки. При E = 0 проверяем и принимаем упаковку. При исчерпании бюджета возвращаем лучшее допустимое решение.</p>
<p>Сравниваем базовый ACO, ACO с переносами и ACO с переносами и обменами. Для каждой версии: 16 муравьёв, ρ = 0,2, β = 1, парные seed 1–6 и бюджет 1,5 с на запуск. Секундомер охватывает как построение, так и улучшение. Проверка времени происходит между операциями, поэтому возможен небольшой выход за лимит. Обычный ACO использует всё время на новые перестановки. Феромон обновляется по исходной стоимости муравья, локальный поиск служит для получения итоговой упаковки. Эталон используется только при сравнении. Число проверок при повторении зависит от скорости компьютера.</p>"""+table(['Метод','K','Лучшее E по seed 1–6','Муравьи¹','Переносы¹','Обмены¹'],summary_local)+"""<p>¹ Средние числа построенных кандидатов и проверенных действий на запуск. Для базового ACO показатель E не измерялся. Каждая проверка переноса или обмена учитывается отдельно, даже если действие отклонено.</p><img src="graphs/repair.svg"><p>Ступень вниз означает новое наименьшее E. По горизонтали — суммарное число проверенных переносов и обменов. На обеих осях используется логарифмический масштаб с линейным участком у нуля.</p>"""
group_move=local_runs[local_runs.method=='Переносы'].set_index('seed')
group_swap=local_runs[local_runs.method=='Переносы и обмены'].set_index('seed')
hybrid+=f'<p><b>Результат.</b> Обмены снизили лучшую перегрузку относительно одних переносов в {int((group_swap.E<group_move.E).sum())} из 6 пар. Минимальное E с обменами равно {int(group_swap.E.min())}. Допустимая упаковка в 23 контейнера получена в {int((local_runs.K==23).sum())} из 18 запусков; положительное E не считается решением BPP.</p>'

(ROOT / 'report.html').write_text('<meta charset="utf-8"><style>@page{size:A4;margin:16mm 18mm}body{font:11pt/1.36 "DejaVu Sans",sans-serif;color:#142938}section{break-after:page}section:last-child{break-after:auto}small{color:#386071}h1{font-size:26pt;line-height:1.13}h2{font-size:16pt;margin:12px 0 7px}p{margin:8px 0}table{border-collapse:collapse;width:100%;font-size:9pt}th,td{text-align:left;padding:2px 6px;border-bottom:1px solid #cedce0}th,.eq{background:#edf4f5}.eq{padding:9px 14px;line-height:1.55}img{width:100%;display:block;margin:10px 0}a{color:#116575}</style>'+pages(p1,p2,pso,p4,p3,plots,hybrid,p5))
