# БДЗ-4 · N = 22 · вариант 10

| Пункт | Папка | Содержимое |
|---|---|---|
| 1 | [task_1_model](task_1_model) | Условие, исходные данные, общая модель и эталонная упаковка |
| 2 | [task_2_aco](task_2_aco) | ACO, ACO+, локальный поиск переносами и обменами, результаты локального поиска |
| 3 | [task_3_pso](task_3_pso) | PSO и PSO+ (TVAC) |
| 5 | [task_5_report](task_5_report) | Общие эксперименты, графики, полный отчёт PDF и Jupyter Notebook |

Пункт 4 (GA) для N = 22 по условию не требуется.

## Запуск

Выполняйте команды из папки `BDZ4_N22`.

```bash
pip3 install numpy pandas matplotlib notebook
python3 -m task_2_aco.aco
python3 -m task_3_pso.pso
python3 -m task_5_report.solve
python3 -m task_2_aco.repair
python3 -m task_5_report.report
```

Первые две команды запускают по одному примеру для каждой версии. Следующие две пересчитывают все серии экспериментов. Последняя команда строит графики в PNG. Итоговый PDF находится в папке task_5_report. При повторном запуске локального поиска с лимитом времени результаты могут отличаться.

Сокращённый самостоятельный ноутбук для защиты (ACO, Pair-ACO, PSO, BCL-PSO) — [BDZ4_N22.ipynb](task_5_report/BDZ4_N22.ipynb).

## Этап 2. Исследовательские модификации

- `task_3_pso/bcl_pso.py`: PSO-F (новый критерий) и BCL-PSO (обучение по заполнению контейнеров).
- `task_2_aco/gl_aco.py`: Pair-ACO (парные феромоны, элитное обновление) и GL-ACO (прогноз остатка).
- `task_2_aco/pattern_aco.py`: выбор близких к полным шаблонов (пилот).
- `task_1_model/quality.py`: общий критерий F, вычисление заполнения и проверка допустимости.
- `task_5_report/advanced_theory.md`: формулы, примеры и DOI научных публикаций.
- `task_5_report/results/advanced_runs.csv`: 192 запуска; `pattern_runs.csv`: 6 пилотных запусков.
- `task_5_report/advanced_charts.py`: дополнительные графики PNG.

```bash
python3 -m task_3_pso.bcl_pso
python3 -m task_2_aco.gl_aco
python3 -m task_2_aco.pattern_aco
python3 -m task_5_report.advanced_experiment
python3 -m task_5_report.advanced_charts
```

Ноутбук автономен (данные и алгоритмы в ячейках): четыре метода, 96 запусков, формулы, графики и источники. Остальные исследовательские модификации сохранены в исходниках и полном PDF, но не включены в ноутбук. Повторное выполнение всех ячеек может занять около минуты в зависимости от компьютера. В PDF ранние исследования сохранены, новые представлены на страницах 20–27. Ни одна новая модификация в 198 запусках не достигла K=23; выводы раскрывают как выигрыш PSO-F/BCL-PSO, так и отрицательные результаты GL-ACO и Pattern-ACO.
