# БДЗ-4 · N = 22 · вариант 10

| Пункт | Папка | Содержимое |
|---|---|---|
| 1 | [task_1_model](task_1_model) | Условие, исходные данные, общая модель и эталонная упаковка |
| 2 | [task_2_aco](task_2_aco) | ACO, ACO+, локальный поиск переносами и обменами, результаты локального поиска |
| 3 | [task_3_pso](task_3_pso) | PSO и PSO+ (TVAC) |
| 5 | [task_5_report](task_5_report) | Общие эксперименты, графики, полный отчёт PDF и HTML, Jupyter Notebook и архив |

Пункт 4 (GA) для N = 22 по условию не требуется.

## Запуск

Выполняйте команды из папки `BDZ4_N22`.

```bash
pip3 install numpy pandas matplotlib lxml reportlab notebook
python3 -m task_2_aco.aco
python3 -m task_3_pso.pso
python3 -m task_5_report.solve
python3 -m task_2_aco.repair
python3 -m task_5_report.report
python3 -m task_5_report.render_pdf
```

Первые две команды запускают по одному примеру для каждой версии. Следующие две пересчитывают все серии экспериментов. Последние две строят отчёт. При повторном запуске локального поиска с лимитом времени результаты могут отличаться.

Полный самостоятельный ноутбук — [BDZ4_N22.ipynb](task_5_report/BDZ4_N22.ipynb).
