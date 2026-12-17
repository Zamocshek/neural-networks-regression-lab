# Дослідження методів регресії

Лабораторна робота № 5 з дисципліни «Нейронні мережі». ПЗ-07 та ПЗ-08. За таблицями методички номеру 7 відповідають варіант 2 у завданні 7.2 і варіант 7 у завданнях 8.2–8.3.

## Код і результати запуску

| Завдання | Програма | Вивід Python | Графік |
| --- | --- | --- | --- |
| 7.1. Лінійна регресія однієї змінної | [Код](code/LR_7_task_1.py) | [Вивід](screenshots/7-1-output.png) | [Пряма регресії](screenshots/7-1-plot.png) |
| 7.2. Індивідуальний набір | [Код](code/LR_7_task_2.py) | [Вивід](screenshots/7-2-output.png) | [Пряма регресії](screenshots/7-2-plot.png) |
| 7.3. Регресія трьох змінних | [Код](code/LR_7_task_3.py) | [Вивід](screenshots/7-3-output.png) | [Дві моделі](screenshots/7-3-plot.png) |
| 8.1. Набір Diabetes | [Код](code/LR_8_task_4.py) | [Вивід](screenshots/8-1-output.png) | [Фактичні значення й прогнози](screenshots/8-1-plot.png) |
| 8.2. Зашумлена синусоїда | [Код](code/LR_8_task_2.py) | [Вивід](screenshots/8-2-output.png) | [Три моделі](screenshots/8-2-plot.png) |
| 8.3. Криві навчання | [Код](code/LR_8_task_3.py) | [Вивід](screenshots/8-3-output.png) | [Криві RMSE](screenshots/8-3-plot.png) |

### Порівняння моделей у завданні 7.3

Поліном десятого степеня відтворив значення біля точки з методички точніше. За MAE на всіх 140 тестових зразках кращою виявилася лінійна модель.

![Вивід програми для завдання 7.3](screenshots/7-3-output.png)

### Криві навчання в завданні 8.3

Графіки показують середню RMSE на навчальних і валідаційних підвибірках для семи обсягів навчання. На графіку полінома десятого степеня вісь RMSE логарифмічна.

![Криві навчання для трьох моделей](screenshots/8-3-plot.png)

## Як запустити

Потрібен Python 3.11. Команди для Windows з кореня проєкту:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 code/LR_7_task_1.py
.\.venv\Scripts\python.exe -X utf8 code/LR_7_task_2.py
.\.venv\Scripts\python.exe -X utf8 code/LR_7_task_3.py
.\.venv\Scripts\python.exe -X utf8 code/LR_8_task_4.py
.\.venv\Scripts\python.exe -X utf8 code/LR_8_task_2.py
.\.venv\Scripts\python.exe -X utf8 code/LR_8_task_3.py
```

Для ПЗ-07 покладіть `data_singlevar_regr.txt`, `data_regr_2.txt` і `data_multivar_regr.txt` із матеріалів викладача або супровідного архіву до папки `data`. Для ПЗ-08 набір Diabetes входить до scikit-learn, а синусоїда з шумом генерується кодом із фіксованим seed. Кожна програма записує метрики та малюнки до `results`.
