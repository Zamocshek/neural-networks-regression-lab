# Лабораторна робота № 5. Дослідження методів регресії

ПЗ-07 та ПЗ-08. За таблицями методички номеру 7 відповідають варіант 2 у завданні 7.2 і варіант 7 у завданнях 8.2–8.3.

## Дані й запуск

Використано Python 3.11. Команди для Windows з кореня проєкту:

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

Архів роботи вже містить три вхідні файли у папці `data`. Для запуску з копії Git-репозиторію потрібно додати `data_singlevar_regr.txt`, `data_regr_2.txt` і `data_multivar_regr.txt` з [матеріалів викладача](https://drive.google.com/drive/folders/1Tf4S4yiwIwb0c_OF6sjjQVrPteQxhxjl) до тієї самої папки. Набір Diabetes завантажується із scikit-learn, а дані з синусоїдою генеруються програмно з фіксованим seed.

Повторні запуски формують JSON, графіки та дві моделі в папці `results`. Скрипти створюють і читають лише власні файли моделей. Папка `runs` в архіві містить збережений вивід контрольних запусків.
