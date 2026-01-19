

## 1) Подготовь файл с данными
1. Создай папку `data` рядом с файлами скриптов.
2. Положи туда свой файл с данными, например `dataset.csv`.
3. Убедись, что в файле есть **две колонки**:
   - колонка с текстом (сообщения)
   - колонка с меткой (тональность/класс)

## 2) Установи Python 3.11 (обязательно)
У тебя стоит Python 3.14 — для него нет готовых пакетов (tensorflow и др.).
Нужен **Python 3.11**.

Вариант через Homebrew:
```
brew install python@3.11
```

## 3) Создай виртуальное окружение (venv)
В папке проекта:

```
/opt/homebrew/bin/python3.11 -m venv venv
source venv/bin/activate
```

Проверка:
```
python --version
```
Должно быть `Python 3.11.x`.

## 4) Установи библиотеки
Теперь (внутри venv) вводи:

```
python -m pip install pandas numpy scikit-learn nltk gensim scipy matplotlib seaborn pymorphy3
```

## 5) Настрой три строки в `data_preprocessing.py`
Открой файл `data_preprocessing.py` и найди блок:

```
DATA_PATH = Path("data/dataset.csv")
TEXT_COL = "text"
LABEL_COL = "label"
LANGUAGE = "russian"
```

Измени на свои значения:
- `DATA_PATH` — путь к файлу.
  Пример: если файл называется `mydata.csv`, то будет:
  ```
  DATA_PATH = Path("data/mydata.csv")
  ```
- `TEXT_COL` — точное имя колонки с текстом.
- `LABEL_COL` — точное имя колонки с меткой.
- `LANGUAGE` — оставь `"russian"`, если тексты на русском, иначе `"english"`.

## 6) Запусти первый скрипт (создание 9 датасетов)
В терминале (в папке проекта):

```
python data_preprocessing.py
```

После запуска появится папка `outputs/` с датасетами, статистикой и графиками.

## 7) Запусти второй скрипт (обучение моделей)
В терминале:

```
python train_models.py
```

После запуска появятся:
- `outputs/reports/` — отчёты по метрикам
- `outputs/confusion_matrices/` — матрицы ошибок (картинки)

## Частые ошибки
### Ошибка: `ModuleNotFoundError: No module named 'gensim'`
Значит не установлены библиотеки. Исправляется командой из шага 4:
```
python -m pip install pandas numpy scikit-learn nltk gensim scipy matplotlib seaborn pymorphy3
```


