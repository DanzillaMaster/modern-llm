# Modern LLM

Домашние задания курса по современным языковым моделям (LLM, СПбГУ, 2026). Каждое задание лежит в своей папке и запускается независимо: свой `pyproject.toml`, свой `uv.lock`, свой README с разбором.

## Задания

| Папка | Задание | Что сделано |
|---|---|---|
| [`homework-01/`](homework-01/) | Llama 3 с нуля | архитектура Llama 3 на PyTorch (RMSNorm, RoPE, GQA, SwiGLU) и цикл обучения на Tiny Shakespeare |
| [`homework-05/`](homework-05/) | Архитектура и оптимизаторы | шесть запусков Transformer на 30 млн параметров на FineWeb-Edu: Pre/Post-Norm, RMSNorm/LayerNorm, QK-Norm, SwiGLU/ReLU², AdamW/Muon |

## Запуск

Зависимостями управляет [uv](https://docs.astral.sh/uv/). Из папки нужного задания:

```bash
uv sync
uv run train.py
```

Подробности по каждому заданию лежат в его README.

## Структура

```
modern-llm/
├── homework-01/
│   ├── model.py         модель
│   ├── train.py         данные, обучение, логирование, генерация
│   ├── config.json      параметры модели и обучения
│   ├── data/            датасет (скачивается автоматически)
│   └── outputs/         графики, логи TensorBoard, чекпоинт, сэмплы
└── homework-05/
    ├── model.py         Transformer с переключателями вариантов
    ├── data.py          разбиение FineWeb-Edu по документам и упаковка
    ├── train.py         обучение одной конфигурации и диагностика
    ├── configs/         базовые настройки и шесть конфигураций
    ├── kaggle_run.py    запуск на Kaggle и загрузка результатов
    ├── report.py        таблицы и графики
    └── outputs/         логи, метрики, графики
```

Датасеты и чекпоинты в репозиторий не попадают (см. `.gitignore`), логи TensorBoard лежат вместе с графиками.
