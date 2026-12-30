# Modern LLM

Домашние задания курса по современным языковым моделям (LLM, СПбГУ, 2026). Каждое задание лежит в своей папке и запускается независимо: свой `pyproject.toml`, свой `uv.lock`, свой README с разбором.

## Задания

| Папка | Задание | Что сделано |
|---|---|---|
| [`homework-01/`](homework-01/) | Llama 3 с нуля | архитектура Llama 3 на PyTorch (RMSNorm, RoPE, GQA, SwiGLU) и цикл обучения на Tiny Shakespeare |
| [`homework-06/`](homework-06/) | Speculative decoding | ускорение greedy-генерации Qwen3-4B черновиками Qwen3-0.6B на GSM8K с проверкой совпадения токенов |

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
└── homework-06/
    ├── decoding.py      greedy с KV-cache и speculative decoding
    ├── data.py          выборка GSM8K и промпты
    ├── bench.py         замеры одного набора примеров
    ├── kaggle_run.py    запуск на Kaggle и загрузка результатов
    ├── report.py        таблицы и графики
    └── outputs/         замеры, графики, отчёт
```

Датасеты и чекпоинты в репозиторий не попадают (см. `.gitignore`), логи TensorBoard лежат вместе с графиками.
