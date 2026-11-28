# Modern LLM

Домашние задания курса по современным языковым моделям (LLM, СПбГУ, 2026). Каждое задание лежит в своей папке и запускается независимо: свой `pyproject.toml`, свой `uv.lock`, свой README с разбором.

## Задания

| Папка | Задание | Что сделано |
|---|---|---|
| [`homework-01/`](homework-01/) | Llama 3 с нуля | архитектура Llama 3 на PyTorch (RMSNorm, RoPE, GQA, SwiGLU) и цикл обучения на Tiny Shakespeare |
| [`homework-03/`](homework-03/) | Triton | девять ядер на Triton: от прибавления константы до скалярного FlashAttention в один проход |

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
└── homework-03/
    ├── Homework3.md     условие
    ├── puzzles.py       ядра Triton и эталоны на PyTorch
    └── test_puzzles.py  сравнение ядер с эталонами (pytest)
```

Датасеты и чекпоинты в репозиторий не попадают (см. `.gitignore`), логи TensorBoard лежат вместе с графиками.
