Устройство: Tesla T4, float16, torch 2.11.0+cu130, transformers 5.27.1.
Веса: target 7.55 ГБ, draft 1.11 ГБ.
Максимум |hidden state| на первом промпте: target 16400, draft 8168 (предел fp16 65504).

## Train, draft как CUDA graph, 32 примеров, повторов: 3

| Метод | Токенов/с | Ускорение | Принято черновых | Токенов на вызов target | Вызовов target | Вызовов draft | Пик памяти, ГБ | Совпало с greedy | Точность GSM8K |
|---|---|---|---|---|---|---|---|---|---|
| greedy | 16.7 ± 0.3 | 1.00 ± 0.00 | — | 1.00 | 9182 | 0 | 8.87 | 32/32 | 90.6 % |
| K = 1, draft как CUDA graph | 24.5 ± 0.1 | 1.48 ± 0.02 | 89.8 % | 1.89 | 4824 | 9059 | 8.87 | 25/32 | 90.6 % |
| K = 2, draft как CUDA graph | 31.3 ± 0.4 | 1.88 ± 0.02 | 85.5 % | 2.69 | 3400 | 9442 | 8.85 | 28/32 | 90.6 % |
| K = 4, draft как CUDA graph | 38.8 ± 0.2 | 2.32 ± 0.03 | 76.7 % | 4.00 | 2293 | 10511 | 8.85 | 28/32 | 90.6 % |
| K = 8, draft как CUDA graph | 41.6 ± 0.3 | 2.50 ± 0.03 | 61.8 % | 5.80 | 1574 | 13007 | 8.85 | 26/32 | 90.6 % |

Шаг draft стоит 0.158 шага target (МНК по времени запусков).
Лучшее K по суммарному времени на train: 8.

## Train, draft eager (абляция, вторая T4), 32 примеров, повторов: 1

| Метод | Токенов/с | Ускорение | Принято черновых | Токенов на вызов target | Вызовов target | Вызовов draft | Пик памяти, ГБ | Совпало с greedy | Точность GSM8K |
|---|---|---|---|---|---|---|---|---|---|
| greedy | 16.7 ± 0.0 | 1.00 ± 0.00 | — | 1.00 | 9182 | 0 | 8.81 | 32/32 | 90.6 % |
| K = 1, draft eager | 18.6 ± 0.0 | 1.12 ± 0.00 | 89.8 % | 1.89 | 4824 | 4790 | 8.86 | 25/32 | 90.6 % |
| K = 2, draft eager | 18.5 ± 0.0 | 1.11 ± 0.00 | 85.5 % | 2.69 | 3401 | 6737 | 8.87 | 28/32 | 90.6 % |
| K = 4, draft eager | 17.4 ± 0.0 | 1.04 ± 0.00 | 76.6 % | 4.00 | 2294 | 9042 | 8.87 | 28/32 | 90.6 % |
| K = 8, draft eager | 14.5 ± 0.0 | 0.87 ± 0.00 | 61.7 % | 5.79 | 1576 | 12344 | 8.85 | 26/32 | 90.6 % |

Шаг draft стоит 0.720 шага target (МНК по времени запусков).

## Test, 200 примеров, повторов: 3, по половине на каждой T4

| Метод | Токенов/с | Ускорение | Принято черновых | Токенов на вызов target | Вызовов target | Вызовов draft | Пик памяти, ГБ | Совпало с greedy | Точность GSM8K |
|---|---|---|---|---|---|---|---|---|---|
| greedy | 16.7 ± 0.1 | 1.00 ± 0.00 | — | 1.00 | 58058 | 0 | 8.88 | 200/200 | 90.0 % |
| K = 8, draft как CUDA graph | 43.5 ± 0.2 | 2.62 ± 0.00 | 64.9 % | 6.04 | 9606 | 79592 | 8.87 | 189/200 | 90.0 % |
Ускорение по половинам: 2.60, 2.63.

Расхождений speculative decoding со своим greedy: 53.
- c1, пример 6033, токен 54: greedy 63514, speculative 4843, зазор top-1/top-2 в шаге greedy 0.031
- c1, пример 839, токен 271: greedy 705, speculative 1105, зазор top-1/top-2 в шаге greedy 0.000
- c1, пример 4467, токен 109: greedy 582, speculative 279, зазор top-1/top-2 в шаге greedy 0.031
- c1, пример 4139, токен 152: greedy 1283, speculative 1431, зазор top-1/top-2 в шаге greedy 0.000
- c1, пример 4931, токен 480: greedy 19784, speculative 2982, зазор top-1/top-2 в шаге greedy 0.016
- c1, пример 217, токен 121: greedy 15560, speculative 19789, зазор top-1/top-2 в шаге greedy 0.000
- c1, пример 5865, токен 128: greedy 279, speculative 1246, зазор top-1/top-2 в шаге greedy 0.000
- c2, пример 6033, токен 54: greedy 63514, speculative 4843, зазор top-1/top-2 в шаге greedy 0.031
- c2, пример 4139, токен 152: greedy 1283, speculative 1431, зазор top-1/top-2 в шаге greedy 0.000
- c2, пример 4931, токен 480: greedy 19784, speculative 2982, зазор top-1/top-2 в шаге greedy 0.016
- c2, пример 217, токен 121: greedy 15560, speculative 19789, зазор top-1/top-2 в шаге greedy 0.000
- c4, пример 2006, токен 103: greedy 21, speculative 50364, зазор top-1/top-2 в шаге greedy 0.000
- c4, пример 4931, токен 480: greedy 19784, speculative 2982, зазор top-1/top-2 в шаге greedy 0.016
- c4, пример 217, токен 121: greedy 15560, speculative 19789, зазор top-1/top-2 в шаге greedy 0.000
- c4, пример 5865, токен 128: greedy 279, speculative 1246, зазор top-1/top-2 в шаге greedy 0.000
- c8, пример 2006, токен 17: greedy 30017, speculative 69328, зазор top-1/top-2 в шаге greedy 0.000
- c8, пример 6033, токен 54: greedy 63514, speculative 4843, зазор top-1/top-2 в шаге greedy 0.031
- c8, пример 839, токен 271: greedy 705, speculative 1105, зазор top-1/top-2 в шаге greedy 0.000
- c8, пример 4467, токен 109: greedy 582, speculative 279, зазор top-1/top-2 в шаге greedy 0.031
- c8, пример 260, токен 27: greedy 49599, speculative 3084, зазор top-1/top-2 в шаге greedy 0.016
- c8, пример 217, токен 174: greedy 334, speculative 97219, зазор top-1/top-2 в шаге greedy 0.000
- k1, пример 6033, токен 54: greedy 63514, speculative 4843, зазор top-1/top-2 в шаге greedy 0.031
- k1, пример 839, токен 271: greedy 705, speculative 1105, зазор top-1/top-2 в шаге greedy 0.000
- k1, пример 4467, токен 109: greedy 582, speculative 279, зазор top-1/top-2 в шаге greedy 0.031
- k1, пример 4139, токен 152: greedy 1283, speculative 1431, зазор top-1/top-2 в шаге greedy 0.000
- k1, пример 4931, токен 480: greedy 19784, speculative 2982, зазор top-1/top-2 в шаге greedy 0.016
- k1, пример 217, токен 121: greedy 15560, speculative 19789, зазор top-1/top-2 в шаге greedy 0.000
- k1, пример 5865, токен 128: greedy 279, speculative 1246, зазор top-1/top-2 в шаге greedy 0.000
- k2, пример 6033, токен 54: greedy 63514, speculative 4843, зазор top-1/top-2 в шаге greedy 0.031
- k2, пример 4139, токен 152: greedy 1283, speculative 1431, зазор top-1/top-2 в шаге greedy 0.000
- k2, пример 4931, токен 480: greedy 19784, speculative 2982, зазор top-1/top-2 в шаге greedy 0.016
- k2, пример 217, токен 121: greedy 15560, speculative 19789, зазор top-1/top-2 в шаге greedy 0.000
- k4, пример 2006, токен 103: greedy 21, speculative 50364, зазор top-1/top-2 в шаге greedy 0.000
- k4, пример 4931, токен 480: greedy 19784, speculative 2982, зазор top-1/top-2 в шаге greedy 0.016
- k4, пример 217, токен 121: greedy 15560, speculative 19789, зазор top-1/top-2 в шаге greedy 0.000
- k4, пример 5865, токен 128: greedy 279, speculative 1246, зазор top-1/top-2 в шаге greedy 0.000
- k8, пример 2006, токен 17: greedy 30017, speculative 69328, зазор top-1/top-2 в шаге greedy 0.000
- k8, пример 6033, токен 54: greedy 63514, speculative 4843, зазор top-1/top-2 в шаге greedy 0.031
- k8, пример 839, токен 271: greedy 705, speculative 1105, зазор top-1/top-2 в шаге greedy 0.000
- k8, пример 4467, токен 109: greedy 582, speculative 279, зазор top-1/top-2 в шаге greedy 0.031
- k8, пример 260, токен 27: greedy 49599, speculative 3084, зазор top-1/top-2 в шаге greedy 0.016
- k8, пример 217, токен 174: greedy 334, speculative 97219, зазор top-1/top-2 в шаге greedy 0.000
- c8, пример 51, токен 177: greedy 990, speculative 1667, зазор top-1/top-2 в шаге greedy 0.000
- c8, пример 940, токен 32: greedy 26112, speculative 374, зазор top-1/top-2 в шаге greedy 0.016
- c8, пример 163, токен 305: greedy 510, speculative 1447, зазор top-1/top-2 в шаге greedy 0.000
- c8, пример 928, токен 65: greedy 93566, speculative 220, зазор top-1/top-2 в шаге greedy 0.031
- c8, пример 743, токен 58: greedy 382, speculative 1447, зазор top-1/top-2 в шаге greedy 0.000
- c8, пример 493, токен 44: greedy 46263, speculative 3070, зазор top-1/top-2 в шаге greedy 0.016
- c8, пример 460, токен 73: greedy 820, speculative 334, зазор top-1/top-2 в шаге greedy 0.031
- c8, пример 209, токен 188: greedy 1447, speculative 382, зазор top-1/top-2 в шаге greedy 0.031
- c8, пример 1025, токен 146: greedy 4416, speculative 4792, зазор top-1/top-2 в шаге greedy 0.000
- c8, пример 175, токен 141: greedy 1447, speculative 311, зазор top-1/top-2 в шаге greedy 0.031
- c8, пример 120, токен 33: greedy 1184, speculative 525, зазор top-1/top-2 в шаге greedy 0.031

## Свой greedy против target.generate() на test

Совпало последовательностей: 200/200. generate(): 15.2 токенов/с, свой цикл: 16.6 токенов/с.
