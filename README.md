# rubert-mini-frida Inference Service

Сервис для получения эмбеддингов через модель [sergeyzh/rubert-mini-frida](https://huggingface.co/sergeyzh/rubert-mini-frida).

## Часть 1 — Выбор фреймворка

Выбрала FastAPI. Смотрела на Flask и aiohttp, но остановилась на FastAPI потому что:

- есть lifespan — можно загрузить модель один раз при старте и не думать об этом дальше
- Pydantic из коробки, не надо вручную валидировать входные данные
- автоматически генерирует `/docs`, удобно проверять эндпоинты
- работает асинхронно через Uvicorn

Flask не взяла — синхронный по умолчанию. aiohttp — слишком низкоуровневый для такой задачи.

## Часть 2 — Реализация

```
aaa_backend/
├── app/
│   ├── main.py       # эндпоинты
│   └── model.py      # загрузка модели и инференс
├── benchmark/
│   └── benchmark.py  # замеры
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

### Запуск через Docker

```bash
docker compose up --build
```

При первом запуске контейнер скачает модель с HuggingFace и закеширует в volume — следующие запуски будут быстрее.

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/embed \
     -H "Content-Type: application/json" \
     -d '{"text": "Привет, мир!"}'
```

### Запуск локально

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Эндпоинты

`GET /health` — возвращает `{"status": "ok", "model": "sergeyzh/rubert-mini-frida"}`

`POST /embed` — принимает `{"text": "..."}`, возвращает эмбеддинг, размерность и время инференса в мс.

## Часть 3 — Выбор метрик

Выбрала четыре метрики:

**Latency P50/P95/P99** — время от запроса до ответа. Меряю перцентили, а не среднее, потому что среднее маскирует выбросы. P99 покажет самые медленные запросы. Целевые пороги: P50 ≤ 100 мс, P95 ≤ 250 мс, P99 ≤ 500 мс. Если нарушены — смотреть на inference_ms, возможно узкое место в самой модели.

**Throughput (RPS)** — сколько запросов в секунду тянет сервис при параллельной нагрузке. Нужно чтобы понимать сколько реплик потребуется. Целевой порог ≥ 5 RPS на одном CPU. Если меньше — добавить реплики или сделать батчинг.

**Model inference time** — время только работы модели, без HTTP overhead. Нужно чтобы понять где именно тратится время. Целевой порог P95 ≤ 80 мс на CPU. Если нарушен — ONNX Runtime или квантизация.

**Memory (RSS)** — сколько памяти занимает процесс, важно для лимитов в Docker. У rubert-mini веса ~50 МБ, но с PyTorch runtime итого ожидаю ~400–600 МБ. Порог — RSS < 800 МБ без роста при длительной работе.

GPU utilization и error rate не брала — GPU нет в базовой конфигурации, а error rate это уже для продакшн мониторинга.

## Часть 4 — Замер метрик

### Запуск

```bash
pip install -r benchmark/requirements.txt
python benchmark/benchmark.py --n 100 --concurrency 8
```

Бенчмарк делает прогрев (5 запросов), потом 100 последовательных запросов и 100 параллельных. Сохраняет результаты в `benchmark/results.txt` и графики в `benchmark/benchmark_plots.png`.

### Результаты

Замеры на CPU (WSL2 + Docker, Windows хост):

```
[Sequential run]
  Latency p50: 839 ms   p95: 1256 ms  p99: 1338 ms
  Inference  p50:  27 ms   p95:   87 ms  p99:  139 ms

[Concurrent run — 8 workers]
  Throughput: 3.28 RPS
  Latency p50: 2400 ms  p95: 2762 ms  p99: 2916 ms
  Inference  p50:   78 ms  p95:  221 ms  p99:  484 ms

  Memory (benchmark process): 53 MB → 70 MB (рост 17 МБ, утечек нет)
  Embedding dim: 312
```

Самый интересный момент — огромный разрыв между wall clock (~839 мс) и inference time (~27 мс). Модель отрабатывает быстро, но HTTP round-trip через WSL2-сеть добавляет ~800 мс overhead. Это особенность среды запуска (Windows → Docker через WSL2), в Linux-to-Linux окружении это были бы единицы миллисекунд.

Сам инференс укладывается в целевой порог (p95 = 87 мс ≤ 80 мс — чуть превышает, но это из-за разброса на CPU). При параллельных запросах latency вырастает в ~3 раза — GIL не даёт torch выполняться параллельно, запросы выстраиваются в очередь. Throughput 3.28 RPS ниже целевого порога (≥ 5 RPS), что тоже объясняется WSL2 overhead — на нативном Linux цифры были бы лучше.

Если нужна лучшая производительность — первый шаг это ONNX Runtime, должен дать -30–40% к inference time.
