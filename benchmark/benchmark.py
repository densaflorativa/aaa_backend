import argparse
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
import numpy as np
import psutil

# тексты разной длины для тестирования
TEXTS = [
    "Привет, мир!",
    "Машинное обучение — это подраздел искусственного интеллекта.",
    (
        "Нейронные сети глубокого обучения произвели революцию в обработке "
        "естественного языка, компьютерном зрении и многих других областях."
    ),
    (
        "Трансформерные архитектуры, предложенные в работе «Attention is All You Need», "
        "стали основой современных языковых моделей, таких как BERT, GPT и их производных. "
        "Модель rubert-mini-frida является компактной русскоязычной версией, "
        "оптимизированной для задач семантического поиска и построения эмбеддингов."
    ),
    "Быстрая коричневая лиса прыгает через ленивую собаку." * 10,
]


def make_request(url, text):
    t0 = time.perf_counter()
    response = httpx.post(url, json={"text": text}, timeout=30.0)
    wall_ms = (time.perf_counter() - t0) * 1000
    response.raise_for_status()
    data = response.json()
    return {
        "wall_ms": wall_ms,
        "inference_ms": data["inference_ms"],
        "dim": data["dim"],
    }


def sequential_run(url, n):
    results = []
    for i in range(n):
        text = TEXTS[i % len(TEXTS)]
        results.append(make_request(url, text))
    return results


def concurrent_run(url, n, concurrency):
    results = []
    texts = [TEXTS[i % len(TEXTS)] for i in range(n)]
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(make_request, url, t) for t in texts]
        for f in as_completed(futures):
            results.append(f.result())
    elapsed = time.perf_counter() - t_start
    return results, elapsed


def percentile(data, p):
    return float(np.percentile(data, p))


def print_stats(label, values, unit="ms"):
    print(f"\n--- {label} ---")
    print(f"  count : {len(values)}")
    print(f"  mean  : {statistics.mean(values):.2f} {unit}")
    print(f"  p50   : {percentile(values, 50):.2f} {unit}")
    print(f"  p95   : {percentile(values, 95):.2f} {unit}")
    print(f"  p99   : {percentile(values, 99):.2f} {unit}")
    print(f"  min   : {min(values):.2f} {unit}")
    print(f"  max   : {max(values):.2f} {unit}")


def save_results_text(seq_results, conc_results, conc_elapsed, concurrency, out_path="benchmark/results.txt"):
    wall_seq = [r["wall_ms"] for r in seq_results]
    inf_seq = [r["inference_ms"] for r in seq_results]
    wall_conc = [r["wall_ms"] for r in conc_results]
    inf_conc = [r["inference_ms"] for r in conc_results]
    rps = len(conc_results) / conc_elapsed

    lines = []
    lines.append("=" * 60)
    lines.append("rubert-mini-frida Inference Service — Benchmark Results")
    lines.append("=" * 60)

    lines.append("\n[Sequential run]")
    for label, vals, unit in [
        ("End-to-end latency (wall clock)", wall_seq, "ms"),
        ("Model inference time", inf_seq, "ms"),
    ]:
        lines.append(f"\n  {label}")
        lines.append(f"    p50  : {percentile(vals, 50):.2f} {unit}")
        lines.append(f"    p95  : {percentile(vals, 95):.2f} {unit}")
        lines.append(f"    p99  : {percentile(vals, 99):.2f} {unit}")
        lines.append(f"    mean : {statistics.mean(vals):.2f} {unit}")
        lines.append(f"    min  : {min(vals):.2f} {unit}")
        lines.append(f"    max  : {max(vals):.2f} {unit}")

    lines.append(f"\n[Concurrent run — {concurrency} workers]")
    lines.append(f"  Total requests : {len(conc_results)}")
    lines.append(f"  Elapsed        : {conc_elapsed:.2f} s")
    lines.append(f"  Throughput     : {rps:.2f} RPS")
    for label, vals, unit in [
        ("End-to-end latency (wall clock)", wall_conc, "ms"),
        ("Model inference time", inf_conc, "ms"),
    ]:
        lines.append(f"\n  {label}")
        lines.append(f"    p50  : {percentile(vals, 50):.2f} {unit}")
        lines.append(f"    p95  : {percentile(vals, 95):.2f} {unit}")
        lines.append(f"    p99  : {percentile(vals, 99):.2f} {unit}")
        lines.append(f"    mean : {statistics.mean(vals):.2f} {unit}")
        lines.append(f"    min  : {min(vals):.2f} {unit}")
        lines.append(f"    max  : {max(vals):.2f} {unit}")

    text = "\n".join(lines)
    print(text)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nРезультаты сохранены в {out_path}")


def save_plots(seq_results, conc_results, conc_elapsed, out_dir="benchmark"):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен, пропускаю графики")
        return

    wall_seq = [r["wall_ms"] for r in seq_results]
    inf_seq = [r["inference_ms"] for r in seq_results]
    wall_conc = [r["wall_ms"] for r in conc_results]
    rps = len(conc_results) / conc_elapsed

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("rubert-mini-frida — Benchmark", fontsize=14)

    # распределение latency для последовательных запросов
    ax = axes[0]
    ax.hist(wall_seq, bins=20, color="steelblue", edgecolor="white")
    ax.axvline(percentile(wall_seq, 50), color="orange", linestyle="--", label=f"p50={percentile(wall_seq, 50):.0f}ms")
    ax.axvline(percentile(wall_seq, 95), color="red", linestyle="-.", label=f"p95={percentile(wall_seq, 95):.0f}ms")
    ax.axvline(percentile(wall_seq, 99), color="darkred", linestyle=":", label=f"p99={percentile(wall_seq, 99):.0f}ms")
    ax.set_title("Sequential — latency")
    ax.set_xlabel("ms")
    ax.set_ylabel("count")
    ax.legend(fontsize=8)

    # wall vs inference time по запросам
    ax = axes[1]
    ax.scatter(range(len(seq_results)), wall_seq, s=10, label="wall", alpha=0.6)
    ax.scatter(range(len(seq_results)), inf_seq, s=10, label="inference", alpha=0.6)
    ax.set_title("Sequential — latency по запросам")
    ax.set_xlabel("запрос #")
    ax.set_ylabel("ms")
    ax.legend(fontsize=8)

    # распределение latency при параллельных запросах
    ax = axes[2]
    ax.hist(wall_conc, bins=20, color="seagreen", edgecolor="white")
    ax.axvline(percentile(wall_conc, 50), color="orange", linestyle="--", label=f"p50={percentile(wall_conc, 50):.0f}ms")
    ax.axvline(percentile(wall_conc, 95), color="red", linestyle="-.", label=f"p95={percentile(wall_conc, 95):.0f}ms")
    ax.axvline(percentile(wall_conc, 99), color="darkred", linestyle=":", label=f"p99={percentile(wall_conc, 99):.0f}ms")
    ax.set_title(f"Concurrent — latency\nThroughput: {rps:.1f} RPS")
    ax.set_xlabel("ms")
    ax.set_ylabel("count")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plot_path = f"{out_dir}/benchmark_plots.png"
    plt.savefig(plot_path, dpi=150)
    print(f"Графики сохранены в {plot_path}")


def measure_memory_mb():
    proc = psutil.Process(os.getpid())
    return proc.memory_info().rss / 1024 / 1024


def main():
    parser = argparse.ArgumentParser(description="Бенчмарк для rubert-mini-frida inference service")
    parser.add_argument("--url", default="http://localhost:8000/embed")
    parser.add_argument("--n", type=int, default=100, help="Количество запросов на фазу")
    parser.add_argument("--concurrency", type=int, default=8, help="Число воркеров для параллельной фазы")
    args = parser.parse_args()

    print(f"URL: {args.url}")
    print(f"Запросов: {args.n} последовательных + {args.n} параллельных ({args.concurrency} воркеров)")

    # прогрев — первые запросы всегда медленнее
    print("\nПрогрев (5 запросов)...")
    for i in range(5):
        make_request(args.url, TEXTS[i % len(TEXTS)])

    mem_before = measure_memory_mb()

    print(f"\nПоследовательные запросы ({args.n} штук)...")
    seq_results = sequential_run(args.url, args.n)
    print_stats("Latency (wall clock)", [r["wall_ms"] for r in seq_results])
    print_stats("Время инференса модели", [r["inference_ms"] for r in seq_results])

    print(f"\nПараллельные запросы ({args.n} штук, {args.concurrency} воркеров)...")
    conc_results, conc_elapsed = concurrent_run(args.url, args.n, args.concurrency)
    rps = len(conc_results) / conc_elapsed
    print(f"\nThroughput: {rps:.2f} RPS (за {conc_elapsed:.2f}s)")
    print_stats("Latency (wall clock)", [r["wall_ms"] for r in conc_results])
    print_stats("Время инференса модели", [r["inference_ms"] for r in conc_results])

    mem_after = measure_memory_mb()
    print(f"\nПамять до: {mem_before:.1f} MB  после: {mem_after:.1f} MB")
    print(f"Размерность эмбеддинга: {seq_results[0]['dim']}")

    save_results_text(seq_results, conc_results, conc_elapsed, args.concurrency)
    save_plots(seq_results, conc_results, conc_elapsed)


if __name__ == "__main__":
    main()
