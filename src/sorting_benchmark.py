"""Модуль анализа временной сложности алгоритмов сортировки (Задание 15)."""

import os
import sys
import time
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.array_basics import (
    bubble_sort_visualized,
    generate_random_array,
    insertion_sort,
    selection_sort,
)

def measure_sort_time(sort_func, arr, repeats: int = 5) -> float:
    """Измеряет среднее время выполнения сортировки в миллисекундах через модуль time."""
    total_time = 0.0
    for _ in range(repeats):
        data_copy = arr.copy()
        start = time.perf_counter()
        sort_func(data_copy, verbose=False)
        total_time += time.perf_counter() - start
    return (total_time / repeats) * 1000.0

def run_sorting_benchmark(
    sizes: list[int] = None,
    save_path: str = "assets/sorting_complexity.png"
) -> dict[str, list[float]]:
    """Замеряет время трёх сортировок на массивах 100, 500, 1000 и строит график (Задание 15)."""
    sizes = sizes or [100, 500, 1000]
    algorithms = {
        "Пузырьковая сортировка (Bubble Sort)": bubble_sort_visualized,
        "Сортировка выбором (Selection Sort)": selection_sort,
        "Сортировка вставками (Insertion Sort)": insertion_sort,
    }

    results: dict[str, list[float]] = {name: [] for name in algorithms}

    print("⏱️ === АНАЛИЗ СЛОЖНОСТИ СОРТИРОВОК (ЗАДАНИЕ 15) ===")
    header = f"{'Размер (N)':<12} | " + " | ".join([f"{name.split('(')[0].strip():<24}" for name in algorithms])
    print(header)
    print("-" * len(header))

    for n in sizes:
        arr = generate_random_array(size=n, low=-1000, high=1000, seed=42 + n)
        row_cells = []
        for name, func in algorithms.items():
            elapsed_ms = measure_sort_time(func, arr, repeats=5)
            results[name].append(elapsed_ms)
            row_cells.append(f"{elapsed_ms:>18.3f} мс   ")
        print(f"{n:<12} | " + " | ".join(row_cells))

    # Построение графика зависимости времени от размера массива (Grayscale)
    fig, ax = plt.subplots(figsize=(9.5, 5.8), facecolor="#FFFFFF")
    ax.set_facecolor("#F8F8F8")

    styles = [
        {"color": "#111111", "linestyle": "-", "marker": "o"},
        {"color": "#555555", "linestyle": "--", "marker": "s"},
        {"color": "#888888", "linestyle": "-.", "marker": "^"},
    ]

    for (name, times), style in zip(results.items(), styles):
        ax.plot(
            sizes,
            times,
            label=name,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            linewidth=2.2,
            markersize=7,
        )

    ax.set_xticks(sizes)
    ax.set_xlabel("Размер массива, N (количество элементов)", fontsize=11, fontweight="bold", color="#111111")
    ax.set_ylabel("Среднее время выполнения (мс)", fontsize=11, fontweight="bold", color="#111111")
    ax.set_title(
        "Зависимость времени выполнения сортировок O(N²) от размера массива",
        fontsize=13,
        fontweight="bold",
        color="#111111",
        pad=14,
    )
    ax.grid(True, linestyle="--", linewidth=0.7, color="#CCCCCC")
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#888888", fontsize=9.5)
    ax.tick_params(colors="#222222")

    for spine in ax.spines.values():
        spine.set_color("#424242")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"\n📈 График зависимости времени от размера массива сохранён в {save_path}")
    return results

if __name__ == "__main__":
    run_sorting_benchmark(sizes=[100, 500, 1000], save_path="assets/sorting_complexity.png")
