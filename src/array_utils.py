"""Единый модуль утилит для работы с массивами, сортировок и симуляций (Задание 38)."""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm


# ==========================================================================
# Блок 1: Базовые операции, поиск и сортировки
# ==========================================================================

def generate_random_array(size: int = 50, low: int = -100, high: int = 100, seed: int = 42) -> np.ndarray:
    """Создаёт одномерный массив заданного размера со случайными целыми числами [low, high] (Задание 1)."""
    rng = np.random.default_rng(seed)
    return rng.integers(low, high + 1, size=size)

def generate_formula_array(size: int = 20) -> np.ndarray:
    """Создаёт массив из 20 элементов по формуле a[i] = i^2 - 5*i + 3 (Задание 2)."""
    indices = np.arange(size)
    return indices ** 2 - 5 * indices + 3

def calculate_sum_and_mean(arr: np.ndarray | list) -> tuple[float, float]:
    """Возвращает сумму элементов массива и его среднее арифметическое (Задание 3)."""
    data = np.asarray(arr)
    if data.size == 0:
        return 0.0, 0.0
    total_sum = float(np.sum(data))
    mean_val = float(np.mean(data))
    return total_sum, mean_val

def find_min_max_manual(arr: np.ndarray | list) -> tuple[int, int, int, int]:
    """Находит минимум, его индекс, максимум и его индекс вручную за один проход без min()/max() (Задание 4)."""
    if len(arr) == 0:
        raise ValueError("Массив не должен быть пустым.")

    min_val = int(arr[0])
    min_idx = 0
    max_val = int(arr[0])
    max_idx = 0

    for idx in range(1, len(arr)):
        current = int(arr[idx])
        if current < min_val:
            min_val = current
            min_idx = idx
        if current > max_val:
            max_val = current
            max_idx = idx

    return min_val, min_idx, max_val, max_idx

def count_elements_by_sign(arr: np.ndarray | list) -> dict[str, int]:
    """Подсчитывает количество положительных, отрицательных и нулевых элементов и возвращает словарь (Задание 5)."""
    counts = {
        "положительные": 0,
        "отрицательные": 0,
        "нулевые": 0
    }
    for item in arr:
        val = int(item)
        if val > 0:
            counts["положительные"] += 1
        elif val < 0:
            counts["отрицательные"] += 1
        else:
            counts["нулевые"] += 1
    return counts

def filter_even_elements(arr: np.ndarray | list) -> np.ndarray:
    """Возвращает новый массив, содержащий только чётные элементы исходного массива (Задание 6)."""
    data = np.asarray(arr)
    return data[data % 2 == 0]

def replace_negatives_with_abs(arr: np.ndarray | list) -> np.ndarray:
    """Заменяет все отрицательные элементы массива на их абсолютные значения (Задание 7)."""
    result = np.array(arr, copy=True)
    result[result < 0] = np.abs(result[result < 0])
    return result

def cyclic_shift_right(arr: np.ndarray | list, shift: int = 3) -> np.ndarray:
    """Выполняет циклический сдвиг элементов массива вправо на shift позиций (Задание 8)."""
    data = np.asarray(arr)
    n = len(data)
    if n == 0:
        return data.copy()
    k = shift % n
    if k == 0:
        return data.copy()
    return np.concatenate((data[-k:], data[:-k]))

def reverse_array_manual(arr: np.ndarray | list) -> np.ndarray:
    """Разворачивает массив вручную методом двух указателей без reverse() и [::-1] (Задание 9)."""
    result = np.array(arr, copy=True)
    left = 0
    right = len(result) - 1

    while left < right:
        temp = result[left]
        result[left] = result[right]
        result[right] = temp
        left += 1
        right -= 1

    return result

def linear_search(arr: np.ndarray | list, target: int) -> int:
    """Выполняет линейный поиск числа target в массиве и возвращает его индекс или -1 (Задание 10)."""
    for idx in range(len(arr)):
        if int(arr[idx]) == int(target):
            return idx
    return -1

def linear_search_with_steps(arr: np.ndarray | list, target: int) -> tuple[int, int]:
    """Линейный поиск с подсчётом количества выполненных шагов (сравнений)."""
    steps = 0
    for idx in range(len(arr)):
        steps += 1
        if int(arr[idx]) == int(target):
            return idx, steps
    return -1, steps

def binary_search(sorted_arr: np.ndarray | list, target: int) -> tuple[int, int]:
    """Бинарный поиск элемента в отсортированном массиве: возвращает (индекс, шаги) (Задание 11)."""
    left = 0
    right = len(sorted_arr) - 1
    steps = 0
    target_val = int(target)

    while left <= right:
        steps += 1
        mid = (left + right) // 2
        mid_val = int(sorted_arr[mid])

        if mid_val == target_val:
            return mid, steps
        elif mid_val < target_val:
            left = mid + 1
        else:
            right = mid - 1

    return -1, steps

def bubble_sort_visualized(arr: np.ndarray | list, verbose: bool = True) -> list[int]:
    """Сортировка пузырьком с выводом массива после каждого прохода внешнего цикла (Задание 12)."""
    data = [int(x) for x in arr]
    n = len(data)
    if verbose:
        print(f"🫧 Старт сортировки пузырьком: {data}")

    for i in range(n - 1):
        swapped = False
        for j in range(n - 1 - i):
            if data[j] > data[j + 1]:
                data[j], data[j + 1] = data[j + 1], data[j]
                swapped = True

        if verbose:
            print(f"   Проход {i + 1:>2}: {data}")

        if not swapped:
            if verbose:
                print(f"   ✅ Массив полностью отсортирован досрочно на проходе {i + 1}!")
            break

    return data

def selection_sort(arr: np.ndarray | list, verbose: bool = False) -> list[int]:
    """Сортировка выбором: находит минимальный элемент и меняет местами с первым, вторым и т.д. (Задание 13)."""
    data = [int(x) for x in arr]
    n = len(data)

    for i in range(n - 1):
        min_idx = i
        for j in range(i + 1, n):
            if data[j] < data[min_idx]:
                min_idx = j

        if min_idx != i:
            data[i], data[min_idx] = data[min_idx], data[i]

        if verbose:
            print(f"   Шаг {i + 1:>2} (минимум {data[i]:>4} -> позиция {i}): {data}")

    return data

def save_array_json(arr: np.ndarray, filepath: str) -> None:
    """Сохраняет одномерный массив в JSON-файл."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(arr.tolist(), f, ensure_ascii=False, indent=4)

def load_array_json(filepath: str = "data/array_50.json") -> np.ndarray:
    """Загружает массив из JSON-файла."""
    if not os.path.exists(filepath):
        return generate_random_array()
    with open(filepath, "r", encoding="utf-8") as f:
        return np.array(json.load(f))

def insertion_sort(arr: np.ndarray | list, verbose: bool = False) -> list[int]:
    """Сортировка вставками: вставляет каждый элемент в уже отсортированную часть массива (Задание 14)."""
    data = [int(x) for x in arr]
    for i in range(1, len(data)):
        key = data[i]
        j = i - 1
        while j >= 0 and data[j] > key:
            data[j + 1] = data[j]
            j -= 1
        data[j + 1] = key
        if verbose:
            print(f"   Вставка {key:>4} -> позиция {j + 1}: {data}")
    return data

def remove_duplicates(arr: np.ndarray | list) -> np.ndarray:
    """Удаляет повторяющиеся элементы из массива, сохраняя исходный порядок (Задание 16)."""
    seen: set[int] = set()
    unique_items: list[int] = []

    for item in arr:
        val = int(item)
        if val not in seen:
            seen.add(val)
            unique_items.append(val)

    return np.array(unique_items)

def merge_sorted_arrays(arr1: np.ndarray | list, arr2: np.ndarray | list) -> np.ndarray:
    """Сливает два отсортированных массива в один без дополнительной сортировки за O(N + M) (Задание 17)."""
    i, j = 0, 0
    n, m = len(arr1), len(arr2)
    merged: list[int] = []

    while i < n and j < m:
        if int(arr1[i]) <= int(arr2[j]):
            merged.append(int(arr1[i]))
            i += 1
        else:
            merged.append(int(arr2[j]))
            j += 1

    while i < n:
        merged.append(int(arr1[i]))
        i += 1

    while j < m:
        merged.append(int(arr2[j]))
        j += 1

    return np.array(merged)

def find_second_maximum(arr: np.ndarray | list) -> int:
    """Находит второй по величине элемент в массиве за один проход O(N) без сортировки (Задание 18)."""
    if len(arr) < 2:
        raise ValueError("В массиве должно быть минимум 2 элемента.")

    first_max = float("-inf")
    second_max = float("-inf")

    for item in arr:
        val = int(item)
        if val > first_max:
            second_max = first_max
            first_max = val
        elif first_max > val > second_max:
            second_max = val

    if second_max == float("-inf"):
        raise ValueError("Все элементы массива одинаковы — второго по величине элемента нет.")

    return int(second_max)


# ==========================================================================
# Блок 1: Бенчмарк сортировок
# ==========================================================================

def measure_sort_time(sort_func: Any, arr: Any, repeats: int = 5) -> float:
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


# ==========================================================================
# Блок 2: Моделирование Доски Гальтона
# ==========================================================================

def create_bins(n_bins: int = 15) -> np.ndarray:
    """Создаёт одномерный массив bins размером N (количество столбцов внизу), заполненный нулями (Задание 19)."""
    if n_bins <= 0:
        raise ValueError("Количество столбцов N должно быть положительным целым числом.")
    return np.zeros(n_bins, dtype=int)

def simulate_single_ball(rows: int = 14, p_right: float = 0.5) -> int:
    """Симулирует падение одного шарика через M рядов гвоздей и возвращает индекс столбца 0..M (Задание 20)."""
    if rows < 1:
        raise ValueError("Количество рядов гвоздей M должно быть не меньше 1.")

    right_turns = 0
    for _ in range(rows):
        if random.random() < p_right:
            right_turns += 1
    return right_turns

def simulate_galton_board(
    num_balls: int = 1000,
    rows: int = 14,
    p_right: float = 0.5,
    seed: int | None = 42
) -> np.ndarray:
    """Запускает симуляцию падения num_balls шариков и заполняет массив bins (Задание 21)."""
    if seed is not None:
        random.seed(seed)

    bins = create_bins(rows + 1)
    for _ in range(num_balls):
        col_idx = simulate_single_ball(rows=rows, p_right=p_right)
        bins[col_idx] += 1

    return bins

def normalize_bins(bins: np.ndarray | list) -> np.ndarray:
    """Нормализует массив bins, возвращая эмпирические вероятности попадания в каждый столбец (Задание 23)."""
    data = np.asarray(bins, dtype=float)
    total_balls = float(np.sum(data))
    if total_balls == 0.0:
        return np.zeros_like(data, dtype=float)
    return data / total_balls

def calculate_theoretical_normal(n_bins: int, p_right: float = 0.5) -> tuple[np.ndarray, float, float]:
    """Вычисляет теоретические вероятности нормального распределения для каждого столбца (Задание 24)."""
    rows = n_bins - 1
    mu = rows * p_right
    sigma = float(np.sqrt(rows * p_right * (1.0 - p_right)))
    indices = np.arange(n_bins)
    theoretical_probs = norm.pdf(indices, loc=mu, scale=sigma)
    return theoretical_probs, mu, sigma

def plot_galton_histogram(
    bins: np.ndarray,
    save_path: str = "assets/galton_histogram.png"
) -> str:
    """Строит столбчатую диаграмму массива bins строго в оттенках серого (grayscale) (Задание 22)."""
    indices = np.arange(len(bins))
    total_balls = int(np.sum(bins))

    fig, ax = plt.subplots(figsize=(10, 5.8), facecolor="#FFFFFF")
    ax.set_facecolor("#F8F8F8")

    bars = ax.bar(
        indices,
        bins,
        color="#6E6E6E",
        edgecolor="#111111",
        linewidth=1.2,
        width=0.76,
        zorder=3
    )

    max_h = max(bins) if len(bins) > 0 else 1
    for bar, count in zip(bars, bins):
        if count > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                count + max_h * 0.015,
                str(int(count)),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#111111"
            )

    ax.set_xticks(indices)
    ax.set_ylim(0, max_h * 1.14)
    ax.set_xlabel("Номер столбца (индекс корзины)", fontsize=11, fontweight="bold", color="#111111")
    ax.set_ylabel("Количество шариков", fontsize=11, fontweight="bold", color="#111111")
    ax.set_title(
        f"Распределение шариков на Доске Гальтона (N = {total_balls} шариков, Grayscale)",
        fontsize=13,
        fontweight="bold",
        color="#111111",
        pad=14
    )
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color="#CCCCCC", zorder=0)
    ax.tick_params(colors="#222222")

    for spine in ax.spines.values():
        spine.set_color("#424242")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)
    return save_path

def plot_empirical_vs_theoretical(
    bins: np.ndarray,
    p_right: float = 0.5,
    save_path: str = "assets/galton_theoretical_fit.png"
) -> str:
    """Накладывает теоретическую кривую нормального распределения на эмпирическую гистограмму (Задание 24)."""
    n_bins = len(bins)
    indices = np.arange(n_bins)
    empirical_probs = normalize_bins(bins)
    theoretical_probs, mu, sigma = calculate_theoretical_normal(n_bins, p_right=p_right)

    # Плавная сетка для отрисовки колокола Гаусса
    x_smooth = np.linspace(0, n_bins - 1, 300)
    y_smooth = norm.pdf(x_smooth, loc=mu, scale=sigma)

    fig, ax = plt.subplots(figsize=(10.5, 6), facecolor="#FFFFFF")
    ax.set_facecolor("#F8F8F8")

    # Эмпирическая гистограмма (нормализованная)
    ax.bar(
        indices,
        empirical_probs,
        color="#9E9E9E",
        edgecolor="#222222",
        linewidth=1.1,
        width=0.75,
        label="Эмпирическая вероятность (симуляция)",
        zorder=2
    )

    # Теоретическая кривая нормального распределения и узловые точки
    ax.plot(
        x_smooth,
        y_smooth,
        color="#111111",
        linewidth=2.4,
        linestyle="-",
        label=f"Теоретическая кривая Гаусса (μ={mu:.1f}, σ={sigma:.2f})",
        zorder=4
    )
    ax.scatter(
        indices,
        theoretical_probs,
        color="#111111",
        facecolor="#FFFFFF",
        edgecolor="#111111",
        linewidth=1.6,
        s=42,
        zorder=5,
        label="Теоретические вероятности в столбцах"
    )

    max_y = max(float(np.max(empirical_probs)), float(np.max(y_smooth)))
    ax.set_xticks(indices)
    ax.set_ylim(0, max_y * 1.18)
    ax.set_xlabel("Номер столбца (индекс корзины)", fontsize=11, fontweight="bold", color="#111111")
    ax.set_ylabel("Вероятность попадания, P(X = k)", fontsize=11, fontweight="bold", color="#111111")
    ax.set_title(
        f"Эмпирическая гистограмма и теоретическое нормальное распределение ({int(np.sum(bins))} шариков)",
        fontsize=12.5,
        fontweight="bold",
        color="#111111",
        pad=14
    )
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color="#CCCCCC", zorder=0)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#888888", fontsize=9.5)
    ax.tick_params(colors="#222222")

    for spine in ax.spines.values():
        spine.set_color("#424242")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"📈 График наложения нормального распределения (grayscale) сохранён в {save_path}")
    return save_path

def save_bins_json(bins: np.ndarray, filepath: str = "data/galton_bins_1000.json") -> None:
    """Сохраняет результаты распределения по столбцам в JSON-файл."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(bins.tolist(), f, ensure_ascii=False, indent=4)

def compare_ball_counts(
    ball_counts: list[int] = None,
    rows: int = 14,
    p_right: float = 0.5,
    save_path: str = "assets/galton_ball_counts.png"
) -> dict[int, float]:
    """Проводит симуляции для 100, 1000 и 10000 шариков и строит 3 субплота в grayscale (Задание 25)."""
    ball_counts = ball_counts or [100, 1000, 10000]
    n_bins = rows + 1
    indices = np.arange(n_bins)
    theo_probs, mu, sigma = calculate_theoretical_normal(n_bins, p_right=p_right)

    x_smooth = np.linspace(0, n_bins - 1, 300)
    y_smooth = norm.pdf(x_smooth, loc=mu, scale=sigma)

    fig, axes = plt.subplots(1, len(ball_counts), figsize=(15, 5.2), sharey=True, facecolor="#FFFFFF")
    mae_by_count: dict[int, float] = {}

    print("📊 === ВЛИЯНИЕ КОЛИЧЕСТВА ШАРИКОВ НА СХОДСТВО С НОРМАЛЬНЫМ РАСПРЕДЕЛЕНИЕМ ===")
    for idx, (ax, count) in enumerate(zip(axes, ball_counts)):
        bins = simulate_galton_board(num_balls=count, rows=rows, p_right=p_right, seed=42 + idx)
        emp_probs = normalize_bins(bins)
        mae = float(np.mean(np.abs(emp_probs - theo_probs)))
        mae_by_count[count] = mae
        print(f"   • N = {count:>5} шариков | Средняя абс. ошибка (MAE) от кривой Гаусса: {mae:.5f}")

        ax.set_facecolor("#F8F8F8")
        ax.bar(
            indices,
            emp_probs,
            color="#8C8C8C",
            edgecolor="#1A1A1A",
            linewidth=1.0,
            width=0.76,
            label="Эмпирическая" if idx == 0 else None,
            zorder=2
        )
        ax.plot(
            x_smooth,
            y_smooth,
            color="#111111",
            linewidth=2.2,
            label="Кривая Гаусса" if idx == 0 else None,
            zorder=4
        )

        ax.set_title(f"N = {count} шариков\n(MAE = {mae:.4f})", fontsize=11.5, fontweight="bold", color="#111111")
        ax.set_xlabel("Номер столбца", fontsize=10, fontweight="bold", color="#111111")
        if idx == 0:
            ax.set_ylabel("Эмпирическая вероятность", fontsize=10.5, fontweight="bold", color="#111111")
            ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#888888", fontsize=9)

        ax.set_xticks(indices[::2])
        ax.grid(axis="y", linestyle="--", linewidth=0.7, color="#CCCCCC", zorder=0)
        ax.tick_params(colors="#222222")
        for spine in ax.spines.values():
            spine.set_color("#424242")

    max_y = float(np.max(y_smooth)) * 1.28
    axes[0].set_ylim(0, max_y)

    fig.suptitle(
        "Сходимость распределения Доски Гальтона к кривой Гаусса при росте числа шариков (Grayscale)",
        fontsize=13.5,
        fontweight="bold",
        color="#111111",
        y=1.02
    )

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"\n📈 График с 3 субплотами (100, 1000, 10000 шариков) сохранён в {save_path}")
    return mae_by_count

def simulate_biased_galton_board(
    num_balls: int = 5000,
    rows: int = 14,
    p_right: float = 0.7,
    save_path: str = "assets/galton_biased_07.png"
) -> dict:
    """Моделирует смещённую Доску Гальтона (p_right=0.7) и строит гистограмму в grayscale (Задание 26)."""
    bins = simulate_galton_board(num_balls=num_balls, rows=rows, p_right=p_right, seed=42)
    emp_probs = normalize_bins(bins)
    n_bins = len(bins)
    indices = np.arange(n_bins)

    theo_probs, mu, sigma = calculate_theoretical_normal(n_bins, p_right=p_right)
    x_smooth = np.linspace(0, n_bins - 1, 300)
    y_smooth = norm.pdf(x_smooth, loc=mu, scale=sigma)

    # Для наглядности также считаем центр симметричной доски (p=0.5)
    mu_unbiased = rows * 0.5

    fig, ax = plt.subplots(figsize=(10.5, 6), facecolor="#FFFFFF")
    ax.set_facecolor("#F8F8F8")

    ax.bar(
        indices,
        emp_probs,
        color="#7A7A7A",
        edgecolor="#111111",
        linewidth=1.1,
        width=0.76,
        label=f"Смещённая доска (p = {p_right}, N = {num_balls})",
        zorder=2
    )
    ax.plot(
        x_smooth,
        y_smooth,
        color="#111111",
        linewidth=2.4,
        label=f"Теоретическая кривая (μ = {mu:.1f}, σ = {sigma:.2f})",
        zorder=4
    )
    ax.axvline(
        mu,
        color="#111111",
        linestyle="--",
        linewidth=1.5,
        label=f"Новый центр распределения (μ = {mu:.1f})",
        zorder=5
    )
    ax.axvline(
        mu_unbiased,
        color="#888888",
        linestyle=":",
        linewidth=1.5,
        label=f"Центр симметричной доски (μ₀ = {mu_unbiased:.1f})",
        zorder=3
    )

    max_y = max(float(np.max(emp_probs)), float(np.max(y_smooth)))
    ax.set_xticks(indices)
    ax.set_ylim(0, max_y * 1.22)
    ax.set_xlabel("Номер столбца (индекс корзины)", fontsize=11, fontweight="bold", color="#111111")
    ax.set_ylabel("Эмпирическая вероятность", fontsize=11, fontweight="bold", color="#111111")
    ax.set_title(
        f"Влияние смещения (Bias): Доска Гальтона при p_right = {p_right} (Grayscale)",
        fontsize=13,
        fontweight="bold",
        color="#111111",
        pad=14
    )
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color="#CCCCCC", zorder=0)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#888888", fontsize=9.2)
    ax.tick_params(colors="#222222")

    for spine in ax.spines.values():
        spine.set_color("#424242")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)

    print(f"🎯 Смещённая Доска Гальтона (p = {p_right}, N = {num_balls} шариков):")
    print(f"   • Средний индекс столбца (μ): {mu:.2f} (против {mu_unbiased:.1f} при p = 0.5)")
    print(f"   • Стандартное отклонение (σ): {sigma:.2f}")
    print(f"   • Итоговый массив bins: {bins.tolist()}")
    print(f"📊 Гистограмма смещённой доски сохранена в {save_path}")

    return {"bins": bins, "mu": mu, "sigma": sigma, "save_path": save_path}

def export_galton_to_csv(
    csv_path: str = "data/galton_simulation.csv",
    rows: int = 14
) -> "pd.DataFrame":
    """Сохраняет массивы bins, вероятности и параметры симуляций в CSV через pandas (Задание 27)."""
    import pandas as pd

    experiments = [
        {"experiment": "sym_100", "num_balls": 100, "p_right": 0.5, "seed": 42},
        {"experiment": "sym_1000", "num_balls": 1000, "p_right": 0.5, "seed": 42},
        {"experiment": "sym_10000", "num_balls": 10000, "p_right": 0.5, "seed": 44},
        {"experiment": "biased_5000", "num_balls": 5000, "p_right": 0.7, "seed": 42},
    ]

    records = []
    n_bins = rows + 1

    for exp in experiments:
        bins = simulate_galton_board(
            num_balls=exp["num_balls"],
            rows=rows,
            p_right=exp["p_right"],
            seed=exp["seed"],
        )
        emp_probs = normalize_bins(bins)
        theo_probs, mu, sigma = calculate_theoretical_normal(n_bins, p_right=exp["p_right"])

        for bin_idx in range(n_bins):
            records.append({
                "experiment": exp["experiment"],
                "num_balls": exp["num_balls"],
                "rows": rows,
                "p_right": exp["p_right"],
                "mu": round(mu, 4),
                "sigma": round(sigma, 4),
                "bin_index": bin_idx,
                "ball_count": int(bins[bin_idx]),
                "empirical_prob": round(float(emp_probs[bin_idx]), 6),
                "theoretical_prob": round(float(theo_probs[bin_idx]), 6),
                "abs_error": round(abs(float(emp_probs[bin_idx]) - float(theo_probs[bin_idx])), 6),
            })

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8")

    print(f"💾 Результаты симуляций Доски Гальтона ({len(df)} строк) сохранены в {csv_path}!")
    print("\n--- Первые 10 строк data/galton_simulation.csv ---")
    print(df.head(10).to_string(index=False))
    return df


# ==========================================================================
# Блок 3: Моделирование фейерверка
# ==========================================================================

def generate_firework_params(
    n_rockets: int = 50,
    seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Создаёт три одномерных массива размером N: heights (50-150 м), delays (0-10 с), spreads (10-30 м) (Задание 28)."""
    rng = np.random.default_rng(seed)

    heights = np.round(rng.uniform(50.0, 150.0, size=n_rockets), 2)
    delays = np.round(rng.uniform(0.0, 10.0, size=n_rockets), 2)
    spreads = np.round(rng.uniform(10.0, 30.0, size=n_rockets), 2)

    return heights, delays, spreads

def save_firework_params(
    heights: np.ndarray,
    delays: np.ndarray,
    spreads: np.ndarray,
    filepath: str = "data/fireworks_params.json"
) -> None:
    """Сохраняет массивы параметров фейерверка в JSON-файл."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    payload = {
        "heights": heights.tolist(),
        "delays": delays.tolist(),
        "spreads": spreads.tolist(),
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=4)

def load_firework_params(filepath: str = "data/fireworks_params.json") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Загружает массивы параметров фейерверка из JSON-файла."""
    if not os.path.exists(filepath):
        return generate_firework_params()
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return (
        np.array(data["heights"], dtype=float),
        np.array(data["delays"], dtype=float),
        np.array(data["spreads"], dtype=float),
    )

def analyze_height_safety(
    heights: np.ndarray,
    safe_limit: float = 120.0,
    danger_threshold_pct: float = 20.0
) -> dict:
    """Находит залпы выше safe_limit, выводит индексы/значения и предупреждение 'ОПАСНО' при >20% (Задание 29)."""
    unsafe_indices = np.where(heights > safe_limit)[0]
    unsafe_values = heights[unsafe_indices]
    total_count = len(heights)
    unsafe_count = len(unsafe_indices)
    unsafe_pct = (unsafe_count / total_count * 100.0) if total_count > 0 else 0.0
    is_dangerous = unsafe_pct > danger_threshold_pct

    print(f"🛡️ === АНАЛИЗ БЕЗОПАСНОСТИ ПО ВЫСОТЕ (ЛИМИТ: {safe_limit} М) ===")
    print(f"Всего залпов: {total_count} | Превышают лимит: {unsafe_count} ({unsafe_pct:.1f}%)")
    for idx, val in zip(unsafe_indices, unsafe_values):
        print(f"   • Залп #{int(idx):>2}: {val:.2f} м")

    if is_dangerous:
        print(f"\n🚨 ПРЕДУПРЕЖДЕНИЕ: ОПАСНО! Доля залпов выше {safe_limit} м составила {unsafe_pct:.1f}% (> {danger_threshold_pct:.0f}%).")
    else:
        print(f"\n✅ Статус: БЕЗОПАСНО. Доля превышений ({unsafe_pct:.1f}%) не превышает порог {danger_threshold_pct:.0f}%.")

    return {
        "safe_limit": safe_limit,
        "unsafe_indices": unsafe_indices.tolist(),
        "unsafe_values": unsafe_values.tolist(),
        "unsafe_percent": round(unsafe_pct, 2),
        "is_dangerous": is_dangerous,
    }

def analyze_spread_safety(
    spreads: np.ndarray,
    max_safe_spread: float = 25.0
) -> dict:
    """Помечает залпы с радиусом разлёта > 25 м как 'Требует увеличения дистанции' и считает их (Задание 30)."""
    statuses = [
        "Требует увеличения дистанции" if float(val) > max_safe_spread else "Норма"
        for val in spreads
    ]
    flagged_indices = [idx for idx, st in enumerate(statuses) if st == "Требует увеличения дистанции"]
    flagged_count = len(flagged_indices)

    print(f"📏 === АНАЛИЗ БЕЗОПАСНОСТИ ПО РАДИУСУ РАЗЛЁТА (ЛИМИТ: {max_safe_spread} М) ===")
    print(f"Всего залпов: {len(spreads)} | Помечено «Требует увеличения дистанции»: {flagged_count}\n")
    for idx in flagged_indices:
        print(f"   • Залп #{idx:>2}: радиус = {spreads[idx]:.2f} м -> [{statuses[idx]}]")

    return {
        "max_safe_spread": max_safe_spread,
        "statuses": statuses,
        "flagged_indices": flagged_indices,
        "flagged_count": flagged_count,
    }

def sync_sort_fireworks_by_delay(
    heights: np.ndarray,
    delays: np.ndarray,
    spreads: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Синхронно сортирует delays по возрастанию методом выбора, перемещая heights и spreads (Задание 31)."""
    h_sorted = np.array(heights, copy=True)
    d_sorted = np.array(delays, copy=True)
    s_sorted = np.array(spreads, copy=True)
    n = len(d_sorted)

    for i in range(n - 1):
        min_idx = i
        for j in range(i + 1, n):
            if d_sorted[j] < d_sorted[min_idx]:
                min_idx = j

        if min_idx != i:
            d_sorted[i], d_sorted[min_idx] = d_sorted[min_idx], d_sorted[i]
            h_sorted[i], h_sorted[min_idx] = h_sorted[min_idx], h_sorted[i]
            s_sorted[i], s_sorted[min_idx] = s_sorted[min_idx], s_sorted[i]

    return h_sorted, d_sorted, s_sorted

def plot_firework_trajectories(
    heights: np.ndarray,
    delays: np.ndarray,
    spreads: np.ndarray = None,
    safe_limit: float = 120.0,
    save_path: str = "assets/fireworks_trajectories.png"
) -> str:
    """Строит график залпов (X — delay, Y — height) с линией безопасной высоты в grayscale (Задание 32)."""
    import matplotlib.pyplot as plt

    safe_mask = heights <= safe_limit
    unsafe_mask = ~safe_mask

    fig, ax = plt.subplots(figsize=(10.5, 6), facecolor="#FFFFFF")
    ax.set_facecolor("#F8F8F8")

    # Вертикальные линии подъёма каждого залпа от земли (0 м) до точки взрыва
    for d, h in zip(delays, heights):
        ax.plot([d, d], [0, h], color="#CCCCCC", linewidth=0.9, zorder=1)

    # Безопасные залпы (<= 120 м)
    sizes_safe = (spreads[safe_mask] * 3.2) if spreads is not None else 60
    ax.scatter(
        delays[safe_mask],
        heights[safe_mask],
        s=sizes_safe,
        facecolor="#333333",
        edgecolor="#111111",
        linewidth=1.1,
        marker="o",
        label=f"Безопасные залпы (≤ {safe_limit:.0f} м): {int(np.sum(safe_mask))} шт.",
        zorder=3
    )

    # Залпы с превышением безопасной высоты (> 120 м)
    sizes_unsafe = (spreads[unsafe_mask] * 3.8) if spreads is not None else 85
    ax.scatter(
        delays[unsafe_mask],
        heights[unsafe_mask],
        s=sizes_unsafe,
        facecolor="#FFFFFF",
        edgecolor="#000000",
        linewidth=1.8,
        marker="^",
        label=f"Превышение лимита (> {safe_limit:.0f} м): {int(np.sum(unsafe_mask))} шт.",
        zorder=4
    )

    # Горизонтальная линия максимальной безопасной высоты
    ax.axhline(
        safe_limit,
        color="#111111",
        linestyle="--",
        linewidth=1.8,
        label=f"Максимальная безопасная высота ({safe_limit:.0f} м)",
        zorder=5
    )

    # Зона повышенного риска выше 120 м
    ax.axhspan(safe_limit, 165, color="#BDBDBD", alpha=0.22, zorder=0)

    ax.set_xlim(-0.4, 10.4)
    ax.set_ylim(0, 165)
    ax.set_xlabel("Время запуска / задержка, delay (с)", fontsize=11, fontweight="bold", color="#111111")
    ax.set_ylabel("Высота взрыва, height (м)", fontsize=11, fontweight="bold", color="#111111")
    ax.set_title(
        "График залпов фейерверка: время запуска и высота взрыва (Grayscale)",
        fontsize=13,
        fontweight="bold",
        color="#111111",
        pad=14
    )
    ax.grid(True, linestyle="--", linewidth=0.7, color="#CCCCCC", zorder=0)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#888888", fontsize=9.2)
    ax.tick_params(colors="#222222")

    for spine in ax.spines.values():
        spine.set_color("#424242")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"🎆 График траекторий и высот залпов (grayscale) сохранён в {save_path}")
    return save_path

def optimize_firework_show(
    heights: np.ndarray,
    delays: np.ndarray,
    spreads: np.ndarray,
    top_k: int = 10,
    safe_height: float = 120.0,
    safe_spread: float = 25.0,
    save_path: str = "data/fireworks_top10.json"
) -> list[dict]:
    """Выбирает из 50 залпов top_k самых высоких в пределах безопасности и выводит их в отсортированном виде (Задание 33)."""
    # 1. Фильтруем залпы в пределах безопасной высоты и безопасного радиуса разлёта
    safe_candidates = []
    for idx in range(len(heights)):
        h = float(heights[idx])
        d = float(delays[idx])
        s = float(spreads[idx])
        if h <= safe_height and s <= safe_spread:
            safe_candidates.append({
                "original_index": int(idx),
                "height": h,
                "delay": d,
                "spread": s
            })

    # Если при двойном фильтре кандидатов меньше top_k, оставляем фильтр по безопасной высоте
    if len(safe_candidates) < top_k:
        safe_candidates = [
            {
                "original_index": int(idx),
                "height": float(heights[idx]),
                "delay": float(delays[idx]),
                "spread": float(spreads[idx])
            }
            for idx in range(len(heights))
            if float(heights[idx]) <= safe_height
        ]

    # 2. Сортируем кандидатов по убыванию высоты (самые зрелищные — первыми) и берём top_k
    safe_candidates.sort(key=lambda item: item["height"], reverse=True)
    top_rockets = safe_candidates[:top_k]

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(top_rockets, f, ensure_ascii=False, indent=4)

    print(f"✨ === ОПТИМИЗАЦИЯ ШОУ: ТОП-{len(top_rockets)} САМЫХ ЗРЕЛИЩНЫХ БЕЗОПАСНЫХ ЗАЛПОВ ===")
    print(f"Критерии отбора: высота ≤ {safe_height:.0f} м, радиус разлёта ≤ {safe_spread:.0f} м (сортировка по высоте ↓)\n")
    print(f"{'Рейтинг':<8} | {'Индекс':<8} | {'Высота (м)':<12} | {'Задержка (с)':<14} | {'Радиус (м)':<12}")
    print("-" * 64)
    for rank, item in enumerate(top_rockets, 1):
        print(
            f"#{rank:<7} | #{item['original_index']:<7} | {item['height']:>8.2f} м   | "
            f"{item['delay']:>10.2f} с   | {item['spread']:>8.2f} м"
        )
    print(f"\n💾 Оптимальный набор из {len(top_rockets)} залпов сохранён в {save_path}")
    return top_rockets

def generate_statistical_report(
    heights: np.ndarray,
    spreads: np.ndarray,
    csv_path: str = "data/fireworks_stats_report.csv"
) -> "pd.DataFrame":
    """Вычисляет медиану, стандартное отклонение и дисперсию для heights и spreads в таблице Pandas (Задание 34)."""
    import pandas as pd

    rows = [
        {
            "Параметр": "heights (Высота взрыва, м)",
            "Медиана": round(float(np.median(heights)), 2),
            "Стандартное отклонение": round(float(np.std(heights, ddof=1)), 2),
            "Дисперсия": round(float(np.var(heights, ddof=1)), 2),
            "Минимум": round(float(np.min(heights)), 2),
            "Максимум": round(float(np.max(heights)), 2),
        },
        {
            "Параметр": "spreads (Радиус разлёта, м)",
            "Медиана": round(float(np.median(spreads)), 2),
            "Стандартное отклонение": round(float(np.std(spreads, ddof=1)), 2),
            "Дисперсия": round(float(np.var(spreads, ddof=1)), 2),
            "Минимум": round(float(np.min(spreads)), 2),
            "Максимум": round(float(np.max(spreads)), 2),
        }
    ]

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8")

    print("📊 === СТАТИСТИЧЕСКИЙ ОТЧЁТ ПО ПАРАМЕТРАМ ФЕЙЕРВЕРКА (PANDAS) ===")
    print(df.to_string(index=False))
    print(f"\n💾 Таблица статистического отчёта сохранена в {csv_path}")
    return df

def launch_interactive_safety_widget(filepath: str = "data/fireworks_params.json") -> None:
    """Создаёт интерактивный ползунок ipywidgets для изменения безопасной высоты и пересчёта опасных залпов (Задание 35)."""
    import ipywidgets as widgets
    from IPython.display import display
    import matplotlib.pyplot as plt

    heights, delays, spreads = load_firework_params(filepath)

    slider = widgets.IntSlider(
        value=120,
        min=50,
        max=150,
        step=1,
        description="Макс. высота (м):",
        style={"description_width": "initial"},
        layout=widgets.Layout(width="520px"),
        continuous_update=True
    )

    def on_limit_change(safe_limit: int) -> None:
        unsafe_indices = np.where(heights > safe_limit)[0]
        total_count = len(heights)
        unsafe_count = len(unsafe_indices)
        unsafe_pct = (unsafe_count / total_count * 100.0) if total_count > 0 else 0.0

        print(f"🛡️ Максимальная безопасная высота: {safe_limit} м")
        print(f"📊 Количество опасных залпов: {unsafe_count} из {total_count} ({unsafe_pct:.1f}%)")
        if unsafe_pct > 20.0:
            print(f"🚨 ПРЕДУПРЕЖДЕНИЕ: ОПАСНО! Доля опасных залпов превышает 20%.")
        else:
            print(f"✅ Статус: БЕЗОПАСНО (доля опасных залпов ≤ 20%).")

        if unsafe_count > 0:
            print(f"📋 Индексы опасных залпов: {unsafe_indices.tolist()}")

        safe_mask = heights <= safe_limit
        unsafe_mask = ~safe_mask

        fig, ax = plt.subplots(figsize=(9.5, 4.5), facecolor="#FFFFFF")
        ax.set_facecolor("#F8F8F8")

        ax.scatter(
            delays[safe_mask],
            heights[safe_mask],
            s=spreads[safe_mask] * 3.0,
            facecolor="#333333",
            edgecolor="#111111",
            marker="o",
            label=f"Безопасные (≤ {safe_limit} м): {int(np.sum(safe_mask))}",
            zorder=3
        )
        ax.scatter(
            delays[unsafe_mask],
            heights[unsafe_mask],
            s=spreads[unsafe_mask] * 3.6,
            facecolor="#FFFFFF",
            edgecolor="#000000",
            linewidth=1.8,
            marker="^",
            label=f"Опасные (> {safe_limit} м): {unsafe_count}",
            zorder=4
        )
        ax.axhline(
            safe_limit,
            color="#111111",
            linestyle="--",
            linewidth=1.8,
            label=f"Порог безопасности ({safe_limit} м)",
            zorder=5
        )
        ax.axhspan(safe_limit, 165, color="#BDBDBD", alpha=0.22, zorder=0)

        ax.set_xlim(-0.4, 10.4)
        ax.set_ylim(0, 165)
        ax.set_xlabel("Время запуска, delay (с)", fontsize=10, fontweight="bold", color="#111111")
        ax.set_ylabel("Высота взрыва, height (м)", fontsize=10, fontweight="bold", color="#111111")
        ax.set_title("Интерактивный анализ безопасности залпов (Grayscale)", fontsize=11.5, fontweight="bold", color="#111111")
        ax.grid(True, linestyle="--", linewidth=0.7, color="#CCCCCC", zorder=0)
        ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#888888", fontsize=8.8)
        plt.tight_layout()
        plt.show()

    ui = widgets.interactive(on_limit_change, safe_limit=slider)
    display(ui)

def save_final_safety_report(
    heights: np.ndarray,
    delays: np.ndarray,
    spreads: np.ndarray,
    safe_height: float = 120.0,
    safe_spread: float = 25.0,
    csv_path: str = "data/safety_report.csv"
) -> "pd.DataFrame":
    """Сохраняет итоговый отчёт о безопасности (таблицу из Задания 34 + опасные залпы) в CSV (Задание 36)."""
    import pandas as pd

    # 1. Статистическая таблица из Задания 34
    stats_df = generate_statistical_report(
        heights,
        spreads,
        csv_path="data/fireworks_stats_report.csv"
    )
    stats_df.insert(0, "Раздел отчёта", "Статистика параметров (Задание 34)")

    # 2. Список всех опасных залпов (высота > 120 м или радиус разлёта > 25 м)
    dangerous_rows = []
    for idx in range(len(heights)):
        h = float(heights[idx])
        d = float(delays[idx])
        s = float(spreads[idx])

        reasons = []
        if h > safe_height:
            reasons.append(f"Высота > {safe_height:.0f} м")
        if s > safe_spread:
            reasons.append(f"Радиус > {safe_spread:.0f} м")

        if reasons:
            dangerous_rows.append({
                "Раздел отчёта": "Опасный залп",
                "Параметр": f"Залп #{idx}",
                "Индекс залпа": int(idx),
                "Высота (м)": round(h, 2),
                "Задержка (с)": round(d, 2),
                "Радиус разлёта (м)": round(s, 2),
                "Статус / Причина": "; ".join(reasons)
            })

    danger_df = pd.DataFrame(dangerous_rows)

    # Объединяем статистику и список опасных залпов в единую таблицу CSV
    final_df = pd.concat([stats_df, danger_df], ignore_index=True)

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    final_df.to_csv(csv_path, index=False, encoding="utf-8")

    print(f"\n📋 === ИТОГОВЫЙ ОТЧЁТ О БЕЗОПАСНОСТИ СОХРАНЁН В {csv_path} ===")
    print(f"Всего опасных залпов в отчёте: {len(danger_df)} из {len(heights)}")
    return final_df


# ==========================================================================
# Блок 4: Векторизация с NumPy
# ==========================================================================

def sum_python_loop(arr: np.ndarray | list) -> int:
    """Вычисляет сумму элементов массива с помощью цикла Python."""
    total = 0
    for x in arr:
        total += int(x)
    return total

def max_python_loop(arr: np.ndarray | list) -> int:
    """Находит максимальный элемент массива с помощью цикла Python."""
    max_val = int(arr[0])
    for x in arr:
        val = int(x)
        if val > max_val:
            max_val = val
    return max_val

def filter_even_python_loop(arr: np.ndarray | list) -> list[int]:
    """Фильтрует чётные элементы массива с помощью цикла Python."""
    evens = []
    for x in arr:
        val = int(x)
        if val % 2 == 0:
            evens.append(val)
    return evens

def sum_numpy_vec(arr: np.ndarray) -> int:
    """Вычисляет сумму элементов с помощью векторной операции np.sum()."""
    return int(np.sum(arr))

def max_numpy_vec(arr: np.ndarray) -> int:
    """Находит максимальный элемент с помощью векторной операции np.max()."""
    return int(np.max(arr))

def filter_even_numpy_vec(arr: np.ndarray) -> np.ndarray:
    """Фильтрует чётные элементы с помощью булевой маски NumPy."""
    return arr[arr % 2 == 0]

def benchmark_vectorization(
    size: int = 1_000_000,
    seed: int = 42,
    save_path: str = "data/vectorization_benchmark.json"
) -> list[dict]:
    """Сравнивает время выполнения циклов Python и векторных операций NumPy на массиве из 1 000 000 элементов (Задание 37)."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(-10_000, 10_001, size=size, dtype=np.int64)
    py_list = arr.tolist()

    tasks = [
        ("Сумма элементов (sum)", sum_python_loop, sum_numpy_vec),
        ("Поиск максимума (max)", max_python_loop, max_numpy_vec),
        ("Фильтрация чётных (filter)", filter_even_python_loop, filter_even_numpy_vec),
    ]

    results = []
    print(f"⚡ === СРАВНЕНИЕ СКОРОСТИ: ЦИКЛЫ PYTHON VS ВЕКТОРИЗАЦИЯ NUMPY (N = {size:,}) ===\n")
    print(f"{'Операция':<28} | {'Цикл Python (мс)':<18} | {'NumPy (мс)':<14} | {'Ускорение':<14}")
    print("-" * 82)

    for label, py_func, np_func in tasks:
        # Замер цикла Python
        t0 = time.perf_counter()
        res_py = py_func(py_list)
        py_ms = (time.perf_counter() - t0) * 1000.0

        # Замер векторной операции NumPy (усредняем по 10 запускам для высокой точности)
        repeats = 10
        t1 = time.perf_counter()
        for _ in range(repeats):
            res_np = np_func(arr)
        np_ms = ((time.perf_counter() - t1) / repeats) * 1000.0

        # Проверяем эквивалентность результатов
        if isinstance(res_np, np.ndarray):
            assert len(res_py) == len(res_np)
        else:
            assert res_py == res_np

        speedup = py_ms / np_ms if np_ms > 0 else 0.0
        print(f"{label:<28} | {py_ms:>14.3f} мс  | {np_ms:>10.3f} мс  | в {speedup:>6.1f}× раз")

        results.append({
            "operation": label,
            "array_size": size,
            "python_loop_ms": round(py_ms, 4),
            "numpy_vectorized_ms": round(np_ms, 4),
            "speedup_factor": round(speedup, 1),
        })

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"\n💾 Результаты замеров сохранены в {save_path}")
    return results

if __name__ == "__main__":
    arr = generate_random_array(size=20, low=-50, high=50)
    bins = simulate_galton_board(num_balls=500, rows=10)
    heights, delays, spreads = generate_firework_params(n_rockets=20)
    print(f"✅ Модуль array_utils.py проверен: массив ({len(arr)}), Доска Гальтона ({int(np.sum(bins))}), залпов ({len(heights)}).")
