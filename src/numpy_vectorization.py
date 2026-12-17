"""Модуль векторизации вычислений с NumPy и сравнения скорости с циклами Python (Задание 37)."""

import json
import os
import time
import numpy as np

# 1. Реализации на классических циклах Python (аналог Блока 1)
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

# 2. Векторные реализации на базе NumPy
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
    benchmark_vectorization(size=1_000_000)
