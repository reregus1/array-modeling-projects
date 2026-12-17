"""Модуль базовых операций с одномерными массивами (Блок 1)."""

import json
import os
import numpy as np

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

if __name__ == "__main__":
    arr_50 = load_array_json("data/array_50.json")
    total, average = calculate_sum_and_mean(arr_50)

    print(f"📊 Анализ массива из Задания 1 ({len(arr_50)} элементов):")
    print(f"   • Сумма элементов:          {int(total) if total.is_integer() else total}")
    print(f"   • Среднее арифметическое:   {average:.2f}")
