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

def save_array_json(arr: np.ndarray, filepath: str) -> None:
    """Сохраняет одномерный массив в JSON-файл."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(arr.tolist(), f, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    formula_arr = generate_formula_array(size=20)
    save_array_json(formula_arr, "data/formula_array.json")

    print("📐 Массив из 20 элементов по формуле a[i] = i^2 - 5*i + 3:")
    print(formula_arr)
    print("\n📋 Поэлементный вывод (индекс -> значение):")
    for idx, val in enumerate(formula_arr):
        print(f"   a[{idx:>2}] = {val:>4}")
