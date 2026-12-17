"""Модуль базовых операций с одномерными массивами (Блок 1)."""

import json
import os
import numpy as np

def generate_random_array(size: int = 50, low: int = -100, high: int = 100, seed: int = 42) -> np.ndarray:
    """Создаёт одномерный массив заданного размера со случайными целыми числами [low, high]."""
    rng = np.random.default_rng(seed)
    return rng.integers(low, high + 1, size=size)

def save_array_json(arr: np.ndarray, filepath: str = "data/array_50.json") -> None:
    """Сохраняет одномерный массив в JSON-файл."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(arr.tolist(), f, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    arr = generate_random_array(size=50, low=-100, high=100)
    save_array_json(arr, "data/array_50.json")

    print(f"📊 Сгенерирован одномерный массив из {len(arr)} элементов (от -100 до 100):")
    print(arr)
    print(f"\n🔹 Первые 10 элементов (arr[:10]):\n{arr[:10]}")
    print(f"\n🔸 Последние 10 элементов (arr[-10:]):\n{arr[-10:]}")
