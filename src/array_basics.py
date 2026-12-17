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
    existing_target = int(arr_50[15])
    missing_target = 999

    idx_found = linear_search(arr_50, existing_target)
    idx_missing = linear_search(arr_50, missing_target)

    print("🔎 Тестирование функции линейного поиска:")
    print(f"   • Поиск числа {existing_target:>4} (есть в массиве): индекс = {idx_found}")
    print(f"   • Поиск числа {missing_target:>4} (нет в массиве):  индекс = {idx_missing}")
