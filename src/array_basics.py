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


if __name__ == "__main__":
    demo = [15, 42, 7, 42, 29, 38, 11]
    print(f"🧪 Проверка на примере {demo}: второй максимум = {find_second_maximum(demo)}")

    arr_50 = load_array_json("data/array_50.json")
    second_max_50 = find_second_maximum(arr_50)
    print(f"\n🥈 Поиск второго максимального элемента в массиве из Задания 1 за один проход O(N):")
    print(f"   • Второй по величине элемент: {second_max_50}")
