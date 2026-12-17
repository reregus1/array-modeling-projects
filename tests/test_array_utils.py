"""Модульные тесты для проверки функций поиска и сортировки (Задание 39)."""

import os
import sys
import unittest
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.array_utils import (
    binary_search,
    bubble_sort_visualized,
    insertion_sort,
    linear_search,
    selection_sort,
    sync_sort_fireworks_by_delay,
)


class TestSearchAndSorting(unittest.TestCase):
    """Набор модульных тестов для алгоритмов поиска и сортировки."""

    def test_linear_search(self) -> None:
        """Тест 1: Проверка линейного поиска существующих и отсутствующих элементов."""
        arr = [15, -4, 42, 0, -4, 99]
        self.assertEqual(linear_search(arr, 42), 2)
        self.assertEqual(linear_search(arr, -4), 1)   # первое вхождение
        self.assertEqual(linear_search(arr, 777), -1) # элемент отсутствует

    def test_binary_search(self) -> None:
        """Тест 2: Проверка бинарного поиска в отсортированном массиве."""
        sorted_arr = [-50, -12, 0, 7, 19, 34, 88, 100]
        idx_found, steps_found = binary_search(sorted_arr, 34)
        idx_missing, steps_missing = binary_search(sorted_arr, 25)

        self.assertEqual(idx_found, 5)
        self.assertGreaterEqual(steps_found, 1)
        self.assertEqual(idx_missing, -1)
        self.assertLessEqual(steps_missing, 4)

    def test_bubble_sort(self) -> None:
        """Тест 3: Проверка пузырьковой сортировки на отрицательных числах и дубликатах."""
        raw = [12, -5, 0, 12, -20, 7, 3]
        expected = [-20, -5, 0, 3, 7, 12, 12]
        self.assertListEqual(bubble_sort_visualized(raw, verbose=False), expected)
        self.assertListEqual(bubble_sort_visualized([], verbose=False), [])

    def test_selection_and_insertion_sort(self) -> None:
        """Тест 4: Проверка сортировки выбором и сортировки вставками."""
        raw = [64, 25, -12, 22, 11, 0, -12]
        expected = sorted(raw)

        self.assertListEqual(selection_sort(raw, verbose=False), expected)
        self.assertListEqual(insertion_sort(raw, verbose=False), expected)

    def test_sync_sort_fireworks(self) -> None:
        """Тест 5: Проверка синхронной сортировки массивов heights, delays и spreads."""
        heights = np.array([100.0, 60.0, 140.0])
        delays = np.array([5.5, 1.2, 8.0])
        spreads = np.array([20.0, 12.0, 28.0])

        h_s, d_s, s_s = sync_sort_fireworks_by_delay(heights, delays, spreads)

        self.assertListEqual(d_s.tolist(), [1.2, 5.5, 8.0])
        self.assertListEqual(h_s.tolist(), [60.0, 100.0, 140.0])
        self.assertListEqual(s_s.tolist(), [12.0, 20.0, 28.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
