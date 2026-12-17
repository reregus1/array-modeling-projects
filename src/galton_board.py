"""Модуль вероятностного моделирования Доски Гальтона (Блок 2)."""

import json
import os
import random
import numpy as np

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

def save_bins_json(bins: np.ndarray, filepath: str = "data/galton_bins_1000.json") -> None:
    """Сохраняет результаты распределения по столбцам в JSON-файл."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(bins.tolist(), f, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    M = 14
    N = M + 1
    BALLS = 1000

    bins = simulate_galton_board(num_balls=BALLS, rows=M, p_right=0.5, seed=42)
    save_bins_json(bins, "data/galton_bins_1000.json")

    print(f"🎯 Массовая симуляция Доски Гальтона ({BALLS} шариков, M = {M} рядов, N = {N} столбцов):")
    print(f"   • Итоговый массив bins:\n{bins}")
    print(f"   • Контрольная сумма шариков в корзинах: {int(np.sum(bins))}")
