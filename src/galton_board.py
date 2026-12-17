"""Модуль вероятностного моделирования Доски Гальтона (Блок 2)."""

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

if __name__ == "__main__":
    M = 14
    N = M + 1  # Количество столбцов внизу: от 0 до M
    bins = create_bins(N)

    print(f"🎯 Тестирование падения одиночных шариков через M = {M} рядов гвоздей (столбцов N = {N}):")
    for ball_num in range(1, 6):
        col_idx = simulate_single_ball(rows=M)
        bins[col_idx] += 1
        print(f"   • Шарик #{ball_num}: упал в столбец с индексом {col_idx}")

    print(f"\n📊 Состояние массива bins после 5 тестовых бросков:\n{bins}")
