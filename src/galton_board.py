"""Модуль вероятностного моделирования Доски Гальтона (Блок 2)."""

import numpy as np

def create_bins(n_bins: int = 15) -> np.ndarray:
    """Создаёт одномерный массив bins размером N (количество столбцов внизу), заполненный нулями (Задание 19)."""
    if n_bins <= 0:
        raise ValueError("Количество столбцов N должно быть положительным целым числом.")
    return np.zeros(n_bins, dtype=int)

if __name__ == "__main__":
    N = 15
    bins = create_bins(N)
    print(f"🎯 Инициализирован массив корзин bins размером N = {N}:")
    print(f"   • Тип данных: {bins.dtype}")
    print(f"   • Форма:      {bins.shape}")
    print(f"   • Содержимое: {bins}")
