"""Модуль физического и стохастического моделирования фейерверка (Блок 3)."""

import json
import os
import numpy as np

def generate_firework_params(
    n_rockets: int = 50,
    seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Создаёт три одномерных массива размером N: heights (50-150 м), delays (0-10 с), spreads (10-30 м) (Задание 28)."""
    rng = np.random.default_rng(seed)

    heights = np.round(rng.uniform(50.0, 150.0, size=n_rockets), 2)
    delays = np.round(rng.uniform(0.0, 10.0, size=n_rockets), 2)
    spreads = np.round(rng.uniform(10.0, 30.0, size=n_rockets), 2)

    return heights, delays, spreads

def save_firework_params(
    heights: np.ndarray,
    delays: np.ndarray,
    spreads: np.ndarray,
    filepath: str = "data/fireworks_params.json"
) -> None:
    """Сохраняет массивы параметров фейерверка в JSON-файл."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    payload = {
        "heights": heights.tolist(),
        "delays": delays.tolist(),
        "spreads": spreads.tolist(),
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    heights, delays, spreads = generate_firework_params(n_rockets=50, seed=42)
    save_firework_params(heights, delays, spreads, "data/fireworks_params.json")

    print(f"🎆 Сгенерированы параметры для {len(heights)} зарядов фейерверка:")
    print(f"\n1. heights (высота взрыва, 50–150 м):\n{heights}")
    print(f"\n2. delays (задержка запуска, 0–10 с):\n{delays}")
    print(f"\n3. spreads (радиус разлёта, 10–30 м):\n{spreads}")
    print("\n💾 Параметры сохранены в data/fireworks_params.json")
