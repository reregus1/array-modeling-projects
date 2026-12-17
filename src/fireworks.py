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



def load_firework_params(filepath: str = "data/fireworks_params.json") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Загружает массивы параметров фейерверка из JSON-файла."""
    if not os.path.exists(filepath):
        return generate_firework_params()
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return (
        np.array(data["heights"], dtype=float),
        np.array(data["delays"], dtype=float),
        np.array(data["spreads"], dtype=float),
    )

def analyze_height_safety(
    heights: np.ndarray,
    safe_limit: float = 120.0,
    danger_threshold_pct: float = 20.0
) -> dict:
    """Находит залпы выше safe_limit, выводит индексы/значения и предупреждение 'ОПАСНО' при >20% (Задание 29)."""
    unsafe_indices = np.where(heights > safe_limit)[0]
    unsafe_values = heights[unsafe_indices]
    total_count = len(heights)
    unsafe_count = len(unsafe_indices)
    unsafe_pct = (unsafe_count / total_count * 100.0) if total_count > 0 else 0.0
    is_dangerous = unsafe_pct > danger_threshold_pct

    print(f"🛡️ === АНАЛИЗ БЕЗОПАСНОСТИ ПО ВЫСОТЕ (ЛИМИТ: {safe_limit} М) ===")
    print(f"Всего залпов: {total_count} | Превышают лимит: {unsafe_count} ({unsafe_pct:.1f}%)")
    print("\n📋 Залпы с превышением безопасной высоты (индекс -> высота):")
    for idx, val in zip(unsafe_indices, unsafe_values):
        print(f"   • Залп #{int(idx):>2}: {val:.2f} м")

    if is_dangerous:
        print(f"\n🚨 ПРЕДУПРЕЖДЕНИЕ: ОПАСНО! Доля залпов выше {safe_limit} м составила {unsafe_pct:.1f}% (> {danger_threshold_pct:.0f}%).")
    else:
        print(f"\n✅ Статус: БЕЗОПАСНО. Доля превышений ({unsafe_pct:.1f}%) не превышает порог {danger_threshold_pct:.0f}%.")

    return {
        "safe_limit": safe_limit,
        "unsafe_indices": unsafe_indices.tolist(),
        "unsafe_values": unsafe_values.tolist(),
        "unsafe_percent": round(unsafe_pct, 2),
        "is_dangerous": is_dangerous,
    }


if __name__ == "__main__":
    heights, delays, spreads = load_firework_params("data/fireworks_params.json")
    analyze_height_safety(heights, safe_limit=120.0, danger_threshold_pct=20.0)
