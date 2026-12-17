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

def analyze_spread_safety(
    spreads: np.ndarray,
    max_safe_spread: float = 25.0
) -> dict:
    """Помечает залпы с радиусом разлёта > 25 м как 'Требует увеличения дистанции' и считает их (Задание 30)."""
    statuses = [
        "Требует увеличения дистанции" if float(val) > max_safe_spread else "Норма"
        for val in spreads
    ]
    flagged_indices = [idx for idx, st in enumerate(statuses) if st == "Требует увеличения дистанции"]
    flagged_count = len(flagged_indices)

    print(f"📏 === АНАЛИЗ БЕЗОПАСНОСТИ ПО РАДИУСУ РАЗЛЁТА (ЛИМИТ: {max_safe_spread} М) ===")
    print(f"Всего залпов: {len(spreads)} | Помечено «Требует увеличения дистанции»: {flagged_count}\n")
    for idx in flagged_indices:
        print(f"   • Залп #{idx:>2}: радиус = {spreads[idx]:.2f} м -> [{statuses[idx]}]")

    return {
        "max_safe_spread": max_safe_spread,
        "statuses": statuses,
        "flagged_indices": flagged_indices,
        "flagged_count": flagged_count,
    }

def sync_sort_fireworks_by_delay(
    heights: np.ndarray,
    delays: np.ndarray,
    spreads: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Синхронно сортирует delays по возрастанию методом выбора, перемещая heights и spreads (Задание 31)."""
    h_sorted = np.array(heights, copy=True)
    d_sorted = np.array(delays, copy=True)
    s_sorted = np.array(spreads, copy=True)
    n = len(d_sorted)

    for i in range(n - 1):
        min_idx = i
        for j in range(i + 1, n):
            if d_sorted[j] < d_sorted[min_idx]:
                min_idx = j

        if min_idx != i:
            d_sorted[i], d_sorted[min_idx] = d_sorted[min_idx], d_sorted[i]
            h_sorted[i], h_sorted[min_idx] = h_sorted[min_idx], h_sorted[i]
            s_sorted[i], s_sorted[min_idx] = s_sorted[min_idx], s_sorted[i]

    return h_sorted, d_sorted, s_sorted

if __name__ == "__main__":
    heights, delays, spreads = load_firework_params("data/fireworks_params.json")
    h_sorted, d_sorted, s_sorted = sync_sort_fireworks_by_delay(heights, delays, spreads)
    save_firework_params(h_sorted, d_sorted, s_sorted, "data/fireworks_sorted.json")

    print("⏱️ === СИНХРОННАЯ СОРТИРОВКА ЗАЛПОВ ПО ВРЕМЕНИ ЗАПУСКА (SELECTION SORT) ===")
    print(f"{'Порядок':<8} | {'Задержка (с)':<14} | {'Высота (м)':<12} | {'Радиус (м)':<12}")
    print("-" * 54)
    for idx in range(12):
        print(f"#{idx + 1:<7} | {d_sorted[idx]:>10.2f} с   | {h_sorted[idx]:>8.2f} м   | {s_sorted[idx]:>8.2f} м")
    print("...")
    print(f"#{len(d_sorted):<7} | {d_sorted[-1]:>10.2f} с   | {h_sorted[-1]:>8.2f} м   | {s_sorted[-1]:>8.2f} м")
    print("\n💾 Отсортированные массивы сохранены в data/fireworks_sorted.json")
