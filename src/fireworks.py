"""Модуль физического и стохастического моделирования фейерверка (Блок 3)."""

import json
import os
import numpy as np
import pandas as pd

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



def plot_firework_trajectories(
    heights: np.ndarray,
    delays: np.ndarray,
    spreads: np.ndarray = None,
    safe_limit: float = 120.0,
    save_path: str = "assets/fireworks_trajectories.png"
) -> str:
    """Строит график залпов (X — delay, Y — height) с линией безопасной высоты в grayscale (Задание 32)."""
    import matplotlib.pyplot as plt

    safe_mask = heights <= safe_limit
    unsafe_mask = ~safe_mask

    fig, ax = plt.subplots(figsize=(10.5, 6), facecolor="#FFFFFF")
    ax.set_facecolor("#F8F8F8")

    # Вертикальные линии подъёма каждого залпа от земли (0 м) до точки взрыва
    for d, h in zip(delays, heights):
        ax.plot([d, d], [0, h], color="#CCCCCC", linewidth=0.9, zorder=1)

    # Безопасные залпы (<= 120 м)
    sizes_safe = (spreads[safe_mask] * 3.2) if spreads is not None else 60
    ax.scatter(
        delays[safe_mask],
        heights[safe_mask],
        s=sizes_safe,
        facecolor="#333333",
        edgecolor="#111111",
        linewidth=1.1,
        marker="o",
        label=f"Безопасные залпы (≤ {safe_limit:.0f} м): {int(np.sum(safe_mask))} шт.",
        zorder=3
    )

    # Залпы с превышением безопасной высоты (> 120 м)
    sizes_unsafe = (spreads[unsafe_mask] * 3.8) if spreads is not None else 85
    ax.scatter(
        delays[unsafe_mask],
        heights[unsafe_mask],
        s=sizes_unsafe,
        facecolor="#FFFFFF",
        edgecolor="#000000",
        linewidth=1.8,
        marker="^",
        label=f"Превышение лимита (> {safe_limit:.0f} м): {int(np.sum(unsafe_mask))} шт.",
        zorder=4
    )

    # Горизонтальная линия максимальной безопасной высоты
    ax.axhline(
        safe_limit,
        color="#111111",
        linestyle="--",
        linewidth=1.8,
        label=f"Максимальная безопасная высота ({safe_limit:.0f} м)",
        zorder=5
    )

    # Зона повышенного риска выше 120 м
    ax.axhspan(safe_limit, 165, color="#BDBDBD", alpha=0.22, zorder=0)

    ax.set_xlim(-0.4, 10.4)
    ax.set_ylim(0, 165)
    ax.set_xlabel("Время запуска / задержка, delay (с)", fontsize=11, fontweight="bold", color="#111111")
    ax.set_ylabel("Высота взрыва, height (м)", fontsize=11, fontweight="bold", color="#111111")
    ax.set_title(
        "График залпов фейерверка: время запуска и высота взрыва (Grayscale)",
        fontsize=13,
        fontweight="bold",
        color="#111111",
        pad=14
    )
    ax.grid(True, linestyle="--", linewidth=0.7, color="#CCCCCC", zorder=0)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#888888", fontsize=9.2)
    ax.tick_params(colors="#222222")

    for spine in ax.spines.values():
        spine.set_color("#424242")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"🎆 График траекторий и высот залпов (grayscale) сохранён в {save_path}")
    return save_path




def optimize_firework_show(
    heights: np.ndarray,
    delays: np.ndarray,
    spreads: np.ndarray,
    top_k: int = 10,
    safe_height: float = 120.0,
    safe_spread: float = 25.0,
    save_path: str = "data/fireworks_top10.json"
) -> list[dict]:
    """Выбирает из 50 залпов top_k самых высоких в пределах безопасности и выводит их в отсортированном виде (Задание 33)."""
    # 1. Фильтруем залпы в пределах безопасной высоты и безопасного радиуса разлёта
    safe_candidates = []
    for idx in range(len(heights)):
        h = float(heights[idx])
        d = float(delays[idx])
        s = float(spreads[idx])
        if h <= safe_height and s <= safe_spread:
            safe_candidates.append({
                "original_index": int(idx),
                "height": h,
                "delay": d,
                "spread": s
            })

    # Если при двойном фильтре кандидатов меньше top_k, оставляем фильтр по безопасной высоте
    if len(safe_candidates) < top_k:
        safe_candidates = [
            {
                "original_index": int(idx),
                "height": float(heights[idx]),
                "delay": float(delays[idx]),
                "spread": float(spreads[idx])
            }
            for idx in range(len(heights))
            if float(heights[idx]) <= safe_height
        ]

    # 2. Сортируем кандидатов по убыванию высоты (самые зрелищные — первыми) и берём top_k
    safe_candidates.sort(key=lambda item: item["height"], reverse=True)
    top_rockets = safe_candidates[:top_k]

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(top_rockets, f, ensure_ascii=False, indent=4)

    print(f"✨ === ОПТИМИЗАЦИЯ ШОУ: ТОП-{len(top_rockets)} САМЫХ ЗРЕЛИЩНЫХ БЕЗОПАСНЫХ ЗАЛПОВ ===")
    print(f"Критерии отбора: высота ≤ {safe_height:.0f} м, радиус разлёта ≤ {safe_spread:.0f} м (сортировка по высоте ↓)\n")
    print(f"{'Рейтинг':<8} | {'Индекс':<8} | {'Высота (м)':<12} | {'Задержка (с)':<14} | {'Радиус (м)':<12}")
    print("-" * 64)
    for rank, item in enumerate(top_rockets, 1):
        print(
            f"#{rank:<7} | #{item['original_index']:<7} | {item['height']:>8.2f} м   | "
            f"{item['delay']:>10.2f} с   | {item['spread']:>8.2f} м"
        )
    print(f"\n💾 Оптимальный набор из {len(top_rockets)} залпов сохранён в {save_path}")
    return top_rockets




def generate_statistical_report(
    heights: np.ndarray,
    spreads: np.ndarray,
    csv_path: str = "data/fireworks_stats_report.csv"
) -> "pd.DataFrame":
    """Вычисляет медиану, стандартное отклонение и дисперсию для heights и spreads в таблице Pandas (Задание 34)."""
    import pandas as pd

    rows = [
        {
            "Параметр": "heights (Высота взрыва, м)",
            "Медиана": round(float(np.median(heights)), 2),
            "Стандартное отклонение": round(float(np.std(heights, ddof=1)), 2),
            "Дисперсия": round(float(np.var(heights, ddof=1)), 2),
            "Минимум": round(float(np.min(heights)), 2),
            "Максимум": round(float(np.max(heights)), 2),
        },
        {
            "Параметр": "spreads (Радиус разлёта, м)",
            "Медиана": round(float(np.median(spreads)), 2),
            "Стандартное отклонение": round(float(np.std(spreads, ddof=1)), 2),
            "Дисперсия": round(float(np.var(spreads, ddof=1)), 2),
            "Минимум": round(float(np.min(spreads)), 2),
            "Максимум": round(float(np.max(spreads)), 2),
        }
    ]

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8")

    print("📊 === СТАТИСТИЧЕСКИЙ ОТЧЁТ ПО ПАРАМЕТРАМ ФЕЙЕРВЕРКА (PANDAS) ===")
    print(df.to_string(index=False))
    print(f"\n💾 Таблица статистического отчёта сохранена в {csv_path}")
    return df




def launch_interactive_safety_widget(filepath: str = "data/fireworks_params.json") -> None:
    """Создаёт интерактивный ползунок ipywidgets для изменения безопасной высоты и пересчёта опасных залпов (Задание 35)."""
    import ipywidgets as widgets
    from IPython.display import display
    import matplotlib.pyplot as plt

    heights, delays, spreads = load_firework_params(filepath)

    slider = widgets.IntSlider(
        value=120,
        min=50,
        max=150,
        step=1,
        description="Макс. высота (м):",
        style={"description_width": "initial"},
        layout=widgets.Layout(width="520px"),
        continuous_update=True
    )

    def on_limit_change(safe_limit: int) -> None:
        unsafe_indices = np.where(heights > safe_limit)[0]
        total_count = len(heights)
        unsafe_count = len(unsafe_indices)
        unsafe_pct = (unsafe_count / total_count * 100.0) if total_count > 0 else 0.0

        print(f"🛡️ Максимальная безопасная высота: {safe_limit} м")
        print(f"📊 Количество опасных залпов: {unsafe_count} из {total_count} ({unsafe_pct:.1f}%)")
        if unsafe_pct > 20.0:
            print(f"🚨 ПРЕДУПРЕЖДЕНИЕ: ОПАСНО! Доля опасных залпов превышает 20%.")
        else:
            print(f"✅ Статус: БЕЗОПАСНО (доля опасных залпов ≤ 20%).")

        if unsafe_count > 0:
            print(f"📋 Индексы опасных залпов: {unsafe_indices.tolist()}")

        safe_mask = heights <= safe_limit
        unsafe_mask = ~safe_mask

        fig, ax = plt.subplots(figsize=(9.5, 4.5), facecolor="#FFFFFF")
        ax.set_facecolor("#F8F8F8")

        ax.scatter(
            delays[safe_mask],
            heights[safe_mask],
            s=spreads[safe_mask] * 3.0,
            facecolor="#333333",
            edgecolor="#111111",
            marker="o",
            label=f"Безопасные (≤ {safe_limit} м): {int(np.sum(safe_mask))}",
            zorder=3
        )
        ax.scatter(
            delays[unsafe_mask],
            heights[unsafe_mask],
            s=spreads[unsafe_mask] * 3.6,
            facecolor="#FFFFFF",
            edgecolor="#000000",
            linewidth=1.8,
            marker="^",
            label=f"Опасные (> {safe_limit} м): {unsafe_count}",
            zorder=4
        )
        ax.axhline(
            safe_limit,
            color="#111111",
            linestyle="--",
            linewidth=1.8,
            label=f"Порог безопасности ({safe_limit} м)",
            zorder=5
        )
        ax.axhspan(safe_limit, 165, color="#BDBDBD", alpha=0.22, zorder=0)

        ax.set_xlim(-0.4, 10.4)
        ax.set_ylim(0, 165)
        ax.set_xlabel("Время запуска, delay (с)", fontsize=10, fontweight="bold", color="#111111")
        ax.set_ylabel("Высота взрыва, height (м)", fontsize=10, fontweight="bold", color="#111111")
        ax.set_title("Интерактивный анализ безопасности залпов (Grayscale)", fontsize=11.5, fontweight="bold", color="#111111")
        ax.grid(True, linestyle="--", linewidth=0.7, color="#CCCCCC", zorder=0)
        ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#888888", fontsize=8.8)
        plt.tight_layout()
        plt.show()

    ui = widgets.interactive(on_limit_change, safe_limit=slider)
    display(ui)




def save_final_safety_report(
    heights: np.ndarray,
    delays: np.ndarray,
    spreads: np.ndarray,
    safe_height: float = 120.0,
    safe_spread: float = 25.0,
    csv_path: str = "data/safety_report.csv"
) -> "pd.DataFrame":
    """Сохраняет итоговый отчёт о безопасности (таблицу из Задания 34 + опасные залпы) в CSV (Задание 36)."""
    import pandas as pd

    # 1. Статистическая таблица из Задания 34
    stats_df = generate_statistical_report(
        heights,
        spreads,
        csv_path="data/fireworks_stats_report.csv"
    )
    stats_df.insert(0, "Раздел отчёта", "Статистика параметров (Задание 34)")

    # 2. Список всех опасных залпов (высота > 120 м или радиус разлёта > 25 м)
    dangerous_rows = []
    for idx in range(len(heights)):
        h = float(heights[idx])
        d = float(delays[idx])
        s = float(spreads[idx])

        reasons = []
        if h > safe_height:
            reasons.append(f"Высота > {safe_height:.0f} м")
        if s > safe_spread:
            reasons.append(f"Радиус > {safe_spread:.0f} м")

        if reasons:
            dangerous_rows.append({
                "Раздел отчёта": "Опасный залп",
                "Параметр": f"Залп #{idx}",
                "Индекс залпа": int(idx),
                "Высота (м)": round(h, 2),
                "Задержка (с)": round(d, 2),
                "Радиус разлёта (м)": round(s, 2),
                "Статус / Причина": "; ".join(reasons)
            })

    danger_df = pd.DataFrame(dangerous_rows)

    # Объединяем статистику и список опасных залпов в единую таблицу CSV
    final_df = pd.concat([stats_df, danger_df], ignore_index=True)

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    final_df.to_csv(csv_path, index=False, encoding="utf-8")

    print(f"\n📋 === ИТОГОВЫЙ ОТЧЁТ О БЕЗОПАСНОСТИ СОХРАНЁН В {csv_path} ===")
    print(f"Всего опасных залпов в отчёте: {len(danger_df)} из {len(heights)}")
    return final_df


if __name__ == "__main__":
    heights, delays, spreads = load_firework_params("data/fireworks_params.json")
    save_final_safety_report(
        heights,
        delays,
        spreads,
        safe_height=120.0,
        safe_spread=25.0,
        csv_path="data/safety_report.csv"
    )
