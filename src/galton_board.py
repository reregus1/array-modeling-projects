"""Модуль вероятностного моделирования Доски Гальтона (Блок 2)."""

import json
import os
import random
import numpy as np
import matplotlib.pyplot as plt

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

def normalize_bins(bins: np.ndarray | list) -> np.ndarray:
    """Нормализует массив bins, возвращая эмпирические вероятности попадания в каждый столбец (Задание 23)."""
    data = np.asarray(bins, dtype=float)
    total_balls = float(np.sum(data))
    if total_balls == 0.0:
        return np.zeros_like(data, dtype=float)
    return data / total_balls

def plot_galton_histogram(
    bins: np.ndarray,
    save_path: str = "assets/galton_histogram.png"
) -> str:
    """Строит столбчатую диаграмму массива bins строго в оттенках серого (grayscale) (Задание 22)."""
    indices = np.arange(len(bins))
    total_balls = int(np.sum(bins))

    fig, ax = plt.subplots(figsize=(10, 5.8), facecolor="#FFFFFF")
    ax.set_facecolor("#F8F8F8")

    bars = ax.bar(
        indices,
        bins,
        color="#6E6E6E",
        edgecolor="#111111",
        linewidth=1.2,
        width=0.76,
        zorder=3
    )

    max_h = max(bins) if len(bins) > 0 else 1
    for bar, count in zip(bars, bins):
        if count > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                count + max_h * 0.015,
                str(int(count)),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#111111"
            )

    ax.set_xticks(indices)
    ax.set_ylim(0, max_h * 1.14)
    ax.set_xlabel("Номер столбца (индекс корзины)", fontsize=11, fontweight="bold", color="#111111")
    ax.set_ylabel("Количество шариков", fontsize=11, fontweight="bold", color="#111111")
    ax.set_title(
        f"Распределение шариков на Доске Гальтона (N = {total_balls} шариков, Grayscale)",
        fontsize=13,
        fontweight="bold",
        color="#111111",
        pad=14
    )
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color="#CCCCCC", zorder=0)
    ax.tick_params(colors="#222222")

    for spine in ax.spines.values():
        spine.set_color("#424242")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"📊 Столбчатая диаграмма Доски Гальтона (grayscale) сохранена в {save_path}")
    return save_path

def save_bins_json(bins: np.ndarray, filepath: str = "data/galton_bins_1000.json") -> None:
    """Сохраняет результаты распределения по столбцам в JSON-файл."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(bins.tolist(), f, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    if os.path.exists("data/galton_bins_1000.json"):
        with open("data/galton_bins_1000.json", "r", encoding="utf-8") as f:
            bins = np.array(json.load(f))
    else:
        bins = simulate_galton_board(num_balls=1000, rows=14, p_right=0.5, seed=42)
        save_bins_json(bins, "data/galton_bins_1000.json")

    empirical_probs = normalize_bins(bins)
    save_bins_json(empirical_probs, "data/galton_probs_1000.json")

    print("📊 Эмпирические вероятности попадания шарика в каждый столбец:")
    for idx, (cnt, prob) in enumerate(zip(bins, empirical_probs)):
        print(f"   • Столбец {idx:>2}: {int(cnt):>3} шариков -> P = {prob:.4f} ({prob * 100:>5.2f}%)")

    print(f"\n✅ Сумма всех эмпирических вероятностей: {np.sum(empirical_probs):.4f}")
