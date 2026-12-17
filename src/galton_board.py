"""Модуль вероятностного моделирования Доски Гальтона (Блок 2)."""

import json
import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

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

def calculate_theoretical_normal(n_bins: int, p_right: float = 0.5) -> tuple[np.ndarray, float, float]:
    """Вычисляет теоретические вероятности нормального распределения для каждого столбца (Задание 24)."""
    rows = n_bins - 1
    mu = rows * p_right
    sigma = float(np.sqrt(rows * p_right * (1.0 - p_right)))
    indices = np.arange(n_bins)
    theoretical_probs = norm.pdf(indices, loc=mu, scale=sigma)
    return theoretical_probs, mu, sigma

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
    return save_path

def plot_empirical_vs_theoretical(
    bins: np.ndarray,
    p_right: float = 0.5,
    save_path: str = "assets/galton_theoretical_fit.png"
) -> str:
    """Накладывает теоретическую кривую нормального распределения на эмпирическую гистограмму (Задание 24)."""
    n_bins = len(bins)
    indices = np.arange(n_bins)
    empirical_probs = normalize_bins(bins)
    theoretical_probs, mu, sigma = calculate_theoretical_normal(n_bins, p_right=p_right)

    # Плавная сетка для отрисовки колокола Гаусса
    x_smooth = np.linspace(0, n_bins - 1, 300)
    y_smooth = norm.pdf(x_smooth, loc=mu, scale=sigma)

    fig, ax = plt.subplots(figsize=(10.5, 6), facecolor="#FFFFFF")
    ax.set_facecolor("#F8F8F8")

    # Эмпирическая гистограмма (нормализованная)
    ax.bar(
        indices,
        empirical_probs,
        color="#9E9E9E",
        edgecolor="#222222",
        linewidth=1.1,
        width=0.75,
        label="Эмпирическая вероятность (симуляция)",
        zorder=2
    )

    # Теоретическая кривая нормального распределения и узловые точки
    ax.plot(
        x_smooth,
        y_smooth,
        color="#111111",
        linewidth=2.4,
        linestyle="-",
        label=f"Теоретическая кривая Гаусса (μ={mu:.1f}, σ={sigma:.2f})",
        zorder=4
    )
    ax.scatter(
        indices,
        theoretical_probs,
        color="#111111",
        facecolor="#FFFFFF",
        edgecolor="#111111",
        linewidth=1.6,
        s=42,
        zorder=5,
        label="Теоретические вероятности в столбцах"
    )

    max_y = max(float(np.max(empirical_probs)), float(np.max(y_smooth)))
    ax.set_xticks(indices)
    ax.set_ylim(0, max_y * 1.18)
    ax.set_xlabel("Номер столбца (индекс корзины)", fontsize=11, fontweight="bold", color="#111111")
    ax.set_ylabel("Вероятность попадания, P(X = k)", fontsize=11, fontweight="bold", color="#111111")
    ax.set_title(
        f"Эмпирическая гистограмма и теоретическое нормальное распределение ({int(np.sum(bins))} шариков)",
        fontsize=12.5,
        fontweight="bold",
        color="#111111",
        pad=14
    )
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color="#CCCCCC", zorder=0)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#888888", fontsize=9.5)
    ax.tick_params(colors="#222222")

    for spine in ax.spines.values():
        spine.set_color("#424242")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"📈 График наложения нормального распределения (grayscale) сохранён в {save_path}")
    return save_path

def save_bins_json(bins: np.ndarray, filepath: str = "data/galton_bins_1000.json") -> None:
    """Сохраняет результаты распределения по столбцам в JSON-файл."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(bins.tolist(), f, ensure_ascii=False, indent=4)



def compare_ball_counts(
    ball_counts: list[int] = None,
    rows: int = 14,
    p_right: float = 0.5,
    save_path: str = "assets/galton_ball_counts.png"
) -> dict[int, float]:
    """Проводит симуляции для 100, 1000 и 10000 шариков и строит 3 субплота в grayscale (Задание 25)."""
    ball_counts = ball_counts or [100, 1000, 10000]
    n_bins = rows + 1
    indices = np.arange(n_bins)
    theo_probs, mu, sigma = calculate_theoretical_normal(n_bins, p_right=p_right)

    x_smooth = np.linspace(0, n_bins - 1, 300)
    y_smooth = norm.pdf(x_smooth, loc=mu, scale=sigma)

    fig, axes = plt.subplots(1, len(ball_counts), figsize=(15, 5.2), sharey=True, facecolor="#FFFFFF")
    mae_by_count: dict[int, float] = {}

    print("📊 === ВЛИЯНИЕ КОЛИЧЕСТВА ШАРИКОВ НА СХОДСТВО С НОРМАЛЬНЫМ РАСПРЕДЕЛЕНИЕМ ===")
    for idx, (ax, count) in enumerate(zip(axes, ball_counts)):
        bins = simulate_galton_board(num_balls=count, rows=rows, p_right=p_right, seed=42 + idx)
        emp_probs = normalize_bins(bins)
        mae = float(np.mean(np.abs(emp_probs - theo_probs)))
        mae_by_count[count] = mae
        print(f"   • N = {count:>5} шариков | Средняя абс. ошибка (MAE) от кривой Гаусса: {mae:.5f}")

        ax.set_facecolor("#F8F8F8")
        ax.bar(
            indices,
            emp_probs,
            color="#8C8C8C",
            edgecolor="#1A1A1A",
            linewidth=1.0,
            width=0.76,
            label="Эмпирическая" if idx == 0 else None,
            zorder=2
        )
        ax.plot(
            x_smooth,
            y_smooth,
            color="#111111",
            linewidth=2.2,
            label="Кривая Гаусса" if idx == 0 else None,
            zorder=4
        )

        ax.set_title(f"N = {count} шариков\n(MAE = {mae:.4f})", fontsize=11.5, fontweight="bold", color="#111111")
        ax.set_xlabel("Номер столбца", fontsize=10, fontweight="bold", color="#111111")
        if idx == 0:
            ax.set_ylabel("Эмпирическая вероятность", fontsize=10.5, fontweight="bold", color="#111111")
            ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#888888", fontsize=9)

        ax.set_xticks(indices[::2])
        ax.grid(axis="y", linestyle="--", linewidth=0.7, color="#CCCCCC", zorder=0)
        ax.tick_params(colors="#222222")
        for spine in ax.spines.values():
            spine.set_color("#424242")

    max_y = float(np.max(y_smooth)) * 1.28
    axes[0].set_ylim(0, max_y)

    fig.suptitle(
        "Сходимость распределения Доски Гальтона к кривой Гаусса при росте числа шариков (Grayscale)",
        fontsize=13.5,
        fontweight="bold",
        color="#111111",
        y=1.02
    )

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"\n📈 График с 3 субплотами (100, 1000, 10000 шариков) сохранён в {save_path}")
    return mae_by_count




def simulate_biased_galton_board(
    num_balls: int = 5000,
    rows: int = 14,
    p_right: float = 0.7,
    save_path: str = "assets/galton_biased_07.png"
) -> dict:
    """Моделирует смещённую Доску Гальтона (p_right=0.7) и строит гистограмму в grayscale (Задание 26)."""
    bins = simulate_galton_board(num_balls=num_balls, rows=rows, p_right=p_right, seed=42)
    emp_probs = normalize_bins(bins)
    n_bins = len(bins)
    indices = np.arange(n_bins)

    theo_probs, mu, sigma = calculate_theoretical_normal(n_bins, p_right=p_right)
    x_smooth = np.linspace(0, n_bins - 1, 300)
    y_smooth = norm.pdf(x_smooth, loc=mu, scale=sigma)

    # Для наглядности также считаем центр симметричной доски (p=0.5)
    mu_unbiased = rows * 0.5

    fig, ax = plt.subplots(figsize=(10.5, 6), facecolor="#FFFFFF")
    ax.set_facecolor("#F8F8F8")

    ax.bar(
        indices,
        emp_probs,
        color="#7A7A7A",
        edgecolor="#111111",
        linewidth=1.1,
        width=0.76,
        label=f"Смещённая доска (p = {p_right}, N = {num_balls})",
        zorder=2
    )
    ax.plot(
        x_smooth,
        y_smooth,
        color="#111111",
        linewidth=2.4,
        label=f"Теоретическая кривая (μ = {mu:.1f}, σ = {sigma:.2f})",
        zorder=4
    )
    ax.axvline(
        mu,
        color="#111111",
        linestyle="--",
        linewidth=1.5,
        label=f"Новый центр распределения (μ = {mu:.1f})",
        zorder=5
    )
    ax.axvline(
        mu_unbiased,
        color="#888888",
        linestyle=":",
        linewidth=1.5,
        label=f"Центр симметричной доски (μ₀ = {mu_unbiased:.1f})",
        zorder=3
    )

    max_y = max(float(np.max(emp_probs)), float(np.max(y_smooth)))
    ax.set_xticks(indices)
    ax.set_ylim(0, max_y * 1.22)
    ax.set_xlabel("Номер столбца (индекс корзины)", fontsize=11, fontweight="bold", color="#111111")
    ax.set_ylabel("Эмпирическая вероятность", fontsize=11, fontweight="bold", color="#111111")
    ax.set_title(
        f"Влияние смещения (Bias): Доска Гальтона при p_right = {p_right} (Grayscale)",
        fontsize=13,
        fontweight="bold",
        color="#111111",
        pad=14
    )
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color="#CCCCCC", zorder=0)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#888888", fontsize=9.2)
    ax.tick_params(colors="#222222")

    for spine in ax.spines.values():
        spine.set_color("#424242")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)

    print(f"🎯 Смещённая Доска Гальтона (p = {p_right}, N = {num_balls} шариков):")
    print(f"   • Средний индекс столбца (μ): {mu:.2f} (против {mu_unbiased:.1f} при p = 0.5)")
    print(f"   • Стандартное отклонение (σ): {sigma:.2f}")
    print(f"   • Итоговый массив bins: {bins.tolist()}")
    print(f"📊 Гистограмма смещённой доски сохранена в {save_path}")

    return {"bins": bins, "mu": mu, "sigma": sigma, "save_path": save_path}




def export_galton_to_csv(
    csv_path: str = "data/galton_simulation.csv",
    rows: int = 14
) -> "pd.DataFrame":
    """Сохраняет массивы bins, вероятности и параметры симуляций в CSV через pandas (Задание 27)."""
    import pandas as pd

    experiments = [
        {"experiment": "sym_100", "num_balls": 100, "p_right": 0.5, "seed": 42},
        {"experiment": "sym_1000", "num_balls": 1000, "p_right": 0.5, "seed": 42},
        {"experiment": "sym_10000", "num_balls": 10000, "p_right": 0.5, "seed": 44},
        {"experiment": "biased_5000", "num_balls": 5000, "p_right": 0.7, "seed": 42},
    ]

    records = []
    n_bins = rows + 1

    for exp in experiments:
        bins = simulate_galton_board(
            num_balls=exp["num_balls"],
            rows=rows,
            p_right=exp["p_right"],
            seed=exp["seed"],
        )
        emp_probs = normalize_bins(bins)
        theo_probs, mu, sigma = calculate_theoretical_normal(n_bins, p_right=exp["p_right"])

        for bin_idx in range(n_bins):
            records.append({
                "experiment": exp["experiment"],
                "num_balls": exp["num_balls"],
                "rows": rows,
                "p_right": exp["p_right"],
                "mu": round(mu, 4),
                "sigma": round(sigma, 4),
                "bin_index": bin_idx,
                "ball_count": int(bins[bin_idx]),
                "empirical_prob": round(float(emp_probs[bin_idx]), 6),
                "theoretical_prob": round(float(theo_probs[bin_idx]), 6),
                "abs_error": round(abs(float(emp_probs[bin_idx]) - float(theo_probs[bin_idx])), 6),
            })

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8")

    print(f"💾 Результаты симуляций Доски Гальтона ({len(df)} строк) сохранены в {csv_path}!")
    print("\n--- Первые 10 строк data/galton_simulation.csv ---")
    print(df.head(10).to_string(index=False))
    return df


if __name__ == "__main__":
    export_galton_to_csv(csv_path="data/galton_simulation.csv", rows=14)
