"""Module phân tích khám phá dữ liệu (EDA), tính Fisher Score và ma trận tương quan."""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _configure_plot_style() -> None:
    """Thiết lập cấu hình Matplotlib rõ nét, hỗ trợ tiếng Việt tốt khi chèn Word A4."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.titlesize": 14,
            "savefig.dpi": 300,
        }
    )


def plot_label_distribution(y: np.ndarray, output_path: str) -> None:
    """Hình 1: Biểu đồ cột phân bố nhãn 0 (Bình thường) và 1 (Trộm điện)."""
    _configure_plot_style()
    n_total = len(y)
    n0 = int((y == 0).sum())
    n1 = int((y == 1).sum())
    counts = [n0, n1]
    pcts = [n0 / n_total * 100.0, n1 / n_total * 100.0]
    labels = ["0 - Bình thường", "1 - Trộm điện"]
    colors = ["#2b7bba", "#d95f02"]

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    bars = ax.bar(labels, counts, color=colors, width=0.52, edgecolor="#333333", linewidth=0.8)

    for bar, cnt, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + n_total * 0.015,
            f"{cnt:,} hộ\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=11,
        )

    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_ylabel("Số lượng khách hàng (hộ)")
    ax.set_xlabel("Nhãn phân loại (FLAG)")
    ax.set_title("Phân bố nhãn dữ liệu công tơ điện SGCC", fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_missing_rate(
    dates: pd.DatetimeIndex, daily_missing_rate: np.ndarray, output_path: str
) -> None:
    """Hình 2: Biểu đồ tỷ lệ dữ liệu khuyết thiếu (% NaN) gộp theo tháng."""
    _configure_plot_style()
    s = pd.Series(daily_missing_rate, index=dates)
    monthly = s.resample("ME").mean()
    month_labels = [d.strftime("%Y-%m") for d in monthly.index]
    overall_mean = float(np.mean(daily_missing_rate))

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x_pos = np.arange(len(monthly))
    ax.plot(
        x_pos,
        monthly.to_numpy(),
        marker="o",
        color="#1b7837",
        linewidth=2.2,
        markersize=5,
        label="Tỷ lệ NaN trung bình theo tháng (%)",
    )
    ax.fill_between(x_pos, monthly.to_numpy(), alpha=0.15, color="#1b7837")
    ax.axhline(
        overall_mean,
        color="#c51b7d",
        linestyle="--",
        linewidth=1.5,
        label=f"Trung bình toàn bộ chuỗi: {overall_mean:.2f}%",
    )

    tick_step = max(1, len(month_labels) // 12)
    tick_idx = list(range(0, len(month_labels), tick_step))
    if (len(month_labels) - 1) not in tick_idx:
        tick_idx.append(len(month_labels) - 1)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([month_labels[i] for i in tick_idx], rotation=35, ha="right")

    ax.set_ylim(0, max(monthly.max() * 1.15, 5.0))
    ax.set_ylabel("Tỷ lệ khuyết thiếu NaN (%)")
    ax.set_xlabel("Thời gian (Tháng)")
    ax.set_title("Tỷ lệ dữ liệu khuyết thiếu (% NaN) theo thời gian", fontweight="bold", pad=12)
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_consumption_compare(
    X_clean: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    dates: pd.DatetimeIndex,
    output_path: str,
) -> None:
    """Hình 3: So sánh chuỗi tiêu thụ 60 ngày của 2 hộ bình thường và 2 hộ trộm điện."""
    _configure_plot_style()

    # Chọn cửa sổ 60 ngày trong giai đoạn dữ liệu dày đặc cuối năm 2015 - đầu 2016
    target_start = pd.Timestamp("2015-10-01")
    start_candidates = np.where(dates >= target_start)[0]
    win_start = int(start_candidates[0]) if len(start_candidates) > 0 else max(0, len(dates) - 90)
    win_end = min(len(dates), win_start + 60)
    if win_end - win_start < 60:
        win_start = max(0, len(dates) - 60)
        win_end = len(dates)

    win_dates = dates[win_start:win_end]
    X_win = X_clean[:, win_start:win_end]
    overall_mean = X_clean.mean(axis=1)
    first_half = X_win[:, :30].mean(axis=1)
    second_half = X_win[:, 30:].mean(axis=1)
    first_zero_ratio = (X_win[:, :30] == 0.0).mean(axis=1)
    win_zero_ratio = (X_win == 0.0).mean(axis=1)
    win_mean = X_win.mean(axis=1)

    # Lọc hộ trộm điện có mean > 5 kWh và sụt giảm rõ giữa nửa đầu và nửa sau 60 ngày
    theft_mask = (
        (y == 1)
        & (overall_mean > 5.0)
        & (first_half >= 8.0)
        & (first_half <= 60.0)
        & (first_zero_ratio <= 0.10)
        & (second_half < 0.45 * first_half)
        & ((first_half - second_half) > 5.0)
    )
    theft_idx = np.where(theft_mask)[0]
    if len(theft_idx) < 2:
        theft_mask_relaxed = (
            (y == 1) & (overall_mean > 5.0) & (first_half > 5.0) & (second_half < 0.6 * first_half)
        )
        theft_idx = np.where(theft_mask_relaxed)[0]
    # Chọn 2 hộ có mức độ sụt giảm rõ rệt nhưng không quá dị biệt
    drop_score = (first_half[theft_idx] - second_half[theft_idx]) / (first_half[theft_idx] + 1e-8)
    theft_selected = theft_idx[np.argsort(drop_score)[::-1][:2]]

    # Lọc 2 hộ bình thường ổn định, mean > 5 kWh, có dao động thực tế (std > 1.5), ít 0
    normal_mask = (
        (y == 0)
        & (overall_mean > 5.0)
        & (win_mean >= 8.0)
        & (win_mean <= 35.0)
        & (X_win.std(axis=1) > 1.5)
        & (win_zero_ratio == 0.0)
        & (second_half >= 0.80 * first_half)
        & (second_half <= 1.25 * first_half)
    )
    normal_idx = np.where(normal_mask)[0]
    if len(normal_idx) < 2:
        normal_idx = np.where((y == 0) & (overall_mean > 5.0) & (win_mean > 5.0))[0]
    normal_selected = normal_idx[:2]

    selected = [
        (normal_selected[0], "Hộ bình thường #1", "#1f78b4"),
        (normal_selected[1], "Hộ bình thường #2", "#33a02c"),
        (theft_selected[0], "Hộ trộm điện #1", "#e31a1c"),
        (theft_selected[1], "Hộ trộm điện #2", "#ff7f00"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6), sharex=True)
    x_days = np.arange(len(win_dates))
    tick_idx = [0, 14, 29, 44, 59]
    tick_labels = [win_dates[i].strftime("%d/%m/%Y") for i in tick_idx]

    for ax, (idx, label_title, color) in zip(axes.flat, selected):
        series = X_win[idx]
        m1 = float(series[:30].mean())
        m2 = float(series[30:].mean())
        short_id = str(ids[idx])[:8]

        ax.plot(x_days, series, color=color, linewidth=1.8, marker="o", markersize=2.5)
        ax.axvline(29.5, color="#555555", linestyle="--", linewidth=1.2, alpha=0.8)
        ax.set_title(
            f"{label_title} (ID: {short_id}...)\nTB 30 ngày đầu: {m1:.2f} kWh | TB 30 ngày sau: {m2:.2f} kWh",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_ylabel("Sản lượng (kWh)")
        ax.set_ylim(0, max(float(series.max()) * 1.18, 5.0))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for ax in axes[1, :]:
        ax.set_xticks(tick_idx)
        ax.set_xticklabels(tick_labels, rotation=20, ha="right")
        ax.set_xlabel("Thời gian (60 ngày liên tiếp)")

    fig.suptitle(
        "So sánh chuỗi tiêu thụ điện 60 ngày giữa hộ bình thường và hộ trộm điện",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_weekly_heatmap(
    X_clean: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    dates: pd.DatetimeIndex,
    output_path: str,
) -> None:
    """Hình 4: Heatmap Tuần x Thứ trong tuần (14 tuần) của 1 hộ trộm điện điển hình."""
    _configure_plot_style()
    n_weeks = 14
    n_days_win = n_weeks * 7  # 98 ngày

    # Tìm ngày thứ Hai gần mốc 2015-10-01
    monday_indices = np.where((dates >= pd.Timestamp("2015-09-01")) & (dates.dayofweek == 0))[0]
    win_start = int(monday_indices[0])
    if win_start + n_days_win > len(dates):
        monday_indices = np.where(dates.dayofweek == 0)[0]
        win_start = int(monday_indices[max(0, len(monday_indices) - n_weeks - 1)])
    win_end = win_start + n_days_win

    X_win = X_clean[:, win_start:win_end]
    win_dates = dates[win_start:win_end]
    overall_mean = X_clean.mean(axis=1)
    first_7w = X_win[:, :49].mean(axis=1)
    last_7w = X_win[:, 49:].mean(axis=1)
    first_zero_ratio = (X_win[:, :49] == 0.0).mean(axis=1)

    mask = (
        (y == 1)
        & (overall_mean > 5.0)
        & (first_7w >= 10.0)
        & (first_7w <= 60.0)
        & (first_zero_ratio <= 0.10)
        & (last_7w < 0.40 * first_7w)
    )
    cand = np.where(mask)[0]
    if len(cand) == 0:
        cand = np.where((y == 1) & (overall_mean > 5.0) & (last_7w < 0.60 * first_7w))[0]

    # Chọn hộ có sự chuyển pha rõ ràng nhất (giữa cao, sau thấp)
    ratio = (first_7w[cand] - last_7w[cand]) / (first_7w[cand] + 1e-8)
    best_idx = int(cand[np.argmax(ratio)])

    mat = X_win[best_idx].reshape(n_weeks, 7)
    week_labels = [
        f"Tuần {i + 1:02d} ({win_dates[i * 7].strftime('%d/%m')})" for i in range(n_weeks)
    ]
    day_labels = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "CN"]

    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    sns.heatmap(
        mat,
        ax=ax,
        cmap="YlOrRd",
        xticklabels=day_labels,
        yticklabels=week_labels,
        annot=True,
        fmt=".1f",
        annot_kws={"size": 8},
        linewidths=0.5,
        linecolor="#eeeeee",
        cbar_kws={"label": "Sản lượng điện (kWh)"},
    )
    short_id = str(ids[best_idx])[:10]
    ax.set_title(
        f"Bản đồ nhiệt tiêu thụ theo tuần của hộ trộm điện (ID: {short_id}...)\n"
        f"TB 7 tuần đầu: {first_7w[best_idx]:.2f} kWh -> TB 7 tuần sau: {last_7w[best_idx]:.2f} kWh",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Thứ trong tuần")
    ax.set_ylabel("Tuần liên tiếp")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fisher_score(x: np.ndarray, y: np.ndarray) -> float:
    """Tiêu chí Fisher cho một đặc trưng, bài toán 2 lớp y ∈ {0, 1} (theo refs/slide18_fisher.py)."""
    x1, x0 = x[y == 1], x[y == 0]
    return float((x1.mean() - x0.mean()) ** 2 / (x1.var() + x0.var() + 1e-12))


def corr_matrix(X: np.ndarray) -> np.ndarray:
    """Ma trận tương quan Pearson giữa các cột của X (n × d) (theo refs/slide18_fisher.py)."""
    Z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    return (Z.T @ Z) / len(X)


def compute_fisher_and_corr(
    X_feat_train_df: pd.DataFrame, y_train: np.ndarray, output_dir: str
) -> pd.DataFrame:
    """Tính Fisher Score và ma trận tương quan Pearson trên tập Train, xuất Bảng 2 và fig_corr."""
    os.makedirs(output_dir, exist_ok=True)
    _configure_plot_style()

    mask0 = y_train == 0
    mask1 = y_train == 1
    feature_cols = list(X_feat_train_df.columns)
    corr_np = corr_matrix(X_feat_train_df.to_numpy(dtype=np.float64))
    corr_mat = pd.DataFrame(corr_np, index=feature_cols, columns=feature_cols)

    # Đối chiếu chéo với pandas corr để đảm bảo khớp tuyệt đối
    max_corr_diff = float(np.max(np.abs(corr_np - X_feat_train_df.corr(method="pearson").to_numpy())))
    if max_corr_diff > 1e-6:
        raise ValueError(f"Sai lệch ma trận tương quan vượt ngưỡng: {max_corr_diff}")

    rows = []
    for col in feature_cols:
        vals = X_feat_train_df[col].to_numpy(dtype=np.float64)
        v0 = vals[mask0]
        v1 = vals[mask1]
        mu0 = float(np.mean(v0))
        mu1 = float(np.mean(v1))
        var0 = float(np.var(v0))
        var1 = float(np.var(v1))
        f_score = fisher_score(vals, y_train)

        other_corrs = corr_mat[col].drop(labels=[col]).abs()
        max_corr_feat = str(other_corrs.idxmax())
        max_corr_val = float(corr_mat.loc[col, max_corr_feat])

        rows.append(
            {
                "feature": col,
                "fisher_score": round(f_score, 6),
                "mu0": round(mu0, 6),
                "mu1": round(mu1, 6),
                "var0": round(var0, 6),
                "var1": round(var1, 6),
                "max_abs_corr_feature": max_corr_feat,
                "max_abs_corr_value": round(max_corr_val, 4),
            }
        )

    fisher_df = (
        pd.DataFrame(rows)
        .sort_values(by="fisher_score", ascending=False)
        .reset_index(drop=True)
    )
    fisher_df.insert(0, "rank", np.arange(1, len(fisher_df) + 1))

    bang_2_path = os.path.join(output_dir, "bang_2_fisher_corr.csv")
    fisher_df.to_csv(bang_2_path, index=False, encoding="utf-8-sig")
    print(f"  - Đã xuất: {bang_2_path}")

    # Vẽ heatmap ma trận tương quan Pearson trên tập Train
    fig, ax = plt.subplots(figsize=(9.2, 7.6))
    sns.heatmap(
        corr_mat,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.6,
        cbar_kws={"label": "Hệ số tương quan Pearson (r)"},
    )
    ax.set_title(
        "Ma trận tương quan Pearson giữa 9 đặc trưng\n(Tính trên tập Train)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)

    fig_corr_path = os.path.join(output_dir, "fig_corr.png")
    fig.tight_layout()
    fig.savefig(fig_corr_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  - Đã xuất: {fig_corr_path}")

    return fisher_df


def run_eda(
    X_clean: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    dates: pd.DatetimeIndex,
    daily_missing_rate: np.ndarray,
    X_feat_train_df: pd.DataFrame,
    y_train: np.ndarray,
    output_dir: str,
) -> pd.DataFrame:
    """Chạy toàn bộ 4 biểu đồ EDA và phân tích Fisher Score + Tương quan."""
    os.makedirs(output_dir, exist_ok=True)
    plot_label_distribution(y, os.path.join(output_dir, "fig1_label_distribution.png"))
    plot_missing_rate(dates, daily_missing_rate, os.path.join(output_dir, "fig2_missing_rate.png"))
    plot_consumption_compare(
        X_clean, y, ids, dates, os.path.join(output_dir, "fig3_consumption_compare.png")
    )
    plot_weekly_heatmap(
        X_clean, y, ids, dates, os.path.join(output_dir, "fig4_weekly_heatmap.png")
    )
    fisher_df = compute_fisher_and_corr(X_feat_train_df, y_train, output_dir)
    print("  - Đã hoàn tất vẽ fig1..fig4 và fig_corr.")
    return fisher_df
