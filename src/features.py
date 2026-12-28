"""Module xây dựng đặc trưng (B6.1–B6.2), PCA & LDA tự cài đặt bằng NumPy (B6.3–B6.4),
và chọn lọc đặc trưng theo 3 họ: Lọc (Filter), Bọc (Wrapper SFS), Nhúng (Embedded L1).
"""

from __future__ import annotations

import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import linalg as sp_linalg
from scipy import stats
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.data_prep import configure_plot_style

# 7 đặc trưng mô tả cơ bản (gốc)
BASE_FEATURES: list[str] = [
    "mean",
    "std",
    "min_val",
    "max_val",
    "median",
    "q25",
    "q75",
]

# 15 đặc trưng nghiệp vụ mới theo gợi ý của Đề 4
NEW_FEATURES: list[str] = [
    "cv",
    "zero_ratio",
    "max_zero_run",
    "missing_ratio",
    "max_missing_run",
    "trend_slope",
    "half_ratio",
    "n_sudden_drops",
    "acf_lag7",
    "fft_weekly_energy",
    "weekend_weekday_ratio",
    "load_factor",
    "skewness",
    "kurtosis",
    "week_to_week_corr",
]

ALL_FEATURES: list[str] = BASE_FEATURES + NEW_FEATURES

FEATURE_METADATA: dict[str, dict[str, str]] = {
    "mean": {"group": "base", "scale": "Tỉ lệ", "formula": "mean(x)", "meaning": "Mức tiêu thụ điện trung bình ngày (kWh)"},
    "std": {"group": "base", "scale": "Tỉ lệ", "formula": "std(x)", "meaning": "Độ biến động sản lượng ngày (kWh)"},
    "min_val": {"group": "base", "scale": "Tỉ lệ", "formula": "min(x)", "meaning": "Sản lượng ngày thấp nhất (kWh)"},
    "max_val": {"group": "base", "scale": "Tỉ lệ", "formula": "max(x)", "meaning": "Sản lượng ngày cao nhất sau cắt ngoại lai (kWh)"},
    "median": {"group": "base", "scale": "Tỉ lệ", "formula": "median(x)", "meaning": "Trung vị sản lượng ngày (kWh), bền với ngoại lai"},
    "q25": {"group": "base", "scale": "Tỉ lệ", "formula": "Q25(x)", "meaning": "Phân vị 25% sản lượng ngày (kWh)"},
    "q75": {"group": "base", "scale": "Tỉ lệ", "formula": "Q75(x)", "meaning": "Phân vị 75% sản lượng ngày (kWh)"},
    "cv": {"group": "new", "scale": "Tỉ lệ", "formula": "std(x)/(mean(x)+eps)", "meaning": "Hệ số biến thiên tương đối (không phụ thuộc quy mô hộ)"},
    "zero_ratio": {"group": "new", "scale": "Tỉ lệ", "formula": "mean(x == 0)", "meaning": "Tỷ lệ ngày tiêu thụ bằng 0 (nghi ngờ ngắt/bypass công tơ)"},
    "max_zero_run": {"group": "new", "scale": "Tỉ lệ", "formula": "max_run(x == 0)", "meaning": "Chuỗi ngày liên tiếp tiêu thụ bằng 0 dài nhất"},
    "missing_ratio": {"group": "new", "scale": "Tỉ lệ", "formula": "mean(isNaN(x_raw))", "meaning": "Tỷ lệ ngày thiếu dữ liệu trước khi nội suy"},
    "max_missing_run": {"group": "new", "scale": "Tỉ lệ", "formula": "max_run(isNaN(x_raw))", "meaning": "Chuỗi ngày thiếu dữ liệu liên tiếp dài nhất"},
    "trend_slope": {"group": "new", "scale": "Khoảng", "formula": "OLS_slope(x_norm, t in [0,1])", "meaning": "Xu hướng tăng/giảm tiêu thụ dài hạn theo thời gian"},
    "half_ratio": {"group": "new", "scale": "Tỉ lệ", "formula": "mean(x_half2)/(mean(x_half1)+eps)", "meaning": "Tỷ số tiêu thụ nửa sau / nửa đầu (phát hiện sụt giảm kéo dài)"},
    "n_sudden_drops": {"group": "new", "scale": "Tỉ lệ", "formula": "mean(x_t < 0.3*MA7_{t-1}, MA7>1)", "meaning": "Tần suất ngày sụt giảm đột ngột so với 7 ngày trước"},
    "acf_lag7": {"group": "new", "scale": "Khoảng", "formula": "corr(x_t, x_{t-7})", "meaning": "Hệ số tự tương quan trễ 7 ngày (đặc trưng chu kỳ tuần)"},
    "fft_weekly_energy": {"group": "new", "scale": "Tỉ lệ", "formula": "E(f≈1/7)/E_total (rFFT)", "meaning": "Tỷ trọng năng lượng phổ tại tần số chu kỳ tuần"},
    "weekend_weekday_ratio": {"group": "new", "scale": "Tỉ lệ", "formula": "mean(T7,CN)/(mean(T2..T6)+eps)", "meaning": "Tỷ số tiêu thụ cuối tuần / ngày thường"},
    "load_factor": {"group": "new", "scale": "Tỉ lệ", "formula": "mean(x)/(max(x)+eps)", "meaning": "Hệ số phụ tải (mức độ dàn đều tiêu thụ)"},
    "skewness": {"group": "new", "scale": "Khoảng", "formula": "skew(x)", "meaning": "Độ lệch phân bố tiêu thụ (phát hiện đuôi dài bất thường)"},
    "kurtosis": {"group": "new", "scale": "Tỉ lệ", "formula": "kurtosis(x, fisher=False)", "meaning": "Độ nhọn phân bố (phát hiện các đỉnh đột biến)"},
    "week_to_week_corr": {"group": "new", "scale": "Khoảng", "formula": "mean_k corr(w_k, w_{k+1})", "meaning": "Tương quan TB giữa các tuần đầy đủ (T2–CN) liên tiếp"},
}


def fisher_score(x: np.ndarray, y: np.ndarray) -> float:
    """Tiêu chí Fisher cho một đặc trưng, bài toán 2 lớp y ∈ {0, 1} (theo refs/slide18_fisher.py)."""
    x1, x0 = x[y == 1], x[y == 0]
    return float((x1.mean() - x0.mean()) ** 2 / (x1.var() + x0.var() + 1e-12))


def corr_matrix(X: np.ndarray) -> np.ndarray:
    """Ma trận tương quan Pearson giữa các cột của X (n × d) (theo refs/slide18_fisher.py)."""
    std = X.std(axis=0)
    Z = np.zeros_like(X, dtype=np.float64)
    np.divide(X - X.mean(axis=0), std, out=Z, where=std > 1e-12)
    return (Z.T @ Z) / len(X)


def _fast_map_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Tính MAP@k đúng công thức đề bài (phục vụ chọn lọc đặc trưng không tạo vòng import)."""
    k_eff = min(k, len(y_true))
    order = np.argsort(-scores, kind="mergesort")[:k_eff]
    r = (y_true[order] == 1).astype(np.float64)
    denom = float(r.sum())
    if denom == 0.0:
        return 0.0
    cum_tp = np.cumsum(r)
    ranks = np.arange(1, k_eff + 1, dtype=np.float64)
    p_at_i = cum_tp / ranks
    return float(np.sum(r * p_at_i) / denom)


def _max_consecutive_true(mask: np.ndarray) -> np.ndarray:
    """Tính độ dài chuỗi True liên tiếp dài nhất trên từng dòng (vector hóa theo cột)."""
    n_rows, n_cols = mask.shape
    cur = np.zeros(n_rows, dtype=np.int32)
    best = np.zeros(n_rows, dtype=np.int32)
    for t in range(n_cols):
        col = mask[:, t]
        cur = np.where(col, cur + 1, 0)
        best = np.maximum(best, cur)
    return best.astype(np.float64)


def extract_weekly_matrix(
    X: np.ndarray, dates: pd.DatetimeIndex
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Dựng ma trận 3D (N_khách_hàng, N_tuần_đầy_đủ, 7) gồm đúng các tuần T2 -> CN đầy đủ."""
    dow = dates.dayofweek.to_numpy()
    diffs = np.diff(dates.to_numpy()).astype("timedelta64[D]").astype(np.int64)
    week_starts: list[int] = []
    t = 0
    n_days = len(dates)
    while t <= n_days - 7:
        if dow[t] == 0 and np.all(diffs[t : t + 6] == 1):
            week_starts.append(t)
            t += 7
        else:
            t += 1

    if not week_starts:
        raise ValueError("Không tìm thấy tuần đầy đủ (Thứ 2 -> CN) nào trong dữ liệu ngày!")

    idx_mat = np.array([np.arange(s, s + 7) for s in week_starts], dtype=np.int64)
    weekly_3d = X[:, idx_mat]  # (N, n_weeks, 7)
    start_dates = dates[week_starts]
    return weekly_3d.astype(np.float32), start_dates


def extract_weekly_series(X_minmax: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """Tính chuỗi trung bình theo tuần (N, n_weeks) từ ma trận đã chuẩn hóa."""
    weekly_3d, _ = extract_weekly_matrix(X_minmax, dates)
    return weekly_3d.mean(axis=2).astype(np.float32)


def _compute_week_to_week_corr(weekly_3d: np.ndarray) -> np.ndarray:
    """Tương quan Pearson trung bình giữa các cặp tuần liên tiếp (N,)."""
    n_rows, n_weeks, _ = weekly_3d.shape
    if n_weeks < 2:
        return np.zeros(n_rows, dtype=np.float64)
    W = weekly_3d.astype(np.float64)
    w_mean = W.mean(axis=2, keepdims=True)
    w_std = W.std(axis=2, keepdims=True)
    Z = np.zeros_like(W)
    np.divide(W - w_mean, w_std, out=Z, where=w_std > 1e-8)
    valid = (w_std[:, :-1, 0] > 1e-8) & (w_std[:, 1:, 0] > 1e-8)
    pair_corr = np.mean(Z[:, :-1, :] * Z[:, 1:, :], axis=2)  # (N, n_weeks-1)
    pair_corr = np.where(valid, pair_corr, 0.0)
    denom = valid.sum(axis=1)
    out = np.zeros(n_rows, dtype=np.float64)
    np.divide(pair_corr.sum(axis=1), denom, out=out, where=denom > 0)
    return np.clip(out, -1.0, 1.0)


def extract_all_features(
    X_unnorm: np.ndarray,
    X_raw_nan: np.ndarray | None,
    dates: pd.DatetimeIndex,
    include_edge_missing: bool = False,
) -> pd.DataFrame:
    """Rút trích 7 đặc trưng gốc + 15 đặc trưng nghiệp vụ mới hoàn toàn theo từng khách hàng.

    Mọi thống kê đều tính độc lập theo từng dòng (khách hàng) -> không rò rỉ dữ liệu giữa các tập.
    """
    eps = 1e-8
    X = X_unnorm.astype(np.float64, copy=False)
    n_rows, n_days = X.shape

    # --- 7 đặc trưng gốc ---
    mean_val = np.mean(X, axis=1)
    std_val = np.std(X, axis=1)
    min_val = np.min(X, axis=1)
    max_val = np.max(X, axis=1)
    q25, median_val, q75 = np.quantile(X, [0.25, 0.50, 0.75], axis=1)

    # --- 15 đặc trưng nghiệp vụ mới ---
    cv = np.clip(std_val / (mean_val + eps), 0.0, 20.0)
    zero_mask = X == 0.0
    zero_ratio = np.mean(zero_mask, axis=1)
    max_zero_run = _max_consecutive_true(zero_mask)

    if X_raw_nan is not None:
        nan_mask = np.isnan(X_raw_nan)
        missing_ratio = np.mean(nan_mask, axis=1)
        max_missing_run = _max_consecutive_true(nan_mask)
        edge_len = max(1, int(0.1 * n_days))
        leading_missing_ratio = np.mean(nan_mask[:, :edge_len], axis=1)
        trailing_missing_ratio = np.mean(nan_mask[:, -edge_len:], axis=1)
    else:
        missing_ratio = np.zeros(n_rows, dtype=np.float64)
        max_missing_run = np.zeros(n_rows, dtype=np.float64)
        leading_missing_ratio = np.zeros(n_rows, dtype=np.float64)
        trailing_missing_ratio = np.zeros(n_rows, dtype=np.float64)

    # Hệ số góc xu hướng trên chuỗi đã chuẩn hóa Min-Max theo dòng
    denom_mm = max_val - min_val
    X_mm = np.zeros_like(X)
    np.divide(X - min_val[:, None], denom_mm[:, None], out=X_mm, where=denom_mm[:, None] > eps)
    t = np.linspace(0.0, 1.0, n_days, dtype=np.float64)
    t_centered = t - t.mean()
    t_var = float(np.sum(t_centered ** 2))
    trend_slope = ((X_mm - X_mm.mean(axis=1, keepdims=True)) @ t_centered) / (t_var + eps)

    # Tỷ số nửa sau / nửa đầu
    mid = n_days // 2
    half1 = np.mean(X[:, :mid], axis=1)
    half2 = np.mean(X[:, mid:], axis=1)
    half_ratio = np.clip(half2 / (half1 + eps), 0.0, 10.0)

    # Tần suất sụt giảm đột ngột: x_t < 0.3 * MA7_{t-1} với MA7_{t-1} > 1.0
    if n_days > 7:
        csum = np.cumsum(np.pad(X, ((0, 0), (1, 0)), mode="constant"), axis=1)
        ma7_prev = (csum[:, 7:-1] - csum[:, :-8]) / 7.0  # (N, n_days-7)
        cur_vals = X[:, 7:]  # (N, n_days-7)
        drop_mask = (ma7_prev > 1.0) & (cur_vals < 0.3 * ma7_prev)
        n_sudden_drops = np.mean(drop_mask, axis=1)
    else:
        n_sudden_drops = np.zeros(n_rows, dtype=np.float64)

    # Tự tương quan trễ 7 ngày (Pearson lag-7)
    if n_days > 7:
        a = X[:, :-7] - X[:, :-7].mean(axis=1, keepdims=True)
        b = X[:, 7:] - X[:, 7:].mean(axis=1, keepdims=True)
        num = np.sum(a * b, axis=1)
        den = np.sqrt(np.sum(a ** 2, axis=1) * np.sum(b ** 2, axis=1))
        acf_lag7 = np.zeros(n_rows, dtype=np.float64)
        np.divide(num, den, out=acf_lag7, where=den > eps)
        acf_lag7 = np.clip(acf_lag7, -1.0, 1.0)
    else:
        acf_lag7 = np.zeros(n_rows, dtype=np.float64)

    # Tỷ trọng năng lượng phổ tại tần số chu kỳ tuần f ≈ 1/7 (chu kỳ/ngày) qua rFFT
    X_centered = X - mean_val[:, None]
    spec_power = np.abs(np.fft.rfft(X_centered, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_days, d=1.0)
    weekly_band = (freqs >= (1.0 / 7.0 - 0.015)) & (freqs <= (1.0 / 7.0 + 0.015))
    total_power = np.sum(spec_power[:, 1:], axis=1)
    weekly_power = np.sum(spec_power[:, weekly_band], axis=1)
    fft_weekly_energy = np.zeros(n_rows, dtype=np.float64)
    np.divide(weekly_power, total_power, out=fft_weekly_energy, where=total_power > eps)

    # Tỷ số cuối tuần / ngày thường
    weekend_mask = dates.dayofweek >= 5
    weekday_mask = ~weekend_mask
    wknd_mean = np.mean(X[:, weekend_mask], axis=1) if weekend_mask.any() else np.zeros(n_rows)
    wkdy_mean = np.mean(X[:, weekday_mask], axis=1) if weekday_mask.any() else np.ones(n_rows)
    weekend_weekday_ratio = np.clip(wknd_mean / (wkdy_mean + eps), 0.0, 10.0)

    load_factor = mean_val / (max_val + eps)
    skewness = np.nan_to_num(stats.skew(X, axis=1), nan=0.0, posinf=0.0, neginf=0.0)
    kurtosis = np.nan_to_num(
        stats.kurtosis(X, axis=1, fisher=False), nan=0.0, posinf=0.0, neginf=0.0
    )

    weekly_3d, _ = extract_weekly_matrix(X_unnorm, dates)
    week_to_week_corr = _compute_week_to_week_corr(weekly_3d)

    data_dict: dict[str, np.ndarray] = {
        "mean": mean_val,
        "std": std_val,
        "min_val": min_val,
        "max_val": max_val,
        "median": median_val,
        "q25": q25,
        "q75": q75,
        "cv": cv,
        "zero_ratio": zero_ratio,
        "max_zero_run": max_zero_run,
        "missing_ratio": missing_ratio,
        "max_missing_run": max_missing_run,
        "trend_slope": trend_slope,
        "half_ratio": half_ratio,
        "n_sudden_drops": n_sudden_drops,
        "acf_lag7": acf_lag7,
        "fft_weekly_energy": fft_weekly_energy,
        "weekend_weekday_ratio": weekend_weekday_ratio,
        "load_factor": load_factor,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "week_to_week_corr": week_to_week_corr,
    }
    cols = list(ALL_FEATURES)
    if include_edge_missing:
        data_dict["leading_missing_ratio"] = leading_missing_ratio
        data_dict["trailing_missing_ratio"] = trailing_missing_ratio
        cols.extend(["leading_missing_ratio", "trailing_missing_ratio"])

    df_feat = pd.DataFrame(data_dict, columns=cols)
    if df_feat.isna().any().any() or np.isinf(df_feat.to_numpy()).any():
        raise ValueError("Phát hiện NaN/Inf trong ma trận đặc trưng!")
    return df_feat


def extract_features_for_alt_pipeline(
    X_alt_unnorm: np.ndarray, X_raw_nan: np.ndarray, dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Rút trích đặc trưng cho phương án tiền xử lý đối chứng R1 (điền 0 + biến chỉ báo thiếu)."""
    return extract_all_features(X_alt_unnorm, X_raw_nan, dates, include_edge_missing=True)


def analyze_features_b6(
    X_feat_train_df: pd.DataFrame,
    y_train: np.ndarray,
    figures_dir: str,
    tables_dir: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Phân tích đặc trưng gốc & mới bằng tiêu chí Fisher và tương quan trên tập Train (B6.1–B6.2)."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    configure_plot_style()

    cols = list(X_feat_train_df.columns)
    X_np = X_feat_train_df.to_numpy(dtype=np.float64)
    cmat = corr_matrix(X_np)
    corr_df = pd.DataFrame(cmat, index=cols, columns=cols)

    # Đối chiếu chéo với pandas corr (chỉ cho các cột có phương sai > 0)
    valid_cols = X_np.std(axis=0) > 1e-12
    if valid_cols.any():
        pd_c = X_feat_train_df.iloc[:, valid_cols].corr(method="pearson").to_numpy()
        diff_c = float(np.max(np.abs(cmat[np.ix_(valid_cols, valid_cols)] - pd_c)))
        if diff_c > 1e-6:
            raise ValueError(f"Sai lệch ma trận tương quan tự viết vs pandas: {diff_c}")

    # Xếp hạng trên tập gốc trước để đối chiếu trước/sau (B6.2)
    base_scores = {
        c: fisher_score(X_feat_train_df[c].to_numpy(dtype=np.float64), y_train)
        for c in BASE_FEATURES
    }
    base_order = sorted(base_scores.keys(), key=lambda c: -base_scores[c])
    base_rank_map = {c: i + 1 for i, c in enumerate(base_order)}
    best_base_fisher = max(base_scores.values())

    rows = []
    for c in cols:
        vals = X_feat_train_df[c].to_numpy(dtype=np.float64)
        v0, v1 = vals[y_train == 0], vals[y_train == 1]
        fs = fisher_score(vals, y_train)
        others = corr_df[c].drop(labels=[c]).abs()
        max_f = str(others.idxmax())
        max_r = float(corr_df.loc[c, max_f])
        meta = FEATURE_METADATA[c]
        rows.append(
            {
                "feature": c,
                "group": meta["group"],
                "scale": meta["scale"],
                "formula": meta["formula"],
                "meaning": meta["meaning"],
                "fisher_score": round(fs, 6),
                "mu0": round(float(v0.mean()), 6),
                "mu1": round(float(v1.mean()), 6),
                "var0": round(float(v0.var()), 6),
                "var1": round(float(v1.var()), 6),
                "max_corr_feature": max_f,
                "max_corr_value": round(max_r, 4),
                "rank_base_only": base_rank_map.get(c, -1),
            }
        )

    full_df = pd.DataFrame(rows).sort_values("fisher_score", ascending=False).reset_index(drop=True)
    full_df.insert(0, "rank_all", np.arange(1, len(full_df) + 1))

    path_b61 = os.path.join(tables_dir, "tbl_b6_1_feature_analysis.csv")
    full_df.to_csv(path_b61, index=False, encoding="utf-8-sig")

    new_df = full_df[full_df["group"] == "new"].copy().reset_index(drop=True)
    new_df["best_base_fisher"] = round(best_base_fisher, 6)
    new_df["ratio_vs_best_base"] = (new_df["fisher_score"] / (best_base_fisher + 1e-12)).round(3)
    path_b62 = os.path.join(tables_dir, "tbl_b6_2_new_features_fisher.csv")
    new_df[
        [
            "rank_all",
            "feature",
            "formula",
            "meaning",
            "fisher_score",
            "best_base_fisher",
            "ratio_vs_best_base",
            "mu0",
            "mu1",
        ]
    ].to_csv(path_b62, index=False, encoding="utf-8-sig")

    # Vẽ ma trận tương quan 22x22 trên tập Train
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(12.8, 10.6))
    sns.heatmap(
        corr_df,
        ax=ax,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 6.8},
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.4,
        cbar_kws={"label": "Hệ số tương quan Pearson (r)"},
    )
    ax.set_title(
        "Hình 3.1: Ma trận tương quan Pearson của 22 đặc trưng (7 gốc + 15 mới) trên tập Train",
        fontweight="bold",
        pad=12,
    )
    plt.xticks(rotation=38, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b6_1_correlation_matrix.png"), bbox_inches="tight")
    plt.close(fig)

    print(f"  - Đã xuất: {path_b61}, {path_b62} và fig_b6_1_correlation_matrix.png")
    print("  - Top 5 đặc trưng theo Fisher Score (Train):")
    print(full_df[["rank_all", "feature", "group", "fisher_score"]].head(5).to_string(index=False))
    return full_df, new_df


class CustomPCA:
    """PCA tự cài đặt hoàn toàn bằng NumPy (trị riêng ma trận hiệp phương sai / SVD)."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None  # shape (r, d), mỗi hàng là 1 PC đơn vị
        self.eigenvalues_: np.ndarray | None = None  # shape (r,)
        self.explained_variance_ratio_: np.ndarray | None = None
        self.total_variance_: float = 0.0
        self.n_samples_fit_: int = 0

    @staticmethod
    def _fix_sign(components: np.ndarray) -> np.ndarray:
        """Quy ước dấu: phần tử có trị tuyệt đối lớn nhất trong mỗi véc-tơ riêng mang dấu dương."""
        comps = components.copy()
        for i in range(comps.shape[0]):
            idx = int(np.argmax(np.abs(comps[i])))
            if comps[i, idx] < 0.0:
                comps[i] = -comps[i]
        return comps

    def fit(self, X: np.ndarray) -> "CustomPCA":
        X64 = np.asarray(X, dtype=np.float64)
        n, d = X64.shape
        if n < 2:
            raise ValueError("PCA cần ít nhất 2 mẫu để tính hiệp phương sai mẫu (chia n - 1).")
        self.n_samples_fit_ = n
        self.mean_ = np.mean(X64, axis=0)
        Xc = X64 - self.mean_

        if d <= n:
            cov = (Xc.T @ Xc) / float(n - 1)
            cov = 0.5 * (cov + cov.T)  # bảo đảm đối xứng số học
            eigvals, eigvecs = np.linalg.eigh(cov)
            order = np.argsort(eigvals)[::-1]
            eigvals = np.maximum(eigvals[order], 0.0)
            components = eigvecs[:, order].T
        else:
            # SVD khi n < d
            _u, s, vt = np.linalg.svd(Xc, full_matrices=False)
            eigvals = np.maximum((s ** 2) / float(n - 1), 0.0)
            components = vt

        self.eigenvalues_ = eigvals
        self.components_ = self._fix_sign(components)
        self.total_variance_ = float(np.sum(eigvals))
        if self.total_variance_ > 0.0:
            self.explained_variance_ratio_ = eigvals / self.total_variance_
        else:
            self.explained_variance_ratio_ = np.zeros_like(eigvals)
        return self

    def transform(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("CustomPCA chưa được fit.")
        X64 = np.asarray(X, dtype=np.float64)
        comps = self.components_ if k is None else self.components_[:k]
        return (X64 - self.mean_) @ comps.T

    def inverse_transform(self, Z: np.ndarray, k: int | None = None) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("CustomPCA chưa được fit.")
        Z64 = np.asarray(Z, dtype=np.float64)
        kk = Z64.shape[1] if k is None else k
        return Z64 @ self.components_[:kk] + self.mean_

    def reconstruction_mse(self, X: np.ndarray, k: int) -> float:
        X64 = np.asarray(X, dtype=np.float64)
        Z = self.transform(X64, k=k)
        X_hat = self.inverse_transform(Z, k=k)
        return float(np.mean((X64 - X_hat) ** 2))


def run_pca_experiments_b6(
    X_mm_train: np.ndarray,
    X_mm_val: np.ndarray,
    X_feat_train_scaled: np.ndarray,
    X_feat_val_scaled: np.ndarray,
    feature_names: list[str],
    dates: pd.DatetimeIndex,
    figures_dir: str,
    tables_dir: str,
) -> dict[str, Any]:
    """Chạy & đối chiếu CustomPCA với sklearn.decomposition.PCA (<= 1e-6) trên cả chuỗi ngày & đặc trưng (B6.3)."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    configure_plot_style()

    # 1. PCA trên chuỗi tiêu thụ 1.034 ngày đã chuẩn hóa Min-Max theo khách hàng (fit CHỈ trên Train)
    pca_seq = CustomPCA().fit(X_mm_train)
    sk_seq = SklearnPCA(n_components=None, svd_solver="full").fit(np.asarray(X_mm_train, dtype=np.float64))
    n_cmp_seq = min(len(pca_seq.eigenvalues_), len(sk_seq.explained_variance_))
    seq_eig_diff = float(np.max(np.abs(pca_seq.eigenvalues_[:n_cmp_seq] - sk_seq.explained_variance_[:n_cmp_seq])))
    assert seq_eig_diff <= 1e-6, f"Trị riêng CustomPCA (chuỗi) lệch sklearn quá 1e-6: {seq_eig_diff}"

    cum_seq = np.cumsum(pca_seq.explained_variance_ratio_)
    k_seq = int(np.searchsorted(cum_seq, 0.80) + 1)
    k_seq = min(max(k_seq, 20), min(100, X_mm_train.shape[1]))

    # 2. PCA trên 22 đặc trưng đã Z-score (fit CHỈ trên Train)
    pca_feat = CustomPCA().fit(X_feat_train_scaled)
    sk_feat = SklearnPCA(n_components=None, svd_solver="full").fit(np.asarray(X_feat_train_scaled, dtype=np.float64))
    feat_eig_diff = float(np.max(np.abs(pca_feat.eigenvalues_ - sk_feat.explained_variance_)))
    assert feat_eig_diff <= 1e-6, f"Trị riêng CustomPCA (đặc trưng) lệch sklearn quá 1e-6: {feat_eig_diff}"

    cum_feat = np.cumsum(pca_feat.explained_variance_ratio_)
    k_feat = int(np.searchsorted(cum_feat, 0.90) + 1)
    k_feat = min(max(k_feat, 2), X_feat_train_scaled.shape[1])

    rows = []
    for k in [1, 2, 3, 5, 10, 20, 30, 50, k_seq, 100, 200]:
        if k > X_mm_train.shape[1]:
            continue
        rows.append(
            {
                "Khong_gian": "Chuỗi ngày Min-Max (1034d)",
                "PC_k": k,
                "Eig_CustomPCA": round(float(pca_seq.eigenvalues_[k - 1]), 8),
                "Eig_SklearnPCA": round(float(sk_seq.explained_variance_[k - 1]), 8),
                "Max_Eig_Diff_All": f"{seq_eig_diff:.2e}",
                "Var_Ratio_k": round(float(pca_seq.explained_variance_ratio_[k - 1]), 6),
                "Cum_Var_Ratio": round(float(cum_seq[k - 1]), 6),
                "Recon_MSE_Train": round(pca_seq.reconstruction_mse(X_mm_train[:4000], k), 6),
                "Recon_MSE_Val": round(pca_seq.reconstruction_mse(X_mm_val[:4000], k), 6),
            }
        )
    # Bỏ trùng k_seq nếu trùng danh sách
    df_seq_rows = pd.DataFrame(rows).drop_duplicates(subset=["Khong_gian", "PC_k"]).sort_values("PC_k")

    feat_rows = []
    for k in range(1, min(15, X_feat_train_scaled.shape[1] + 1)):
        feat_rows.append(
            {
                "Khong_gian": "22 đặc trưng Z-score",
                "PC_k": k,
                "Eig_CustomPCA": round(float(pca_feat.eigenvalues_[k - 1]), 8),
                "Eig_SklearnPCA": round(float(sk_feat.explained_variance_[k - 1]), 8),
                "Max_Eig_Diff_All": f"{feat_eig_diff:.2e}",
                "Var_Ratio_k": round(float(pca_feat.explained_variance_ratio_[k - 1]), 6),
                "Cum_Var_Ratio": round(float(cum_feat[k - 1]), 6),
                "Recon_MSE_Train": round(pca_feat.reconstruction_mse(X_feat_train_scaled, k), 6),
                "Recon_MSE_Val": round(pca_feat.reconstruction_mse(X_feat_val_scaled, k), 6),
            }
        )
    tbl_b63 = pd.concat([df_seq_rows, pd.DataFrame(feat_rows)], ignore_index=True)
    path_b63 = os.path.join(tables_dir, "tbl_b6_3_pca_verification.csv")
    tbl_b63.to_csv(path_b63, index=False, encoding="utf-8-sig")

    # Vẽ Scree + CumVar + Reconstruction MSE
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    ks_plot = np.arange(1, 61)
    axes[0].bar(ks_plot, pca_seq.explained_variance_ratio_[:60] * 100.0, color="#3182bd", alpha=0.8)
    axes[0].set_title("(a) Scree Plot – Chuỗi ngày (60 PC đầu)", fontweight="bold")
    axes[0].set_xlabel("Thành phần chính (PC)")
    axes[0].set_ylabel("Phương sai giải thích (%)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].plot(np.arange(1, len(cum_seq) + 1), cum_seq * 100.0, color="#d95f02", linewidth=2.0, label="Chuỗi ngày (1034d)")
    axes[1].plot(np.arange(1, len(cum_feat) + 1), cum_feat * 100.0, color="#1b9e77", linewidth=2.0, label="22 đặc trưng Z-score")
    axes[1].axhline(80.0, color="#666666", linestyle="--", linewidth=1.0, label="Ngưỡng 80%")
    axes[1].axvline(k_seq, color="#d95f02", linestyle=":", linewidth=1.2, label=f"k_seq={k_seq}")
    axes[1].set_xlim(0, 250)
    axes[1].set_title("(b) Phương sai tích lũy theo số PC k", fontweight="bold")
    axes[1].set_xlabel("Số thành phần chính (k)")
    axes[1].set_ylabel("Phương sai tích lũy (%)")
    axes[1].legend(frameon=True, fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    k_recon = [1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200]
    k_recon = [k for k in k_recon if k <= X_mm_train.shape[1]]
    mse_tr = [pca_seq.reconstruction_mse(X_mm_train[:3000], k) for k in k_recon]
    mse_va = [pca_seq.reconstruction_mse(X_mm_val[:3000], k) for k in k_recon]
    axes[2].plot(k_recon, mse_tr, marker="o", color="#2b7bba", linewidth=2.0, label="Train MSE")
    axes[2].plot(k_recon, mse_va, marker="s", linestyle="--", color="#e31a1c", linewidth=1.8, label="Val MSE")
    axes[2].set_title("(c) Sai số tái tạo MSE (chuỗi Min-Max)", fontweight="bold")
    axes[2].set_xlabel("Số thành phần chính (k)")
    axes[2].set_ylabel("MSE tái tạo (đơn vị chuẩn hóa²)")
    axes[2].legend(frameon=True)
    axes[2].grid(True, linestyle="--", alpha=0.35)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle(f"Hình 3.2: Kiểm chứng PCA tự cài đặt (lệch trị riêng seq={seq_eig_diff:.2e}, feat={feat_eig_diff:.2e})", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b6_3_pca_scree_recon.png"), bbox_inches="tight")
    plt.close(fig)

    # Vẽ Loadings của PC1 và PC2
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    day_x = np.arange(len(dates))
    axes[0].plot(day_x, pca_seq.components_[0], color="#1f78b4", linewidth=1.0, label=f"PC1 ({pca_seq.explained_variance_ratio_[0]*100:.1f}%)")
    axes[0].plot(day_x, pca_seq.components_[1], color="#e31a1c", linewidth=1.0, alpha=0.8, label=f"PC2 ({pca_seq.explained_variance_ratio_[1]*100:.1f}%)")
    t_idx = np.linspace(0, len(dates) - 1, 6, dtype=int)
    axes[0].set_xticks(t_idx)
    axes[0].set_xticklabels([dates[i].strftime("%m/%Y") for i in t_idx])
    axes[0].set_xlabel("Thời gian")
    axes[0].set_ylabel("Hệ số tải (loading)")
    axes[0].set_title("(a) Hệ số tải PC1 & PC2 trên chuỗi 1.034 ngày", fontweight="bold")
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    yf = np.arange(len(feature_names))
    w_bar = 0.38
    axes[1].barh(yf - w_bar / 2, pca_feat.components_[0], height=w_bar, color="#1f78b4", label=f"PC1 ({pca_feat.explained_variance_ratio_[0]*100:.1f}%)")
    axes[1].barh(yf + w_bar / 2, pca_feat.components_[1], height=w_bar, color="#e31a1c", label=f"PC2 ({pca_feat.explained_variance_ratio_[1]*100:.1f}%)")
    axes[1].set_yticks(yf)
    axes[1].set_yticklabels(feature_names, fontsize=8.0)
    axes[1].invert_yaxis()
    axes[1].axvline(0.0, color="#333333", linewidth=0.8)
    axes[1].set_xlabel("Hệ số tải (loading)")
    axes[1].set_title("(b) Hệ số tải PC1 & PC2 trên 22 đặc trưng", fontweight="bold")
    axes[1].legend(frameon=True)
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Hình 3.3: Diễn giải hai thành phần chính đầu tiên qua hệ số tải", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b6_3_pca_loadings.png"), bbox_inches="tight")
    plt.close(fig)

    print(
        f"  - [OK] CustomPCA vs sklearn: seq_eig_diff={seq_eig_diff:.2e}, "
        f"feat_eig_diff={feat_eig_diff:.2e}, k_seq={k_seq} ({cum_seq[k_seq-1]*100:.1f}%), "
        f"k_feat={k_feat} ({cum_feat[k_feat-1]*100:.1f}%)"
    )
    return {
        "pca_seq": pca_seq,
        "pca_feat": pca_feat,
        "k_seq": k_seq,
        "k_feat": k_feat,
        "seq_eig_diff": seq_eig_diff,
        "feat_eig_diff": feat_eig_diff,
    }


class CustomLDA:
    """Fisher LDA hai lớp tự cài đặt bằng NumPy (S_W, S_B, w ∝ S_W^{-1}(m_+ - m_-))."""

    def __init__(self, reg: float = 1e-3) -> None:
        self.reg = reg
        self.m_pos_: np.ndarray | None = None
        self.m_neg_: np.ndarray | None = None
        self.sw_: np.ndarray | None = None
        self.sb_: np.ndarray | None = None
        self.sw_used_: np.ndarray | None = None
        self.regularized_: bool = False
        self.w_: np.ndarray | None = None
        self.threshold_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CustomLDA":
        X64 = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        X_pos = X64[y_arr == 1]
        X_neg = X64[y_arr != 1]
        self.m_pos_ = X_pos.mean(axis=0)
        self.m_neg_ = X_neg.mean(axis=0)

        d_pos = X_pos - self.m_pos_
        d_neg = X_neg - self.m_neg_
        self.sw_ = (d_pos.T @ d_pos) + (d_neg.T @ d_neg)
        diff = self.m_pos_ - self.m_neg_
        self.sb_ = np.outer(diff, diff)

        d = X64.shape[1]
        eigs = np.linalg.eigvalsh(0.5 * (self.sw_ + self.sw_.T))
        min_eig = float(np.min(eigs))
        max_eig = float(np.max(eigs))
        cond = (max_eig / min_eig) if min_eig > 1e-12 else np.inf
        if min_eig <= 1e-12 or cond > 1e12:
            self.sw_used_ = self.sw_ + self.reg * np.eye(d, dtype=np.float64)
            self.regularized_ = True
        else:
            self.sw_used_ = self.sw_.copy()
            self.regularized_ = False

        w = np.linalg.solve(self.sw_used_, diff)
        norm = float(np.linalg.norm(w))
        if norm > 0.0:
            w = w / norm
        if float(w @ diff) < 0.0:
            w = -w
        self.w_ = w
        self.threshold_ = 0.5 * float(w @ (self.m_pos_ + self.m_neg_))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.w_ is None:
            raise RuntimeError("CustomLDA chưa được fit.")
        return np.asarray(X, dtype=np.float64) @ self.w_

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.transform(X) - self.threshold_


def run_lda_b6(
    X_feat_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_feat_val_scaled: np.ndarray,
    y_val: np.ndarray,
    figures_dir: str,
) -> dict[str, Any]:
    """Huấn luyện & kiểm chứng CustomLDA hai lớp với bài toán trị riêng tổng quát và sklearn LDA (B6.4)."""
    os.makedirs(figures_dir, exist_ok=True)
    configure_plot_style()

    lda = CustomLDA(reg=1e-3).fit(X_feat_train_scaled, y_train)
    # Kiểm chứng qua bài toán trị riêng tổng quát S_B w = λ S_W w
    eigvals, eigvecs = sp_linalg.eigh(lda.sb_, lda.sw_used_)
    w_eig = eigvecs[:, -1]
    w_eig = w_eig / np.linalg.norm(w_eig)
    if float(w_eig @ (lda.m_pos_ - lda.m_neg_)) < 0.0:
        w_eig = -w_eig
    cos_eig = float(np.abs(np.dot(lda.w_, w_eig)))

    # Kiểm chứng với sklearn LDA
    sk_lda = LinearDiscriminantAnalysis().fit(X_feat_train_scaled, y_train)
    w_sk = sk_lda.coef_[0] / np.linalg.norm(sk_lda.coef_[0])
    cos_sk = float(np.abs(np.dot(lda.w_, w_sk)))

    z_tr = lda.transform(X_feat_train_scaled)
    z_va = lda.transform(X_feat_val_scaled)
    val_auc = float(roc_auc_score(y_val, z_va))
    val_map100 = _fast_map_at_k(y_val, z_va, 100)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for ax, z, yy, title in [
        (axes[0], z_tr, y_train, "(a) Tập Train (60%)"),
        (axes[1], z_va, y_val, f"(b) Tập Val (20%) – ROC-AUC={val_auc:.4f}, MAP@100={val_map100:.4f}"),
    ]:
        lo, hi = np.quantile(z, [0.005, 0.995])
        bins = np.linspace(lo, hi, 40)
        ax.hist(z[yy == 0], bins=bins, density=True, alpha=0.55, color="#2b7bba", label="FLAG=0 (Bình thường)")
        ax.hist(z[yy == 1], bins=bins, density=True, alpha=0.55, color="#d95f02", label="FLAG=1 (Trộm điện)")
        ax.axvline(lda.threshold_, color="#222222", linestyle="--", linewidth=1.2, label="Ngưỡng giữa 2 tâm")
        ax.set_xlabel("Tọa độ chiếu LDA 1D (z = wᵀx)")
        ax.set_ylabel("Mật độ xác suất")
        ax.set_title(title, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(f"Hình 3.4: Phân bố chiếu LDA hai lớp tự cài đặt (cos vs eig={cos_eig:.6f}, vs sklearn={cos_sk:.6f})", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b6_4_lda_projection.png"), bbox_inches="tight")
    plt.close(fig)

    print(
        f"  - [OK] CustomLDA: regularized={lda.regularized_}, cos(eig)={cos_eig:.6f}, "
        f"cos(sklearn)={cos_sk:.6f}, Val AUC={val_auc:.4f}, Val MAP@100={val_map100:.4f}"
    )
    return {
        "lda": lda,
        "cos_eig": cos_eig,
        "cos_sklearn": cos_sk,
        "val_auc": val_auc,
        "val_map100": val_map100,
    }


def run_feature_selection_b6(
    X_feat_train_df: pd.DataFrame,
    y_train: np.ndarray,
    X_feat_val_df: pd.DataFrame,
    y_val: np.ndarray,
    tables_dir: str,
    seed: int,
) -> dict[str, Any]:
    """Chọn lọc đặc trưng theo 3 họ (Filter, Wrapper SFS, Embedded L1) chỉ trên Train -> Val (B6.4)."""
    os.makedirs(tables_dir, exist_ok=True)
    feat_names = list(X_feat_train_df.columns)
    scaler = StandardScaler().fit(X_feat_train_df.to_numpy(dtype=np.float64))
    X_tr = scaler.transform(X_feat_train_df.to_numpy(dtype=np.float64))
    X_va = scaler.transform(X_feat_val_df.to_numpy(dtype=np.float64))

    def _make_lr(c_val: float, l1: bool = False) -> LogisticRegression:
        try:
            if l1:
                return LogisticRegression(alpha=1.0 / c_val, l1_ratio=1.0, solver="liblinear", max_iter=1000, random_state=seed)
            return LogisticRegression(alpha=1.0 / c_val, solver="lbfgs", max_iter=1000, random_state=seed)
        except TypeError:
            if l1:
                return LogisticRegression(penalty="l1", C=c_val, solver="liblinear", max_iter=1000, random_state=seed)
            return LogisticRegression(C=c_val, solver="lbfgs", max_iter=1000, random_state=seed)

    def _eval_subset(idxs: list[int]) -> tuple[float, float, float]:
        clf = _make_lr(1.0, l1=False)
        clf.fit(X_tr[:, idxs], y_train)
        p = clf.predict_proba(X_va[:, idxs])[:, 1]
        return float(roc_auc_score(y_val, p)), _fast_map_at_k(y_val, p, 100), _fast_map_at_k(y_val, p, 200)

    # 1. Filter: xếp hạng Fisher trên Train + loại bỏ dư thừa |r| > 0.90
    f_scores = np.array([fisher_score(X_tr[:, j], y_train) for j in range(len(feat_names))])
    cmat = np.abs(corr_matrix(X_tr))
    rank_order = np.argsort(-f_scores)
    pruned_idx: list[int] = []
    for j in rank_order:
        if all(cmat[j, k] <= 0.90 for k in pruned_idx):
            pruned_idx.append(int(j))

    best_filter = (-1.0, pruned_idx, 0.0, 0.0)
    for k in range(3, len(pruned_idx) + 1):
        sub = pruned_idx[:k]
        auc, m100, m200 = _eval_subset(sub)
        if auc > best_filter[0]:
            best_filter = (auc, sub, m100, m200)
    filter_cols = [feat_names[i] for i in best_filter[1]]

    # 2. Wrapper: Sequential Forward Selection (SFS) tối đa 12 đặc trưng theo Val ROC-AUC
    selected_sfs: list[int] = []
    remaining = list(range(len(feat_names)))
    best_sfs_score = -1.0
    best_sfs_subset: list[int] = []
    best_sfs_m100 = 0.0
    best_sfs_m200 = 0.0
    max_sfs = min(12, len(feat_names))
    for _step in range(max_sfs):
        cand_best = (-1.0, -1, 0.0, 0.0)
        for j in remaining:
            auc, m100, m200 = _eval_subset(selected_sfs + [j])
            if auc > cand_best[0]:
                cand_best = (auc, j, m100, m200)
        selected_sfs.append(cand_best[1])
        remaining.remove(cand_best[1])
        if cand_best[0] > best_sfs_score:
            best_sfs_score = cand_best[0]
            best_sfs_subset = list(selected_sfs)
            best_sfs_m100 = cand_best[2]
            best_sfs_m200 = cand_best[3]
    sfs_cols = [feat_names[i] for i in best_sfs_subset]

    # 3. Embedded: Logistic Regression L1 (tune C trên Val)
    best_l1 = (-1.0, 0.05, [], 0.0, 0.0)
    for c_val in [0.005, 0.01, 0.05, 0.1, 0.5]:
        clf_l1 = _make_lr(c_val, l1=True)
        clf_l1.fit(X_tr, y_train)
        keep_idx = [j for j in range(len(feat_names)) if abs(clf_l1.coef_[0, j]) > 1e-3]
        if not keep_idx:
            continue
        p = clf_l1.predict_proba(X_va)[:, 1]
        auc = float(roc_auc_score(y_val, p))
        m100 = _fast_map_at_k(y_val, p, 100)
        m200 = _fast_map_at_k(y_val, p, 200)
        if auc > best_l1[0]:
            best_l1 = (auc, c_val, keep_idx, m100, m200)
    l1_cols = [feat_names[i] for i in best_l1[2]]

    rows = [
        {
            "Ho_chon_dac_trung": "Filter (Fisher + |r|<=0.90)",
            "So_dac_trung": len(filter_cols),
            "Val_ROC_AUC": round(best_filter[0], 4),
            "Val_MAP@100": round(best_filter[2], 4),
            "Val_MAP@200": round(best_filter[3], 4),
            "Tham_so": f"top_k={len(filter_cols)}",
            "Danh_sach_dac_trung": ", ".join(filter_cols),
        },
        {
            "Ho_chon_dac_trung": "Wrapper (SFS)",
            "So_dac_trung": len(sfs_cols),
            "Val_ROC_AUC": round(best_sfs_score, 4),
            "Val_MAP@100": round(best_sfs_m100, 4),
            "Val_MAP@200": round(best_sfs_m200, 4),
            "Tham_so": f"max_steps={max_sfs}",
            "Danh_sach_dac_trung": ", ".join(sfs_cols),
        },
        {
            "Ho_chon_dac_trung": "Embedded (L1 Logistic)",
            "So_dac_trung": len(l1_cols),
            "Val_ROC_AUC": round(best_l1[0], 4),
            "Val_MAP@100": round(best_l1[3], 4),
            "Val_MAP@200": round(best_l1[4], 4),
            "Tham_so": f"C={best_l1[1]}",
            "Danh_sach_dac_trung": ", ".join(l1_cols),
        },
    ]
    sel_df = pd.DataFrame(rows)
    out_path = os.path.join(tables_dir, "tbl_b6_4_feature_selection.csv")
    sel_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"  - Đã xuất: {out_path}")

    # Chọn bộ đặc trưng tốt nhất theo Val ROC-AUC (không chạm vào Test)
    best_idx = int(np.argmax([best_filter[0], best_sfs_score, best_l1[0]]))
    best_method_cols = [filter_cols, sfs_cols, l1_cols][best_idx]
    best_method_name = ["Filter", "SFS", "L1"][best_idx]
    print(f"  - Bộ chọn đặc trưng tốt nhất trên Val: {best_method_name} ({len(best_method_cols)} đặc trưng)")
    return {
        "filter_cols": filter_cols,
        "sfs_cols": sfs_cols,
        "l1_cols": l1_cols,
        "best_name": best_method_name,
        "best_cols": best_method_cols,
        "table": sel_df,
    }
