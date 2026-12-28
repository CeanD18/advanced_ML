"""Module đọc dữ liệu SGCC, tiền xử lý (Zheng 2018 [9] & phương án đối chứng R1),
phân tích EDA (B1.2–B1.3) và chia dữ liệu phân tầng 60/20/20 (B1.4).
"""

from __future__ import annotations

import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.model_selection import train_test_split


def configure_plot_style() -> None:
    """Thiết lập cấu hình Matplotlib rõ nét, hỗ trợ tiếng Việt tốt."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "axes.unicode_minus": False,
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.titlesize": 13.5,
            "savefig.dpi": 300,
        }
    )


def _detect_special_columns(columns: list[str]) -> tuple[str, str]:
    """Tự động nhận diện cột mã khách hàng (CONS_NO) và cột nhãn (FLAG)."""
    col_lower = {c.lower().strip(): c for c in columns}
    id_candidates = ["cons_no", "id", "customer_id", "meter_id"]
    label_candidates = ["flag", "label", "target", "y"]
    id_col = next((col_lower[k] for k in id_candidates if k in col_lower), "")
    label_col = next((col_lower[k] for k in label_candidates if k in col_lower), "")
    if not id_col or not label_col:
        raise ValueError(
            f"Không nhận diện được cột ID ({id_col}) hoặc cột nhãn ({label_col}) trong {columns[:5]}...{columns[-5:]}"
        )
    return id_col, label_col


def _parse_date_columns(date_cols: list[str]) -> pd.DatetimeIndex:
    """Chuyển tên cột ngày sang kiểu datetime chuẩn, tránh lỗi nhầm thứ tự chuỗi."""
    for fmt in ("%Y/%m/%d", "%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return pd.DatetimeIndex(pd.to_datetime(date_cols, format=fmt))
        except (ValueError, TypeError):
            continue
    return pd.DatetimeIndex(pd.to_datetime(date_cols, format="mixed"))


def load_sgcc_data(
    csv_path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex, dict[str, Any]]:
    """Đọc dữ liệu SGCC, sắp xếp cột ngày tăng dần và loại bỏ trùng lặp ID nếu có."""
    print(f"[B1] Đang đọc dữ liệu SGCC từ: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    cols = list(df.columns)
    id_col, label_col = _detect_special_columns(cols)
    date_cols = [c for c in cols if c not in (id_col, label_col)]

    parsed_dates = _parse_date_columns(date_cols)
    order = np.argsort(parsed_dates.to_numpy())
    sorted_date_cols = [date_cols[i] for i in order]
    sorted_dates = pd.DatetimeIndex(parsed_dates.to_numpy()[order])

    n_rows_initial = len(df)
    dup_exact = int(df.duplicated().sum())
    dup_ids = int(df[id_col].duplicated().sum())
    if dup_ids > 0:
        df = df.drop_duplicates(subset=[id_col], keep="first").reset_index(drop=True)
    n_rows_after = len(df)

    # Dùng float32 để tiết kiệm bộ nhớ (~175 MB cho 42.372 x 1.034 theo lưu ý đề bài)
    X_raw_nan = df[sorted_date_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    y = pd.to_numeric(df[label_col], errors="raise").to_numpy(dtype=np.int64)
    ids = df[id_col].astype(str).to_numpy()

    unique_labels = set(np.unique(y).tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(f"Cột nhãn FLAG có giá trị ngoài {{0, 1}}: {unique_labels}")

    load_stats = {
        "n_rows_initial": n_rows_initial,
        "n_rows_after": n_rows_after,
        "n_days": len(sorted_date_cols),
        "dup_exact": dup_exact,
        "dup_ids": dup_ids,
        "n_removed_dup": n_rows_initial - n_rows_after,
        "date_start": sorted_dates.min().strftime("%Y-%m-%d"),
        "date_end": sorted_dates.max().strftime("%Y-%m-%d"),
        "id_col": id_col,
        "label_col": label_col,
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "pos_rate_pct": float(np.mean(y == 1) * 100.0),
        "memory_mb_float32": float(X_raw_nan.nbytes / (1024 * 1024)),
    }
    print(
        f"  - Kích thước: {n_rows_after:,} khách hàng x {len(sorted_date_cols):,} ngày "
        f"({load_stats['date_start']} -> {load_stats['date_end']}), "
        f"trùng ID={dup_ids}, lớp 1={load_stats['n_pos']:,} ({load_stats['pos_rate_pct']:.2f}%)"
    )
    return X_raw_nan, y, ids, sorted_dates, load_stats


def _row_minmax_scale(X: np.ndarray) -> np.ndarray:
    """Chuẩn hóa Min-Max theo từng khách hàng (Eq. (3) của Zheng et al. 2018 [9])."""
    row_min = np.min(X, axis=1, keepdims=True)
    row_max = np.max(X, axis=1, keepdims=True)
    denom = row_max - row_min
    X_mm = np.zeros_like(X, dtype=np.float32)
    np.divide(X - row_min, denom, out=X_mm, where=denom > 0.0)
    return X_mm


def preprocess_zheng2018(
    X_raw_nan: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Tiền xử lý đúng theo mục IV-A của bài báo Zheng et al. (2018) [9]:
    - Eq. (1): Nội suy điểm thiếu bằng trung bình 2 lân cận nếu cả hai tồn tại, ngược lại điền 0.
    - Eq. (2): Quy tắc 'three-sigma rule of thumb' theo công thức [9]: cắt ngưỡng trên avg(x) + 2*std(x),
               đồng thời đưa giá trị âm về 0.
    - Eq. (3): Chuẩn hóa Min-Max theo từng khách hàng: (x_i - min(x)) / (max(x) - min(x)).
    """
    n_rows, n_days = X_raw_nan.shape
    nan_mask = np.isnan(X_raw_nan)
    n_nan_before = int(nan_mask.sum())
    total_cells = int(X_raw_nan.size)

    raw_min = float(np.nanmin(X_raw_nan))
    raw_max = float(np.nanmax(X_raw_nan))
    raw_mean = float(np.nanmean(X_raw_nan))

    # Eq. (1): vector hóa hoàn toàn
    X_imp = np.where(nan_mask, 0.0, X_raw_nan).astype(np.float32, copy=True)
    n_interp_mid = 0
    if n_days >= 3:
        mid_nan = nan_mask[:, 1:-1]
        left_ok = ~nan_mask[:, :-2]
        right_ok = ~nan_mask[:, 2:]
        fill_mid_mask = mid_nan & left_ok & right_ok
        n_interp_mid = int(fill_mid_mask.sum())
        mid_avg = 0.5 * (X_imp[:, :-2] + X_imp[:, 2:])
        X_imp[:, 1:-1] = np.where(fill_mid_mask, mid_avg, X_imp[:, 1:-1])

    n_filled_zero = n_nan_before - n_interp_mid

    # Đưa giá trị âm về 0 trước hoặc cùng bước Eq. (2)
    n_neg_clipped = int((X_imp < 0.0).sum())
    X_imp_nonneg = np.maximum(X_imp, 0.0)

    # Eq. (2): f(x_i) = avg(x) + 2*std(x) nếu x_i > avg(x) + 2*std(x), theo [9]
    row_mean = np.mean(X_imp_nonneg, axis=1, keepdims=True, dtype=np.float64)
    row_std = np.std(X_imp_nonneg, axis=1, keepdims=True, dtype=np.float64)
    upper_bound = np.maximum(row_mean + 2.0 * row_std, 0.0).astype(np.float32)
    n_outliers_upper = int((X_imp_nonneg > upper_bound).sum())
    X_clean_unnorm = np.minimum(X_imp_nonneg, upper_bound).astype(np.float32)

    # Eq. (3): Min-Max theo từng khách hàng
    X_minmax = _row_minmax_scale(X_clean_unnorm)

    if np.isnan(X_clean_unnorm).any() or np.isinf(X_clean_unnorm).any():
        raise ValueError("X_clean_unnorm còn NaN hoặc Inf sau tiền xử lý Zheng [9]!")
    if np.isnan(X_minmax).any() or np.isinf(X_minmax).any():
        raise ValueError("X_minmax còn NaN hoặc Inf sau chuẩn hóa Eq. (3)!")

    stats = {
        "method": "Zheng2018 [9] (Eq.1 interp + Eq.2 mean+2std + Eq.3 MinMax)",
        "total_cells": total_cells,
        "n_nan_before": n_nan_before,
        "pct_nan_before": float(n_nan_before / total_cells * 100.0),
        "n_interp_mid": n_interp_mid,
        "n_filled_zero": n_filled_zero,
        "n_neg_clipped": n_neg_clipped,
        "n_outliers_upper": n_outliers_upper,
        "raw_min": raw_min,
        "raw_max": raw_max,
        "raw_mean": raw_mean,
        "clean_min": float(np.min(X_clean_unnorm)),
        "clean_max": float(np.max(X_clean_unnorm)),
        "clean_mean": float(np.mean(X_clean_unnorm)),
        "n_rows": n_rows,
        "n_days": n_days,
    }
    return X_clean_unnorm, X_minmax, stats


def preprocess_alt_zerofill(
    X_raw_nan: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Phương án tiền xử lý đối chứng (R1): điền 0 toàn bộ giá trị NaN + cắt ngoại lai 3*std
    (giữ nguyên thông tin khuyết thiếu qua các biến chỉ báo thiếu khi rút trích đặc trưng).
    """
    nan_mask = np.isnan(X_raw_nan)
    X_fill = np.where(nan_mask, 0.0, X_raw_nan).astype(np.float32)
    n_neg_clipped = int((X_fill < 0.0).sum())
    X_fill = np.maximum(X_fill, 0.0)

    row_mean = np.mean(X_fill, axis=1, keepdims=True, dtype=np.float64)
    row_std = np.std(X_fill, axis=1, keepdims=True, dtype=np.float64)
    upper_bound = np.maximum(row_mean + 3.0 * row_std, 0.0).astype(np.float32)
    n_outliers_upper = int((X_fill > upper_bound).sum())
    X_alt_unnorm = np.minimum(X_fill, upper_bound).astype(np.float32)
    X_alt_minmax = _row_minmax_scale(X_alt_unnorm)

    stats = {
        "method": "ZeroFill + 3*std + MissingIndicators (R1 alt)",
        "n_filled_zero": int(nan_mask.sum()),
        "n_neg_clipped": n_neg_clipped,
        "n_outliers_upper": n_outliers_upper,
        "clean_mean": float(np.mean(X_alt_unnorm)),
        "clean_max": float(np.max(X_alt_unnorm)),
    }
    return X_alt_unnorm, X_alt_minmax, stats


def _fisher_1d(x: np.ndarray, y: np.ndarray) -> float:
    x1, x0 = x[y == 1], x[y == 0]
    return float((x1.mean() - x0.mean()) ** 2 / (x1.var() + x0.var() + 1e-12))


def compute_missingness_stats(
    X_raw_nan: np.ndarray, y: np.ndarray, dates: pd.DatetimeIndex, tables_dir: str
) -> dict[str, Any]:
    """Thống kê tỉ lệ thiếu theo khách hàng và theo nhãn (B1.3 & R1)."""
    os.makedirs(tables_dir, exist_ok=True)
    nan_mask = np.isnan(X_raw_nan)
    cust_missing = nan_mask.mean(axis=1).astype(np.float64)
    daily_missing = nan_mask.mean(axis=0).astype(np.float64) * 100.0

    rows = []
    for label_name, arr in [
        ("Toàn bộ (ALL)", cust_missing),
        ("Bình thường (FLAG=0)", cust_missing[y == 0]),
        ("Trộm điện (FLAG=1)", cust_missing[y == 1]),
    ]:
        rows.append(
            {
                "Nhom": label_name,
                "So_khach_hang": int(len(arr)),
                "Mean_missing_pct": round(float(np.mean(arr) * 100.0), 4),
                "Median_missing_pct": round(float(np.median(arr) * 100.0), 4),
                "Std_missing_pct": round(float(np.std(arr) * 100.0), 4),
                "Q25_missing_pct": round(float(np.quantile(arr, 0.25) * 100.0), 4),
                "Q75_missing_pct": round(float(np.quantile(arr, 0.75) * 100.0), 4),
                "Pct_khach_thieu_gt50": round(float(np.mean(arr > 0.5) * 100.0), 4),
                "Pct_khach_thieu_0": round(float(np.mean(arr == 0.0) * 100.0), 4),
            }
        )

    fisher_miss = _fisher_1d(cust_missing, y)
    u_stat, p_val = mannwhitneyu(
        cust_missing[y == 1], cust_missing[y == 0], alternative="two-sided"
    )
    for row in rows:
        row["Fisher_score_vs_label"] = round(fisher_miss, 6)
        row["MannWhitney_U"] = round(float(u_stat), 2)
        row["MannWhitney_p_value"] = f"{p_val:.3e}"

    out_path = os.path.join(tables_dir, "tbl_r1_missingness_by_label.csv")
    df_miss = pd.DataFrame(rows)
    df_miss.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"  - Đã xuất: {out_path} (Fisher missing={fisher_miss:.6f}, Mann-Whitney p={p_val:.3e})")

    return {
        "cust_missing": cust_missing,
        "daily_missing_pct": daily_missing,
        "fisher_missing": fisher_miss,
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p": float(p_val),
        "table": df_miss,
    }


def stratified_split_60_20_20(
    ids: np.ndarray, y: np.ndarray, seed: int, tables_dir: str
) -> dict[str, np.ndarray]:
    """Chia dữ liệu ngẫu nhiên phân tầng theo FLAG tỷ lệ 60/20/20 theo khách hàng (B1.4)."""
    os.makedirs(tables_dir, exist_ok=True)
    indices = np.arange(len(y))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices, y, test_size=0.40, stratify=y, random_state=seed
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    # Kiểm chứng tuyệt đối không chồng lấp khách hàng giữa 3 tập
    s_tr, s_va, s_te = set(ids[idx_train]), set(ids[idx_val]), set(ids[idx_test])
    assert len(s_tr & s_va) == 0, "Rò rỉ khách hàng giữa Train và Val!"
    assert len(s_tr & s_te) == 0, "Rò rỉ khách hàng giữa Train và Test!"
    assert len(s_va & s_te) == 0, "Rò rỉ khách hàng giữa Val và Test!"
    assert len(s_tr) + len(s_va) + len(s_te) == len(ids), "Thiếu khách hàng sau khi chia!"

    def _row(name: str, y_sub: np.ndarray) -> dict[str, Any]:
        n_tot = len(y_sub)
        n_pos = int((y_sub == 1).sum())
        n_neg = int((y_sub == 0).sum())
        return {
            "Tap_du_lieu": name,
            "Ty_le_pct": round(n_tot / len(y) * 100.0, 2),
            "Tong_khach_hang": n_tot,
            "Lop_0_Binh_thuong": n_neg,
            "Lop_1_Trom_dien": n_pos,
            "Ty_le_lop_1_pct": round(n_pos / n_tot * 100.0, 4),
            "SEED": seed,
        }

    split_df = pd.DataFrame(
        [
            _row("Train (60%)", y_train),
            _row("Validation (20%)", y_val),
            _row("Test (20%)", y_test),
            _row("Tổng cộng (100%)", y),
        ]
    )
    out_path = os.path.join(tables_dir, "tbl_b1_data_split.csv")
    split_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"  - Đã xuất: {out_path} (60/20/20, SEED={seed}, 0 khách hàng chồng lấp)")

    return {
        "idx_train": idx_train,
        "idx_val": idx_val,
        "idx_test": idx_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }


def export_preprocessing_and_eda(
    X_raw_nan: np.ndarray,
    X_clean_unnorm: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    dates: pd.DatetimeIndex,
    zheng_stats: dict[str, Any],
    alt_stats: dict[str, Any],
    load_stats: dict[str, Any],
    miss_info: dict[str, Any],
    figures_dir: str,
    tables_dir: str,
) -> None:
    """Xuất Bảng tóm tắt tiền xử lý, Từ điển dữ liệu và 4 hình EDA (B1.2, B1.3)."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    configure_plot_style()

    # 1. Bảng tóm tắt tiền xử lý
    prep_rows = [
        {"Chi_tieu": "Số khách hàng (dòng)", "Truoc_xu_ly": load_stats["n_rows_initial"], "Sau_Zheng2018": load_stats["n_rows_after"], "Sau_ZeroFill_R1": load_stats["n_rows_after"]},
        {"Chi_tieu": "Số cột ngày", "Truoc_xu_ly": load_stats["n_days"], "Sau_Zheng2018": load_stats["n_days"], "Sau_ZeroFill_R1": load_stats["n_days"]},
        {"Chi_tieu": "Số dòng trùng ID", "Truoc_xu_ly": load_stats["dup_ids"], "Sau_Zheng2018": 0, "Sau_ZeroFill_R1": 0},
        {"Chi_tieu": "Tổng số ô tiêu thụ", "Truoc_xu_ly": zheng_stats["total_cells"], "Sau_Zheng2018": zheng_stats["total_cells"], "Sau_ZeroFill_R1": zheng_stats["total_cells"]},
        {"Chi_tieu": "Tổng số ô NaN", "Truoc_xu_ly": zheng_stats["n_nan_before"], "Sau_Zheng2018": 0, "Sau_ZeroFill_R1": 0},
        {"Chi_tieu": "Tỷ lệ ô NaN (%)", "Truoc_xu_ly": round(zheng_stats["pct_nan_before"], 4), "Sau_Zheng2018": 0.0, "Sau_ZeroFill_R1": 0.0},
        {"Chi_tieu": "Ô NaN nội suy TB 2 lân cận (Eq.1)", "Truoc_xu_ly": 0, "Sau_Zheng2018": zheng_stats["n_interp_mid"], "Sau_ZeroFill_R1": 0},
        {"Chi_tieu": "Ô NaN điền 0", "Truoc_xu_ly": 0, "Sau_Zheng2018": zheng_stats["n_filled_zero"], "Sau_ZeroFill_R1": alt_stats["n_filled_zero"]},
        {"Chi_tieu": "Giá trị âm đưa về 0", "Truoc_xu_ly": zheng_stats["n_neg_clipped"], "Sau_Zheng2018": 0, "Sau_ZeroFill_R1": 0},
        {"Chi_tieu": "Ngoại lai bị cắt (Eq.2: 2*std / alt: 3*std)", "Truoc_xu_ly": 0, "Sau_Zheng2018": zheng_stats["n_outliers_upper"], "Sau_ZeroFill_R1": alt_stats["n_outliers_upper"]},
        {"Chi_tieu": "Giá trị nhỏ nhất (kWh)", "Truoc_xu_ly": round(zheng_stats["raw_min"], 4), "Sau_Zheng2018": round(zheng_stats["clean_min"], 4), "Sau_ZeroFill_R1": 0.0},
        {"Chi_tieu": "Giá trị lớn nhất (kWh)", "Truoc_xu_ly": round(zheng_stats["raw_max"], 4), "Sau_Zheng2018": round(zheng_stats["clean_max"], 4), "Sau_ZeroFill_R1": round(alt_stats["clean_max"], 4)},
        {"Chi_tieu": "Giá trị trung bình (kWh)", "Truoc_xu_ly": round(zheng_stats["raw_mean"], 4), "Sau_Zheng2018": round(zheng_stats["clean_mean"], 4), "Sau_ZeroFill_R1": round(alt_stats["clean_mean"], 4)},
    ]
    prep_path = os.path.join(tables_dir, "tbl_b1_preprocessing_summary.csv")
    pd.DataFrame(prep_rows).to_csv(prep_path, index=False, encoding="utf-8-sig")

    # 2. Từ điển dữ liệu gốc (B1.2)
    dict_rows = [
        {"Ten_bien": "CONS_NO", "Y_nghia": "Mã định danh duy nhất của khách hàng (đã ẩn danh)", "Don_vi": "Chuỗi ký tự", "Kieu_du_lieu": "string", "Thang_do": "Định danh (Nominal)"},
        {"Ten_bien": "FLAG", "Y_nghia": "Nhãn biến mục tiêu: 0 = bình thường, 1 = trộm điện", "Don_vi": "Nhị phân {0, 1}", "Kieu_du_lieu": "int64", "Thang_do": "Định danh nhị phân"},
        {"Ten_bien": f"{load_stats['date_start']} .. {load_stats['date_end']} ({load_stats['n_days']} cột)", "Y_nghia": "Sản lượng điện năng tiêu thụ theo ngày của công tơ", "Don_vi": "kWh", "Kieu_du_lieu": "float32", "Thang_do": "Tỉ lệ (Ratio)"},
    ]
    dict_path = os.path.join(tables_dir, "tbl_b1_data_dictionary.csv")
    pd.DataFrame(dict_rows).to_csv(dict_path, index=False, encoding="utf-8-sig")

    # 3. Hình EDA 1: Phân bố nhãn
    n_total = len(y)
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bars = ax.bar(
        ["0 - Bình thường", "1 - Trộm điện"],
        [n0, n1],
        color=["#2b7bba", "#d95f02"],
        width=0.52,
        edgecolor="#333333",
        linewidth=0.8,
    )
    for bar, cnt in zip(bars, [n0, n1]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + n_total * 0.015,
            f"{cnt:,} hộ\n({cnt / n_total * 100:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_ylim(0, max(n0, n1) * 1.18)
    ax.set_ylabel("Số lượng khách hàng (hộ)")
    ax.set_xlabel("Nhãn phân loại (FLAG)")
    ax.set_title("Hình 1.1: Phân bố nhãn khách hàng trong bộ dữ liệu SGCC", fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b1_1_label_distribution.png"), bbox_inches="tight")
    plt.close(fig)

    # 4. Hình EDA 2: Phân tích khuyết thiếu (theo thời gian & theo nhãn)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    s_miss = pd.Series(miss_info["daily_missing_pct"], index=dates)
    monthly = s_miss.resample("ME").mean()
    m_labels = [d.strftime("%Y-%m") for d in monthly.index]
    x_pos = np.arange(len(monthly))
    axes[0].plot(x_pos, monthly.to_numpy(), marker="o", markersize=4, linewidth=2.0, color="#1b7837", label="TB theo tháng")
    axes[0].fill_between(x_pos, monthly.to_numpy(), alpha=0.15, color="#1b7837")
    overall_m = float(np.mean(miss_info["daily_missing_pct"]))
    axes[0].axhline(overall_m, color="#c51b7d", linestyle="--", linewidth=1.4, label=f"TB toàn bộ: {overall_m:.2f}%")
    tick_idx = list(range(0, len(m_labels), max(1, len(m_labels) // 8)))
    if len(m_labels) - 1 not in tick_idx:
        tick_idx.append(len(m_labels) - 1)
    axes[0].set_xticks(tick_idx)
    axes[0].set_xticklabels([m_labels[i] for i in tick_idx], rotation=30, ha="right")
    axes[0].set_ylabel("Tỷ lệ giá trị thiếu NaN (%)")
    axes[0].set_xlabel("Thời gian (Tháng)")
    axes[0].set_title("(a) Tỷ lệ NaN trung bình theo tháng", fontweight="bold")
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    cm = miss_info["cust_missing"] * 100.0
    bins = np.linspace(0, 100, 26)
    axes[1].hist(cm[y == 0], bins=bins, density=True, alpha=0.55, color="#2b7bba", label=f"FLAG=0 (med={np.median(cm[y==0]):.1f}%)")
    axes[1].hist(cm[y == 1], bins=bins, density=True, alpha=0.55, color="#d95f02", label=f"FLAG=1 (med={np.median(cm[y==1]):.1f}%)")
    axes[1].set_xlabel("Tỷ lệ ngày bị thiếu theo khách hàng (%)")
    axes[1].set_ylabel("Mật độ xác suất (1/%)")
    axes[1].set_title(f"(b) Phân bố tỷ lệ thiếu theo nhãn (Fisher={miss_info['fisher_missing']:.4f})", fontweight="bold")
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    fig.suptitle("Hình 1.2: Phân tích dữ liệu khuyết thiếu theo thời gian và theo nhãn", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b1_2_missing_analysis.png"), bbox_inches="tight")
    plt.close(fig)

    # 5. Hình EDA 3: Phân bố tiêu thụ & hiệu quả cắt ngoại lai Eq. (2)
    raw_cust_mean = np.nanmean(np.where(np.isnan(X_raw_nan), np.nan, np.maximum(X_raw_nan, 0.0)), axis=1)
    raw_cust_mean = np.nan_to_num(raw_cust_mean, nan=0.0)
    clean_cust_mean = np.mean(X_clean_unnorm, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    log_m0 = np.log1p(clean_cust_mean[y == 0])
    log_m1 = np.log1p(clean_cust_mean[y == 1])
    bins_log = np.linspace(0, np.quantile(np.log1p(clean_cust_mean), 0.995), 40)
    axes[0].hist(log_m0, bins=bins_log, density=True, alpha=0.55, color="#2b7bba", label=f"FLAG=0 (TB={clean_cust_mean[y==0].mean():.2f} kWh)")
    axes[0].hist(log_m1, bins=bins_log, density=True, alpha=0.55, color="#d95f02", label=f"FLAG=1 (TB={clean_cust_mean[y==1].mean():.2f} kWh)")
    axes[0].set_xlabel("log(1 + TB sản lượng ngày) [log(1 + kWh)]")
    axes[0].set_ylabel("Mật độ xác suất")
    axes[0].set_title("(a) Phân bố mức tiêu thụ trung bình theo nhãn", fontweight="bold")
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    q_levels = [0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
    q_raw = np.quantile(raw_cust_mean, q_levels)
    q_clean = np.quantile(clean_cust_mean, q_levels)
    xq = np.arange(len(q_levels))
    w = 0.36
    axes[1].bar(xq - w / 2, q_raw, width=w, color="#8da0cb", edgecolor="#333333", label="Trước xử lý (kWh)")
    axes[1].bar(xq + w / 2, q_clean, width=w, color="#fc8d62", edgecolor="#333333", label="Sau Eq.(2) Zheng [9] (kWh)")
    axes[1].set_yscale("log")
    axes[1].set_xticks(xq)
    axes[1].set_xticklabels([f"P{q*100:g}" for q in q_levels])
    axes[1].set_xlabel("Phân vị mức tiêu thụ trung bình hộ")
    axes[1].set_ylabel("Sản lượng trung bình (kWh, thang log)")
    axes[1].set_title(f"(b) Tác động cắt ngoại lai ({zheng_stats['n_outliers_upper']:,} ô bị cắt)", fontweight="bold")
    axes[1].legend(frameon=True)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    fig.suptitle("Hình 1.3: Phân bố sản lượng tiêu thụ và xử lý ngoại lai theo [9]", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b1_3_consumption_outliers.png"), bbox_inches="tight")
    plt.close(fig)

    # 6. Hình EDA 4: So sánh chuỗi tiêu thụ 60 ngày của 2 hộ bình thường vs 2 hộ trộm điện
    target_start = pd.Timestamp("2015-10-01")
    cand_start = np.where(dates >= target_start)[0]
    win_start = int(cand_start[0]) if len(cand_start) > 0 else max(0, len(dates) - 90)
    win_end = min(len(dates), win_start + 60)
    win_dates = dates[win_start:win_end]
    X_win = X_clean_unnorm[:, win_start:win_end]
    overall_mean = X_clean_unnorm.mean(axis=1)
    h1 = X_win[:, :30].mean(axis=1)
    h2 = X_win[:, 30:].mean(axis=1)

    theft_mask = (y == 1) & (overall_mean > 5.0) & (h1 >= 8.0) & (h1 <= 60.0) & ((X_win[:, :30] == 0.0).mean(axis=1) <= 0.1) & (h2 < 0.45 * h1)
    t_idx = np.where(theft_mask)[0]
    if len(t_idx) < 2:
        t_idx = np.where((y == 1) & (overall_mean > 5.0) & (h1 > h2))[0]
    t_sel = t_idx[np.argsort((h1[t_idx] - h2[t_idx]) / (h1[t_idx] + 1e-8))[::-1][:2]]

    norm_mask = (y == 0) & (overall_mean > 5.0) & (X_win.mean(axis=1) >= 8.0) & (X_win.mean(axis=1) <= 35.0) & (X_win.std(axis=1) > 1.5) & ((X_win == 0.0).mean(axis=1) == 0.0) & (h2 >= 0.8 * h1) & (h2 <= 1.25 * h1)
    n_idx = np.where(norm_mask)[0]
    if len(n_idx) < 2:
        n_idx = np.where((y == 0) & (overall_mean > 5.0))[0]
    n_sel = n_idx[:2]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.2), sharex=True)
    items = [
        (n_sel[0], "Hộ bình thường #1", "#1f78b4"),
        (n_sel[1], "Hộ bình thường #2", "#33a02c"),
        (t_sel[0], "Hộ trộm điện #1", "#e31a1c"),
        (t_sel[1], "Hộ trộm điện #2", "#ff7f00"),
    ]
    x_days = np.arange(len(win_dates))
    t_ticks = [0, 14, 29, 44, len(win_dates) - 1]
    t_labels = [win_dates[i].strftime("%d/%m/%Y") for i in t_ticks]
    for ax, (idx, title, col) in zip(axes.flat, items):
        s = X_win[idx]
        ax.plot(x_days, s, color=col, linewidth=1.7, marker="o", markersize=2.3)
        ax.axvline(29.5, color="#555555", linestyle="--", linewidth=1.0, alpha=0.8)
        ax.set_title(f"{title} (ID: {str(ids[idx])[:8]}...)\nTB 30 ngày đầu: {s[:30].mean():.2f} kWh | sau: {s[30:].mean():.2f} kWh", fontweight="bold", fontsize=10.5)
        ax.set_ylabel("Sản lượng (kWh)")
        ax.set_ylim(0, max(float(s.max()) * 1.18, 5.0))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for ax in axes[1, :]:
        ax.set_xticks(t_ticks)
        ax.set_xticklabels(t_labels, rotation=18, ha="right")
        ax.set_xlabel("Thời gian (60 ngày liên tiếp)")
    fig.suptitle("Hình 1.4: So sánh chuỗi tiêu thụ điện 60 ngày (hộ bình thường vs hộ trộm điện)", fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(figures_dir, "fig_b1_4_sample_series_compare.png"), bbox_inches="tight")
    plt.close(fig)

    print(f"  - Đã xuất EDA tables ({prep_path}, {dict_path}) và 4 hình fig_b1_1..fig_b1_4.")
