"""Module tiền xử lý dữ liệu và rút trích đặc trưng cho bài toán phát hiện trộm cắp điện SGCC."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES: list[str] = [
    "mean",
    "std",
    "load_factor",
    "rms",
    "crest_factor",
    "zero_ratio",
    "skew",
    "kurtosis",
    "weekend_weekday_ratio",
]


def _detect_special_columns(columns: list[str]) -> tuple[str, str]:
    """Tự động nhận diện cột ID khách hàng và cột nhãn từ danh sách cột."""
    col_lower = {c.lower().strip(): c for c in columns}
    id_candidates = ["cons_no", "id", "customer_id", "meter_id"]
    label_candidates = ["flag", "label", "target", "y"]

    id_col = next((col_lower[k] for k in id_candidates if k in col_lower), "")
    label_col = next((col_lower[k] for k in label_candidates if k in col_lower), "")

    if not id_col or not label_col:
        raise ValueError(
            f"Không nhận diện được cột ID ({id_col}) hoặc cột nhãn ({label_col}) trong {columns[-5:]}"
        )
    return id_col, label_col


def inspect_and_load_data(
    csv_path: str,
) -> tuple[pd.DataFrame, pd.DatetimeIndex, str, str, list[str]]:
    """Đọc file CSV SGCC, in thông tin kiểm tra và sắp xếp các cột ngày tăng dần."""
    print(f"[1/4] Đang đọc dữ liệu từ: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)

    cols = list(df.columns)
    id_col, label_col = _detect_special_columns(cols)
    date_cols = [c for c in cols if c not in (id_col, label_col)]

    print(f"  - Kích thước dữ liệu (shape): {df.shape}")
    print(f"  - 10 cột đầu tiên: {cols[:10]}")
    print(f"  - 10 cột cuối cùng: {cols[-10:]}")
    print(f"  - Cột ID: '{id_col}' (dtype={df[id_col].dtype})")
    print(f"  - Cột nhãn: '{label_col}' (dtype={df[label_col].dtype})")
    print("  - Thống kê kiểu dữ liệu các cột:")
    print(df.dtypes.value_counts().to_string())

    # Phân tích và sắp xếp cột ngày theo thời gian thực (tránh lỗi thứ tự chuỗi)
    try:
        parsed_dates = pd.to_datetime(date_cols, format="%m/%d/%Y")
    except ValueError:
        parsed_dates = pd.to_datetime(date_cols)

    order = np.argsort(parsed_dates.to_numpy())
    sorted_date_cols = [date_cols[i] for i in order]
    sorted_dates = pd.DatetimeIndex(parsed_dates.to_numpy()[order])

    df = df[sorted_date_cols + [id_col, label_col]].copy()
    print(
        f"  - Đã sắp xếp {len(sorted_date_cols)} cột ngày: "
        f"{sorted_dates.min().strftime('%Y-%m-%d')} -> {sorted_dates.max().strftime('%Y-%m-%d')}"
    )
    return df, sorted_dates, id_col, label_col, sorted_date_cols


def clean_and_preprocess(
    df: pd.DataFrame,
    date_cols: list[str],
    id_col: str,
    label_col: str,
    output_dir: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Kiểm tra trùng lặp, nội suy tuyến tính theo hộ, cắt ngưỡng 3-Sigma và xuất Bảng 1."""
    os.makedirs(output_dir, exist_ok=True)

    n_rows_initial = len(df)
    n_days = len(date_cols)
    dup_exact = int(df.duplicated().sum())
    dup_ids = int(df[id_col].duplicated().sum())

    if dup_exact > 0 or dup_ids > 0:
        df = df.drop_duplicates(subset=[id_col], keep="first").reset_index(drop=True)
        print(f"  - Đã loại bỏ {n_rows_initial - len(df)} dòng trùng lặp.")

    n_rows_after = len(df)
    n_removed_dup = n_rows_initial - n_rows_after

    X_unclean = df[date_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y = df[label_col].to_numpy(dtype=np.int64)
    ids = df[id_col].astype(str).to_numpy()

    total_cells = X_unclean.size
    nan_mask = np.isnan(X_unclean)
    n_nan_before = int(nan_mask.sum())
    pct_nan_before = (n_nan_before / total_cells) * 100.0
    daily_missing_rate = nan_mask.mean(axis=0) * 100.0

    raw_min = float(np.nanmin(X_unclean))
    raw_max = float(np.nanmax(X_unclean))
    raw_mean = float(np.nanmean(X_unclean))

    # Bước 1: Nội suy tuyến tính theo chiều ngang cho từng hộ (axis=1), đầu/cuối điền 0
    # Chuyển vị để dùng interpolate theo axis=0 trên DataFrame giúp tối ưu tốc độ đáng kể
    X_interp = (
        pd.DataFrame(X_unclean)
        .T.interpolate(method="linear", axis=0, limit_area="inside")
        .T.fillna(0.0)
        .to_numpy(dtype=np.float64)
    )

    # Bước 2: Đưa giá trị âm về 0 và cắt ngưỡng ngoại lai theo quy tắc 3-Sigma từng hộ
    n_neg_clipped = int((X_interp < 0.0).sum())
    row_mean = np.mean(X_interp, axis=1, keepdims=True)
    row_std = np.std(X_interp, axis=1, keepdims=True)
    upper_bound = np.maximum(row_mean + 3.0 * row_std, 0.0)
    n_outliers_upper = int((X_interp > upper_bound).sum())

    X_clean = np.clip(X_interp, 0.0, upper_bound)

    if np.isnan(X_clean).any() or np.isinf(X_clean).any():
        raise ValueError("Ma trận X_clean vẫn còn NaN hoặc Inf sau khi làm sạch!")

    n_nan_after = int(np.isnan(X_clean).sum())
    pct_nan_after = (n_nan_after / total_cells) * 100.0
    clean_min = float(np.min(X_clean))
    clean_max = float(np.max(X_clean))
    clean_mean = float(np.mean(X_clean))

    stats_rows = [
        {"Chi_tieu": "Số dòng (khách hàng)", "Truoc_xu_ly": n_rows_initial, "Sau_xu_ly": n_rows_after},
        {"Chi_tieu": "Số cột ngày", "Truoc_xu_ly": n_days, "Sau_xu_ly": n_days},
        {"Chi_tieu": "Số dòng trùng lặp (theo ID)", "Truoc_xu_ly": dup_ids, "Sau_xu_ly": 0},
        {"Chi_tieu": "Số dòng bị loại do trùng", "Truoc_xu_ly": 0, "Sau_xu_ly": n_removed_dup},
        {"Chi_tieu": "Tổng số ô dữ liệu tiêu thụ", "Truoc_xu_ly": total_cells, "Sau_xu_ly": total_cells},
        {"Chi_tieu": "Tổng số ô NaN", "Truoc_xu_ly": n_nan_before, "Sau_xu_ly": n_nan_after},
        {"Chi_tieu": "Tỷ lệ ô NaN (%)", "Truoc_xu_ly": round(pct_nan_before, 4), "Sau_xu_ly": round(pct_nan_after, 4)},
        {"Chi_tieu": "Số giá trị âm đưa về 0", "Truoc_xu_ly": n_neg_clipped, "Sau_xu_ly": 0},
        {"Chi_tieu": "Số giá trị ngoại lai bị cắt (> mean + 3*std)", "Truoc_xu_ly": n_outliers_upper, "Sau_xu_ly": 0},
        {"Chi_tieu": "Giá trị nhỏ nhất (kWh)", "Truoc_xu_ly": round(raw_min, 4), "Sau_xu_ly": round(clean_min, 4)},
        {"Chi_tieu": "Giá trị lớn nhất (kWh)", "Truoc_xu_ly": round(raw_max, 4), "Sau_xu_ly": round(clean_max, 4)},
        {"Chi_tieu": "Giá trị trung bình (kWh)", "Truoc_xu_ly": round(raw_mean, 4), "Sau_xu_ly": round(clean_mean, 4)},
    ]
    bang_1 = pd.DataFrame(stats_rows)
    bang_1_path = os.path.join(output_dir, "bang_1_tien_xu_ly.csv")
    bang_1.to_csv(bang_1_path, index=False, encoding="utf-8-sig")

    print(
        f"  - NaN trước xử lý: {n_nan_before:,} ({pct_nan_before:.2f}%) -> Sau xử lý: {n_nan_after} (0.00%)"
    )
    print(f"  - Ngoại lai > mean+3*std bị cắt: {n_outliers_upper:,}; Âm đưa về 0: {n_neg_clipped:,}")
    print(f"  - Đã xuất: {bang_1_path}")

    stats_summary = {
        "n_rows": n_rows_after,
        "n_days": n_days,
        "n_nan_before": n_nan_before,
        "pct_nan_before": pct_nan_before,
        "n_outliers_upper": n_outliers_upper,
        "n_neg_clipped": n_neg_clipped,
    }
    return X_clean, y, ids, daily_missing_rate, stats_summary


def extract_features(X_clean: np.ndarray, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Rút trích 9 đặc trưng thống kê & phụ tải cơ bản cho từng hộ gia đình."""
    eps = 1e-8
    mean_val = np.mean(X_clean, axis=1)
    std_val = np.std(X_clean, axis=1)
    max_val = np.max(X_clean, axis=1)
    load_factor = mean_val / (max_val + eps)
    rms_val = np.sqrt(np.mean(X_clean ** 2, axis=1))
    crest_factor = max_val / (rms_val + eps)
    zero_ratio = np.mean(X_clean == 0.0, axis=1)

    skew_val = np.nan_to_num(stats.skew(X_clean, axis=1), nan=0.0, posinf=0.0, neginf=0.0)
    kurt_val = np.nan_to_num(
        stats.kurtosis(X_clean, axis=1, fisher=False), nan=0.0, posinf=0.0, neginf=0.0
    )

    weekend_mask = dates.dayofweek >= 5
    weekday_mask = ~weekend_mask
    weekend_mean = np.mean(X_clean[:, weekend_mask], axis=1)
    weekday_mean = np.mean(X_clean[:, weekday_mask], axis=1)
    # Giới hạn ngưỡng trên cố định 10.0 (không phụ thuộc dữ liệu) để tránh bùng nổ 1/1e-8 khi weekday_mean ~ 0
    weekend_weekday_ratio = np.clip(weekend_mean / (weekday_mean + eps), 0.0, 10.0)

    X_feat_df = pd.DataFrame(
        {
            "mean": mean_val,
            "std": std_val,
            "load_factor": load_factor,
            "rms": rms_val,
            "crest_factor": crest_factor,
            "zero_ratio": zero_ratio,
            "skew": skew_val,
            "kurtosis": kurt_val,
            "weekend_weekday_ratio": weekend_weekday_ratio,
        },
        columns=FEATURE_NAMES,
    )

    if X_feat_df.isna().any().any() or np.isinf(X_feat_df.to_numpy()).any():
        raise ValueError("Phát hiện NaN hoặc Inf trong tập đặc trưng X_feat!")

    print(f"  - Đã rút trích X_feat kích thước {X_feat_df.shape} (0 NaN, 0 Inf).")
    return X_feat_df


def split_and_scale(
    X_raw: np.ndarray,
    X_feat_df: pd.DataFrame,
    y: np.ndarray,
    output_dir: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Chia dữ liệu 70/15/15 có phân tầng và chuẩn hóa Z-score chỉ fit trên tập Train."""
    os.makedirs(output_dir, exist_ok=True)
    indices = np.arange(len(y))

    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices, y, test_size=0.30, stratify=y, random_state=seed
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    def _split_row(label: str, y_sub: np.ndarray) -> dict[str, Any]:
        n_total = len(y_sub)
        n_pos = int((y_sub == 1).sum())
        n_neg = int((y_sub == 0).sum())
        return {
            "Tap_du_lieu": label,
            "Tong_so_mau": n_total,
            "Lop_0_Binh_thuong": n_neg,
            "Lop_1_Trom_dien": n_pos,
            "Ty_le_lop_1_pct": round((n_pos / n_total) * 100.0, 4),
        }

    split_df = pd.DataFrame(
        [
            _split_row("Train (70%)", y_train),
            _split_row("Validation (15%)", y_val),
            _split_row("Test (15%)", y_test),
            _split_row("Tổng cộng (100%)", y),
        ]
    )
    bang_3_path = os.path.join(output_dir, "bang_3_data_split.csv")
    split_df.to_csv(bang_3_path, index=False, encoding="utf-8-sig")
    print(f"  - Đã xuất: {bang_3_path}")

    X_feat_np = X_feat_df.to_numpy(dtype=np.float64)
    X_feat_train_raw = X_feat_np[idx_train]
    X_feat_val_raw = X_feat_np[idx_val]
    X_feat_test_raw = X_feat_np[idx_test]

    # Chỉ fit StandardScaler duy nhất trên tập Train để chống rò rỉ dữ liệu
    feat_scaler = StandardScaler()
    X_feat_train_scaled = feat_scaler.fit_transform(X_feat_train_raw)
    X_feat_val_scaled = feat_scaler.transform(X_feat_val_raw)
    X_feat_test_scaled = feat_scaler.transform(X_feat_test_raw)

    raw_scaler = StandardScaler()
    X_raw_train_scaled = raw_scaler.fit_transform(X_raw[idx_train])
    X_raw_val_scaled = raw_scaler.transform(X_raw[idx_val])
    X_raw_test_scaled = raw_scaler.transform(X_raw[idx_test])

    return {
        "idx_train": idx_train,
        "idx_val": idx_val,
        "idx_test": idx_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "feature_names": list(X_feat_df.columns),
        "X_feat_train_df": X_feat_df.iloc[idx_train].reset_index(drop=True),
        "X_feat_train_raw": X_feat_train_raw,
        "X_feat_val_raw": X_feat_val_raw,
        "X_feat_test_raw": X_feat_test_raw,
        "X_feat_train_scaled": X_feat_train_scaled,
        "X_feat_val_scaled": X_feat_val_scaled,
        "X_feat_test_scaled": X_feat_test_scaled,
        "X_raw_train_scaled": X_raw_train_scaled,
        "X_raw_val_scaled": X_raw_val_scaled,
        "X_raw_test_scaled": X_raw_test_scaled,
        "feat_scaler": feat_scaler,
        "raw_scaler": raw_scaler,
    }
