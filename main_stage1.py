"""Pipeline chính chạy toàn bộ Giai đoạn 1: 
Tiền xử lý -> EDA -> Mô hình NumPy -> Đánh giá."""

from __future__ import annotations

import os
import time

import pandas as pd

from src.eda import run_eda
from src.evaluation import evaluate_all_models
from src.models_numpy import run_gd_experiments, run_perceptron_experiments
from src.preprocessing import (
    clean_and_preprocess,
    extract_features,
    inspect_and_load_data,
    split_and_scale,
)

SEED = 42
DATA_PATH = os.path.join("data", "data.csv")
OUTPUT_DIR = "outputs"

EXPECTED_OUTPUT_FILES = [
    "bang_1_tien_xu_ly.csv",
    "bang_2_fisher_corr.csv",
    "bang_3_data_split.csv",
    "bang_4_baseline_metrics.csv",
    "fig1_label_distribution.png",
    "fig2_missing_rate.png",
    "fig3_consumption_compare.png",
    "fig4_weekly_heatmap.png",
    "fig_corr.png",
    "fig5_gd_loss_curves.png",
    "fig6_pla_vs_pocket.png",
]


def verify_outputs(output_dir: str) -> None:
    """Xác nhận toàn bộ tệp đầu ra tồn tại, khác rỗng và các file CSV không có NaN."""
    print("\n[Kiểm tra đầu ra] Xác nhận các tệp trong outputs/:")
    for fname in EXPECTED_OUTPUT_FILES:
        fpath = os.path.join(output_dir, fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Thiếu tệp đầu ra bắt buộc: {fpath}")
        size = os.path.getsize(fpath)
        if size <= 0:
            raise ValueError(f"Tệp đầu ra bị rỗng: {fpath}")
        if fname.endswith(".csv"):
            df_check = pd.read_csv(fpath)
            if df_check.isna().any().any():
                raise ValueError(f"Tệp CSV chứa giá trị NaN: {fpath}")
        print(f"  [OK] {fpath} ({size:,} bytes)")


def main() -> None:
    t_start = time.perf_counter()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Đọc và kiểm tra schema dữ liệu SGCC
    df, dates, id_col, label_col, sorted_date_cols = inspect_and_load_data(DATA_PATH)

    # 2. Tiền xử lý, nội suy, cắt ngưỡng 3-Sigma & rút trích 9 đặc trưng
    print("\n[2/4] Tiền xử lý dữ liệu và rút trích đặc trưng:")
    X_clean, y, ids, daily_missing_rate, _ = clean_and_preprocess(
        df, sorted_date_cols, id_col, label_col, OUTPUT_DIR
    )
    X_feat_df = extract_features(X_clean, dates)

    # Chia 70/15/15 và chuẩn hóa Z-score chỉ fit trên tập Train
    data_dict = split_and_scale(X_clean, X_feat_df, y, OUTPUT_DIR, seed=SEED)

    # 3. EDA, Fisher Score & Ma trận tương quan trên tập Train
    print("\n[3/4] Chạy phân tích khám phá EDA & Fisher Score (trên tập Train):")
    fisher_df = run_eda(
        X_clean=X_clean,
        y=y,
        ids=ids,
        dates=dates,
        daily_missing_rate=daily_missing_rate,
        X_feat_train_df=data_dict["X_feat_train_df"],
        y_train=data_dict["y_train"],
        output_dir=OUTPUT_DIR,
    )
    print("  - Top 5 đặc trưng theo Fisher Score (tập Train):")
    print(fisher_df[["rank", "feature", "fisher_score", "mu0", "mu1"]].head(5).to_string(index=False))

    # 4. Huấn luyện mô hình NumPy (GD Logistic, PLA, Pocket) và đánh giá trên Test
    print("\n[4/4] Huấn luyện mô hình NumPy & Đánh giá trên tập Test:")
    gd_results = run_gd_experiments(data_dict, OUTPUT_DIR, seed=SEED)
    perc_results = run_perceptron_experiments(data_dict, OUTPUT_DIR, seed=SEED, epochs=50)
    evaluate_all_models(gd_results, perc_results, data_dict, OUTPUT_DIR, taus=(0.5, 0.3, 0.2))

    # Xác nhận toàn bộ file output
    verify_outputs(OUTPUT_DIR)
    print(f"\nHoàn thành toàn bộ pipeline Giai đoạn 1 trong {time.perf_counter() - t_start:.2f}s.")


if __name__ == "__main__":
    main()
