"""Pipeline tổng chạy toàn bộ thực nghiệm Đề 4 – Phát hiện khách hàng trộm cắp điện (SGCC).

Cách chạy duy nhất (tái lập 100% kết quả – Nhóm 17, SEED = 2043):
    python run_all.py --seed 2043
    (hoặc: python run_all.py --group 17)
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from data.download_data import ensure_dataset
from src.data_prep import (
    compute_missingness_stats,
    export_preprocessing_and_eda,
    load_sgcc_data,
    preprocess_alt_zerofill,
    preprocess_zheng2018,
    stratified_split_60_20_20,
)
from src.evaluate import (
    map_at_k,
    run_b6_5_feature_comparison,
    run_error_analysis_and_psi,
    run_final_test_evaluation_b9_r2,
    run_r1_preprocessing_comparison,
    run_r3_periodicity_analysis,
    run_r4_unsupervised_and_attacks,
)
from src.features import (
    ALL_FEATURES,
    BASE_FEATURES,
    analyze_features_b6,
    extract_all_features,
    extract_features_for_alt_pipeline,
    extract_weekly_series,
    run_feature_selection_b6,
    run_lda_b6,
    run_pca_experiments_b6,
)
from src.hand_calc import run_hand_calc_b7
from src.mlp import CustomMLP, run_b5_experiments
from src.optim_linear import LogisticRegressionNumPy, run_b3_experiments
from src.perceptron import augment_bias, plot_decision_boundaries_b4_4, run_b4_experiments

EXPECTED_TABLES = [
    "data_metadata.json",
    "tbl_b1_preprocessing_summary.csv",
    "tbl_b1_data_dictionary.csv",
    "tbl_b1_data_split.csv",
    "tbl_r1_missingness_by_label.csv",
    "tbl_b3_1_gd_variants.csv",
    "tbl_b3_2_momentum_comparison.csv",
    "tbl_b3_3_lr_and_scaling.csv",
    "tbl_b3_4_grad_and_ref_check.csv",
    "tbl_b4_2_separability.csv",
    "tbl_b4_3_perceptron_5seeds.csv",
    "tbl_b4_3_eta_invariance.csv",
    "tbl_b4_4_model_comparison_val.csv",
    "tbl_b5_2_mlp_grad_check.csv",
    "tbl_b5_3_mlp_arch_init_act.csv",
    "tbl_b5_4_mlp_opt_reg.csv",
    "tbl_b5_de4_tabular_vs_sequence.csv",
    "tbl_b5_5_mlp_vs_sklearn.csv",
    "tbl_b6_1_feature_analysis.csv",
    "tbl_b6_2_new_features_fisher.csv",
    "tbl_b6_3_pca_verification.csv",
    "tbl_b6_4_feature_selection.csv",
    "tbl_b6_5_feature_sets_comparison.csv",
    "tbl_b7_hand_calc.json",
    "hand_calc_appendix_A.txt",
    "tbl_r1_preprocessing_compare.csv",
    "tbl_r2_inspection_budget.csv",
    "tbl_r3_periodicity_stats.csv",
    "tbl_r4_a_pca_unsupervised.csv",
    "tbl_r4_b_attack_detection.csv",
    "tbl_b9_1_final_test_summary.csv",
    "tbl_b9_1_paired_bootstrap.csv",
    "tbl_b9_2_error_analysis.csv",
    "tbl_bonus_psi_drift.csv",
]

EXPECTED_FIGURES = [
    "fig_b1_1_label_distribution.png",
    "fig_b1_2_missing_analysis.png",
    "fig_b1_3_consumption_outliers.png",
    "fig_b1_4_sample_series_compare.png",
    "fig_b3_1_gd_variants.png",
    "fig_b3_2_momentum_vs_gd.png",
    "fig_b3_3_lr_and_zscore.png",
    "fig_b4_3_pla_pocket_mistakes.png",
    "fig_b4_4_decision_boundaries.png",
    "fig_b5_3_init_activation_vanishing.png",
    "fig_b5_4_mlp_opt_reg_curves.png",
    "fig_b5_de4_tabular_vs_seq.png",
    "fig_b6_1_correlation_matrix.png",
    "fig_b6_3_pca_scree_recon.png",
    "fig_b6_3_pca_loadings.png",
    "fig_b6_4_lda_projection.png",
    "fig_b6_5_feature_comparison_hughes.png",
    "fig_r1_preprocessing_compare.png",
    "fig_r2_precision_at_N.png",
    "fig_r3_weekly_heatmaps.png",
    "fig_r3_acf_periodicity_paper9.png",
    "fig_r4_attack_detection.png",
    "fig_b9_1_test_comparison_ci.png",
    "fig_b9_1_roc_pr_curves.png",
    "fig_b9_2_error_cases.png",
]


def _save_demo_bundle(
    artifacts_dir: str,
    lr_model: LogisticRegressionNumPy,
    mlp_model: CustomMLP,
    feat_scaler: StandardScaler,
    X_feat_train_raw: np.ndarray,
    X_feat_test_raw: np.ndarray,
    X_clean_unnorm: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    idx_test: np.ndarray,
    dates: pd.DatetimeIndex,
    seed: int,
    threshold_5pct: float,
) -> None:
    """Lưu gói artifact gọn nhẹ (<2 MB) phục vụ ứng dụng demo Streamlit + PSI (Bonus 6.5)."""
    os.makedirs(artifacts_dir, exist_ok=True)
    # Lấy 100 mẫu Test đại diện (15 trộm điện + 85 bình thường) để demo mượt & nhẹ
    rng = np.random.default_rng(seed)
    y_te = y[idx_test]
    pos_loc = rng.choice(np.flatnonzero(y_te == 1), size=min(20, int((y_te == 1).sum())), replace=False)
    neg_loc = rng.choice(np.flatnonzero(y_te == 0), size=min(80, int((y_te == 0).sum())), replace=False)
    sample_loc = np.concatenate([pos_loc, neg_loc])
    sample_global = idx_test[sample_loc]

    # Lưu biên phân vị 10 bin của Train để app.py tính PSI nhanh không cần lưu toàn bộ 25k dòng
    bin_edges = np.array(
        [np.quantile(X_feat_train_raw[:, j], np.linspace(0.0, 1.0, 11)) for j in range(X_feat_train_raw.shape[1])],
        dtype=np.float64,
    )
    arrays: dict[str, np.ndarray] = {
        "lr_w": lr_model.w,
        "lr_b": np.array([lr_model.b], dtype=np.float64),
        "scaler_mean": feat_scaler.mean_,
        "scaler_scale": feat_scaler.scale_,
        "train_bin_edges": bin_edges,
        "sample_X_feat": X_feat_test_raw[sample_loc],
        "sample_X_series": X_clean_unnorm[sample_global].astype(np.float32),
        "sample_y": y[sample_global].astype(np.int64),
        "sample_ids": ids[sample_global].astype(str),
        "dates_iso": np.array([d.strftime("%Y-%m-%d") for d in dates]),
    }
    for l_idx, (W, b) in enumerate(zip(mlp_model.weights, mlp_model.biases)):
        arrays[f"mlp_W{l_idx}"] = W
        arrays[f"mlp_b{l_idx}"] = b

    np.savez_compressed(os.path.join(artifacts_dir, "demo_bundle.npz"), **arrays)
    meta = {
        "seed": seed,
        "feature_names": ALL_FEATURES,
        "mlp_n_layers": len(mlp_model.weights),
        "mlp_activation": mlp_model.activation,
        "mlp_hidden_sizes": list(mlp_model.hidden_sizes),
        "threshold_5pct_val": float(threshold_5pct),
        "n_sample_customers": int(len(sample_global)),
    }
    with open(os.path.join(artifacts_dir, "demo_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"  - [OK] Đã lưu gói demo Streamlit tại {artifacts_dir}/")


def verify_all_outputs(tables_dir: str, figures_dir: str) -> None:
    """Xác nhận toàn bộ bảng & hình tồn tại, khác rỗng và các file CSV không có NaN."""
    print("\n[Kiểm tra đầu ra cuối cùng]")
    for fname in EXPECTED_TABLES:
        fpath = os.path.join(tables_dir, fname)
        if not os.path.exists(fpath) or os.path.getsize(fpath) == 0:
            raise FileNotFoundError(f"Thiếu hoặc rỗng bảng đầu ra: {fpath}")
        if fname.endswith(".csv"):
            df_c = pd.read_csv(fpath)
            if df_c.isna().any().any():
                raise ValueError(f"Phát hiện NaN trong CSV đầu ra: {fpath}")
    for fname in EXPECTED_FIGURES:
        fpath = os.path.join(figures_dir, fname)
        if not os.path.exists(fpath) or os.path.getsize(fpath) == 0:
            raise FileNotFoundError(f"Thiếu hoặc rỗng hình đầu ra: {fpath}")
    print(f"  - [PASS] Đủ {len(EXPECTED_TABLES)} bảng/tệp metadata và {len(EXPECTED_FIGURES)} hình ảnh PNG (0 NaN, 0 rỗng).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy toàn bộ pipeline Đề 4 (SGCC).")
    parser.add_argument("--group", type=int, default=17, help="Mã nhóm G -> SEED = 2026 + G (mặc định G=17 -> SEED=2043).")
    parser.add_argument("--seed", type=int, default=None, help="Ghi đè trực tiếp SEED (mặc định 2026 + group).")
    parser.add_argument("--data-path", type=str, default=os.path.join("data", "data.csv"), help="Đường dẫn tệp SGCC data.csv.")
    parser.add_argument("--no-download", action="store_true", help="Không tự tải dữ liệu nếu thiếu.")
    return parser.parse_args()


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    seed = args.seed if args.seed is not None else (2026 + args.group)

    figures_dir = os.path.join("results", "figures")
    tables_dir = os.path.join("results", "tables")
    artifacts_dir = os.path.join("results", "artifacts")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)

    print("=" * 78)
    print(f"ĐỀ 4 – PHÁT HIỆN KHÁCH HÀNG TRỘM CẮP ĐIỆN (SGCC) | SEED = {seed}")
    print("=" * 78)

    # Bước 0: Đảm bảo tệp dữ liệu SGCC sẵn sàng
    if not os.path.exists(args.data_path):
        if args.no_download:
            raise FileNotFoundError(f"Không tìm thấy dữ liệu: {args.data_path}")
        ensure_dataset(args.data_path, metadata_path=os.path.join(tables_dir, "data_metadata.json"))
    else:
        ensure_dataset(args.data_path, force=False, metadata_path=os.path.join(tables_dir, "data_metadata.json"))

    # Bước 1 (B1 + R1): Đọc, tiền xử lý Zheng [9] & đối chứng ZeroFill, EDA, chia 60/20/20
    X_raw_nan, y, ids, dates, load_stats = load_sgcc_data(args.data_path)
    X_clean_unnorm, X_mm, zheng_stats = preprocess_zheng2018(X_raw_nan)
    X_alt_unnorm, _X_alt_mm, alt_stats = preprocess_alt_zerofill(X_raw_nan)
    miss_info = compute_missingness_stats(X_raw_nan, y, dates, tables_dir)
    export_preprocessing_and_eda(
        X_raw_nan, X_clean_unnorm, y, ids, dates, zheng_stats, alt_stats, load_stats, miss_info, figures_dir, tables_dir
    )
    split = stratified_split_60_20_20(ids, y, seed, tables_dir)
    idx_tr, idx_va, idx_te = split["idx_train"], split["idx_val"], split["idx_test"]
    y_tr, y_va, y_te = split["y_train"], split["y_val"], split["y_test"]

    # Bước 2 (B6): Rút trích 22 đặc trưng (7 gốc + 15 mới), chuỗi tuần, PCA, LDA & chọn đặc trưng
    print("\n[B6] Rút trích đặc trưng (7 gốc + 15 mới) và phân tích trên tập Train...")
    X_feat_all_df = extract_all_features(X_clean_unnorm, X_raw_nan, dates)
    X_feat_alt_df = extract_features_for_alt_pipeline(X_alt_unnorm, X_raw_nan, dates)
    X_weekly_all = extract_weekly_series(X_mm, dates)

    X_feat_tr_df = X_feat_all_df.iloc[idx_tr].reset_index(drop=True)
    X_feat_va_df = X_feat_all_df.iloc[idx_va].reset_index(drop=True)
    X_feat_te_df = X_feat_all_df.iloc[idx_te].reset_index(drop=True)

    # Fit scaler CHỈ trên tập Train
    feat_scaler = StandardScaler().fit(X_feat_tr_df[ALL_FEATURES].to_numpy(np.float64))
    X_tr_sc = feat_scaler.transform(X_feat_tr_df[ALL_FEATURES].to_numpy(np.float64))
    X_va_sc = feat_scaler.transform(X_feat_va_df[ALL_FEATURES].to_numpy(np.float64))
    X_te_sc = feat_scaler.transform(X_feat_te_df[ALL_FEATURES].to_numpy(np.float64))

    base_scaler = StandardScaler().fit(X_feat_tr_df[BASE_FEATURES].to_numpy(np.float64))
    X_base_tr_sc = base_scaler.transform(X_feat_tr_df[BASE_FEATURES].to_numpy(np.float64))
    X_base_te_sc = base_scaler.transform(X_feat_te_df[BASE_FEATURES].to_numpy(np.float64))

    week_scaler = StandardScaler().fit(X_weekly_all[idx_tr].astype(np.float64))
    X_week_tr_sc = week_scaler.transform(X_weekly_all[idx_tr].astype(np.float64))
    X_week_va_sc = week_scaler.transform(X_weekly_all[idx_va].astype(np.float64))
    X_week_te_sc = week_scaler.transform(X_weekly_all[idx_te].astype(np.float64))

    day_scaler = StandardScaler().fit(X_mm[idx_tr].astype(np.float64))
    X_day_tr_sc = day_scaler.transform(X_mm[idx_tr].astype(np.float64))
    X_day_va_sc = day_scaler.transform(X_mm[idx_va].astype(np.float64))
    X_day_te_sc = day_scaler.transform(X_mm[idx_te].astype(np.float64))

    fisher_full_df, _new_df = analyze_features_b6(X_feat_tr_df, y_tr, figures_dir, tables_dir)
    pca_res = run_pca_experiments_b6(
        X_mm[idx_tr], X_mm[idx_va], X_tr_sc, X_va_sc, ALL_FEATURES, dates, figures_dir, tables_dir
    )
    lda_res = run_lda_b6(X_tr_sc, y_tr, X_va_sc, y_va, figures_dir)
    fs_res = run_feature_selection_b6(X_feat_tr_df, y_tr, X_feat_va_df, y_va, tables_dir, seed)

    sel_cols = fs_res["best_cols"]
    sel_scaler = StandardScaler().fit(X_feat_tr_df[sel_cols].to_numpy(np.float64))
    X_sel_tr_sc = sel_scaler.transform(X_feat_tr_df[sel_cols].to_numpy(np.float64))
    X_sel_va_sc = sel_scaler.transform(X_feat_va_df[sel_cols].to_numpy(np.float64))
    X_sel_te_sc = sel_scaler.transform(X_feat_te_df[sel_cols].to_numpy(np.float64))

    # Bước 3 (B3): Gradient Descent & tối ưu tuyến tính
    print("\n" + "-" * 60)
    b3_res = run_b3_experiments(
        X_feat_tr_df[ALL_FEATURES].to_numpy(np.float64),
        X_tr_sc,
        y_tr,
        X_va_sc,
        y_va,
        figures_dir,
        tables_dir,
        seed,
        l2=1e-3,
    )
    lr_base = LogisticRegressionNumPy(optimizer="nesterov", lr=0.2, beta=0.9, epochs=400, l2=1e-3, seed=seed).fit(X_base_tr_sc, y_tr)

    # Bước 4 (B4): Perceptron (PLA) & Pocket
    print("\n" + "-" * 60)
    b4_res = run_b4_experiments(
        X_feat_tr_df[ALL_FEATURES].to_numpy(np.float64),
        X_tr_sc,
        y_tr,
        X_feat_va_df[ALL_FEATURES].to_numpy(np.float64),
        X_va_sc,
        y_va,
        figures_dir,
        tables_dir,
        seed,
        n_seeds=5,
        epochs=35,
    )

    # Bước 5 (B5): MLP & Lan truyền ngược
    print("\n" + "-" * 60)
    b5_res = run_b5_experiments(
        X_tr_sc,
        X_va_sc,
        X_week_tr_sc,
        X_week_va_sc,
        X_day_tr_sc,
        X_day_va_sc,
        y_tr,
        y_va,
        figures_dir,
        tables_dir,
        seed,
    )
    # Huấn luyện MLP trên tập đặc trưng sau chọn lọc (B6.4)
    mlp_sel = CustomMLP(
        len(sel_cols), hidden_sizes=(64, 32), activation="relu", init="he", l2=1e-3, dropout=0.2,
        optimizer="adam", lr=1e-3, epochs=40, early_stopping=True, patience=7, seed=seed,
    ).fit(X_sel_tr_sc, y_tr, X_sel_va_sc, y_va)

    # B4.4: So sánh Perceptron vs Logistic vs MLP trên tập Val + vẽ vùng quyết định 2D
    top2_names = (str(fisher_full_df.iloc[0]["feature"]), str(fisher_full_df.iloc[1]["feature"]))
    top2_idx = (ALL_FEATURES.index(top2_names[0]), ALL_FEATURES.index(top2_names[1]))
    mlp_2d = CustomMLP(
        2, hidden_sizes=(32, 16), activation="relu", init="he", l2=1e-3, dropout=0.0,
        optimizer="adam", lr=2e-3, epochs=30, early_stopping=True, patience=6, seed=seed,
    ).fit(X_tr_sc[:, list(top2_idx)], y_tr, X_va_sc[:, list(top2_idx)], y_va)

    def _val_row(name: str, sc: np.ndarray) -> dict:
        return {
            "Mo_hinh": name,
            "Val_ROC_AUC": round(float(roc_auc_score(y_va, sc)), 4),
            "Val_MAP@100": round(map_at_k(y_va, sc, 100), 4),
            "Val_MAP@200": round(map_at_k(y_va, sc, 200), 4),
        }

    model_val_rows = [
        _val_row("Perceptron (PLA, 22d)", augment_bias(X_va_sc) @ b4_res["pla_scaled"]),
        _val_row("Pocket Algorithm (22d)", augment_bias(X_va_sc) @ b4_res["pocket_scaled"]),
        _val_row("Logistic Regression (22d, B3)", b3_res["best_lr_model"].predict_proba(X_va_sc)),
        _val_row(f"CustomMLP Tabular ({b5_res['best_tab_cfg']}, B5)", b5_res["best_tab_mlp"].predict_proba(X_va_sc)),
        _val_row(f"CustomMLP Selected ({len(sel_cols)}d)", mlp_sel.predict_proba(X_sel_va_sc)),
        _val_row("CustomMLP Weekly Seq", b5_res["mlp_weekly"].predict_proba(X_week_va_sc)),
        _val_row("CustomMLP Daily Seq (1034d)", b5_res["mlp_daily"].predict_proba(X_day_va_sc)),
    ]
    plot_decision_boundaries_b4_4(
        X_tr_sc[:, list(top2_idx)],
        y_tr,
        X_va_sc[:, list(top2_idx)],
        y_va,
        top2_names,
        model_val_rows,
        mlp_2d,
        figures_dir,
        tables_dir,
        seed,
    )

    # Bước 6 (B6.5, R1, R3): So sánh bộ đặc trưng + Hughes, tiền xử lý R1, chu kỳ tuần R3
    print("\n" + "-" * 60)
    run_b6_5_feature_comparison(
        X_feat_tr_df, X_feat_va_df, X_mm[idx_tr], X_mm[idx_va],
        pca_res["pca_feat"], pca_res["pca_seq"], pca_res["k_feat"], pca_res["k_seq"],
        sel_cols, y_tr, y_va, figures_dir, tables_dir, seed,
    )
    run_r1_preprocessing_comparison(
        X_feat_tr_df, X_feat_va_df,
        X_feat_alt_df.iloc[idx_tr].reset_index(drop=True),
        X_feat_alt_df.iloc[idx_va].reset_index(drop=True),
        y_tr, y_va, figures_dir, tables_dir, seed,
    )
    run_r3_periodicity_analysis(X_clean_unnorm, X_feat_all_df, y, ids, dates, figures_dir, tables_dir, seed)

    # Bước 7 (B7): Tính tay đối chiếu Phụ lục A
    print("\n" + "-" * 60)
    run_hand_calc_b7(X_tr_sc, y_tr, ALL_FEATURES, top2_idx, seed, tables_dir)

    # Bước 8 (B9 + R2 + R4): DÙNG TẬP TEST ĐÚNG 1 LẦN DUY NHẤT Ở ĐÂY
    print("\n" + "-" * 60)
    r4_res = run_r4_unsupervised_and_attacks(
        X_clean_unnorm,
        X_raw_nan,
        X_mm,
        X_feat_all_df,
        y,
        idx_tr,
        idx_va,
        idx_te,
        dates,
        models_bundle={
            "lr_all": b3_res["best_lr_model"],
            "pocket_22d": b4_res["pocket_scaled"],
            "mlp_tab": b5_res["best_tab_mlp"],
            "mlp_weekly": b5_res["mlp_weekly"],
            "mlp_daily": b5_res["mlp_daily"],
        },
        scalers_bundle={"feat": feat_scaler, "week": week_scaler, "day": day_scaler},
        figures_dir=figures_dir,
        tables_dir=tables_dir,
        seed=seed,
    )

    rng_rand = np.random.default_rng(seed)
    best_tab_name = "MLP Tabular 22d (NumPy)"
    test_scores = {
        "Majority class (all 0)": np.zeros(len(y_te), dtype=np.float64),
        "Random baseline": rng_rand.random(len(y_te)),
        "Logistic Base 7d (NumPy)": lr_base.predict_proba(X_base_te_sc),
        "Logistic All 22d (NumPy)": b3_res["best_lr_model"].predict_proba(X_te_sc),
        "sklearn LogisticRegression (22d)": b3_res["sklearn_lr"].predict_proba(X_te_sc)[:, 1],
        "Perceptron PLA (22d)": augment_bias(X_te_sc) @ b4_res["pla_scaled"],
        "Pocket Algorithm (22d)": augment_bias(X_te_sc) @ b4_res["pocket_scaled"],
        "Fisher LDA (22d)": lda_res["lda"].transform(X_te_sc),
        best_tab_name: b5_res["best_tab_mlp"].predict_proba(X_te_sc),
        f"MLP Selected {len(sel_cols)}d (NumPy)": mlp_sel.predict_proba(X_sel_te_sc),
        "MLP Weekly Seq (NumPy)": b5_res["mlp_weekly"].predict_proba(X_week_te_sc),
        "MLP Daily Seq 1034d (NumPy)": b5_res["mlp_daily"].predict_proba(X_day_te_sc),
        "sklearn MLPClassifier (22d)": b5_res["sklearn_mlp"].predict_proba(X_te_sc)[:, 1],
        f"PCA T² (k={r4_res['k_t2']}, Unsup)": r4_res["t2_test"],
        f"PCA SPE (k={r4_res['k_spe']}, Unsup)": r4_res["spe_test"],
    }

    run_final_test_evaluation_b9_r2(test_scores, y_te, best_tab_name, figures_dir, tables_dir, seed)

    # Phân tích lỗi B9.2 dựa trên mô hình tốt nhất được chọn trên Validation (KHÔNG dựa trên Test)
    val_candidates = {
        "Logistic All 22d (NumPy)": b3_res["best_lr_model"].predict_proba(X_va_sc),
        best_tab_name: b5_res["best_tab_mlp"].predict_proba(X_va_sc),
        "MLP Weekly Seq (NumPy)": b5_res["mlp_weekly"].predict_proba(X_week_va_sc),
        "MLP Daily Seq 1034d (NumPy)": b5_res["mlp_daily"].predict_proba(X_day_va_sc),
    }
    chosen_val_name = max(val_candidates.keys(), key=lambda k: map_at_k(y_va, val_candidates[k], 100))
    chosen_thr_5pct = float(np.quantile(val_candidates[chosen_val_name], 0.95))
    run_error_analysis_and_psi(
        X_clean_unnorm,
        X_feat_all_df,
        y,
        ids,
        idx_tr,
        idx_te,
        dates,
        chosen_val_name,
        test_scores[chosen_val_name],
        chosen_thr_5pct,
        r4_res["attacked_feats_store"],
        figures_dir,
        tables_dir,
    )

    # Lưu gói artifact nhẹ cho Streamlit demo (Bonus 6.5)
    print("\n[Bonus 6.5] Đang lưu gói demo Streamlit & PSI...")
    _save_demo_bundle(
        artifacts_dir=artifacts_dir,
        lr_model=b3_res["best_lr_model"],
        mlp_model=b5_res["best_tab_mlp"],
        feat_scaler=feat_scaler,
        X_feat_train_raw=X_feat_tr_df[ALL_FEATURES].to_numpy(np.float64),
        X_feat_test_raw=X_feat_te_df[ALL_FEATURES].to_numpy(np.float64),
        X_clean_unnorm=X_clean_unnorm,
        y=y,
        ids=ids,
        idx_test=idx_te,
        dates=dates,
        seed=seed,
        threshold_5pct=float(np.quantile(b5_res["best_tab_mlp"].predict_proba(X_va_sc), 0.95)),
    )

    verify_all_outputs(tables_dir, figures_dir)
    elapsed = time.perf_counter() - t_start
    print(f"\nHOÀN TẤT TOÀN BỘ PIPELINE ĐỀ 4 TRONG {elapsed:.2f} GIÂY ({elapsed/60.0:.2f} phút).")


if __name__ == "__main__":
    main()
