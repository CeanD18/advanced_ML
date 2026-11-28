"""Module đánh giá mô hình trên tập Test với nhiều ngưỡng quyết định tau."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_binary_model(
    model_name: str,
    feature_set: str,
    tau_label: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, Any]:
    """Tính đầy đủ 6 độ đo phân loại nhị phân và số hộ gắn cờ / ma trận nhầm lẫn trên tập Test."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    flag = int(y_pred.sum())
    return {
        "Mo_hinh": model_name,
        "Tap_dac_trung": feature_set,
        "Nguong_tau": tau_label,
        "So_ho_gan_co": flag,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_score)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_score)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def evaluate_all_models(
    gd_results: dict[str, Any],
    perc_results: dict[str, Any],
    data_dict: dict[str, Any],
    output_dir: str,
    taus: tuple[float, ...] = (0.5, 0.3, 0.2),
) -> pd.DataFrame:
    """Đánh giá các mô hình baseline trên tập Test và xuất Bảng 4."""
    os.makedirs(output_dir, exist_ok=True)
    y_test = data_dict["y_test"]
    X_feat_test = data_dict["X_feat_test_scaled"]
    X_raw_test = data_dict["X_raw_test_scaled"]

    rows: list[dict[str, Any]] = []

    # 1. Best NumPy GD Logistic trên X_feat
    best_gd_name = gd_results["best_gd_feat_name"]
    best_gd_model = gd_results["best_gd_feat"]
    prob_gd_feat = best_gd_model.predict_proba(X_feat_test)
    for tau in taus:
        y_pred = (prob_gd_feat >= tau).astype(np.int64)
        rows.append(
            evaluate_binary_model(
                f"NumPy GD Logistic ({best_gd_name})",
                "X_feat (9)",
                f"{tau:.1f}",
                y_test,
                y_pred,
                prob_gd_feat,
            )
        )

    # 2. NumPy GD Logistic (Adam) trên X_raw
    gd_raw_model = gd_results["gd_raw"]
    prob_gd_raw = gd_raw_model.predict_proba(X_raw_test)
    for tau in taus:
        y_pred = (prob_gd_raw >= tau).astype(np.int64)
        rows.append(
            evaluate_binary_model(
                "NumPy GD Logistic (Adam)",
                "X_raw (1034)",
                f"{tau:.1f}",
                y_test,
                y_pred,
                prob_gd_raw,
            )
        )

    # 3. sklearn LogisticRegression trên X_feat
    sk_lr = gd_results["sk_lr_feat"]
    prob_sk = sk_lr.predict_proba(X_feat_test)[:, 1]
    for tau in taus:
        y_pred = (prob_sk >= tau).astype(np.int64)
        rows.append(
            evaluate_binary_model(
                "sklearn LogisticRegression",
                "X_feat (9)",
                f"{tau:.1f}",
                y_test,
                y_pred,
                prob_sk,
            )
        )

    # 4. PLA và Pocket trên X_feat (Z-score)
    w_pla, b_pla = perc_results["pla_scaled"]
    score_pla = X_feat_test @ w_pla + b_pla
    pred_pla = (score_pla >= 0.0).astype(np.int64)
    rows.append(
        evaluate_binary_model(
            "Perceptron (PLA)",
            "X_feat (9)",
            "0.0 (score)",
            y_test,
            pred_pla,
            score_pla,
        )
    )

    w_pock, b_pock = perc_results["pocket_scaled"]
    score_pock = X_feat_test @ w_pock + b_pock
    pred_pock = (score_pock >= 0.0).astype(np.int64)
    rows.append(
        evaluate_binary_model(
            "Pocket Algorithm",
            "X_feat (9)",
            "0.0 (score)",
            y_test,
            pred_pock,
            score_pock,
        )
    )

    metrics_df = pd.DataFrame(rows)
    if metrics_df.isna().any().any():
        raise ValueError("Phát hiện NaN trong Bảng 4 kết quả đánh giá!")

    bang_4_path = os.path.join(output_dir, "bang_4_baseline_metrics.csv")
    metrics_df.to_csv(bang_4_path, index=False, encoding="utf-8-sig")

    print("\n[Đánh giá tập Test] Bảng tổng hợp kết quả (bang_4_baseline_metrics.csv):")
    print(metrics_df.to_string(index=False))

    max_auc = float(metrics_df["ROC_AUC"].max())
    if max_auc >= 0.95:
        print(f"  [CẢNH BÁO ĐỎ] ROC-AUC = {max_auc:.4f} cao bất thường — kiểm tra lại rò rỉ dữ liệu!")
    else:
        print(f"  [OK] Kiểm tra chống rò rỉ đạt chuẩn: max ROC-AUC = {max_auc:.4f} (< 0.95).")

    return metrics_df
