"""Module đánh giá tổng hợp: chỉ số MAP@N/P@N/R@N, Bootstrap CI & Paired Bootstrap (Bonus 6.5),
PSI drift (Bonus 6.5), B6.5 (Hughes & learning curve), R1, R2, R3 (+ tái lập [9]), R4 [10], B9.1–B9.2.
"""

from __future__ import annotations

import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu, rankdata
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from src.data_prep import _row_minmax_scale, configure_plot_style
from src.features import (
    ALL_FEATURES,
    BASE_FEATURES,
    CustomPCA,
    extract_all_features,
    extract_weekly_matrix,
    extract_weekly_series,
    fisher_score,
)
from src.mlp import CustomMLP
from src.optim_linear import LogisticRegressionNumPy
from src.perceptron import augment_bias


# =====================================================================
# CÁC CHỈ SỐ XẾP HẠNG, BOOTSTRAP CI, PAIRED BOOTSTRAP & PSI
# =====================================================================

def map_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Định nghĩa MAP@N đúng công thức đề bài trang 18:
    Sắp xếp giảm dần theo score; P@i = (r_1 + ... + r_i)/i; MAP@N = (Σ_{i<=N} r_i * P@i) / (Σ_{i<=N} r_i).
    """
    n = len(y_true)
    k_eff = min(k, n)
    if k_eff <= 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")[:k_eff]
    r = (y_true[order] == 1).astype(np.float64)
    denom = float(r.sum())
    if denom == 0.0:
        return 0.0
    p_at_i = np.cumsum(r) / np.arange(1, k_eff + 1, dtype=np.float64)
    return float(np.sum(r * p_at_i) / denom)


def tp_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> int:
    k_eff = min(k, len(y_true))
    order = np.argsort(-scores, kind="mergesort")[:k_eff]
    return int(np.sum(y_true[order] == 1))


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    k_eff = min(k, len(y_true))
    if k_eff <= 0:
        return 0.0
    return float(tp_at_k(y_true, scores, k_eff) / float(k_eff))


def recall_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    total_pos = int(np.sum(y_true == 1))
    if total_pos == 0:
        return 0.0
    return float(tp_at_k(y_true, scores, k) / float(total_pos))


def _fast_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC nhanh qua công thức Mann-Whitney (rankdata) phục vụ bootstrap."""
    y_bin = (y_true == 1)
    n_pos = int(y_bin.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(scores)
    sum_pos = float(np.sum(ranks[y_bin]))
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bootstrap_ci_metrics(
    y_true: np.ndarray, scores: np.ndarray, n_boot: int = 1000, seed: int = 2027
) -> dict[str, tuple[float, float, float]]:
    """Ước lượng khoảng tin cậy 95% bằng bootstrap (n_boot >= 1000) cho MAP@100, MAP@200, ROC-AUC."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    n = len(y_arr)
    pt_m100 = map_at_k(y_arr, s_arr, 100)
    pt_m200 = map_at_k(y_arr, s_arr, 200)
    pt_auc = _fast_auc(y_arr, s_arr)

    rng = np.random.default_rng(seed)
    b_m100 = np.empty(n_boot, dtype=np.float64)
    b_m200 = np.empty(n_boot, dtype=np.float64)
    b_auc = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_arr[idx]
        sb = s_arr[idx]
        top_part = np.argpartition(-sb, 200)[:200]
        top_ord = top_part[np.argsort(-sb[top_part], kind="mergesort")]
        r200 = (yb[top_ord] == 1).astype(np.float64)
        s200 = float(r200.sum())
        if s200 > 0.0:
            p_i = np.cumsum(r200) / np.arange(1, 201, dtype=np.float64)
            b_m200[b] = float(np.sum(r200 * p_i) / s200)
            s100 = float(r200[:100].sum())
            b_m100[b] = float(np.sum(r200[:100] * p_i[:100]) / s100) if s100 > 0.0 else 0.0
        else:
            b_m200[b] = 0.0
            b_m100[b] = 0.0
        b_auc[b] = _fast_auc(yb, sb)

    return {
        "MAP@100": (pt_m100, float(np.quantile(b_m100, 0.025)), float(np.quantile(b_m100, 0.975))),
        "MAP@200": (pt_m200, float(np.quantile(b_m200, 0.025)), float(np.quantile(b_m200, 0.975))),
        "ROC_AUC": (pt_auc, float(np.quantile(b_auc, 0.025)), float(np.quantile(b_auc, 0.975))),
    }


def paired_bootstrap_test(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Kiểm định bootstrap ghép cặp (Bonus 6.5 & B9.1) giữa mô hình A và B."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    n = len(y_arr)
    rng = np.random.default_rng(seed)

    d_m100 = np.empty(n_boot, dtype=np.float64)
    d_m200 = np.empty(n_boot, dtype=np.float64)
    d_auc = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_arr[idx]
        d_m100[b] = map_at_k(yb, sa[idx], 100) - map_at_k(yb, sb[idx], 100)
        d_m200[b] = map_at_k(yb, sa[idx], 200) - map_at_k(yb, sb[idx], 200)
        d_auc[b] = _fast_auc(yb, sa[idx]) - _fast_auc(yb, sb[idx])

    out: dict[str, Any] = {}
    for key, arr, pt in [
        ("MAP@100", d_m100, map_at_k(y_arr, sa, 100) - map_at_k(y_arr, sb, 100)),
        ("MAP@200", d_m200, map_at_k(y_arr, sa, 200) - map_at_k(y_arr, sb, 200)),
        ("ROC_AUC", d_auc, _fast_auc(y_arr, sa) - _fast_auc(y_arr, sb)),
    ]:
        lo, hi = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
        p_two = float(2.0 * min(np.mean(arr >= 0.0), np.mean(arr <= 0.0)))
        out[key] = {
            "delta": pt,
            "ci_low": lo,
            "ci_high": hi,
            "p_value": min(1.0, p_two),
            "significant_95": (lo > 0.0) or (hi < 0.0),
        }
    return out


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Chỉ số ổn định quần thể Population Stability Index (PSI) để giám sát trôi dữ liệu (Bonus 6.5)."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0
    edges = np.unique(np.quantile(exp, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_cnt, _ = np.histogram(exp, bins=edges)
    a_cnt, _ = np.histogram(act, bins=edges)
    e_pct = np.clip(e_cnt / float(len(exp)), 1e-6, 1.0)
    a_pct = np.clip(a_cnt / float(len(act)), 1e-6, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


# =====================================================================
# B6.5: SO SÁNH 4 BỘ ĐẶC TRƯNG + ĐƯỜNG CONG HỌC (HUGHES)
# =====================================================================

def run_b6_5_feature_comparison(
    X_feat_train_df: pd.DataFrame,
    X_feat_val_df: pd.DataFrame,
    X_mm_train: np.ndarray,
    X_mm_val: np.ndarray,
    pca_feat: CustomPCA,
    pca_seq: CustomPCA,
    k_feat: int,
    k_seq: int,
    selected_cols: list[str],
    y_train: np.ndarray,
    y_val: np.ndarray,
    figures_dir: str,
    tables_dir: str,
    seed: int,
) -> pd.DataFrame:
    """So sánh Logistic & MLP trên các bộ đặc trưng (gốc, gốc+mới, PCA, sau chọn lọc) + Hughes curve (B6.5)."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    configure_plot_style()
    print("[B6.5] So sánh hiệu năng giữa các bộ đặc trưng (5 hạt giống trên Val) và đường cong học...")

    def _scale_pair(tr: np.ndarray, va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sc = StandardScaler().fit(tr)
        return sc.transform(tr), sc.transform(va)

    b_tr, b_va = _scale_pair(X_feat_train_df[BASE_FEATURES].to_numpy(np.float64), X_feat_val_df[BASE_FEATURES].to_numpy(np.float64))
    a_tr, a_va = _scale_pair(X_feat_train_df[ALL_FEATURES].to_numpy(np.float64), X_feat_val_df[ALL_FEATURES].to_numpy(np.float64))
    pf_tr, pf_va = _scale_pair(pca_feat.transform(a_tr, k=k_feat), pca_feat.transform(a_va, k=k_feat))
    ps_tr, ps_va = _scale_pair(pca_seq.transform(X_mm_train, k=k_seq), pca_seq.transform(X_mm_val, k=k_seq))
    s_tr, s_va = _scale_pair(X_feat_train_df[selected_cols].to_numpy(np.float64), X_feat_val_df[selected_cols].to_numpy(np.float64))

    sets = [
        (f"(i) Đặc trưng gốc ({len(BASE_FEATURES)}d)", b_tr, b_va),
        (f"(ii) Gốc + mới ({len(ALL_FEATURES)}d)", a_tr, a_va),
        (f"(iii-a) PCA đặc trưng ({k_feat}d)", pf_tr, pf_va),
        (f"(iii-b) PCA chuỗi ngày ({k_seq}d)", ps_tr, ps_va),
        (f"(iv) Sau chọn lọc ({len(selected_cols)}d)", s_tr, s_va),
    ]

    rows = []
    for set_name, Xtr, Xva in sets:
        for mdl_type in ["Logistic (NumPy mini-batch)", "MLP (NumPy 64-32)"]:
            aucs, m100s, m200s = [], [], []
            for k in range(5):
                sd = seed + k
                if mdl_type.startswith("Logistic"):
                    mdl = LogisticRegressionNumPy(optimizer="adam", lr=0.02, epochs=25, batch_size=256, l2=1e-3, seed=sd, record_every_updates=1000).fit(Xtr, y_train)
                else:
                    mdl = CustomMLP(Xtr.shape[1], hidden_sizes=(64, 32), activation="relu", init="he", l2=1e-3, dropout=0.2, optimizer="adam", lr=1e-3, batch_size=256, epochs=30, early_stopping=True, patience=6, seed=sd).fit(Xtr, y_train, Xva, y_val)
                pv = mdl.predict_proba(Xva)
                aucs.append(float(roc_auc_score(y_val, pv)))
                m100s.append(map_at_k(y_val, pv, 100))
                m200s.append(map_at_k(y_val, pv, 200))
            rows.append(
                {
                    "Bo_dac_trung": set_name,
                    "Mo_hinh": mdl_type,
                    "So_chieu": Xtr.shape[1],
                    "Val_ROC_AUC_mean": round(float(np.mean(aucs)), 4),
                    "Val_ROC_AUC_std": round(float(np.std(aucs, ddof=1)), 4),
                    "Val_MAP@100_mean": round(float(np.mean(m100s)), 4),
                    "Val_MAP@100_std": round(float(np.std(m100s, ddof=1)), 4),
                    "Val_MAP@200_mean": round(float(np.mean(m200s)), 4),
                    "Val_MAP@200_std": round(float(np.std(m200s, ddof=1)), 4),
                }
            )
    comp_df = pd.DataFrame(rows)
    out_path = os.path.join(tables_dir, "tbl_b6_5_feature_sets_comparison.csv")
    comp_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    # Đường cong học (Hughes / kích thước mẫu Train)
    fracs = [0.10, 0.25, 0.50, 0.75, 1.00]
    rng = np.random.default_rng(seed)
    lc_curves: dict[str, list[float]] = {"Gốc (7d)": [], "Gốc + mới (22d)": [], f"PCA chuỗi ({k_seq}d)": []}
    for fr in fracs:
        if fr < 1.0:
            n_sub = int(len(y_train) * fr)
            sub_idx = rng.choice(len(y_train), size=n_sub, replace=False)
        else:
            sub_idx = np.arange(len(y_train))
        for nm, Xtr, Xva in [
            ("Gốc (7d)", b_tr, b_va),
            ("Gốc + mới (22d)", a_tr, a_va),
            (f"PCA chuỗi ({k_seq}d)", ps_tr, ps_va),
        ]:
            m_lc = LogisticRegressionNumPy(optimizer="nesterov", lr=0.2, beta=0.9, epochs=200, l2=1e-3, seed=seed).fit(Xtr[sub_idx], y_train[sub_idx])
            lc_curves[nm].append(float(roc_auc_score(y_val, m_lc.predict_proba(Xva))))

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))
    labels_short = [s[0].replace(" (", "\n(") for s in sets]
    x = np.arange(len(sets))
    w = 0.35
    lr_sub = comp_df[comp_df["Mo_hinh"].str.startswith("Logistic")]
    mlp_sub = comp_df[comp_df["Mo_hinh"].str.startswith("MLP")]
    axes[0].bar(x - w / 2, lr_sub["Val_ROC_AUC_mean"], yerr=lr_sub["Val_ROC_AUC_std"], width=w, capsize=3, color="#2b7bba", label="Logistic (NumPy)")
    axes[0].bar(x + w / 2, mlp_sub["Val_ROC_AUC_mean"], yerr=mlp_sub["Val_ROC_AUC_std"], width=w, capsize=3, color="#1b9e77", label="MLP (NumPy 64-32)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_short, fontsize=8.0)
    axes[0].set_ylim(0.5, 0.90)
    axes[0].set_ylabel("Validation ROC-AUC (TB ± SD, 5 seeds)")
    axes[0].set_title("(a) So sánh 5 không gian đặc trưng (Logistic vs MLP)", fontweight="bold")
    axes[0].legend(frameon=True)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    for (nm, vals), col, mk in zip(lc_curves.items(), ["#7570b3", "#1b9e77", "#d95f02"], ["o", "s", "^"]):
        axes[1].plot([int(f * 100) for f in fracs], vals, marker=mk, color=col, linewidth=2.0, label=nm)
    axes[1].set_xlabel("Tỷ lệ mẫu Train sử dụng (%)")
    axes[1].set_ylabel("Validation ROC-AUC (Logistic)")
    axes[1].set_title("(b) Đường cong học & hiệu ứng số chiều (Hughes)", fontweight="bold")
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Hình 3.5: Đánh giá đặc trưng, giảm chiều PCA và đường cong học trên tập Validation", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b6_5_feature_comparison_hughes.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"  - [OK] Đã xuất {out_path} và fig_b6_5_feature_comparison_hughes.png")
    return comp_df


# =====================================================================
# R1: SO SÁNH TIỀN XỬ LÝ ZHENG [9] VS ZERO-FILL + ABLATION THIẾU DỮ LIỆU
# =====================================================================

def run_r1_preprocessing_comparison(
    X_feat_zheng_tr: pd.DataFrame,
    X_feat_zheng_va: pd.DataFrame,
    X_feat_alt_tr: pd.DataFrame,
    X_feat_alt_va: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    figures_dir: str,
    tables_dir: str,
    seed: int,
) -> pd.DataFrame:
    """So sánh cùng mô hình trên Zheng [9] vs ZeroFill+3*std+biến chỉ báo thiếu & ablation thiếu dữ liệu (R1)."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    configure_plot_style()
    print("[R1] So sánh tiền xử lý Zheng [9] vs ZeroFill+MissingIndicators và ablation thiếu dữ liệu...")

    no_miss_cols = [c for c in ALL_FEATURES if c not in ("missing_ratio", "max_missing_run")]
    variants = [
        ("Zheng [9] đầy đủ (22d)", X_feat_zheng_tr[ALL_FEATURES], X_feat_zheng_va[ALL_FEATURES]),
        ("ZeroFill + 3*std + chỉ báo thiếu (24d)", X_feat_alt_tr, X_feat_alt_va),
        ("Zheng [9] bỏ biến thiếu (20d - ablation)", X_feat_zheng_tr[no_miss_cols], X_feat_zheng_va[no_miss_cols]),
    ]

    rows = []
    for name, df_tr, df_va in variants:
        sc = StandardScaler().fit(df_tr.to_numpy(np.float64))
        Xtr = sc.transform(df_tr.to_numpy(np.float64))
        Xva = sc.transform(df_va.to_numpy(np.float64))

        lr_m = LogisticRegressionNumPy(optimizer="nesterov", lr=0.2, beta=0.9, epochs=400, l2=1e-3, seed=seed).fit(Xtr, y_train)
        mlp_m = CustomMLP(Xtr.shape[1], hidden_sizes=(64, 32), activation="relu", init="he", l2=1e-3, dropout=0.2, optimizer="adam", lr=1e-3, epochs=35, early_stopping=True, patience=7, seed=seed).fit(Xtr, y_train, Xva, y_val)

        for mdl_nm, pv in [("Logistic (NumPy)", lr_m.predict_proba(Xva)), ("MLP 64-32 (NumPy)", mlp_m.predict_proba(Xva))]:
            rows.append(
                {
                    "Phuong_an_tien_xu_ly": name,
                    "Mo_hinh": mdl_nm,
                    "So_dac_trung": Xtr.shape[1],
                    "Val_ROC_AUC": round(float(roc_auc_score(y_val, pv)), 4),
                    "Val_PR_AUC": round(float(average_precision_score(y_val, pv)), 4),
                    "Val_MAP@100": round(map_at_k(y_val, pv, 100), 4),
                    "Val_MAP@200": round(map_at_k(y_val, pv, 200), 4),
                    "Val_P@100": round(precision_at_k(y_val, pv, 100), 4),
                }
            )
    r1_df = pd.DataFrame(rows)
    out_path = os.path.join(tables_dir, "tbl_r1_preprocessing_compare.csv")
    r1_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    for ax, metric, title in [
        (axes[0], "Val_ROC_AUC", "(a) Validation ROC-AUC"),
        (axes[1], "Val_MAP@100", "(b) Validation MAP@100"),
    ]:
        labels = ["Zheng [9]\n(22d)", "ZeroFill+Ind\n(24d)", "Zheng [9]\nbỏ biến thiếu (20d)"]
        x = np.arange(3)
        w = 0.34
        lr_v = r1_df[r1_df["Mo_hinh"].str.startswith("Logistic")][metric].to_numpy()
        mlp_v = r1_df[r1_df["Mo_hinh"].str.startswith("MLP")][metric].to_numpy()
        ax.bar(x - w / 2, lr_v, width=w, color="#2b7bba", label="Logistic (NumPy)")
        ax.bar(x + w / 2, mlp_v, width=w, color="#d95f02", label="MLP 64-32 (NumPy)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_ylabel(metric)
        ax.set_ylim(0, max(0.85, float(max(lr_v.max(), mlp_v.max())) * 1.18))
        ax.set_title(title, fontweight="bold")
        ax.legend(frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Hình 6.1 (R1): So sánh tiền xử lý theo [9] với ZeroFill và ablation biến thiếu dữ liệu", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_r1_preprocessing_compare.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"  - [OK] Đã xuất {out_path} và fig_r1_preprocessing_compare.png")
    return r1_df


# =====================================================================
# R3: TÍNH CHU KỲ TUẦN + TÁI LẬP HÌNH ACF CỦA ZHENG ET AL. [9] (BONUS)
# =====================================================================

def _compute_dow_corr_mean(weekly_3d: np.ndarray) -> np.ndarray:
    """Tương quan Pearson trung bình giữa các thứ trong tuần qua các tuần (N,)."""
    n_rows, n_weeks, _ = weekly_3d.shape
    W = weekly_3d.astype(np.float64)
    # Trung tâm & chuẩn hóa theo chiều tuần cho từng thứ (d = 0..6)
    mu = W.mean(axis=1, keepdims=True)
    sd = W.std(axis=1, keepdims=True)
    Z = np.zeros_like(W)
    np.divide(W - mu, sd, out=Z, where=sd > 1e-8)
    valid_d = sd[:, 0, :] > 1e-8  # (N, 7)
    out = np.zeros(n_rows, dtype=np.float64)
    cnt = np.zeros(n_rows, dtype=np.float64)
    for i in range(7):
        for j in range(i + 1, 7):
            c_ij = np.mean(Z[:, :, i] * Z[:, :, j], axis=1)
            v = valid_d[:, i] & valid_d[:, j]
            out += np.where(v, c_ij, 0.0)
            cnt += v.astype(np.float64)
    res = np.zeros(n_rows, dtype=np.float64)
    np.divide(out, cnt, out=res, where=cnt > 0)
    return res


def run_r3_periodicity_analysis(
    X_clean_unnorm: np.ndarray,
    X_feat_all_df: pd.DataFrame,
    y: np.ndarray,
    ids: np.ndarray,
    dates: pd.DatetimeIndex,
    figures_dir: str,
    tables_dir: str,
    seed: int,
) -> pd.DataFrame:
    """Phân tích tính chu kỳ tuần (R3) và tái lập hình ACF chu kỳ theo Zheng et al. [9] (Bonus 6.5)."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    configure_plot_style()
    print("[R3 + Bonus 6.5] Phân tích chu kỳ tuần (heatmap, ACF lag 1..28, Fisher & Mann-Whitney U)...")

    weekly_3d, start_dates = extract_weekly_matrix(X_clean_unnorm, dates)
    n_weeks_total = weekly_3d.shape[1]

    # 1. Heatmap Tuần × Thứ (2 hộ bình thường vs 2 hộ trộm điện, 14 tuần liên tiếp)
    n_show = min(14, n_weeks_total)
    w_start_cand = np.where(start_dates >= pd.Timestamp("2015-09-01"))[0]
    ws = int(w_start_cand[0]) if len(w_start_cand) > 0 else max(0, n_weeks_total - n_show)
    ws = min(ws, n_weeks_total - n_show)
    sub_w = weekly_3d[:, ws : ws + n_show, :]
    sub_dates = start_dates[ws : ws + n_show]
    w_mean = sub_w.mean(axis=(1, 2))
    w_std = sub_w.std(axis=(1, 2))
    w_zero = (sub_w == 0.0).mean(axis=(1, 2))

    # Chọn 2 hộ bình thường tuần ổn định & 2 hộ trộm có biến động / sụt giảm rõ
    acf7_all = X_feat_all_df["acf_lag7"].to_numpy(np.float64)
    norm_cand = np.where((y == 0) & (w_mean >= 6.0) & (w_mean <= 30.0) & (w_zero == 0.0) & (acf7_all > 0.35))[0]
    if len(norm_cand) < 2:
        norm_cand = np.where((y == 0) & (w_mean > 5.0))[0]
    norm_sel = norm_cand[:2]

    h1 = sub_w[:, : n_show // 2, :].mean(axis=(1, 2))
    h2 = sub_w[:, n_show // 2 :, :].mean(axis=(1, 2))
    theft_cand = np.where((y == 1) & (w_mean > 5.0) & (h1 >= 8.0) & (h2 < 0.55 * h1) & (w_std > 1.0))[0]
    if len(theft_cand) < 2:
        theft_cand = np.where((y == 1) & (w_mean > 5.0))[0]
    t_sel = theft_cand[:2]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))
    day_labels = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]
    week_labels = [f"T{i+1:02d} ({sub_dates[i].strftime('%d/%m')})" for i in range(n_show)]
    panels = [
        (norm_sel[0], "Bình thường #1"),
        (norm_sel[1], "Bình thường #2"),
        (t_sel[0], "Trộm điện #1"),
        (t_sel[1], "Trộm điện #2"),
    ]
    for ax, (idx, title) in zip(axes.flat, panels):
        sns.heatmap(
            sub_w[idx],
            ax=ax,
            cmap="YlOrRd",
            xticklabels=day_labels,
            yticklabels=week_labels,
            cbar_kws={"label": "kWh"},
            linewidths=0.3,
        )
        ax.set_title(f"{title} (ID: {str(ids[idx])[:8]}..., ACF7={acf7_all[idx]:.2f})", fontweight="bold", fontsize=10.5)
        ax.set_xlabel("Thứ trong tuần")
        ax.set_ylabel("Tuần đầy đủ")
    fig.suptitle("Hình 6.2 (R3): Bản đồ nhiệt tiêu thụ điện Tuần × Thứ (hộ bình thường vs trộm điện)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_r3_weekly_heatmaps.png"), bbox_inches="tight")
    plt.close(fig)

    # 2. Tái lập hình ACF lag 1..28 so sánh khách hàng bình thường vs trộm điện (Zheng [9] Fig. 4 - Bonus 6.5)
    rng = np.random.default_rng(seed)
    idx0_sub = rng.choice(np.flatnonzero(y == 0), size=min(2500, int((y == 0).sum())), replace=False)
    idx1_sub = rng.choice(np.flatnonzero(y == 1), size=min(2500, int((y == 1).sum())), replace=False)
    max_lag = 28

    def _mean_acf_lags(idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_sub = X_clean_unnorm[idxs].astype(np.float64)
        Xc = X_sub - X_sub.mean(axis=1, keepdims=True)
        var = np.sum(Xc ** 2, axis=1)
        acf_mat = np.zeros((len(idxs), max_lag), dtype=np.float64)
        for lag in range(1, max_lag + 1):
            cov = np.sum(Xc[:, :-lag] * Xc[:, lag:], axis=1)
            v = var > 1e-8
            acf_mat[v, lag - 1] = cov[v] / var[v]
        return acf_mat.mean(axis=0), acf_mat.std(axis=0, ddof=1)

    acf0_mu, acf0_sd = _mean_acf_lags(idx0_sub)
    acf1_mu, acf1_sd = _mean_acf_lags(idx1_sub)
    lags = np.arange(1, max_lag + 1)

    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    ax.plot(lags, acf0_mu, marker="o", color="#2b7bba", linewidth=2.2, label="Khách hàng bình thường (FLAG=0)")
    ax.plot(lags, acf1_mu, marker="s", color="#d95f02", linewidth=2.2, label="Khách hàng trộm điện (FLAG=1)")
    for w_lag in (7, 14, 21, 28):
        ax.axvline(w_lag, color="#555555", linestyle=":", linewidth=1.1, alpha=0.8)
    ax.set_xticks(lags)
    ax.set_xlabel("Độ trễ lag (ngày)")
    ax.set_ylabel("Hệ số tự tương quan trung bình (ACF)")
    ax.set_title("Hình 6.3 (R3 & Tái lập Zheng [9] Fig.4): Đường cong ACF độ trễ 1–28 ngày", fontweight="bold", pad=10)
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_r3_acf_periodicity_paper9.png"), bbox_inches="tight")
    plt.close(fig)

    # 3. Kiểm định giả thuyết "khách hàng trộm điện có tính chu kỳ tuần yếu hơn"
    dow_corr_mean = _compute_dow_corr_mean(weekly_3d)
    tests = [
        ("acf_lag7", X_feat_all_df["acf_lag7"].to_numpy(np.float64), "Tự tương quan trễ 7 ngày"),
        ("fft_weekly_energy", X_feat_all_df["fft_weekly_energy"].to_numpy(np.float64), "Năng lượng phổ FFT quanh f=1/7"),
        ("week_to_week_corr", X_feat_all_df["week_to_week_corr"].to_numpy(np.float64), "Tương quan TB giữa các tuần liên tiếp"),
        ("dow_pair_corr_mean", dow_corr_mean, "Tương quan TB giữa các thứ trong tuần"),
    ]
    rows = []
    for col, vals, desc in tests:
        v0, v1 = vals[y == 0], vals[y == 1]
        fs = fisher_score(vals, y)
        u_two, p_two = mannwhitneyu(v0, v1, alternative="two-sided")
        _u_gt, p_gt = mannwhitneyu(v0, v1, alternative="greater")  # H1: normal > theft
        rows.append(
            {
                "Dac_trung_chu_ky": col,
                "Y_nghia": desc,
                "Mean_FLAG0": round(float(v0.mean()), 5),
                "Median_FLAG0": round(float(np.median(v0)), 5),
                "Mean_FLAG1": round(float(v1.mean()), 5),
                "Median_FLAG1": round(float(np.median(v1)), 5),
                "Hieu_TB_(0-1)": round(float(v0.mean() - v1.mean()), 5),
                "Fisher_score": round(fs, 6),
                "MannWhitney_U": round(float(u_two), 1),
                "p_two_sided": f"{p_two:.3e}",
                "p_H1_normal_gt_theft": f"{p_gt:.3e}",
                "Ket_luan_alpha_0.05": "Bình thường > Trộm" if (p_gt < 0.05 and v0.mean() > v1.mean()) else "Không ủng hộ (trộm cao hơn/tương đương)",
            }
        )
    r3_df = pd.DataFrame(rows)
    out_path = os.path.join(tables_dir, "tbl_r3_periodicity_stats.csv")
    r3_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"  - [OK] Đã xuất {out_path}, fig_r3_weekly_heatmaps.png và fig_r3_acf_periodicity_paper9.png")
    return r3_df


# =====================================================================
# R4: PCA KHÔNG GIÁM SÁT (T², SPE) & TIÊM 3 KIỂU CAN THIỆP MÔ PHỎNG [10]
# =====================================================================

def _pca_t2_spe(pca: CustomPCA, X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Tính thống kê Hotelling's T² và SPE (Q) cho từng mẫu."""
    X64 = np.asarray(X, dtype=np.float64)
    Z = pca.transform(X64, k=k)
    eigs = np.maximum(pca.eigenvalues_[:k], 1e-8)
    t2 = np.sum((Z ** 2) / eigs, axis=1)
    X_hat = pca.inverse_transform(Z, k=k)
    spe = np.sum((X64 - X_hat) ** 2, axis=1)
    return t2, spe


def _inject_jokar_attacks(
    X_clean_sub: np.ndarray, attack_type: int, rng: np.random.Generator
) -> np.ndarray:
    """Tiêm 3 kiểu can thiệp mô phỏng điều chỉnh cho dữ liệu ngày theo Jokar et al. [10]:
    - Kiểu 1: nhân hằng số α ~ U(0.1, 0.8) từ 1 ngày ngẫu nhiên trở đi.
    - Kiểu 2: nhân hệ số ngẫu nhiên theo từng ngày β_t ~ U(0.1, 0.8).
    - Kiểu 3: báo về 0 trong một đoạn ngày liên tiếp (60..180 ngày).
    """
    X_att = X_clean_sub.astype(np.float32, copy=True)
    n_rows, n_days = X_att.shape
    if attack_type == 1:
        alphas = rng.uniform(0.1, 0.8, size=n_rows).astype(np.float32)
        starts = rng.integers(int(0.15 * n_days), int(0.75 * n_days), size=n_rows)
        for i in range(n_rows):
            X_att[i, starts[i] :] *= alphas[i]
    elif attack_type == 2:
        betas = rng.uniform(0.1, 0.8, size=(n_rows, n_days)).astype(np.float32)
        X_att *= betas
    elif attack_type == 3:
        lengths = rng.integers(60, min(181, n_days // 2), size=n_rows)
        for i in range(n_rows):
            st = int(rng.integers(0, n_days - lengths[i]))
            X_att[i, st : st + int(lengths[i])] = 0.0
    else:
        raise ValueError(f"attack_type không hợp lệ: {attack_type}")
    return X_att


def run_r4_unsupervised_and_attacks(
    X_clean_unnorm: np.ndarray,
    X_raw_nan: np.ndarray,
    X_mm: np.ndarray,
    X_feat_all_df: pd.DataFrame,
    y: np.ndarray,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
    dates: pd.DatetimeIndex,
    models_bundle: dict[str, Any],
    scalers_bundle: dict[str, Any],
    figures_dir: str,
    tables_dir: str,
    seed: int,
) -> dict[str, Any]:
    """Chạy R4(a) phát hiện không giám sát bằng PCA (T², SPE) & R4(b) 500 hộ bình thường tiêm 3 kiểu tấn công [10]."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    configure_plot_style()
    print("[R4] PCA không giám sát (T², SPE) chỉ fit trên Train[FLAG=0] & mô phỏng 3 kiểu can thiệp [10]...")

    y_tr, y_va, y_te = y[idx_train], y[idx_val], y[idx_test]
    norm_tr_idx = idx_train[y_tr == 0]
    pca_norm = CustomPCA().fit(X_mm[norm_tr_idx])

    # Chọn k trên tập Validation (không chạm Test)
    best_t2 = (-1.0, 20)
    best_spe = (-1.0, 20)
    for k_cand in [10, 20, 30, 50, 80]:
        if k_cand >= X_mm.shape[1]:
            continue
        t2_va, spe_va = _pca_t2_spe(pca_norm, X_mm[idx_val], k_cand)
        m_t2 = map_at_k(y_va, t2_va, 100)
        m_spe = map_at_k(y_va, spe_va, 100)
        if m_t2 > best_t2[0]:
            best_t2 = (m_t2, k_cand)
        if m_spe > best_spe[0]:
            best_spe = (m_spe, k_cand)
    k_t2, k_spe = best_t2[1], best_spe[1]

    t2_val, _ = _pca_t2_spe(pca_norm, X_mm[idx_val], k_t2)
    _, spe_val = _pca_t2_spe(pca_norm, X_mm[idx_val], k_spe)
    t2_test, _ = _pca_t2_spe(pca_norm, X_mm[idx_test], k_t2)
    _, spe_test = _pca_t2_spe(pca_norm, X_mm[idx_test], k_spe)

    # Xuất bảng R4(a) so sánh không giám sát vs có giám sát (tính trên Test 1 lần)
    sup_lr_te = models_bundle["lr_all"].predict_proba(scalers_bundle["feat"].transform(X_feat_all_df.iloc[idx_test][ALL_FEATURES].to_numpy(np.float64)))
    sup_mlp_te = models_bundle["mlp_tab"].predict_proba(scalers_bundle["feat"].transform(X_feat_all_df.iloc[idx_test][ALL_FEATURES].to_numpy(np.float64)))
    r4a_rows = [
        {"Mo_hinh": f"PCA Hotelling T² (k={k_t2}, không giám sát)", "Test_MAP@100": round(map_at_k(y_te, t2_test, 100), 4), "Test_MAP@200": round(map_at_k(y_te, t2_test, 200), 4), "Test_ROC_AUC": round(float(roc_auc_score(y_te, t2_test)), 4), "Test_P@100": round(precision_at_k(y_te, t2_test, 100), 4)},
        {"Mo_hinh": f"PCA SPE/Q (k={k_spe}, không giám sát)", "Test_MAP@100": round(map_at_k(y_te, spe_test, 100), 4), "Test_MAP@200": round(map_at_k(y_te, spe_test, 200), 4), "Test_ROC_AUC": round(float(roc_auc_score(y_te, spe_test)), 4), "Test_P@100": round(precision_at_k(y_te, spe_test, 100), 4)},
        {"Mo_hinh": "Logistic Regression 22d (có giám sát)", "Test_MAP@100": round(map_at_k(y_te, sup_lr_te, 100), 4), "Test_MAP@200": round(map_at_k(y_te, sup_lr_te, 200), 4), "Test_ROC_AUC": round(float(roc_auc_score(y_te, sup_lr_te)), 4), "Test_P@100": round(precision_at_k(y_te, sup_lr_te, 100), 4)},
        {"Mo_hinh": "CustomMLP Tabular 22d (có giám sát)", "Test_MAP@100": round(map_at_k(y_te, sup_mlp_te, 100), 4), "Test_MAP@200": round(map_at_k(y_te, sup_mlp_te, 200), 4), "Test_ROC_AUC": round(float(roc_auc_score(y_te, sup_mlp_te)), 4), "Test_P@100": round(precision_at_k(y_te, sup_mlp_te, 100), 4)},
    ]
    pd.DataFrame(r4a_rows).to_csv(os.path.join(tables_dir, "tbl_r4_a_pca_unsupervised.csv"), index=False, encoding="utf-8-sig")

    # R4(b): Chọn 500 hộ bình thường tập Test với hạt giống cố định
    rng = np.random.default_rng(seed)
    norm_test_idx = idx_test[y_te == 0]
    sel_500 = rng.choice(norm_test_idx, size=min(500, len(norm_test_idx)), replace=False)

    # Tính ngưỡng cảnh báo 5% (phân vị 95%) cho TỪNG mô hình trên tập Validation
    feat_va_sc = scalers_bundle["feat"].transform(X_feat_all_df.iloc[idx_val][ALL_FEATURES].to_numpy(np.float64))
    week_va_sc = scalers_bundle["week"].transform(extract_weekly_series(X_mm[idx_val], dates).astype(np.float64))
    day_va_sc = scalers_bundle["day"].transform(X_mm[idx_val].astype(np.float64))

    val_scores_map: dict[str, np.ndarray] = {
        f"PCA T² (k={k_t2})": t2_val,
        f"PCA SPE (k={k_spe})": spe_val,
        "Pocket (22d)": augment_bias(feat_va_sc) @ models_bundle["pocket_22d"],
        "Logistic (22d)": models_bundle["lr_all"].predict_proba(feat_va_sc),
        "MLP Tabular (22d)": models_bundle["mlp_tab"].predict_proba(feat_va_sc),
        "MLP Weekly Seq": models_bundle["mlp_weekly"].predict_proba(week_va_sc),
        "MLP Daily Seq": models_bundle["mlp_daily"].predict_proba(day_va_sc),
    }
    thresholds_5pct = {m: float(np.quantile(sc_v, 0.95)) for m, sc_v in val_scores_map.items()}

    attack_specs = [
        (0, "Gốc (500 hộ bình thường – FPR kiểm chứng)"),
        (1, "Kiểu 1: Nhân hằng số α~U(0.1,0.8) từ ngày t0"),
        (2, "Kiểu 2: Nhân ngẫu nhiên β_t~U(0.1,0.8) mỗi ngày"),
        (3, "Kiểu 3: Báo về 0 đoạn liên tiếp (60–180 ngày)"),
    ]
    X_clean_500 = X_clean_unnorm[sel_500]
    X_raw_nan_500 = X_raw_nan[sel_500]

    r4b_rows = []
    attacked_feats_store: dict[int, pd.DataFrame] = {}
    for att_id, att_name in attack_specs:
        if att_id == 0:
            X_un = X_clean_500
        else:
            X_un = _inject_jokar_attacks(X_clean_500, att_id, rng)
        X_mm_att = _row_minmax_scale(X_un)
        df_att = extract_all_features(X_un, X_raw_nan_500, dates)
        attacked_feats_store[att_id] = df_att

        f_sc = scalers_bundle["feat"].transform(df_att[ALL_FEATURES].to_numpy(np.float64))
        w_sc = scalers_bundle["week"].transform(extract_weekly_series(X_mm_att, dates).astype(np.float64))
        d_sc = scalers_bundle["day"].transform(X_mm_att.astype(np.float64))
        t2_att, _ = _pca_t2_spe(pca_norm, X_mm_att, k_t2)
        _, spe_att = _pca_t2_spe(pca_norm, X_mm_att, k_spe)

        sc_map = {
            f"PCA T² (k={k_t2})": t2_att,
            f"PCA SPE (k={k_spe})": spe_att,
            "Pocket (22d)": augment_bias(f_sc) @ models_bundle["pocket_22d"],
            "Logistic (22d)": models_bundle["lr_all"].predict_proba(f_sc),
            "MLP Tabular (22d)": models_bundle["mlp_tab"].predict_proba(f_sc),
            "MLP Weekly Seq": models_bundle["mlp_weekly"].predict_proba(w_sc),
            "MLP Daily Seq": models_bundle["mlp_daily"].predict_proba(d_sc),
        }
        row: dict[str, Any] = {"Kieu_can_thiep": att_name}
        for m_name, arr in sc_map.items():
            dr = float(np.mean(arr >= thresholds_5pct[m_name]) * 100.0)
            row[m_name] = round(dr, 2)
        r4b_rows.append(row)

    r4b_df = pd.DataFrame(r4b_rows)
    r4b_path = os.path.join(tables_dir, "tbl_r4_b_attack_detection.csv")
    r4b_df.to_csv(r4b_path, index=False, encoding="utf-8-sig")

    # Vẽ heatmap tỷ lệ phát hiện (%) theo kiểu can thiệp × mô hình
    model_cols = [c for c in r4b_df.columns if c != "Kieu_can_thiep"]
    fig, ax = plt.subplots(figsize=(11.8, 4.8))
    sns.heatmap(
        r4b_df[model_cols].to_numpy(np.float64),
        ax=ax,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=100.0,
        xticklabels=model_cols,
        yticklabels=["Gốc (FPR%)", "Kiểu 1 (α hằng)", "Kiểu 2 (β_t NN)", "Kiểu 3 (Đoạn 0)"],
        cbar_kws={"label": "Tỷ lệ bị cảnh báo / phát hiện (%)"},
    )
    ax.set_title("Hình 6.4 (R4): Tỷ lệ phát hiện 3 kiểu can thiệp mô phỏng [10] tại ngưỡng cảnh báo 5% (Val)", fontweight="bold", pad=12)
    plt.xticks(rotation=22, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_r4_attack_detection.png"), bbox_inches="tight")
    plt.close(fig)

    print(f"  - [OK] Đã xuất tbl_r4_a_pca_unsupervised.csv, {r4b_path} và fig_r4_attack_detection.png")
    return {
        "pca_norm": pca_norm,
        "k_t2": k_t2,
        "k_spe": k_spe,
        "t2_val": t2_val,
        "spe_val": spe_val,
        "t2_test": t2_test,
        "spe_test": spe_test,
        "attacked_feats_store": attacked_feats_store,
        "thresholds_5pct": thresholds_5pct,
    }


# =====================================================================
# B9.1 & R2: ĐÁNH GIÁ CUỐI CÙNG (DÙNG TEST ĐÚNG 1 LẦN) + BOOTSTRAP CI + R2
# =====================================================================

def run_final_test_evaluation_b9_r2(
    test_scores: dict[str, np.ndarray],
    y_test: np.ndarray,
    best_tab_model_name: str,
    figures_dir: str,
    tables_dir: str,
    seed: int,
) -> dict[str, Any]:
    """Đánh giá toàn bộ mô hình TRÊN TẬP TEST ĐÚNG 1 LẦN kèm CI 95%, Paired Bootstrap và bảng R2."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    configure_plot_style()
    print("[B9.1 & R2] Đánh giá tổng hợp tập Test (1 lần duy nhất) + Bootstrap 95% CI (1.000 lần lặp)...")

    pos_rate = float(np.mean(y_test == 1))
    n_pos_test = int(np.sum(y_test == 1))
    budgets = [100, 200, 500, 1000]

    b9_rows = []
    r2_rows = []
    ci_store: dict[str, dict[str, tuple[float, float, float]]] = {}

    for m_name, sc in test_scores.items():
        if m_name.startswith("Majority"):
            ci = {"MAP@100": (0.0, 0.0, 0.0), "MAP@200": (0.0, 0.0, 0.0), "ROC_AUC": (0.5, 0.5, 0.5)}
            pr_auc = pos_rate
            p100 = p200 = r100 = r200 = 0.0
            m100 = m200 = 0.0
        else:
            ci = bootstrap_ci_metrics(y_test, sc, n_boot=1000, seed=seed)
            pr_auc = float(average_precision_score(y_test, sc))
            m100, m200 = ci["MAP@100"][0], ci["MAP@200"][0]
            p100, p200 = precision_at_k(y_test, sc, 100), precision_at_k(y_test, sc, 200)
            r100, r200 = recall_at_k(y_test, sc, 100), recall_at_k(y_test, sc, 200)
        ci_store[m_name] = ci
        b9_rows.append(
            {
                "Mo_hinh": m_name,
                "MAP@100": round(m100, 4),
                "MAP@100_CI95": f"[{ci['MAP@100'][1]:.4f}, {ci['MAP@100'][2]:.4f}]",
                "MAP@200": round(m200, 4),
                "MAP@200_CI95": f"[{ci['MAP@200'][1]:.4f}, {ci['MAP@200'][2]:.4f}]",
                "ROC_AUC": round(ci["ROC_AUC"][0], 4),
                "ROC_AUC_CI95": f"[{ci['ROC_AUC'][1]:.4f}, {ci['ROC_AUC'][2]:.4f}]",
                "PR_AUC": round(pr_auc, 4),
                "P@100": round(p100, 4),
                "P@200": round(p200, 4),
                "R@100": round(r100, 4),
                "R@200": round(r200, 4),
            }
        )

        # Bảng ngân sách kiểm tra R2
        if not m_name.startswith("Majority"):
            row_r2: dict[str, Any] = {
                "Mo_hinh": m_name,
                "MAP@100": round(m100, 4),
                "MAP@200": round(m200, 4),
            }
            for N in budgets:
                tp_n = tp_at_k(y_test, sc, N)
                pn = tp_n / float(N)
                rn = tp_n / float(n_pos_test)
                row_r2[f"TP@{N}"] = tp_n
                row_r2[f"P@{N}"] = round(pn, 4)
                row_r2[f"R@{N}"] = round(rn, 4)
                row_r2[f"Lift@{N}"] = round(pn / pos_rate, 2)
            r2_rows.append(row_r2)

    b9_df = pd.DataFrame(b9_rows)
    r2_df = pd.DataFrame(r2_rows)
    b9_path = os.path.join(tables_dir, "tbl_b9_1_final_test_summary.csv")
    r2_path = os.path.join(tables_dir, "tbl_r2_inspection_budget.csv")
    b9_df.to_csv(b9_path, index=False, encoding="utf-8-sig")
    r2_df.to_csv(r2_path, index=False, encoding="utf-8-sig")

    # Kiểm định Bootstrap ghép cặp (Bonus 6.5 & B9.1)
    pairs = [
        (best_tab_model_name, "Logistic All 22d (NumPy)"),
        (best_tab_model_name, "MLP Weekly Seq (NumPy)"),
        (best_tab_model_name, "MLP Daily Seq 1034d (NumPy)"),
        ("MLP Daily Seq 1034d (NumPy)", "Logistic All 22d (NumPy)"),
        (best_tab_model_name, next(k for k in test_scores if k.startswith("PCA SPE"))),
    ]
    pb_rows = []
    for ma, mb in pairs:
        if ma not in test_scores or mb not in test_scores:
            continue
        res = paired_bootstrap_test(y_test, test_scores[ma], test_scores[mb], n_boot=1000, seed=seed)
        for metric, d in res.items():
            pb_rows.append(
                {
                    "Mo_hinh_A": ma,
                    "Mo_hinh_B": mb,
                    "Chi_so": metric,
                    "Delta_(A-B)": round(d["delta"], 4),
                    "CI95": f"[{d['ci_low']:.4f}, {d['ci_high']:.4f}]",
                    "p_value": f"{d['p_value']:.4f}",
                    "Y_nghia_95%": "Có" if d["significant_95"] else "Không",
                }
            )
    pb_path = os.path.join(tables_dir, "tbl_b9_1_paired_bootstrap.csv")
    pd.DataFrame(pb_rows).to_csv(pb_path, index=False, encoding="utf-8-sig")

    # Hình R2: Precision@N theo N cho các mô hình chính
    n_grid = [50, 100, 200, 300, 500, 750, 1000, 1500, 2000]
    plot_models = [
        k for k in test_scores
        if k in (
            "Logistic All 22d (NumPy)",
            "Pocket Algorithm (22d)",
            "Fisher LDA (22d)",
            best_tab_model_name,
            "MLP Weekly Seq (NumPy)",
            "MLP Daily Seq 1034d (NumPy)",
        ) or k.startswith("PCA SPE")
    ]
    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    palette = ["#1b9e77", "#d95f02", "#7570b3", "#1f78b4", "#e7298a", "#66a61e", "#e6ab02"]
    for i, m_name in enumerate(plot_models):
        ps = [precision_at_k(y_test, test_scores[m_name], N) for N in n_grid]
        ax.plot(n_grid, ps, marker="o", linewidth=2.0, markersize=4.5, color=palette[i % len(palette)], label=m_name)
    ax.axhline(pos_rate, color="#222222", linestyle="--", linewidth=1.4, label=f"Chọn ngẫu nhiên ({pos_rate:.3f})")
    ax.set_xlabel("Ngân sách kiểm tra N (số khách hàng đứng đầu)")
    ax.set_ylabel("Precision@N (tỷ lệ bắt đúng trộm điện)")
    ax.set_title("Hình 6.5 (R2): Đường cong Precision@N theo ngân sách kiểm tra trên tập Test", fontweight="bold", pad=10)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_r2_precision_at_N.png"), bbox_inches="tight")
    plt.close(fig)

    # Hình B9.1a: Biểu đồ thanh MAP@100 và ROC-AUC kèm khoảng tin cậy 95% bootstrap
    disp = [k for k in test_scores if not k.startswith("Majority")]
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8))
    y_pos = np.arange(len(disp))
    for ax, metric, title, col in [
        (axes[0], "MAP@100", "(a) MAP@100 trên tập Test (CI 95% Bootstrap)", "#1b9e77"),
        (axes[1], "ROC_AUC", "(b) ROC-AUC trên tập Test (CI 95% Bootstrap)", "#2b7bba"),
    ]:
        pts = np.array([ci_store[k][metric][0] for k in disp])
        err_lo = pts - np.array([ci_store[k][metric][1] for k in disp])
        err_hi = np.array([ci_store[k][metric][2] for k in disp]) - pts
        ax.barh(y_pos, pts, xerr=[err_lo, err_hi], capsize=3, color=col, alpha=0.85, edgecolor="#333333")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(disp, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel(metric)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Hình 6.6 (B9.1): Tổng hợp kết quả các mô hình trên tập Test kèm CI 95%", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b9_1_test_comparison_ci.png"), bbox_inches="tight")
    plt.close(fig)

    # Hình B9.1b: Đường ROC & Precision-Recall trên tập Test
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    for i, m_name in enumerate(plot_models):
        sc = test_scores[m_name]
        fpr, tpr, _ = roc_curve(y_test, sc)
        auc_v = ci_store[m_name]["ROC_AUC"][0]
        axes[0].plot(fpr, tpr, color=palette[i % len(palette)], linewidth=1.9, label=f"{m_name} ({auc_v:.3f})")
        prec, rec, _ = precision_recall_curve(y_test, sc)
        ap_v = average_precision_score(y_test, sc)
        axes[1].plot(rec, prec, color=palette[i % len(palette)], linewidth=1.9, label=f"{m_name} (AP={ap_v:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#222222", linestyle="--", linewidth=1.1, label="Ngẫu nhiên (0.500)")
    axes[0].set_title("(a) Đường cong ROC (Test)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (FPR)")
    axes[0].set_ylabel("True Positive Rate (TPR / Recall)")
    axes[0].legend(frameon=True, fontsize=7.6, loc="lower right")
    axes[1].axhline(pos_rate, color="#222222", linestyle="--", linewidth=1.1, label=f"Ngẫu nhiên ({pos_rate:.3f})")
    axes[1].set_title("(b) Đường cong Precision–Recall (Test)", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(frameon=True, fontsize=7.6, loc="upper right")
    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Hình 6.7: Đường cong ROC và Precision–Recall của các mô hình chính trên tập Test", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b9_1_roc_pr_curves.png"), bbox_inches="tight")
    plt.close(fig)

    print(f"  - [OK] Đã xuất {b9_path}, {r2_path}, {pb_path} và 3 hình fig_r2 / fig_b9_1.")
    return {"b9_df": b9_df, "r2_df": r2_df, "paired_bootstrap": pb_rows}


# =====================================================================
# B9.2: PHÂN TÍCH LỖI (20 MẪU) & BẢNG GIÁM SÁT TRÔI DỮ LIỆU PSI (BONUS)
# =====================================================================

def run_error_analysis_and_psi(
    X_clean_unnorm: np.ndarray,
    X_feat_all_df: pd.DataFrame,
    y: np.ndarray,
    ids: np.ndarray,
    idx_train: np.ndarray,
    idx_test: np.ndarray,
    dates: pd.DatetimeIndex,
    best_model_name: str,
    best_test_scores: np.ndarray,
    best_val_threshold_5pct: float,
    attacked_feats_store: dict[int, pd.DataFrame],
    figures_dir: str,
    tables_dir: str,
) -> None:
    """Phân tích 20 mẫu dự đoán sai (10 FP + 10 FN) và tính PSI phát hiện trôi dữ liệu (B9.2 + Bonus 6.5)."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    configure_plot_style()

    y_te = y[idx_test]
    pred_te = (best_test_scores >= best_val_threshold_5pct).astype(np.int64)
    fp_local = np.flatnonzero((y_te == 0) & (pred_te == 1))
    fn_local = np.flatnonzero((y_te == 1) & (pred_te == 0))

    fp_top = fp_local[np.argsort(-best_test_scores[fp_local])[:10]]
    fn_bot = fn_local[np.argsort(best_test_scores[fn_local])[:10]]

    df_te = X_feat_all_df.iloc[idx_test].reset_index(drop=True)
    med_miss = float(X_feat_all_df.iloc[idx_train]["missing_ratio"].median())
    q75_mean = float(X_feat_all_df.iloc[idx_train]["mean"].quantile(0.75))

    def _categorize(err_type: str, row: pd.Series) -> str:
        if err_type == "FP":
            if row["missing_ratio"] > 0.4:
                return "FP – Thiếu dữ liệu cao gây giống mẫu trộm"
            if row["zero_ratio"] > 0.4:
                return "FP – Nhiều ngày tiêu thụ 0 (nhà vắng/mùa vụ)"
            if row["mean"] > q75_mean * 1.5:
                return "FP – Hộ tiêu thụ lớn/đột biến hợp lệ"
            return "FP – Dao động bất thường giống trộm điện"
        else:
            if row["missing_ratio"] > max(0.3, med_miss * 2):
                return "FN – Dữ liệu thiếu che khuất hành vi"
            if row["acf_lag7"] > 0.35:
                return "FN – Trộm tinh vi vẫn giữ chu kỳ tuần"
            if row["zero_ratio"] < 0.05 and abs(row["trend_slope"]) < 0.05:
                return "FN – Đường tiêu thụ phẳng/trộm tỉ lệ cố định"
            return "FN – Hành vi giống khách hàng bình thường"

    err_rows = []
    for err_type, locs in [("FP", fp_top), ("FN", fn_bot)]:
        for rank_i, loc in enumerate(locs, 1):
            g_idx = int(idx_test[loc])
            r_feat = df_te.iloc[loc]
            err_rows.append(
                {
                    "Loai_loi": err_type,
                    "Thu_tu": rank_i,
                    "CONS_NO": str(ids[g_idx]),
                    "Nhan_that": int(y[g_idx]),
                    "Diem_mo_hinh": round(float(best_test_scores[loc]), 4),
                    "Nguong_5pct_Val": round(best_val_threshold_5pct, 4),
                    "mean_kWh": round(float(r_feat["mean"]), 3),
                    "zero_ratio": round(float(r_feat["zero_ratio"]), 3),
                    "missing_ratio": round(float(r_feat["missing_ratio"]), 3),
                    "acf_lag7": round(float(r_feat["acf_lag7"]), 3),
                    "half_ratio": round(float(r_feat["half_ratio"]), 3),
                    "Nhom_nguyen_nhan": _categorize(err_type, r_feat),
                }
            )
    err_df = pd.DataFrame(err_rows)
    err_path = os.path.join(tables_dir, "tbl_b9_2_error_analysis.csv")
    err_df.to_csv(err_path, index=False, encoding="utf-8-sig")

    # Vẽ 4 ca FP + 4 ca FN điển hình
    fig, axes = plt.subplots(2, 4, figsize=(14.6, 6.2), sharex=True)
    x_days = np.arange(X_clean_unnorm.shape[1])
    for j in range(4):
        if j < len(fp_top):
            loc = fp_top[j]
            gi = int(idx_test[loc])
            axes[0, j].plot(x_days, X_clean_unnorm[gi], color="#d95f02", linewidth=0.7)
            axes[0, j].set_title(f"FP #{j+1} (s={best_test_scores[loc]:.2f})\nmiss={df_te.iloc[loc]['missing_ratio']:.2f}, z={df_te.iloc[loc]['zero_ratio']:.2f}", fontsize=9, fontweight="bold")
        if j < len(fn_bot):
            loc = fn_bot[j]
            gi = int(idx_test[loc])
            axes[1, j].plot(x_days, X_clean_unnorm[gi], color="#2b7bba", linewidth=0.7)
            axes[1, j].set_title(f"FN #{j+1} (s={best_test_scores[loc]:.2f})\nmiss={df_te.iloc[loc]['missing_ratio']:.2f}, z={df_te.iloc[loc]['zero_ratio']:.2f}", fontsize=9, fontweight="bold")
        axes[0, j].grid(True, linestyle="--", alpha=0.25)
        axes[1, j].grid(True, linestyle="--", alpha=0.25)
        axes[1, j].set_xlabel("Ngày (0..T-1)")
    axes[0, 0].set_ylabel("kWh (FP)")
    axes[1, 0].set_ylabel("kWh (FN)")
    fig.suptitle(f"Hình 6.8 (B9.2): Minh họa 4 ca báo nhầm (FP) và 4 ca bỏ sót (FN) của {best_model_name}", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b9_2_error_cases.png"), bbox_inches="tight")
    plt.close(fig)

    # Bảng giám sát trôi dữ liệu PSI (Train vs Test vs 3 kịch bản can thiệp mô phỏng [10])
    df_tr = X_feat_all_df.iloc[idx_train]
    psi_rows = []
    for col in ALL_FEATURES:
        p_test = compute_psi(df_tr[col].to_numpy(), df_te[col].to_numpy(), bins=10)
        p_att1 = compute_psi(df_tr[col].to_numpy(), attacked_feats_store[1][col].to_numpy(), bins=10)
        p_att2 = compute_psi(df_tr[col].to_numpy(), attacked_feats_store[2][col].to_numpy(), bins=10)
        p_att3 = compute_psi(df_tr[col].to_numpy(), attacked_feats_store[3][col].to_numpy(), bins=10)
        status = "Ổn định" if p_test < 0.1 else ("Cảnh báo nhẹ" if p_test < 0.25 else "Trôi mạnh")
        psi_rows.append(
            {
                "Dac_trung": col,
                "PSI_Train_vs_Test": round(p_test, 5),
                "Trang_thai_Test": status,
                "PSI_vs_Attack1_Hang": round(p_att1, 4),
                "PSI_vs_Attack2_NN": round(p_att2, 4),
                "PSI_vs_Attack3_Doan0": round(p_att3, 4),
            }
        )
    psi_path = os.path.join(tables_dir, "tbl_bonus_psi_drift.csv")
    pd.DataFrame(psi_rows).to_csv(psi_path, index=False, encoding="utf-8-sig")
    print(f"  - [OK] Đã xuất {err_path} ({len(err_df)} ca lỗi), fig_b9_2_error_cases.png và {psi_path}")
