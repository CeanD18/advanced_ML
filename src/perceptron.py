"""Module thuật toán học Perceptron (PLA) và Pocket tự cài đặt bằng NumPy thuần (B4).

Quy ước bắt buộc theo đề bài (B4.1):
- Nhãn y ∈ {-1, +1} (+1 = trộm điện, -1 = bình thường).
- Véc-tơ đặc trưng mở rộng x̃ = (x, 1).
- Khởi tạo w̃⁽⁰⁾ = 0.
- Mẫu có y * (w̃ᵀ x̃) ≤ 0 bị tính là phân loại sai (kể cả g = 0).
"""

from __future__ import annotations

import os
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.metrics import roc_auc_score

from src.data_prep import configure_plot_style
from src.features import _fast_map_at_k
from src.optim_linear import LogisticRegressionNumPy


def to_pm1(y: np.ndarray) -> np.ndarray:
    """Chuyển nhãn {0, 1} sang {-1, +1}."""
    return np.where(np.asarray(y) == 1, 1, -1).astype(np.int64)


def augment_bias(X: np.ndarray) -> np.ndarray:
    """Tạo véc-tơ mở rộng x̃ = (x, 1)."""
    X64 = np.asarray(X, dtype=np.float64)
    return np.hstack([X64, np.ones((X64.shape[0], 1), dtype=np.float64)])


def predict_pm1(X_aug: np.ndarray, w_aug: np.ndarray) -> np.ndarray:
    """Dự đoán nhãn {-1, +1}: g = w̃ᵀ x̃, nếu g >= 0 -> +1, ngược lại -1."""
    return np.where(X_aug @ w_aug >= 0.0, 1, -1).astype(np.int64)


def count_mistakes(X_aug: np.ndarray, y_pm: np.ndarray, w_aug: np.ndarray) -> int:
    """Đếm số mẫu vi phạm đúng quy ước y * g <= 0 (kể cả g = 0)."""
    return int(np.sum(y_pm * (X_aug @ w_aug) <= 0.0))


def perceptron_loss(X_aug: np.ndarray, y_pm: np.ndarray, w_aug: np.ndarray) -> float:
    """Hàm mất mát Perceptron: J_P = mean(max(0, -y * w̃ᵀ x̃))."""
    margins = y_pm * (X_aug @ w_aug)
    return float(np.mean(np.maximum(0.0, -margins)))


def pla_train(
    X: np.ndarray,
    y_pm: np.ndarray,
    epochs: int = 40,
    lr: float = 1.0,
    seed: int = 2043,
    shuffle: bool = True,
    return_step_trace: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Huấn luyện PLA chuẩn trên x̃ = (x, 1), w̃⁽⁰⁾ = 0, kiểm tra y * g <= 0."""
    X_aug = augment_bias(X)
    y_arr = np.asarray(y_pm, dtype=np.int64)
    n_samples, d_aug = X_aug.shape
    w_aug = np.zeros(d_aug, dtype=np.float64)
    rng = np.random.default_rng(seed)

    mistakes_hist: list[int] = []
    err_rate_hist: list[float] = []
    loss_hist: list[float] = []
    step_trace: list[dict[str, Any]] = []

    for ep in range(epochs):
        order = rng.permutation(n_samples) if shuffle else np.arange(n_samples)
        n_updates = 0
        for idx in order:
            x_i = X_aug[idx]
            y_i = int(y_arr[idx])
            g = float(np.dot(w_aug, x_i))
            margin = y_i * g
            updated = margin <= 0.0
            if updated:
                w_aug = w_aug + (lr * y_i) * x_i
                n_updates += 1
            if return_step_trace and ep == 0:
                step_trace.append(
                    {
                        "step": len(step_trace) + 1,
                        "sample_pos": int(idx),
                        "y": y_i,
                        "g": g,
                        "y_g": margin,
                        "updated": bool(updated),
                        "w_after": w_aug.copy(),
                    }
                )

        n_err = count_mistakes(X_aug, y_arr, w_aug)
        mistakes_hist.append(n_err)
        err_rate_hist.append(n_err / float(n_samples) * 100.0)
        loss_hist.append(perceptron_loss(X_aug, y_arr, w_aug))
        if n_err == 0:
            break

    history: dict[str, Any] = {
        "mistakes": mistakes_hist,
        "error_rate_pct": err_rate_hist,
        "perceptron_loss": loss_hist,
        "converged": mistakes_hist[-1] == 0,
        "epochs_run": len(mistakes_hist),
    }
    if return_step_trace:
        history["step_trace"] = step_trace
    return w_aug, history


def pocket_train(
    X: np.ndarray,
    y_pm: np.ndarray,
    epochs: int = 40,
    lr: float = 1.0,
    eval_every: int = 1000,
    seed: int = 2043,
    shuffle: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Huấn luyện Pocket Algorithm lưu giữ w̃ cho số lỗi ít nhất trên tập huấn luyện."""
    X_aug = augment_bias(X)
    y_arr = np.asarray(y_pm, dtype=np.int64)
    n_samples, d_aug = X_aug.shape
    w_aug = np.zeros(d_aug, dtype=np.float64)
    rng = np.random.default_rng(seed)

    best_w = w_aug.copy()
    best_mistakes = count_mistakes(X_aug, y_arr, best_w)

    best_mistakes_hist: list[int] = []
    best_err_rate_hist: list[float] = []
    cur_mistakes_hist: list[int] = []
    updates_since_eval = 0

    for _ep in range(epochs):
        order = rng.permutation(n_samples) if shuffle else np.arange(n_samples)
        for idx in order:
            x_i = X_aug[idx]
            y_i = int(y_arr[idx])
            if y_i * float(np.dot(w_aug, x_i)) <= 0.0:
                w_aug = w_aug + (lr * y_i) * x_i
                updates_since_eval += 1
                if updates_since_eval >= eval_every:
                    cur_err = count_mistakes(X_aug, y_arr, w_aug)
                    if cur_err < best_mistakes:
                        best_mistakes = cur_err
                        best_w = w_aug.copy()
                    updates_since_eval = 0

        cur_err_ep = count_mistakes(X_aug, y_arr, w_aug)
        if cur_err_ep < best_mistakes:
            best_mistakes = cur_err_ep
            best_w = w_aug.copy()
        updates_since_eval = 0

        best_mistakes_hist.append(best_mistakes)
        best_err_rate_hist.append(best_mistakes / float(n_samples) * 100.0)
        cur_mistakes_hist.append(cur_err_ep)
        if best_mistakes == 0:
            break

    return best_w, {
        "best_mistakes": best_mistakes_hist,
        "best_error_rate_pct": best_err_rate_hist,
        "current_mistakes": cur_mistakes_hist,
        "epochs_run": len(best_mistakes_hist),
    }


def check_linear_separability(
    X_train_scaled: np.ndarray,
    y_train_pm: np.ndarray,
    tables_dir: str,
    seed: int,
) -> dict[str, Any]:
    """Kiểm tra tính khả tách tuyến tính của tập Train bằng LP (Boyd & Vandenberghe [3, §8.6.1])
    với scipy.optimize.linprog (method='highs') và minh chứng PLA 100 epoch không hội tụ (B4.2).
    """
    os.makedirs(tables_dir, exist_ok=True)
    X_aug = augment_bias(X_train_scaled)
    n, d_aug = X_aug.shape

    print("[B4.2] Đang kiểm tra tính khả tách tuyến tính bằng quy hoạch tuyến tính (HiGHS)...")
    t0 = time.perf_counter()
    c = np.zeros(d_aug, dtype=np.float64)
    A_ub = -(y_train_pm[:, None].astype(np.float64) * X_aug)
    b_ub = -np.ones(n, dtype=np.float64)
    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
    dt_lp = time.perf_counter() - t0
    is_sep = bool(res.success and res.status == 0)

    # Bổ sung bằng chứng động: PLA 100 epoch
    t1 = time.perf_counter()
    _w_pla, hist_pla = pla_train(X_train_scaled, y_train_pm, epochs=100, lr=1.0, seed=seed)
    dt_pla = time.perf_counter() - t1
    min_m = int(np.min(hist_pla["mistakes"]))
    max_m = int(np.max(hist_pla["mistakes"]))
    end_m = int(hist_pla["mistakes"][-1])

    rows = [
        {
            "Phuong_phap": "LP khả thi (scipy.optimize.linprog highs)",
            "So_mau_Train": n,
            "So_chieu_mo_rong": d_aug,
            "Trang_thai_nghiem": f"status={res.status} ({res.message})",
            "Kha_tach_tuyen_tinh": "Có" if is_sep else "Không",
            "Chi_so_dinh_luong": f"LP infeasible" if res.status == 2 else f"status={res.status}",
            "Thoi_gian_giay": round(dt_lp, 3),
        },
        {
            "Phuong_phap": "Chạy thử PLA (100 epoch, w̃⁽⁰⁾=0)",
            "So_mau_Train": n,
            "So_chieu_mo_rong": d_aug,
            "Trang_thai_nghiem": "Hội tụ (0 lỗi)" if hist_pla["converged"] else "Không hội tụ sau 100 epoch",
            "Kha_tach_tuyen_tinh": "Có" if hist_pla["converged"] else "Không",
            "Chi_so_dinh_luong": f"min={min_m}, max={max_m}, cuối={end_m} lỗi",
            "Thoi_gian_giay": round(dt_pla, 3),
        },
    ]
    out_path = os.path.join(tables_dir, "tbl_b4_2_separability.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"  - [OK] B4.2 LP status={res.status}, khả tách={is_sep} ({dt_lp:.2f}s) | PLA 100ep: min={min_m}, cuối={end_m} lỗi")
    return {"lp_status": int(res.status), "lp_message": str(res.message), "is_separable": is_sep, "pla_100ep_hist": hist_pla}


def run_b4_experiments(
    X_train_raw: np.ndarray,
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_val_raw: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
    figures_dir: str,
    tables_dir: str,
    seed: int,
    n_seeds: int = 5,
    epochs: int = 35,
) -> dict[str, Any]:
    """Chạy B4.2 (LP khả tách), B4.3 (5 hạt giống + chuẩn hóa + bất biến eta)."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    configure_plot_style()

    y_tr_pm = to_pm1(y_train)
    y_va_pm = to_pm1(y_val)
    X_va_raw_aug = augment_bias(X_val_raw)
    X_va_sc_aug = augment_bias(X_val_scaled)

    # B4.2
    sep_info = check_linear_separability(X_train_scaled, y_tr_pm, tables_dir, seed)

    # B4.3: 5 hạt giống x (PLA, Pocket) x (Raw, Z-score)
    print(f"[B4.3] Chạy lặp {n_seeds} hạt giống ({epochs} epochs) cho PLA & Pocket (Raw vs Z-score)...")
    records: list[dict[str, Any]] = []
    hist_curves: dict[str, list[list[float]]] = {
        "pla_raw": [],
        "pocket_raw": [],
        "pla_sc": [],
        "pocket_sc": [],
    }
    best_models: dict[str, np.ndarray] = {}
    best_val_err: dict[str, int] = {"pla_raw": 10**9, "pocket_raw": 10**9, "pla_sc": 10**9, "pocket_sc": 10**9}

    for k in range(n_seeds):
        sd = seed + k
        for space_name, X_tr, X_va_aug, key_prefix in [
            ("Không chuẩn hóa (Raw)", X_train_raw, X_va_raw_aug, "raw"),
            ("Z-score", X_train_scaled, X_va_sc_aug, "sc"),
        ]:
            w_pla, h_pla = pla_train(X_tr, y_tr_pm, epochs=epochs, lr=1.0, seed=sd)
            w_pck, h_pck = pocket_train(X_tr, y_tr_pm, epochs=epochs, lr=1.0, eval_every=1000, seed=sd)

            hist_curves[f"pla_{key_prefix}"].append(h_pla["error_rate_pct"])
            hist_curves[f"pocket_{key_prefix}"].append(h_pck["best_error_rate_pct"])

            for algo, w_vec, tr_err_list in [
                ("PLA", w_pla, h_pla["mistakes"]),
                ("Pocket", w_pck, h_pck["best_mistakes"]),
            ]:
                va_scores = X_va_aug @ w_vec
                va_err = int(np.sum(y_va_pm * va_scores <= 0.0))
                va_err_pct = va_err / float(len(y_val)) * 100.0
                va_auc = float(roc_auc_score(y_val, va_scores))
                va_m100 = _fast_map_at_k(y_val, va_scores, 100)
                va_m200 = _fast_map_at_k(y_val, va_scores, 200)
                records.append(
                    {
                        "Chuan_hoa": space_name,
                        "Thuat_toan": algo,
                        "Seed": sd,
                        "Train_mistakes": int(tr_err_list[-1]),
                        "Train_err_pct": tr_err_list[-1] / float(len(y_train)) * 100.0,
                        "Val_err_pct": va_err_pct,
                        "Val_ROC_AUC": va_auc,
                        "Val_MAP@100": va_m100,
                        "Val_MAP@200": va_m200,
                    }
                )
                mkey = f"{algo.lower()}_{key_prefix}"
                if va_err < best_val_err[mkey]:
                    best_val_err[mkey] = va_err
                    best_models[mkey] = w_vec.copy()

    # Tóm tắt trung bình ± độ lệch chuẩn
    rec_df = pd.DataFrame(records)
    summary_rows = []
    for (sc_name, algo), grp in rec_df.groupby(["Chuan_hoa", "Thuat_toan"], sort=False):
        summary_rows.append(
            {
                "Chuan_hoa": sc_name,
                "Thuat_toan": algo,
                "So_hat_giong": len(grp),
                "Train_mistakes_TB±SD": f"{grp['Train_mistakes'].mean():.1f} ± {grp['Train_mistakes'].std(ddof=1):.1f}",
                "Train_err_pct_TB±SD": f"{grp['Train_err_pct'].mean():.2f} ± {grp['Train_err_pct'].std(ddof=1):.2f}",
                "Val_err_pct_TB±SD": f"{grp['Val_err_pct'].mean():.2f} ± {grp['Val_err_pct'].std(ddof=1):.2f}",
                "Val_ROC_AUC_TB±SD": f"{grp['Val_ROC_AUC'].mean():.4f} ± {grp['Val_ROC_AUC'].std(ddof=1):.4f}",
                "Val_MAP@100_TB±SD": f"{grp['Val_MAP@100'].mean():.4f} ± {grp['Val_MAP@100'].std(ddof=1):.4f}",
                "Val_MAP@200_TB±SD": f"{grp['Val_MAP@200'].mean():.4f} ± {grp['Val_MAP@200'].std(ddof=1):.4f}",
            }
        )
    out_5s = os.path.join(tables_dir, "tbl_b4_3_perceptron_5seeds.csv")
    pd.DataFrame(summary_rows).to_csv(out_5s, index=False, encoding="utf-8-sig")

    # Vẽ đường cong lỗi theo epoch (mean ± std qua 5 seeds)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), sharey=True)
    ep_x = np.arange(1, epochs + 1)
    for ax, key_p, title in [
        (axes[0], "raw", "(a) Chưa chuẩn hóa Z-score (Raw)"),
        (axes[1], "sc", "(b) Đã chuẩn hóa Z-score"),
    ]:
        pla_mat = np.array(hist_curves[f"pla_{key_p}"])
        pck_mat = np.array(hist_curves[f"pocket_{key_p}"])
        for mat, lbl, col in [
            (pla_mat, "PLA (TB ± SD, 5 seeds)", "#d95f02"),
            (pck_mat, "Pocket tốt nhất (TB ± SD, 5 seeds)", "#1b9e77"),
        ]:
            mu, sd = mat.mean(axis=0), mat.std(axis=0, ddof=1)
            ax.plot(ep_x, mu, color=col, linewidth=2.0, label=lbl)
            ax.fill_between(ep_x, mu - sd, mu + sd, color=col, alpha=0.18)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Số epoch")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=8.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Tỷ lệ lỗi trên tập Train (%)")
    fig.suptitle("Hình 4.4: Số lỗi theo epoch của PLA và Pocket (trung bình ± độ lệch chuẩn qua 5 hạt giống)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b4_3_pla_pocket_mistakes.png"), bbox_inches="tight")
    plt.close(fig)

    # Kiểm chứng tính bất biến theo tốc độ học η khi w̃⁽⁰⁾ = 0
    print("[B4.3] Kiểm chứng tính bất biến theo η khi w̃⁽⁰⁾ = 0...")
    etas = [0.01, 0.1, 1.0, 10.0]
    w_ref_pla, h_ref_pla = pla_train(X_train_scaled, y_tr_pm, epochs=10, lr=1.0, seed=seed)
    w_ref_pck, h_ref_pck = pocket_train(X_train_scaled, y_tr_pm, epochs=10, lr=1.0, eval_every=1000, seed=seed)
    pred_ref_pla = predict_pm1(X_va_sc_aug, w_ref_pla)
    pred_ref_pck = predict_pm1(X_va_sc_aug, w_ref_pck)

    inv_rows = []
    for eta in etas:
        w_e_pla, h_e_pla = pla_train(X_train_scaled, y_tr_pm, epochs=10, lr=eta, seed=seed)
        w_e_pck, h_e_pck = pocket_train(X_train_scaled, y_tr_pm, epochs=10, lr=eta, eval_every=1000, seed=seed)
        diff_pla = float(np.max(np.abs(w_e_pla / eta - w_ref_pla)) / (np.max(np.abs(w_ref_pla)) + 1e-12))
        diff_pck = float(np.max(np.abs(w_e_pck / eta - w_ref_pck)) / (np.max(np.abs(w_ref_pck)) + 1e-12))
        same_hist_pla = h_e_pla["mistakes"] == h_ref_pla["mistakes"]
        same_hist_pck = h_e_pck["best_mistakes"] == h_ref_pck["best_mistakes"]
        same_pred_pla = bool(np.array_equal(predict_pm1(X_va_sc_aug, w_e_pla), pred_ref_pla))
        same_pred_pck = bool(np.array_equal(predict_pm1(X_va_sc_aug, w_e_pck), pred_ref_pck))
        assert same_hist_pla and same_pred_pla and diff_pla < 1e-12, f"PLA không bất biến theo eta={eta}: diff={diff_pla}"
        assert same_hist_pck and same_pred_pck and diff_pck < 1e-12, f"Pocket không bất biến theo eta={eta}: diff={diff_pck}"
        inv_rows.append(
            {
                "Thuat_toan": "PLA",
                "Eta": eta,
                "Quỹ_đạo_lỗi_trùng_khớp": "Có" if same_hist_pla else "Không",
                "Dự_đoán_Val_trùng_khớp": "Có" if same_pred_pla else "Không",
                "Rel_diff_w_div_eta": f"{diff_pla:.2e}",
                "Train_mistakes_ep10": h_e_pla["mistakes"][-1],
            }
        )
        inv_rows.append(
            {
                "Thuat_toan": "Pocket",
                "Eta": eta,
                "Quỹ_đạo_lỗi_trùng_khớp": "Có" if same_hist_pck else "Không",
                "Dự_đoán_Val_trùng_khớp": "Có" if same_pred_pck else "Không",
                "Rel_diff_w_div_eta": f"{diff_pck:.2e}",
                "Train_mistakes_ep10": h_e_pck["best_mistakes"][-1],
            }
        )
    pd.DataFrame(inv_rows).to_csv(os.path.join(tables_dir, "tbl_b4_3_eta_invariance.csv"), index=False, encoding="utf-8-sig")
    print("  - [OK] B4.3 bất biến theo η đạt chuẩn (rel_diff < 1e-12, quỹ đạo & dự đoán Val trùng khớp 100%).")

    # Giữ lại mô hình seed đầu (để đối chiếu minh bạch với các mô hình khác trên Val/Test)
    w_pla_sc_final, _ = pla_train(X_train_scaled, y_tr_pm, epochs=epochs, lr=1.0, seed=seed)
    w_pck_sc_final, _ = pocket_train(X_train_scaled, y_tr_pm, epochs=epochs, lr=1.0, eval_every=1000, seed=seed)

    return {
        "sep_info": sep_info,
        "pla_scaled": w_pla_sc_final,
        "pocket_scaled": w_pck_sc_final,
        "best_models": best_models,
        "summary_5seeds": summary_rows,
    }


def plot_decision_boundaries_b4_4(
    X_train_2d: np.ndarray,
    y_train: np.ndarray,
    X_val_2d: np.ndarray,
    y_val: np.ndarray,
    feat_names_2d: tuple[str, str],
    model_val_rows: list[dict[str, Any]],
    mlp_2d_model: Any,
    figures_dir: str,
    tables_dir: str,
    seed: int,
) -> None:
    """So sánh vùng quyết định 2D của Pocket Perceptron, Logistic Regression và MLP (B4.4)."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    configure_plot_style()

    pd.DataFrame(model_val_rows).to_csv(
        os.path.join(tables_dir, "tbl_b4_4_model_comparison_val.csv"), index=False, encoding="utf-8-sig"
    )

    y_tr_pm = to_pm1(y_train)
    w_pck_2d, _ = pocket_train(X_train_2d, y_tr_pm, epochs=25, lr=1.0, eval_every=1000, seed=seed)
    lr_2d = LogisticRegressionNumPy(optimizer="nesterov", lr=0.2, beta=0.9, epochs=200, l2=1e-3, seed=seed).fit(X_train_2d, y_train)

    # Lưới 2D trong miền phân vị [1%, 99%] của Val để thấy rõ ranh giới quyết định
    x_min, x_max = np.quantile(X_val_2d[:, 0], [0.01, 0.99])
    y_min, y_max = np.quantile(X_val_2d[:, 1], [0.01, 0.99])
    pad_x = (x_max - x_min) * 0.12
    pad_y = (y_max - y_min) * 0.12
    xx, yy = np.meshgrid(
        np.linspace(x_min - pad_x, x_max + pad_x, 220),
        np.linspace(y_min - pad_y, y_max + pad_y, 220),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_aug = augment_bias(grid)

    z_pck = (grid_aug @ w_pck_2d >= 0.0).astype(np.float64).reshape(xx.shape)
    z_lr = lr_2d.predict_proba(grid).reshape(xx.shape)
    z_mlp = mlp_2d_model.predict_proba(grid).reshape(xx.shape)

    rng = np.random.default_rng(seed)
    neg_idx = np.flatnonzero(y_val == 0)
    pos_idx = np.flatnonzero(y_val == 1)
    neg_sub = rng.choice(neg_idx, size=min(600, len(neg_idx)), replace=False)
    pos_sub = rng.choice(pos_idx, size=min(400, len(pos_idx)), replace=False)

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.6), sharex=True, sharey=True)
    panels = [
        (axes[0], z_pck, [0.5], "(a) Pocket Perceptron (biên tuyến tính)"),
        (axes[1], z_lr, [0.5], "(b) Logistic Regression (xác suất BCE)"),
        (axes[2], z_mlp, [0.5], "(c) MLP 2 tầng ẩn (biên phi tuyến)"),
    ]
    for ax, zz, lvls, title in panels:
        ax.contourf(xx, yy, zz, levels=np.linspace(0, 1, 11) if zz.max() > zz.min() and len(np.unique(zz)) > 2 else [-0.1, 0.5, 1.1], cmap="RdBu_r", alpha=0.35)
        ax.contour(xx, yy, zz, levels=lvls, colors="#111111", linewidths=1.8)
        ax.scatter(X_val_2d[neg_sub, 0], X_val_2d[neg_sub, 1], s=10, c="#2b7bba", alpha=0.45, label="FLAG=0 (mẫu Val)")
        ax.scatter(X_val_2d[pos_sub, 0], X_val_2d[pos_sub, 1], s=14, c="#d95f02", alpha=0.75, marker="^", label="FLAG=1 (mẫu Val)")
        ax.set_xlim(x_min - pad_x, x_max + pad_x)
        ax.set_ylim(y_min - pad_y, y_max + pad_y)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(f"{feat_names_2d[0]} (Z-score)")
        ax.grid(True, linestyle="--", alpha=0.25)
    axes[0].set_ylabel(f"{feat_names_2d[1]} (Z-score)")
    axes[0].legend(loc="upper right", frameon=True, fontsize=8.0)
    fig.suptitle("Hình 4.5: So sánh vùng quyết định trên 2 đặc trưng Fisher cao nhất (Val)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b4_4_decision_boundaries.png"), bbox_inches="tight")
    plt.close(fig)
    print("  - [OK] Đã xuất tbl_b4_4_model_comparison_val.csv và fig_b4_4_decision_boundaries.png")
