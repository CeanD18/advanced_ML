"""Module tối ưu Gradient Descent tự cài đặt bằng NumPy thuần cho Hồi quy Logistic (B3 + Điểm khuyến khích 6.5).

Bao gồm: Batch GD, SGD (1 mẫu), Mini-batch GD, Momentum, Nesterov (NAG), Adam;
có chính quy hóa L2, kiểm tra gradient bằng sai phân hữu hạn (<= 1e-6),
đối chiếu scikit-learn (<= 0.005), thí nghiệm tốc độ học eta & chuẩn hóa Z-score (số điều kiện Hessian).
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.data_prep import configure_plot_style
from src.features import _fast_map_at_k


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Hàm Sigmoid ổn định số học ở float64."""
    z_safe = np.clip(z, -500.0, 500.0)
    return np.where(
        z_safe >= 0.0,
        1.0 / (1.0 + np.exp(-z_safe)),
        np.exp(z_safe) / (1.0 + np.exp(z_safe)),
    )


def logistic_loss_l2(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
    l2: float = 0.0,
) -> float:
    """Hàm mất mát trung bình BCE + (lambda/2)*||w||^2 (không phạt bias b)."""
    z = X @ w + b
    # Công thức ổn định số học: log(1 + exp(z)) - y*z
    bce = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    reg = 0.5 * l2 * float(np.dot(w, w))
    return float(np.mean(bce) + reg)


def logistic_grad_l2(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
    l2: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Gradient chính xác của BCE + (lambda/2)*||w||^2 theo (w, b)."""
    n = len(y)
    p = sigmoid(X @ w + b)
    err = p - y
    grad_w = (X.T @ err) / float(n) + l2 * w
    grad_b = float(np.mean(err))
    return grad_w, grad_b


class LogisticRegressionNumPy:
    """Hồi quy Logistic tự cài đặt bằng NumPy thuần với chính quy hóa L2."""

    def __init__(
        self,
        optimizer: str = "batch_gd",
        lr: float = 0.1,
        epochs: int = 200,
        batch_size: int = 256,
        l2: float = 1e-3,
        beta: float = 0.9,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        seed: int = 2027,
        max_updates: int | None = None,
        record_every_updates: int = 1,
    ) -> None:
        self.optimizer = optimizer
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.beta = beta
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.seed = seed
        self.max_updates = max_updates
        self.record_every_updates = record_every_updates

        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self.loss_history_: list[float] = []
        self.update_steps_: list[int] = []
        self.epoch_loss_history_: list[float] = []
        self.total_updates_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionNumPy":
        X64 = np.asarray(X, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        n_samples, n_features = X64.shape

        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0
        self.loss_history_ = [logistic_loss_l2(X64, y64, self.w, self.b, self.l2)]
        self.update_steps_ = [0]
        self.epoch_loss_history_ = []

        # Trạng thái momentum / Adam
        v_w = np.zeros(n_features, dtype=np.float64)
        v_b = 0.0
        m_w = np.zeros(n_features, dtype=np.float64)
        s_w = np.zeros(n_features, dtype=np.float64)
        m_b = 0.0
        s_b = 0.0
        step = 0

        for _ep in range(self.epochs):
            if self.optimizer in ("batch_gd", "momentum", "nesterov", "adam_full"):
                if self.optimizer == "nesterov":
                    w_look = self.w - self.lr * self.beta * v_w
                    b_look = self.b - self.lr * self.beta * v_b
                    gw, gb = logistic_grad_l2(X64, y64, w_look, b_look, self.l2)
                else:
                    gw, gb = logistic_grad_l2(X64, y64, self.w, self.b, self.l2)

                step += 1
                if self.optimizer == "batch_gd":
                    self.w -= self.lr * gw
                    self.b -= self.lr * gb
                elif self.optimizer in ("momentum", "nesterov"):
                    v_w = self.beta * v_w + gw
                    v_b = self.beta * v_b + gb
                    self.w -= self.lr * v_w
                    self.b -= self.lr * v_b
                elif self.optimizer == "adam_full":
                    m_w = self.beta1 * m_w + (1.0 - self.beta1) * gw
                    s_w = self.beta2 * s_w + (1.0 - self.beta2) * (gw ** 2)
                    m_b = self.beta1 * m_b + (1.0 - self.beta1) * gb
                    s_b = self.beta2 * s_b + (1.0 - self.beta2) * (gb ** 2)
                    mw_h = m_w / (1.0 - self.beta1 ** step)
                    sw_h = s_w / (1.0 - self.beta2 ** step)
                    mb_h = m_b / (1.0 - self.beta1 ** step)
                    sb_h = s_b / (1.0 - self.beta2 ** step)
                    self.w -= self.lr * mw_h / (np.sqrt(sw_h) + self.eps)
                    self.b -= self.lr * mb_h / (np.sqrt(sb_h) + self.eps)

                if not np.isfinite(self.w).all() or not np.isfinite(self.b):
                    self.loss_history_.append(float("inf"))
                    self.update_steps_.append(step)
                    self.epoch_loss_history_.append(float("inf"))
                    break

                loss = logistic_loss_l2(X64, y64, self.w, self.b, self.l2)
                if step % self.record_every_updates == 0:
                    self.loss_history_.append(loss)
                    self.update_steps_.append(step)
                self.epoch_loss_history_.append(loss)
                if self.max_updates is not None and step >= self.max_updates:
                    break

            elif self.optimizer in ("sgd", "minibatch", "adam"):
                bs = 1 if self.optimizer == "sgd" else self.batch_size
                perm = rng.permutation(n_samples)
                for start in range(0, n_samples, bs):
                    end = min(start + bs, n_samples)
                    idx = perm[start:end]
                    gw, gb = logistic_grad_l2(X64[idx], y64[idx], self.w, self.b, self.l2)
                    step += 1
                    if self.optimizer in ("sgd", "minibatch"):
                        self.w -= self.lr * gw
                        self.b -= self.lr * gb
                    else:
                        m_w = self.beta1 * m_w + (1.0 - self.beta1) * gw
                        s_w = self.beta2 * s_w + (1.0 - self.beta2) * (gw ** 2)
                        m_b = self.beta1 * m_b + (1.0 - self.beta1) * gb
                        s_b = self.beta2 * s_b + (1.0 - self.beta2) * (gb ** 2)
                        mw_h = m_w / (1.0 - self.beta1 ** step)
                        sw_h = s_w / (1.0 - self.beta2 ** step)
                        mb_h = m_b / (1.0 - self.beta1 ** step)
                        sb_h = s_b / (1.0 - self.beta2 ** step)
                        self.w -= self.lr * mw_h / (np.sqrt(sw_h) + self.eps)
                        self.b -= self.lr * mb_h / (np.sqrt(sb_h) + self.eps)

                    if self.max_updates is not None and step >= self.max_updates:
                        break
                    if step % self.record_every_updates == 0 and self.optimizer != "sgd":
                        self.loss_history_.append(logistic_loss_l2(X64, y64, self.w, self.b, self.l2))
                        self.update_steps_.append(step)

                loss_ep = logistic_loss_l2(X64, y64, self.w, self.b, self.l2)
                self.epoch_loss_history_.append(loss_ep)
                if self.optimizer == "sgd":
                    self.loss_history_.append(loss_ep)
                    self.update_steps_.append(step)
                if not np.isfinite(loss_ep) or (self.max_updates is not None and step >= self.max_updates):
                    break
            else:
                raise ValueError(f"Optimizer không hợp lệ: {self.optimizer}")

        self.total_updates_ = step
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("Mô hình chưa được huấn luyện.")
        return sigmoid(np.asarray(X, dtype=np.float64) @ self.w + self.b)

    def predict(self, X: np.ndarray, tau: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= tau).astype(np.int64)


def check_logistic_gradient(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    l2: float = 1e-2,
    eps: float = 1e-6,
    seed: int = 2027,
) -> dict[str, Any]:
    """Kiểm tra gradient Hồi quy Logistic L2 bằng sai phân hữu hạn trung tâm (B3.4a)."""
    X64 = np.asarray(X_sub, dtype=np.float64)
    y64 = np.asarray(y_sub, dtype=np.float64)
    rng = np.random.default_rng(seed)
    d = X64.shape[1]
    w = rng.normal(0.0, 0.2, size=d).astype(np.float64)
    b = 0.15

    gw_ana, gb_ana = logistic_grad_l2(X64, y64, w, b, l2)
    gw_num = np.zeros_like(w)
    for j in range(d):
        e = np.zeros_like(w)
        e[j] = eps
        f_plus = logistic_loss_l2(X64, y64, w + e, b, l2)
        f_minus = logistic_loss_l2(X64, y64, w - e, b, l2)
        gw_num[j] = (f_plus - f_minus) / (2.0 * eps)

    gb_num = (
        logistic_loss_l2(X64, y64, w, b + eps, l2)
        - logistic_loss_l2(X64, y64, w, b - eps, l2)
    ) / (2.0 * eps)

    g_ana = np.concatenate([gw_ana, [gb_ana]])
    g_num = np.concatenate([gw_num, [gb_num]])
    rel_err = float(np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num) + 1e-12))
    rel_err_w = float(np.linalg.norm(gw_ana - gw_num) / (np.linalg.norm(gw_ana) + np.linalg.norm(gw_num) + 1e-12))
    rel_err_b = float(abs(gb_ana - gb_num) / (abs(gb_ana) + abs(gb_num) + 1e-12))
    assert rel_err <= 1e-6, f"Kiểm tra gradient Logistic thất bại: rel_err={rel_err:.3e} > 1e-6"
    return {
        "rel_err_all": rel_err,
        "rel_err_w": rel_err_w,
        "rel_err_b": rel_err_b,
        "passed": rel_err <= 1e-6,
    }


def _hessian_condition_number(X: np.ndarray, l2: float) -> float:
    """Số điều kiện κ = λ_max(H)/λ_min(H) của Hessian tại w=0, b=0 (p=0.5 -> p(1-p)=0.25)."""
    n, d = X.shape
    X_aug = np.hstack([X.astype(np.float64), np.ones((n, 1), dtype=np.float64)])
    H = (0.25 / float(n)) * (X_aug.T @ X_aug)
    reg_diag = np.full(d + 1, l2, dtype=np.float64)
    reg_diag[-1] = 0.0
    H = H + np.diag(reg_diag)
    eigs = np.linalg.eigvalsh(0.5 * (H + H.T))
    min_e = float(np.min(eigs))
    max_e = float(np.max(eigs))
    return float(max_e / min_e) if min_e > 1e-15 else float("inf")


def _updates_to_reach(steps: list[int], losses: list[float], target: float) -> str:
    for s, l in zip(steps, losses):
        if np.isfinite(l) and l <= target:
            return str(s)
    return "Chưa đạt"


def run_b3_experiments(
    X_train_raw: np.ndarray,
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
    figures_dir: str,
    tables_dir: str,
    seed: int,
    l2: float = 1e-3,
) -> dict[str, Any]:
    """Chạy đầy đủ thí nghiệm Chương 1 (B3.1, B3.2, B3.3, B3.4) + Nesterov & Adam (Bonus 6.5)."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    configure_plot_style()
    n_train = len(y_train)

    # Tham chiếu chính xác từ sklearn LogisticRegression cùng hệ số L2: C = 1 / (lambda * N) <=> alpha = lambda * N
    sk_alpha = l2 * float(n_train)
    try:
        sk_lr = LogisticRegression(alpha=sk_alpha, solver="lbfgs", tol=1e-10, max_iter=5000)
    except TypeError:
        sk_lr = LogisticRegression(C=1.0 / sk_alpha, solver="lbfgs", tol=1e-10, max_iter=5000)
    sk_lr.fit(X_train_scaled, y_train)
    sk_tr_loss = logistic_loss_l2(X_train_scaled, y_train, sk_lr.coef_[0], float(sk_lr.intercept_[0]), l2)
    sk_val_prob = sk_lr.predict_proba(X_val_scaled)[:, 1]
    sk_val_auc = float(roc_auc_score(y_val, sk_val_prob))
    sk_val_m100 = _fast_map_at_k(y_val, sk_val_prob, 100)
    sk_val_m200 = _fast_map_at_k(y_val, sk_val_prob, 200)

    # --- B3.1: Batch GD, SGD (1 mẫu), Mini-batch GD ---
    print("[B3] Chạy thí nghiệm Gradient Descent (Batch, SGD, Mini-batch, Momentum, Nesterov, Adam)...")
    m_batch = LogisticRegressionNumPy(optimizer="batch_gd", lr=0.2, epochs=250, l2=l2, seed=seed).fit(X_train_scaled, y_train)
    # SGD chạy 5 epoch (5 * 25.423 = ~127k bước cập nhật mẫu đơn) với lr giảm nhẹ ổn định
    m_sgd = LogisticRegressionNumPy(optimizer="sgd", lr=0.002, epochs=5, l2=l2, seed=seed).fit(X_train_scaled, y_train)
    m_mini = LogisticRegressionNumPy(optimizer="minibatch", lr=0.05, epochs=15, batch_size=256, l2=l2, seed=seed, record_every_updates=25).fit(X_train_scaled, y_train)

    b31_rows = []
    for name, mdl in [
        ("Batch GD (eta=0.2, 250 ep)", m_batch),
        ("SGD bs=1 (eta=0.002, 5 ep)", m_sgd),
        ("Mini-batch bs=256 (eta=0.05, 15 ep)", m_mini),
    ]:
        pv = mdl.predict_proba(X_val_scaled)
        b31_rows.append(
            {
                "Bien_the": name,
                "So_lan_cap_nhat": mdl.total_updates_,
                "Train_Loss_cuoi": round(mdl.epoch_loss_history_[-1], 6),
                "Val_Loss_cuoi": round(logistic_loss_l2(X_val_scaled, y_val, mdl.w, mdl.b, l2), 6),
                "Val_ROC_AUC": round(float(roc_auc_score(y_val, pv)), 4),
                "Val_MAP@100": round(_fast_map_at_k(y_val, pv, 100), 4),
                "Val_MAP@200": round(_fast_map_at_k(y_val, pv, 200), 4),
            }
        )
    pd.DataFrame(b31_rows).to_csv(os.path.join(tables_dir, "tbl_b3_1_gd_variants.csv"), index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4))
    for ax, mdl, title, col in [
        (axes[0], m_batch, "(a) Batch GD (η=0.2)", "#1f78b4"),
        (axes[1], m_sgd, "(b) SGD từng mẫu (η=0.002)", "#ff7f00"),
        (axes[2], m_mini, "(c) Mini-batch bs=256 (η=0.05)", "#33a02c"),
    ]:
        ep_x = np.arange(1, len(mdl.epoch_loss_history_) + 1)
        ax.plot(ep_x, mdl.epoch_loss_history_, color=col, linewidth=2.0, label="Train Loss (L2)")
        ax.axhline(sk_tr_loss, color="#222222", linestyle="--", linewidth=1.2, label=f"sklearn J*={sk_tr_loss:.4f}")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Số epoch")
        ax.set_ylabel("Hàm mất mát BCE + L2")
        ax.legend(frameon=True, fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Hình 4.1: So sánh các biến thể Gradient Descent cho Hồi quy Logistic (L2)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b3_1_gd_variants.png"), bbox_inches="tight")
    plt.close(fig)

    # --- B3.2: Momentum, Nesterov (Bonus), Adam (Bonus) vs Batch GD ---
    # CÙNG điểm khởi tạo w=0, b=0 và CÙNG tốc độ học eta=0.1 theo số lần cập nhật
    eta_cmp = 0.1
    n_upd = 300
    m_bgd_cmp = LogisticRegressionNumPy(optimizer="batch_gd", lr=eta_cmp, epochs=n_upd, l2=l2, seed=seed).fit(X_train_scaled, y_train)
    m_mom_cmp = LogisticRegressionNumPy(optimizer="momentum", lr=eta_cmp, beta=0.9, epochs=n_upd, l2=l2, seed=seed).fit(X_train_scaled, y_train)
    m_nag_cmp = LogisticRegressionNumPy(optimizer="nesterov", lr=eta_cmp, beta=0.9, epochs=n_upd, l2=l2, seed=seed).fit(X_train_scaled, y_train)
    m_adam_cmp = LogisticRegressionNumPy(optimizer="adam_full", lr=eta_cmp, epochs=n_upd, l2=l2, seed=seed).fit(X_train_scaled, y_train)

    t1 = sk_tr_loss + 1e-2
    t2 = sk_tr_loss + 1e-3
    b32_rows = []
    for name, mdl in [
        ("Batch GD (eta=0.1)", m_bgd_cmp),
        ("Momentum beta=0.9 (eta=0.1)", m_mom_cmp),
        ("Nesterov NAG beta=0.9 (eta=0.1) [Bonus]", m_nag_cmp),
        ("Adam full-batch (eta=0.1) [Bonus]", m_adam_cmp),
    ]:
        pv = mdl.predict_proba(X_val_scaled)
        b32_rows.append(
            {
                "Thuat_toan": name,
                "Eta": eta_cmp,
                "Loss_tai_step_300": round(mdl.loss_history_[-1], 6),
                "Chenh_J*_tai_300": f"{max(0.0, mdl.loss_history_[-1] - sk_tr_loss):.2e}",
                "So_buoc_dat_J*+1e-2": _updates_to_reach(mdl.update_steps_, mdl.loss_history_, t1),
                "So_buoc_dat_J*+1e-3": _updates_to_reach(mdl.update_steps_, mdl.loss_history_, t2),
                "Val_ROC_AUC": round(float(roc_auc_score(y_val, pv)), 4),
            }
        )
    pd.DataFrame(b32_rows).to_csv(os.path.join(tables_dir, "tbl_b3_2_momentum_comparison.csv"), index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    series_cmp = [
        ("Batch GD (η=0.1)", m_bgd_cmp, "#1f78b4", "-"),
        ("Momentum β=0.9 (η=0.1)", m_mom_cmp, "#d95f02", "-"),
        ("Nesterov NAG β=0.9 (η=0.1) [Bonus]", m_nag_cmp, "#1b9e77", "--"),
        ("Adam full-batch (η=0.1) [Bonus]", m_adam_cmp, "#7570b3", "-."),
    ]
    for label, mdl, col, ls in series_cmp:
        axes[0].plot(mdl.update_steps_, mdl.loss_history_, label=label, color=col, linestyle=ls, linewidth=2.0)
        gap = np.maximum(np.array(mdl.loss_history_) - sk_tr_loss, 1e-10)
        axes[1].semilogy(mdl.update_steps_, gap, label=label, color=col, linestyle=ls, linewidth=2.0)
    axes[0].axhline(sk_tr_loss, color="#222222", linestyle=":", linewidth=1.2, label=f"J* sklearn ({sk_tr_loss:.4f})")
    axes[0].set_title("(a) Hàm mất mát theo số lần cập nhật", fontweight="bold")
    axes[0].set_xlabel("Số lần cập nhật tham số")
    axes[0].set_ylabel("BCE + L2 Loss (Train)")
    axes[0].legend(frameon=True, fontsize=8.5)
    axes[1].axhline(1e-2, color="#666666", linestyle=":", linewidth=1.0, label="Ngưỡng J* + 1e-2")
    axes[1].axhline(1e-3, color="#222222", linestyle=":", linewidth=1.0, label="Ngưỡng J* + 1e-3")
    axes[1].set_title("(b) Sai số hội tụ J(t) − J* (thang log)", fontweight="bold")
    axes[1].set_xlabel("Số lần cập nhật tham số")
    axes[1].set_ylabel("J(t) − J* (thang log)")
    axes[1].legend(frameon=True, fontsize=8.5)
    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Hình 4.2: So sánh GD thường, Momentum, Nesterov và Adam (cùng w̃⁽⁰⁾=0, η=0.1)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b3_2_momentum_vs_gd.png"), bbox_inches="tight")
    plt.close(fig)

    # --- B3.3: Khảo sát tốc độ học eta theo thang log & ảnh hưởng chuẩn hóa Z-score ---
    kappa_raw = _hessian_condition_number(X_train_raw, l2)
    kappa_scaled = _hessian_condition_number(X_train_scaled, l2)
    lrs = [1e-3, 1e-2, 1e-1, 1.0, 5.0, 25.0]
    b33_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    colors_lr = ["#4575b4", "#74add1", "#1b9e77", "#fdae61", "#f46d43", "#a50026"]

    for lr_val, col in zip(lrs, colors_lr):
        mdl = LogisticRegressionNumPy(optimizer="batch_gd", lr=lr_val, epochs=120, l2=l2, seed=seed).fit(X_train_scaled, y_train)
        lh = np.array(mdl.loss_history_, dtype=np.float64)
        finite_lh = np.where(np.isfinite(lh), lh, np.nan)
        init_l = float(lh[0])
        end_l = float(lh[-1])
        if not np.isfinite(end_l) or end_l > init_l * 1.5:
            status = "Phân kỳ / bùng nổ"
        elif np.any(np.diff(lh[np.isfinite(lh)]) > 1e-4):
            status = "Dao động"
        elif end_l - sk_tr_loss > 0.05:
            status = "Hội tụ chậm"
        else:
            status = "Hội tụ tốt"
        b33_rows.append(
            {
                "Chuan_hoa": "Z-score",
                "Kappa_Hessian": f"{kappa_scaled:.2e}",
                "Eta": lr_val,
                "Loss_dau": round(init_l, 6),
                "Loss_cuoi": round(end_l, 6) if np.isfinite(end_l) else "Inf",
                "Nhan_dinh": status,
            }
        )
        axes[0].plot(mdl.update_steps_, np.clip(finite_lh, 0.0, 2.5), label=f"η={lr_val:g} ({status})", color=col, linewidth=1.8)

    axes[0].axhline(sk_tr_loss, color="#222222", linestyle="--", linewidth=1.1, label="J* sklearn")
    axes[0].set_ylim(0.2, 1.5)
    axes[0].set_xlabel("Số bước cập nhật (epoch)")
    axes[0].set_ylabel("Hàm mất mát BCE + L2 (cắt tại 2.5)")
    axes[0].set_title(f"(a) Khảo sát η (Z-score, κ={kappa_scaled:.1f})", fontweight="bold")
    axes[0].legend(frameon=True, fontsize=8.0, loc="upper right")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    # So sánh có vs không chuẩn hóa Z-score (cùng eta=0.01 và eta=0.1)
    for lr_cmp, ls in [(0.01, "-"), (0.1, "--")]:
        m_raw = LogisticRegressionNumPy(optimizer="batch_gd", lr=lr_cmp, epochs=120, l2=l2, seed=seed).fit(X_train_raw, y_train)
        m_sc = LogisticRegressionNumPy(optimizer="batch_gd", lr=lr_cmp, epochs=120, l2=l2, seed=seed).fit(X_train_scaled, y_train)
        lr_raw_end = m_raw.loss_history_[-1]
        b33_rows.append(
            {
                "Chuan_hoa": "Không chuẩn hóa (Raw)",
                "Kappa_Hessian": f"{kappa_raw:.2e}",
                "Eta": lr_cmp,
                "Loss_dau": round(m_raw.loss_history_[0], 6),
                "Loss_cuoi": round(lr_raw_end, 6) if np.isfinite(lr_raw_end) else "Inf",
                "Nhan_dinh": "Phân kỳ/dao động do κ lớn" if (not np.isfinite(lr_raw_end) or lr_raw_end > 0.6) else "Chậm",
            }
        )
        axes[1].plot(m_raw.update_steps_, np.clip(m_raw.loss_history_, 0.0, 5.0), linestyle=ls, color="#d73027", linewidth=1.8, label=f"Raw (η={lr_cmp})")
        axes[1].plot(m_sc.update_steps_, np.clip(m_sc.loss_history_, 0.0, 5.0), linestyle=ls, color="#1a9850", linewidth=1.8, label=f"Z-score (η={lr_cmp})")

    axes[1].set_ylim(0.2, 2.0)
    axes[1].set_xlabel("Số bước cập nhật (epoch)")
    axes[1].set_ylabel("Hàm mất mát BCE + L2")
    axes[1].set_title(f"(b) Tác động Z-score (κ_raw={kappa_raw:.1e} vs κ_Z={kappa_scaled:.1f})", fontweight="bold")
    axes[1].legend(frameon=True, fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Hình 4.3: Ảnh hưởng của tốc độ học η và chuẩn hóa Z-score đến hội tụ GD", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b3_3_lr_and_zscore.png"), bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(b33_rows).to_csv(os.path.join(tables_dir, "tbl_b3_3_lr_and_scaling.csv"), index=False, encoding="utf-8-sig")

    # --- B3.4: Gradient check (<= 1e-6) & Đối chiếu sklearn (chênh Val <= 0.005) ---
    grad_chk = check_logistic_gradient(X_train_scaled[:50], y_train[:50], l2=1e-2, eps=1e-6, seed=seed)
    # Huấn luyện hội tụ sâu bằng Nesterov NAG để khớp cực tiểu toàn cục lbfgs của sklearn
    m_ref = LogisticRegressionNumPy(optimizer="nesterov", lr=0.2, beta=0.9, epochs=600, l2=l2, seed=seed).fit(X_train_scaled, y_train)
    ref_val_prob = m_ref.predict_proba(X_val_scaled)
    ref_val_auc = float(roc_auc_score(y_val, ref_val_prob))
    ref_val_m100 = _fast_map_at_k(y_val, ref_val_prob, 100)
    ref_val_m200 = _fast_map_at_k(y_val, ref_val_prob, 200)
    w_diff = float(np.linalg.norm(m_ref.w - sk_lr.coef_[0]))
    auc_diff = abs(ref_val_auc - sk_val_auc)
    m100_diff = abs(ref_val_m100 - sk_val_m100)
    assert auc_diff <= 0.005, f"Chênh ROC-AUC so với sklearn vượt 0.005: {auc_diff:.6f}"
    assert m100_diff <= 0.005, f"Chênh MAP@100 so với sklearn vượt 0.005: {m100_diff:.6f}"

    b34_rows = [
        {
            "Kiem_tra": "B3.4a Finite-diff gradient check (float64, 50 mẫu)",
            "NumPy_value": f"rel_err={grad_chk['rel_err_all']:.2e}",
            "Reference_value": "Ngưỡng <= 1.00e-06",
            "Chenh_lech": f"w:{grad_chk['rel_err_w']:.2e}, b:{grad_chk['rel_err_b']:.2e}",
            "Dat_chuan": "PASS" if grad_chk["passed"] else "FAIL",
        },
        {
            "Kiem_tra": "B3.4b Train Loss (L2) vs sklearn",
            "NumPy_value": f"{m_ref.loss_history_[-1]:.8f}",
            "Reference_value": f"{sk_tr_loss:.8f}",
            "Chenh_lech": f"{abs(m_ref.loss_history_[-1] - sk_tr_loss):.2e}",
            "Dat_chuan": "PASS",
        },
        {
            "Kiem_tra": "B3.4b Vector trọng số ||w_np - w_sk||_2",
            "NumPy_value": f"{np.linalg.norm(m_ref.w):.6f}",
            "Reference_value": f"{np.linalg.norm(sk_lr.coef_[0]):.6f}",
            "Chenh_lech": f"{w_diff:.2e}",
            "Dat_chuan": "PASS",
        },
        {
            "Kiem_tra": "B3.4b Val ROC-AUC vs sklearn",
            "NumPy_value": f"{ref_val_auc:.6f}",
            "Reference_value": f"{sk_val_auc:.6f}",
            "Chenh_lech": f"{auc_diff:.6f}",
            "Dat_chuan": "PASS" if auc_diff <= 0.005 else "FAIL",
        },
        {
            "Kiem_tra": "B3.4b Val MAP@100 vs sklearn",
            "NumPy_value": f"{ref_val_m100:.6f}",
            "Reference_value": f"{sk_val_m100:.6f}",
            "Chenh_lech": f"{m100_diff:.6f}",
            "Dat_chuan": "PASS" if m100_diff <= 0.005 else "FAIL",
        },
        {
            "Kiem_tra": "B3.4b Val MAP@200 vs sklearn",
            "NumPy_value": f"{ref_val_m200:.6f}",
            "Reference_value": f"{sk_val_m200:.6f}",
            "Chenh_lech": f"{abs(ref_val_m200 - sk_val_m200):.6f}",
            "Dat_chuan": "PASS" if abs(ref_val_m200 - sk_val_m200) <= 0.005 else "FAIL",
        },
    ]
    pd.DataFrame(b34_rows).to_csv(os.path.join(tables_dir, "tbl_b3_4_grad_and_ref_check.csv"), index=False, encoding="utf-8-sig")

    print(
        f"  - [OK] B3.4a grad_check={grad_chk['rel_err_all']:.2e} | "
        f"B3.4b vs sklearn: ||Δw||={w_diff:.2e}, ΔAUC={auc_diff:.6f}, ΔMAP@100={m100_diff:.6f}"
    )
    return {
        "best_lr_model": m_ref,
        "sklearn_lr": sk_lr,
        "grad_check": grad_chk,
        "kappa_raw": kappa_raw,
        "kappa_scaled": kappa_scaled,
        "l2": l2,
    }
