"""Module tự cài đặt bằng NumPy thuần: Logistic Regression (GD/SGD/Adam) và Perceptron (PLA/Pocket)."""

from __future__ import annotations

import os
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression


# =====================================================================
# PHẦN 1: LOGISTIC REGRESSION VỚI GRADIENT DESCENT (NUMPY THUẦN)
# =====================================================================

def sigmoid(z: np.ndarray) -> np.ndarray:
    """Hàm Sigmoid ổn định số học theo công thức chuẩn."""
    z_safe = np.clip(z, -500.0, 500.0)
    return np.where(
        z_safe >= 0.0,
        1.0 / (1.0 + np.exp(-z_safe)),
        np.exp(z_safe) / (1.0 + np.exp(z_safe)),
    )


def binary_cross_entropy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Tính hàm mất mát Binary Cross-Entropy (clip xác suất trong [1e-12, 1-1e-12])."""
    p = np.clip(y_prob, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


class LogisticRegressionGD:
    """Hồi quy Logistic tự cài đặt bằng NumPy hỗ trợ Batch GD, Mini-batch SGD và Adam."""

    def __init__(
        self,
        optimizer: str = "batch_gd",
        lr: float = 0.1,
        epochs: int = 200,
        batch_size: int = 256,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        seed: int = 42,
    ) -> None:
        self.optimizer = optimizer
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.seed = seed

        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self.loss_history_: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionGD":
        """Huấn luyện mô hình và lưu lịch sử Binary Cross-Entropy qua từng epoch."""
        rng = np.random.default_rng(self.seed)
        n_samples, n_features = X.shape
        y_float = y.astype(np.float64)

        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0
        self.loss_history_ = []

        # Trạng thái cho Adam
        m_w = np.zeros(n_features, dtype=np.float64)
        v_w = np.zeros(n_features, dtype=np.float64)
        m_b = 0.0
        v_b = 0.0
        t_step = 0

        for _ in range(self.epochs):
            if self.optimizer == "batch_gd":
                z = X @ self.w + self.b
                p = sigmoid(z)
                err = p - y_float
                grad_w = (1.0 / n_samples) * (X.T @ err)
                grad_b = float(np.mean(err))
                self.w -= self.lr * grad_w
                self.b -= self.lr * grad_b

            elif self.optimizer in ("minibatch_sgd", "adam"):
                perm = rng.permutation(n_samples)
                X_shuf = X[perm]
                y_shuf = y_float[perm]

                for start in range(0, n_samples, self.batch_size):
                    end = min(start + self.batch_size, n_samples)
                    Xb = X_shuf[start:end]
                    yb = y_shuf[start:end]
                    nb = len(yb)

                    pb = sigmoid(Xb @ self.w + self.b)
                    err_b = pb - yb
                    grad_w = (1.0 / nb) * (Xb.T @ err_b)
                    grad_b = float(np.mean(err_b))

                    if self.optimizer == "minibatch_sgd":
                        self.w -= self.lr * grad_w
                        self.b -= self.lr * grad_b
                    else:
                        t_step += 1
                        m_w = self.beta1 * m_w + (1.0 - self.beta1) * grad_w
                        v_w = self.beta2 * v_w + (1.0 - self.beta2) * (grad_w ** 2)
                        m_b = self.beta1 * m_b + (1.0 - self.beta1) * grad_b
                        v_b = self.beta2 * v_b + (1.0 - self.beta2) * (grad_b ** 2)

                        m_w_hat = m_w / (1.0 - self.beta1 ** t_step)
                        v_w_hat = v_w / (1.0 - self.beta2 ** t_step)
                        m_b_hat = m_b / (1.0 - self.beta1 ** t_step)
                        v_b_hat = v_b / (1.0 - self.beta2 ** t_step)

                        self.w -= self.lr * m_w_hat / (np.sqrt(v_w_hat) + self.eps)
                        self.b -= self.lr * m_b_hat / (np.sqrt(v_b_hat) + self.eps)
            else:
                raise ValueError(f"Optimizer không hợp lệ: {self.optimizer}")

            # Ghi lại mất mát trên toàn tập Train cuối mỗi epoch
            full_prob = self.predict_proba(X)
            self.loss_history_.append(binary_cross_entropy(y_float, full_prob))

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán xác suất thuộc lớp 1."""
        if self.w is None:
            raise RuntimeError("Mô hình chưa được huấn luyện.")
        return sigmoid(X @ self.w + self.b)

    def predict(self, X: np.ndarray, tau: float = 0.5) -> np.ndarray:
        """Phân lớp nhị phân theo ngưỡng quyết định tau."""
        return (self.predict_proba(X) >= tau).astype(np.int64)


def run_gd_experiments(
    data_dict: dict[str, Any], output_dir: str, seed: int = 42
) -> dict[str, Any]:
    """Chạy thử nghiệm 3 optimizer GD trên X_feat, đối chiếu sklearn LR và chạy trên X_raw."""
    os.makedirs(output_dir, exist_ok=True)
    X_tr = data_dict["X_feat_train_scaled"]
    y_tr = data_dict["y_train"]
    X_val = data_dict["X_feat_val_scaled"]
    y_val = data_dict["y_val"]

    configs = [
        ("Batch GD (eta=0.01)", dict(optimizer="batch_gd", lr=0.01, epochs=200, seed=seed)),
        ("Batch GD (eta=0.1)", dict(optimizer="batch_gd", lr=0.1, epochs=200, seed=seed)),
        (
            "Mini-batch SGD (bs=256, eta=0.01)",
            dict(optimizer="minibatch_sgd", lr=0.01, epochs=200, batch_size=256, seed=seed),
        ),
        (
            "Adam (bs=256, eta=0.01)",
            dict(optimizer="adam", lr=0.01, epochs=200, batch_size=256, seed=seed),
        ),
    ]

    gd_models: dict[str, LogisticRegressionGD] = {}
    print("\n[GD Logistic] Huấn luyện các optimizer trên X_feat (đã Z-score):")
    for label, params in configs:
        t0 = time.perf_counter()
        model = LogisticRegressionGD(**params).fit(X_tr, y_tr)
        dt = time.perf_counter() - t0
        tr_loss = model.loss_history_[-1]
        val_loss = binary_cross_entropy(y_val, model.predict_proba(X_val))
        gd_models[label] = model
        print(
            f"  - {label:34s} | Epoch cuối Train BCE={tr_loss:.6f} | Val BCE={val_loss:.6f} ({dt:.2f}s)"
        )

    # Đối chiếu sklearn LogisticRegression
    sk_lr = LogisticRegression(max_iter=2000, random_state=seed)
    sk_lr.fit(X_tr, y_tr)
    sk_tr_loss = binary_cross_entropy(y_tr, sk_lr.predict_proba(X_tr)[:, 1])
    sk_val_loss = binary_cross_entropy(y_val, sk_lr.predict_proba(X_val)[:, 1])
    print(
        f"  - {'sklearn LogisticRegression':34s} | Train BCE={sk_tr_loss:.6f} | Val BCE={sk_val_loss:.6f}"
    )

    # Chọn optimizer tốt nhất trên X_feat theo Val BCE thấp nhất (hoặc Train BCE)
    best_gd_name = min(
        gd_models.keys(),
        key=lambda k: binary_cross_entropy(y_val, gd_models[k].predict_proba(X_val)),
    )
    best_gd_feat = gd_models[best_gd_name]
    w_diff = float(np.linalg.norm(best_gd_feat.w - sk_lr.coef_[0]))
    print(f"  => Optimizer GD tốt nhất trên X_feat: {best_gd_name} (||w_gd - w_sklearn||_2 = {w_diff:.4f})")
    print("  - Đối chiếu trọng số học được (NumPy GD tốt nhất vs sklearn LogisticRegression):")
    for fname, wg, ws in zip(data_dict["feature_names"], best_gd_feat.w, sk_lr.coef_[0]):
        print(f"      {fname:22s}: w_gd = {wg:+.4f} | w_sklearn = {ws:+.4f}")
    print(f"      {'bias (b)':22s}: b_gd = {best_gd_feat.b:+.4f} | b_sklearn = {float(sk_lr.intercept_[0]):+.4f}")

    # Vẽ fig5_gd_loss_curves.png
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "axes.unicode_minus": False,
            "font.size": 11,
        }
    )
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    palette = ["#1f78b4", "#33a02c", "#ff7f00", "#e31a1c"]
    epochs_arr = np.arange(1, 201)

    for (label, model), color in zip(gd_models.items(), palette):
        ax.plot(epochs_arr, model.loss_history_, label=label, linewidth=2.0, color=color)

    ax.axhline(
        sk_tr_loss,
        color="#222222",
        linestyle="--",
        linewidth=1.5,
        label=f"sklearn LogisticRegression (Train BCE = {sk_tr_loss:.4f})",
    )
    ax.set_xlabel("Số epoch")
    ax.set_ylabel("Binary Cross-Entropy Loss (tập Train)")
    ax.set_title(
        "Đường cong hội tụ hàm mất mát BCE giữa các thuật toán tối ưu (X_feat Z-score)",
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig5_path = os.path.join(output_dir, "fig5_gd_loss_curves.png")
    fig.tight_layout()
    fig.savefig(fig5_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  - Đã xuất: {fig5_path}")

    # Huấn luyện GD Logistic (Adam) trên X_raw (1034 đặc trưng) để đối chiếu với X_feat
    t0 = time.perf_counter()
    gd_raw = LogisticRegressionGD(
        optimizer="adam", lr=0.002, epochs=40, batch_size=256, seed=seed
    ).fit(data_dict["X_raw_train_scaled"], y_tr)
    dt_raw = time.perf_counter() - t0
    raw_val_loss = binary_cross_entropy(
        y_val, gd_raw.predict_proba(data_dict["X_raw_val_scaled"])
    )
    print(
        f"  - GD Logistic Adam trên X_raw (40 epochs): Train BCE={gd_raw.loss_history_[-1]:.6f} "
        f"| Val BCE={raw_val_loss:.6f} ({dt_raw:.2f}s)"
    )

    return {
        "gd_models_feat": gd_models,
        "best_gd_feat_name": best_gd_name,
        "best_gd_feat": best_gd_feat,
        "sk_lr_feat": sk_lr,
        "gd_raw": gd_raw,
    }


# =====================================================================
# PHẦN 2: PERCEPTRON (PLA) & POCKET ALGORITHM (NUMPY THUẦN)
# =====================================================================

def to_pm1(y: np.ndarray) -> np.ndarray:
    """Chuyển nhãn {0, 1} sang {-1, +1}."""
    return np.where(y == 1, 1, -1).astype(np.int64)


def predict(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """Dự đoán nhãn {-1, +1} từ siêu phẳng tuyến tính w^T x + b."""
    return np.where(X @ w + b >= 0.0, 1, -1).astype(np.int64)


def zero_one_loss(y_true_pm: np.ndarray, y_pred_pm: np.ndarray) -> float:
    """Tính tỷ lệ lỗi 0-1 (fraction of misclassified samples)."""
    return float(np.mean(y_true_pm != y_pred_pm))


def perceptron_loss(X: np.ndarray, y_true_pm: np.ndarray, w: np.ndarray, b: float) -> float:
    """Tính hàm mất mát Perceptron: mean(max(0, -y * (w^T x + b)))."""
    margins = y_true_pm * (X @ w + b)
    return float(np.mean(np.maximum(0.0, -margins)))


def perceptron_train(
    X: np.ndarray,
    y_pm: np.ndarray,
    epochs: int = 50,
    lr: float = 1.0,
    seed: int = 42,
) -> tuple[np.ndarray, float, dict[str, list[float]]]:
    """Huấn luyện Perceptron Learning Algorithm (PLA) chuẩn theo từng epoch."""
    rng = np.random.default_rng(seed)
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0

    mistakes_hist: list[int] = []
    error_rate_hist: list[float] = []
    loss_hist: list[float] = []

    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        for idx in perm:
            x_i = X[idx]
            y_i = y_pm[idx]
            if y_i * (float(np.dot(w, x_i)) + b) <= 0.0:
                w += lr * y_i * x_i
                b += lr * y_i

        y_pred = predict(X, w, b)
        err_rate = zero_one_loss(y_pm, y_pred)
        n_err = int(round(err_rate * n_samples))
        mistakes_hist.append(n_err)
        error_rate_hist.append(err_rate * 100.0)
        loss_hist.append(perceptron_loss(X, y_pm, w, b))

    history = {
        "mistakes": mistakes_hist,
        "error_rate_pct": error_rate_hist,
        "perceptron_loss": loss_hist,
    }
    return w, b, history


def pocket_train(
    X: np.ndarray,
    y_pm: np.ndarray,
    epochs: int = 50,
    lr: float = 1.0,
    eval_every: int = 500,
    seed: int = 42,
) -> tuple[np.ndarray, float, dict[str, list[float]]]:
    """
    Huấn luyện Pocket Algorithm.
    Tối ưu tốc độ: chỉ đánh giá lỗi toàn tập và cập nhật 'túi' mỗi `eval_every` bước cập nhật
    (mặc định 500) và tại cuối mỗi epoch.
    """
    rng = np.random.default_rng(seed)
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0

    best_w = w.copy()
    best_b = b
    best_mistakes = int(np.sum(predict(X, best_w, best_b) != y_pm))

    best_mistakes_hist: list[int] = []
    best_error_rate_hist: list[float] = []
    current_mistakes_hist: list[int] = []

    updates_since_eval = 0

    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        for idx in perm:
            x_i = X[idx]
            y_i = y_pm[idx]
            if y_i * (float(np.dot(w, x_i)) + b) <= 0.0:
                w += lr * y_i * x_i
                b += lr * y_i
                updates_since_eval += 1

                if updates_since_eval >= eval_every:
                    cur_err = int(np.sum(predict(X, w, b) != y_pm))
                    if cur_err < best_mistakes:
                        best_mistakes = cur_err
                        best_w = w.copy()
                        best_b = b
                    updates_since_eval = 0

        # Đánh giá lại cuối mỗi epoch để chắc chắn không bỏ sót trạng thái tốt
        cur_err_epoch = int(round(zero_one_loss(y_pm, predict(X, w, b)) * n_samples))
        if cur_err_epoch < best_mistakes:
            best_mistakes = cur_err_epoch
            best_w = w.copy()
            best_b = b
        updates_since_eval = 0

        best_mistakes_hist.append(best_mistakes)
        best_error_rate_hist.append(best_mistakes / n_samples * 100.0)
        current_mistakes_hist.append(cur_err_epoch)

    history = {
        "best_mistakes": best_mistakes_hist,
        "best_error_rate_pct": best_error_rate_hist,
        "current_mistakes": current_mistakes_hist,
    }
    return best_w, best_b, history


def run_perceptron_experiments(
    data_dict: dict[str, Any], output_dir: str, seed: int = 42, epochs: int = 50
) -> dict[str, Any]:
    """So sánh PLA vs Pocket trên X_feat chưa Z-score và đã Z-score, vẽ fig6."""
    os.makedirs(output_dir, exist_ok=True)
    y_tr_pm = to_pm1(data_dict["y_train"])
    X_raw_feat = data_dict["X_feat_train_raw"]
    X_scaled_feat = data_dict["X_feat_train_scaled"]
    n_tr = len(y_tr_pm)

    print(f"\n[Perceptron] So sánh PLA vs Pocket ({epochs} epochs, N_train={n_tr:,}):")

    t0 = time.perf_counter()
    w_pla_raw, b_pla_raw, hist_pla_raw = perceptron_train(
        X_raw_feat, y_tr_pm, epochs=epochs, lr=1.0, seed=seed
    )
    w_pock_raw, b_pock_raw, hist_pock_raw = pocket_train(
        X_raw_feat, y_tr_pm, epochs=epochs, lr=1.0, eval_every=500, seed=seed
    )
    dt_raw = time.perf_counter() - t0

    t0 = time.perf_counter()
    w_pla_sc, b_pla_sc, hist_pla_sc = perceptron_train(
        X_scaled_feat, y_tr_pm, epochs=epochs, lr=1.0, seed=seed
    )
    w_pock_sc, b_pock_sc, hist_pock_sc = pocket_train(
        X_scaled_feat, y_tr_pm, epochs=epochs, lr=1.0, eval_every=500, seed=seed
    )
    dt_sc = time.perf_counter() - t0

    print(
        f"  - Chưa Z-score ({dt_raw:.2f}s): "
        f"PLA lỗi cuối = {hist_pla_raw['mistakes'][-1]:,} ({hist_pla_raw['error_rate_pct'][-1]:.2f}%) | "
        f"Pocket tốt nhất = {hist_pock_raw['best_mistakes'][-1]:,} ({hist_pock_raw['best_error_rate_pct'][-1]:.2f}%)"
    )
    print(
        f"  - Đã Z-score   ({dt_sc:.2f}s): "
        f"PLA lỗi cuối = {hist_pla_sc['mistakes'][-1]:,} ({hist_pla_sc['error_rate_pct'][-1]:.2f}%) | "
        f"Pocket tốt nhất = {hist_pock_sc['best_mistakes'][-1]:,} ({hist_pock_sc['best_error_rate_pct'][-1]:.2f}%)"
    )

    # Vẽ fig6_pla_vs_pocket.png
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "axes.unicode_minus": False,
            "font.size": 11,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), sharey=True)
    ep_arr = np.arange(1, epochs + 1)

    panels = [
        (
            axes[0],
            hist_pla_raw["error_rate_pct"],
            hist_pock_raw["best_error_rate_pct"],
            "Chưa chuẩn hóa Z-score (X_feat gốc)",
        ),
        (
            axes[1],
            hist_pla_sc["error_rate_pct"],
            hist_pock_sc["best_error_rate_pct"],
            "Đã chuẩn hóa Z-score (X_feat scaled)",
        ),
    ]

    for ax, pla_err, pock_err, subtitle in panels:
        ax.plot(ep_arr, pla_err, label="PLA (chuẩn)", color="#d95f02", linewidth=1.8, alpha=0.85)
        ax.plot(
            ep_arr,
            pock_err,
            label="Pocket Algorithm (tốt nhất)",
            color="#1b9e77",
            linewidth=2.4,
        )
        ax.set_title(subtitle, fontweight="bold")
        ax.set_xlabel("Số epoch")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", frameon=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Tỷ lệ lỗi phân loại trên tập Train (%)")
    fig.suptitle(
        "So sánh tỷ lệ lỗi (%) theo epoch giữa PLA thường và Pocket Algorithm",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig6_path = os.path.join(output_dir, "fig6_pla_vs_pocket.png")
    fig.tight_layout()
    fig.savefig(fig6_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  - Đã xuất: {fig6_path}")

    return {
        "pla_scaled": (w_pla_sc, b_pla_sc),
        "pocket_scaled": (w_pock_sc, b_pock_sc),
        "pla_raw": (w_pla_raw, b_pla_raw),
        "pocket_raw": (w_pock_raw, b_pock_raw),
        "hist_pla_raw": hist_pla_raw,
        "hist_pock_raw": hist_pock_raw,
        "hist_pla_sc": hist_pla_sc,
        "hist_pock_sc": hist_pock_sc,
    }
