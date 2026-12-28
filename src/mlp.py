"""Module Mạng Neural nhiều lớp (MLP) & Lan truyền ngược tự cài đặt bằng NumPy thuần (B5).

Bao gồm:
- Forward dạng lô (ma trận), Backward theo δ^(l) (BP1–BP4), tầng ra sigmoid + BCE + L2 + Dropout.
- Hỗ trợ kích hoạt ẩn: ReLU, Tanh, Sigmoid; khởi tạo: zero, constant, xavier, he.
- Bộ tối ưu: mini-batch SGD, Momentum, Adam; dừng sớm theo tập Validation.
- Kiểm tra gradient sai phân hữu hạn <= 1e-6 trên 3 kiến trúc (có 2 tầng ẩn) (B5.2).
- Thực nghiệm kiến trúc, khởi tạo (đối xứng), kích hoạt (vanishing gradient) (B5.3).
- Thực nghiệm tối ưu & chính quy hóa (B5.4).
- So sánh đặc trưng tổng hợp (22d) vs chuỗi trung bình tuần (~147d) vs chuỗi ngày (1034d) (Đề 4).
- Đối chứng scikit-learn MLPClassifier (B5.5).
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
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

from src.data_prep import configure_plot_style
from src.features import _fast_map_at_k
from src.optim_linear import sigmoid


def _activate(z: np.ndarray, kind: str) -> np.ndarray:
    if kind == "relu":
        return np.maximum(0.0, z)
    if kind == "tanh":
        return np.tanh(z)
    if kind == "sigmoid":
        return sigmoid(z)
    raise ValueError(f"Hàm kích hoạt không hợp lệ: {kind}")


def _activate_deriv(z: np.ndarray, a: np.ndarray, kind: str) -> np.ndarray:
    if kind == "relu":
        return (z > 0.0).astype(np.float64)
    if kind == "tanh":
        return 1.0 - a ** 2
    if kind == "sigmoid":
        return a * (1.0 - a)
    raise ValueError(f"Hàm kích hoạt không hợp lệ: {kind}")


def _bce_loss_only(y_true: np.ndarray, z_out: np.ndarray) -> float:
    """BCE ổn định số học từ logit z_out."""
    return float(np.mean(np.maximum(z_out, 0.0) - z_out * y_true + np.log1p(np.exp(-np.abs(z_out)))))


class CustomMLP:
    """MLP phân lớp nhị phân (tầng ra sigmoid + BCE + L2 + inverted dropout) tự cài bằng NumPy thuần."""

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: tuple[int, ...] = (64, 32),
        activation: str = "relu",
        init: str = "he",
        constant_val: float = 0.1,
        l2: float = 1e-3,
        dropout: float = 0.0,
        optimizer: str = "adam",
        lr: float = 1e-3,
        beta: float = 0.9,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        batch_size: int = 256,
        epochs: int = 35,
        early_stopping: bool = True,
        patience: int = 7,
        seed: int = 2027,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_sizes = tuple(hidden_sizes)
        self.activation = activation
        self.init = init
        self.constant_val = constant_val
        self.l2 = l2
        self.dropout = dropout
        self.optimizer = optimizer
        self.lr = lr
        self.beta = beta
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.batch_size = batch_size
        self.epochs = epochs
        self.early_stopping = early_stopping
        self.patience = patience
        self.seed = seed

        self.weights: list[np.ndarray] = []  # W[l] shape (d_out, d_in) — khớp ký hiệu đề bài W^(1)
        self.biases: list[np.ndarray] = []   # b[l] shape (d_out,)
        self._init_params()

        self._cache: dict[str, Any] = {}
        self.train_loss_history_: list[float] = []
        self.val_loss_history_: list[float] = []
        self.val_auc_history_: list[float] = []
        self.grad_norms_by_layer_: list[np.ndarray] = []
        self.best_epoch_: int = 0
        self.best_val_loss_: float = float("inf")
        self.epochs_run_: int = 0

    def _init_params(self) -> None:
        rng = np.random.default_rng(self.seed)
        dims = [self.input_dim, *self.hidden_sizes, 1]
        self.weights = []
        self.biases = []
        for l in range(len(dims) - 1):
            d_in, d_out = dims[l], dims[l + 1]
            if self.init == "zero":
                W = np.zeros((d_out, d_in), dtype=np.float64)
                b = np.zeros(d_out, dtype=np.float64)
            elif self.init == "constant":
                W = np.full((d_out, d_in), self.constant_val, dtype=np.float64)
                b = np.zeros(d_out, dtype=np.float64)
            elif self.init == "xavier":
                scale = np.sqrt(2.0 / float(d_in + d_out))
                W = rng.normal(0.0, scale, size=(d_out, d_in)).astype(np.float64)
                b = np.zeros(d_out, dtype=np.float64)
            elif self.init == "he":
                scale = np.sqrt(2.0 / float(d_in)) if l < len(dims) - 2 else np.sqrt(1.0 / float(d_in))
                W = rng.normal(0.0, scale, size=(d_out, d_in)).astype(np.float64)
                b = np.zeros(d_out, dtype=np.float64)
            else:
                raise ValueError(f"Chiến lược khởi tạo không hợp lệ: {self.init}")
            self.weights.append(W)
            self.biases.append(b)

    def forward(
        self,
        X: np.ndarray,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Lan truyền thuận dạng lô (ma trận): Z^(l) = A^(l-1) W^(l)ᵀ + b^(l)."""
        A = np.asarray(X, dtype=np.float64)
        as_list: list[np.ndarray] = [A]
        zs_list: list[np.ndarray] = []
        masks_list: list[np.ndarray | None] = []
        n_layers = len(self.weights)

        for l in range(n_layers):
            Z = A @ self.weights[l].T + self.biases[l]
            zs_list.append(Z)
            if l < n_layers - 1:
                A = _activate(Z, self.activation)
                if training and self.dropout > 0.0:
                    if rng is None:
                        rng = np.random.default_rng(self.seed)
                    keep_p = 1.0 - self.dropout
                    mask = (rng.random(A.shape) < keep_p).astype(np.float64) / keep_p
                    A = A * mask
                    masks_list.append(mask)
                else:
                    masks_list.append(None)
            else:
                A = sigmoid(Z)
                masks_list.append(None)
            as_list.append(A)

        self._cache = {"A": as_list, "Z": zs_list, "masks": masks_list}
        return A[:, 0]

    def compute_loss(self, y_true: np.ndarray, z_out: np.ndarray | None = None) -> float:
        """Tổng BCE trung bình + (lambda/2) * Σ ||W^(l)||_F^2."""
        y64 = np.asarray(y_true, dtype=np.float64)
        if z_out is None:
            z_out = self._cache["Z"][-1][:, 0]
        bce = _bce_loss_only(y64, z_out)
        reg = 0.5 * self.l2 * sum(float(np.sum(W ** 2)) for W in self.weights)
        return float(bce + reg)

    def backward(self, y_true: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Lan truyền ngược sai số theo đúng phương trình BP1–BP4."""
        y64 = np.asarray(y_true, dtype=np.float64).reshape(-1, 1)
        n_batch = float(y64.shape[0])
        as_list = self._cache["A"]
        zs_list = self._cache["Z"]
        masks_list = self._cache["masks"]
        n_layers = len(self.weights)

        dW: list[np.ndarray] = [np.empty_like(W) for W in self.weights]
        db: list[np.ndarray] = [np.empty_like(b) for b in self.biases]

        # BP1 (tầng ra sigmoid + BCE): δ^(L) = (ŷ - y)
        delta = as_list[-1] - y64  # (B, 1)

        for l in range(n_layers - 1, -1, -1):
            # BP3 & BP4: đạo hàm theo b^(l) và W^(l) (+ chính quy L2)
            dW[l] = (delta.T @ as_list[l]) / n_batch + self.l2 * self.weights[l]
            db[l] = np.mean(delta, axis=0)
            if l > 0:
                # BP2: truyền ngược δ^(l) về tầng ẩn l-1
                d_prev = delta @ self.weights[l]
                if masks_list[l - 1] is not None:
                    d_prev = d_prev * masks_list[l - 1]
                deriv = _activate_deriv(zs_list[l - 1], as_list[l], self.activation)
                delta = d_prev * deriv

        return dW, db

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "CustomMLP":
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64)
        n_samples = X_tr.shape[0]
        rng = np.random.default_rng(self.seed)

        n_layers = len(self.weights)
        vW = [np.zeros_like(W) for W in self.weights]
        vb = [np.zeros_like(b) for b in self.biases]
        mW = [np.zeros_like(W) for W in self.weights]
        sW = [np.zeros_like(W) for W in self.weights]
        mb = [np.zeros_like(b) for b in self.biases]
        sb = [np.zeros_like(b) for b in self.biases]
        step = 0

        self.train_loss_history_ = []
        self.val_loss_history_ = []
        self.val_auc_history_ = []
        self.grad_norms_by_layer_ = []
        self.best_val_loss_ = float("inf")
        self.best_epoch_ = 0
        best_weights = [W.copy() for W in self.weights]
        best_biases = [b.copy() for b in self.biases]
        no_improve = 0

        for ep in range(1, self.epochs + 1):
            perm = rng.permutation(n_samples)
            ep_grad_norms = np.zeros(n_layers, dtype=np.float64)
            n_batches = 0

            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                idx = perm[start:end]
                self.forward(X_tr[idx], training=True, rng=rng)
                dW, db = self.backward(y_tr[idx])
                for l in range(n_layers):
                    ep_grad_norms[l] += float(np.linalg.norm(dW[l]))
                n_batches += 1
                step += 1

                for l in range(n_layers):
                    if self.optimizer == "sgd":
                        self.weights[l] -= self.lr * dW[l]
                        self.biases[l] -= self.lr * db[l]
                    elif self.optimizer == "momentum":
                        vW[l] = self.beta * vW[l] + dW[l]
                        vb[l] = self.beta * vb[l] + db[l]
                        self.weights[l] -= self.lr * vW[l]
                        self.biases[l] -= self.lr * vb[l]
                    elif self.optimizer == "adam":
                        mW[l] = self.beta1 * mW[l] + (1.0 - self.beta1) * dW[l]
                        sW[l] = self.beta2 * sW[l] + (1.0 - self.beta2) * (dW[l] ** 2)
                        mb[l] = self.beta1 * mb[l] + (1.0 - self.beta1) * db[l]
                        sb[l] = self.beta2 * sb[l] + (1.0 - self.beta2) * (db[l] ** 2)
                        mw_h = mW[l] / (1.0 - self.beta1 ** step)
                        sw_h = sW[l] / (1.0 - self.beta2 ** step)
                        mb_h = mb[l] / (1.0 - self.beta1 ** step)
                        sb_h = sb[l] / (1.0 - self.beta2 ** step)
                        self.weights[l] -= self.lr * mw_h / (np.sqrt(sw_h) + self.eps)
                        self.biases[l] -= self.lr * mb_h / (np.sqrt(sb_h) + self.eps)
                    else:
                        raise ValueError(f"Optimizer không hợp lệ: {self.optimizer}")

            self.grad_norms_by_layer_.append(ep_grad_norms / max(1, n_batches))

            # Đánh giá hàm mất mát cuối epoch (training=False, không dropout)
            self.forward(X_tr, training=False)
            tr_loss = self.compute_loss(y_tr)
            self.train_loss_history_.append(tr_loss)
            self.epochs_run_ = ep

            if X_val is not None and y_val is not None:
                p_va = self.forward(X_val, training=False)
                va_loss = self.compute_loss(y_val)
                self.val_loss_history_.append(va_loss)
                self.val_auc_history_.append(float(roc_auc_score(y_val, p_va)) if len(np.unique(y_val)) == 2 else 0.5)
                if va_loss < self.best_val_loss_ - 1e-6:
                    self.best_val_loss_ = va_loss
                    self.best_epoch_ = ep
                    best_weights = [W.copy() for W in self.weights]
                    best_biases = [b.copy() for b in self.biases]
                    no_improve = 0
                else:
                    no_improve += 1
                    if self.early_stopping and no_improve >= self.patience:
                        break

        if self.early_stopping and X_val is not None and y_val is not None:
            self.weights = best_weights
            self.biases = best_biases
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán xác suất thuộc lớp 1 (không dropout)."""
        return self.forward(X, training=False)

    def predict(self, X: np.ndarray, tau: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= tau).astype(np.int64)


def _check_single_mlp_grad(
    arch_name: str,
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    hidden_sizes: tuple[int, ...],
    activation: str,
    l2: float = 1e-2,
    eps: float = 1e-6,
    seed: int = 2027,
) -> list[dict[str, Any]]:
    """Kiểm tra gradient sai phân hữu hạn trung tâm cho từng ma trận trọng số & bias."""
    X64 = np.asarray(X_sub, dtype=np.float64)
    y64 = np.asarray(y_sub, dtype=np.float64)
    mlp = CustomMLP(
        input_dim=X64.shape[1],
        hidden_sizes=hidden_sizes,
        activation=activation,
        init="xavier",
        l2=l2,
        dropout=0.0,
        seed=seed,
    )
    mlp.forward(X64, training=False)
    # Với ReLU, đảm bảo không có mẫu nào nằm quá gần điểm không khả vi z = 0
    if activation == "relu":
        for l_idx in range(len(hidden_sizes)):
            z_abs_min = float(np.min(np.abs(mlp._cache["Z"][l_idx])))
            if z_abs_min < 1e-4:
                mlp.biases[l_idx] = mlp.biases[l_idx] + 0.05
        mlp.forward(X64, training=False)

    dW_ana, db_ana = mlp.backward(y64)
    rows = []
    for l in range(len(mlp.weights)):
        W = mlp.weights[l]
        gW_num = np.zeros_like(W)
        it = np.nditer(W, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            mi = it.multi_index
            orig = float(W[mi])
            W[mi] = orig + eps
            mlp.forward(X64, training=False)
            lp = mlp.compute_loss(y64)
            W[mi] = orig - eps
            mlp.forward(X64, training=False)
            lm = mlp.compute_loss(y64)
            W[mi] = orig
            gW_num[mi] = (lp - lm) / (2.0 * eps)
            it.iternext()
        rel_w = float(
            np.linalg.norm(dW_ana[l] - gW_num)
            / (np.linalg.norm(dW_ana[l]) + np.linalg.norm(gW_num) + 1e-12)
        )
        assert rel_w <= 1e-6, f"Grad check FAIL tại {arch_name} W{l+1}: rel_err={rel_w:.2e}"
        rows.append(
            {
                "Kien_truc": arch_name,
                "Kich_hoat": activation,
                "Tham_so": f"W({l+1})",
                "Shape": f"{W.shape[0]}x{W.shape[1]}",
                "Rel_Error": f"{rel_w:.2e}",
                "Nguong": "<= 1.00e-06",
                "Ket_qua": "PASS",
            }
        )

        b = mlp.biases[l]
        gb_num = np.zeros_like(b)
        for j in range(len(b)):
            orig = float(b[j])
            b[j] = orig + eps
            mlp.forward(X64, training=False)
            lp = mlp.compute_loss(y64)
            b[j] = orig - eps
            mlp.forward(X64, training=False)
            lm = mlp.compute_loss(y64)
            b[j] = orig
            gb_num[j] = (lp - lm) / (2.0 * eps)
        rel_b = float(
            np.linalg.norm(db_ana[l] - gb_num)
            / (np.linalg.norm(db_ana[l]) + np.linalg.norm(gb_num) + 1e-12)
        )
        assert rel_b <= 1e-6, f"Grad check FAIL tại {arch_name} b{l+1}: rel_err={rel_b:.2e}"
        rows.append(
            {
                "Kien_truc": arch_name,
                "Kich_hoat": activation,
                "Tham_so": f"b({l+1})",
                "Shape": f"{b.shape[0]}",
                "Rel_Error": f"{rel_b:.2e}",
                "Nguong": "<= 1.00e-06",
                "Ket_qua": "PASS",
            }
        )
    return rows


def run_mlp_grad_check(tables_dir: str, seed: int) -> pd.DataFrame:
    """Kiểm tra gradient sai phân hữu hạn trên 3 kiến trúc (có 2 kiến trúc 2 tầng ẩn) (B5.2)."""
    os.makedirs(tables_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    X_sub = rng.normal(0.0, 1.0, size=(10, 8)).astype(np.float64)
    y_sub = np.array([1, 0, 1, 0, 0, 1, 0, 0, 1, 0], dtype=np.float64)

    all_rows = []
    all_rows.extend(_check_single_mlp_grad("8-6-1", X_sub, y_sub, (6,), "sigmoid", l2=1e-2, seed=seed))
    all_rows.extend(_check_single_mlp_grad("8-6-4-1", X_sub, y_sub, (6, 4), "tanh", l2=1e-2, seed=seed + 1))
    all_rows.extend(_check_single_mlp_grad("8-6-4-1", X_sub, y_sub, (6, 4), "relu", l2=1e-2, seed=seed + 2))

    df = pd.DataFrame(all_rows)
    out_path = os.path.join(tables_dir, "tbl_b5_2_mlp_grad_check.csv")
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"  - [OK] B5.2 MLP gradient check PASS toàn bộ {len(df)} ma trận/véc-tơ -> {out_path}")
    return df


def _eval_val_mlp(model: CustomMLP, X_val: np.ndarray, y_val: np.ndarray) -> dict[str, float]:
    p = model.predict_proba(X_val)
    return {
        "val_loss": model.compute_loss(y_val),
        "val_auc": float(roc_auc_score(y_val, p)),
        "val_map100": _fast_map_at_k(y_val, p, 100),
        "val_map200": _fast_map_at_k(y_val, p, 200),
    }


def run_b5_experiments(
    X_feat_train: np.ndarray,
    X_feat_val: np.ndarray,
    X_week_train: np.ndarray,
    X_week_val: np.ndarray,
    X_day_train: np.ndarray,
    X_day_val: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    figures_dir: str,
    tables_dir: str,
    seed: int,
) -> dict[str, Any]:
    """Chạy đầy đủ B5.2, B5.3, B5.4, B5.5 và so sánh Tabular vs Weekly vs Daily của Đề 4."""
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    configure_plot_style()
    d_feat = X_feat_train.shape[1]

    # B5.2
    grad_df = run_mlp_grad_check(tables_dir, seed)

    # B5.3: Kiến trúc, Khởi tạo (đối xứng) & Hàm kích hoạt (gradient biến mất)
    print("[B5.3] Thí nghiệm kiến trúc, khởi tạo trọng số và hàm kích hoạt ẩn...")
    b53_rows = []
    # (a) 4 cấu hình độ rộng / độ sâu
    for arch in [(32,), (64, 32), (128, 64, 32), (64, 64, 32)]:
        m = CustomMLP(d_feat, hidden_sizes=arch, activation="relu", init="he", l2=1e-3, optimizer="adam", lr=1e-3, epochs=30, early_stopping=True, patience=6, seed=seed).fit(X_feat_train, y_train, X_feat_val, y_val)
        ev = _eval_val_mlp(m, X_feat_val, y_val)
        b53_rows.append({"Nhom": "Kien_truc", "Cau_hinh": str(arch), "Init": "he", "Activation": "relu", "Epochs": m.epochs_run_, "Symmetry_diff_W1": "-", "Grad_norm_L1": f"{m.grad_norms_by_layer_[0][0]:.3e}", "Grad_norm_Last": f"{m.grad_norms_by_layer_[0][-1]:.3e}", "Val_Loss": round(ev["val_loss"], 5), "Val_ROC_AUC": round(ev["val_auc"], 4), "Val_MAP@100": round(ev["val_map100"], 4), "Val_MAP@200": round(ev["val_map200"], 4)})

    # (b) Khởi tạo: zero, constant(0.1), xavier, he
    init_models: dict[str, CustomMLP] = {}
    for init_name in ["zero", "constant", "xavier", "he"]:
        m = CustomMLP(d_feat, hidden_sizes=(64, 32), activation="tanh" if init_name == "xavier" else "relu", init=init_name, constant_val=0.1, l2=1e-3, optimizer="adam", lr=1e-3, epochs=25, early_stopping=False, seed=seed).fit(X_feat_train, y_train, X_feat_val, y_val)
        init_models[init_name] = m
        # Đo tính đối xứng: độ lệch lớn nhất giữa các nơ-ron (các hàng của W1)
        W1 = m.weights[0]
        sym_diff = float(np.max(np.abs(W1 - W1[0:1, :])))
        ev = _eval_val_mlp(m, X_feat_val, y_val)
        b53_rows.append({"Nhom": "Khoi_tao", "Cau_hinh": "(64, 32)", "Init": init_name, "Activation": m.activation, "Epochs": m.epochs_run_, "Symmetry_diff_W1": f"{sym_diff:.2e}", "Grad_norm_L1": f"{m.grad_norms_by_layer_[0][0]:.3e}", "Grad_norm_Last": f"{m.grad_norms_by_layer_[0][-1]:.3e}", "Val_Loss": round(ev["val_loss"], 5), "Val_ROC_AUC": round(ev["val_auc"], 4), "Val_MAP@100": round(ev["val_map100"], 4), "Val_MAP@200": round(ev["val_map200"], 4)})

    # (c) Kích hoạt trên mạng sâu (64, 64, 32) để quan sát gradient biến mất với Sigmoid
    act_models: dict[str, CustomMLP] = {}
    for act in ["sigmoid", "tanh", "relu"]:
        init_k = "he" if act == "relu" else "xavier"
        m = CustomMLP(d_feat, hidden_sizes=(64, 64, 32), activation=act, init=init_k, l2=1e-3, optimizer="adam", lr=1e-3, epochs=25, early_stopping=False, seed=seed).fit(X_feat_train, y_train, X_feat_val, y_val)
        act_models[act] = m
        ev = _eval_val_mlp(m, X_feat_val, y_val)
        b53_rows.append({"Nhom": "Kich_hoat_mang_sau", "Cau_hinh": "(64, 64, 32)", "Init": init_k, "Activation": act, "Epochs": m.epochs_run_, "Symmetry_diff_W1": "-", "Grad_norm_L1": f"{m.grad_norms_by_layer_[0][0]:.3e}", "Grad_norm_Last": f"{m.grad_norms_by_layer_[0][-1]:.3e}", "Val_Loss": round(ev["val_loss"], 5), "Val_ROC_AUC": round(ev["val_auc"], 4), "Val_MAP@100": round(ev["val_map100"], 4), "Val_MAP@200": round(ev["val_map200"], 4)})

    pd.DataFrame(b53_rows).to_csv(os.path.join(tables_dir, "tbl_b5_3_mlp_arch_init_act.csv"), index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.7))
    for nm, col, ls in [("zero", "#7f7f7f", ":"), ("constant", "#d95f02", "--"), ("xavier", "#1f78b4", "-"), ("he", "#1b9e77", "-")]:
        axes[0].plot(range(1, len(init_models[nm].val_loss_history_) + 1), init_models[nm].val_loss_history_, label=nm, color=col, linestyle=ls, linewidth=2.0)
    axes[0].set_title("(a) Ảnh hưởng khởi tạo trọng số (đối xứng ở zero/constant)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss (BCE + L2)")
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    layers = ["Tầng 1 (W1)", "Tầng 2 (W2)", "Tầng 3 (W3)", "Tầng ra (W4)"]
    xl = np.arange(len(layers))
    w_b = 0.25
    for i, (act, col) in enumerate([("sigmoid", "#e31a1c"), ("tanh", "#1f78b4"), ("relu", "#1b9e77")]):
        gn = np.mean(np.array(act_models[act].grad_norms_by_layer_[:5]), axis=0)
        axes[1].bar(xl + (i - 1) * w_b, gn, width=w_b, color=col, edgecolor="#333333", label=act)
    axes[1].set_yscale("log")
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels(layers)
    axes[1].set_ylabel("Chuẩn gradient trung bình ||∂J/∂W⁽ˡ⁾||_F (log)")
    axes[1].set_title("(b) Gradient biến mất ở mạng 3 tầng ẩn (64-64-32)", fontweight="bold")
    axes[1].legend(frameon=True)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Hình 5.1: Thực nghiệm khởi tạo trọng số và hàm kích hoạt trên MLP tự cài đặt", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b5_3_init_activation_vanishing.png"), bbox_inches="tight")
    plt.close(fig)

    # B5.4: Bộ tối ưu (SGD mini-batch, Momentum, Adam) & Chính quy hóa (None, L2, EarlyStop, Dropout)
    print("[B5.4] Thí nghiệm bộ tối ưu và chính quy hóa trên tập Val...")
    b54_rows = []
    opt_models: dict[str, CustomMLP] = {}
    for opt_name, lr_v in [("sgd", 0.02), ("momentum", 0.01), ("adam", 0.002)]:
        m = CustomMLP(d_feat, hidden_sizes=(64, 32), activation="relu", init="he", l2=1e-3, optimizer=opt_name, lr=lr_v, epochs=30, early_stopping=False, seed=seed).fit(X_feat_train, y_train, X_feat_val, y_val)
        opt_models[f"{opt_name} (lr={lr_v})"] = m
        ev = _eval_val_mlp(m, X_feat_val, y_val)
        b54_rows.append({"Nhom": "Optimizer", "Cau_hinh": f"{opt_name} (lr={lr_v})", "L2": 1e-3, "Dropout": 0.0, "EarlyStop": False, "Best_Epoch": m.best_epoch_, "Epochs_Run": m.epochs_run_, "Train_Loss": round(m.train_loss_history_[-1], 5), "Val_Loss": round(ev["val_loss"], 5), "Val_ROC_AUC": round(ev["val_auc"], 4), "Val_MAP@100": round(ev["val_map100"], 4), "Val_MAP@200": round(ev["val_map200"], 4)})

    reg_configs = [
        ("No reg / No ES", 0.0, 0.0, False),
        ("L2=1e-4", 1e-4, 0.0, False),
        ("L2=1e-3", 1e-3, 0.0, False),
        ("L2=1e-2", 1e-2, 0.0, False),
        ("L2=1e-3 + EarlyStop", 1e-3, 0.0, True),
        ("L2=1e-3 + Dropout=0.2 + ES", 1e-3, 0.2, True),
    ]
    reg_models: dict[str, CustomMLP] = {}
    best_tab_mlp: CustomMLP | None = None
    best_tab_cfg = ""
    best_tab_score = -1.0

    for lbl, l2_v, dr_v, es_v in reg_configs:
        m = CustomMLP(d_feat, hidden_sizes=(64, 32), activation="relu", init="he", l2=l2_v, dropout=dr_v, optimizer="adam", lr=1e-3, epochs=45, early_stopping=es_v, patience=7, seed=seed).fit(X_feat_train, y_train, X_feat_val, y_val)
        reg_models[lbl] = m
        ev = _eval_val_mlp(m, X_feat_val, y_val)
        b54_rows.append({"Nhom": "Regularization", "Cau_hinh": lbl, "L2": l2_v, "Dropout": dr_v, "EarlyStop": es_v, "Best_Epoch": m.best_epoch_, "Epochs_Run": m.epochs_run_, "Train_Loss": round(m.train_loss_history_[-1], 5), "Val_Loss": round(ev["val_loss"], 5), "Val_ROC_AUC": round(ev["val_auc"], 4), "Val_MAP@100": round(ev["val_map100"], 4), "Val_MAP@200": round(ev["val_map200"], 4)})
        # Chọn cấu hình tốt nhất dựa trên Val ROC-AUC (phụ: không nhìn Test)
        if ev["val_auc"] > best_tab_score:
            best_tab_score = ev["val_auc"]
            best_tab_mlp = m
            best_tab_cfg = lbl

    pd.DataFrame(b54_rows).to_csv(os.path.join(tables_dir, "tbl_b5_4_mlp_opt_reg.csv"), index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    for (lbl, m), col in zip(opt_models.items(), ["#d95f02", "#1f78b4", "#1b9e77"]):
        axes[0].plot(range(1, len(m.val_loss_history_) + 1), m.val_loss_history_, color=col, linewidth=2.0, label=lbl)
    axes[0].set_title("(a) So sánh bộ tối ưu tự cài đặt (Validation Loss)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss (BCE + L2)")
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    for lbl, col in [("No reg / No ES", "#e31a1c"), ("L2=1e-3 + Dropout=0.2 + ES", "#1b9e77")]:
        m = reg_models[lbl]
        ep = range(1, len(m.train_loss_history_) + 1)
        axes[1].plot(ep, m.train_loss_history_, color=col, linestyle="-", linewidth=1.8, label=f"{lbl} (Train)")
        axes[1].plot(ep, m.val_loss_history_, color=col, linestyle="--", linewidth=1.8, label=f"{lbl} (Val)")
    axes[1].set_title("(b) Chẩn đoán quá khớp: không chính quy vs L2 + Dropout + ES", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss (BCE + L2)")
    axes[1].legend(frameon=True, fontsize=8.3)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Hình 5.2: Thực nghiệm bộ tối ưu và chính quy hóa trên MLP (64-32, ReLU, He)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b5_4_mlp_opt_reg_curves.png"), bbox_inches="tight")
    plt.close(fig)

    # So sánh riêng Đề 4 (B5): MLP trên Đặc trưng tổng hợp vs Chuỗi trung bình tuần vs Chuỗi ngày 1034d
    print("[B5 Đề 4] So sánh MLP trên đặc trưng tổng hợp vs chuỗi tuần vs chuỗi ngày (1.034 chiều)...")
    t0 = time.perf_counter()
    m_week = CustomMLP(X_week_train.shape[1], hidden_sizes=(64, 32), activation="relu", init="he", l2=1e-3, dropout=0.2, optimizer="adam", lr=1e-3, batch_size=256, epochs=30, early_stopping=True, patience=6, seed=seed).fit(X_week_train, y_train, X_week_val, y_val)
    dt_week = time.perf_counter() - t0

    t0 = time.perf_counter()
    m_day = CustomMLP(X_day_train.shape[1], hidden_sizes=(64, 32), activation="relu", init="he", l2=5e-3, dropout=0.25, optimizer="adam", lr=8e-4, batch_size=256, epochs=25, early_stopping=True, patience=5, seed=seed).fit(X_day_train, y_train, X_day_val, y_val)
    dt_day = time.perf_counter() - t0

    assert best_tab_mlp is not None
    ev_tab = _eval_val_mlp(best_tab_mlp, X_feat_val, y_val)
    ev_week = _eval_val_mlp(m_week, X_week_val, y_val)
    ev_day = _eval_val_mlp(m_day, X_day_val, y_val)

    seq_rows = [
        {"Dau_vao_MLP": f"Đặc trưng tổng hợp ({d_feat}d)", "Cau_hinh": f"(64, 32) {best_tab_cfg}", "Epochs_Run": best_tab_mlp.epochs_run_, "Best_Epoch": best_tab_mlp.best_epoch_, "So_tham_so": sum(W.size for W in best_tab_mlp.weights) + sum(b.size for b in best_tab_mlp.biases), "Val_ROC_AUC": round(ev_tab["val_auc"], 4), "Val_MAP@100": round(ev_tab["val_map100"], 4), "Val_MAP@200": round(ev_tab["val_map200"], 4), "Thoi_gian_giay": "-"},
        {"Dau_vao_MLP": f"Chuỗi TB theo tuần ({X_week_train.shape[1]}d)", "Cau_hinh": "(64, 32) L2=1e-3 + Drop=0.2 + ES", "Epochs_Run": m_week.epochs_run_, "Best_Epoch": m_week.best_epoch_, "So_tham_so": sum(W.size for W in m_week.weights) + sum(b.size for b in m_week.biases), "Val_ROC_AUC": round(ev_week["val_auc"], 4), "Val_MAP@100": round(ev_week["val_map100"], 4), "Val_MAP@200": round(ev_week["val_map200"], 4), "Thoi_gian_giay": round(dt_week, 2)},
        {"Dau_vao_MLP": f"Chuỗi ngày chuẩn hóa ({X_day_train.shape[1]}d)", "Cau_hinh": "(64, 32) L2=5e-3 + Drop=0.25 + ES", "Epochs_Run": m_day.epochs_run_, "Best_Epoch": m_day.best_epoch_, "So_tham_so": sum(W.size for W in m_day.weights) + sum(b.size for b in m_day.biases), "Val_ROC_AUC": round(ev_day["val_auc"], 4), "Val_MAP@100": round(ev_day["val_map100"], 4), "Val_MAP@200": round(ev_day["val_map200"], 4), "Thoi_gian_giay": round(dt_day, 2)},
    ]
    pd.DataFrame(seq_rows).to_csv(os.path.join(tables_dir, "tbl_b5_de4_tabular_vs_sequence.csv"), index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    for lbl, m, col in [
        (f"Đặc trưng tổng hợp ({d_feat}d)", best_tab_mlp, "#1b9e77"),
        (f"Chuỗi TB tuần ({X_week_train.shape[1]}d)", m_week, "#1f78b4"),
        (f"Chuỗi ngày ({X_day_train.shape[1]}d)", m_day, "#d95f02"),
    ]:
        axes[0].plot(range(1, len(m.val_auc_history_) + 1), m.val_auc_history_, label=lbl, color=col, linewidth=2.0)
    axes[0].set_title("(a) Đường cong Val ROC-AUC theo epoch", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation ROC-AUC")
    axes[0].legend(frameon=True, fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    cats = [f"Tổng hợp\n({d_feat}d)", f"TB tuần\n({X_week_train.shape[1]}d)", f"Chuỗi ngày\n({X_day_train.shape[1]}d)"]
    xc = np.arange(3)
    axes[1].bar(xc - 0.2, [ev_tab["val_auc"], ev_week["val_auc"], ev_day["val_auc"]], width=0.2, color="#2b7bba", label="ROC-AUC")
    axes[1].bar(xc, [ev_tab["val_map100"], ev_week["val_map100"], ev_day["val_map100"]], width=0.2, color="#1b9e77", label="MAP@100")
    axes[1].bar(xc + 0.2, [ev_tab["val_map200"], ev_week["val_map200"], ev_day["val_map200"]], width=0.2, color="#d95f02", label="MAP@200")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(cats)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("Giá trị chỉ số (Validation)")
    axes[1].set_title("(b) So sánh hiệu năng Val giữa 3 dạng đầu vào", fontweight="bold")
    axes[1].legend(frameon=True, fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Hình 5.3: So sánh MLP trên đặc trưng tổng hợp vs chuỗi tiêu thụ (Đề 4)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig_b5_de4_tabular_vs_seq.png"), bbox_inches="tight")
    plt.close(fig)

    # B5.5: Đối chứng scikit-learn MLPClassifier cùng kiến trúc & siêu tham số
    print("[B5.5] Đối chứng CustomMLP vs sklearn.neural_network.MLPClassifier...")
    t0 = time.perf_counter()
    sk_mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=45,
        early_stopping=False,
        random_state=seed,
    )
    sk_mlp.fit(X_feat_train, y_train)
    dt_sk = time.perf_counter() - t0
    p_sk = sk_mlp.predict_proba(X_feat_val)[:, 1]
    sk_auc = float(roc_auc_score(y_val, p_sk))
    sk_m100 = _fast_map_at_k(y_val, p_sk, 100)
    sk_m200 = _fast_map_at_k(y_val, p_sk, 200)

    # Chạy bản CustomMLP cùng không-early-stop/no-dropout để so công bằng
    m_cmp = CustomMLP(d_feat, hidden_sizes=(64, 32), activation="relu", init="he", l2=1e-3, dropout=0.0, optimizer="adam", lr=1e-3, batch_size=256, epochs=45, early_stopping=False, seed=seed)
    t0 = time.perf_counter()
    m_cmp.fit(X_feat_train, y_train, X_feat_val, y_val)
    dt_np = time.perf_counter() - t0
    ev_cmp = _eval_val_mlp(m_cmp, X_feat_val, y_val)

    b55_rows = [
        {"Mo_hinh": "CustomMLP (NumPy thuần)", "Kien_truc": "(64, 32), ReLU, Adam", "Alpha_L2": 1e-3, "Epochs": m_cmp.epochs_run_, "Val_ROC_AUC": round(ev_cmp["val_auc"], 4), "Val_MAP@100": round(ev_cmp["val_map100"], 4), "Val_MAP@200": round(ev_cmp["val_map200"], 4), "Thoi_gian_giay": round(dt_np, 2), "Ghi_chu": "Khởi tạo He, L2 chuẩn 0.5*λ*||W||²"},
        {"Mo_hinh": "sklearn MLPClassifier", "Kien_truc": "(64, 32), ReLU, Adam", "Alpha_L2": 1e-3, "Epochs": sk_mlp.n_iter_, "Val_ROC_AUC": round(sk_auc, 4), "Val_MAP@100": round(sk_m100, 4), "Val_MAP@200": round(sk_m200, 4), "Thoi_gian_giay": round(dt_sk, 2), "Ghi_chu": "Khởi tạo Glorot, điều kiện dừng tol=1e-4"},
        {"Mo_hinh": "Chênh lệch (|NumPy - sklearn|)", "Kien_truc": "-", "Alpha_L2": "-", "Epochs": "-", "Val_ROC_AUC": round(abs(ev_cmp["val_auc"] - sk_auc), 4), "Val_MAP@100": round(abs(ev_cmp["val_map100"] - sk_m100), 4), "Val_MAP@200": round(abs(ev_cmp["val_map200"] - sk_m200), 4), "Thoi_gian_giay": "-", "Ghi_chu": "Khác nhỏ do init/rng/tol"},
    ]
    pd.DataFrame(b55_rows).to_csv(os.path.join(tables_dir, "tbl_b5_5_mlp_vs_sklearn.csv"), index=False, encoding="utf-8-sig")

    print(
        f"  - [OK] Best Tabular MLP ({best_tab_cfg}): Val AUC={ev_tab['val_auc']:.4f}, MAP@100={ev_tab['val_map100']:.4f} | "
        f"Weekly Val AUC={ev_week['val_auc']:.4f} | Daily Val AUC={ev_day['val_auc']:.4f} | "
        f"sklearn ΔAUC={abs(ev_cmp['val_auc'] - sk_auc):.4f}"
    )
    return {
        "grad_df": grad_df,
        "best_tab_mlp": best_tab_mlp,
        "best_tab_cfg": best_tab_cfg,
        "mlp_weekly": m_week,
        "mlp_daily": m_day,
        "sklearn_mlp": sk_mlp,
    }
