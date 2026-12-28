"""Module tính toán đối chiếu Phụ lục A – Tính tay (B7.1, B7.2, B7.3).

Chọn mẫu bắt buộc đúng đoạn mã quy định ở trang 8 đề bài với SEED = 2026 + G:
    rng = np.random.default_rng(SEED)
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train != 1)
    p = rng.choice(pos_idx, 3, replace=False)
    n = rng.choice(neg_idx, 3, replace=False)
    idx = [p[0], n[0], p[1], n[1], p[2], n[2]]
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from src.features import CustomLDA, CustomPCA
from src.mlp import CustomMLP
from src.optim_linear import LogisticRegressionNumPy, logistic_grad_l2, logistic_loss_l2, sigmoid
from src.perceptron import augment_bias, pla_train, to_pm1


def _r4(val: Any) -> Any:
    if isinstance(val, (float, np.floating)):
        return round(float(val), 4)
    if isinstance(val, np.ndarray):
        return [round(float(v), 4) for v in val.ravel()] if val.ndim == 1 else [[round(float(x), 4) for x in row] for row in val]
    return val


def run_hand_calc_b7(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    top2_idx: tuple[int, int],
    seed: int,
    tables_dir: str,
) -> dict[str, Any]:
    """Chạy toàn bộ B7.1, B7.2 (kèm sai phân hữu hạn) và B7.3 (PCA & LDA), xuất txt + json."""
    os.makedirs(tables_dir, exist_ok=True)
    f1, f2 = top2_idx
    f_names = [feature_names[f1], feature_names[f2]]

    # Đúng đoạn mã chọn 6 mẫu quy định trong PDF trang 8
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train != 1)
    p = rng.choice(pos_idx, 3, replace=False)
    n = rng.choice(neg_idx, 3, replace=False)
    idx = [int(p[0]), int(n[0]), int(p[1]), int(n[1]), int(p[2]), int(n[2])]

    X6 = X_train_scaled[idx][:, [f1, f2]].astype(np.float64)
    y6 = y_train[idx].astype(np.int64)
    y6_pm = to_pm1(y6)
    X6_aug = augment_bias(X6)

    lines: list[str] = []
    lines.append("=" * 78)
    lines.append(f"PHỤ LỤC A – KẾT QUẢ ĐỐI CHIẾU TÍNH TAY (ĐỀ 4 – SGCC, SEED = {seed})")
    lines.append("=" * 78)
    lines.append(f"Hai đặc trưng Fisher lớn nhất (Z-score Train): {f_names[0]}, {f_names[1]}")
    lines.append(f"Chỉ số 6 mẫu trong tập Train (thứ tự +, -, +, -, +, -): {idx}")
    lines.append("\nBảng 6 mẫu:")
    lines.append(f"{'STT':>3} | {'pos_in_train':>12} | {f_names[0]:>16} | {f_names[1]:>16} | {'y {0,1}':>7} | {'y {±1}':>6}")
    for i in range(6):
        lines.append(f"{i+1:>3} | {idx[i]:>12} | {X6[i,0]:>16.4f} | {X6[i,1]:>16.4f} | {y6[i]:>7} | {y6_pm[i]:>+6}")

    # =========================================================================
    # B7.1 (a): 1 bước Batch GD hồi quy logistic trên 6 mẫu (w̃⁽⁰⁾=0, η=0.1, l2=0)
    # =========================================================================
    w0 = np.zeros(2, dtype=np.float64)
    b0 = 0.0
    eta_lr = 0.1
    y_hat0 = sigmoid(X6 @ w0 + b0)
    J0 = logistic_loss_l2(X6, y6.astype(np.float64), w0, b0, l2=0.0)
    gw, gb = logistic_grad_l2(X6, y6.astype(np.float64), w0, b0, l2=0.0)
    w1 = w0 - eta_lr * gw
    b1 = b0 - eta_lr * gb
    J1 = logistic_loss_l2(X6, y6.astype(np.float64), w1, b1, l2=0.0)

    # Đối chiếu chéo với LogisticRegressionNumPy
    lr_chk = LogisticRegressionNumPy(optimizer="batch_gd", lr=eta_lr, epochs=1, l2=0.0, seed=seed).fit(X6, y6)
    diff_b71a = float(max(np.max(np.abs(lr_chk.w - w1)), abs(lr_chk.b - b1)))
    assert diff_b71a < 1e-12, f"B7.1a lệch LogisticRegressionNumPy: {diff_b71a}"

    lines.append("\n" + "-" * 78)
    lines.append("B7.1 (a) Một bước Batch GD hồi quy logistic (w̃⁽⁰⁾=0, η=0.1, BCE không chính quy)")
    lines.append("-" * 78)
    lines.append(f"  ŷ⁽⁰⁾ = {np.round(y_hat0, 4).tolist()}")
    lines.append(f"  J(w̃⁽⁰⁾) = {J0:.4f} (ln 2 = {np.log(2):.4f})")
    lines.append(f"  ∇J = [∂J/∂w1, ∂J/∂w2, ∂J/∂b] = [{gw[0]:.4f}, {gw[1]:.4f}, {gb:.4f}]")
    lines.append(f"  w̃⁽¹⁾ = [{w1[0]:.4f}, {w1[1]:.4f}, {b1:.4f}]")
    lines.append(f"  J(w̃⁽¹⁾) = {J1:.4f} (giảm ΔJ = {J0 - J1:.4f})")
    lines.append(f"  [Đối chiếu LogisticRegressionNumPy] max_diff = {diff_b71a:.2e} (< 1e-4 PASS)")

    # =========================================================================
    # B7.1 (b): 1 epoch PLA trên 6 mẫu đúng thứ tự quy định (w̃⁽⁰⁾=0, η=1.0)
    # =========================================================================
    w_pla, h_pla = pla_train(X6, y6_pm, epochs=1, lr=1.0, seed=seed, shuffle=False, return_step_trace=True)
    trace = h_pla["step_trace"]
    lines.append("\n" + "-" * 78)
    lines.append("B7.1 (b) Một epoch PLA trên 6 mẫu (thứ tự +, -, +, -, +, -, w̃⁽⁰⁾=0, η=1)")
    lines.append("-" * 78)
    for st in trace:
        wa = np.round(st["w_after"], 4).tolist()
        lines.append(
            f"  Bước {st['step']}: y={st['y']:+d}, g={st['g']:.4f}, y·g={st['y_g']:.4f}, "
            f"cập nhật={'CÓ' if st['updated'] else 'KHÔNG'}, w̃={wa}"
        )
    lines.append(f"  Số lỗi cuối epoch 1 trên 6 mẫu: {h_pla['mistakes'][-1]}/6")

    # =========================================================================
    # B7.2: 1 bước forward/backward mạng 2–2–1 (sigmoid/BCE) trên mẫu thứ 1
    # =========================================================================
    x1 = X6[0:1]  # (1, 2)
    y1 = np.array([y6[0]], dtype=np.float64)
    W1_init = np.array([[0.2, -0.3], [0.4, 0.1]], dtype=np.float64)
    b1_init = np.array([0.0, 0.0], dtype=np.float64)
    W2_init = np.array([[0.5, -0.6]], dtype=np.float64)
    b2_init = np.array([0.0], dtype=np.float64)
    eta_mlp = 0.5

    # Tính tay trực tiếp từng bước
    z1_h = (W1_init @ x1[0]) + b1_init
    a1_h = sigmoid(z1_h)
    z2_h = float((W2_init @ a1_h)[0] + b2_init[0])
    yhat_h = float(sigmoid(np.array([z2_h]))[0])
    J_before = float(max(z2_h, 0.0) - z2_h * y1[0] + np.log1p(np.exp(-abs(z2_h))))
    delta2_h = yhat_h - float(y1[0])
    dW2_h = delta2_h * a1_h[None, :]
    db2_h = np.array([delta2_h], dtype=np.float64)
    delta1_h = (W2_init[0] * delta2_h) * a1_h * (1.0 - a1_h)
    dW1_h = np.outer(delta1_h, x1[0])
    db1_h = delta1_h.copy()

    W1_new = W1_init - eta_mlp * dW1_h
    b1_new = b1_init - eta_mlp * db1_h
    W2_new = W2_init - eta_mlp * dW2_h
    b2_new = b2_init - eta_mlp * db2_h

    z1_n = (W1_new @ x1[0]) + b1_new
    a1_n = sigmoid(z1_n)
    z2_n = float((W2_new @ a1_n)[0] + b2_new[0])
    J_after = float(max(z2_n, 0.0) - z2_n * y1[0] + np.log1p(np.exp(-abs(z2_n))))

    # Đối chiếu chéo với CustomMLP
    mlp_chk = CustomMLP(input_dim=2, hidden_sizes=(2,), activation="sigmoid", init="zero", l2=0.0, dropout=0.0, seed=seed)
    mlp_chk.weights = [W1_init.copy(), W2_init.copy()]
    mlp_chk.biases = [b1_init.copy(), b2_init.copy()]
    mlp_chk.forward(x1, training=False)
    dW_c, db_c = mlp_chk.backward(y1)
    diff_b72 = float(
        max(
            np.max(np.abs(dW_c[0] - dW1_h)),
            np.max(np.abs(dW_c[1] - dW2_h)),
            np.max(np.abs(db_c[0] - db1_h)),
            np.max(np.abs(db_c[1] - db2_h)),
        )
    )
    assert diff_b72 < 1e-12, f"B7.2 lệch CustomMLP: {diff_b72}"

    # Kiểm chứng đạo hàm bằng sai phân hữu hạn (eps = 1e-6) cho w^(2)_1 và W^(1)_{1,1}
    eps = 1e-6
    def _loss_with(W1_m: np.ndarray, b1_m: np.ndarray, W2_m: np.ndarray, b2_m: np.ndarray) -> float:
        a1m = sigmoid(W1_m @ x1[0] + b1_m)
        z2m = float((W2_m @ a1m)[0] + b2_m[0])
        return float(max(z2m, 0.0) - z2m * y1[0] + np.log1p(np.exp(-abs(z2m))))

    E_w2 = np.array([[eps, 0.0]])
    fd_w2_1 = (_loss_with(W1_init, b1_init, W2_init + E_w2, b2_init) - _loss_with(W1_init, b1_init, W2_init - E_w2, b2_init)) / (2.0 * eps)
    E_w1 = np.array([[eps, 0.0], [0.0, 0.0]])
    fd_w1_11 = (_loss_with(W1_init + E_w1, b1_init, W2_init, b2_init) - _loss_with(W1_init - E_w1, b1_init, W2_init, b2_init)) / (2.0 * eps)
    err_fd_w2 = float(abs(fd_w2_1 - dW2_h[0, 0]) / (abs(fd_w2_1) + abs(dW2_h[0, 0]) + 1e-12))
    err_fd_w1 = float(abs(fd_w1_11 - dW1_h[0, 0]) / (abs(fd_w1_11) + abs(dW1_h[0, 0]) + 1e-12))
    assert err_fd_w2 <= 1e-6 and err_fd_w1 <= 1e-6

    lines.append("\n" + "-" * 78)
    lines.append("B7.2 Một bước forward/backward mạng 2–2–1 (sigmoid, BCE, η=0.5) trên mẫu #1")
    lines.append("-" * 78)
    lines.append(f"  Mẫu #1: x = {np.round(x1[0], 4).tolist()}, y = {int(y1[0])}")
    lines.append(f"  z⁽¹⁾ = {np.round(z1_h, 4).tolist()} | a⁽¹⁾ = {np.round(a1_h, 4).tolist()}")
    lines.append(f"  z⁽²⁾ = {z2_h:.4f} | ŷ = {yhat_h:.4f} | J_trước = {J_before:.4f}")
    lines.append(f"  δ⁽²⁾ = {delta2_h:.4f} | δ⁽¹⁾ = {np.round(delta1_h, 4).tolist()}")
    lines.append(f"  ∂J/∂w⁽²⁾ = {np.round(dW2_h[0], 4).tolist()} | ∂J/∂b⁽²⁾ = {db2_h[0]:.4f}")
    lines.append(f"  ∂J/∂W⁽¹⁾ = {np.round(dW1_h, 4).tolist()} | ∂J/∂b⁽¹⁾ = {np.round(db1_h, 4).tolist()}")
    lines.append(f"  W⁽¹⁾_mới = {np.round(W1_new, 4).tolist()} | b⁽¹⁾_mới = {np.round(b1_new, 4).tolist()}")
    lines.append(f"  w⁽²⁾_mới = {np.round(W2_new[0], 4).tolist()} | b⁽²⁾_mới = {b2_new[0]:.4f}")
    lines.append(f"  J_sau = {J_after:.4f} (giảm ΔJ = {J_before - J_after:.4f})")
    lines.append(f"  [Sai phân hữu hạn ε=1e-6] ∂J/∂w⁽²⁾₁: ana={dW2_h[0,0]:.6f}, fd={fd_w2_1:.6f} (rel={err_fd_w2:.2e})")
    lines.append(f"  [Sai phân hữu hạn ε=1e-6] ∂J/∂W⁽¹⁾₁₁: ana={dW1_h[0,0]:.6f}, fd={fd_w1_11:.6f} (rel={err_fd_w1:.2e})")
    lines.append(f"  [Đối chiếu CustomMLP] max_diff = {diff_b72:.2e} (< 1e-4 PASS)")

    # =========================================================================
    # B7.3: PCA & LDA hai lớp trên 6 mẫu × 2 đặc trưng
    # =========================================================================
    pca6 = CustomPCA().fit(X6)
    mu6 = pca6.mean_
    cov6 = ((X6 - mu6).T @ (X6 - mu6)) / 5.0
    proj_first_pca = pca6.transform(X6[0:1])[0]

    lda6 = CustomLDA(reg=1e-3).fit(X6, y6)
    proj_all_lda = lda6.transform(X6)

    lines.append("\n" + "-" * 78)
    lines.append("B7.3 PCA (chia n−1=5) và LDA hai lớp trên 6 mẫu × 2 đặc trưng")
    lines.append("-" * 78)
    lines.append("  [PCA]")
    lines.append(f"    μ = {np.round(mu6, 4).tolist()}")
    lines.append(f"    Σ (n−1=5) = {np.round(cov6, 4).tolist()}")
    lines.append(f"    Trị riêng λ = {np.round(pca6.eigenvalues_, 4).tolist()}")
    lines.append(f"    Véc-tơ riêng đơn vị v1 = {np.round(pca6.components_[0], 4).tolist()}, v2 = {np.round(pca6.components_[1], 4).tolist()}")
    lines.append(f"    Tỷ lệ phương sai giải thích = {np.round(pca6.explained_variance_ratio_, 4).tolist()}")
    lines.append(f"    Tọa độ chiếu của mẫu #1 = {np.round(proj_first_pca, 4).tolist()}")
    lines.append("  [LDA hai lớp]")
    lines.append(f"    m_+ = {np.round(lda6.m_pos_, 4).tolist()} | m_- = {np.round(lda6.m_neg_, 4).tolist()}")
    lines.append(f"    S_W (gốc) = {np.round(lda6.sw_, 4).tolist()} | regularized (cộng 1e-3·I) = {lda6.regularized_}")
    lines.append(f"    w (||w||=1) = {np.round(lda6.w_, 4).tolist()}")
    lines.append(f"    Giá trị chiếu z = wᵀx (6 mẫu) = {np.round(proj_all_lda, 4).tolist()}")

    txt_path = os.path.join(tables_dir, "hand_calc_appendix_A.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    result_json = {
        "seed": seed,
        "features": f_names,
        "sample_indices_train": idx,
        "X6_rounded": _r4(X6),
        "y6_01": y6.tolist(),
        "y6_pm1": y6_pm.tolist(),
        "B7_1a": {
            "y_hat0": _r4(y_hat0),
            "J0": _r4(J0),
            "grad_w": _r4(gw),
            "grad_b": _r4(gb),
            "w1": _r4(w1),
            "b1": _r4(b1),
            "J1": _r4(J1),
            "cross_check_max_diff": diff_b71a,
        },
        "B7_1b": {
            "steps": [
                {"step": s["step"], "y": s["y"], "g": _r4(s["g"]), "y_g": _r4(s["y_g"]), "updated": s["updated"], "w_after": _r4(s["w_after"])}
                for s in trace
            ],
            "mistakes_end_epoch1": int(h_pla["mistakes"][-1]),
        },
        "B7_2": {
            "z1": _r4(z1_h),
            "a1": _r4(a1_h),
            "z2": _r4(z2_h),
            "y_hat": _r4(yhat_h),
            "J_before": _r4(J_before),
            "delta2": _r4(delta2_h),
            "delta1": _r4(delta1_h),
            "dW2": _r4(dW2_h),
            "db2": _r4(db2_h),
            "dW1": _r4(dW1_h),
            "db1": _r4(db1_h),
            "W1_new": _r4(W1_new),
            "b1_new": _r4(b1_new),
            "W2_new": _r4(W2_new),
            "b2_new": _r4(b2_new),
            "J_after": _r4(J_after),
            "fd_check_w2_1_rel_err": err_fd_w2,
            "fd_check_w1_11_rel_err": err_fd_w1,
            "cross_check_max_diff": diff_b72,
        },
        "B7_3": {
            "pca_mean": _r4(mu6),
            "pca_cov_n_minus_1": _r4(cov6),
            "pca_eigenvalues": _r4(pca6.eigenvalues_),
            "pca_eigenvectors": _r4(pca6.components_),
            "pca_var_ratio": _r4(pca6.explained_variance_ratio_),
            "pca_proj_sample1": _r4(proj_first_pca),
            "lda_m_pos": _r4(lda6.m_pos_),
            "lda_m_neg": _r4(lda6.m_neg_),
            "lda_SW": _r4(lda6.sw_),
            "lda_regularized": bool(lda6.regularized_),
            "lda_w_unit": _r4(lda6.w_),
            "lda_proj_6": _r4(proj_all_lda),
        },
    }
    json_path = os.path.join(tables_dir, "tbl_b7_hand_calc.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"  - [OK] B7 Hand-calc PASS (B7.1a diff={diff_b71a:.2e}, B7.2 diff={diff_b72:.2e}, FD rel={max(err_fd_w2, err_fd_w1):.2e}) -> {txt_path}")
    return result_json
