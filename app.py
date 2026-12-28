"""Ứng dụng minh họa Streamlit (Bonus 6.5):
- Xếp hạng khách hàng nghi vấn trộm điện theo ngân sách kiểm tra N.
- Xem chuỗi tiêu thụ điện và bản đồ nhiệt Tuần × Thứ của từng khách hàng.
- Bảng điều khiển giám sát trôi dữ liệu bằng chỉ số PSI (Population Stability Index).

Chạy ứng dụng:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ARTIFACT_DIR = os.path.join("results", "artifacts")


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_safe = np.clip(z, -500.0, 500.0)
    return np.where(z_safe >= 0.0, 1.0 / (1.0 + np.exp(-z_safe)), np.exp(z_safe) / (1.0 + np.exp(z_safe)))


def load_bundle(artifact_dir: str = ARTIFACT_DIR) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    meta_path = os.path.join(artifact_dir, "demo_meta.json")
    npz_path = os.path.join(artifact_dir, "demo_bundle.npz")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    data = dict(np.load(npz_path, allow_pickle=False))
    return data, meta


def score_batch(bundle: dict[str, np.ndarray], meta: dict[str, Any], X_feat_raw: np.ndarray) -> dict[str, np.ndarray]:
    """Chấm điểm Logistic & CustomMLP thuần bằng NumPy (không phụ thuộc sklearn khi inference)."""
    Z = (X_feat_raw - bundle["scaler_mean"]) / bundle["scaler_scale"]
    p_lr = sigmoid(Z @ bundle["lr_w"] + float(bundle["lr_b"][0]))

    A = Z
    n_layers = int(meta["mlp_n_layers"])
    act = str(meta["mlp_activation"])
    for l in range(n_layers):
        W = bundle[f"mlp_W{l}"]
        b = bundle[f"mlp_b{l}"]
        Z_l = A @ W.T + b
        if l < n_layers - 1:
            if act == "relu":
                A = np.maximum(0.0, Z_l)
            elif act == "tanh":
                A = np.tanh(Z_l)
            else:
                A = sigmoid(Z_l)
        else:
            A = sigmoid(Z_l)
    p_mlp = A[:, 0]
    return {"logistic": p_lr, "mlp": p_mlp}


def compute_psi_table(bundle: dict[str, np.ndarray], meta: dict[str, Any], X_incoming: np.ndarray) -> pd.DataFrame:
    """Tính PSI cho toàn bộ 22 đặc trưng dựa trên biên phân vị tập Train đã lưu."""
    rows = []
    edges_all = bundle["train_bin_edges"]
    for j, col in enumerate(meta["feature_names"]):
        edges = np.unique(edges_all[j])
        if len(edges) < 3:
            psi = 0.0
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf
            n_bins = len(edges) - 1
            e_pct = np.full(n_bins, 1.0 / n_bins, dtype=np.float64)
            cnt, _ = np.histogram(X_incoming[:, j], bins=edges)
            a_pct = np.clip(cnt / max(1, len(X_incoming)), 1e-6, 1.0)
            psi = float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))
        status = "Ổn định (<0.10)" if psi < 0.10 else ("Cảnh báo nhẹ (0.10–0.25)" if psi < 0.25 else "Trôi mạnh (>=0.25)")
        rows.append({"Đặc trưng": col, "PSI": round(psi, 4), "Trạng thái": status})
    return pd.DataFrame(rows).sort_values("PSI", ascending=False).reset_index(drop=True)


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Demo Phát hiện Trộm cắp Điện SGCC", layout="wide")
    st.title("Phát hiện Khách hàng Trộm cắp Điện (SGCC – Đề 4)")
    st.caption("Demo xếp hạng nghi vấn theo ngân sách kiểm tra & giám sát trôi dữ liệu PSI (Bonus 6.5)")

    if not os.path.exists(os.path.join(ARTIFACT_DIR, "demo_bundle.npz")):
        st.error("Chưa có gói artifact. Vui lòng chạy `python3 run_all.py --seed 2027` trước.")
        return

    bundle, meta = load_bundle(ARTIFACT_DIR)
    scores = score_batch(bundle, meta, bundle["sample_X_feat"])
    ids = bundle["sample_ids"]
    y_true = bundle["sample_y"]
    series = bundle["sample_X_series"]
    dates = pd.to_datetime(bundle["dates_iso"])

    st.sidebar.header("Thiết lập kiểm tra")
    model_choice = st.sidebar.selectbox("Chọn mô hình xếp hạng", ["MLP (NumPy)", "Logistic Regression (NumPy)"])
    active_scores = scores["mlp"] if model_choice.startswith("MLP") else scores["logistic"]
    budget_n = st.sidebar.slider("Ngân sách kiểm tra N (hộ)", min_value=5, max_value=len(ids), value=min(20, len(ids)), step=5)
    drift_sim = st.sidebar.slider("Mô phỏng sụt giảm phụ tải (kiểm thử PSI)", min_value=0.2, max_value=1.0, value=1.0, step=0.1)

    ranking_df = pd.DataFrame(
        {
            "Mã khách hàng": ids,
            "Điểm MLP": np.round(scores["mlp"], 4),
            "Điểm Logistic": np.round(scores["logistic"], 4),
            "Điểm chính": np.round(active_scores, 4),
            "Nhãn thực tế": y_true,
        }
    ).sort_values("Điểm chính", ascending=False).reset_index(drop=True)
    ranking_df.index = ranking_df.index + 1

    top_df = ranking_df.head(budget_n)
    c1, c2, c3 = st.columns(3)
    c1.metric("Ngân sách kiểm tra N", f"{budget_n} hộ")
    c2.metric("Phát hiện đúng trong Top-N", f"{int(top_df['Nhãn thực tế'].sum())} hộ")
    c3.metric("Precision@N (mẫu demo)", f"{top_df['Nhãn thực tế'].mean():.2%}")

    st.subheader(f"Top-{budget_n} khách hàng nghi vấn cao nhất ({model_choice})")
    st.dataframe(top_df, use_container_width=True)

    st.subheader("Hồ sơ tiêu thụ & Bản đồ nhiệt Tuần × Thứ của khách hàng")
    sel_id = st.selectbox("Chọn mã khách hàng (CONS_NO)", top_df["Mã khách hàng"].tolist())
    sel_idx = int(np.where(ids == sel_id)[0][0])
    cust_s = series[sel_idx]

    col_a, col_b = st.columns(2)
    with col_a:
        fig1, ax1 = plt.subplots(figsize=(7.2, 3.6))
        ax1.plot(dates, cust_s, linewidth=0.9, color="#1f78b4")
        ax1.set_title(f"Chuỗi tiêu thụ ngày – {sel_id[:10]}... (FLAG={y_true[sel_idx]})")
        ax1.set_ylabel("kWh")
        ax1.grid(True, linestyle="--", alpha=0.35)
        st.pyplot(fig1)
        plt.close(fig1)

    with col_b:
        n_w = min(14, len(cust_s) // 7)
        mat = cust_s[-n_w * 7 :].reshape(n_w, 7)
        fig2, ax2 = plt.subplots(figsize=(7.2, 3.6))
        sns.heatmap(mat, ax=ax2, cmap="YlOrRd", xticklabels=["T2", "T3", "T4", "T5", "T6", "T7", "CN"], cbar_kws={"label": "kWh"})
        ax2.set_title(f"Bản đồ nhiệt {n_w} tuần gần nhất")
        ax2.set_ylabel("Tuần")
        st.pyplot(fig2)
        plt.close(fig2)

    st.subheader("Giám sát trôi dữ liệu (PSI – Population Stability Index)")
    X_in = bundle["sample_X_feat"].copy()
    if drift_sim < 1.0:
        for feat_name in ("mean", "std", "median", "q25", "q75", "max_val"):
            if feat_name in meta["feature_names"]:
                X_in[:, meta["feature_names"].index(feat_name)] *= drift_sim
    psi_df = compute_psi_table(bundle, meta, X_in)
    st.dataframe(psi_df, use_container_width=True)


if __name__ == "__main__":
    main()
