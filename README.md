# Đề 4 – Phát hiện khách hàng trộm cắp điện từ dữ liệu công tơ (SGCC)

Mã nguồn hoàn thiện đầy đủ các yêu cầu lập trình cho **Đề 4 (SGCC)** theo đề bài môn Học máy nâng cao, bao gồm các khối bắt buộc (`B1`, `B3`, `B4`, `B5`, `B6`, `B7`, `B9`, `B10`), các yêu cầu riêng (`R1`–`R4`) và cả 4 mục **Bonus 6.5** (Adam & Nesterov NAG, kiểm định Bootstrap ghép cặp, tái lập biểu đồ ACF chu kỳ của Zheng et al. [9], và ứng dụng minh họa Streamlit kèm giám sát trôi dữ liệu PSI).

Các thuật toán cốt lõi (Gradient Descent / SGD / Mini-batch / Momentum / Nesterov / Adam, Logistic Regression L2, Perceptron PLA / Pocket, MLP lan truyền ngược, PCA, LDA) đều được cài đặt **thuần bằng NumPy** (không dùng autograd hay mô hình thư viện cho lõi).

---

## 1. Môi trường & Phiên bản thư viện

Đã kiểm thử hoàn chỉnh trên:

- **Python**: `3.12.16`
- **Thư viện**:
  - `numpy` `2.5.5`
  - `pandas` `3.1.2`
  - `scipy` `1.18.1`
  - `scikit-learn` `1.10.0` (chỉ dùng để đối chứng chuẩn, `StandardScaler` trên tập Train, `stratified split`, và `sklearn` benchmark)
  - `matplotlib` `3.11.2`
  - `seaborn` `0.13.2`
  - `streamlit` `1.69.0`

Cài đặt thư viện:

```bash
pip install -r requirements.txt
```

---

## 2. Bộ dữ liệu SGCC (B1 / Phụ lục 2)

| Thuộc tính | Giá trị |
| --- | --- |
| **Nguồn** | `https://github.com/henryRDlab/ElectricityTheftDetection` (`data.z01`, `data.z02`, `data.zip`) |
| **Ngày tải (UTC)** | `2026-12-29` |
| **Tệp dữ liệu** | `data/data.csv` |
| **Kích thước tệp** | `175,194,613` bytes (`167.08 MB`) |
| **Quy mô bảng** | `42,372` khách hàng × `1,034` ngày (`2014-01-01` → `2016-10-31`) |
| **Phân bố nhãn** | Lớp `FLAG=1`: `3,615` (`8.53%`), `0` ID trùng lặp |
| **SHA-256** | `99f8fd315626b1f729a9a03a97cb52ed097ab4d43e5771e21554c9e0c369b9b7` |
| **Metadata tự động** | `results/tables/data_metadata.json` |

> **Lưu ý:** Do `data/data.csv` vượt giới hạn 100 MB của GitHub, các tệp dữ liệu lớn trong `data/*` được loại trừ qua `.gitignore` và chỉ theo dõi script `data/download_data.py`.

Tải và giải nén dữ liệu thủ công (kiểm tra kích thước & CRC32 thuần Python, không cần công cụ `zip` ngoài):

```bash
python3 data/download_data.py
```

Hoặc chạy thẳng `run_all.py` — script sẽ tự động tải dữ liệu nếu chưa có `data/data.csv`.

---

## 3. Cách chạy tái lập toàn bộ kết quả

### Chạy toàn bộ pipeline bằng 1 lệnh

Mặc định nhóm `G = 17` (`SEED = 2026 + G = 2043`):

```bash
python run_all.py --seed 2043
```

Hoặc truyền trực tiếp mã nhóm `G`:

```bash
python run_all.py --group 17
```

Các tùy chọn khác của `run_all.py`: `--data-path <duong_dan>`, `--no-download`.

- **Thời gian chạy đo thực tế** (trên CPU Intel Core i5-4300M / Windows 11, bao gồm tiền xử lý, EDA, đặc trưng, PCA/LDA/FS, B3, B4, B5, B6.5, R1, R3, B7, R4, B9/R2 với 1.000 lần Bootstrap CI, và xuất demo artifact): **855.83 giây (~14.26 phút)** (đạt yêu cầu `< 60` phút).
- **Chống rò rỉ dữ liệu**: Chia phân tầng 60/20/20 theo khách hàng (`0` chồng lấp ID); mọi `StandardScaler`, PCA, LDA, chọn đặc trưng, tinh chỉnh siêu tham số, early stopping và ngưỡng cảnh báo 5% chỉ được fit trên Train/Val. Tập Test chỉ được đánh giá **đúng 1 lần** ở bước cuối (`B9.1` & `R2`).

### Chạy ứng dụng demo Streamlit + PSI (Bonus 6.5)

```bash
streamlit run app.py
```

Ứng dụng nạp gói nhẹ `results/artifacts/demo_bundle.npz` & `demo_meta.json` (`< 200 KB`), cho phép:
- Xếp hạng khách hàng nghi vấn bằng mô hình **MLP (NumPy)** hoặc **Logistic Regression (NumPy)** theo ngân sách kiểm tra `N`.
- Xem chuỗi tiêu thụ ngày và bản đồ nhiệt `Tuần × Thứ` của từng khách hàng.
- Giám sát trôi dữ liệu (Data Drift) theo **PSI (Population Stability Index)** trên toàn bộ 22 đặc trưng.

---

## 4. Cấu trúc thư mục

```text
advanced_ML/
├── run_all.py                 # Entrypoint chạy toàn bộ pipeline bằng 1 lệnh
├── app.py                     # Ứng dụng minh họa Streamlit & PSI drift (Bonus 6.5)
├── requirements.txt           # Danh sách thư viện Python
├── .gitignore                 # Loại trừ data/*.csv, data/*.z*, cache
├── data/
│   └── download_data.py       # Script tự động tải, ghép split-zip, kiểm tra CRC32 & SHA-256
├── src/
│   ├── data_prep.py           # Đọc SGCC, tiền xử lý Zheng [9] & ZeroFill (R1), EDA, chia 60/20/20
│   ├── features.py            # 7 đặc trưng gốc + 15 đặc trưng mới, chuỗi tuần, CustomPCA, CustomLDA, FS
│   ├── optim_linear.py        # Logistic Regression L2 (Batch/SGD/Mini-batch/Momentum/Nesterov/Adam)
│   ├── perceptron.py          # PLA & Pocket (±1, w̃⁽⁰⁾=0), kiểm tra khả tách LP (HiGHS), bất biến η
│   ├── mlp.py                 # CustomMLP (BP1–BP4, ReLU/tanh/sigmoid, Dropout, Early Stopping, grad check)
│   ├── hand_calc.py           # Tính tay B7 (6 mẫu × 2 đặc trưng: Logistic, PLA, MLP 2-2-1, PCA, LDA)
│   └── evaluate.py            # B6.5, R1, R3 (ACF [9]), R4 (PCA T²/SPE & tấn công [10]), B9.1/R2, B9.2, PSI
├── refs/                      # Tài liệu tham khảo gốc có sẵn trong repo (giữ nguyên)
└── results/
    ├── tables/                # 34 tệp CSV/JSON/TXT (bảng kết quả, kiểm định, phụ lục tính tay B7)
    ├── figures/               # 25 hình ảnh PNG
    └── artifacts/             # demo_bundle.npz & demo_meta.json cho app.py
```

---

## 5. Tóm tắt kết quả kiểm định chính (`Nhóm 17 – SEED = 2043`)

### Kiểm tra tính đúng đắn & dung sai kỹ thuật

| Hạng mục | Kết quả đo được | Ngưỡng | Trạng thái |
| --- | --- | --- | --- |
| `B3.4a` Logistic finite-diff grad check | `rel_err = 2.92e-10` | `<= 1.00e-06` | PASS |
| `B3.4b` NumPy Logistic vs `sklearn` (Val) | `ΔROC-AUC = 0.000273`, `ΔMAP@100 = 0.001523`, `ΔMAP@200 = 0.001988` | `<= 0.005` | PASS |
| `B4.2` LP HiGHS kiểm tra khả tách tuyến tính | Không khả tách (`status=2`, `0.38s`); PLA 100 ep: `min=2179`, `cuối=3500` lỗi | — | PASS |
| `B4.3` Bất biến theo `η` khi `w̃⁽⁰⁾ = 0` | `rel_diff <= 9.98e-14`, quỹ đạo & dự đoán Val trùng khớp 100% | `< 1e-12` | PASS |
| `B5.2` MLP finite-diff grad check (3 kiến trúc) | PASS toàn bộ 16 ma trận/véc-tơ (`max rel_err = 1.71e-09`) | `<= 1.00e-06` | PASS |
| `B6.3` `CustomPCA` vs `sklearn.decomposition.PCA` | `seq_eig_diff = 8.03e-13`, `feat_eig_diff = 2.35e-14` | `<= 1.00e-06` | PASS |
| `B6.4` `CustomLDA` vs generalized eig / `sklearn` | `cos(eig) = 1.000000`, `cos(sklearn) = 1.000000` | — | PASS |
| `B7` Tính tay 6 mẫu × 2 đặc trưng (`acf_lag7`, `trend_slope`) | `B7.1a diff = 0.00e+00`, `B7.2 diff = 0.00e+00`, `FD rel = 1.07e-09` | `<= 1.00e-04` | PASS |

### Kết quả đánh giá tập Test cuối (đánh giá duy nhất 1 lần, 95% Bootstrap CI – 1.000 lần lặp)

| Mô hình | `MAP@100` (CI 95%) | `MAP@200` (CI 95%) | `ROC-AUC` (CI 95%) | `PR-AUC` | `P@100` | `Lift@100` |
| --- | --- | --- | --- | --- | --- | --- |
| `MLP Weekly Seq (NumPy)` | **0.8555** `[0.7764, 0.9263]` | **0.7723** `[0.6963, 0.8499]` | `0.7455` `[0.7250, 0.7652]` | `0.3025` | **0.72** | **8.44×** |
| `MLP Daily Seq 1034d (NumPy)` | `0.8217` `[0.7308, 0.8967]` | `0.7384` `[0.6547, 0.8136]` | `0.7635` `[0.7443, 0.7826]` | **0.3232** | `0.67` | `7.85×` |
| `MLP Tabular 22d (NumPy)` | `0.6893` `[0.5623, 0.7974]` | `0.6492` `[0.5489, 0.7413]` | **0.7671** `[0.7499, 0.7856]` | `0.3031` | `0.62` | `7.27×` |
| `MLP Selected 22d (NumPy)` | `0.5682` `[0.4242, 0.7033]` | `0.5105` `[0.4125, 0.6105]` | `0.7599` `[0.7415, 0.7784]` | `0.2636` | `0.46` | `5.39×` |
| `Fisher LDA (22d)` | `0.6014` `[0.4550, 0.7288]` | `0.5205` `[0.4152, 0.6257]` | `0.7199` `[0.7015, 0.7385]` | `0.2187` | `0.44` | `5.16×` |
| `Logistic All 22d (NumPy)` | `0.5897` `[0.4436, 0.7227]` | `0.5292` `[0.4150, 0.6334]` | `0.7298` `[0.7113, 0.7486]` | `0.2310` | `0.46` | `5.39×` |
| `Logistic Base 7d (NumPy)` | `0.5456` `[0.3983, 0.6834]` | `0.4848` `[0.3674, 0.5926]` | `0.7069` `[0.6874, 0.7271]` | `0.2146` | `0.42` | `4.92×` |
| `Pocket Algorithm (22d)` | `0.5349` `[0.3959, 0.6866]` | `0.4756` `[0.3582, 0.6040]` | `0.5646` `[0.5429, 0.5884]` | `0.1437` | `0.42` | `4.92×` |
| `Perceptron PLA (22d)` | `0.4560` `[0.2836, 0.6200]` | `0.3817` `[0.2536, 0.5147]` | `0.6245` `[0.6034, 0.6459]` | `0.1414` | `0.29` | `3.40×` |
| `PCA SPE (k=30, Unsup)` | `0.3432` `[0.2095, 0.5175]` | `0.3106` `[0.1964, 0.4547]` | `0.4917` `[0.4694, 0.5119]` | `0.0995` | `0.25` | `2.93×` |
| `PCA T² (k=80, Unsup)` | `0.2512` `[0.1454, 0.3797]` | `0.2398` `[0.1571, 0.3395]` | `0.5563` `[0.5342, 0.5779]` | `0.1129` | `0.24` | `2.81×` |
| `sklearn LogisticRegression (22d)` | `0.5893` `[0.4431, 0.7215]` | `0.5288` `[0.4156, 0.6331]` | `0.7299` `[0.7115, 0.7486]` | `0.2312` | `0.46` | `5.39×` |
| `sklearn MLPClassifier (22d)` | `0.6945` `[0.5634, 0.8011]` | `0.6344` `[0.5403, 0.7220]` | `0.7662` `[0.7481, 0.7850]` | `0.3026` | `0.57` | `6.68×` |
| `Random baseline` | `0.0895` `[0.0367, 0.1904]` | `0.0846` `[0.0437, 0.1581]` | `0.4773` `[0.4544, 0.4985]` | `0.0806` | `0.08` | `0.94×` |

**Kiểm định Bootstrap ghép cặp** (Bonus 6.5):
- `MLP Tabular 22d` vs `Logistic All 22d`: `ΔROC-AUC = +0.0373` (`p < 0.001`, có ý nghĩa), `ΔMAP@200 = +0.1200` (`p = 0.004`, có ý nghĩa), `ΔMAP@100 = +0.0996` (`p = 0.102`).
- `MLP Daily Seq 1034d` vs `Logistic All 22d`: `ΔMAP@100 = +0.2320` (`p = 0.002`), `ΔMAP@200 = +0.2092` (`p = 0.002`), `ΔROC-AUC = +0.0337` (`p = 0.004`) — đều có ý nghĩa ở mức 5%.

---

## 6. Bảng ánh xạ truy vết đầy đủ (Phụ lục 2 & Phụ lục D)

### A. Hình ảnh (`results/figures/` – 25 tệp PNG)

| Trong báo cáo | Tệp hình | Khối yêu cầu | Tệp & hàm Python tạo ra |
| --- | --- | --- | --- |
| Hình 1.1 | `fig_b1_1_label_distribution.png` | B1 (EDA phân bố nhãn) | `src/data_prep.py:export_preprocessing_and_eda` |
| Hình 1.2 | `fig_b1_2_missing_analysis.png` | B1 / R1 (Phân tích thiếu dữ liệu) | `src/data_prep.py:export_preprocessing_and_eda` |
| Hình 1.3 | `fig_b1_3_consumption_outliers.png` | B1 (Phân bố & ngoại lai tiêu thụ) | `src/data_prep.py:export_preprocessing_and_eda` |
| Hình 1.4 | `fig_b1_4_sample_series_compare.png` | B1 (So sánh chuỗi mẫu trước/sau xử lý) | `src/data_prep.py:export_preprocessing_and_eda` |
| Hình 3.1 | `fig_b6_1_correlation_matrix.png` | B6.1 (Ma trận tương quan 22 đặc trưng) | `src/features.py:analyze_features_b6` |
| Hình 3.2 | `fig_b6_3_pca_scree_recon.png` | B6.3 (Biểu đồ Scree & sai số tái tạo PCA) | `src/features.py:run_pca_experiments_b6` |
| Hình 3.3 | `fig_b6_3_pca_loadings.png` | B6.3 (Hệ số tải thành phần chính PCA) | `src/features.py:run_pca_experiments_b6` |
| Hình 3.4 | `fig_b6_4_lda_projection.png` | B6.4 (Phân bố phép chiếu Fisher LDA) | `src/features.py:run_lda_b6` |
| Hình 3.5 | `fig_b6_5_feature_comparison_hughes.png` | B6.5 (So sánh bộ đặc trưng & đường cong học) | `src/evaluate.py:run_b6_5_feature_comparison` |
| Hình 4.1 | `fig_b3_1_gd_variants.png` | B3.1 (Batch / SGD / Mini-batch) | `src/optim_linear.py:run_b3_experiments` |
| Hình 4.2 | `fig_b3_2_momentum_vs_gd.png` | B3.2 & Bonus 6.5 (Momentum, Nesterov, Adam) | `src/optim_linear.py:run_b3_experiments` |
| Hình 4.3 | `fig_b3_3_lr_and_zscore.png` | B3.3 (Quét tốc độ học `η` & Z-score) | `src/optim_linear.py:run_b3_experiments` |
| Hình 4.4 | `fig_b4_3_pla_pocket_mistakes.png` | B4.3 (Quỹ đạo lỗi PLA vs Pocket 5 seed) | `src/perceptron.py:run_b4_experiments` |
| Hình 4.5 | `fig_b4_4_decision_boundaries.png` | B4.4 (Biên quyết định 2D: PLA/Pocket/LR/MLP) | `src/perceptron.py:plot_decision_boundaries_b4_4` |
| Hình 5.1 | `fig_b5_3_init_activation_vanishing.png` | B5.3 (Khởi tạo, hàm kích hoạt & vanishing grad) | `src/mlp.py:run_b5_experiments` |
| Hình 5.2 | `fig_b5_4_mlp_opt_reg_curves.png` | B5.4 (Tối ưu hóa & chính quy hóa MLP) | `src/mlp.py:run_b5_experiments` |
| Hình 5.3 | `fig_b5_de4_tabular_vs_seq.png` | B5 Đề 4 (MLP 22d vs Tuần vs Ngày 1.034d) | `src/mlp.py:run_b5_experiments` |
| Hình 6.1 | `fig_b9_1_test_comparison_ci.png` | B9.1 (So sánh Test kèm 95% Bootstrap CI) | `src/evaluate.py:run_final_test_evaluation_b9_r2` |
| Hình 6.2 | `fig_b9_1_roc_pr_curves.png` | B9.1 (Đường cong ROC & PR trên tập Test) | `src/evaluate.py:run_final_test_evaluation_b9_r2` |
| Hình 6.3 | `fig_r1_preprocessing_compare.png` | R1 (Zheng [9] vs ZeroFill & ablation thiếu) | `src/evaluate.py:run_r1_preprocessing_comparison` |
| Hình 6.4 | `fig_r2_precision_at_N.png` | R2 (Precision@N theo ngân sách kiểm tra) | `src/evaluate.py:run_final_test_evaluation_b9_r2` |
| Hình 6.5 | `fig_r3_weekly_heatmaps.png` | R3 (Heatmap tiêu thụ Tuần × Thứ) | `src/evaluate.py:run_r3_periodicity_analysis` |
| Hình 6.6 | `fig_r3_acf_periodicity_paper9.png` | R3 & Bonus 6.5 (Tái lập ACF Zheng et al. [9]) | `src/evaluate.py:run_r3_periodicity_analysis` |
| Hình 6.7 | `fig_b9_2_error_cases.png` | B9.2 (Phân tích ca lỗi FP & FN điển hình) | `src/evaluate.py:run_error_analysis_and_psi` |
| Slide 11 / R4 | `fig_r4_attack_detection.png` | R4 (Tỷ lệ phát hiện 3 kiểu can thiệp [10]) | `src/evaluate.py:run_r4_unsupervised_and_attacks` |

### B. Bảng kết quả & Metadata (`results/tables/` – 34 tệp)

| Trong báo cáo | Tệp bảng / metadata | Khối yêu cầu | Tệp & hàm Python tạo ra |
| --- | --- | --- | --- |
| Bảng 1.1 | `data_metadata.json` | B1 / Phụ lục 2 (Nguồn, ngày tải, size, SHA-256) | `data/download_data.py:write_metadata` |
| Bảng 1.2 | `tbl_b1_data_dictionary.csv` | B1 (Từ điển dữ liệu SGCC) | `src/data_prep.py:export_preprocessing_and_eda` |
| Bảng 1.3 | `tbl_b1_preprocessing_summary.csv` | B1 (Tổng hợp tiền xử lý Zheng [9] vs Alt) | `src/data_prep.py:export_preprocessing_and_eda` |
| Bảng 1.4 | `tbl_b1_data_split.csv` | B1 (Thống kê chia phân tầng 60/20/20, `SEED=2043`) | `src/data_prep.py:stratified_split_60_20_20` |
| Mục 1.4 | `tbl_r1_missingness_by_label.csv` | R1 (Tỷ lệ thiếu theo nhãn, Fisher, Mann–Whitney) | `src/data_prep.py:compute_missingness_stats` |
| Bảng 3.1 | `tbl_b6_1_feature_analysis.csv` | B6.1 (Thống kê, Fisher Score & tương quan 22 đặc trưng) | `src/features.py:analyze_features_b6` |
| Bảng 3.1 | `tbl_b6_2_new_features_fisher.csv` | B6.2 (Xếp hạng 15 đặc trưng mới theo Fisher Score) | `src/features.py:analyze_features_b6` |
| Mục 3.2 | `tbl_b6_3_pca_verification.csv` | B6.3 (Đối chứng `CustomPCA` vs `sklearn`) | `src/features.py:run_pca_experiments_b6` |
| Bảng 3.2 | `tbl_b6_4_feature_selection.csv` | B6.4 (Chọn đặc trưng Filter / Wrapper SFS / Embedded L1) | `src/features.py:run_feature_selection_b6` |
| Bảng 3.3 | `tbl_b6_5_feature_sets_comparison.csv` | B6.5 (So sánh các bộ đặc trưng 5 seed trên Val) | `src/evaluate.py:run_b6_5_feature_comparison` |
| Bảng 4.1 | `tbl_b3_1_gd_variants.csv` | B3.1 (So sánh Batch / SGD / Mini-batch) | `src/optim_linear.py:run_b3_experiments` |
| Bảng 4.2 | `tbl_b3_2_momentum_comparison.csv` | B3.2 & Bonus 6.5 (Momentum, Nesterov, Adam) | `src/optim_linear.py:run_b3_experiments` |
| Bảng 4.3 | `tbl_b3_3_lr_and_scaling.csv` | B3.3 (Quét `η`, Raw vs Z-score, số điều kiện `κ`) | `src/optim_linear.py:run_b3_experiments` |
| Mục 4.4 | `tbl_b3_4_grad_and_ref_check.csv` | B3.4 (Finite-diff grad check & đối chứng `sklearn`) | `src/optim_linear.py:run_b3_experiments` |
| Mục 4.5 | `tbl_b4_2_separability.csv` | B4.2 (Kiểm tra khả tách LP HiGHS & PLA 100 ep) | `src/perceptron.py:check_linear_separability` |
| Bảng 4.4 | `tbl_b4_3_perceptron_5seeds.csv` | B4.3 (PLA & Pocket 5 hạt giống, Raw vs Z-score) | `src/perceptron.py:run_b4_experiments` |
| Mục 4.5 | `tbl_b4_3_eta_invariance.csv` | B4.3 (Kiểm chứng bất biến theo `η` khi `w̃⁽⁰⁾=0`) | `src/perceptron.py:run_b4_experiments` |
| Bảng 4.5 | `tbl_b4_4_model_comparison_val.csv` | B4.4 (So sánh các mô hình tuyến tính & MLP trên Val) | `src/perceptron.py:plot_decision_boundaries_b4_4` |
| Bảng 5.1 | `tbl_b5_2_mlp_grad_check.csv` | B5.2 (Gradient check 16 tham số / 3 kiến trúc MLP) | `src/mlp.py:run_mlp_grad_check` |
| Bảng 5.2 | `tbl_b5_3_mlp_arch_init_act.csv` | B5.3 (Kiến trúc, khởi tạo & hàm kích hoạt ẩn) | `src/mlp.py:run_b5_experiments` |
| Bảng 5.3 | `tbl_b5_4_mlp_opt_reg.csv` | B5.4 (Bộ tối ưu & chính quy hóa MLP trên Val) | `src/mlp.py:run_b5_experiments` |
| Bảng 5.4 | `tbl_b5_de4_tabular_vs_sequence.csv` | B5 Đề 4 (So sánh đặc trưng bảng vs tuần vs ngày) | `src/mlp.py:run_b5_experiments` |
| Mục 5.5 | `tbl_b5_5_mlp_vs_sklearn.csv` | B5.5 (Đối chứng `CustomMLP` vs `MLPClassifier`) | `src/mlp.py:run_b5_experiments` |
| Bảng 6.1 | `tbl_b9_1_final_test_summary.csv` | B9.1 (Tổng hợp kết quả Test cuối kèm 95% Bootstrap CI) | `src/evaluate.py:run_final_test_evaluation_b9_r2` |
| Bảng 6.2 | `tbl_b9_1_paired_bootstrap.csv` | Bonus 6.5 (Kiểm định Bootstrap ghép cặp giữa các mô hình) | `src/evaluate.py:run_final_test_evaluation_b9_r2` |
| Bảng 6.3 | `tbl_r1_preprocessing_compare.csv` | R1 (Zheng [9] vs ZeroFill & ablation thiếu trên Val) | `src/evaluate.py:run_r1_preprocessing_comparison` |
| Bảng 6.4 | `tbl_r2_inspection_budget.csv` | R2 (TP/P/R/Lift@N với `N = 100, 200, 500, 1000`) | `src/evaluate.py:run_final_test_evaluation_b9_r2` |
| Bảng 6.5 | `tbl_r3_periodicity_stats.csv` | R3 (Kiểm định chu kỳ tuần: Fisher & Mann–Whitney U) | `src/evaluate.py:run_r3_periodicity_analysis` |
| Mục 6.5 | `tbl_r4_a_pca_unsupervised.csv` | R4a (PCA không giám sát `T²`, `SPE` vs có giám sát) | `src/evaluate.py:run_r4_unsupervised_and_attacks` |
| Bảng 6.6 | `tbl_r4_b_attack_detection.csv` | R4b (Phát hiện 3 kiểu can thiệp [10] tại ngưỡng 5% Val) | `src/evaluate.py:run_r4_unsupervised_and_attacks` |
| Bảng 6.7 | `tbl_b9_2_error_analysis.csv` | B9.2 (Phân tích 20 ca lỗi: 10 FP + 10 FN) | `src/evaluate.py:run_error_analysis_and_psi` |
| Mục 6.7 | `tbl_bonus_psi_drift.csv` | Bonus 6.5 (Chỉ số ổn định dân số PSI – giám sát trôi dữ liệu) | `src/evaluate.py:run_error_analysis_and_psi` |
| Phụ lục A | `tbl_b7_hand_calc.json` | B7 (Số liệu đối chiếu chi tiết các bước tính tay) | `src/hand_calc.py:run_hand_calc_b7` |
| Phụ lục A | `hand_calc_appendix_A.txt` | B7 (Phụ lục A trình bày từng bước tính tay) | `src/hand_calc.py:run_hand_calc_b7` |
