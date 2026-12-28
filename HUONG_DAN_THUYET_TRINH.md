# Hướng dẫn Chạy & Thuyết trình Bảo vệ – Đề 4 (SGCC)

Tài liệu này hướng dẫn từng bước để nhóm **mở slide trên Canva**, **chạy live demo trực tiếp khi bảo vệ**, **phân bổ kịch bản 12 phút (15 trang chiếu)** và **trả lời các câu hỏi vấn đáp / yêu cầu chạy lại mã** theo đúng Mục 6.2 đề bài.

---

## 1. Chuẩn bị trước buổi bảo vệ (10 phút trước giờ thi)

### Bước 1: Mở & chỉnh sửa slide trên Canva
Tệp slide đã được dựng sẵn đúng chuẩn **16:9 widescreen, tối đa 15 trang chiếu** tại: `slides_de4_sgcc_canva.pptx`.

1. Truy cập [Canva](https://www.canva.com/) → bấm **Tạo thiết kế (Create a design)** → chọn **Nhập tệp (Import file)** (hoặc kéo thả thẳng tệp `slides_de4_sgcc_canva.pptx` vào trang chủ Canva).
2. Mở bản trình chiếu vừa nhập → sửa **Slide 1**: điền đúng **Mã nhóm `G`**, **họ tên + MSSV các thành viên**, **tên giảng viên hướng dẫn**.
3. Kiểm tra nhanh font chữ tiếng Việt (mặc định dùng `Arial` nên hiển thị chuẩn dấu trên Canva; nếu Canva tự đổi font, chọn lại `Arimo` / `Arial` / `Be Vietnam Pro`).
4. Chọn **Thuyết trình (Present)** để chiếu trực tiếp trên Canva (hoặc xuất PDF dự phòng khi mạng phòng thi yếu).

### Bước 2: Cài môi trường & kiểm tra chạy máy trình chiếu

```bash
git clone https://github.com/CeanD18/advanced_ML.git
cd advanced_ML
pip install -r requirements.txt
```

> **Lưu ý quan trọng:**
> - **Demo Streamlit (`app.py`) KHÔNG cần tải `data/data.csv` (167 MB)** vì repo đã lưu sẵn gói mô hình & 100 khách hàng mẫu tại `results/artifacts/demo_bundle.npz` (`183 KB`). Bạn có thể bật demo ngay lập tức trong 3 giây!
> - Nếu giảng viên yêu cầu chạy lại toàn bộ pipeline từ đầu (`run_all.py`), hãy tải sẵn `data/data.csv` trước khi vào phòng thi để tiết kiệm thời gian mạng:
>   ```bash
>   python3 data/download_data.py
>   ```

---

## 2. Chạy Live Demo khi Thuyết trình (Bonus 6.5 — 1.5 đến 2 phút)

Mở terminal tại thư mục dự án và chạy:

```bash
streamlit run app.py
```

Trình duyệt sẽ tự mở tại `http://localhost:8501`. Khi thuyết trình đến **Slide 14**, chuyển sang tab trình duyệt và thao tác nhanh 3 điểm sau:

1. **Đổi mô hình & Ngân sách kiểm tra `N` (thanh bên trái)**:
   - Chọn `MLP (NumPy)` vs `Logistic Regression (NumPy)` — nhấn mạnh cả 2 đều chấm điểm **thuần NumPy** không gọi `sklearn`.
   - Kéo thanh trượt **Ngân sách kiểm tra `N`** (ví dụ `20` → `50` hộ) để chỉ ra số hộ trộm điện phát hiện đúng và `Precision@N` cập nhật tức thì.
2. **Soi hồ sơ tiêu thụ của 1 khách hàng Top nghi vấn**:
   - Chọn 1 mã `CONS_NO` đầu bảng → chỉ vào **đồ thị chuỗi tiêu thụ 1,034 ngày** (thấy đoạn sụt giảm/về 0 bất thường) và **Heatmap Tuần × Thứ** (mất tính chu kỳ đều đặn).
3. **Demo giám sát trôi dữ liệu (PSI)**:
   - Kéo thanh trượt **Mô phỏng sụt giảm phụ tải** từ `1.0` xuống `0.5` → bảng PSI bên dưới lập tức chuyển từ `Ổn định (<0.10)` sang `Trôi mạnh (>=0.25)` → minh họa cơ chế cảnh báo cần huấn luyện lại mô hình ngoài thực tế.

---

## 3. Chạy lại Toàn bộ Pipeline & Chạy Nhanh Khi Giảng Viên Vấn Đáp

### A. Chạy lại toàn bộ 1 lệnh (khi giảng viên kiểm tra khả năng tái lập — B10)

```bash
# Mặc định nhóm G = 1 (SEED = 2027), mất ~6 phút cho toàn bộ 34 bảng + 25 hình
python3 run_all.py --seed 2027

# Hoặc theo mã nhóm G bất kỳ (SEED = 2026 + G)
python3 run_all.py --group 1
```

### B. Các lệnh chạy nhanh (< 5 giây) nếu giảng viên yêu cầu kiểm chứng trực tiếp một phần cụ thể

- **Kiểm tra gradient MLP (B5.2) bằng sai phân hữu hạn** (pass toàn bộ 16 tham số `<= 1e-6`):
  ```bash
  python3 -c "from src.mlp import run_mlp_grad_check; print(run_mlp_grad_check('results/tables', 2027))"
  ```
- **Xem nhanh Phụ lục A – Tính tay đối chiếu (B7)**:
  ```bash
  cat results/tables/hand_calc_appendix_A.txt
  ```
- **Kiểm tra bảng kết quả Test cuối (B9.1) & Ngân sách kiểm tra (R2)**:
  ```bash
  cat results/tables/tbl_b9_1_final_test_summary.csv
  cat results/tables/tbl_r2_inspection_budget.csv
  ```
- **Đổi nhanh tham số `η` hoặc `SEED` để demo tác động tại chỗ** (theo Mục 6.2):
  ```bash
  python3 -c "
  import numpy as np
  from src.optim_linear import LogisticRegressionNumPy
  rng = np.random.default_rng(2027)
  X = rng.normal(size=(400, 5)); y = (X[:, 0] - 0.5*X[:, 1] > 0).astype(int)
  for lr in [0.01, 0.1, 1.0, 20.0]:
      m = LogisticRegressionNumPy(optimizer='batch_gd', lr=lr, epochs=100, l2=1e-3, seed=2027).fit(X, y)
      print(f'eta={lr:<5} -> final_loss={m.loss_history_[-1]:.5f}')
  "
  ```

---

## 4. Kịch bản Thuyết trình 12 Phút (15 Slide)

> Đề bài quy định: **tối đa 12 phút**, **mọi thành viên đều phải trình bày phần mình phụ trách**. Dưới đây là gợi ý phân chia cho nhóm **4 thành viên** (nếu nhóm 3 người thì gộp phần 2 + 3):

| Thời gian | Slide | Nội dung trọng tâm cần nói | Gợi ý người nói |
| --- | --- | --- | --- |
| `0:00 – 0:40` | **Slide 1** | Giới thiệu đề tài, mã nhóm `G`, 4 con số nổi bật (`42,372` hộ, `MAP@100 = 0.7299`, `Lift 7.62×`, chạy 1 lệnh `5.98 phút`). | Thành viên 1 |
| `0:40 – 1:30` | **Slide 2** | Bối cảnh nghiệp vụ, chi phí FN vs FP, vì sao **không dùng Accuracy** (lớp 1 chỉ 8.53%), nêu 4 câu hỏi nghiên cứu. | Thành viên 1 |
| `1:30 – 2:20` | **Slide 3** | EDA SGCC, tỷ lệ thiếu ~25.64%, chia phân tầng `60/20/20` theo khách hàng (`0` chồng lấp ID), nguyên tắc chống rò rỉ. | Thành viên 1 |
| `2:20 – 3:10` | **Slide 4** | **R1**: Công thức Zheng [9] vs `ZeroFill + 3σ + chỉ báo thiếu` + ablation bỏ biến thiếu (`MAP@100` MLP tăng `0.6319 → 0.7266`). | Thành viên 1 |
| `3:10 – 4:00` | **Slide 5** | **B6.1–B6.2**: 7 đặc trưng gốc + 15 đặc trưng mới; Top-4 Fisher đều là đặc trưng mới (`acf_lag7` mạnh gấp 4.7× `mean`). | Thành viên 2 |
| `4:00 – 4:50` | **Slide 6** | **B6.3–B6.5**: `CustomPCA` (`diff = 5.68e-14`), `CustomLDA` (`cos = 1.0`), 3 họ chọn đặc trưng & đường cong Hughes. | Thành viên 2 |
| `4:50 – 5:45` | **Slide 7** | **B3 & Bonus**: Logistic L2 thuần NumPy; Adam đạt `J*+1e-3` sau 41 bước vs GD chưa đạt ở 300; Z-score giảm `κ`; grad check `2.28e-10`. | Thành viên 2 |
| `5:45 – 6:35` | **Slide 8** | **B4**: LP HiGHS chứng minh **không khả tách tuyến tính** (`0.18s`); PLA dao động vs Pocket ổn định; bất biến `η < 1e-12`. | Thành viên 3 |
| `6:35 – 7:30` | **Slide 9** | **B5**: `CustomMLP` BP1–BP4, grad check 16 tham số PASS; **Đề 4**: Tabular `22d` (`Val MAP@100 = 0.7719`) thắng chuỗi tuần & ngày `1,034d`. | Thành viên 3 |
| `7:30 – 8:20` | **Slide 10** | **R3 & Bonus**: Heatmap `Tuần × Thứ`, tái lập đường cong ACF [9]; `fft_weekly_energy` ủng hộ giả thuyết (`p = 3.49e-58`), giải thích vì sao `acf_lag7` lớp 1 cao hơn. | Thành viên 3 |
| `8:20 – 9:10` | **Slide 11** | **R4**: PCA `T²`/`SPE` không giám sát (`MAP@100 = 0.3222`) kém xa MLP (`0.7299`); 3 kiểu tấn công Jokar [10] & giới hạn Min-Max từng hộ. | Thành viên 4 |
| `9:10 – 10:00` | **Slide 12** | **B9.1 & Bonus**: Bảng Test cuối (1 lần duy nhất) + 95% Bootstrap CI; Bootstrap ghép cặp chứng minh MLP vượt Logistic (`p = 0.014`). | Thành viên 4 |
| `10:00 – 10:45` | **Slide 13** | **R2 & B9.2**: Ngân sách `N=100` bắt đúng `65` hộ (`7.62×`), `N=200` bắt `107` hộ (`6.27×`); phân tích nguyên nhân 10 FP & 10 FN. | Thành viên 4 |
| `10:45 – 11:30` | **Slide 14** | **B7 & Live Demo**: Khẳng định tính tay khớp mã `0.00e+00`, chuyển nhanh sang `streamlit run app.py` demo Top-N & PSI. | Thành viên 4 |
| `11:30 – 12:00` | **Slide 15** | Chốt gọn 4 câu hỏi nghiên cứu, khuyến nghị triển khai thực tế & cảm ơn hội đồng. | Nhóm trưởng |

---

## 5. Bộ Câu hỏi Vấn đáp Trọng tâm & Trả lời Nhanh (Mục 6.2)

1. **Vì sao không dùng Accuracy để đánh giá mô hình ở Đề 4?**
   - Dữ liệu mất cân bằng mạnh (`8.53%` trộm điện). Mô hình đoán toàn `0` đã đạt Accuracy `91.47%` nhưng bắt được `0` ca trộm. Nghiệp vụ cần xếp hạng ưu tiên cho đoàn kiểm tra hữu hạn nên dùng **MAP@100, MAP@200, Precision@N, Lift@N**.
2. **Nếu bỏ chuẩn hóa Z-score hoặc tăng `η` quá lớn ở Logistic GD thì chuyện gì xảy ra?**
   - Các đặc trưng khác hẳn đơn vị (`kWh` hàng trăm vs `zero_ratio` ∈ `[0,1]`) làm ma trận Hessian có số điều kiện `κ` rất lớn → đường đồng mức bị dẹt → GD dao động mạnh theo trục độ cong lớn, nếu tăng `η` vượt ngưỡng `2/L` thì hàm mất mát phân kỳ (`NaN`/`inf`).
3. **Tại sao PLA bất biến theo `η` khi khởi tạo `w̃⁽⁰⁾ = 0`?**
   - Mọi bước cập nhật đều có dạng `w̃ ← w̃ + η·y_i·x̃_i`, nên sau `k` bước `w̃(η) = η·w̃(1)`. Vì dấu của `y_i·(w̃ᵀx̃_i)` không đổi khi nhân với `η > 0`, tập mẫu bị phân loại sai và thứ tự cập nhật giữ nguyên 100%. Nhóm đã kiểm chứng `rel_diff < 1e-12`.
4. **Vì sao MLP trên 22 đặc trưng tổng hợp thắng MLP đưa thẳng chuỗi 1,034 ngày?**
   - Chuỗi 1,034 ngày sau Min-Max theo từng hộ **mất thông tin quy mô kWh tuyệt đối**, đồng thời có tới `68,353` tham số (gấp 19× bản 22d chỉ `3,585` tham số) và chịu nhiễu dịch pha thời gian. Bộ 22 đặc trưng nén đúng tín hiệu miền tần số (FFT), tự tương quan (ACF7), sụt giảm đột ngột, xu hướng và giữ lại mức kWh tuyệt đối.
5. **Tại sao `fft_weekly_energy` của hộ bình thường cao hơn trộm điện, nhưng `acf_lag7` lại ngược lại?**
   - `fft_weekly_energy` đo đúng tỷ trọng dao động chu kỳ 7 ngày (hộ bình thường sinh hoạt đều đặn nên cao hơn rõ rệt, `p = 3.49e-58`). Trong khi đó, nhiều hộ trộm điện trong SGCC có các đoạn tiêu thụ thấp/bằng 0 kéo dài tạo nền phẳng tương tự nhau ở `t` và `t-7`, đẩy hệ số tương quan Pearson `acf_lag7` tăng lên.
6. **Giải thích ý nghĩa 1 ô trong bảng R2: `MLP Tabular 22d` đạt `TP@100 = 65`, `Lift@100 = 7.62×` nghĩa là gì?**
   - Trong tập Test (`8,475` hộ, tỷ lệ trộm `8.53%`), nếu đoàn kiểm tra chỉ đủ sức đi kiểm tra `100` hộ: chọn ngẫu nhiên chỉ tìm được khoảng `8–9` hộ vi phạm, còn đi theo Top-100 do `CustomMLP 22d` xếp hạng sẽ phát hiện đúng **65 hộ trộm điện** (`Precision@100 = 65%`), hiệu quả gấp **7.62 lần** so với chọn ngẫu nhiên.
