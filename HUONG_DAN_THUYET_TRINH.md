# HƯỚNG DẪN CHI TIẾT THAO TÁC MÁY TÍNH & LỜI THUYẾT TRÌNH BẢO VỆ
## Đề 4: Phát hiện Khách hàng Trộm cắp Điện từ Dữ liệu Công tơ (SGCC) – Nhóm 17

> Tài liệu này đã được đồng bộ 100% theo bản mã nguồn và báo cáo mới nhất của **Nhóm 17 (`G = 17`, `SEED = 2043`)**, bộ dữ liệu SGCC gốc `henryRDlab/ElectricityTheftDetection` (`175.194.613 bytes`, SHA-256 `99f8fd31...9b7`), và giao diện `app.py` tiếng Việt.
> Thời lượng bảo vệ chuẩn theo Mục 6.2 đề bài: **tối đa 12 phút trình bày (15 trang chiếu)** + **vấn đáp cá nhân**.

---

## PHẦN 1. CHUẨN BỊ MÁY TÍNH TRƯỚC GIỜ BẢO VỆ (Làm trước ở nhà / 15 phút trước giờ thi)

### Bước 1.1. Tải mã nguồn mới nhất & cài đặt thư viện

Mở **PowerShell** / **Command Prompt** (Windows) hoặc **Terminal** (macOS/Linux / VS Code):

```bash
# 1) Clone repo (nếu chưa có trên máy)
git clone https://github.com/CeanD18/advanced_ML.git
cd advanced_ML

# Hoặc nếu đã có thư mục trên máy, kéo bản mới nhất về:
git pull origin main

# 2) (Khuyến nghị) Tạo môi trường ảo để tránh xung đột thư viện
python -m venv .venv
```

Kích hoạt môi trường ảo:
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
  *(Nếu PowerShell báo lỗi chặn chạy script `ExecutionPolicy`, chạy 1 lần: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` rồi chạy lại lệnh trên, hoặc chuyển sang Command Prompt dùng `.venv\Scripts\activate.bat`.)*
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Cài đặt toàn bộ thư viện:
```bash
pip install -r requirements.txt
```

Kiểm tra nhanh thư viện đã sẵn sàng:
```bash
python -c "import numpy, pandas, scipy, sklearn, matplotlib, seaborn, streamlit; print('OK - San sang trinh chieu!')"
```

### Bước 1.2. Chuẩn bị dữ liệu (Quan trọng!)
- **Để chạy Demo Streamlit (`app.py`):** **KHÔNG cần** tải tệp `data/data.csv` (`167 MB`) vì dự án đã lưu sẵn gói mô hình & 100 khách hàng mẫu của `SEED = 2043` tại `results/artifacts/demo_bundle.npz` (`~191 KB`). Demo bật lên trong 3 giây ngay cả khi phòng thi mất mạng.
- **Để phòng trường hợp giảng viên yêu cầu chạy lại toàn bộ `run_all.py`:** Hãy tải sẵn `data/data.csv` chuẩn từ `henryRDlab` ở nhà trước để không mất thời gian tải mạng trong phòng thi:
  ```bash
  python data/download_data.py
  ```
  *(Kiểm tra thấy tệp `data/data.csv` dung lượng `175,194,613 bytes` / `167.08 MB`, SHA-256 `99f8fd31...9b7` là chuẩn — không dùng bản Kaggle `163 MB`.)*

### Bước 1.3. Nhập slide `slides_de4_sgcc_canva.pptx` lên Canva
1. Mở trình duyệt vào [canva.com](https://www.canva.com/) và đăng nhập.
2. Tại trang chủ Canva, bấm **Tạo thiết kế (Create a design)** → chọn **Nhập tệp (Import file)** → chọn tệp `slides_de4_sgcc_canva.pptx` trong thư mục dự án (hoặc kéo thả thẳng tệp vào trình duyệt).
3. Đợi Canva xử lý khoảng 10–15 giây → bấm mở bản thiết kế vừa tạo (đủ **15 trang chiếu 16:9** đã đồng bộ số liệu & biểu đồ `SEED = 2043`).
4. **Chỉnh duy nhất Slide 1**: điền đúng **MSSV** của 3 thành viên (Hoàng Tùng Dương, Nguyễn Huy Tiệp, Nguyễn Văn Phong — mã nhóm `G = 17`, `SEED = 2043` và GVHD `TS. Đặng Hoàng Anh` đã điền sẵn).
5. Lướt nhanh 15 trang kiểm tra dấu tiếng Việt (mặc định dùng `Arial`; nếu Canva đổi font bị lệch dấu, đổi về `Arimo` hoặc `Be Vietnam Pro`).
6. **Tải sẵn 1 bản PDF dự phòng** (`Chia sẻ → Tải xuống → PDF tiêu chuẩn`) lưu trên Desktop phòng trường hợp Wi-Fi phòng thi yếu.

### Bước 1.4. Bố trí 3 cửa sổ trên máy tính trước khi lên bục
Trước khi bắt đầu bấm giờ 12 phút, hãy mở sẵn **đúng 3 cửa sổ** (đóng toàn bộ tab Zalo, Facebook, thông báo Windows):

| Cửa sổ | Nội dung mở sẵn | Cách chuyển nhanh |
| --- | --- | --- |
| **Cửa sổ 1** | **Trình duyệt – Canva** đang ở chế độ **Thuyết trình toàn màn hình (Present)** tại Slide 1 | `Alt + Tab` (Windows) / `Cmd + Tab` (Mac) |
| **Cửa sổ 2** | **Trình duyệt – Tab Streamlit** đang chạy sẵn tại `http://localhost:8501` | `Ctrl + Tab` (nếu mở chung trình duyệt với Canva ở tab kế bên) |
| **Cửa sổ 3** | **Terminal / VS Code** đang trỏ sẵn trong thư mục dự án (đã chạy `chcp 65001` trên Windows để hiển thị tiếng Việt không lỗi font) | `Alt + Tab` |

> **Mẹo cực hay:** Mở Canva ở **Tab 1** và Streamlit (`http://localhost:8501`) ở **Tab 2** trên cùng một cửa sổ Chrome/Edge. Khi thuyết trình xong phần lý thuyết ở Slide 14, chỉ cần bấm `Ctrl + Tab` (hoặc thoát toàn màn hình `Esc` → bấm sang Tab 2) là hiện ngay Live Demo, không phải gõ lệnh giữa buổi!

### Bước 1.5. Xử lý nhanh 5 sự cố hay gặp trên máy Windows
1. **`'python3' is not recognized`**: Trên Windows hãy dùng `python` (hoặc `py -3`) thay cho `python3`.
2. **`'streamlit' is not recognized`**: Chạy bằng `python -m streamlit run app.py`.
3. **Cổng `8501` bị chiếm**: Đổi sang cổng khác: `python -m streamlit run app.py --server.port 8502`.
4. **Terminal Windows in tiếng Việt bị lỗi ký tự**: Gõ `chcp 65001` trước khi chạy lệnh Python.
5. **Màn hình máy chiếu bị cắt chữ ở Streamlit**: Bấm `Ctrl + -` trên trình duyệt thu phóng xuống `90%` để nhìn trọn bảng Top-N và 2 biểu đồ song song.

---

## PHẦN 2. HƯỚNG DẪN THAO TÁC TRỰC TIẾP TRÊN MÁY TÍNH KHI BẢO VỆ

### 2.1. Khởi động Live Demo Streamlit trước khi bắt đầu thuyết trình
Tại **Cửa sổ 3 (Terminal)**, chạy lệnh:
```bash
python -m streamlit run app.py
```
Chờ thấy dòng `Local URL: http://localhost:8501` → mở trên **Tab 2** của trình duyệt. Kiểm tra màn hình hiển thị tiêu đề:
**"Phát hiện Khách hàng Trộm cắp Điện (SGCC – Đề 4)"**.

### 2.2. Kịch bản 4 cú click khi Demo trực tiếp (tại Slide 14 — mất 1.5 phút)

1. **Thao tác 1 — So sánh 2 mô hình thuần NumPy (cột trái `Thiết lập kiểm tra`)**:
   - Mặc định ô **`Chọn mô hình xếp hạng`** đang ở **`MLP (NumPy)`**, thanh **`Ngân sách kiểm tra N (hộ)`** ở **`20`**.
   - Chỉ lên 3 ô số liệu lớn trên cùng (dữ liệu mẫu `SEED = 2043`):
     - `Ngân sách kiểm tra N`: **`20 hộ`**
     - `Phát hiện đúng trong Top-N`: **`9 hộ`**
     - `Precision@N (mẫu demo)`: **`45.00%`**
   - Bấm đổi sang **`Logistic Regression (NumPy)`** → chỉ cho hội đồng thấy số hộ phát hiện đúng giảm xuống **`7 hộ` (`35.00%`)** → chuyển lại về **`MLP (NumPy)`**.
2. **Thao tác 2 — Kéo thanh trượt Ngân sách kiểm tra `N`**:
   - Kéo thanh **`Ngân sách kiểm tra N (hộ)`** về **`10`** → chỉ vào **`6 hộ` (`Precision@10 = 60.00%`)** (so với Logistic chỉ `4/10 = 40.00%`).
   - Kéo lên **`50`** → chỉ vào **`16 hộ` (`Precision@50 = 32.00%`)** (nhấn mạnh quy luật nghiệp vụ: mở rộng ngân sách thì Recall tăng nhưng Precision giảm dần).
   - Kéo lại về **`20`**.
3. **Thao tác 3 — Soi hồ sơ tiêu thụ của 1 khách hàng nghi vấn**:
   - Cuộn xuống mục **`Hồ sơ tiêu thụ & Bản đồ nhiệt Tuần × Thứ của khách hàng`**.
   - Trong ô **`Chọn mã khách hàng (CONS_NO)`**, chọn một khách hàng có `Nhãn thực tế = 1` ở đầu bảng Top-20.
   - Chỉ sang 2 biểu đồ song song: bên trái là **`Chuỗi tiêu thụ ngày`** (thấy các đoạn sụt tải/bằng 0 bất thường), bên phải là **`Bản đồ nhiệt 14 tuần gần nhất`** (màu sắc biến động thất thường giữa các thứ `T2–CN`).
4. **Thao tác 4 — Demo cảnh báo trôi dữ liệu (PSI)**:
   - Cuộn xuống bảng **`Giám sát trôi dữ liệu (PSI – Population Stability Index)`**.
   - Ở thanh bên trái **`Mô phỏng sụt giảm phụ tải (kiểm thử PSI)`**, kéo từ **`1.0`** xuống **`0.5`** (mô phỏng phụ tải sụt 50% do thời tiết/kinh tế hoặc gian lận diện rộng).
   - Chỉ ngay vào bảng PSI tự động cập nhật: số đặc trưng rơi vào trạng thái **`Trôi mạnh (>=0.25)`** tăng từ **`6/22`** lên **`9/22`**, riêng `q25` vọt từ **`1.0317`** lên **`1.3964`** (`median` tăng từ **`0.6942`** lên **`0.9901`**) → kết luận hệ thống cảnh báo cần đánh giá/huấn luyện lại mô hình.

### 2.3. Bộ lệnh Terminal dự phòng khi Giảng viên yêu cầu kiểm chứng tại chỗ (Mục 6.2)

Mở sẵn **Cửa sổ 3 (Terminal)** và copy-paste nhanh đúng lệnh tương ứng nếu giảng viên hỏi:

- **1) Chạy kiểm tra gradient MLP bằng sai phân hữu hạn (B5.2 — chạy mất ~2 giây):**
  ```bash
  python -c "from src.mlp import run_mlp_grad_check; print(run_mlp_grad_check('results/tables', 2043).to_string(index=False))"
  ```
- **2) In nhanh kết quả Tính tay đối chiếu Phụ lục A (B7 — chạy tức thì):**
  ```bash
  python -c "print(open('results/tables/hand_calc_appendix_A.txt', encoding='utf-8').read())"
  ```
- **3) In bảng tổng hợp Test cuối (B9.1) & Ngân sách kiểm tra (R2):**
  ```bash
  python -c "import pandas as pd; print(pd.read_csv('results/tables/tbl_b9_1_final_test_summary.csv').to_string(index=False))"
  python -c "import pandas as pd; print(pd.read_csv('results/tables/tbl_r2_inspection_budget.csv').to_string(index=False))"
  ```
- **4) Đổi nhanh tốc độ học `η` để minh họa hội tụ chậm / tối ưu / phân kỳ (chạy ~1 giây):**
  ```bash
  python -c "import numpy as np; from src.optim_linear import LogisticRegressionNumPy; rng=np.random.default_rng(2043); X=rng.normal(size=(500,5)); y=(X[:,0]-0.6*X[:,1]>0).astype(int); [print(f'eta={lr:<6} -> loss_cuoi={LogisticRegressionNumPy(optimizer=\"batch_gd\",lr=lr,epochs=100,l2=1e-3,seed=2043).fit(X,y).loss_history_[-1]:.5f}') for lr in [0.005, 0.1, 1.0, 25.0]]"
  ```
- **5) Chạy lại toàn bộ pipeline bằng 1 lệnh (B10 — khi giảng viên kiểm tra tái lập, ~14 phút trên laptop):**
  ```bash
  python run_all.py --seed 2043
  ```
  *(Hoặc gọi theo mã nhóm mặc định: `python run_all.py --group 17`.)*

---

## PHẦN 3. PHÂN CÔNG THỜI GIAN THUYẾT TRÌNH (12 PHÚT / 15 SLIDE – NHÓM 3 THÀNH VIÊN)

| Vai trò | Slide phụ trách | Thời lượng | Nội dung cốt lõi |
| --- | --- | --- | --- |
| **Thành viên 1 (Hoàng Tùng Dương)** | Slide 1, 2, 3, 4, 5 | `4 phút 00 giây` (`0:00 – 4:00`) | Mở đầu, bài toán nghiệp vụ, EDA, chia 60/20/20 (`SEED = 2043`), R1 tiền xử lý, 22 đặc trưng & Fisher |
| **Thành viên 2 (Nguyễn Huy Tiệp)** | Slide 6, 7, 8, 9, 10 | `4 phút 00 giây` (`4:00 – 8:00`) | PCA/LDA/FS & Hughes, B3 Gradient Descent & Bonus, B4 Perceptron/Pocket/LP, B5 CustomMLP & Đề 4, R3 Chu kỳ tuần & ACF [9] |
| **Thành viên 3 (Nguyễn Văn Phong)** | Slide 11, 12, 13, 14, 15 | `4 phút 00 giây` (`8:00 – 12:00`) | R4 PCA không giám sát & [10], B9 Test & Bootstrap, R2 & Lỗi, B7 + Live Demo Streamlit/PSI, Kết luận |

*(Nhóm có thể đổi tên phụ trách giữa 3 bạn cho khớp với Phụ lục B của báo cáo Word.)*

---

## PHẦN 4. LỜI THUYẾT TRÌNH CHI TIẾT TỪNG SLIDE (SLIDE 1 → SLIDE 15)

> **Hướng dẫn đọc:** Nói tốc độ vừa phải (~130–145 từ/phút), nhìn hội đồng thay vì đọc dán mắt vào màn hình. Các dòng in nghiêng `[Thao tác]` là hướng dẫn bấm máy / chỉ tay lên biểu đồ.

---

### Slide 1 — Trang bìa (`0:00 – 0:45` | Thành viên 1)
- `[Thao tác]`: Đứng thẳng, bật Canva toàn màn hình tại Slide 1. Chỉ tay sang 4 thẻ KPI bên phải khi đọc 4 con số.
- **Lời thuyết trình:**
  > "Em xin kính chào quý thầy cô trong hội đồng. Em là [Tên TV1], đại diện cho **Nhóm 17 (`SEED = 2043`)** trình bày báo cáo chuyên đề học phần Học máy Nâng cao với **Đề số 4: Phát hiện khách hàng trộm cắp điện từ dữ liệu công tơ SGCC**.
  > Trong đề tài này, nhóm em đã tự cài đặt toàn bộ các thuật toán cốt lõi bằng thuần NumPy trên bộ dữ liệu thực gồm **42.372 khách hàng trong 1.034 ngày**. Trên tập Test, các mô hình **CustomMLP** đạt kết quả vượt trội: **MLP chuỗi tuần đạt Test MAP@100 là 0,8555** (phát hiện đúng **72/100 hộ**, gấp **8,44 lần** chọn ngẫu nhiên), còn **MLP 22 đặc trưng đạt ROC-AUC cao nhất 0,7671** (đúng **62/100 hộ**, gấp **7,27 lần**). Toàn bộ hệ thống chạy tái lập bằng đúng một lệnh trong **14,3 phút**. Sau đây em xin trình bày phần đầu tiên."

---

### Slide 2 — Bài toán Nghiệp vụ, Chỉ số Đánh giá & Kiến trúc Hệ thống (`0:45 – 1:30` | Thành viên 1)
- `[Thao tác]`: Bấm phím `→` sang Slide 2. Chỉ vào hộp bên phải khi nhấn mạnh lý do bỏ Accuracy.
- **Lời thuyết trình:**
  > "Về bài toán nghiệp vụ: trộm cắp điện là nguyên nhân chính gây tổn thất phi kỹ thuật cho ngành điện. Nếu bỏ sót một hộ trộm điện — tức False Negative — điện lực thất thu kéo dài nhiều tháng; còn cảnh báo nhầm — False Positive — thì tốn chi phí đoàn kiểm tra hiện trường và làm phiền khách hàng.
  > Do nhân lực kiểm tra mỗi đợt có hạn, mục tiêu không phải phân lớp cứng mà là **xếp hạng khách hàng nghi vấn cao nhất vào Top-N**. Trên tập SGCC, chỉ có **8,53%** hộ trộm điện; nếu dùng Accuracy thì một mô hình luôn đoán 'bình thường' đã đạt **91,47%** nhưng hoàn toàn vô dụng. Vì vậy nhóm chọn **MAP@100 và MAP@200** làm chỉ số chính, kết hợp ROC-AUC, Precision@N và Lift@N.
  > Toàn bộ thực nghiệm của nhóm xoay quanh **4 câu hỏi nghiên cứu** của Đề 4 ở phía dưới slide và được tự động hóa bằng một lệnh duy nhất `python run_all.py --seed 2043`."

---

### Slide 3 — Dữ liệu SGCC, EDA & Chia Tập Không Rò Rỉ (`1:30 – 2:15` | Thành viên 1)
- `[Thao tác]`: Sang Slide 3. Chỉ vào 2 hình EDA phía trên, sau đó chỉ vào bảng chia 60/20/20 bên dưới trái.
- **Lời thuyết trình:**
  > "Bộ dữ liệu SGCC gốc từ kho `henryRDlab` gồm **42.372 hộ** đo điện năng tiêu thụ ngày từ tháng 1/2014 đến tháng 10/2016 (`1.034` cột ngày, thiếu ngày 18/09/2016), với **3.615 hộ trộm điện** và **không có mã khách hàng trùng lặp**.
  > Từ khám phá EDA ở hình trên phải, nhóm phát hiện dữ liệu có tới **25,64% giá trị bị thiếu**, tỷ lệ thiếu ở nhóm trộm điện cao hơn rõ rệt nhóm bình thường (`31,5%` so với `25,1%`, Mann–Whitney **p = 2,69×10⁻⁴³**), nhưng đặc biệt tỷ lệ thiếu giảm đồng loạt xuống 1–2% từ tháng 01/2016 — dấu hiệu của thay đổi quy trình thu thập.
  > Để chống tuyệt đối rò rỉ dữ liệu, nhóm chia phân tầng **60/20/20 theo mã khách hàng** với `SEED = 2043` — đảm bảo 0 hộ nào xuất hiện ở hai tập. Mọi bộ chuẩn hóa, PCA, LDA, chọn đặc trưng và ngưỡng cảnh báo đều chỉ khớp trên Train/Validation; tập Test gồm **8.475 hộ** chỉ được dùng **đúng một lần** ở bước đánh giá cuối."

---

### Slide 4 — Tiền xử lý Zheng [9] vs ZeroFill & Ablation (R1) (`2:15 – 3:05` | Thành viên 1)
- `[Thao tác]`: Sang Slide 4. Chỉ vào cột `MAP@100` ở dòng nổi bật màu xanh trong bảng bên phải.
- **Lời thuyết trình:**
  > "Với yêu cầu riêng **R1**, nhóm cài đặt chính xác quy trình tiền xử lý trong mục IV-A của bài báo gốc **Zheng và cộng sự (2018)**: nội suy trung bình hai ngày kề, cắt ngoại lai ở ngưỡng `avg + 2·std` và chuẩn hóa Min-Max theo từng khách hàng.
  > Nhóm đối chiếu với phương án thứ hai là **điền 0 + cắt 3·std + bổ sung biến chỉ báo thiếu dữ liệu**, đồng thời chạy thí nghiệm **ablation bỏ hoàn toàn hai biến thiếu**.
  > Kết quả trên tập Validation cho thấy: phương án điền 0 kèm biến chỉ báo thiếu giúp **MLP tăng ROC-AUC từ 0,7629 lên 0,7757 và MAP@100 từ 0,5997 lên 0,8048**, còn khi bỏ hai biến thiếu thì ROC-AUC giảm nhẹ xuống **0,7549**. Điều này chứng minh tỷ lệ thiếu có mang thông tin phân biệt, nhưng khi triển khai thực tế cần kiểm soát xem đó là hành vi cắt nối công tơ hay lỗi thu thập dữ liệu."

---

### Slide 5 — Xây dựng 22 Đặc trưng & Xếp hạng Fisher (B6.1–B6.2) (`3:05 – 4:00` | Thành viên 1)
- `[Thao tác]`: Sang Slide 5. Chỉ vào 6 dòng đầu bảng Fisher bên phải và cụm đỏ đậm trong ma trận tương quan bên trái.
- **Lời thuyết trình:**
  > "Do bước Min-Max theo từng hộ của bài báo gốc làm mất thông tin mức tiêu thụ tuyệt đối, nhóm xây dựng **22 đặc trưng** gồm **7 đặc trưng gốc** giữ quy mô kWh và **15 đặc trưng nghiệp vụ mới** phản ánh tính chu kỳ, xu hướng, sụt giảm đột ngột và mẫu thiếu dữ liệu.
  > Toàn bộ điểm Fisher được tính riêng trên tập Train. Có thể thấy **Top-6 đặc trưng mạnh nhất đều là đặc trưng mới**, đứng đầu là `acf_lag7` đạt **0,0917** — mạnh gấp **3,8 lần** đặc trưng gốc tốt nhất là `mean` (**0,0244**, hạng 7).
  > Nhìn sang ma trận tương quan bên trái, nhóm phát hiện các cặp đa cộng tuyến rất mạnh như `mean–q75` (`r = 0,976`) và `missing_ratio–max_missing_run` (`r = 0,988`). Đây là cơ sở để nhóm áp dụng giảm chiều và chọn đặc trưng ở phần tiếp theo. Xin mời bạn [Tên TV2] trình bày."

---

### Slide 6 — Giảm chiều PCA, LDA & Chọn Đặc trưng 3 Họ (B6.3–B6.5) (`4:00 – 4:50` | Thành viên 2)
- `[Thao tác]`: Sang Slide 6. Chỉ vào biểu đồ Scree bên trái, rồi chỉ vào bảng so sánh 5 seed bên dưới phải.
- **Lời thuyết trình:**
  > "Em là [Tên TV2], em xin tiếp tục với phần Giảm chiều, Tối ưu Gradient Descent, Perceptron, MLP và Chu kỳ tuần.
  > Nhóm tự cài đặt **CustomPCA** và **CustomLDA 2 lớp** thuần NumPy. Khi đối chứng với `scikit-learn`, sai số trị riêng của CustomPCA chỉ ở mức **8,03×10⁻¹³** trên chuỗi ngày và **2,35×10⁻¹⁴** trên 22 đặc trưng — vượt xa chuẩn 10⁻⁶; còn hướng chiếu CustomLDA trùng khớp tuyệt đối với **cosine = 1,000000**.
  > Về chọn đặc trưng, nhóm thử cả 3 họ: Lọc (15 đặc trưng, `MAP@100 = 0,5635`), Bọc SFS (gọn chỉ 5 đặc trưng mức tiêu thụ, `Val AUC = 0,7184`) và Nhúng Embedded L1 (`Val AUC = 0,7251` cao nhất, giữ cả 22 đặc trưng).
  > Qua 5 hạt giống trên Validation ở bảng dưới phải, thêm 15 đặc trưng mới nâng `Val AUC` của MLP từ **0,7144** lên **0,7610**, trong khi PCA chuỗi ngày giảm xuống `0,7197` vì các hướng phương sai lớn chưa chắc tách được hai lớp."

---

### Slide 7 — Tối ưu Gradient Descent & Bonus Adam/Nesterov (B3) (`4:50 – 5:40` | Thành viên 2)
- `[Thao tác]`: Sang Slide 7. Chỉ vào đường hội tụ màu tím (Adam) ở hình trên trái và đường phân kỳ/chậm ở hình trên phải.
- **Lời thuyết trình:**
  > "Sang khối **B3**, nhóm tự cài đặt **Hồi quy Logistic có chính quy hóa L2** bằng thuần NumPy với đầy đủ các biến thể: Batch GD, SGD, Mini-batch, Momentum, kèm hai bộ tối ưu **Bonus 6.5 là Nesterov NAG và Adam**.
  > Trên cùng điểm khởi tạo và tốc độ học `η = 0,1`: Batch GD thường mất **189 bước** mới đạt `J* + 10⁻²` và sau 300 bước vẫn chưa đạt `J* + 10⁻³`. Trong khi đó Momentum chỉ mất **16 / 109 bước**, Nesterov mất **17 / 110 bước**, còn **Adam full-batch chỉ cần 40 bước** để chạm `J* + 10⁻³`.
  > Ở hình trên phải, thí nghiệm 6 mức `η` cho thấy khi bỏ chuẩn hóa Z-score, số điều kiện Hessian `κ` nhảy vọt từ `8,29×10²` lên `8,02×10⁷` khiến GD phân kỳ ngay cả ở `η = 0,01`. Kiểm chứng B3.4 đạt chuẩn tuyệt đối: grad check sai số **2,92×10⁻¹⁰** và đối chứng `sklearn` chỉ lệch Val AUC **0,000273** (`<= 0,005`)."

---

### Slide 8 — Perceptron (PLA), Pocket & Kiểm tra Khả tách Tuyến tính (B4) (`5:40 – 6:25` | Thành viên 2)
- `[Thao tác]`: Sang Slide 8. Chỉ vào đường dao động mạnh của PLA vs đường phẳng của Pocket ở hình trên trái, rồi chỉ vào biên phi tuyến của MLP ở hình trên phải.
- **Lời thuyết trình:**
  > "Ở khối **B4**, nhóm tự cài đặt **PLA và Pocket** đúng quy ước đề bài: nhãn `±1`, véc-tơ mở rộng `x̃ = (x, 1)` và khởi tạo `w̃⁽⁰⁾ = 0`.
  > Bài toán quy hoạch tuyến tính bằng `HiGHS` trả về trạng thái `infeasible` trong **0,38 giây**, khẳng định định lượng rằng tập huấn luyện SGCC **không khả tách tuyến tính**. Hệ quả là PLA chạy 100 epoch không hội tụ (còn tối thiểu **2.179** lỗi, cuối còn **3.500** lỗi), trong khi Pocket giữ ổn định quanh **8,52–8,62% lỗi**.
  > Nhóm cũng kiểm chứng thành công tính **bất biến theo tốc độ học η** khi khởi tạo từ 0 với sai số `<= 9,98×10⁻¹⁴`. Do tối ưu lỗi 0–1 trên dữ liệu lệch 8,53%, Pocket có xu hướng nghiêng về lớp đa số và kém xa biên phi tuyến của MLP ở hình bên phải."

---

### Slide 9 — Mạng Neural Nhiều Lớp – CustomMLP & Đề 4 (B5) (`6:25 – 7:15` | Thành viên 2)
- `[Thao tác]`: Sang Slide 9. Chỉ vào hình vanishing gradient bên trái, rồi chỉ vào bảng so sánh 3 đầu vào bên dưới trái.
- **Lời thuyết trình:**
  > "Ở khối **B5**, nhóm tự cài đặt **CustomMLP** bằng thuần NumPy với lan truyền thuận dạng lô và lan truyền ngược tường minh theo 4 phương trình BP1–BP4, hỗ trợ ReLU, tanh, sigmoid, L2, Dropout và Early Stopping.
  > Kiểm tra gradient sai phân hữu hạn ở B5.2 **đạt chuẩn <= 10⁻⁶ trên toàn bộ 16 ma trận và véc-tơ tham số** thuộc 3 kiến trúc (`max rel_err = 1,71×10⁻⁹`). Hình trên trái minh họa rõ khởi tạo 0/hằng số gây hiện tượng đối xứng khiến mạng không học được, còn mạng Sigmoid sâu có chuẩn gradient tầng 1 nhỏ hơn tầng ra **37 lần** (vanishing gradient).
  > Với yêu cầu Đề 4 so sánh 3 dạng đầu vào trên Validation: **đặc trưng tổng hợp 22 chiều** dẫn đầu về **Val ROC-AUC (0,7768)** trong khi gọn hơn **19 lần** (`3.585` vs `68.353` tham số); ngược lại **chuỗi ngày 1.034 chiều** (`0,7490`) và **chuỗi tuần 146 chiều** (`0,7356`) đạt **Val MAP@100** cao hơn ở nhóm đầu danh sách."

---

### Slide 10 — Tính Chu kỳ Tuần & Tái lập ACF Zheng [9] (R3 & Bonus 6.5) (`7:15 – 8:00` | Thành viên 2)
- `[Thao tác]`: Sang Slide 10. Chỉ vào 4 ô heatmap bên trái và đường cong ACF độ trễ 1–28 ngày ở hình bên phải.
- **Lời thuyết trình:**
  > "Với yêu cầu riêng **R3** và mục **Bonus 6.5**, hình bên trái là bản đồ nhiệt `Tuần × Thứ` của 2 hộ bình thường và 2 hộ trộm điện; hình bên phải là đồ thị **tái lập đường cong ACF độ trễ 1 đến 28 ngày** theo Hình 4 của bài báo gốc Zheng [9].
  > Khi kiểm định giả thuyết 'khách hàng trộm điện có tính chu kỳ tuần yếu hơn' bằng Mann–Whitney U: đặc trưng phổ **`fft_weekly_energy` ủng hộ mạnh giả thuyết với p = 3,49×10⁻⁵⁸**.
  > Tuy nhiên trên dữ liệu thực, `acf_lag7` của nhóm trộm điện lại cao hơn trung bình nhóm bình thường (`0,724` so với `0,612`), vì nhiều hộ trộm điện có các đoạn tiêu thụ bằng 0 kéo dài sau điền khuyết tạo nền phẳng làm tăng tương quan tuyến tính. Do đó cần kết hợp cả miền thời gian và phổ tần số FFT. Tiếp theo xin mời bạn [Tên TV3] trình bày phần đánh giá cuối và Live Demo."

---

### Slide 11 — PCA Không Giám sát & Mô phỏng 3 Kiểu Tấn công [10] (R4) (`8:00 – 8:45` | Thành viên 3)
- `[Thao tác]`: Sang Slide 11. Chỉ vào bảng R4(a) bên phải và heatmap 3 kiểu tấn công bên trái.
- **Lời thuyết trình:**
  > "Em là [Tên TV3], em xin trình bày yêu cầu **R4**, kết quả **Test cuối**, **Live Demo** và **Kết luận**.
  > Ở **R4(a)**, nhóm huấn luyện PCA không giám sát **chỉ trên các hộ bình thường của tập Train** rồi tính thống kê Hotelling `T²` (`k = 80`) và sai số tái tạo `SPE` (`k = 30`). Trên tập Test, `PCA SPE` đạt **MAP@100 là 0,3432** (tốt hơn `T²` là **0,2512**), nhưng vẫn kém xa các mô hình có giám sát (`0,6893–0,8555`) vì hành vi sinh hoạt của các hộ bình thường vốn rất đa dạng.
  > Ở **R4(b)**, nhóm lấy 500 hộ bình thường từ tập Test và tiêm **3 kiểu can thiệp công tơ theo Jokar [10]** tại ngưỡng cảnh báo 5% trên Val. Cả `PCA T²` (`0,4–5,2%`) và `PCA SPE` (`1,2–4,2%`) đều không vượt mốc ban đầu (`5,2%` và `5,0%`), vì bước chuẩn hóa Min-Max từng hộ triệt tiêu phép nhân hằng số; chỉ có `MLP chuỗi tuần` (`6,4%`) và `MLP chuỗi ngày` (`5,8%`) tăng nhẹ ở kiểu báo về 0 kéo dài."

---

### Slide 12 — Đánh giá Tập Test Cuối & Bootstrap 95% CI (B9.1 & Bonus 6.5) (`8:45 – 9:35` | Thành viên 3)
- `[Thao tác]`: Sang Slide 12. Chỉ vào 3 dòng đầu bảng bên trái và các thanh sai số 95% CI ở biểu đồ bên phải.
- **Lời thuyết trình:**
  > "Đây là **bảng tổng hợp kết quả đánh giá tập Test đúng một lần duy nhất** trên 8.475 khách hàng của Nhóm 17 (`SEED = 2043`), kèm khoảng tin cậy **95% Bootstrap với 1.000 lần lặp**.
  > Nhóm mô hình **CustomMLP thuần NumPy** dẫn đầu toàn bảng: **MLP chuỗi tuần** đạt **MAP@100 = 0,8555** và **MAP@200 = 0,7723** (`P@100 = 72%`); **MLP chuỗi ngày** đạt **MAP@100 = 0,8217**, **PR-AUC = 0,3232**; còn **MLP 22 đặc trưng** đạt **ROC-AUC cao nhất toàn bảng là 0,7671** — ngang bằng `sklearn MLPClassifier` (`0,7662`).
  > Kiểm định **Bootstrap ghép cặp (Bonus 6.5)** xác nhận sự vượt trội có ý nghĩa thống kê: `MLP 22d` vượt `Logistic 22d` về ROC-AUC (`+0,0373`, `p < 0,001`) và MAP@200 (`+0,1200`, `p = 0,004`); còn `MLP chuỗi ngày` vượt `Logistic 22d` có ý nghĩa ở cả ba chỉ số (`p <= 0,004`)."

---

### Slide 13 — Ngân sách Kiểm tra (R2) & Phân tích Lỗi (B9.2) (`9:35 – 10:20` | Thành viên 3)
- `[Thao tác]`: Sang Slide 13. Chỉ vào bảng R2 dưới trái và hình 20 ca lỗi bên trên phải.
- **Lời thuyết trình:**
  > "Quy đổi sang bài toán nghiệp vụ ở **R2**: nếu đoàn kiểm tra chỉ đủ nhân lực đi kiểm tra **100 hộ**, chọn ngẫu nhiên chỉ bắt được **8 hộ**; đi theo danh sách của **MLP chuỗi tuần** bắt đúng **72 hộ (gấp 8,44 lần)**, **MLP chuỗi ngày** đúng **67 hộ (7,85 lần)** và **MLP 22 đặc trưng** đúng **62 hộ (7,27 lần)**. Với ngân sách **200 hộ**, các mô hình MLP bắt đúng **104–110 hộ** (gấp **6,10–6,45 lần** ngẫu nhiên).
  > Về **phân tích 20 ca lỗi (10 FP + 10 FN)** ở hình trên phải: trong 10 ca báo nhầm (FP) có 5 hộ biến động tải hợp lệ, 3 hộ vắng nhà nhiều ngày bằng 0 và 2 hộ thiếu dữ liệu trên 53%; còn tới 9 trong 10 ca bỏ sót (FN) là hộ gian lận tinh vi vẫn giữ chu kỳ tuần đều đặn nên không tạo điểm gãy rõ rệt trên chuỗi ngày."

---

### Slide 14 — Tính tay Đối chiếu (B7) & LIVE DEMO Streamlit + PSI (`10:20 – 11:25` | Thành viên 3)
- `[Thao tác]`: Sang Slide 14. Nói nhanh 15 giây về B7 bên trái, sau đó bấm **`Ctrl + Tab`** chuyển sang **Tab 2 (Streamlit `http://localhost:8501`)** và thực hiện 4 cú click ở Mục 2.2 trong ~45 giây, rồi bấm `Ctrl + Tab` quay lại Canva sang Slide 15.
- **Lời thuyết trình:**
  > "Ở **Phụ lục A (B7)**, nhóm đã tính tay chi tiết từng bước trên 6 mẫu × 2 đặc trưng (`acf_lag7`, `trend_slope`) của `SEED = 2043` cho Logistic (`J: 0,6931 → 0,6897`), PLA (cập nhật 4/6 bước, còn 1 lỗi), MLP 2–2–1 (`J: 0,7521 → 0,5516`, sai phân hữu hạn `1,07×10⁻⁹`), PCA và LDA — toàn bộ khớp tuyệt đối với mã nguồn ở mức **0,00×10⁰**.
  > *[Chuyển sang Tab Streamlit]* Sau đây em xin demo trực tiếp ứng dụng **Streamlit (Bonus 6.5)** chấm điểm thuần NumPy:
  > - Ở thanh bên trái, khi chọn **MLP (NumPy)** với ngân sách **N = 20 hộ**, hệ thống phát hiện đúng **9/20 hộ (45%)**, cao hơn **Logistic (7/20 hộ — 35%)** *[đổi selectbox rồi đổi lại]*; thu hẹp về **N = 10 hộ** thì **Precision@10 đạt 60% (6/10 hộ)**.
  > - Khi chọn một khách hàng Top nghi vấn, nhân viên điện lực xem ngay được **chuỗi tiêu thụ 1.034 ngày** và **bản đồ nhiệt 14 tuần gần nhất** để quyết định kiểm tra hiện trường.
  > - Cuối cùng, khi em kéo thanh **mô phỏng sụt giảm phụ tải xuống 0,5** *[kéo slider]*, bảng **giám sát trôi dữ liệu PSI** lập tức tăng số đặc trưng **`Trôi mạnh (>=0.25)`** từ **6/22** lên **9/22** (`q25` vọt lên `1,3964`), giúp cảnh báo sớm thời điểm cần huấn luyện lại mô hình."

---

### Slide 15 — Kết luận: Trả lời 4 Câu hỏi Nghiên cứu & Hướng Phát triển (`11:25 – 12:00` | Thành viên 3)
- `[Thao tác]`: Quay lại Canva, bấm sang Slide 15. Nhìn hội đồng chốt gọn 4 ý rồi cảm ơn.
- **Lời thuyết trình:**
  > "Tóm lại, Nhóm 17 xin chốt câu trả lời bằng số liệu cho 4 câu hỏi nghiên cứu của Đề 4:
  > **Thứ nhất**, với ngân sách 100 và 200 hộ, các mô hình CustomMLP bắt đúng **62–72 ca** (gấp **7,27–8,44×**) và **104–110 ca** (gấp **6,10–6,45×** chọn ngẫu nhiên).
  > **Thứ hai**, hai dạng đầu vào bổ sung nhau: đặc trưng 22 chiều đạt **ROC-AUC cao nhất (0,7671)** với số tham số gọn hơn **19 lần** và giữ quy mô kWh tuyệt đối, còn MLP chuỗi tuần/ngày đạt **MAP@100 cao hơn (0,8555 / 0,8217)** trên phép chia `SEED = 2043`.
  > **Thứ ba**, tỷ lệ ngày thiếu có tín hiệu khá (`Fisher = 0,0244`) nhưng giảm đột ngột từ 01/2016 nên mang dấu vết quy trình thu thập, cần xử lý thận trọng.
  > **Thứ tư**, PCA không giám sát kém xa mô hình có giám sát và không vượt mốc 5% trên 3 kiểu can thiệp mô phỏng do ảnh hưởng của chuẩn hóa Min-Max từng hộ.
  > Phần trình bày của Nhóm 17 đến đây là kết thúc, em xin cảm ơn thầy cô đã lắng nghe và rất mong nhận được câu hỏi góp ý từ hội đồng ạ!"

---

## PHẦN 5. BỘ 10 CÂU HỎI VẤN ĐÁP HAY GẶP & ĐÁP ÁN MẪU (MỤC 6.2)

1. **Vì sao không dùng Accuracy ở Đề 4?**
   - Vì lớp trộm điện chỉ chiếm **8,53%**. Đoán toàn `0` đã đạt Accuracy **91,47%** nhưng không tìm ra hộ vi phạm nào. Nghiệp vụ cần xếp hạng ưu tiên cho đoàn kiểm tra hữu hạn nên dùng **MAP@100, MAP@200, Precision@N, Lift@N**.
2. **Công thức `MAP@N` nhóm dùng là gì?**
   - Sắp xếp khách hàng theo điểm nghi vấn giảm dần; gọi $r_i \in \{0, 1\}$ là nhãn thực tế ở hạng $i$, $P@i = \frac{1}{i}\sum_{j=1}^i r_j$. Khi đó $\text{MAP}@N = \frac{\sum_{i \le N} r_i \cdot P@i}{\sum_{i \le N} r_i}$ (đúng định nghĩa trang 18 đề bài).
3. **Nếu bỏ chuẩn hóa Z-score hoặc tăng `η` quá lớn ở Logistic GD thì chuyện gì xảy ra?**
   - Đặc trưng `kWh` lệch hẳn thang đo với `zero_ratio` ($\in [0, 1]$), khiến số điều kiện Hessian $\kappa$ nhảy vọt từ `8,29×10²` lên `8,02×10⁷` → đường đồng mức bị dẹt → GD phân kỳ ngay cả ở `η = 0,01` (mất mát tăng lên `95,11`).
4. **Tại sao PLA bất biến theo `η` khi khởi tạo $\tilde{w}^{(0)} = 0$?**
   - Mọi cập nhật đều là $\tilde{w} \leftarrow \tilde{w} + \eta y_i \tilde{x}_i$, nên sau $k$ bước $\tilde{w}(\eta) = \eta \tilde{w}(1)$. Vì $\eta > 0$ không đổi dấu $y_i (\tilde{w}^\top \tilde{x}_i)$, quỹ đạo mẫu sai và kết quả dự đoán giữ nguyên 100% (nhóm kiểm chứng `rel_diff <= 9,98×10⁻¹⁴`).
5. **Tại sao trong `CustomMLP`, khởi tạo tất cả trọng số bằng 0 hoặc cùng một hằng số lại thất bại?**
   - Mọi nơ-ron trong cùng tầng ẩn nhận đầu vào giống nhau, đầu ra giống nhau và gradient giống hệt nhau → hiện tượng đối xứng (symmetry), các nơ-ron mãi giống nhau như chỉ có 1 nơ-ron duy nhất (`Val AUC = 0,5000` với 0 và `0,5848` với hằng số `0,1`). Phải dùng khởi tạo ngẫu nhiên phá vỡ đối xứng (He cho ReLU, Xavier cho tanh/sigmoid).
6. **Vì sao Sigmoid nhiều tầng bị vanishing gradient còn ReLU thì đỡ hơn?**
   - Đạo hàm cực đại của Sigmoid là $\sigma'(0) = 0{,}25$ (và gần $0$ ở vùng bão hòa $|z|$ lớn). Khi nhân ngược qua nhiều tầng ẩn trong BP2, gradient co rút theo lũy thừa $(0{,}25)^L \to 0$ (tầng 1 nhỏ hơn tầng ra `37×` trên mạng 3 tầng ẩn). ReLU có đạo hàm bằng $1$ trên miền $z > 0$ nên truyền gradient tốt hơn.
7. **Làm sao nhóm bảo đảm không bị rò rỉ dữ liệu (data leakage)?**
   - Chia phân tầng 60/20/20 theo khách hàng trước tiên với `SEED = 2043` (`0` ID chung giữa các tập); mọi `StandardScaler`, `CustomPCA`, `CustomLDA`, Fisher, SFS, L1, Early Stopping và ngưỡng cảnh báo 5% chỉ fit trên Train/Val; tập Test chỉ chạm đúng 1 lần ở `run_final_test_evaluation_b9_r2`.
8. **Tại sao trên `SEED = 2043`, `MLP Tabular 22d` có `ROC-AUC` cao nhất (`0,7671`) nhưng `MLP chuỗi tuần` lại có `MAP@100` cao nhất (`0,8555`)?**
   - `ROC-AUC` đo chất lượng xếp hạng trên toàn bộ 8.475 hộ Test (nơi đặc trưng kWh tuyệt đối và 22 chỉ báo tổng hợp ổn định nhất), còn `MAP@100` chỉ đo thứ tự trong 100 hộ nghi vấn cao nhất (nơi các mẫu đột biến trực tiếp theo thời gian trên chuỗi 146 tuần tạo tín hiệu rất sắc nét ở đỉnh bảng xếp hạng).
9. **Tại sao `PCA` không giám sát lại yếu hơn nhiều so với `MLP` có giám sát?**
   - PCA không giám sát chỉ đo độ lệch khỏi không gian con phương sai lớn của hộ bình thường (`T²`, `SPE`). Do hộ bình thường gồm nhiều loại (hộ gia đình, cửa hàng, đi vắng, mùa vụ), nhiều biến động hợp lệ cũng có `SPE` lớn nên đẩy vào Top-100; đồng thời Min-Max từng hộ xóa mất dấu vết nhân hằng số.
10. **Trong demo Streamlit, chỉ số PSI được tính và diễn giải như thế nào?**
    - Chia phân bố từng đặc trưng trên tập Train thành 10 khoảng phân vị (expected $E_b$), đếm tỷ lệ mẫu mới rơi vào từng khoảng (actual $A_b$), tính $\text{PSI} = \sum_b (A_b - E_b)\ln(A_b / E_b)$. Quy ước: `< 0,10` ổn định; `0,10–0,25` cảnh báo nhẹ; `>= 0,25` trôi mạnh cần kiểm tra/huấn luyện lại mô hình.

---

## PHẦN 6. CHECKLIST 60 GIÂY TRƯỚC KHI LÊN BỤC

- [ ] Đã điền **MSSV** của 3 thành viên trên **Slide 1** của Canva (và tải 1 bản PDF dự phòng trên máy).
- [ ] Đã bật sẵn `python -m streamlit run app.py` ở **Tab 2** (`http://localhost:8501`) và kiểm tra kéo thử thanh trượt `N` + `PSI` mượt mà.
- [ ] Đã mở sẵn **Terminal** ở thư mục dự án (Windows đã chạy `chcp 65001`).
- [ ] Đã tắt toàn bộ thông báo chat/email, cắm sạc laptop và kiểm tra độ phân giải máy chiếu.
- [ ] Cả 3 thành viên đã nắm rõ phần slide mình nói và đọc qua **Phần 5 (10 câu hỏi vấn đáp)** để trả lời tốt mục II.4 (câu hỏi về phần của bạn khác trong nhóm).
