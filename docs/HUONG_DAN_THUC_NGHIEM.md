# Hướng dẫn chạy các thực nghiệm bổ sung

Tài liệu này hướng dẫn chạy lại ba phần đã thêm theo yêu cầu phản biện, từ một máy sạch:

| Mã | Nội dung | Script | Kết quả vào bài |
|---|---|---|---|
| A1 | So sánh chính với 100 000 lần bootstrap và hiệu chỉnh Holm | `scripts/primary_comparisons.py` | Table 9 |
| B1 | Ảnh hưởng của cách chia dữ liệu (rò rỉ) và đối chứng hoán vị nhãn | `scripts/leakage_experiment.py` | Table 6, mục 4.2 |
| B2 | Baseline học sâu 1D-CNN và GRU | `scripts/deep_baselines.py` | Table 5, mục 4.1 |

Các kết quả đã chạy sẵn nằm trong `results/`. Bạn chỉ cần chạy lại khi muốn kiểm chứng.

## 1. Chuẩn bị

Cần Python 3.13, khoảng 5 GB ổ đĩa, 8 GB RAM. Không cần GPU.

```bash
git clone https://github.com/tungqn/AFB_CMC.git
cd AFB_CMC
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Mọi lệnh dưới đây chạy từ thư mục gốc của kho mã.

## 2. Tải dữ liệu eye-tracking và tạo cache

1. Tải `Eye-Tracking Dataset.zip` (146 MB) từ https://doi.org/10.6084/m9.figshare.20113592 rồi giải nén.
   MD5 của file: `76b48bb15197a75c9ff9231d4ccb4f58`.
2. Tạo ba cache (mỗi lệnh khoảng 30 giây):

```bash
python scripts/extract_cilia.py --root "<đường dẫn>/Eye-Tracking Dataset" --out data/cilia_windows_v2.pkl --save-series data/cilia_series.pkl
AFB_TRACKED_ONLY=1 python scripts/extract_cilia.py --root "<đường dẫn>/Eye-Tracking Dataset" --out data/cilia_windows_tracked.pkl
python scripts/cilia_quality.py --root "<đường dẫn>/Eye-Tracking Dataset"
```

Lệnh đầu phải in `kept 375/406 recordings`, lệnh thứ hai `kept 378/406 recordings`.
Trên Windows PowerShell, thay `AFB_TRACKED_ONLY=1 python ...` bằng hai dòng `$env:AFB_TRACKED_ONLY="1"` và
`python ...`, sau đó chạy `Remove-Item Env:AFB_TRACKED_ONLY`.

Không cần tải ASD-FEAT (5,6 GB) cho ba phần này.

## 3. A1: so sánh chính, bootstrap 100 000 lần, Holm

```bash
python scripts/primary_comparisons.py      # dưới 1 phút
```

Kết quả: `results/additional/primary_comparisons.csv`. Cột `P` là P gốc, `P_holm` là P đã hiệu chỉnh cho mười so
sánh chính. Seed cố định (20261201) nên chạy lại cho đúng các số trong bài.

## 4. B1: thí nghiệm rò rỉ dữ liệu

**Ý tưởng.** Giữ nguyên đặc trưng, mô hình và đơn vị chấm điểm, chỉ đổi cách chia train/test.

| Đơn vị chấm điểm | Chia đúng | Chia rò rỉ |
|---|---|---|
| Bản ghi (375) | theo trẻ | theo bản ghi |
| Cửa sổ 4 giây (10 065) | theo trẻ | theo cửa sổ |

**Đối chứng.** Tráo chẩn đoán giữa các trẻ. Khi đó không còn tín hiệu tự kỷ, nên AUC vẫn cao trên 0.5 nghĩa là mô hình
nhận ra từng trẻ.

Chạy thử nhanh (vài phút):

```bash
python scripts/leakage_experiment.py true --repeats 1 --out /tmp/leak
python scripts/leakage_experiment.py perm --n-perm 2 --out /tmp/leak
python scripts/leakage_experiment.py report --out /tmp/leak
```

Chạy chính thức:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1        # tránh tranh CPU khi --jobs > 1
python scripts/leakage_experiment.py true --repeats 10 --jobs 4
python scripts/leakage_experiment.py perm --n-perm 200 --jobs 4
python scripts/leakage_experiment.py report
```

- `--jobs` là số tiến trình song song, đặt bằng số nhân CPU.
- Bước `perm` mất khoảng 1 giờ trên 4 nhân. Nó lưu kết quả sau mỗi 80 lượt; nếu bị ngắt, chạy lại đúng lệnh cũ để tiếp tục.
- Muốn chạy lại từ đầu thì xóa `results/leakage/leakage_perm.csv`.

Kết quả trong `results/leakage/`:

| File | Nội dung |
|---|---|
| `leakage_table.csv` | AUC, khoảng tin cậy 95%, accuracy và phân bố AUC khi tráo nhãn (Table 6) |
| `leakage_diff.csv` | Mức tăng AUC do chia rò rỉ, kèm khoảng tin cậy bootstrap theo trẻ |
| `leakage_oof.csv.gz`, `leakage_perm.csv` | Xác suất từng đơn vị; AUC của từng lần hoán vị |

**Khác với mã mẫu trong bản phản biện:** tách ba bước để chạy tiếp được khi bị ngắt; thêm khoảng tin cậy theo trẻ;
random forest dùng 100 cây thay vì 300 để giảm thời gian; bỏ các cột độ lệch chuẩn giữa cửa sổ khi chấm từng cửa sổ, vì
các cột đó luôn bằng 0.

## 5. B2: baseline 1D-CNN và GRU

```bash
python scripts/deep_baselines.py run --repeats 1 --seeds 1 --epochs 2 --out /tmp/deep    # chạy thử, dưới 1 phút
python scripts/deep_baselines.py run --jobs 4                                            # chính thức
python scripts/deep_baselines.py report
```

Mỗi mô hình và mỗi lần lặp được lưu thành một file `results/deep/oof_*_r*.csv`, nên có thể ngắt rồi chạy tiếp.

| Thành phần | Thiết lập |
|---|---|
| Đầu vào | cửa sổ 4 giây ở 30 Hz: 120 bước × (6 kênh + 6 mặt nạ mẫu thiếu) |
| 1D-CNN | 3 lớp tích chập (32, 32, 64 kênh), global average pooling, dropout 0.3 |
| GRU | 1 lớp, 32 đơn vị, trung bình theo thời gian, dropout 0.3 |
| Chia fold | `StratifiedGroupKFold`, `random_state = 1000 + r`, giống `run_cv` |
| Early stopping | 1/5 số trẻ trong tập train, tách theo trẻ, patience 5, tối đa 40 epoch |
| Mất cân bằng | trọng số lớp trong hàm mất mát |
| Tối ưu | Adam, lr 1e-3, weight decay 1e-4, batch 128 |
| Gộp xác suất | trung bình 3 seed, rồi cửa sổ → bản ghi → trẻ |

Các thiết lập trên được chốt trước khi xem kết quả trên test fold. Nếu đổi thiết lập, hãy chọn bằng inner CV theo trẻ,
không chọn theo kết quả test. `summary.csv` có các chỉ số như Table 5; `comparison.csv` có chênh lệch AUC với AFB.
Kết quả học sâu có thể lệch nhẹ ở chữ số thứ ba giữa các loại CPU.

## 6. Tạo lại bảng và hình, kiểm tra số liệu

```bash
python scripts/make_tables.py
python scripts/make_fig_pipeline_auc.py
python scripts/make_fig_compared_models.py
python scripts/check_numbers.py paper/manuscript_CMC_final.md
```

`check_numbers.py` liệt kê các số ba chữ số thập phân trong bài không có trong `results/`. Các số trích từ bài khác hoặc
tính từ hai số khác (ví dụ mức ý nghĩa 0.050) có thể xuất hiện ở đây và cần đọc tay.

## 7. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `FileNotFoundError: data/cilia_windows_v2.pkl` | Chưa chạy bước 2, hoặc không đứng ở thư mục gốc của kho mã |
| Chạy rất chậm khi `--jobs` lớn | Chưa đặt `OMP_NUM_THREADS=1` |
| Nhiều dòng `FutureWarning` của scikit-learn | Bỏ qua được, không ảnh hưởng kết quả |
| `MemoryError` ở bước hoán vị | Giảm `--jobs` xuống 2 |
