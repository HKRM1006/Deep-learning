# HMDB51 Action Recognition with Frozen DINOv2

Dự án đánh giá và cải tiến các đầu tổng hợp thời gian (temporal head) và cơ chế chọn/chấm trọng số frame trên tập **HMDB51** (51 lớp, Split 1) sử dụng backbone **DINOv2 ViT-B/14** (`facebook/dinov2-base`) đóng băng với đặc trưng nối `[CLS, patch_mean]` (1536 chiều, `N = 16` frame).

## 1. Cấu trúc thư mục

```text
.
├── main.py                              # Entry point chạy CLI (prepare -> cache -> train)
├── requirements.txt                     # Thư viện Python cần thiết
├── experiments/
│   └── HMDB51_DINOv2_Experiments.ipynb  # Notebook chạy độc lập (dùng trực tiếp trên Colab)
├── src/
│   ├── data/preprocess.py               # Tải HMDB51, chia split theo nguồn phim, cache DINOv2
│   ├── model/
│   │   ├── scorer.py                    # UniformSelector, RandomSelector, TopKSTEScorer, GatedAttentionScorer
│   │   └── classifier.py                # CosineLinear, MeanPool, TemporalTransformer, GatedPool, TD-Gated, VideoModel
│   └── pipeline/
│       ├── baseline.py                  # Config các mô hình baseline (A2, P1, P2)
│       ├── proposal.py                  # Config các mô hình đề xuất (X1–X6)
│       └── pipeline.py                  # Vòng lặp huấn luyện, chọn grid validation & đánh giá
└── result/                              # 10 tệp CSV kết quả đã chắt lọc
```

## 2. Cài đặt môi trường

- Python 3.10–3.12, PyTorch có CUDA (khuyến nghị GPU L4/T4/A100).
- Trên Linux / Google Colab cần thêm `bsdtar` để giải nén `.rar`:

```bash
apt-get update && apt-get install -y libarchive-tools   # Linux / Colab
pip install -r requirements.txt
```

## 3. Hướng dẫn chạy

### Cách 1: Chạy bằng `main.py` (CLI)

```bash
# 1. Tải HMDB51 và chia train/val/test theo nguồn phim (SPLIT_SEED=3133)
python main.py --step prepare

# 2. Trích xuất và lưu cache đặc trưng DINOv2 (mặc định train + val)
python main.py --step cache

# 3. Huấn luyện và chọn cấu hình trên validation
python main.py --step train --suite baseline
python main.py --step train --suite proposal

# Hoặc chạy trọn gói 1 lệnh (thêm --eval-test khi đánh giá test cuối cùng)
python main.py --step all --suite all --only A2_k8 X4_k8 X4_k16 X6_k16 --eval-test
```

### Cách 2: Chạy bằng Notebook độc lập (Colab)

Tải trực tiếp [experiments/HMDB51_DINOv2_Experiments.ipynb](experiments/HMDB51_DINOv2_Experiments.ipynb) lên Google Colab (chọn runtime GPU), bật `RUN_INSTALL = True` ở cell 1 rồi bật lần lượt các cờ `RUN_PREPARE`, `RUN_CACHE`, `RUN_BASELINE`, `RUN_PROPOSAL`. Notebook đã nhúng sẵn toàn bộ mã nguồn nên không cần upload thư mục `src/`.

## 4. Các tệp kết quả đã có (`result/`)

Toàn bộ kết quả dưới đây đo trên **HMDB51 Split 1** (1.530 clip test, 440 cụm nguồn phim), trung bình qua **3 seeds** (`42, 43, 44`).

### Kết quả gốc (11 biến thể `A1–A7, P1, P2, C2, C3`)
| Tệp | Nội dung |
|---|---|
| `result/baseline_11_summary.csv` | Top-1, Macro-F1 (±Std) và số tham số của 11 biến thể gốc |
| `result/baseline_paired_bootstrap.csv` | Kiểm định paired bootstrap gốc (`P1 vs A2`, `P2 vs P1`, `P2 vs C2`) |
| `result/baseline_frame_order_test.csv` | Kiểm tra độ nhạy khi xáo trộn thứ tự frame (`A5, A6, A7, P1`) |

### Kết quả thí nghiệm cải tiến (`A2, P1` tái dựng + `X1–X6`)
| Tệp | Nội dung |
|---|---|
| `result/ext_val_summary.csv` | Điểm validation và siêu tham số tốt nhất của từng biến thể |
| `result/ext_test_summary.csv` | Kết quả test cuối: Top-1, Macro-F1, Params, FLOPs, Latency, VRAM |
| `result/ext_paired_bootstrap.csv` | Kiểm định Paired Clip & Cluster Bootstrap (2.000 lần lặp, 440 cụm) |
| `result/ext_frame_order_test.csv` | Kiểm tra xáo trộn thứ tự frame (`P1, X2, X4, X6`) |
| `result/ext_test_subgroups.csv` | Hiệu năng trên 3 nhóm khó E6 (`moving_camera`, `low_quality`, `short_clip`) |
| `result/per_class_A2_seed42.csv` | Precision / Recall / F1 theo từng lớp (51 lớp) của mốc `A2` |
| `result/per_class_X4_seed42.csv` | Precision / Recall / F1 theo từng lớp (51 lớp) của mô hình tốt nhất `X4` |

### Tóm tắt nhanh kết quả chính (`result/ext_test_summary.csv`)

| Mã | Mô tả | K | Params học | Test Top-1 | Test Macro-F1 | Δ Top-1 vs `A2` |
|---|---|---:|---:|---:|---:|---:|
| `A2` | Mean-Pool + Linear (mốc tái dựng) | 8 | 78,387 | 60.52% ± 0.17% | 60.34% ± 0.32% | 0.00% |
| `P1` | Post-LN Temporal Transformer | 8 | 900,915 | 58.85% ± 1.37% | 58.45% ± 1.54% | -1.68% |
| `X1` | Mean-Pool + Cosine Classifier | 8 | 78,337 | 61.57% ± 0.35% | 61.09% ± 0.52% | +1.05% |
| `X2` | Pre-LN Zero-Init Residual Temporal | 8 | 982,759 | 62.11% ± 0.56% | 61.82% ± 0.98% | +1.59% |
| `X3` | Residual Gated Attention Pooling | 16 | 478,133 | 61.85% ± 0.25% | 61.43% ± 0.27% | +1.33% |
| **`X4`** | **Dual-Stream Static + Temporal-Diff Gated** | 16 | 802,903 | **62.75% ± 1.09%** | **62.51% ± 0.87%** | **+2.22%** |
| **`X5`** | **Norm Mean-Pool + Cosine (gọn nhất)** | 16 | **81,409** | **62.42% ± 0.28%** | **61.97% ± 0.52%** | **+1.90%** |
| **`X6`** | **Dual-Stream TD-Gated + Cosine (ổn định nhất)** | 16 | 802,853 | **62.33% ± 0.21%** | **62.20% ± 0.25%** | **+1.81%** |
