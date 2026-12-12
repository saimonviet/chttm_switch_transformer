# Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity (Fedus, Zoph & Shazeer, JMLR 2022, arXiv:2101.03961)

| | |
|---|---|
| **Tên học phần** | Các hệ thống thông minh |
| **Lớp học phần** | 22Nh10 |
| **Đề tài (bài báo)** | *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity* — W. Fedus, B. Zoph, N. Shazeer, JMLR 23 (2022) 1–40, arXiv:2101.03961 |

**Thành viên nhóm**

| STT | Họ và tên | MSSV | GitHub |
|---|---|---|---|
| 1 | Nguyễn Thị Mỹ Lệ | 102220238 | [@myle30062004](https://github.com/myle30062004) |
| 2 | Huỳnh Thị Thanh Nhàn | 102220243 | [@thanhnhan04](https://github.com/thanhnhan04) |
| 3 | Phan Thanh Việt | 102220259 | [@saimonviet](https://github.com/saimonviet) |

Cài đặt PyTorch tự viết (không dùng code của tác giả) cho Switch Transformer và
bản thu nhỏ của các thí nghiệm chính, chạy được trên **một GPU laptop 4 GB**.


## Chạy lại

Mọi lệnh chạy từ **gốc repo**.

```bash
pip install -r requirements.txt   # PyTorch nên cài bản CUDA theo hướng dẫn của pytorch.org

# 1. Dữ liệu (~360 MB tải về, ~2 phút tokenize)
mkdir -p data/raw && cd data/raw
curl -LO https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-train.00000-of-01024.json.gz
curl -LO https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz
cd ../.. && python prepare_data.py

# 2. Thí nghiệm (~4.5 giờ trên RTX 3050 Ti 4GB với --steps 4000, 28 run)
python run_experiments.py --groups all --steps 4000

# 3. Huấn luyện một cấu hình đơn lẻ và lưu checkpoint (tuỳ chọn)
python train.py --name demo_switch8 --experts 8 --steps 4000 --save_ckpt
```

Yêu cầu: Python 3.10+, PyTorch 2.x có CUDA (GPU hỗ trợ bfloat16 — Ampere trở lên), `transformers` (chỉ để lấy tokenizer), `sentencepiece`, `numpy`.

## Thiết lập so với bài báo

| | Bài báo | Bản tái lập |
|---|---|---|
| Phần cứng | 32 lõi TPUv3 | 1× RTX 3050 Ti Laptop (4 GB) |
| Dữ liệu | C4 đầy đủ (~180B target tokens) | 1/1024 C4 train (180M token), dùng ~33M token đầu vào/run |
| Mô hình nền | T5-Base: d=768, 12+12 lớp, d_ff=3072, 223M tham số | d=256, 4+4 lớp, d_ff=1024, 4 head, 15.6M tham số |
| Độ dài đầu vào | 512 token | 128 token |
| Batch | 2^20 token (~1M) | 64 chuỗi × 128 = 8 192 token |
| Số bước | 100k–500k | 4 000 (thí nghiệm phụ: 1 500–2 000) |
| Số chuyên gia | 2–256 (thường 128) | 2–32 (thí nghiệm phụ: 16) |
| Optimizer | Adafactor, inverse-sqrt LR | AdamW (lr 1e-3, β=(0.9,0.98)), warmup 400 + inverse-sqrt |
| Router / capacity / α / init / jitter | như Mục 2 | giữ nguyên: top-1, CF 1.25 (đánh giá 2.0), α=0.01, s=0.1, jitter ε=0.01 |

## Kết quả

Kết quả của 28 run thực nghiệm được lưu dưới dạng JSON trong thư mục [`results/`](results) (và log chạy tại [`logs/`](logs)).
