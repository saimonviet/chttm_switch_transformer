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

#    Chạy lại một phần: --only switch_e8 (lọc theo tên run)

# 3. Sinh bảng (summary.md) và biểu đồ (figures/) từ results/*.json — vài giây, không cần GPU
python analyze.py

# 4. Huấn luyện một cấu hình đơn lẻ và lưu checkpoint (tuỳ chọn, cho demo)
python train.py --name demo_switch8 --experts 8 --steps 4000 --save_ckpt --out_dir results_demo

# 5. Demo định tuyến: xem mỗi token được gửi tới chuyên gia nào
python demo_router.py --ckpt checkpoints/demo_switch8.pt "The stock market fell sharply."
python demo_app.py                # giao diện web tại http://localhost:8501
```

Notebook [`01_tai_lap.ipynb`](01_tai_lap.ipynb) trình bày lại toàn bộ quy trình: kiểm thử tính đúng của lớp chuyên gia (so với cài đặt vòng lặp, sai số ~6×10⁻⁶; tỉ lệ drop theo capacity factor), ví dụ dữ liệu span corruption, một lần huấn luyện minh hoạ và các bảng kết quả.

Yêu cầu: Python 3.10+, PyTorch 2.x có CUDA (GPU hỗ trợ bfloat16 — Ampere trở lên), `transformers` (chỉ để lấy tokenizer), `sentencepiece`, `numpy`; `matplotlib`, `pandas` cho phân tích; `plotly` cho demo web.

## Cấu trúc repo

| Tệp / thư mục | Nội dung |
|---|---|
| [`prepare_data.py`](prepare_data.py) | Tách từ một shard C4 bằng tokenizer T5 → `data/train.bin`, `data/val.bin` |
| [`data.py`](data.py) | Mục tiêu span corruption (15% token, đoạn dài TB 3) |
| [`model.py`](model.py) | T5 encoder–decoder và lớp Switch (top-1) / MoE (top-2): router, capacity, load-balancing loss, selective precision, khởi tạo |
| [`train.py`](train.py) | Huấn luyện một cấu hình, ghi đường cong chất lượng ra JSON |
| [`run_experiments.py`](run_experiments.py) | Định nghĩa và chạy 28 cấu hình của 6 thí nghiệm |
| [`analyze.py`](analyze.py) | Sinh [`summary.md`](summary.md) và [`figures/`](figures) |
| [`demo_router.py`](demo_router.py), [`demo_app.py`](demo_app.py) | Demo định tuyến (dòng lệnh / web) |
| [`results/`](results), [`logs/`](logs) | Kết quả JSON và log của 28 run |
| [`results_demo/`](results_demo) | Kết quả các run demo |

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

Kết quả của 28 run thực nghiệm được lưu dưới dạng JSON trong thư mục [`results/`](results) (và log chạy tại [`logs/`](logs)). Bảng đầy đủ: [`summary.md`](summary.md).

Q = neg. log perplexity trên tập validation C4 (nats, càng cao càng tốt).

| Kết luận của bài báo | Kết quả tái lập | |
|---|---|---|
| Switch tốt hơn Dense cùng FLOPs/token; 2 chuyên gia cũng có lợi | Mọi Switch > Dense sau 4k bước (E=2: −5.070 vs −5.095); rõ rệt khi huấn luyện 12k bước (+0.21) | ✓ |
| Switch nhanh hơn MoE top-2 | Xử lý nhanh hơn 10–17% (ví dụ/giây) ở mọi CF | ✓ |
| Switch+ tốt hơn mọi MoE | −5.075 so với MoE tốt nhất −5.083 | ✓ |
| Selective precision nhanh như bf16, tốt như fp32 | 445 vs 443 ví dụ/s (1.42× fp32); Q ngang fp32 | ✓ |
| Khởi tạo 0.1 tốt hơn 1.0 | −5.296 ± 0.003 vs −5.340 ± 0.003 (3 seed) | ✓ |
| Sample softmax là router kém nhất | Kém nhất (−5.240) | ✓ |
| Tăng tốc ~7×; càng nhiều chuyên gia càng tốt | Chỉ 1.01–1.13× theo bước; E=2 tốt nhất | ✗ |
| Switch+ vượt T5-Large | T5-Large thu nhỏ tốt nhất (−5.060) | ✗ |
| bf16 phân kỳ; khởi tạo 1.0 bất ổn | Không xảy ra ở mô hình 8 lớp | ✗ |

Các kết luận về cơ chế đều tái lập được; các kết luận phụ thuộc quy mô không xuất hiện ở 4 000 bước. Khi huấn luyện dài gấp 3 (12 000 bước), Switch-8 gần như trùng Dense tới ~9 500 bước rồi tách hẳn ra: lợi thế của mô hình thưa bị trì hoãn chứ không biến mất.

| Scaling theo số chuyên gia | Switch vs MoE |
|---|---|
| ![](figures/fig1_scaling_experts.png) | ![](figures/fig2_switch_vs_moe.png) |
| **Khởi tạo 0.1 vs 1.0** | **Huấn luyện dài 12 000 bước** |
| ![](figures/fig3_init_scale.png) | ![](figures/fig4_long_training.png) |
