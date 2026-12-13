# Kết quả tái lập (tự động sinh bởi analyze.py)

## 1. Scaling theo số chuyên gia (≈ Hình 1, 4, 5, 12)

Chất lượng mục tiêu = chất lượng cuối của Dense: **-5.095** (sau 4000 bước, 406s).

| Mô hình | Tổng tham số | Tham số kích hoạt/token | Neg.LogPerp cuối (↑) | Bước để đạt Dense | Tăng tốc theo bước | Thời gian để đạt Dense (s) | Tăng tốc theo thời gian | Tốc độ (ex/s) | Drop khi đánh giá (CF=2.0) |
|---|---|---|---|---|---|---|---|---|---|
| Dense (T5-Base thu nhỏ) | 15.6M | 15.6M | -5.095 | 4000 | 1.00x | 406 | 1.00x | 630 | —% |
| Switch 2 chuyên gia | 17.7M | 15.6M | -5.070 | 3551 | 1.13x | 428 | 0.95x | 530 | 0.00% |
| Switch 4 chuyên gia | 21.9M | 15.6M | -5.084 | 3816 | 1.05x | 472 | 0.86x | 518 | 0.00% |
| Switch 8 chuyên gia | 30.3M | 15.6M | -5.089 | 3896 | 1.03x | 501 | 0.81x | 497 | 0.00% |
| Switch 16 chuyên gia | 47.0M | 15.6M | -5.092 | 3955 | 1.01x | 542 | 0.75x | 467 | 0.00% |
| Switch 32 chuyên gia | 80.6M | 15.6M | -5.091 | 3935 | 1.02x | 655 | 0.62x | 385 | 1.39% |

Bài báo: Switch-Base 64e đạt chất lượng T5-Base sau 60k bước thay vì 450k bước (**7.5x** theo bước), **7x** theo thời gian (Hình 5); ngay cả 2 chuyên gia vẫn vượt T5-Base (Hình 12).

## 2. Switch vs MoE (≈ Bảng 1)

Ngưỡng chất lượng cho "thời gian đạt ngưỡng": **-5.09** (bài báo dùng -1.50). 16 chuyên gia ở mỗi lớp FFN thứ hai (bài báo: 128).

| Mô hình | Capacity | Neg.LogPerp cuối (↑) | Thời gian đạt ngưỡng (s) (↓) | Tốc độ ex/s (↑) | Drop khi đánh giá (CF=2.0) | Bài báo: Quality | Bài báo: Time (h) | Bài báo: ex/s |
|---|---|---|---|---|---|---|---|---|
| Dense (T5-Base) | — | -5.095 | Không đạt | 630 | —% | -1.731 | Không đạt | 1600 |
| Dense lớn (T5-Large) | — | -5.060 | 1069 | 213 | —% | -1.55 | 131.1 | 470 |
| MoE (top-2) | 2.0 | -5.088 | 654 | 388 | 0.00% | -1.547 | 68.7 | 840 |
| Switch (top-1) | 2.0 | -5.089 | 588 | 434 | 0.00% | -1.554 | 72.8 | 860 |
| MoE (top-2) | 1.25 | -5.083 | 624 | 398 | 0.00% | -1.559 | 80.7 | 790 |
| Switch (top-1) | 1.25 | -5.092 | Không đạt | 467 | 0.00% | -1.553 | 65.0 | 910 |
| MoE (top-2) | 1.0 | -5.091 | Không đạt | 409 | 0.00% | -1.572 | 80.1 | 860 |
| Switch (top-1) | 1.0 | -5.092 | Không đạt | 452 | 0.00% | -1.561 | 62.8 | 1000 |
| Switch+ (lớn hơn) | 1.0 | -5.075 | 690 | 347 | 0.00% | -1.534 | 67.6 | 780 |

## 3. Selective precision (≈ Bảng 2)

| Switch (độ chính xác) | Neg.LogPerp (↑) | Tốc độ ex/s (↑) | Phân kỳ? | Bài báo: Quality | Bài báo: ex/s |
|---|---|---|---|---|---|
| float32 | -5.233 | 314 | Không | -1.718 | 1160 |
| bfloat16 | -5.233 | 443 | Không | -3.780 [diverged] | 1390 |
| Selective precision | -5.230 | 445 | Không | -1.716 | 1390 |

## 4. Khởi tạo nhỏ hơn (≈ Bảng 3)

Đo sau 1500 bước, 3 seed mỗi cấu hình (bài báo: sau 3.5k bước, 3 seed).

| Init scale | Trung bình Neg.LogPerp (↑) | Độ lệch chuẩn | Từng seed | Bài báo: TB | Bài báo: SD |
|---|---|---|---|---|---|
| 0.1x | -5.296 | 0.003 | -5.298, -5.298, -5.291 | -2.72 | 0.01 |
| 1.0x | -5.340 | 0.003 | -5.345, -5.339, -5.337 | -3.60 | 0.68 |

## 5. Chiến lược khám phá của router (≈ Bảng 11)

| Chiến lược | Neg.LogPerp (↑) | Bài báo |
|---|---|---|
| Argmax | -5.229 | -1.471 |
| Sample softmax | -5.240 | -1.57 |
| Input dropout | -5.226 | -1.48 |
| Input jitter | -5.232 | -1.468 |

## 6. Huấn luyện lâu hơn (3x số bước): khoảng cách Switch-8 so với Dense

| Bước | Dense | Switch-8 | Chênh lệch (nats) |
|---|---|---|---|
| 1000 | -5.409 | -5.403 | +0.006 |
| 2000 | -5.230 | -5.224 | +0.006 |
| 3000 | -5.149 | -5.148 | +0.001 |
| 4000 | -5.095 | -5.090 | +0.005 |
| 5000 | -5.054 | -5.051 | +0.003 |
| 6000 | -5.021 | -5.019 | +0.002 |
| 7000 | -4.988 | -4.986 | +0.002 |
| 8000 | -4.967 | -4.962 | +0.005 |
| 9000 | -4.944 | -4.937 | +0.007 |
| 10000 | -4.924 | -4.898 | +0.026 |
| 11000 | -4.906 | -4.806 | +0.101 |
| 12000 | -4.889 | -4.683 | +0.206 |

Switch-8 đạt chất lượng cuối của Dense (-4.889) tại bước 10136 (tăng tốc theo bước 1.18x; theo thời gian 0.93x).

## Phụ lục: tài nguyên từng run

| Run | Bước | Thời gian (s) | ex/s | Bộ nhớ đỉnh (GB) |
|---|---|---|---|---|
| dense_base | 4000 | 406 | 630 | 1.60 |
| dense_large | 4000 | 1204 | 213 | 2.77 |
| dense_long | 12000 | 1251 | 614 | 1.60 |
| init0.1_seed0 | 1500 | 213 | 451 | 2.20 |
| init0.1_seed1 | 1500 | 212 | 452 | 2.20 |
| init0.1_seed2 | 1500 | 212 | 454 | 2.20 |
| init1.0_seed0 | 1500 | 211 | 454 | 2.20 |
| init1.0_seed1 | 1500 | 217 | 443 | 2.20 |
| init1.0_seed2 | 1500 | 215 | 447 | 2.20 |
| moe_e16_cf1.0 | 4000 | 626 | 409 | 2.26 |
| moe_e16_cf1.25 | 4000 | 643 | 398 | 2.29 |
| moe_e16_cf2.0 | 4000 | 660 | 388 | 2.37 |
| prec_bf16 | 2000 | 289 | 443 | 2.19 |
| prec_fp32 | 2000 | 407 | 314 | 2.21 |
| prec_selective | 2000 | 287 | 445 | 2.20 |
| router_argmax | 2000 | 284 | 450 | 2.18 |
| router_input_dropout | 2000 | 287 | 446 | 2.19 |
| router_jitter | 2000 | 282 | 454 | 2.20 |
| router_sample | 2000 | 288 | 444 | 2.18 |
| switch_e16 | 4000 | 548 | 467 | 2.20 |
| switch_e16_cf1.0 | 4000 | 566 | 452 | 2.19 |
| switch_e16_cf2.0 | 4000 | 590 | 434 | 2.24 |
| switch_e2 | 4000 | 483 | 530 | 1.71 |
| switch_e32 | 4000 | 665 | 385 | 2.81 |
| switch_e4 | 4000 | 494 | 518 | 1.78 |
| switch_e8 | 4000 | 515 | 497 | 1.90 |
| switch_e8_long | 12000 | 1583 | 485 | 1.90 |
| switch_plus_e16_cf1.0 | 4000 | 739 | 347 | 2.82 |
