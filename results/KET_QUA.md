# Kết quả 3 thí nghiệm

File này được tạo bởi `python -m roadmap.ve_ket_qua` từ số liệu trong `results/tn*/`. Đừng sửa tay.

## TN1. Bảng 1: pretrain mô hình ngôn ngữ và suy luận (Modal H100)

![TN1](charts/tn1_ppl_do_dai.png)

Transformer++ và Titans (MAG), preset `tiny` (d_model 128, 6 lớp, khoảng 10M tham số), FineWeb-Edu sample-10BT, tokenizer Llama 2 32K, 3.050 bước. Zero-shot bằng lm-evaluation-harness, độ chính xác theo %:

| Mô hình | PIQA acc ↑ | Hella. acc_norm ↑ | Wino. acc ↑ | ARC-e acc ↑ | ARC-c acc_norm ↑ | SIQA acc ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Transformer++ | **52,72** | 25,20 | 52,09 | **28,28** | **23,21** | **34,03** |
| Titans (MAG) | **52,72** | **25,31** | **52,33** | 26,47 | **23,21** | 33,52 |

Paper (Bảng 1, 760M tham số / 30B token):

| Mô hình | PIQA acc ↑ | Hella. acc_norm ↑ | Wino. acc ↑ | ARC-e acc ↑ | ARC-c acc_norm ↑ | SIQA acc ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Transformer++ | 66,92 | 42,19 | 51,95 | 60,38 | 32,46 | 39,51 |
| Titans (MAG) | **70,25** | **48,94** | **52,89** | **68,23** | **36,19** | **40,38** |

Perplexity ↓ trên tập test FineWeb-Edu theo độ dài ngữ cảnh:

| Context length | Transformer++ | Titans (MAG) |
|---|---:|---:|
| 1.024 | 216,50 | **197,89** |
| 2.048 | 209,33 | **192,07** |
| 4.096 | 212,02 | **194,70** |
| 8.192 | 226,95 | **203,18** |
| 16.384 | 250,01 | **207,34** |

## TN2. Bảng 4: ablation trên mô hình ngôn ngữ (Kaggle T4)

![TN2](charts/tn2_ablation.png)

Perplexity ↓ trên tập test (checkpoint chọn theo val). Dữ liệu như paper: FineWeb-Edu sample-10BT, tokenizer Llama 2 32K, 30M token train. Mô hình d_model 256 × 4 lớp, chuỗi train 1024; bộ nhớ θ ≤ 0,01, clip grad trạng thái bộ nhớ, đọc bộ nhớ theo token. Notebook `paper_table4_p1t` (LMM) và `paper_table4_p2t` (MAG, MAL, MAC).

| Biến thể | 1K | 2K | 4K | Paper |
|---|---:|---:|---:|---:|
| MAG | 114,4 | 120,0 | 114,8 | 25,70 |
| MAL | 115,6 | 121,2 | 116,8 | 25,91 |
| MAC | 118,8 | 122,8 | 119,2 | 26,67 |
| LMM | 127,6 | 133,2 | 129,1 | 27,01 |

## TN3. Bảng 10: MAD (Kaggle T4)

![TN3](charts/tn3_mad.png)

Độ chính xác (%) trên tập test, mức baseline của mỗi tác vụ (paper lấy trung bình mọi mức khó). Dữ liệu sinh bằng code chính thức mad-lab.

| Mô hình | Compression | ICR | Noisy ICR | Fuzzy ICR | Selective Copy | Memorization |
|---|---:|---:|---:|---:|---:|---:|
| Transformer | 66,9 | 100,0 | 100,0 | 95,6 | 100,0 | 100,0 |
| Titans LMM | 85,8 | 100,0 | 100,0 | 84,8 | 99,9 | 100,0 |
| MAL | 74,6 | 100,0 | 100,0 | 59,0 | 100,0 | 100,0 |
| SWA | 66,9 | 99,3 | 98,5 | 16,7 | 29,1 | 100,0 |
| TTT-LMM | 81,4 | 100,0 | 100,0 | 58,0 | 99,9 | 99,9 |

Paper (Bảng 10):

| Mô hình | Compression | (Noisy) ICR | Fuzzy ICR | Selective Copy | Memorization |
|---|---:|---:|---:|---:|---:|
| Transformer | 49,4 | 100,0 | 48,2 | 95,9 | 83,8 |
| Titans (LMM) | 49,6 | 100,0 | 49,7 | 99,4 | 83,5 |
