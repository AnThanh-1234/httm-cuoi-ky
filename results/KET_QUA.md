# Kết quả 3 thí nghiệm

File này được tạo bởi `python -m roadmap.ve_ket_qua` từ số liệu trong `results/tn*/`. Đừng sửa tay.

## TN1. Bảng 10: MAD (Kaggle T4)

![TN1](charts/tn1_mad.png)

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

## TN2. Bảng 4: ablation trên mô hình ngôn ngữ (Kaggle T4)

![TN2](charts/tn2_ablation.png)

Perplexity ↓ trên tập test (checkpoint chọn theo val). Dữ liệu như paper: FineWeb-Edu sample-10BT, tokenizer Llama 2 32K, 30M token train. Mô hình d_model 256 × 4 lớp, chuỗi train 1024; bộ nhớ θ ≤ 0,01, clip grad trạng thái bộ nhớ, đọc bộ nhớ theo token. Notebook `paper_table4_p1t` (LMM) và `paper_table4_p2t` (MAG, MAL, MAC).

| Biến thể | 1K | 2K | 4K | Paper |
|---|---:|---:|---:|---:|
| MAG | 114,4 | 120,0 | 114,8 | 25,70 |
| MAL | 115,6 | 121,2 | 116,8 | 25,91 |
| MAC | 118,8 | 122,8 | 119,2 | 26,67 |
| LMM | 127,6 | 133,2 | 129,1 | 27,01 |

## TN3. Bảng 1: pretrain mô hình ngôn ngữ (Modal H100)

![TN3](charts/tn3_ppl_do_dai.png)

Perplexity ↓ trên tập test FineWeb-Edu theo độ dài ngữ cảnh:

| Mô hình | 1K | 2K | 4K | 8K | 16K |
|---|---:|---:|---:|---:|---:|
| Transformer++ | 216,50 | 209,33 | 212,02 | 226,95 | 250,01 |
| Titans (MAG) | 197,89 | 192,07 | 194,70 | 203,18 | 207,34 |
| Titans (LMM) | 264,01 | 255,50 | 259,22 | 268,63 | 273,41 |
| Mamba-2 | 171,59 | 159,50 | 165,07 | 167,71 | 173,14 |
| DeltaNet | 185,51 | 172,57 | 176,22 | 179,17 | 183,64 |
| Gated DeltaNet | 150,44 | 139,68 | 144,70 | 146,03 | 151,04 |

Zero-shot trên 9 tác vụ (lm-evaluation-harness). Cột accuracy và Avg. tính theo %, Avg. là trung bình 8 cột accuracy:

| Mô hình | Wiki. ppl | LMB. ppl | LMB. acc | PIQA | Hella. | Wino. | ARC-e | ARC-c | SIQA | BoolQ | Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transformer++ | 2 053,59 | 1 681 236,16 | 0,00 | 52,72 | 25,20 | 52,09 | 28,28 | 23,21 | 34,03 | 37,83 | 31,67 |
| Titans (MAG) | 1 836,64 | 1 437 686,41 | 0,00 | 52,72 | 25,31 | 52,33 | 26,47 | 23,21 | 33,52 | 37,83 | 31,42 |
| Titans (LMM) | 2 629,78 | 1 987 838,25 | 0,00 | 52,67 | 25,22 | 51,07 | 26,98 | 23,12 | 34,34 | 37,83 | 31,40 |
| Mamba-2 | 1 635,22 | 1 253 242,23 | 0,00 | 52,67 | 24,99 | 50,51 | 27,02 | 24,66 | 34,75 | 38,93 | 31,69 |
| DeltaNet | 1 752,95 | 1 480 340,00 | 0,00 | 52,39 | 25,49 | 51,38 | 26,89 | 21,93 | 34,19 | 37,83 | 31,26 |
| Gated DeltaNet | 1 380,00 | 973 824,42 | 0,00 | 52,56 | 25,25 | 49,72 | 28,62 | 22,53 | 34,60 | 37,83 | 31,39 |
