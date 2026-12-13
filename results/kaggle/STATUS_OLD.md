# Kết quả các bản cũ (đến hết 12/12/2026)

Các thí nghiệm chạy **trước khi sửa cách đọc bộ nhớ theo token** (13/12). Ở các bản này bộ nhớ đọc bằng trọng số đầu chunk (như titans-pytorch), nên token trong cùng chunk không thấy nhau qua bộ nhớ. Bản mới nhất xem [STATUS.md](STATUS.md). Số liệu lấy từ JSON trong `results/kaggle/`.

## Tổng kết các bản cũ

| Mục | Bản | Kết quả của mình | Paper | Kết luận |
|---|---|---|---|---|
| Bảng 10 — MAD | LMM 200 epoch, đọc đầu chunk | LMM ≥ Transformer ở 2/6 tác vụ (Fuzzy 61,5; SelCopy 52,8 thấp) | Titans ≥ Transformer mọi tác vụ | ◐ Một phần |
| Bảng 4 — ablation | θ 0,01 + clip, 30M token | 27/36 cặp cùng thứ tự; Linear tốt hơn LMM | LMM tốt hơn mọi biến thể bỏ thành phần | ◐ Một phần |
| Bảng 4 — quy mô | 90M token, đọc đầu chunk | LMM vượt Linear ở 4K (104,8 vs 116,6) và 8K (112,3 vs 156,7) | LMM > Linear | ◐ Thuận ở chuỗi dài |
| Hình 3 — độ sâu | θ 0,01 + clip, 25M token | PPL@1K L_M 1→4: 80,8 / 92,7 / 128,7 / 94,7 | Càng sâu càng tốt | ❌ Ngược |
| Chẩn đoán grad | L_M 1–4 | L_M ≥ 2: grad nổ 1e10–1e19 → sửa bằng clip grad trạng thái bộ nhớ | — | — Chẩn đoán |

## Bảng 10 — MAD (độ chính xác %, test, mức dễ nhất, d128 × 2 lớp)

**Của mình:**

| Mô hình | Compression | ICR | Noisy ICR | Fuzzy ICR | Selective Copy | Memorization |
|---|---|---|---|---|---|---|
| Transformer (50 epoch) | 66,9 | 100,0 | 100,0 | 95,6 | 100,0 | 100,0 |
| SWA (50 epoch) | 66,9 | 99,3 | 98,5 | 16,7 | 29,1 | 100,0 |
| Titans LMM (50 epoch) | 58,6 | 97,9 | 97,3 | 56,0 | 52,8 | 9,7 |
| Titans LMM (200 epoch) | 83,3 | 97,9 | 97,4 | 61,5 | 52,8 | 100,0 |
| MAL (50 epoch) | 71,0 | 100,0 | 100,0 | 77,3 | 100,0 | 100,0 |
| TTT-LMM (50 epoch) | 62,1 | 100,0 | 100,0 | 52,6 | 99,8 | 35,7 |
| TTT-LMM (200 epoch) | 81,4 | 100,0 | 100,0 | 58,0 | 99,9 | 99,9 |

**Paper** (trung bình mọi mức khó; ICR và Noisy ICR chung một cột):

| Mô hình | Compression | (Noisy) ICR | Fuzzy ICR | Selective Copy | Memorization |
|---|---|---|---|---|---|
| Transformer | 49,4 | 100,0 | 48,2 | 95,9 | 83,8 |
| Gated DeltaNet | 44,8 | 100,0 | 32,5 | 96,2 | 81,7 |
| Titans (LMM) | 49,6 | 100,0 | 49,7 | 99,4 | 83,5 |

**Đồ thị** (của mình bên trái, paper bên phải; màu theo mô hình):

![Bảng 10 bản cũ](charts/old_t10.png)

**LMM 50 → 200 epoch:** Memorization 9,7 → 100, Compression 58,6 → 83,3; Selective Copy kẹt 52,8 ở cả hai (do đọc đầu chunk — 16 vị trí trả lời cùng chunk nhận cùng đầu ra).

![LMM 50 và 200 epoch](charts/old_t10_lmm.png)

Ảnh gốc trong paper (Table 10):

![Table 10](paper_figs/paper_table10.png)


## Bảng 4 — Ablation (PPL test @1K, ~20M tham số, 30M token FineWeb-Edu)

| Biến thể | PPL (θ 0,1) | PPL (θ 0,01) | PPL (θ 0,01 + clip) | Hạng của mình (bản clip) | PPL paper | Hạng paper |
|---|---|---|---|---|---|---|
| LMM | 142,7 | 138,0 | 137,2 | 8 | 27,01 | 4 |
| MAC | — | 117,3 | 117,7 | 3 | 26,67 | 3 |
| MAG | — | 113,1 | 114,4 | 1 | 25,70 | 1 |
| MAL | — | 116,7 | 116,2 | 2 | 25,91 | 2 |
| Linear | 127,3 | 126,1 | 126,1 | 4 | 28,49 | 6 |
| −Conv | 200,9 | 175,9 | 177,3 | 9 | 28,73 | 7 |
| −Momentum | 140,5 | 135,1 | 133,7 | 7 | 28,98 | 8 |
| −Decay | 128,6 | 128,7 | 128,7 | 5 | 29,04 | 9 |
| −Persistent | — | 133,8 | 133,3 | 6 | 27,63 | 5 |

_θ: trần lr của bộ nhớ (θ = cap·sigmoid). Bản clip thiếu biến thể nào thì dùng bản θ 0,01 để xếp hạng._

**Đồ thị — bản θ 0,1** (biến thể xếp theo hạng của paper; thanh ngắn hơn = tốt hơn):

![Bảng 4 θ 0,1](charts/old_t4_0.png)

**Đồ thị — bản θ 0,01** (biến thể xếp theo hạng của paper; thanh ngắn hơn = tốt hơn):

![Bảng 4 θ 0,01](charts/old_t4_1.png)

**Đồ thị — bản θ 0,01 + clip** (biến thể xếp theo hạng của paper; thanh ngắn hơn = tốt hơn):

![Bảng 4 θ 0,01 + clip](charts/old_t4_2.png)

Ảnh gốc trong paper (Table 4):

![Table 4](paper_figs/paper_table4.png)


## Bảng 4 — quy mô 90M token, đọc đầu chunk (PPL test)

| Biến thể | 1K | 2K | 4K | 8K |
|---|---|---|---|---|
| LMM | 89,9 | 109,3 | 104,8 | 112,3 |
| Linear | 85,8 | 105,2 | 116,6 | 156,7 |
| −Decay | 87,9 | 107,5 | 101,1 | 104,4 |

**Paper:** LMM 27,01 · Linear 28,49 · −Decay 29,04 (PPL); long context 92,7 · 85,3 · 85,6.

Bản này cho LMM thắng Linear ở chuỗi dài. Bản đọc theo token (13/12) xoá lợi thế này — xem STATUS.md.

![Bảng 4 quy mô bản cũ](charts/old_t4_scale.png)

## Hình 3 — Độ sâu bộ nhớ L_M (LMM d256 × 4 lớp, 25M token The Pile, PPL test)

**Bản θ 0,1:**

| L_M | 1K | 2K | 4K | 8K |
|---|---|---|---|---|
| 1 | 79,6 | 85,5 | 77,5 | 90,3 |
| 2 | 93,6 | 99,2 | 91,2 | 106,2 |
| 3 | 272,5 | 322,3 | 301,6 | 344,1 |
| 4 | 285,2 | 332,8 | 315,5 | 360,5 |

**Bản θ 0,01:**

| L_M | 1K | 2K | 4K | 8K |
|---|---|---|---|---|
| 1 | 80,7 | 85,9 | 77,8 | 90,9 |
| 2 | 87,4 | 95,1 | 86,9 | 100,9 |
| 3 | 134,8 | 153,3 | 141,4 | 161,0 |
| 4 | 3629,6 | 3149,7 | 3226,0 | 3478,9 |

**Bản θ 0,01 + clip:**

| L_M | 1K | 2K | 4K | 8K |
|---|---|---|---|---|
| 1 | 80,8 | 85,9 | 77,8 | 90,8 |
| 2 | 92,7 | 101,3 | 93,1 | 106,9 |
| 3 | 128,7 | 145,6 | 133,5 | 152,6 |
| 4 | 94,7 | 105,2 | 96,2 | 110,8 |

**Paper** (Figure 3a, 170M, ước lượng bằng mắt, PPL @2K): L_M 1 ≈ 16,0 · 2 ≈ 15,5 · 3 ≈ 15,3 · 4 ≈ 15,3 — càng sâu càng tốt.

**Xu hướng theo độ sâu** (thang log; bản θ 0,01 không clip: L_M 4 nổ tới 3630):

![Hình 3 bản cũ](charts/old_fig3_shape.png)

**PPL theo độ dài chuỗi** (bản θ 0,01 + clip cạnh paper):

![Hình 3 theo độ dài](charts/old_fig3.png)

Ảnh gốc trong paper (Figure 3):

![Figure 3](paper_figs/paper_fig3.png)


## Chẩn đoán grad theo độ sâu bộ nhớ

| L_M | Grad lớn nhất (không clip) | Bước NaN/inf | Loss cuối (không clip) | Loss cuối (clip) |
|---|---|---|---|---|
| 1 | 2,2e+00 | 0 | 6,3 | 6,3 |
| 2 | 4,0e+18 | 1 | 6,4 | 6,3 |
| 3 | 1,4e+19 | 22 | 6,7 | 6,3 |
| 4 | 1,7e+19 | 117 | 6,9 | 6,3 |

![Chẩn đoán grad](charts/grad_depth.png)

## Chẩn đoán Memorization (Bảng 10)

| Cấu hình (model:epoch:lr[:patch]) | Test | Epoch tốt nhất |
|---|---|---|
| lmm:50:1e-3 | 3,9% | 50 |
| lmm:200:1e-3 | 100,0% | 100 |
| lmm:200:1e-3:no_ttl | 100,0% | 80 |
| lmm:50:1e-3:conv_rand | 100,0% | 25 |
| lmm:200:1e-3:conv_rand | 100,0% | 40 |
| ttt_lmm:200:1e-3 | 98,8% | 200 |
| ttt_lmm:50:1e-3:conv_rand | 100,0% | 40 |
| mal:200:1e-3 | 100,0% | 40 |
| mal:50:1e-3:conv_rand | 100,0% | 25 |
| transformer:50:1e-3 | 100,0% | 40 |

![Memorization](charts/mem_probe.png)
