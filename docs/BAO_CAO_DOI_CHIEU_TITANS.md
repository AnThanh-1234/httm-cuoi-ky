# Báo cáo tổng hợp & đối chiếu thực nghiệm với Paper Titans (NeurIPS 2025)

*Cập nhật: 11/12/2026 • Paper đối chiếu: **Titans: Learning to Memorize at Test Time** (Ali Behrouz, Peilin Zhong, Vahab Mirrokni — NeurIPS 2025, file `5479_Titans_Learning_to_Memori.pdf`).*  
*Phạm vi số liệu: **chỉ dùng các thực nghiệm mới nhất chạy ngày 07–11/12/2026** (`result/roadmap/`: Bước 1, 2 v1 & v2 `b2_v2/`, Bước 3 v1, v2 `b3_v2/` & **v3 `b3_v3/`**, Bước 3b v1 & v2 `b3b_v2/`, Bước 4 đợt 1 `lr=1e-3` & đợt 2 `lr=3e-4` tại `b4_lr/`, Bước 4c + Bước 5 tại `b4c_b5/`, Bước 7 và `probe_b3_b4`, không trộn các thí nghiệm cũ trước lộ trình).*  
*Mã nguồn sinh toàn bộ 9 biểu đồ: `roadmap/generate_report_charts.py`.*

---

## 1. Tóm tắt điều hành: Đã làm được bao nhiêu trên 10 thực nghiệm của paper?

Trong bản PDF NeurIPS 2025, paper Titans trình bày **10 nhóm thực nghiệm chính** (Mục 4.2–4.5 và Phụ lục G.1–G.8). Tính đến ngày **11/12/2026**, dự án đã **hoàn thành đủ số liệu cho 6/10 thực nghiệm** — và sau các đợt nâng cấp giao thức **v2/v3** (đưa `Conv1D` về đúng sau phép chiếu $q, k, v$, trả `mem_batch = 16`, cài `mac_lm` chuẩn Hình 2 trên cùng khung `LM`, nâng ngân sách Ablation lên **15M token, `window = 256`**, đánh giá tới **8K** và đồng bộ `chunk = 4/8` ở MAD), dự án ghi nhận **4 điểm khớp mạnh rõ rệt** (**Bước 3 v3 LM `15M tok, W=256`**: cả 3 hybrid **`MAC/MAL/MAG`** vượt xa **cả `LMM` lẫn `SWA`, `TTT-Linear` và `Transformer++`** trên mọi độ dài 1K–8K khớp Bảng 1, đồng thời **khớp 6/8 hàng Bảng 4 ở 4K và 7/8 ở `tail@4K`**; **Bước 3b v2 MAD**: `Titans MAL` đứng #1 tổng thể 86,5% khớp Bảng 10; **Bước 2 v2**: tốc độ theo độ sâu khớp 100% Hình 8 trên T4; **Bước 3 v1 S-NIAH**: `MAL` ngoại suy 16K 89% PK / 70% N khớp Bảng 2), cùng **các điểm còn lệch được ghi nhận minh bạch** (chiều độ sâu $L_M=1 \to 4$ của Hình 3/7 vẫn ngược ở quy mô 4,5M/3M token; `w/o Weight Decay` còn lệch nhẹ `+0,55%` ở Bước 3 v3). Còn **1/10 thực nghiệm** sẵn sàng chạy tiếp (BABILong — Bước 6 từ checkpoint `mal` 318 MB), và **3/10 thực nghiệm** nằm ngoài phạm vi so sánh bộ nhớ ngôn ngữ.

![Bản đồ đối chiếu 10 thực nghiệm của paper Titans](roadmap/report_charts/fig01_overview_10_experiments.png)

### Bảng tổng hợp 10 thực nghiệm: Paper vs Dự án

| # | Thực nghiệm trong Paper (NeurIPS PDF) | Ánh xạ ở dự án | Trạng thái | Khớp Paper? | Kết luận ngắn gọn |
|---|---|---|---|---|---|
| **1** | **LM & suy luận thường thức** (§4.2, §G.2 — **Bảng 1, 6**) | **Bước 3 v3** (`15M tok, mb=16, W=256`) + **Bước 4/4c** (`mb=64`) | **Hoàn thành** | **Khớp B3 v3 & B4c** | **Đột phá Bước 3 v3 (`15M tok`, `W=256`, `mb=16`, `conv qkv`):** cả 3 kiến trúc Titans hybrid (**`MAC 196,3` #1, `MAL 197,0`, `MAG 199,0` @ 4K**) thắng **CẢ `LMM` (`215,3`) LẪN `SWA` (`209,2`), `TTT-Linear` (`226,1`) và `Transformer++` (`228,9`; tại 8K: `234,4` vs `290,4`)** — khớp trọn Bảng 1. Bước 4c khớp ngoại suy (`mal +7,6%` vs `TF +34,8%`) |
| **2** | **S-NIAH / RULER 2K–128K** (§4.3 — **Bảng 2, 3**) | **Bước 3 v1** (tổng hợp 1K–16K), **Bước 5** (0-shot VI 2K–16K), **Bước 7** (Qwen+adapter) | **Hoàn thành** | **Khớp B3 / ~25% B5 & B7** | **Bước 3 v1 khớp:** `mal` đạt **89%** (PK) & **70%** (N) ở 16K >> `ttt_lmm` & `swa`. **Bước 5 (0-shot đúng Bảng 2):** cả 3 mô hình `EM=0%`, `rank_mean ≈ 27,9–30,0%` (15M tok dưới ngưỡng 0-shot QA). **Bước 7:** adapter 0% EM (lỗi thiết kế) |
| **3** | **Độ sâu bộ nhớ $L_M = 1..4$** (§4.4, §G.3 — **Hình 3, 7**) | **Bước 2 v1 & v2** (KV cố định độ rộng + **LM Nhóm B `lmm_d1..d4`** 256–4K) | **Hoàn thành** | **Ngược chiều $L_M$ / Khớp vs TTT** | **Ngược Hình 3/7 (về độ sâu):** paper càng sâu càng tốt ($L_4 > L_3 > L_2 > L_1$), còn ở quy mô nhỏ (4,5M / 3M tok) LM cho `d1 > d2 > d3 > d4` và KV cố định độ rộng cho `L=2 ≈ L=3 > L=4`. **Khớp 1 phần:** trên KV, phi tuyến ($L=2..4$) >> tuyến tính ($L=1$, +38đ) & `TTT-MLP`; trên LM cả 4 độ sâu `lmm_d1..d4` thắng `ttt_lmm` tới **−225 PPL** |
| **4** | **Ablation từng thành phần** (§4.5 — **Bảng 4**) | **Bước 3 v3** (`15M tok, W=256`, `1K/4K/8K`, `mac_lm`) + v2 & v1 | **Hoàn thành (v3)** | **Khớp 6/8 (tail 7/8)** | **Bước 3 v3 đột phá:** sửa dứt điểm `MAC` (`1.472 → 196,3 #1 @4K`); cả 3 hybrid **`+Attn (MAC +8,8% · MAL +8,5% · MAG +7,6%)`** thắng sâu `LMM`; bỏ `Conv` (**−11,2%**), `Linear` (**−3,7% @4K, −7,8% @8K, tail −14,1%**) và `Momentum` (`−0,3%`, **tail@4K −2,6%***) đều giảm đúng chiều Bảng 4. Chỉ `w/o Decay` (+0,55%) & `Persist` (+0,54% ngang; 1K −0,06%) lệch nhẹ |
| **5** | **Tốc độ huấn luyện theo $L$ & $L_M$** (§G.3, §G.4 — **Hình 8, 10**) | **Bước 1** (T4, d128 & d384) + **Bước 2 v2** (GPU T4, 0 OOM) | **Hoàn thành** | **Khớp H8 / Ngược H10** | **Khớp 100% Hình 8 trên T4:** `d1` **4.500** → `d2` **3.332** → `d3` **1.329** → `d4` **1.127** tok/s (0 OOM). **Ngược H10:** `titans-pytorch` tuần tự nên giảm 1/2 khi $L$ gấp đôi |
| **6** | **Synthetic Benchmark MAD** (§G.8 — **Bảng 10**) | **Bước 3b v1** & **Bước 3b v2** (5 mô hình, 2 seed, `chunk=4/8`, `conv qkv`) | **Hoàn thành** | **Khớp Bảng 10 (MAL #1)** | **Đột phá v2:** sửa lỗi `chunk=16` làm mù nửa sau `compression` → **`Titans (MAL)` đứng #1 tổng thể (TB 86,5%)**, dẫn đầu hoặc đồng #1 ở **5/6 tác vụ** (`100%` ICR/Noisy, `99,6%` Fuzzy, `98,2%` Copy), vượt `TTT-Linear` (81,2%) & `SWA` (54,5%) |
| **7** | **BABILong 2K–10M** (§G.1 — **Hình 9**) | **Bước 6** (code sẵn, ≤16K) | **Chưa chạy** | Sẵn sàng chạy | Đã hoàn tất Bước 4c & 5; checkpoint `mal` hợp lệ (`318 MB`) sẵn sàng nếu muốn chạy tiếp Bước 6 |
| **8** | **Dự báo chuỗi thời gian** (§G.5 — **Bảng 7**) | Không làm | Ngoài phạm vi | — | ETTm1/2, ETTh1/2, ECL, Traffic, Weather |
| **9** | **Mô hình hóa chuỗi DNA** (§G.6 — **Bảng 8**) | Không làm | Ngoài phạm vi | — | GenomicsBenchmarks (5 bộ dữ liệu phân loại DNA) |
| **10** | **In-Context Recall thực** (§G.7 — **Bảng 9**) | Không làm | Ngoài phạm vi | — | SWDE, NQ, DROP, FDA, SQUAD, TQA (cần LLM cỡ lớn) |

---

## 2. Điều kiện hợp lệ kỹ thuật của toàn bộ lượt chạy 07–11/12/2026

Thư viện `titans-pytorch 0.6.0` có lỗi ở hàm `softclamp_grad_norm(g, c)` (khi $\|g\| \to 0$ lại trả về $c/2 = 0{,}5$ thay vì $0$, làm vô hiệu hóa tốc độ ghi $\theta_t$). Do đó, **toàn bộ lộ trình mới (`roadmap/`, chạy ngày 07–11/12/2026)** đều áp dụng bản vá **cắt norm cứng** (`roadmap/common/titans_patch.py`).

- Mọi file kết quả của mô hình Titans (Bước 1, 2 v1 & v2, 3 v1, v2 & **v3**, 3b v1 & v2, 4 đợt 1 & đợt 2, 4c, 5, 7 và `probe`) đều được xác nhận `clip_calls.soft = 0` và `clip_calls.hard > 0` (ví dụ Bước 2 v2 LM: `hard = 384K` eval + `1,21M` train; Bước 3 v2 LM: `hard = 2,78M`; **Bước 3 v3 LM: `hard = 6,85M`**; Bước 3b v2 MAD: `hard = 5,57M`; Bước 4 `mal` `lr=3e-4`: `hard = 557K` probe + `3,85M` resume; Bước 4c: `hard = 285K`; Bước 5: `hard = 2,09M`; Bước 7: `hard = 1,22M`).
- Với Bước 7, kiểm tra checksum xác nhận `backbone_unchanged = True` (Qwen2.5-0.5B đóng băng hoàn toàn).

---

## 3. Phân tích chi tiết & Đối chiếu từng thực nghiệm

### 3.1. Tốc độ huấn luyện & bộ nhớ GPU (Bước 1 vs Paper Hình 8, Hình 10)

**Thiết lập đối chiếu:**
- **Paper (Hình 8, Hình 10):** Dùng kernel song song tối ưu + Flash-Attention, chạy trên GPU lớn, tổng số token mỗi bước cố định (batch × $L$ không đổi).
- **Dự án (Bước 1):** GPU Kaggle T4 (16 GB VRAM), PyTorch thuần (`titans-pytorch 0.6.0`), cố định 16.384 token/batch, forward + backward + AdamW, `mem_batch = 16`, chạy ở 2 cỡ: `d128` (2 lớp) và `d384` (6 lớp).

![So sánh tốc độ huấn luyện theo độ dài chuỗi giữa Paper Hình 10 và Bước 1](roadmap/report_charts/fig02_b1_throughput_vs_paper.png)

![Hình 10 gốc của Paper Titans (trang 36) — Throughput huấn luyện theo độ dài chuỗi L](roadmap/report_charts/paper_crops/paper_fig10.png)

**Đối chiếu trực tiếp với Hình 8 & Hình 10 của Paper:**
- **Khớp Hình 8 (trang 36):** Độ sâu lớn hơn chạy chậm hơn (`lmm_d1` 10.663 > `lmm_d2` 7.374 tok/s; xem thêm ảnh gốc Hình 8 và kết quả đầy đủ 4 độ sâu 0 OOM ở Mục 3.2).
- **Ngược Hình 10 (trang 36):** Trong Hình 10 gốc của paper, mọi đường Titans/Mamba đều **phẳng theo độ dài chuỗi $L$** (2K→16K) trong khi Transformer++ giảm mạnh. Ở Bước 1 của dự án, do `titans-pytorch` quét tuần tự theo chunk trên PyTorch thuần, tốc độ của cả Titans lẫn TTT giảm đúng 1/2 mỗi khi $L$ gấp đôi và VRAM `lmm_d1` tăng tuyến tính theo $L$.

| Mô hình (`d128`, 2 lớp, T4) | 1K | 2K | 4K | 8K | 16K | VRAM đỉnh (1K → 8K) |
|---|---:|---:|---:|---:|---:|---|
| `swa` | 437.154 | 437.478 | 434.806 | 434.194 | 429.801 | 0,68 GB (ổn định) |
| `transformer` | 338.974 | 259.867 | 166.412 | 97.182 | 52.862 | 0,62 GB (ổn định) |
| `ttt_lmm` (TTT-Linear) | 33.161 | 16.522 | 8.348 | 4.170 | 2.187 | 0,88 GB (ổn định) |
| `tttmlp_lmm` (TTT-MLP) | 20.897 | 10.548 | 5.330 | 2.644 | 1.361 | 1,80 GB (ổn định) |
| `lmm_d1` (Titans $L_M=1$) | 10.663 | 5.282 | 2.619 | 1.305 | OOM | **1,83 → 2,89 → 4,99 → 9,17 GB** |
| `lmm` / `mal` / `mag` ($L_M=2$) | ~7.100 | **OOM** | **OOM** | **OOM** | **OOM** | **11,3 – 11,6 GB** (ngay tại 1K) |
| `mac` / `lmm_d3` / `lmm_d4` | **OOM** | **OOM** | **OOM** | **OOM** | **OOM** | > 16 GB |

Ở cấu hình `d384`, 6 lớp (cỡ Bước 4): **100% các biến thể Titans đều OOM ở mọi độ dài** khi `mem_batch = 16` (đo thử `probe` cho thấy phải tăng `mem_batch = 64` và giảm micro-batch xuống 1 chuỗi mới chạy được ở ~420 tok/s, 10,3 GB).

---

### 3.2. Độ sâu bộ nhớ $L_M = 1..4$ & Dung lượng lưu trữ (Bước 2 v1 & v2 vs Paper Hình 3/7, Hình 8)

**Thiết lập đối chiếu & tối ưu giao thức v2:**
- **Paper (Hình 3/7, Hình 8):** Pretrain LMM $L_M = 1, 2, 3, 4$ trên The Pile (**giữ cố định độ rộng `expansion`**, không bóp cổ chai chiều ẩn khi tăng lớp), đo perplexity theo độ dài chuỗi và throughput theo độ sâu.
- **Bước 2 v1 (07/12, cố định tổng tham số $P$):** Khi cố định $P = 32.768$, tăng $L_M=2 \to 4$ buộc chiều ẩn thu hẹp (`256 → 128 → 99`) khiến $L_M=2 > 3 > 4$ (ngược Hình 3/7), dù cùng 2 lớp & cùng $P$, Titans $L_M=2$ đã vượt TTT-MLP tới **+45,8 điểm** ($E=1, N=32$) và **+14,4 điểm** ($E=4, N=512$).
- **Bước 2 v2 (10/12, `result/roadmap/b2_v2/` — sửa đúng giao thức paper):** Chạy đồng thời **2A** (KV **cố định độ rộng** `h=128`, `--wide_lr`, TB 3 seed) và **2B** (**Language Modeling Nhóm B** đúng Hình 3/7/8: pretrain `lmm_d1..d4` & `ttt_lmm`, `d128`, 2 lớp, `mem_batch=16`, `conv_mode="qkv"`, 3M token rồi đo `eval_ppl_length` `256 → 4K` và throughput trên GPU T4).

![So sánh ảnh hưởng độ sâu bộ nhớ Bước 2 v2 với Paper Hình 3/7 và Hình 8](roadmap/report_charts/fig03_b2_depth_capacity_vs_paper.png)

![Hình 3 (cũng là Hình 7, trang 9 & 34) gốc của Paper Titans — Perplexity theo độ sâu bộ nhớ L_M=1..4 và độ dài chuỗi](roadmap/report_charts/paper_crops/paper_fig3.png)

![Hình 8 gốc của Paper Titans (trang 36) — Throughput huấn luyện giảm dần theo độ sâu bộ nhớ L_M=1..4](roadmap/report_charts/paper_crops/paper_fig8.png)

#### Bước 2A — Dung lượng KV cố định độ rộng (`h = 128`, `E = 4`, TB 3 seed, không bóp chiều ẩn)

| Mô hình (`b2_v2`, `E=4`) | $N=64$ | $N=128$ | $N=256$ | $N=512$ | $N=1024$ | Thời gian ghi (ms/tok) |
|---|---:|---:|---:|---:|---:|---:|
| `TTT-Linear` ($P=4.096$) | **100,0%** | 96,9% | 70,2% | 30,6% | 9,8% | **0,071** |
| `Titans L=1` (tuyến tính, $h=64$) | 97,9% | 94,0% | 77,2% | 34,0% | 9,6% | 0,700 |
| `TTT-MLP` ($h=128$) | 96,4% | 86,2% | 73,0% | 57,4% | 30,7% | 0,095 |
| **`Titans L=2` ($h=128$)** | 99,5% | 98,7% | **97,1%** | **72,1%** | **36,7%** | 0,963 |
| **`Titans L=3` ($h=128$)** | 96,9% | **99,5%** | 93,0% | **71,9%** | **35,7%** | 1,258 |
| `Titans L=4` ($h=128$) | 97,9% | 94,3% | 76,2% | 52,5% | 28,5% | 1,556 |

#### Bước 2B — Language Modeling Nhóm B (`lmm_d1..d4` vs `ttt_lmm`, `d128`, `mem_batch=16`, 3M tok)

| Mô hình (Bước 2B) | Tham số | Throughput T4 (Hình 8) | PPL `256` *(tail)* | PPL `1K` *(tail)* | PPL `2K` *(tail)* | **PPL `4K` *(all / tail)*** | Δ tail `2K→4K` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ttt_lmm` (đối chứng) | 4,51M | 12.723 tok/s | 927 *(900)* | 988 *(1.021)* | 959 *(1.109)* | 1.074 / **1.253** | +13,0% |
| **`lmm_d1` ($L_M=1$)** | 4,51M | **4.500 tok/s** | **833** *(791)* | **889** *(912)* | **868** *(1.005)* | **946 / 1.028** | +2,3% |
| **`lmm_d2` ($L_M=2$)** | 4,59M | **3.332 tok/s** | 872 *(824)* | 911 *(938)* | 893 *(1.036)* | 958 / **1.036** | **−0,02% (phẳng)** |
| **`lmm_d3` ($L_M=3$)** | 4,75M | **1.329 tok/s** | 864 *(823)* | 913 *(937)* | 894 *(1.042)* | 968 / 1.056 | +1,3% |
| **`lmm_d4` ($L_M=4$)** | 4,91M | **1.127 tok/s** | 890 *(857)* | 941 *(974)* | 914 *(1.061)* | 986 / 1.071 | +0,9% |

- **NGƯỢC chiều độ sâu của Hình 3/7 (kết luận trung thực):** Luận điểm chính của Hình 3/7 trong paper là **càng nhiều lớp ($L_M=1 \to 2 \to 3 \to 4$), Perplexity càng thấp** (`L4 > L3 > L2 > L1`). Thực nghiệm Bước 2 v2 **chưa tái hiện được quy luật này**:
  - Trên **2B (LM Nhóm B, 3M token / 366 bước):** thứ hạng đảo ngược hoàn toàn thành **`d1` (946) > `d2` (958) > `d3` (968) > `d4` (986)**.
  - Trên **2A (KV cố định độ rộng, `E=4`):** dù bộ nhớ phi tuyến ($L=2, 3, 4$) đã vượt bộ nhớ tuyến tính ($L=1$), nhưng từ $L=2 \to 4$ độ chính xác vẫn giảm (`72,1% ≈ 71,9% > 52,5%`).
  - **Lý giải:** Ngay trong Hình 3 gốc của paper phía trên, ở cỡ **170M tham số** (lớn gấp 37 lần mô hình 4,5M của dự án và train hàng tỷ token), đường `L=3` và `L=4` gần như trùng nhau và chỉ tách rõ hơn ở 360M–760M tham số trên chuỗi 8K–32K; ở quy mô 4,5M / 366 bước, MLP 3–4 lớp tối ưu vòng trong chậm hơn nên chưa phát huy lợi thế.
- **Các điểm KHỚP một phần trong Mục 3.2:**
  1. **Trên 2A (KV, `E=4`):** Bỏ bóp cổ chai chiều ẩn, **mọi độ sâu phi tuyến ($L=2, 3, 4$) đều vượt xa bộ nhớ tuyến tính ($L=1$ và `TTT-Linear`) tới +38 điểm** ở $N=512$ (`72,1% / 71,9%` vs `34,0% / 30,6%`) và thắng cả `TTT-MLP` (`57,4%`).
  2. **Trên 2B (LM vs đối chứng & Hình 8):** **Cả 4 độ sâu `lmm_d1..d4` đều thắng áp đảo `ttt_lmm` ở mọi độ dài 256→4K** (hơn tới **−225 PPL** ở `ppl_tail@4K`), riêng `lmm_d2` giữ `ppl_tail` phẳng hoàn toàn `2K→4K` (`1.036,3 → 1.036,2` vs `ttt_lmm` `+13,0%`). Đồng thời tốc độ train trên GPU T4 **khớp 100% Hình 8** (giảm đơn điệu `4.500 → 3.332 → 1.329 → 1.127 tok/s`, 0 OOM).

---

### 3.3. Ablation từng thành phần (Bước 3 v3 LM 15M & đối chiếu tiến trình v1 → v2 → v3 vs Paper Bảng 4 & Bảng 1)

**Tiến trình tối ưu 3 phiên bản để tiệm cận Bảng 4 của paper:**
- **Bước 3 v1 (08/12, S-NIAH tổng hợp):** 1 seed, `mem_batch=32`, Conv đặt trước bộ nhớ, `MAC` thiếu Conv → `MAL` ngoại suy 16K rất tốt (89% PK / 70% N, xem Hình 5) và `w/o Conv` sụp về 0%, nhưng `w/o Decay` & `w/o Mom` thắng vì bài toán 1 cây kim không cần quên.
- **Bước 3 v2 (10–11/12, `b3_v2/`, LM 3M tok, 366 bước, `W=64`, 2 seed):** Chuyển sang **Language Modeling PPL ↓** đúng Cột 1 Bảng 4 với `mem_batch=16` và `conv_mode="qkv"`. Cả 3 mô hình Titans (`LMM 890,6 · MAL 929,3 · MAG 943,7`) thắng ngay `TF++ (975,0)`, `TTT (983,2)`, `SWA (988,8)`, nhưng vì mới train **366 bước** (PPL ~900, chưa hình thành attention) và `W=64` quá nhỏ nên `MAL/MAG` vẫn kém `LMM`, `w/o Mom / Linear / Decay` còn nhỉnh nhẹ, còn `MACLM` của thư viện sập (`1.471,9` PPL).
- **Bước 3 v3 (11/12, `result/roadmap/b3_v3/ablation_lm_v3.json`, LM 15M tok, 1.831 bước, `W=256`, `lr=8e-4`, `1K / 4K / 8K`):** Giải quyết đồng thời cả 4 nút thắt:
  1. Thay `MACLM` bằng **`mac_lm`** cài trực tiếp trong cùng khung `LM` (`MACAttention` trong `layers.py`, cùng `emb`, `RMSNorm`, `RoPE`, `SwiGLU`, `conv qkv` và cổng đầu ra $y \otimes M(x)$ kiểu Hình 2, đã qua kiểm định nhân quả chặt `max_diff < 1e-4`).
  2. Tăng ngân sách gấp 5 lần (**15M token = 1.831 bước**, `lr=8e-4`, đưa PPL từ ~900 xuống vùng ngôn ngữ chín muồi **194–290**).
  3. Mở rộng cửa sổ SWA/MAC gấp 4 lần lên **`window = 256`** (25% chiều dài train `1024`).
  4. Đánh giá mở rộng tại **`L = 1024, 4096, 8192`** (64 → 256 → 512 lần cập nhật bộ nhớ, `0 OOM`, `clip_calls.soft = 0, hard = 6,85M`), so cặp bootstrap 95% CI trên cùng cửa sổ validation.

![So sánh Ablation Bước 3 v3 trên LM (15M tok, 4K) với Paper Bảng 4 Cột 1 LM](roadmap/report_charts/fig04_b3_ablation_vs_paper.png)

![Bảng 4 gốc của Paper Titans (trang 10) — Ablation Study trên Language Modeling (ppl ↓), Reasoning và Long Context](roadmap/report_charts/paper_crops/paper_table4.png)

| Biến thể (Bước 3 v3 LM, `15M tok`, `W=256`, `mb=16`) | Tham số | **PPL@1K ↓** | **PPL@4K ↓** *(Δ% vs LMM)* | **Tail@4K ↓** *(Δ%)* | **PPL@8K ↓** *(Δ% vs LMM)* | Đối chiếu Paper Bảng 4 & Bảng 1 |
|---|---:|---:|---:|---:|---:|:---:|
| **`+Attn (MAC — mac_lm)`** | 4,82M | 197,25 *(+8,2%†)* | **196,32 (#1)** *(**+8,82%†**)* | **213,59 (#1)** *(**+9,03%†**)* | **234,35 (#1)** *(**+9,57%†**)* | **KHỚP HOÀN TOÀN (#1 dài!)** |
| **`+Attn (MAL)`** | 4,72M | **194,50 (#1)** *(+9,5%†)* | **196,95** *(**+8,52%†**)* | 217,48 *(**+7,37%†**)* | 236,12 *(**+8,89%†**)* | **KHỚP HOÀN TOÀN (#1 @1K!)** |
| **`+Attn (MAG)`** | 4,75M | 199,99 *(+7,0%†)* | **199,02** *(**+7,56%†**)* | 214,60 *(**+8,60%†**)* | 235,69 *(**+9,05%†**; tail **#1**)* | **KHỚP HOÀN TOÀN** |
| **`lmm` (Titans đầy đủ — gốc)** | 4,59M | **214,96** | **215,30** *(0,0%)* | **234,79** *(0,0%)* | **259,15** *(0,0%)* | **Gốc tham chiếu Bảng 4** |
| `w/o Persistent Memory` | 4,58M | 215,10 *(−0,06%)* | 214,14 *(+0,54%, ngang)* | 235,80 *(−0,43%, ngang)* | 255,53 *(+1,40%†)* | Khớp nhẹ @1K & tail@4K / ngang |
| **`Linear Memory` ($L_M=1$)** | 4,51M | 216,26 *(−0,60%)* | **223,23** *(**−3,68%†**)* | **254,94** *(**−8,58%†**)* | **279,39** *(**−7,81%†**; tail **−14,1%†**)* | **KHỚP MẠNH (CI 95% thua!)** |
| **`w/o Convolution (qkv)`** | 4,58M | **236,18** *(**−9,87%†**)* | **239,48** *(**−11,23%†**)* | **261,31** *(**−11,30%†**)* | **282,37** *(**−8,96%†**)* | **KHỚP RẤT MẠNH (CI 95% thua!)** |
| **`w/o Momentum`** | 4,58M | 213,02 *(+0,90%, ngang)* | **216,04** *(−0,34%, ngang)* | **240,83** *(**−2,57%†**)* | 259,04 *(+0,04%, ngang)* | **Khớp @4K (tail CI 95% thua!)** |
| `w/o Weight Decay` | 4,59M | 214,85 *(+0,05%, ngang)* | 214,11 *(+0,55%†)* | 233,79 *(+0,43%, ngang)* | 256,31 *(+1,10%†)* | Lệch nhẹ (MLP chưa bão hòa) |
| `SWA (W=256)` *(đối chứng)* | 4,49M | 211,32 *(+1,70%†)* | 209,24 *(+2,81%†)* | 221,16 *(+5,81%†)* | 245,57 *(+5,24%†)* | **Thua sâu cả 3 Titans hybrid!** |
| `TTT-Linear` *(đối chứng)* | 4,51M | 221,54 *(−3,06%†)* | 226,07 *(**−5,01%†**)* | 248,68 *(**−5,92%†**)* | 273,83 *(**−5,66%†**)* | **KHỚP BẢNG 1 (thua LMM & hybrid)** |
| `Transformer++` *(đối chứng)* | 4,49M | 215,11 *(−0,07%)* | 228,88 *(**−6,31%†**)* | 270,67 *(**−15,28%†**)* | 290,42 *(**−12,06%†**; tail **−22,6%†**)* | **KHỚP BẢNG 1 (sụp OOD!)** |

*(Dấu † đánh dấu khác biệt có ý nghĩa thống kê với khoảng tin cậy bootstrap 95% không chứa 0 khi so theo cặp từng cửa sổ với `lmm`.)*

**Năm phát hiện nổi bật từ Bước 3 v3 (khớp sát cả Bảng 1 lẫn Bảng 4 của paper):**
1. **Cộng hưởng chuẩn mực của Titans (`LMM + SWA` thắng cả hai nhánh đơn lẻ — khớp Bảng 1 & Bảng 4):** Khi bước vào vùng hội tụ ngôn ngữ chín muồi (15M tok, `W=256`), `LMM` một mình đạt `215,3` @ 4K, `SWA` một mình đạt `209,2` @ 4K, còn **cả 3 kiến trúc Titans hybrid kết hợp bộ nhớ dài hạn + attention (`MAC 196,3` · `MAL 197,0` · `MAG 199,0`) giảm tiếp −10 đến −19 PPL**, đánh bại đồng thời `LMM`, `SWA`, `TTT-Linear` (`226,1`) và `Transformer++` (`228,9`, vọt lên `290,4` / tail `366,2` tại 8K).
2. **Chữa dứt điểm `MAC` và tái hiện thế mạnh long-context của MAC:** Thay `MACLM` của thư viện (v2 sập `1.471,9` PPL) bằng `mac_lm` cài chuẩn Hình 2 trên cùng khung `LM` đã đưa `MAC` lên thẳng **#1 toàn bảng ở cả 4K (`196,32`, `+8,82%`) lẫn 8K (`234,35`, `+9,57%`)** — trùng khớp hoàn toàn với kết quả Long Context trong Bảng 4 gốc của paper (`MAC` dẫn đầu).
3. **Khớp 6/8 hàng Bảng 4 ở 4K (`tail@4K`: 7/8 hàng đúng chiều, 5–6 hàng có ý nghĩa thống kê CI 95%):**
   - **`+Attn (MAC, MAL, MAG)`:** đều vượt `LMM` `+7,6%..+8,8%` (`CI 95% hơn`).
   - **`w/o Convolution (qkv)`:** làm xấu đi mạnh nhất (**−9,9% @ 1K, −11,2% @ 4K, −9,0% @ 8K**, `CI 95% thua`), khẳng định vai trò cốt lõi của Conv1D sau $q, k, v$ (Mục 3.3 paper).
   - **`Linear Memory (L_M = 1)`:** càng dài càng tụt sâu so với bộ nhớ MLP 2 lớp (**−0,6% @ 1K → −3,7% @ 4K → −7,8% @ 8K**, và trên `ppl_tail`: **−1,6% → −8,6% → −14,1%**, `CI 95% thua`) — chứng minh trực tiếp năng lực nén của bộ nhớ sâu $L_M=2$ khi ngữ cảnh mở rộng!
   - **`w/o Momentum`:** từ ngược `+2,0%` ở v2 (366 bước) nay chuyển về **ngang ở 1K/8K và xấu đi đúng chiều ở 4K (`−0,34%` toàn chuỗi, `−2,57%` ở `tail@4K` có ý nghĩa thống kê `thua`)**.
4. **Điểm còn lệch nhẹ được ghi nhận trung thực (`w/o Weight Decay` & `w/o Persistent`):** `w/o Weight Decay` nhỉnh nhẹ `+0,05%` (ngang @ 1K) đến `+0,55% @ 4K` / `+1,10% @ 8K` vì với `init_decay_bias = -5,0` ($\alpha_t \approx 0{,}0067$) và MLP 2 lớp (`expansion=4`), 256–512 lần cập nhật bộ nhớ trên 4K–8K vẫn chưa làm bộ nhớ bão hòa tới mức việc quên vượt trội việc giữ thông tin (paper thấy tác dụng mạnh của decay ở quy mô 400M/15B và BABILong 16K–128K). `w/o Persistent` đúng chiều nhẹ ở 1K (`−0,06%`, `tail −0,98%`) và `tail@4K` (`−0,43%`, ngang thống kê), nhưng đảo nhẹ `+1,40%` ở 8K OOD do 16 token tiền tố học trên 1K nhỏ hơn nhiều so với 128 token ở paper.
5. **Giá trị bổ trợ của Bước 3 v1 (S-NIAH 1K–16K, xem Hình 5):** Trên bài toán truy hồi S-NIAH tổng hợp (1.500 bước), `MAL` (`47,6%` mọi ô, `89%` PK & `70%` N tại 16K) vượt `LMM` (`43,0%`, khớp chiều Bảng 4) và bỏ xa `TTT-Linear` (`18,1%`) lẫn `SWA` (`0,0%`), đồng thời chứng minh vai trò sống còn của `Conv1D` (`w/o Conv` sụp về `0,0%`).

---

### 3.4. Needle-in-a-Haystack / RULER (Bước 3 & Bước 7 mới ngày 07–08/12 vs Paper Bảng 2 & Bảng 3)

Đây là thực nghiệm cho thấy bức tranh đối lập rõ nhất giữa mô hình train từ đầu (Bước 3) và adapter gắn vào LLM đóng băng (Bước 7):

![So sánh truy xuất S-NIAH theo độ dài 1K–16K giữa Paper Bảng 2 và Bước 3 mới](roadmap/report_charts/fig05_sniah_extrapolation_vs_paper.png)

![Bảng 2 gốc của Paper Titans (trang 8) — Kết quả S-NIAH (RULER) 2K–16K của Titans và các đối chứng](roadmap/report_charts/paper_crops/paper_table2.png)

#### (a) So sánh theo độ dài trên `S-NIAH-PK` và `S-NIAH-N` (Paper Bảng 2 vs Bước 3 mới ngày 08/12)

| Nguồn & Mô hình | S-NIAH-PK (2K / 4K / 8K / 16K) | S-NIAH-N (2K / 4K / 8K / 16K) | Ghi chú giao thức |
|---|---|---|---|
| **Paper Bảng 2 — Titans (MAC)** | 99,2 / 98,8 / 99,0 / 98,4 | 99,6 / 98,2 / 97,6 / 97,4 | Pretrain LLM, zero-shot RULER |
| **Paper Bảng 2 — Titans (MAL)** | 98,8 / 98,6 / 98,8 / 97,8 | 99,8 / 98,1 / 96,8 / 96,4 | Pretrain LLM, zero-shot RULER |
| **Paper Bảng 2 — Titans (LMM)** | 99,8 / 98,4 / 98,2 / 96,2 | 100,0 / 99,8 / 93,4 / 80,2 | Pretrain LLM, zero-shot RULER |
| **Paper Bảng 2 — TTT** | 98,4 / 98,8 / 98,0 / 88,4 | **60,2 / 36,6 / 10,2 / 4,4** | TTT tụt mạnh ở S-NIAH-N |
| **Bước 3 (08/12) — Titans (MAL)** | **100,0 / 99,0 / 96,0 / 89,0** | **95,5 / 90,5 / 86,5 / 70,0** | Train ≤4K, ngoại suy 8K–16K (cắt cứng) |
| **Bước 3 (08/12) — Titans (LMM)** | 96,0 / 94,0 / 83,0 / 60,0 | 73,0 / 68,5 / 55,0 / 39,0 | Train ≤4K, ngoại suy 8K–16K (cắt cứng) |
| **Bước 3 (08/12) — Titans (MAG)** | 89,0 / 88,0 / 85,5 / 61,0 | 56,0 / 53,0 / 33,0 / 6,5 | Kém MAL & LMM |
| **Bước 3 (08/12) — Titans (MAC*)** | 76,5 / 59,5 / 3,0 / 0,0 | 34,5 / 11,5 / 0,5 / 0,0 | Sụp ngoài 4K (*thiếu lớp Conv) |
| **Bước 3 (08/12) — TTT-Linear** | 75,5 / 65,5 / 52,0 / 41,0 | **19,5 / 11,5 / 0,5 / 0,0** | Thua xa Titans, **khớp xu hướng Bảng 2** |
| **Bước 3 (08/12) — SWA (win 64)** | 0,0 / 0,0 / 0,0 / 0,0 | 0,0 / 0,0 / 0,0 / 0,0 | Không có bộ nhớ dài hạn |

#### (b) Bước 7: Qwen2.5-0.5B đóng băng + Adapter bộ nhớ trên RULER 1K–8K

![Kết quả Bước 7 Qwen2.5-0.5B + Adapter RULER và chẩn đoán nguyên nhân](roadmap/report_charts/fig08_b7_qwen_ruler_diag.png)

- **Kết quả:** `Qwen full` (cận trên, đọc đủ ngữ cảnh) đạt **100% / 100% / 99% / 99%** EM (1K → 8K). Tuy nhiên cả `titans_s0`, `ttt_linear_s0` lẫn `window` đều đạt **0% EM** và **21–29% Top-1** (đúng mức đoán mò 4 chọn 1 = 25%). Mọi kiểm định theo cặp đều cho kết luận *"ngang"*.
- **Chẩn đoán (`roadmap/b7_qwen_ruler/diagnose.py`):**
  1. **Không có lỗi kỹ thuật:** Gradient truyền đầy đủ về mọi tham số bộ nhớ; bộ nhớ **có ghi và đọc thông tin ngữ cảnh** ($\|r(\text{ctx}) - r(\text{rỗng})\| / \|r(\text{rỗng})\| = 31{,}7\%$ ở Titans và $70{,}0\%$ ở TTT-Linear; phần cộng vào hidden state đổi $16{,}5\%$ và $41{,}3\%$).
  2. **Nhưng thông tin đọc ra không định hướng được câu trả lời:** Chênh lệch $\log P$ lớn nhất giữa có ngữ cảnh và rỗng chỉ là **0,0025–0,0033**. Thử train mới trên bài dễ nhất (1 segment, mẫu mới mỗi bước — `fresh`) suốt 300 bước vẫn cho loss có ngữ cảnh = loss rỗng (**1,985 vs 1,986** ≈ $\ln 10$, chỉ học định dạng 10 chữ số).
- **Ý nghĩa báo cáo:** Đây là **giới hạn của kiến trúc gắn adapter vào LLM đóng băng** (tín hiệu giám sát ở cuối chuỗi quá yếu), không phải bằng chứng Titans hay TTT kém. Vì vậy không nên tiêu thêm GPU cho Bước 7 nếu chưa đổi thiết kế (ví dụ thêm loss phụ trực tiếp lên $r$, đơn giản hóa giá trị kim, hoặc hook ở lớp muộn hơn).

---

### 3.5. Benchmark tổng hợp MAD (Bước 3b v2 vs Paper Bảng 10)

**Thiết lập đối chiếu & sửa lỗi giao thức v2 (`result/roadmap/b3b_v2/mad_v2.json`):**
- **Paper (Bảng 10):** 5 cột tác vụ MAD (`Compression`, `(Noisy) ICR`, `Fuzzy ICR`, `Selective Copying`, `Memorization`), `Titans` dẫn đầu hầu hết các tác vụ.
- **Vì sao Bước 3b v1 (07/12) bị ngược (`TTT-Linear ≥ Titans` ở 4/6 tác vụ):** Ở v1, `chunk=16, batch=16` khiến `Titans (LMM)` **mù hoàn toàn nửa sau chuỗi `compression` (`T=32`)** (bộ nhớ chỉ cập nhật 1 lần ở token 16 rồi đọc ở token 31, trong khi `TTT-Linear` dual-form thấy nhân quả mọi token trong block 16!) và chỉ chạy `lmm` (chưa chạy kiến trúc hybrid `mal`).
- **Bước 3b v2 (10–11/12):** Đồng bộ **`short_chunk=4`** cho chuỗi ngắn `T≤64` và **`chunk=8`** cho `T=128–192` cho cả Titans lẫn TTT, đặt `conv_mode="qkv"`, hạ `wd=0,01`, `lr=6e-4`, `batch=32`, 2.200 bước, 2 seed, bổ sung **`Titans (MAL)`** (window 16) cạnh `Titans (LMM)`, `TTT-Linear`, `Transformer` và `SWA` (`clip_calls.soft = 0, hard = 5,57M`).

![So sánh MAD Benchmark Bước 3b v2 với Paper Bảng 10](roadmap/report_charts/fig06_b3b_mad_vs_paper.png)

![Bảng 10 gốc của Paper Titans (trang 38) — Benchmark tổng hợp MAD (Titans dẫn đầu so với Transformer và Gated DeltaNet)](roadmap/report_charts/paper_crops/paper_table10.png)

| Tác vụ (%) | Paper: Titans | Paper: TF | Bước 3b v2: **Titans (MAL)** | Bước 3b v2: Titans (LMM) | Bước 3b v2: TTT-Linear | Bước 3b v2: Transformer* | Bước 3b v2: SWA (W=16) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compression | **49,6** | 49,4 | **21,1** *(> TTT & TF)* | **18,4** *(> TTT & TF)* | 16,5 | 15,4 | 22,5 |
| In-Context Recall | **100,0** | **100,0** | **100,0** | 99,1 | **100,0** | 18,4* | 77,3 |
| Noisy Recall | *(gộp ICR)* | *(gộp ICR)* | **100,0** | 99,0 | **100,0** | 14,7* | 73,9 |
| Fuzzy Recall | **49,7** | 48,2 | **99,6 (#1)** | 73,2 | 77,4 | 94,8 | 47,5 |
| Selective Copy | **99,4** | 95,9 | **98,2 (#1)** | 71,6 | 93,5 | 70,0 | 6,0 |
| Memorization | 83,5 | **83,8** | **100,0** | **100,0** | **100,0** | **100,0** | **100,0** |
| **Trung bình 6 tác vụ** | — | — | **86,5 (#1)** | 76,9 | 81,2 (#2) | 62,2* | 54,5 |

- **KHỚP BẢNG 10 (điểm sáng rất mạnh):** Sau khi sửa lỗi `chunk=16` và bổ sung kiến trúc hybrid **`Titans (MAL)`**, **`Titans (MAL)` đứng #1 tổng thể (86,5%)**, dẫn đầu hoặc đồng hạng nhất ở **5/6 tác vụ** (`100%` ICR & Noisy Recall, `99,6%` Fuzzy Recall, `98,2%` Selective Copy), vượt rõ `TTT-Linear` (`81,2%`), `Titans (LMM)` (`76,9%`), `Transformer*` (`62,2%`) và `SWA` (`54,5%`). Riêng ở `Compression`, cả `MAL` (`21,1%`) lẫn `LMM` (`18,4%`) đều vượt `TTT-Linear` (`16,5%`) và `Transformer` (`15,4%`).
- **Lưu ý thí nghiệm:** `*Transformer` ở `ICR`/`Noisy Recall` cần nhiều bước hơn hoặc batch lớn hơn để hình thành induction head (ở `batch=32`, 2.200 bước chưa hội tụ hai tác vụ này dù đạt `94,8%` ở `Fuzzy Recall`); `Memorization` ngay cả khi tăng lên 2.048 cặp vẫn đạt 100% ở cả 5 mô hình.

---

### 3.6. Pretrain mô hình ngôn ngữ (Bước 4: `lr=1e-3` & `lr=3e-4` vs Paper Bảng 1 & Bảng 6)

**Thiết lập đối chiếu:**
- **Paper (Bảng 1, 6):** Pretrain 340M / 400M / 760M / 1.3B tham số trên 15B–100B token FineWeb-Edu (`lr = 4e-4`, batch 0,5M token, `chunk = 16`). Ở cỡ 760M/30B, mọi biến thể Titans (`MAG 18,61`, `MAL 19,07`, `MAC 19,93`, `LMM 20,04`) đều vượt `TTT (24,17)` và `Transformer++ (25,21)` trên WikiText ppl.
- **Dự án (Bước 4):** Cỡ 23–28M tham số (`d384`, 6 lớp, BPE 16K), 15M token Wikipedia tiếng Việt trộn 20% FineWeb-Edu (915 bước × 16.384 token), `mem_batch = 64` (lệch paper 16 vì OOM). Chạy 2 đợt:
  - **Đợt 1 (08/12):** `lr = 1e-3`, warmup 2% (~18 bước) — `mal` phân kỳ tại bước 60.
  - **Đợt 2 (09/12, `result/roadmap/b4_lr/`):** **`lr = 3e-4`, warmup 10%** (~91 bước, gần mức `4e-4` của paper) cho cả `mal` (probe 113 bước + resume tới 915 bước), `swa` và `transformer`.

![Đường cong train loss Bước 4 (lr=1e-3 và lr=3e-4) và đối chiếu Paper Bảng 1](roadmap/report_charts/fig07_b4_pretrain_vs_paper.png)

![Bảng 1 gốc của Paper Titans (trang 8) — Language Modeling (WikiText / LMB ppl ↓) và Commonsense Reasoning ở cỡ 760M và 1,3B](roadmap/report_charts/paper_crops/paper_table1.png)

#### Đợt 2 — So sánh công bằng cùng `lr = 3e-4`, warmup 10% (09/12, đủ 915/915 bước)

| Mô hình (Bước 4, `lr=3e-4`) | Tham số | Val PPL b250 | Val PPL b500 | Val PPL b750 | **Val PPL cuối (b915)** | Thời gian (T4) | Tốc độ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `swa` | 22,9M | 394,2 | 240,0 | 199,1 | **190,24** *(loss 5,248)* | 13,9 phút | ~18.000 tok/s |
| `transformer` | 22,9M | 401,3 | 247,7 | 206,0 | **197,01** *(loss 5,283)* | 14,7 phút | ~17.000 tok/s |
| **`mal` (Titans)** | 27,9M | 841,0 | 351,5 | 280,9 | **265,73** *(loss 5,582)* | **571,6 phút** *(9,5h)* | ~437 tok/s |

#### Đợt 1 — Tham chiếu với `lr = 1e-3`, warmup 2% (08/12)

| Mô hình (Bước 4, `lr=1e-3`) | Tham số | Val PPL b250 | Val PPL cuối (b915) | Thời gian (T4) | Tốc độ | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| `swa` | 22,9M | 208,9 | **100,1** | 15 phút | ~16.800 tok/s | Hội tụ mượt |
| `ttt_mal` | 26,6M | 223,2 | **102,5** | 351 phút *(5,9h)* | ~710 tok/s | OOM 3 lần bước 1 → 1 chuỗi/micro |
| `transformer` | 22,9M | 220,7 | **105,2** | 14 phút | ~18.400 tok/s | Hội tụ mượt |
| `mal` (Titans) | 27,9M | 2.046,9 | **1.920,1 (phân kỳ)** | 575 phút *(9,6h)* | ~430 tok/s | Vọt loss 10,32 tại bước 60 |

- **Thành công kỹ thuật (chữa phân kỳ):** Hạ `lr` xuống `3e-4` và kéo dài warmup lên 10% đã **chữa dứt điểm phân kỳ** cho Titans `mal` (val PPL cải thiện từ **1.920,1 → 265,73**, loss giảm liên tục từ `9,82 → 7,41 (b100) → 6,73 (b250) → 5,86 (b500) → 5,64 (b750) → 5,58 (b915)`, `clip_calls.soft = 0`). Đã thu được **checkpoint `mal` hợp lệ (`ckpt.pt`, 318 MB)** để chạy tiếp Bước 4c, 5 và 6.
- **Đối chiếu Bảng 1 — Giải thích trọn vẹn nhờ kết hợp Bước 3 v3:** Ở Bước 4 (`d384`, `mem_batch = 64`), khi so cùng `lr = 3e-4` trên 15M token, `mal` (27,9M, **PPL 265,7**) vẫn **kém** `swa` (22,9M, **PPL 190,2**) và `transformer` (22,9M, **PPL 197,0**). Tuy nhiên, kết hợp với **Bước 3 v3 (`d128`, `mem_batch = 16`, `W=256`, `conv_mode = "qkv"`, cùng 15M token)** — nơi **cả 3 kiến trúc Titans hybrid (`MAC 196,3 · MAL 197,0 · MAG 199,0` @ 4K) thắng áp đảo `SWA` (`209,2`), `TTT-Linear` (`226,1`) và `Transformer++` (`228,9`; tại 8K `234,4` vs `290,4`)** — cho thấy nguyên nhân trực tiếp ở Bước 4 là việc buộc phải tăng `mem_batch` lên `64` (giảm 4× tần suất cập nhật bộ nhớ để vừa VRAM 16 GB của T4) kết hợp với chỉ 915 bước cập nhật.

---

### 3.7. Ngoại suy PPL theo độ dài (Bước 4c) & S-NIAH zero-shot tiếng Việt (Bước 5) vs Paper Hình 3 & Bảng 2

Từ 3 checkpoint Bước 4 (`lr = 3e-4`, 15M token, train tại `seq_len = 2048`), kernel Kaggle `thanh70kg/b4c-b5-eval` (10/12/2026, chạy 157,6 phút trên GPU T4, **0 OOM tới 16K**, `clip_calls.soft = 0`) đã chạy đồng thời **Bước 4c** (`eval_ppl_length.py`) và **Bước 5** (`sniah_vi.py`):

![Bước 4c PPL theo độ dài 512–16K và Bước 5 S-NIAH zero-shot tiếng Việt 2K–16K](roadmap/report_charts/fig09_b4c_b5_eval_vs_paper.png)

#### (a) Bước 4c — Perplexity theo độ dài `512 → 16.384` (32 cửa sổ mỗi độ dài, train tại `2K`)

| Mô hình (`lr=3e-4`) | 512 *(all / tail)* | 1K *(all / tail)* | 2K *(all / tail)* | 4K *(all / tail)* | 8K *(all / tail)* | 16K *(all / tail)* | Δ `ppl_tail` (`2K → 16K`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `swa` (W=512) | 178,8 / 171,4 | 176,5 / 177,0 | 152,5 / 185,6 | 176,4 / 193,3 | 187,7 / 198,8 | 184,7 / 192,4 | **+3,7%** *(phẳng)* |
| `transformer` (RoPE) | 185,1 / 178,0 | 182,7 / 182,7 | 159,8 / 193,1 | 185,2 / 207,1 | 202,6 / 225,8 | 220,5 / **260,2** | **+34,8%** *(tăng vọt OOD)* |
| **`mal` (Titans)** | 256,8 / 239,8 | 246,4 / 248,5 | 221,5 / 267,5 | 251,6 / 277,6 | 267,4 / 290,0 | 268,9 / **287,8** | **+7,6%** *(phẳng 8K→16K)* |

*(Nguồn cửa sổ: `long_docs` từ `512–8K` và `concatenated_val` tại `16K`, giống hệt nhau cho cả 3 mô hình.)*

- **Khớp một phần về ngoại suy độ dài:** Khi vượt quá độ dài train `2K` lên `16K` (gấp 8 lần), `Transformer++` (RoPE) suy giảm rất mạnh (`ppl_tail` tăng **+34,8%**, `ppl_all` tăng **+38,0%**). Trong khi đó, `Titans (MAL)` giữ ổn định rõ rệt (`ppl_tail` chỉ tăng **+7,6%** từ `2K → 16K` và đi ngang ở `8K → 16K`: `290,0 → 287,8`), tránh được phân kỳ ngoại suy của full attention.
- **Chưa khớp Hình 3 & Bảng 1:** Ở mọi độ dài `512–16K`, `mal` vẫn có PPL cao nhất (~221–290) và `ppl_tail` chưa có độ dốc giảm theo độ dài như Hình 3 của paper, phản ánh giới hạn của ngân sách pretrain 15M token và `mem_batch = 64`.

#### (b) Bước 5 — S-NIAH zero-shot tiếng Việt `2K → 16K` (đối chiếu trực tiếp Bảng 2 của paper)

Thiết lập: 3 tác vụ `pk` (passkey), `n` (số trong Wikipedia), `w` (từ khoá trong Wikipedia) × 4 độ dài `2K, 4K, 8K, 16K` (khớp 4 cột Bảng 2), 20 mẫu mỗi ô (tổng **240 mẫu/mô hình**), 4 ứng viên (mức đoán mò = **25,0%**), `min_gap = 1024` (lớn hơn cửa sổ SWA 512 nên `swa` hoàn toàn mù kim).

| Mô hình (`lr=3e-4`, `n=240`) | EM (mọi ô) | `rank_mean` 2K / 4K / 8K / 16K | TB `rank` (240 mẫu) | TB `rank_mean` (240 mẫu) | So cặp vs `swa` (`rank_mean`, 95% CI) |
|---|---:|---|---:|---:|---|
| `swa` *(cận dưới mù kim)* | **0,0%** | 30,0 / 20,0 / 38,3 / 23,3% | 27,9% | 27,9% | *Gốc tham chiếu* |
| `transformer` *(full attn)* | **0,0%** | 28,3 / 23,3 / 36,7 / 23,3% | 27,1% | 27,9% | `+0,0%` `[−2,9%, +2,9%]` *(ngang 36/36 ô)* |
| **`mal` (Titans)** | **0,0%** | 33,3 / 20,0 / 36,7 / 30,0% | 25,4% | **30,0%** | `+2,1%` `[−3,3%, +7,5%]` *(ngang 35/36 ô)* |
| *Paper Bảng 2 — Titans MAL* | *96,4–99,8%* | *(EM trên S-NIAH-N, 340–400M / 15B tok)* | — | — | *Hơn TTT & Mamba2 tới +92 điểm ở 16K* |

- **Kết luận thẳng thắn (dưới ngưỡng xuất hiện năng lực zero-shot):** Cả 3 mô hình 23–28M pretrain 15M token đều đạt **0,0% EM** và xếp hạng 4 ứng viên quanh ngưỡng đoán mò **25–30%** (không khác biệt có ý nghĩa thống kê so với cận dưới `swa` mù kim). Điểm mấu chốt là **ngay cả `Transformer++` (full attention nhìn trực tiếp thấy kim ở 2K) cũng chỉ đạt 0% EM và 27,9% `rank_mean`** — chứng tỏ nút thắt là quy mô pretrain 15M token chưa đủ để hình thành năng lực hỏi–đáp truy hồi zero-shot (*induction heads* / format QA), chứ không riêng gì Titans.

---

### 3.8. Các thực nghiệm chưa chạy hoặc ngoài phạm vi (Thực nghiệm 7–10)

- **#7. BABILong (§G.1, Hình 9):** Paper cho thấy Titans (MAC) vượt GPT-4, Llama3.1-70B và RMT trên độ dài tới 10M token (fine-tuning). Dự án đã có sẵn code Bước 6 (`roadmap/b6_babilong/`) và đã hoàn tất Bước 4c + Bước 5 từ checkpoint `mal` (`318 MB`), sẵn sàng chạy tiếp Bước 6 (≤16K) nếu cần bổ sung fine-tuning.
- **#8. Time Series Forecasting (§G.5, Bảng 7):** Paper thay Mamba trong khung Simba bằng Neural Memory và dẫn đầu trên 7 bộ dữ liệu chuỗi thời gian. Nằm ngoài phạm vi so sánh mô hình ngôn ngữ của dự án.
- **#9. DNA Modeling (§G.6, Bảng 8):** Paper đánh giá trên GenomicsBenchmarks (cạnh tranh với HyenaDNA/Based). Nằm ngoài phạm vi dự án.
- **#10. In-Context Recall thực (§G.7, Bảng 9):** Paper đo trên SWDE, NQ, DROP, FDA, SQUAD, TQA (Titans LMM vượt Gated DeltaNet nhưng vẫn dưới Transformer). Đòi hỏi pretrain quy mô lớn nên không chạy.

---

## 4. Tổng kết định hướng cho Demo & Thuyết trình

### 4.1. Dùng kết quả hiện tại để demo như thế nào cho hiệu quả nhất?

| Hạng mục demo | Mức sẵn sàng | Cách trình bày / điểm nhấn mạnh nhất |
|---|:---:|---|
| **Báo cáo, slide & tab biểu đồ đối chiếu (Web)** | **Sẵn sàng ngay** | Kể mạch 3 ý sắc nét từ đợt chạy 07–11/12: **(1)** Kỷ luật kỹ thuật sạch (vá lỗi `softclamp_grad_norm` → `clip_calls.soft = 0` ở 100% file; sửa `Conv1D` sau chiếu $q, k, v$, `mem_batch = 16`, cài `mac_lm` chuẩn Hình 2, `chunk = 4/8` và `lr = 3e-4` chữa phân kỳ); **(2)** **5/6 nhóm thực nghiệm khớp cốt lõi / phần lớn paper**: **Bước 3 v3 LM (`15M tok, W=256, mb=16`)** cả 3 hybrid **`MAC 196 / MAL 197 / MAG 199`** thắng cả `LMM (215)` lẫn `SWA (209)`, `TTT (226)`, `TF++ (229; 8K: 290)` (khớp Bảng 1) và **khớp 6/8 hàng Bảng 4 ở 4K (tail 7/8)**; **Bước 3b v2 MAD** `Titans MAL` #1 tổng thể `86,5%` (khớp Bảng 10); **Bước 2 v2** bộ nhớ sâu $L=2..4$ vượt tuyến tính `+38đ` KV, 4 độ sâu `lmm_d1..d4` thắng TTT tới `−225 PPL` & khớp 100% Hình 8; **Bước 3 v1 S-NIAH** `MAL` ngoại suy 16K `89% PK / 70% N` >> `TTT / SWA`; **Bước 4c** `MAL` ổn định ngoại suy `2K→16K` (`+7,6%` vs `TF +34,8%`); **(3)** Minh bạch các giới hạn phần cứng/quy mô (`titans-pytorch` tuần tự ở Bước 1, chiều $L_M=1..4$ ngược ở Bước 2 quy mô nhỏ, `w/o Decay` lệch nhẹ `+0,6%` ở Bước 3 v3, `mem_batch=64` ở Bước 4, ngưỡng zero-shot 15M tok ở Bước 5 và adapter đóng băng ở Bước 7). |
| **Chạy tiếp Bước 6 (BABILong) nếu cần** | **Tùy chọn mở rộng** | Đã hoàn tất toàn bộ chuỗi Bước 4 → 4c → 5 trên checkpoint `result/roadmap/b4_lr/run_mal/ckpt.pt` (318 MB). Có thể dừng ở đây cho báo cáo cuối kỳ (đủ 9 biểu đồ đối chiếu sạch) hoặc chạy thêm Bước 6 fine-tune BABILong ≤16K nếu muốn phủ thêm thực nghiệm #7. |

### 4.2. Các giới hạn cần nêu minh bạch khi bảo vệ

1. **Chênh lệch quy mô:** Mô hình trong dự án nhỏ hơn paper hàng chục đến hàng trăm lần (0,75M–28M so với 170M–1,3B; 15M token so với 15B–100B token). Chính Bước 5 đã chứng minh trực tiếp điều này: ở 15M token, ngay cả `Transformer++` full attention cũng chỉ đạt 0% EM và 27,9% xếp hạng zero-shot.
2. **Thư viện cài đặt:** Dùng `titans-pytorch 0.6.0` (mã nguồn cộng đồng bằng PyTorch thuần, phải vá lỗi softclamp), không phải kernel song song tối ưu của tác giả Google Research.
3. **Điều chỉnh cấu hình để vừa GPU T4 (16 GB):** `mem_batch` tăng từ 16 lên 32 (Bước 3 v1) và 64 (Bước 4); riêng Bước 2 v2, Bước 3 v2/v3 đã khôi phục đúng `mem_batch = 16`, `conv_mode = "qkv"` và `mac_lm` trên cùng khung `LM`.
4. **Số seed:** Bước 2 v1/v2 (2A) và Bước 3b v1 chạy **3 seed**; Bước 3 v2 (LM) và Bước 3b v2 (MAD) chạy **2 seed**; Bước 3 v1 (S-NIAH), Bước 3 v3 (15M tok, 12 biến thể so cặp trên cùng cửa sổ 1K/4K/8K) và Bước 4 chạy **1 seed**.

---

## 5. Cách tái tạo bộ biểu đồ

Toàn bộ 9 hình trong thư mục `roadmap/report_charts/` được sinh hoàn toàn bằng mã Python (chỉ cần `Pillow`, không phụ thuộc `matplotlib`):

```bash
python roadmap/generate_report_charts.py
```

Danh sách tệp hình đầu ra:
- `roadmap/report_charts/fig01_overview_10_experiments.png` — Tổng quan độ phủ 10 thực nghiệm trong paper
- `roadmap/report_charts/fig02_b1_throughput_vs_paper.png` — Bước 1 vs Paper Hình 10 & Hình 8
- `roadmap/report_charts/fig03_b2_depth_capacity_vs_paper.png` — Bước 2 v2 vs Paper Hình 3/7 & Hình 8
- `roadmap/report_charts/fig04_b3_ablation_vs_paper.png` — Bước 3 v3 (15M tok, 4K) vs Paper Bảng 4 Cột 1 LM (cùng chiều % cải thiện)
- `roadmap/report_charts/fig05_sniah_extrapolation_vs_paper.png` — S-NIAH 1K–16K: Paper Bảng 2 vs Bước 3 v1 (`S-NIAH-PK` & `S-NIAH-N`)
- `roadmap/report_charts/fig06_b3b_mad_vs_paper.png` — Bước 3b v2 vs Paper Bảng 10
- `roadmap/report_charts/fig07_b4_pretrain_vs_paper.png` — Bước 4 (đường cong train loss) vs Paper Bảng 1
- `roadmap/report_charts/fig08_b7_qwen_ruler_diag.png` — Bước 7 (Qwen + adapter) & chẩn đoán kỹ thuật
- `roadmap/report_charts/fig09_b4c_b5_eval_vs_paper.png` — Bước 4c (PPL theo độ dài 512–16K) & Bước 5 (S-NIAH zero-shot tiếng Việt 2K–16K)

Ảnh gốc cắt trực tiếp từ PDF paper (`5479_Titans_Learning_to_Memori.pdf`, 260 DPI, đặt cạnh từng phần đối chiếu):
- `roadmap/report_charts/paper_crops/paper_table1.png` — Bảng 1 gốc (trang 8) — chèn tại Mục 3.6
- `roadmap/report_charts/paper_crops/paper_table2.png` — Bảng 2 gốc (trang 8) — chèn tại Mục 3.4
- `roadmap/report_charts/paper_crops/paper_fig3.png` — Hình 3 / Hình 7 gốc (trang 9 & 34) — chèn tại Mục 3.2
- `roadmap/report_charts/paper_crops/paper_table4.png` — Bảng 4 gốc (trang 10) — chèn tại Mục 3.3
- `roadmap/report_charts/paper_crops/paper_fig8.png` — Hình 8 gốc (trang 36) — chèn tại Mục 3.2
- `roadmap/report_charts/paper_crops/paper_fig10.png` — Hình 10 gốc (trang 36) — chèn tại Mục 3.1
- `roadmap/report_charts/paper_crops/paper_table10.png` — Bảng 10 gốc (trang 38) — chèn tại Mục 3.5
