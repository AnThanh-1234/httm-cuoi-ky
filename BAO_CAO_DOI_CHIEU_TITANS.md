# Báo cáo tổng hợp & đối chiếu thực nghiệm với Paper Titans (NeurIPS 2025)

*Cập nhật: 08/12/2026 • Paper đối chiếu: **Titans: Learning to Memorize at Test Time** (Ali Behrouz, Peilin Zhong, Vahab Mirrokni — NeurIPS 2025, file `5479_Titans_Learning_to_Memori.pdf`).*  
*Phạm vi số liệu: **chỉ dùng các thực nghiệm mới nhất chạy ngày 07–08/12/2026 trong PR #2** (`result/roadmap/`: Bước 1, 2, 3, 3b, 4, 7 và `probe_b3_b4`, không trộn các thí nghiệm cũ trước lộ trình).*  
*Mã nguồn sinh toàn bộ 8 biểu đồ: `roadmap/generate_report_charts.py`.*

---

## 1. Tóm tắt điều hành: Đã làm được bao nhiêu trên 10 thực nghiệm của paper?

Trong bản PDF NeurIPS 2025, paper Titans trình bày **10 nhóm thực nghiệm chính** (Mục 4.2–4.5 và Phụ lục G.1–G.8). Tính đến hiện tại, dự án đã triển khai và thu được số liệu cho **6/10 thực nghiệm**, có **1/10 thực nghiệm** đã sẵn code chờ checkpoint pretrain Bước 4 (BABILong), và **3/10 thực nghiệm** nằm ngoài phạm vi so sánh bộ nhớ ngôn ngữ (Time Series, DNA, In-Context Recall quy mô lớn).

![Bản đồ đối chiếu 10 thực nghiệm của paper Titans](roadmap/report_charts/fig01_overview_10_experiments.png)

### Bảng tổng hợp 10 thực nghiệm: Paper vs Dự án

| # | Thực nghiệm trong Paper (NeurIPS PDF) | Ánh xạ ở dự án | Trạng thái | Khớp Paper? | Kết luận ngắn gọn |
|---|---|---|---|---|---|
| **1** | **LM & suy luận thường thức** (§4.2, §G.2 — **Bảng 1, 6**) | **Bước 4** (23–28M, 15M token Wiki Vi+En, đo val ppl) | Đang chạy lại | **Chưa kết luận** | `swa` (100,1), `ttt_mal` (102,5), `transformer` (105,2) hội tụ tốt; **`mal` phân kỳ ở lr=1e-3** (ppl 1.920). Đang chạy lại với `lr=3e-4` |
| **2** | **S-NIAH / RULER 2K–128K** (§4.3 — **Bảng 2, 3**) | **Bước 3** (S-NIAH tổng hợp 1K–16K), **Bước 7** (Qwen+adapter RULER 1K–8K) | Đã chạy *(lệch giao thức)* | **Khớp B3 / Lỗi B7** | **Khớp ở Bước 3:** `mal` đạt **100→89%** (PK) và **95→70%** (N) tới 16K, bỏ xa `ttt_lmm` (76→41% PK, 21→0% N) & `swa` (0%). **Bước 7:** adapter 0% EM (lỗi thiết kế adapter) |
| **3** | **Độ sâu bộ nhớ $L_M = 1..4$** (§4.4, §G.3 — **Hình 3, 7**) | **Bước 2** (dung lượng nhớ cặp KV cùng ngân sách $P$) | Hoàn thành | **Ngược độ sâu / Khớp vs TTT-MLP** | **Ngược H3/7:** cố định $P$, sâu hơn nhớ ít hơn ($L=2 > 3 > 4$). **Khớp cơ chế:** cùng 2 lớp & cùng $P$, Titans vượt TTT-MLP (+15 đến +46 điểm) |
| **4** | **Ablation từng thành phần** (§4.5 — **Bảng 4**) | **Bước 3** (12 biến thể, 1 seed, S-NIAH 1K–16K) | Hoàn thành *(1 seed)* | **Khớp 1 phần** | **Khớp:** bỏ `conv` sụp 0%, `mal > lmm`, Titans >> TTT. **Ngược:** bỏ `momentum` / `persistent` / `decay` hoặc bộ nhớ tuyến tính đều > `lmm`; `mac` sụp OOD |
| **5** | **Tốc độ huấn luyện theo $L$ & $L_M$** (§G.3, §G.4 — **Hình 8, 10**) | **Bước 1** (T4, d128 & d384) + **Bước 2** (CPU) | Hoàn thành | **Khớp H8 / Ngược H10** | **Khớp H8:** bộ nhớ sâu hơn chạy chậm hơn. **Ngược H10:** `titans-pytorch` OOM gần hết trên T4, tốc độ giảm 1/2 mỗi khi $L$ gấp đôi |
| **6** | **Synthetic Benchmark MAD** (§G.8 — **Bảng 10**) | **Bước 3b** (6 tác vụ tự cài, 3 seed, d128) | Hoàn thành | **Ngược (vs TTT)** | **Khớp vs SWA:** Titans vượt xa SWA ở `selective_copy` (92,2% vs 24,6%) & `noisy_recall`. **Ngược Bảng 10:** TTT-Linear ≥ Titans ở 4/6 tác vụ |
| **7** | **BABILong 2K–10M** (§G.1 — **Hình 9**) | **Bước 6** (code sẵn, ≤16K) + **Bước 5** (S-NIAH 0-shot) | **Chưa chạy** | Chờ Bước 4 | Cần checkpoint Titans pretrain hợp lệ từ Bước 4 (`lr=3e-4`) |
| **8** | **Dự báo chuỗi thời gian** (§G.5 — **Bảng 7**) | Không làm | Ngoài phạm vi | — | ETTm1/2, ETTh1/2, ECL, Traffic, Weather |
| **9** | **Mô hình hóa chuỗi DNA** (§G.6 — **Bảng 8**) | Không làm | Ngoài phạm vi | — | GenomicsBenchmarks (5 bộ dữ liệu phân loại DNA) |
| **10** | **In-Context Recall thực** (§G.7 — **Bảng 9**) | Không làm | Ngoài phạm vi | — | SWDE, NQ, DROP, FDA, SQUAD, TQA (cần LLM cỡ lớn) |

---

## 2. Điều kiện hợp lệ kỹ thuật của toàn bộ lượt chạy 07–08/12/2026

Thư viện `titans-pytorch 0.6.0` có lỗi ở hàm `softclamp_grad_norm(g, c)` (khi $\|g\| \to 0$ lại trả về $c/2 = 0{,}5$ thay vì $0$, làm vô hiệu hóa tốc độ ghi $\theta_t$). Do đó, **toàn bộ lộ trình mới (`roadmap/`, chạy ngày 07–08/12/2026)** đều áp dụng bản vá **cắt norm cứng** (`roadmap/common/titans_patch.py`).

- Mọi file kết quả của mô hình Titans trong PR #2 (Bước 1, 2, 3, 3b, 4, 7 và `probe`) đều được xác nhận `clip_calls.soft = 0` và `clip_calls.hard > 0` (ví dụ Bước 3 `lmm`/`mal`: `hard = 1,94M`; Bước 3b: `hard = 2,71M`; Bước 4 `mal`: `hard = 4,39M`; Bước 7: `hard = 1,22M`).
- Với Bước 7, kiểm tra checksum xác nhận `backbone_unchanged = True` (Qwen2.5-0.5B đóng băng hoàn toàn).

---

## 3. Phân tích chi tiết & Đối chiếu từng thực nghiệm

### 3.1. Tốc độ huấn luyện & bộ nhớ GPU (Bước 1 vs Paper Hình 8, Hình 10)

**Thiết lập đối chiếu:**
- **Paper (Hình 8, Hình 10):** Dùng kernel song song tối ưu + Flash-Attention, chạy trên GPU lớn, tổng số token mỗi bước cố định (batch × $L$ không đổi).
- **Dự án (Bước 1):** GPU Kaggle T4 (16 GB VRAM), PyTorch thuần (`titans-pytorch 0.6.0`), cố định 16.384 token/batch, forward + backward + AdamW, `mem_batch = 16`, chạy ở 2 cỡ: `d128` (2 lớp) và `d384` (6 lớp).

![So sánh tốc độ huấn luyện theo độ dài chuỗi giữa Paper Hình 10 và Bước 1](roadmap/report_charts/fig02_b1_throughput_vs_paper.png)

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

- **Khớp Hình 8:** Độ sâu lớn hơn chạy chậm hơn (`lmm_d1` 10.663 > `lmm_d2` 7.374 tok/s).
- **Ngược Hình 10:** Thay vì phẳng theo $L$, tốc độ của cả Titans lẫn TTT giảm đúng 1/2 mỗi khi $L$ gấp đôi vì vòng lặp quét tuần tự theo chunk trong PyTorch thuần; đồng thời VRAM của `lmm_d1` tăng tuyến tính theo $L$ dù tổng token $B \times L$ giữ nguyên.

---

### 3.2. Độ sâu bộ nhớ $L_M$ & Dung lượng lưu trữ (Bước 2 vs Paper Hình 3/7, Hình 8)

**Thiết lập đối chiếu:**
- **Paper (Hình 3/7, Hình 8):** Pretrain LMM $L_M = 1, 2, 3, 4$ trên tập con The Pile (170M / 360M / 760M tham số), đo perplexity theo độ dài chuỗi (không giữ cố định tổng tham số bộ nhớ khi tăng độ sâu). Kết quả paper: sâu hơn ($L_M=4$) cho perplexity thấp hơn và bền hơn ở ngữ cảnh dài, đổi lại throughput giảm dần (~43k → ~40k → ~38k → ~30k tok/s).
- **Dự án (Bước 2, mức cơ chế):** Ghi trực tiếp $N \in [32..1024]$ cặp khóa–giá trị ngẫu nhiên ($D=64$) vào bộ nhớ rồi đọc lại, **giữ cố định tổng ngân sách tham số $P \in \{4.096, 32.768\}$**, tinh chỉnh lr trên seed 0 và đánh giá trung bình 3 seed (1–3).

![So sánh ảnh hưởng độ sâu bộ nhớ Bước 2 với Paper Hình 3/7 và Hình 8](roadmap/report_charts/fig03_b2_depth_capacity_vs_paper.png)

| Mô hình ($P = 32.768$, trừ hàng đánh dấu) | $E$ | $N=32$ | 64 | 128 | 256 | 512 | 1024 | Thời gian ghi (ms/tok, CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TTT-Linear ($P=4.096$) | 1 | **96,9%** | **89,1%** | **71,6%** | **47,0%** | **25,1%** | 12,2% | **0,084** |
| Titans $L_M=1$ ($P=4.096$) | 1 | 59,4% | 31,8% | 11,2% | 11,8% | 13,9% | 10,0% | 0,840 |
| TTT-MLP | 1 | 44,8% | 28,1% | 34,4% | 26,4% | 18,2% | 13,3% | 0,138 |
| **Titans $L_M=2$** | 1 | **90,6%** | **76,6%** | **52,1%** | 26,3% | 16,8% | 13,2% | 1,154 |
| Titans $L_M=3$ | 1 | 57,3% | 28,6% | 23,4% | 5,9% | 3,6% | 2,6% | 1,701 |
| Titans $L_M=4$ | 1 | 35,4% | 21,4% | 14,3% | 5,6% | 2,2% | 0,7% | 1,664 |
| TTT-MLP | 4 | 96,9% | 99,5% | 95,6% | 88,7% | 80,3% | 59,2% | 0,138 |
| **Titans $L_M=2$** | 4 | **100,0%** | **100,0%** | **98,7%** | **99,0%** | **94,7%** | **63,6%** | 1,154 |
| Titans $L_M=3$ | 4 | 97,9% | 96,9% | 99,5% | 93,0% | 71,9% | 35,7% | 1,701 |
| Titans $L_M=4$ | 4 | 100,0% | 96,4% | 85,7% | 58,3% | 30,1% | 13,2% | 1,664 |

- **Khớp cơ chế (điểm sáng rất mạnh để demo):** Khi so công bằng cùng kiến trúc 2 lớp và cùng ngân sách tham số $P = 32.768$, **Titans $L_M=2$ vượt trội TTT-MLP** (+45,8 điểm ở $E=1, N=32$; +14,4 điểm ở $E=4, N=512$; +4,4 điểm ở $E=4, N=1024$).
- **Ngược Hình 3/7 (về độ sâu):** Giữ cố định tổng tham số $P$, tăng độ sâu $L_M = 2 \to 3 \to 4$ buộc chiều ẩn thu hẹp (`256 → 128 → 99`) và khó tối ưu hơn trong 1–4 lượt ghi, khiến thứ hạng đảo ngược thành $L_M=2 > 3 > 4$ (tương tự ở $P=4.096$, $L_M=1 > 2 > 3 > 4$ và TTT-Linear đứng đầu ở $E=1$). Cần lưu ý paper đo perplexity khi pretrain chứ không giữ cố định $P$ như bài test cơ chế này.
- **Khớp chiều Hình 8:** Chi phí ghi mỗi token nhìn chung tăng theo độ sâu (Titans chậm hơn TTT 7–12 lần trên CPU).

---

### 3.3. Ablation từng thành phần (Bước 3 vs Paper Bảng 4)

**Thiết lập đối chiếu:**
- **Paper (Bảng 4):** LMM đầy đủ làm gốc, lần lượt thêm Attention (MAC / MAG / MAL) hoặc bỏ từng thành phần (Linear Memory, w/o Conv, w/o Momentum, w/o Weight Decay, w/o Persistent Memory), đánh giá trên LM, Reasoning và Long Context (BABILong).
- **Dự án (Bước 3):** Đủ 12 biến thể (9 biến thể Bảng 4 + 3 đối chứng `ttt_lmm`, `ttt_mal`, `swa`), cỡ `d128`, 2 lớp (~0,75M tham số), `mem_batch = 32` (paper 16), 1.500 bước, 1 seed, đánh giá S-NIAH tổng hợp 4 tác vụ (`pk`, `n`, `w`, `mk`) × 5 độ dài (`1K–16K`; train ≤ `4K`, nên `8K–16K` là ngoài độ dài train). Mọi biến thể đi đủ 1.500 bước, không ô đánh giá nào OOM.

![So sánh Ablation Bước 3 với Paper Bảng 4](roadmap/report_charts/fig04_b3_ablation_vs_paper.png)

| Biến thể | Paper Bảng 4: Long Context (Δ vs LMM) | Bước 3: Mọi ô 1K–16K | Bước 3: OOD 8K–16K | Bước 3: Δ vs LMM (CI 95% theo cặp) | Khớp chiều? |
|---|---:|---:|---:|---:|:---:|
| **LMM (Titans đầy đủ — gốc)** | **92,68%** *(0,00)* | **43,0%** | **32,4%** | *Gốc* | — |
| `+Attn (MAL)` | 96,91% *(+4,23)* | **47,6%** | **44,1%** | **+4,6%** `[+3,3, +6,0]` | **Khớp** |
| `w/o Convolution` | 90,28% *(−2,40)* | **0,0%** | **0,1%** | **−43,0%** | **Khớp mạnh** |
| `w/o Momentum` | 87,12% *(−5,56)* | **54,8%** | **45,8%** | **+11,8%** `[+10,5, +13,1]` | **Ngược** |
| `w/o Persistent Memory` | 92,49% *(−0,19)* | **53,4%** | **47,4%** | **+10,4%** `[+9,2, +11,8]` | **Ngược** |
| `w/o Weight Decay` | 85,60% *(−7,08)* | **48,1%** | **40,9%** | **+5,1%** `[+4,1, +6,3]` | **Ngược** |
| `Linear Memory` ($L_M=1$) | 85,34% *(−7,34)* | **45,9%** | **32,9%** | **+2,9%** `[+1,6, +4,2]` | **Ngược** |
| `+Attn (MAG)` | 96,70% *(+4,02)* | 31,5% | 23,6% | −11,5% | **Ngược** |
| `+Attn (MAC)` | **97,95%** *(+5,27)* | 15,8% | **0,4%** | −27,3% | **Ngược*** |
| `TTT-Linear` *(đối chứng)* | — | 18,1% | 11,7% | −24,9% | **Khớp (Titans >> TTT)** |
| `TTT-MAL` *(đối chứng)* | — | 2,3% | 1,6% | −40,7% | **Khớp (Titans >> TTT)** |
| `SWA window 64` *(đối chứng)* | — | 0,0% | 0,0% | −43,0% | **Khớp (cần bộ nhớ)** |

**Ba điểm lưu ý quan trọng khi trình bày Bước 3:**
1. **Confounder của `MAC`:** Lớp `MACLM` (`MemoryAsContextTransformer` của `titans-pytorch`) **không có `conv`**, trong khi `lmm_noconv` rơi về `0,0%`. Do đó việc `mac` kém `lmm` và sụp ngoài 4K (`pk@1K = 83,5% → pk@8K = 3,0%`) chịu ảnh hưởng đồng thời của việc thiếu `conv` và cơ chế segment/positional embedding của thư viện.
2. **Hạn chế 1 seed:** Khoảng tin cậy 95% chỉ phản ánh dao động theo mẫu test, chưa tính dao động theo seed khởi tạo; các mức chênh +2,9% đến +11,8% cần chạy thêm seed (ít nhất seed 1) cho `lmm`, `lmm_nomom`, `lmm_nopersist` trước khi khẳng định chắc chắn.
3. **Điểm sáng nổi bật nhất cho demo:** Trên bài toán S-NIAH tổng hợp có `conv`, **Titans (MAL và LMM) bỏ xa TTT-Linear và SWA**, kể cả khi ngoại suy gấp 4 lần độ dài huấn luyện (16K).

---

### 3.4. Needle-in-a-Haystack / RULER (Bước 3 & Bước 7 mới ngày 07–08/12 vs Paper Bảng 2 & Bảng 3)

Đây là thực nghiệm cho thấy bức tranh đối lập rõ nhất giữa mô hình train từ đầu (Bước 3) và adapter gắn vào LLM đóng băng (Bước 7):

![So sánh truy xuất S-NIAH theo độ dài 1K–16K giữa Paper Bảng 2 và Bước 3 mới](roadmap/report_charts/fig05_sniah_extrapolation_vs_paper.png)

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

### 3.5. Benchmark tổng hợp MAD (Bước 3b vs Paper Bảng 10)

**Thiết lập đối chiếu:**
- **Paper (Bảng 10):** 5 cột tác vụ MAD (`Compression`, `(Noisy) ICR`, `Fuzzy ICR`, `Selective Copying`, `Memorization`), so `Titans` với `Transformers` và `Gated DeltaNet`. Titans đứng đầu 4/5 tác vụ (ngang 100% ở ICR, chỉ kém Transformer 0,3 điểm ở Memorization).
- **Dự án (Bước 3b):** Bộ sinh dữ liệu tự cài theo mô tả MAD (6 tác vụ tách riêng `in_context_recall` và `noisy_recall`), `d128`, 2 lớp, cửa sổ SWA 32, 3.000 bước, trung bình **3 seed** (CI bootstrap rất hẹp ±0,1–1%).

![So sánh MAD Benchmark Bước 3b với Paper Bảng 10](roadmap/report_charts/fig06_b3b_mad_vs_paper.png)

| Tác vụ (%) | Paper: Titans | Paper: Transformer | Paper: Gated DeltaNet | Bước 3b: Titans (LMM) | Bước 3b: TTT-Linear | Bước 3b: Transformer* | Bước 3b: SWA (win 32) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compression | **49,6** | 49,4 | 44,8 | 22,5 | 30,6 | **32,6** | **32,6** |
| In-Context Recall | **100,0** | **100,0** | **100,0** | 97,4 | **100,0** | 67,2* | 97,2 |
| Noisy Recall | *(gộp ICR)* | *(gộp ICR)* | *(gộp ICR)* | 97,9 | **100,0** | 32,4* | 71,8 |
| Fuzzy Recall | **49,7** | 48,2 | 32,5 | 96,4 | 86,2 | **99,7** | 86,8 |
| Selective Copy | **99,4** | 95,9 | 96,2 | 92,2 | **99,3** | 93,2 | 24,6 |
| Memorization | 83,5 | **83,8** | 81,7 | 100,0 | 100,0 | 100,0 | 100,0 |

- **Khớp một phần:** Titans vượt `SWA` rất rõ ở `Selective Copy` (**92,2% vs 24,6%**) và `Noisy Recall` (**97,9% vs 71,8%**), xác nhận lợi ích của bộ nhớ dài hạn vượt quá cửa sổ cục bộ.
- **Ngược Bảng 10:** `TTT-Linear` bằng hoặc hơn `Titans (LMM)` ở **4/6 tác vụ** (`100%` ICR & Noisy Recall, `99,3%` Selective Copy), và Titans đứng cuối ở `Compression` (`22,5%`).
- **Lưu ý thí nghiệm:** `*Transformer` ở `In-Context Recall` và `Noisy Recall` chưa hội tụ (loss vẫn đang giảm ở bước cuối 2.400–3.000); `Memorization` đạt 100% ở cả 4 mô hình nên không phân biệt được.

---

### 3.6. Pretrain mô hình ngôn ngữ (Bước 4 vs Paper Bảng 1 & Bảng 6)

**Thiết lập đối chiếu:**
- **Paper (Bảng 1, 6):** Pretrain 340M / 400M / 760M / 1.3B tham số trên 15B–100B token FineWeb-Edu (`lr = 4e-4`, batch 0,5M token, `chunk = 16`). Ở cỡ 760M/30B, mọi biến thể Titans (`MAG 18,61`, `MAL 19,07`, `MAC 19,93`, `LMM 20,04`) đều vượt `TTT (24,17)` và `Transformer++ (25,21)` trên WikiText ppl.
- **Dự án (Bước 4 đợt 1):** Cỡ 23–28M tham số (`d384`, 6 lớp, BPE 16K), 15M token Wikipedia tiếng Việt trộn 20% FineWeb-Edu (915 bước × 16.384 token), `mem_batch = 64` (lệch paper 16 vì OOM), `lr = 1e-3`, warmup 2% (~18 bước).

![Đường cong train loss Bước 4 và so sánh với Paper Bảng 1](roadmap/report_charts/fig07_b4_pretrain_vs_paper.png)

| Mô hình (Bước 4, 15M token) | Tham số | Val PPL (bước 250) | Val PPL cuối (bước 915) | Thời gian train (T4) | Tốc độ | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| `swa` | 22,9M | 208,9 | **100,1** | 15 phút | ~16.800 tok/s | Hội tụ mượt |
| `ttt_mal` | 26,6M | 223,2 | **102,5** | 351 phút *(5,9h)* | ~710 tok/s | OOM 3 lần bước 1 → 1 chuỗi/micro |
| `transformer` | 22,9M | 220,7 | **105,2** | 14 phút | ~18.400 tok/s | Hội tụ mượt |
| **`mal` (Titans)** | 27,9M | 2.046,9 | **1.920,1 (phân kỳ)** | 575 phút *(9,6h)* | ~430 tok/s | **Vọt loss 10,32 tại bước 60** |

- **Chẩn đoán:** `mal` giảm bình thường từ bước 0 (9,82) → bước 40 (7,99), nhưng **nhảy vọt lên 10,32 ở bước 60** rồi kẹt ở mức gần unigram (~7,5–7,9) tới hết. Nguyên nhân nghi ngờ mạnh là `lr = 1e-3` kết hợp warmup quá ngắn (18 bước) không ổn định cho bộ nhớ Titans ở cỡ `d384`, 6 lớp (paper dùng `lr = 4e-4`).
- **Trạng thái hiện tại:** Chưa thể kết luận Bảng 1. Đợt chạy lại với **`--lr 3e-4 --warmup_frac 0.1`** đã được đẩy (`b4-lr-mal-probe` 70 phút, `b4-lr-swa`, `b4-lr-transformer`); nếu probe hội tụ ổn định sẽ dùng `b4-lr-mal-resume` chạy tiếp tới 15M token, mở khóa cho **Bước 4c, Bước 5 (S-NIAH zero-shot)** và **Bước 6 (BABILong)**.

---

### 3.7. Các thực nghiệm chưa chạy hoặc ngoài phạm vi (Thực nghiệm 7–10)

- **#7. BABILong (§G.1, Hình 9):** Paper cho thấy Titans (MAC) vượt GPT-4, Llama3.1-70B và RMT trên độ dài tới 10M token (fine-tuning). Dự án đã có sẵn code Bước 6 (`roadmap/b6_babilong/`), đang chờ checkpoint `mal` hợp lệ của Bước 4.
- **#8. Time Series Forecasting (§G.5, Bảng 7):** Paper thay Mamba trong khung Simba bằng Neural Memory và dẫn đầu trên 7 bộ dữ liệu chuỗi thời gian. Nằm ngoài phạm vi so sánh mô hình ngôn ngữ của dự án.
- **#9. DNA Modeling (§G.6, Bảng 8):** Paper đánh giá trên GenomicsBenchmarks (cạnh tranh với HyenaDNA/Based). Nằm ngoài phạm vi dự án.
- **#10. In-Context Recall thực (§G.7, Bảng 9):** Paper đo trên SWDE, NQ, DROP, FDA, SQUAD, TQA (Titans LMM vượt Gated DeltaNet nhưng vẫn dưới Transformer). Đòi hỏi pretrain quy mô lớn nên không chạy.

---

## 4. Tổng kết định hướng cho Demo & Thuyết trình

### 4.1. Dùng kết quả hiện tại để demo như thế nào cho hiệu quả nhất?

| Hạng mục demo | Mức sẵn sàng | Cách trình bày / điểm nhấn mạnh nhất |
|---|:---:|---|
| **Báo cáo, slide & tab biểu đồ đối chiếu (Web)** | **Sẵn sàng ngay** | Kể mạch 3 ý rõ ràng từ đợt chạy 07–08/12: **(1)** Đảm bảo điều kiện thực nghiệm sạch (vá lỗi `softclamp_grad_norm` → `clip_calls.soft = 0`); **(2)** Các điểm **khớp paper**: Bước 3 (`MAL 47,6%` >> `TTT 18,1%` & `SWA 0%`, ngoại suy 16K đạt 89% PK / 70% N; `MAL > LMM`; bỏ `Conv` sụp 0%) và Bước 2 (`Titans L=2` thắng `TTT-MLP` tới +46 điểm); **(3)** Đối chiếu khách quan các điểm **ngược paper** & giới hạn thực tế (OOM/chậm PyTorch thuần ở Bước 1, độ sâu cố định $P$ ở Bước 2, ablation 1 seed ở Bước 3, MAD ở Bước 3b, phân kỳ `lr=1e-3` ở Bước 4 và adapter LLM đóng băng ở Bước 7). |
| **Demo hỏi–đáp tương tác live (nhập văn bản tự do)** | **Chưa sẵn sàng từ PR #2** | Không dùng checkpoint Bước 7 (đoán mò 0% EM) hay Bước 4 đợt 1 (`mal` phân kỳ ppl 1.920). Chờ lượt chạy lại **Bước 4 với `lr = 3e-4`** hoàn tất để có mô hình LM hợp lệ cho demo sinh văn bản & Bước 5/6. |

### 4.2. Các giới hạn cần nêu minh bạch khi bảo vệ

1. **Chênh lệch quy mô:** Mô hình trong dự án nhỏ hơn paper hàng chục đến hàng trăm lần (0,75M–28M so với 170M–1,3B; 15M token so với 15B–100B token). Các hiệu ứng của paper (đặc biệt độ sâu $L_M$ và đóng góp của momentum/decay) có thể phụ thuộc quy mô.
2. **Thư viện cài đặt:** Dùng `titans-pytorch 0.6.0` (mã nguồn cộng đồng bằng PyTorch thuần, phải vá lỗi softclamp), không phải kernel song song tối ưu của tác giả Google Research.
3. **Điều chỉnh cấu hình để vừa GPU T4 (16 GB):** `mem_batch` tăng từ 16 lên 32 (Bước 3) và 64 (Bước 4); vị trí `conv` đặt trước bộ nhớ thay vì sau chiếu $q, k, v$; `MACLM` không có `conv`.
4. **Số seed:** Bước 2 và Bước 3b chạy đủ **3 seed**, nhưng Bước 3 và Bước 4 hiện mới có **1 seed**.

---

## 5. Cách tái tạo bộ biểu đồ

Toàn bộ 8 hình trong thư mục `roadmap/report_charts/` được sinh hoàn toàn bằng mã Python (chỉ cần `Pillow`, không phụ thuộc `matplotlib`):

```bash
python roadmap/generate_report_charts.py
```

Danh sách tệp hình đầu ra:
- `roadmap/report_charts/fig01_overview_10_experiments.png` — Tổng quan độ phủ 10 thực nghiệm trong paper
- `roadmap/report_charts/fig02_b1_throughput_vs_paper.png` — Bước 1 vs Paper Hình 10 & Hình 8
- `roadmap/report_charts/fig03_b2_depth_capacity_vs_paper.png` — Bước 2 vs Paper Hình 3/7 & Hình 8
- `roadmap/report_charts/fig04_b3_ablation_vs_paper.png` — Bước 3 vs Paper Bảng 4
- `roadmap/report_charts/fig05_sniah_extrapolation_vs_paper.png` — S-NIAH 1K–16K: Paper Bảng 2 vs Bước 3 mới (`S-NIAH-PK` & `S-NIAH-N`)
- `roadmap/report_charts/fig06_b3b_mad_vs_paper.png` — Bước 3b vs Paper Bảng 10
- `roadmap/report_charts/fig07_b4_pretrain_vs_paper.png` — Bước 4 (đường cong train loss) vs Paper Bảng 1
- `roadmap/report_charts/fig08_b7_qwen_ruler_diag.png` — Bước 7 (Qwen + adapter) & chẩn đoán kỹ thuật
