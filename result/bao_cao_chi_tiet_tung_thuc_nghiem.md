# Báo cáo Chi tiết Các Thực nghiệm Tái hiện Paper Titans (Đợt Mới Nhất 11–13/12/2026)

*Phạm vi: **chỉ tổng hợp bộ thực nghiệm mới nhất** thuộc nhánh `paper-repro` / `fix/fig3-depth-stability` (từ commit `da37387` tối 11/12/2026 đến `2b95ef9` sáng 13/12/2026) — thay thế hoàn toàn các lượt chạy cũ (Wikipedia tiếng Việt, BPE 16K, `titans-pytorch`) bằng **dữ liệu gốc của paper**, **tokenizer Llama 2 32K**, **bộ nhớ Titans song song theo chunk (`FastNeuralMemory`)**, và **quy trình tách cứng `train / val / test`**.*  
*Paper đối chiếu: **Titans: Learning to Memorize at Test Time** (NeurIPS 2025, [5479_Titans_Learning_to_Memori.pdf](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/docs/5479_Titans_Learning_to_Memori.pdf)).*

---

## Nền tảng kỹ thuật chung của đợt tái hiện mới (11–13/12/2026)

Trước khi đi vào từng thực nghiệm, toàn bộ 8 thực nghiệm dưới đây chia sẻ 3 thành phần lõi mới vừa xây dựng/cập nhật:

1. **Bộ nhớ dài hạn `FastNeuralMemory` ([fast_memory.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/common/fast_memory.py)):**
   - Cài đặt dạng song song theo chunk (Mục 3.2, phương trình 13–14 của paper): hệ số momentum $\eta_t$, decay $\alpha_t$ và bước học $\theta_t$ trong mỗi chunk $b=16$ token tính song song trong không gian log; gradient MLP tính tay dạng tích ngoài nên cập nhật cả chunk thành một phép nhân ma trận; cắt norm cứng gradient từng token ($\|\nabla\ell\|_F \le 1{,}0$).
   - `q, k, v` có `Conv1D` nhân quả kích thước 4 đặt **sau** phép chiếu, kích hoạt SiLU, chuẩn hóa L2 cho `q, k`. Phần đệ quy tính bằng `float32`.
   - **Bản sửa 12–13/12 (`7921315`, `50a5868`, `2b95ef9`):** Bỏ inner LayerNorm (gây nổ gradient $1/r^3$ khi BPTT), thêm kết nối residual ngoài $M(x) = x + \mathrm{MLP}(x)$ cùng hidden residual cho các lớp ẩn vuông ($L_M=3, 4$), dùng cơ chế gắn $W_0$ (`W_g = W_0 + (W_c - W_0).detach()` — vừa giữ bán kính phổ đệ quy $\le 1$ loại bỏ nổ Hessian bậc 2 qua 128 chunk, vừa bảo toàn meta-gradient cho trọng số khởi tạo $W_0$), và cắt norm gradient **riêng từng tầng** ($\|g_l\|_F \le 1{,}0$, khớp `titans-pytorch`).
2. **Kiến trúc khung Llama chung ([models.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/common/models.py)):**
   - `RMSNorm`, `RoPE`, `SwiGLU` cho toàn bộ biến thể (`transformer`, `swa`, `lmm`, `mal`, `mag`, `mac_lm`, `ttt_lmm`).
   - Riêng **`mac_lm`** được viết lại sáng 12/12 (`8b30145`) đúng phương trình 21–25: đọc $h_t = M^*_{t-1}(q_t)$ theo từng segment độ dài $W$, chạy attention trên `[persistent ‖ h_t ‖ S(t)]`, ghi đầu ra attention $y_t$ vào bộ nhớ $M_t = M_{t-1}(y_t)$, rồi trộn cổng đầu ra $y_t \cdot (1 + \tanh(W_g \cdot \mathrm{RMSNorm}(m)))$.
3. **Kỷ luật chống rò rỉ dữ liệu (`train / val / test`):**
   - **Train** chỉ dùng để cập nhật trọng số; **Val** chỉ dùng để chọn checkpoint (`ckpt_best.pt`) hoặc siêu tham số (`lr × wd`, epoch); **Test** hoàn toàn tách biệt và chỉ dùng để báo cáo kết quả cuối.

### Bảng tổng hợp 8 thực nghiệm của đợt mới nhất

| # | Thực nghiệm | Nền tảng | Đối chiếu Paper | Trạng thái hiện tại (12/12) |
|---|---|---|---|---|
| **TN1** | Bảng 10 — MAD chính thức (`paper_table10_*`) | Kaggle T4 | Bảng 10 (§G.8) | 4/5 mô hình xong (`swa, tf, lmm, ttt_lmm`); `mal` đang chạy |
| **TN2** | Chẩn đoán Memorization Bảng 10 (`paper_mem_probe`) | Kaggle T4 | Bảng 10 (cột Mem) | **Hoàn thành** |
| **TN3** | Bảng 4 — Ablation LM trên FineWeb-Edu (`paper_table4_*`) | Kaggle T4 | Bảng 4 (§4.5) | `p2` xong; `mac` mới chạy xong (phân kỳ); `p1` đang chạy |
| **TN4** | Hình 3/7 — Độ sâu bộ nhớ $L_M=1..4$ trên The Pile (`paper_fig3_depth`) | Kaggle T4 | Hình 3, 7 (§4.4) | **Hoàn thành** lần 3 (FOMAML) & lần 4 (`v3` $W_0$-attached + per-layer clip, 0 skips, đủ $L_M=1..4$) |
| **TN5** | Bảng 1 — Pretrain LM & Suy luận 9 tác vụ (`modal_app`: `prep→train→eval`) | Modal H100/A100 | Bảng 1, 6 (§4.2) | Code & 2 preset (`paper`, `small`) sẵn sàng; chưa có kết quả GPU |
| **TN6** | Bảng 2 — RULER S-NIAH Zero-shot `2K–16K` (`modal_app`: `ruler_sniah`) | Modal H100/A100 | Bảng 2 (§4.3) | Code sẵn sàng (dùng checkpoint TN5); chưa có kết quả GPU |
| **TN7** | Hình 8 & 10 — Throughput theo độ sâu & độ dài (`modal_app`: `throughput`) | Modal H100/A100 | Hình 8, 10 (§G.3–G.4) | Code sẵn sàng; chưa có kết quả GPU |
| **TN8** | Hình 9b — Fine-tune BABILong ≤16K (`paper_fig9_babilong`) | Kaggle T4 | Hình 9b (§G.1) | Code sẵn sàng (chờ checkpoint `mac_lm`, `mal` từ TN5) |

---

## NHÓM A — CÁC THỰC NGHIỆM CHẠY TRÊN KAGGLE T4 (ĐÃ CÓ / ĐANG CHẠY)

---

### TN1. Tái hiện Bảng 10 — Benchmark tổng hợp MAD chính thức (`paper_table10_*`)

*Mã nguồn: [madlab_suite.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/b3b_mad/madlab_suite.py), [run_madlab.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/b3b_mad/run_madlab.py) • Kết quả: [paper_table10_swa.json](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_table10_swa/paper_table10_swa.json), [paper_table10_transformer.json](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_table10_transformer/paper_table10_transformer.json), [paper_table10_lmm.json](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_table10_lmm/paper_table10_lmm.json), [paper_table10_ttt_lmm.json](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_table10_ttt_lmm/paper_table10_ttt_lmm.json).*

1. **Mục đích:**
   - Tái hiện **Bảng 10** của paper bằng **đúng bộ sinh dữ liệu chính thức `athms/mad-lab` (commit `0f49a45`)** trên 6 năng lực nền tảng (`Compression`, `In-Context Recall`, `Noisy Recall`, `Fuzzy Recall`, `Selective Copy`, `Memorization`), so sánh `Titans (LMM)` và `Titans (MAL)` với `Transformer`, `SWA`, `TTT-LMM`.
2. **Dữ liệu sử dụng & số lượng token:**
   - **Nguồn dữ liệu:** Clone trực tiếp `github.com/athms/mad-lab` (commit `0f49a452b84ca0d13f8eb9c1ffa649032376fb1b`), chạy mức cấu hình **`baseline`** của 6 tác vụ (paper lấy trung bình trên `baseline` + toàn bộ các mức khó `changes`; ở đây chạy `baseline` để vừa giới hạn 12 giờ GPU T4):
     - `compression`: `V=16`, `T=32`, `12.800` mẫu train → `409.600` token/epoch × `50` epoch = **`20,48M` token/cấu hình**.
     - `in_context_recall`: `V=16`, `T=128`, `multi_query=True`, `noise_vocab_size=0`, `12.800` mẫu train → `1,64M` token/epoch × `50` epoch = **`81,92M` token/cấu hình**.
     - `noisy_recall`: `V=32` (`16` token nhiễu, `frac_noise=0,2`), `T=128`, `12.800` mẫu train → **`81,92M` token/cấu hình**.
     - `fuzzy_recall`: `V=16` (`k_motif_size=3, v_motif_size=3`), `T=128`, `12.800` mẫu train → **`81,92M` token/cấu hình**.
     - `selective_copy`: `V=16` (`16` token cần chép), `T=256`, `12.800` mẫu train → **`163,84M` token/cấu hình**.
     - `memorization`: `V=256` (+1 token `INSERT`), `T=32`, `256` mẫu train → `8.192` token/epoch × `50` epoch = **`409.600` token/cấu hình**.
   - Mỗi tác vụ quét lưới `2 lr × 2 wd = 4` cấu hình → tổng lượng token qua mạng khoảng **`1,72 tỷ` token** cho mỗi mô hình trên đủ 6 tác vụ.
3. **Tham số mô hình, siêu tham số, tokenizer & cách làm:**
   - **Tokenizer:** Không dùng tokenizer ngôn ngữ; dùng **từ vựng số nguyên rời rạc riêng của từng tác vụ `mad-lab`** (`V = 16`, `32`, hoặc `257`).
   - **Kiến trúc & số tham số:** `d_model = 128`, `n_layers = 2`, `heads = 4`, `window = 32` (cố tình nhỏ hơn chuỗi `128–256` để SWA không biến thành full attention), `n_persist = 16`, `mem_depth = 2`, `expansion = 4.0`, `conv_mode = "qkv"`, `mem_impl = "fast"`. Dùng **`chunk = 16`** cho chuỗi dài và **`short_chunk = 4`** cho chuỗi ngắn ($T \le 4 \times \text{chunk}$, tức `compression` và `memorization` dài 32) để token cuối không bị mù nửa sau chuỗi.
     - Số tham số *(thay đổi nhẹ theo `V` của từng tác vụ)*:
       - `swa` & `transformer`: **`402.048`** (`V=16`) / `406.144` (`V=32`) / `463.744` (`V=257`).
       - `ttt_lmm`: **`413.576`** (`V=16`) / `417.672` (`V=32`) / `475.272` (`V=257`).
       - `lmm`: **`474.584`** (`V=16`) / `478.680` (`V=32`) / `536.280` (`V=257`).
       - `mal` (đang chạy): **`~605.912`** (`V=16`) / `667.608` (`V=257`).
   - **Siêu tham số huấn luyện:** `AdamW` (`betas = (0.9, 0.98)`), lịch học `cosine` với `warmup = 2%` (`steps // 50`), cắt norm gradient ngoài `1,0`, `batch = 128`, `epochs = 50` (mad-lab gốc 200), quét lưới `lr ∈ {5e-4, 1e-3} × wd ∈ {0,0; 0,1}`, `seed = 0`. Riêng tác vụ `compression` gắn thêm bộ giải mã `CompressionDecoder` lấy trạng thái ẩn tại vị trí token cuối `h[:, -1]` để tái tạo toàn bộ 32 token.
   - **Cách chia `train / val / test`:** Sinh bằng 3 bộ sinh số ngẫu nhiên độc lập (`seed`, `seed+1`, `seed+2`, cùng bảng `kv_map` cố định với `memorization`):
     - `train`: `12.800` mẫu cố định (`256` với `memorization`, `is_training=True`).
     - `val`: **`1.280` mẫu** (`is_training=False`) — bổ sung tách riêng so với `mad-lab` gốc (bản gốc chọn siêu tham số trực tiếp trên test gây rò rỉ).
     - `test`: **`1.280` mẫu** (`is_training=False`) — khóa hoàn toàn, chỉ chấm một lần cuối.
   - **Pipeline thực thi:** Mỗi mô hình chạy một notebook độc lập trên T4: `Clone mad-lab (checkout 0f49a45)` → `Chạy smoke test (--smoke: 1 epoch, d32)` → `Vòng lặp 6 tác vụ × 4 cặp (lr, wd)` → `Lưu trạng thái tốt nhất theo val sau mỗi 5 epoch (n_val_checks = 10)` → `Nạp lại trạng thái val tốt nhất, chấm test` → `Chọn cấu hình (lr, wd) có val cao nhất, ghi điểm test vào JSON`.
   - **Cách đánh giá:** Tỷ lệ token dự đoán đúng (argmax) trên toàn bộ các vị trí trả lời hợp lệ (`target != -100`; với `compression` là toàn bộ 32 vị trí giải mã), báo cáo theo `%` trên tập **test**.
4. **Kết quả & nhận xét sơ bộ so sánh với paper:**

   | Mô hình | Comp | ICR | Noisy ICR | Fuzzy ICR | SelCopy | Memorization | Trạng thái |
   |---|---:|---:|---:|---:|---:|---:|---|
   | **Transformer** | 66,9 | 100,0 | 100,0 | 95,6 | 100,0 | 100,0 | Xong (mốc) |
   | **SWA** *(W=32, đối chứng)* | 66,9 | 99,3 | 98,5 | 16,7 | 29,1 | 100,0 | Xong |
   | **Titans LMM** | 58,6 | 97,9 | 97,3 | 56,0 | 52,8 | 9,7* | Xong |
   | **TTT-LMM** *(đối chứng)* | 62,1 | 100,0 | 100,0 | 52,6 | 99,8 | 35,7* | Xong |
   | **Titans MAL** | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | Đang chạy |
   | *Paper Bảng 10 — Transformer* | *49,4* | *100,0* | *(gộp ICR)* | *48,2* | *95,9* | *83,8* | *(TB mọi mức)* |
   | *Paper Bảng 10 — Titans (LMM)* | *49,6* | *100,0* | *(gộp ICR)* | *49,7* | *99,4* | *83,5* | *(TB mọi mức)* |

   - **Nhận xét so với paper:** **Thuận một phần.** Vì chỉ chạy mức `baseline` dễ nhất nên điểm tuyệt đối cao hơn paper — chỉ so thứ hạng. `Titans LMM` vượt xa `SWA` ở `Fuzzy` (`56,0% vs 16,7%`) và `SelCopy` (`52,8% vs 29,1%`), đạt `~98%` ở `ICR/Noisy`, nhưng chưa bằng `Transformer` ở `Comp/Fuzzy/SelCopy` (do mới chạy 50 epoch và thiếu mức khó nơi attention bắt đầu nghẽn). Điểm bất thường duy nhất là `Memorization` quá thấp (`9,7%` ở LMM, `35,7%` ở TTT-LMM), đã được chẩn đoán dứt điểm ở **TN2**.

---

### TN2. Chẩn đoán cột Memorization của Bảng 10 (`paper_mem_probe`)

*Mã nguồn: [memorization_probe.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/b3b_mad/memorization_probe.py) • Kết quả: [paper_mem_probe.json](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_mem_probe/paper_mem_probe.json).*

1. **Mục đích:**
   - Truy tìm nguyên nhân `Titans LMM` chỉ đạt `9,7%` (và `TTT-LMM` `35,7%`) ở tác vụ `Memorization` trong TN1 dù paper báo `83,5%` ngang `Transformer` (`83,8%`). Kiểm định 3 giả thuyết: (a) thiếu số bước tối ưu (`50` epoch so với `200` epoch của `mad-lab`), (b) khởi tạo lớp `CausalDepthwiseConv` đồng nhất làm chậm phá đối xứng, và (c) cập nhật test-time learning (`no_ttl`) có làm nhiễu việc học bảng tra tĩnh không.
2. **Dữ liệu sử dụng & số lượng token:**
   - **Dữ liệu:** Tự sinh đúng định dạng `mad-lab` (`[k, INSERT]` lặp 16 lần, đích `[−100, kv[k]]` cố định trên toàn tập, `V = 256` + 1, `T = 32`).
   - **Số lượng token:** `256` mẫu train × `32` token = `8.192` token/epoch → **`409.600` token** ở `50` epoch (`100` bước optimizer) và **`1.638.400` token** ở `200` epoch (`400` bước optimizer).
3. **Tham số mô hình, siêu tham số, tokenizer & cách làm:**
   - **Tokenizer:** Từ vựng số nguyên `V = 257`.
   - **Kiến trúc & số tham số:** Giống hệt TN1 (`d_model=128, 2 lớp, 4 head, window=32, n_persist=16, short_chunk=4, mem_impl="fast"`): `transformer = 463.744`, `ttt_lmm = 475.272`, `lmm = 536.280`, `mal = 667.608`.
   - **Siêu tham số & các biến thể can thiệp:** `batch = 128`, `lr = 1e-3`, `wd = 0,0`, `seed = 0`, thử 10 cấu hình `model:epochs:lr[:patch]` với `epochs ∈ {50, 200}`, `patch = no_ttl` (đặt `lr_cap = 0` tắt test-time learning), `patch = conv_rand` (khởi tạo ngẫu nhiên mặc định PyTorch cho `Conv1D` thay vì khởi tạo đồng nhất).
   - **Cách chia `train / val / test`:** `256` mẫu train (seed 1), `1.280` mẫu val (seed 2), `1.280` mẫu test (seed 3) dùng chung một bảng ánh xạ `kv` (seed `12345`).
   - **Pipeline & cách đánh giá:** Chạy smoke 1 epoch → chạy tuần tự 10 cấu hình bằng đúng hàm `train_eval` của `run_madlab.py` → kiểm tra val `10` lần để chọn epoch tốt nhất → nạp lại trọng số tốt nhất và đo token-level accuracy trên 16 vị trí `INSERT` của tập **test**.
4. **Kết quả & nhận xét sơ bộ so sánh với paper:**
   - `lmm:50:1e-3` chỉ đạt **`3,9%`** (khớp hiện tượng `9,7%` ở TN1).
   - Khi chạy đúng **200 epoch** của `mad-lab` **hoặc** đổi sang **`conv_rand` ngay ở 50 epoch**:
     - `lmm:200:1e-3` = **`100,0%`** (đạt ở epoch 100); `lmm:200:1e-3:no_ttl` = **`100,0%`** (epoch 80); `lmm:50:1e-3:conv_rand` = **`100,0%`** (epoch 25); `lmm:200:1e-3:conv_rand` = **`100,0%`** (epoch 40).
     - `mal:200:1e-3` = **`100,0%`** (epoch 40); `mal:50:1e-3:conv_rand` = **`100,0%`** (epoch 25).
     - `ttt_lmm:200:1e-3` = **`98,8%`** (epoch 200); `ttt_lmm:50:1e-3:conv_rand` = **`100,0%`** (epoch 40).
     - `transformer:50:1e-3` = **`100,0%`** (epoch 40).
   - **Nhận xét so với paper:** **Thuận hoàn toàn Bảng 10** (`Titans LMM = Transformer = 100%`, khớp paper `83,5 ≈ 83,8`). Kết quả chứng minh `9,7%` ở TN1 thuần túy là hiệu ứng thiết lập (50 epoch trên 256 mẫu chỉ có 100 bước + conv khởi tạo đồng nhất làm chậm học dịch vị trí `k → INSERT`), không phải giới hạn của bộ nhớ Titans.

---

### TN3. Tái hiện Bảng 4 — Nghiên cứu cắt bỏ thành phần Ablation trên FineWeb-Edu (`paper_table4_p1`, `p2`, `mac`)

*Mã nguồn: [prepare_data.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/b4_pretrain/prepare_data.py), [ablation_lm.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/b3_ablation/ablation_lm.py) • Kết quả: [paper_table4_p2.json](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_table4_p2/paper_table4_p2.json), [paper_table4_mac.json](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_table4_mac/paper_table4_mac.json), [STATUS.md](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/STATUS.md).*

1. **Mục đích:**
   - Tái hiện **Bảng 4 (Cột 1 — Language Modeling PPL ↓)** trên đúng ngữ liệu và tokenizer của paper (FineWeb-Edu + Llama 2 32K) cho đủ 9 biến thể: `lmm` (gốc), `lmm_linear` ($L_M=1$), `lmm_noconv`, `lmm_nomom`, `lmm_nodecay`, `lmm_nopersist`, `mac_lm`, `mag`, `mal`. (Cột suy luận và BABILong của Bảng 4 không đo ở cỡ 20M vì dưới ngưỡng đoán mò.)
2. **Dữ liệu sử dụng & số lượng token:**
   - **Nguồn dữ liệu:** `HuggingFaceFW/fineweb-edu` (`sample-10BT`, streaming từ HuggingFace).
   - **Kho dữ liệu đã token hóa (`--max_tokens 40.000.000`):** `33.536` tài liệu, gồm **`40.291.962` token train**, `201.934` token val (`3` tài liệu dài ≥8K / `30.912` token), và `198.165` token test (`1` tài liệu dài ≥8K / `9.632` token).
   - **Số token huấn luyện:** **`30.000.000` token** cho mỗi biến thể (`1.831 bước × 16.384 token/bước = 29.999.104` token, `seq_len = 1.024`, `batch = 16` chuỗi/bước).
   - **Số token đánh giá:** `16` cửa sổ val × `1.024` token mỗi lần kiểm tra (10 lần trong quá trình train); báo cáo cuối trên tập **test** gồm `32` cửa sổ ở `1K` và `16` cửa sổ ở `2K, 4K` (`131.072` token eval/biến thể).
3. **Tham số mô hình, siêu tham số, tokenizer & cách làm:**
   - **Tokenizer:** **Llama 2 32K** (`NousResearch/Llama-2-7b-hf`, SentencePiece BPE công khai trùng `tokenizer.json` bản gốc, **`vocab = 32.000`**, `eos = 2`, `pad = 0`) — khớp Mục 4.1 của paper.
   - **Kiến trúc & số tham số:** `d_model = 256`, `n_layers = 4`, `heads = 8`, `window = 256`, `n_persist = 32`, `n_longterm = 32`, `chunk = 16`, `mem_batch = 16`, `depth = 2`, `expansion = 4.0`, `conv_mode = "qkv"`, `mem_impl = "fast"`, `inner_lr_cap = 0,1`, `init_decay_bias = -5,0`.
     - Số tham số thực tế: `lmm_linear ≈ 19,63M`, `lmm_nopersist = 19.850.720` (`19,85M`), `lmm / lmm_nodecay ≈ 19,86M`, `mal = 20.908.512` (`20,91M`), `mag = 21.171.680` (`21,17M`), `mac_lm = 21.695.968` (`21,70M`).
   - **Siêu tham số huấn luyện:** `AdamW` (`lr = 1e-3`, `wd = 0,1`, `betas = (0.9, 0.95)`), lịch học `cosine` (`warmup = 5%`, `min_ratio = 0,1`), `seed = 0`, dùng `MicroStepper` tự chia micro-batch khi OOM để giữ nguyên `16.384` token/bước.
   - **Cách chia `train / val / test`:** Chia **ổn định theo hash MD5** của 200 ký tự đầu mỗi tài liệu (`hash % 10.000`): `< 50` (`0,5%`) vào `val.bin`, `50..99` (`0,5%`) vào `test.bin`, phần còn lại (`99%`) vào `train.bin` — đảm bảo không trùng tài liệu giữa 3 tập và tái lập y hệt giữa các kernel (`p1`, `p2`, `mac`). Các tài liệu dài ≥8K được tách song song vào `long_val.bin` và `long_test.bin`.
   - **Pipeline thực thi:** Chia 3 kernel Kaggle song song (`p1`: 5 biến thể LMM ablation; `p2`: `lmm_nopersist, mac_lm, mag, mal`; `mac`: chạy lại riêng `mac_lm` chuẩn pt. 21–25). Mỗi kernel chạy: `Smoke dữ liệu giả + kiểm tra tính nhân quả chặt (check_causality: đổi nửa sau chuỗi không làm đổi logits nửa đầu, max_diff < 1e-4)` → `prepare_data 40M token` → `Train từng biến thể 30M token, đo val 10 lần và lưu state tốt nhất vào RAM` → `Nạp state tốt nhất, đánh giá trên test ở 1K, 2K, 4K` → `Ghi JSON` (sau đó gộp `p1 + p2 + mac` bằng `--merge`).
   - **Cách đánh giá:** Đo `ppl_all` (perplexity trên mọi token cửa sổ) và `ppl_tail` (perplexity trên 25% token cuối) trên cùng tập cửa sổ cố định (`seed` cố định) lấy từ `long_test.bin` (hoặc `concatenated_test` nếu ít hơn `max(4, n//4)` tài liệu dài); so sánh theo cặp NLL từng cửa sổ với `lmm` gốc bằng khoảng tin cậy bootstrap 95% (`paired_diff`).
4. **Kết quả & nhận xét sơ bộ so sánh với paper:**
   - **Đã hoàn thành `paper_table4_p2` (Test PPL `1K / 2K / 4K`, ~`6.544–7.346 tok/s` trên T4, 0 OOM):**

     | Biến thể | Tham số | Val loss tốt nhất (bước) | Test PPL 1K | Test PPL 2K | Test PPL 4K | Hạng (của mình) | Paper Bảng 4 PPL (Hạng) |
     |---|---:|---:|---:|---:|---:|---:|---:|
     | **`MAG`** | 21,17M | 4,636 (1831) | **115,17** | **120,89** | **113,60** | **1** | **25,70 (1)** |
     | **`MAL`** | 20,91M | 4,663 (1831) | **120,81** | **124,77** | **118,27** | **2** | **25,91 (2)** |
     | `−Persistent` | 19,85M | 4,816 (1831) | 140,17 | 143,77 | 138,36 | 3 | 27,63 (5) |
     | `MAC (bản cũ p2)` | 21,70M | 4,825 (1831) | 142,03 | 148,80 | 140,29 | 4 | 26,67 (3) |
     | `MAC (viết lại pt.21–25)` | 21,70M | *10,737 (183)* | *44.721* | *39.776* | *36.933* | *(phân kỳ)* | 26,67 (3) |
     | `LMM, Linear, −Conv, −Mom, −Decay (p1)` | ~19,6–19,9M | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | 27,01–29,04 |

   - **Nhận xét so với paper:** **Thuận một phần trên `p2`.** PPL tuyệt đối cao hơn paper ~4,5× do mô hình nhỏ hơn (~20M vs ≥170M) và ít hơn 500× token (30M vs 15B), nhưng **thứ hạng `MAG < MAL < −Persistent` khớp hoàn toàn Bảng 4** (5/6 cặp cùng thứ tự paper). Bản `MAC` cũ xếp cuối do lỗi ghi `h` thay vì `y_t`; bản `MAC` mới viết lại đúng pt. 21–25 trong `paper_table4_mac` vừa chạy xong nhưng **phân kỳ sau bước 183** (nhiều khả năng cần hạ `lr` hoặc tăng `warmup` / kiểm tra ổn định `FastNeuralMemory` như TN4). Đang chờ `p1` xong để đủ toàn bảng.

---

### TN4. Tái hiện Hình 3 / Hình 7 — Độ sâu bộ nhớ $L_M = 1..4$ trên The Pile (`paper_fig3_depth`)

*Mã nguồn: [pretrain.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/b4_pretrain/pretrain.py), [eval_ppl_length.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/b4_pretrain/eval_ppl_length.py), [fast_memory.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/common/fast_memory.py) • Kết quả & Log: [paper_fig3_ppl.json (v3)](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_fig3_depth_v3/paper_fig3_ppl.json), [paper-fig3-depth-v3.log](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_fig3_depth_v3/paper-fig3-depth-v3.log), [paper_fig3_ppl.json (FOMAML)](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_fig3_depth_fomaml/paper_fig3_ppl.json), [paper-fig3-depth-fomaml.log](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_fig3_depth_fomaml/paper-fig3-depth-fomaml.log), [run-error-lan1.log](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_fig3_depth/run-error-lan1.log), [run-error-lan2.log](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_fig3_depth/run-error-lan2.log).*

1. **Mục đích:**
   - Tái hiện **Hình 3 (và Hình 7)** của paper: huấn luyện `Titans (LMM)` với độ sâu bộ nhớ tăng dần $L_M \in \{1, 2, 3, 4\}$ trên dữ liệu The Pile để kiểm chứng xem bộ nhớ MLP càng sâu có cho perplexity càng thấp ở mọi độ dài chuỗi `1K → 8K` hay không. (Không có đối chứng Mamba vì `mamba-ssm` không chạy trên T4.)
2. **Dữ liệu sử dụng & số lượng token:**
   - **Nguồn dữ liệu:** `monology/pile-uncopyrighted` (The Pile đã loại các phần dính bản quyền Books3… — bản mở gần nhất với The Pile gốc của paper).
   - **Kho dữ liệu đã token hóa (`--max_tokens 110.000.000`):** `68.352` tài liệu, gồm **`110.198.026` token train**, `546.151` token val (`13` tài liệu dài ≥8K / `235.698` token), và `505.675` token test (`9` tài liệu dài ≥8K / `185.990` token).
   - **Số token huấn luyện:** **`25.000.000` token** cho mỗi độ sâu (`1.525 bước × 16.384 token/bước = 24.985.600` token, `seq_len = 2.048`, `batch = 8` chuỗi/bước → tổng 4 mô hình = **`100M` token**).
   - **Số token đánh giá:** `32` cửa sổ trên `long_test.bin` ở $L \in \{1024, 2048, 4096, 8192\}$ = **`491.520` token test/mô hình**.
3. **Tham số mô hình, siêu tham số, tokenizer & cách làm:**
   - **Tokenizer:** **Llama 2 32K** (`NousResearch/Llama-2-7b-hf`, `vocab = 32.000`, `eos = 2`, `pad = 0`).
   - **Kiến trúc & số tham số:** `arch = lmm`, $L_M \in \{1, 2, 3, 4\}$, `d_model = 256`, `n_layers = 4`, `heads = 8`, `n_persist = 32`, `chunk = 16`, `mem_batch = 16`, `expansion = 4.0`, `conv_mode = "qkv"`, `mem_impl = "fast"`.
     - Số tham số chính xác (cố định độ rộng lớp ẩn khi tăng $L_M$, đúng paper): **`lmm_d1 = 19,63M`**, **`lmm_d2 = 19,86M`**, **`lmm_d3 = 20,38M`**, **`lmm_d4 = 20,91M`**.
   - **Siêu tham số huấn luyện (tiến hóa qua 4 lần chạy):**
     - `AdamW` (`wd = 0,1`, `betas = (0.9, 0.95)`), `cosine` (`warmup = 5%`, `min_ratio = 0,1`), đo val & lưu checkpoint mỗi `500` bước (và tại bước cuối `1.525`).
     - *Lần 1:* `lr = 1e-3`, `inner_lr_cap = 0,1` → `L_M = 4` bị NaN.
     - *Lần 2:* `lr = 1e-3` cho `L_M = 1, 2`; `lr = 5e-4` cho `L_M = 3, 4` (`inner_lr_cap = 0,1`) → train đủ 4 độ sâu nhưng `L_M = 3, 4` kém (`348,2` và `1.580,4`), eval dừng do giới hạn recompile `torch.compile`.
     - *Lần 2b (`paper-fig3-depth-c-a121632`):* Hạ `inner_lr_cap = 0,01`, giữ `lr = 1e-3` full 2nd-order → `d1 = 104,43`, `d2 = 116,61`, `d3 = 195,85` (5 skips), `d4` kẹt `grad không hữu hạn` liên tục từ bước 193.
     - *Lần 3 (`paper-fig3-depth-fomaml`, commit `50a5868` — hoàn thành đủ 4 độ sâu + eval):* **Cùng `lr = 1e-3`** cho cả 4 độ sâu, **`inner_lr_cap = 0,01`**, `eta_cap = 0,95`, **hidden residuals** cho lớp ẩn vuông ($L_M=3, 4$), **FOMAML first-order inner-grad** (`W.detach()` khi tính $\nabla\ell$), nâng giới hạn recompile `torch.compile`, và `--max_consecutive_skips 30`.
     - *Lần 4 (`paper-fig3-depth-v3`, commit `2b95ef9` — **tối ưu mới nhất, hoàn thành đủ 4 độ sâu + eval**):* Giữ nguyên lịch học `lr = 1e-3`, `inner_lr_cap = 0,01`, `eta_cap = 0,95`, đồng thời nâng cấp 3 điểm cốt lõi trong `FastNeuralMemory`: (1) nối tắt ngoài $M(x) = x + \mathrm{MLP}(x)$ + hidden residual + khởi tạo `xavier_uniform` (khớp `titans-pytorch` `MemoryMLP`), (2) cắt norm gradient **riêng từng tầng** ($\|g_l\|_F \le 1{,}0$) thay vì gộp chung mọi tầng, và (3) cơ chế **$W_0$-attached** $W_{\text{grad}} = W_0 + \mathrm{stopgrad}(W_c - W_0)$ để giữ bán kính phổ đệ quy $\le 1$ (không nổ BPTT) mà vẫn bảo toàn meta-gradient bậc 2 vào trọng số khởi tạo $W_0$.
   - **Cách chia `train / val / test`:** Hash MD5 cố định (`val_frac = 0,005`, `test_frac = 0,005`, `long_min = 8.192`). Trong lúc train, `val_loss()` luôn đặt lại `seed = 12345` để mọi lần kiểm tra và mọi độ sâu chấm trên đúng cùng các cửa sổ val; checkpoint tốt nhất theo val loss được lưu riêng vào `ckpt_best.pt`.
   - **Pipeline thực thi:** `Unit test toán học & ổn định gradient (test_fast_memory cho L_M=1..4)` → `Smoke prepare_data + pretrain` → `Tải & token hóa 110M token pile-uncopyrighted` → `Pretrain tuần tự L_M = 1, 2, 3, 4 (mỗi mô hình chế độ soft-fail)` → `Nạp đủ 4 ckpt_best.pt, chạy eval_ppl_length --split test ở 1K, 2K, 4K, 8K`.
   - **Cách đánh giá:** Báo cáo `ppl_all` và `ppl_tail` (25% token cuối) trên `long_test.bin` (32 cửa sổ giống hệt nhau cho cả 4 độ sâu) tại `1K, 2K, 4K, 8K`.
4. **Kết quả & nhận xét sơ bộ so sánh với paper:**
   - **Kết quả lần 4 tối ưu nhất (`paper-fig3-depth-v3`, $W_0$-attached + per-layer clip + $x + \mathrm{MLP}(x)$, tổng ~4 giờ 36 phút trên T4, `0` bước NaN/Inf trên cả 4 độ sâu — lấy từ [paper_fig3_ppl.json](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_fig3_depth_v3/paper_fig3_ppl.json)):**

     | $L_M$ | Tham số | Thời gian / Tốc độ (T4) | Skips | Best Val PPL (bước) | Test PPL `1K / 2K / 4K / 8K` | Test `ppl_tail` `1K / 2K / 4K / 8K` |
     |---:|---:|---|---:|---:|---|---|
     | **1** | 19,63M | 36,4 phút (`11.504 tok/s`) | 0 | **110,47** (1500) | **84,19 / 89,75 / 82,05 / 94,92** | **72,94 / 82,64 / 81,91 / 105,14** |
     | **2** | 19,86M | 55,4 phút (`7.549 tok/s`) | 0 | **123,29** (1525) | **89,55 / 95,63 / 87,77 / 100,96** | **77,68 / 89,23 / 88,98 / 112,42** |
     | **3** | 20,38M | 78,0 phút (`5.358 tok/s`) | 0 | 133,05 (1500) | 95,62 / 103,80 / 95,97 / 110,24 | 82,48 / 95,62 / 97,45 / 122,97 |
     | **4** | 20,91M | 99,8 phút (`4.186 tok/s`) | 0 | 139,39 (1525) | 98,49 / 106,07 / 98,88 / 112,24 | 85,34 / 98,75 / 101,22 / 125,60 |

   - **Kết quả lần 3 đối chiếu (`paper-fig3-depth-fomaml`, tổng ~4 giờ 12 phút trên T4, `0` bước NaN/Inf — lấy từ [paper_fig3_ppl.json](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/results/kaggle/paper_fig3_depth_fomaml/paper_fig3_ppl.json)):**

     | $L_M$ | Tham số | Thời gian / Tốc độ (T4) | Skips | Best Val PPL (bước) | Test PPL `1K / 2K / 4K / 8K` | Test `ppl_tail` `1K / 2K / 4K / 8K` |
     |---:|---:|---|---:|---:|---|---|
     | **1** | 19,63M | 35,3 phút (`11.839 tok/s`) | 0 | **105,11** (1525) | **81,34 / 86,75 / 78,86 / 91,72** | **70,40 / 79,98 / 78,77 / 101,04** |
     | **2** | 19,86M | 51,5 phút (`8.115 tok/s`) | 0 | 139,24 (1500) | 99,30 / 110,67 / 101,93 / 117,08 | 86,27 / 102,59 / 103,93 / 129,79 |
     | **3** | 20,38M | 70,6 phút (`5.915 tok/s`) | 0 | 139,76 (1500) | 101,80 / 112,13 / 103,74 / 119,10 | 89,56 / 103,98 / 106,23 / 131,70 |
     | **4** | 20,91M | 88,8 phút (`4.704 tok/s`) | 0 | **135,46** (1525) | 99,70 / **109,99 / 100,89 / 115,50** | 86,97 / **102,19 / 102,15 / 127,38** |

   - **Tiến bộ qua các lần chạy (lần 2 → lần 3 → lần 4):**
     - Bản lần 2 chưa vá (`run-error-lan2.log`) có `d3 = 348,2`, `d4 = 1.580,4` và crash lúc eval.
     - Bản lần 3 (FOMAML) khử triệt để phân kỳ (`0` skips) và đưa `d4` xuống `135,46` (tốt nhất nhóm MLP sâu trong lần 3), nhưng cắt mất meta-gradient vào $W_0$ và cắt norm gộp chung mọi tầng khiến `d2..d4` tụt lại `+24–27` PPL so với `d1` ở Test `8K`.
     - **Bản lần 4 (`v3`) cải thiện mạnh toàn bộ các mô hình MLP sâu ($L_M \in \{2, 3, 4\}$) trên mọi mốc Test `1K → 8K`** (đồng thời vẫn giữ `0` skips):
       - `d2`: Val giảm **`−15,95`** (`139,24 → 123,29`), Test `8K` giảm **`−16,12`** (`117,08 → 100,96`), thu hẹp **~76%** khoảng cách với `d1` (từ `+25,36` xuống chỉ còn **`+6,04` PPL** ở Test `8K` và `+5,36` PPL ở Test `1K`).
       - `d3`: Val giảm **`−6,71`** (`139,76 → 133,05`), Test `8K` giảm **`−8,86`** (`119,10 → 110,24`).
       - `d4`: Tuy Val tăng nhẹ (`135,46 → 139,39`), **cả 4 mốc Test `1K / 2K / 4K / 8K` đều tốt hơn lần 3** (`99,70 → 98,49`, `109,99 → 106,07`, `100,89 → 98,88`, `115,50 → 112,24`, tức giảm **`−3,26` PPL** ở `8K`).
       - Riêng `d1` tăng nhẹ (`105,11 → 110,47`) do kết nối tắt ngoài $x + Wx$ đổi dạng bộ nhớ tuyến tính thuần $Wx$ sang $(I + W)x$.
   - **Nhận xét đối chiếu với paper (Hình 3: cỡ 170M–760M trên The Pile, $L_M=1 \to 4$ giảm dần PPL từ `~16,0 → 15,5 → 15,3` trên `2K–32K`):**
     - **Điểm đạt được:** Khắc phục triệt để mất ổn định số học ở $L_M = 3, 4$ (`0` skips, không NaN/OOM); chứng minh thực nghiệm vai trò then chốt của meta-gradient $W_0$ và per-layer grad clipping (giúp $L_M = 2..4$ giảm `3–16` PPL trên tập test và rút khoảng cách `d2` vs `d1` xuống còn `~5–6` PPL); tốc độ huấn luyện giảm dần theo $L_M$ (`11.504 → 7.549 → 5.358 → 4.186 tok/s`, tức `d4` chậm hơn `d1` khoảng `2,75×`) khớp định tính xu hướng **Hình 8** của paper.
     - **Điểm chưa khớp paper (thứ hạng $L_M=1 < 2 < 3 < 4$ ở lần 4):** Trên ngân sách Kaggle T4 (**~20M tham số**, trong đó riêng embedding + LM head Llama 2 32K đã chiếm `16,4M`, chỉ còn `3,2–4,5M` cho 4 lớp backbone + bộ nhớ với `d_head = 32`, và chỉ train **`25M` token = `1.525` bước**, ít hơn paper `~600×`), bộ nhớ nông `L_M = 1` và `L_M = 2` hội tụ nhanh hơn rõ rệt so với MLP 3–4 tầng (tại bước `1.525`, Val PPL của `d2..d4` vẫn đang giảm mạnh từ bước `1.000 → 1.525`). Ngoài ra, trong **lần 3 (FOMAML thuần)** `d4` vượt cả `d2, d3` (`115,50` vs `117,08 / 119,10` ở `8K`), còn trong **lần 4 (`v3`)** mọi MLP sâu đều mạnh hơn hẳn lần 3 nhưng lợi thế độ sâu $L_M = 3, 4 > 1, 2$ như Hình 3 của paper chỉ thực sự bộc lộ khi tăng quy mô mô hình (`≥170M`, `d_head ≥ 48`) và lượng token pretrain (`≥1B–15B` token, ngữ cảnh `16K–32K`).

---

## NHÓM B — CÁC THỰC NGHIỆM TRÊN MODAL (H100 / A100) & NỐI TIẾP KAGGLE (CODE ĐÃ HOÀN THIỆN, CHỜ KẾT QUẢ GPU)

---

### TN5. Tái hiện Bảng 1 — Pretrain LM & Suy luận thường thức Zero-shot (`modal_app.py` + `lm_harness.py`)

*Mã nguồn: [modal_app.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/modal_app.py), [lm_harness.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/paper_eval/lm_harness.py), [PAPER_REPRO.md](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/PAPER_REPRO.md).*

1. **Mục đích:**
   - Tái hiện **Bảng 1** (cũng như Bảng 6) của paper: pretrain công bằng cùng số token cho 5 kiến trúc (`transformer`, `lmm`, `mac_lm`, `mag`, `mal`; tùy chọn thêm `ttt_lmm`) rồi đánh giá zero-shot trên **đủ 9 tác vụ / 10 cột chuẩn** của paper (`Wiki. ppl`, `LMB. ppl/acc`, `PIQA`, `Hella.`, `Wino.`, `ARC-e`, `ARC-c`, `SIQA`, `BoolQ`) kèm PPL test ngoại suy `1K–16K`.
2. **Dữ liệu sử dụng & số lượng token:**
   - **Dữ liệu pretrain:** `HuggingFaceFW/fineweb-edu` (`sample-10BT`), giai đoạn `--stage prep` token hóa sẵn **`800.000.000` token (800M token)** lưu lâu dài trên Modal Volume `/vol/data/fineweb_llama2` (đủ để không lặp dữ liệu tới ngân sách ~\$60 H100).
   - **Số token huấn luyện mỗi mô hình:**
     - **Preset `paper` (mặc định):** Tự động tính `T` theo tốc độ thực đo từ `--stage probe` sao cho tổng chi phí 5 mô hình không vượt `--budget-usd` (mặc định `\$20` trên H100 ≈ **`10^8` token/mô hình**, làm tròn theo bội số `524.288` token/bước; paper dùng `15B` token), hoặc đặt cố định bằng `--steps` / `--tokens`.
     - **Preset `small` (cập nhật 12/12):** Mặc định **`458 bước × 65.536 token/bước = 30.015.488` token (~30M token)** mỗi mô hình.
   - **Dữ liệu đánh giá:** `test.bin` / `long_test.bin` của FineWeb-Edu + 9 bộ benchmark công khai tải tự động qua `lm-evaluation-harness==0.4.13`.
3. **Tham số mô hình, siêu tham số, tokenizer & cách làm:**
   - **Tokenizer:** **Llama 2 32K** (`NousResearch/Llama-2-7b-hf`, `vocab = 32.000`, `bos = 1`, `eos = 2`, dùng hàm `encode_pair` xử lý chuẩn ranh giới token SentencePiece).
   - **Kiến trúc & 2 cấu hình Preset (`modal_app.py`):**
     - **Preset `paper` (khớp Bảng 5 dòng 170M):** `d_model = 768`, `n_layers = 12`, `heads = 16`, `seq_len = 4.096`, `batch_tokens = 524.288` (`128` chuỗi 4K, đúng Phụ lục E.1 paper), `lr = 3e-3` (đúng Bảng 5), `warmup = 5%`, `wd = 0,1`, `window = 2.048` (SWA của MAL/MAG) và `512` (segment MAC), `n_persist = 128` (`0` với Transformer++), `n_longterm = 256`, `chunk = 16`, `mem_impl = "fast"`, `amp = bf16`, bật `--mem_saving` (gradient checkpointing từng block + loss chia đoạn `8.192` token). Cỡ tham số: **`~170M`**.
     - **Preset `small`:** `d_model = 384`, `n_layers = 5`, `heads = 8`, `seq_len = 4.096`, `batch_tokens = 65.536`, `lr = 3e-4`, `warmup = 10%`, `wd = 0,1`, cùng `window / n_persist / bf16 / --mem_saving`. Cỡ tham số: **`~33–40M`**.
   - **Cách chia `train / val / test`:** FineWeb-Edu tách theo hash MD5 thành `99,6% train` / `0,2% val` / `0,2% test` (`long_min = 16.384`). Trong lúc train, đo val mỗi `25` bước và lưu `ckpt_best.pt` theo val loss thấp nhất. Khi đánh giá `lm-eval`, mỗi tác vụ dùng đúng split đánh giá chuẩn (`wikitext` trên test; `piqa, hellaswag, social_iqa, boolq…` trên validation vì test không công khai nhãn, giống chuẩn mọi paper).
   - **Pipeline thực thi (`modal run --detach roadmap/modal_app.py --stage all`):**
     1. Chạy song song 3 tác vụ đầu: `prep` (16 CPU, 32 GB RAM) ‖ `probe` (GPU kiểm tra `gpu_check_fast_memory` compile khớp eager + quét `micro_bsz` nhanh nhất không OOM) ‖ `throughput` (TN7).
     2. Hàm `plan_tokens` chia đều ngân sách thành cùng số token `T` cho cả 5 mô hình.
     3. Train song song 5 mô hình trên 5 container GPU độc lập (tối đa `7,5` giờ/lượt, tự động `--resume` tối đa 5 lượt từ `ckpt.pt` lưu trên Volume).
     4. Mô hình nào train xong lập tức kích hoạt `evaluate.remote()` trên `ckpt_best.pt`: chạy tuần tự `eval_ppl_length` (`test`, `1K–16K`) → `lm_harness` (TN5) → `ruler_sniah` (TN6), ghi trạng thái vào `pipeline_status.json`.
   - **Cách đánh giá (`lm_harness.py`):** Bọc mô hình qua lớp `ProjectLM(lm_eval.api.model.LM)`, chạy `num_fewshot = 0`, `bf16`, `max_len = 4.096`, `batch_tokens = 65.536`:
     - `wikitext`: `loglikelihood_rolling` (cửa sổ rời nhau `context_len=1`), báo `word_perplexity`.
     - `lambada_openai`: báo cả `perplexity` và `acc`.
     - 7 bộ suy luận: `HellaSwag` và `ARC-c` dùng `acc_norm`; `PIQA`, `WinoGrande`, `ARC-e`, `SIQA`, `BoolQ` dùng `acc`; tính thêm trung bình `Avg.` của 8 cột accuracy.
4. **Kết quả & nhận xét sơ bộ so sánh với paper:**
   - **Trạng thái:** Đã kiểm chứng toàn bộ chuỗi chạy trên CPU (`pytest` 32/32, `lm_harness --smoke` trên `wikitext, piqa, arc_easy`), **chưa có kết quả GPU từ Modal tải về repo**.
   - **Kỳ vọng & rủi ro đối chiếu:** Paper báo ở cỡ 340M–1,3B (15B–100B token), các biến thể Titans (`MAG/MAL/MAC/LMM`) vượt `Transformer++` và `TTT` ở cả PPL lẫn `Avg.`. Với ngân sách `\$20` (~`0,1–0,2B` token ở preset `paper` hoặc `30M` token ở preset `small`), PPL trên `test.bin` và `WikiText` sẽ cho thấy rõ thứ hạng kiến trúc, còn điểm 7 tác vụ commonsense nhiều khả năng mới nhích nhẹ trên mức đoán mò (cần `≥1B` token để tách rõ).

---

### TN6. Tái hiện Bảng 2 — RULER S-NIAH Zero-shot `2K–16K` (`paper_eval/ruler_sniah.py`)

*Mã nguồn: [ruler_sniah.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/paper_eval/ruler_sniah.py), [ruler_en.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/b7_qwen_ruler/ruler_en.py).*

1. **Mục đích:**
   - Tái hiện **Bảng 2** của paper: đo khả năng truy xuất "cây kim trong đống cỏ khô" (**S-NIAH-PK**, **S-NIAH-N**, **S-NIAH-W**) hoàn toàn **zero-shot** trên các checkpoint pretrain của TN5 từ `2K → 16K` token (ngoại suy gấp 4× chiều dài train `4K`).
2. **Dữ liệu sử dụng & số lượng token:**
   - **Huấn luyện thêm:** **`0` token** (đánh giá zero-shot thuần túy).
   - **Dữ liệu đánh giá:** Mẫu câu đúng nguyên văn của RULER (`niah_single_1/2/3`):
     - `S-NIAH-PK` (`s1`): haystack là câu nhiễu lặp lại, giá trị số 7 chữ số.
     - `S-NIAH-N` (`s2`): haystack là bộ **essay Paul Graham gốc** tải từ `gkamradt/LLMTest_NeedleInAHaystack`, giá trị số 7 chữ số.
     - `S-NIAH-W` (`s3`): haystack là essay Paul Graham, giá trị UUID 36 ký tự.
   - **Số mẫu & số token eval:** `3 tác vụ × 4 độ dài (2K, 4K, 8K, 16K) × 100 mẫu/ô` (`--n 100` trong `modal_app.py`) = **`1.200` mẫu/mô hình** (**~`9,0M` token eval/mô hình**).
3. **Tham số mô hình, siêu tham số, tokenizer & cách làm:**
   - **Mô hình & Tokenizer:** Nạp trực tiếp `ckpt_best.pt` từ TN5 (`~170M` ở preset `paper` hoặc `~33–40M` ở preset `small`) và `tokenizer.json` Llama 2 `32.000` vocab.
   - **Cách chia `train / val / test`:** Không train, không chọn siêu tham số; toàn bộ `1.200` mẫu test sinh mới hoàn toàn theo seed cố định riêng cho từng ô `(tác vụ, độ dài)` để mọi mô hình chấm trên cùng tập đề.
   - **Pipeline thực thi:** Chạy tự động ngay sau `lm_harness` trong `modal_app.py::evaluate`: tải và cache essay Paul Graham → token hóa bằng Llama 2 → sinh đủ 12 ô `(tác vụ, độ dài)` giữ nguyên độ dài gốc từng mẫu → gộp batch theo `batch_tokens = 65.536` bằng cách **đệm phải (right-padding)** (do mô hình nhân quả nên đệm phải không ảnh hưởng tiền tố và không bao giờ cắt mất cây kim ở đầu ngữ cảnh) → chạy forward `bf16` → lưu `table2_<model>.json`.
   - **Cách đánh giá:** Chấm **Greedy Exact Match bằng một lượt forward duy nhất (teacher forcing)**: một mẫu được tính đúng (`1`) khi và chỉ khi `argmax` tại **mọi** vị trí token của đáp án đều trùng khớp token đáp án gốc (tương đương sinh tham lam ra chính xác đáp án ngay sau câu hỏi; chặt hơn RULER gốc một chút nhưng nhanh hơn hàng chục lần). Báo cáo `% EM` kèm khoảng tin cậy bootstrap 95% (`boot_ci`) cho từng ô.
4. **Kết quả & nhận xét sơ bộ so sánh với paper:**
   - **Trạng thái:** Đã kiểm tra chạy smoke trên CPU (`--smoke`, `L=512, 1024`), **chưa có kết quả GPU từ Modal**.
   - **Lưu ý đối chiếu với paper (Bảng 2: Titans MAC/MAL đạt `96–99%` tới 16K; TTT tụt xuống `4,4%` ở S-NIAH-N 16K):** Do năng lực truy xuất zero-shot chỉ xuất hiện khi lượng token pretrain vượt ngưỡng hình thành induction heads, nếu chạy ở mức `30M–200M` token (ít hơn paper 75–500×), kết quả nhiều khả năng vẫn ở mức thấp/0% và cần ghi rõ giới hạn ngân sách token khi đối chiếu Bảng 2.

---

### TN7. Tái hiện Hình 8 & Hình 10 — Đo thông lượng huấn luyện trên GPU lớn (`modal_app.py`: `throughput`)

*Mã nguồn: [throughput_bench.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/b1_throughput/throughput_bench.py), [modal_app.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/modal_app.py).*

1. **Mục đích:**
   - Tái hiện **Hình 8** (tốc độ huấn luyện giảm theo độ sâu bộ nhớ $L_M = 1..4$) và **Hình 10** (tốc độ huấn luyện theo độ dài chuỗi `2K → 16K` giữa các kiến trúc `Transformer++`, `SWA`, `LMM`, `MAG`, `MAL`, `MAC`, `TTT-LMM`) trên GPU lớn (H100/A100, `bf16`) bằng bộ nhớ song song theo chunk `FastNeuralMemory`.
2. **Dữ liệu sử dụng & số lượng token:**
   - **Dữ liệu:** Chuỗi token nguyên ngẫu nhiên phân phối đều trong `[0, 32000)`.
   - **Số lượng token:** Giữ cố định **`32.768` token/batch** ($B \times L = 32.768$, tức $B \in \{16, 8, 4, 2\}$ cho $L \in \{2048, 4096, 8192, 16384\}$). Mỗi ô đo chạy `2` bước warmup + `4` bước tính giờ (`196.608` token/ô đo).
3. **Tham số mô hình, siêu tham số, tokenizer & cách làm:**
   - **Tokenizer:** Không dùng tokenizer văn bản; mô phỏng kích thước từ vựng **`vocab = 32.000`** đúng Llama 2 để lớp embedding và projection head chiếm đúng tỷ lệ thời gian/VRAM như khi pretrain thật.
   - **Kiến trúc & cấu hình:** Chạy theo preset đang chọn (`paper`: `d768, 12 lớp, 16 head`, ~170M; hoặc `small`: `d384, 5 lớp, 8 head`, ~33–40M), `amp = bf16`, `mem_impl = "fast"`, `chunk = 16`, `window = 2.048` (riêng `mac_lm` đặt `window = 512`).
     - Nhóm Hình 8 (`fig8_throughput.json`): `lmm_d1, lmm_d2, lmm_d3, lmm_d4`.
     - Nhóm Hình 10 (`fig10_throughput.json` & `fig10_throughput_mac.json`): `transformer, swa, lmm, mag, mal, ttt_lmm` và `mac_lm`.
   - **Chia tập / Pipeline / Cách đánh giá:** Không chia tập dữ liệu (benchmark thuần hiệu năng). Với mỗi `(mô hình, L)`: reset peak VRAM → chạy `2` bước warmup (`forward + backward + AdamW`) → đồng bộ CUDA (`torch.cuda.synchronize`) → đo thời gian trung bình `dt` của `4` bước → tính **`tok_per_s = (B × L) / dt`**, `sec_per_step`, và **`peak_gb` (VRAM đỉnh)**; bắt ngoại lệ `OutOfMemoryError` và ghi `"OOM"` thay vì dừng chương trình.
4. **Kết quả & nhận xét sơ bộ so sánh với paper:**
   - **Trạng thái:** Đã kiểm chứng smoke trên CPU (`--mem_impl fast --amp bf16`), **chưa có kết quả H100/A100**.
   - **Lưu ý đối chiếu:** Chỉ so **xu hướng đường cong** (tốc độ ổn định theo $L$ so với độ dốc $O(L^2)$ của `Transformer++`, và tốc độ giảm dần theo $L_M=1..4$), không so giá trị tuyệt đối vì paper dùng kernel tùy biến ở mức CUDA/Triton còn dự án dùng PyTorch + `torch.compile`.

---

### TN8. Tái hiện Hình 9b — Fine-tune BABILong ≤16K (`paper_fig9_babilong`)

*Mã nguồn: [babilong.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/b6_babilong/babilong.py), [build_notebooks.py](file:///d:/Thanh/TLHT/HK%209/HTTM/workspace/httm-cuoi-ky/roadmap/kaggle/build_notebooks.py).*

1. **Mục đích:**
   - Tái hiện **Hình 9b (thiết lập fine-tuning)** của paper: fine-tune các checkpoint đã pretrain trên FineWeb-Edu (`mac_lm` và `mal` từ TN5) trên tập train chính thức của BABILong (`0K–4K`), sau đó đánh giá khả năng lập luận đa bước trên ngữ cảnh rất dài tới **`16K`** (ngoại suy 4× so với độ dài fine-tune).
2. **Dữ liệu sử dụng & số lượng token:**
   - **Dữ liệu train:** `RMT-team/babilong-train-5k-samples`, 5 tác vụ suy luận `qa1–qa5` × 3 độ dài `0k, 2k, 4k` (bộ train chính thức không có `1k`) × `2.000` mẫu train (+ `50` mẫu tách làm val) mỗi ô = **`30.000` mẫu train** và `750` mẫu val.
   - **Số token fine-tune:** `3.000 bước × accum 8 = 24.000` lượt mẫu (độ dài TB ~`2.000` token/mẫu, cắt trái nếu vượt `--max_len 4.200`) → **~`48M` token ngữ cảnh** mỗi mô hình (loss chỉ tính trên các token đáp án + `eos`).
   - **Dữ liệu test:** Bộ test chính thức `RMT-team/babilong`, 5 tác vụ `qa1–qa5` × 6 độ dài `0k, 1k, 2k, 4k, 8k, 16k` × `100` mẫu/ô = **`3.000` mẫu test/mô hình** (`eval_max_len = 17.000`, tổng **~`15,5M` token eval**).
3. **Tham số mô hình, siêu tham số, tokenizer & cách làm:**
   - **Mô hình & Tokenizer:** Nạp `mac_lm/ckpt_best.pt` và `mal/ckpt_best.pt` cùng `tokenizer.json` (Llama 2 `32.000` vocab, `eos = 2`) từ dataset Kaggle `titans-paper-ckpts` (xuất từ Modal Volume TN5). Khớp cỡ `~170M` (preset `paper`) hoặc `~33–40M` (preset `small`).
   - **Siêu tham số fine-tune:** `AdamW` (`lr = 3e-4`, `wd = 0,0`), lịch học `cosine` (`warmup = 5%`, `min_ratio = 0,1`), `steps = 3.000`, `accum = 8`, cắt norm gradient `1,0`, `--amp fp16` (kèm `GradScaler` cho GPU T4), chỉ tính `log_softmax` trên đúng `A` vị trí token đáp án để tránh tràn VRAM ở chuỗi 17K.
   - **Cách chia `train / val / test`:** Từ mỗi ô `(length, task)` của `babilong-train-5k-samples`, lấy ngẫu nhiên `2.050` mẫu rồi cắt `2.000` mẫu đầu làm **train** và **`50` mẫu cuối làm val** (không trùng nhau, không chạm test); toàn bộ báo cáo lấy trên bộ **test** chính thức `RMT-team/babilong` (`100` mẫu/ô). Ghi nhận rõ tỷ lệ mẫu bị cắt bên trái (`truncated`) vào JSON.
   - **Pipeline thực thi:** `Smoke dữ liệu giả qa1 (prepare_data + pretrain mac_lm/mal + babilong --smoke --amp fp16)` → `Nạp checkpoint TN5` → `Fine-tune 3.000 bước, đo val EM 5 lần (n_val_checks=5) và giữ state có val EM cao nhất` → `Nạp state tốt nhất, đánh giá trên 30 ô test (qa1–qa5 × 0k–16k)` → `Lưu paper_fig9_babilong.json`.
   - **Cách đánh giá:** Chấm **Exact Match (EM)** trên toàn bộ token đáp án (không tính token `</s>` cuối, argmax với tiền tố đúng tương đương sinh tham lam), báo cáo `% EM` kèm bootstrap 95% CI cho từng ô `qa{1..5}@{0k..16k}`.
4. **Kết quả & nhận xét sơ bộ so sánh với paper:**
   - **Trạng thái:** Đã kiểm tra smoke CPU với tokenizer Llama 2, **đang chờ checkpoint `mac_lm` và `mal` từ TN5 (Modal)** để đẩy lên Kaggle T4 chạy thật.
   - **Mục tiêu đối chiếu (Hình 9b):** Kiểm tra xem `Titans (MAC)` có duy trì được độ chính xác vượt trội khi ngoại suy từ độ dài fine-tune `4K` lên `8K` và `16K` so với `MAL` như paper báo cáo hay không.
