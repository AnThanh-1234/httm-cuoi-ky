# Kết luận: Titans và TTT trên bài toán ghi nhớ ngữ cảnh dài

*Cập nhật 30/11/2026. Mọi số liệu lấy từ các file trong `result/` và `web/docs/`, có ghi nguồn ở từng mục.*

## Tóm tắt

| Câu hỏi | Trả lời ngắn |
|---|---|
| Với cấu hình dự án đã dùng, Titans có hơn TTT không? | **Không.** Titans 0% ở mọi bài truy xuất dài. TTT-Linear đạt 65–100%. |
| Vì sao Titans thua? | **Lỗi cấu hình:** `max_grad_norm=1.0` của titans-pytorch dùng softclamp, làm mất tác dụng của tốc độ ghi θ. Đã kiểm chứng bằng cách chạy lại: chỉ đổi sang cắt norm cứng, Titans thuần trên S-NIAH văn bản thật **tăng từ 0% lên 50–72%**. |
| Sau khi sửa, Titans có hơn TTT-Linear trên mô hình đã huấn luyện không? | **Chưa.** Có hai bản đã sửa, đều là lượt 1 seed. **Titans thuần** (chỉ sửa lỗi thư viện) đạt 50–72% NIAH và thua TTT-Linear ở mọi độ dài. Bản có thêm **loss giám sát cổng ghi** (`write_mask_loss`, không có trong paper Titans lẫn TTT) đạt 67–78%: ngang TTT-Linear ở 4/5 độ dài NIAH, thua ở 8K. |
| Có trường hợp nào Titans hơn TTT không? | **Có, một trường hợp:** với bộ nhớ sâu cùng ngân sách tham số, luật cập nhật của Titans lưu được nhiều sự kiện hơn TTT-MLP, lên tới +25 điểm phần trăm. Kết quả này đứng được sau mọi đối chứng. |
| Còn ưu thế "quên có chọn lọc" của Titans? | Có ưu thế so với TTT gốc, lên tới +56 điểm. Nhưng **thêm weight decay vào TTT là ngang bằng**, nên đây là ưu thế của việc có cơ chế quên, không riêng Titans. |
| Ở bộ nhớ tuyến tính thì sao? | TTT-Linear ngang hoặc hơn Titans tuyến tính trong mọi phép thử. |

**Câu kết luận đề xuất cho báo cáo:**

> Ở quy mô nhỏ và với cấu hình mặc định của titans-pytorch (`max_grad_norm=1.0`), Titans không truy xuất được trên S-NIAH và thua TTT-Linear. Nguyên nhân là phép softclamp gradient vô hiệu hoá tốc độ ghi, không phải giới hạn của bộ nhớ MLP: chỉ cần thay bằng cắt norm cứng, Titans thuần trên S-NIAH văn bản thật tăng từ 0% lên 50–72%, nhưng vẫn thua TTT-Linear (65–88%). Bản có thêm tín hiệu giám sát cổng ghi lúc train đạt 67–78%, ngang TTT-Linear ở phần lớn độ dài. Khi so cùng ngân sách tham số bộ nhớ, ở mức cơ chế, luật cập nhật của Titans lưu được nhiều sự kiện hơn TTT-MLP; ưu thế lớn nhất là khi sự kiện được nhắc lại. Ưu thế khi phải quên giá trị cũ không riêng của Titans: TTT có thêm weight decay cũng đạt mức tương đương.

## 1. Thiết lập chung

- **Titans:** module `NeuralMemory` của titans-pytorch 0.6.0. Bộ nhớ là MLP 2 lớp (expansion 4), học bằng gradient của ‖M(k) − v‖², có momentum, hệ số quên α và tốc độ ghi θ.
- **TTT:** cài đặt riêng theo paper TTT (`web/reference/ttt_core.py`), gồm TTT-Linear và TTT-MLP, tính bằng dual form theo lô 16 token.
- **Khung mô hình ở Bước A và A2:** `SWA → bộ nhớ → SWA` xếp nối tiếp. SWA là attention cửa sổ trượt 64 token, có RoPE.
  - d_model 128, không dùng persistent memory.
  - Tổng số tham số ở A2: Titans 0,99M, TTT-Linear 0,90M, chỉ SWA 0,82M.
  - Đây là bản tối giản gần kiểu **MAL** (memory as a layer) trong paper Titans, nhằm cô lập khả năng nhớ của lõi bộ nhớ. Nó chưa phải biến thể MAC hay MAG đầy đủ, nên kết quả không đại diện cho kiến trúc Titans hoàn chỉnh.
- **Cách cập nhật theo lô ở A2:** TTT cập nhật mỗi 16 token. Titans tính tốc độ ghi, momentum và hệ số quên theo chunk 16 token, nhưng chỉ cập nhật trọng số mỗi 32 token (`MEM_BATCH = 32`). Lý do là `MEM_BATCH = 16` hết bộ nhớ GPU T4 ở độ dài 4K.
- **Thước đo:**
  - Bài trên mô hình: exact match (đúng toàn bộ đáp án).
  - Bài cơ chế: tỉ lệ đọc ra đúng giá trị trong số mọi ứng viên.
  - So sánh theo cặp trên cùng mẫu test, có khoảng tin cậy bootstrap 95% hoặc kiểm tra theo seed.

## 2. Bước A: S-NIAH tổng hợp, mô hình nhỏ huấn luyện từ đầu

*Nguồn: `result/sniah-mechanism/`, `web/docs/sniah_results.json`.*

**Cấu hình:**
- Kiến trúc SWA (cửa sổ 64) → bộ nhớ → SWA, d_model 128.
- Train 3.000 bước với độ dài 256–4.096, test 1K–16K token.
- 2 seed, 200 mẫu mỗi ô.

**Exact match:**

| Tác vụ | Mô hình | 1K | 2K | 4K | 8K | 16K |
|---|---|---|---|---|---|---|
| S-NIAH-PK | Titans | 100% | 62% | 0% | 0% | 0% |
| S-NIAH-PK | TTT-Linear | 100% | 100% | 100% | 100% | 98% |
| S-NIAH-N | Titans | 99% | 97% | 5% | 0% | 0% |
| S-NIAH-N | TTT-Linear | 99% | 99% | 99% | 98% | 96% |
| S-NIAH-W | Titans | 62% | 51% | 1% | 0% | 0% |
| S-NIAH-W | TTT-Linear | 100% | 100% | 100% | 99% | 98% |
| MK-NIAH | Titans | 12% | 8% | 1% | 0% | 0% |
| MK-NIAH | TTT-Linear | 6% | 6% | 7% | 8% | 8% |

**Ablation** (trung bình mọi ô, rồi riêng các độ dài ngoài lúc train):

| Biến thể | Mọi ô | Ngoài độ dài train |
|---|---|---|
| Titans | 24,9% | 0% |
| Memory tuyến tính | 41,1% | 16,7% |
| Bỏ momentum | 27,9% | 0% |
| Bỏ decay | 25,4% | 0% |
| TTT-Linear | 76,1% | 75,8% |
| Chỉ SWA | 0% | 0% |

Titans thất bại từ 4K trở lên, kể cả ở 4K là độ dài có trong lúc train.

## 3. Bước A2: các trường hợp Titans "nên thắng" trên văn bản Wikipedia tiếng Việt

*Nguồn: `result/sniah-a2/`, `web/docs/sniah_a2_results.json`.*

**Cấu hình:**
- Haystack là văn bản Wikipedia tiếng Việt thật.
- Ba tác vụ: MQAR (dung lượng), NIAH (văn bản thật) và overwrite (ghi đè).
- Train 2.000 bước × 16.384 token, 1 seed, 100 mẫu mỗi ô.

**Exact match:**

| Biến thể | MQAR 8K, 8 cặp | NIAH 1K–16K | Ghi đè (mọi ô) | Loss cuối |
|---|---|---|---|---|
| Titans | 0,7% | 0% | 0–1% | 1,82 |
| Titans · cổng ghi khởi tạo đóng | 0,5% | 0% | 0–1% | 1,83 |
| Titans · cổng ghi theo surprise | 1,8% | 0–2% | 0–4,5% | 1,43 |
| Titans · cổng ghi có giám sát | 0,5% | 0% | 0–1,5% | 1,69 |
| TTT-Linear | 12,1% | **65–88%** | **11–22%** | — |

**Ghi chọn lọc:** tỉ lệ tốc độ ghi θ giữa token record và token haystack trên NIAH.

| Mô hình | θ record / θ haystack |
|---|---|
| Titans | 1,3 lần |
| Titans · cổng ghi có giám sát | **327 lần** |
| TTT-Linear | 24 lần |

Cổng ghi có giám sát học được cách ghi chọn lọc mạnh hơn cả TTT, nhưng độ chính xác vẫn ≈ 0%. Lời giải thích nằm ở mục 4, và lượt chạy lại ngay dưới đây xác nhận lời giải thích đó.

**Lượt chạy lại với cắt norm cứng** (kernel p5): giữ nguyên cấu hình, chỉ thay softclamp bằng cắt norm cứng 1,0 (`g·min(1, 1/‖g‖)`).
- Bộ đếm trong output xác nhận mọi lần cắt norm khi train đều là cắt cứng: 2.158.176 lần. 1.152 lần softclamp là của bước dò bộ nhớ GPU, chạy trước khi train.
- Cả hai mô hình train đủ 2.000 bước, mỗi mô hình có 2 lần OOM và đều được chạy lại bước đó với micro-batch nhỏ hơn.

| Biến thể | MQAR 8 cặp | NIAH 1K | 2K | 4K | 8K | 16K | Ghi đè (mọi ô) | Loss cuối | θ record / θ haystack |
|---|---|---|---|---|---|---|---|---|---|
| Titans (softclamp) | 0,7% | 0% | 0% | 0% | 0% | 0% | 0–1% | 1,82 | 1,3 lần |
| **Titans + cắt norm cứng** (Titans thuần) | 9,0% | 59% | 61% | 61% | 72% | 50% | 6,5–22% | 0,66 | 29 lần |
| **Titans + cổng ghi có giám sát + cắt norm cứng** (có loss phụ) | 8,5% | 73% | 68% | 78% | 67% | **71%** | 5,5–23% | 0,62 | ≈ 19.500 lần |
| TTT-Linear | 12,1% | 81% | 78% | 87% | 88% | 65% | 11–22% | 0,57 | 24 lần |

> **Lưu ý về tính công bằng:**
> - "Titans + cắt norm cứng" là **Titans thuần**: chỉ sửa lỗi thư viện, giữ nguyên mọi thứ khác.
> - "Titans + cổng ghi có giám sát" có thêm **một loss phụ lúc train** (`write_mask_loss`, trọng số 0,5). Loss này dùng nhãn "token nào thuộc record" để dạy cổng ghi θ mở ở record và đóng ở haystack.
>   - Cả paper Titans lẫn TTT-Linear đều không có tín hiệu giám sát này, nên bản đó **không phải so sánh ngang hàng** với TTT.
>   - Khi test không dùng nhãn. Nhưng vì θ ở haystack bị ép về khoảng 5·10⁻⁶, haystack gần như không được ghi. Hệ quả là surprise trung bình ở haystack (2,20) cao hơn ở record (1,61), ngược với hai bản còn lại.
> - Hai bản đã sửa (0,99M tham số) có nhiều hơn TTT-Linear (0,90M) khoảng 10% tham số.

**So theo cặp với TTT-Linear** (CI 95% bootstrap trên cùng 100 câu hỏi mỗi ô):

| Biến thể | Hơn TTT | Ngang | Thua TTT |
|---|---|---|---|
| Titans + cắt norm cứng | 0 ô | 8 ô (MQAR 32–512, 5 ô ghi đè) | 7 ô (MQAR 8, NIAH mọi độ dài, ghi đè 8K × 16) |
| Titans + cổng ghi có giám sát + cắt norm cứng | 0 ô | 12 ô (NIAH 1K, 2K, 4K, 16K; 5 ô ghi đè; MQAR 32–512) | 3 ô (MQAR 8, NIAH 8K, ghi đè 8K × 16) |

- Ở NIAH 16K, bản có cổng ghi có giám sát đạt 71% so với 65% của TTT (+6 điểm), nhưng CI là −5 đến +17 nên chưa đủ để nói là hơn.
- So với Titans gốc, cả hai bản đã sửa đều hơn có ý nghĩa ở mọi ô NIAH, mọi ô ghi đè và hai ô MQAR (8 và 32 cặp).

## 4. Nguyên nhân: softclamp gradient của titans-pytorch

*Nguồn: `result/mlp-kv-probe/`.*

Hàm `softclamp_grad_norm(g, c)` tính `tanh(2‖g‖/c)·c/2 + c/2`. Khi ‖g‖ → 0, kết quả là **c/2 chứ không phải 0**. Hệ quả: mọi chunk đều bị ghi với độ lớn ít nhất 0,5, kể cả chunk có θ rất nhỏ.

**Đo trực tiếp trên module thật** (‖ΔW‖ sau 64 token):

| θ | Có softclamp | Không cắt norm |
|---|---|---|
| 0,0003 | 3,56 | 0,026 (nhỏ hơn khoảng 136 lần) |
| 0,099 | 6,16 | 6,56 |

Chênh lệch θ 330 lần chỉ còn khoảng 1,7 lần ở độ lớn bước ghi thật.

**Bộ nhớ MLP vẫn lưu được liên kết:**
- Với cặp khoá–giá trị sạch, không haystack, module thật theo cấu hình A2 nhớ được 32 cặp ở mức 68% sau 1 lượt ghi và 100% sau 4 lượt.
- Có haystack (32 record giữa 4.096 token rác, θ rác = 0,0003), bộ nhớ tuyến tính:

| Cách cắt norm | Độ chính xác |
|---|---|
| Softclamp | 17% |
| Cắt norm cứng | 73% |

**Phạm vi ảnh hưởng:** mọi lượt chạy Titans của dự án (Bước A, A2, B) đều đặt `max_grad_norm=1.0`. Lượt p5 ở mục 3 cho thấy đây là nguyên nhân chính khiến Titans đạt 0%. Các kết quả Titans ở Bước A và Bước B vì vậy cần đọc như kết quả của một cấu hình lỗi.

## 5. So sánh cơ chế công bằng: cùng ngân sách tham số bộ nhớ

*Nguồn: `result/capacity-fair/`, `result/scenarios-fair/`.*

**Cách so:**
- Ghi N cặp khoá–giá trị (d = 64) trực tiếp vào bộ nhớ. Không có phép chiếu học được, không huấn luyện vòng ngoài.
- Cùng ngân sách P (số tham số trạng thái bộ nhớ). Titans không cắt norm, như paper.
- Siêu tham số mỗi bên dò riêng trên seed 0; kết quả là trung bình seed 1–3, với độ lệch giữa các seed ≤ 0,05.
- Quy tắc thắng đặt trước: mọi seed của bên này cao hơn mọi seed của bên kia.

### 5.1 Dung lượng (P = 32.768)

| N cặp | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|
| Ghi 1 lượt · TTT-MLP | 45% | 28% | 34% | 26% | 18% | 13% |
| Ghi 1 lượt · **Titans MLP** | **91%** | **77%** | **52%** | 26% | 17% | 13% |
| Ghi 4 lượt · TTT-MLP | 97% | 99% | 96% | 89% | 80% | 59% |
| Ghi 4 lượt · **Titans MLP** | 100% | 100% | 99% | **99%** | **95%** | 64% |
| Ghi 4 lượt · TTT-Linear (P = 4.096) | 100% | 100% | 97% | 70% | 31% | 10% |

Ở P = 4.096, TTT-Linear hơn Titans tuyến tính khi ghi 1 lượt: 89% so với 32% ở N = 64.

### 5.2 Ba kịch bản lý thuyết dự đoán Titans có lợi

**Nhắc lại** (mỗi sự kiện xuất hiện 3 lần ở vị trí ngẫu nhiên):

| Số sự kiện | TTT-Linear | Titans tuyến tính | TTT-MLP | Titans MLP |
|---|---|---|---|---|
| 128 | 90% | 80% | 85% | **98%** |
| 256 | 61% | 53% | 63% | **88%** |
| 512 | 29% | 28% | 48% | **70%** |
| 1024 | 12% | 11% | 42% | **48%** |

**Ghi đè** (khoá được gán lại nhiều lần, hỏi giá trị mới nhất). Đối chứng "TTT + decay": W ← (1 − α)·W, α được dò như Titans.

| Khoá × lần gán | TTT-Linear | TTT-Linear + decay | Titans tuyến tính | TTT-MLP | TTT-MLP + decay | Titans MLP |
|---|---|---|---|---|---|---|
| 32 × 16 | 25% | 68% | 57% | 40% | 48% | 71% |
| 64 × 16 | 25% | 65% | 57% | 38% | 41% | 52% |
| 64 × 64 | 6% | 62% | 62% | 23% | **75%** | 51% |
| 256 × 16 | 9% | 31% | 31% | 27% | 35% | 34% |

Giữ nguyên siêu tham số và chỉ tắt cơ chế quên, Titans tuyến tính ở ô 64 × 64 rơi từ 62% xuống 0%.

**Cụm** (khoá là 16 tâm cụm cộng nhiễu σ): Titans MLP hơn TTT-MLP ở 3/4 ô, chênh +6 đến +14 điểm. Nhưng mọi bộ nhớ đều ≤ 40%.

**Tổng hợp theo quy tắc thắng:**

| Cặp so sánh | Thắng | Ngang | Thua |
|---|---|---|---|
| Titans MLP so với TTT-MLP (nhắc lại và cụm) | 7 | 1 | 1 |
| Titans so với TTT gốc (ghi đè, 8 cặp) | 7 | 1 | 0 |
| Titans so với TTT + decay (ghi đè, 8 cặp) | 0 | 7 | 1 |
| Titans tuyến tính so với TTT-Linear (nhắc lại và cụm) | 0 | 4 | 5 |

## 6. Bước B: adapter bộ nhớ trên Qwen2.5-0.5B (đóng băng)

*Nguồn: `result/qwen-sniah-v3/`, `web/docs/eval_ttt_linear_v3.json`.*

- **TTT-Linear v3** đạt cổng truy xuất đã đặt trước: top-1 hơn window **+4,1 điểm** (CI 95%: +1,6 đến +6,6, n = 1.200).
- Nhưng **exact match vẫn là 0%** ở mọi khoảng cách. Đọc toàn văn (cận trên) đạt 97–99%.
- Lượt Titans v3 đã bị huỷ để dồn tài nguyên cho A2. Lượt đó cũng dùng `max_grad_norm=1.0`, nên nếu chạy lại cần sửa trước.

## 7. Giới hạn và việc còn lại

1. Mục 5 là **test cơ chế bộ nhớ thuần**. Ưu thế của Titans MLP so với TTT-MLP có thể một phần đến từ chi tiết cài đặt (khởi tạo xavier so với 0,02, qk_rmsnorm, momentum), chưa chắc hoàn toàn do "bộ nhớ sâu".
2. Hệ số quên α của Titans trong mục 5 là hằng số. Ưu điểm "quên phụ thuộc dữ liệu" của paper cần mô hình được huấn luyện mới kiểm chứng được.
3. A2 chỉ có 1 seed. Bước A có 2 seed.
4. Lượt p5 vẫn giữ cắt norm cứng và giới hạn tốc độ ghi 0,1. Ở mục 5, cả hai thứ này đều làm Titans yếu đi, nên p5 có thể chưa phải mức tốt nhất của Titans.
5. **Bước đề xuất tiếp theo:**
   - Chạy lại Bước A với cắt norm cứng.
   - Chạy A2 với Titans không cắt norm, giới hạn tốc độ ghi 0,3–1,0. Đối thủ là TTT-MLP cùng kích thước và TTT-Linear + decay. Thêm tác vụ "sự kiện nhắc lại" (mục 5.2). Chạy 2 seed.
   - Mục tiêu là xem ưu thế ở mục 5 có còn khi có phép chiếu học được và văn bản thật không.

## Phụ lục: vị trí mã và dữ liệu

| Nội dung | Mã | Kết quả |
|---|---|---|
| Bước A | `notebooks/src/titans_sniah_mechanism.py` | `result/sniah-mechanism/` |
| Bước A2 | `notebooks/src/titans_sniah_a2.py`, `sniah_model.py`, `notebooks/merge_a2.py` | `result/sniah-a2/` |
| Test KV sạch, softclamp | `notebooks/src/mlp_kv_probe.py` | `result/mlp-kv-probe/` |
| Dung lượng công bằng | `notebooks/src/capacity_fair.py` | `result/capacity-fair/` |
| Ba kịch bản | `notebooks/src/scenarios_fair.py` | `result/scenarios-fair/` |
| Bước B | `notebooks/src/qwen_sniah_v3.py`, `web/reference/memlm_v3.py` | `result/qwen-sniah-v3/` |
| Web (trang "Bằng chứng S-NIAH") | `web/frontend/src/Evidence.tsx`, `web/backend/main.py` | đọc số từ `web/docs/*.json` |
