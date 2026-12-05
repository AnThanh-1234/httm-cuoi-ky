# Lộ trình đối chiếu thực nghiệm với paper Titans

*Viết ngày 05/12/2026. Số hình, số bảng theo bản PDF NeurIPS (`5479_Titans_Learning_to_Memori.pdf`). Code của từng bước nằm
trong các thư mục `b*/` cùng cấp; cách chạy xem `README.md`.*

## 1. Hiện trạng

Đã có (chi tiết trong `KET_LUAN_TITANS_VS_TTT.md`):

| Thực nghiệm đã chạy | Kết quả chính | So với paper |
|---|---|---|
| Bước A, A2: S-NIAH tổng hợp, mô hình khoảng 1M tham số (SWA → bộ nhớ → SWA) | Titans dùng softclamp: 0% ở độ dài dài. Sau khi đổi sang cắt norm cứng: 50–72%, vẫn thua TTT-Linear (65–88%) | **Ngược** Bảng 2 (paper: Titans hơn TTT) |
| Dung lượng bộ nhớ sâu cùng ngân sách tham số (`result/capacity-fair`, `mlp-kv-probe`) | Titans lưu nhiều sự kiện hơn TTT-MLP, tới +25 điểm | **Khớp** Hình 3/7 ở mức cơ chế |
| Quên có chọn lọc (`result/scenarios-fair`) | Titans hơn TTT gốc tới +56 điểm; TTT thêm weight decay thì ngang | Khớp một phần (ưu thế đến từ cơ chế quên, không riêng Titans) |
| Bước B: Qwen2.5-0.5B + adapter, S-NIAH tiếng Việt | `full` EM 0,88–1,00; `window` 0; adapter TTT-Linear EM 0, top-1 0,25–0,38. Adapter Titans lúc đó còn dùng softclamp | Chưa so được |

Chưa có: thông lượng (Hình 8, 10), ablation đầy đủ (Bảng 4), MAD (Bảng 10), pretrain LM (Bảng 1), S-NIAH zero-shot trên
mô hình đã pretrain (Bảng 2 đúng giao thức), BABILong (Hình 9), RULER trên LLM có sẵn.

## 2. Các thực nghiệm của paper và việc tương ứng ở đây

| Paper | Câu hỏi paper trả lời | Paper làm | Ở đây | Bước |
|---|---|---|---|---|
| Bảng 1/6: LM và suy luận thường thức | Titans có là backbone LM tốt không | 170M–760M, 15–30B token FineWeb-Edu, ppl và 8 bộ commonsense | Mô hình khoảng 25M, 200M token Wikipedia tiếng Việt, chỉ đo ppl | 4 |
| Bảng 2: S-NIAH (PK, N, W; 2K–8K) | Bộ nhớ có truy xuất được kim ở xa không | Mô hình của Bảng 1, zero-shot, RULER | (a) checkpoint Bước 4 zero-shot, tiếng Việt; (b) Qwen 0.5B + adapter, tiếng Anh kiểu RULER | 5, 7 |
| Bảng 3: RULER 16K–128K | Như trên, xa hơn | Các mô hình lớn hơn, RULER | Bước 7 tới 8K (16K nếu đủ GPU) | 7 |
| Bảng 4: ablation | Thành phần nào quan trọng | Bỏ conv, momentum, decay, persistent; bộ nhớ tuyến tính; MAC/MAG/MAL; cột ngữ cảnh dài là BABILong | Cùng các biến thể, cột ngữ cảnh dài thay bằng S-NIAH tổng hợp | 3 |
| Hình 3/7: ppl theo độ sâu bộ nhớ | Bộ nhớ sâu có tốt hơn không | LMM độ sâu 1–4 trên Pile, so Mamba | (a) dung lượng khoá–giá trị cùng ngân sách; (b) LMM độ sâu 1–4 trong Bước 4 | 2, 4 |
| Hình 8: thông lượng theo độ sâu | Bộ nhớ sâu tốn bao nhiêu | token/giây | Đo trên T4 | 1, 2 |
| Hình 9: BABILong | Lập luận trên ngữ cảnh rất dài | Fine-tune theo giao thức BABILong, tới 10M | `RMT-team/babilong` ≤ 16K, qa1–qa5 | 6 |
| Hình 10: thông lượng theo độ dài | Titans có nhanh không | token/giây theo độ dài | Đo trên T4 | 1 |
| Bảng 7, 8: chuỗi thời gian, DNA | Tổng quát sang miền khác | | **Không làm** (ngoài phạm vi so sánh bộ nhớ) | |
| Bảng 9: in-context recall | Truy xuất trong ngữ cảnh | SWDE, FDA… | **Không làm** | |
| Bảng 10: MAD | Năng lực cơ bản theo từng tác vụ tổng hợp | Bộ MAD | Bộ sinh kiểu MAD tự cài | 3b |

## 3. Các bước

Ký hiệu độ phức tạp: ★ dễ, ★★ vừa, ★★★ khó. Thời gian ước tính trên Kaggle T4.

| Bước | Thư mục | Mô hình | Dữ liệu | Cách làm | Thời gian | Code / tính / rủi ro |
|---|---|---|---|---|---|---|
| 1 | `b1_throughput` | Transformer, SWA, LMM, MAL, MAG, MAC, TTT; LMM độ sâu 1–4 | Token ngẫu nhiên | Đo token/giây và bộ nhớ đỉnh, cố định số token mỗi lô, ghi lại OOM | 1 giờ | ★ / ★ / ★ |
| 2 | `b2_capacity_depth` | Titans `MemoryMLP` L = 1–4 cùng ngân sách; TTT-Linear, TTT-MLP | Cặp khoá–giá trị ngẫu nhiên | Tinh chỉnh lr trên seed 0, đánh giá seed 1–3; đo thêm thời gian mỗi token | 1–2 giờ CPU | ★ / ★ / ★★ |
| 3 | `b3_ablation` | LMM và 5 bản bỏ thành phần; MAC, MAG, MAL; TTT, SWA | S-NIAH tổng hợp của Bước A | 3.000 bước, curriculum; so theo cặp với LMM gốc | 3 phiên × 9 giờ | ★★ / ★★ / ★★ |
| 3b | `b3b_mad` | LMM, TTT-Linear, Transformer, SWA | Kiểu MAD tự cài | Train từng tác vụ, chấm độ chính xác | 2–3 giờ | ★★ / ★ / ★ |
| 4 | `b4_pretrain` | LM khoảng 25M: mal, mac, mag, ttt_mal, swa, transformer; lmm_d1–d4 | Wikipedia tiếng Việt (+20% tiếng Anh) | 200M token, ngữ cảnh 2K, có `--resume` qua nhiều phiên; ppl theo độ dài | 1–2 phiên mỗi mô hình | ★★★ / ★★★ / ★★ |
| 5 | `b5_sniah_zeroshot` | Checkpoint Bước 4 | S-NIAH tiếng Việt kiểu RULER | Zero-shot, em và xếp hạng ứng viên, so theo cặp với ttt_mal | 1 giờ | ★★ / ★ / ★★★ |
| 6 | `b6_babilong` | Checkpoint Bước 4 | `RMT-team/babilong` (train: `babilong-train-5k-samples`) | Fine-tune trên token đáp án, test 0k–16k | 3–5 giờ | ★★ / ★★ / ★★★ |
| 7 | `b7_qwen_ruler` | Qwen2.5-0.5B (đóng băng) + adapter Titans (cắt cứng) hoặc TTT-Linear | S-NIAH tiếng Anh theo mẫu RULER, haystack WikiText-103 | Train adapter tới 2K, test 1K–8K; mode `window`, `full`, adapter | 2 × 2,5 giờ train + 1–2 giờ test | ★★ / ★★ / ★★ |

Rủi ro chính:
- Bước 5: mô hình 25M có thể chưa biết trả lời theo dạng hỏi–đáp, exact match bằng 0 ở mọi mô hình. Vì vậy có thêm thước đo xếp hạng ứng viên.
- Bước 6: tokenizer phải có tiếng Anh; cách gọi `load_dataset` của bộ train cần chạy thử một lần.
- Bước 4: chưa đo tốc độ thật trên T4. Chạy thử 200–500 bước trước khi chốt số token.

## 4. Bước 7 chi tiết

**Vì sao cần:** mô hình nhỏ train từ đầu không biết đọc, nên Bảng 2 đúng giao thức (zero-shot) rất có thể cho 0 ở mọi mô hình.
Qwen 0.5B base đã sinh được đúng đáp án khi thấy cả ngữ cảnh (Bước B: EM 0,88–1,00), nên câu hỏi chỉ còn là bộ nhớ có mang
kim tới câu hỏi được không.

**Dữ liệu:** theo mẫu câu của RULER (`ruler_en.py`).

| Tác vụ | Tương ứng RULER | Haystack | Giá trị |
|---|---|---|---|
| s1 | niah_single_1 (S-NIAH-PK trong Bảng 2) | Câu nhiễu lặp lại | Số 7 chữ số |
| s2 | niah_single_2 (S-NIAH-N) | Văn bản thật | Số 7 chữ số |
| s3 | niah_single_3 (S-NIAH-W) | Văn bản thật | UUID |
| mk1 | niah_multikey_1 | Văn bản thật, thêm 3 kim nhiễu | Số 7 chữ số (chỉ dùng khi train) |

Câu hỏi kết thúc bằng "…mentioned in the provided text is", nên mô hình base chỉ cần nối tiếp bằng đáp án. Khoá lúc test
lấy từ nửa danh sách không dùng khi train; haystack test lấy từ split test của WikiText-103.

**Mode đánh giá:**
- `window`: Qwen chỉ thấy câu hỏi. Đây là cận dưới.
- `full`: Qwen đọc toàn bộ ngữ cảnh, tối đa 32K. Đây là cận trên. Engine của web chỉ giữ 2.048 token cuối, nên Bước 7 tự tính `full`. Đã kiểm tra: ở 512 token, điểm của hai cách trùng nhau.
- Adapter: ngữ cảnh được ghi vào bộ nhớ theo segment 256 token.

**Thước đo:** exact match sau khi sinh tham lam (như RULER), và top-1 trong 4 ứng viên. So theo cặp: adapter với `window`, Titans với TTT.

**Khác Bước B:**
- Titans dùng cắt norm cứng; số lần gọi được ghi trong output (`titans_clip_calls`).
- Độ dài đo bằng token như paper.
- `full` đọc hết ngữ cảnh.

**Kết quả cần báo cáo:**
- Bảng em và top-1 theo (tác vụ, độ dài) cho cả 4 mode.
- Chênh lệch theo cặp có CI 95%.
- Đặt cạnh cột Titans và TTT của Bảng 2, ghi rõ khác biệt về giao thức: adapter được train trên NIAH, còn paper chạy zero-shot.

## 5. Thứ tự chạy đề xuất

1. Bước 1, 2, 3b: rẻ, chạy song song. Bước 2 chạy trên CPU.
2. Bước 7: không phụ thuộc bước nào, cho kết quả có nghĩa nhanh nhất về truy xuất.
3. Bước 3 (3 phiên).
4. Bước 4: đo tốc độ trước, rồi pretrain mal, ttt_mal, swa trước, các mô hình khác sau.
5. Bước 5, 6 trên checkpoint của Bước 4.

## 6. Ghi chú cho phần thực nghiệm của `Titans.docx`

- Cột S-NIAH-W của Bảng 2 trong bản PDF chỉ có 2K–8K. Số ở 16K chỉ có trong bản arXiv.
- Khi đặt số của mình cạnh số của paper, luôn ghi quy mô (khoảng 1M–25M so với 170M–1,3B), dữ liệu (tiếng Việt), và giao thức (Bước 3, 7 có train trên NIAH).
- Mọi kết quả Titans phải nói rõ là bản cắt norm cứng. Kết quả cũ với softclamp chỉ dùng để minh hoạ lỗi.
- Các điểm cài đặt khác paper (vị trí conv, MAC của titans-pytorch, MAG, đối chứng thay Mamba bằng TTT): xem bảng "Khác biệt so với paper" trong `README.md`.
