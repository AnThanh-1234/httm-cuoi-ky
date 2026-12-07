# Lộ trình tái hiện thực nghiệm paper Titans

Số hình, số bảng theo **bản PDF NeurIPS** (`5479_Titans_Learning_to_Memori.pdf`). Kế hoạch và lý do của từng bước: `road_map.md`.

**Trạng thái (05/12/2026):** code đã viết xong và đã chạy thử toàn bộ ở cấu hình rất nhỏ trên CPU (`python -m roadmap.smoke_all`: 13/13 bước chạy được). **Chưa chạy thật trên GPU**, nên chưa có kết quả nào.

## Tổng quan

| Bước | Thư mục | Đối chiếu với paper | Mô hình | Dữ liệu | Độ phức tạp (code / tính toán / rủi ro) |
|---|---|---|---|---|---|
| 1 | `b1_throughput/` | Hình 10, Hình 8 | Transformer, SWA, LMM, MAL, MAG, MAC, TTT; LMM độ sâu 1–4 | Token ngẫu nhiên | ★ / ★ / ★ |
| 2 | `b2_capacity_depth/` | Hình 3/7 (mức cơ chế), Hình 8 | Titans `MemoryMLP` độ sâu 1–4 cùng ngân sách tham số; TTT-Linear, TTT-MLP | Vector khoá–giá trị ngẫu nhiên | ★ / ★ / ★★ |
| 3 | `b3_ablation/` | Bảng 4; Hình 2, 5, 6 | LMM gốc và 5 bản bỏ thành phần; MAC, MAG, MAL; đối chứng TTT, SWA | S-NIAH tổng hợp của Bước A | ★★ / ★★ / ★★ |
| 3b | `b3b_mad/` | Bảng 10 | LMM, TTT-Linear, Transformer, SWA (tuỳ chọn MAL, MAC) | Kiểu MAD (tự cài) | ★★ / ★ / ★ |
| 4 | `b4_pretrain/` | Bảng 1/6, Hình 3, Hình 8 | Mô hình ngôn ngữ khoảng 25M (MAL, MAC, MAG, TTT, SWA, Transformer); chỉ bộ nhớ, độ sâu 1–4 | Wikipedia tiếng Việt (hoặc FineWeb-Edu, Pile-uncopyrighted) | ★★★ / ★★★ / ★★ |
| 5 | `b5_sniah_zeroshot/` | **Bảng 2** | Checkpoint của Bước 4, không fine-tune | S-NIAH tiếng Việt kiểu RULER | ★★ / ★ / ★★★ |
| 6 | `b6_babilong/` | Hình 9b | Checkpoint của Bước 4, fine-tune | `RMT-team/babilong` ≤ 16K | ★★ / ★★ / ★★★ |
| 7 | `b7_qwen_ruler/` | Bảng 2, Bảng 3 | Qwen2.5-0.5B đóng băng + adapter Titans (cắt cứng) hoặc TTT-Linear | S-NIAH tiếng Anh theo mẫu RULER, haystack WikiText-103, 1K–8K | ★★ / ★★ / ★★ |

Bước 1, 2, 3, 3b chạy độc lập, có thể chạy song song. Bước 5 và 6 cần checkpoint của Bước 4. Bước 6 cần tokenizer có tiếng Anh (`prepare_data.py --mix_en_frac 0.2`). Bước 7 độc lập, dùng mã adapter của web (`web/reference/memlm.py`, `memlm_v3.py`, chỉ import).

## Phần dùng chung (`common/`)

| File | Nội dung |
|---|---|
| `env.py` | Đường dẫn (lấy `ttt_core.py` từ `web/reference`, không sửa file đó), thiết bị, ghi JSON |
| `titans_patch.py` | **Bản vá cắt norm cứng** thay softclamp của titans-pytorch, áp tự động khi import `env`. Cùng logic với `notebooks/src/sniah_model.py`. `CALLS` đếm số lần gọi để chứng minh trong output |
| `layers.py` | RoPE, SWA (có tiền tố persistent memory, đã test khớp bản tính bằng mask đầy đủ), full attention, SwiGLU, conv nhân quả |
| `memory.py` | Bộ nhớ Titans (`NeuralMemory`) hoặc TTT (`TTTMem`), cùng giao diện; chunk 16, cập nhật mỗi 16 token như paper |
| `models.py` | Các kiến trúc `transformer, swa, lmm, mal, mag, mac` và tên biến thể (`lmm_nodecay`, `ttt_mal`, `lmm_d3`…) |
| `sniah_synth.py` | Dữ liệu S-NIAH tổng hợp của Bước A, tham số hoá theo cửa sổ attention |
| `train_utils.py` | Micro-batch và thử lại khi OOM **mà không giảm số token mỗi bước** (tránh lỗi của lượt A2 đầu tiên); lịch học cosine |
| `stats.py` | CI bootstrap, so theo cặp trên cùng mẫu |

Kiến trúc và chỗ tương ứng trong paper:

| arch | Mỗi khối | Paper |
|---|---|---|
| `transformer` | full attention → SwiGLU | Transformer++ |
| `swa` | SWA → SwiGLU | đối chứng không có bộ nhớ dài hạn |
| `lmm` | bộ nhớ → SwiGLU | Titans (LMM) |
| `mal` | bộ nhớ → SWA → SwiGLU | Titans (MAL), Hình 6 |
| `mag` | (SWA ‖ bộ nhớ) → trộn bằng cổng → SwiGLU | Titans (MAG), Hình 5 |
| `mac` | `MemoryAsContextTransformer` của titans-pytorch | Titans (MAC), Hình 2 |

## Khác biệt so với paper cần ghi khi báo cáo

| Điểm | Paper | Ở đây |
|---|---|---|
| Conv1D kích thước 4 | Sau phép chiếu q, k, v | **Trước** bộ nhớ (titans-pytorch không cho chèn sau phép chiếu). Ảnh hưởng ablation "bỏ conv" |
| MAC | Cài đặt của tác giả | titans-pytorch: không có conv; attention theo segment và positional embedding của thư viện; đã tắt hyper-connections |
| MAG | Chuẩn hoá hai nhánh bằng trọng số vector học được, rồi phi tuyến | `RMSNorm(y) · sigmoid(RMSNorm(M))` rồi chiếu tuyến tính (cách hiểu của mình về công thức 13) |
| Cắt gradient bên trong bộ nhớ | Không nhắc tới | Cắt norm cứng 1,0 (softclamp mặc định của thư viện là lỗi, xem `KET_LUAN_TITANS_VS_TTT.md`) |
| Đối chứng Mamba (Hình 3), Gated DeltaNet (Bảng 10) | Có | Thay bằng TTT-Linear (`mamba-ssm` khó cài trên Kaggle, Gated DeltaNet không có sẵn) |
| MAD (Bảng 10) | Code chính thức | **Bộ sinh tự cài** theo mô tả; chỉ so thứ hạng, không so số tuyệt đối |
| Cột "ngữ cảnh dài" của Bảng 4 | BABILong | S-NIAH tổng hợp (Bước 3) |
| RoPE với persistent memory | Không nói rõ | Token persistent luôn ở vị trí 0…P−1, nên khi test dài hơn lúc train (8K–16K so với 2K), khoảng cách RoPE từ query tới chúng vượt miền đã học. Lưu ý khi đọc kết quả ngoại suy độ dài của SWA, MAL, MAG |
| Quy mô | 170M–1,3B, 15–100B token, ngữ cảnh 4K | khoảng 1M (Bước 1–3) và 25M (Bước 4), 200–300M token, ngữ cảnh 2K |

## Cách chạy

Yêu cầu: `torch`, `titans-pytorch==0.6.0`, `numpy`; Bước 4–6 cần thêm `tokenizers`, `datasets`; Bước 7 cần `transformers`, `datasets`.

```bash
python -m roadmap.smoke_all                       # chạy thử toàn bộ (CPU, khoảng 5 phút)
python -m pytest roadmap/tests -q                 # test phần dùng chung

# Bước 1
python -m roadmap.b1_throughput.throughput_bench                              # d_model 128
python -m roadmap.b1_throughput.throughput_bench --d_model 384 --n_layers 6 --heads 6

# Bước 2 (CPU, khoảng 1–2 giờ)
python -m roadmap.b2_capacity_depth.capacity_depth --wide_lr

# Bước 3 (chia 3 kernel, rồi gộp)
python -m roadmap.b3_ablation.ablation --variants lmm lmm_linear lmm_noconv lmm_nomom --part p1
python -m roadmap.b3_ablation.ablation --variants lmm_nodecay lmm_nopersist mac mag --part p2
python -m roadmap.b3_ablation.ablation --variants mal ttt_lmm ttt_mal swa --part p3
python -m roadmap.b3_ablation.ablation --merge <p1.json> <p2.json> <p3.json>

# Bước 3b
python -m roadmap.b3b_mad.run_mad

# Bước 4
python -m roadmap.b4_pretrain.prepare_data --source wiki_vi --mix_en_frac 0.2 --out data/wiki_vi_en
python -m roadmap.b4_pretrain.pretrain --data data/wiki_vi_en --model mal            # lặp cho mac, mag, ttt_mal, swa, transformer
python -m roadmap.b4_pretrain.pretrain --data data/wiki_vi_en --model lmm_d1         # lặp cho lmm_d2..d4, ttt_lmm
python -m roadmap.b4_pretrain.pretrain --data data/wiki_vi_en --model mal --resume <out>/run_mal/ckpt.pt   # phiên Kaggle tiếp theo
python -m roadmap.b4_pretrain.eval_ppl_length --data data/wiki_vi_en --ckpts <các ckpt.pt>

# Bước 5, 6
python -m roadmap.b5_sniah_zeroshot.sniah_vi --data data/wiki_vi_en --ckpts <các ckpt.pt> --ref ttt_mal
python -m roadmap.b6_babilong.babilong --data data/wiki_vi_en --ckpts <các ckpt.pt>

# Bước 7 (GPU; train titans rồi ttt_linear, mỗi loại tối đa 150 phút, sau đó test 1K–8K)
python -m roadmap.b7_qwen_ruler.qwen_ruler
python -m roadmap.b7_qwen_ruler.qwen_ruler --kinds titans --lens 1024 2048 4096 8192 16384
python -m roadmap.b7_qwen_ruler.qwen_ruler --skip_train --adapter_ckpts titans_s0=<out>/titans_s0_ruler.pt ttt_linear_s0=<out>/ttt_linear_s0_ruler.pt
```

Kết quả ghi vào `roadmap/<bước>/out/` khi chạy trên máy, hoặc `/kaggle/working` trên Kaggle. Thư mục `out/` đã được đưa vào `.gitignore`; kết quả cần giữ thì chép sang `result/`.

## Việc còn lại trước khi chạy thật

1. **Đóng gói cho Kaggle:** Bước 7 đã có notebook tự chứa `kaggle/b7_qwen_ruler.ipynb` (tạo bằng `python roadmap/kaggle/build_notebooks.py`; code được ghi ra bằng `%%writefile`, nên sau khi sửa code phải build lại). Các bước khác chưa có. Cách đơn giản: tải thư mục `roadmap/` cùng `web/reference/ttt_core.py` và `notebooks/src/capacity_fair.py` lên một Kaggle Dataset, rồi notebook chạy `python -m roadmap...`. Có thể đặt `ROADMAP_TTT_DIR` trỏ tới thư mục chứa `ttt_core.py`.
2. **Bước 4:** chạy thử 200–500 bước để đo token/giây thật trên T4, rồi mới chốt số token. Thử `--amp fp16` để tăng tốc, nhưng phải kiểm tra loss bộ nhớ Titans không bị NaN.
3. **Bước 6:** chạy thử một lần `load_dataset("RMT-team/babilong-train-5k-samples", "4k", split="qa1")`: cách gọi này suy từ bộ xem dữ liệu, trang không có ví dụ.
4. **Bước 7:** đã chạy thử trên T4 (07/12/2026, `QUICK = True`, 1K và 4K): chạy hết không lỗi trong 8 phút; `full` EM 1,00, `window` EM 0; Titans 40 bước 2,3 phút, TTT 1,3 phút. Chưa kiểm tra `full` ở 8K (bản đầy đủ sẽ chạy tới 8K).
5. **Bước 3b:** nếu cần số so trực tiếp với Bảng 10, thay `mad_tasks.py` bằng bộ sinh của mad-lab.

## Kiểm tra đã làm khi viết code

- SWA có tiền tố persistent memory cho kết quả khớp bản attention đầy đủ với mask tường minh (`tests/test_common.py`).
- Cắt norm cứng giữ nguyên gradient nhỏ (không bị đẩy lên c/2 như softclamp), và được gọi thật trong mọi mô hình Titans.
- Mọi biến thể chạy forward và backward; mọi tham số có gradient (trừ bản mẫu bộ nhớ nội bộ của thư viện).
- Bước 4: dừng giữa chừng rồi `--resume` chạy tiếp đúng bước, log ghi đủ các phiên.
- Bước 7: điểm của mode `full` tự cài trùng với `Engine.score("full")` của web ở 512 token; bản vá cắt cứng được gọi (`titans_clip_calls.hard` > 0, `soft` = 0); backbone không đổi sau khi train adapter.
- Sửa theo `REVIEW_COMMIT_697c799.md` (test trong `tests/test_review_fixes.py`):
  - Bước 7: Qwen đóng băng ngay khi nạp; `full` prefill ngữ cảnh một lần rồi dùng lại KV cache, điểm và chuỗi sinh trùng với cách tính lại toàn chuỗi; thêm `--dtype` (mặc định float32).
  - Bước 5: chấm từng ứng viên thay vì batch `(n_cands, L)`; thêm `rank_mean`; bắt OOM. `em` giữ nguyên.
  - Bước 6: đếm mẫu bị cắt bên trái (`truncated` trong output), lịch học cosine, bắt OOM.
  - Bước 3b: khoá của `fuzzy_recall` phân biệt và không là tiền tố của nhau.
  - Bước 4: `--no-conv` dùng được; `--resume` checkpoint đã xong thì dừng; tỉ lệ tiếng Anh đúng với mọi `--mix_en_frac`; bắt OOM ở `eval_ppl_length`.
  - `DecayCap` tính ở float32.
- Bước 3b: Transformer 2 lớp học được truy xuất trong ngữ cảnh (8 khoá) lên 100% sau khoảng 1.200 bước, nên tác vụ học được. Với 16 khoá thì sau 2.500 bước vẫn ở mức đoán mò, nên mặc định dùng 8 khoá như MAD.
