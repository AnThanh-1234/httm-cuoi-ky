# Bàn giao: lộ trình đối chiếu paper Titans

*Viết ngày 08/12/2026 cho AI tiếp nhận. Đọc hết mục 1 trước khi làm gì.*

## 1. Quy tắc bắt buộc

| Quy tắc | Chi tiết |
|---|---|
| Ngôn ngữ | Trả lời người dùng, viết tài liệu, chú thích code và chữ trên UI bằng **tiếng Việt** |
| Commit, push | Chỉ khi người dùng yêu cầu. Commit và PR **không** có dòng `Co-Authored-By` hay "Generated with Claude Code" |
| Push | Agent **không push được**: Git Credential Manager mở cửa sổ đăng nhập mà agent không bấm được. Commit xong thì nhờ người dùng chạy `git push origin main` |
| File không được commit | `.env`, mọi `.pt`, thư mục `roadmap/**/out/`. `README_memory_sanity.md` có sửa dở của người dùng (một chữ "ch" lạc), đừng commit. `REVIEW_COMMIT_697c799.md`, `RUN_PLAN.md`, `Titans.docx` là file của người dùng, chỉ commit khi được bảo |
| `web/reference/` | Theo `web/AGENTS.md`: **không sửa** `memlm.py`, `memlm_v3.py`, `ttt_core.py`; chỉ import hoặc mở rộng |
| Token Kaggle | Ba key trong `.env`: `kaggle_key`, `kaggle_key_2`, `kaggle_key_3`. Chỉ truyền qua biến môi trường `KAGGLE_API_TOKEN`, **không bao giờ in ra** |
| Dữ liệu cá nhân | Không đưa email hay thông tin người dùng vào request gửi ra ngoài |

Cách gọi Kaggle mà không lộ token (bash):
```bash
v=$(grep "^kaggle_key_3=" .env | head -1 | cut -d= -f2- | tr -d '\r" ')
KAGGLE_API_TOKEN="$v" kaggle kernels status thanh70kg/b7-qwen-ruler
```

| Key | Tài khoản Kaggle | Ghi chú |
|---|---|---|
| `kaggle_key` | `hoaiphan1978` | chưa dùng trong lộ trình |
| `kaggle_key_2` | `nguynphanthnhanswd6` | ngày 07/12 hàng đợi T4 kẹt nhiều giờ |
| `kaggle_key_3` | `thanh70kg` | được cấp GPU nhanh; đã chạy Bước 7 (khoảng 4,5 giờ GPU trong tuần này) |

## 2. Bối cảnh dự án

- **Repo:** `httm-cuoi-ky` (GitHub `AnThanh-1234/httm-cuoi-ky`, công khai), nhánh `main`.
- **Mục tiêu:** so sánh bộ nhớ của Titans (`NeuralMemory` trong titans-pytorch 0.6.0) với TTT trên bài toán nhớ ngữ cảnh dài, và đối chiếu với paper Titans **bản PDF NeurIPS** (`5479_Titans_Learning_to_Memori.pdf` ở thư mục gốc). Số bảng và số hình luôn theo bản PDF này, không theo arXiv.
- **Kết luận đã có** (chi tiết trong `KET_LUAN_TITANS_VS_TTT.md`):
  - `softclamp_grad_norm` của titans-pytorch có lỗi: khi ‖g‖→0 nó trả về c/2, làm mất tác dụng của tốc độ ghi θ. Phải thay bằng cắt norm cứng; bản vá nằm ở `roadmap/common/titans_patch.py`.
  - Sau khi sửa lỗi này, Titans vẫn thua TTT-Linear trên S-NIAH tổng hợp. Đây là kết quả **ngược** với Bảng 2 của paper.
  - Ở bộ nhớ sâu cùng ngân sách tham số, Titans lưu được nhiều sự kiện hơn TTT-MLP, **khớp** Hình 3/7 ở mức cơ chế.
- **Lộ trình:** thư mục `roadmap/`.
  - `roadmap/road_map.md`: kế hoạch, lý do của từng bước, bảng paper so với ở đây.
  - `roadmap/README.md`: cách chạy và các khác biệt so với paper.
  - `RUN_PLAN.md` (của người dùng, chưa commit): kế hoạch chia đợt chạy trên Kaggle.
  - `REVIEW_COMMIT_697c799.md` (của người dùng): review code; mọi điểm đã được xử lý ở commit `5ca8acf`.

## 3. Trạng thái hiện tại

**Git:** `main` trùng `origin/main` tại `5ca8acf` (sửa theo review và notebook Kaggle cho Bước 7). Chưa commit:
- `result/roadmap/b7/`: kết quả Bước 7, mới chép về; file `.pt` trong đó đã bị `.gitignore` loại.
- `BAN_GIAO.md` (file này).
- Các file của người dùng nêu ở mục 1.

**Từng bước:** code của mọi bước đã chạy thử ở cấu hình rất nhỏ trên CPU (`python -m roadmap.smoke_all`: 13/13; `pytest roadmap/tests`: 25/25).

| Bước | Đối chiếu paper | Trạng thái |
|---|---|---|
| 1 throughput | Hình 8, 10 | **Xong** 08/12; `result/roadmap/b1/`; Titans OOM gần như mọi cấu hình trên T4, xem mục 6 |
| 2 dung lượng theo độ sâu | Hình 3/7 | **Xong** 08/12 trên CPU máy; `result/roadmap/b2/`; tóm tắt ở mục 6 |
| 3 ablation | Bảng 4 | **Xong** 08/12 11:32 (12 biến thể, 1 seed); `result/roadmap/b3/ablation_merged.json`; nhiều điểm ngược Bảng 4, xem mục 6 |
| 3b MAD | Bảng 10 | **Xong** 08/12 07:57; `result/roadmap/b3b/`; tóm tắt ở mục 6 |
| 4 pretrain LM 25M | Bảng 1/6, Hình 3 | Đã chạy 15M token cho mal, ttt_mal, swa, transformer (08/12). **mal phân kỳ (ppl 1.920)**, 3 baseline ppl 100–105; chờ quyết định chạy lại mal với lr thấp hơn (mục 6) |
| 5 S-NIAH zero-shot | Bảng 2 | Cần checkpoint Bước 4 |
| 6 BABILong | Hình 9 | Cần checkpoint Bước 4 |
| **7 Qwen + adapter, RULER** | Bảng 2, 3 | **Đã chạy đầy đủ trên Kaggle. Adapter thất bại**, xem mục 4 |

`nguynphanthnhanswd6/b7-qwen-ruler-quick` (bản chạy thử, không còn cần) đã tự chạy xong (COMPLETE); không cần lấy kết quả.

## 4. Kết quả Bước 7 (vấn đề mở quan trọng nhất)

**Thiết lập:**
- Qwen2.5-0.5B base, đóng băng, chạy float32 trên T4.
- Adapter `MemAdapterV3` gắn ở lớp giữa, seg_len 256.
- Titans dùng cắt norm cứng (softclamp được gọi 0 lần); Qwen không bị thay đổi sau khi train.
- Train 1.500 bước, ngữ cảnh tới 2K, tác vụ s1/s2/s3/mk1.
- Test s1/s2/s3 × 1K/2K/4K/8K, 50 mẫu mỗi ô, 4 ứng viên.

Kernel `thanh70kg/b7-qwen-ruler` chạy 256 phút: Titans train 84 phút, TTT 52 phút, đánh giá khoảng 110 phút. Kết quả trong `result/roadmap/b7/`:
- `qwen_ruler.json` (có từng mẫu, `trials`)
- `qwen_ruler.png`
- `b7-qwen-ruler.log`
- `titans_s0_ruler.pt`, `ttt_linear_s0_ruler.pt` (không commit)

Exact match (gộp s1–s3):

| Mode | 1K | 2K | 4K | 8K |
|---|---|---|---|---|
| `full` (Qwen đọc toàn bộ ngữ cảnh) | 1,00 | 1,00 | 0,99 | 0,99 |
| `window` (chỉ thấy câu hỏi) | 0 | 0 | 0 | 0 |
| `titans_s0` | 0 | 0 | 0 | 0 |
| `ttt_linear_s0` | 0 | 0 | 0 | 0 |

**Top-1 trong 4 ứng viên:**
- Titans, TTT và `window` đều 0,21–0,29, tức mức đoán mò 0,25.
- Mọi so sánh theo cặp (adapter so với `window`, Titans so với TTT) đều "ngang", CI chứa 0.

**Dấu hiệu chẩn đoán:**
1. Loss trên token đáp án đi từ khoảng 2,30 xuống khoảng 2,0–2,2 sau 1.500 bước. 2,30 ≈ ln 10, đúng bằng đoán đều 10 chữ số, nên adapter chỉ học được định dạng.
2. Chuỗi sinh ra có dạng `'1000000000'`, `'100000000-'`: đúng định dạng số, không liên quan tới kim.
3. **Đường loss của Titans và TTT gần như trùng nhau** theo từng đoạn 150 bước (2,30 / 2,26 / 2,28 / … / 2,0 so với 2,31 / 2,28 / 2,30 / … / 2,0); hai lượt dùng cùng seed nên cùng thứ tự dữ liệu. Nghi ngờ mạnh: **đầu ra của bộ nhớ gần như không ảnh hưởng tới dự đoán**, và phần loss giảm được đến từ `out` / `gate_proj` học định dạng.
4. Hỏng ngay cả ở 1K và ở s1 (haystack câu nhiễu, dễ nhất), tức chỉ cần mang kim qua 1–3 segment.
5. Nhất quán với Bước B trước đó (`result/qwen-sniah-v3/ttt/`): adapter TTT EM 0, top-1 0,25–0,38.

**Cập nhật 08/12:** phép thử 1–3 dưới đây đã chạy (`roadmap/b7_qwen_ruler/diagnose.py`); kết quả và các bước tiếp theo mới ở mục 6, phần "Kết quả chẩn đoán Bước 7".

**Việc nên làm tiếp, theo thứ tự.** Chỉ cần CPU hoặc 1 GPU nhỏ, dùng 2 checkpoint đã có:
1. **Bộ nhớ có được đọc không:** với cùng một mẫu, so logP đáp án khi (a) ghi ngữ cảnh rồi hỏi, và (b) reset state (`ad._state = None`) ngay trước câu hỏi. Nếu (a) ≈ (b) thì bộ nhớ không mang thông tin. Đo thêm ‖`out(r)`‖ so với ‖h‖ tại lớp hook.
2. **Gradient có tới tham số bộ nhớ không:** in norm gradient của `ad.mem` (Titans: `memory_model_parameters`, các phép chiếu k/q/v, `to_decay_factor`…) so với `ad.out` và `ad.gate_proj` trong vài bước train.
3. **Thử overfit:** L = 256 (1 segment ngữ cảnh), 8 mẫu cố định, train vài trăm bước. Nếu không về loss gần 0 thì có lỗi kỹ thuật (hook, state, đồ thị gradient bị cắt), không phải do thiếu dữ liệu.
4. Nếu 1–3 cho thấy cơ chế chạy được, thử theo thứ tự:
   - nhiều bước hơn, hoặc lr riêng cao hơn cho bộ nhớ;
   - curriculum bắt đầu chỉ với L = 256;
   - hook ở lớp sớm hơn hoặc nhiều lớp;
   - giá trị kim ngắn hơn (5 chữ số) để có tín hiệu sớm.
5. Mọi thay đổi code b7 đều phải chạy lại `python roadmap/kaggle/build_notebooks.py` rồi tải notebook mới lên (xem mục 5).

Cách đọc kết quả khi báo cáo: Qwen 0.5B tự trả lời đúng khi thấy toàn bộ ngữ cảnh (`full` ≈ 1,0 tới 8K), nên điểm nghẽn nằm ở adapter bộ nhớ, không phải ở mô hình ngôn ngữ. Kết quả này **chưa** phải bằng chứng Titans hay TTT kém. Nó chỉ cho thấy cách gắn adapter hiện tại không truyền được thông tin.

## 5. Cách làm việc

**Python trên máy:** venv `C:\Users\ADMIN\AppData\Local\Temp\tv`.
- Gồm Python 3.14, torch 2.15 CPU, titans-pytorch 0.6.0, transformers 5.20.2 (cùng bản với Kaggle), pytest, tokenizers, matplotlib.
- Venv cũ trong scratchpad đã hỏng. Venv đặt trong scratchpad còn bị lỗi đường dẫn Windows quá dài khi cài torch, nên giữ venv ở đường dẫn ngắn.
- Luôn chạy với `-X utf8`: console mặc định là cp932, in tiếng Việt hoặc ký tự đặc biệt sẽ lỗi.

```bash
PY=C:/Users/ADMIN/AppData/Local/Temp/tv/Scripts/python.exe
$PY -X utf8 -m pytest roadmap/tests -q -W ignore
$PY -X utf8 -W ignore -m roadmap.smoke_all
```

**Notebook Kaggle cho Bước 7:**
- `roadmap/kaggle/build_notebooks.py` tạo ra `roadmap/kaggle/b7_qwen_ruler.ipynb`.
- Notebook tự chứa: code của roadmap và `web/reference` được ghi ra bằng `%%writefile`, không cần Kaggle Dataset hay clone repo.
- `QUICK = True` trong ô cấu hình cho một lượt chạy thử khoảng 8 phút.
- Thư mục kernel (`kernel-metadata.json` và notebook) đã đặt trong scratchpad, có thể đã bị xoá. Tạo lại như sau:

```json
{"id": "thanh70kg/<slug>", "title": "<Tiêu đề>", "code_file": "<file>.ipynb", "language": "python",
 "kernel_type": "notebook", "is_private": true, "enable_gpu": true, "enable_tpu": false, "enable_internet": true,
 "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "kernel_sources": [], "competition_sources": []}
```

```bash
KAGGLE_API_TOKEN="$v" kaggle kernels push -p <thư mục kernel>
KAGGLE_API_TOKEN="$v" kaggle kernels status thanh70kg/<slug>     # QUEUED / RUNNING / COMPLETE / ERROR
KAGGLE_API_TOKEN="$v" kaggle kernels output thanh70kg/<slug> -p <thư mục>   # chỉ lấy được sau khi chạy xong
```

**Bẫy đã gặp:**

| Bẫy | Cách xử lý |
|---|---|
| `%%writefile` với thân ô rỗng báo lỗi trên Kaggle | Script build đã ghi một dòng chú thích cho file rỗng |
| transformers mới không cho `DynamicCache.crop(n)` với n dương | Dùng `crop(-số_token_bỏ)`; xem `_crop` trong `qwen_ruler.py` |
| `torch.cuda.is_bf16_supported()` có thể trả True trên T4 nhờ giả lập (rất chậm) | b7 mặc định float32; `--dtype float16` chỉ dùng sau khi đã so EM của `full` |
| Kernel đang chạy thì không tải được log qua CLI | Chỉ xem được trạng thái; log đầy đủ có sau khi COMPLETE |
| Kiểm tra trạng thái đôi khi lỗi mạng (10054) | Vòng theo dõi phải bỏ qua lỗi mạng, đừng coi là kernel lỗi |
| `Engine` của web, mode `full`, chỉ giữ `seg_len × 8` = 2.048 token cuối | b7 tự cài `full_eval` (prefill một lần + KV cache), đã test khớp `Engine.score("full")` |

**Kiểm tra bắt buộc với mọi file kết quả:**
- `titans_clip_calls` (hoặc `clip_calls`) phải có `hard > 0` và `soft == 0`.
- Bước 7: `backbone_unchanged == true`.
- Bước 3, 4: xem `oom` trong log (`MicroStepper` chỉ được tăng số micro-batch, không được giảm token mỗi bước).

Kết quả thật chép vào `result/roadmap/<bước>/`. `result/**/*.pt` đã nằm trong `.gitignore`.

## 6. Nhật ký chạy (từ dễ đến khó)

Người dùng yêu cầu ngày 08/12/2026: chạy roadmap **từ dễ đến khó** và ghi lại trong file này. Thứ tự đã chốt:

| Thứ tự | Bước | Chạy ở đâu | Lý do xếp ở vị trí này |
|---|---|---|---|
| 1 | 2 dung lượng theo độ sâu | CPU máy | Không tốn GPU, không cần dữ liệu |
| 2 | 1 throughput | Kaggle tk3 | Chỉ đo tốc độ, khoảng 1 giờ |
| 3 | 3b MAD | Kaggle tk1 | Dữ liệu tổng hợp, mô hình nhỏ, khoảng 2–3 giờ |
| 4 | Chẩn đoán Bước 7 | CPU máy hoặc 1 GPU | Dùng 2 checkpoint đã có, xem mục 4 |
| 5 | 3 ablation | Kaggle, 3 kernel | Mỗi kernel khoảng 6–8 giờ |
| 6 | 4 chuẩn bị dữ liệu + chạy thử | CPU máy, rồi Kaggle | Cần tải Wikipedia tiếng Việt, đo token/giây |
| 7 | 4 pretrain | Kaggle, nhiều phiên | Nhiều phiên 12 giờ, dùng `--resume` |
| 8 | 5, 6 | Kaggle | Cần checkpoint của Bước 4 |

**Notebook:** `roadmap/kaggle/build_notebooks.py` giờ tạo được notebook cho Bước 7, 1 và 3b.
- Bước 1 và 3b dùng `build_generic`: mỗi notebook chạy `--smoke` trước để bắt lỗi, rồi chạy cấu hình thật, cuối cùng kiểm tra `clip_calls` trong mọi file JSON.
- Cả hai notebook đã được mô phỏng trên máy (ghi file rồi chạy smoke), đều đạt, `clip_calls.soft = 0`.
- Muốn thêm bước khác thì viết một hàm `build_<bước>()` gọi `build_generic(tên, giới thiệu, danh sách file, các lệnh chạy)`.

**Thư mục kernel Kaggle:** `C:\Users\ADMIN\AppData\Local\Temp\kk\<slug>\` (notebook + `kernel-metadata.json`). Đẩy lại: `KAGGLE_API_TOKEN="$v" kaggle kernels push -p <thư mục>`.

| Thời điểm | Việc | Kết quả |
|---|---|---|
| 07/12 17:26–21:42 | Bước 7 đầy đủ, `thanh70kg/b7-qwen-ruler` | Xong; adapter ở mức đoán mò (mục 4). Kết quả trong `result/roadmap/b7/` |
| 08/12 01:05–01:35 | Bước 2 trên CPU máy (`--wide_lr`) | **Xong** (khoảng 30 phút). Kết quả trong `result/roadmap/b2/`; tóm tắt ngay dưới bảng |
| 08/12 01:08–02:01 | Bước 1, `thanh70kg/b1-throughput` | **Xong**. `result/roadmap/b1/` (`throughput_d128.json`, `throughput_d384.json`, log). **Titans OOM gần như mọi nơi**, xem tóm tắt dưới bảng |
| 08/12 01:08–07:57 | Bước 3b, `hoaiphan1978/b3b-mad` | **Xong** (407 phút, lâu hơn ước tính 2–3 giờ). `result/roadmap/b3b/` (`mad.json`, log); `clip_calls.soft = 0`. Tóm tắt ở đoạn "Kết quả Bước 3b" |
| 08/12 khoảng 01:20–02:10 | Chẩn đoán Bước 7 trên CPU máy: `roadmap/b7_qwen_ruler/diagnose.py` (3 phép thử read / grad / overfit, xem docstring) với 2 checkpoint trong `result/roadmap/b7/` | **Xong**. `result/roadmap/b7/diagnose.json`, `diagnose.log`; tóm tắt ngay dưới bảng |

**Kết quả Bước 1 (throughput khi train, T4; đối chiếu Hình 10, Hình 8).**

Thiết lập: mỗi batch cố định 16.384 token (B = 16384 / L), forward + backward + AdamW, `mem_batch` 16. Đơn vị là token/giây.

| Mô hình (d128, 2 lớp) | 1K | 2K | 4K | 8K | 16K |
|---|---|---|---|---|---|
| transformer | 338.974 | 259.867 | 166.412 | 97.182 | 52.862 |
| swa | 437.154 | 437.478 | 434.806 | 434.194 | 429.801 |
| lmm (Titans) | 7.119 | OOM | OOM | OOM | OOM |
| mal / mag | khoảng 7.100 | OOM | OOM | OOM | OOM |
| mac | OOM | OOM | OOM | OOM | OOM |
| lmm_d1 | 10.663 | 5.282 | 2.619 | 1.305 | OOM |
| lmm_d2 | 7.374 | OOM | OOM | OOM | OOM |
| lmm_d3, lmm_d4 | OOM | OOM | OOM | OOM | OOM |
| ttt_lmm (TTT-Linear) | 33.161 | 16.522 | 8.348 | 4.170 | 2.187 |
| tttmlp_lmm | 20.897 | 10.548 | 5.330 | 2.644 | 1.361 |

Ở cấu hình d384, 6 lớp (cỡ mô hình của Bước 4):
- **Mọi mô hình Titans đều OOM ở mọi độ dài**, cả lmm_d1 và tttmlp_lmm cũng OOM.
- Chỉ transformer, swa, ttt_lmm, ttt_mal chạy được: ttt_lmm 10.684 → 722 token/giây từ 1K tới 16K; swa khoảng 37.000; transformer 31.543 → 6.870.
- `clip_calls.soft = 0` ở cả hai file.

Đọc kết quả:
1. **Bộ nhớ GPU của titans-pytorch tăng theo số chunk:**
   - Ở d128, L = 1K, lmm đỉnh 11,3 GB, trong khi ttt_lmm chỉ 0,9 GB.
   - Thư viện giữ một bản trọng số hoặc gradient của bộ nhớ cho mỗi chunk 16 token, nên bộ nhớ GPU tỉ lệ với (số token mỗi bước / 16) × số tham số bộ nhớ × số lớp.
   - Tăng độ sâu hoặc d_model làm OOM nhanh.
2. **Token/giây của bộ nhớ (cả Titans lẫn TTT) giảm gần đúng một nửa khi L gấp đôi.** Cả hai đều quét tuần tự theo chunk, nên số bước tuần tự tỉ lệ với L, còn phần song song theo batch lại giảm. Kết quả **khác Hình 10** (paper: tốc độ gần như không đổi theo độ dài, nhờ kernel song song). SWA thì gần như không đổi, đúng như kỳ vọng.
3. Ở d128, lmm_d1 nhanh hơn lmm_d2, còn d3, d4 OOM: cùng chiều Hình 8 (sâu hơn thì chậm hơn), nhưng phần lớn ô không đo được.

**Hệ quả cho các bước sau (quan trọng):**
- **Bước 4** (mặc định d384, 6 lớp, seq 2048, `batch_tokens` 65.536): Titans (mal, mac, mag, lmm_d*) gần như chắc chắn OOM trên T4, kể cả khi `MicroStepper` chia batch. Trước khi chạy cần một lượt đo riêng: số token mỗi micro-step lớn nhất mà lmm và mal ở d384 chạy được. Các hướng giảm bộ nhớ:
  - giảm d_model (256);
  - giảm `expansion` của bộ nhớ (4 → 2);
  - tăng `chunk` hoặc `mem_batch` (lệch paper, phải ghi rõ);
  - chấp nhận micro-batch 1 chuỗi và train chậm hơn.
- **Bước 3** (d128, curriculum tới 4K): Titans sẽ OOM khi L ≥ 2K nếu micro-batch lớn. `MicroStepper` tự nhân đôi số micro-batch, nên vẫn chạy được nhưng chậm. Nên ước lượng thời gian bằng một lượt chạy ngắn trước khi chạy đủ 3 kernel.

**Kết quả chẩn đoán Bước 7.** Qwen thật, CPU, 12 mẫu s1 ở 1K cho phép thử read.

| Phép thử | Titans | TTT-Linear | Ý nghĩa |
|---|---|---|---|
| read: logP đáp án đúng, bộ nhớ đã ghi ngữ cảnh / bộ nhớ rỗng | −2,0018 / −2,0019 | −2,0035 / −2,0039 | Nội dung bộ nhớ gần như **không đổi** dự đoán: chênh lệch logP lớn nhất giữa hai trường hợp, tính trên mọi ứng viên, chỉ khoảng 0,003 |
| read: ‖gate·out(r)‖ / ‖h‖ trên token câu hỏi | 0,95 | 0,96 | Adapter cộng vào một vector **lớn ngang h**, nhưng vector đó gần như không phụ thuộc vào thứ đã ghi |
| grad: norm gradient (một batch) | bộ nhớ 0,001–0,03 (riêng `to_decay_factor` khoảng 1e-6, do DecayCap); `out` 0,024; `gate_proj` 0,022 | bộ nhớ 0,0004–0,04; `out` 0,028; `gate_proj` 0,030 | Gradient có tới bộ nhớ, **không bị cắt đồ thị**. 3 tham số không có gradient ở Titans là bản mẫu nội bộ của thư viện, như đã biết |
| overfit: 8 mẫu cố định, ngữ cảnh 1 segment, 150 bước | loss 2,11 → 0,000 | loss 1,99 → 0,047 | Học thuộc được, nhưng xem dòng dưới |
| overfit: loss khi thay ngữ cảnh bằng token đệm (bộ nhớ không có kim) | 0,25 | 0,14 | Phần lớn là **học thuộc vào trọng số** (khoá trong câu hỏi → giá trị), không phải đọc từ bộ nhớ. Phép thử này chưa đủ để kết luận vì 8 mẫu cố định cho phép học thuộc |

Kết luận tạm:
- Không thấy lỗi kỹ thuật: hook chạy, state được truyền, gradient tới tham số bộ nhớ.
- Adapter sau khi train **bỏ qua nội dung bộ nhớ**. Nó chỉ dùng đường "câu hỏi → định dạng đáp án".

**Đợt chẩn đoán thứ hai (08/12 02:15–03:15, CPU).** Kết quả trong `result/roadmap/b7/diagnose_rsens_fresh.json` và `.log`.

| Phép thử | Titans | TTT-Linear |
|---|---|---|
| rsens: ‖r(ngữ cảnh) − r(rỗng)‖ / ‖r(rỗng)‖ tại token câu hỏi (checkpoint đã train) | 0,32 | 0,70 |
| rsens: phần thay đổi của vector cộng vào, ‖Δ(gate·out(r))‖ / ‖h‖ | 0,17 | 0,41 |
| fresh: train adapter mới, mỗi bước một mẫu mới (s1, ngữ cảnh 1 segment, 300 bước); loss trên 16 mẫu giữ riêng, có ngữ cảnh / ngữ cảnh trống | bước 50: 2,018 / 2,012 … bước 300: 1,985 / 1,986 | bước 50: 2,044 / 2,013 … bước 300: 1,999 / 1,998 |

Kết luận cho Bước 7:
1. **Bộ nhớ CÓ ghi và đọc lại được thông tin của ngữ cảnh:** đầu ra r thay đổi 32–70%, và vector cộng vào h thay đổi 17–41% theo nội dung đã ghi. Nhưng phần thay đổi đó **không mang thông tin về đáp án**: logP gần như không đổi (mục trên).
2. **Kể cả ở bài dễ nhất** (kim cách câu hỏi đúng 1 segment, haystack câu nhiễu, mẫu mới mỗi bước), adapter mới train 300 bước **không dùng ngữ cảnh chút nào**: loss có ngữ cảnh bằng loss ngữ cảnh trống, khoảng 1,99 ≈ đoán đều 10 chữ số với một chút ưu tiên. Vấn đề không nằm ở khoảng cách xa hay độ dài, mà ở chỗ **tín hiệu học quá yếu** để adapter tự tìm ra cách đọc kim trong thiết kế hiện tại.
3. Vì vậy **không nên tốn thêm giờ GPU cho Bước 7 với thiết kế hiện tại** (train lâu hơn khó mà giúp được).

Hướng sửa, theo thứ tự đáng thử. Mỗi hướng đều kiểm tra được bằng phép thử `fresh` trên CPU trong khoảng 30 phút:
1. **Giám sát trực tiếp đầu ra bộ nhớ:** thêm loss phụ để r (hoặc `out(r)`) tại token câu hỏi dự đoán được token đầu tiên của giá trị, qua đầu LM của Qwen hoặc một đầu tuyến tính riêng. Tương tự `write_mask_loss` đã giúp Titans ở A2.
2. **Đơn giản hoá giá trị:** dùng 1–2 chữ số hoặc một từ đơn token thay cho 7 chữ số, để có tín hiệu học ngay ở token đầu.
3. **Cho bộ nhớ thấy ngữ cảnh hai phía:** hook ở lớp muộn hơn (ví dụ 3/4 độ sâu), để hidden của token giá trị đã chứa khoá, hoặc ghi vào bộ nhớ cặp (hidden của khoá, hidden của giá trị) thay vì từng token riêng.
4. lr riêng cao hơn cho bộ nhớ và các phép chiếu q/k/v.

Nếu các hướng trên đều không làm loss có ngữ cảnh thấp hơn loss ngữ cảnh trống, thì khi báo cáo nên kết luận: "adapter bộ nhớ gắn vào LLM đóng băng không học được truy xuất với ngân sách train này". Kết luận này áp dụng chung cho cả Titans và TTT, không phân định được bên nào hơn.

**Kết quả Bước 2 (dung lượng bộ nhớ cùng ngân sách tham số; đối chiếu Hình 3/7 ở mức cơ chế, Hình 8).**

Thiết lập:
- Ghi N cặp khoá–giá trị ngẫu nhiên (D = 64) vào bộ nhớ, rồi đọc lại.
- `acc` là tỉ lệ đọc đúng, trung bình 3 seed đánh giá (1–3); lr chọn trên seed 0.
- E là số lần các cặp được nhắc lại.
- P là ngân sách tham số của bộ nhớ: P = 4096 = D², P = 32768 = 8D².

| Mô hình | E | N=32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|
| TTT-Linear P=4096 | 1 | 0,97 | 0,89 | 0,72 | 0,47 | 0,25 | 0,12 |
| Titans L=1 P=4096 | 1 | 0,59 | 0,32 | 0,11 | 0,12 | 0,14 | 0,10 |
| Titans L=2 P=4096 | 1 | 0,31 | 0,14 | 0,05 | 0,02 | 0,01 | 0,00 |
| TTT-MLP P=32768 | 1 | 0,45 | 0,28 | 0,34 | 0,26 | 0,18 | 0,13 |
| Titans L=2 P=32768 | 1 | 0,91 | 0,77 | 0,52 | 0,26 | 0,17 | 0,13 |
| Titans L=3 P=32768 | 1 | 0,57 | 0,29 | 0,23 | 0,06 | 0,04 | 0,03 |
| Titans L=4 P=32768 | 1 | 0,35 | 0,21 | 0,14 | 0,06 | 0,02 | 0,01 |
| TTT-MLP P=32768 | 4 | 0,97 | 0,99 | 0,96 | 0,89 | 0,80 | 0,59 |
| Titans L=2 P=32768 | 4 | 1,00 | 1,00 | 0,99 | 0,99 | 0,95 | 0,64 |
| Titans L=3 P=32768 | 4 | 0,98 | 0,97 | 0,99 | 0,93 | 0,72 | 0,36 |
| Titans L=4 P=32768 | 4 | 1,00 | 0,96 | 0,86 | 0,58 | 0,30 | 0,13 |

Bảng đầy đủ (gồm P = 4096 với E = 4, TTT-MLP P = 4096) có trong JSON.

Đọc kết quả:
1. **Cùng ngân sách tham số, bộ nhớ sâu hơn lưu được ÍT hơn:**
   - Thứ hạng Titans L=2 > L=3 > L=4 ở cả hai ngân sách; ở P = 4096 thì L=1 > L=2.
   - Kết quả này **ngược** ý của Hình 3/7 (bộ nhớ sâu hơn cho ppl thấp hơn).
   - Lưu ý khi báo cáo: Hình 3/7 đo ppl khi pretrain LM, còn đây là dung lượng nhớ cặp ngẫu nhiên trong một lượt ghi. Paper tăng độ sâu mà không giữ nguyên tổng tham số theo cách này.
2. **Cùng kiến trúc 2 lớp, cùng P = 32768: Titans hơn TTT-MLP** (E=1, N=32: 0,91 so với 0,45; E=4, N=512: 0,95 so với 0,80). Khớp kết luận cũ trong `KET_LUAN_TITANS_VS_TTT.md`.
3. Ở ngân sách nhỏ P = 4096, TTT-Linear mạnh nhất khi E = 1.
4. **Thời gian ghi mỗi token** (CPU, PyTorch thuần):
   - TTT-Linear 0,08 ms, TTT-MLP 0,14–0,15 ms.
   - Titans 0,84 / 1,04 / 1,57 / 1,19 ms với L = 1 / 2 / 3 / 4 (P = 4096), và 1,15 / 1,70 / 1,66 ms với L = 2 / 3 / 4 (P = 32768).
   - Titans chậm hơn TTT khoảng 7–12 lần; nhìn chung chậm dần theo độ sâu nhưng không đều (L = 4 nhanh hơn L = 3), cùng xu hướng Hình 8.
   - Số đo trên CPU nên chỉ xem xu hướng.

**08/12 04:40: đẩy notebook đo thử `thanh70kg/probe-b3-b4`** (`roadmap/kaggle/probe_b3_b4.ipynb`, hàm `build_probe`). Notebook đo hai việc:
- **Bước 4:** dùng throughput_bench với đúng cấu hình của Bước 4 (d384, 6 lớp, window 512, L = 2048) cho mal, lmm, mac, ttt_mal, swa. Thử 2.048 và 8.192 token mỗi micro-step, `mem_batch` 16 hoặc 64, và d256. Kết quả là các file `probe_b4_*.json`: cấu hình nào chạy được và token/giây bao nhiêu.
- **Bước 3:** ablation 80 bước cho lmm, mac, mag, mal, ttt_lmm, swa, để đo số bước mỗi phút (`probe_b3.json`, phần `train_info`).

**Kết quả (xong 05:29, khoảng 50 phút; `result/roadmap/probe_b3_b4/`; `clip_calls.soft = 0` ở mọi file):**

Bước 4, L = 2048, 6 lớp, window 512 (token/giây; bộ nhớ GPU đỉnh):

| Cấu hình | mal | lmm | mac | ttt_mal | swa |
|---|---|---|---|---|---|
| d384, 1 chuỗi mỗi micro-step, `mem_batch` 16 (như paper) | OOM | OOM | OOM | 690; 1,4 GB | 22.197 |
| d384, 4 chuỗi, `mem_batch` 16 | OOM | OOM | OOM | 2.301; 5,1 GB | 22.336 |
| d384, 1 chuỗi, `mem_batch` 64 | 417; 10,3 GB | 434; 10,0 GB | 389; 10,9 GB | 660 | 18.644 |
| d256, 1 chuỗi, `mem_batch` 16 | 140; 13,0 GB | 141; 12,8 GB | 137; 13,6 GB | 680 | 33.047 |
| d256, 4 chuỗi, `mem_batch` 16 | OOM | OOM | OOM | 2.483 | 34.106 |

Bước 3 (ablation d128, 16.384 token mỗi bước, mỗi biến thể chạy tối đa 8 phút):
- Titans (lmm, mac, mag, mal) chạy 60–65 bước trong 8 phút.
- `MicroStepper` đã phải chia batch thành 4 phần ngay khi L = 1024; ở L = 2K–4K còn phải chia nhiều hơn nữa.
- ttt_lmm chạy 80 bước trong 0,8 phút, swa 80 bước trong 0,06 phút.

Hệ quả:
- **Bước 4:**
  - Titans ở d384 chỉ chạy được khi `mem_batch` = 64 (lệch paper, vốn dùng 16), khoảng 420 token/giây, tức **khoảng 18M token trong một phiên 12 giờ**.
  - Kế hoạch 200M token mỗi mô hình cần khoảng 11 phiên cho mỗi mô hình Titans, không khả thi.
  - ttt_mal ở 4 chuỗi đạt khoảng 2.300 token/giây (khoảng 100M token mỗi phiên).
  - Để so công bằng, mọi mô hình phải train cùng số token, nên tổng token bị giới hạn bởi Titans.
- **Bước 3:**
  - Titans ở giai đoạn đầu chỉ đạt khoảng 8 bước mỗi phút, và còn chậm hơn khi L tăng tới 4K.
  - 3.000 bước mất nhiều giờ cho mỗi (biến thể, seed); với `--max_minutes 60` mặc định, Titans chỉ đi được khoảng vài trăm bước, trong khi TTT và SWA xong đủ 3.000 bước.
  - Như vậy không công bằng. Phải giảm `tokens_per_step`, tăng `mem_batch` (A2 đã dùng 32), hoặc giảm số bước, và dùng cùng số bước cho mọi biến thể.
- **Cần người dùng quyết định** cấu hình Bước 3 và Bước 4 trước khi chạy, vì cả hai đều phải lệch paper hoặc giảm quy mô.

**Quyết định của người dùng (08/12 khoảng 05:35):**
- **Bước 4:** d384, 6 lớp, **`mem_batch` 64** (lệch paper: paper dùng 16), mọi mô hình train **cùng số token**, mỗi mô hình 1 phiên 12 giờ.
  - Tính toán: mac chậm nhất, khoảng 389 token/giây; `--max_minutes 690` thì 15M token mất khoảng 643 phút, còn dư thời gian cho validation. Vì vậy chốt **`--tokens 15000000`** cho mọi mô hình.
  - `--batch_tokens 16384` (8 chuỗi) để có khoảng 900 bước optimizer, thay vì chỉ khoảng 230 bước với 65.536.
  - Ưu tiên mal, ttt_mal, swa trước (mức lõi); mac, mag, transformer, lmm_d1–d4 sau, nếu còn quota.
- **Bước 3:** **`--mem_batch 32`** (giống A2), **`--tokens_per_step 8192`**, **`--steps 1500`** cho mọi biến thể, **1 seed**, chia nhiều kernel. `--max_minutes` đặt đủ lớn để mọi biến thể đi hết 1.500 bước (so công bằng theo số bước).

Quota GPU: mỗi tài khoản khoảng 30 giờ mỗi tuần. Đã dùng tính đến 08/12 05:30:
- tk3 khoảng 6,7 giờ (b7 khoảng 4,4 giờ, b1 khoảng 0,9 giờ, probe khoảng 0,8 giờ, quick khoảng 0,3 giờ);
- tk1 khoảng 4,5 giờ, b3b vẫn đang chạy;
- tk2 khoảng 0 giờ, nhưng hàng đợi ngày 07/12 kẹt.

Dùng kết quả để chốt cấu hình Bước 4 (có thể phải giảm d_model hoặc dùng `mem_batch` lớn hơn, nếu vậy phải ghi là lệch paper) và `--steps` / `--max_minutes` cho Bước 3.

**08/12 khoảng 07:15: đẩy Bước 3 ablation, 5 kernel** theo cấu hình người dùng chọn (`build_b3` trong `build_notebooks.py`).

Sửa code trước khi đẩy:
- `ablation.py` `eval_cell`: OOM khi đánh giá thì thử lại từng chuỗi một; vẫn OOM thì ô đó ghi chuỗi `"OOM"` thay vì làm chết notebook.
- `run()` in "OOM" cho ô đó. `merge()` bỏ ô "OOM"; cột "so với lmm" chỉ so trên các ô cả hai biến thể đều có số (vẫn theo cặp). Mỗi dòng có thêm `oom_cells`.
- Mỗi biến thể chạy **một lệnh riêng, một file riêng** `ablation_<kernel>_<biến thể>.json`, nên phiên có chết giữa chừng thì biến thể đã xong vẫn còn.
- Cờ chung: `--mem_batch 32 --tokens_per_step 8192 --steps 1500 --seeds 0 --max_minutes 200`. Các tham số khác giữ mặc định (d128, 2 lớp, eval 1K–16K, 200 mẫu mỗi ô).
- Đã mô phỏng notebook k1, k4 trên máy: smoke đạt, `clip_calls.soft = 0`. `pytest` 25/25.

| Kernel | Tài khoản | Biến thể | Trạng thái lúc đẩy |
|---|---|---|---|
| `thanh70kg/b3-ablation-k1` | tk3 | lmm, lmm_linear, ttt_lmm | **Xong** 10:46 (lmm 96 phút, lmm_linear 77, ttt_lmm 33). `result/roadmap/b3/ablation_k1_*.json`, `clip_calls.soft = 0` |
| `thanh70kg/b3-ablation-k4` | tk3 | mac, mal | **Xong** 11:28. `result/roadmap/b3/ablation_k4_*.json` |
| `nguynphanthnhanswd6/b3-ablation-k2` | tk2 | lmm_noconv, lmm_nomom, ttt_mal | **Xong** 11:32. `result/roadmap/b3/ablation_k2_*.json` |
| `nguynphanthnhanswd6/b3-ablation-k3` | tk2 | lmm_nodecay, lmm_nopersist, swa | **Xong** 11:20. `result/roadmap/b3/ablation_k3_*.json` |
| `hoaiphan1978/b3-ablation-k5` | tk1 | mag | **Xong** 09:46 (107 phút: train 32 phút, đủ 1.500 bước; phần còn lại là đánh giá). `result/roadmap/b3/ablation_k5_mag.json`, `clip_calls.soft = 0` |

Kết quả mag (seed 0, độ chính xác theo độ dài 1K / 2K / 4K / 8K / 16K; train tới 4K):
- pk 0,93 / 0,89 / 0,88 / 0,855 / 0,61
- n 0,60 / 0,56 / 0,53 / 0,33 / 0,065
- w 0 ở mọi độ dài; mk 0,005–0,025.
- Không ô nào OOM.

**09:47: đẩy `hoaiphan1978/b4-pretrain-ttt-mal`** vào suất k5 vừa trả. Thư mục kernel `C:\Users\ADMIN\AppData\Local\Temp\kk\b4-pretrain-ttt-mal-tk1\`, trỏ dataset tk1. Bản tk2 (`kk\b4-pretrain-ttt-mal\`) không dùng nữa.

**10:46–10:50: k1 xong; bảng gộp tạm (k1 + k5, 4 biến thể)**, theo `--merge`. Độ chính xác trung bình trên mọi ô (4 tác vụ × 5 độ dài):

| Biến thể | Mọi ô | Ngoài độ dài train (8K, 16K) | Loss đáp án | So với lmm (CI 95%, theo cặp) |
|---|---|---|---|---|
| lmm | 0,430 | 0,324 | 0,445 | |
| lmm_linear | 0,459 | 0,329 | 0,484 | +0,029 [+0,016, +0,042], **hơn** |
| ttt_lmm | 0,181 | 0,117 | 0,915 | −0,249, thua |
| mag | 0,315 | 0,236 | 0,533 | −0,115, thua |

- Mọi biến thể đi đủ 1.500 bước, không OOM khi train. Thời gian train: lmm 29 phút, lmm_linear 22, ttt_lmm 13, mag 32.
- **Lệch paper:**
  - Bảng 4 cho thấy bỏ bộ nhớ sâu (bộ nhớ tuyến tính) làm Titans kém đi. Ở đây **lmm_linear lại hơn lmm một chút**, nhờ tác vụ w (0,57 so với 0,39 ở 1K); lmm hơn ở n và pk ngắn.
  - mag kém lmm, trong khi paper xếp các biến thể hybrid trên LMM.
  - Chỉ 1 seed, nên đây là kết luận tạm.
- ttt_lmm thua xa lmm (n gần 0 ở 8K trở lên, w = 0), khớp hướng của paper.
- mk gần 0 với mọi biến thể: tác vụ quá khó ở cỡ mô hình này, không phân biệt được biến thể.

**10:48: đẩy `thanh70kg/b4-pretrain-swa`** vào suất k1 vừa trả. Thư mục `kk\b4-pretrain-swa-tk3\`, trỏ dataset tk3. Vậy cả 3 mô hình lõi của Bước 4 (mal, ttt_mal, swa) đều đã được đẩy.

**11:20: k3 xong** (lmm_nodecay 99 phút, lmm_nopersist 100, swa 1 phút; `clip_calls.soft = 0`). Bảng gộp tạm, 7 biến thể:

| Biến thể | Mọi ô | Ngoài độ dài train | Loss đáp án | So với lmm (CI 95%, theo cặp) |
|---|---|---|---|---|
| lmm | 0,430 | 0,324 | 0,445 | |
| lmm_linear | 0,459 | 0,329 | 0,484 | +0,029, hơn |
| lmm_nodecay | 0,481 | 0,409 | 0,349 | +0,051 [+0,041, +0,063], hơn |
| lmm_nopersist | 0,534 | 0,474 | 0,645 | +0,104 [+0,092, +0,118], hơn |
| mag | 0,315 | 0,236 | 0,533 | −0,115, thua |
| ttt_lmm | 0,181 | 0,117 | 0,915 | −0,249, thua |
| swa | 0,000 | 0,000 | 2,315 | −0,430, thua |

- **Ngược Bảng 4:**
  - Bỏ weight decay (lmm_nodecay) hoặc bỏ persistent memory (lmm_nopersist) đều **tốt hơn** lmm đầy đủ.
  - Theo paper, bỏ thành phần nào cũng làm Titans kém đi.
- **Lưu ý khi đọc:**
  - CI ở đây chỉ tính dao động theo mẫu test, chưa tính dao động theo seed. Với 1 seed, chênh lệch +0,03 đến +0,10 có thể chỉ là nhiễu do seed.
  - Muốn kết luận chắc thì cần thêm seed cho lmm và các biến thể này.
- swa (window 64) bằng 0 mọi ô, đúng kỳ vọng: needle nằm ngoài cửa sổ.

**11:25: đẩy `nguynphanthnhanswd6/b4-pretrain-transformer`** (dưới 1 giờ) vào suất k3 vừa trả. `build_b4` giờ tạo thêm `b4_pretrain_transformer.ipynb`.

**11:28: k4 xong** (mac 146 phút, mal 102 phút; `clip_calls.soft = 0`).
- mac: train 60 phút, đủ 1.500 bước; OOM 1 lần ở bước 800, đã chạy lại bước đó với 2 micro-batch.
- mal: train 31 phút, đủ 1.500 bước.

Bảng gộp tạm, 9 biến thể (còn thiếu k2: lmm_noconv, lmm_nomom, ttt_mal):

| Biến thể | Mọi ô | Ngoài độ dài train | Loss đáp án | So với lmm (CI 95%, theo cặp) |
|---|---|---|---|---|
| lmm_nopersist | 0,534 | 0,474 | 0,645 | +0,104, hơn |
| lmm_nodecay | 0,481 | 0,409 | 0,349 | +0,051, hơn |
| mal | 0,476 | 0,441 | 0,284 | +0,046 [+0,033, +0,060], hơn |
| lmm_linear | 0,459 | 0,329 | 0,484 | +0,029, hơn |
| lmm | 0,430 | 0,324 | 0,445 | |
| mag | 0,315 | 0,236 | 0,533 | −0,115, thua |
| ttt_lmm | 0,181 | 0,117 | 0,915 | −0,249, thua |
| mac | 0,158 | **0,004** | 0,720 | −0,273 [−0,286, −0,259], thua |
| swa | 0,000 | 0,000 | 2,315 | −0,430, thua |

- **mal là hybrid duy nhất hơn lmm.** Paper xếp MAC tốt nhất trên needle-in-haystack dài; ở đây **mac sụp gần 0 ngoài độ dài train**. Xem các dòng `mac s0` trong `result/roadmap/b3/b3-ablation-k4.log`.
- Nghi vấn cần kiểm tra trước khi đưa mac vào báo cáo: cách chia segment / long-term memory của MAC (`--n_longterm 16`, segment theo window 64) có thể không ngoại suy được khi chuỗi dài hơn lúc train.
- **Chưa đẩy pretrain mac và mag của Bước 4** (mỗi mô hình khoảng 11 giờ GPU). Nên chờ log của mal Bước 4 cho thấy loss giảm bình thường rồi mới tiêu thêm quota. tk3 còn khoảng 15 giờ trong tuần.

**11:32: k2 xong, Bước 3 hoàn tất (12/12 biến thể).**
- lmm_noconv 103 phút, lmm_nomom 77, ttt_mal 32. `clip_calls.soft = 0`.
- Mọi biến thể đi đủ 1.500 bước. Chỉ có mac OOM 1 lần khi train (đã chạy lại bước đó).
- Bảng gộp cuối: `result/roadmap/b3/ablation_merged.json`. Dữ liệu thô: `ablation_k*_*.json`, log `b3-ablation-k*.log`.

**Bảng cuối Bước 3** (S-NIAH tổng hợp; d128, 2 lớp; 1 seed; 4 tác vụ pk / n / w / mk × độ dài 1K–16K; train tới 4K):

| Biến thể | Mọi ô | Ngoài độ dài train (8K, 16K) | Loss đáp án | So với lmm (CI 95%, theo cặp) |
|---|---|---|---|---|
| lmm_nomom (bỏ momentum) | 0,548 | 0,458 | 0,369 | +0,118 [+0,105, +0,131], hơn |
| lmm_nopersist (bỏ persistent memory) | 0,534 | 0,474 | 0,645 | +0,104 [+0,092, +0,118], hơn |
| lmm_nodecay (bỏ weight decay) | 0,481 | 0,409 | 0,349 | +0,051 [+0,041, +0,063], hơn |
| mal | 0,476 | 0,441 | 0,284 | +0,046 [+0,033, +0,060], hơn |
| lmm_linear (bộ nhớ tuyến tính) | 0,459 | 0,329 | 0,484 | +0,029 [+0,016, +0,042], hơn |
| **lmm (Titans đầy đủ)** | **0,430** | **0,324** | 0,445 | |
| mag | 0,315 | 0,236 | 0,533 | −0,115, thua |
| ttt_lmm | 0,181 | 0,117 | 0,915 | −0,249, thua |
| mac | 0,158 | 0,004 | 0,720 | −0,273, thua |
| ttt_mal | 0,023 | 0,016 | 1,498 | −0,407, thua |
| lmm_noconv (bỏ conv) | 0,000 | 0,001 | 1,551 | −0,430, thua |
| swa | 0,000 | 0,000 | 2,315 | −0,430, thua |

**So với Bảng 4 của paper.** Paper: bỏ bất kỳ thành phần nào (bộ nhớ sâu, momentum, weight decay, conv, persistent memory) đều làm Titans kém đi.

Khớp paper:
- **Bỏ conv làm sụp hoàn toàn** (0,000). Đây là thành phần quan trọng nhất, cùng hướng với paper nhưng mạnh hơn nhiều.
- TTT kém Titans (ttt_lmm, ttt_mal).
- mal hơn lmm.

**Ngược paper:**
- Bỏ momentum, bỏ persistent memory, bỏ weight decay, dùng bộ nhớ tuyến tính: cả bốn đều **hơn** lmm đầy đủ.
- mac và mag kém lmm; mac sụp ngoài độ dài train.

Hạn chế khi đưa vào báo cáo:
1. **Chỉ 1 seed.** CI chỉ tính dao động theo mẫu test, nên chênh lệch +0,03 đến +0,12 chưa chắc vượt dao động theo seed. Ưu tiên chạy thêm seed 1 cho lmm, lmm_nomom, lmm_nopersist (mỗi biến thể khoảng 1,5 giờ GPU).
2. Bảng 4 của paper đo trên LM / suy luận / ngữ cảnh dài ở mô hình lớn. Ở đây chỉ có needle-in-haystack tổng hợp trên mô hình rất nhỏ (750K tham số), train 1.500 bước.
3. ttt_mal (0,02) kém hẳn ttt_lmm (0,18), lạ vì mal hơn lmm ở phía Titans. Có thể ttt_mal chưa hội tụ trong 1.500 bước (loss đáp án 1,50); nên xem log trước khi kết luận.
4. Lệch paper về cấu hình: `mem_batch` 32 (paper 16), 8K token mỗi bước, 1.500 bước.

**08/12 20:07: Bước 4 pretrain, 4 kernel đều COMPLETE.**
- Đã chép vào `result/roadmap/b4/run_<m>/` (`log.json`, `ckpt.pt`; `.pt` bị `.gitignore` loại) và log `b4-pretrain-<m>.log`.
- Cả 4 mô hình đi đủ 915 bước × 16.384 token = 15M token. `clip_calls.soft = 0` (mal: hard 4,39M).

| Mô hình | Tham số | Val loss / ppl bước 250 | Bước 915 (cuối) | Thời gian | token/giây |
|---|---|---|---|---|---|
| swa | 22,9M | 5,34 / 209 | **4,606 / 100,1** | 15 phút | khoảng 16.800 |
| ttt_mal | 26,6M | 5,41 / 223 | 4,630 / 102,5 | 351 phút | khoảng 710 |
| transformer | 22,9M | 5,40 / 221 | 4,656 / 105,2 | 14 phút | khoảng 18.400 |
| **mal (Titans)** | 27,9M | 7,62 / 2.047 | **7,560 / 1.920, hỏng** | 575 phút | khoảng 430 |

**mal không học được (phân kỳ lúc warmup):**
- Train loss: bước 0 là 9,82; bước 20 là 8,12; bước 40 là 7,99; **bước 60 vọt lên 10,32**; bước 80 là 9,16. Sau đó kẹt quanh 7,3–7,9 tới hết, gần mức unigram.
- So sánh: swa ở bước 60 đã đạt 6,56.
- Warmup chỉ 2% (khoảng 18 bước) lên lr 1e-3. Có clip grad norm 1,0 (`MicroStepper`). Bước 0 phải chia 8 micro-batch (1 chuỗi mỗi micro) vì OOM.
- Ở Bước 3 (d128), mal với lr 1e-3 vẫn học tốt. Nên nghi phân kỳ do **lr 1e-3 quá cao cho bộ nhớ Titans ở d384, 6 lớp**, cộng warmup quá ngắn.
- Hệ quả: **chưa có so sánh Titans với baseline cho Bảng 1.** Ba baseline xếp swa ≈ ttt_mal ≈ transformer (ppl 100–105; chênh nhỏ, 1 seed).

**Việc cần quyết định (hỏi người dùng 08/12 20:15):** chạy lại mal với lr thấp hơn (đề xuất `--lr 3e-4 --warmup_frac 0.1`), khoảng 10 giờ GPU.
- Để công bằng, nên chạy lại cả swa và transformer với cùng lr (mỗi mô hình 15 phút).
- ttt_mal mất 6 giờ; có thể giữ bản lr 1e-3 và ghi rõ là lệch.
- Nên chạy thử mal khoảng 100 bước trước (khoảng 1 giờ) để chắc lr mới không phân kỳ.

Quota ước tính đã dùng trong tuần (tính tới 20:00 ngày 08/12):
- tk1 khoảng 28,5 giờ: **gần hết**.
- tk2 khoảng 8 giờ.
- tk3 khoảng 15 giờ.

**Quyết định của người dùng (08/12 20:15): "Thử nhanh rồi chạy lại".** Chạy lại Bước 4 với **`--lr 3e-4 --warmup_frac 0.1`** cho mal, swa, transformer. ttt_mal giữ bản lr 1e-3 và ghi là lệch.
- Notebook: `build_b4_lr()` tạo `roadmap/kaggle/b4_lr_{mal_probe,swa,transformer,mal_resume}.ipynb`. Đã mô phỏng bản probe trên máy, đạt.
- 20:15 đẩy:
  - `thanh70kg/b4-lr-mal-probe`: mal, cấu hình đầy đủ (15M token) nhưng `--max_minutes 70` (khoảng 100 bước), val mỗi 50 bước. Lưu `run_mal/ckpt.pt`.
  - `nguynphanthnhanswd6/b4-lr-swa` và `nguynphanthnhanswd6/b4-lr-transformer`: đủ 15M token.
- **Bước tiếp theo:** khi probe xong, xem loss.
  - Tiêu chí: không có cú vọt lên như lần trước, và val loss ở bước 100 phải thấp hơn rõ 7,6. Để so, swa lr 1e-3 ở bước 100 có train loss khoảng 6.
  - Nếu ổn: đẩy `b4_lr_mal_resume` trên **tk3**, với `"kernel_sources": ["thanh70kg/b4-lr-mal-probe"]`. Ô "Tìm dữ liệu và checkpoint" tự tìm `run_mal/ckpt.pt` dưới `/kaggle/input`, rồi `--resume` chạy tiếp tới bước 915 (khoảng 9 giờ).
  - Nếu vẫn phân kỳ: hạ lr nữa (1e-4), hoặc xem lại `inner_lr_cap` / `init_decay_bias` của bộ nhớ.
- **Sự cố máy lặp lại:** `python.exe` trong venv `Temp\tv` lại biến mất khoảng 20:10; đã sửa bằng `venv --upgrade` như trên. Có thể do dọn Temp hoặc antivirus. Nếu lặp lại nhiều, nên chuyển venv ra khỏi Temp.
- Lệnh `rm -rf $d` trong script đẩy kernel bị kiểm tra an toàn của Claude Code chặn. Script đẩy giờ chỉ dùng `mkdir -p` và ghi đè file.

**Sự cố máy:** khoảng 10:50 file `python.exe` trong venv `Temp\tv` biến mất, các gói vẫn còn. Sửa bằng
`C:\Users\ADMIN\AppData\Local\Programs\Python\Python314\python.exe -m venv --upgrade C:\Users\ADMIN\AppData\Local\Temp\tv` (giữ nguyên gói đã cài).

Khi cả 5 xong:
1. Tải output của từng kernel về `result/roadmap/b3/`.
2. Gộp: `python -m roadmap.b3_ablation.ablation --merge result/roadmap/b3/ablation_k*_*.json --out result/roadmap/b3/ablation_merged.json`.
3. Kiểm tra `train_info`: mọi biến thể phải đi đủ 1.500 bước. Nếu một biến thể Titans chạm `--max_minutes 200` trước khi xong thì ghi rõ là không công bằng.

**08/12 khoảng 07:20–07:45: Bước 4, chuẩn bị dữ liệu và notebook.**
- Dữ liệu (chạy trên máy, khoảng 2 phút, cần `pip install datasets` trong venv):
  `prepare_data --source wiki_vi --mix_en_frac 0.2 --max_tokens 40000000 --val_frac 0.02 --out roadmap/b4_pretrain/out/data_wiki_vi_en`.
  - `--val_frac 0.02` (mặc định 0,005) để có đủ tài liệu dài cho Bước 4c.
  - Kết quả (`result/roadmap/b4/data_meta.json`, log `prepare_data.log`): 19.968 tài liệu, **40,0M token train**, 786K token val,
    **chỉ 45 tài liệu val dài ≥ 4.096 token** (469K token). Bước 4c ở 8K–16K có thể phải lấy từ val nối liền; `eval_ppl_length` tự ghi rõ việc này.
  - Tokenizer BPE 16K, khoảng 3,8 ký tự mỗi token; đã giải mã thử, ra văn bản tiếng Việt đúng.
  - Dữ liệu nằm ở `roadmap/b4_pretrain/out/` (không commit).
- Dataset Kaggle riêng tư **`titans-b4-wiki-vi-en`** đã tạo ở **cả 3 tài khoản** (dataset riêng tư chỉ tài khoản chủ dùng được).
  - Lỗi gặp: `kaggle datasets create -p <đường dẫn tuyệt đối>` hỏng trên Windows (tên file cache chứa đường dẫn).
  - Cách sửa: `cd` vào thư mục rồi `-p .`. Thư mục: `C:\Users\ADMIN\AppData\Local\Temp\kk\ds_<user>\`.
- Notebook: `build_b4()` tạo `roadmap/kaggle/b4_pretrain_{mal,ttt_mal,swa}.ipynb`.
  - Thứ tự: `prepare_data --smoke`, rồi `pretrain --smoke`, rồi ô tìm dataset dưới `/kaggle/input` (symlink vào `/tmp/data`).
  - Sau đó chạy `pretrain --data /tmp/data --model <m> --mem_batch 64 --tokens 15000000 --batch_tokens 16384 --max_minutes 690 --out /kaggle/working/run_<m>`.
  - Đã mô phỏng bản mal trên máy: smoke đạt, `clip_calls.soft = 0`.
- `build_generic` có thêm tham số `pre` (một ô chạy trước các lệnh). Ô kiểm tra `clip_calls` giờ quét cả thư mục con và chỉ đọc file JSON có khoá `clip_calls`.
- **Chưa đẩy được:** đẩy lúc 07:45 thì cả 3 tài khoản báo `Maximum batch GPU session count of 2 reached`; kernel đang chờ trong hàng đợi cũng tính vào giới hạn này.
  - Thư mục kernel đã sẵn: `C:\Users\ADMIN\AppData\Local\Temp\kk\b4-pretrain-{mal,ttt-mal,swa}\`. `kernel-metadata.json` trỏ dataset của tk1 (mal) và tk2 (ttt_mal, swa).
  - Đổi tài khoản thì sửa `id` và `dataset_sources` sang user đó.
  - Kế hoạch: tài khoản nào trống một suất GPU trước thì đẩy mal trước (chạy khoảng 11 giờ), rồi ttt_mal, rồi swa.

**Kết quả Bước 3b (MAD, đối chiếu Bảng 10; d128, 2 lớp, window 32, 3.000 bước, 3 seed; độ chính xác %, CI bootstrap rất hẹp, khoảng ±0,1–1):**

| Tác vụ | lmm (Titans) | ttt_lmm | transformer | swa |
|---|---|---|---|---|
| compression | 22,5 | 30,6 | 32,6 | 32,6 |
| in_context_recall | 97,4 | **100,0** | 67,2 | 97,2 |
| noisy_recall | 97,9 | **100,0** | 32,4 | 71,8 |
| fuzzy_recall | 96,4 | 86,2 | **99,7** | 86,8 |
| selective_copy | 92,2 | **99,3** | 93,2 | 24,6 |
| memorization | 100 | 100 | 100 | 100 |

Nhận xét:
- Titans (lmm) vượt swa ở noisy_recall, fuzzy_recall, selective_copy. Nhưng **TTT-Linear bằng hoặc hơn Titans ở 4/6 tác vụ**, và Titans kém nhất ở compression. Thứ hạng này không khớp ý chính của Bảng 10 (Titans dẫn đầu).
- **Đáng ngờ:** transformer (attention đầy đủ) chỉ đạt 67% in_context_recall và 32% noisy_recall, thấp hơn cả swa. Log cho thấy loss của transformer ở in_context_recall (seed 0) đứng ở khoảng 2,0 tới bước 900, rồi mới giảm dần, đến bước 2.400 còn 0,98 và vẫn đang giảm: **transformer chưa train đủ**, không phải do bộ nhớ yếu. Nếu cần so công bằng thì chạy lại transformer với nhiều bước hơn, hoặc ghi rõ hạn chế này trong báo cáo.
- memorization: mọi mô hình 100%, nên tác vụ này không phân biệt được mô hình.
- Bộ sinh dữ liệu tự cài, chưa đối chiếu mad-lab, nên chỉ so thứ hạng.

**08/12 07:58: đẩy `hoaiphan1978/b4-pretrain-mal`** vào suất GPU b3b vừa trả (QUEUED lúc đẩy). ttt_mal và swa (tk2) vẫn chờ suất trống.

Khi một bước chạy xong:
1. Tải output bằng `kaggle kernels output <user>/<slug> -p <thư mục>`.
2. Chép file `.json`, `.png`, `.log` vào `result/roadmap/<bước>/` (file `.pt` cũng đặt ở đó được, vì đã bị `.gitignore` loại).
3. Kiểm tra `clip_calls`.
4. Ghi một dòng vào bảng trên, kèm kết quả chính.

## 7. Việc còn lại theo `RUN_PLAN.md`

1. **Bước 7:** chẩn đoán theo mục 4 trước khi tốn thêm giờ GPU.
2. **Đợt 1:**
   - Bước 1 (throughput, khoảng 1 giờ GPU).
   - Bước 3b (MAD, khoảng 2–3 giờ).
   - Chạy thử Bước 4 (200–500 bước để đo token/giây trên T4).
   - Thử `load_dataset("RMT-team/babilong-train-5k-samples", "4k", split="qa1")` cho Bước 6.
   - Bước 2 chạy được trên CPU.
   - Các bước này chưa có notebook Kaggle: mở rộng `build_notebooks.py` theo mẫu của b7. Bước 2 cần thêm `notebooks/src/capacity_fair.py`; Bước 4–6 cần thêm `tokenizers` và `datasets`.
3. **Đợt 2:** Bước 3 ablation, 3 kernel song song (`--part p1/p2/p3`), rồi `--merge`.
4. **Đợt 3:**
   - `prepare_data.py --source wiki_vi --mix_en_frac 0.2`.
   - Pretrain `mal`, `ttt_mal`, `swa` (dùng `--resume` qua nhiều phiên 12 giờ).
   - Sau đó Bước 4c, 5, 6.

Ngân sách: khoảng 30 giờ GPU mỗi tuần cho mỗi tài khoản Kaggle, mỗi phiên tối đa 12 giờ.
