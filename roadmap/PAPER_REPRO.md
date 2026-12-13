# Tái hiện thực nghiệm paper Titans: dữ liệu của paper, bộ nhớ nhanh, Modal + Kaggle

*Viết ngày 11/12/2026. Số hình, số bảng theo bản PDF NeurIPS (`5479_Titans_Learning_to_Memori.pdf`). Phần này thay các bản
chạy trước (Wikipedia tiếng Việt, BPE 16K, titans-pytorch) bằng dữ liệu và giao thức của paper. Code chưa chạy trên GPU thật;
mới kiểm tra trên CPU ở cấu hình tí hon (xem mục 5).*

## 1. Thay đổi code

| File | Thay đổi | Vì sao |
|---|---|---|
| `common/fast_memory.py` (mới) | Bộ nhớ Titans theo dạng song song theo chunk (mục 3.2, Hình 1): gradient tại trọng số đầu chunk, hệ số momentum/decay của cả chunk tính một lần trong log, gradient MLP tính tay dưới dạng tích ngoài nên tổng của chunk là một phép nhân ma trận; cắt norm cứng từng token; checkpoint từng lớp | titans-pytorch hết VRAM ở d384 trên T4 và chỉ khoảng 400 tok/s ở MAC 28M; Google không công bố code chính thức |
| `tests/test_fast_memory.py` (mới) | So với cài đặt ngây thơ (autograd từng token, đệ quy S/M từng token) ở float64: 5 cấu hình (độ sâu 1–3, có/không momentum, decay, cắt norm, độ dài lẻ) khớp tới 1e-8; kiểm tra nhân quả và backward | Bảo đảm bản nhanh đúng công thức (13)–(14) của paper |
| `common/memory.py` | `MemCfg.impl = "lib" \| "fast"`; `MemoryMixer` dùng `FastNeuralMemory` khi `impl="fast"` | Mặc định vẫn `lib`, kết quả cũ không đổi |
| `b4_pretrain/prepare_data.py` | `--hf_tokenizer llama2`: tokenizer Llama 2 32K (bản sao công khai `NousResearch/Llama-2-7b-hf`, cùng tokenizer.json với bản gốc bị khoá) | Đúng mục 4.1 |
| `b4_pretrain/pretrain.py` | `--mem_impl`, `--mem_depth`, `--micro_bsz` | Chạy cỡ 170M, chuỗi 4K trên H100 |
| `b1_throughput/throughput_bench.py`, `b3_ablation/ablation_lm.py` | `--mem_impl`; throughput thêm `--amp bf16`, `--vocab`, `--n_persist` | Hình 8/10 đo ở cấu hình như paper |
| `paper_eval/lm_harness.py` (mới) | Nối mô hình của dự án vào lm-evaluation-harness, 9 tác vụ, đủ 10 cột của Bảng 1 | Đúng bộ đánh giá paper dùng (E.2) |
| `paper_eval/ruler_sniah.py` (mới) | RULER S-NIAH PK/N/W zero-shot ở 2K–16K, essay Paul Graham, chấm greedy-EM bằng một lượt forward | Bảng 2 |
| `b3b_mad/madlab_suite.py`, `run_madlab.py` (mới) | Dữ liệu sinh bằng code mad-lab chính thức, tập train cố định, quét lr × wd lấy kết quả tốt nhất | Bảng 10 (bản cũ dùng bộ sinh tự viết) |
| `modal_app.py` (mới) | App Modal: `prep`, `probe`, `train`, `eval`, `throughput`; tự chia số token theo ngân sách USD | Phần nặng chạy trên H100 |
| `kaggle/build_notebooks.py` | Thêm `fast_memory.py` vào mọi notebook; 9 notebook `paper_*` | Phần nhẹ chạy trên T4 |

## 2. Dữ liệu: paper và thực nghiệm

| Thực nghiệm | Dữ liệu paper | Dữ liệu ở đây | Giống? | Lý do khác và giải pháp |
|---|---|---|---|---|
| Bảng 1 (LM và suy luận) | FineWeb-Edu, tokenizer Llama 2 32K, train 4K token | FineWeb-Edu `sample-10BT`, tokenizer Llama 2 32K, train 4K | **Có** | — |
| | 15B token, 170M–1,3B tham số, batch 0,5M | Cỡ 170M (Bảng 5), khoảng 10^8 token, batch 64K | Không | Ngân sách 30 USD ≈ 7 giờ H100; paper cần hàng nghìn giờ GPU. Tự chia token theo tốc độ đo được (`--stage probe`); lr 3e-3 (Bảng 5) × √(64K/512K) ≈ 1e-3 |
| | Đánh giá Wiki, LMB, PIQA, Hella, Wino, ARC-e/c, SIQA, BoolQ | lm-eval với đúng 9 tác vụ đó, zero-shot | **Có** | — |
| | Đối chứng Bảng 1 | Transformer++, LMM, MAC, MAG, MAL, TTT-Linear, Mamba-2, DeltaNet, Gated DeltaNet | Một phần | Chọn từng đối chứng bằng `--models`. Tốc độ phụ thuộc GPU và cấu hình, cần đo trước bằng `probe`. |
| Bảng 2 (S-NIAH) | RULER `niah_single_1/2/3`, essay Paul Graham | Cùng 3 tác vụ, mẫu câu RULER, essay Paul Graham (repo NIAH gốc) | **Có** | Chấm greedy-EM bằng teacher forcing, chặt hơn RULER một chút (RULER chấp nhận đáp án ở bất kỳ đâu trong đầu ra) |
| Bảng 3 (RULER đầy đủ) | RULER, các mô hình hybrid lớn | Không làm | — | Cần mô hình lớn đã pretrain dài |
| Bảng 4 (ablation) | Không ghi rõ dữ liệu (có lẽ như Bảng 1); 3 cột PPL / suy luận / BABILong | FineWeb-Edu và Llama 2, cỡ d256, 30M token, chỉ cột PPL (Kaggle) | Một phần | Cỡ T4 không đủ để cột suy luận và BABILong khác mức ngẫu nhiên |
| Hình 3/7 (độ sâu → PPL) | Một phần The Pile | `monology/pile-uncopyrighted` và Llama 2 | Gần | The Pile gốc bị gỡ vì bản quyền (Books3…); bản không bản quyền là bản gần nhất còn công khai. Không có Mamba vì kernel mamba-ssm không chạy trên T4 |
| Hình 8, 10 (tốc độ) | Đo tốc độ | Token ngẫu nhiên, cấu hình 170M, H100, bf16 | **Có** | Paper dùng kernel tối ưu; ở đây PyTorch thuần, chỉ so xu hướng |
| Hình 9 (BABILong) | `RMT-team/babilong`, fine-tune MAC | Đúng bộ đó, fine-tune checkpoint MAC 170M từ Modal | **Có** | Chỉ có thiết lập fine-tune; thiết lập few-shot cần mô hình lớn (GPT-4, Llama 3.1…) |
| Bảng 10 (MAD) | Benchmark MAD | Code mad-lab chính thức (commit 0f49a45) | **Có** | Chỉ mức "baseline", 50 epoch thay vì 200, lr {5e-4, 1e-3} cho vừa giờ GPU Kaggle; `--levels all --epochs 200` để chạy đủ |
| Bảng 7 (chuỗi thời gian) | ETT, ECL, Traffic, Weather | Không làm | — | Cần khung Simba; ngoài phạm vi bộ nhớ ngôn ngữ |
| Bảng 8 (DNA) | GenomicsBenchmarks, mô hình pretrain trên bộ gen người | Không làm | — | Cần pretrain trên hg38, vượt ngân sách |
| Bảng 9 (nhớ trong ngữ cảnh) | SWDE, NQ, DROP, FDA, SQuAD, TQA | Không làm | — | Cần mô hình lớn; có thể chạy với checkpoint Bảng 1 nếu thêm các tác vụ này vào lm-eval |

## 3. Chia dữ liệu train / val / test

Nguyên tắc: **train** để học, **val** để chọn (checkpoint, epoch, siêu tham số), **test** chỉ để báo cáo và không được dùng
để chọn bất cứ thứ gì.

| Thực nghiệm | Train | Val (chọn) | Test (báo cáo) |
|---|---|---|---|
| Bảng 1, Hình 3/7, Bảng 4 (LM) | `train.bin` | `val.bin`: `pretrain.py` lưu `ckpt_best.pt` theo val loss; `ablation_lm.py` đo val 10 lần, nạp lại trạng thái tốt nhất | `test.bin` / `long_test.bin` (PPL); lm-eval trên split đánh giá chuẩn của từng bộ (WikiText test; PIQA, HellaSwag, SIQA, BoolQ… dùng validation vì test không công khai nhãn, như mọi paper được trích) |
| | Ba tập chia theo hash md5 của 200 ký tự đầu tài liệu: ổn định, không trùng nhau (có test `tests/test_splits.py`) | | |
| Bảng 2 (RULER) | Không train (zero-shot) | Không chọn gì | Mẫu test sinh mới, 100 mẫu mỗi (tác vụ, độ dài) |
| Bảng 10 (MAD) | Tập train cố định của mad-lab | Tập val 1.280 mẫu (sinh như test, seed khác): chọn epoch và (lr, wd) | Tập test 1.280 mẫu của mad-lab (bản cũ chọn lr theo test; đã sửa) |
| Hình 9 (BABILong) | `babilong-train-5k-samples`, 2.000 mẫu mỗi ô | 50 mẫu mỗi ô tách từ bộ train | Bộ test chính thức `RMT-team/babilong` |

Dữ liệu cũ (Wikipedia tiếng Việt, không có `test.bin`): các notebook cũ được gắn `--split val` / `--eval_split val` để vẫn tái
lập được kết quả cũ; ghi rõ là số trên val.

## 4. Bài khó dễ ra 0%: tăng dữ liệu

| Bài | Vì sao dễ ra 0 | Đã tăng | Nếu vẫn 0 |
|---|---|---|---|
| Bảng 2 (RULER S-NIAH zero-shot) | Mô hình chỉ học truy xuất từ dữ liệu pretrain; ít token thì không học được (Bước 5 cũ: 15M token → 0%) | `prep` token hoá sẵn 1,5B token; số mẫu test 50 → 100 | Tăng `--tokens` của `train` (cần thêm ngân sách Modal, mục 5) |
| Hình 9 (BABILong) | Fine-tune ít mẫu | `n_train` 1.000 → 2.000 mỗi ô, 3.000 bước | Tăng `--n_train` (tối đa 5.000 mỗi ô) |
| Bảng 10 (MAD) | Ít epoch | 50 epoch, chọn epoch theo val | `--epochs 200` (đúng mad-lab) |

## 5. Nền tảng và chi phí

| Nơi chạy | Phần | Ước tính |
|---|---|---|
| Modal (H100) | Bảng 1, Bảng 2, Hình 8, 10 (cỡ 170M) | `prep` khoảng 1 USD (CPU); `probe` dưới 1 USD; `train` theo `--budget-usd` (mặc định 20); `eval` khoảng 3–5 USD; `throughput` khoảng 1 USD |
| Kaggle (T4, miễn phí) | `paper_table4_p1/p2`, `paper_fig3_depth`, `paper_table10_*` (5 notebook), `paper_fig9_babilong` (cần checkpoint Modal) | 2–10 giờ mỗi notebook, 2 notebook song song mỗi tài khoản |

Giá H100 trong `modal_app.py` (3,95 USD/giờ) là ước tính; kiểm tra lại trên trang giá của Modal trước khi chạy.

## 6. Cách chạy

```bash
pip install modal && modal setup                     # một lần, đăng nhập bằng trình duyệt
modal run roadmap/modal_app.py --stage prep
modal run roadmap/modal_app.py --stage probe         # in tok/s từng mô hình; kiểm tra trước khi tiêu phần lớn ngân sách
modal run --detach roadmap/modal_app.py --stage train --budget-usd 20
modal run --detach roadmap/modal_app.py --stage eval
modal run roadmap/modal_app.py --stage throughput
modal volume get titans-paper results result/paper_repro
python roadmap/kaggle/build_notebooks.py             # tạo lại notebook Kaggle
```

Để đặt số bước pretrain trực tiếp, sau khi có kết quả `probe` chạy `modal run --detach roadmap/modal_app.py --stage train --steps 100`.
`--steps` đặt tổng số bước cho từng mô hình, tính cả các bước trong checkpoint khi resume.
Mỗi bước của preset `paper` dùng 524.288 token. Có thể dùng `--steps` với `--stage all` để chạy cả pipeline.

Preset `small` dùng 5 block, chiều 384, 8 head, chuỗi 4.096 token và batch 65.536 token.
Mặc định chạy 458 bước mỗi mô hình (30.015.488 token được xử lý) khi bỏ qua các cờ `--steps`, `--tokens` và `--budget-usd`.
Learning rate mặc định là 3e-4 với warmup 10%. Stage `train` tự tạo tập train đúng 30.000.000 token ở
`data/fineweb_llama2/small/`. Nếu dữ liệu FineWeb-Edu đã có trên volume, bước này lấy 30M token đầu của
split train và dùng lại tokenizer cùng các split val/test đã tách. Vòng lặp train lấy mẫu các đoạn từ tập 30M này.

```powershell
modal run --detach roadmap/modal_app.py --stage probe --preset small
# Đợi probe hoàn tất
modal run --detach roadmap/modal_app.py --stage train --preset small --steps 458
# Đợi train hoàn tất
modal run --detach roadmap/modal_app.py --stage eval --preset small
modal run --detach roadmap/modal_app.py --stage throughput --preset small
modal volume get titans-paper results/small result/paper_repro_small
```

Checkpoint của tập train 30M nằm ở `runs/small/fineweb_30m/<model>/`. Kết quả eval nằm ở
`results/small/fineweb_30m/`, còn probe và throughput nằm ngay trong `results/small/`.
Nếu dùng checkpoint nhỏ cho Figure 9, lấy `mac_lm/ckpt_best.pt` và `mal/ckpt_best.pt` từ
`runs/small/fineweb_30m/` cùng `tokenizer.json` từ `data/fineweb_llama2/small/`. Trong dataset Kaggle, giữ các
đường dẫn `mac_lm/ckpt_best.pt`, `mal/ckpt_best.pt` và `tokenizer.json` mà notebook đang đọc.

Preset `tiny` dùng 6 block, chiều 128, 4 head, chuỗi 4.096 token, batch 65.536 token và tập train FineWeb-Edu 100M token.
Mặc định mỗi mô hình chạy 1.525 step, xử lý 99.942.400 token. Chạy probe với `--preset tiny` trước khi train.
Dữ liệu nằm ở `data/fineweb_llama2/tiny/`, checkpoint ở `runs/tiny/fineweb_100m/<model>/` và kết quả eval ở
`results/tiny/fineweb_100m/`. Các lệnh trong `run.txt` ở thư mục cha đặt `--steps 3050`, tương ứng
199.884.800 token lấy mẫu trên tập train 100M.

### Đối chứng Bảng 1 trên Modal

| Tên trong CLI | Tham số với preset tiny | Cấu trúc |
|---|---:|---|
| `mamba2` | 9.602.320 | 12 khối SSD, 4 head, state 64, expand 2, một nhóm B/C |
| `deltanet` | 9.391.936 | 6 khối DeltaNet + SwiGLU, chiều Q/K/V mỗi head là 32 |
| `gated_deltanet` | 9.791.536 | 6 khối Gated DeltaNet + SwiGLU, chiều Q/K là 32, chiều V là 64 mỗi head |

Đây là các cấu hình thu nhỏ, cùng tokenizer Llama 2 32K, không dùng token persistent của Titans.
Mỗi cặp khối Mamba-2 thay cho một khối attention + MLP để giữ số tham số gần nhau.
`common/recurrent.py` dùng kernel Triton của [fla-core](https://pypi.org/project/fla-core/0.6.1/) trên GPU.
Phần SSD dùng `chunk_simple_gla` với Q=C, K=B, V=Δx, log hệ số quên AΔ và scale 1.
Trên H100 với Triton từ 3.4.0 đến trước 3.7.1, Mamba-2 dùng `fused_chunk_simple_gla` có kernel backward
riêng để tránh [lỗi FLA #640](https://github.com/fla-org/flash-linear-attention/issues/640).
Probe so đầu ra và gradient của phép quét với bản CPU trước khi đo tốc độ.
Hai biến thể Delta dùng `chunk_delta_rule` và `chunk_gated_delta_rule`. Bản CPU chỉ dành cho kiểm thử chuỗi ngắn.

Chạy từng lệnh, đợi lệnh trước hoàn tất. Giữ nguyên workspace Modal, GPU và preset.
Chọn model theo tốc độ đo được. Ví dụ dưới đây train và chấm riêng Mamba-2.

```powershell
modal run --detach roadmap/modal_app.py --stage probe --preset tiny --models mamba2
modal run --detach roadmap/modal_app.py --stage train --preset tiny --steps 3050 --models mamba2
modal run --detach roadmap/modal_app.py --stage table1 --preset tiny --models mamba2
```

Khi truyền `--models`, probe chỉ đo các tên đã chọn và giữ các model khác trong `results/tiny/probe_H100.json`
trên H100. Stage `train` tự kiểm tra và chuẩn bị dữ liệu nếu thiếu. Stage `table1` dùng `ckpt_best.pt` và
ghi `results/tiny/fineweb_100m/table1_<model>.json`. Dùng `--stage eval` để chấm cả PPL theo độ dài và Bảng 2.
Để đo thêm ở các độ dài 2K, 4K, 8K và 16K, dùng `--stage throughput --preset tiny --models mamba2`.
Lệnh này ghi `results/tiny/throughput_mamba2.json` riêng và không thay thế bước `probe`.

## 7. Đã kiểm tra và chưa kiểm tra

- Đã kiểm tra trên CPU:
  - `pytest roadmap/tests`: 32/32;
  - chuỗi tí hon chia train/val/test → `ckpt_best.pt` → PPL trên test → BABILong (tokenizer Llama 2) chọn theo val;
  - `smoke_all`;
  - chuỗi chạy tí hon `prepare_data --hf_tokenizer llama2` → `pretrain --mem_impl fast` (transformer, mal, mac_lm) → `ruler_sniah` → `throughput_bench --mem_impl fast --amp bf16`;
  - `lm_harness --smoke` (wikitext, piqa, arc_easy qua lm-eval 0.4.13).
- **Chưa chạy:**
  - mọi thứ trên GPU (tốc độ thật của `fast_memory` trên H100/T4, lượng VRAM ở cỡ 170M, chuỗi 4K);
  - `modal_app.py` (cần tài khoản Modal);
  - `run_madlab.py` (chỉ kiểm tra cú pháp, vì nó chạy code mad-lab tải từ GitHub);
  - notebook `paper_fig9_babilong` với checkpoint Llama 2.
- Nên chạy `--stage probe` trước: nó cho biết tok/s thật và có OOM hay không, trước khi tiêu phần lớn ngân sách.
