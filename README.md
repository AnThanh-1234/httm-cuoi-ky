# Titans: Learning to Memorize at Test Time — kiểm chứng ở quy mô nhỏ

| | |
|---|---|
| **Tên học phần** | Các Hệ Thống Thông Minh |
| **Lớp học phần** | 22Nh10 |
| **Đề tài (bài báo)** | *Titans: Learning to Memorize at Test Time*, Ali Behrouz, Peilin Zhong, Vahab Mirrokni (Google Research), NeurIPS 2025 — [bản PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf) |
| **Đơn vị** | Khoa Công nghệ thông tin, Trường Đại học Bách khoa – Đại học Đà Nẵng |

## Thành viên nhóm

| STT | Họ và tên | MSSV | GitHub |
|---|---|---|---|
| 1 | Trần Văn Tùng | 102220133 | [@tvtung2902](https://github.com/tvtung2902) |
| 2 | Nguyễn Phan Thành An | 102220093 | [@AnThanh-1234](https://github.com/AnThanh-1234), [@An-Thanh](https://github.com/An-Thanh) |
| 3 | Nguyễn Phan Thanh | 102220126 | [@WinG-282k4](https://github.com/WinG-282k4) |

Theo dõi đóng góp code: [Contributors](https://github.com/AnThanh-1234/httm-cuoi-ky/graphs/contributors) ·
[Lịch sử commit](https://github.com/AnThanh-1234/httm-cuoi-ky/commits/main).

## Ba thí nghiệm

Số liệu và đồ thị đầy đủ: [results/KET_QUA.md](results/KET_QUA.md).

| | Thí nghiệm | Đối chiếu paper | Chạy trên | Code | Kết quả |
|---|---|---|---|---|---|
| **TN1** | Benchmark tổng hợp MAD: Titans LMM, MAL so với Transformer, SWA, TTT-LMM | Bảng 10 | Kaggle T4 | [roadmap/tn1_mad/](roadmap/tn1_mad/), notebook `roadmap/kaggle/paper_table10_*.ipynb` | [results/tn1_mad/](results/tn1_mad/) |
| **TN2** | Ablation trên mô hình ngôn ngữ: MAG, MAL, MAC và LMM | Bảng 4 | Kaggle T4 | [roadmap/tn2_ablation/ablation_lm.py](roadmap/tn2_ablation/ablation_lm.py), notebook `roadmap/kaggle/b3_ablation_lm_v3_p*.ipynb` | [results/tn2_ablation/](results/tn2_ablation/) |
| **TN3** | Pretrain mô hình ngôn ngữ trên FineWeb-Edu, PPL theo độ dài 1K–16K và 9 tác vụ suy luận zero-shot; đối chứng Transformer++, Mamba-2, DeltaNet, Gated DeltaNet | Bảng 1 | Modal H100 | [roadmap/modal_app.py](roadmap/modal_app.py), [roadmap/tn3_pretrain/](roadmap/tn3_pretrain/), [roadmap/paper_eval/lm_harness.py](roadmap/paper_eval/lm_harness.py) | [results/tn3_pretrain/](results/tn3_pretrain/) |

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| [roadmap/common/](roadmap/common/) | Mô hình dùng chung: bộ nhớ Titans song song theo chunk (`fast_memory.py`), MAC/MAG/MAL/LMM, Mamba-2, DeltaNet (`recurrent.py`) |
| [roadmap/kaggle/](roadmap/kaggle/) | Notebook Kaggle của TN1, TN2 và script tạo chúng (`build_notebooks.py`) |
| [roadmap/tests/](roadmap/tests/) | Test (`pytest roadmap/tests`) |
| [roadmap/ve_ket_qua.py](roadmap/ve_ket_qua.py) | Vẽ đồ thị và bảng số của 3 thí nghiệm |
| [results/](results/) | Kết quả gốc (JSON, log) của từng thí nghiệm, đồ thị trong `results/charts/` |
| [web/](web/) | Web Demo kiểm chứng hành vi bộ nhớ |

## Dataset

Repo không chứa file dữ liệu (dung lượng lớn); mọi tập đều tải hoặc sinh lại được bằng code trong repo.

| | Dữ liệu | Nguồn | Cách có dữ liệu |
|---|---|---|---|
| **TN1** | 6 tác vụ tổng hợp MAD (Compression, ICR, Noisy ICR, Fuzzy ICR, Selective Copy, Memorization), mức baseline: train 12.800 mẫu (Memorization 256), val 1.280, test 1.280 | Code chính thức [mad-lab](https://github.com/athms/mad-lab), commit `0f49a45` | Sinh tự động khi chạy, chỉ cần clone mad-lab (xem [roadmap/tn1_mad/madlab_suite.py](roadmap/tn1_mad/madlab_suite.py)) |
| **TN2** | Wikipedia tiếng Việt + 20% FineWeb-Edu tiếng Anh: 40M token train, tokenizer BPE 16K | HF [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.vi`), [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`) | Lệnh tạo ở mục *Hướng dẫn sử dụng*; nhóm tải kết quả lên Kaggle thành dataset riêng tư `titans-b4-wiki-vi-en` |
| **TN3** | FineWeb-Edu `sample-10BT`, tokenizer Llama 2 32K, 100M token train; đánh giá zero-shot bằng lm-evaluation-harness (WikiText, LAMBADA, PIQA, HellaSwag, WinoGrande, ARC-e, ARC-c, SIQA, BoolQ) | HF `HuggingFaceFW/fineweb-edu`, [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | `modal_app.py` tự tải và token hóa vào Modal Volume ở bước train |

Ở cả 3 thí nghiệm, tập val dùng để chọn checkpoint và siêu tham số, tập test chỉ dùng để báo cáo. TN2 và TN3 tách train / val / test theo hash tài liệu.

## Hướng dẫn sử dụng

Cần Python 3.10+. GPU không bắt buộc cho test và vẽ đồ thị.

```bash
git clone https://github.com/AnThanh-1234/httm-cuoi-ky.git && cd httm-cuoi-ky
pip install torch numpy matplotlib pytest titans-pytorch==0.6.0 datasets tokenizers
pytest roadmap/tests                       # kiểm tra code (test cần GPU tự bỏ qua)
python -m roadmap.ve_ket_qua               # vẽ lại results/charts/*.png và results/KET_QUA.md từ results/tn*/
```

**TN1** (Kaggle T4, hoặc máy có GPU):

```bash
git clone https://github.com/athms/mad-lab && export MADLAB_DIR=mad-lab
python -m roadmap.tn1_mad.run_madlab --smoke                                  # chạy thử vài giây
python -m roadmap.tn1_mad.run_madlab --models lmm transformer --epochs 200    # chạy thật
```

**TN2** (Kaggle T4): tạo dữ liệu, rồi train và đánh giá 4 biến thể.

```bash
python -m roadmap.tn3_pretrain.prepare_data --source wiki_vi --mix_en_frac 0.2 --max_tokens 40000000 \
    --val_frac 0.02 --out data/wiki_vi_en
python -m roadmap.tn2_ablation.ablation_lm --smoke --variants mag mal        # chạy thử trên CPU
```

Trên Kaggle: `python roadmap/kaggle/build_notebooks.py` tạo lại notebook TN1, TN2 trong [roadmap/kaggle/](roadmap/kaggle/).
Tải notebook lên Kaggle, chọn GPU T4, bật Internet; notebook TN2 cần gắn dataset `titans-b4-wiki-vi-en` (tạo từ thư mục
`data/wiki_vi_en` ở trên). Mỗi notebook ghi file JSON và log vào Output; tải về `results/tn1_mad/` hoặc `results/tn2_ablation/`.

**TN3** chạy trên Modal (cần `pip install modal` rồi `modal setup`), preset `tiny`; chi tiết ở đầu file `roadmap/modal_app.py`:

```bash
modal run --detach roadmap/modal_app.py --stage probe --preset tiny --models transformer,lmm,mag,mamba2,deltanet,gated_deltanet
modal run --detach roadmap/modal_app.py --stage train --preset tiny --tokens 100000000 --models transformer,lmm,mag,mamba2,deltanet,gated_deltanet
modal run --detach roadmap/modal_app.py --stage eval  --preset tiny --models transformer,lmm,mag,mamba2,deltanet,gated_deltanet
```

Tải kết quả về máy: `modal volume get titans-paper results <thư mục>`, rồi chép JSON vào `results/tn3_pretrain/`.

**Web Demo**: hướng dẫn cài đặt và chạy ở [web/README.md](web/README.md) (chạy thử không cần mô hình: `cd web && MOCK=1 make dev`).

