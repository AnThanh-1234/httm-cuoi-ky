# Titans: Learning to Memorize at Test Time — kiểm chứng ở quy mô nhỏ

| | |
|---|---|
| **Tên học phần** | `<điền tên học phần>` |
| **Lớp học phần** | `<điền mã lớp HP>` |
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
| **TN1** | Benchmark tổng hợp MAD: Titans LMM, MAL so với Transformer, SWA, TTT-LMM | Bảng 10 | Kaggle T4 | [roadmap/b3b_mad/](roadmap/b3b_mad/), notebook `roadmap/kaggle/paper_table10_*.ipynb` | [results/tn1_mad/](results/tn1_mad/) |
| **TN3** | Ablation trên mô hình ngôn ngữ: MAG, MAL, MAC và LMM | Bảng 4 | Kaggle T4 | [roadmap/b3_ablation/ablation_lm.py](roadmap/b3_ablation/ablation_lm.py), notebook `roadmap/kaggle/b3_ablation_lm_v3_p*.ipynb` | [results/tn3_ablation/](results/tn3_ablation/) |
| **TN5** | Pretrain mô hình ngôn ngữ trên FineWeb-Edu, PPL theo độ dài 1K–16K và 9 tác vụ suy luận zero-shot; đối chứng Transformer++, Mamba-2, DeltaNet, Gated DeltaNet | Bảng 1 | Modal H100 | [roadmap/modal_app.py](roadmap/modal_app.py), [roadmap/b4_pretrain/](roadmap/b4_pretrain/), [roadmap/paper_eval/lm_harness.py](roadmap/paper_eval/lm_harness.py) | [results/tn5_pretrain/](results/tn5_pretrain/) |

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| [roadmap/common/](roadmap/common/) | Mô hình dùng chung: bộ nhớ Titans song song theo chunk (`fast_memory.py`), MAC/MAG/MAL/LMM, Mamba-2, DeltaNet (`recurrent.py`) |
| [roadmap/kaggle/](roadmap/kaggle/) | Notebook Kaggle của TN1, TN3 và script tạo chúng (`build_notebooks.py`) |
| [roadmap/tests/](roadmap/tests/) | Test (`pytest roadmap/tests`) |
| [roadmap/ve_ket_qua.py](roadmap/ve_ket_qua.py) | Vẽ đồ thị và bảng số của 3 thí nghiệm |
| [results/](results/) | Kết quả gốc (JSON, log) của từng thí nghiệm, đồ thị trong `results/charts/` |
| [web/](web/) | Web Demo kiểm chứng hành vi bộ nhớ |

## Chạy

```bash
pip install torch numpy matplotlib pytest titans-pytorch==0.6.0
pytest roadmap/tests                       # kiểm tra code
python -m roadmap.ve_ket_qua               # vẽ lại đồ thị và results/KET_QUA.md từ results/tn*/

python roadmap/kaggle/build_notebooks.py   # tạo lại notebook TN1, TN3 rồi tải lên Kaggle (GPU T4, bật Internet)
```

TN5 chạy trên Modal (cần `pip install modal` rồi `modal setup`), preset `tiny`; chi tiết ở đầu file `roadmap/modal_app.py`:

```bash
modal run --detach roadmap/modal_app.py --stage probe --preset tiny --models transformer,lmm,mag,mamba2,deltanet,gated_deltanet
modal run --detach roadmap/modal_app.py --stage train --preset tiny --tokens 100000000 --models transformer,lmm,mag,mamba2,deltanet,gated_deltanet
modal run --detach roadmap/modal_app.py --stage eval  --preset tiny --models transformer,lmm,mag,mamba2,deltanet,gated_deltanet
```

TN3 cần dataset Kaggle `titans-b4-wiki-vi-en`, tạo bằng
`python -m roadmap.b4_pretrain.prepare_data --source wiki_vi --mix_en_frac 0.2 --out data/wiki_vi_en`.

Bản đầy đủ trước khi rút gọn còn ở nhánh `backup/main-truoc-gon-3tn`, gồm các thí nghiệm khác, báo cáo và tài liệu.
