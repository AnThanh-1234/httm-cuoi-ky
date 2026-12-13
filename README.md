# Titans: Learning to Memorize at Test Time — kiểm chứng ở quy mô nhỏ

| | |
|---|---|
| **Tên học phần** | `<điền tên học phần>` |
| **Lớp học phần** | `<điền mã lớp HP>` |
| **Đề tài (bài báo)** | *Titans: Learning to Memorize at Test Time*, Ali Behrouz, Peilin Zhong, Vahab Mirrokni (Google Research), NeurIPS 2025 — [bản PDF](docs/5479_Titans_Learning_to_Memori.pdf) |
| **Đơn vị** | Khoa Công nghệ thông tin, Trường Đại học Bách khoa – Đại học Đà Nẵng |

## Thành viên nhóm

| STT | Họ và tên | MSSV | GitHub |
|---|---|---|---|
| 1 | Trần Văn Tùng | 102220133 | [@tvtung2902](https://github.com/tvtung2902) |
| 2 | Nguyễn Phan Thành An | 102220093 | [@AnThanh-1234](https://github.com/AnThanh-1234), [@An-Thanh](https://github.com/An-Thanh) |
| 3 | Nguyễn Phan Thanh | 102220126 | [@WinG-282k4](https://github.com/WinG-282k4) |

Theo dõi đóng góp code: [Contributors](https://github.com/AnThanh-1234/httm-cuoi-ky/graphs/contributors) ·
[Lịch sử commit](https://github.com/AnThanh-1234/httm-cuoi-ky/commits/main).

## Nội dung

Tái lập các thí nghiệm của bài báo Titans (bộ nhớ dài hạn nơ-ron LMM và ba kiến trúc lai MAC / MAG / MAL) trên 1 GPU
T4 (Kaggle), so sánh với TTT, SWA và Transformer++.

| Thư mục | Nội dung |
|---|---|
| [roadmap/](roadmap/) | Mã nguồn thí nghiệm: mô hình chung (`common/`), các bài B1–B7, notebook Kaggle (`kaggle/`), test (`tests/`) |
| [results/kaggle/](results/kaggle/) | Kết quả chạy trên Kaggle (log, JSON, biểu đồ) |
| [docs/](docs/) | Bài báo gốc, báo cáo đối chiếu, kết luận Titans vs TTT |
| [web/](web/) | Web Demo kiểm chứng hành vi bộ nhớ |
| [notebooks/](notebooks/) | Notebook thử nghiệm |

Kế hoạch và hướng dẫn chạy: [roadmap/README.md](roadmap/README.md), [roadmap/PAPER_REPRO.md](roadmap/PAPER_REPRO.md).
