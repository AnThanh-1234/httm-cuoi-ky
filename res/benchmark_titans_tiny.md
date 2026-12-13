# Kết quả benchmark Titans và các mô hình đối chứng

Sáu mô hình dùng preset `tiny`, huấn luyện trên FineWeb-Edu 100M trong 3.050 bước. Bảng 1 và Bảng 2 theo thứ tự chỉ số của paper Titans tại NeurIPS 2025. Các số liệu lấy từ lần chạy `tiny` của dự án. [Paper Titans, trang 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf#page=8)

## Bảng 1. Mô hình hóa ngôn ngữ và suy luận thường thức

| Mô hình | Wiki. PPL ↓ | LMB. PPL ↓ | LMB. acc ↑ | PIQA acc ↑ | Hella. acc_norm ↑ | Wino. acc ↑ | ARC-e acc ↑ | ARC-c acc_norm ↑ | SIQA acc ↑ | BoolQ acc ↑ | Avg. ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer++ | 2,053.59 | 1,681,236.16 | 0.00 | 52.72 | 25.20 | 52.09 | 28.28 | 23.21 | 34.03 | 37.83 | 31.67 |
| Mamba-2 | 1,635.22 | 1,253,242.23 | 0.00 | 52.67 | 24.99 | 50.51 | 27.02 | **24.66** | **34.75** | **38.93** | **31.69** |
| DeltaNet | 1,752.95 | 1,480,340.00 | 0.00 | 52.39 | **25.49** | 51.38 | 26.89 | 21.93 | 34.19 | 37.83 | 31.26 |
| Gated DeltaNet | **1,380.00** | **973,824.42** | 0.00 | 52.56 | 25.25 | 49.72 | **28.62** | 22.53 | 34.60 | 37.83 | 31.39 |
| Titans (LMM) | 2,629.78 | 1,987,838.25 | 0.00 | 52.67 | 25.22 | 51.07 | 26.98 | 23.12 | 34.34 | 37.83 | 31.40 |
| Titans (MAG) | 1,836.64 | 1,437,686.41 | 0.00 | 52.72 | 25.31 | **52.33** | 26.47 | 23.21 | 33.52 | 37.83 | 31.42 |

Các cột accuracy và Avg. tính theo phần trăm. Avg. là trung bình của tám cột accuracy. In đậm đánh dấu giá trị tốt nhất khi có một mô hình dẫn đầu.

## Bảng 2. RULER S-NIAH zero-shot

| Mô hình | PK 2K | PK 4K | PK 8K | PK 16K | N 2K | N 4K | N 8K | N 16K | W 2K | W 4K | W 8K | W 16K |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer++ | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Mamba-2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| DeltaNet | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Gated DeltaNet | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Titans (LMM) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Titans (MAG) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Đơn vị là tỷ lệ khớp chính xác (%). Mỗi biến thể S-NIAH có 100 mẫu ở từng độ dài.

## FineWeb test perplexity theo độ dài

| Mô hình | 1K ↓ | 2K ↓ | 4K ↓ | 8K ↓ | 16K ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Transformer++ | 216.50 | 209.33 | 212.02 | 226.95 | 250.01 |
| Mamba-2 | 171.59 | 159.50 | 165.07 | 167.71 | 173.14 |
| DeltaNet | 185.51 | 172.57 | 176.22 | 179.17 | 183.64 |
| Gated DeltaNet | **150.44** | **139.68** | **144.70** | **146.03** | **151.04** |
| Titans (LMM) | 264.01 | 255.50 | 259.22 | 268.63 | 273.41 |
| Titans (MAG) | 197.89 | 192.07 | 194.70 | 203.18 | 207.34 |

Perplexity tính trên toàn bộ token được chấm ở mỗi độ dài (`ppl_all`).

## Throughput huấn luyện trên H100

| Mô hình | 2K ↑ | 4K ↑ | 8K ↑ | 16K ↑ |
| :--- | ---: | ---: | ---: | ---: |
| Transformer++ | **1,036,810** | **980,178** | 881,294 | 745,140 |
| Mamba-2 | 718,724 | 667,373 | 578,176 | 467,815 |
| DeltaNet | 992,471 | 897,880 | **956,673** | **908,463** |
| Gated DeltaNet | 878,282 | 868,014 | 846,365 | 793,908 |
| Titans (LMM) | 21,513 | 11,043 | 5,486 | 2,769 |
| Titans (MAG) | 17,631 | 9,129 | 4,634 | 2,330 |

Đơn vị là token/giây. Phép đo dùng BF16 và ngân sách 32.768 token mỗi batch, gồm lượt truyền xuôi và truyền ngược.

## Kết quả gốc

- [Mamba-2, DeltaNet và Gated DeltaNet](tiny/)
- [Titans MAG](tvtung2902/tiny/)
- [Transformer++ và Titans LMM](tranvantung456/tiny/)
