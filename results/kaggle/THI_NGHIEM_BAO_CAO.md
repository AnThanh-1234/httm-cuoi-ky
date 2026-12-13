# Thí nghiệm Titans đề xuất đưa vào báo cáo

Tổng hợp ngày **13/12/2026** từ [trạng thái hiện tại](STATUS.md), [lịch sử các bản chạy](STATUS_OLD.md) và JSON từng lần chạy. Ưu tiên kết quả test của bản mới nhất. Các bản cũ giúp đối chiếu khi thay đổi cách cài đặt. Số liệu của paper được dùng để so xu hướng trong phạm vi giao thức tương ứng. [Paper Titans, NeurIPS 2025](../../docs/5479_Titans_Learning_to_Memori.pdf)

## Thứ tự trình bày

| Ưu tiên | Thí nghiệm | Kết luận phù hợp với bằng chứng |
|---|---|---|
| 1 | Selective Copy trước và sau khi sửa cách đọc bộ nhớ | Bằng chứng rõ nhất về lỗi cài đặt. Giữ cùng ngân sách 200 epoch và lưới siêu tham số, accuracy tăng từ **52,79% lên 99,90%**. |
| 2 | MAD theo Bảng 10 | LMM hơn Transformer ở Compression, gần ngang ở bốn tác vụ và thua rõ ở Fuzzy ICR. Tách riêng kết quả đối chứng MAL, SWA và TTT-LMM. |
| 3 | Ablation theo Bảng 4 | Tái hiện đúng thứ tự **MAG → MAL → MAC → LMM** theo PPL từ thấp đến cao. Bỏ convolution hoặc momentum làm PPL tăng. Một số ablation còn ngược paper. |
| 4 | Memorization và ngân sách huấn luyện | LMM đọc đầu chunk tăng từ **9,7% lên khoảng 100%** khi nâng ngân sách 50 → 200 epoch. Probe riêng kiểm tra thêm khởi tạo convolution. |
| 5 | Độ sâu bộ nhớ và chẩn đoán gradient | Clip xử lý bước NaN/inf trong probe, nhưng kết quả tái hiện Hình 3 vẫn ngược paper. Phù hợp cho phần phân tích sai khác. |
| 6 | Kiểm chứng 90M token và ngữ cảnh 8K | Kết luận LMM sâu vượt Linear ở 8K đổi chiều theo cách đọc bộ nhớ. Đưa vào phần thảo luận hoặc phụ lục. |

## 1. Selective Copy — thí nghiệm chính

**Câu hỏi.** Vì sao LMM cũ dừng quanh 53% ngay cả khi tăng thời gian huấn luyện? Các vị trí cần trả lời liên tiếp có token đầu vào giống nhau. Trong bản cũ, nếu các vị trí nằm cùng chunk, chúng đọc cùng trạng thái bộ nhớ ở đầu chunk. Điều này làm khó việc phát ra một chuỗi đáp án khác nhau. Bản sửa cho mỗi vị trí đọc trạng thái đã tính cả các cập nhật tới vị trí đó. [Cài đặt đọc bộ nhớ](../../roadmap/common/fast_memory.py)

| Cách đọc của LMM | Ngân sách | Accuracy test |
|---|---:|---:|
| Đọc trạng thái đầu chunk | 200 epoch | 52,79% |
| Đọc trạng thái cộng dồn theo từng token | 200 epoch | 99,90% |
| Đọc theo token, lượt kiểm tra riêng | 100 epoch | 99,995% |

> **Điểm lệch so với paper.** Paper báo 99,4%. Ở mức MAD cơ sở, bản đọc đầu chunk chỉ đạt 52,79% và bản sửa đạt 99,90%.
>
> **Giải thích có kiểm tra.** Đổi cách đọc giúp tăng **47,11 điểm %** trong hai lượt cùng seed, cùng ngân sách 200 epoch, chunk 16 và cùng lưới LR/weight decay. Hai lượt chọn được weight decay khác nhau theo validation. Mức khó của bài test khác nhau nên chênh lệch nhỏ giữa bản sửa và paper chưa cho thấy bản nào tốt hơn. [JSON đọc đầu chunk](paper_table10_lmm200c/paper_table10_lmm200c.json) · [JSON đọc theo token](paper_table10_lmm_tr_c/paper_table10_lmm_tr_c.json) · [JSON kiểm tra 100 epoch](paper_selcopy_tr/paper_selcopy_tr.json)

```mermaid
flowchart LR
    Q["Các vị trí trả lời có cùng token đầu vào"]
    Q --> A["Đọc cùng trạng thái đầu chunk"]
    A --> B["Khó phân biệt các vị trí"]
    B --> C["Test 52,79%"]
    Q --> D["Đọc trạng thái cập nhật đến từng vị trí"]
    D --> E["Mỗi vị trí có thể đọc trạng thái khác nhau"]
    E --> F["Test 99,90%"]
```

[Mã chạy MAD](../../roadmap/b3b_mad/run_madlab.py) · [Notebook trước sửa](../../roadmap/kaggle/paper_table10_lmm200c.ipynb) · [Notebook sau sửa](../../roadmap/kaggle/paper_table10_lmm_tr_c.ipynb) · [Notebook kiểm tra riêng](../../roadmap/kaggle/paper_selcopy_tr.ipynb)

## 2. MAD — tái hiện Bảng 10 ở quy mô nhỏ

**Thiết lập.** Test trên mức cơ sở `level=0`, seed 0, chiều rộng 128, 2 lớp. Dùng validation để chọn checkpoint và siêu tham số. LMM chạy tối đa 200 epoch, Transformer và SWA chạy 50 epoch. Vì ngân sách huấn luyện khác nhau và bảng của paper tổng hợp theo giao thức khác, kết quả dưới đây mô tả hiệu năng trong các cấu hình đã chạy. [Giao thức và cấu hình MAD](../../roadmap/b3b_mad/madlab_suite.py) · [Bảng 10 của paper, trang 38](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf#page=38)

| Mô hình | Compression | ICR | Noisy ICR | Fuzzy ICR | Selective Copy | Memorization |
|---|---:|---:|---:|---:|---:|---:|
| Transformer, 50 epoch | 66,9 | 100,0 | 100,0 | **95,6** | 100,0 | 100,0 |
| SWA, 50 epoch | 66,9 | 99,3 | 98,5 | 16,7 | 29,1 | 100,0 |
| **Titans LMM, 200 epoch** | **85,8** | 100,0 | 100,0 | 84,8 | 99,9 | 100,0 |
| MAL, 50 epoch | 74,6 | 100,0 | 100,0 | 59,0 | 100,0 | 100,0 |
| TTT-LMM, 200 epoch | 81,4 | 100,0 | 100,0 | 58,0 | 99,9 | 99,9 |

- **Khớp xu hướng ở Compression và Selective Copy.** LMM hơn Transformer 18,91 điểm % ở Compression và gần như ngang ở Selective Copy, nơi cả hai đã sát 100%. ICR, Noisy ICR và Memorization cũng gần ngang. Theo số gốc, LMM thấp hơn Transformer **0,098 điểm %** ở Selective Copy và **0,015 điểm %** ở Memorization. Paper cũng ghi LMM thấp hơn Transformer ở Memorization, 83,5 so với 83,8. [JSON LMM phần A](paper_table10_lmm_tr_a/paper_table10_lmm_tr_a.json) · [Phần B](paper_table10_lmm_tr_b/paper_table10_lmm_tr_b.json) · [Phần C](paper_table10_lmm_tr_c/paper_table10_lmm_tr_c.json) · [JSON Transformer](paper_table10_transformer/paper_table10_transformer.json)
- **Đối chứng bổ sung.** SWA thấp rõ ở Fuzzy ICR và Selective Copy. MAL đạt gần 100% ở Selective Copy với 50 epoch. LMM và TTT-LMM đều đạt gần 100% ở Noisy ICR tại mức này, nên lượt chạy chưa phân biệt được độ bền khi tăng nhiễu. [JSON SWA](paper_table10_swa/paper_table10_swa.json) · [JSON MAL](paper_table10_mal_tr/paper_table10_mal_tr.json) · [JSON TTT-LMM](paper_table10_ttt_lmm200/paper_table10_ttt_lmm200.json)

> **Điểm lệch so với paper.** Thứ tự Fuzzy ICR đổi chiều. LMM **84,8%** dưới Transformer **95,6%**, trong khi paper ghi **49,7%** và **48,2%** tương ứng.
>
> **Giải thích được một phần.** Ở cùng 200 epoch, cách đọc theo token nâng Fuzzy ICR của LMM từ 61,5% lên 84,8%. Kết quả này giải thích phần điểm bị mất ở bản cũ. Mức khó và ngân sách huấn luyện khác nhau giới hạn việc đối chiếu với paper. Nguyên nhân vì sao LMM vẫn thua Transformer tại mức cơ sở chưa được kiểm chứng. [JSON LMM cũ](paper_table10_lmm200b/paper_table10_lmm200b.json) · [JSON LMM mới](paper_table10_lmm_tr_b/paper_table10_lmm_tr_b.json)

![So sánh kết quả MAD giữa các mô hình và với Bảng 10](charts/t10.png)

[Mã chạy và chọn checkpoint theo validation](../../roadmap/b3b_mad/run_madlab.py) · [Notebook LMM A](../../roadmap/kaggle/paper_table10_lmm_tr_a.ipynb) · [B](../../roadmap/kaggle/paper_table10_lmm_tr_b.ipynb) · [C](../../roadmap/kaggle/paper_table10_lmm_tr_c.ipynb) · [Notebook Transformer](../../roadmap/kaggle/paper_table10_transformer.ipynb)

## 3. Ablation — tái hiện một phần Bảng 4

**Thiết lập.** FineWeb-Edu, 30M token, khoảng 20–22M tham số, seed 0. Train ở 1K, đánh giá PPL test ở 1K, 2K và 4K. Dùng bản đọc theo token, có clip gradient trạng thái bộ nhớ và trần learning rate cập nhật bộ nhớ θ ≤ 0,01. PPL thấp hơn là tốt hơn. [JSON phần 1](paper_table4_p1t/paper_table4_p1t.json) · [JSON phần 2](paper_table4_p2t/paper_table4_p2t.json)

| Thành phần cần kiểm tra | Kết quả tại 1K | Đối chiếu |
|---|---|---|
| Thêm attention vào bộ nhớ | MAG 114,4 < MAL 115,6 < MAC 118,8 < LMM 127,6 | Trùng thứ tự paper, cũng giữ thứ tự ở 2K và 4K. |
| Bỏ convolution hoặc momentum | LMM 127,6 < −Momentum 132,6 < −Conv 145,2 | Cùng chiều tác động của từng thành phần. |
| Bộ nhớ tuyến tính hoặc bỏ cơ chế quên | Linear 113,6 và −Decay 123,3, đều thấp hơn LMM 127,6 | Ngược paper ở cả ba độ dài đánh giá. |
| Bỏ persistent memory | −Persistent 127,3, LMM 127,6 | Gần nhau, thứ tự đổi chiều ở 2K và 4K. |

> **Điểm lệch so với paper.** Ở 1K, **25/36 cặp** cùng thứ tự. Linear và −Decay có PPL thấp hơn LMM đầy đủ ở cả ba độ dài. Chênh lệch với −Persistent nhỏ và đổi dấu ở 1K so với 2K–4K. Nhóm tái hiện cột PPL. Hai cột suy luận và độ chính xác ngữ cảnh dài của paper chưa có kết quả tương ứng trong thí nghiệm này.
>
> **Giải thích được một phần.** Kết quả Linear vượt LMM vẫn xuất hiện khi hạ trần learning rate của bộ nhớ, ở cả các bản đọc đầu chunk 30M lẫn bản đọc theo token. Bản 90M đọc theo token vẫn giữ thứ tự này, nên sự đảo hạng chưa được giải thích chỉ bằng trần LR cao hay ngân sách 30M. Quy mô mô hình, cách tối ưu và độ dài chuỗi train vẫn là giả thuyết. Riêng −Persistent, một seed và mức chênh nhỏ chưa đủ để kết luận ổn định. [Lịch sử Bảng 4](STATUS_OLD.md) · [Bảng 4 của paper, trang 10](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf#page=10)

![Ablation 30M token, so PPL của các biến thể](charts/t4.png)

[Mã thí nghiệm ablation](../../roadmap/b3_ablation/ablation_lm.py) · [Cấu hình các biến thể](../../roadmap/common/models.py) · [Notebook phần 1](../../roadmap/kaggle/paper_table4_p1t.ipynb) · [Notebook phần 2](../../roadmap/kaggle/paper_table4_p2t.ipynb)

## 4. Memorization — kiểm tra vì sao bản 50 epoch thấp

Trong MAD bản đọc đầu chunk, tăng ngân sách LMM từ 50 lên 200 epoch đưa Memorization từ **9,7% lên khoảng 100%**, trong khi Selective Copy vẫn quanh 52,8%. Probe riêng trên bài Memorization cho kết quả LMM **3,9% ở 50 epoch**, **100,0% ở 200 epoch**, hoặc **100,0% ở 50 epoch khi đổi sang khởi tạo convolution ngẫu nhiên**. Hai kết quả 50 epoch 9,7% và 3,9% đến từ hai giao thức chạy khác nhau. Trình bày chúng như hai phép kiểm tra, cùng cho thấy điểm số nhạy với ngân sách huấn luyện; probe còn cho thấy độ nhạy với khởi tạo. [JSON MAD 50 epoch](paper_table10_lmm/paper_table10_lmm.json) · [JSON MAD 200 epoch](paper_table10_lmm200a/paper_table10_lmm200a.json) · [JSON probe](paper_mem_probe/paper_mem_probe.json)

> **Điểm lệch so với paper.** LMM ở 50 epoch chỉ đạt 9,7%, thấp xa mức 83,5% của paper. Ở 200 epoch, LMM và Transformer của nhóm đều gần 100% tại mức cơ sở.
>
> **Giải thích có kiểm tra.** Điểm thấp biến mất khi tăng ngân sách epoch. Thử nghiệm đổi khởi tạo convolution cũng phục hồi điểm trong probe riêng. Cả hai cho thấy điểm 9,7% phụ thuộc cấu hình huấn luyện. Mức gần 100% chỉ mô tả bài test cơ sở của nhóm. [Bảng 10 của paper, trang 38](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf#page=38)

![Probe Memorization theo số epoch và cách khởi tạo convolution](charts/mem_probe.png)

[Mã probe](../../roadmap/b3b_mad/memorization_probe.py) · [Notebook probe](../../roadmap/kaggle/paper_mem_probe.ipynb) · [Notebook MAD 200 epoch](../../roadmap/kaggle/paper_table10_lmm200a.ipynb)

## 5. Hình 3 — tách vấn đề ổn định khỏi kết quả độ sâu

**Probe ổn định.** Trên dữ liệu tổng hợp, 200 bước, θ ≤ 0,01 và LR ngoài 0,001, cấu hình sâu 4 lớp bộ nhớ có **117 bước NaN/inf** khi chưa clip gradient trạng thái qua các chunk, và **0 bước** khi có clip. Gradient norm lớn nhất hữu hạn đo trên tham số, trước global clipping, giảm từ khoảng **1,71 × 10¹⁹** xuống **1,82 × 10³**. Trên lượt The Pile đọc đầu chunk, PPL@1K của độ sâu 4 giảm từ **3.629,6** xuống **94,7** sau khi thêm clip. Đây là bằng chứng về tính ổn định của bản cài đặt. [JSON probe gốc](paper_grad_depth/paper_grad_depth.json) · [JSON probe có clip](paper_grad_depth_clip/paper_grad_depth_clip.json) · [PPL trước clip](paper_fig3_depth_c/paper_fig3_ppl.json) · [PPL sau clip](paper_fig3_depth_r/paper_fig3_ppl.json)

![Gradient norm và độ sâu trước và sau clipping](charts/grad_depth.png)

> **Điểm lệch so với paper.** Bản đọc theo token có clip, train 25M token The Pile, đủ 1.525 bước mỗi độ sâu, cho PPL@1K **69,9 / 82,6 / 95,5 / 101,0** ở độ sâu 1–4. Ở các độ dài cùng có trong paper là 2K, 4K và 8K, độ sâu 1 vẫn cho PPL thấp nhất. Paper quan sát bộ nhớ sâu có lợi hơn.
>
> **Giải thích được một phần.** Probe và lượt chạy lại xác nhận bùng nổ gradient góp phần vào điểm rất xấu của bản độ sâu 4 cũ. Sau khi clip và chuyển sang đọc theo token, lợi thế của bộ nhớ sâu vẫn chưa xuất hiện. Bộ nhớ sâu có thể cần quy mô hoặc lịch tối ưu khác. Các lượt đã chạy chưa cô lập được yếu tố đó. [JSON đánh giá](paper_fig3_depth_t/paper_fig3_ppl.json) · [Log train độ sâu 4](paper_fig3_depth_t/run_lmm_d4/log.json) · [Hình 3 của paper, trang 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf#page=9)

![Xu hướng PPL theo độ sâu trong lượt tái hiện và paper](charts/fig3.png)

[Mã probe gradient](../../roadmap/b4_pretrain/grad_depth_probe.py) · [Notebook probe có clip](../../roadmap/kaggle/paper_grad_depth_clip.ipynb) · [Mã huấn luyện](../../roadmap/b4_pretrain/pretrain.py) · [Mã đánh giá PPL](../../roadmap/b4_pretrain/eval_ppl_length.py) · [Notebook Hình 3](../../roadmap/kaggle/paper_fig3_depth_t.ipynb)

## 6. Đối chiếu 90M token — phụ lục

Ở cùng ngân sách 90M token và cùng lưới độ dài test, bản **đọc đầu chunk** cho LMM sâu tốt hơn Linear ở 4K và 8K. Bản **đọc theo token** cho Linear tốt hơn LMM ở cả bốn độ dài. Cả hai bản huấn luyện trên chuỗi 1K và đánh giá tới 8K. Với −Decay, bản đọc theo token còn cho thấy PPL tốt hơn LMM ở 1K–4K và kém nhẹ ở 8K, nên lợi ích của cơ chế quên phụ thuộc vào độ dài ở lượt này. [JSON đọc đầu chunk](paper_table4_scale/paper_table4_scale.json) · [JSON đọc theo token](paper_table4_scale_t/paper_table4_scale_t.json)

| Cách đọc | LMM / Linear tại 4K | LMM / Linear tại 8K |
|---|---:|---:|
| Đầu chunk | **104,8** / 116,6 | **112,3** / 156,7 |
| Theo token | 102,5 / **95,1** | 102,6 / **95,4** |

> **Điểm lệch so với paper.** Bảng 4 báo LMM tốt hơn Linear và −Decay ở cả PPL lẫn độ chính xác ngữ cảnh dài. Bản 90M đọc theo token cho Linear tốt hơn LMM ở mọi độ dài đã đo. −Decay tốt hơn ở 1K–4K và hơi kém ở 8K.
>
> **Giải thích được một phần.** Ở 8K, chuyển sang đọc theo token cải thiện Linear từ 156,7 xuống 95,4, còn LMM từ 112,3 xuống 102,6. Linear hưởng lợi lớn hơn trong lượt này, đủ để đảo thứ tự. PPL trên cửa sổ 8K sau khi train ở 1K đo dự đoán token, còn cột long-context của paper đo độ chính xác tác vụ. Kết quả hiện có chưa xác định vì sao Linear hưởng lợi nhiều hơn. [JSON đọc đầu chunk](paper_table4_scale/paper_table4_scale.json) · [JSON đọc theo token](paper_table4_scale_t/paper_table4_scale_t.json)

![PPL theo độ dài trong bản đọc đầu chunk](charts/old_t4_scale.png)

![PPL theo độ dài trong bản đọc theo token](charts/t4_scale.png)

[Mã ablation](../../roadmap/b3_ablation/ablation_lm.py) · [Notebook đọc đầu chunk](../../roadmap/kaggle/paper_table4_scale.ipynb) · [Notebook đọc theo token](../../roadmap/kaggle/paper_table4_scale_t.ipynb)

## Các mục chỉ dùng làm bằng chứng bổ sung

- **MAC từng ra NaN.** Lượt lỗi có PPL@1K khoảng 44.721. Sau khi hạ trần LR bộ nhớ xuống 0,01 và thêm xử lý gradient không hữu hạn, lượt chạy lại đạt 117,9. Dùng như ví dụ gỡ lỗi huấn luyện; lấy MAC từ lượt p2t để lập bảng ablation cùng cấu hình. [JSON lỗi](paper_table4_mac/nan_cap0.1/paper_table4_mac.json) · [JSON chạy lại](paper_table4_mac/paper_table4_mac.json) · [Notebook MAC](../../roadmap/kaggle/paper_table4_mac.ipynb)
- **Quét LR cho Fuzzy ICR.** Ở các lượt bổ sung, LR 0,0001 và 0,0005 lần lượt cho 34,2% và 54,8%, so với 84,8% ở 0,001. Có thể dùng để minh họa độ nhạy trong phạm vi quét, chưa đủ để giải thích khoảng cách với Transformer. [JSON 0,0001](paper_table10_fuzzy_lr1e4/paper_table10_fuzzy_lr1e4.json) · [JSON 0,0005](paper_table10_fuzzy_lr5e4/paper_table10_fuzzy_lr5e4.json) · [Notebook 0,0001](../../roadmap/kaggle/paper_table10_fuzzy_lr1e4.ipynb) · [Notebook 0,0005](../../roadmap/kaggle/paper_table10_fuzzy_lr5e4.ipynb)
- **MQAR ép dung lượng bộ nhớ.** Snapshot dùng để tổng hợp chưa có JSON kết quả. Chỉ đưa thiết kế vào mục công việc tiếp theo nếu cần. [Mã thí nghiệm](../../roadmap/b3b_mad/capacity_recall.py) · [Trạng thái](STATUS.md)
