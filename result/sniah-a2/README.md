# Kết quả Bước A2

| Thư mục | Nội dung |
|---|---|
| `probe/` | Kernel dò nhanh tốc độ và bộ nhớ GPU trước lượt chạy dài. Kết quả: chọn `mem_batch = 32` trên T4. |
| `v3/p1`, `v3/p2` | Lượt hợp lệ đầu tiên: titans, no_decay, swa_only (p1) và ttt_linear, linear, no_momentum (p2). |
| `v4/p3`, `v4/p4` | Ý tưởng "ép ghi chọn lọc": titans_lowbias, titans_surprise (p3) và titans_mask (p4). |
| `v4/p5` | Chạy lại với cắt norm cứng thay softclamp: titans_hc, titans_mask_hc. S-NIAH: Titans thuần (titans_hc) tăng từ 0% lên 50–72%; bản có loss giám sát cổng ghi (titans_mask_hc) đạt 67–78%. |
| `v4/merged.json` | Bản ghép p1–p5, có so theo cặp với cả Titans gốc và TTT-Linear. Bản này cũng được chép vào `web/docs/sniah_a2_results.json`. |

Lượt A2 đầu tiên (25/11/2026) không hợp lệ và đã bị xoá.
- Nguyên nhân: biến `TOKENS_PER_STEP` bị chia đôi sau mỗi lần OOM và không bao giờ được khôi phục, nên các biến thể dùng bộ nhớ MLP gần như không được train.
- Cách sửa: dùng micro-batch, thử lại cùng bước khi OOM và dò bộ nhớ trước khi chạy (`notebooks/src/titans_sniah_a2.py`). `notebooks/merge_a2.py` nay cảnh báo khi một lượt train bị lỗi hoặc mô hình chưa học.
