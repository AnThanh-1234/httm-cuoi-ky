# Bài dung lượng công bằng: Titans vs TTT cùng ngân sách bộ nhớ

Script: `notebooks/src/capacity_fair.py`. Chạy trên CPU, mất 21 phút. Số liệu đầy đủ: `capacity_fair.json`.

**Cách đo.** Ghi N cặp (k, v) ngẫu nhiên (d = 64, mỗi chiều có rms 1), rồi hỏi bằng k và chọn v gần nhất theo cosine. Không có phép chiếu học được, cũng không huấn luyện vòng ngoài.
- **Phương pháp so sánh:**
  - TTT dùng block dual form của `web/reference/ttt_core.py`.
  - Titans dùng `NeuralMemory` của titans-pytorch 0.6.0, không cắt norm và không decay (như paper).
  - Cả hai cập nhật theo lô 16 token.
- **Cách chọn siêu tham số:** lr của mỗi phương pháp được dò trên seed 0; Titans được dò thêm momentum ∈ {0; 0,9}. Kết quả là trung bình seed 1–3. Độ lệch giữa các seed ≤ 0,05.
- **Ngân sách P** là số tham số trạng thái bộ nhớ trên 1 head.

## Kết quả chính: cùng P = 32.768 (8d²)

Mỗi ô là độ chính xác truy xuất theo số cặp N.

| Bộ nhớ | Số lượt ghi | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|---|---|---|
| TTT-MLP h256 | 1 | 0,88 | 0,45 | 0,28 | 0,34 | 0,26 | 0,18 | 0,13 | 0,08 |
| **Titans MLP e4** | 1 | 1,00 | **0,91** | **0,77** | **0,52** | 0,26 | 0,17 | 0,13 | 0,07 |
| TTT-MLP h256 | 4 | 0,98 | 0,97 | 0,99 | 0,96 | 0,89 | 0,80 | 0,59 | 0,28 |
| **Titans MLP e4** | 4 | 1,00 | 1,00 | 1,00 | 0,99 | **0,99** | **0,95** | 0,64 | 0,32 |
| *tham chiếu:* TTT-Linear (P = d²) | 4 | 1,00 | 1,00 | 1,00 | 0,97 | 0,70 | 0,31 | 0,10 | 0,03 |

**Bài có haystack** (4.096 token rác, ghi với lr nhỏ hơn 300 lần): ở N = 64, Titans MLP e4 đạt 0,80, TTT-MLP đạt 0,68 và TTT-Linear đạt 0,92. Ở N = 256 thì Titans 0,32, TTT-MLP 0,35 và TTT-Linear 0,50.

## Kết luận

1. **Titans hơn TTT-MLP cùng kích thước bộ nhớ:**
   - Ghi 1 lượt với N = 32–128: hơn từ 0,18 đến 0,49.
   - Ghi 4 lượt với N = 256–512: hơn từ 0,10 đến 0,15.
   - Ở các mức N còn lại hai bên ngang nhau, không có ô nào Titans thua rõ.
2. **Ưu thế "bộ nhớ sâu nhớ nhiều hơn d cặp" có thật, nhưng phải trả giá:**
   - Khi ghi 4 lượt với N ≥ 256, Titans MLP e4 vượt xa TTT-Linear: 0,99 so với 0,70 ở N = 256 và 0,95 so với 0,31 ở N = 512.
   - Cái giá là dùng 8 lần số tham số và cần ghi lặp nhiều lượt.
   - Khi chỉ ghi 1 lượt, TTT-Linear vẫn ngang hoặc hơn ở N ≥ 256.
3. **Cùng P = d², TTT-Linear hơn Titans tuyến tính khi ghi 1 lượt và khi có haystack:**
   - Ghi 1 lượt, N = 64: 0,89 so với 0,32.
   - Có haystack, N = 64: 0,92 so với 0,29.
   - Ghi 4 lượt thì hai bên ngang nhau.

   Hai mô hình cùng lớp hàm, nên chênh lệch đến từ cách cài đặt: TTT chuẩn hoá lr theo d và tính đúng dual form trong từng lô.
4. **Cắt norm làm Titans yếu đi.**
   - Softclamp của thư viện (cấu hình A2): ghi 4 lượt với N = 256 tụt từ 0,99 xuống 0,47.
   - Cắt norm cứng chỉ hại khi ghi 1 lượt, ví dụ Titans tuyến tính ở N = 16 tụt từ 0,92 xuống 0,46.

## Lưu ý khi dùng làm bằng chứng

Đây là bài kiểm tra cơ chế bộ nhớ thuần, chưa phải mô hình ngôn ngữ đã huấn luyện.
- Ưu thế của Titans so với TTT-MLP có thể một phần đến từ chi tiết cài đặt chứ không hoàn toàn do "bộ nhớ sâu": cách khởi tạo (xavier so với 0,02), qk_rmsnorm và momentum.
- Muốn đưa vào báo cáo thì nên ghi đúng phạm vi: *"cùng ngân sách tham số bộ nhớ, luật cập nhật của Titans lưu được nhiều cặp khoá–giá trị hơn TTT-MLP"*.
