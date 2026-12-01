# Ba kịch bản lý thuyết dự đoán Titans có lợi: so công bằng với TTT

Script: `notebooks/src/scenarios_fair.py`. Chạy trên CPU, mất 11 phút. Số liệu đầy đủ: `scenarios_fair.json`. Log chạy: `run.log`.

Hạ tầng và bộ nhớ giống bài dung lượng (`result/capacity-fair`):
- TTT dùng dual form của `ttt_core`. Titans dùng `NeuralMemory`, không cắt norm.
- So theo cặp cùng ngân sách P và cùng loại bộ nhớ: Titans tuyến tính với TTT-Linear (P = d²), Titans MLP e4 với TTT-MLP h256 (P = 8d²).
- Siêu tham số dò trên seed 0; Titans dò thêm hệ số quên α ở kịch bản ghi đè. Kết quả là trung bình seed 1–3.
- **Đối chứng "TTT + decay":** `ttt_core` không có cơ chế quên, nên có thêm một bản TTT trong đó W ← (1 − α)·W sau mỗi lô 16 token. α được dò trên cùng lưới và theo cùng quy trình như Titans, và chỉ dò ở kịch bản ghi đè.

**Quy tắc thắng (đặt trước khi chạy):** Titans "hơn" ở một ô khi mọi seed của Titans cao hơn mọi seed của TTT.

## Ghi đè: khoá được gán lại nhiều lần, hỏi giá trị mới nhất

Mỗi ô là độ chính xác. Đậm là ô bên đó hơn theo quy tắc thắng; các ô còn lại có seed chồng lấn.

| Ô (khoá × lần gán) | TTT-Linear | TTT-Linear + decay | Titans tuyến tính | TTT-MLP | TTT-MLP + decay | Titans MLP |
|---|---|---|---|---|---|---|
| 32 × 16 | 0,25 | 0,68 | 0,57 | 0,40 | 0,48 | 0,71 |
| 64 × 16 | 0,25 | 0,65 | 0,57 | 0,38 | 0,41 | 0,52 |
| 64 × 64 | 0,06 | 0,62 | 0,62 | 0,23 | **0,75** | 0,51 |
| 256 × 16 | 0,09 | 0,31 | 0,31 | 0,27 | 0,35 | 0,34 |

- **So với TTT gốc**, Titans thắng 7/8 cặp, chênh từ +7 đến +56 điểm phần trăm.
- **So với TTT + decay**, cả 8 cặp không còn ô nào Titans thắng: 7 cặp có seed chồng lấn, 1 cặp Titans thua (MLP, 64 × 64).

Kết luận: lợi thế ở kịch bản ghi đè đến từ việc **có cơ chế quên**, không phải từ thiết kế riêng của Titans.
- Ở đây α của Titans là hằng số, nên chưa thử được ưu điểm "quên phụ thuộc dữ liệu" mà paper nhấn mạnh. Muốn thử, cần một mô hình được huấn luyện.

## Nhắc lại và cụm: không có ghi đè

Hai cặp có và không có decay cho kết quả giống hệt, vì decay chỉ được dò ở kịch bản ghi đè.

| Kịch bản · ô | TTT-Linear | Titans tuyến tính | TTT-MLP | Titans MLP |
|---|---|---|---|---|
| Nhắc lại ×3 · 128 sự kiện | **0,90** | 0,80 | 0,85 | **0,98** |
| Nhắc lại ×3 · 256 | **0,61** | 0,53 | 0,63 | **0,88** |
| Nhắc lại ×3 · 512 | 0,29 | 0,28 | 0,48 | **0,70** |
| Nhắc lại ×3 · 1024 | 0,12 | 0,11 | 0,42 | **0,48** |
| Ghi 1 lần · 512 | **0,25** | 0,14 | **0,18** | 0,16 |
| Cụm σ = 0,5 · 64, ghi 1 lần | **0,40** | 0,25 | 0,25 | **0,39** |
| Cụm σ = 0,5 · 256, ×3 | 0,16 | 0,14 | 0,12 | **0,17** |
| Cụm σ = 0,25 · 64, ghi 1 lần | **0,31** | 0,22 | 0,20 | **0,29** |
| Cụm σ = 0,25 · 256, ×3 | 0,09 | 0,09 | 0,07 | 0,09 |

- **Titans MLP so với TTT-MLP cùng kích thước:** thắng 7/9 ô, chênh từ +6 đến +25 điểm phần trăm. Ô ghi 1 lần thua nhẹ (−2,7 đ%), ô cụm σ = 0,25 với 256 sự kiện thì chồng lấn.
- **Titans tuyến tính so với TTT-Linear:** thua 5/9 ô, không thắng ô nào.

## Kết luận

1. **Ưu thế đứng được sau mọi đối chứng:** với bộ nhớ sâu cùng ngân sách tham số, luật cập nhật của Titans lưu và truy xuất tốt hơn TTT-MLP khi có nhiều sự kiện, nhất là khi sự kiện được nhắc lại. Kết quả này khớp với bài dung lượng.
2. **Ưu thế ở kịch bản ghi đè không riêng của Titans:** thêm weight decay vào TTT là đạt mức tương đương.
3. **Ở bộ nhớ tuyến tính, TTT-Linear ngang hoặc hơn Titans** trong mọi kịch bản.
