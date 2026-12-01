# Kiểm tra riêng bộ nhớ MLP của Titans với cặp khoá–giá trị sạch

Script: `notebooks/src/mlp_kv_probe.py`. Chạy trên CPU với titans-pytorch 0.6.0, D = 64, mỗi ô lấy trung bình 3 lần thử. Không huấn luyện vòng ngoài.
Độ chính xác được tính bằng cách đọc M(k_i), chọn v gần nhất theo cosine trong N giá trị, rồi xem có đúng là v_i không. Mức đoán mò là 1/N.
Số liệu đầy đủ: `mlp_kv_probe.json`.

## Kết luận

1. **Bộ nhớ MLP vẫn gắn được k → v khi dữ liệu sạch.** Ở L1 (luật cập nhật cài tay), MLP 2 lớp ghi 1 lượt đạt 100% với N = 32 và 84% với N = 128, ngang hoặc hơn bộ nhớ tuyến tính.
   Ở L2 (module thật, cấu hình A2), N = 32 đạt 0,68 sau 1 lượt và 1,00 sau 4 lượt.
2. **Lỗi nằm ở `max_grad_norm=1.0`, tức `softclamp_grad_norm` của thư viện.** Hàm này tính `tanh(2‖g‖)·0,5 + 0,5`, nên khi ‖g‖ → 0 thì nó trả về 0,5 chứ không phải 0. Hệ quả:
   - Mọi chunk đều bị đẩy lên ‖g‖ ≥ 0,5, kể cả chunk haystack có θ rất nhỏ. Với θ = 0,0003, ‖ΔW‖ sau 64 token là 3,56, trong khi không cắt norm thì chỉ 0,026 (khuếch đại khoảng 136 lần).
   - Hệ quả là θ mất tác dụng. Đây chính là lý do `titans_mask` học được chênh lệch θ tới 327 lần (record so với haystack) mà độ chính xác trên A2 không tăng.
   - Gradient đúng bằng 0 (vị trí bị mask) cho ra NaN.
3. **Bằng chứng trực tiếp từ L3** (32 record có θ = 0,099 xen giữa H token haystack):

   | Bộ nhớ, H = 4096 | θ_haystack = 0,099 | θ_haystack = 0,0003 |
   |---|---|---|
   | tuyến tính, softclamp (A2) | 0,05 | 0,17 |
   | tuyến tính, cắt norm cứng | 0,10 | **0,73** |
   | MLP 2 lớp, softclamp (A2) | 0,02 | 0,18 |
   | MLP 2 lớp, cắt norm cứng | 0,17 | 0,31 |

   Khi dùng cắt norm cứng, ghi chọn lọc có tác dụng thật. Khi dùng softclamp, gần như không.
4. **Các điểm phụ:**
   - Cắt norm cứng cho kết quả xấp xỉ không cắt norm.
   - Khi có haystack, MLP 2 lớp kém bộ nhớ tuyến tính (0,31 so với 0,73).
   - Với cap 0,1, ghi 1 lượt chỉ chứa được khoảng 32 cặp (N = 128: khoảng 1%).
   - Momentum có ích: bỏ momentum thì N = 32, 1 lượt tụt từ 0,72 xuống 0,25 (tuyến tính).

## Hệ quả cho dự án

Mọi lượt chạy Titans của dự án đều đặt `max_grad_norm=1.0`: Bước A (`titans_sniah_mechanism.py`), A2 (`sniah_model.py`) và Bước B (`qwen_sniah_v3.py`, `test_memlm_v3.py`).
Vì vậy kết quả "Titans 0%" trong A2 có thể một phần do lỗi cấu hình này, chưa phải giới hạn của cơ chế.
