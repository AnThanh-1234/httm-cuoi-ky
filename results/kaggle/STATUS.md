# Tiến độ tái hiện paper Titans trên Kaggle

Cập nhật tự động bởi `.kaggle-demo/paper-plan-1211/watch.py` lúc 13/12/2026 13:11 (giờ VN). Số liệu "của mình" lấy từ JSON trong `results/kaggle/`.

Quota GPU còn lại: key (hoaiphan1978) 3.3h · key_2 (nguynphanthnhanswd6) 3.1h · key_3 (nguyenphanthanhan) 8.5h · key_4 (tungtran2902) 3.6h · key_5 (chngnphong) 9.9h · key_6 (thanh70kg) 12.8h

| Thí nghiệm | Kernel hiện tại | TK | Trạng thái | Push → chạy → xong | Lần thử (gần nhất) | Kết quả của mình | Paper | Kết luận | Nhận xét so với paper |
|---|---|---|---|---|---|---|---|---|---|
| Bảng 10 MAD — SWA (đối chứng) | `hoaiphan1978/paper-table10-swa` | key | ✅ Xong |  | 1 | Comp 66,9 · ICR 99,3 · Noisy 98,5 · Fuzzy 16,7 · SelCopy 29,1 · Mem 100,0 | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **— Đối chứng (không có trong paper)** | ≥ Transformer (của mình) ở 2/6: Comp, Mem. Không có trong paper. Cửa sổ 32 token: kém hẳn ở Fuzzy/SelCopy → đúng điểm yếu paper muốn bộ nhớ bù. |
| Bảng 10 MAD — Transformer | `hoaiphan1978/paper-table10-transformer` | key | ✅ Xong |  | 1 | Comp 66,9 · ICR 100,0 · Noisy 100,0 · Fuzzy 95,6 · SelCopy 100,0 · Mem 100,0 | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **— Mốc so sánh** | Chạy mức dễ nhất của mỗi tác vụ (paper lấy trung bình mọi mức khó) nên số cao hơn paper; chỉ so thứ hạng. |
| Bảng 10 MAD — Titans LMM | `nguyenphanthanhan/paper-table10-lmm` | key_3 | ✅ Xong |  | 1 | Comp 58,6 · ICR 97,9 · Noisy 97,3 · Fuzzy 56,0 · SelCopy 52,8 · Mem 9,7 | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **◐ Thuận một phần (recall thuận; Mem/Fuzzy/SelCopy chưa bằng Transformer, Mem do thiết lập)** | ≥ Transformer (của mình) ở 0/6: không; hơn SWA ở Fuzzy, SelCopy. Memorization 9,7% là do thiết lập: 50 epoch (mad-lab 200) + conv khởi tạo đồng nhất. Probe: 200 epoch hoặc conv ngẫu nhiên → 100% (ngang Transformer, thuận paper). |
| Bảng 10 MAD — TTT-LMM (đối chứng) | `nguyenphanthanhan/paper-table10-ttt-lmm` | key_3 | ✅ Xong |  | 1 | Comp 62,1 · ICR 100,0 · Noisy 100,0 · Fuzzy 52,6 · SelCopy 99,8 · Mem 35,7 | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **— Đối chứng (không có trong paper)** | ≥ Transformer (của mình) ở 3/6: ICR, Noisy, SelCopy; hơn SWA ở ICR, Noisy, Fuzzy, SelCopy. Không có trong paper (đối chứng TTT). Mem 35,7% cùng nguyên nhân với LMM (probe: 200 epoch → 98,8%). |
| Bảng 10 MAD — MAL | `hoaiphan1978/paper-table10-mal` | key | ✅ Xong | 16:25 | 1 | Comp 71,0 · ICR 100,0 · Noisy 100,0 · Fuzzy 77,3 · SelCopy 100,0 · Mem 100,0 | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **✅ Thuận paper** | ≥ Transformer (của mình) ở 5/6: Comp, ICR, Noisy, SelCopy, Mem; hơn SWA ở Comp, ICR, Noisy, Fuzzy, SelCopy |
| Bảng 4 ablation p1 — LMM, Linear, −Conv, −Momentum, −Decay | `tungtran2902/paper-table4-p1-a121527` | key_4 | ✅ Xong | 15:27 → 15:28 → 18:27 | 5 (paper-table4-p1-a121513: ⏳ Chờ GPU, paper-table4-p1-a121518: ⏳ Chờ GPU, paper-table4-p1-a121521: ⏳ Chờ GPU) | LMM 142,7/147,1/141,1 · Linear 127,3/131,9/125,7 · −Conv 200,9/210,4/199,8 · −Momentum 140,5/145,6/139,4 · −Decay 128,6/133,0/128,1 (ppl 1K/2K/4K, test) | LMM 27,0 · Linear 28,5 · −Conv 28,7 · −Momentum 29,0 · −Decay 29,0 | **◐ Thuận một phần** | Hạng của mình: Linear < MAG < MAL < MAC < −Decay < −Persistent < LMM < −Momentum < −Conv / paper: MAG < MAL < MAC < LMM < −Persistent < Linear < −Conv < −Momentum < −Decay → 25/36 cặp cùng thứ tự với paper (9 biến thể đã có). θ ≤ 0,1, train không NaN (val loss giảm đều cả 5 biến thể). Thuận paper: hybrid MAG/MAC/MAL tốt hơn LMM; bỏ Conv tệ nhất (200,9). Ngược paper: Linear, −Decay, −Momentum lại TỐT hơn LMM đầy đủ (paper: bỏ thành phần nào cũng tệ hơn) — hợp với giả thuyết θ 0,1 làm bộ nhớ sâu/đủ thành phần kém ổn định; chờ bản θ 0,01 (p1c) để kiểm tra. Lịch sử: r2 (key_2) treo khi thoát prepare_data 10 giờ → bị huỷ ở 11 giờ (đã sửa os._exit); r3/r4 xoá để sửa giới hạn biên dịch lại torch.compile; r5 (key_4), r6 (key_6) bị huỷ khi đang chờ GPU (không rõ lý do). |
| Bảng 4 ablation p2 — −Persistent, MAC, MAG, MAL (θ ≤ 0,01) | `hoaiphan1978/paper-table4-p2-a121627` | key | ✅ Xong | 16:27 → 16:28 → 19:23 | 2 (?: ✅ Xong, paper-table4-p2-r2: ⏳ Chờ GPU) | −Persistent 133,8/139,8/138,0 · MAC 117,3/121,9/119,3 · MAG 113,1/119,1/114,0 · MAL 116,7/121,7/116,7 (ppl 1K/2K/4K, test) | −Persistent 27,6 · MAC 26,7 · MAG 25,7 · MAL 25,9 | **✅ Thuận paper (θ 0,01: MAG < MAL < MAC < −Persistent, 6/6 cặp như paper)** | Hạng của mình: Linear < MAG < MAL < MAC < −Decay < −Persistent < LMM < −Momentum < −Conv / paper: MAG < MAL < MAC < LMM < −Persistent < Linear < −Conv < −Momentum < −Decay → 25/36 cặp cùng thứ tự với paper (9 biến thể đã có). r2 (θ ≤ 0,01, MAC mới) XONG 19:23: MAG 113,1 < MAL 116,7 < MAC 117,3 < −Persistent 133,8 — ĐÚNG thứ tự paper (6/6 cặp), cả 4 biến thể train ổn định, 0 bước bị bỏ. Lần 1 (θ 0,1, MAC cũ sai công thức) lưu ở cap0.1/: MAC xếp cuối, MAL/MAG đúng thứ tự. |
| Bảng 4 — MAC viết lại đúng pt. 21–25 | `chngnphong/paper-table4-mac-r5` | key_5 | ✅ Xong | 16:21 → 16:22 → 17:08 | 1 (paper-table4-mac-a121538: ⏳ Chờ GPU, paper-table4-mac-a121538: ⏳ Chờ GPU, paper-table4-mac: ✅ Xong) | MAC 117,9/122,5/118,5 (ppl 1K/2K/4K, test) | MAC 26,7 | **◐ Thuận một phần** | Hạng của mình: Linear < MAG < MAL < MAC < −Decay < −Persistent < LMM < −Momentum < −Conv / paper: MAG < MAL < MAC < LMM < −Persistent < Linear < −Conv < −Momentum < −Decay → 25/36 cặp cùng thứ tự với paper (9 biến thể đã có). So trực tiếp với LMM/MAG/MAL của p2 (cùng dữ liệu, cùng 30M token). Lịch sử: bản key_1 treo ở prepare_data, r2 xoá (sửa compile), r3 (key_4) bị huỷ, r4 (key_5) chờ quá lâu, tự push lại 7 lần (a…) đều không được cấp GPU. 15:41 12/12: bạn chạy tay ở thanh70kg/paper-table4-mac (đang RUNNING); watcher chỉ theo dõi và tải kết quả, không push lại. KẾT QUẢ 16:01: HỎNG — val loss bước 183 = 10,74 (≥ đoán ngẫu nhiên), sau đó NaN; ppl test ≈ 44.700. Nguyên nhân (thử trên CPU): trần lr bộ nhớ θ ≤ 0,1 quá cao → grad lan ngược qua vòng cập nhật bộ nhớ nổ 1e6–1e19, tới inf thì clip_grad_norm biến tham số thành NaN. θ ≤ 0,01 (mặc định titans-pytorch) thì ổn định. JSON lỗi để ở results/kaggle/paper_table4_mac/nan_cap0.1/. 16:21: chạy lại r5 (key_5) với --inner_lr_cap 0.01 + bỏ bước có grad inf/NaN. 17:08 XONG: train ổn định (val loss giảm đều 5,94 → 4,63, 0 bước bị bỏ, 43 phút), ppl 117,9 — từ cuối bảng lên hạng 2 (sau MAG). Lưu ý: MAG/MAL/−Persistent đang so là p2 lần 1 (θ 0,1); số so cùng θ 0,01 chờ p2-r2. |
| Hình 3 — độ sâu bộ nhớ L_M = 1..4 | `nguynphanthnhanswd6/paper-fig3-depth` | key_2 | ✅ Xong | 18:49 | 1 | L_M=1: 79,6/85,5/77,5/90,3 · L_M=2: 93,6/99,2/91,2/106,2 · L_M=3: 272,5/322,3/301,6/344,1 · L_M=4: 285,2/332,8/315,5/360,5 (ppl test theo độ dài) | Chỉ có biểu đồ: L_M lớn hơn → ppl thấp hơn ở mọi độ dài | **❌ Ngược paper** | Sâu hơn → ppl thấp hơn ở 0/4 độ dài → ngược/không đơn điệu như paper. Lần 1 (lr 1e-3): L_M=4 ra NaN. Lần 2 (lr 5e-4 cho L_M 3–4): train xong, val ppl 104/138/348/1580, crash ở bước đánh giá (giới hạn biên dịch lại, đã sửa). Paper: sâu hơn → ppl thấp hơn. 18:49 lần 2 (sửa eval) XONG, θ ≤ 0,1: càng sâu càng tệ, L_M 3–4 tệ gấp ~3 lần (lại phải dùng lr 5e-4 nên không cùng điều kiện). Nghi do θ 0,1 làm bộ nhớ sâu mất ổn định → chờ bản θ 0,01 (fig3c, lr 1e-3 mọi độ sâu). |
| Bảng 4 ablation p1 (bản θ ≤ 0,01) — LMM, Linear, −Conv, −Momentum, −Decay | `nguyenphanthanhan/paper-table4-p1c-a121628` | key_3 | ✅ Xong | 16:28 → 16:28 → 19:31 | 2 (paper-table4-p1c: ⏳ Chờ GPU) | LMM 138,0/144,3/141,3 · Linear 126,1/132,0/130,5 · −Conv 175,9/183,8/176,4 · −Momentum 135,1/141,8/147,1 · −Decay 128,7/133,3/129,5 (ppl 1K/2K/4K, test) | LMM 27,0 · Linear 28,5 · −Conv 28,7 · −Momentum 29,0 · −Decay 29,0 | **◐ Thuận một phần (θ 0,01: 27/36 cặp; hybrid > LMM và −Conv tệ nhất thuận; Linear/−Decay/−Momentum > LMM ngược)** | Hạng của mình: Linear < MAG < MAL < MAC < −Decay < −Persistent < LMM < −Momentum < −Conv / paper: MAG < MAL < MAC < LMM < −Persistent < Linear < −Conv < −Momentum < −Decay → 25/36 cặp cùng thứ tự với paper (9 biến thể đã có). XONG 19:31 (θ ≤ 0,01, 0 bước bị bỏ): LMM 138,0 · Linear 126,1 · −Conv 175,9 · −Momentum 135,1 · −Decay 128,7. Cả Bảng 4 cùng θ 0,01: 27/36 cặp như paper. Thuận: MAG < MAL < MAC < các biến thể LMM; bỏ Conv tệ nhất. Ngược: Linear, −Decay, −Momentum, −Persistent vẫn TỐT hơn LMM đầy đủ → giả thuyết 'do θ 0,1' chỉ đúng một phần (θ 0,01 cải thiện LMM 142,7 → 138,0 và −Conv 200,9 → 175,9 nhưng không đổi thứ hạng). Nghi do quy mô: 30M token (paper 15B) và đánh giá ở 1K–4K — bộ nhớ sâu/decay/momentum cần nhiều dữ liệu và chuỗi dài mới có lợi; val loss LMM vẫn đang giảm ở cuối (chưa hội tụ). |
| Hình 3 (bản θ ≤ 0,01, lr 1e-3 mọi độ sâu) — L_M = 1..4 | `thanh70kg/paper-fig3-depth-c-a121632` | key_6 | ✅ Xong | 16:32 → 16:33 → 20:34 | 3 (paper-fig3-depth-c: ⏳ Chờ GPU, paper-fig3-depth-c-a121628: ⏳ Chờ GPU) | L_M=1: 80,7/85,9/77,8/90,9 · L_M=2: 87,4/95,1/86,9/100,9 · L_M=3: 134,8/153,3/141,4/161,0 · L_M=4: 3629,6/3149,7/3226,0/3478,9 (ppl test theo độ dài) | Chỉ có biểu đồ: L_M lớn hơn → ppl thấp hơn ở mọi độ dài | **❌ Ngược paper** | Sâu hơn → ppl thấp hơn ở 0/4 độ dài → ngược/không đơn điệu như paper. Bản sao fig3 với θ ≤ 0,01 và lr 1e-3 cho mọi độ sâu. Kiểm tra xem kết quả 'càng sâu càng tệ' của fig3 gốc có phải do mất ổn định θ ≤ 0,1 không. |
| Chẩn đoán memorization của LMM (Bảng 10) | `thanh70kg/paper-mem-probe-r3` | key_6 | ✅ Xong |  | 1 | lmm:50:1e-3=3,9% · lmm:200:1e-3=100,0% · lmm:200:1e-3:no_ttl=100,0% · lmm:50:1e-3:conv_rand=100,0% · lmm:200:1e-3:conv_rand=100,0% · ttt_lmm:200:1e-3=98,8% · ttt_lmm:50:1e-3:conv_rand=100,0% · mal:200:1e-3=100,0% · mal:50:1e-3:conv_rand=100,0% · transformer:50:1e-3=100,0% | Titans LMM 83,5 / Transformer 83,8 (Memorization) | **✅ Thuận paper (đúng giao thức mad-lab: LMM = Transformer = 100%)** | LMM 50 epoch thấp; 200 epoch (giao thức mad-lab) hoặc conv khởi tạo ngẫu nhiên → 100%. |
| Chẩn đoán Hình 3 — grad norm theo L_M và θ | `tungtran2902/paper-grad-depth` | key_4 | ✅ Xong | 19:21 → 19:22 → 20:36 | 1 |  |  | **⏳ Chưa có kết quả** | KẾT QUẢ: L_M = 1 luôn ổn định (grad norm ≤ 0,4); L_M ≥ 2 grad nổ 1e10–1e19, càng sâu càng nặng, θ 0,01 không chữa được (L_M 3–4 vẫn 1e19, có bước NaN). Đây là nguyên nhân gốc của Hình 3 'càng sâu càng tệ', Linear > LMM ở Bảng 4 và MAC ra NaN. Sửa: clip grad trạng thái bộ nhớ ở mỗi chunk (--mem_grad_clip). |
| Bảng 10 MAD — LMM 200 epoch (Compression, ICR, Memorization) | `thanh70kg/paper-table10-lmm200a-a122127` | key_6 | ✅ Xong | 21:27 → 21:28 → 00:38 | 5 (paper-table10-lmm200a-a122029: ⏳ Chờ GPU, paper-table10-lmm200a-a122035: ⏳ Chờ GPU, paper-table10-lmm200a-a122041: ⏳ Chờ GPU) | Comp 83,3 · ICR 97,9 · Noisy — · Fuzzy — · SelCopy — · Mem 100,0 | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **— Một phần của LMM 200 epoch (kết luận ở dòng gộp, bảng chi tiết)** | ≥ Transformer (của mình) ở 2/6: Comp, Mem; hơn SWA ở Comp. 200 epoch như mad-lab, lr 1e-3, wd 0/0,1. Gộp 3 phần a/b/c thành dòng 'Titans LMM (200 epoch)' ở bảng chi tiết. |
| Bảng 10 MAD — LMM 200 epoch (Noisy ICR, Fuzzy ICR) | `chngnphong/paper-table10-lmm200b` | key_5 | ✅ Xong | 20:23 → 20:23 → 00:01 | 1 | Comp — · ICR — · Noisy 97,4 · Fuzzy 61,5 · SelCopy — · Mem — | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **— Một phần của LMM 200 epoch (kết luận ở dòng gộp, bảng chi tiết)** | ≥ Transformer (của mình) ở 0/6: không; hơn SWA ở Fuzzy. Phần b của LMM 200 epoch. |
| Bảng 10 MAD — LMM 200 epoch (Selective Copy) | `hoaiphan1978/paper-table10-lmm200c-a122035` | key | ✅ Xong | 20:35 → 20:36 → 00:07 | 4 (paper-table10-lmm200c: ⏳ Chờ GPU, paper-table10-lmm200c: ⏳ Chờ GPU, paper-table10-lmm200c-a122029: ⏳ Chờ GPU) | Comp — · ICR — · Noisy — · Fuzzy — · SelCopy 52,8 · Mem — | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **— Một phần của LMM 200 epoch (kết luận ở dòng gộp, bảng chi tiết)** | ≥ Transformer (của mình) ở 0/6: không; hơn SWA ở SelCopy. Phần c của LMM 200 epoch. |
| Bảng 10 MAD — TTT-LMM 200 epoch (đối chứng) | `nguyenphanthanhan/paper-table10-ttt-lmm200` | key_3 | ✅ Xong | 20:23 → 20:23 → 02:17 | 1 | Comp 81,4 · ICR 100,0 · Noisy 100,0 · Fuzzy 58,0 · SelCopy 99,9 · Mem 99,9 | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **✅ Thuận paper** | ≥ Transformer (của mình) ở 5/6: Comp, ICR, Noisy, SelCopy, Mem; hơn SWA ở Comp, ICR, Noisy, Fuzzy, SelCopy. XONG 02:17 (200 epoch): Comp 81,4 · ICR 100 · Noisy 100 · Fuzzy 58,0 · SelCopy 99,9 · Mem 99,9 (50 epoch: Mem 35,7 → 99,9). Đối chứng, không có trong paper. |
| Hình 3 chạy lại (θ 0,01 + clip grad bộ nhớ, lr 1e-3) — L_M = 1..4 | `tungtran2902/paper-fig3-depth-r-clip-a122039` | key_4 | ✅ Xong | 20:39 → 20:39 → 01:10 | 1 (paper-fig3-depth-r: ⏳ Chờ GPU, paper-fig3-depth-r-a122030: ⏳ Chờ GPU, paper-fig3-depth-r-a122037: ⏳ Chờ GPU) | L_M=1: 80,8/85,9/77,8/90,8 · L_M=2: 92,7/101,3/93,1/106,9 · L_M=3: 128,7/145,6/133,5/152,6 · L_M=4: 94,7/105,2/96,2/110,8 (ppl test theo độ dài) | Chỉ có biểu đồ: L_M lớn hơn → ppl thấp hơn ở mọi độ dài | **❌ Ngược paper** | Sâu hơn → ppl thấp hơn ở 0/4 độ dài → ngược/không đơn điệu như paper. XONG 01:10 (θ 0,01 + clip grad bộ nhớ, lr 1e-3, 0 bước bị bỏ, 4 độ sâu train đủ 1525 bước): ppl test 1K L_M 1/2/3/4 = 80,8 / 92,7 / 128,7 / 94,7 (fig3c không clip: 80,7 / 87,4 / 134,8 / 3629,6). Clip chữa được L_M 4 (hết NaN, từ 3630 xuống 95) nhưng L_M 1 vẫn tốt nhất → vẫn ngược paper. Val cho thấy bộ nhớ sâu học chậm hơn (bước 500: 180 / 211 / 731 / 222) và chưa bắt kịp sau 25M token. Chờ fig3-t (đọc theo token). |
| Hình 3 (θ 0,01 + clip + đọc bộ nhớ theo token) — L_M = 1..4 | `nguynphanthnhanswd6/paper-fig3-depth-t-a130040` | key_2 | ✅ Xong | 00:40 → 00:41 → 07:03 | 2 (paper-fig3-depth-t: ⏳ Chờ GPU) | L_M=1: 69,9/72,5/66,7/78,1 · L_M=2: 82,6/88,7/81,1/94,8 · L_M=3: 95,5/105,5/96,9/112,3 · L_M=4: 101,0/113,7/104,4/119,3 (ppl test theo độ dài) | Chỉ có biểu đồ: L_M lớn hơn → ppl thấp hơn ở mọi độ dài | **❌ Ngược paper** | Sâu hơn → ppl thấp hơn ở 0/4 độ dài → ngược/không đơn điệu như paper. XONG 07:04 (θ 0,01 + clip + đọc theo token). ppl test 1K L_M 1/2/3/4 = 69,9 / 82,6 / 95,5 / 101,0 (fig3-r đọc đầu chunk: 80,8 / 92,7 / 128,7 / 94,7). Đọc theo token giúp L_M 1–3 (−10 đến −33 ppl) và làm đường cong đơn điệu, nhưng theo chiều càng sâu càng tệ → vẫn ngược paper. Val cuối 91 / 111 / 132 / 142: bộ nhớ sâu học chậm hơn và chưa bắt kịp sau 25M token (paper: 170M–760M tham số, nhiều token hơn). |
| Bảng 10 MAD — LMM đọc theo token, 200 epoch (Compression, ICR, Memorization) | `thanh70kg/paper-table10-lmm-tr-a` | key_6 | ✅ Xong | 01:11 → 01:13 → 06:17 | 1 | Comp 85,8 · ICR 100,0 · Noisy — · Fuzzy — · SelCopy — · Mem 100,0 | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **— Một phần của LMM đọc theo token (kết luận ở bảng chi tiết)** | ≥ Transformer (của mình) ở 3/6: Comp, ICR, Mem; hơn SWA ở Comp, ICR |
| Bảng 10 MAD — LMM đọc theo token, 200 epoch (Noisy ICR, Fuzzy ICR) | `tungtran2902/paper-table10-lmm-tr-b` | key_4 | ✅ Xong | 01:12 → 01:13 → 07:10 | 1 | Comp — · ICR — · Noisy 100,0 · Fuzzy 84,8 · SelCopy — · Mem — | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **— Một phần của LMM đọc theo token (kết luận ở bảng chi tiết)** | ≥ Transformer (của mình) ở 1/6: Noisy; hơn SWA ở Noisy, Fuzzy |
| Bảng 10 MAD — LMM đọc theo token, 200 epoch (Selective Copy) | `thanh70kg/paper-table10-lmm-tr-c` | key_6 | ✅ Xong | 00:37 → 00:39 → 05:59 | 1 | Comp — · ICR — · Noisy — · Fuzzy — · SelCopy 99,9 · Mem — | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **— Một phần của LMM đọc theo token (kết luận ở bảng chi tiết)** | ≥ Transformer (của mình) ở 1/6: SelCopy; hơn SWA ở SelCopy |
| Bảng 10 MAD — MAL đọc theo token, 50 epoch | `tungtran2902/paper-table10-mal-tr` | key_4 | ✅ Xong | 01:28 → 01:29 → 06:04 | 1 | Comp 74,6 · ICR 100,0 · Noisy 100,0 · Fuzzy 59,0 · SelCopy 100,0 · Mem 100,0 | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **✅ Thuận paper** | ≥ Transformer (của mình) ở 5/6: Comp, ICR, Noisy, SelCopy, Mem; hơn SWA ở Comp, ICR, Noisy, Fuzzy, SelCopy |
| Bảng 4 kiểm chứng quy mô, đọc bộ nhớ theo token — LMM, Linear, −Decay, 90M token, tới 8K | `nguynphanthnhanswd6/paper-table4-scale-t-a130136` | key_2 | ✅ Xong | 01:36 → 01:37 → 08:40 | 3 (paper-table4-scale-t: ⏳ Chờ GPU, paper-table4-scale-t-a130129: ⏳ Chờ GPU) | LMM 85,3/107,3/102,5/102,6 · Linear 79,0/100,4/95,1/95,4 · −Decay 83,5/102,4/96,6/103,3 (ppl 1K/2K/4K, test) | LMM 27,0 · Linear 28,5 · −Decay 29,0 | **❌ Ngược paper (đọc theo token: Linear tốt hơn LMM ở mọi độ dài 1K–8K)** | Hạng của mình: Linear < MAG < MAL < MAC < −Decay < −Persistent < LMM < −Momentum < −Conv / paper: MAG < MAL < MAC < LMM < −Persistent < Linear < −Conv < −Momentum < −Decay → 25/36 cặp cùng thứ tự với paper (9 biến thể đã có). XONG 08:40 (90M token, θ 0,01 + clip, đọc theo token). ppl test 1K/2K/4K/8K: LMM 85,3/107,3/102,5/102,6 · Linear 79,0/100,4/95,1/95,4 · −Decay 83,5/102,4/96,6/103,3. Đọc theo token giúp cả 3 biến thể, nhưng Linear được lợi nhiều nhất (8K: 156,7 → 95,4) nên giờ Linear tốt nhất ở MỌI độ dài → NGƯỢC paper. Lợi thế long context của LMM ở bản đọc đầu chunk thực ra do Linear đọc đầu chunk quá kém, không phải do bộ nhớ sâu. |
| Ép dung lượng bộ nhớ (MQAR N 16–256 + ghi đè) — LMM, Linear | `chngnphong/paper-capacity-a` | key_5 | 🚫 Bị huỷ | 09:03 → 09:05 | 1 | — |  | **⏳ Chưa có kết quả** |  |
| Ép dung lượng bộ nhớ (MQAR N 16–256 + ghi đè) — −Decay, −Momentum | `nguyenphanthanhan/paper-capacity-b-a130915` | key_3 | 🚫 Bị huỷ | 09:15 → 10:13 | 3 (paper-capacity-b: ⏳ Chờ GPU, paper-capacity-b-a130909: ⏳ Chờ GPU) | — |  | **⏳ Chưa có kết quả** |  |
| Ép dung lượng bộ nhớ (MQAR N 16–256 + ghi đè) — MAG | `hoaiphan1978/paper-capacity-mag` | key | 🚫 Bị huỷ | 10:14 → 10:17 | 1 | — |  | **⏳ Chưa có kết quả** |  |
| Ép dung lượng bộ nhớ (MQAR N 16–256 + ghi đè) — MAL | `nguynphanthnhanswd6/paper-capacity-mal` | key_2 | 🚫 Bị huỷ | 10:14 → 10:17 | 1 | — |  | **⏳ Chưa có kết quả** |  |
| Ép dung lượng bộ nhớ (MQAR N 16–256 + ghi đè) — MAC | `thanh70kg/paper-capacity-mac-a131107` | key_6 | 🚫 Bị huỷ | 11:07 → 11:08 | 2 (paper-capacity-mac: ⏳ Chờ GPU) | — |  | **⏳ Chưa có kết quả** |  |
| Ép dung lượng bộ nhớ (MQAR N 16–256 + ghi đè) — −Conv | `chngnphong/paper-capacity-noconv-a131020` | key_5 | 🚫 Bị huỷ | 10:20 → 10:22 | 2 (paper-capacity-noconv: ⏳ Chờ GPU) | — |  | **⏳ Chưa có kết quả** |  |
| Ép dung lượng bộ nhớ (MQAR N 16–256 + ghi đè) — −Persistent | `nguyenphanthanhan/paper-capacity-nopersist` | key_3 | 🚫 Bị huỷ | 10:15 → 10:17 | 1 | — |  | **⏳ Chưa có kết quả** |  |
| Ép dung lượng bộ nhớ (MQAR N 16–256 + ghi đè) — Transformer (mốc) | `thanh70kg/paper-capacity-transformer-a131117` | key_6 | ✅ Xong | 11:17 → 11:19 → 12:11 | 3 (paper-capacity-transformer: ⏳ Chờ GPU, paper-capacity-transformer-a131111: ⏳ Chờ GPU) |  |  | **⏳ Chưa có kết quả** |  |
| Ép dung lượng bộ nhớ 40k bước (MQAR N 32, 128) — LMM | `chngnphong/paper-capacity40k-lmm` | key_5 | 🔄 Đang chạy | 12:14 → 12:15 | 1 | — |  | **⏳ Chưa có kết quả** |  |
| Ép dung lượng bộ nhớ 40k bước (MQAR N 32, 128) — Linear | `nguyenphanthanhan/paper-capacity40k-linear` | key_3 | 🔄 Đang chạy | 12:15 → 12:15 | 1 | — |  | **⏳ Chưa có kết quả** |  |
| Ép dung lượng bộ nhớ 40k bước (MQAR N 32, 128) — Transformer (mốc) | `thanh70kg/paper-capacity40k-transformer-a131227` | key_6 | ✅ Xong | 12:27 → 12:29 → 12:56 | 3 (paper-capacity40k-transformer: ⏳ Chờ GPU, paper-capacity40k-transformer-a131221: ⏳ Chờ GPU) |  |  | **⏳ Chưa có kết quả** |  |
| Bảng 10 MAD — Fuzzy ICR, LMM đọc theo token, lr 1e-4 (quét thêm) | `thanh70kg/paper-table10-fuzzy-lr1e4-a130825` | key_6 | ✅ Xong | 08:25 → 08:26 → 11:03 | 3 (paper-table10-fuzzy-lr1e4: ⏳ Chờ GPU, paper-table10-fuzzy-lr1e4-a130819: ⏳ Chờ GPU) | Comp — · ICR — · Noisy — · Fuzzy 34,2 · SelCopy — · Mem — | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **— Quét lr cho Fuzzy (gộp vào dòng LMM đọc theo token, chọn theo val)** | ≥ Transformer (của mình) ở 0/6: không; hơn SWA ở Fuzzy |
| Bảng 10 MAD — Fuzzy ICR, LMM đọc theo token, lr 5e-4 (quét thêm) | `tungtran2902/paper-table10-fuzzy-lr5e4-b130821` | key_4 | ✅ Xong | 08:20 → 08:20 → 10:51 | 1 (paper-table10-fuzzy-lr5e4: ⏳ Chờ GPU, paper-table10-fuzzy-lr5e4-a130820: ⏳ Chờ GPU) | Comp — · ICR — · Noisy — · Fuzzy 54,8 · SelCopy — · Mem — | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **— Quét lr cho Fuzzy (gộp vào dòng LMM đọc theo token, chọn theo val)** | ≥ Transformer (của mình) ở 0/6: không; hơn SWA ở Fuzzy |
| Bảng 4 ablation p1 (θ ≤ 0,01 + clip + đọc bộ nhớ theo token) — LMM, Linear, −Conv, −Momentum, −Decay | `chngnphong/paper-table4-p1t` | key_5 | ✅ Xong | 00:30 → 00:31 → 04:43 | 1 | LMM 127,6/133,2/129,1 · Linear 113,6/118,9/113,7 · −Conv 145,2/150,4/144,2 · −Momentum 132,6/138,3/139,8 · −Decay 123,3/128,5/124,8 (ppl 1K/2K/4K, test) | LMM 27,0 · Linear 28,5 · −Conv 28,7 · −Momentum 29,0 · −Decay 29,0 | **◐ Thuận một phần** | Hạng của mình: Linear < MAG < MAL < MAC < −Decay < −Persistent < LMM < −Momentum < −Conv / paper: MAG < MAL < MAC < LMM < −Persistent < Linear < −Conv < −Momentum < −Decay → 25/36 cặp cùng thứ tự với paper (9 biến thể đã có). XONG 04:43 (θ 0,01 + clip + đọc theo token). ppl 1K: LMM 127,6 · Linear 113,6 · −Conv 145,2 · −Momentum 132,6 · −Decay 123,3 (p1k đọc đầu chunk: 137,2 / 126,1 / 177,3 / 133,7 / 128,7). Đọc theo token giúp mọi biến thể bộ nhớ thuần (−5 đến −32 ppl; −Conv nhiều nhất vì trước đây chỉ conv cho ngữ cảnh gần). LMM > −Momentum thuận paper, nhưng Linear (113,6) vẫn tốt hơn LMM, thậm chí nhỉnh hơn MAG → ngược paper ở quy mô 30M token. |
| Bảng 4 ablation p2 (θ ≤ 0,01 + clip + đọc bộ nhớ theo token) — −Persistent, MAC, MAG, MAL | `nguyenphanthanhan/paper-table4-p2t` | key_3 | ✅ Xong | 00:30 → 00:31 → 04:24 | 1 | −Persistent 127,3/133,6/129,4 · MAC 118,8/122,8/119,2 · MAG 114,4/120,0/114,8 · MAL 115,6/121,2/116,8 (ppl 1K/2K/4K, test) | −Persistent 27,6 · MAC 26,7 · MAG 25,7 · MAL 25,9 | **◐ Thuận một phần** | Hạng của mình: Linear < MAG < MAL < MAC < −Decay < −Persistent < LMM < −Momentum < −Conv / paper: MAG < MAL < MAC < LMM < −Persistent < Linear < −Conv < −Momentum < −Decay → 25/36 cặp cùng thứ tự với paper (9 biến thể đã có). XONG 04:24 (θ 0,01 + clip + đọc theo token). ppl 1K: MAG 114,4 · MAL 115,6 · MAC 118,8 · −Persistent 127,3 (p2k: 114,4 / 116,2 / 117,7 / 133,3). Chỉ biến thể bộ nhớ thuần cải thiện (−6); hybrid gần như không đổi vì attention đã cho ngữ cảnh gần. Thứ tự 4 biến thể vẫn khớp paper. |
| Bảng 10 MAD — LMM Selective Copy, bộ nhớ đọc theo token trong chunk (sửa lỗi) | `hoaiphan1978/paper-selcopy-tr` | key | ✅ Xong | 00:23 → 00:24 → 02:58 | 1 |  |  | **⏳ Chưa có kết quả** | XONG 02:58 — SỬA LỖI THÀNH CÔNG: LMM Selective Copy 52,8% → 99,995% (val 100% từ epoch 60, wd 0). Nguyên nhân cũ: đọc bộ nhớ bằng trọng số đầu chunk → 16 vị trí trả lời (input giống hệt) trong cùng chunk ra cùng đầu ra (trần ≈ 56%). Đọc bằng M_t cộng dồn trong chunk (paper mục 3.2) → ngang TTT-LMM 99,8 · MAL 100 · paper 99,4. |
| Bảng 4 ablation p1 (θ ≤ 0,01 + clip grad bộ nhớ) — LMM, Linear, −Conv, −Momentum, −Decay | `nguynphanthnhanswd6/paper-table4-p1k` | key_2 | ✅ Xong | 22:05 → 22:06 → 01:22 | 1 | LMM 137,2/143,1/140,4 · Linear 126,1/132,2/130,3 · −Conv 177,3/184,8/177,1 · −Momentum 133,7/139,7/146,0 · −Decay 128,7/133,3/129,5 (ppl 1K/2K/4K, test) | LMM 27,0 · Linear 28,5 · −Conv 28,7 · −Momentum 29,0 · −Decay 29,0 | **◐ Thuận một phần** | Hạng của mình: Linear < MAG < MAL < MAC < −Decay < −Persistent < LMM < −Momentum < −Conv / paper: MAG < MAL < MAC < LMM < −Persistent < Linear < −Conv < −Momentum < −Decay → 25/36 cặp cùng thứ tự với paper (9 biến thể đã có) |
| Bảng 4 ablation p2 (θ ≤ 0,01 + clip grad bộ nhớ) — −Persistent, MAC, MAG, MAL | `tungtran2902/paper-table4-p2k-a122223` | key_4 | ✅ Xong | 22:23 → 22:24 → 01:27 | 4 (paper-table4-p2k: ⏳ Chờ GPU, paper-table4-p2k-a122210: ⏳ Chờ GPU, paper-table4-p2k-a122217: ⏳ Chờ GPU) | −Persistent 133,3/139,9/138,2 · MAC 117,7/121,8/116,8 · MAG 114,4/120,0/115,2 · MAL 116,2/121,1/116,3 (ppl 1K/2K/4K, test) | −Persistent 27,6 · MAC 26,7 · MAG 25,7 · MAL 25,9 | **◐ Thuận một phần** | Hạng của mình: Linear < MAG < MAL < MAC < −Decay < −Persistent < LMM < −Momentum < −Conv / paper: MAG < MAL < MAC < LMM < −Persistent < Linear < −Conv < −Momentum < −Decay → 25/36 cặp cùng thứ tự với paper (9 biến thể đã có) |
| Bảng 4 kiểm chứng quy mô — LMM, Linear, −Decay, 90M token, tới 8K | `chngnphong/paper-table4-scale-a122044` | key_5 | ✅ Xong | 20:44 → 21:27 → 02:17 | 2 (paper-table4-scale-a122030: ⏳ Chờ GPU, paper-table4-scale-a122037: ⏳ Chờ GPU, paper-table4-scale-clip-a122039: ⏳ Chờ GPU) | LMM 89,9/109,3/104,8/112,3 · Linear 85,8/105,2/116,6/156,7 · −Decay 87,9/107,5/101,1/104,4 (ppl 1K/2K/4K, test) | LMM 27,0 · Linear 28,5 · −Decay 29,0 | **◐ Thuận một phần** | Hạng của mình: Linear < MAG < MAL < MAC < −Decay < −Persistent < LMM < −Momentum < −Conv / paper: MAG < MAL < MAC < LMM < −Persistent < Linear < −Conv < −Momentum < −Decay → 25/36 cặp cùng thứ tự với paper (9 biến thể đã có). XONG 02:17 (90M token, θ 0,01 + clip, đọc đầu chunk). ppl test 1K/2K/4K/8K: LMM 89,9/109,3/104,8/112,3 · Linear 85,8/105,2/116,6/156,7 · −Decay 87,9/107,5/101,1/104,4. Ngữ cảnh dài: LMM (bộ nhớ sâu) vượt Linear rõ ở 4K (−10%) và 8K (−28%) → THUẬN paper (bộ nhớ sâu có lợi khi chuỗi dài); ngữ cảnh ngắn 1K–2K Linear vẫn nhỉnh hơn. −Decay vẫn tốt nhất ở 4K/8K → ngược paper (paper: bỏ decay tệ hơn). Chờ bản đọc theo token. |
| Chẩn đoán Hình 3 — như trên nhưng có clip grad trạng thái bộ nhớ theo chunk | `tungtran2902/paper-grad-depth-clip` | key_4 | ✅ Xong | 20:39 → 20:40 → 22:05 | 1 |  |  | **⏳ Chưa có kết quả** | KẾT QUẢ (22:06): clip chặn được bùng nổ — 0 bước NaN/inf ở mọi cấu hình (trước: 21–117 bước), grad norm lớn nhất từ 1e18–1e19 còn ≤ 1,4e5 (θ 0,1) và ≤ 2e3 (θ 0,01). Loss sau 200 bước với θ 0,01: L_M 1/2/3/4 = 6,34/6,34/6,35/6,33 (trước: 6,34/6,36/6,72/6,92) → bộ nhớ sâu không còn thua L_M 1. Đã chạy lại Hình 3 (fig3-r), Bảng 4 (p1k, p2k) và Bảng 4 quy mô lớn với --mem_grad_clip 1.0. |

Kết luận tự động: Bảng 10 — Thuận nếu bằng/hơn Transformer (của mình) ở ≥5/6 tác vụ (paper: Titans ≥ Transformer), một phần nếu 2–4; Bảng 4 — theo tỉ lệ cặp biến thể cùng thứ tự với paper (≥85% thuận, ≥50% một phần); Hình 3 — sâu hơn có cho ppl thấp hơn ở mọi độ dài không. Một số dòng chốt tay sau khi phân tích (VERDICT trong status_md.py).

Ghi chú: Bảng 10 chỉ chạy mức dễ nhất của mỗi tác vụ (paper lấy trung bình mọi mức khó) nên chỉ so thứ hạng. Bảng 4: mô hình ~20M tham số, 30M token (paper ≥170M, 15B token) nên ppl cao hơn paper ~4–5 lần; chỉ so thứ hạng.

## Bảng chi tiết từng mục — update

Chỉ ghi **bản mới nhất** của mỗi mục, sau 3 bản sửa: trần lr bộ nhớ θ ≤ 0,01 (titans-pytorch), clip grad trạng thái bộ nhớ theo chunk, và **đọc bộ nhớ theo token trong chunk** (M_t cộng dồn, paper mục 3.2). Các bản trước, kèm lịch sử, ở [STATUS_OLD.md](STATUS_OLD.md).

### Tổng kết

| Mục | Bản mới nhất | Kết quả của mình | Paper | Kết luận |
|---|---|---|---|---|
| Bảng 10 — MAD | LMM 200 epoch + đọc theo token | LMM ≥ Transformer ở 5/6 tác vụ (chỉ Fuzzy thấp hơn: 84,8 vs 95,6) | Titans ≥ Transformer ở mọi tác vụ | ✅ Thuận (5/6) |
| Bảng 4 — ablation | 30M token, đọc theo token | 25/36 cặp cùng thứ tự; hybrid > LMM, −Conv tệ nhất; nhưng Linear tốt nhất | LMM tốt hơn mọi biến thể bỏ thành phần | ◐ Một phần |
| Bảng 4 — quy mô | 90M token, đọc theo token | Linear tốt hơn LMM ở mọi độ dài (1K 79,0 vs 85,3; 8K 95,4 vs 102,6) | LMM > Linear (PPL và long context) | ❌ Ngược |
| Hình 3 — độ sâu L_M | 25M token, đọc theo token | PPL@1K L_M 1→4: 69,9 / 82,6 / 95,5 / 101,0 | Càng sâu càng tốt | ❌ Ngược |
| Sửa lỗi đọc bộ nhớ | Selective Copy, LMM | 52,8 → 100,0 | Titans 99,4 | ✅ Thuận |

### Bảng 10 — MAD (độ chính xác %, test)

**Của mình** (mức dễ nhất của mỗi tác vụ, d128 × 2 lớp, bản mới nhất của mỗi mô hình):

| Mô hình | Compression | ICR | Noisy ICR | Fuzzy ICR | Selective Copy | Memorization |
|---|---|---|---|---|---|---|
| Transformer (50 epoch) | 66,9 | 100,0 | 100,0 | 95,6 | 100,0 | 100,0 |
| SWA (50 epoch, đối chứng) | 66,9 | 99,3 | 98,5 | 16,7 | 29,1 | 100,0 |
| Titans LMM (200 epoch, đọc theo token) | 85,8 | 100,0 | 100,0 | 84,8 | 99,9 | 100,0 |
| MAL (50 epoch, đọc theo token) | 74,6 | 100,0 | 100,0 | 59,0 | 100,0 | 100,0 |
| TTT-LMM (200 epoch, đối chứng) | 81,4 | 100,0 | 100,0 | 58,0 | 99,9 | 99,9 |

**Paper** (trung bình mọi mức khó; ICR và Noisy ICR chung một cột):

| Mô hình | Compression | (Noisy) ICR | Fuzzy ICR | Selective Copy | Memorization |
|---|---|---|---|---|---|
| Transformer | 49,4 | 100,0 | 48,2 | 95,9 | 83,8 |
| Gated DeltaNet | 44,8 | 100,0 | 32,5 | 96,2 | 81,7 |
| Titans (LMM) | 49,6 | 100,0 | 49,7 | 99,4 | 83,5 |

_Ghi chú:_ mình chạy mức dễ nhất, paper lấy trung bình mọi mức khó → chỉ so thứ hạng, không so số tuyệt đối. MAL đọc theo token có Fuzzy 59,0 (bản đọc đầu chunk 77,3) — 1 seed, Fuzzy là tác vụ dao động nhất.

**So sánh các mô hình (của mình trái, paper phải):**

![t10](charts/t10.png)

**Titans LMM qua các bản sửa (xám: bản cũ; cam: bản mới nhất; vạch đứt: Transformer):**

![t10_lmm](charts/t10_lmm.png)

### Bảng 4 — Ablation (language modeling)

**Của mình** (ppl test, ~20M tham số, 30M token FineWeb-Edu, θ 0,01 + clip + đọc theo token):

| Biến thể | PPL 1K | PPL 2K | PPL 4K | Hạng của mình | PPL paper | Hạng paper |
|---|---|---|---|---|---|---|
| LMM | 127,6 | 133,2 | 129,1 | 7 | 27,01 | 4 |
| MAC | 118,8 | 122,8 | 119,2 | 4 | 26,67 | 3 |
| MAG | 114,4 | 120,0 | 114,8 | 2 | 25,70 | 1 |
| MAL | 115,6 | 121,2 | 116,8 | 3 | 25,91 | 2 |
| Linear | 113,6 | 118,9 | 113,7 | 1 | 28,49 | 6 |
| −Conv | 145,2 | 150,4 | 144,2 | 9 | 28,73 | 7 |
| −Momentum | 132,6 | 138,3 | 139,8 | 8 | 28,98 | 8 |
| −Decay | 123,3 | 128,5 | 124,8 | 5 | 29,04 | 9 |
| −Persistent | 127,3 | 133,6 | 129,4 | 6 | 27,63 | 5 |

25/36 cặp biến thể cùng thứ tự với paper. Thuận: hybrid (MAG, MAL, MAC) tốt hơn LMM thuần; bỏ Conv tệ nhất; LMM tốt hơn −Momentum. Ngược: Linear và −Decay tốt hơn LMM đầy đủ ở 30M token (xem mục quy mô).

![Đồ thị Bảng 4](charts/t4.png)

### Bảng 4 — kiểm chứng quy mô (90M token, tới 8K)

**Của mình** (90M token, đọc theo token, θ 0,01 + clip):

| Biến thể | PPL 1K | PPL 2K | PPL 4K | PPL 8K |
|---|---|---|---|---|
| LMM | 85,3 | 107,3 | 102,5 | 102,6 |
| Linear | 79,0 | 100,4 | 95,1 | 95,4 |
| −Decay | 83,5 | 102,4 | 96,6 | 103,3 |

**Paper** (Table 4):

| Biến thể | PPL ↓ | Long context acc ↑ |
|---|---|---|
| LMM | 27,01 | 92,68 |
| Linear | 28,49 | 85,34 |
| −Decay | 29,04 | 85,60 |

![Đồ thị Bảng 4 quy mô](charts/t4_scale.png)

### Hình 3 — Độ sâu bộ nhớ L_M

**Của mình** (LMM d256 × 4 lớp, 25M token The Pile, θ 0,01 + clip + đọc theo token, ppl test):

| L_M | PPL 1K | PPL 2K | PPL 4K | PPL 8K |
|---|---|---|---|---|
| 1 | 69,9 | 72,5 | 66,7 | 78,1 |
| 2 | 82,6 | 88,7 | 81,1 | 94,8 |
| 3 | 95,5 | 105,5 | 96,9 | 112,3 |
| 4 | 101,0 | 113,7 | 104,4 | 119,3 |

**Paper** (Figure 3a, 170M; đọc bằng mắt):

| L_M | 2K | 4K | 8K | 16K | 32K |
|---|---|---|---|---|---|
| 1 | ~16,0 | ~15,9 | ~15,8 | ~15,9 | ~16,1 |
| 2 | ~15,5 | ~15,4 | ~15,3 | ~15,4 | ~15,5 |
| 3 | ~15,3 | ~15,2 | ~15,2 | ~15,2 | ~15,3 |
| 4 | ~15,3 | ~15,2 | ~15,2 | ~15,2 | ~15,3 |

Ngược paper: bản mới nhất ổn định và đơn điệu, nhưng càng sâu ppl càng cao. Bộ nhớ sâu học chậm hơn và chưa bắt kịp sau 25M token (paper: 170M–760M tham số, nhiều token hơn hẳn).

![fig3_shape](charts/fig3_shape.png)

![fig3](charts/fig3.png)

### Chẩn đoán và sửa lỗi bộ nhớ

Paper không có số liệu tương ứng (đây là kiểm tra cài đặt của mình), nên chỉ có số của mình.

**1. Bùng nổ grad theo độ sâu** (θ 0,01, lr 1e-3, 200 bước, dữ liệu tổng hợp):

| L_M | Grad lớn nhất (không clip) | Bước NaN/inf | Grad lớn nhất (clip) | Loss cuối không clip → clip |
|---|---|---|---|---|
| 1 | 2,2e00 | 0 | 9 | 6,34 → 6,34 |
| 2 | 4,0e18 | 1 | 113 | 6,36 → 6,34 |
| 3 | 1,4e19 | 22 | 2056 | 6,72 → 6,35 |
| 4 | 1,7e19 | 117 | 1816 | 6,92 → 6,33 |

![Chẩn đoán grad](charts/grad_depth.png)

**2. Đọc bộ nhớ theo token trong chunk** — trước đây mọi token trong chunk đọc chung trọng số đầu chunk, nên 16 vị trí trả lời của Selective Copy (input giống hệt) nhận cùng đầu ra (trần ≈ 56%):

| Tác vụ (LMM) | Đọc đầu chunk | Đọc theo token | Paper (Titans) |
|---|---|---|---|
| Selective Copy | 52,8 | 100,0 | 99,4 |
| Fuzzy ICR (200 epoch) | 61,5 | 84,8 | 49,7 |

## Kết quả các bản cũ

Các bản chạy trước khi sửa cách đọc bộ nhớ (đến hết 12/12), kèm bảng và đồ thị so với paper: xem [STATUS_OLD.md](STATUS_OLD.md).

