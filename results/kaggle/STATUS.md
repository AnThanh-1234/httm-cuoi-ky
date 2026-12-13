# Tiến độ tái hiện paper Titans trên Kaggle

Cập nhật tự động bởi `.kaggle-demo/paper-plan-1211/watch.py` lúc 12/12/2026 18:07 (giờ VN). Số liệu "của mình" lấy từ JSON trong `results/kaggle/`.

Quota GPU còn lại: key (hoaiphan1978) 12.6h · key_2 (nguynphanthnhanswd6) 22.3h · key_3 (nguyenphanthanhan) 25.4h · key_4 (tungtran2902) 27.2h · key_5 (chngnphong) 29.2h · key_6 (thanh70kg) 43.0h

| Thí nghiệm | Kernel hiện tại | TK | Trạng thái | Push → chạy → xong | Lần thử (gần nhất) | Kết quả của mình | Paper | Kết luận | Nhận xét so với paper |
|---|---|---|---|---|---|---|---|---|---|
| Bảng 10 MAD — SWA (đối chứng) | `hoaiphan1978/paper-table10-swa` | key | ✅ Xong |  | 1 | Comp 66,9 · ICR 99,3 · Noisy 98,5 · Fuzzy 16,7 · SelCopy 29,1 · Mem 100,0 | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **— Đối chứng (không có trong paper)** | ≥ Transformer (của mình) ở 2/6: Comp, Mem. Không có trong paper. Cửa sổ 32 token: kém hẳn ở Fuzzy/SelCopy → đúng điểm yếu paper muốn bộ nhớ bù. |
| Bảng 10 MAD — Transformer | `hoaiphan1978/paper-table10-transformer` | key | ✅ Xong |  | 1 | Comp 66,9 · ICR 100,0 · Noisy 100,0 · Fuzzy 95,6 · SelCopy 100,0 · Mem 100,0 | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **— Mốc so sánh** | Chạy mức dễ nhất của mỗi tác vụ (paper lấy trung bình mọi mức khó) nên số cao hơn paper; chỉ so thứ hạng. |
| Bảng 10 MAD — Titans LMM | `nguyenphanthanhan/paper-table10-lmm` | key_3 | ✅ Xong |  | 1 | Comp 58,6 · ICR 97,9 · Noisy 97,3 · Fuzzy 56,0 · SelCopy 52,8 · Mem 9,7 | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **◐ Thuận một phần (recall thuận; Mem/Fuzzy/SelCopy chưa bằng Transformer, Mem do thiết lập)** | ≥ Transformer (của mình) ở 0/6: không; hơn SWA ở Fuzzy, SelCopy. Memorization 9,7% là do thiết lập: 50 epoch (mad-lab 200) + conv khởi tạo đồng nhất. Probe: 200 epoch hoặc conv ngẫu nhiên → 100% (ngang Transformer, thuận paper). |
| Bảng 10 MAD — TTT-LMM (đối chứng) | `nguyenphanthanhan/paper-table10-ttt-lmm` | key_3 | ✅ Xong |  | 1 | Comp 62,1 · ICR 100,0 · Noisy 100,0 · Fuzzy 52,6 · SelCopy 99,8 · Mem 35,7 | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **— Đối chứng (không có trong paper)** | ≥ Transformer (của mình) ở 3/6: ICR, Noisy, SelCopy; hơn SWA ở ICR, Noisy, Fuzzy, SelCopy. Không có trong paper (đối chứng TTT). Mem 35,7% cùng nguyên nhân với LMM (probe: 200 epoch → 98,8%). |
| Bảng 10 MAD — MAL | `hoaiphan1978/paper-table10-mal` | key | ✅ Xong | 16:25 | 1 | Comp 71,0 · ICR 100,0 · Noisy 100,0 · Fuzzy 77,3 · SelCopy 100,0 · Mem 100,0 | Transformer 49,4·100·48,2·95,9·83,8 / Titans 49,6·100·49,7·99,4·83,5 (Comp·ICR·Fuzzy·SelCopy·Mem) | **✅ Thuận paper** | ≥ Transformer (của mình) ở 5/6: Comp, ICR, Noisy, SelCopy, Mem; hơn SWA ở Comp, ICR, Noisy, Fuzzy, SelCopy |
| Bảng 4 ablation p1 — LMM, Linear, −Conv, −Momentum, −Decay | `tungtran2902/paper-table4-p1-a121527` | key_4 | 🔄 Đang chạy | 15:27 → 15:28 | 5 (paper-table4-p1-a121513: ⏳ Chờ GPU, paper-table4-p1-a121518: ⏳ Chờ GPU, paper-table4-p1-a121521: ⏳ Chờ GPU) | — |  | **⏳ Chưa có kết quả** | Lịch sử: r2 (key_2) treo khi thoát prepare_data 10 giờ → bị huỷ ở 11 giờ (đã sửa os._exit); r3/r4 xoá để sửa giới hạn biên dịch lại torch.compile; r5 (key_4), r6 (key_6) bị huỷ khi đang chờ GPU (không rõ lý do). |
| Bảng 4 ablation p2 — −Persistent, MAC (bản cũ), MAG, MAL | `hoaiphan1978/paper-table4-p2-a121627` | key | 🔄 Đang chạy | 16:27 → 16:28 | 2 (?: ✅ Xong, paper-table4-p2-r2: ⏳ Chờ GPU) | −Persistent 140,2/143,8/138,4 · MAC 142,0/148,8/140,3 · MAG 115,2/120,9/113,6 · MAL 120,8/124,8/118,3 (ppl 1K/2K/4K, test) | −Persistent 27,6 · MAC 26,7 · MAG 25,7 · MAL 25,9 | **◐ Thuận một phần** | Hạng của mình: MAG < MAC < MAL < −Persistent / paper: MAG < MAL < MAC < −Persistent → 5/6 cặp cùng thứ tự với paper (4 biến thể đã có). Thứ hạng MAG > MAL > LMM khớp paper. MAC (bản cũ) xếp cuối do code sai công thức (ghi h thay vì y_t), đã viết lại. Số đang hiện là lần 1 (θ ≤ 0,1, lưu ở cap0.1/). 16:21: chạy lại r2 (key_3) với θ ≤ 0,01 và MAC mới; khi xong sẽ thay số. |
| Bảng 4 — MAC viết lại đúng pt. 21–25 | `chngnphong/paper-table4-mac-r5` | key_5 | ✅ Xong | 16:21 → 16:22 → 17:08 | 1 (paper-table4-mac-a121538: ⏳ Chờ GPU, paper-table4-mac-a121538: ⏳ Chờ GPU, paper-table4-mac: ✅ Xong) | MAC 117,9/122,5/118,5 (ppl 1K/2K/4K, test) | MAC 26,7 | **◐ Thuận một phần** | Hạng của mình: MAG < MAC < MAL < −Persistent / paper: MAG < MAL < MAC < −Persistent → 5/6 cặp cùng thứ tự với paper (4 biến thể đã có). So trực tiếp với LMM/MAG/MAL của p2 (cùng dữ liệu, cùng 30M token). Lịch sử: bản key_1 treo ở prepare_data, r2 xoá (sửa compile), r3 (key_4) bị huỷ, r4 (key_5) chờ quá lâu, tự push lại 7 lần (a…) đều không được cấp GPU. 15:41 12/12: bạn chạy tay ở thanh70kg/paper-table4-mac (đang RUNNING); watcher chỉ theo dõi và tải kết quả, không push lại. KẾT QUẢ 16:01: HỎNG — val loss bước 183 = 10,74 (≥ đoán ngẫu nhiên), sau đó NaN; ppl test ≈ 44.700. Nguyên nhân (thử trên CPU): trần lr bộ nhớ θ ≤ 0,1 quá cao → grad lan ngược qua vòng cập nhật bộ nhớ nổ 1e6–1e19, tới inf thì clip_grad_norm biến tham số thành NaN. θ ≤ 0,01 (mặc định titans-pytorch) thì ổn định. JSON lỗi để ở results/kaggle/paper_table4_mac/nan_cap0.1/. 16:21: chạy lại r5 (key_5) với --inner_lr_cap 0.01 + bỏ bước có grad inf/NaN. 17:08 XONG: train ổn định (val loss giảm đều 5,94 → 4,63, 0 bước bị bỏ, 43 phút), ppl 117,9 — từ cuối bảng lên hạng 2 (sau MAG). Lưu ý: MAG/MAL/−Persistent đang so là p2 lần 1 (θ 0,1); số so cùng θ 0,01 chờ p2-r2. |
| Hình 3 — độ sâu bộ nhớ L_M = 1..4 | `nguynphanthnhanswd6/paper-fig3-depth` | key_2 | 🔄 Đang chạy |  | 1 | — | Chỉ có biểu đồ: L_M lớn hơn → ppl thấp hơn ở mọi độ dài | **⏳ Chưa có kết quả** | Lần 1 (lr 1e-3): L_M=4 ra NaN. Lần 2 (lr 5e-4 cho L_M 3–4): train xong, val ppl 104/138/348/1580, crash ở bước đánh giá (giới hạn biên dịch lại, đã sửa). Paper: sâu hơn → ppl thấp hơn. |
| Bảng 4 ablation p1 (bản θ ≤ 0,01) — LMM, Linear, −Conv, −Momentum, −Decay | `nguyenphanthanhan/paper-table4-p1c-a121628` | key_3 | 🔄 Đang chạy | 16:28 → 16:28 | 2 (paper-table4-p1c: ⏳ Chờ GPU) | — |  | **⏳ Chưa có kết quả** | Bản sao p1 với trần lr bộ nhớ θ ≤ 0,01 (p1 gốc dùng 0,1 dễ nổ grad), cùng thiết lập với p2-r2 và MAC-r5. |
| Hình 3 (bản θ ≤ 0,01, lr 1e-3 mọi độ sâu) — L_M = 1..4 | `thanh70kg/paper-fig3-depth-c-a121632` | key_6 | 🔄 Đang chạy | 16:32 → 16:33 | 3 (paper-fig3-depth-c: ⏳ Chờ GPU, paper-fig3-depth-c-a121628: ⏳ Chờ GPU) | — |  | **⏳ Chưa có kết quả** | Bản sao fig3 với θ ≤ 0,01 và lr 1e-3 cho mọi độ sâu. Kiểm tra xem kết quả 'càng sâu càng tệ' của fig3 gốc có phải do mất ổn định θ ≤ 0,1 không. |
| Chẩn đoán memorization của LMM (Bảng 10) | `thanh70kg/paper-mem-probe-r3` | key_6 | ✅ Xong |  | 1 | lmm:50:1e-3=3,9% · lmm:200:1e-3=100,0% · lmm:200:1e-3:no_ttl=100,0% · lmm:50:1e-3:conv_rand=100,0% · lmm:200:1e-3:conv_rand=100,0% · ttt_lmm:200:1e-3=98,8% · ttt_lmm:50:1e-3:conv_rand=100,0% · mal:200:1e-3=100,0% · mal:50:1e-3:conv_rand=100,0% · transformer:50:1e-3=100,0% | Titans LMM 83,5 / Transformer 83,8 (Memorization) | **✅ Thuận paper (đúng giao thức mad-lab: LMM = Transformer = 100%)** | LMM 50 epoch thấp; 200 epoch (giao thức mad-lab) hoặc conv khởi tạo ngẫu nhiên → 100%. |

Kết luận tự động: Bảng 10 — Thuận nếu bằng/hơn Transformer (của mình) ở ≥5/6 tác vụ (paper: Titans ≥ Transformer), một phần nếu 2–4; Bảng 4 — theo tỉ lệ cặp biến thể cùng thứ tự với paper (≥85% thuận, ≥50% một phần); Hình 3 — sâu hơn có cho ppl thấp hơn ở mọi độ dài không. Một số dòng chốt tay sau khi phân tích (VERDICT trong status_md.py).

Ghi chú: Bảng 10 chỉ chạy mức dễ nhất của mỗi tác vụ (paper lấy trung bình mọi mức khó) nên chỉ so thứ hạng. Bảng 4: mô hình ~20M tham số, 30M token (paper ≥170M, 15B token) nên ppl cao hơn paper ~4–5 lần; chỉ so thứ hạng.

## Bảng chi tiết từng mục

### Bảng 10 — MAD (độ chính xác %, test)

**Của mình** (mức dễ nhất của mỗi tác vụ, 50 epoch, d128 × 2 lớp):

| Mô hình | Compression | ICR | Noisy ICR | Fuzzy ICR | Selective Copy | Memorization |
|---|---|---|---|---|---|---|
| Transformer | 66,9 | 100,0 | 100,0 | 95,6 | 100,0 | 100,0 |
| SWA | 66,9 | 99,3 | 98,5 | 16,7 | 29,1 | 100,0 |
| Titans LMM | 58,6 | 97,9 | 97,3 | 56,0 | 52,8 | 9,7 |
| MAL | 71,0 | 100,0 | 100,0 | 77,3 | 100,0 | 100,0 |
| TTT-LMM | 62,1 | 100,0 | 100,0 | 52,6 | 99,8 | 35,7 |

**Paper** (trung bình mọi mức khó; ICR và Noisy ICR chung một cột):

| Mô hình | Compression | (Noisy) ICR | Fuzzy ICR | Selective Copy | Memorization |
|---|---|---|---|---|---|
| Transformer | 49,4 | 100,0 | 48,2 | 95,9 | 83,8 |
| Gated DeltaNet | 44,8 | 100,0 | 32,5 | 96,2 | 81,7 |
| Titans (LMM) | 49,6 | 100,0 | 49,7 | 99,4 | 83,5 |

Ảnh gốc trong paper (Table 10, trang 38 của 5479_Titans_Learning_to_Memori.pdf):

![Table 10](paper_figs/paper_table10.png)


### Bảng 4 — Ablation (language modeling)

**Của mình** (ppl test, ~20M tham số, 30M token FineWeb-Edu; MAC mới thay MAC cũ khi có):

| Biến thể | PPL 1K | PPL 2K | PPL 4K | Hạng (1K) |
|---|---|---|---|---|
| LMM | ⏳ | ⏳ | ⏳ |  |
| MAC | 117,9 | 122,5 | 118,5 | 2 |
| MAG | 115,2 | 120,9 | 113,6 | 1 |
| MAL | 120,8 | 124,8 | 118,3 | 3 |
| Linear | ⏳ | ⏳ | ⏳ |  |
| −Conv | ⏳ | ⏳ | ⏳ |  |
| −Momentum | ⏳ | ⏳ | ⏳ |  |
| −Decay | ⏳ | ⏳ | ⏳ |  |
| −Persistent | 140,2 | 143,8 | 138,4 | 4 |

**Paper** (mô hình ≥170M tham số, 15B token):

| Biến thể | PPL ↓ | Suy luận acc ↑ | Long context acc ↑ | Hạng PPL |
|---|---|---|---|---|
| LMM | 27,01 | 47,83 | 92,68 | 4 |
| MAC | 26,67 | 48,65 | 97,95 | 3 |
| MAG | 25,70 | 48,60 | 96,70 | 1 |
| MAL | 25,91 | 47,87 | 96,91 | 2 |
| Linear | 28,49 | 46,97 | 85,34 | 6 |
| −Conv | 28,73 | 45,82 | 90,28 | 7 |
| −Momentum | 28,98 | 45,49 | 87,12 | 8 |
| −Decay | 29,04 | 45,11 | 85,60 | 9 |
| −Persistent | 27,63 | 46,35 | 92,49 | 5 |

Ảnh gốc trong paper (Table 4, trang 10 của 5479_Titans_Learning_to_Memori.pdf):

![Table 4](paper_figs/paper_table4.png)


### Hình 3 — Độ sâu bộ nhớ L_M

**Của mình** (lần 2, số lấy từ log vì bước đánh giá crash; lần 3 đang chạy):

| L_M | lr | Val ppl | PPL 1K | PPL 2K | PPL 4K | PPL 8K |
|---|---|---|---|---|---|---|
| 1 | 1e-3 | 104 | 80,0 | 85,7 | 77,8 | 90,4 |
| 2 | 1e-3 | 138 | 103,7 | 113,7 | 104,2 | 120,2 |
| 3 | 5e-4 | 348 | (chưa đo) | (chưa đo) | (chưa đo) | (chưa đo) |
| 4 | 5e-4 | 1580 | (chưa đo) | (chưa đo) | (chưa đo) | (chưa đo) |

**Paper** (chỉ có biểu đồ; 170M/360M/760M tham số, The Pile):

| L_M | 2K | 4K | 8K | 16K | 32K | Xu hướng |
|---|---|---|---|---|---|---|
| 1 | ~16,0 | ~15,9 | ~15,8 | ~15,9 | ~16,1 | cao nhất |
| 2 | ~15,5 | ~15,4 | ~15,3 | ~15,4 | ~15,5 | thấp hơn L_M = 1 |
| 3 | ~15,3 | ~15,2 | ~15,2 | ~15,2 | ~15,3 | thấp hơn L_M = 2 |
| 4 | ~15,3 | ~15,2 | ~15,2 | ~15,2 | ~15,3 | thấp nhất (ngang L_M = 3 ở 170M; tách rõ ở 360M/760M) |

Số đọc từ hình (a) 170M tham số (gần cỡ của mình nhất), chỉ là ước lượng bằng mắt.

Ảnh gốc trong paper (Figure 3, trang 9 của 5479_Titans_Learning_to_Memori.pdf):

![Figure 3](paper_figs/paper_fig3.png)


### Chẩn đoán Memorization (Bảng 10)

**Của mình** (dữ liệu tự sinh cùng định dạng mad-lab):

| Cấu hình (model:epoch:lr[:patch]) | Test | Epoch tốt nhất |
|---|---|---|
| lmm:50:1e-3 | 3,9% | 50 |
| lmm:200:1e-3 | 100,0% | 100 |
| lmm:200:1e-3:no_ttl | 100,0% | 80 |
| lmm:50:1e-3:conv_rand | 100,0% | 25 |
| lmm:200:1e-3:conv_rand | 100,0% | 40 |
| ttt_lmm:200:1e-3 | 98,8% | 200 |
| ttt_lmm:50:1e-3:conv_rand | 100,0% | 40 |
| mal:200:1e-3 | 100,0% | 40 |
| mal:50:1e-3:conv_rand | 100,0% | 25 |
| transformer:50:1e-3 | 100,0% | 40 |

**Paper** (cột Memorization của Bảng 10):

| Mô hình | Memorization |
|---|---|
| Transformer | 83,8 |
| Gated DeltaNet | 81,7 |
| Titans (LMM) | 83,5 |

Ảnh gốc trong paper (Table 10, trang 38 của 5479_Titans_Learning_to_Memori.pdf):

![Table 10](paper_figs/paper_table10.png)

