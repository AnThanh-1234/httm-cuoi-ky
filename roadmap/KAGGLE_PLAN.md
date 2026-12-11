# Kế hoạch chạy Kaggle: các thực nghiệm tái hiện paper

Ngày lập: 11/12/2026 (thứ Sáu). Notebook nằm trong `roadmap/kaggle/paper_*.ipynb`, sinh từ `build_notebooks.py`.

## 1. Giới hạn của Kaggle

| Giới hạn | Giá trị | Ảnh hưởng tới kế hoạch |
|---|---|---|
| Quota GPU | khoảng 30 giờ mỗi tuần mỗi tài khoản, reset hằng tuần | Mỗi tài khoản chỉ nhận tối đa ~24 giờ việc, giữ ~20% dự phòng |
| Số phiên GPU chạy cùng lúc | 2 mỗi tài khoản | Mỗi tài khoản chạy 2 notebook song song |
| Thời gian tối đa một phiên | 12 giờ | Notebook nào cũng phải xong dưới ~11 giờ |
| Dataset riêng tư | chỉ dùng được trong tài khoản sở hữu | `titans-paper-ckpts` phải upload vào đúng tài khoản chạy fig9 |

Trước mỗi đợt, dùng `kaggle quota -v` với token của từng tài khoản để xem số giờ còn lại và thời điểm reset.
Có thể đối chiếu với trang Quotas của Kaggle trước khi phân việc theo mục 4.

## 2. Quota còn lại của ba tài khoản (`kaggle quota -v`, tối 11/12)

| Key trong `.env` | Tài khoản | Còn lại | Nhận tối đa (chừa ~2 giờ dự phòng) |
|---|---|---|---|
| `kaggle_key` | hoaiphan1978 | **5,91 giờ** | ~3 giờ: 1 việc ngắn |
| `kaggle_key_2` | nguynphanthnhanswd6 | **21,45 giờ** | ~19 giờ |
| `kaggle_key_3` | nguyenphanthanhan | **30 giờ** | ~25 giờ, phần dư dùng cho việc dự bị |

Tổng còn **56 giờ**. Tám notebook không phụ thuộc Modal cần khoảng 48 giờ theo ước tính giữa, 55 giờ theo cận trên.
Nếu dồn hết vào tuần này thì gần như không còn dự phòng, nên kế hoạch dưới đây:
- tuần này chạy 7 việc;
- `paper_table10_mal` để dự bị: chỉ chạy nếu key_3 còn dư đủ giờ, nếu không thì dời sang sau khi quota reset;
- `paper_fig9_babilong` chờ checkpoint từ Modal và chạy sau khi reset.

## 3. Danh sách việc

| Notebook | Thực nghiệm paper | Ước tính (T4) | Phụ thuộc |
|---|---|---|---|
| `paper_table4_p1` | Bảng 4 ablation: lmm, lmm_linear, lmm_noconv, lmm_nomom, lmm_nodecay | 6–8 giờ | không |
| `paper_table4_p2` | Bảng 4 ablation: lmm_nopersist, mac_lm, mag, mal | 6–8 giờ | không |
| `paper_fig3_depth` | Hình 3/7: độ sâu bộ nhớ L_M = 1..4 trên The Pile | 7–9 giờ | không |
| `paper_table10_lmm` | Bảng 10 MAD: LMM | 6–8 giờ | không |
| `paper_table10_mal` | Bảng 10 MAD: MAL | 6–8 giờ | không |
| `paper_table10_ttt_lmm` | Bảng 10 MAD: TTT | 6–8 giờ | không |
| `paper_table10_transformer` | Bảng 10 MAD: Transformer | 2–3 giờ | không |
| `paper_table10_swa` | Bảng 10 MAD: SWA | 2–3 giờ | không |
| `paper_fig9_babilong` | Hình 9b: BABILong fine-tune | 8–10 giờ | **cần checkpoint `mac_lm`, `mal` từ Modal** |

## 4. Lịch chạy

Nguyên tắc chia:
- Hai notebook chạy song song đều trừ quota, nên tổng giờ của mọi việc trên một tài khoản phải nhỏ hơn quota còn lại.
- Khi Kaggle hết quota giữa chừng, phiên bị dừng và mất kết quả. Vì vậy luôn chừa khoảng 2 giờ.
- Việc dài đi trước. Việc ngắn hoặc việc dự bị chỉ chạy sau, khi đã biết thời gian thật của các việc trước.

### Đợt 1: chạy ngay hôm nay, thứ Sáu 11/12

| Tài khoản (còn) | Slot 1 | Slot 2 | Tổng cận trên | Dư |
|---|---|---|---|---|
| key_3 (30 giờ) | `paper_fig3_depth` (7–9 giờ) | `paper_table10_lmm` (6–8 giờ), xong thì chạy `paper_table10_ttt_lmm` (6–8 giờ) | 25 giờ | ~5 giờ |
| key_2 (21 giờ) | `paper_table4_p1` (6–8 giờ) | `paper_table4_p2` (6–8 giờ) | 16 giờ | ~5 giờ |
| key_1 (5 giờ) | `paper_table10_swa` (2–3 giờ) | để trống | 3 giờ | ~2 giờ |

Thời gian thực: key_3 khoảng 16 giờ (slot 2 chạy 2 việc nối tiếp), key_2 khoảng 8 giờ, key_1 khoảng 3 giờ.

`watch.py` (mục 9) chỉ gửi việc mới khi quota ≥ 2 giờ + cận trên của việc mới + cận trên của các việc đang chạy. Cách
tính này cộng trùng phần giờ các việc đang chạy đã tiêu, nên khá thận trọng. Vì vậy trên key_3, `paper_table10_ttt_lmm`
nhiều khả năng chỉ được gửi sau khi **cả** fig3 và lmm xong, thay vì nối ngay sau lmm. Tổng thời gian thực có thể kéo
lên khoảng 17–18 giờ, nhưng không vượt quota.

Ở key_1 chỉ chạy một việc. Nếu chạy cả transformer và swa song song, cận trên là 6 giờ, vượt quota 5 giờ.

### Đợt 1b: lấp chỗ quota còn dư (sau khi đợt 1 xong, xem lại trang Quotas)

| Tài khoản | Việc | Điều kiện |
|---|---|---|
| key_2 | `paper_table10_transformer` (2–3 giờ) | quota còn ≥ 4 giờ (dự kiến còn ~5–9 giờ) |
| key_3 | `paper_table10_mal` (6–8 giờ) | quota còn ≥ 10 giờ, tức các việc trước chạy nhanh hơn cận trên. Nếu không đủ thì dời sang đợt 2 |

### Đợt 2: sau khi quota reset (xem ngày reset trên trang Quotas)

| Tài khoản | Việc | Giờ |
|---|---|---|
| key_1 (quota mới, ~30 giờ) | `paper_table10_mal` nếu đợt 1b chưa chạy được | 6–8 giờ |
| tài khoản còn nhiều quota nhất | `paper_fig9_babilong`, **chỉ khi Modal đã có checkpoint** | 8–10 giờ |
| mọi tài khoản | chạy lại các việc lỗi ở đợt 1 | tuỳ việc |

Chuẩn bị cho fig9:
1. Tải `mac_lm/ckpt_best.pt`, `mal/ckpt_best.pt` và `tokenizer.json` từ volume Modal `titans-paper` (lệnh ở mục 7).
2. Upload thành dataset riêng tư `titans-paper-ckpts` **trên chính tài khoản sẽ chạy fig9**.
3. Thêm dataset đó vào `dataset_sources` của notebook.

fig9 có thể chạm sát giới hạn 12 giờ. Nếu đợt chạy đầu cho thấy quá 11 giờ, giảm `--steps` từ 3000 xuống 2000.

### Việc chạy lại khi lỗi

- Nếu ô smoke ("Chạy thử (bắt lỗi trước)") lỗi, notebook dừng trong vài phút và gần như không tốn quota. Sửa code, build
  lại notebook rồi push lại.
- Nếu lỗi giữa chừng ở việc dài, chạy lại trên tài khoản còn dư giờ nhất, không nhất thiết là tài khoản cũ. Nếu tuần này
  không còn tài khoản nào đủ giờ, dời sang đợt 2.

## 5. Cách push một notebook

Notebook `.ipynb` chưa có `kernel-metadata.json`, nên mỗi lần push cần tạo một thư mục tạm chứa notebook và metadata.
Token chỉ truyền qua biến môi trường, không in ra màn hình.

```bash
# Chạy từ thư mục gốc repo.
# KEY = kaggle_key | kaggle_key_2 | kaggle_key_3
# USER = username của tài khoản đó
# NB = tên notebook không có .ipynb, ví dụ paper_table4_p1
KEY=kaggle_key_3; USER=<username>; NB=paper_fig3_depth
SLUG=$(echo "$NB" | tr '_' '-')
DIR=$(mktemp -d); cp "roadmap/kaggle/$NB.ipynb" "$DIR/"
cat > "$DIR/kernel-metadata.json" <<EOF
{
  "id": "$USER/$SLUG",
  "title": "$SLUG",
  "code_file": "$NB.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": [],
  "competition_sources": [],
  "kernel_sources": []
}
EOF
v=$(grep "^$KEY=" .env | head -1 | cut -d= -f2- | tr -d '\r" ')
PYTHONIOENCODING=utf-8 KAGGLE_API_TOKEN="$v" kaggle kernels push -p "$DIR" --accelerator NvidiaTeslaT4 -t 39600
```

- Với fig9, đặt `"dataset_sources": ["<username>/titans-paper-ckpts"]`.
- `--accelerator NvidiaTeslaT4` chọn GPU T4; `-t 39600` giới hạn phiên 11 giờ, để không chạm mốc 12 giờ.

## 6. Theo dõi và lấy kết quả

```bash
# Trạng thái: xem sau ~10 phút để chắc ô smoke đã qua
PYTHONIOENCODING=utf-8 KAGGLE_API_TOKEN="$v" kaggle kernels status "$USER/$SLUG"

# Tải output sau khi xong (file JSON kết quả và log)
mkdir -p results/kaggle/$NB
PYTHONIOENCODING=utf-8 KAGGLE_API_TOKEN="$v" kaggle kernels output "$USER/$SLUG" -p results/kaggle/$NB
```

Mỗi notebook ghi file kết quả ở `/kaggle/working/paper_<tên>.json`. Bảng 4 và Bảng 10 báo cáo trên tập test, với cấu hình
hoặc checkpoint được chọn theo val. Khi tải về, kiểm tra trong JSON có `eval_split: "test"` và thông tin bước hoặc cấu
hình đã chọn.

## 7. Việc nên chạy trên Modal (H100)

Chỉ đưa lên Modal các việc ở cỡ paper 170M: 12 lớp, d768, chuỗi 4K, tokenizer Llama 2, FineWeb-Edu. Các việc này
T4 trên Kaggle không kham nổi, vì:
- bộ nhớ T4 16 GB không đủ cho 170M với chuỗi 4K;
- một phiên Kaggle chỉ được 12 giờ, không đủ để train hàng trăm triệu token;
- Bảng 1 và Bảng 2 cần chính các checkpoint đó;
- fig9 trên Kaggle cũng cần checkpoint từ đây.

Mọi lệnh nằm trong `roadmap/modal_app.py`.

| Thứ tự | Lệnh | Thực nghiệm paper | Tài nguyên | Chi phí ước tính | Vì sao không chạy Kaggle |
|---|---|---|---|---|---|
| 1 | `modal run roadmap/modal_app.py --stage prep` | Dữ liệu: FineWeb-Edu 1,5B token, tokenizer Llama 2, chia train/val/test | CPU | khoảng 1 USD | Token hoá 1,5B token mất vài giờ CPU và cần lưu lâu dài trên volume để các bước sau dùng lại |
| 2 | `modal run roadmap/modal_app.py --stage probe` | Đo tok/s từng mô hình để chia ngân sách | H100, vài phút | dưới 1 USD | Phải đo đúng trên H100 thì mới tính được số token cho bước train |
| 3 | `modal run --detach roadmap/modal_app.py --stage train --budget-usd 20` | Pretrain 5 mô hình transformer, lmm, mac_lm, mag, mal ở cỡ 170M | H100, tối đa 8 giờ mỗi mô hình, có resume | theo `--budget-usd` (mặc định 20) | Đây là phần nặng nhất. T4 vừa thiếu bộ nhớ vừa chậm hơn H100 khoảng 10 lần |
| 4 | `modal run --detach roadmap/modal_app.py --stage eval` | **Bảng 1** (PPL Wiki/LMB và 7 task commonsense qua lm-eval-harness) và **Bảng 2** (RULER S-NIAH 1/2/3, 2K–16K), cùng PPL theo độ dài trên tập test | H100, tối đa 3 giờ mỗi mô hình | khoảng 3–5 USD | Đánh giá checkpoint 170M với ngữ cảnh 16K quá chậm trên T4, và checkpoint đang nằm trên volume Modal |
| 5 | `modal run roadmap/modal_app.py --stage throughput` | **Hình 8, Hình 10** (tok/s theo độ dài 2K–16K) | H100, dưới 1 giờ | khoảng 1 USD | Paper đo trên GPU lớn; số đo trên T4 không so được với paper |

Với 30 USD, chia khoảng 1 + 1 + 20 + 5 + 1 = 28 USD.

**Rủi ro:** mỗi mô hình chỉ train được khoảng 0,1–0,2B token. Khi đó Bảng 2 (RULER) rất có thể vẫn ra 0%, còn Bảng 1
chỉ hơi trên mức đoán ngẫu nhiên. Muốn mỗi mô hình có khoảng 1B token thì cần khoảng 150–300 USD (xem `PAPER_REPRO.md`
mục 5). Sau khi chạy `probe`, lấy tok/s đo được để tính lại số tiền chính xác.

**Nối sang Kaggle fig9:** sau bước 3, tải checkpoint và tokenizer về rồi upload thành dataset `titans-paper-ckpts`
(xem đợt 2 ở mục 4):

```bash
modal volume get titans-paper runs/mac_lm/ckpt_best.pt  ckpts/mac_lm/ckpt_best.pt
modal volume get titans-paper runs/mal/ckpt_best.pt     ckpts/mal/ckpt_best.pt
modal volume get titans-paper data/fineweb_llama2/tokenizer.json ckpts/tokenizer.json
```

**Không nên chạy trên Modal:** Bảng 4, Bảng 10, Hình 3 và fig9. Đây là các mô hình nhỏ (d256), chạy vừa trong một phiên
T4 dưới 12 giờ và đã có notebook Kaggle miễn phí. Chạy chúng trên Modal chỉ làm hao ngân sách dành cho bước train 170M.

## 8. Checklist mỗi đợt

- [ ] Xem quota còn lại và thời điểm reset của từng tài khoản bằng `kaggle quota -v`.
- [ ] Đối chiếu với bảng mục 4. Nếu tài khoản thiếu giờ, đổi việc sang tài khoản khác hoặc bỏ việc ngắn.
- [ ] Push 2 notebook mỗi tài khoản, không hơn.
- [ ] Sau ~10 phút, kiểm tra status: ô smoke qua thì để chạy tiếp; lỗi thì sửa rồi push lại.
- [ ] Khi xong, tải output về `results/kaggle/<notebook>/` và ghi vào bảng kết quả.

## 9. Nhật ký triển khai ngày 11/12/2026

- CLI xác nhận ba tài khoản còn lần lượt 5,91; 21,45; 30,00 giờ GPU. `kaggle_key_3` thuộc `nguyenphanthanhan`. Lần reset tiếp theo lúc 07:00 ngày 12/12 theo giờ Việt Nam.
- Đợt đầu đã gửi riêng tư trên T4 gồm SWA, Table 4 p1, Table 4 p2, Fig. 3 và MAD LMM. Tiến trình theo dõi đã gửi thêm TTT-LMM khi một slot được giải phóng.
- Lượt MAD LMM đầu tiên lỗi ở smoke vì bộ sinh recall sạch dành nhầm 16 token cho nhiễu, làm tập khóa rỗng. Đã đặt `noise_vocab_size=0` cho recall sạch, kiểm tra bộ sinh trên đủ sáu tác vụ và build lại năm notebook MAD. Tiến trình gửi lại khi có slot và quota nếu bản cũ gặp đúng lỗi này.
- Trạng thái từng phiên bản nằm trong `.kaggle-demo/paper-plan-1211/state.json`. Báo cáo JSON, log, biểu đồ và CSV được tải về `results/kaggle/<notebook>/` khi job hoàn tất.
