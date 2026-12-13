# Memory Lab — kiểm tra truy xuất

Ứng dụng web tiếng Việt để so sánh khả năng xếp hạng đáp án của Qwen thuần (`window`), Qwen với toàn bộ ngữ cảnh (`full`) và các memory adapter (`titans`, `ttt_linear`, tùy chọn `ttt_mlp`). Tên gọi luôn chỉ adapter trên backbone Qwen đóng băng, không phải Titans/TTT end-to-end.

## Chạy ứng dụng

Cần Python 3.11+, Node.js và npm. Tại thư mục `web/`:

```sh
uv venv .venv312 --python 3.12
# Windows
uv pip install --python .venv312/Scripts/python.exe -r backend/requirements.txt
# macOS/Linux: uv pip install --python .venv312/bin/python -r backend/requirements.txt
cd frontend && npm install && cd ..
```

Chạy giao diện và API cùng lúc:

```sh
MOCK=1 make dev
```

Trên PowerShell:

```powershell
$env:MOCK="1"
make dev
```

Vite chạy ở <http://localhost:5173>, FastAPI ở <http://localhost:8000>. Vite chuyển tiếp `/api` tới backend. Chế độ `MOCK=1` tạo điểm số xác định để thử luồng giao diện, luôn có banner đỏ và **không phải kết quả mô hình**.

## Chạy với Qwen và checkpoint

Đặt các checkpoint vào `models/` (thư mục đã được giữ khỏi Git), rồi cài thêm phụ thuộc mô hình bằng `pip install -r backend/requirements-models.txt`:

- `titans_v3.pt`, `titans_v2.pt` hoặc `titans_vi_memory.pt` (ưu tiên theo thứ tự này)
- `ttt_linear_v3.pt`, `ttt_linear_v2.pt` hoặc `ttt_linear_vi_memory.pt`
- tùy chọn `ttt_mlp_v2.pt`

Sau khi cache backbone Qwen, có thể chạy offline:

```sh
MOCK=0 make dev
```

Thiết lập `DEVICE=cuda` hoặc `DEVICE=cpu`, `MODELS_DIR`, `BACKBONE` và `OFFLINE=1` nếu cần. Lần khởi tạo đầu có thể tải Qwen từ Hugging Face. API sẽ báo lỗi rõ nếu thiếu gói phụ thuộc, backbone hoặc checkpoint.

## Chạy lại FactMix trên một tài khoản Kaggle khác

1. Tải [notebook train và xuất báo cáo](reference/notebooks/titans_factmix_retrieval_run.ipynb).
2. Tạo một dataset Kaggle riêng tư bằng hai tệp [`data_vi.pt`](https://github.com/AnThanh-1234/httm-cuoi-ky/raw/fad3bef2ef5dd10d5f5f430206ae17461f813f04/result/titans/data_vi.pt) (99 MB) và [`titans_vi_memory.pt`](https://github.com/AnThanh-1234/httm-cuoi-ky/raw/fad3bef2ef5dd10d5f5f430206ae17461f813f04/result/titans/ckpt_titans/titans_vi_memory.pt) (7,6 MB). Hai tệp nằm trong lịch sử repo (commit `fad3bef`), không còn trên nhánh main; bấm link để tải. Giữ nguyên tên hai tệp.
3. Import notebook vào Kaggle, bấm **Add Input** để gắn dataset vừa tạo, bật **Internet**, rồi chọn **Save Version → Save & Run All** với GPU T4 hoặc GPU tương đương có sẵn.
4. Khi Kaggle báo **Complete**, tải Output. Các tệp chính gồm `titans_factmix_candidate.pt`, `eval_factmix_candidate.json`, `factmix_ab_summary.csv` và `web_case_731.csv`. Báo cáo A/B so sánh với checkpoint Titans gốc ở năm khoảng cách.

Notebook dùng tài khoản và dataset của người chạy. Các tệp QA, tập validation và test được tạo hoặc nạp trong notebook. Lượt train đầy đủ có ngân sách tối đa 3.000 bước.

## Notebook S-NIAH v3 (Bước A, Bước B)

Mã nguồn các notebook này không còn trên nhánh main (main chỉ giữ code của 3 thí nghiệm); bản đầy đủ nằm ở thư mục [`notebooks/`](https://github.com/AnThanh-1234/httm-cuoi-ky/tree/backup/main-truoc-gon-3tn/notebooks) của nhánh `backup/main-truoc-gon-3tn`: `notebooks/src/` là mã nguồn, `python notebooks/build.py` dựng `.ipynb` và chép vào thư mục kernel Kaggle.

1. **Bước A** · `titans_sniah_mechanism`: memory Titans đứng riêng (không Qwen) trên S-NIAH-PK/N/W và MK-NIAH ở 1K–16K token, có ablation như bảng 4 của paper (memory tuyến tính, bỏ momentum, bỏ weight decay, TTT-Linear, chỉ SWA). Output: `sniah_results.json`, `mech_trace.json`.
2. **Bước B** · `titans_qwen_sniah_v3` và `ttt_qwen_sniah_v3`: adapter v3 trên Qwen đóng băng, train trên mọi khoảng cách 0–7 segment, đánh giá S-NIAH tiếng Việt bằng top-1 và exact match. Output: `titans_v3.pt` / `ttt_linear_v3.pt` và `eval_{kind}_v3.json`.
3. **Bước A2** · `titans_sniah_a2` (2 kernel, chia 6 biến thể): ba phép thử mà paper dùng để giải thích lợi thế của Titans, gồm quét dung lượng MQAR, haystack văn bản thật và ghi đè giá trị. Ghép output bằng `python notebooks/merge_a2.py <p1.json> <p2.json>` để ra `docs/sniah_a2_results.json`.
4. Chép các file JSON vào `docs/` và checkpoint vào `models/`, rồi khởi động lại backend. Trang **Bằng chứng S-NIAH** hiển thị kết quả, còn trang **Kiểm tra truy xuất** tự dùng checkpoint v3.

## Build và kiểm tra

```sh
make build
make test
```

`make build` tạo frontend tĩnh ở `backend/static/`; khởi động lại backend để phục vụ bản build. `make test` chạy các kiểm thử tham chiếu và backend khi đã cài dependencies và có cấu hình checkpoint phù hợp.

## Tình trạng và giới hạn hiện tại

- Màn hình kiểm tra phiên, ingest có SSE, xếp hạng ứng viên, báo cáo JSON, các trang tổng quan/Kaggle/giới hạn và benchmark cơ bản đã được dựng.
- `MOCK=1` dùng bộ chấm giả lập xác định, không khởi tạo Qwen2 ngẫu nhiên nhỏ như yêu cầu mục tiêu; kết quả chỉ dùng thử giao diện/API.
- Backend benchmark tính accuracy, MRR, logP và bootstrap CI cho dữ liệu người dùng nhập. Cần bộ test held-out phù hợp để có kết luận; retrieval gate mặc định vẫn đóng.
- Titans v2 Phase 0 đã được nạp vào `models/titans_v2.pt`; smoke test CPU với Qwen2.5-0.5B và API thật đã chạy được. Kết quả fact-mix Kaggle nằm trong `docs/eval_v2.json`; retrieval gate vẫn đóng vì chưa có benchmark paired với window theo tiêu chí SPEC §8.
- Xuất báo cáo phiên JSON và benchmark CSV đã có. Xuất PNG, sinh tự do, lưu bản JSON phiên lên đĩa, và Playwright smoke chưa hoàn thiện.

Xem `docs/SPEC.md` làm nguồn yêu cầu và `docs/DECISIONS.md` để biết các quyết định/giới hạn triển khai.
