# Báo cáo sanity: TinyLlama + TTT-MLP / Titans memory adapter

> Cập nhật: 2026-11-29. **TRẠNG THÁI CUỐI: đã dừng theo yêu cầu, không chạy full 3000 bước. v1–v5 + v7 `fw_only` KHÔNG đạt; v6/v7 hybrid/v8/v9d hard sanity ĐẠT. Kết luận: `NeuralMemory`/`TTTMLP` fast-weight không tự nhớ được sự kiện; KV episodic tường minh thì có.**
> Đây là báo cáo kết quả + dự đoán nguyên nhân + hướng đi tiềm năng theo yêu cầu.

## 1. Mục tiêu và tiêu chí

Kiểm tra nhanh (`SANITY_ONLY=True`, 300 bước) xem cơ chế memory có **nhớ sự kiện thật** hay chỉ học prior tĩnh, trước khi quyết định train đầy đủ 3000 bước.

Tiêu chí gốc trong notebook:

- Loss đáp án (30 bước cuối) `< 0.8 × ln K = 0.8 × 3.912 ≈ 3.13` nats/token, với **đúng 1 token đáp án**.
- `memory − reset` trên validation `> 0.5` nats.
- Retrieval gate: `memory > window` **và** `memory > reset`, cận dưới CI 95% > 0 ở ít nhất 2 khoảng cách xa.

Tiêu chí bổ sung để tránh false positive (đã phát hiện trong quá trình chạy):

- Eval test cuối phải clear cache `_CACHE` giữa các checkpoint.
- Không được lặp token đáp án khi so loss với mức đoán mò `ln 50 = 3.912`.
- Loss LM Wikipedia của chế độ `memory` không xấu hơn base quá ~0.1–0.2 nats.
- **Chỉ dùng top-1/CI ghép cặp để kết luận; `logP(gold)` riêng lẻ có thể bị nhiễu prior.**

## 2. Kernel và artifact

| Phiên bản | Kernel Kaggle | Output local |
|---|---|---|
| v1 TTT | `thanh70kg/ttt-tinyllama-memory-sanity-300` | `result/kaggle/tinyllama_sanity/ttt/output` |
| v1 Titans | `thanh70kg/titans-tinyllama-memory-sanity-300` | `result/kaggle/tinyllama_sanity/titans/output` |
| v2 TTT | `thanh70kg/ttt-tinyllama-memory-sanity-v2-300` | `result/kaggle/tinyllama_sanity_v2/ttt/output` |
| v2 Titans | `thanh70kg/titans-tinyllama-memory-sanity-v2-300` | `result/kaggle/tinyllama_sanity_v2/titans/output` |
| v3 Titans | `thanh70kg/titans-tinyllama-memory-sanity-v3-300` | `result/kaggle/tinyllama_sanity_v3/titans/output` |
| Toy CPU (không LLM) | `thanh70kg/toy-neuralmemory-key-value-pairing-cpu` | `result/kaggle/toy_memory_pair/logs_v3.txt` |
| v4 Titans pair | `thanh70kg/titans-memory-sanity-v4-pair-300` | `result/kaggle/tinyllama_sanity_v4_pair/titans/output` |
| v5 Titans read+canary | `thanh70kg/titans-memory-sanity-v5-readcanary-300` | `result/kaggle/tinyllama_sanity_v5_readcanary/titans/output` |
| v6 KV episodic baseline | `thanh70kg/titans-memory-sanity-v6-kv-300` | `result/kaggle/tinyllama_sanity_v6_kv/titans/output` |
| v7 fast-weight + KV (có mode `fw_only`) | `thanh70kg/titans-memory-sanity-v7-hybrid-300` | `result/kaggle/tinyllama_sanity_v7_hybrid/titans/output` |
| v8 KV hard sanity | `thanh70kg/titans-memory-sanity-v8-hard-300` | `result/kaggle/tinyllama_sanity_v8_hard/titans/output` |
| v9 full 3000 (KV) — bị kẹt QUEUED, đã xóa | `thanh70kg/titans-memory-sanity-v9-full-3000` | — |
| v9b full 3000 (KV) — đã tắt theo yêu cầu | `thanh70kg/titans-memory-sanity-v9b-full-3000` | — |
| v9c hard sanity 300 (KV) — kẹt QUEUED, đã xóa | `thanh70kg/titans-memory-sanity-v9c-hard-300` | — |
| v9d hard sanity 300 (KV, chạy lại) | `thanh70kg/titans-memory-sanity-v9d-hard-300` | `result/kaggle/tinyllama_sanity_v9d_hard300/titans/output` |

Script tạo/patch: `result/kaggle/tinyllama_sanity/make_toy.py`, `make_v4.py`, `make_v5.py`, `make_v6.py`, `make_v7.py`, `make_v8.py`, `make_v9_full.py`, `make_v9b_full.py`, `make_v9c_hard300.py`, `make_v9d_hard300.py`, `patch_paired_common.py`.
Script phân tích: `result/kaggle/tinyllama_sanity/analyze_sanity.py`, `result/kaggle/tinyllama_sanity_v2/analyze_v2.py`, `result/kaggle/tinyllama_sanity_v3/analyze_v3.py`, `result/kaggle/tinyllama_sanity_v4_pair/analyze_v4.py`, `result/kaggle/tinyllama_sanity_v5_readcanary/analyze_v5.py`, `result/kaggle/tinyllama_sanity_v6_kv/analyze_v6.py`, `result/kaggle/tinyllama_sanity_v7_hybrid/analyze_v7.py`, `result/kaggle/tinyllama_sanity_v8_hard/analyze_v8.py`, `result/kaggle/tinyllama_sanity_v9_full/analyze_v9.py`, `result/kaggle/tinyllama_sanity_v9b_full/analyze_v9b.py`, `result/kaggle/tinyllama_sanity_v9c_hard300/analyze_v9c.py`, `result/kaggle/tinyllama_sanity_v9d_hard300/analyze_v9d.py`. Log v6: `result/kaggle/tinyllama_sanity_v6_kv/titans/logs_v1.txt` (lỗi), `logs_v3.txt` (chạy thành công).

File gốc trong `web/reference/notebooks/` **không bị sửa**; mọi thay đổi chỉ ở bản staged trên Kaggle. Cache fix đã push `--no-run` lên cả 2 kernel v2 (version 2).

## 3. Kết quả

Định dạng ô: `top-1 / logP(đáp án đúng)`. Random = 0.25. Test `id/clean`, `N_EVAL_ITEMS=100` (v2/v3).

### 3.1 v1 — siêu tham số nguyên bản (20 item)

| Memory | window | reset | memory | full | mem−window CI | mem−reset CI | answer loss cuối | wiki mem/base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TTT-MLP | 0.10 / −12.90 | 0.15 / −4.85 | 0.15 / −4.86 | 1.00 / −0.48 | `[-0.15,+0.25]` | `[0.00,0.00]` | 4.61 | 2.625 / 2.351 |
| Titans | 0.10 / −12.90 | 0.15 / −4.32 | 0.25 / −4.29 | 1.00 / −0.48 | `[-0.10,+0.40]` | `[-0.10,+0.30]` | 4.43 | 2.410 / 2.351 |

**Kết luận:** KHÔNG đạt. `reset` đã giảm loss mạnh dù memory rỗng → adapter học prior; `memory ≈ reset`.

### 3.2 v2 — tăng tín hiệu/ghi/đọc

`ANS_LAMBDA 3→12`, lặp answer 3 lần, chỉ answer được tính loss, khóa ghi trên câu hỏi, `TTT_BASE_LR 10→30`, `TITANS_INNER_LR_CAP 0.1→0.2`, `out std 0.02→0.1`, `gate 0.5→1.0`.

| Memory | window | reset | memory | full | mem−window CI | mem−reset CI | answer loss* | wiki mem/base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TTT-MLP | 0.18 / −12.78 | 0.28 / −4.66 | 0.28 / −4.65 | 1.00 / −0.35 | `[-0.01,+0.21]` | `[-0.03,+0.03]` | 1.53* | **5.98 / 2.351** |
| Titans | 0.18 / −12.78 | 0.32 / −4.42 | 0.35 / −4.36 | 1.00 / −0.35 | `[+0.05,+0.29]` | `[-0.01,+0.08]` | 1.53* | 2.476 / 2.351 |

`*` Loss thấp giả tạo do answer bị lặp 3 token; không so được với ngưỡng 3.13.

**False positive đã sửa:** log `[SANITY] memory-reset ≈ +2.73 => ĐẠT` nhưng eval cuối `+0.00`/`+0.03`. Do `_CACHE` không clear giữa step 100/200/300. Đã fix.

**Kết luận:** KHÔNG đạt. TTT hỏng LM nặng; Titans tốt hơn nhưng `memory > reset` vẫn không có ý nghĩa.

### 3.3 v3 — Titans, chặn shortcut prior (KẾT QUẢ CUỐI)

Thay đổi: `ANS_REPEAT=1` (loss so sánh được), `EVENT_REPEAT=3` (lặp sự kiện lúc ghi), `PRIOR_REG=2.0` (KL `reset || window` trên token đáp án), `out std=0.05`, `gate=0.7`, cache fix, eval `d=0,1,2`, bật gate ngay trong sanity.

Train: answer loss `8.003 → 4.334` (min 2.790). **Ngưỡng 3.13 → KHÔNG ĐẠT; thậm chí 4.334 > ln50 = 3.912**, tức tệ hơn đoán mò đều.

Test `id/clean`, 100 item:

| d | window | reset | memory | full | mem−window CI | mem−reset CI |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.18 / −12.78 | 0.27 / −9.55 | 0.30 / −4.65 | 1.00 / −0.35 | +0.12 `[+0.02,+0.22]` | +0.03 `[-0.07,+0.13]` |
| 1 | 0.18 / −12.78 | 0.27 / −9.55 | 0.34 / −4.65 | 1.00 / −0.50 | +0.16 `[+0.05,+0.27]` | +0.07 `[-0.03,+0.17]` |
| 2 | 0.18 / −12.78 | 0.27 / −9.55 | 0.30 / −4.66 | 1.00 / −0.63 | +0.12 `[+0.01,+0.23]` | +0.03 `[-0.08,+0.14]` |

- Retrieval gate: **CHƯA ĐẠT `[]`**.
- Wiki LM: `mem 2.3977 | reset 2.6854 | base 2.3513` → đường đọc v3 lành hơn hẳn v2 TTT, nhưng KL làm reset suy giảm.
- Log `[SANITY] memory-reset = +5.212` **là hiệu ứng giả tạo**, giải thích ngay dưới đây.

**Kết luận:** KHÔNG đạt, và **không cải thiện so với v2** về chỉ số quyết định (top-1 memory 0.30–0.34 so với 0.35 của v2; answer loss 4.33 so với 4.43 của v1 dù đã tăng `ANS_LAMBDA` 4 lần).

### 3.4 Bằng chứng memory không chứa thông tin sự kiện

Tương quan giữa `logP(gold)` của memory và của `full` (backbone thấy sự kiện trong cùng cửa sổ) trên 100 item:

| Phiên bản | corr(memory, full) | corr(reset, full) | corr(memory, reset) |
|---|---:|---:|---:|
| v2 | −0.127 | −0.105 | 0.955 |
| v3 | −0.107 | −0.246 | 0.349 |
| v4 pair | −0.111 | −0.110 | **0.984** |
| v5 read+canary | +0.057 | +0.071 | **0.992** |
| **v6 KV baseline (đạt)** | **+0.122** | +0.057 | **−0.241** |
| **v7 hybrid (đạt; fw_only thất bại)** | **+0.232** | — | −0.017 |

Nếu memory thật sự truy xuất sự kiện, `logP(memory)` phải **tăng cùng** `logP(full)` (khi đáp án dễ đoán từ sự kiện thì memory cũng phải tự tin hơn). Thực tế tương quan **âm** ở cả v2 và v3 → đường đọc không mang nội dung sự kiện.

**Vì sao v3 có `+5.212 nats` mà vẫn vô nghĩa:** KL chỉ áp lên `reset`, kéo `logP(reset)` từ −4.42 (v2) xuống −9.55 và wiki loss từ 2.47 lên 2.69. Trong khi `logP(memory)` gần như đứng yên (−4.36 → −4.65). Khoảng cách +4.9 nats tạo ra là do **đặt cọc bị làm yếu đi**, không phải memory giỏi lên. Top-1 chỉ nhích 0.27 → 0.30 (CI gồm 0). Đây là lý do top-1 + CI ghép cặp phải là chỉ số quyết định.

### 3.5 Toy test không LLM — cô lập lỗi ở cách dùng module

Chạy trên CPU Kaggle, 300 bước, 4 cặp key/value ngẫu nhiên, query bằng key, readout tuyến tính được train cùng; eval 200 episode × batch 16 (random = 0.25).

| Biến thể | Cách ghi vào `NeuralMemory` | top-1 / 4 |
|---|---|---:|
| control | không có memory | ~0.25 |
| `single` | key = value = cùng vector (**cách v1–v3 đang dùng**) | **0.2481** |
| `lookahead` | `store_with_lookahead_value=True` (key `t−1` → value `t`) | **0.2534** |
| `pair` | `qkv_receives_diff_views=True`, truyền riêng `(query, key_seq, value_seq)` | **0.3019** |

Kết luận: ở cấu hình `single`, dù readout được huấn luyện 300 bước, memory **không nhớ nổi cặp ngẫu nhiên nào** (0.2481 ≈ đoán mò). `lookahead` gần như vô dụng. Chỉ `pair` cho tín hiệu thật (~+5.2 điểm phần trăm, ~6.8σ so với 0.25). Vậy một phần nguyên nhân nằm ở **cách gọi module**, không chỉ ở backbone/hook.

Lưu ý: API `qkv_receives_diff_views` bắt buộc phải stack `(retrieve_seq, key_seq, value_seq)` ở dim 0 ở **mọi** lần gọi, kể cả segment đầu; nếu gọi `mem(h)` ở chế độ này sẽ lỗi `ValueError: not enough values to unpack` ngay bước 0 (đã gặp và sửa ở v4 version 2).

### 3.6 v4 — áp paired write vào full notebook (KHÔNG ĐẠT)

Thay đổi so với v3: `qkv_receives_diff_views=True`, key lấy từ `h[t−1]` / value từ `h[t]` (segment đầu tự shift), **tắt KL** (`PRIOR_REG=0`) để đo sạch hiệu ứng paired write.

Train: answer loss `7.83 → 4.47` (30 bước cuối) — **> 3.13 và > ln50 = 3.912**.

Test `id/clean`, 100 item:

| d | window | reset | memory | full | mem−window CI | mem−reset CI |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.18 / −12.78 | 0.24 / −4.56 | 0.26 / −4.45 | 1.00 / −0.35 | +0.08 `[−0.03,+0.19]` | +0.02 `[−0.03,+0.07]` |
| 1 | 0.18 / −12.78 | 0.24 / −4.56 | 0.25 / −4.49 | 1.00 / −0.50 | +0.07 `[−0.04,+0.18]` | +0.01 `[−0.03,+0.05]` |
| 2 | 0.18 / −12.78 | 0.24 / −4.56 | 0.26 / −4.51 | 1.00 / −0.63 | +0.08 `[−0.03,+0.19]` | +0.02 `[−0.02,+0.06]` |

- Retrieval gate: **CHƯA ĐẠT `[]`**.
- Wiki LM: `mem 2.3880 | reset 2.3856 | base 2.3513` → không hỏng LM, nhưng cũng không có lợi gì.
- `corr(memory, reset) = +0.984`: memory sau khi đọc sự kiện **gần như trùng memory rỗng**. Paired write có tác động rõ trong toy test nhưng **không transfer** sang backbone đóng băng + hook hiện tại.
- So v3: top-1 giảm 0.30–0.34 → 0.25–0.26; answer loss 4.33 → 4.47. Tắt KL không giúp; KL của v3 chỉ làm reset xấu đi chứ không che giấu lỗi.

**Kết luận:** KHÔNG đạt. Nguyên nhân không còn nằm ở API ghi của `NeuralMemory`, mà nằm ở **đường đọc/gradient**: tín hiệu sự kiện không đi vào `r` được đưa ngược vào hidden state.

### 3.7 v5 — supervised read + canary (KHÔNG ĐẠT, nhưng có tín hiệu yếu)

Giữ paired write của v4, tắt KL, thêm:

- `READ_SUP_LAMBDA=5.0`: khớp cosine giữa `read(token đáp án)` và `read(token sự kiện)` cùng doc (ev_read lấy trung bình các token có weight=0, detach làm target);
- `CANARY_P=0.5`: 50% sự kiện dùng đáp án nằm ngoài pool 50 từ (8 canary 1-token), distractor eval cũng lấy từ pool mở rộng (ln K = 4.060).

Train: answer loss `7.69 → 4.81` (30 bước cuối) — **> 3.13 và > ln50 = 3.912**.

Test `id/clean`, 100 item:

| d | window | reset | memory | full | mem−window CI | mem−reset CI |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.28 / −12.57 | 0.29 / −4.64 | 0.31 / −4.62 | 1.00 / −0.33 | +0.03 `[−0.11,+0.16]` | +0.02 `[−0.02,+0.06]` |
| 1 | 0.28 / −12.57 | 0.29 / −4.64 | 0.34 / −4.63 | 1.00 / −0.43 | +0.06 `[−0.08,+0.20]` | +0.05 `[+0.00,+0.10]` |
| 2 | 0.28 / −12.57 | 0.29 / −4.64 | 0.35 / −4.62 | 1.00 / −0.58 | +0.07 `[−0.06,+0.20]` | +0.06 `[+0.02,+0.11]` |

- Retrieval gate (sanity xét d=1,2): **CHƯA ĐẠT `[]`** — `mem−reset` dương ở d=2 (CI `[+0.02,+0.11]`) nhưng `mem−window` CI vẫn gồm 0.
- Wiki LM: `mem 2.3901 | reset 2.3879 | base 2.3513` → không hỏng LM.
- `corr(memory, full) = +0.057` — **lần đầu chuyển sang dương** (v2 −0.127, v3 −0.107, v4 −0.111), dù rất yếu. `corr(memory, reset) = +0.992` → read supervision cải thiện prior/shared adapter nhiều hơn là nội dung sự kiện riêng.
- So v4: top-1 memory 0.26 → 0.35 ở d=2, nhưng answer loss xấu đi 4.47 → 4.81 (canary khó hơn).

**Kết luận:** KHÔNG đạt ngưỡng; read supervision chỉ tạo tín hiệu nhỏ. Chuyển sang KV episodic baseline để kiểm chứng bản thân task/eval có học được không.

### 3.8 v6 — KV episodic memory tường minh (ĐẠT, baseline đối chứng)

Thay fast-weight bằng KV store: `key/val = Linear(h)` lấy 32 token cuối mỗi segment, `query = Linear(h)`, đọc bằng softmax-attention rồi inject `h2 = h + gate·out(r)`. Vẫn backbone đóng băng, cùng hook/cùng eval. **Không dùng `NeuralMemory`/`TTTMLP`.**

Train: answer loss `7.578 → 0.029` (30 bước cuối), thấp hơn cả ngưỡng 3.13 lẫn ln50 = 3.912; val `memory − reset = +11.913` nats, top-1 = 1.00.

Test `id/clean`, 100 item:

| d | window | reset | memory | full | mem−window CI | mem−reset CI |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.18 / −12.78 | 0.18 / −12.78 | **1.00 / −0.23** | 1.00 / −0.35 | +0.82 `[+0.74,+0.89]` | +0.82 `[+0.74,+0.89]` |
| 1 | 0.18 / −12.78 | 0.18 / −12.78 | **1.00 / −0.35** | 1.00 / −0.50 | +0.82 `[+0.74,+0.89]` | +0.82 `[+0.74,+0.89]` |
| 2 | 0.18 / −12.78 | 0.18 / −12.78 | **1.00 / −0.50** | 1.00 / −0.63 | +0.82 `[+0.74,+0.89]` | +0.82 `[+0.74,+0.89]` |

- Retrieval gate: **ĐẠT `['1','2']`** (≥2 khoảng cách, cận dưới CI dương rõ).
- Wiki LM: `mem 2.3762 | reset 2.4081 | base 2.3513` → chênh +0.0249, không hỏng LM.
- `corr(memory, full) = +0.122 > 0`; `corr(memory, reset) = −0.241` → memory mang tín hiệu **khác** với memory rỗng (đối lập hoàn toàn v4/v5: `+0.984/+0.992`).

**Kết luận:** task, dữ liệu, hook chung và cách đo đều tốt; riêng đường fast-weight Titans/TTT là nút thắt. Đây là baseline tích cực để đối chiếu, không phải bằng chứng NeuralMemory/TTTMLP nhớ được sự kiện.

### 3.9 v7 — fast-weight + KV song song, với ablation `fw_only` (ĐẠT hybrid; fast-weight vẫn KHÔNG nhớ)

Giữ nguyên v5 (paired write + read supervision + canary), thêm KV bank kiểu v6 chạy song song, rồi đặt `kv_gate = 0` trong eval để đo riêng đường fast-weight (`fw_only`). Train answer loss `7.744 → 0.097`.

Test `id/clean`, 100 item:

| d | window | reset | memory (hybrid) | **fw_only** | full | mem−reset CI |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.28 | 0.29 | **0.99** | 0.29 | 1.00 | `[+0.61,+0.79]` |
| 1 | 0.28 | 0.29 | **0.99** | 0.29 | 1.00 | `[+0.61,+0.79]` |
| 2 | 0.28 | 0.29 | **0.99** | 0.29 | 1.00 | `[+0.61,+0.79]` |

- Gate hybrid **ĐẠT `['1','2']`**; wiki `mem 2.3851 | reset 2.4484 | base 2.3513` (chênh +0.0338).
- `corr(memory, full) = +0.232` (tốt hơn v6), `corr(memory, reset) = −0.017`.
- **`fw_only` top-1 = 0.290, y hệt reset 0.290** ở cả 3 khoảng cách; logP(gold) `−13.0` so với `−0.5` của hybrid. Tắt KV bank là mất toàn bộ tín hiệu.

**Kết luận quyết định:** dù đã sửa ghi cặp key/value, supervised read, canary và thêm đường đọc mạnh kiểu attention, `NeuralMemory` fast-weight **vẫn không tự lưu được association**. Mọi tín hiệu truy xuất đến từ KV bank tường minh. Đây là câu trả lời dứt khoát cho câu hỏi ban đầu.

### 3.10 v8 — hard sanity (KV, điều kiện gần full): ĐẠT

Giữ cơ chế v6 nhưng bỏ các "phao" của sanity thường: `EVENT_REPEAT=1`, distractor 50%, `P_LONG=0.25`, `TBPTT=4`, distance `0/1/2/4/6`, 100 item, gate xét `2/4/6`.

| d | window | reset | memory | full | mem−win CI | mem−res CI |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.18 / −12.78 | 0.18 / −12.78 | **1.00 / −0.00** | 1.00 / −0.35 | `[+0.74,+0.89]` | `[+0.74,+0.89]` |
| 1 | 0.18 / −12.78 | 0.18 / −12.78 | **1.00 / −0.00** | 1.00 / −0.50 | `[+0.74,+0.89]` | `[+0.74,+0.89]` |
| 2 | 0.18 / −12.78 | 0.18 / −12.78 | **1.00 / −0.00** | 1.00 / −0.63 | `[+0.74,+0.89]` | `[+0.74,+0.89]` |
| 4 | 0.18 / −12.78 | 0.18 / −12.78 | **1.00 / −0.00** | 1.00 / −0.68 | `[+0.74,+0.89]` | `[+0.74,+0.89]` |
| 6 | 0.18 / −12.78 | 0.18 / −12.78 | **1.00 / −0.01** | 1.00 / −0.28 | `[+0.74,+0.89]` | `[+0.74,+0.89]` |

- Train answer loss `9.006 → 0.008`; val `memory − reset = +12.453`, top-1 1.00.
- Gate **ĐẠT `['2','4','6']`** (3/3 khoảng cách xa, cận dưới CI +0.74).
- Wiki: `mem 2.3823 | reset 2.4272 | base 2.3513` → +0.031 so với base, vẫn trong ngưỡng.
- `corr(mem, full)=+0.055`, `corr(mem, reset)=+0.111` (n=500). top-1 là chỉ số quyết định; `logP(gold)` của memory ~0 (gần chắc đúng) cao hơn cả `full` — hợp lý vì KV bank là tra cứu tường minh, không bị giới hạn bởi attention ngầm của backbone.

**Kết luận:** KV episodic memory vượt gate ngay trong điều kiện gần full (distance xa + distractor + không lặp sự kiện). Đủ căn cứ để chạy full 3000 bước với cơ chế này — tuy người dùng sau đó chọn **dừng ở 300 bước** (xem 3.11 và mục 7).

### 3.11 v9d — run cuối, hard sanity 300 bước (xác nhận lại v8)

Theo yêu cầu người dùng, **không chạy full 3000 bước**; chỉ chạy lại đúng cấu hình hard sanity 300 bước. Các lần push trước bị kẹt hàng đợi (`v9` QUEUED >1,5 h, `v9c` QUEUED ~70 phút) hoặc bị tắt theo yêu cầu (`v9b` đang chạy full) nên đã xóa; `v9d` push slug mới thì chạy ngay và `COMPLETE`.

Kết quả `id/clean`, 100 item (bằng chính xác v8 do cùng config/seed):

| d | window | reset | memory | full | mem−win CI | mem−res CI |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.18 / −12.78 | 0.18 / −12.78 | **1.00 / −0.00** | 1.00 / −0.35 | `[+0.740,+0.890]` | `[+0.740,+0.890]` |
| 1 | 0.18 / −12.78 | 0.18 / −12.78 | **1.00 / −0.00** | 1.00 / −0.50 | `[+0.740,+0.890]` | `[+0.740,+0.890]` |
| 2 | 0.18 / −12.78 | 0.18 / −12.78 | **1.00 / −0.00** | 1.00 / −0.63 | `[+0.740,+0.890]` | `[+0.740,+0.890]` |
| 4 | 0.18 / −12.78 | 0.18 / −12.78 | **1.00 / −0.00** | 1.00 / −0.68 | `[+0.740,+0.890]` | `[+0.740,+0.890]` |
| 6 | 0.18 / −12.78 | 0.18 / −12.78 | **1.00 / −0.01** | 1.00 / −0.28 | `[+0.740,+0.890]` | `[+0.740,+0.890]` |

- Answer loss `9.006 → 0.008`; gate **ĐẠT `['2','4','6']`**.
- Wiki: `mem 2.3823 | reset 2.4272 | base 2.3513` (+0.031 so với base).
- `corr(mem, full)=+0.055`, `corr(mem, reset)=+0.111` (n=500).
- Artifact: `result/kaggle/tinyllama_sanity_v9d_hard300/titans/output/`; script `make_v9d_hard300.py`, `analyze_v9d.py`, log `logs_v1.txt`.

## 4. Dự đoán lý do memory chưa học được

1. **Backbone đóng băng không tạo query có thể địa chỉ hóa fast-weight.** Hook chèn `r` vào hidden layer 11, nhưng `h` tại token đáp án được huấn luyện để *đoán từ*, không phải để *truy vấn memory*. Query projection (`out`) được học từ đầu với 22.26M tham số ngoài / 1.05M fast-weight; 600 sự kiện trong 300 bước là quá ít để định hình phép ánh xạ này.

2. **Memory vẫn là prior tĩnh, không phải nội dung sự kiện.** `corr(memory, full) < 0` ở cả v2/v3. Memory chỉ học “đáp án là một từ thường gặp trong pool 50 từ” (giống hệt reset v2), rồi được cộng thêm một độ lệch nhỏ.

3. **KL regularization đặt sai chỗ.** Phạt `reset` về `window` mà không phạt/đối chiếu `memory` → optimizer chọn cách dập đường đọc (làm reset xấu đi) thay vì ép memory mã hóa sự kiện. Hệ quả: answer loss tăng lên 4.33 (tệ hơn đoán mò) dù `ANS_LAMBDA=12`.

4. **Tín hiệu ghi bị pha loãng.** Sự kiện chỉ ~20 token (v3 lặp 3 lần → ~60) trong segment 256 token; phần còn lại là Wikipedia cũng đi qua writer của Titans. Chỉ vài chunk cuối mang thông tin đáp án, rồi phải cạnh tranh với momentum/decay.

5. **Sanity train quá hẹp so với eval.** `SANITY_ONLY` đặt `GROUP_DISTANCES=[0]`, `P_LONG=0`, `P_DISTRACTOR=0` → 300 bước chỉ thấy event ngay trước question, không có nhiễu. Eval lại hỏi ở `d=0,1,2` với 4 ứng viên. Không có tín hiệu dạy memory phân biệt gold với distractor hay giữ state qua nhiều segment.

6. **Meta-gradient qua chuỗi cập nhật fast-weight quá yếu.** Answer loss phải ngược qua nhiều lần inner-update để dạy `W_init`, projection, `out`, `gate`. Với inner LR bị cap 0.2 và clip 1.0, gradient tới outer params nhỏ; `out/gate` dễ bị kéo về “prior an toàn” hơn là “truy xuất”.

7. **Ngay cả khi có tín hiệu, eval không đủ nhạy để chứng minh.** 100 item cho CI top-1 ±0.1; cần movement >0.1 mới có ý nghĩa, trong khi hiệu ứng thật hiện tại ~0.03.

8. **Lỗi đo lường làm sai kết luận ở v2.** Cache bug khiến `[SANITY]` báo đạt dù test thật không đạt. Đây là lý do không tin dòng SANITY khi chưa kiểm tra eval cuối.

9. **Ghi key/value cùng một vector (đã chứng minh bằng toy test).** `NeuralMemory` mặc định tối ưu `‖M(k)−k‖²`; khi key và value trùng nhau nó chỉ học identity/prior, không mã hóa association. Truyền riêng key/value (`qkv_receives_diff_views=True`) là điều kiện cần để nhớ cặp. Tuy nhiên v4 cho thấy sửa riêng phần ghi **không đủ**: `corr(memory, reset)=0.984`, tức đường đọc vẫn không mang nội dung sự kiện.

## 5. Hướng đi tiềm năng

### A. Sửa cách đo trước khi sửa model (ưu tiên cao nhất)

1. Gate bắt buộc dùng **top-1 + CI ghép cặp**, cấm kết luận bằng `logP(gold)` riêng.
2. Áp KL **đối xứng** `(memory||window) + (reset||window)` hoặc đối chiếu trực tiếp `memory vs reset` trên cùng answer token — tránh baseline bị dập như v3.
3. Thêm **canary task**: đáp án là token ngẫu nhiên ngoài pool 50 từ → prior không thể đoán, memory phải nhớ thật mới giảm loss.
4. Luôn clear `_Cache`; eval ≥100 item, nhiều distance (0/1/2/4/6), điều kiện `wiki(memory) ≤ wiki(base)+0.1`.

### B. Cho memory mang nội dung sự kiện thật

1. **Supervised read**: contrastive/InfoNCE trên `r` — `r(query)` phải gần representation của event gold, xa event distractor. Hiện tại `r` hoàn toàn không bị giám sát trực tiếp.
2. **Trainable query projection** trước `mem_call`, hoặc **unfreeze 1–2 layer cuối** của backbone để `h` trở thành query tốt. Giữ 20 layer đầu đông để tiết kiệm VRAM.
3. **Key–value episodic memory rõ ràng**: ghi `(name, metal) → answer`, đọc bằng attention/softmax nhỏ, thay vì chỉ cộng `gate·out(r)` vào hidden. Đây là baseline rất mạnh và dễ kiểm chứng.
4. Ghi có kiểm soát: chỉ cho writer cập nhật ở chunk chứa sự kiện (event mask), freeze writer ở các chunk Wikipedia và sau sự kiện; tăng `EVENT_REPEAT`/đặt sự kiện ngay boundary của chunk.
5. Dùng **answer token làm reconstruction target** trong inner-update thay vì surprise self-supervised thuần.

### C. Tăng tín hiệu huấn luyện có kiểm soát

1. Train với `d=0,1,2` + distractor ngay từ sanity (bỏ `P_DISTRACTOR=0`), curriculum tăng dần distance.
2. Tách LR: LR cao cho memory writer/projection, LR thấp cho `out/gate`; warm-up writer riêng. Tăng `TITANS_INNER_LR_CAP` kèm clip norm và kiểm tra NaN.
3. Giảm tần suất eval trong train (chỉ eval cuối hoặc mỗi 150 bước) để dành ngân sách cho thêm bước — 300 bước hiện tại chủ yếu bị eval 100 item × 3 distance chiếm (~11 phút/300 bước).
4. Nếu vẫn dùng KL: `PRIOR_REG` thử `{0.5, 1, 4}` và **so sánh top-1**, không so logP.

### D. Nếu các hướng trên vẫn thất bại

1. Kết luận fast-weight adapter (TTT-MLP / Titans dạng hook) **không phù hợp** với bài toán này trên backbone đóng băng; chuyển sang retrieval-augmented explicit memory.
2. Đổi task sang canary token (đáp án ngoài prior) để tách bạch “nhớ” khỏi “đoán” — nếu vẫn không học thì vấn đề nằm ở đường dẫn gradient, không phải prior.
3. Huấn luyện end-to-end MAC/MAG/MAL của Titans thay vì chỉ adapter trên backbone freeze (tốn GPU hơn, cần cân nhắc quota).

## 6. Quyết định chạy full

**Quyết định cuối: dừng, không chạy `SANITY_ONLY=False`.** Người dùng yêu cầu chỉ chạy 300 bước rồi tổng hợp báo cáo; full 3000 bước không được thực hiện.

### Đối chiếu tiêu chí full

| Tiêu chí (phải đồng thời) | v4 / v5 Titans fast-weight | v6 KV explicit | v9d KV hard 300 |
|---|---|---|---|
| answer loss < 3.13 (1 token) | 4.47 / 4.81 ❌ | **0.029** ✅ | **0.008** ✅ |
| val `memory − reset` > 0.5 nats | ~0.01 (v3) ❌ | **+11.913** ✅ | **+12.453** ✅ |
| gate ≥2 distance, cận dưới CI > 0 | `[]` ❌ | **`['1','2']`, `[+0.74,+0.89]`** ✅ | **`['2','4','6']`, `[+0.740,+0.890]`** ✅ |
| `wiki(mem) ≤ wiki(base)+0.1` | +0.037 / +0.039 ✅ | **+0.0249** ✅ | **+0.031** ✅ |
| `corr(mem, full) > 0` | −0.111 / +0.057 ⚠️ | **+0.122** ✅ | **+0.055** ✅ |

Kết luận: **nếu dùng v6/v7 KV explicit làm cơ chế memory thì đã vượt mọi tiêu chí full.** V7 chứng minh thêm rằng ngay cả khi huấn luyện hybrid, đường fast-weight riêng biệt (`fw_only`) vẫn không nhớ — xem mục 3.9. Chạy full với `NeuralMemory`/`TTTMLP` fast-weight như hiện tại là vô nghĩa.

### Diễn biến quyết định (đã kết thúc)

1. V7: hybrid đạt nhưng `fw_only` (tắt KV) thất bại → fast-weight bị loại.
2. V8: hard sanity 300 bước, gate `['2','4','6']` → đạt.
3. Định chạy full 3000 (v9/v9b) nhưng người dùng sửa: **chỉ chạy 300 bước**.
4. Các lần chạy 300 bước bị kẹt hàng đợi: v9 (`QUEUED` >1,5 h) và v9c (`QUEUED` ~70 phút) → xóa; v9b (full, đang chạy) → tắt theo yêu cầu.
5. **V9d** (`thanh70kg/titans-memory-sanity-v9d-hard-300`) push slug mới, chạy ngay và **COMPLETE**; kết quả giống hệt v8 (xem 3.11). Dừng tại đây.

## 7. Tổng hợp cuối

**Câu trả lời cho câu hỏi ban đầu:** `NeuralMemory` / `TTTMLP` fast-weight ở dạng adapter trên backbone đóng băng **không nhớ cặp (key, value) / sự kiện thật** trong thiết lập này. Bằng chứng dứt khoát là v7: khi huấn luyện hybrid, `memory` đạt top-1 0.99 nhưng `fw_only` (đặt `kv_gate=0`) rơi về đúng mức reset 0.29. Ở v4/v5, `corr(memory, reset)` lần lượt là `+0.984/+0.992`, tức đường đọc gần như trùng memory rỗng.

**Điều chứng minh được:** task/eval/hook và dữ liệu là tốt. KV episodic tường minh (`key/val = Linear(h)` 32 token cuối mỗi segment, attention readout) học được association thật: v6, v7 hybrid, v8 và v9d đều đạt; v8/v9d ở điều kiện khó (distance 2/4/6, distractor 50%, không lặp sự kiện) vẫn top-1 1.00 với CI `[+0.740,+0.890]`, answer loss 0.008.

**Nguyên nhân chính (xem mục 4):** ghi key=value khiến module học identity/prior (đã sửa được trong toy test nhưng không transfer); backbone freeze không tạo query địa chỉ hóa được fast-weight; meta-gradient qua inner-update quá yếu; read path không mang nội dung sự kiện.

**Hướng đi nếu tiếp tục:** dùng KV episodic/retrieval-augmented memory làm cơ chế chính; hoặc huấn luyện end-to-end MAC/MAG/MAL thay vì adapter trên backbone freeze. Không nên dành thêm GPU cho fast-weight dạng hook hiện tại.

**Trạng thái artifacts:** output/script/log của mọi phiên bản v1–v9d vẫn còn trên local; các kernel bị kẹt hàng đợi đã xóa trên Kaggle. File gốc `web/reference/notebooks/` không sửa. Full 3000 bước **không chạy**.

Lịch sử version v6 (cùng slug, config không đổi):

- **v1**: ERROR ở backward đầu tiên — `element 0 of tensors does not require grad and does not have a grad_fn`. Hook chỉ ghi KV rồi `return output`, nên các nhóm TBPTT không chứa token đáp án không có module trainable nào trong graph (`group_loss` tách rời). Log: `result/kaggle/tinyllama_sanity_v6_kv/titans/logs_v1.txt`.
- **v2**: push trong lúc script debug đang lỗi trước `json.dump` → notebook giống hệt v1, lỗi y hệt (không phải thử nghiệm mới).
- **v3 (hiện tại)**: sửa hook thành **luôn đọc** như hook v4 (vẫn ghi KV khi `write_enabled`), đảm bảo mọi segment đều có đường gradient qua `query/out/gate`. Đã generate lại từ nguồn v4 và compile syntax trước khi push.
