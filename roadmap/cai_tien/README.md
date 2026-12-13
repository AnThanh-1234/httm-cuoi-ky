# Cải tiến Titans: bộ nhớ quên về M₀ (anchored forgetting)

Phần này là đề xuất của nhóm, tách khỏi phần tái hiện paper (TN1–TN3). Code tái hiện giữ nguyên. Cải tiến chỉ thay phép cập nhật
bộ nhớ, bật bằng biến thể có hậu tố `_anchor`.

## 1. Vấn đề

Paper cập nhật bộ nhớ dài hạn bằng cổng quên (phương trình 13–14):

```
M_t = (1 − α_t)·M_{t−1} + S_t
```

Khi α_t > 0, bộ nhớ bị kéo dần **về 0**. Nhưng trạng thái khởi đầu M₀ của bộ nhớ là trọng số **học được** (`FastNeuralMemory.W0`).
Nó chứa kiến thức nền học từ toàn bộ dữ liệu train, và bị co cùng hệ số ∏(1 − α) với phần mới ghi từ ngữ cảnh. Vì vậy một α
phải phục vụ hai mục tiêu ngược nhau:

- chuỗi dài cần α > 0 để dọn ngữ cảnh cũ;
- chuỗi ngắn cần α ≈ 0 để giữ M₀.

Bằng chứng từ TN2 (Bảng 4): bỏ hẳn cổng quên (−Decay) cho PPL tốt hơn LMM gốc ở 1K–4K. Nghĩa là cổng quên của paper đang xoá
cả thứ đáng giữ.

### Vì sao cần giữ M₀

**M₀ là kiến thức nền, phần ghi từ ngữ cảnh mới là thứ nên quên.** Có thể viết bộ nhớ lúc chạy là M_t = M₀ + Δ_t:

- **M₀** là điểm khởi đầu của bộ nhớ, học qua toàn bộ dữ liệu train (giống điểm khởi tạo trong meta-learning). Nhờ M₀, ngay từ
  token đầu tiên, khi chưa đọc gì, bộ nhớ đã trả lời được các truy vấn phổ biến của ngôn ngữ. M₀ đúng với mọi văn bản, nên không
  có lý do để quên.
- **Δ_t** là phần ghi từ ngữ cảnh đang đọc. Phần này có thể đã cũ, sai chủ đề hoặc đầy nhiễu, nên cần quên.

Cổng quên của paper không phân biệt hai phần này, nên xoá cả M₀.

**Quên về 0 xoá sạch M₀ rất nhanh.** Phần M₀ còn lại sau t token là ∏(1 − α), xấp xỉ (1 − α)ᵗ. Bảng dưới thay α trung bình đo
được ở LMM gốc (seed 0, mục 5). Vì dùng α trung bình nên các số chỉ là ước lượng:

| Khối | α trung bình | M₀ còn một nửa sau | M₀ còn lại sau 1K token |
|---|---:|---:|---:|
| 0 | 0,005 | khoảng 144 token | khoảng 0,7% |
| 1 | 0,010 | khoảng 67 token | khoảng 0,002% |
| 2 | 0,133 | khoảng 5 token | ≈ 0 (sau 50 token còn 0,08%) |
| 3 | 0,034 | khoảng 20 token | ≈ 0 |

Như vậy ở bản gốc, sau vài trăm token bộ nhớ gần như không còn kiến thức nền, chỉ còn những gì ghi được từ ngữ cảnh. Với bộ nhớ
là MLP, trọng số tiến về 0 thì đầu ra cũng tiến về 0. Lúc đó bộ nhớ gần như không đóng góp gì, chứ không chỉ quên chi tiết.

**Một α không thể vừa dọn ngữ cảnh vừa giữ M₀.**

- Muốn dọn Δ cũ trên chuỗi dài thì α phải lớn.
- Muốn giữ M₀ thì α phải gần 0.

Mô hình buộc phải chọn một α ở giữa, và cả hai mục tiêu đều kém đi. Quên về M₀ tách hai việc ra: α chỉ co Δ = M − M₀, còn M₀
đứng yên. α được đặt theo nhu cầu dọn ngữ cảnh mà không phải đánh đổi.

Ví dụ đời thường: sang bài mới thì nên quên nội dung bài trước (Δ), nhưng không nên quên luôn tiếng Việt (M₀). Paper quên cả
hai, còn cải tiến chỉ quên bài trước.

## 2. Đề xuất

```
M_t = M₀ + (1 − α_t)·(M_{t−1} − M₀) + S_t
```

Cổng quên chỉ co phần ghi từ ngữ cảnh (M − M₀), còn M₀ không bị đụng tới. Bộ nhớ quên về kiến thức nền thay vì quên về 0.

- **Không thêm tham số**, cùng số tham số với LMM gốc (19,86M ở cỡ thí nghiệm).
- Tắt cổng quên (α = 0) thì hai công thức trùng nhau.
- Giữ nguyên dạng song song theo chunk của paper. Trong chunk, với A = ∏β (β = 1 − α):
  `W_mới = A·W + (1 − A)·W₀ + (momentum) − Σ (gradient có trọng số)`. Gradient vẫn lấy tại trọng số đầu chunk như bản gốc.

## 3. Code

| File | Nội dung |
|---|---|
| [anchored_memory.py](anchored_memory.py) | `AnchoredMemory`: lớp con của `FastNeuralMemory`, chỉ đổi phép cập nhật; `anchor_model(model)` đổi mọi bộ nhớ trong mô hình |
| [run_ablation.py](run_ablation.py) | Chạy `roadmap/tn2_ablation/ablation_lm.py` nguyên vẹn, thêm biến thể `*_anchor`, ghi α trung bình theo khối và vị trí token |
| [ve_bieu_do.py](ve_bieu_do.py) | Vẽ `results/charts/cai_tien_anchor.png` và in bảng kết quả từ `results/cai_tien/s*/` |
| [../tests/test_anchored_memory.py](../tests/test_anchored_memory.py) | Bản song song theo chunk phải khớp cập nhật tuần tự từng token, và trùng bản gốc khi tắt decay |
| [../kaggle/caitien_anchor_s0.ipynb](../kaggle/caitien_anchor_s0.ipynb), [s1](../kaggle/caitien_anchor_s1.ipynb) | Notebook Kaggle (sinh bằng `roadmap/kaggle/build_notebooks.py`) |

Chạy:

```bash
python -m pytest -q roadmap/tests/test_anchored_memory.py
python -m roadmap.tn1_pretrain.prepare_data --smoke
python -m roadmap.cai_tien.run_ablation --smoke --variants lmm lmm_anchor lmm_nodecay
python -m roadmap.cai_tien.ve_bieu_do        # vẽ lại biểu đồ từ results/cai_tien
```

## 4. Thí nghiệm

Cùng thiết lập TN2 (Bảng 4, bản p1t). Ba biến thể chạy trong cùng một notebook, cùng seed, cùng dữ liệu và cùng thứ tự batch.
Chúng chỉ khác nhau ở công thức quên:

| Biến thể | Cập nhật bộ nhớ |
|---|---|
| LMM gốc | quên về 0 (paper) |
| LMM + quên về M₀ | quên về M₀ (cải tiến) |
| −Decay | không quên (α = 0) |

- **Dữ liệu:** FineWeb-Edu sample-10BT, tokenizer Llama 2 32K, 60M token. Chia train / val / test theo hash tài liệu (val, test mỗi
  tập 0,5%).
- **Mô hình:** d_model 256, 4 lớp, 8 head, bộ nhớ MLP 2 lớp. θ ≤ 0,01, clip gradient trạng thái bộ nhớ 1,0, đọc bộ nhớ theo token.
- **Train:** chuỗi 1.024 token, 30M token (1.831 bước), lr 1e-3. Chọn checkpoint theo val loss (cả 3 biến thể đều chọn bước cuối).
- **Đánh giá:** PPL trên tập test ở 1K / 2K / 4K / 8K (32 / 16 / 16 / 16 cửa sổ). Cả 3 biến thể được chấm trên đúng cùng các
  cửa sổ, nên so được theo từng cặp cửa sổ (CI 95% bootstrap).
- **Tiêu chí (ghi trước khi chạy):** cải tiến có ích nếu PPL thấp hơn LMM gốc ở mọi độ dài, và không cao hơn −Decay ở 1K–4K,
  trên cả 2 seed.

## 5. Kết quả

![Cải tiến quên về M₀](../../results/charts/cai_tien_anchor.png)

Dữ liệu gốc (JSON + log Kaggle): [results/cai_tien/s0/](../../results/cai_tien/s0/) và [results/cai_tien/s1/](../../results/cai_tien/s1/).
Hai seed chạy cùng quy trình, chỉ khác seed (khởi tạo và thứ tự batch).

**PPL test ↓**

| Biến thể | Seed | 1K | 2K | 4K | 8K |
|---|---|---:|---:|---:|---:|
| LMM gốc (quên về 0) | 0 | 130,76 | 131,44 | 119,27 | 138,44 |
| | 1 | 131,58 | 132,00 | 120,90 | 144,48 |
| **LMM + quên về M₀ (cải tiến)** | 0 | **123,96** | **121,45** | **109,28** | **118,52** |
| | 1 | **123,41** | **122,71** | **109,55** | **119,13** |
| −Decay (không quên) | 0 | 128,58 | 126,36 | 116,36 | 136,88 |
| | 1 | 126,27 | 127,42 | 116,76 | 136,60 |
| **Trung bình 2 seed: cải tiến so với LMM gốc** | | **−5,7%** | **−7,3%** | **−8,9%** | **−16,0%** |

**Chênh lệch NLL theo cặp cửa sổ (cải tiến − đối chứng), CI 95%, số cửa sổ cải tiến thắng**

| So với | Seed | 1K | 2K | 4K | 8K |
|---|---|---|---|---|---|
| LMM gốc | 0 | −0,053 [−0,062; −0,044], 30/32 | −0,079 [−0,087; −0,071], 16/16 | −0,088 [−0,096; −0,080], 16/16 | −0,155 [−0,160; −0,150], 16/16 |
| | 1 | −0,064 [−0,073; −0,056], 32/32 | −0,073 [−0,084; −0,063], 16/16 | −0,099 [−0,106; −0,091], 16/16 | −0,193 [−0,203; −0,182], 16/16 |
| −Decay | 0 | −0,037 [−0,043; −0,030], 31/32 | −0,040 [−0,049; −0,030], 16/16 | −0,063 [−0,067; −0,058], 16/16 | −0,144 [−0,153; −0,136], 16/16 |
| | 1 | −0,023 [−0,031; −0,014], 28/32 | −0,038 [−0,043; −0,032], 16/16 | −0,064 [−0,074; −0,055], 16/16 | −0,137 [−0,142; −0,131], 16/16 |

**Thông tin train**

| Biến thể | Val loss seed 0 / 1 | Tốc độ train seed 0 / 1 (token/s, T4) |
|---|---:|---:|
| LMM gốc | 4,566 / 4,551 | 9.457 / 9.220 |
| LMM + quên về M₀ | **4,481 / 4,493** | 8.680 / 8.419 (chậm hơn khoảng 8–9%) |
| −Decay | 4,523 / 4,513 | 9.562 / 9.307 |

Không biến thể nào bị rollback trong lúc train. Checkpoint chọn theo val đều ở bước cuối hoặc sát cuối.

**Cổng quên α học được** (trung bình theo token, từng khối, đo trên test ở 8K; seed 0 / seed 1):

| Biến thể | Khối 0 | Khối 1 | Khối 2 | Khối 3 |
|---|---:|---:|---:|---:|
| LMM gốc | 0,005 / 0,005 | 0,010 / 0,009 | 0,133 / 0,118 | 0,034 / 0,032 |
| LMM + quên về M₀ | 0,014 / 0,010 | 0,021 / 0,030 | 0,090 / 0,120 | 0,027 / 0,026 |

α gần như không đổi theo vị trí token (từ token 128 tới 8K) ở cả hai bản.

## 6. Kết luận

1. **Cải tiến đạt tiêu chí đặt trước trên cả 2 seed.** Quên về M₀ cho PPL thấp nhất ở cả 4 độ dài, ở cả hai seed:
   - so với LMM gốc: trung bình giảm 5,7% ở 1K, 7,3% ở 2K, 8,9% ở 4K, 16,0% ở 8K;
   - so với −Decay: tốt hơn ở mọi độ dài.

   Cả 16 khoảng tin cậy 95% (2 seed × 4 độ dài × 2 đối chứng) đều nằm hẳn dưới 0. So với LMM gốc, cải tiến thắng ở 62/64 cửa
   sổ 1K và ở mọi cửa sổ 2K–8K. Mức cải thiện của hai seed gần nhau (ví dụ ở 8K: −14,4% và −17,5%), nên kết quả không phụ thuộc
   vào khởi tạo hay thứ tự dữ liệu.
2. **Lợi ích tăng theo độ dài ngữ cảnh.** Ở 8K (gấp 8 lần độ dài train), LMM gốc và −Decay lên khoảng 137–144, còn bản cải tiến
   chỉ khoảng 119. Điều này khớp với giả thuyết: trên chuỗi dài, bản gốc phải chọn giữa dọn ngữ cảnh cũ và giữ M₀. Bản cải tiến
   dọn được ngữ cảnh mà không mất kiến thức nền.
3. **Cải tiến thắng cả −Decay**, nên lợi ích không chỉ đến từ "quên ít hơn". Giữ cổng quên nhưng đổi điểm quên về M₀ tốt hơn cả
   việc bỏ hẳn cổng quên.
4. **Giả thuyết về α chỉ đúng một phần.** Ở khối 0 và 1, bản cải tiến dùng α lớn hơn bản gốc ở cả 2 seed (gấp khoảng 2–3 lần),
   tức quên mạnh hơn mà không hại. Ở khối 3, α nhỏ hơn một chút. Ở khối 2, kết quả không nhất quán (seed 0 nhỏ hơn, seed 1 gần
   bằng). Vậy không thể nói gọn là "cải tiến cho phép quên mạnh hơn" ở mọi khối.
5. **Chi phí:** không thêm tham số. Train chậm hơn khoảng 8–9%, vì mỗi bước đọc và cập nhật thêm một phép nhân với M₀.

**Hạn chế**

- Mới có 2 seed, ở mô hình nhỏ (19,9M tham số, 30M token). Chưa kiểm tra ở cỡ lớn hơn.
- Chỉ đo PPL ngôn ngữ, chưa đo tác vụ truy hồi (S-NIAH, MAD) hay suy luận.
- Tập test không đủ tài liệu dài, nên cửa sổ 2K–8K lấy từ chuỗi test nối liền (`concatenated_test` trong JSON). Một cửa sổ dài có
  thể gồm nhiều tài liệu nối nhau. Đây đúng là tình huống cần dọn ngữ cảnh cũ, nhưng khác với đọc một tài liệu dài liền mạch.
- Các cửa sổ test lấy từ cùng một tập nên không độc lập hẳn. CI cho biết độ chắc của phép đo trong từng seed. Độ lặp lại giữa
  các lần chạy dựa vào việc 2 seed cho kết quả giống nhau.

## Ý tưởng khác (chưa làm)

1. Quên có điều kiện theo mức đầy của bộ nhớ: α_t = σ(w·x_t)·g(‖M_{t−1} − M₀‖).
2. Quên chọn lọc theo key (kiểu delta rule): W_t = W_{t−1}(I − α_t k_t k_tᵀ) + S_t cho lớp đầu của MLP.
3. Hai tầng thời gian: bộ nhớ nhanh có decay và bộ nhớ chậm không decay, trộn bằng cổng học được.
