# Kế hoạch thí nghiệm Data Scaling (`docs/data_scaling_plan.md`)

> Tài liệu thiết kế thí nghiệm mở rộng của Thành viên 1, đồng bộ với bộ **Quyết định đã chốt ngày 25/11 (A, B, C, D)** và bổ sung song song cho thí nghiệm Model Scaling của Thành viên 3.

---

## 1. Câu hỏi nghiên cứu (Research Question)

Khi **cố định** kiến trúc mini-GPT, bộ tokenizer (`v1_bpe8192`) và tổng ngân sách compute/token được xử lý theo **Quyết định C** ($D_{\text{budget}} = 20 \times N_{\text{non-emb}}$), loss trên tập `val`/`test` (Perplexity, BPC) và mức độ overfitting do lặp lại dữ liệu thay đổi như thế nào khi tăng lượng dữ liệu huấn luyện duy nhất qua các mốc $10\% \to 25\% \to 50\% \to 100\%$?

---

## 2. Giả thuyết (Hypotheses)

1. **H1 (Cải thiện tổng quát hóa theo log quy mô dữ liệu):** `best_val_loss` và `test_loss` (Perplexity / BPC) giảm đơn điệu khi tăng lượng dữ liệu duy nhất từ $10\%$ lên $100\%$, với mức cải thiện biên thu hẹp dần (lợi ích giảm dần — diminishing returns trên thang log).
2. **H2 (Overfitting khi lặp nhiều epoch ở ngân sách token cố định):** Dưới cùng một ngân sách token seen $D_{\text{budget}}$, tập con càng nhỏ ($10\%$, $25\%$) bị lặp qua nhiều epoch hơn $\implies$ khoảng cách tổng quát hóa ($\text{val\_loss} - \text{train\_loss}$) nới rộng sớm hơn và `final_val_loss` có thể chững lại hoặc tệ hơn `best_val_loss`.

---

## 3. Thiết kế biến thí nghiệm (khớp Quyết định A, B, C ngày 25/11)

### 3.1. Biến thay đổi (Independent Variable): Tập huấn luyện lồng nhau
Từ bản gốc đóng băng `v1_bpe8192` (`302,801` bài, `263,990,187` tokens), hoán vị ngẫu nhiên toàn bộ chỉ số tài liệu `train` một lần duy nhất với `seed = 42` (tránh lệch chủ đề theo thứ tự dump Wikipedia) rồi lấy tiền tố lồng nhau:

$$S_{10\%} \subset S_{25\%} \subset S_{50\%} \subset S_{100\%}$$

| Phiên bản | Tỷ lệ bài `train` | Số bài `train` | Số token `train` | Số ký tự `train` (`n_chars`) | `chars / token` |
|---|---:|---:|---:|---:|---:|
| `v1_bpe8192_frac0.10` | `10%` | `30,280` | `26,429,097` | `90,694,884` | `3.4316` |
| `v1_bpe8192_frac0.25` | `25%` | `75,700` | `65,751,419` | `225,928,735` | `3.4361` |
| `v1_bpe8192_frac0.50` | `50%` | `151,400` | `131,971,948` | `453,465,149` | `3.4361` |
| `v1_bpe8192` *(bản gốc)* | `100%` | `302,801` | `263,990,187` | `907,409,597` | `3.4373` |

*(Số liệu thực tế đã đóng gói & verify SHA-256 `951cb42b935d6a837c568a57610749a6ce1be4ce6c0d323c77ee697ae4957f68` trên Colab Pro qua `src/data/scaling.py` và `scripts/build_scaling_subsets.py`; giữ nguyên tuyệt đối `val.bin`, `test.bin` và `tokenizer.json` của `v1_bpe8192`.)*

### 3.2. Biến cố định (Controlled Variables) & Luật ngân sách (Quyết định C)
- **Dữ liệu đánh giá & Tokenizer:** Đóng băng `tokenizer.json` (`vocab_size = 8192`, `eos_id = 256`, hash `951cb42b935d6a837c568a57610749a6ce1be4ce6c0d323c77ee697ae4957f68`), `val.bin` (`2,775,101` tokens) và `test.bin` (`2,777,879` tokens).
- **Ngữ cảnh (Quyết định B):** `block_size = ctx = 512` ở cả train và eval.
- **Luật ngân sách compute (Quyết định C):**
  - Mỗi run được huấn luyện đúng ngân sách token seen $D_{\text{budget}} = 20 \times N_{\text{non-emb}}$ (tức **cùng số optimization steps** giữa cả 4 mức dữ liệu $10\%, 25\%, 50\%, 100\%$).
  - Lịch learning rate: warmup tuyến tính + cosine decay về `min_lr` **đúng tại bước cuối của $D_{\text{budget}}$**.
  - Siêu tham số cố định cho cả 4 run: cùng seed khởi tạo trọng số, cùng batch size, AdamW ($\beta_1, \beta_2$), `weight_decay`, `grad_clip`, `dropout`.
- **Chọn cấu hình GPT cố định (chốt cùng TV2/TV3 ở điểm 80%):**
  - *Ràng buộc thiết kế:* Nếu chọn model quá nhỏ (vd. $N_{\text{non-emb}} \le 6\text{M} \implies D_{\text{budget}} \le 120\text{M}$ token), cả mốc `50%` (`~132M` token) và `100%` (`264M` token) đều chạy chưa hết 1 epoch nên mô hình gần như không phân biệt được sự khác nhau giữa `50%` và `100%`.
  - Vì vậy, chọn **1 cấu hình GPT tầm trung từ chính đường Model Scaling của TV2/TV3** sao cho $D_{\text{budget}} \approx 212\text{M} - 252\text{M}$ token (để mốc `100%` xấp xỉ $\sim 0.8 - 1.0$ epoch còn mốc `50%` đạt $\sim 1.6 - 1.9$ epoch), đồng thời **tái sử dụng trực tiếp run `100%` từ bảng Model Scaling** nhằm tiết kiệm GPU compute:
    - *Phương án khuyến nghị 1:* $N_{\text{non-emb}} \approx 12.6\text{M}$ (vd. 4L $\times$ 512) $\implies D_{\text{budget}} \approx 252\text{M}$ token.
    - *Phương án khuyến nghị 2:* $N_{\text{non-emb}} \approx 10.6\text{M}$ (vd. 6L $\times$ 384) $\implies D_{\text{budget}} \approx 212\text{M}$ token.

### 3.3. Bảng kế hoạch 4 run dự kiến

| Run ID dự kiến | Tập train | Token duy nhất | Số epoch duyệt qua ở $D_{\text{budget}}=212\text{M}$ | Số epoch duyệt qua ở $D_{\text{budget}}=252\text{M}$ | Ghi chú |
|---|---|---:|---:|---:|---|
| `ds_frac0.10` | `v1_bpe8192_frac0.10` | `26,429,097` | `8.02` epoch | `9.54` epoch | Kiểm tra ngưỡng quá khớp do lặp |
| `ds_frac0.25` | `v1_bpe8192_frac0.25` | `65,751,419` | `3.22` epoch | `3.83` epoch | Bắt đầu bão hòa lặp |
| `ds_frac0.50` | `v1_bpe8192_frac0.50` | `131,971,948` | `1.61` epoch | `1.91` epoch | Tương đương tỷ lệ lặp của GPT chính (1,9 epoch) |
| `ds_frac1.00` | `v1_bpe8192` | `263,990,187` | `0.80` epoch | `0.95` epoch | Tái sử dụng từ run Model Scaling tương ứng |

*(Nếu ngân sách GPU ở Tuần 4 cho phép, có thể mở rộng thêm điểm tham chiếu trên GPT chính $N_{\text{non-emb}} \approx 25.2\text{M}$, $D_{\text{budget}} \approx 504\text{M}$ token để đối chiếu trực tiếp với hành vi lặp 1,9 epoch của mô hình chính.)*

---

## 4. Chỉ số đánh giá & Ghi nhận kết quả

- **Chỉ số chính:**
  - `best_val_loss`, `final_val_loss` và `test_loss` (trên toàn bộ `test.bin` với `ctx = 512`).
  - **Token-level Perplexity:** $\text{PPL} = \exp\left(\frac{\text{NLL}}{N_{\text{tokens}}}\right)$ (so sánh hợp lệ vì cả 4 run dùng chung `tokenizer.json` và chung `test.bin`).
- **Chỉ số phụ:**
  - **Bits-Per-Character (BPC):** $\text{BPC} = \frac{\text{NLL}}{N_{\text{chars}} \cdot \ln 2}$ dùng `n_chars = 9,599,416` của `test`.
  - **Generalization gap:** $\Delta_{\text{gen}}(t) = \text{val\_loss}(t) - \text{train\_loss}(t)$ theo step để trực quan hóa thời điểm bắt đầu overfit.
- **Lưu trữ kết quả:** Mỗi run lưu vào `results/` (CSV/JSON) kèm `run_id`, `commit_hash`, `dataset_version`, `tokenizer_hash`, `seed`, `config`, và log đường cong loss lên W&B/TensorBoard.

---

## 5. Tự kiểm cho vấn đáp (Phần E1 — Tuần 3)

1. **Vì sao các tập con data scaling phải lồng nhau và dùng chung `val`/`test`?**
   - *Phải lồng nhau ($10\% \subset 25\% \subset 50\% \subset 100\%$ sau khi hoán vị cố định seed):* Đảm bảo mọi dữ liệu ở tập nhỏ đều nằm trong tập lớn hơn; sự khác biệt về loss chỉ đến từ **lượng dữ liệu bổ sung thêm**, loại bỏ nhiễu do chọn ngẫu nhiên nhầm lát cắt "dễ" hay "khó" hơn về chủ đề hoặc văn phong.
   - *Phải dùng chung `val`/`test` gốc:* Nếu mỗi tập con tách riêng tập `val`/`test`, độ khó phân phối của từng tập đánh giá sẽ khác nhau khiến loss không thể đặt lên cùng một trục để so sánh công bằng.
2. **Vì sao không so Perplexity theo token giữa vocab `4096` và `8192`?**
   - Perplexity theo token là $\exp(-\frac{1}{T}\sum_{i=1}^T \log P(t_i \mid t_{<i}))$, phụ thuộc vào mẫu số $T$ (số token). Tokenizer vocab lớn hơn (`8192`) nén văn bản thành **ít token hơn** ($T_{8192} < T_{4096}$), nên cùng một lượng thông tin (cùng tổng NLL của cả văn bản) nhưng chia cho ít token hơn sẽ làm cross-entropy mỗi token và Perplexity theo token **tăng giả tạo**.
   - Để so sánh công bằng hai mô hình khác tokenizer trên cùng văn bản gốc, phải chuẩn hóa về đơn vị **bất biến theo tokenizer** là **Bits-Per-Character (BPC)** dùng `n_chars` của văn bản sạch sau `normalize_text` (hoặc bits-per-byte).
