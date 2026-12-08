# Kế hoạch thí nghiệm Data Scaling (`docs/data_scaling_plan.md`)

> Tài liệu thiết kế thí nghiệm mở rộng của Thành viên 1, đồng bộ với bộ **Quyết định đã chốt ngày 25/11 (A, B, C, D)** và bổ sung song song cho thí nghiệm Model Scaling của Thành viên 3.
> **Cập nhật N3 (`04/12/2026`) & Chỉnh sửa sau góp ý (`06/12/2026`):** Chốt cấu hình chính thức sang preset **`scale_7m`** (`configs/gpt/scaling.yaml`, $D = 147{,}587{,}072 \approx 147{,}6\text{M}$ token) và cập nhật giả thuyết H1/H2 theo ngưỡng lặp ~4 epoch của Muennighoff et al. (2023). Sau góp ý của nhóm trưởng về đồng nhất phần cứng/trình biên dịch, mốc `100%` được chạy lại thành `ds_scale7m_frac1.00` trên cùng **NVIDIA L4 (`bf16`, `--compile`)** (`val_loss = 3.5028`, khớp trong khoảng `0.0008` nats với bản T4 `3.5020` của TV3).

---

## 1. Câu hỏi nghiên cứu (Research Question)

Khi **cố định** kiến trúc mini-GPT ở preset `scale_7m`, bộ tokenizer (`v1_bpe8192`) và tổng ngân sách compute/token được xử lý theo **Quyết định C** ($D_{\text{budget}} = 20 \times N_{\text{non-emb}} = 147{,}587{,}072 \approx 147{,}6\text{M}$ token), mất mát trên tập `val` (`avg_nll`, Perplexity, BPC) và mức độ overfitting do lặp lại dữ liệu thay đổi như thế nào khi tăng lượng dữ liệu huấn luyện duy nhất qua các mốc $10\% \to 25\% \to 50\% \to 100\%$ (tương ứng số epoch giảm từ $5{,}58 \to 2{,}24 \to 1{,}12 \to 0{,}56$), đặc biệt khi đặt cạnh ngưỡng lặp ~4 epoch của Muennighoff et al. (2023)?

---

## 2. Giả thuyết (Hypotheses — cập nhật theo khung Muennighoff et al., 2023)

1. **H1 (Ngưỡng bão hòa ~4 epoch theo Muennighoff et al., 2023):** Dưới ngân sách cố định $D = 147{,}587{,}072$ token, các mốc có số epoch $\le 4$ (`100%` = `0.56` epoch, `50%` = `1.12` epoch, `25%` = `2.24` epoch) được dự báo cho `val_loss` (PPL/BPC) rất sát nhau (đặc biệt `100%` và `50%` gần như không chênh lệch đáng kể do lợi ích biên giảm mạnh khi lặp ít); chỉ ở mốc `10%` (`5.58` epoch $> 4$ epoch) thì hiệu ứng lặp dữ liệu quá nhiều mới làm `val_loss` suy giảm rõ rệt.
2. **H2 (Overfitting và khoảng cách tổng quát hóa khi lặp nhiều epoch):** Dưới cùng `2,252` optimization steps, tập con càng nhỏ bị lặp qua càng nhiều epoch $\implies$ khoảng cách tổng quát hóa ($\Delta_{\text{gen}} = \text{val\_loss} - \text{train\_loss}$) ở mốc `10%` (`5.58` epoch) nới rộng sớm nhất và `final_val_loss` có thể chững lại hoặc cao hơn `best_val_loss`, trong khi `50%` (`1.12` epoch) và `100%` (`0.56` epoch) gần như không xuất hiện overfitting.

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

### 3.2. Biến cố định (Controlled Variables) & Cấu hình chính thức `scale_7m` (Quyết định C)
- **Dữ liệu đánh giá & Tokenizer:** Đóng băng `tokenizer.json` (`vocab_size = 8192`, `eos_id = 256`, hash `951cb42b935d6a837c568a57610749a6ce1be4ce6c0d323c77ee697ae4957f68`), `val.bin` (`2,775,101` tokens) và `test.bin` (`2,777,879` tokens).
- **Ngữ cảnh (Quyết định B):** `block_size = ctx = 512` ở cả train và eval.
- **Kiến trúc GPT cố định — Preset `scale_7m` (`configs/gpt/scaling.yaml`):**
  - `n_layer = 6`, `n_head = 5`, `n_embd = 320`, `block_size = 512`, `vocab_size = 8192`, `dropout = 0.0`, `bias = false`, `tie_weights = true`, `pos_type = "learned"`, `norm_type = "layernorm"`, `mlp_type = "gelu"`.
  - Số tham số: `total_params = 10,162,240` (`~10.16M`), `non_embedding_params = 7,376,960` (`~7.38M`).
- **Luật ngân sách compute & Siêu tham số cố định (Quyết định C):**
  - `batch_size = 32`, `grad_accum_steps = 4` $\implies$ `tokens_per_step = 65,536`.
  - `tokens_per_param = 20` $\implies$ `total_steps = 2,252`, `warmup_steps = 67` (`warmup_frac = 0.03`), `total_tokens = 147,587,072` ($\approx 147{,}6\text{M}$, tỷ lệ thực tế $20{,}0065 \times N_{\text{non-emb}}$).
  - Optimizer & lịch học: AdamW (`max_lr = 6e-4`, `min_lr = 6e-5`, `weight_decay = 0.1`, `betas = [0.9, 0.95]`, `grad_clip = 1.0`, `seed = 42`), warmup tuyến tính rồi cosine decay về `min_lr` đúng tại bước `2,252`.
  - Theo dõi trong khi train: `eval.interval = 250`, `eval.iters = 40`, `log.interval = 20`, `log.ckpt_interval = 250`.
- **Lý do chốt `scale_7m`:**
  1. Neo theo đúng cấu hình `scale_7m` từ chuỗi Model Scaling của TV3 (`val_loss = 3.5020` trên Tesla T4), đồng thời chạy lại run đối chứng đồng bộ `ds_scale7m_frac1.00` trên NVIDIA L4 + `--compile` (`val_loss = 3.5028`, `PPL = 33.21`, `BPC = 1.4690`, `723.0s`) để toàn bộ 4 mốc (`100%`, `50%`, `25%`, `10%`) có cùng phần cứng và cấu hình biên dịch.
  2. Dải số epoch `0.56 -> 1.12 -> 2.24 -> 5.58` quét đúng hai phía ngưỡng lặp ~4 epoch của Muennighoff et al. (2023), cho phép kiểm định trực tiếp vùng bão hòa ($\le 4$ epoch) và vùng suy giảm ($> 4$ epoch) trên dữ liệu tiếng Việt.
  3. Thời lượng huấn luyện phù hợp để chạy trọn cả `3` mốc trên Colab Pro (**GPU L4 hoặc A100** với `bf16` và `--compile`; không dùng T4).

### 3.3. Bảng kế hoạch 4 run chính thức (`scale_7m`, $D = 147{,}587{,}072$ tokens, `2,252` steps)

| Run ID | Tập train | Token duy nhất | Số epoch duyệt qua | Ghi chú |
|---|---|---:|---:|---|
| `ds_scale7m_frac0.10` | `v1_bpe8192_frac0.10` | `26,429,097` | `5.58` | Vượt ngưỡng ~4 epoch (Muennighoff et al., 2023); kiểm chứng suy giảm & overfitting |
| `ds_scale7m_frac0.25` | `v1_bpe8192_frac0.25` | `65,751,419` | `2.24` | Vùng lặp trung bình dưới ngưỡng ~4 epoch |
| `ds_scale7m_frac0.50` | `v1_bpe8192_frac0.50` | `131,971,948` | `1.12` | Xấp xỉ 1 epoch; kỳ vọng rất sát mốc `100%` |
| `ds_scale7m_frac1.00` | `v1_bpe8192` | `263,990,187` | `0.56` | Chạy đồng bộ trên L4 + `--compile` (`val_loss = 3.5028`, `PPL = 33.21`, `BPC = 1.4690`; tham chiếu T4 TV3: `3.5020`) |

*(Cả 4 mốc `frac1.00`, `frac0.50`, `frac0.25`, `frac0.10` đều chạy trên GPU NVIDIA L4 với `bf16` + `--compile`; không dùng T4.)*

---

## 4. Chỉ số đánh giá & Ghi nhận kết quả

- **Đánh giá chính thức trên toàn bộ `val.bin` (giai đoạn N3):**
  - Toàn bộ checkpoint cuối ngân sách `last.pt` của 3 run mới được đánh giá trên **toàn bộ `val.bin`** (`2,775,100` token dự đoán, `n_chars = 9,546,585`, `ctx = 512`) bằng `scripts.run_eval_all --data_dir ... --split val --ctx 512 --skip_uniform --skip_ngram --save_dir results/data_scaling` để đồng nhất cách đo với `results/scale_7m_v1_bpe8192_val.json` của TV3 và **không ghi đè** `results/summary_v1_bpe8192_val.{csv,md}`.
  - Tập `test.bin` (`n_chars = 9,599,416`) tiếp tục giữ đóng băng đến lượt đánh giá tổng hợp cuối cùng của nhóm.
- **Chỉ số ghi nhận:**
  - `avg_nll` (`val_loss`), **Token-level Perplexity** $\text{PPL} = \exp\left(\frac{\text{NLL}}{N_{\text{tokens}}}\right)$ (so sánh hợp lệ vì cả 4 run dùng chung `tokenizer.json` và `val.bin`), **Bits-Per-Character** $\text{BPC} = \frac{\text{NLL}}{N_{\text{chars}} \cdot \ln 2}$ (`n_chars = 9,546,585` trên `val`), kèm `best_val_loss` và `final_val_loss` từ file log huấn luyện `train_<run_id>.json`.
  - **Generalization gap:** $\Delta_{\text{gen}}(t) = \text{val\_loss}(t) - \text{train\_loss}(t)$ trích xuất từ log TensorBoard theo step để vẽ đường cong hội tụ và xác định thời điểm xuất hiện overfitting ở mốc lặp nhiều epoch.
- **Xác minh & Lưu trữ:**
  - Kiểm tra ngay header log lúc bắt đầu mỗi run: `non_embedding: 7376960`, `total_steps: 2252`, `total_tokens: 147587072`, `precision: "bf16"`, và `epochs ≈ 1.12 / 2.24 / 5.58`.
  - Lưu đầy đủ `train_ds_scale7m_frac*.json`, `ds_scale7m_frac*_v1_bpe8192_val.json` (trong `results/data_scaling/`) và thư mục event TensorBoard (`logs/tb/`).

---

## 5. Tự kiểm cho vấn đáp (Phần E1 — Tuần 3)

1. **Vì sao các tập con data scaling phải lồng nhau và dùng chung `val`/`test`?**
   - *Phải lồng nhau ($10\% \subset 25\% \subset 50\% \subset 100\%$ sau khi hoán vị cố định seed):* Đảm bảo mọi dữ liệu ở tập nhỏ đều nằm trong tập lớn hơn; sự khác biệt về loss chỉ đến từ **lượng dữ liệu bổ sung thêm**, loại bỏ nhiễu do chọn ngẫu nhiên nhầm lát cắt "dễ" hay "khó" hơn về chủ đề hoặc văn phong.
   - *Phải dùng chung `val`/`test` gốc:* Nếu mỗi tập con tách riêng tập `val`/`test`, độ khó phân phối của từng tập đánh giá sẽ khác nhau khiến loss không thể đặt lên cùng một trục để so sánh công bằng.
2. **Vì sao không so Perplexity theo token giữa vocab `4096` và `8192`?**
   - Perplexity theo token là $\exp(-\frac{1}{T}\sum_{i=1}^T \log P(t_i \mid t_{<i}))$, phụ thuộc vào mẫu số $T$ (số token). Tokenizer vocab lớn hơn (`8192`) nén văn bản thành **ít token hơn** ($T_{8192} < T_{4096}$), nên cùng một lượng thông tin (cùng tổng NLL của cả văn bản) nhưng chia cho ít token hơn sẽ làm cross-entropy mỗi token và Perplexity theo token **tăng giả tạo**.
   - Để so sánh công bằng hai mô hình khác tokenizer trên cùng văn bản gốc, phải chuẩn hóa về đơn vị **bất biến theo tokenizer** là **Bits-Per-Character (BPC)** dùng `n_chars` của văn bản sạch sau `normalize_text` (hoặc bits-per-byte).
3. **Ngưỡng ~4 epoch của Muennighoff et al. (2023) có ý nghĩa gì và vì sao chọn `scale_7m` ($D \approx 147{,}6\text{M}$ token) để kiểm chứng?**
   - Theo nghiên cứu thực nghiệm của Muennighoff et al. (2023) (*Scaling Data-Constrained Language Models*), khi huấn luyện lặp lại dữ liệu dưới cùng ngân sách compute, **tối đa ~4 epoch** cho giá trị loss gần như tương đương dữ liệu mới hoàn toàn (lợi ích từ một token lặp giảm mạnh sau 4 lượt duyệt).
   - Với `scale_7m` ($N_{\text{non-emb}} = 7{,}376{,}960$, $D = 20 \times N_{\text{non-emb}} = 147{,}587{,}072$ token), 4 tập con `100% / 50% / 25% / 10%` tạo ra dải **`0.56 -> 1.12 -> 2.24 -> 5.58` epoch**: `3` điểm đầu nằm dưới ngưỡng 4 epoch để kiểm chứng vùng bão hòa, còn mốc `10%` (`5.58` epoch $> 4$) vượt qua ngưỡng để quan sát trực tiếp hiện tượng suy giảm hiệu năng và overfitting, đồng thời tái sử dụng trọn vẹn điểm `100%` từ chuỗi Model Scaling của TV3.
