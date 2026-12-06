# AI usage — Thành viên 3 : Baseline, đánh giá & scaling (`src/eval/`, `scripts/`)

> Mục lục và quy ước chung: [`README.md`](README.md).
> Công cụ: Antigravity / Coding Agent. Thời gian: 25/11–06/12/2026 (tuần 3–5).

## 1. AI dựng gì (phần hạ tầng)

AI viết và tái cấu trúc phần khung hạ tầng, script điều phối, kiểm thử và định dạng báo cáo, để sinh viên tập trung vào logic baseline, thiết kế thực nghiệm, vận hành chạy Colab Pro và kiểm chứng kết quả:

- **Khung đánh giá & metadata (`src/eval/base.py`):** `DatasetBundle` bọc `MemmapDataset` của TV1 và kiểm tra `tokenizer_hash` / `vocab_size`; `UniformLM`; `EvalMetrics` và `evaluate_model()` tự ghi đầy đủ metadata tái lập (`train_config`, `train_tokens`, `num_tokens`, `is_full_split`, `hardware`, `eval_time_sec`, `git_commit`, `git_dirty`), xuất bảng `.md` / `.csv`.
- **Tối ưu & tích hợp mô hình (`src/eval/ngram.py`, `src/eval/gpt_adapter.py`):** tối ưu `NGramLM.fit()` bằng NumPy `uint64` bit-packing cho $n \le 4$; sửa chuẩn hóa `continuation_unique_next` ở bậc trung gian trong `_kn_prob`; `GPTAdapter.from_checkpoint()` đọc `train_tokens` từ `tokens_seen` / `budget` và kết nối `gpt_model_builder` của TV2.
- **Script CLI & điều phối (`scripts/`):**
  - `train_lstm.py`: bổ sung `--preset {small,large}`, `--grad_accum`, `--max_tokens`, `--resume` ở `ctx = 512`.
  - `run_eval_all.py`: hỗ trợ `--skip_uniform`, `--skip_ngram`, nhiều `--lstm_ckpts`, `--gpt_ckpt`.
  - `run_scaling.py`: điều phối gọi `src.train.train` + `configs/gpt/scaling.yaml`, chấm `last.pt` trên toàn bộ `val`, vẽ log–log và chỉ fit Power-law khi có $\ge 4$ điểm; giữ đường phụ `lstm_aux`.
  - `analyze_errors.py`: phân tích lỗi 3 mô hình trên `val` (loss theo vị trí `1–512`, 4 nhóm token, top đoạn chênh lệch / khó nhất, sinh văn bản đối chiếu kèm `rep3`).
  - `run_pipeline.py`: pipeline đa nền tảng (Windows / Linux / Colab).
- **Kiểm thử (`tests/`):** `test_eval_and_ngram.py`, `test_lstm.py`, `test_gpt_adapter.py` (`DummyGPT` và test tích hợp thật với `GPT("tiny_debug")`), `test_error_analysis.py` — chạy được trên clone sạch không cần `data/`.
- **Tài liệu & báo cáo:** soạn `docs/eval_protocol.md`, mục TV3 trong `README.md`, và chuyển bảng/biểu đồ số liệu thực nghiệm sang LaTeX trong `report/final/`.

Ràng buộc tuân thủ: không dùng `nn.LSTM` / `nn.LSTMCell` hay thư viện N-gram ngoài (`nltk`, `kenlm`) trong code lõi; không sửa file thuộc phạm vi TV1 (`src/data/`) và TV2 (`src/model/`, `src/train/`).

## 2. Sinh viên tự làm & tự quản lý gì

| Nhóm | Hạng mục phụ trách |
|---|---|
| Lõi baseline | Logic `NGramLM` (Interpolated Kneser-Ney: $d = 0.75$, $\lambda$, xác suất continuation ở unigram); `CustomLSTMCell` & `LSTMLM` (4 cổng $i, f, g, o$, cập nhật $c_t, h_t$, forget bias $= 1.0$, weight tying) |
| Thiết kế thực nghiệm | Rà soát `brief-tv3-lam-lai.md` và kế hoạch tuần 3; chốt `lstm_l3_h1024` (~25.18M non-emb) cùng cỡ GPT chính; chốt đối chiếu công bằng cùng mốc 49.15M token (`ckpt_tok49M.pt` vs `lstm_l3_h1024`); thống nhất `ctx = 512`, chia đoạn không chồng lấn |
| Vận hành Colab Pro | Quản lý Google Drive + GPU (T4/L4); trực tiếp huấn luyện `lstm_l2_h256`, `lstm_l3_h1024`, 4 điểm GPT scaling (`scale_1m`, `scale_3m`, `scale_7m`, `scale_15m` với `--resume` từ T4 sang L4); chấm official toàn bộ `val` (7 mô hình), phân tích lỗi 3 mô hình trên `val`, và chấm **1 lần duy nhất** trên tập `test.bin` đóng băng sau khi TV2 xác nhận freeze |
| Git & rà soát kết quả | Quản lý nhánh `feat/tv3-gpt-scaling` (`merge`, `commit`, `push`), rà soát từng file JSON/PNG kết quả (`is_full_split: true`, `git_dirty: false`) và kiểm chứng số liệu trước khi đưa vào báo cáo |

Mức độ AI hỗ trợ, ghi trung thực:

- **Lõi N-gram & LSTM (`src/eval/ngram.py`, `src/eval/lstm.py`):** sinh viên nắm và tự cài đặt logic lõi Kneser-Ney và `CustomLSTMCell`; AI hỗ trợ tối ưu đếm $n$-gram bằng NumPy bit-packing, sửa lỗi chuẩn hóa `continuation_unique_next`, và bổ sung lưu/nạp `optimizer_state_dict` để `--resume`.
- **Khung đánh giá, adapter, script CLI & test (`base.py`, `gpt_adapter.py`, `scripts/`, `tests/`):** AI viết khung và mã triển khai theo đặc tả giao thức chung; sinh viên đọc lại, chạy kiểm thử và trực tiếp vận hành toàn bộ thí nghiệm trên Colab Pro.

## 3. Những gì đã hiểu và insight rút ra

- **Interpolated Kneser-Ney (`NGramLM`).** Khác với Laplace hay Stupid Backoff, Kneser-Ney trừ một lượng cố định $d = 0.75$ (*absolute discounting*) ở bậc cao rồi nội suy với bậc thấp hơn theo trọng số $\lambda(\text{prefix}) = d \cdot N_{1+}(\text{prefix}, \bullet) / c(\text{prefix})$. Ở bậc unigram dùng **xác suất continuation** $P_{\text{cont}}(w)$ tỷ lệ với số tiền tố khác nhau đứng trước $w$, không dùng tần suất thô — ví dụ từ *"Francisco"* xuất hiện nhiều nhưng chủ yếu đứng sau *"San"* nên có $P_{\text{cont}}$ thấp.
- **`CustomLSTMCell` và nút thắt tuần tự.** Tự cài đặt đủ 4 cổng $i_t, f_t, g_t, o_t$, cập nhật $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ và $h_t = o_t \odot \tanh(c_t)$; khởi tạo bias cổng forget $= 1.0$ để tránh mất gradient sớm. LSTM tự cài đặt chậm hơn GPT ~10× (~5,100 tok/s trên T4 so với ~47,000 tok/s của GPT trên L4) vì bắt buộc duyệt tuần tự `for t in range(512)` trong Python, còn GPT tính song song cả 512 vị trí qua phép nhân ma trận.
- **Đo lường chuẩn & công bằng (`evaluate_model`).** Cắt chuỗi thành các đoạn không chồng lấn độ dài `ctx = 512`, reset ngữ cảnh/trạng thái ẩn ở đầu mỗi đoạn cho cả LSTM và GPT, dùng `reduction="sum"` để phần đuôi `< 512` không làm lệch trung bình:
  - $\text{PPL} = \exp(\text{NLL} / N_{\text{tok}})$: chỉ số chính khi so trên cùng tokenizer và cùng split.
  - $\text{BPC} = \text{NLL} / (N_{\text{char}} \cdot \ln 2)$: chỉ số phụ quy đổi theo số ký tự gốc để so chéo khi đổi tokenizer.
- **Đếm tham số theo Kaplan et al. (2020).** So sánh quy mô theo `non_embedding_params` (loại bỏ cả Token Embedding và Positional Embedding, có tính weight tying). Điều này lý giải vì sao `lstm_l3_h1024` có `total_params` lớn hơn `gpt_main_30m` (~33.57M vs ~29.63M) dù `non_embedding_params` gần như bằng nhau (~25.18M vs ~25.17M): vì LSTM có $d_{\text{model}} = 1024$ nên bảng Token Embedding tốn $8192 \times 1024 \approx 8.39\text{M}$, gấp đôi GPT ($d_{\text{model}} = 512$, ~4.19M).
- **So sánh công bằng cùng mốc 49.15M token.** Không thể chỉ so `lstm_l3_h1024` (49.15M token) với `gpt_main_30m` (503.51M token) vì khác lượng dữ liệu train ~10×. Khi đối chiếu thêm `gpt_main_30m_tok49M` ở đúng mốc `49,152,000` token (mới qua 9.8% lịch cosine decay, LR vẫn gần đỉnh), GPT vẫn vượt LSTM trên cả `val` (`46.50` vs `47.91`) lẫn `test` (`45.79` vs `47.16`).
- **Model Scaling Laws ($D = 20 \times N_{\text{non-emb}}$).** Giữ cố định dữ liệu, `ctx = 512`, batch `65,536`, LR đỉnh `6e-4` và cosine decay về `6e-5` đúng cuối mỗi run (`last.pt`). Năm cỡ mô hình tăng đều trên trục log (`1.33M → 3.15M → 7.38M → 14.16M → 25.17M` non-emb) cho Val Loss giảm đơn điệu `5.3931 → 4.4361 → 3.5020 → 3.0841 → 2.8302`, khớp đường Power-law với $\alpha_N = 0.2255$.
- **Phân tích lỗi theo vị trí ngữ cảnh (1–512).** Trên 200 đoạn `val` rải đều (`102,400` token): `4-gram KN` đi ngang từ vị trí 5 (~4.85 nats) do chỉ nhìn 3 token trước; `lstm_l3_h1024` bão hòa quanh `3.85–3.88` nats sau vị trí ~65 do nút thắt trạng thái ẩn cố định; còn `gpt_main_30m` tiếp tục giảm đều đến tận vị trí 512 (`4.41 → 2.74` nats). Khoảng cách lớn nhất nằm ở nhóm `ascii_word` (tên riêng nước ngoài, danh pháp khoa học, thông số kỹ thuật: `-1.51` nats). Khi sinh văn bản, Greedy gây lặp nặng (`rep3` 0.69–0.94), còn Top-p (`T = 0.8, p = 0.95`) khử lặp (`rep3` 0.00–0.05) nhưng bộc lộ lỗi ảo giác sự kiện ở cỡ 30M.

## 4. Những vấn đề & lỗi thực tế đã gặp và cách xử lý

| Vấn đề / Hiểu chưa chuẩn ban đầu | Cách xử lý đúng |
|---|---|
| Đánh giá ban đầu chạy ở `ctx = 256` hoặc trên tập con `val` | Chuẩn hóa toàn bộ về `ctx = 512` (bằng `block_size` của GPT); kết quả official bắt buộc chạy 100% split (`is_full_split: true`), chạy tập con hoặc `v0_byte` tự gắn `tag: "debug"` |
| Chuẩn hóa ở bậc trung gian trong `_kn_prob` dùng sai mẫu số tiếp nối | Tính riêng bảng `continuation_unique_next` cho từng bậc để tổng xác suất trên toàn vocab luôn $\approx 1.0$ |
| `GPTAdapter.from_checkpoint` ban đầu đọc ra `train_tokens = 0` với checkpoint TV2 | Đọc theo thứ tự ưu tiên `ckpt["train_tokens"]` → `train_args["tokens_seen"]` → `step * tokens_per_step` → `budget["total_tokens"]` (khớp đúng `49,152,000` ở `ckpt_tok49M.pt`) |
| Symlink `ln -sfn Drive/results results` trên Colab bị lồng vào thư mục `results/` đang track, mất kết quả tạm khi reset runtime | Truyền đường dẫn Drive trực tiếp qua `--save_dir` và `--ckpt_dir`, không dùng symlink |
| Chạy `UniformLM` khi cây Git còn file sửa dở làm metadata ghi `git_dirty: true` | Commit sạch trước rồi chạy lại để toàn bộ kết quả official ghi `git_dirty: false` |
| Dùng `\_` bên trong `\text{...}` trong công thức Markdown làm GitHub MathJax báo lỗi `'_' allowed only in math mode` | Tránh dấu `_` trong `\text{...}`, viết dạng chuẩn `$N_{\text{tok}}$`, `$N_{\text{char}}$` |

## 5. Kiểm chứng

- **Unit test:** `pytest -q` cho bộ TV3 đạt **13 passed**; sau khi merge nhánh `main` (có ablation + generate của TV2), toàn bộ bộ test TV2 + TV3 đạt **96 passed**. Các phép kiểm tra gồm:
  - `CustomLSTMCell` khớp `torch.nn.LSTMCell` sai số $< 10^{-5}$.
  - Tổng xác suất `_kn_prob` của `NGramLM` trên toàn vocab $\approx 1.0$ với mọi ngữ cảnh (có mặt, backoff, chưa từng thấy).
  - `GPTAdapter` load đúng `GPT("tiny_debug")` và đọc đúng `train_tokens` từ `budget` lồng nhau.
  - `analyze_errors.py` chặn cứng `split="test"` để không vi phạm quy tắc đóng băng tập test.
- **Kiểm chứng toán học `UniformLM`:** trên `val` đạt PPL `8192.00`, Avg NLL `9.0109 = ln(8192)`, BPC `3.7790`; trên `test` đạt PPL `8192.00`, BPC `3.7619` khớp chính xác `n_chars = 9,599,416`.
- **Kiểm định toàn vẹn metadata:** toàn bộ 7 file `*_v1_bpe8192_val.json`, 7 file `*_v1_bpe8192_test.json`, `scaling_gpt_v1_bpe8192.json` và `error_analysis_v1_bpe8192_val.json` đều có `tag: "official"`, `is_full_split: true` (hoặc 200 đoạn rải đều `val` cho phân tích lỗi) và `git_dirty: false`.

## 6. Nhật ký các đợt thực hiện (N1–N5, 25/11–06/12/2026)

| Đợt | Nội dung chính | Kết quả kiểm chứng |
|---|---|---|
| **Gói 1** (25–26/11) | Chuẩn hóa `src/eval/base.py`, tối ưu `NGramLM`, thêm `lstm_l3_h1024`, nâng cấp CLI & unit test; train 2 LSTM và chấm official `val` (`ctx = 512`) | `10 passed`; Val PPL: 3-gram `132.49`, 4-gram `129.06`, LSTM nhỏ `73.25`, LSTM lớn `47.91` |
| **Gói 2** (29/11) | Nối `MemmapDataset` (TV1) và `gpt_model_builder` (TV2); chuyển `run_scaling.py` sang điều phối `src.train.train`; chạy 3 điểm scaling đầu trên T4 (`bf16`) | `57 passed` (TV2+TV3); Val PPL: `scale_1m` `219.89` → `scale_3m` `84.44` → `scale_7m` `33.18` |
| **Gói 3** (01–02/12) | Thêm `UniformLM`, train bổ sung `scale_15m` (T4 → L4 `--resume`), chấm `ckpt_tok49M.pt` và `last.pt` của `main_30m`, fit Power-law 5 điểm và chạy `analyze_errors.py` trên `val` | `13 passed` (TV3); đủ 7 dòng `val` (`8192.00 → 16.95`, mốc 49M: `46.50` vs `47.91`); 5 điểm scaling $\alpha_N = 0.2255$; biểu đồ loss theo vị trí `1–512` |
| **Gói 4** (06/12) | Merge `main` (ablation + khung báo cáo), chạy đánh giá **1 lần duy nhất** toàn bộ 7 cấu hình trên `test.bin` đóng băng (NVIDIA L4, commit `de91e9a`, ~2.8 phút); điền số liệu vào `report/final/` và `README.md` | `96 passed` (TV2+TV3); 7/7 file `*_test.json` đều `git_dirty: false`; Test PPL: 4-gram `129.00`, LSTM lớn `47.16`, GPT 49M `45.79`, **GPT 30M `16.63`** (**BPC `1.1738`**) |
