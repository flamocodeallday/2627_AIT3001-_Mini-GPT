# AI usage — Thành viên 3 (Quang): Baseline, đánh giá & scaling (`src/eval/`)

> Mục lục và quy ước chung: [`README.md`](README.md).  
> Ghi nhận trung thực theo quy định môn học: phần nào do AI viết/hỗ trợ, phần nào sinh viên tự cài đặt, quyết định thiết kế, vận hành thực nghiệm và kiểm chứng.

---

### Gói 1: Chuẩn hóa lõi đánh giá, Baseline N-gram/LSTM & Unit Tests (25–26/11/2026)

- **Công cụ:** Antigravity / Coding Agent.
- **AI viết / AI hỗ trợ:**
  - Tái cấu trúc `src/eval/base.py` (`EvalMetrics`, `evaluate_model`) bổ sung đầy đủ metadata tái lập (`train_config`, `train_tokens`, `num_tokens`, `is_full_split`, `hardware`, `eval_time_sec`, `git_commit`, `git_dirty`).
  - Tối ưu hóa đếm tần suất `NGramLM.fit()` bằng NumPy `uint64` bit-packing và sửa chuẩn hóa `continuation_unique_next` trong `_kn_prob`.
  - Hỗ trợ viết các test chạy độc lập trên clone sạch (`tests/test_eval_and_ngram.py`, `tests/test_lstm.py`, `tests/test_gpt_adapter.py` dùng `DummyGPT` và `pytest.skip` khi thiếu `data/`).
  - Bổ sung `--preset`, `--grad_accum`, `--max_tokens`, `--resume` cho `scripts/train_lstm.py`, `--lstm_ckpts`/`--gpt_ckpt` cho `scripts/run_eval_all.py`, và `scripts/run_pipeline.py` đa nền tảng.
  - Soạn thảo `docs/eval_protocol.md` (v1) và mục hướng dẫn TV3 trong `README.md`.
- **Sinh viên tự làm:**
  - Tự cài đặt và nắm vững logic lõi của `NGramLM` (Interpolated Kneser-Ney smoothing: công thức discount $d=0.75$, trọng số $\lambda$, xác suất continuation ở bậc cơ sở) và `CustomLSTMCell` / `LSTMLM` (4 cổng $i, f, g, o$, cập nhật $c_t, h_t$, khởi tạo forget-gate bias $= 1.0$, weight tying).
  - Đọc và rà soát `brief-tv3-lam-lai.md`, chốt cấu hình `lstm_l3_h1024` (~25.18M non-emb) tương đương GPT chính, tự thiết lập môi trường Colab Pro + Google Drive, huấn luyện `lstm_l2_h256` và `lstm_l3_h1024` (`ctx=512`), và chạy đánh giá official toàn bộ `val` `v1_bpe8192`.
- **Kiểm chứng:** `pytest -q` pass (**10 passed** trên clone sạch); xác nhận `CustomLSTMCell` khớp `torch.nn.LSTMCell` sai số $< 10^{-5}$; kiểm tra tổng `_kn_prob` trên toàn vocab $\approx 1.0$ với mọi loại ngữ cảnh; bảng official `val` (`ctx=512`, `git_dirty: false`) đạt PPL `132.49` (3-gram), `129.06` (4-gram), `73.25` (LSTM nhỏ), `47.91` (LSTM lớn).

---

### Gói 2: Tích hợp TV1/TV2 & Điều phối GPT Scaling theo Kế hoạch Tuần 3 (29/11/2026)

- **Công cụ:** Antigravity / Coding Agent.
- **AI viết / AI hỗ trợ:**
  - Nối `DatasetBundle` (`src/eval/base.py`) dùng chung `MemmapDataset` (`src/data/pack.py` của TV1).
  - Cập nhật `GPTAdapter.from_checkpoint()` (`src/eval/gpt_adapter.py`) ưu tiên đọc `train_args["tokens_seen"]` trước `train_args["budget"]`, và nối `run_eval_all.py` dùng `gpt_model_builder` của TV2.
  - Chuyển `scripts/run_scaling.py` thành script điều phối gọi trực tiếp `src.train.train` + `configs/gpt/scaling.yaml` cho `--arch gpt`, chấm `last.pt` trên toàn bộ `val`, chỉ fit Power-law khi có $\ge 4$ điểm.
  - Cập nhật `docs/eval_protocol.md` (Mục 5) theo 7 điểm chốt tuần 3 và bổ sung test tích hợp thật với `GPT("tiny_debug")` trong `tests/test_gpt_adapter.py`.
- **Sinh viên tự làm:**
  - Đồng bộ nhánh mới `feat/tv3-gpt-scaling` từ `main` sau khi TV1 + TV2 merge; kiểm soát hợp đồng giao diện giữa 3 thành viên (không sửa `src/data/`, `src/model/`, `src/train/`).
  - Trực tiếp vận hành chạy Colab cho 3 điểm GPT scaling đầu tiên (`scale_1m`, `scale_3m`, `scale_7m`, $D = 20 \times N_{\text{non-emb}}$) và rà soát từng file JSON/PNG kết quả trên Drive.
- **Kiểm chứng:** Bộ test TV2 + TV3 đạt **57/57 passed**; 3 điểm scaling đầu cho kết quả đơn điệu đẹp (`219.89` → `84.44` → `33.18`) với `git_dirty: false`.

---

### Gói 3: Hoàn tất 5 điểm Scaling, Chấm GPT Chính, `UniformLM` & Phân tích Lỗi (01–02/12/2026)

- **Công cụ:** Antigravity / Coding Agent.
- **AI viết / AI hỗ trợ:**
  - Thêm `UniformLM` (`src/eval/base.py`, `scripts/run_eval_all.py`) xuất dòng baseline ngẫu nhiên đều vào bảng official.
  - Xây dựng `scripts/analyze_errors.py` và `tests/test_error_analysis.py` phục vụ phân tích lỗi 3 mô hình (loss theo vị trí ngữ cảnh `1–512`, theo loại token, trích đoạn gap lớn/khó nhất, sinh đối chiếu kèm `rep3`).
- **Sinh viên tự làm:**
  - Tự huấn luyện bổ sung điểm thứ 4 `scale_15m` (`283.25M` tokens, T4 → L4 `--resume`) để đường scaling đủ **5 điểm** trước hạn.
  - Tiếp nhận checkpoint của TV2 (`ckpt_tok49M.pt` và `last.pt`), tự chạy đánh giá official trên toàn bộ `val` (`NVIDIA L4`), ghép đủ 5 điểm fit Power-law ($\alpha_N = 0.2255$), và chạy phân tích lỗi 3 mô hình trên `val`.
- **Kiểm chứng:** `pytest -q` cho bộ TV3 đạt **13/13 passed**; bảng official đủ 7 dòng (`Uniform` 8192.00 → `gpt_main_30m` 16.95, riêng mốc 49.15M token GPT đạt 46.50 vs LSTM 47.91); toàn bộ file kết quả đều `is_full_split: true` và `git_dirty: false`.

---

## Kiến thức cốt lõi & điểm trọng tâm cần nắm (phục vụ vấn đáp)

1. **Interpolated Kneser-Ney (`NGramLM`):**
   - Khác với Laplace/Stupid Backoff, Kneser-Ney trừ đi một lượng $d = 0.75$ (*absolute discounting*) ở bậc cao rồi nội suy với bậc thấp hơn có trọng số $\lambda(\text{prefix}) = \frac{d \cdot N_{1+}(\text{prefix}, \bullet)}{c(\text{prefix})}$.
   - Ở bậc cơ sở (unigram), dùng **xác suất continuation** $P_{\text{cont}}(w) \propto |\{w_{i-1} : c(w_{i-1}, w) > 0\}|$ (số ngữ cảnh đứng trước khác nhau, không phải tần suất thô — ví dụ từ *"Francisco"* hay đứng sau *"San"* nên có $P_{\text{cont}}$ thấp).
2. **`CustomLSTMCell` (`src/eval/lstm.py`):**
   - Tự cài đặt 4 cổng: $i_t = \sigma(\dots)$ (input), $f_t = \sigma(\dots)$ (forget, bias khởi tạo $= 1.0$ để tránh mất gradient sớm), $g_t = \tanh(\dots)$ (candidate), $o_t = \sigma(\dots)$ (output); cập nhật $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ và $h_t = o_t \odot \tanh(c_t)$.
   - Giải thích được **tại sao LSTM chậm hơn GPT ~10×**: phải duyệt tuần tự `for t in range(512)` trong Python, còn GPT tính song song toàn bộ 512 vị trí qua phép nhân ma trận.
3. **Đo lường chuẩn & Công bằng (`evaluate_model`):**
   - Chia đoạn không chồng lấn `ctx = 512`, reset ngữ cảnh đầu mỗi đoạn cho cả LSTM và GPT; tính `reduction="sum"` để không sai số ở phần đuôi `< ctx`.
   - $\text{PPL} = \exp(\text{total\_nll} / \text{num\_tokens})$ (so cùng tokenizer); $\text{BPC} = \text{total\_nll} / (\text{n\_chars} \cdot \ln 2)$ (so chéo tokenizer).
   - So sánh quy mô theo **`non_embedding_params`** (Kaplan et al., 2020: loại bỏ token + position embedding), lý giải được vì sao `lstm_l3_h1024` có `total_params` lớn hơn `gpt_main_30m` (~33.6M vs ~29.6M) dù `non_embedding_params` bằng nhau (~25.18M).
4. **Scaling Laws & Phân tích lỗi:**
   - Luật ngân sách $D = 20 \times N_{\text{non-emb}}$, cosine decay về `min_lr` đúng cuối từng run (`last.pt`). Đường log-log 5 điểm cho $\alpha_N = 0.2255$.
   - Biểu đồ loss theo vị trí (`1–512`) chứng minh nút thắt trạng thái ẩn của LSTM (loss chững sau vị trí ~65) so với Self-Attention của GPT (loss giảm liên tục đến vị trí 512).
