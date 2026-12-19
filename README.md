# 2627_AIT3001-_Mini-GPT

Bài tập lớn môn Học sâu (Đề tài 9): Tự cài đặt mini-GPT tiếng Việt từ đầu, so sánh với baseline N-gram (Interpolated Kneser-Ney) và LSTM tự cài đặt, khảo sát Model Scaling Laws.

Tài liệu của nhóm (giao thức đánh giá, nhật ký dùng AI theo từng thành viên, tài liệu riêng từng vai trò): [`docs/README.md`](docs/README.md).

## Cài đặt môi trường Local (Python 3.13.5)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Chạy toàn bộ unit test (trên bộ giả lập ~500 KB `fixtures/sample_vi_wiki.jsonl`):

```powershell
pytest -v
```

---

## Tái lập dữ liệu từ đầu đến cuối (Thành viên 1)

Pipeline dữ liệu tuân thủ đúng thứ tự bất biến:
`Làm sạch (NFC + filter) -> Khử trùng lặp (SHA-256) -> Chia split (98/1/1, seed=42) -> Train BPE (chỉ trên train) -> Đóng gói uint16 (.bin)`.

### Bước 1: Tải, làm sạch & chia split (`prepare_data.py`)
- **Test local (fixtures):**
  ```powershell
  python -m scripts.prepare_data --config configs/data.yaml --source fixtures --inspect-n 5
  ```
- **Chạy thực chiến trên Google Colab Pro (`wikimedia/wikipedia`, `20231101.vi`):**
  ```bash
  python -m scripts.prepare_data \
    --config configs/data.yaml \
    --source hf \
    --output-dir /content/drive/MyDrive/minigpt/interim/cleaned_splits \
    --compress \
    --inspect-n 50 \
    --inspect-out /content/drive/MyDrive/minigpt/interim/sample_50_inspect.txt
  ```

#### Dữ liệu kiểm thử nhanh (smoke test)
Bản `v0_byte` (`10 MB train / 1 MB val / 1 MB test`) chỉ dùng cho smoke test và kiểm thử nhanh pipeline trên CPU:
```bash
python -m scripts.pack_data \
  --config configs/data.yaml \
  --interim-dir /content/drive/MyDrive/minigpt/interim/cleaned_splits \
  --output-dir /content/drive/MyDrive/minigpt/processed/v0_byte \
  --sanity-check
```

### Bước 3: Khảo sát cỡ từ vựng (`4096`, `8192`, `16384`) & đối chiếu `tokenizers`
```bash
python -m scripts.benchmark_vocab \
  --config configs/data.yaml \
  --source interim \
  --interim-dir /content/drive/MyDrive/minigpt/interim/cleaned_splits \
  --train-mb 40 \
  --vocab-sizes 4096 8192 16384 \
  --out-dir /content/drive/MyDrive/minigpt/vocab_benchmark
```
Nhóm đã thống nhất chốt `vocab_size = 8192` (`custom_bpe8192.json`).

### Bước 4: Đóng gói song song bản chính thức `v1_bpe8192`
```bash
python -m scripts.pack_data \
  --config configs/data.yaml \
  --interim-dir /content/drive/MyDrive/minigpt/interim/cleaned_splits \
  --tokenizer-path /content/drive/MyDrive/minigpt/vocab_benchmark/custom_bpe8192.json \
  --output-dir /content/drive/MyDrive/minigpt/processed/v1_bpe8192 \
  --batch-size 500 \
  --sanity-check
```

### Bước 5: Notebook khám phá & kiểm định (`notebooks/01_corpus_tokenizer.ipynb`)
- Mở `notebooks/01_corpus_tokenizer.ipynb`: giữ `MODE = "fixtures"` để chạy kiểm thử nhanh trên máy cá nhân, hoặc đổi `MODE = "colab"` để đọc trực tiếp dữ liệu thật từ Google Drive và chạy `Restart & Run All`.

---

## Hợp đồng giao diện dữ liệu (cho Thành viên 2 & Thành viên 3)

Mỗi thư mục phiên bản (`data/processed/<version>/`) gồm: `train.bin`, `val.bin`, `test.bin`, `tokenizer.json`, `meta.json`.

- **Định dạng nhị phân:** Mảng 1 chiều little-endian `uint16` (`dtype="<u2"` hoặc `np.uint16`), chèn **đúng 1 `eos_id`** giữa hai tài liệu liên tiếp.
- **Quy tắc bắt buộc khi tích hợp:**
  1. **Không hard-code `vocab_size` hay `eos_id`:** Luôn đọc động từ `meta.json` (`meta["vocab_size"]`, `meta["eos_id"]`).
  2. **Kiểm tra chéo `tokenizer_hash`:** So khớp `meta["tokenizer_hash"]` với SHA-256 của `tokenizer.json` (và lưu vào checkpoint GPT / kiểm tra trong adapter đánh giá).
  3. **Đóng băng `test.bin`:** Tuyệt đối không dùng `test.bin` để huấn luyện BPE hay tinh chỉnh mô hình; BPC dùng `meta["splits"][split]["n_chars"]`.

```python
import json
import numpy as np
import torch
from torch.utils.data import Dataset

with open("data/processed/v1_bpe8192/meta.json", "r", encoding="utf-8") as f:
    meta = json.load(f)
vocab_size, eos_id = meta["vocab_size"], meta["eos_id"]

class MemmapTextDataset(Dataset):
    """Đọc mảng token uint16 qua memmap với bộ nhớ gần như bằng 0."""

    def __init__(self, bin_path: str, block_size: int) -> None:
        self.data = np.memmap(bin_path, dtype="<u2", mode="r")
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.data) - self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = torch.from_numpy(
            self.data[idx : idx + self.block_size + 1].astype(np.int64)
        )
        return chunk[:-1], chunk[1:]
```

---

## Link tải dữ liệu đã đóng gói (External Storage — không đưa `.bin` vào Git)

| Phiên bản | Tokenizer | `vocab_size` | `eos_id` | Số token (`train` / `val` / `test`) | `tokenizer_hash` (SHA-256) | Link tải |
|---|---|---:|---:|---|---|---|
| `v0_byte` | `byte_level` | 257 | 256 | Lát cắt ~10 / 1 / 1 MiB | *(khớp `meta.json` khi tải)* | [Google Drive `v0_byte`](https://drive.google.com/drive/folders/1rGPjZXgi_NKcFNYaWkh2PLC1CqsP7Phn?hl=vi) |
| `v1_bpe8192` | `custom_regex_bpe` | 8192 | 256 | `263,990,187` / `2,775,101` / `2,777,879` | `951cb42b935d6a837c568a57610749a6ce1be4ce6c0d323c77ee697ae4957f68` | [Google Drive `v1_bpe8192`](https://drive.google.com/drive/folders/1uR8okWCh4y1EnIcqfWxdLkEtsV6sTXgm?hl=vi) |

### Tải dữ liệu & Kiểm tra hash (Thành viên 2 & 3)

- **Tải `v1_bpe8192` từ Google Drive và tự động kiểm tra SHA-256 + hợp đồng `.bin` / `meta.json`:**
  ```bash
  python -m scripts.download_data --version v1_bpe8192 --output-dir data/processed/v1_bpe8192
  ```
- **Tải `v0_byte` (bản debug):**
  ```bash
  python -m scripts.download_data --version v0_byte --output-dir data/processed/v0_byte
  ```
- **Chỉ kiểm tra tính toàn vẹn nếu đã copy/tải sẵn thư mục về máy (hoặc mount Google Drive trên Colab):**
  ```bash
  python -m scripts.download_data --version v1_bpe8192 --output-dir data/processed/v1_bpe8192 --verify-only
  ```
- **Kiểm tra leakage (exact + near-duplicate mẫu), dead token và `chars/token` từng split (`v1_bpe8192`):**
  ```bash
  python -m scripts.check_quality \
    --config configs/data.yaml \
    --interim-dir /content/drive/MyDrive/minigpt_data/interim/cleaned_splits \
    --processed-dir /content/drive/MyDrive/minigpt_data/processed/v1_bpe8192 \
    --out-json /content/drive/MyDrive/minigpt_data/processed/v1_bpe8192/quality_audit.json
  ```

### Tạo các tập con Data Scaling lồng nhau (`10%`, `25%`, `50%` từ `v1_bpe8192`)
```bash
python -m scripts.build_scaling_subsets \
  --config configs/data.yaml \
  --base-dir /content/drive/MyDrive/minigpt_data/processed/v1_bpe8192 \
  --interim-dir /content/drive/MyDrive/minigpt_data/interim/cleaned_splits \
  --output-parent /content/drive/MyDrive/minigpt_data/processed \
  --fractions 0.10 0.25 0.50 \
  --seed 42
```
*(Tự động hoán vị cố định theo `seed`, cắt lồng nhau `10% ⊂ 25% ⊂ 50% ⊂ 100%`, dùng chung `val.bin`, `test.bin`, `tokenizer.json` của `v1_bpe8192`, và chạy verify hash/EOS. Xem thiết kế thí nghiệm chi tiết tại [docs/data_scaling_plan.md](docs/data_scaling_plan.md).)*

### Chạy lại thí nghiệm Data Scaling (`scale_7m`, cố định $D = 147{,}587{,}072$ token)
```bash
# 1) Huấn luyện 4 mốc trên GPU L4/A100 (--compile): frac0.10, frac0.25, frac0.50 và mốc 100% (v1_bpe8192)
for FRAC in 0.10 0.25 0.50; do
  python -m src.train.train \
    --config configs/gpt/scaling.yaml --preset scale_7m \
    --data_dir data/processed/v1_bpe8192_frac${FRAC} \
    --out_dir runs/checkpoints --log_dir runs/logs --results_dir results \
    --run_id ds_scale7m_frac${FRAC} --device cuda --compile
done

python -m src.train.train \
  --config configs/gpt/scaling.yaml --preset scale_7m \
  --data_dir data/processed/v1_bpe8192 \
  --out_dir runs/checkpoints --log_dir runs/logs --results_dir results \
  --run_id ds_scale7m_frac1.00 --device cuda --compile

# 2) Đánh giá chính thức trên toàn bộ val.bin cho cả 4 mốc
for RUN_ID in ds_scale7m_frac0.10 ds_scale7m_frac0.25 ds_scale7m_frac0.50 ds_scale7m_frac1.00; do
  python -m scripts.run_eval_all \
    --data_dir data/processed/v1_bpe8192 --split val --ctx 512 \
    --skip_uniform --skip_ngram \
    --gpt_ckpt runs/checkpoints/${RUN_ID}/last.pt --gpt_name ${RUN_ID} \
    --save_dir results/data_scaling
done

# 3) Vẽ đồ thị & xuất bảng tổng hợp Data Scaling
python -m scripts.plot_data_scaling
```

---

## Đánh giá sinh văn bản & Báo cáo LaTeX (ACL)

- **Bộ prompt chuẩn (`configs/prompts.txt`):** Gồm 20 đoạn mở đầu tiếng Việt đa lĩnh vực (1 prompt/dòng, UTF-8 NFC) dùng cho `scripts/generate.py` và đánh giá định tính/định lượng chiến lược giải mã.
- **Đo độ đa dạng (`distinct-n`) và tỷ lệ lặp $n$-gram (`scripts/eval_sampling.py`):**
  ```bash
  python -m scripts.eval_sampling \
    --input results/sampling_outputs.jsonl \
    --unit word \
    --out-json results/sampling_metrics.json \
    --out-csv results/sampling_metrics.csv \
    --out-md results/sampling_metrics.md
  ```
  *(Hỗ trợ cả `.jsonl` lẫn `.json`, nhiều file đầu vào cùng lúc, tự tách tiền tố `prompt` nếu record chỉ có `full_text`, và tùy chọn `--unit token --tokenizer-path .../tokenizer.json`.)*
- **Báo cáo ACL (XeLaTeX + BibTeX):** [report/final/](report/final/README.md)

---

## Mô hình GPT (Thành viên 2)

Phân công (phần AI dựng, phần tự cài) và những gì rút ra khi làm: `docs/ai_usage/role2_gpt.md`.

```powershell
pytest -q tests/test_gpt.py tests/test_train.py        # chấm từng phần: thêm -k attention, -k train_step, ...
python -m scripts.smoke_test                            # train → checkpoint → load → eval → generate trên v0_byte (CPU)
python -m src.train.train --config configs/gpt/tiny_debug.yaml
```

Trên Colab (GPU), model chính và thang scaling (quyết định A–C: 8×512, `block_size` 512, D = 20 × N_non-emb):

```bash
python -m src.train.train --config configs/gpt/main_30m.yaml --device cuda
python -m src.train.train --config configs/gpt/scaling.yaml --preset scale_3m --device cuda
python -m src.train.train --config configs/gpt/main_30m.yaml --device cuda --resume checkpoints/<run_id>/last.pt
```

- Checkpoint: `checkpoints/<run_id>/{best,last}.pt` (bị gitignore), theo hợp đồng `{state_dict, config, tokenizer_meta, step, val_loss}`. TV3 load bằng `GPTAdapter.from_checkpoint(path, model_builder=src.train.checkpoint.gpt_model_builder)`.
- Log TensorBoard: `logs/tb/<run_id>`. Tóm tắt mỗi run (config, số tham số, số token, token/tham số, commit, phần cứng): `results/train_<run_id>.json`.

**Sinh văn bản** (`scripts/generate.py`, kiểm tra hash tokenizer khớp checkpoint; mặc định thêm `<|endoftext|>` trước prompt và dừng ở `<|endoftext|>` đầu tiên):

```bash
python -m scripts.generate --ckpt checkpoints/<run_id>/last.pt --prompt "Việt Nam là"
python -m scripts.generate --ckpt checkpoints/<run_id>/last.pt --prompts_file configs/prompts.txt --greedy --out results/samples/greedy.jsonl
python -m scripts.generate --ckpt checkpoints/<run_id>/last.pt --prompt "Nguyễn Du" --top_k 0 --top_p 0.9 --num_samples 3 --seed 1
```

**Ablation kiến trúc** (kế hoạch mục 7, cỡ `scale_7m`, cùng D = 147.587.072 token): baseline là điểm scaling 7M, hai biến thể bật cờ trong `GPTConfig` (`pos_type`, `norm_type`, `mlp_type`; mặc định giữ nguyên model cũ):

```bash
python -m src.train.train --config configs/gpt/scaling.yaml --preset scale_7m --device cuda   # baseline (TV3 chạy trong thang scaling)
python -m src.train.train --config configs/gpt/ablation_rope.yaml --device cuda                # RoPE
python -m src.train.train --config configs/gpt/ablation_llama.yaml --device cuda               # RoPE + RMSNorm + SwiGLU
pytest -q tests/test_llama_ablation.py tests/test_generate_script.py
```

---

## Baseline, Đánh giá & Scaling (Thành viên 3)

Phân công (phần AI dựng, phần tự làm) và những gì rút ra khi làm: [`docs/ai_usage/role3_eval.md`](docs/ai_usage/role3_eval.md). Quy chuẩn đánh giá, đếm tham số (Kaplan et al., 2020) và luật ngân sách scaling: [`docs/eval_protocol.md`](docs/eval_protocol.md).

### Link tải Checkpoint đã huấn luyện (External Storage — đã mở quyền Xem cho người có link)

| Mô hình | File checkpoint | Non-Emb Params | Train Tokens | Link tải (Google Drive) |
|---|---|---:|---:|---|
| **Mini-GPT 30M (chính)** | `checkpoints/gpt_main_30m_v1/last.pt` | 25,174,528 | 503,513,088 | [Google Drive `last.pt`](https://drive.google.com/file/d/1Er15vxab1SL6nzt1815CkDL5dKFDdvNM/view?usp=drive_link) |
| Mini-GPT 30M (mốc 49M) | `checkpoints/gpt_main_30m_v1/ckpt_tok49M.pt` | 25,174,528 | 49,152,000 | [Google Drive `ckpt_tok49M.pt`](https://drive.google.com/file/d/1GanuslwhknKS6QuzL64jnKq6LjHcxwIX/view?usp=sharing) |
| LSTM lớn (`3L×1024`) | `results/checkpoints/lstm_l3_h1024_v1_bpe8192_best.pt` | 25,180,160 | 49,152,000 | [Google Drive `lstm_l3_h1024`](https://drive.google.com/file/d/1wkCI4PzMIittrs9XOywfIbegT4Y88z-e/view?usp=drive_link) |
| LSTM nhỏ (`2L×256`) | `results/checkpoints/lstm_l2_h256_v1_bpe8192_best.pt` | 1,051,136 | 24,576,000 | [Google Drive `lstm_l2_h256`](https://drive.google.com/file/d/1t5XBX5Xy0o77ehKVsXiLeSPHymWLfZg3/view?usp=drive_link) |

### Tái lập nhanh từ clone sạch (1 lệnh ra bảng kết quả)

```bash
# 1. Clone sạch, cài phụ thuộc & chạy toàn bộ unit test (pass khi chưa có data/)
git clone https://github.com/flamocodeallday/2627_AIT3001-_Mini-GPT.git
cd 2627_AIT3001-_Mini-GPT
pip install -r requirements.txt
pytest -q

# 2. Tải bộ dữ liệu chính thức v1_bpe8192 và tự kiểm tra SHA-256
python -m scripts.download_data --version v1_bpe8192 --output-dir data/processed/v1_bpe8192

# 3. Tải các checkpoint ở bảng trên vào đúng đường dẫn, rồi chạy 1 lệnh ra lại bảng kết quả (val / test)
python -m scripts.run_eval_all \
  --data_dir data/processed/v1_bpe8192 --split val --ctx 512 --ngram_train_tokens 10000000 \
  --lstm_ckpts results/checkpoints/lstm_l2_h256_v1_bpe8192_best.pt results/checkpoints/lstm_l3_h1024_v1_bpe8192_best.pt \
  --gpt_ckpt checkpoints/gpt_main_30m_v1/last.pt --gpt_name gpt_main_30m
```

- Đầu ra: `results/<model_name>_v1_bpe8192_<split>.json` (đủ `train_config`, `train_tokens`, `is_full_split`, `hardware`, `eval_time_sec`, `git_commit`, `git_dirty`) và bảng tổng hợp `results/summary_v1_bpe8192_<split>.{md,csv}`.
- Đổi `--split test` để chạy lại đánh giá trên tập kiểm thử đóng băng (hoặc chạy pipeline tổng hợp: `python -m scripts.run_pipeline --data_dir data/processed/v1_bpe8192 --ctx 512 --run_eval`).

**Huấn luyện Baseline LSTM, Model Scaling & Phân tích lỗi** (`ctx = 512`, D = 20 × N_non-emb):

```bash
python -m scripts.train_lstm --data_dir data/processed/v1_bpe8192 --preset small --ctx 512 --batch_size 16 --max_steps 3000 --eval_interval 500                    # lstm_l2_h256 (~1.05M non-emb)
python -m scripts.train_lstm --data_dir data/processed/v1_bpe8192 --preset large --ctx 512 --batch_size 16 --grad_accum 2 --lr 1e-3 --max_steps 3000 --eval_interval 500  # lstm_l3_h1024 (~25.18M non-emb)
python -m scripts.run_scaling --arch gpt --data_dir data/processed/v1_bpe8192 --ctx 512 --token_multiplier 20                                                      # điều phối src.train.train + configs/gpt/scaling.yaml
python -m scripts.analyze_errors --data_dir data/processed/v1_bpe8192 --split val --ctx 512 --num_chunks 200 \
  --lstm_ckpt results/checkpoints/lstm_l3_h1024_v1_bpe8192_best.pt --gpt_ckpt checkpoints/gpt_main_30m_v1/last.pt --save_dir results
```

- Đầu ra scaling & phân tích lỗi: `results/scaling_gpt_v1_bpe8192.json`, `results/scaling_law_gpt_v1_bpe8192.png`, `results/error_analysis_v1_bpe8192_val.{md,json}`, và `results/error_analysis_pos_v1_bpe8192_val.png`.

### Kết quả Official trên toàn bộ `val` và `test` (`v1_bpe8192`, `ctx = 512`)
Chi tiết tại [`results/summary_v1_bpe8192_val.md`](results/summary_v1_bpe8192_val.md) và [`results/summary_v1_bpe8192_test.md`](results/summary_v1_bpe8192_test.md) (`is_full_split: true`, `git_dirty: false`):

| Model | Non-Emb Params | Train Tokens | Val PPL | **Test PPL** | Val BPC | **Test BPC** |
|---|---:|---:|---:|---:|---:|---:|
| `uniform_baseline` | 0 | 0 | 8192.00 | **8192.00** | 3.7790 | **3.7619** |
| `ngram_kn_n3` | 5,687,280* | 10,000,000 | 132.49 | **131.45** | 2.0493 | **2.0368** |
| `ngram_kn_n4` | 13,056,157* | 10,000,000 | 129.06 | **129.00** | 2.0383 | **2.0289** |
| `lstm_l2_h256` | 1,051,136 | 24,576,000 | 73.25 | **72.14** | 1.8007 | **1.7863** |
| `lstm_l3_h1024` | 25,180,160 | 49,152,000 | 47.91 | **47.16** | 1.6227 | **1.6088** |
| `gpt_main_30m_tok49M` | 25,174,528 | 49,152,000 | 46.50 | **45.79** | 1.6102 | **1.5965** |
| **`gpt_main_30m`** | **25,174,528** | **503,513,088** | **16.95** | **16.63** | **1.1869** | **1.1738** |

- **Model Scaling (5 điểm GPT, D = 20 × N_non-emb):** `scale_1m` (219.89) → `scale_3m` (84.44) → `scale_7m` (33.18) → `scale_15m` (21.85) → `main_30m` (16.95), độ dốc Power-law $\alpha_N = 0.2255$ ([`scaling_gpt_v1_bpe8192.json`](results/scaling_gpt_v1_bpe8192.json), [`scaling_law_gpt_v1_bpe8192.png`](results/scaling_law_gpt_v1_bpe8192.png)).

---

## Truy vết Kết quả Báo cáo: Bảng / Hình → Script / Notebook → File kết quả

Bảng dưới đây ánh xạ từng bảng và hình trong báo cáo cuối kỳ ([`report/final/main.tex`](report/final/main.tex)) tới đúng script/notebook tạo số liệu và file kết quả tương ứng trong repo:

| Bảng / Hình trong báo cáo | Nội dung | Script / Notebook sinh kết quả | File kết quả / Hình đầu ra |
|---|---|---|---|
| Bảng `tab:gpt-config` (Mục 3.2) | Cấu hình 5 cỡ Mini-GPT (`scale_1m` → `main_30m`) | [`configs/gpt/scaling.yaml`](configs/gpt/scaling.yaml), [`configs/gpt/main_30m.yaml`](configs/gpt/main_30m.yaml) (kiểm khớp qua [`tests/test_gpt.py`](tests/test_gpt.py)) | `results/train_scaling_scale_*_v1_bpe8192.json` trong [`results/`](results/), [`results/scaling_gpt_v1_bpe8192.json`](results/scaling_gpt_v1_bpe8192.json) |
| Hình `fig:gpt-arch` (Mục 3.2) | Sơ đồ kiến trúc Mini-GPT chính & nhánh ablation | Vẽ TikZ đối chiếu [`src/model/gpt.py`](src/model/gpt.py) | [`report/final/sections/03b_method_gpt.tex`](report/final/sections/03b_method_gpt.tex) |
| Bảng `tab:self-vs-lib` (Mục 3.4) | Phân định mô-đun tự cài đặt và thư viện đối chiếu | Tổng hợp từ [`src/data/`](src/data/), [`src/model/`](src/model/), [`src/train/`](src/train/), [`src/eval/`](src/eval/) | [`report/final/sections/03_method.tex`](report/final/sections/03_method.tex) |
| Bảng `tab:corpus-stats` (Mục 4.1) & Phụ lục A, B (`tab:vocab-benchmark`) | Thống kê `v1_bpe8192`, khảo sát vocab `4096/8192/16384`, Quality Audit | [`scripts/prepare_data.py`](scripts/prepare_data.py), [`scripts/pack_data.py`](scripts/pack_data.py), [`scripts/benchmark_vocab.py`](scripts/benchmark_vocab.py), [`scripts/check_quality.py`](scripts/check_quality.py), [`notebooks/01_corpus_tokenizer.ipynb`](notebooks/01_corpus_tokenizer.ipynb) | `meta.json` & `quality_audit.json` trên [Google Drive `v1_bpe8192`](https://drive.google.com/drive/folders/1uR8okWCh4y1EnIcqfWxdLkEtsV6sTXgm?hl=vi) (file `.bin`/audit không đưa vào Git) |
| Bảng `tab:data-scaling-subsets` (Mục 4.1) | 4 tập con lồng nhau `frac0.10 / 0.25 / 0.50 / 1.00` | [`scripts/build_scaling_subsets.py`](scripts/build_scaling_subsets.py) ([`src/data/scaling.py`](src/data/scaling.py)) | `meta.json` từng tập con trên Drive ([`docs/data_scaling_plan.md`](docs/data_scaling_plan.md)) |
| Bảng `tab:main-results` (Mục 4.3) | So sánh 7 mô hình (`Uniform`, `KN 3/4-gram`, `LSTM 2L/3L`, `GPT 30M @ 49M`, `GPT 30M`) trên `val` & `test` | [`scripts/train_lstm.py`](scripts/train_lstm.py), [`src/train/train.py`](src/train/train.py), [`scripts/run_eval_all.py`](scripts/run_eval_all.py) | [`results/summary_v1_bpe8192_val.md`](results/summary_v1_bpe8192_val.md), [`results/summary_v1_bpe8192_test.md`](results/summary_v1_bpe8192_test.md), các file `<model>_v1_bpe8192_{val,test}.json` trong [`results/`](results/) |
| Bảng `tab:model-scaling` & Hình `fig:model-scaling` (Mục 5.1) | Model Scaling 5 điểm GPT ($D = 20 \times N_{\text{non-emb}}$, $\alpha_N = 0.2255$) | [`scripts/run_scaling.py`](scripts/run_scaling.py) (điều phối [`src/train/train.py`](src/train/train.py) + [`configs/gpt/scaling.yaml`](configs/gpt/scaling.yaml)) | [`results/scaling_gpt_v1_bpe8192.json`](results/scaling_gpt_v1_bpe8192.json), [`results/scaling_law_gpt_v1_bpe8192.png`](results/scaling_law_gpt_v1_bpe8192.png), [`report/final/figures/scaling_law_gpt_v1_bpe8192.png`](report/final/figures/scaling_law_gpt_v1_bpe8192.png) |
| Bảng `tab:data-scaling-results` & Hình `fig:data-scaling` (Mục 5.2) | Data Scaling trên `scale_7m` (`100% / 50% / 25% / 10%`) | [`src/train/train.py`](src/train/train.py), [`scripts/run_eval_all.py`](scripts/run_eval_all.py), tổng hợp & vẽ bằng [`scripts/plot_data_scaling.py`](scripts/plot_data_scaling.py) | [`results/data_scaling/data_scaling_scale7m_summary.md`](results/data_scaling/data_scaling_scale7m_summary.md), [`results/data_scaling/`](results/data_scaling/), [`results/train_ds_scale7m_frac1.00.json`](results/train_ds_scale7m_frac1.00.json), [`report/final/figures/data_scaling_scale7m.pdf`](report/final/figures/data_scaling_scale7m.pdf) |
| Bảng `tab:ablation-arch` (Mục 5.3) | Ablation kiến trúc ở `scale_7m` (GPT-2 vs `+ RoPE` vs `LLaMA`) | [`src/train/train.py`](src/train/train.py) ([`ablation_rope.yaml`](configs/gpt/ablation_rope.yaml), [`ablation_llama.yaml`](configs/gpt/ablation_llama.yaml)), [`scripts/run_eval_all.py`](scripts/run_eval_all.py), [`run_ablation_log_20261204.ipynb`](results/run_ablation_7m/run_ablation_log_20261204.ipynb) | Thư mục [`results/run_ablation_7m/`](results/run_ablation_7m/) |
| Bảng `tab:sampling-results` (Mục 5.4) | Đánh giá chiến lược giải mã (`Greedy`, `Temp`, `Top-k`, `Top-p`) trên 20 prompt | [`scripts/generate.py`](scripts/generate.py) ([`configs/prompts.txt`](configs/prompts.txt)) → [`scripts/eval_sampling.py`](scripts/eval_sampling.py) | Thư mục [`results/samples/`](results/samples/) (vd. [`gpt_main_greedy.jsonl`](results/samples/gpt_main_greedy.jsonl)) và file `--out-{json,csv,md}` từ [`scripts/eval_sampling.py`](scripts/eval_sampling.py) |
| Bảng `tab:data-error-analysis` (Mục 5.5) & Phụ lục C (`tab:top15-error-tokens`) | Phân rã lỗi Mini-GPT 30M theo loại token, hạng tần suất `train.bin` & Top-15 token lỗi cao nhất | [`scripts/analyze_data_errors.py`](scripts/analyze_data_errors.py) | [`results/data_error_analysis_v1_bpe8192_val.md`](results/data_error_analysis_v1_bpe8192_val.md), [`results/data_error_analysis_v1_bpe8192_val.json`](results/data_error_analysis_v1_bpe8192_val.json) |
| Bảng `tab:pos-loss` & Hình `fig:pos-loss` (Mục 5.5) | So sánh 3 họ mô hình (`4-gram KN`, `LSTM 3L×1024`, `GPT 30M`) theo vị trí `1–512` | [`scripts/analyze_errors.py`](scripts/analyze_errors.py) | [`results/error_analysis_v1_bpe8192_val.md`](results/error_analysis_v1_bpe8192_val.md), [`results/error_analysis_v1_bpe8192_val.json`](results/error_analysis_v1_bpe8192_val.json), [`results/error_analysis_pos_v1_bpe8192_val.png`](results/error_analysis_pos_v1_bpe8192_val.png), [`report/final/figures/error_analysis_pos_v1_bpe8192_val.png`](report/final/figures/error_analysis_pos_v1_bpe8192_val.png) |
