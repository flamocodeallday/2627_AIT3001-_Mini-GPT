# AI usage — Thành viên 1: Corpus & Tokenizer (`src/data/`)

> Mục lục và quy ước chung: [`README.md`](README.md).

## Tuần 2

### Gói 1: Khung Repo & Pipeline làm sạch/chia dữ liệu (`16/11/2026`)
- **Công cụ sử dụng:** Trợ lý AI lập trình (Antigravity).
- **Mục đích:**
  - Thiết kế cấu trúc repo ban đầu (`pyproject.toml`, `requirements.txt`, `configs/data.yaml`, `.gitignore`).
  - Viết module streaming `src/data/clean.py`, `src/data/split.py`, `src/data/config.py`, script CLI `scripts/prepare_data.py`, bộ dữ liệu giả lập `fixtures/sample_vi_wiki.jsonl`, và unit test `tests/test_clean.py`, `tests/test_split.py`.
- **Kiểm chứng & nắm bắt kiến thức:**
  - Kiểm tra toàn bộ logic NFC, loại ký tự điều khiển `Cc`/`Cf`, quy tắc cắt tiêu đề Wikipedia tiếng Việt ở đầu dòng, dedup trước split để tránh leakage, và cơ chế streaming $O(1)$ RAM.
  - Chạy `pytest` trên bộ fixture ~500 KB và đối chiếu kết quả thực tế (11 passed).

### Gói 2: Giao diện Tokenizer chung, `ByteTokenizer` & Đóng gói `.bin` (`16/11/2026`)
- **Công cụ sử dụng:** Trợ lý AI lập trình (Antigravity).
- **Mục đích:**
  - Thiết kế `src/data/tokenizer_base.py` với descriptor hỗ trợ đồng thời `Tokenizer.load(path)` và `tok.load(path)`, hàm băm SHA-256 trên 1 file JSON duy nhất.
  - Cài đặt `src/data/pack.py` (`ByteTokenizer` `vocab_size=257`, `eos_id=256`, mặc định `allow_special=False`, hàm `build_bins` ghi đệm `uint16`, `MemmapDataset`), CLI `scripts/pack_data.py`, snippet PyTorch trong `README.md` và `tests/test_pack.py`.
- **Kiểm chứng & nắm bắt kiến thức:**
  - Xác nhận cơ chế mã hóa byte thô không đụng `eos_id` khi gặp chuỗi literal `<|endoftext|>`, chèn đúng 1 `eos_id` giữa các bài, đếm `n_chars` theo đúng text sau chuẩn hóa, và chạy `pytest` + CLI `--sanity-check` trên fixtures (15 passed).

### Gói 3: Tự cài đặt Regex-BPE (`src/data/bpe.py`, `18/11/2026`)
- **Công cụ sử dụng:** Trợ lý AI lập trình (Antigravity).
- **Mục đích:**
  - Thiết kế lớp `CustomBPE` kế thừa `BaseTokenizer` với regex pre-tokenization riêng cho tiếng Việt (`[\p{L}\p{M}]+` giữ liền dấu tổ hợp), train theo tần suất cụm pre-token duy nhất kết hợp chỉ mục đảo `pair_to_chunks` + max-heap cập nhật gia tăng, encode có memoization cache (giới hạn dung lượng để không tràn RAM trên 1,6 GB) và `save`/`load` 1 file JSON mã hóa Base64.
  - Viết `tests/test_bpe.py` kiểm chứng đối chiếu với vòng lặp BPE tham chiếu, ca biên tiếng Việt NFC/NFD, emoji, ký tự điều khiển, `<|endoftext|>`, và tích hợp `build_bins`.
- **Kiểm chứng & nắm bắt kiến thức:**
  - Hiểu rõ bất biến cập nhật delta trong `pair_counts` và lý do phải đẩy lại cặp vào heap khi tần suất giảm (lazy deletion heap).
  - Chạy `pytest -v` toàn bộ repo (19 passed).

### Gói 4 (Bước 1): Khảo sát cỡ từ vựng & Đối chiếu thư viện chuẩn (`18/11/2026`)
- **Công cụ sử dụng:** Trợ lý AI lập trình (Antigravity).
- **Mục đích:**
  - Viết module `src/data/vocab_eval.py` và CLI `scripts/benchmark_vocab.py` để train & lưu `custom_bpe{4096,8192,16384}.json`, tính Compression Ratio (`n_bytes/n_tokens`, `n_chars/n_tokens`), Fertility (`n_tokens/n_words`), tốc độ train/encode và chi phí tham số Embedding ($V \times d_{\text{model}}$ với $d_{\text{model}} \in \{256, 384, 512\}$, weight tying) trên ngân sách 10M và 30M.
  - Đối chiếu trực tiếp trên cùng mẫu `train` và `val` với Byte-level BPE của HuggingFace `tokenizers` (chỉ dùng benchmark theo Quyết định #5).
  - Viết `tests/test_vocab_benchmark.py` test trên `fixtures` với cỡ vocab `[300, 350]`.
- **Kiểm chứng & nắm bắt kiến thức:**
  - Hiểu rõ ý nghĩa của weight tying ($V \times d_{\text{model}}$ dùng chung cho embedding và LM head) và lý do so sánh BPC/compression ratio thay vì perplexity giữa các tokenizer khác cỡ vocab.
  - Chạy `pytest -v` toàn bộ repo (21 passed) và chạy thử CLI `benchmark_vocab` trên `fixtures`.

### Gói 5 (Phần 1): Đóng gói song song `v1_bpe8192` bằng `ProcessPoolExecutor` (`22/11/2026`)
- **Công cụ sử dụng:** Trợ lý AI lập trình (Antigravity).
- **Mục đích:**
  - Nâng cấp `src/data/pack.py` (`build_bins`, `_pack_single_split_parallel`, `load_tokenizer`) và `scripts/pack_data.py` hỗ trợ `--tokenizer-path` (copy nguyên file `tokenizer.json` để giữ nguyên SHA-256 `tokenizer_hash`) và `--workers` (mặc định `os.cpu_count()`).
  - Thiết kế pipeline đọc-xử lý-ghi theo lô (`batch_size=500`, hàng đợi `deque` giới hạn `max_in_flight = max(workers*2, 4)`), worker nạp `CustomBPE` một lần qua `initializer` và trả về buffer `uint16` bytes gọn nhẹ để giữ nguyên thứ tự bài viết, chèn đúng 1 `eos_id` giữa các bài và không tràn RAM trên ~1,15 GiB corpus.
  - Bổ sung unit test trong `tests/test_pack.py` kiểm chứng `workers=2` khớp từng bit với `workers=1` và chạy CLI `--sanity-check`.
- **Kiểm chứng & nắm bắt kiến thức:**
  - Nắm rõ cơ chế worker `initializer` (tránh pickle tokenizer mỗi task), giới hạn in-flight `deque` (Zero-OOM + bảo toàn thứ tự FIFO) và cách ghép `eos_id` giữa các lô.
  - Chạy `pytest -v` toàn bộ repo (23 passed).

### Gói 5 (Phần 2): Kiểm định chất lượng Vocab, Notebook `01_corpus_tokenizer.ipynb` & Tài liệu bàn giao (`22/11/2026`)
- **Công cụ sử dụng:** Trợ lý AI lập trình (Antigravity).
- **Mục đích:**
  - Bổ sung `inspect_tokenizer_vocab` và `analyze_token_usage` vào `src/data/vocab_eval.py` (kiểm tra thành phần từ vựng ghép, độ dài byte trung bình, phát hiện dead token qua `np.bincount` trên `.bin`, top token tần suất cao).
  - Xây dựng `notebooks/01_corpus_tokenizer.ipynb` hỗ trợ 2 chế độ `"fixtures"` và `"colab"`, trình bày đủ 6 phần (thống kê corpus, round-trip, benchmark `4096/8192/16384` vs `tokenizers`, chi phí embedding weight tying, kiểm định vocab/dead token, kiểm tra `meta.json` & giải mã `test.bin`).
  - Cập nhật `README.md` (hướng dẫn tái lập dữ liệu, hợp đồng giao diện và bảng link tải `v0_byte`, `v1_bpe8192`) và bổ sung unit test trong `tests/test_vocab_benchmark.py`.
- **Kiểm chứng & nắm bắt kiến thức:**
  - Chạy thực thi toàn bộ code cell của `notebooks/01_corpus_tokenizer.ipynb` ở chế độ `"fixtures"` không lỗi.
  - Chạy `pytest -v` toàn bộ repo (24 passed).

## Tuần 3 — Thành viên 1 (Phát hành dữ liệu & Kiểm định chất lượng `v1_bpe8192`)

### Mục 1 & 2: Script tải + verify hash, kiểm tra leakage (exact + near-dup) và tổng hợp bảng chất lượng (`30/11/2026`)
- **Công cụ sử dụng:** Trợ lý AI lập trình (Antigravity).
- **Mục đích:**
  - Thiết kế `src/data/quality.py`: `verify_processed_dataset` (kiểm tra đủ file, khớp SHA-256 `tokenizer.json` với `meta.json` và hash phát hành, giới hạn ID `< vocab_size`, `eos_count == max(0, n_docs - 1)`), `check_exact_leakage` (SHA-256 streaming $O(1)$ trên `train`), `check_near_duplicate_sample` (MinHash LSH 64 hoán vị / 16 band + kiểm chứng Jaccard chính xác trên word 5-shingle từ mẫu reservoir), và `compute_split_quality_table`.
  - Tạo CLI `scripts/download_data.py` (tải folder Google Drive qua `gdown` + tự động verify hoặc `--verify-only`) và `scripts/check_quality.py`.
  - Bổ sung mục `(g)` vào `notebooks/01_corpus_tokenizer.ipynb`, cập nhật link Drive vào `configs/data.yaml` và `README.md`, viết `tests/test_quality.py`.
- **Kiểm chứng & nắm bắt kiến thức:**
  - Hiểu rõ cách chọn số band/row cho MinHash LSH để đảm bảo recall cao ở ngưỡng Jaccard $\ge 0.80$, cách kiểm tra exact leakage bằng hash stream và xác nhận toàn bộ test suite (`pytest -v`) pass (28 passed).

### Mục 3: Chuẩn bị tập con Data Scaling lồng nhau & Kế hoạch thí nghiệm (`01/12/2026`)
- **Công cụ sử dụng:** Trợ lý AI lập trình (Antigravity).
- **Mục đích:**
  - Xây dựng `src/data/scaling.py` (`build_nested_scaling_subsets`, `_extract_doc_token_spans`, `_collect_doc_char_lengths`) và CLI `scripts/build_scaling_subsets.py` để cắt trực tiếp `v1_bpe8192_frac0.10`, `frac0.25`, `frac0.50` từ token ID đã đóng gói trong `v1_bpe8192/train.bin` (sao chép nguyên vẹn lát cắt byte `<u2`, giữ nguyên `val.bin`, `test.bin`, `tokenizer.json` và `tokenizer_hash`).
  - Viết tài liệu thiết kế thí nghiệm `docs/data_scaling_plan.md` khớp Quyết định A, B, C (25/11), đặc biệt luật ngân sách $D = 20 \times N_{\text{non-emb}}$.
  - Viết `tests/test_scaling.py` kiểm chứng tính lồng nhau chặt $10\% \subset 25\% \subset 50\% \subset 100\%$, khớp từng byte giữa nhánh có `interim_dir` và nhánh giải mã độc lập, cùng CLI.
- **Kiểm chứng & nắm bắt kiến thức:**
  - Hiểu rõ lý do phải hoán vị chỉ số tài liệu cố định theo `seed` trước khi cắt tiền tố lồng nhau và lý do chọn cấu hình GPT tầm trung ($N_{\text{non-emb}} \approx 10.6\text{M}–12.6\text{M}$) để $D_{\text{budget}}$ phân biệt được mốc `50%` và `100%` dưới luật $D = 20 \times N_{\text{non-emb}}$.
  - Chạy `pytest -v` toàn bộ repo (30 passed).

### Mục 5: Khung báo cáo Milestone LaTeX (ACL) & Mục Data (`01/12/2026`)
- **Công cụ sử dụng:** Trợ lý AI lập trình (Antigravity).
- **Mục đích:**
  - Tải nguyên bản template ACL chính thức (`acl.sty`, `acl_natbib.bst` từ `acl-org/acl-style-files`) vào `report/milestone/`.
  - Thiết lập `report/milestone/main.tex` (chế độ `\usepackage[final]{acl}`, XeLaTeX + `fontspec` + `polyglossia` tiếng Việt), `references.bib`, `README.md` và tách 4 mục độc lập (`sections/01_intro_progress.tex`, `02_data.tex`, `03_baselines_gpt.tex`, `04_challenges_plan.tex`).
  - Hoàn thiện mục Data (`02_data.tex`) với toàn bộ số liệu kiểm định thực tế của `v1_bpe8192` (`308,956` bài sạch, bảng phân bổ 3 split, kiểm định exact/near-duplicate leakage, dead tokens, bảng benchmark `4096/8192/16384` vs HuggingFace `tokenizers` và lý do chọn `8192`).
- **Kiểm chứng & nắm bắt kiến thức:**
  - Biên dịch thành công bằng `xelatex` + `bibtex` ra `main.pdf` (4 trang, 0 `Overfull`, 0 cảnh báo thiếu ký tự tiếng Việt hay thiếu trích dẫn).

## Tuần 4 — Thành viên 1 (Chuẩn bị Đánh giá Sampling & Báo cáo Cuối kỳ ACL)

### Nhiệm vụ N1–N2: `configs/prompts.txt`, Module `sampling_metrics` & Khung báo cáo 8 trang (`02/12/2026`)
- **Công cụ sử dụng:** Trợ lý AI lập trình (Antigravity).
- **Mục đích:**
  - Tạo bộ 20 prompt chuẩn tiếng Việt đa lĩnh vực (`configs/prompts.txt`, 1 prompt/dòng, UTF-8 NFC) phục vụ `scripts/generate.py` và đánh giá chiến lược giải mã.
  - Tự cài đặt bằng Python thuần module `src/eval/sampling_metrics.py`, CLI `scripts/eval_sampling.py` và `tests/test_sampling_metrics.py` tính `distinct-1/2/3` (cả macro theo mẫu lẫn gộp theo chiến lược không tràn ranh giới mẫu), tỷ lệ lặp `rep-2/3/4`, độ dài trung bình; hỗ trợ `.jsonl`/`.json`, tách tiền tố `prompt` khỏi `full_text` và hỗ trợ đơn vị `word`, `whitespace`, `token`.
  - Dựng khung báo cáo cuối kỳ 8 trang chuẩn ACL (`report/final/`), viết hoàn chỉnh `01_introduction.tex`, `02_related_work.tex` (chỉ trích dẫn đúng 11 tài liệu trong danh mục nhóm đọc, bổ sung `jurafsky-martin-2024-slp3`), phần Data/CustomBPE/`tab:self-vs-lib` (`03_method.tex`), phần Dataset/Audit/Data Scaling (`04_experiments.tex`), bảng khung Sampling (`05_analysis.tex`) và `Limitations`/bảng đóng góp (`06_conclusion_limitations.tex`).
- **Tóm tắt I/O & Độ phức tạp (`src/eval/sampling_metrics.py`):**
  - `tokenize_units`, `extract_ngrams`, `distinct_n`, `repetition_rate_n`, `evaluate_sampling_records`: đầu vào `Sequence[Mapping]` $\to$ `dict` tổng hợp theo chiến lược + tùy chọn Markdown/CSV/JSON. Độ phức tạp thời gian $O(\sum_{i} L_i \cdot |N|)$ tuyến tính theo tổng số đơn vị sinh và số bậc $n$-gram; bộ nhớ $O(\text{tổng số } n\text{-gram duy nhất mỗi chiến lược})$.
- **Kiểm chứng & nắm bắt kiến thức:**
  - Chạy `pytest -v` toàn bộ repo: **38 passed in 9.24s** (30 test dữ liệu cũ + 8 test mới trong `tests/test_sampling_metrics.py`).
  - Biên dịch `report/final/main.tex` bằng `xelatex` + `bibtex` ra `main.pdf` (7 trang, 0 lỗi, 0 `Overfull \hbox`, 0 `Missing character`, `warning$ -- 0` ở BibTeX).

### Nhiệm vụ N3 (Phần 1): Chốt thiết kế Data Scaling `scale_7m` & Bộ lệnh chạy Colab Pro (`04/12/2026`)
- **Công cụ:** Trợ lý AI lập trình (Antigravity).
- **AI viết / AI hỗ trợ:** Cập nhật `docs/data_scaling_plan.md` sang preset chính thức `scale_7m` ($D = 147{,}587{,}072$ token, đối chiếu kết quả `100%` của TV3 và khung lý thuyết ngưỡng ~4 epoch của Muennighoff et al., 2023), đồng thời tổng hợp bộ lệnh chuẩn chạy huấn luyện Data Scaling (`src.train.train --compile`), đánh giá trên `val` (`scripts.run_eval_all` lưu tách thư mục tránh ghi đè bảng chính) và sinh/đo Sampling GPT chính (`scripts.generate` + `scripts.eval_sampling`) trên Colab Pro.
- **Sinh viên tự làm:** Chốt lựa chọn cấu hình `scale_7m`, đường dẫn Google Drive/Colab, tiêu chí cập nhật giả thuyết H1/H2 và trực tiếp kiểm soát thực thi các phiên GPU trên Colab Pro.
- **Kiểm chứng:** Đối chiếu chính xác thông số `scale_7m` từ `configs/gpt/scaling.yaml` và `results/train_scaling_scale_7m_v1_bpe8192.json`, xác minh toàn bộ tham số CLI với mã nguồn `src/train/train.py`, `scripts/run_eval_all.py`, `scripts/generate.py`, `scripts/eval_sampling.py` và chạy `pytest` xác nhận không ảnh hưởng test suite.

### Nhiệm vụ N3 (Phần 2): Vẽ đồ thị Data Scaling, hoàn thiện mục Analysis & biên dịch báo cáo (`05/12/2026`)
- **Công cụ:** Trợ lý AI lập trình (Antigravity).
- **AI viết / AI hỗ trợ:** Viết `scripts/plot_data_scaling.py` tổng hợp số liệu `val_loss`/`PPL`/`BPC` từ 4 mốc Data Scaling (`scale_7m`) và dựng đồ thị vector PDF (`report/final/figures/data_scaling_scale7m.pdf`), bổ sung trích dẫn `muennighoff-etal-2023-scaling` vào `report/final/references.bib`, đồng thời điền bảng/biểu đồ/phân tích cho 2 mục Data Scaling (`sec:analysis-data-scaling`) và Sampling (`sec:analysis-sampling`) trong `report/final/sections/05_analysis.tex`.
- **Sinh viên tự làm:** Trực tiếp chạy toàn bộ thực nghiệm Data Scaling (`frac0.50`, `frac0.25`, `frac0.10`) và Sampling GPT chính (`greedy`, `temperature`, `top_k`, `top_p`) trên GPU NVIDIA L4 Colab Pro, đồng bộ kết quả từ Drive về `results/` và kiểm duyệt nội dung báo cáo.
- **Kiểm chứng:** Kiểm tra trực quan đồ thị `data_scaling_scale7m.pdf` và các trang mục Analysis trong `report/final/main.pdf`, biên dịch `xelatex` + `bibtex` đạt `0` lỗi/cảnh báo (`Overfull \hbox`, `Missing character`, BibTeX warnings) và chạy `pytest` xác nhận toàn bộ test phần dữ liệu/sampling đều pass.

### Nhiệm vụ N4: Phân tích lỗi gắn với dữ liệu & cập nhật Mục 5.5 (`05/12/2026`)
- **Công cụ:** Trợ lý AI lập trình (Antigravity).
- **AI viết / AI hỗ trợ:** Xây dựng `scripts/analyze_data_errors.py` (phân loại token theo 6 nhóm gồm tên riêng viết hoa giữa câu, số/mốc thời gian, mảnh subword nối tiếp, từ thường, dấu câu, EOS; đếm hạng tần suất trên toàn bộ `train.bin` qua `np.bincount` và trích Top-15 token mất mát cao nhất), viết `tests/test_data_error_analysis.py` (3 test), tổng hợp phân tích định lượng kết hợp khảo sát mẫu sinh (`results/samples/gpt_main_{greedy,top_p}.jsonl`) để điền phần TV1 trong Mục `5.5` (`report/final/sections/05_analysis.tex`).
- **Sinh viên tự làm:** Chạy đánh giá phân tích lỗi trên Colab (GPU T4) với `gpt_main_30m_last.pt` và `v1_bpe8192/{train,val}.bin`, đồng bộ `results/data_error_analysis_v1_bpe8192_val.{json,md}` về repo và kiểm duyệt số liệu, ví dụ minh họa trong báo cáo.
- **Kiểm chứng:** Đối chiếu NLL/PPL tổng (`2.8354` / `17.04` trên `200 × 512 = 102,400` token) khớp 4 chữ số thập phân với `results/error_analysis_v1_bpe8192_val.json` của TV3; chạy 9 file unit test của TV1 (`41 passed`) và biên dịch `report/final/main.pdf` bằng `xelatex` + `bibtex` đạt `0` lỗi/cảnh báo.

### Chỉnh sửa theo góp ý nhóm trưởng (`06/12/2026`)
- **Công cụ:** Trợ lý AI lập trình (Antigravity).
- **AI viết / AI hỗ trợ:** Cập nhật `scripts/plot_data_scaling.py` hỗ trợ tự động đọc `ds_scale7m_frac1.00` (L4 + `--compile`), sửa Mục `5.2` (đồng bộ số liệu `100%` và bỏ kết luận `50% > 100%`), tách cột nhiệt độ `$T$` (`0` / `0,8` / `1,0` / `1,0`) và ghi rõ `mean_distinct` trong Mục `5.4` (`report/final/sections/05_analysis.tex`), tạo `report/final/sections/07_appendix.tex` cùng cấu hình `\appendix` trong `main.tex` để chuyển bảng benchmark từ vựng (`04_experiments.tex`), chi tiết Quality Audit và bảng Top-15 token mất mát cao nhất sang Phụ lục A–C nhằm giữ nội dung chính gọn dưới 8 trang.
- **Sinh viên tự làm:** Chạy lại thực nghiệm mốc `100%` (`ds_scale7m_frac1.00`) trên GPU NVIDIA L4 + `--compile` Colab Pro (`train_time_sec = 723.0s`, `val_loss = 3.5028`, `PPL = 33.21`), đồng bộ `results/train_ds_scale7m_frac1.00.json` và `results/data_scaling/ds_scale7m_frac1.00_v1_bpe8192_val.json` về repo, kiểm duyệt lại báo cáo và chuẩn bị merge `main` trước khi push.
- **Kiểm chứng:** Chạy `python -m scripts.plot_data_scaling` tạo lại bảng tổng hợp + đồ thị trên 100% phần cứng L4, chạy 9 file unit test của TV1 (`41 passed`), và biên dịch `report/final/main.pdf` bằng `xelatex` + `bibtex` đạt `0` lỗi, `0` `Overfull \hbox`, `0` `Missing character` và `warning$ -- 0` ở BibTeX (nội dung chính ~6,1 trang).
