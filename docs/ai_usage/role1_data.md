# AI usage — Thành viên 1 (Lê Tiến Thành - 24022453): Corpus, Tokenizer, Data Scaling & Đánh giá Sampling (`src/data/`, `src/eval/sampling_metrics.py`)

> Mục lục và quy ước chung: [`README.md`](README.md).
> Công cụ: Antigravity (Coding Agent)

## 1. AI dựng gì (phần hạ tầng)

AI viết phần khung mã nguồn, tối ưu cấu trúc dữ liệu, CLI, unit test và dàn khung LaTeX theo đặc tả của sinh viên:

- **Pipeline dữ liệu (`src/data/`):** `config.py`, `clean.py`, `split.py` (đọc luồng $O(1)$ RAM, chuẩn hóa NFC, lọc, khử trùng lặp SHA-256 trước khi chia `98/1/1`); `tokenizer_base.py`, `pack.py` (`ByteTokenizer` cho `v0_byte`, đóng gói song song `ProcessPoolExecutor`, ghi `uint16` `.bin` + `meta.json`).
- **`CustomBPE` & đánh giá vocab (`src/data/bpe.py`, `vocab_eval.py`):** cài đặt BPE từ đầu bằng Python thuần + `regex` (tổng hợp tần suất cụm pre-token duy nhất, chỉ mục đảo, max-heap, memoization cache); hàm tính Compression Ratio, Fertility, chi phí embedding, dead token (`np.bincount`) và đối chiếu HF `tokenizers`.
- **Kiểm định & Data Scaling (`src/data/quality.py`, `scaling.py`):** kiểm tra `tokenizer_hash`, `eos_count`, exact leakage (SHA-256), near-duplicate (MinHash LSH 64 hoán vị / 16 band) và cắt tập con lồng nhau (`10% / 25% / 50%`) từ `train.bin`.
- **Sampling & phân tích lỗi (`src/eval/sampling_metrics.py`, `scripts/analyze_data_errors.py`, `scripts/plot_data_scaling.py`):** tính `distinct-1/2/3`, `rep-2/3/4`; phân loại token theo 6 nhóm + hạng tần suất trên `train.bin`; vẽ đồ thị `data_scaling_scale7m.pdf`.
- **CLI, Notebook & Test (`scripts/`, `notebooks/`, `tests/`):** 9 script CLI, 2 notebook (`01_corpus_tokenizer.ipynb`, `demo_generate.ipynb`), 9 file unit test (41 test) chạy độc lập không cần `torch`.
- **Báo cáo (`report/final/`):** khung ACL XeLaTeX, chuyển số liệu/đồ thị sang LaTeX và tách Phụ lục A–C.

Ràng buộc: `CustomBPE` tự cài bằng Python + `regex`, không dùng thư viện tokenizer ngoài; `tokenizers` chỉ dùng trong `benchmark_vocab.py` để đối chiếu. Không sửa code mô hình của TV2 (`src/model/`, `src/train/`) hay baseline của TV3 (`ngram.py`, `lstm.py`).

## 2. Sinh viên tự làm & điều phối gì

| Nhóm | Hạng mục phụ trách |
|---|---|
| Quy chuẩn dữ liệu | Chốt quy tắc làm sạch Wikipedia tiếng Việt (NFC, loại `Cc`/`Cf`, cắt 7 tiêu đề mục cuối bài, ngưỡng lọc), thứ tự `dedup -> split` (`seed = 42`), định dạng `.bin` + `meta.json` + `tokenizer_hash` cho TV2/TV3 tích hợp |
| Chọn Tokenizer | Chốt regex giữ liền dấu thanh (`[\p{L}\p{M}]+`), đọc kết quả benchmark `4,096 / 8,192 / 16,384` và quyết định chọn `vocab_size = 8,192` |
| Thiết kế thực nghiệm | Lập `docs/data_scaling_plan.md` (chốt `scale_7m`, $D = 147{,}59\text{M}$ token), soạn 20 prompt `configs/prompts.txt`, chốt `--max_new_tokens 200 --no_stop_at_eos` cho bảng Sampling |
| Chạy Colab & Drive | Chạy toàn bộ pipeline xử lý ~1,15 GiB Wikipedia, phát hành `v0_byte` và `v1_bpe8192` lên Drive; chạy 4 run Data Scaling trên GPU L4 + `--compile` (gồm chạy lại mốc `100%`), chạy Sampling và phân tích lỗi dữ liệu |
| Git & báo cáo | Quản lý nhánh `feat/tv1-data-pipeline` (sync/merge với `main`, giữ nguyên phần TV2/TV3), kiểm tra số liệu trong `report/final/`, rà soát checklist cuối kỳ của nhóm trưởng |

Mức độ AI hỗ trợ, ghi trung thực:

- **Đặc tả & quyết định:** sinh viên đặt yêu cầu đầu vào/đầu ra, chọn ngưỡng lọc, chọn cỡ từ vựng `8,192`, chọn cấu hình thí nghiệm và duyệt toàn bộ kết quả chạy.
- **Code & test (`src/data/`, `sampling_metrics.py`, `scripts/`, `tests/`):** AI viết khung và mã triển khai theo đặc tả; sinh viên đọc lại cơ chế, chạy trên Colab Pro, kiểm tra log/số liệu và yêu cầu sửa khi có sai lệch.
- **Báo cáo & tài liệu:** sinh viên đưa kết quả thực nghiệm, yêu cầu AI sửa bảng/câu chữ theo góp ý của nhóm trưởng (tách cột `$T$`, bỏ kết luận `50% > 100%`, đưa chi tiết sang Phụ lục, bỏ `v0_byte` khỏi Method).

## 3. Những gì đã hiểu và insight rút ra

- **Tại sao `CustomBPE` nhanh mà không tràn RAM.** Đếm tần suất trên các cụm pre-token duy nhất thay vì duyệt toàn bộ chuỗi mỗi lần merge; dùng chỉ mục đảo `pair_to_chunks` + max-heap (*lazy deletion*) để chỉ cập nhật cụm bị ảnh hưởng; dùng memoization cache có giới hạn dung lượng khi encode `train.bin`.
- **Tiếng Việt & Unicode NFC.** Chuẩn hóa về NFC trước và dùng `[\p{L}\p{M}]+` để chữ cái và dấu thanh tổ hợp nằm chung một pre-token; tách riêng cụm tối đa 3 chữ số và dấu câu để không tạo token trộn chữ–số–dấu.
- **Khử trùng lặp trước khi chia tập.** Bắt buộc chạy `dedup_exact` (SHA-256) trước `split_by_document` để tránh cùng một bài rơi vào cả `train` và `val`/`test`. MinHash LSH phát hiện thêm ~0,4% bài gần trùng dạng mẫu tự động Wikipedia (quận Hoa Kỳ, đô thị Tây Ban Nha, loài thực vật).
- **Lý do chọn `vocab_size = 8,192`.** Ở `8,192`, độ nén đạt `3,37` byte/token và `fertility = 1,45` token/từ (giảm ~26% độ dài chuỗi so với `4,096`), nhưng bảng embedding (*weight tying*, `d = 512`) chỉ tốn `4,19M` tham số — hợp lý cho cả thang `1M–7M` lẫn `30M`. Trên `train.bin`, chỉ `1 / 7,935` token ghép không xuất hiện.
- **Data Scaling (`scale_7m`, $D = 147{,}59\text{M}$ token).** Cố định mô hình (`7,38M` non-emb) và số token train (`2,252` bước): giảm dữ liệu làm tăng số epoch (`0,56 → 1,12 → 2,24 → 5,58`). Tới `2,24` epoch (`25%`), Val PPL chỉ tăng nhẹ (`33,21 → 33,90`); sang `5,58` epoch (`10%`) tăng lên `35,10` do lặp dữ liệu quá ngưỡng ~4 epoch (Muennighoff et al., 2023).
- **Đo Sampling công bằng.** `distinct-n` tăng giả tạo nếu mẫu ngắn, nên phải cố định `--max_new_tokens 200 --no_stop_at_eos`. Greedy lặp nặng (`rep-3 = 0,432`, `mean_distinct = 0,322`), còn Top-p (`T = 1,0, p = 0,9`) ít lặp nhất (`rep-3 = 0,031`, `mean_distinct = 0,729`).
- **Phân tích lỗi dữ liệu (`200 × 512` token `val`).** Tên riêng viết hoa giữa câu (`10,35%` token) có PPL `44,70` so với `17,04` toàn mẫu; token hiếm (`rank > 5,000`, `2,66%`) có PPL `132,75`. Việc giữ lại tiêu đề mục con trong Wikipedia cũng giải thích vì sao mẫu sinh hay in ra dòng đề mục ngắn.

## 4. Những lỗi & vấn đề đã gặp

| Vấn đề / Hiểu chưa đúng | Cách xử lý đúng |
|---|---|
| Đóng gói `v1_bpe8192` (~1,15 GiB) dễ OOM nếu queue hoặc cache tăng không giới hạn | Nạp `CustomBPE` 1 lần qua worker `initializer`, giới hạn `deque` (`max(workers*2, 4)`) và giới hạn kích thước cache |
| Mốc `100%` Data Scaling ban đầu lấy số của TV3 trên T4 (`33,18`), làm `50%` (`33,32`) trông gần ngang `100%` | Chạy lại mốc `100%` (`ds_scale7m_frac1.00`) trên đúng L4 + `--compile` (`33,21`), bỏ kết luận sai |
| Bảng Sampling chưa ghi rõ `T = 0,8` ở Temperature so với `T = 1,0` ở Top-k/Top-p | Tách cột `$T$` (`0` / `0,8` / `1,0` / `1,0`) và ghi rõ dùng `mean_distinct` |
| Báo cáo chính vượt 8 trang ACL | Chuyển bảng benchmark vocab, chi tiết Quality Audit và Top-15 token sang `07_appendix.tex` |
| `git pull` xung đột cục bộ và Git Windows đổi `data_scaling_scale7m.pdf` sang CRLF làm `xelatex` lỗi | `git stash`, fast-forward `main` + `feat/tv1-data-pipeline`, pop stash và ghi lại đúng byte LF gốc cho PDF hình |

## 5. Kiểm chứng

- **Unit test (TV1, không dùng `torch`):** `pytest` 9 file (`test_clean.py`, `test_split.py`, `test_pack.py`, `test_bpe.py`, `test_vocab_benchmark.py`, `test_quality.py`, `test_scaling.py`, `test_sampling_metrics.py`, `test_data_error_analysis.py`) — **41 passed**.
- **Dữ liệu `v1_bpe8192`:** `308,956` bài sạch (`263,990,187` token `train`, `2,775,101` `val`, `2,777,879` `test`), khớp `tokenizer_hash`, `eos_count == n_docs - 1`, `0` exact leakage.
- **Data Scaling (`scale_7m`, L4 + `--compile`):** `100%` (`33,21`) $\rightarrow$ `50%` (`33,32`) $\rightarrow$ `25%` (`33,90`) $\rightarrow$ `10%` (`35,10`).
- **Phân tích lỗi dữ liệu:** NLL/PPL tổng (`2,8354` / `17,04`) khớp với `results/error_analysis_v1_bpe8192_val.json` của TV3.
- **Báo cáo PDF (`report/final/main.pdf`):** `xelatex` + `bibtex` ra `16` trang, `0` lỗi, `0` `Missing character`, BibTeX `warning$ -- 0`.

## 6. Nhật ký các đợt (Tuần 2–6, 16/11–18/12/2026)

| Đợt | Nội dung chính | Kết quả kiểm chứng |
|---|---|---|
| **Tuần 2 (16–22/11)** | Pipeline `clean`/`split`/`pack`, `ByteTokenizer`, `CustomBPE`, benchmark vocab `4096/8192/16384`, đóng gói `v1_bpe8192`, `01_corpus_tokenizer.ipynb` | `24 passed`; phát hành `v0_byte` và `v1_bpe8192` lên Drive |
| **Tuần 3 (30/11–01/12)** | `download_data.py`, `check_quality.py`, cắt 3 tập con Data Scaling (`10%/25%/50%`), viết `docs/data_scaling_plan.md` | `30 passed`; `0` exact leakage; kiểm chứng $10\% \subset 25\% \subset 50\% \subset 100\%$ |
| **Tuần 4 (02–05/12)** | `configs/prompts.txt`, `sampling_metrics.py`, khung ACL `report/final/`, chạy Data Scaling (`frac0.50/0.25/0.10`) + Sampling + `analyze_data_errors.py` trên Colab | `41 passed`; bảng Sampling 4 dòng, đồ thị Data Scaling, NLL phân tích lỗi `2,8354` |
| **Tuần 5–6 (06–18/12)** | Chạy lại `100%` Data Scaling trên L4 (`33,21`), chuyển chi tiết sang Phụ lục, làm `demo_generate.ipynb`, xóa `report/milestone/`, sửa `02_related_work.tex`/`03_method.tex`/`README.md` | `41 passed`; `main.pdf` (`16` trang) biên dịch sạch `0` lỗi |
