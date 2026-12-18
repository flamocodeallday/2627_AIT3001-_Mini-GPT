# AI usage — Thành viên 2 (TV2): Mô hình GPT & vòng huấn luyện (`src/model/`, `src/train/`)

> Mục lục và quy ước chung: [`README.md`](README.md).
> Công cụ: Claude (Anthropic). Thời gian: 16/11–18/12/2026.

## 1. AI dựng gì (phần hạ tầng)

AI viết toàn bộ phần không phải lõi của mô hình, để sinh viên tập trung vào attention, block và vòng train theo đúng luật của môn:

- **Cấu hình:** `GPTConfig`, các preset (thang scaling, `main_30m`, 2 biến thể ablation), công thức `estimate_params`.
- **Khung `GPT`:** các `__init__`, khởi tạo trọng số N(0; 0,02), init thu nhỏ cho các phép chiếu ghi vào residual stream, weight tying.
- **Dữ liệu:** `TokenBatcher` bọc `MemmapDataset` của TV1, kiểm tra `tokenizer_hash`.
- **Huấn luyện:** `build_optimizer`, checkpoint ghi atomic theo hợp đồng với `GPTAdapter`, khung `train.py` (CLI, AMP, ngân sách D = 20 × N_non-emb, eval, log, resume, ghi `results/`).
- **Cấu hình chạy:** `configs/gpt/*.yaml`.
- **Kiểm thử:** `scripts/smoke_test.py`, `tests/test_gpt.py`, `tests/test_train.py`. Hai file test này là bộ chấm cho các hàm sinh viên tự cài.
- **Repo:** sắp xếp `docs/` theo từng thành viên; commit; merge vào `main`; gộp xung đột khi ghép nhánh `feat/tv3-eval`.

Ràng buộc: trong code lõi không dùng `F.scaled_dot_product_attention` hay `nn.MultiheadAttention`. Hai hàm này chỉ xuất hiện trong test để đối chiếu.

## 2. Sinh viên tự code gì

12 hàm lõi, mỗi hàm có test chấm riêng:

| Nhóm | Hàm |
|---|---|
| Mô hình | `MLP.forward`, `CausalSelfAttention.forward`, `Block.forward`, `GPT.forward`, `GPT.count_params`, `GPT.generate` |
| Sinh văn bản | `filter_top_k`, `filter_top_p`, `sample_next_token` |
| Huấn luyện | `get_lr`, `split_decay_params`, `train_step` |

AI đóng vai trò gia sư. Nó giải thích khái niệm, đưa khung code có ô trống, đọc code sinh viên viết và chỉ ra lỗi. Mức độ AI đưa sẵn code, ghi trung thực:

- **`MLP.forward`:** AI đưa đáp án (4 dòng).
- **`Block.forward`:** AI đưa dòng residual của attention; sinh viên tự viết dòng của MLP.
- **Attention, `GPT.forward`, `count_params`, top-k, top-p:** sinh viên tự điền vào khung có ô trống, sau đó AI review.
- **`sample_next_token`, `generate`, `get_lr`, `split_decay_params`, `train_step`:** sinh viên tự viết.

## 3. Những gì đã hiểu và insight rút ra

- **Ba chiều B, T, C.** Mọi tensor trong mô hình đều có dạng (B, T, C).
  - B là số chuỗi trong batch.
  - T là số vị trí trong một chuỗi, tối đa `block_size`.
  - C là số chiều biểu diễn của mỗi token.
  - Thói quen ghi shape ở cuối mỗi dòng code là cách nhanh nhất để không bị lạc.
- **MLP là "position-wise".** `nn.Linear` chỉ tác động lên chiều cuối, nên mọi vị trí đi qua cùng một ma trận và không trao đổi thông tin với nhau. Trộn thông tin giữa các token là việc của attention. MLP chiếm khoảng 2/3 số tham số của một block: 2 × 512 × 2048 × 8 layer ≈ 16,8M trên tổng 25,2M.
- **Multi-head.** C được chia thành H head, mỗi head D = C/H chiều. Phải `view` thành (B,T,H,D) rồi mới `transpose` sang (B,H,T,D). Lý do: phép `@` coi mọi chiều trước hai chiều cuối là chiều batch, nên mỗi cặp (b, h) cho ra một ma trận điểm (T,T) riêng. Khi gộp head lại cần `contiguous()` trước `view`.
- **Causal mask dùng −∞ chứ không dùng 0.** softmax tính exp: exp(0) = 1 vẫn cho trọng số, còn exp(−∞) = 0 mới loại hẳn token tương lai. Mask là buffer `persistent=False`: nó đi theo model sang GPU nhưng không được lưu vào checkpoint, vì có thể tạo lại từ `block_size`.
- **Pre-LN và residual.**
  - Với pre-LN, đường x chạy thẳng từ đầu vào tới đầu ra: x_cuối = x_đầu + Σ fᵢ.
  - Đạo hàm của x + f(x) là I + f′. Thành phần I giúp gradient về tới các lớp đầu mà không bị triệt tiêu.
  - Post-LN đặt norm ngay trên đường chính, nên lúc khởi tạo gradient bất ổn và bắt buộc phải có warmup (Xiong et al. 2020).
- **Warmup.** Lúc đầu trọng số là ngẫu nhiên và Adam chưa ước lượng được độ lớn của gradient, nên LR cần tăng dần từ gần 0.
- **Loss ban đầu ≈ ln V.** Init N(0; 0,02) cho logits gần bằng 0, tức phân phối gần đều trên V token. Đã kiểm chứng: v0_byte bắt đầu ở 5,58, so với ln 257 = 5,55. Đây là phép kiểm tra nhanh cho thấy `forward`, init và weight tying đều đúng.
- **Weight tying** tiết kiệm V × C ≈ 4,2M tham số (với V = 8192, C = 512). `self.parameters()` tự bỏ tham số dùng chung, nên ma trận tie chỉ được đếm một lần. Muốn biết lm_head có đang tie không thì kiểm tra bằng `is`.
- **Top-k và top-p.**
  - Top-k giữ số lượng token cố định.
  - Top-p giữ số token thay đổi theo hình dạng phân phối: phân phối nhọn thì giữ ít, phân phối phẳng thì giữ nhiều.
  - Top-p được tính hoàn toàn bằng tensor: sort, rồi cumsum, rồi tính "khối lượng xác suất đứng trước" bằng cumsum trừ xác suất của chính token đó, rồi tạo mask. Cuối cùng dùng `scatter` để đưa về thứ tự token gốc.
- **Cosine schedule kết thúc đúng ở cuối ngân sách.** Đã kiểm chứng: `tiny_debug` chạm `min_lr` = 3e-4 đúng ở step cuối.

## 4. Những ý hiểu chưa đúng đã được sửa

| Hiểu ban đầu | Hiểu đúng |
|---|---|
| T là "token" | T là **số vị trí** (độ dài chuỗi); mỗi vị trí chứa một token |
| Tách q, k, v bằng `x[B,T,1]`, `x[B,T,2]`, `x[B,T,3]` | Cắt chiều cuối dài 3C thành 3 khúc, mỗi khúc dài C: `qkv.split(C, dim=-1)` |
| Nhân V trước rồi mới softmax | **softmax(QKᵀ/√D) trước** để ra trọng số, rồi mới nhân V để ra trung bình có trọng số |
| LayerNorm "đưa về phân phối chuẩn" | Với từng token: trừ trung bình, chia độ lệch chuẩn trên C chiều, rồi nhân γ, cộng β. Dữ liệu không trở thành phân phối Gaussian |
| Post-LN là norm **trước** khi cộng residual | Post-LN: `x = LN(x + f(x))`, tức norm **sau** khi cộng. Pre-LN: `x = x + f(LN(x))` |
| Residual "kéo nghĩa từ về ngữ cảnh câu" | Trộn ngữ cảnh là việc của **attention**. Residual giữ lại thông tin cũ (sub-layer chỉ cộng thêm một phần cập nhật) và tạo đường đi cho gradient |

Các lỗi code đã gặp và rút kinh nghiệm:

| Lỗi | Cách đúng |
|---|---|
| `att = self.attn_dropout` (gán module) | Phải gọi module trên tensor: `self.attn_dropout(att)`. Nếu thấy lỗi có chữ `'Dropout'` hay `'Linear'` thì gần như chắc chắn là quên `(...)` |
| `x += ...` trong `Block` | Phép sửa tại chỗ phá autograd, vì LayerNorm đã lưu x để tính backward. Dùng `x = x + ...` |
| `pos_emb(idx)` | Phải tra bằng position id `arange(T)`. Tra bằng id token sẽ báo `index out of range`; trên GPU lỗi này hiện ra dưới dạng `device-side assert`. Đặt hai tên biến khác nhau (`pos_ids`) để tránh gõ nhầm |
| `topk(..., dim=0)` | Thao tác trên từng hàng thì dùng `dim=-1`; `dim=0` là so sánh giữa các mẫu trong batch |
| Dùng list comprehension / vòng lặp Python trên tensor | Dùng phép toán trên cả tensor (`masked_fill`). Ngưỡng của top-k lấy bằng `values[:, -1:]`, giữ chiều để broadcast được |

## 5. Kiểm chứng

- **Test chấm:** `pytest -q tests/test_gpt.py tests/test_train.py` pass toàn bộ. Các phép kiểm tra gồm:
  - Attention khớp `F.scaled_dot_product_attention` tới sai số 1e-5.
  - Mask nhân quả.
  - Loss ban đầu ≈ ln V.
  - Overfit được 1 batch.
  - Grad accumulation tương đương full batch.
  - `count_params` khớp `estimate_params`.
- **Smoke test:** `python -m scripts.smoke_test` in `SMOKE TEST PASSED` (train, checkpoint, load lại, eval, sinh văn bản).
- **`tiny_debug`** (v0_byte, CPU, 200 step): loss giảm từ 5,58 xuống 1,91; val 1,958; lịch LR đúng thiết kế.
- **Ghép với TV3:** kiểm tra `GPTAdapter` sẽ được thực hiện trong smoke test sau khi ghép nhánh `feat/tv3-eval`.

## 6. N2 (2/12/2026): ablation LLaMA-style và `scripts/generate.py`

**Phân công.** TV2 tự đọc và nắm lý thuyết RoPE, RMSNorm, SwiGLU (RoFormer, Zhang & Sennrich 2019, Shazeer 2020, LLaMA mục 2.2). Phần code do AI (Claude) viết theo đặc tả của kế hoạch mục 7, TV2 đọc lại và chạy kiểm tra:

| File | Nội dung |
|---|---|
| `src/model/config.py` | Mở cờ `pos_type ∈ {learned, rope}`, `norm_type ∈ {layernorm, rmsnorm}`, `mlp_type ∈ {gelu, swiglu}`; thêm `mlp_hidden`, `rope_theta`, `ffn_hidden`, `arch_tag`; `estimate_params` tính cho mọi tổ hợp. Mặc định giữ nguyên model cũ, checkpoint cũ load được |
| `src/model/gpt.py` | `RMSNorm`, `RotaryEmbedding` + `apply_rotary` (xoay cặp chiều chẵn/lẻ, chỉ q và k), `SwiGLUMLP`, `make_norm`, `make_mlp`; GPT bỏ `pos_emb` khi dùng RoPE |
| `src/train/train.py` | Đọc cờ kiến trúc từ mục `model:` của yaml; `run_id` có thêm tag kiến trúc |
| `configs/gpt/ablation_{rope,llama}.yaml` | 2 biến thể ở `scale_7m`, ngân sách cố định 147.587.072 token (= baseline) |
| `scripts/generate.py` | Sinh văn bản từ checkpoint: nhiều prompt, file prompt, greedy/temperature/top-k/top-p, nhiều mẫu, seed, xuất JSONL |
| `tests/test_llama_ablation.py`, `tests/test_generate_script.py` | Test mới; `tests/test_gpt.py` đổi ví dụ giá trị cấm từ `rope` sang `alibi` |

**Các lựa chọn cần giải thích được khi vấn đáp:**
- **SwiGLU hidden = 8C/3, làm tròn tới bội 32.** SwiGLU có 3 ma trận thay vì 2. Muốn giữ số tham số MLP bằng GELU (8C²) thì 3Ch = 8C², suy ra h = 8C/3. Ở `scale_7m` (C = 320): h = 864, non-emb 7,44M so với 7,38M (+0,8%).
- **Cố định D theo token, không theo `tokens_per_param`,** để chênh 0,8% tham số không làm lệch ngân sách giữa các biến thể.
- **RoPE không có tham số:** cos/sin là buffer `persistent=False`, không lưu vào checkpoint. Vì vậy số non-emb của biến thể RoPE bằng đúng baseline, còn tổng tham số giảm đúng `block_size × C` (bảng `pos_emb`).
- **RoPE chỉ xoay q và k:** tích vô hướng ⟨R_m q, R_n k⟩ chỉ phụ thuộc m − n, nên attention thấy vị trí tương đối. v không cần xoay vì không tham gia tính điểm.
- **RMSNorm** không trừ trung bình và không có bias, chỉ có gain; tính trong float32 rồi cast lại để ổn định khi chạy bf16.
- **Tên `fc_out` cho down projection của SwiGLU** để scaled init GPT-2 (`std = 0.02/√(2L)`) vẫn áp dụng.

**Kiểm chứng.** `pytest -q` toàn repo: 136 pass, 4 skip (skip có sẵn từ trước). Test mới kiểm: `count_params` khớp công thức cho 5 biến thể × 4 tổ hợp tie/bias; RMSNorm khớp công thức và `torch.nn.RMSNorm`; RoPE là phép quay (giữ chuẩn, đồng nhất ở vị trí 0) và tích q·k chỉ phụ thuộc vị trí tương đối; model vẫn nhân quả; loss ban đầu ≈ ln V; overfit 1 batch; generate với prompt dài hơn `block_size`; checkpoint cũ (trước khi thêm cờ) vẫn load. Smoke train `tiny_debug` + RoPE/RMSNorm/SwiGLU trên CPU 60 step: loss 9,04 (≈ ln 8192) xuống 7,27.

## 7. Các gói bổ sung (16/11–18/12/2026)

Ghi theo quy ước 4 dòng trong [`README.md`](README.md). Ngày lấy theo `git log --author="flamocodeallday"`.

### Gói 1: Lập kế hoạch dự án và phân công (tuần 1)

- **Công cụ:** Claude (Anthropic).
- **AI viết / AI hỗ trợ:** Claude đề xuất kế hoạch 6 tuần, kế hoạch rút gọn 7 ngày, hợp đồng giao diện giữa ba thành viên (định dạng `meta.json`/`.bin`, `tokenizer_hash`, checkpoint cho `GPTAdapter`) và các quyết định A–D (ví dụ quyết định C: ngân sách D = 20 × N_non-emb).
- **Sinh viên tự làm:** TV2 duyệt và chốt kế hoạch, phân công và các quyết định A–D.
- **Kiểm chứng:** Các quyết định được dùng thống nhất trong code (ví dụ `src/train/train.py` ghi rõ quyết định C) và trong báo cáo.

### Gói 2: Runbook train GPT chính trên Colab (1/12/2026)

- **Công cụ:** Claude (Anthropic).
- **AI viết / AI hỗ trợ:** Claude soạn runbook: các cell kiểm tra GPU, mount Drive, chép dữ liệu xuống ổ local, smoke test 50 bước, thử resume, chạy nền bằng `nohup`, theo dõi log.
- **Sinh viên tự làm:** TV2 tự chạy toàn bộ trên GPU L4 (`gpt_main_30m_v1`, 7.683 bước, ≈ 2,98 giờ), theo dõi và resume; tự đọc log và kiểm tra checkpoint. Notebook đã chạy: `notebooks/02_train_gpt_main_30m.ipynb`.
- **Kiểm chứng:** Loss ban đầu 9,0993 ≈ ln 8192; số tham số khớp thiết kế (25.174.528 non-emb); thử resume trên run smoke (bước 50 → 60) trước khi chạy thật; `results/train_gpt_main_30m_v1.json` ghi commit `2eb1473`, `dirty = False`.

### Gói 3: Lưu checkpoint theo mốc token và trường `tokens_seen` (1/12/2026, commit `2eb1473`)

- **Công cụ:** Claude (Anthropic).
- **AI viết / AI hỗ trợ:** Claude viết code `log.milestone_tokens` trong `src/train/train.py` (lưu thêm `ckpt_tok<N>M.pt` ở bước tương ứng, bỏ qua mốc không chia hết cho số token/bước hoặc vượt ngân sách) và ghi `train_args.tokens_seen` vào checkpoint. Mốc 49.152.000 token (bước 750) chọn bằng đúng lượng token của LSTM `3L×1024`.
- **Sinh viên tự làm:** TV2 đọc lại code và tự chạy kiểm tra.
- **Kiểm chứng:** Run `tiny_debug` trên CPU (mốc thử 204.800 token ở bước 100; `results/train_gpt_tiny_debug_v0_byte_20261201-123929.json`) và smoke test; trên run chính, `ckpt_tok49M.pt` được tạo đúng lúc (xem notebook 02).

### Gói 4: Merge nhánh và giải quyết xung đột (26/11/2026 và 3/12/2026)

- **Công cụ:** Claude (Anthropic).
- **AI viết / AI hỗ trợ:** Claude gộp nhánh và giải quyết xung đột ở `README.md`, `.gitignore`, `requirements.txt` (26/11: merge `feat/tv3-eval`, commit `dd40b6e`, `f0083e1`; 3/12: merge `feat/tv1-data-pipeline`, commit `d06403d`).
- **Sinh viên tự làm:** TV2 chạy kiểm tra rồi tự push lên `main`.
- **Kiểm chứng:** Sau mỗi lần merge chạy `pytest -q` và `python -m scripts.smoke_test` trước khi push.

### Gói 5: Runbook ablation 7M (2–4/12/2026)

- **Công cụ:** Claude (Anthropic).
- **AI viết / AI hỗ trợ:** Claude soạn runbook Colab cho 3 run `abl_base_7m`, `abl_rope_7m`, `abl_llama_7m` (smoke 30 bước, chạy nền nối tiếp, theo dõi, eval toàn bộ `val`, tổng hợp thời gian train và thông lượng).
- **Sinh viên tự làm:** TV2 tự chạy 3 run trên L4 (4/12/2026, commit `270294d`), tự đọc kết quả, quyết định không chạy riêng RMSNorm và SwiGLU (6/12/2026). Notebook đã chạy: `notebooks/03_ablation_arch_7m.ipynb`.
- **Kiểm chứng:** Baseline train lại cùng đợt, cùng GPU; so với hai lần chạy baseline ở điều kiện khác để có ngưỡng nhiễu 0,002 nats; số liệu tổng hợp ở `results/run_ablation_7m/ablation_7m_summary.md`.

### Gói 6: Viết báo cáo phần TV2 (6–7/12/2026, commit `9dabe97`, `97bf018`, `921ad94`; chỉnh sửa sau đó chưa commit)

- **Công cụ:** Claude (Anthropic).
- **AI viết / AI hỗ trợ:** Claude soạn nháp và biên tập văn bản các mục Method phần GPT (`03b_method_gpt.tex`), thiết kế thí nghiệm (`03c_method_design.tex`), Ablation (`05b_ablation_arch.tex`), Kết luận và Limitations; soạn khung LaTeX của bảng.
- **Sinh viên tự làm:** TV2 quyết định nội dung, số liệu đưa vào và cách diễn giải kết quả.
- **Kiểm chứng:** Đối chiếu mọi con số trong báo cáo với file trong `results/`; biên dịch thử bằng `xelatex` và kiểm tra không còn tham chiếu lỗi.

### Gói 7: Hoàn thiện notebook 02, 03 và dọn repo trước khi nộp (18/12/2026)

- **Công cụ:** Claude (Claude Code, Anthropic).
- **AI viết / AI hỗ trợ:** Claude đổi tên và bổ sung markdown cell (mục đích, môi trường, cấu hình, giải thích từng bước, bảng tóm tắt) cho `notebooks/02_train_gpt_main_30m.ipynb` và `notebooks/03_ablation_arch_7m.ipynb`; xóa các notebook ablation cũ trong `results/run_ablation_7m/`; đổi tên gọi cá nhân trong chú thích thành "TV2" và bỏ các `TODO` của bài tập đã xong; sửa khai báo AI trong báo cáo; bổ sung các gói 1–7 trong file này.
- **Sinh viên tự làm:** TV2 đặt yêu cầu dọn dẹp, xem lại toàn bộ diff và tự commit.
- **Kiểm chứng:** Code cell và output của notebook giữ nguyên (so khớp với bản gốc); `nbformat.validate` cho cả hai notebook; `pytest -q`; `pyflakes`; grep tên gọi cũ trong `src/ scripts/ tests/ docs/ README.md` không còn kết quả.
