# Ablation kiến trúc 7M — tổng hợp (đợt 1, 4/12/2026)

Nguồn: `notebooks/03_ablation_arch_7m.ipynb` (notebook đã chạy, giữ nguyên output).
Eval chính thức = output mục 7 của notebook (toàn bộ `val`, 2.775.100 token, ctx 512). tok/s = mục 8.
Train JSON: `train_abl_*_7m.json` trong thư mục này. Các file eval `abl_*_val.json` của đợt 1 bị lưu ở `/content` nên đã mất;
kết quả chính thức là bảng in ra ở output mục 7 của notebook.

Điều kiện chung: `scale_7m` (6L×320, 5 head), v1_bpe8192, 147.587.072 token (2.252 bước), batch 65.536 tok, AdamW (0,9; 0,95), wd 0,1,
lr 6e-4 → 6e-5 cosine, warmup 3%, seed 42, NVIDIA L4, bf16, **không** `--compile`, commit `270294d`, `dirty = False`.

| Run | Non-emb | Avg NLL | PPL | BPC | ΔNLL | ΔPPL % | tok/s | phút | val (monitor) |
|---|---|---|---|---|---|---|---|---|---|
| abl_base_7m | 7.376.960 | 3,5008 | 33,14 | 1,4681 | — | — | 99.305 | 24,8 | 3,5082 |
| abl_rope_7m | 7.376.960 | 3,3578 | 28,73 | 1,4082 | −0,1430 | −13,3 | 89.382 | 27,5 | 3,3650 |
| abl_llama_7m | 7.438.400 | 3,3575 | 28,72 | 1,4080 | −0,1433 | −13,3 | 78.764 | 31,2 | 3,3681 |

Ngưỡng nhiễu (cùng cấu hình `scale_7m`, cùng seed, 3 điều kiện): T4 3,5020 (`fdd439e`) · L4 3,5008 (đợt này) · L4 + `--compile` 3,5028 (data scaling 100% của TV1) → dao động tối đa 0,0020 nats.

Không chạy riêng `abl_rmsnorm_7m`, `abl_swiglu_7m` (quyết định 6/12/2026): RoPE và LLaMA cho kết quả như nhau, nên ảnh hưởng chính đến từ RoPE. Config và notebook vẫn giữ để ai muốn tách hai thành phần này thì chạy được.
