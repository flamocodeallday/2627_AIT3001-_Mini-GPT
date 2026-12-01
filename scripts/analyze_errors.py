import os
import json
import math
import argparse
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from src.eval.base import DatasetBundle, _get_git_info, _get_hardware_info
from src.eval.ngram import NGramLM
from src.eval.lstm import LSTMLM
from src.eval.gpt_adapter import GPTAdapter
from scripts.run_eval_all import _build_gpt_from_src_model


DEFAULT_PROMPTS = [
    "Việt Nam là",
    "Hà Nội là thủ đô",
    "Chiến tranh thế giới thứ hai",
    "Trí tuệ nhân tạo là",
    "Sông Mekong bắt nguồn từ",
]

POSITION_BUCKETS = [
    (0, 4, "1-4"),
    (4, 16, "5-16"),
    (16, 64, "17-64"),
    (64, 128, "65-128"),
    (128, 256, "129-256"),
    (256, 512, "257-512"),
]


def sample_eval_chunks(
    tokens: np.ndarray, ctx: int, max_chunks: int = 200
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cắt chuỗi token thành các đoạn không chồng lấp độ dài `ctx`.
    Nếu `max_chunks > 0` và nhỏ hơn tổng số đoạn, lấy mẫu rải đều trên toàn bộ tập split.
    """
    n = len(tokens)
    num_chunks = (n - 1) // ctx
    if num_chunks <= 0:
        raise ValueError(f"Chuỗi token quá ngắn ({n}) cho ctx={ctx}")

    usable = num_chunks * ctx
    x_all = np.asarray(tokens[:usable], dtype=np.int64).reshape(num_chunks, ctx)
    y_all = np.asarray(tokens[1 : usable + 1], dtype=np.int64).reshape(num_chunks, ctx)

    if max_chunks > 0 and max_chunks < num_chunks:
        indices = np.linspace(0, num_chunks - 1, max_chunks, dtype=int)
        x_all = x_all[indices]
        y_all = y_all[indices]

    return x_all, y_all


def ngram_chunk_losses(
    ngram: NGramLM, x_chunks: np.ndarray, y_chunks: np.ndarray
) -> np.ndarray:
    """Tính ma trận NLL (num_chunks, ctx) cho N-gram (reset ngữ cảnh ở đầu mỗi đoạn)."""
    num_chunks, ctx = x_chunks.shape
    losses = np.zeros((num_chunks, ctx), dtype=np.float64)
    cache: Dict[Tuple[int, ...], float] = {}

    for b in range(num_chunks):
        row_x = x_chunks[b].tolist()
        row_y = y_chunks[b].tolist()
        for t in range(ctx):
            if t == 0:
                hist: Tuple[int, ...] = ()
            else:
                start_idx = max(0, t + 1 - (ngram.order - 1)) if ngram.order > 1 else t + 1
                # Vị trí t dự đoán y_chunks[b, t] = x_chunks[b, t+1] từ lịch sử x_chunks[b, :t+1]
                hist = tuple(row_x[start_idx : t + 1])

            target = row_y[t]
            key = hist + (target,)
            prob = cache.get(key)
            if prob is None:
                eff_level = min(len(hist) + 1, ngram.order)
                prob = ngram._kn_prob(
                    hist, target, level=eff_level, is_highest=(eff_level == ngram.order)
                )
                prob = max(prob, 1e-12)
                if len(cache) < 500_000:
                    cache[key] = prob
            losses[b, t] = -math.log(prob)

    return losses


@torch.no_grad()
def neural_chunk_losses(
    model,
    x_chunks: np.ndarray,
    y_chunks: np.ndarray,
    vocab_size: int,
    device: torch.device,
    batch_size: int = 16,
    is_gpt: bool = False,
) -> np.ndarray:
    """Tính ma trận NLL (num_chunks, ctx) cho LSTM hoặc GPT."""
    model.eval()
    num_chunks, ctx = x_chunks.shape
    losses = np.zeros((num_chunks, ctx), dtype=np.float64)

    for start in range(0, num_chunks, batch_size):
        end = min(start + batch_size, num_chunks)
        xb = torch.from_numpy(x_chunks[start:end]).to(device)
        yb = torch.from_numpy(y_chunks[start:end]).to(device)
        if is_gpt:
            logits, _ = model(xb, targets=None)
        else:
            logits, _, _ = model(xb)
        token_loss = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            yb.reshape(-1),
            reduction="none",
        ).view(end - start, ctx)
        losses[start:end] = token_loss.cpu().numpy()

    return losses


def compute_position_buckets(
    loss_matrix: np.ndarray, ctx: int
) -> Dict[str, Any]:
    """Tổng hợp NLL trung bình theo các khoảng vị trí ngữ cảnh trong đoạn."""
    buckets: Dict[str, float] = {}
    for lo, hi, label in POSITION_BUCKETS:
        if lo >= ctx:
            break
        hi_clip = min(hi, ctx)
        sub_label = label if hi_clip == hi else f"{lo + 1}-{hi_clip}"
        buckets[sub_label] = round(float(loss_matrix[:, lo:hi_clip].mean()), 4)

    mean_nll = float(loss_matrix.mean())
    return {
        "overall_nll": round(mean_nll, 4),
        "overall_ppl": round(math.exp(min(mean_nll, 100.0)), 2),
        "buckets": buckets,
    }


def _classify_vocab_tokens(tokenizer, vocab_size: int, eos_id: int) -> np.ndarray:
    """Phân loại mỗi token ID vào 4 nhóm: eos, digit_punct, vietnamese_non_ascii, ascii_word."""
    categories = np.empty(vocab_size, dtype=object)
    for tid in range(vocab_size):
        if tid == eos_id:
            categories[tid] = "eos"
            continue
        try:
            piece = tokenizer.decode([tid])
        except Exception:
            piece = ""
        stripped = piece.strip()
        if not stripped:
            categories[tid] = "ascii_word"
        elif any(ord(ch) > 127 for ch in stripped):
            categories[tid] = "vietnamese_non_ascii"
        elif any(ch.isdigit() for ch in stripped) or all(not ch.isalnum() for ch in stripped):
            categories[tid] = "digit_punct"
        else:
            categories[tid] = "ascii_word"
    return categories


def compute_token_category_losses(
    losses_by_model: Dict[str, np.ndarray],
    y_chunks: np.ndarray,
    tokenizer,
    vocab_size: int,
    eos_id: int,
) -> Dict[str, Dict[str, Any]]:
    """Tính NLL trung bình theo nhóm loại token (tiếng Việt có dấu, số/dấu câu, ASCII, EOS)."""
    if tokenizer is None:
        return {}

    vocab_cats = _classify_vocab_tokens(tokenizer, vocab_size, eos_id)
    flat_y = y_chunks.reshape(-1)
    flat_cats = vocab_cats[flat_y]

    cat_names = ["vietnamese_non_ascii", "ascii_word", "digit_punct", "eos"]
    out: Dict[str, Dict[str, Any]] = {}
    for cat in cat_names:
        mask = flat_cats == cat
        count = int(mask.sum())
        if count == 0:
            continue
        row: Dict[str, Any] = {"count": count}
        for model_name, mat in losses_by_model.items():
            row[model_name] = round(float(mat.reshape(-1)[mask].mean()), 4)
        out[cat] = row
    return out


def _safe_snippet(tokenizer, token_ids: List[int], max_chars: int = 360) -> str:
    if tokenizer is None:
        return " ".join(str(t) for t in token_ids[:40])
    try:
        text = tokenizer.decode(token_ids)
    except Exception:
        text = " ".join(str(t) for t in token_ids[:40])
    text = " ".join(text.split())
    if len(text) > max_chars:
        return text[:max_chars] + "..."
    return text


def extract_diagnostic_examples(
    losses_by_model: Dict[str, np.ndarray],
    x_chunks: np.ndarray,
    tokenizer,
    top_k: int = 5,
) -> Dict[str, List[Dict[str, Any]]]:
    """Trích các đoạn minh họa nơi GPT vượt LSTM rõ nhất và các đoạn khó nhất với GPT."""
    examples: Dict[str, List[Dict[str, Any]]] = {"gpt_vs_lstm_largest_gap": [], "hardest_for_gpt": []}

    chunk_means = {m: mat.mean(axis=1) for m, mat in losses_by_model.items()}
    gpt_key = next((k for k in losses_by_model if "gpt" in k.lower()), None)
    lstm_key = next((k for k in losses_by_model if "lstm" in k.lower()), None)
    ngram_key = next((k for k in losses_by_model if "ngram" in k.lower()), None)

    if gpt_key and lstm_key:
        gap = chunk_means[lstm_key] - chunk_means[gpt_key]
        top_gap_idx = np.argsort(-gap)[:top_k]
        for idx in top_gap_idx:
            row = {
                "chunk_idx": int(idx),
                "gap_lstm_minus_gpt": round(float(gap[idx]), 4),
                "gpt_loss": round(float(chunk_means[gpt_key][idx]), 4),
                "lstm_loss": round(float(chunk_means[lstm_key][idx]), 4),
                "snippet": _safe_snippet(tokenizer, x_chunks[idx].tolist()),
            }
            if ngram_key:
                row["ngram_loss"] = round(float(chunk_means[ngram_key][idx]), 4)
            examples["gpt_vs_lstm_largest_gap"].append(row)

    if gpt_key:
        hard_idx = np.argsort(-chunk_means[gpt_key])[:top_k]
        for idx in hard_idx:
            row = {
                "chunk_idx": int(idx),
                "gpt_loss": round(float(chunk_means[gpt_key][idx]), 4),
                "snippet": _safe_snippet(tokenizer, x_chunks[idx].tolist()),
            }
            if lstm_key:
                row["lstm_loss"] = round(float(chunk_means[lstm_key][idx]), 4)
            if ngram_key:
                row["ngram_loss"] = round(float(chunk_means[ngram_key][idx]), 4)
            examples["hardest_for_gpt"].append(row)

    return examples


def _rep3_rate(token_ids: List[int]) -> float:
    if len(token_ids) < 3:
        return 0.0
    trigrams = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    return round(1.0 - len(set(trigrams)) / len(trigrams), 4)


def run_qualitative_generation(
    prompts: List[str],
    tokenizer,
    ngram: Optional[NGramLM],
    lstm: Optional[LSTMLM],
    gpt_adapter: Optional[GPTAdapter],
    max_new_tokens: int = 64,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Sinh văn bản đối chiếu từ cả 3 mô hình với Greedy và Nucleus (T=0.8, top_p=0.95)."""
    if tokenizer is None:
        return []

    records: List[Dict[str, Any]] = []
    settings = [
        {"mode": "greedy", "temperature": 0.0, "top_p": None},
        {"mode": "top_p_0.95_T0.8", "temperature": 0.8, "top_p": 0.95},
    ]

    for prompt in prompts:
        prompt_ids = tokenizer.encode(prompt)
        for cfg in settings:
            entry: Dict[str, Any] = {"prompt": prompt, "mode": cfg["mode"], "outputs": {}}

            if ngram is not None:
                out_ids = ngram.generate(
                    prompt_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=cfg["temperature"],
                    seed=seed,
                )
                cont_ids = out_ids[len(prompt_ids) :]
                entry["outputs"][ngram.name] = {
                    "text": tokenizer.decode(out_ids),
                    "rep3": _rep3_rate(cont_ids),
                }

            if lstm is not None:
                torch.manual_seed(seed)
                out_ids = lstm.generate(
                    prompt_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=cfg["temperature"] if cfg["temperature"] > 0 else 0.0,
                    top_p=cfg["top_p"],
                )
                cont_ids = out_ids[len(prompt_ids) :]
                entry["outputs"][lstm.name] = {
                    "text": tokenizer.decode(out_ids),
                    "rep3": _rep3_rate(cont_ids),
                }

            if gpt_adapter is not None and hasattr(gpt_adapter.model, "generate"):
                idx_t = torch.tensor([prompt_ids], dtype=torch.long, device=gpt_adapter.device)
                gen = torch.Generator(device=gpt_adapter.device).manual_seed(seed)
                temp = cfg["temperature"] if cfg["temperature"] > 0 else 1.0
                top_k = 1 if cfg["temperature"] <= 0 else None
                out_t = gpt_adapter.model.generate(
                    idx_t,
                    max_new_tokens=max_new_tokens,
                    temperature=temp,
                    top_k=top_k,
                    top_p=cfg["top_p"],
                    generator=gen,
                )
                out_ids = out_t[0].tolist()
                cont_ids = out_ids[len(prompt_ids) :]
                entry["outputs"][gpt_adapter.name] = {
                    "text": tokenizer.decode(out_ids),
                    "rep3": _rep3_rate(cont_ids),
                }

            records.append(entry)

    return records


def plot_position_loss_curve(
    losses_by_model: Dict[str, np.ndarray], out_png: str, ctx: int
):
    """Vẽ đường NLL trung bình theo vị trí ngữ cảnh (1..ctx) cho N-gram, LSTM và GPT."""
    plt.figure(figsize=(8, 4.8), dpi=150)
    window = max(1, min(8, ctx // 16))
    colors = ["#7f7f7f", "#ff7f0e", "#1f77b4", "#2ca02c"]

    for idx, (model_name, mat) in enumerate(losses_by_model.items()):
        pos_mean = mat.mean(axis=0)
        if window > 1 and len(pos_mean) >= window:
            kernel = np.ones(window) / window
            smoothed = np.convolve(pos_mean, kernel, mode="valid")
            xs = np.arange(window, len(pos_mean) + 1)
        else:
            smoothed = pos_mean
            xs = np.arange(1, len(pos_mean) + 1)
        plt.plot(
            xs,
            smoothed,
            label=f"{model_name} (TB={pos_mean.mean():.3f})",
            linewidth=2.0,
            color=colors[idx % len(colors)],
        )

    plt.xlabel("Vị trí token trong đoạn ngữ cảnh (1 .. ctx)", fontsize=11)
    plt.ylabel("Cross-Entropy Loss (nats)", fontsize=11)
    plt.title(f"Phân tích Loss theo Độ dài Ngữ cảnh (ctx={ctx})", fontsize=12, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(frameon=True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    plt.savefig(out_png)
    plt.close()


def export_error_analysis_md(report: Dict[str, Any], out_md: str):
    """Xuất báo cáo phân tích lỗi 3 mô hình ra file Markdown."""
    os.makedirs(os.path.dirname(out_md) or ".", exist_ok=True)
    lines: List[str] = [
        f"# Phân tích Lỗi So sánh 3 Mô hình ({report['data_version']} - {report['split']}, ctx={report['ctx']})\n",
        f"- **Số đoạn phân tích:** {report['num_chunks']} đoạn rải đều ({report['num_chunks'] * report['ctx']:,} tokens)",
        f"- **Phần cứng:** `{report['hardware']}` | **Git commit:** `{report['git_commit']}` (dirty={report['git_dirty']})\n",
        "## 1. Loss trung bình theo vị trí trong ngữ cảnh (Context Position Buckets)\n",
    ]

    pos_data = report["position_analysis"]
    if pos_data:
        first_model = next(iter(pos_data.values()))
        bucket_cols = list(first_model["buckets"].keys())
        headers = ["Model", "Overall NLL", "Sample PPL"] + bucket_cols
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join(["---"] * len(headers)) + "|")
        for mname, info in pos_data.items():
            row = [mname, f"{info['overall_nll']:.4f}", f"{info['overall_ppl']:.2f}"] + [
                f"{info['buckets'][b]:.4f}" for b in bucket_cols
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    cat_data = report.get("token_category_analysis") or {}
    if cat_data:
        lines.append("## 2. Loss trung bình theo nhóm loại Token\n")
        model_names = list(pos_data.keys())
        headers = ["Token Category", "Count"] + model_names
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join(["---"] * len(headers)) + "|")
        for cat, row_info in cat_data.items():
            row = [cat, f"{row_info['count']:,}"] + [
                f"{row_info.get(m, 0.0):.4f}" for m in model_names
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    diag = report.get("diagnostic_examples") or {}
    if diag.get("gpt_vs_lstm_largest_gap"):
        lines.append("## 3. Đoạn minh họa GPT vượt LSTM nhiều nhất (ngữ cảnh dài)\n")
        for i, ex in enumerate(diag["gpt_vs_lstm_largest_gap"], 1):
            lines.append(
                f"{i}. **Chunk #{ex['chunk_idx']}** | GPT={ex['gpt_loss']:.4f}, LSTM={ex['lstm_loss']:.4f} "
                f"(gap={ex['gap_lstm_minus_gpt']:+.4f}):\n   > {ex['snippet']}\n"
            )

    if diag.get("hardest_for_gpt"):
        lines.append("## 4. Đoạn khó nhất với GPT (tên riêng / số liệu / thuật ngữ hiếm)\n")
        for i, ex in enumerate(diag["hardest_for_gpt"], 1):
            lines.append(
                f"{i}. **Chunk #{ex['chunk_idx']}** | GPT={ex['gpt_loss']:.4f}:\n   > {ex['snippet']}\n"
            )

    gen_samples = report.get("generation_samples") or []
    if gen_samples:
        lines.append("## 5. Mẫu văn bản sinh đối chiếu (Greedy & Top-p 0.95, T=0.8)\n")
        for item in gen_samples:
            lines.append(f"### Prompt: `{item['prompt']}` — `{item['mode']}`")
            for mname, out in item["outputs"].items():
                lines.append(f"- **{mname}** (`rep3={out['rep3']:.3f}`): {out['text']}")
            lines.append("")

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_error_analysis(args):
    if args.split == "test":
        raise ValueError("Tập test đang đóng băng đến Ngày 5! Chỉ chạy analyze_errors trên split='val'.")

    ds = DatasetBundle(args.data_dir)
    val_tokens = ds.get_split_tokens(args.split)
    x_chunks, y_chunks = sample_eval_chunks(val_tokens, ctx=args.ctx, max_chunks=args.max_chunks)

    tok_path = os.path.join(args.data_dir, "tokenizer.json")
    tokenizer = None
    if os.path.exists(tok_path):
        from src.data.pack import load_tokenizer  # type: ignore

        tokenizer = load_tokenizer(tok_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    losses_by_model: Dict[str, np.ndarray] = {}
    ngram_model: Optional[NGramLM] = None
    lstm_model: Optional[LSTMLM] = None
    gpt_adapter: Optional[GPTAdapter] = None

    if not args.skip_ngram:
        train_tokens = ds.get_split_tokens("train")
        print(f"Đang fit 4-gram trên {args.ngram_train_tokens:,} token...")
        ngram_model = NGramLM(order=4, vocab_size=ds.vocab_size, tokenizer_hash=ds.tokenizer_hash)
        ngram_model.fit(train_tokens, max_train_tokens=args.ngram_train_tokens)
        losses_by_model[ngram_model.name] = ngram_chunk_losses(ngram_model, x_chunks, y_chunks)

    if args.lstm_ckpt and os.path.exists(args.lstm_ckpt):
        print(f"Đang tính token-loss cho LSTM: {args.lstm_ckpt}...")
        lstm_model = LSTMLM.from_checkpoint(args.lstm_ckpt, device=str(device))
        losses_by_model[lstm_model.name] = neural_chunk_losses(
            lstm_model, x_chunks, y_chunks, ds.vocab_size, lstm_model.device, batch_size=args.batch_size, is_gpt=False
        )

    if args.gpt_ckpt and os.path.exists(args.gpt_ckpt):
        print(f"Đang tính token-loss cho GPT: {args.gpt_ckpt}...")
        gpt_adapter = GPTAdapter.from_checkpoint(
            args.gpt_ckpt, model_builder=_build_gpt_from_src_model, name=args.gpt_name, device=str(device)
        )
        losses_by_model[gpt_adapter.name] = neural_chunk_losses(
            gpt_adapter.model, x_chunks, y_chunks, ds.vocab_size, gpt_adapter.device, batch_size=args.batch_size, is_gpt=True
        )

    if not losses_by_model:
        raise RuntimeError("Không có mô hình nào được nạp để phân tích!")

    position_analysis = {
        mname: compute_position_buckets(mat, ctx=args.ctx)
        for mname, mat in losses_by_model.items()
    }
    token_category_analysis = compute_token_category_losses(
        losses_by_model, y_chunks, tokenizer, ds.vocab_size, ds.eos_id
    )
    diagnostic_examples = extract_diagnostic_examples(losses_by_model, x_chunks, tokenizer, top_k=5)

    prompts = list(DEFAULT_PROMPTS)
    if args.prompts_file and os.path.exists(args.prompts_file):
        with open(args.prompts_file, "r", encoding="utf-8") as f:
            loaded = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
        if loaded:
            prompts = loaded

    generation_samples = run_qualitative_generation(
        prompts=prompts,
        tokenizer=tokenizer,
        ngram=ngram_model,
        lstm=lstm_model,
        gpt_adapter=gpt_adapter,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )

    git_commit, git_dirty = _get_git_info()
    report = {
        "data_version": ds.version,
        "split": args.split,
        "ctx": args.ctx,
        "num_chunks": int(len(x_chunks)),
        "hardware": _get_hardware_info(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "position_analysis": position_analysis,
        "token_category_analysis": token_category_analysis,
        "diagnostic_examples": diagnostic_examples,
        "generation_samples": generation_samples,
    }

    os.makedirs(args.save_dir, exist_ok=True)
    out_png = os.path.join(args.save_dir, f"error_analysis_pos_{ds.version}_{args.split}.png")
    out_json = os.path.join(args.save_dir, f"error_analysis_{ds.version}_{args.split}.json")
    out_md = os.path.join(args.save_dir, f"error_analysis_{ds.version}_{args.split}.md")

    plot_position_loss_curve(losses_by_model, out_png, ctx=args.ctx)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    export_error_analysis_md(report, out_md)

    print(f"\nĐã xuất báo cáo phân tích lỗi 3 mô hình:\n  - {out_md}\n  - {out_json}\n  - {out_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phân tích lỗi so sánh 3 mô hình (N-gram, LSTM, GPT) trên tập val")
    parser.add_argument("--data_dir", type=str, default="data/processed/v1_bpe8192")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--max_chunks", type=int, default=200, help="Số đoạn lấy mẫu rải đều trên val (0 = toàn bộ)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--ngram_train_tokens", type=int, default=10_000_000)
    parser.add_argument("--skip_ngram", action="store_true")
    parser.add_argument("--lstm_ckpt", type=str, default=None)
    parser.add_argument("--gpt_ckpt", type=str, default=None)
    parser.add_argument("--gpt_name", type=str, default="gpt_main_30m")
    parser.add_argument("--prompts_file", type=str, default="configs/prompts.txt")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="results")
    args = parser.parse_args()

    run_error_analysis(args)
