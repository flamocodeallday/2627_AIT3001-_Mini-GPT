"""Data-grounded error analysis for Mini-GPT on Vietnamese Wikipedia.

Breaks down token-level validation NLL by data-relevant linguistic/tokenization
categories (mid-sentence proper nouns, numbers, subword continuations, common
words, punctuation/whitespace, EOS) and by training-corpus token frequency
tiers (`train.bin` rank buckets).
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


CATEGORY_ORDER: tuple[str, ...] = (
    "proper_noun_mid",
    "number",
    "subword_cont",
    "common_word",
    "punct_ws",
    "eos",
)

CATEGORY_LABELS: dict[str, str] = {
    "proper_noun_mid": "Proper noun (mid-sentence)",
    "number": "Number / digit",
    "subword_cont": "Subword continuation (rare / split)",
    "common_word": "Common word / sentence start",
    "punct_ws": "Punctuation / whitespace",
    "eos": "End of document (<|endoftext|>)",
}

FREQ_TIER_ORDER: tuple[str, ...] = (
    "rank_1_500",
    "rank_501_2000",
    "rank_2001_5000",
    "rank_gt_5000",
)

FREQ_TIER_LABELS: dict[str, str] = {
    "rank_1_500": "Rank 1--500 (very frequent)",
    "rank_501_2000": "Rank 501--2,000 (frequent)",
    "rank_2001_5000": "Rank 2,001--5,000 (medium-rare)",
    "rank_gt_5000": "Rank > 5,000 (rare / tail)",
}

_SENTENCE_END_PUNCT: tuple[str, ...] = (
    ".",
    "!",
    "?",
    ":",
    ";",
    "\u2026",
    "(",
    "[",
    '"',
    "\u201c",
    "\u00ab",
    "\u2014",
    "\u2013",
    "-",
)


def classify_token_category(
    piece: str,
    prev_piece: str,
    tid: int,
    prev_tid: int,
    eos_id: int,
) -> str:
    """Classify a predicted token into a data-grounded error category."""
    if tid == eos_id:
        return "eos"
    if "\ufffd" in piece:
        return "subword_cont"
    if not piece.strip():
        return "punct_ws"

    if not any(ch.isalpha() for ch in piece):
        if any(ch.isdigit() for ch in piece):
            return "number"
        return "punct_ws"

    prev_is_word = (
        prev_tid != eos_id
        and bool(prev_piece)
        and (prev_piece[-1].isalpha() or prev_piece[-1] == "\ufffd")
    )
    if not piece[0].isspace() and prev_is_word:
        return "subword_cont"

    first_alpha = next(ch for ch in piece if ch.isalpha())
    prev_ends_sentence = (
        prev_tid == eos_id
        or not prev_piece
        or "\n" in prev_piece
        or prev_piece.rstrip().endswith(_SENTENCE_END_PUNCT)
    )
    if first_alpha.isupper() and not prev_ends_sentence:
        return "proper_noun_mid"
    return "common_word"


def compute_frequency_ranks(train_counts: np.ndarray) -> np.ndarray:
    """Return 1-based descending frequency ranks for each token ID."""
    counts = np.asarray(train_counts, dtype=np.int64)
    if counts.ndim != 1:
        raise ValueError(f"Expected 1D train_counts array, got shape {counts.shape}")
    if counts.size == 0:
        return np.empty(0, dtype=np.int64)
    order = np.lexsort((np.arange(counts.size, dtype=np.int64), -counts))
    ranks = np.empty(counts.size, dtype=np.int64)
    ranks[order] = np.arange(1, counts.size + 1, dtype=np.int64)
    return ranks


def assign_frequency_tier(rank: int) -> str:
    """Map a 1-based training-frequency rank into a fixed bucket."""
    if rank <= 500:
        return "rank_1_500"
    if rank <= 2000:
        return "rank_501_2000"
    if rank <= 5000:
        return "rank_2001_5000"
    return "rank_gt_5000"


def _safe_ppl(mean_nll: float | None) -> float | None:
    if mean_nll is None:
        return None
    return round(math.exp(min(mean_nll, 100.0)), 2)


def summarize_data_errors(
    x_chunks: np.ndarray,
    y_chunks: np.ndarray,
    loss_matrix: np.ndarray,
    id_to_piece: Sequence[str],
    train_counts: np.ndarray,
    eos_id: int,
    *,
    top_k_errors: int = 15,
    decode_fn: Callable[[Sequence[int]], str] | None = None,
) -> dict[str, Any]:
    """Aggregate token-level losses by linguistic category and train frequency tier."""
    x_arr = np.asarray(x_chunks, dtype=np.int64)
    y_arr = np.asarray(y_chunks, dtype=np.int64)
    loss_arr = np.asarray(loss_matrix, dtype=np.float64)
    if x_arr.ndim != 2 or x_arr.shape != y_arr.shape or x_arr.shape != loss_arr.shape:
        raise ValueError(
            f"Shape mismatch among x_chunks={x_arr.shape}, y_chunks={y_arr.shape}, loss_matrix={loss_arr.shape}"
        )

    counts_arr = np.asarray(train_counts, dtype=np.int64)
    ranks = compute_frequency_ranks(counts_arr)
    pieces = list(id_to_piece)
    tiers = [assign_frequency_tier(int(r)) for r in ranks]

    cat_count: dict[str, int] = {k: 0 for k in CATEGORY_ORDER}
    cat_loss_sum: dict[str, float] = {k: 0.0 for k in CATEGORY_ORDER}

    tier_count: dict[str, int] = {k: 0 for k in FREQ_TIER_ORDER}
    tier_loss_sum: dict[str, float] = {k: 0.0 for k in FREQ_TIER_ORDER}
    tier_min_cnt: dict[str, int | None] = {k: None for k in FREQ_TIER_ORDER}
    tier_max_cnt: dict[str, int | None] = {k: None for k in FREQ_TIER_ORDER}

    # Pre-build tier train-count ranges across the full vocabulary for context.
    for tid in range(len(ranks)):
        tier = tiers[tid]
        t_cnt = int(counts_arr[tid])
        cur_min = tier_min_cnt[tier]
        cur_max = tier_max_cnt[tier]
        tier_min_cnt[tier] = t_cnt if cur_min is None else min(cur_min, t_cnt)
        tier_max_cnt[tier] = t_cnt if cur_max is None else max(cur_max, t_cnt)

    candidates: list[tuple[float, int, int, int, str, str, str]] = []
    num_chunks, ctx = y_arr.shape

    for b in range(num_chunks):
        row_x = x_arr[b]
        row_y = y_arr[b]
        row_l = loss_arr[b]
        for t in range(ctx):
            prev_tid = int(row_x[t])
            tid = int(row_y[t])
            nll = float(row_l[t])
            piece = pieces[tid]
            prev_piece = pieces[prev_tid]

            cat = classify_token_category(piece, prev_piece, tid, prev_tid, eos_id)
            tier = tiers[tid]

            cat_count[cat] += 1
            cat_loss_sum[cat] += nll
            tier_count[tier] += 1
            tier_loss_sum[tier] += nll

            if top_k_errors > 0 and cat != "eos" and piece.strip():
                candidates.append((nll, -b, -t, tid, piece, cat, tier))

    total_tokens = int(y_arr.size)
    total_nll = float(loss_arr.sum())
    overall_mean = total_nll / total_tokens if total_tokens > 0 else 0.0

    by_category: dict[str, dict[str, Any]] = {}
    for cat in CATEGORY_ORDER:
        cnt = cat_count[cat]
        mean = (cat_loss_sum[cat] / cnt) if cnt > 0 else None
        by_category[cat] = {
            "label": CATEGORY_LABELS[cat],
            "count": cnt,
            "share_pct": round(100.0 * cnt / total_tokens, 2) if total_tokens > 0 else 0.0,
            "mean_nll": round(mean, 4) if mean is not None else None,
            "ppl": _safe_ppl(mean),
        }

    by_frequency_tier: dict[str, dict[str, Any]] = {}
    for tier in FREQ_TIER_ORDER:
        cnt = tier_count[tier]
        mean = (tier_loss_sum[tier] / cnt) if cnt > 0 else None
        by_frequency_tier[tier] = {
            "label": FREQ_TIER_LABELS[tier],
            "count": cnt,
            "share_pct": round(100.0 * cnt / total_tokens, 2) if total_tokens > 0 else 0.0,
            "mean_nll": round(mean, 4) if mean is not None else None,
            "ppl": _safe_ppl(mean),
            "min_train_count": tier_min_cnt[tier],
            "max_train_count": tier_max_cnt[tier],
        }

    top_rows: list[dict[str, Any]] = []
    for nll, neg_b, neg_t, tid, piece, cat, tier in heapq.nlargest(top_k_errors, candidates):
        b_idx = -neg_b
        t_idx = -neg_t
        before_ids = x_arr[b_idx, max(0, t_idx - 10) : t_idx + 1].tolist()
        after_ids = y_arr[b_idx, t_idx + 1 : min(ctx, t_idx + 9)].tolist()
        if decode_fn is not None:
            ctx_before = decode_fn(before_ids)
            ctx_after = decode_fn(after_ids)
        else:
            ctx_before = "".join(pieces[int(i)] for i in before_ids)
            ctx_after = "".join(pieces[int(i)] for i in after_ids)
        top_rows.append(
            {
                "chunk_idx": b_idx,
                "pos": t_idx,
                "token_id": tid,
                "piece": piece,
                "category": cat,
                "freq_tier": tier,
                "train_count": int(counts_arr[tid]),
                "train_rank": int(ranks[tid]),
                "nll": round(nll, 4),
                "context_before": ctx_before,
                "context_after": ctx_after,
            }
        )

    return {
        "overall": {
            "num_chunks": int(num_chunks),
            "ctx": int(ctx),
            "num_tokens": total_tokens,
            "mean_nll": round(overall_mean, 4),
            "ppl": _safe_ppl(overall_mean),
        },
        "by_category": by_category,
        "by_frequency_tier": by_frequency_tier,
        "top_error_tokens": top_rows,
    }


def _clean_md_cell(text: str) -> str:
    return text.replace("\n", " ").replace("\r", " ").replace("|", "\\|")


def format_data_error_markdown(report: Mapping[str, Any]) -> str:
    """Format the data-grounded error analysis report as Markdown tables."""
    ov = report["overall"]
    meta_parts = []
    if report.get("model_name"):
        meta_parts.append(f"Model: `{report['model_name']}`")
    if report.get("data_version"):
        meta_parts.append(f"Data: `{report['data_version']}` ({report.get('split', 'val')})")
    if report.get("hardware"):
        meta_parts.append(f"Hardware: `{report['hardware']}`")

    lines = [
        "# Data-Grounded Error Analysis (Mini-GPT)",
        "",
        f"- **Summary:** {ov['num_chunks']} chunks × {ov['ctx']} ctx = `{ov['num_tokens']:,}` tokens | "
        f"**Overall NLL:** `{ov['mean_nll']:.4f}` | **PPL:** `{ov['ppl']:.2f}`",
    ]
    if meta_parts:
        lines.append(f"- **Metadata:** {' | '.join(meta_parts)}")

    lines.extend(
        [
            "",
            "## 1. Loss by Token Category",
            "",
            "| Category | Count | Share (%) | Mean NLL | PPL |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for cat in CATEGORY_ORDER:
        row = report["by_category"][cat]
        nll_s = f"{row['mean_nll']:.4f}" if row["mean_nll"] is not None else "N/A"
        ppl_s = f"{row['ppl']:.2f}" if row["ppl"] is not None else "N/A"
        lines.append(
            f"| {row['label']} (`{cat}`) | {row['count']:,} | {row['share_pct']:.2f}% | {nll_s} | {ppl_s} |"
        )

    lines.extend(
        [
            "",
            "## 2. Loss by Training-Corpus Frequency Tier (`train.bin`)",
            "",
            "| Frequency Tier | Train Count Range | Val Count | Share (%) | Mean NLL | PPL |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for tier in FREQ_TIER_ORDER:
        row = report["by_frequency_tier"][tier]
        nll_s = f"{row['mean_nll']:.4f}" if row["mean_nll"] is not None else "N/A"
        ppl_s = f"{row['ppl']:.2f}" if row["ppl"] is not None else "N/A"
        cmin = row.get("min_train_count")
        cmax = row.get("max_train_count")
        cnt_range = f"{cmin:,}--{cmax:,}" if (cmin is not None and cmax is not None) else "N/A"
        lines.append(
            f"| {row['label']} | {cnt_range} | {row['count']:,} | {row['share_pct']:.2f}% | {nll_s} | {ppl_s} |"
        )

    top_errors = report.get("top_error_tokens") or []
    if top_errors:
        lines.extend(
            [
                "",
                f"## 3. Top-{len(top_errors)} Highest-Loss Tokens",
                "",
                "| # | NLL | Token | Category | Train Rank (Count) | Context |",
                "|---:|---:|---|---|---:|---|",
            ]
        )
        for idx, item in enumerate(top_errors, start=1):
            piece_clean = _clean_md_cell(item["piece"])
            ctx_clean = _clean_md_cell(
                f"{item['context_before'][-45:]}[**{item['piece']}**]{item['context_after'][:35]}"
            )
            lines.append(
                f"| {idx} | {item['nll']:.4f} | `{piece_clean}` | `{item['category']}` | "
                f"#{item['train_rank']:,} ({item['train_count']:,}) | {ctx_clean} |"
            )

    return "\n".join(lines) + "\n"


def run_gpt_data_error_analysis(args: argparse.Namespace) -> dict[str, Any]:
    """Run GPT evaluation on sampled chunks and aggregate data-grounded errors."""
    if args.split == "test":
        raise ValueError("test.bin is frozen until final group evaluation; run on split='val'.")

    import torch

    from scripts.analyze_errors import neural_chunk_losses, sample_eval_chunks
    from scripts.run_eval_all import _build_gpt_from_src_model
    from src.data.pack import load_tokenizer
    from src.eval.base import DatasetBundle, _get_git_info, _get_hardware_info
    from src.eval.gpt_adapter import GPTAdapter

    ds = DatasetBundle(args.data_dir)
    tok_path = os.path.join(args.data_dir, "tokenizer.json")
    tokenizer = load_tokenizer(tok_path)

    train_tokens = ds.get_split_tokens("train")
    train_counts = np.bincount(np.asarray(train_tokens), minlength=ds.vocab_size)

    eval_tokens = ds.get_split_tokens(args.split)
    x_chunks, y_chunks = sample_eval_chunks(eval_tokens, ctx=args.ctx, max_chunks=args.max_chunks)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = GPTAdapter.from_checkpoint(
        args.gpt_ckpt,
        model_builder=_build_gpt_from_src_model,
        name=args.gpt_name,
        device=str(device),
    )
    if adapter.tokenizer_hash is not None and adapter.tokenizer_hash != ds.tokenizer_hash:
        raise ValueError(
            f"Tokenizer hash mismatch: model={adapter.tokenizer_hash[:12]}... vs data={ds.tokenizer_hash[:12]}..."
        )

    loss_matrix = neural_chunk_losses(
        adapter.model,
        x_chunks,
        y_chunks,
        ds.vocab_size,
        adapter.device,
        batch_size=args.batch_size,
        is_gpt=True,
    )

    id_to_piece: list[str] = []
    for tid in range(ds.vocab_size):
        try:
            id_to_piece.append(tokenizer.decode([tid]))
        except Exception:
            id_to_piece.append("")

    report = summarize_data_errors(
        x_chunks,
        y_chunks,
        loss_matrix,
        id_to_piece,
        train_counts,
        ds.eos_id,
        top_k_errors=args.top_k_errors,
        decode_fn=tokenizer.decode,
    )
    git_commit, git_dirty = _get_git_info()
    report.update(
        {
            "model_name": args.gpt_name,
            "data_version": ds.version,
            "split": args.split,
            "hardware": _get_hardware_info(),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
        }
    )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Analyze Mini-GPT validation errors grouped by token type and training frequency."
    )
    parser.add_argument("--data_dir", type=str, default="data/processed/v1_bpe8192")
    parser.add_argument("--gpt_ckpt", type=str, required=True, help="Path to trained GPT checkpoint (.pt).")
    parser.add_argument("--gpt_name", type=str, default="gpt_main_30m")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--max_chunks", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--top_k_errors", type=int, default=15)
    parser.add_argument("--out_json", type=str, default="results/data_error_analysis_v1_bpe8192_val.json")
    parser.add_argument("--out_md", type=str, default="results/data_error_analysis_v1_bpe8192_val.md")
    args = parser.parse_args(argv)

    report = run_gpt_data_error_analysis(args)
    markdown = format_data_error_markdown(report)
    print(markdown)

    if args.out_json:
        json_path = Path(args.out_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.out_md:
        md_path = Path(args.out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
