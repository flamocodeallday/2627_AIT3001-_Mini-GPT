"""CLI entrypoint for Week 3 Mục 2: leakage, dead-token, and chars/token quality audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.data.config import load_data_config
from src.data.quality import (
    check_exact_leakage,
    check_near_duplicate_sample,
    compute_split_quality_table,
    verify_processed_dataset,
)
from src.data.split import iter_jsonl_texts, resolve_split_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Run quality, leakage, and dead-token audit on dataset.")
    parser.add_argument("--config", type=str, default="configs/data.yaml", help="Path to data YAML config.")
    parser.add_argument("--version", type=str, default="v1_bpe8192", help="Dataset version (default: v1_bpe8192).")
    parser.add_argument("--interim-dir", type=str, default=None, help="Directory with cleaned train/val/test JSONL(.zst).")
    parser.add_argument("--processed-dir", type=str, default=None, help="Processed binary dataset directory.")
    parser.add_argument("--sample-train", type=int, default=20_000, help="Train docs sampled for near-dup audit.")
    parser.add_argument("--sample-eval", type=int, default=500, help="Val/test docs sampled for near-dup audit.")
    parser.add_argument("--jaccard-threshold", type=float, default=0.80, help="Near-duplicate Jaccard threshold.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling and MinHash.")
    parser.add_argument("--out-json", type=str, default=None, help="Optional path to save JSON quality report.")
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    release_cfg = cfg.get("releases", {}).get(args.version, {})
    expected_hash = release_cfg.get("expected_tokenizer_hash")

    interim_dir = Path(args.interim_dir or cfg["paths"]["interim_dir"])
    processed_dir = Path(args.processed_dir or (Path(cfg["paths"]["processed_dir"]) / args.version))

    split_files = resolve_split_files(interim_dir)

    verification = verify_processed_dataset(processed_dir, expected_tokenizer_hash=expected_hash)
    exact_leakage = check_exact_leakage(
        train_docs=iter_jsonl_texts(split_files["train"]),
        val_docs=iter_jsonl_texts(split_files["val"]),
        test_docs=iter_jsonl_texts(split_files["test"]),
    )
    near_dup_val = check_near_duplicate_sample(
        train_docs=iter_jsonl_texts(split_files["train"]),
        eval_docs=iter_jsonl_texts(split_files["val"]),
        eval_name="val",
        sample_train=args.sample_train,
        sample_eval=args.sample_eval,
        jaccard_threshold=args.jaccard_threshold,
        seed=args.seed,
    )
    near_dup_test = check_near_duplicate_sample(
        train_docs=iter_jsonl_texts(split_files["train"]),
        eval_docs=iter_jsonl_texts(split_files["test"]),
        eval_name="test",
        sample_train=args.sample_train,
        sample_eval=args.sample_eval,
        jaccard_threshold=args.jaccard_threshold,
        seed=args.seed,
    )
    split_quality = compute_split_quality_table(processed_dir)

    report: dict[str, Any] = {
        "verification": verification,
        "exact_leakage": exact_leakage,
        "near_duplicate_val": near_dup_val,
        "near_duplicate_test": near_dup_test,
        "split_quality_table": split_quality,
    }
    output_text = json.dumps(report, ensure_ascii=False, indent=2)
    print(output_text)

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text, encoding="utf-8")


if __name__ == "__main__":
    main()
