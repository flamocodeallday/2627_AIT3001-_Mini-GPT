"""CLI entrypoint for Week 3 Mục 3: create nested data-scaling subsets from v1_bpe8192."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.config import load_data_config
from src.data.scaling import DEFAULT_SCALING_FRACTIONS, build_nested_scaling_subsets


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build nested data-scaling subsets (e.g. 10%, 25%, 50%) from a frozen base dataset."
    )
    parser.add_argument("--config", type=str, default="configs/data.yaml", help="Path to data YAML config.")
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        help="Frozen 100% dataset directory (default: processed_dir/v1_bpe<vocab_size>).",
    )
    parser.add_argument(
        "--interim-dir",
        type=str,
        default=None,
        help="Optional interim cleaned_splits directory for faster per-document char counting.",
    )
    parser.add_argument(
        "--output-parent",
        type=str,
        default=None,
        help="Parent directory where subset folders are written (default: paths.processed_dir).",
    )
    parser.add_argument(
        "--fractions",
        type=float,
        nargs="+",
        default=list(DEFAULT_SCALING_FRACTIONS),
        help="Subset fractions strictly in (0, 1) (default: 0.10 0.25 0.50).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling before prefix slicing.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip post-build integrity verification.")
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    vocab_size = int(cfg["bpe"]["vocab_size"])
    processed_parent = Path(cfg["paths"]["processed_dir"])
    base_dir = Path(args.base_dir or (processed_parent / f"v1_bpe{vocab_size}"))
    output_parent = Path(args.output_parent or processed_parent)

    metas = build_nested_scaling_subsets(
        base_processed_dir=base_dir,
        output_parent_dir=output_parent,
        fractions=args.fractions,
        seed=args.seed,
        interim_dir=args.interim_dir,
        verify=not args.skip_verify,
    )

    summary = [
        {
            "version": m["version"],
            "train_fraction": m["train_fraction"],
            "train_docs": m["splits"]["train"]["n_docs"],
            "train_tokens": m["splits"]["train"]["n_tokens"],
            "train_chars": m["splits"]["train"]["n_chars"],
            "tokenizer_hash": m["tokenizer_hash"],
        }
        for m in metas
    ]
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
