"""CLI entrypoint for evaluating sampling diversity (distinct-n) and n-gram repetition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.data.pack import load_tokenizer
from src.eval.sampling_metrics import (
    evaluate_sampling_records,
    format_sampling_markdown,
    load_generation_records,
    write_sampling_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute distinct-n, n-gram repetition, and length metrics for generated text."
    )
    parser.add_argument(
        "--input",
        type=str,
        nargs="+",
        required=True,
        help="One or more .jsonl or .json files containing generated text records.",
    )
    parser.add_argument(
        "--unit",
        type=str,
        choices=["word", "whitespace", "token"],
        default="word",
        help="Granularity for n-grams: 'word' (default), 'whitespace', or 'token'.",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default=None,
        help="Path to tokenizer.json (required when --unit token).",
    )
    parser.add_argument(
        "--case-sensitive",
        action="store_true",
        help="Do not lowercase text before computing word/whitespace n-grams.",
    )
    parser.add_argument(
        "--distinct-ns",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="N-gram orders for distinct-n (default: 1 2 3).",
    )
    parser.add_argument(
        "--rep-ns",
        type=int,
        nargs="+",
        default=[2, 3, 4],
        help="N-gram orders for repetition rate (default: 2 3 4).",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional path to save full JSON metrics report.",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default=None,
        help="Optional path to save strategy summary table as CSV.",
    )
    parser.add_argument(
        "--out-md",
        type=str,
        default=None,
        help="Optional path to save strategy summary table as Markdown.",
    )
    parser.add_argument(
        "--include-per-sample",
        action="store_true",
        help="Include per-sample scores in the JSON report.",
    )
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.tokenizer_path) if args.tokenizer_path else None
    if args.unit == "token" and tokenizer is None:
        parser.error("--tokenizer-path is required when --unit token")

    multi_input = len(args.input) > 1
    records: list[dict[str, Any]] = []
    for input_path in args.input:
        fallback_strategy = Path(input_path).stem if multi_input else None
        records.extend(load_generation_records(input_path, default_strategy=fallback_strategy))

    report = evaluate_sampling_records(
        records,
        distinct_ns=args.distinct_ns,
        rep_ns=args.rep_ns,
        unit=args.unit,
        tokenizer=tokenizer,
        lowercase=not args.case_sensitive,
        include_per_sample=args.include_per_sample,
    )
    markdown = format_sampling_markdown(report)
    print(markdown)

    if args.out_json:
        json_path = Path(args.out_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.out_csv:
        write_sampling_csv(report, args.out_csv)

    if args.out_md:
        md_path = Path(args.out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
