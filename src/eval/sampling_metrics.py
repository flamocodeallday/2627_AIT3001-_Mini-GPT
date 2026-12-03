"""Sampling diversity and n-gram repetition metrics for generated Vietnamese text."""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.data.tokenizer_base import BaseTokenizer

_WORD_OR_PUNCT_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
_VALID_UNITS = frozenset({"word", "whitespace", "token"})
_STRATEGY_KEYS = ("strategy", "decoding", "method")


def strip_prompt_prefix(full_text: str, prompt: str) -> str:
    """Remove a leading prompt prefix from `full_text` when evaluating generated continuations."""
    if not prompt:
        return full_text
    if full_text.startswith(prompt):
        return full_text[len(prompt) :]

    norm_full = unicodedata.normalize("NFC", full_text)
    norm_prompt = unicodedata.normalize("NFC", prompt)
    if norm_full.startswith(norm_prompt):
        return norm_full[len(norm_prompt) :]
    return full_text


def extract_generated_text(record: Mapping[str, Any]) -> str:
    """Extract only the generated continuation text from a generation record."""
    for key in ("generated_text", "completion", "output"):
        if key in record and record[key] is not None:
            value = record[key]
            if not isinstance(value, str):
                raise TypeError(f"Field {key!r} must be a string, got {type(value).__name__}")
            return value

    for key in ("full_text", "text"):
        if key in record and record[key] is not None:
            value = record[key]
            if not isinstance(value, str):
                raise TypeError(f"Field {key!r} must be a string, got {type(value).__name__}")
            prompt = record.get("prompt")
            if isinstance(prompt, str) and prompt:
                return strip_prompt_prefix(value, prompt)
            return value

    raise ValueError(
        "Generation record must contain one of 'generated_text', 'completion', "
        "'output', 'full_text', or 'text'."
    )


def infer_strategy_name(record: Mapping[str, Any], default: str = "default") -> str:
    """Infer a human-readable decoding strategy name from record metadata."""
    for key in _STRATEGY_KEYS:
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    do_sample = record.get("do_sample")
    temperature = record.get("temperature")
    top_k = record.get("top_k")
    top_p = record.get("top_p")

    if do_sample is False:
        return "greedy"
    if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
        if float(temperature) == 0.0:
            return "greedy"

    parts: list[str] = []
    if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
        parts.append(f"T={float(temperature):g}")
    if isinstance(top_k, int) and not isinstance(top_k, bool) and top_k > 0:
        parts.append(f"k={top_k}")
    if isinstance(top_p, (int, float)) and not isinstance(top_p, bool):
        parts.append(f"p={float(top_p):g}")

    return "_".join(parts) if parts else default


def tokenize_units(
    text: str,
    unit: str = "word",
    tokenizer: BaseTokenizer | None = None,
    lowercase: bool = True,
) -> list[str] | list[int]:
    """Split text into evaluation units: 'word', 'whitespace', or 'token'."""
    if unit not in _VALID_UNITS:
        raise ValueError(f"Unsupported unit={unit!r}; expected one of {sorted(_VALID_UNITS)}")

    if unit == "token":
        if tokenizer is None:
            raise ValueError("tokenizer must be provided when unit='token'")
        return tokenizer.encode(text, allow_special=False)

    normalized = unicodedata.normalize("NFC", text)
    if lowercase:
        normalized = normalized.lower()

    if unit == "word":
        return _WORD_OR_PUNCT_RE.findall(normalized)
    return normalized.split()


def extract_ngrams(units: Sequence[Any], n: int) -> list[tuple[Any, ...]]:
    """Return sliding contiguous n-grams from a sequence of units."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if len(units) < n:
        return []
    return [tuple(units[i : i + n]) for i in range(len(units) - n + 1)]


def distinct_n(units: Sequence[Any], n: int) -> float:
    """Compute distinct-n = (# unique n-grams) / (total n-grams), or 0.0 if too short."""
    ngrams = extract_ngrams(units, n)
    if not ngrams:
        return 0.0
    return len(set(ngrams)) / len(ngrams)


def repetition_rate_n(units: Sequence[Any], n: int) -> float:
    """Compute n-gram repetition rate = 1.0 - distinct_n(units, n), or 0.0 if too short."""
    ngrams = extract_ngrams(units, n)
    if not ngrams:
        return 0.0
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def _validate_ns(ns: Sequence[int], name: str) -> list[int]:
    validated = [int(n) for n in ns]
    if not validated:
        raise ValueError(f"{name} must not be empty")
    for n in validated:
        if n < 1:
            raise ValueError(f"All values in {name} must be >= 1, got {n}")
    return validated


def score_generation(
    text: str,
    distinct_ns: Sequence[int] = (1, 2, 3),
    rep_ns: Sequence[int] = (2, 3, 4),
    unit: str = "word",
    tokenizer: BaseTokenizer | None = None,
    lowercase: bool = True,
) -> dict[str, Any]:
    """Score a single generated continuation with distinct-n and repetition-n metrics."""
    d_ns = _validate_ns(distinct_ns, "distinct_ns")
    r_ns = _validate_ns(rep_ns, "rep_ns")
    units = tokenize_units(text, unit=unit, tokenizer=tokenizer, lowercase=lowercase)

    scores: dict[str, Any] = {
        "n_units": len(units),
        "n_chars": len(text),
    }
    for n in d_ns:
        scores[f"distinct_{n}"] = distinct_n(units, n)
    for n in r_ns:
        scores[f"rep_{n}"] = repetition_rate_n(units, n)
    return scores


def _normalize_loaded_record(
    item: Any,
    fallback_strategy: str | None = None,
) -> dict[str, Any]:
    if isinstance(item, Mapping):
        rec = dict(item)
    elif isinstance(item, str):
        rec = {"generated_text": item}
    else:
        raise ValueError(f"Each generation record must be an object or string, got {type(item).__name__}")

    if fallback_strategy is not None:
        has_explicit = any(
            isinstance(rec.get(k), str) and str(rec.get(k)).strip()
            for k in _STRATEGY_KEYS
        )
        if not has_explicit:
            rec["strategy"] = fallback_strategy
    return rec


def load_generation_records(
    path: str | Path,
    default_strategy: str | None = None,
) -> list[dict[str, Any]]:
    """Load generation records from `.jsonl`/`.ndjson` or `.json` files."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Generation file not found: {in_path}")

    raw_text = in_path.read_text(encoding="utf-8")
    suffix = in_path.suffix.lower()

    if suffix in {".jsonl", ".ndjson"}:
        records: list[dict[str, Any]] = []
        for line_no, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {in_path}: {exc}") from exc
            records.append(_normalize_loaded_record(obj, fallback_strategy=default_strategy))
        return records

    payload = json.loads(raw_text)
    if isinstance(payload, list):
        return [_normalize_loaded_record(item, fallback_strategy=default_strategy) for item in payload]

    if isinstance(payload, dict):
        for container_key in ("samples", "records", "generations"):
            if container_key in payload and isinstance(payload[container_key], list):
                return [
                    _normalize_loaded_record(item, fallback_strategy=default_strategy)
                    for item in payload[container_key]
                ]

        single_record_keys = {"generated_text", "completion", "output", "full_text", "text"}
        if any(k in payload for k in single_record_keys):
            return [_normalize_loaded_record(payload, fallback_strategy=default_strategy)]

        grouped_records: list[dict[str, Any]] = []
        for strategy_name, items in payload.items():
            if not isinstance(items, list):
                raise ValueError(
                    f"Expected list of samples for strategy key {strategy_name!r} in {in_path}, "
                    f"got {type(items).__name__}"
                )
            for item in items:
                grouped_records.append(
                    _normalize_loaded_record(item, fallback_strategy=str(strategy_name))
                )
        return grouped_records

    raise ValueError(f"Unsupported JSON structure in {in_path}: expected list or dict")


def evaluate_sampling_records(
    records: Sequence[Mapping[str, Any]],
    distinct_ns: Sequence[int] = (1, 2, 3),
    rep_ns: Sequence[int] = (2, 3, 4),
    unit: str = "word",
    tokenizer: BaseTokenizer | None = None,
    lowercase: bool = True,
    include_per_sample: bool = False,
) -> dict[str, Any]:
    """Aggregate distinct-n, n-gram repetition, and length metrics grouped by strategy."""
    d_ns = _validate_ns(distinct_ns, "distinct_ns")
    r_ns = _validate_ns(rep_ns, "rep_ns")
    if unit not in _VALID_UNITS:
        raise ValueError(f"Unsupported unit={unit!r}; expected one of {sorted(_VALID_UNITS)}")
    if unit == "token" and tokenizer is None:
        raise ValueError("tokenizer must be provided when unit='token'")

    grouped: dict[str, dict[str, Any]] = {}
    per_sample_rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        strategy = infer_strategy_name(rec)
        text = extract_generated_text(rec)
        units = tokenize_units(text, unit=unit, tokenizer=tokenizer, lowercase=lowercase)

        if strategy not in grouped:
            grouped[strategy] = {
                "n_samples": 0,
                "n_empty": 0,
                "total_units": 0,
                "total_chars": 0,
                "distinct_sample_scores": {n: [] for n in d_ns},
                "distinct_union_ngrams": {n: set() for n in d_ns},
                "distinct_total_ngrams": {n: 0 for n in d_ns},
                "rep_sample_scores": {n: [] for n in r_ns},
            }

        bucket = grouped[strategy]
        bucket["n_samples"] += 1
        if not units:
            bucket["n_empty"] += 1
        bucket["total_units"] += len(units)
        bucket["total_chars"] += len(text)

        sample_row: dict[str, Any] = {
            "index": idx,
            "strategy": strategy,
            "n_units": len(units),
            "n_chars": len(text),
        }
        if isinstance(rec.get("prompt"), str):
            sample_row["prompt"] = rec["prompt"]

        for n in d_ns:
            ngrams = extract_ngrams(units, n)
            if ngrams:
                uniq = set(ngrams)
                d_val = len(uniq) / len(ngrams)
                bucket["distinct_sample_scores"][n].append(d_val)
                bucket["distinct_union_ngrams"][n].update(uniq)
                bucket["distinct_total_ngrams"][n] += len(ngrams)
            else:
                d_val = 0.0
            sample_row[f"distinct_{n}"] = d_val

        for n in r_ns:
            ngrams = extract_ngrams(units, n)
            if ngrams:
                r_val = 1.0 - (len(set(ngrams)) / len(ngrams))
                bucket["rep_sample_scores"][n].append(r_val)
            else:
                r_val = 0.0
            sample_row[f"rep_{n}"] = r_val

        if include_per_sample:
            per_sample_rows.append(sample_row)

    strategies_summary: list[dict[str, Any]] = []
    for strategy, bucket in grouped.items():
        n_samples = bucket["n_samples"]
        row: dict[str, Any] = {
            "strategy": strategy,
            "n_samples": n_samples,
            "n_empty": bucket["n_empty"],
            "avg_units": (bucket["total_units"] / n_samples) if n_samples else 0.0,
            "avg_chars": (bucket["total_chars"] / n_samples) if n_samples else 0.0,
        }
        for n in d_ns:
            scores_list = bucket["distinct_sample_scores"][n]
            total_ng = bucket["distinct_total_ngrams"][n]
            row[f"mean_distinct_{n}"] = (
                sum(scores_list) / len(scores_list) if scores_list else 0.0
            )
            row[f"corpus_distinct_{n}"] = (
                len(bucket["distinct_union_ngrams"][n]) / total_ng if total_ng else 0.0
            )
        for n in r_ns:
            rep_list = bucket["rep_sample_scores"][n]
            row[f"mean_rep_{n}"] = sum(rep_list) / len(rep_list) if rep_list else 0.0

        strategies_summary.append(row)

    report: dict[str, Any] = {
        "unit": unit,
        "lowercase": lowercase,
        "distinct_ns": d_ns,
        "rep_ns": r_ns,
        "n_total_samples": len(records),
        "strategies": strategies_summary,
    }
    if include_per_sample:
        report["per_sample"] = per_sample_rows
    return report


def format_sampling_markdown(report: Mapping[str, Any]) -> str:
    """Format an evaluation report dictionary into a GitHub-flavored Markdown table."""
    strategies = report.get("strategies", [])
    d_ns = [int(n) for n in report.get("distinct_ns", (1, 2, 3))]
    r_ns = [int(n) for n in report.get("rep_ns", (2, 3, 4))]

    if not strategies:
        return "No generation records found."

    headers = ["Strategy", "N", "Empty", "Avg Units", "Avg Chars"]
    headers.extend(f"Mean Dist-{n}" for n in d_ns)
    headers.extend(f"Corpus Dist-{n}" for n in d_ns)
    headers.extend(f"Mean Rep-{n}" for n in r_ns)

    alignments = ["---", "---:", "---:", "---:", "---:"]
    alignments.extend("---:" for _ in d_ns)
    alignments.extend("---:" for _ in d_ns)
    alignments.extend("---:" for _ in r_ns)

    lines = [
        f"_Evaluation unit: `{report.get('unit', 'word')}`, lowercase={report.get('lowercase', True)}, total samples={report.get('n_total_samples', 0)}_\n",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    for row in strategies:
        cells = [
            f"`{row['strategy']}`",
            str(row["n_samples"]),
            str(row["n_empty"]),
            f"{row['avg_units']:.1f}",
            f"{row['avg_chars']:.1f}",
        ]
        cells.extend(f"{row[f'mean_distinct_{n}']:.4f}" for n in d_ns)
        cells.extend(f"{row[f'corpus_distinct_{n}']:.4f}" for n in d_ns)
        cells.extend(f"{row[f'mean_rep_{n}']:.4f}" for n in r_ns)
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def write_sampling_csv(report: Mapping[str, Any], out_path: str | Path) -> Path:
    """Write strategy-level sampling metrics from `report` to a CSV file."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    d_ns = [int(n) for n in report.get("distinct_ns", (1, 2, 3))]
    r_ns = [int(n) for n in report.get("rep_ns", (2, 3, 4))]
    fieldnames = ["strategy", "n_samples", "n_empty", "avg_units", "avg_chars"]
    fieldnames.extend(f"mean_distinct_{n}" for n in d_ns)
    fieldnames.extend(f"corpus_distinct_{n}" for n in d_ns)
    fieldnames.extend(f"mean_rep_{n}" for n in r_ns)

    rows = report.get("strategies", [])
    with target.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return target
