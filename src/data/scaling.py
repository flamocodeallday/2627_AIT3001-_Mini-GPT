"""Build nested, reproducible data-scaling subsets directly from a packed binary dataset."""

from __future__ import annotations

import json
import random
import shutil
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.data.pack import load_tokenizer
from src.data.quality import verify_processed_dataset
from src.data.split import iter_jsonl_texts, resolve_split_files
from src.data.tokenizer_base import BaseTokenizer

DEFAULT_SCALING_FRACTIONS: tuple[float, ...] = (0.10, 0.25, 0.50)


def _extract_doc_token_spans(
    bin_path: Path,
    eos_id: int,
    expected_n_docs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return inclusive-start and exclusive-end token indices for each document in `bin_path`."""
    if expected_n_docs < 0:
        raise ValueError(f"expected_n_docs must be non-negative, got {expected_n_docs}")
    if expected_n_docs == 0:
        if bin_path.stat().st_size != 0:
            raise ValueError(f"{bin_path} is non-empty despite expected_n_docs=0")
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    if bin_path.stat().st_size == 0:
        raise ValueError(f"{bin_path} is empty despite expected_n_docs={expected_n_docs}")

    arr = np.memmap(bin_path, dtype="<u2", mode="r")
    eos_pos = np.flatnonzero(arr == eos_id)
    if len(eos_pos) != expected_n_docs - 1:
        raise ValueError(
            f"{bin_path} has {len(eos_pos)} eos_id tokens, expected {expected_n_docs - 1}"
        )

    starts = np.concatenate((np.array([0], dtype=np.int64), eos_pos.astype(np.int64) + 1))
    ends = np.concatenate((eos_pos.astype(np.int64), np.array([len(arr)], dtype=np.int64)))
    return starts, ends


def _collect_doc_char_lengths(
    base_train_bin: Path,
    starts: np.ndarray,
    ends: np.ndarray,
    expected_total_chars: int,
    tokenizer: BaseTokenizer,
    interim_dir: str | Path | None = None,
) -> list[int]:
    """Collect per-document character lengths matching the frozen base `train` split."""
    if interim_dir is not None:
        split_files = resolve_split_files(interim_dir)
        doc_char_lens = [len(doc) for doc in iter_jsonl_texts(split_files["train"])]
    else:
        arr = np.memmap(base_train_bin, dtype="<u2", mode="r")
        doc_char_lens = [
            len(tokenizer.decode(arr[int(s) : int(e)].tolist()))
            for s, e in zip(starts, ends)
        ]

    if len(doc_char_lens) != len(starts):
        raise ValueError(
            f"Document count mismatch: char_lens={len(doc_char_lens)} vs spans={len(starts)}"
        )
    total_chars = sum(doc_char_lens)
    if total_chars != expected_total_chars:
        raise ValueError(
            f"Total chars mismatch: collected={total_chars} vs meta.json={expected_total_chars}"
        )
    return doc_char_lens


def _write_subset_train_bin(
    base_arr: np.memmap,
    starts: np.ndarray,
    ends: np.ndarray,
    doc_char_lens: Sequence[int],
    selected_indices: Sequence[int],
    out_bin_path: Path,
    eos_id: int,
    flush_tokens: int = 1_000_000,
) -> dict[str, int]:
    """Write selected document token spans verbatim into `out_bin_path` with `eos_id` separators."""
    eos_bytes = struct.pack("<H", int(eos_id))
    flush_bytes = max(2, int(flush_tokens) * 2)
    buf = bytearray()

    n_docs = len(selected_indices)
    n_tokens = 0
    n_chars = 0

    out_bin_path.parent.mkdir(parents=True, exist_ok=True)
    with out_bin_path.open("wb") as f:
        for pos, doc_idx in enumerate(selected_indices):
            if pos > 0:
                buf.extend(eos_bytes)
                n_tokens += 1

            s = int(starts[doc_idx])
            e = int(ends[doc_idx])
            if e > s:
                buf.extend(base_arr[s:e].tobytes())
                n_tokens += e - s

            n_chars += int(doc_char_lens[doc_idx])

            if len(buf) >= flush_bytes:
                f.write(buf)
                buf.clear()

        if buf:
            f.write(buf)
            buf.clear()

    return {"n_docs": n_docs, "n_tokens": n_tokens, "n_chars": n_chars}


def build_nested_scaling_subsets(
    base_processed_dir: str | Path,
    output_parent_dir: str | Path,
    fractions: Sequence[float] = DEFAULT_SCALING_FRACTIONS,
    seed: int = 42,
    interim_dir: str | Path | None = None,
    verify: bool = True,
    flush_tokens: int = 1_000_000,
) -> list[dict[str, Any]]:
    """Create nested, shuffled document-level scaling subsets sharing val/test/tokenizer.

    Args:
        base_processed_dir: Frozen 100% dataset directory (e.g. `data/processed/v1_bpe8192`).
        output_parent_dir: Parent directory where `<base_version>_frac<XX>` folders are created.
        fractions: Strictly between 0.0 and 1.0 (e.g. `(0.10, 0.25, 0.50)`).
        seed: Seed used once to permute train documents before taking nested prefixes.
        interim_dir: Optional directory with cleaned JSONL(.zst) splits for fast char counting.
        verify: If True, run `verify_processed_dataset` on every created subset.
        flush_tokens: Token buffer threshold before flushing bytes to disk.

    Returns:
        List of `meta.json` dictionaries for each created subset (sorted by fraction).
    """
    if not fractions:
        raise ValueError("fractions must be non-empty")

    sorted_fracs = sorted(float(f) for f in fractions)
    for frac in sorted_fracs:
        if not (0.0 < frac < 1.0):
            raise ValueError(f"Each fraction must be strictly in (0.0, 1.0), got {frac}")

    base_dir = Path(base_processed_dir)
    parent_dir = Path(output_parent_dir)
    base_meta = json.loads((base_dir / "meta.json").read_text(encoding="utf-8"))
    tokenizer = load_tokenizer(base_dir / "tokenizer.json")

    train_meta = base_meta["splits"]["train"]
    n_docs = int(train_meta["n_docs"])
    expected_total_chars = int(train_meta["n_chars"])
    eos_id = int(base_meta["eos_id"])

    if n_docs < 2:
        raise ValueError(f"Base train split needs >= 2 docs to create subsets, got {n_docs}")

    counts: list[int] = []
    prev_k = 0
    for frac in sorted_fracs:
        k = max(1, min(n_docs - 1, int(round(frac * n_docs))))
        if k <= prev_k:
            raise ValueError(
                f"Fractions {sorted_fracs} produce non-distinct doc counts at frac={frac} (k={k}, prev={prev_k})"
            )
        counts.append(k)
        prev_k = k

    base_train_bin = base_dir / "train.bin"
    starts, ends = _extract_doc_token_spans(base_train_bin, eos_id=eos_id, expected_n_docs=n_docs)
    doc_char_lens = _collect_doc_char_lengths(
        base_train_bin=base_train_bin,
        starts=starts,
        ends=ends,
        expected_total_chars=expected_total_chars,
        tokenizer=tokenizer,
        interim_dir=interim_dir,
    )

    perm = list(range(n_docs))
    random.Random(int(seed)).shuffle(perm)

    base_arr = np.memmap(base_train_bin, dtype="<u2", mode="r")
    created_metas: list[dict[str, Any]] = []

    for frac, k in zip(sorted_fracs, counts):
        version = f"{base_meta['version']}_frac{frac:.2f}"
        out_dir = parent_dir / version
        if out_dir.resolve() == base_dir.resolve():
            raise ValueError(f"Refusing to overwrite base dataset directory: {out_dir}")

        out_dir.mkdir(parents=True, exist_ok=True)
        train_stats = _write_subset_train_bin(
            base_arr=base_arr,
            starts=starts,
            ends=ends,
            doc_char_lens=doc_char_lens,
            selected_indices=perm[:k],
            out_bin_path=out_dir / "train.bin",
            eos_id=eos_id,
            flush_tokens=flush_tokens,
        )

        for fname in ("val.bin", "test.bin", "tokenizer.json"):
            shutil.copy2(base_dir / fname, out_dir / fname)

        subset_meta: dict[str, Any] = {
            "version": version,
            "tokenizer_type": str(base_meta["tokenizer_type"]),
            "vocab_size": int(base_meta["vocab_size"]),
            "eos_id": eos_id,
            "seed": int(base_meta["seed"]),
            "tokenizer_hash": str(base_meta["tokenizer_hash"]),
            "parent_version": str(base_meta["version"]),
            "train_fraction": round(frac, 4),
            "subset_seed": int(seed),
            "splits": {
                "train": train_stats,
                "val": dict(base_meta["splits"]["val"]),
                "test": dict(base_meta["splits"]["test"]),
            },
        }
        meta_path = out_dir / "meta.json"
        meta_path.write_text(json.dumps(subset_meta, ensure_ascii=False, indent=2), encoding="utf-8")

        if verify:
            verify_processed_dataset(
                out_dir,
                expected_tokenizer_hash=str(base_meta["tokenizer_hash"]),
            )

        created_metas.append(subset_meta)

    return created_metas
