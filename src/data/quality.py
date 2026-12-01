"""Dataset verification, exact/near-duplicate leakage auditing, and split quality tables."""

from __future__ import annotations

import hashlib
import json
import random
import zlib
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from src.data.pack import load_tokenizer
from src.data.split import SPLIT_NAMES
from src.data.tokenizer_base import BaseTokenizer, compute_file_sha256
from src.data.vocab_eval import analyze_token_usage

_MERSENNE_PRIME = 2_147_483_647  # 2**31 - 1


def verify_processed_dataset(
    dataset_dir: str | Path,
    expected_tokenizer_hash: str | None = None,
    check_eos: bool = True,
) -> dict[str, Any]:
    """Verify binary dataset integrity, SHA-256 hash, vocab bounds, and EOS placement."""
    root = Path(dataset_dir)
    required_files = ("meta.json", "tokenizer.json", "train.bin", "val.bin", "test.bin")
    for fname in required_files:
        fpath = root / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required dataset file: {fpath}")

    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    actual_hash = compute_file_sha256(root / "tokenizer.json")
    declared_hash = str(meta["tokenizer_hash"])
    if actual_hash != declared_hash:
        raise ValueError(
            f"tokenizer.json SHA-256 ({actual_hash}) does not match meta.json ({declared_hash})"
        )
    if expected_tokenizer_hash is not None and actual_hash != expected_tokenizer_hash:
        raise ValueError(
            f"tokenizer.json SHA-256 ({actual_hash}) does not match expected ({expected_tokenizer_hash})"
        )

    vocab_size = int(meta["vocab_size"])
    eos_id = int(meta["eos_id"])
    tokenizer = load_tokenizer(root / "tokenizer.json")
    if int(tokenizer.vocab_size) != vocab_size:
        raise ValueError(f"Tokenizer vocab_size={tokenizer.vocab_size} != meta vocab_size={vocab_size}")
    if int(tokenizer.eos_id) != eos_id:
        raise ValueError(f"Tokenizer eos_id={tokenizer.eos_id} != meta eos_id={eos_id}")

    split_reports: dict[str, dict[str, Any]] = {}
    splits_meta = meta.get("splits", {})
    for split_name in SPLIT_NAMES:
        if split_name not in splits_meta:
            raise KeyError(f"Missing split '{split_name}' in meta.json")

        s_meta = splits_meta[split_name]
        n_docs = int(s_meta["n_docs"])
        n_tokens = int(s_meta["n_tokens"])
        n_chars = int(s_meta["n_chars"])

        bin_path = root / f"{split_name}.bin"
        byte_size = bin_path.stat().st_size
        if byte_size % 2 != 0:
            raise ValueError(f"{bin_path} byte size ({byte_size}) is not a multiple of 2 (uint16)")
        actual_tokens = byte_size // 2
        if actual_tokens != n_tokens:
            raise ValueError(f"{split_name}.bin has {actual_tokens} tokens != meta.json {n_tokens}")

        eos_count = 0
        if byte_size > 0:
            arr = np.memmap(bin_path, dtype="<u2", mode="r")
            max_id = int(arr.max())
            if max_id >= vocab_size:
                raise ValueError(f"{split_name}.bin contains token ID {max_id} >= vocab_size={vocab_size}")
            eos_count = int(np.sum(arr == eos_id))
            if check_eos:
                expected_eos = max(0, n_docs - 1)
                if eos_count != expected_eos:
                    raise ValueError(
                        f"{split_name}.bin eos_id count ({eos_count}) != expected ({expected_eos})"
                    )

        split_reports[split_name] = {
            "n_docs": n_docs,
            "n_tokens": n_tokens,
            "n_chars": n_chars,
            "eos_count": eos_count,
            "chars_per_token": round(n_chars / n_tokens, 4) if n_tokens > 0 else 0.0,
            "bin_size_mb": round(byte_size / (1024 * 1024), 4),
        }

    return {
        "ok": True,
        "dataset_dir": str(root),
        "version": str(meta["version"]),
        "tokenizer_type": str(meta["tokenizer_type"]),
        "vocab_size": vocab_size,
        "eos_id": eos_id,
        "tokenizer_hash": actual_hash,
        "splits": split_reports,
    }


def check_exact_leakage(
    train_docs: Iterable[str],
    val_docs: Iterable[str],
    test_docs: Iterable[str],
) -> dict[str, Any]:
    """Check exact SHA-256 document overlaps between train, val, and test without loading train into RAM."""
    val_hashes: set[bytes] = set()
    val_n_docs = 0
    for doc in val_docs:
        val_hashes.add(hashlib.sha256(doc.encode("utf-8")).digest())
        val_n_docs += 1

    test_hashes: set[bytes] = set()
    test_n_docs = 0
    val_test_overlap = 0
    for doc in test_docs:
        digest = hashlib.sha256(doc.encode("utf-8")).digest()
        test_hashes.add(digest)
        test_n_docs += 1
        if digest in val_hashes:
            val_test_overlap += 1

    train_n_docs = 0
    train_val_overlap = 0
    train_test_overlap = 0
    for doc in train_docs:
        digest = hashlib.sha256(doc.encode("utf-8")).digest()
        train_n_docs += 1
        if digest in val_hashes:
            train_val_overlap += 1
        if digest in test_hashes:
            train_test_overlap += 1

    return {
        "train_n_docs": train_n_docs,
        "val_n_docs": val_n_docs,
        "test_n_docs": test_n_docs,
        "train_val_exact_overlap": train_val_overlap,
        "train_test_exact_overlap": train_test_overlap,
        "val_test_exact_overlap": val_test_overlap,
        "exact_leakage_free": (
            train_val_overlap == 0 and train_test_overlap == 0 and val_test_overlap == 0
        ),
    }


def _reservoir_sample(docs: Iterable[str], k: int, rng: random.Random) -> tuple[list[str], int]:
    """Uniformly sample up to `k` documents from a stream in O(k) memory."""
    if k <= 0:
        total = sum(1 for _ in docs)
        return [], total

    reservoir: list[str] = []
    total = 0
    for idx, doc in enumerate(docs):
        total += 1
        if idx < k:
            reservoir.append(doc)
        else:
            j = rng.randint(0, idx)
            if j < k:
                reservoir[j] = doc
    return reservoir, total


def _word_shingle_hashes(text: str, shingle_size: int) -> set[int]:
    """Convert normalized document into 32-bit CRC32 hashes of lowercased word n-grams."""
    words = text.lower().split()
    if not words:
        return set()
    if len(words) < shingle_size:
        return {zlib.crc32(" ".join(words).encode("utf-8")) & 0xFFFFFFFF}
    return {
        zlib.crc32(" ".join(words[i : i + shingle_size]).encode("utf-8")) & 0xFFFFFFFF
        for i in range(len(words) - shingle_size + 1)
    }


def _minhash_signature(
    shingles: set[int],
    coeffs_a: np.ndarray,
    coeffs_b: np.ndarray,
) -> np.ndarray | None:
    if not shingles:
        return None
    h_arr = np.fromiter(shingles, dtype=np.uint64, count=len(shingles))
    # (2**32 - 1) * (2**31 - 1) < 2**63, so uint64 arithmetic never overflows.
    hashed = (h_arr[:, None] * coeffs_a[None, :] + coeffs_b[None, :]) % _MERSENNE_PRIME
    return hashed.min(axis=0)


def check_near_duplicate_sample(
    train_docs: Iterable[str],
    eval_docs: Iterable[str],
    eval_name: str = "val",
    sample_train: int = 20_000,
    sample_eval: int = 500,
    shingle_size: int = 5,
    num_perm: int = 64,
    bands: int = 16,
    jaccard_threshold: float = 0.80,
    seed: int = 42,
    max_examples: int = 5,
) -> dict[str, Any]:
    """Audit sampled train vs eval documents for near-duplicates via MinHash LSH + exact Jaccard."""
    if num_perm <= 0 or bands <= 0 or num_perm % bands != 0:
        raise ValueError(f"num_perm ({num_perm}) must be positive and divisible by bands ({bands})")

    rng = random.Random(seed)
    eval_sample, total_eval_seen = _reservoir_sample(eval_docs, sample_eval, rng)
    train_sample, total_train_seen = _reservoir_sample(train_docs, sample_train, rng)

    if not eval_sample or not train_sample:
        return {
            "eval_name": eval_name,
            "train_total_docs": total_train_seen,
            "eval_total_docs": total_eval_seen,
            "train_sampled": len(train_sample),
            "eval_sampled": len(eval_sample),
            "shingle_size": shingle_size,
            "jaccard_threshold": jaccard_threshold,
            "near_dup_eval_docs": 0,
            "near_dup_pairs": 0,
            "max_jaccard_observed": 0.0,
            "examples": [],
        }

    np_rng = np.random.default_rng(seed)
    coeffs_a = np_rng.integers(1, _MERSENNE_PRIME, size=num_perm, dtype=np.uint64)
    coeffs_b = np_rng.integers(0, _MERSENNE_PRIME, size=num_perm, dtype=np.uint64)
    rows_per_band = num_perm // bands

    eval_shingles: list[set[int]] = []
    lsh_buckets: list[dict[tuple[int, ...], list[int]]] = [defaultdict(list) for _ in range(bands)]
    for eval_idx, doc in enumerate(eval_sample):
        shingles = _word_shingle_hashes(doc, shingle_size=shingle_size)
        eval_shingles.append(shingles)
        sig = _minhash_signature(shingles, coeffs_a, coeffs_b)
        if sig is None:
            continue
        for b_idx in range(bands):
            start = b_idx * rows_per_band
            band_key = tuple(sig[start : start + rows_per_band].tolist())
            lsh_buckets[b_idx][band_key].append(eval_idx)

    matched_eval_indices: set[int] = set()
    near_dup_pairs = 0
    max_jaccard = 0.0
    examples: list[dict[str, Any]] = []

    for train_doc in train_sample:
        t_shingles = _word_shingle_hashes(train_doc, shingle_size=shingle_size)
        t_sig = _minhash_signature(t_shingles, coeffs_a, coeffs_b)
        if t_sig is None:
            continue

        candidates: set[int] = set()
        for b_idx in range(bands):
            start = b_idx * rows_per_band
            band_key = tuple(t_sig[start : start + rows_per_band].tolist())
            hits = lsh_buckets[b_idx].get(band_key)
            if hits:
                candidates.update(hits)

        for eval_idx in candidates:
            e_shingles = eval_shingles[eval_idx]
            union_len = len(t_shingles | e_shingles)
            if union_len == 0:
                continue
            jaccard = len(t_shingles & e_shingles) / union_len
            if jaccard > max_jaccard:
                max_jaccard = jaccard
            if jaccard >= jaccard_threshold:
                near_dup_pairs += 1
                matched_eval_indices.add(eval_idx)
                if len(examples) < max_examples:
                    examples.append(
                        {
                            "jaccard": round(jaccard, 4),
                            "eval_preview": eval_sample[eval_idx][:140].replace("\n", " "),
                            "train_preview": train_doc[:140].replace("\n", " "),
                        }
                    )

    return {
        "eval_name": eval_name,
        "train_total_docs": total_train_seen,
        "eval_total_docs": total_eval_seen,
        "train_sampled": len(train_sample),
        "eval_sampled": len(eval_sample),
        "shingle_size": shingle_size,
        "jaccard_threshold": jaccard_threshold,
        "near_dup_eval_docs": len(matched_eval_indices),
        "near_dup_pairs": near_dup_pairs,
        "max_jaccard_observed": round(max_jaccard, 4),
        "examples": examples,
    }


def compute_split_quality_table(
    processed_dir: str | Path,
    tokenizer: BaseTokenizer | None = None,
) -> list[dict[str, Any]]:
    """Summarize chars/token and dead-token statistics for train, val, and test splits."""
    root = Path(processed_dir)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    vocab_size = int(meta["vocab_size"])

    if tokenizer is None:
        tok_path = root / "tokenizer.json"
        if tok_path.is_file():
            tokenizer = load_tokenizer(tok_path)

    rows: list[dict[str, Any]] = []
    for split_name in SPLIT_NAMES:
        s_meta = meta["splits"][split_name]
        n_docs = int(s_meta["n_docs"])
        n_chars = int(s_meta["n_chars"])
        n_tokens = int(s_meta["n_tokens"])
        usage = analyze_token_usage(
            root / f"{split_name}.bin",
            vocab_size=vocab_size,
            tokenizer=tokenizer,
            top_k=5,
        )
        rows.append(
            {
                "split": split_name,
                "n_docs": n_docs,
                "n_chars": n_chars,
                "n_tokens": n_tokens,
                "chars_per_token": round(n_chars / n_tokens, 4) if n_tokens > 0 else 0.0,
                "dead_token_count": usage["dead_token_count"],
                "dead_token_ratio": usage["dead_token_ratio"],
                "learned_dead_token_count": usage["learned_dead_token_count"],
            }
        )
    return rows
