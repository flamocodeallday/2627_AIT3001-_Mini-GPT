"""Unit tests for dataset verification, download CLI, exact/near leakage, and split quality."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from src.data.bpe import CustomBPE
from src.data.clean import clean_and_dedup_stream
from src.data.pack import ByteTokenizer, build_bins
from src.data.quality import (
    check_exact_leakage,
    check_near_duplicate_sample,
    compute_split_quality_table,
    verify_processed_dataset,
)
from src.data.split import iter_jsonl_texts, split_by_document, write_splits_streaming
from src.data.tokenizer_base import compute_file_sha256


def _prepare_fixture_bpe_dataset(tmp_path: Path, vocab_size: int = 400) -> tuple[Path, Path, dict[str, list[str]]]:
    fixture_path = Path("fixtures/sample_vi_wiki.jsonl")
    cleaned = list(clean_and_dedup_stream(iter_jsonl_texts(fixture_path)))
    interim_dir = tmp_path / "interim"
    write_splits_streaming(cleaned, output_dir=interim_dir, ratios=(0.90, 0.05, 0.05), seed=42)
    splits = split_by_document(cleaned, ratios=(0.90, 0.05, 0.05), seed=42)

    bpe = CustomBPE()
    bpe.train(splits["train"], vocab_size=vocab_size)
    processed_dir = tmp_path / f"v1_bpe{vocab_size}"
    build_bins(
        splits=splits,
        tokenizer=bpe,
        output_dir=processed_dir,
        version=f"v1_bpe{vocab_size}",
        tokenizer_type="custom_regex_bpe",
        seed=42,
        workers=1,
    )
    return interim_dir, processed_dir, splits


def test_verify_processed_dataset_valid_and_failure_modes(tmp_path: Path) -> None:
    _, processed_dir, _ = _prepare_fixture_bpe_dataset(tmp_path)
    tok_hash = compute_file_sha256(processed_dir / "tokenizer.json")

    report = verify_processed_dataset(processed_dir, expected_tokenizer_hash=tok_hash)
    assert report["ok"] is True
    assert report["vocab_size"] == 400
    assert report["tokenizer_hash"] == tok_hash
    for split_name in ("train", "val", "test"):
        assert report["splits"][split_name]["chars_per_token"] > 0

    # Expected hash mismatch
    with pytest.raises(ValueError, match="does not match expected"):
        verify_processed_dataset(processed_dir, expected_tokenizer_hash="0" * 64)

    # Corrupt meta.json hash
    meta_path = processed_dir / "meta.json"
    orig_meta = meta_path.read_text(encoding="utf-8")
    bad_meta = json.loads(orig_meta)
    bad_meta["tokenizer_hash"] = "f" * 64
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match meta.json"):
        verify_processed_dataset(processed_dir)
    meta_path.write_text(orig_meta, encoding="utf-8")

    # Broken eos count in val.bin
    val_path = processed_dir / "val.bin"
    orig_val = val_path.read_bytes()
    arr = np.frombuffer(orig_val, dtype="<u2").copy()
    arr[0] = 256  # inject extra eos_id while keeping length unchanged
    val_path.write_bytes(arr.tobytes())
    with pytest.raises(ValueError, match="eos_id count"):
        verify_processed_dataset(processed_dir, check_eos=True)
    # Passes if check_eos=False
    assert verify_processed_dataset(processed_dir, check_eos=False)["ok"] is True

    # Out-of-range token ID
    arr[0] = 999
    val_path.write_bytes(arr.tobytes())
    with pytest.raises(ValueError, match=">= vocab_size"):
        verify_processed_dataset(processed_dir, check_eos=False)

    # Truncated .bin (length mismatch / odd bytes)
    val_path.write_bytes(orig_val[:-1])
    with pytest.raises(ValueError, match="not a multiple of 2"):
        verify_processed_dataset(processed_dir)
    val_path.write_bytes(orig_val[:-2])
    with pytest.raises(ValueError, match="!= meta.json"):
        verify_processed_dataset(processed_dir)
    val_path.write_bytes(orig_val)

    # Missing required file
    val_path.unlink()
    with pytest.raises(FileNotFoundError, match="val.bin"):
        verify_processed_dataset(processed_dir)


def test_download_data_cli_verify_only_and_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    from scripts import download_data

    fixture_path = Path("fixtures/sample_vi_wiki.jsonl")
    cleaned = list(clean_and_dedup_stream(iter_jsonl_texts(fixture_path)))
    splits = split_by_document(cleaned, ratios=(0.90, 0.05, 0.05), seed=42)

    src_v0 = tmp_path / "source_v0"
    tok = ByteTokenizer()
    build_bins(
        splits=splits,
        tokenizer=tok,
        output_dir=src_v0,
        version="v0_byte",
        tokenizer_type="byte_level",
        seed=42,
        workers=1,
    )

    # 1) --verify-only on v0_byte
    monkeypatch.setattr(
        "sys.argv",
        [
            "scripts.download_data",
            "--config",
            "configs/data.yaml",
            "--version",
            "v0_byte",
            "--output-dir",
            str(src_v0),
            "--verify-only",
        ],
    )
    download_data.main()

    # 2) Mocked download_drive_folder for v1_bpe8192 (fails expected hash check if mismatched)
    _, src_bpe, _ = _prepare_fixture_bpe_dataset(tmp_path, vocab_size=350)
    dst_dir = tmp_path / "downloaded_bpe"
    captured_urls: list[str] = []

    def _fake_download(url: str, output_dir: Path) -> None:
        captured_urls.append(url)
        shutil.copytree(src_bpe, output_dir, dirs_exist_ok=True)

    monkeypatch.setattr(download_data, "download_drive_folder", _fake_download)
    monkeypatch.setattr(
        "sys.argv",
        [
            "scripts.download_data",
            "--config",
            "configs/data.yaml",
            "--version",
            "v1_bpe8192",
            "--output-dir",
            str(dst_dir),
        ],
    )
    # Because src_bpe has vocab_size=350 (different hash from configs/data.yaml's v1_bpe8192 hash),
    # verification MUST catch the hash mismatch automatically after download.
    with pytest.raises(ValueError, match="does not match expected"):
        download_data.main()
    assert len(captured_urls) == 1
    assert "1uR8okWCh4y1EnIcqfWxdLkEtsV6sTXgm" in captured_urls[0]

    # When downloading with an unpinned custom version/url, verify passes against meta.json
    dst_custom = tmp_path / "downloaded_custom"
    monkeypatch.setattr(
        "sys.argv",
        [
            "scripts.download_data",
            "--config",
            "configs/data.yaml",
            "--version",
            "v1_custom_test",
            "--url",
            "https://drive.google.com/drive/folders/fake",
            "--output-dir",
            str(dst_custom),
        ],
    )
    download_data.main()
    assert (dst_custom / "meta.json").is_file()


def test_exact_leakage_and_near_duplicate_detection(tmp_path: Path) -> None:
    fixture_path = Path("fixtures/sample_vi_wiki.jsonl")
    cleaned = list(clean_and_dedup_stream(iter_jsonl_texts(fixture_path)))
    splits = split_by_document(cleaned, ratios=(0.90, 0.05, 0.05), seed=42)

    clean_exact = check_exact_leakage(splits["train"], splits["val"], splits["test"])
    assert clean_exact["exact_leakage_free"] is True
    assert clean_exact["train_val_exact_overlap"] == 0
    assert clean_exact["train_test_exact_overlap"] == 0

    # Inject 1 exact duplicate from train into val
    leaked_val = list(splits["val"]) + [splits["train"][0]]
    bad_exact = check_exact_leakage(splits["train"], leaked_val, splits["test"])
    assert bad_exact["exact_leakage_free"] is False
    assert bad_exact["train_val_exact_overlap"] == 1

    # Near-duplicate detection via MinHash LSH + exact Jaccard
    base_words = [f"từ_{i}" for i in range(60)]
    train_doc = " ".join(base_words)
    # Modify only the last 2 words -> high 5-shingle Jaccard (> 0.85)
    near_eval_doc = " ".join(base_words[:-2] + ["khác_1", "khác_2"])
    distinct_doc = " ".join([f"hoàn_toàn_khác_{i}" for i in range(60)])

    near_found = check_near_duplicate_sample(
        train_docs=[distinct_doc, train_doc],
        eval_docs=[near_eval_doc],
        eval_name="val",
        sample_train=100,
        sample_eval=100,
        jaccard_threshold=0.80,
        seed=42,
    )
    assert near_found["near_dup_eval_docs"] == 1
    assert near_found["near_dup_pairs"] == 1
    assert near_found["max_jaccard_observed"] >= 0.80
    assert len(near_found["examples"]) == 1

    no_near = check_near_duplicate_sample(
        train_docs=[train_doc],
        eval_docs=[distinct_doc],
        eval_name="test",
        sample_train=100,
        sample_eval=100,
        jaccard_threshold=0.80,
        seed=42,
    )
    assert no_near["near_dup_eval_docs"] == 0
    assert no_near["near_dup_pairs"] == 0


def test_compute_split_quality_table_and_check_quality_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import check_quality

    interim_dir, processed_dir, _ = _prepare_fixture_bpe_dataset(tmp_path, vocab_size=400)
    rows = compute_split_quality_table(processed_dir)
    assert [r["split"] for r in rows] == ["train", "val", "test"]
    for row in rows:
        assert row["n_docs"] > 0
        assert row["n_tokens"] > 0
        assert row["chars_per_token"] == round(row["n_chars"] / row["n_tokens"], 4)
        assert 0 <= row["dead_token_count"] < 400

    out_json = tmp_path / "quality_report.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "scripts.check_quality",
            "--config",
            "configs/data.yaml",
            "--version",
            "v1_custom",
            "--interim-dir",
            str(interim_dir),
            "--processed-dir",
            str(processed_dir),
            "--out-json",
            str(out_json),
        ],
    )
    check_quality.main()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["verification"]["ok"] is True
    assert saved["exact_leakage"]["exact_leakage_free"] is True
    assert len(saved["split_quality_table"]) == 3
