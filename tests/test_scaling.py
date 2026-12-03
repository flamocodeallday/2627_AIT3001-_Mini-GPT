"""Unit tests for nested data-scaling subset generation and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.data.bpe import CustomBPE
from src.data.clean import clean_and_dedup_stream
from src.data.pack import build_bins
from src.data.scaling import build_nested_scaling_subsets
from src.data.split import iter_jsonl_texts, split_by_document, write_splits_streaming
from src.data.tokenizer_base import compute_file_sha256


def _build_base_fixture_bpe(tmp_path: Path, vocab_size: int = 400) -> tuple[Path, Path, CustomBPE]:
    fixture_path = Path("fixtures/sample_vi_wiki.jsonl")
    cleaned = list(clean_and_dedup_stream(iter_jsonl_texts(fixture_path)))
    interim_dir = tmp_path / "interim"
    write_splits_streaming(cleaned, output_dir=interim_dir, ratios=(0.90, 0.05, 0.05), seed=42)
    splits = split_by_document(cleaned, ratios=(0.90, 0.05, 0.05), seed=42)

    bpe = CustomBPE()
    bpe.train(splits["train"], vocab_size=vocab_size)
    base_dir = tmp_path / f"v1_bpe{vocab_size}"
    build_bins(
        splits=splits,
        tokenizer=bpe,
        output_dir=base_dir,
        version=f"v1_bpe{vocab_size}",
        tokenizer_type="custom_regex_bpe",
        seed=42,
        workers=1,
    )
    return interim_dir, base_dir, bpe


def _decode_docs_from_bin(bin_path: Path, tokenizer: CustomBPE) -> list[str]:
    arr = np.memmap(bin_path, dtype="<u2", mode="r")
    eos_id = tokenizer.eos_id
    eos_pos = np.flatnonzero(arr == eos_id)
    starts = np.concatenate(([0], eos_pos + 1))
    ends = np.concatenate((eos_pos, [len(arr)]))
    return [tokenizer.decode(arr[int(s) : int(e)].tolist()) for s, e in zip(starts, ends)]


def test_build_nested_scaling_subsets_strict_nesting_and_equivalence(tmp_path: Path) -> None:
    interim_dir, base_dir, bpe = _build_base_fixture_bpe(tmp_path)
    base_train_bytes_before = (base_dir / "train.bin").read_bytes()
    base_meta_before = (base_dir / "meta.json").read_text(encoding="utf-8")

    out_with_interim = tmp_path / "out_interim"
    out_standalone = tmp_path / "out_standalone"

    metas_interim = build_nested_scaling_subsets(
        base_processed_dir=base_dir,
        output_parent_dir=out_with_interim,
        fractions=(0.10, 0.25, 0.50),
        seed=42,
        interim_dir=interim_dir,
        verify=True,
        flush_tokens=1024,
    )
    metas_standalone = build_nested_scaling_subsets(
        base_processed_dir=base_dir,
        output_parent_dir=out_standalone,
        fractions=(0.50, 0.10, 0.25),  # unsorted input should still sort ascending cleanly
        seed=42,
        interim_dir=None,
        verify=True,
        flush_tokens=1024,
    )

    assert metas_interim == metas_standalone
    assert [m["version"] for m in metas_interim] == [
        "v1_bpe400_frac0.10",
        "v1_bpe400_frac0.25",
        "v1_bpe400_frac0.50",
    ]

    # Base dataset must remain untouched
    assert (base_dir / "train.bin").read_bytes() == base_train_bytes_before
    assert (base_dir / "meta.json").read_text(encoding="utf-8") == base_meta_before

    # Standalone and interim builds must match byte-for-byte
    for m in metas_interim:
        ver = m["version"]
        for fname in ("train.bin", "val.bin", "test.bin", "tokenizer.json", "meta.json"):
            assert (out_with_interim / ver / fname).read_bytes() == (
                out_standalone / ver / fname
            ).read_bytes()

        # val.bin, test.bin, tokenizer.json must match base dataset verbatim
        for shared in ("val.bin", "test.bin", "tokenizer.json"):
            assert (out_with_interim / ver / shared).read_bytes() == (base_dir / shared).read_bytes()

        assert m["tokenizer_hash"] == compute_file_sha256(base_dir / "tokenizer.json")
        assert m["parent_version"] == "v1_bpe400"

    docs_10 = _decode_docs_from_bin(out_with_interim / "v1_bpe400_frac0.10" / "train.bin", bpe)
    docs_25 = _decode_docs_from_bin(out_with_interim / "v1_bpe400_frac0.25" / "train.bin", bpe)
    docs_50 = _decode_docs_from_bin(out_with_interim / "v1_bpe400_frac0.50" / "train.bin", bpe)
    docs_100 = _decode_docs_from_bin(base_dir / "train.bin", bpe)

    assert len(docs_10) < len(docs_25) < len(docs_50) < len(docs_100)
    assert docs_10 == docs_25[: len(docs_10)]
    assert docs_25 == docs_50[: len(docs_25)]
    assert set(docs_50).issubset(set(docs_100))

    # Verify n_chars matches exact decoded normalized doc lengths
    for m, docs in zip(metas_interim, (docs_10, docs_25, docs_50)):
        assert m["splits"]["train"]["n_docs"] == len(docs)
        assert m["splits"]["train"]["n_chars"] == sum(len(d) for d in docs)


def test_build_nested_scaling_subsets_guards_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import build_scaling_subsets

    interim_dir, base_dir, _ = _build_base_fixture_bpe(tmp_path, vocab_size=350)

    # Invalid fraction ranges
    with pytest.raises(ValueError, match="non-empty"):
        build_nested_scaling_subsets(base_dir, tmp_path / "bad1", fractions=())
    with pytest.raises(ValueError, match="strictly in"):
        build_nested_scaling_subsets(base_dir, tmp_path / "bad2", fractions=(0.0, 0.5))
    with pytest.raises(ValueError, match="strictly in"):
        build_nested_scaling_subsets(base_dir, tmp_path / "bad3", fractions=(0.25, 1.0))

    # CLI execution
    out_parent = tmp_path / "cli_subsets"
    monkeypatch.setattr(
        "sys.argv",
        [
            "scripts.build_scaling_subsets",
            "--config",
            "configs/data.yaml",
            "--base-dir",
            str(base_dir),
            "--interim-dir",
            str(interim_dir),
            "--output-parent",
            str(out_parent),
            "--fractions",
            "0.10",
            "0.25",
            "0.50",
            "--seed",
            "42",
        ],
    )
    build_scaling_subsets.main()

    for frac in ("0.10", "0.25", "0.50"):
        sub_dir = out_parent / f"v1_bpe350_frac{frac}"
        meta = json.loads((sub_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["train_fraction"] == float(frac)
        assert (sub_dir / "train.bin").is_file()
        assert (sub_dir / "val.bin").is_file()
        assert (sub_dir / "test.bin").is_file()
