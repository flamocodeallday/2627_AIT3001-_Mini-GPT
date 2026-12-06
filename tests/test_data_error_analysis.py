"""Unit tests for data-grounded error analysis (scripts/analyze_data_errors.py)."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.analyze_data_errors import (
    CATEGORY_ORDER,
    FREQ_TIER_ORDER,
    assign_frequency_tier,
    classify_token_category,
    compute_frequency_ranks,
    format_data_error_markdown,
    summarize_data_errors,
)


def test_classify_token_category_vietnamese_cases() -> None:
    eos_id = 256
    assert classify_token_category("<|endoftext|>", ".", eos_id, 10, eos_id) == "eos"
    assert classify_token_category("\ufffd", "t", 300, 11, eos_id) == "subword_cont"
    assert classify_token_category("\n\n", ".", 12, 10, eos_id) == "punct_ws"
    assert classify_token_category(",", " Nam", 13, 14, eos_id) == "punct_ws"
    assert classify_token_category(" 1945", " năm", 15, 16, eos_id) == "number"
    assert classify_token_category(" Việt", " ở", 17, 18, eos_id) == "proper_noun_mid"
    assert classify_token_category(" Năm", ".", 19, 10, eos_id) == "common_word"
    assert classify_token_category("Lịch", "\n\n", 20, 12, eos_id) == "common_word"
    assert classify_token_category("Việt", "<|endoftext|>", 21, eos_id, eos_id) == "common_word"
    assert classify_token_category("ste", " Ein", 22, 23, eos_id) == "subword_cont"
    assert classify_token_category(" học", " đang", 24, 25, eos_id) == "common_word"


def test_frequency_ranks_and_tiers() -> None:
    counts = np.array([10, 50, 50, 0], dtype=np.int64)
    ranks = compute_frequency_ranks(counts)
    assert ranks.tolist() == [3, 1, 2, 4]

    assert assign_frequency_tier(1) == "rank_1_500"
    assert assign_frequency_tier(500) == "rank_1_500"
    assert assign_frequency_tier(501) == "rank_501_2000"
    assert assign_frequency_tier(2000) == "rank_501_2000"
    assert assign_frequency_tier(2001) == "rank_2001_5000"
    assert assign_frequency_tier(5000) == "rank_2001_5000"
    assert assign_frequency_tier(5001) == "rank_gt_5000"


def test_summarize_data_errors_and_markdown() -> None:
    vocab_size = 5005
    eos_id = 256
    pieces = [f"tok{i}" for i in range(vocab_size)]

    # Assign meaningful pieces to IDs placed cleanly in each frequency tier:
    # ranks 1..500 -> IDs 0..499; 501..2000 -> IDs 500..1999; 2001..5000 -> IDs 2000..4999; >5000 -> 5000..5004
    pieces[0] = " ở"          # rank 1 (rank_1_500)
    pieces[1] = " Việt"       # proper_noun_mid (rank_1_500)
    pieces[2] = " năm"        # common_word (rank_1_500)
    pieces[510] = " 1945"     # number (rank_501_2000)
    pieces[4] = "."           # punct_ws (rank_1_500)
    pieces[5] = " Năm"        # common_word after '.' (rank_1_500)
    pieces[2010] = " Ein"     # proper_noun_mid after ' Năm' (rank_2001_5000)
    pieces[5002] = "ste"      # subword_cont after ' Ein' (rank_gt_5000)
    pieces[8] = "\n\n"        # punct_ws, filtered out of top_error_tokens (rank_1_500)
    pieces[eos_id] = "<|endoftext|>"  # eos, filtered out of top_error_tokens (rank_1_500)

    # Strictly decreasing counts: rank(tid) == tid + 1
    train_counts = np.arange(vocab_size, 0, -1, dtype=np.int64)

    x_chunks = np.array(
        [
            [0, 1, 2, 510, 4, 5],
            [2010, 5002, 4, 0, 2, 1],
        ],
        dtype=np.int64,
    )
    y_chunks = np.array(
        [
            [1, 2, 510, 4, 5, 2010],         # proper_noun_mid, common, number, punct, common, proper_noun_mid
            [5002, 8, eos_id, 1, 510, 2010], # subword_cont, punct_ws(\n\n), eos, proper_noun_mid, number, proper_noun_mid
        ],
        dtype=np.int64,
    )
    loss_matrix = np.array(
        [
            [3.0, 1.0, 2.0, 0.5, 1.5, 4.0],
            [6.0, 9.0, 8.5, 3.2, 2.4, 5.0],
        ],
        dtype=np.float64,
    )

    report = summarize_data_errors(
        x_chunks,
        y_chunks,
        loss_matrix,
        pieces,
        train_counts,
        eos_id,
        top_k_errors=4,
    )

    assert report["overall"]["num_tokens"] == 12
    assert report["overall"]["mean_nll"] == pytest.approx(float(loss_matrix.mean()), abs=1e-4)

    assert set(report["by_category"].keys()) == set(CATEGORY_ORDER)
    assert set(report["by_frequency_tier"].keys()) == set(FREQ_TIER_ORDER)

    assert report["by_category"]["proper_noun_mid"]["count"] == 4  # IDs: 1, 2010, 1, 2010
    assert report["by_category"]["proper_noun_mid"]["mean_nll"] == pytest.approx((3.0 + 4.0 + 3.2 + 5.0) / 4, abs=1e-4)
    assert report["by_category"]["subword_cont"]["count"] == 1
    assert report["by_category"]["subword_cont"]["mean_nll"] == pytest.approx(6.0, abs=1e-4)
    assert report["by_category"]["number"]["count"] == 2
    assert report["by_category"]["eos"]["count"] == 1

    # Verify all 4 frequency tiers
    assert report["by_frequency_tier"]["rank_501_2000"]["count"] == 2  # ID 510 x 2
    assert report["by_frequency_tier"]["rank_2001_5000"]["count"] == 2  # ID 2010 x 2
    assert report["by_frequency_tier"]["rank_gt_5000"]["count"] == 1  # ID 5002
    assert report["by_frequency_tier"]["rank_gt_5000"]["mean_nll"] == pytest.approx(6.0, abs=1e-4)

    # Top error tokens must exclude whitespace (9.0) and eos (8.5), so top 1 is ID 5002 ("ste", 6.0)
    top = report["top_error_tokens"]
    assert len(top) == 4
    assert top[0]["token_id"] == 5002
    assert top[0]["nll"] == pytest.approx(6.0, abs=1e-4)
    assert all(row["category"] != "eos" and row["piece"].strip() for row in top)

    report.update({"model_name": "gpt_test", "data_version": "v1_bpe8192", "split": "val"})
    md = format_data_error_markdown(report)
    assert "Proper noun (mid-sentence)" in md
    assert "Rank > 5,000" in md
    assert "`ste`" in md
