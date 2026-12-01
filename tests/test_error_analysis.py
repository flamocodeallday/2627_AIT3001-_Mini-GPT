import math
import pytest
import numpy as np
import torch

from src.eval.ngram import NGramLM
from src.eval.lstm import LSTMLM, LSTMConfig
from tests.test_gpt_adapter import DummyGPT
from scripts.analyze_errors import (
    sample_eval_chunks,
    ngram_chunk_losses,
    neural_chunk_losses,
    compute_position_buckets,
    extract_diagnostic_examples,
    plot_position_loss_curve,
    export_error_analysis_md,
    run_error_analysis,
)


def test_error_analysis_pipeline_on_synthetic_cpu(tmp_path):
    rng = np.random.default_rng(42)
    vocab_size = 32
    ctx = 32
    tokens = rng.integers(0, vocab_size, size=300, dtype=np.uint16)

    x_chunks, y_chunks = sample_eval_chunks(tokens, ctx=ctx, max_chunks=4)
    assert x_chunks.shape == (4, ctx)
    assert y_chunks.shape == (4, ctx)

    ngram = NGramLM(order=4, vocab_size=vocab_size)
    ngram.fit(tokens)
    ng_losses = ngram_chunk_losses(ngram, x_chunks, y_chunks)
    assert ng_losses.shape == (4, ctx)
    assert np.all(ng_losses >= 0.0)

    lstm = LSTMLM(LSTMConfig(vocab_size=vocab_size, embed_dim=16, hidden_dim=16, num_layers=1), device="cpu")
    lstm_losses = neural_chunk_losses(lstm, x_chunks, y_chunks, vocab_size, torch.device("cpu"), batch_size=2, is_gpt=False)
    assert lstm_losses.shape == (4, ctx)

    gpt = DummyGPT(vocab_size=vocab_size, n_embd=16, block_size=ctx, uniform_logits=True)
    gpt_losses = neural_chunk_losses(gpt, x_chunks, y_chunks, vocab_size, torch.device("cpu"), batch_size=2, is_gpt=True)
    assert gpt_losses.shape == (4, ctx)
    assert math.isclose(float(gpt_losses.mean()), math.log(vocab_size), rel_tol=1e-5)

    losses_by_model = {"ngram_kn_n4": ng_losses, "lstm": lstm_losses, "gpt": gpt_losses}
    pos_analysis = {m: compute_position_buckets(mat, ctx=ctx) for m, mat in losses_by_model.items()}
    assert "1-4" in pos_analysis["gpt"]["buckets"]
    assert "17-32" in pos_analysis["gpt"]["buckets"]

    examples = extract_diagnostic_examples(losses_by_model, x_chunks, tokenizer=None, top_k=2)
    assert len(examples["gpt_vs_lstm_largest_gap"]) == 2
    assert len(examples["hardest_for_gpt"]) == 2

    out_png = str(tmp_path / "pos.png")
    out_md = str(tmp_path / "err.md")
    plot_position_loss_curve(losses_by_model, out_png, ctx=ctx)
    export_error_analysis_md(
        {
            "data_version": "v1_synthetic",
            "split": "val",
            "ctx": ctx,
            "num_chunks": 4,
            "hardware": "cpu",
            "git_commit": "abc1234",
            "git_dirty": False,
            "position_analysis": pos_analysis,
            "token_category_analysis": {},
            "diagnostic_examples": examples,
            "generation_samples": [],
        },
        out_md,
    )
    assert (tmp_path / "pos.png").exists()
    assert (tmp_path / "err.md").exists()


def test_analyze_errors_forbids_test_split():
    class DummyArgs:
        split = "test"

    with pytest.raises(ValueError, match="đóng băng"):
        run_error_analysis(DummyArgs())
