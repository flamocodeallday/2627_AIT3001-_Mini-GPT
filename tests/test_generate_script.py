"""Tests for scripts/generate.py on a tiny random model with the byte-level tokenizer (no real data needed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.generate import main
from src.data.pack import ByteTokenizer
from src.data.tokenizer_base import compute_file_sha256
from src.model.config import GPTConfig
from src.model.gpt import GPT
from src.train.checkpoint import save_checkpoint


def _setup(tmp_path: Path, **arch) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    ByteTokenizer().save(data_dir / "tokenizer.json")
    tok_hash = compute_file_sha256(data_dir / "tokenizer.json")
    meta = {"version": "test_byte", "tokenizer_type": "byte_level", "vocab_size": 257, "eos_id": 256,
            "tokenizer_hash": tok_hash}
    (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=257, block_size=16, n_layer=1, n_head=2, n_embd=16, **arch))
    ckpt = save_checkpoint(tmp_path / "ck" / "last.pt", model=model,
                           tokenizer_meta={k: meta[k] for k in ("version", "tokenizer_type", "vocab_size", "eos_id", "tokenizer_hash")},
                           step=7, val_loss=None)
    return ckpt, data_dir


@pytest.mark.parametrize("arch", [{}, {"pos_type": "rope", "norm_type": "rmsnorm", "mlp_type": "swiglu"}])
def test_generate_script_writes_jsonl(tmp_path: Path, arch: dict) -> None:
    ckpt, data_dir = _setup(tmp_path, **arch)
    out = tmp_path / "samples.jsonl"
    recs = main(["--ckpt", str(ckpt), "--data_dir", str(data_dir), "--prompt", "Xin chào", "--prompt", "Hà Nội",
                 "--max_new_tokens", "25", "--num_samples", "2", "--device", "cpu", "--no_stop_at_eos",
                 "--out", str(out), "--quiet"])
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(recs) == len(lines) == 4
    assert all(r["n_new_tokens"] == 25 for r in lines)
    assert lines[0]["text"].startswith("Xin chào") and lines[2]["prompt"] == "Hà Nội"
    assert lines[0]["step"] == 7 and lines[0]["sampling"]["top_k"] == 50


def test_generate_script_is_reproducible_and_greedy_is_deterministic(tmp_path: Path) -> None:
    ckpt, data_dir = _setup(tmp_path)
    base = ["--ckpt", str(ckpt), "--data_dir", str(data_dir), "--prompt", "abc", "--max_new_tokens", "20",
            "--device", "cpu", "--quiet", "--no_stop_at_eos"]
    a = main(base + ["--seed", "3"])
    b = main(base + ["--seed", "3"])
    assert a[0]["completion"] == b[0]["completion"]
    g = main(base + ["--greedy", "--num_samples", "2"])
    assert g[0]["completion"] == g[1]["completion"]
    assert g[0]["sampling"]["top_k"] is None and g[0]["sampling"]["temperature"] == 0.0


def test_generate_script_rejects_tokenizer_mismatch(tmp_path: Path) -> None:
    ckpt, data_dir = _setup(tmp_path)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    payload = torch.load(ckpt, weights_only=False)
    payload["tokenizer_meta"]["tokenizer_hash"] = "0" * 64
    torch.save(payload, ckpt)
    assert meta["tokenizer_hash"] != "0" * 64
    with pytest.raises(ValueError, match="Tokenizer mismatch"):
        main(["--ckpt", str(ckpt), "--data_dir", str(data_dir), "--prompt", "x", "--device", "cpu", "--quiet"])


def test_prompts_file_skips_comments_and_blank_lines(tmp_path: Path) -> None:
    ckpt, data_dir = _setup(tmp_path)
    pf = tmp_path / "prompts.txt"
    pf.write_text("# comment\nmột\n\n  hai  \n", encoding="utf-8")
    recs = main(["--ckpt", str(ckpt), "--data_dir", str(data_dir), "--prompts_file", str(pf),
                 "--max_new_tokens", "3", "--device", "cpu", "--quiet"])
    assert [r["prompt"] for r in recs] == ["một", "hai"]
