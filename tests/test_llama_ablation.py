"""Tests for the LLaMA-style ablation switches (plan section 7): RoPE, RMSNorm, SwiGLU.

    pytest tests/test_llama_ablation.py -q
    pytest tests/test_llama_ablation.py -k rope

What must hold:
  * defaults are unchanged (old checkpoints / configs load and behave the same);
  * count_params == estimate_params for every combination;
  * SwiGLU keeps roughly the same parameter count as the GELU MLP;
  * RMSNorm matches its formula; RoPE is a rotation (keeps norms) and makes q.k depend only on m - n;
  * the full model stays causal, starts at loss ~ ln V, can overfit a batch and can generate.
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from src.model.config import GPTConfig, estimate_params, make_config
from src.model.gpt import (
    GPT,
    MLP,
    Block,
    CausalSelfAttention,
    RMSNorm,
    RotaryEmbedding,
    SwiGLUMLP,
    apply_rotary,
)

LLAMA = dict(pos_type="rope", norm_type="rmsnorm", mlp_type="swiglu")
VARIANTS = {
    "base": {},
    "rope": dict(pos_type="rope"),
    "rmsnorm": dict(norm_type="rmsnorm"),
    "swiglu": dict(mlp_type="swiglu"),
    "llama": LLAMA,
}


def small_cfg(**kw) -> GPTConfig:
    base = dict(vocab_size=257, block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0)
    base.update(kw)
    return GPTConfig(**base)


# ----------------------------------------------------------------------------- config
def test_defaults_unchanged_and_old_config_dict_loads() -> None:
    cfg = small_cfg()
    assert (cfg.pos_type, cfg.norm_type, cfg.mlp_type) == ("learned", "layernorm", "gelu")
    assert cfg.ffn_hidden == 4 * cfg.n_embd and cfg.arch_tag == "base"
    # A checkpoint config written before the ablation has no mlp_hidden / rope_theta keys.
    old = {k: v for k, v in cfg.to_dict().items() if k not in ("mlp_hidden", "rope_theta")}
    assert GPTConfig.from_dict(old) == cfg


def test_config_validation() -> None:
    with pytest.raises(NotImplementedError):
        small_cfg(pos_type="alibi")
    with pytest.raises(NotImplementedError):
        small_cfg(norm_type="batchnorm")
    with pytest.raises(NotImplementedError):
        small_cfg(mlp_type="relu")
    with pytest.raises(ValueError):
        small_cfg(mlp_hidden=0)
    cfg = small_cfg(**LLAMA)
    assert GPTConfig.from_dict(cfg.to_dict()) == cfg
    assert cfg.arch_tag == "rope+rmsnorm+swiglu"


def test_default_model_has_identical_state_dict_keys() -> None:
    """The ablation code must not rename anything in the default model (checkpoints of the main run)."""
    keys = set(GPT(small_cfg()).state_dict())
    assert "pos_emb.weight" in keys
    assert not any("rotary" in k or "fc_gate" in k for k in keys)


@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("tie,bias", list(itertools.product([True, False], [False, True])))
def test_count_params_matches_formula_for_every_variant(variant: str, tie: bool, bias: bool) -> None:
    cfg = small_cfg(tie_weights=tie, bias=bias, **VARIANTS[variant])
    model = GPT(cfg)
    est = estimate_params(cfg)
    assert model.count_params(False) == est["total"]
    assert model.count_params(True) == est["non_embedding"]


def test_rope_model_has_no_pos_emb_and_no_rope_in_state_dict() -> None:
    model = GPT(small_cfg(pos_type="rope"))
    assert model.pos_emb is None
    assert not any("rotary" in k or k.endswith(".cos") or k.endswith(".sin") for k in model.state_dict())


@pytest.mark.parametrize("preset", ["scale_1m", "scale_3m", "scale_7m", "scale_15m", "main_30m"])
def test_swiglu_keeps_non_embedding_params_close_to_gelu(preset: str) -> None:
    base = estimate_params(make_config(preset, vocab_size=8192))["non_embedding"]
    llama_cfg = make_config(preset, vocab_size=8192, **LLAMA)
    llama = estimate_params(llama_cfg)["non_embedding"]
    assert llama_cfg.ffn_hidden % 32 == 0
    assert abs(llama - base) / base < 0.02, f"{preset}: {llama} vs {base}"


# ----------------------------------------------------------------------------- RMSNorm
def test_rmsnorm_matches_formula_and_is_scale_invariant() -> None:
    torch.manual_seed(0)
    norm = RMSNorm(8)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 2.0, 8))
    x = torch.randn(3, 5, 8)
    ref = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + norm.eps) * norm.weight
    assert torch.allclose(norm(x), ref, atol=1e-6)
    # Scaling the input does not change the output (that is the point of normalizing).
    assert torch.allclose(norm(7.0 * x), norm(x), atol=1e-5)
    # Unlike LayerNorm it does NOT re-center: a constant vector stays non-zero.
    const = torch.full((1, 8), 3.0)
    assert torch.allclose(RMSNorm(8)(const), torch.ones(1, 8), atol=1e-5)


def test_rmsnorm_matches_torch_reference_if_available() -> None:
    if not hasattr(torch.nn, "RMSNorm"):
        pytest.skip("torch.nn.RMSNorm needs torch >= 2.4")
    torch.manual_seed(0)
    mine, ref = RMSNorm(16, eps=1e-6), torch.nn.RMSNorm(16, eps=1e-6)
    x = torch.randn(4, 16)
    assert torch.allclose(mine(x), ref(x), atol=1e-6)


# ----------------------------------------------------------------------------- RoPE
def test_rope_is_identity_at_position_0_and_preserves_norm() -> None:
    torch.manual_seed(0)
    rot = RotaryEmbedding(head_dim=8, max_len=32)
    x = torch.randn(2, 3, 32, 8)
    cos, sin = rot(32)
    y = apply_rotary(x, cos, sin)
    assert y.shape == x.shape
    assert torch.allclose(y[:, :, 0], x[:, :, 0], atol=1e-6), "angle is 0 at position 0"
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5), "a rotation keeps the length"
    assert not torch.allclose(y[:, :, 5], x[:, :, 5]), "later positions must actually rotate"


def test_rope_dot_product_depends_only_on_relative_position() -> None:
    """<R_m q, R_n k> == <R_{m+s} q, R_{n+s} k>: attention scores see m - n, not m and n."""
    torch.manual_seed(0)
    D, L = 16, 64
    cos, sin = RotaryEmbedding(D, L)(L)
    q, k = torch.randn(D), torch.randn(D)

    def rotated_at(v: torch.Tensor, pos: int) -> torch.Tensor:
        seq = torch.zeros(1, 1, L, D)
        seq[0, 0, pos] = v
        return apply_rotary(seq, cos, sin)[0, 0, pos]

    for m, n, s in [(5, 2, 10), (9, 9, 30), (3, 7, 41)]:
        a = rotated_at(q, m) @ rotated_at(k, n)
        b = rotated_at(q, m + s) @ rotated_at(k, n + s)
        assert torch.allclose(a, b, atol=1e-4), (m, n, s)


def test_rope_frequencies_follow_roformer() -> None:
    rot = RotaryEmbedding(head_dim=8, max_len=4, base=10000.0)
    expected_theta = torch.tensor([10000 ** (-2 * i / 8) for i in range(4)])
    assert torch.allclose(rot.cos[1], torch.cos(expected_theta), atol=1e-6)
    assert torch.allclose(rot.sin[3], torch.sin(3 * expected_theta), atol=1e-6)


def test_rope_attention_is_causal() -> None:
    torch.manual_seed(0)
    cfg = small_cfg(pos_type="rope")
    attn = CausalSelfAttention(cfg).eval()
    x = torch.randn(2, 10, cfg.n_embd)
    out = attn(x)
    x2 = x.clone()
    x2[:, 6:] = torch.randn(2, 4, cfg.n_embd)
    assert torch.allclose(attn(x2)[:, :6], out[:, :6], atol=1e-6)


# ----------------------------------------------------------------------------- SwiGLU
def test_swiglu_shape_formula_and_position_wise() -> None:
    torch.manual_seed(0)
    cfg = small_cfg(mlp_type="swiglu")
    mlp = SwiGLUMLP(cfg).eval()
    assert mlp.fc_gate.out_features == cfg.ffn_hidden == mlp.fc_out.in_features
    x = torch.randn(2, 6, cfg.n_embd)
    out = mlp(x)
    ref = mlp.fc_out(torch.nn.functional.silu(mlp.fc_gate(x)) * mlp.fc_in(x))
    assert out.shape == x.shape and torch.allclose(out, ref, atol=1e-6)
    x2 = x.clone()
    x2[:, 0] += 1.0
    assert torch.allclose(mlp(x2)[:, 1:], out[:, 1:])


def test_block_picks_modules_from_config() -> None:
    b = Block(small_cfg(**LLAMA))
    assert isinstance(b.norm_attn, RMSNorm) and isinstance(b.norm_mlp, RMSNorm)
    assert isinstance(b.mlp, SwiGLUMLP) and b.attn.rotary is not None
    b0 = Block(small_cfg())
    assert isinstance(b0.norm_attn, torch.nn.LayerNorm) and isinstance(b0.mlp, MLP) and b0.attn.rotary is None


def test_scaled_init_reaches_swiglu_down_projection() -> None:
    torch.manual_seed(0)
    cfg = small_cfg(n_layer=8, n_embd=128, **LLAMA)
    model = GPT(cfg)
    std = model.blocks[0].mlp.fc_out.weight.std().item()
    assert abs(std - 0.02 / math.sqrt(2 * cfg.n_layer)) < 0.002


# ----------------------------------------------------------------------------- full model
@pytest.mark.parametrize("variant", ["rope", "llama"])
def test_full_model_is_causal(variant: str) -> None:
    torch.manual_seed(0)
    model = GPT(small_cfg(**VARIANTS[variant])).eval()
    idx = torch.randint(0, 257, (2, 12))
    logits, _ = model(idx)
    idx2 = idx.clone()
    idx2[:, 8:] = torch.randint(0, 257, (2, 4))
    logits2, _ = model(idx2)
    assert torch.allclose(logits[:, :8], logits2[:, :8], atol=1e-5)


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_initial_loss_close_to_ln_vocab(variant: str) -> None:
    torch.manual_seed(0)
    V = 8192
    model = GPT(small_cfg(vocab_size=V, n_embd=64, **VARIANTS[variant]))
    idx = torch.randint(0, V, (4, 16))
    tgt = torch.randint(0, V, (4, 16))  # random targets (targets == idx would favour the tied input token)
    _, loss = model(idx, tgt)
    assert abs(loss.item() - math.log(V)) < 0.3, loss.item()


def test_rope_model_still_sees_positions() -> None:
    """Without pos_emb, order must still matter (through RoPE in attention)."""
    torch.manual_seed(0)
    model = GPT(small_cfg(pos_type="rope")).eval()
    idx = torch.tensor([[5, 6, 7, 8]])
    swapped = torch.tensor([[6, 5, 7, 8]])
    assert not torch.allclose(model(idx)[0][:, -1], model(swapped)[0][:, -1], atol=1e-5)


def test_llama_model_overfits_one_batch() -> None:
    torch.manual_seed(0)
    model = GPT(small_cfg(**LLAMA))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 257, (4, 16))
    y = torch.roll(x, -1, dims=1)
    first = None
    for _ in range(150):
        _, loss = model(x, y)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 * first, (first, loss.item())


def test_llama_generate_with_prompt_longer_than_block_size() -> None:
    torch.manual_seed(0)
    model = GPT(small_cfg(**LLAMA))
    prompt = torch.randint(0, 257, (2, 20))  # > block_size 16
    g = torch.Generator().manual_seed(0)
    out = model.generate(prompt, 5, temperature=1.0, top_k=10, generator=g)
    assert out.shape == (2, 25) and torch.equal(out[:, :20], prompt)


def test_llama_checkpoint_roundtrip() -> None:
    torch.manual_seed(0)
    model = GPT(small_cfg(**LLAMA)).eval()
    rebuilt = GPT.from_config_dict(model.config.to_dict()).eval()
    rebuilt.load_state_dict(model.state_dict())  # strict: no missing / unexpected keys
    idx = torch.randint(0, 257, (1, 10))
    assert torch.allclose(model(idx)[0], rebuilt(idx)[0])
