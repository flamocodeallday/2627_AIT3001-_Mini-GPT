import inspect
from typing import Dict, Tuple, Optional, Callable, Any
import numpy as np
import torch
import torch.nn as nn
from .base import BaseLanguageModel, chunked_causal_nll


def _resolve_train_tokens(ckpt: Dict[str, Any], cfg: Any, train_cfg: Any) -> Optional[int]:
    """Trích xuất số token đã train từ trường trực tiếp, budget hoặc công thức step * tokens_per_step."""
    if ckpt.get("train_tokens") is not None:
        return int(ckpt["train_tokens"])
    if not isinstance(train_cfg, dict):
        return None

    direct = train_cfg.get("tokens_seen") or train_cfg.get("train_tokens")
    if direct is not None:
        return int(direct)

    budget = train_cfg.get("budget")
    if isinstance(budget, dict):
        if "step" in ckpt and budget.get("tokens_per_step"):
            return int(ckpt["step"]) * int(budget["tokens_per_step"])
        if budget.get("total_tokens"):
            return int(budget["total_tokens"])

    if "step" in ckpt:
        nested = (train_cfg.get("config") or {}).get("train", {}) if isinstance(train_cfg.get("config"), dict) else {}
        bs = train_cfg.get("batch_size") or nested.get("batch_size")
        ga = train_cfg.get("grad_accum_steps", train_cfg.get("grad_accum", nested.get("grad_accum_steps", 1)))
        blk = (
            train_cfg.get("block_size")
            or train_cfg.get("ctx")
            or (cfg.get("block_size") if isinstance(cfg, dict) else getattr(cfg, "block_size", None))
        )
        if bs and blk:
            return int(int(ckpt["step"]) * int(bs) * int(ga) * int(blk))
    return None


class GPTAdapter(BaseLanguageModel):
    """Adapter bọc mô hình GPT về cùng giao diện BaseLanguageModel."""

    def __init__(
        self,
        gpt_model: nn.Module,
        vocab_size: int,
        tokenizer_hash: Optional[str] = None,
        name: str = "mini_gpt",
        device: Optional[str] = None,
    ):
        super().__init__(name=name, vocab_size=vocab_size, tokenizer_hash=tokenizer_hash)
        self.model = gpt_model
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)

    @torch.no_grad()
    def nll(self, token_ids: np.ndarray, ctx: int = 512, batch_size: int = 32) -> Tuple[float, int]:
        """Tính tổng NLL (nats) trên chuỗi token_ids theo các đoạn không chồng lấn độ dài `ctx`."""
        return chunked_causal_nll(self.model, token_ids, self.vocab_size, ctx=ctx, batch_size=batch_size, device=self.device)

    def count_params(self) -> Dict[str, int]:
        """Đếm tổng tham số và tham số phi-embedding theo Kaplan et al. (2020)."""
        if hasattr(self.model, "count_params") and callable(self.model.count_params):
            sig = inspect.signature(self.model.count_params)
            if "exclude_embeddings" in sig.parameters:
                total = int(self.model.count_params(exclude_embeddings=False))
                non_emb = int(self.model.count_params(exclude_embeddings=True))
                return {"total_params": total, "non_embedding_params": non_emb}

        unique_params = {id(p): p for p in self.model.parameters() if p.requires_grad}
        total = sum(p.numel() for p in unique_params.values())
        emb_params = sum(
            mod.weight.numel() for _, mod in self.model.named_modules() if isinstance(mod, nn.Embedding)
        )
        return {
            "total_params": int(total),
            "non_embedding_params": int(max(0, total - emb_params)),
        }

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        model_builder: Callable[[Any], nn.Module],
        name: str = "mini_gpt",
        device: Optional[str] = None,
    ) -> "GPTAdapter":
        """Nạp checkpoint GPT kèm tokenizer_hash và thông số huấn luyện."""
        ckpt = torch.load(ckpt_path, map_location=device or "cpu", weights_only=False)
        cfg = ckpt["config"]
        tok_meta = ckpt.get("tokenizer_meta", {})
        tok_hash = tok_meta.get("tokenizer_hash")
        vocab_size = int(tok_meta.get("vocab_size") or getattr(cfg, "vocab_size", cfg.get("vocab_size")))

        gpt_model = model_builder(cfg)
        gpt_model.load_state_dict(ckpt["state_dict"])
        adapter = cls(
            gpt_model=gpt_model,
            vocab_size=vocab_size,
            tokenizer_hash=tok_hash,
            name=name,
            device=device,
        )
        train_cfg = ckpt.get("train_config") or ckpt.get("train_args") or {}
        adapter.train_tokens = _resolve_train_tokens(ckpt, cfg, train_cfg)
        adapter.train_config = dict(train_cfg) if isinstance(train_cfg, dict) else {}
        return adapter