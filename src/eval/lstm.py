import math
from dataclasses import dataclass, asdict
from typing import Dict, Tuple, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseLanguageModel, chunked_causal_nll


@dataclass
class LSTMConfig:
    vocab_size: int = 257
    embed_dim: int = 256
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.2
    tie_weights: bool = True


def _sample_from_logits(
    logits: torch.Tensor,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
) -> int:
    """Lấy mẫu token tiếp theo từ logits (1, V) theo greedy hoặc temperature/top-k/top-p."""
    if temperature <= 0.0:
        return int(torch.argmax(logits, dim=-1).item())

    scaled = logits / temperature
    if top_k is not None and top_k > 0:
        v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
        scaled = scaled.masked_fill(scaled < v[:, [-1]], -float("inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        mask = remove.scatter(1, sorted_indices, remove)
        scaled = scaled.masked_fill(mask, -float("inf"))

    probs = F.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


class CustomLSTMCell(nn.Module):
    """Một bước thời gian LSTM (4 cổng i, f, g, o), không dùng nn.LSTM/nn.LSTMCell."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Gộp 4 cổng thành 2 ma trận linear để tận dụng tính song song trên GPU
        self.weight_ih = nn.Linear(input_size, 4 * hidden_size, bias=True)
        self.weight_hh = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.hidden_size)
        for weight in self.parameters():
            nn.init.uniform_(weight, -stdv, stdv)
        # Forget bias = 1.0 giữ trạng thái nhớ c_t ở các bước đầu, tránh triệt tiêu gradient
        with torch.no_grad():
            self.weight_ih.bias[self.hidden_size : 2 * self.hidden_size].fill_(1.0)

    def forward(
        self, x_t: torch.Tensor, state: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """x_t: (B, input_size), state: (h_prev, c_prev) dạng (B, hidden_size)."""
        h_prev, c_prev = state
        gates = self.weight_ih(x_t) + self.weight_hh(h_prev)  # (B, 4 * H)

        i_gate, f_gate, g_gate, o_gate = gates.chunk(4, dim=-1)
        i_t = torch.sigmoid(i_gate)
        f_t = torch.sigmoid(f_gate)
        g_t = torch.tanh(g_gate)
        o_t = torch.sigmoid(o_gate)

        c_t = f_t * c_prev + i_t * g_t
        h_t = o_t * torch.tanh(c_t)
        return h_t, c_t


class LSTMLM(nn.Module, BaseLanguageModel):
    """Mô hình ngôn ngữ LSTM đa tầng dùng CustomLSTMCell."""

    def __init__(
        self,
        config: LSTMConfig,
        tokenizer_hash: Optional[str] = None,
        name: Optional[str] = None,
        device: Optional[str] = None,
    ):
        nn.Module.__init__(self)
        BaseLanguageModel.__init__(
            self,
            name=name or f"lstm_l{config.num_layers}_h{config.hidden_dim}",
            vocab_size=config.vocab_size,
            tokenizer_hash=tokenizer_hash,
        )
        self.config = config
        if config.tie_weights and config.embed_dim != config.hidden_dim:
            raise ValueError("embed_dim phải bằng hidden_dim khi bật tie_weights=True")

        self.token_emb = nn.Embedding(config.vocab_size, config.embed_dim)
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        self.emb_drop = nn.Dropout(config.dropout)

        self.cells = nn.ModuleList()
        for layer_idx in range(config.num_layers):
            in_dim = config.embed_dim if layer_idx == 0 else config.hidden_dim
            self.cells.append(CustomLSTMCell(in_dim, config.hidden_dim))

        self.layer_drop = nn.Dropout(config.dropout)
        self.ln_f = nn.LayerNorm(config.hidden_dim)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.token_emb.weight

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.to(self.device)

    def init_hidden(self, batch_size: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        states = []
        for _ in range(self.config.num_layers):
            h = torch.zeros(batch_size, self.config.hidden_dim, device=self.device)
            c = torch.zeros(batch_size, self.config.hidden_dim, device=self.device)
            states.append((h, c))
        return states

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        states: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        idx: (B, T) token IDs
        targets: (B, T) token IDs dịch phải 1 bước
        """
        B, T = idx.shape
        if states is None:
            states = self.init_hidden(B)

        x = self.emb_drop(self.token_emb(idx))  # (B, T, embed_dim)
        outputs = []

        for t in range(T):
            x_t = x[:, t, :]  # (B, embed_dim)
            for layer_idx, cell in enumerate(self.cells):
                h_t, c_t = cell(x_t, states[layer_idx])
                states[layer_idx] = (h_t, c_t)
                x_t = self.layer_drop(h_t) if layer_idx < self.config.num_layers - 1 else h_t
            outputs.append(x_t)

        hidden_seq = torch.stack(outputs, dim=1)       # (B, T, hidden_dim)
        logits = self.lm_head(self.ln_f(hidden_seq))   # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1))

        return logits, loss, states

    @torch.no_grad()
    def nll(self, token_ids: np.ndarray, ctx: int = 512, batch_size: int = 64) -> Tuple[float, int]:
        """Tính tổng NLL (nats) trên chuỗi token_ids theo các đoạn không chồng lấn độ dài `ctx`."""
        return chunked_causal_nll(self, token_ids, self.vocab_size, ctx=ctx, batch_size=batch_size, device=self.device)

    def count_params(self) -> Dict[str, int]:
        """Đếm tham số (tự động loại trùng lặp nếu bật weight tying)."""
        unique_params = {id(p): p for p in self.parameters() if p.requires_grad}
        total = sum(p.numel() for p in unique_params.values())
        emb_params = self.token_emb.weight.numel()
        non_emb = total - emb_params
        return {
            "total_params": int(total),
            "non_embedding_params": int(non_emb),
        }

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> List[int]:
        """Sinh văn bản tiếp nối từ prompt_ids, truyền tiếp state (h, c) từng bước."""
        self.eval()
        generated = list(prompt_ids)
        idx = torch.tensor([generated], dtype=torch.long, device=self.device)

        logits, _, states = self.forward(idx)
        next_logits = logits[:, -1, :]

        for _ in range(max_new_tokens):
            next_id = _sample_from_logits(next_logits, temperature, top_k, top_p)
            generated.append(next_id)
            step_input = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
            next_logits, _, states = self.forward(step_input, states=states)
            next_logits = next_logits[:, -1, :]

        return generated

    def save_checkpoint(
        self,
        path: str,
        tokenizer_meta: Dict,
        step: int,
        val_loss: float,
        train_tokens: Optional[int] = None,
        train_config: Optional[Dict] = None,
        optimizer_state_dict: Optional[Dict] = None,
    ):
        """Lưu checkpoint kèm tokenizer_meta và cấu hình huấn luyện."""
        payload = {
            "state_dict": self.state_dict(),
            "config": asdict(self.config),
            "tokenizer_meta": tokenizer_meta,
            "step": step,
            "val_loss": val_loss,
            "train_tokens": train_tokens if train_tokens is not None else self.train_tokens,
            "train_config": train_config if train_config is not None else self.train_config,
        }
        if optimizer_state_dict is not None:
            payload["optimizer_state_dict"] = optimizer_state_dict
        torch.save(payload, path)

    @classmethod
    def from_checkpoint(cls, path: str, device: Optional[str] = None, name: Optional[str] = None) -> "LSTMLM":
        ckpt = torch.load(path, map_location=device or "cpu", weights_only=False)
        cfg = LSTMConfig(**ckpt["config"])
        tok_hash = ckpt.get("tokenizer_meta", {}).get("tokenizer_hash")
        model = cls(config=cfg, tokenizer_hash=tok_hash, name=name, device=device)
        model.load_state_dict(ckpt["state_dict"])
        model.train_tokens = ckpt.get("train_tokens")
        model.train_config = ckpt.get("train_config") or {}
        return model