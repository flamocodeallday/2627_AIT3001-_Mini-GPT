import math
from collections import Counter, defaultdict
from typing import Dict, Tuple, List, Optional
import numpy as np
from .base import BaseLanguageModel


class NGramLM(BaseLanguageModel):
    """Mô hình N-gram sử dụng làm mịn Interpolated Kneser-Ney."""

    def __init__(
        self,
        order: int = 3,
        vocab_size: int = 257,
        discount: float = 0.75,
        tokenizer_hash: Optional[str] = None,
        name: Optional[str] = None,
    ):
        if order < 1:
            raise ValueError("order phải >= 1")
        super().__init__(
            name=name or f"ngram_kn_n{order}",
            vocab_size=vocab_size,
            tokenizer_hash=tokenizer_hash,
        )
        self.order = order
        self.discount = discount

        self.ngram_counts: Dict[int, Counter] = {k: Counter() for k in range(1, order + 1)}
        self.context_totals: Dict[int, Counter] = {k: Counter() for k in range(2, order + 1)}
        self.context_unique_next: Dict[int, Counter] = {k: Counter() for k in range(2, order + 1)}

        # Continuation stats cho các bậc k < order (đếm theo tiền tố khác nhau đứng trước suffix)
        self.unique_preceding: Dict[int, Dict[Tuple[int, ...], set]] = {
            k: defaultdict(set) for k in range(1, order)
        }
        self.continuation_context_totals: Dict[int, Counter] = {
            k: Counter() for k in range(2, order)
        }
        self.continuation_unique_next: Dict[int, Counter] = {
            k: Counter() for k in range(2, order)
        }
        self.total_bigram_types: int = 0
        self.total_unigram_tokens: int = 0
        self.is_fitted: bool = False

    def fit(self, train_tokens: np.ndarray, max_train_tokens: Optional[int] = None) -> "NGramLM":
        """Đếm tần suất n-gram từ token_ids uint16; dùng uint64 bit-packing khi k <= 4."""
        tokens = train_tokens[:max_train_tokens] if max_train_tokens else train_tokens
        tokens_arr = np.asarray(tokens, dtype=np.uint64)
        n_tok = len(tokens_arr)
        if n_tok < self.order:
            raise ValueError("Chuỗi huấn luyện ngắn hơn bậc n-gram")

        self.train_tokens = int(n_tok)
        self.train_config = {
            "order": self.order,
            "discount": self.discount,
            "max_train_tokens": int(max_train_tokens) if max_train_tokens is not None else None,
        }

        for k in range(1, self.order + 1):
            counts_k = self.ngram_counts[k]
            if k <= 4 and self.vocab_size <= 65536:
                # Nhồi k token (16-bit mỗi token) vào một khóa uint64 để đếm nhanh bằng np.unique
                packed = tokens_arr[: n_tok - k + 1].copy()
                for offset in range(1, k):
                    packed = (packed << np.uint64(16)) | tokens_arr[offset : n_tok - k + 1 + offset]
                uniq_keys, uniq_cnts = np.unique(packed, return_counts=True)
                shifts = [16 * (k - 1 - j) for j in range(k)]
                for key_val, cnt_val in zip(uniq_keys.tolist(), uniq_cnts.tolist()):
                    ng = tuple((key_val >> s) & 0xFFFF for s in shifts)
                    counts_k[ng] += cnt_val
            else:
                tokens_list = tokens_arr.tolist()
                for i in range(n_tok - k + 1):
                    ng = tuple(tokens_list[i : i + k])
                    counts_k[ng] += 1

        self.total_unigram_tokens = sum(self.ngram_counts[1].values())

        for k in range(2, self.order + 1):
            ctx_tot = self.context_totals[k]
            ctx_uniq = self.context_unique_next[k]
            for ng, cnt in self.ngram_counts[k].items():
                prefix = ng[:-1]
                ctx_tot[prefix] += cnt
                ctx_uniq[prefix] += 1
                self.unique_preceding[k - 1][ng[1:]].add(ng[0])

        for k in range(2, self.order):
            cont_tot = self.continuation_context_totals[k]
            cont_uniq = self.continuation_unique_next[k]
            for suffix, prev_set in self.unique_preceding[k].items():
                if prev_set:
                    prefix = suffix[:-1]
                    cont_tot[prefix] += len(prev_set)
                    cont_uniq[prefix] += 1

        if self.order >= 2:
            self.total_bigram_types = len(self.ngram_counts[2])

        self.is_fitted = True
        return self

    def _kn_prob(self, history: Tuple[int, ...], word: int, level: int, is_highest: bool) -> float:
        """Tính đệ quy xác suất Interpolated Kneser-Ney P_KN(word | history) ở bậc `level`."""
        if level == 1:
            if self.order == 1 or self.total_bigram_types == 0:
                cnt = self.ngram_counts[1].get((word,), 0)
                return (cnt + 1.0) / (self.total_unigram_tokens + self.vocab_size)
            cont_cnt = len(self.unique_preceding[1].get((word,), ()))
            p_cont = cont_cnt / max(self.total_bigram_types, 1)
            # Trộn 1e-4 uniform để mọi token OOV luôn có xác suất > 0
            return (1.0 - 1e-4) * p_cont + 1e-4 * (1.0 / self.vocab_size)

        prefix = history[-(level - 1) :]
        ngram = prefix + (word,)

        if is_highest:
            c_ngram = self.ngram_counts[level].get(ngram, 0)
            c_prefix = self.context_totals[level].get(prefix, 0)
            n_unique_next = self.context_unique_next[level].get(prefix, 0)
        else:
            # Các bậc trung gian (1 < level < order) dùng continuation count thay cho tần suất thô
            c_ngram = len(self.unique_preceding[level].get(ngram, ()))
            c_prefix = self.continuation_context_totals[level].get(prefix, 0)
            n_unique_next = self.continuation_unique_next[level].get(prefix, 0)

        lower_prob = self._kn_prob(history, word, level - 1, is_highest=False)
        if c_prefix == 0:
            return lower_prob

        discounted = max(c_ngram - self.discount, 0.0) / c_prefix
        lam = (self.discount * n_unique_next) / c_prefix
        return discounted + lam * lower_prob

    def next_token_probs(self, context_ids: List[int]) -> np.ndarray:
        """Trả về phân phối xác suất trên toàn vocab cho token tiếp theo."""
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được fit.")

        hist = tuple(context_ids[-(self.order - 1) :]) if self.order > 1 else ()
        effective_level = min(len(hist) + 1, self.order)

        probs = np.zeros(self.vocab_size, dtype=np.float64)
        for w in range(self.vocab_size):
            probs[w] = self._kn_prob(hist, w, level=effective_level, is_highest=(effective_level == self.order))

        probs_sum = probs.sum()
        if probs_sum > 0:
            probs /= probs_sum
        else:
            probs.fill(1.0 / self.vocab_size)
        return probs

    def cached_prob(
        self,
        history: Tuple[int, ...],
        word: int,
        cache: Dict[Tuple[int, ...], float],
        max_cache_size: int = 500_000,
    ) -> float:
        """Tra cứu hoặc tính Kneser-Ney probability kèm cache cho chuỗi ngữ cảnh lặp lại."""
        key = history + (word,)
        prob = cache.get(key)
        if prob is None:
            eff_level = min(len(history) + 1, self.order)
            prob = max(
                self._kn_prob(history, word, level=eff_level, is_highest=(eff_level == self.order)),
                1e-12,
            )
            if len(cache) < max_cache_size:
                cache[key] = prob
        return prob

    def nll(self, token_ids: np.ndarray, ctx: int = 512) -> Tuple[float, int]:
        """Tính tổng NLL (nats) trên chuỗi token_ids (n-gram dùng tối đa order - 1 token liền trước)."""
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được fit.")

        tokens = token_ids.tolist()
        n = len(tokens)
        if n <= 1:
            return 0.0, 0

        total_nll = 0.0
        cache: Dict[Tuple[int, ...], float] = {}

        for i in range(1, n):
            start_idx = max(0, i - (self.order - 1)) if self.order > 1 else i
            hist = tuple(tokens[start_idx:i])
            total_nll -= math.log(self.cached_prob(hist, tokens[i], cache))

        return float(total_nll), int(n - 1)

    def count_params(self) -> Dict[str, int]:
        """Số tham số hiệu dụng = tổng số n-gram duy nhất lưu trong bảng đếm."""
        total_ngrams = sum(len(c) for c in self.ngram_counts.values())
        return {
            "total_params": int(total_ngrams),
            "non_embedding_params": int(total_ngrams),
        }

    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        seed: int = 42,
    ) -> List[int]:
        """Sinh chuỗi token tiếp theo từ prompt_ids."""
        rng = np.random.default_rng(seed)
        generated = list(prompt_ids)
        for _ in range(max_new_tokens):
            probs = self.next_token_probs(generated)
            if temperature <= 0.0:
                next_id = int(np.argmax(probs))
            else:
                logits = np.log(np.maximum(probs, 1e-12)) / temperature
                logits -= np.max(logits)
                exp_p = np.exp(logits)
                probs = exp_p / np.sum(exp_p)
                next_id = int(rng.choice(self.vocab_size, p=probs))
            generated.append(next_id)
        return generated