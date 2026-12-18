"""
SynthID-Text: Tournament Sampling Watermarking (Dathathri et al., Nature 2024).

This module implements:
1. Keyed pseudorandom g-value generation g_{t, l}(v) in {0, 1} ~ Bernoulli(0.5)
   using deterministic 64-bit SplitMix/xorshift mixing (identical on CPU and CUDA).
2. Exact vectorized closed-form Tournament Sampling (Algorithm 1 & Theorem 1 of Nature 2024):
   - Non-distortionary binary tournament (num_leaves=2):
       p_l(v) = p_{l-1}(v) * (1 + g_l(v) - sum_u p_{l-1}(u) g_l(u))
     satisfying E_g[p_m(v)] = p_0(v) for all tokens v.
   - General N-way tournament (num_leaves=N >= 2) for distortionary vs non-distortionary ablations:
       p_l(v) = p_{l-1}(v) * (1 - (1 - G_l)^N) / G_l     if g_l(v) == 1
       p_l(v) = p_{l-1}(v) * (1 - G_l)^(N - 1)           if g_l(v) == 0
3. Context repetition masking (n-gram deduplication) during generation to guarantee
   sequence-level non-distortionarity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set, Tuple

import torch
from transformers import LogitsProcessor


# Signed 64-bit mixing constants (all strictly < 2**63 so PyTorch int64 never overflows)
_C1 = 6364136223846793005  # Knuth MMIX LCG multiplier
_C2 = 1442695040888963407  # Knuth MMIX LCG increment
_C3 = 2685821657736338717  # xorshift64* multiplier
_C4 = 48271                # Park-Miller prime multiplier
_BASE_MUL = 1000003        # Context rolling hash multiplier


DEFAULT_SYNTHID_KEYS: Tuple[int, ...] = (
    654, 400, 836, 123, 340, 443, 597, 160, 57, 29,
    590, 639, 13, 715, 468, 990, 966, 226, 324, 585,
    118, 504, 421, 521, 129, 669, 732, 225, 90, 960,
)


@dataclass
class SynthIDConfig:
    """Configuration for SynthID-Text Tournament Sampling."""

    keys: Sequence[int] = field(default_factory=lambda: list(DEFAULT_SYNTHID_KEYS))
    ngram_len: int = 5                # H + 1: uses previous (ngram_len - 1) tokens as context
    num_leaves: int = 2               # Competitors per match: 2 = non-distortionary, >=3 = distortionary
    temperature: float = 1.0          # Sampling temperature applied BEFORE tournament
    top_k: int = 40                   # Top-k truncation applied BEFORE tournament (0 disables)
    top_p: float = 1.0                # Nucleus truncation applied BEFORE tournament (1.0 disables)
    apply_context_mask: bool = True   # Skip watermarking on repeated n-gram contexts

    @property
    def num_layers(self) -> int:
        return len(self.keys)

    @property
    def context_len(self) -> int:
        return max(1, self.ngram_len - 1)


def _mix64_tensor(x: torch.Tensor) -> torch.Tensor:
    """Deterministic 64-bit integer avalanche mixer compatible with PyTorch CPU & CUDA."""
    x = x * _C1 + _C2
    x = torch.bitwise_xor(x, torch.bitwise_right_shift(x, 30))
    x = x * _C3
    x = torch.bitwise_xor(x, torch.bitwise_right_shift(x, 27))
    x = x * _C1
    x = torch.bitwise_xor(x, torch.bitwise_right_shift(x, 31))
    return x


def compute_context_hashes(context_tokens: torch.Tensor) -> torch.Tensor:
    """
    Compute deterministic int64 context hash for each context window.

    Args:
        context_tokens: Tensor of shape (..., context_len) with integer token IDs.

    Returns:
        Tensor of shape (...) with int64 context hashes.
    """
    ctx = context_tokens.to(torch.int64)
    h = torch.full(ctx.shape[:-1], _C2, dtype=torch.int64, device=ctx.device)
    for i in range(ctx.shape[-1]):
        h = _mix64_tensor(h * _BASE_MUL + ctx[..., i] + (i + 1) * _C4)
    return h


def compute_g_values_for_vocab(
    context_hashes: torch.Tensor,
    vocab_size: int,
    keys: Sequence[int],
    token_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute binary Bernoulli(0.5) g-values g_{b, l}(v) in {0, 1}.

    Args:
        context_hashes: Tensor of shape (batch_size,) of int64 hashes.
        vocab_size: Full vocabulary size (used if token_ids is None).
        keys: Sequence of m integer keys (one per tournament layer).
        token_ids: Optional subset of candidate token IDs of shape (batch_size, k) or (k,).
                   Evaluating only top-k candidates makes tournament sampling O(m * k) instead of O(m * |V|)!

    Returns:
        Float tensor of shape (batch_size, num_layers, num_candidates) with values in {0.0, 1.0}.
    """
    device = context_hashes.device
    batch_size = context_hashes.shape[0]
    keys_t = torch.tensor(list(keys), dtype=torch.int64, device=device)  # (m,)

    if token_ids is None:
        tok = torch.arange(vocab_size, dtype=torch.int64, device=device).view(1, 1, vocab_size)
    elif token_ids.ndim == 1:
        tok = token_ids.to(torch.int64).view(1, 1, -1)
    else:
        tok = token_ids.to(torch.int64).unsqueeze(1)  # (batch, 1, k)

    # Combine (context_hash, layer_key, layer_idx, token_id)
    layer_idx = torch.arange(len(keys), dtype=torch.int64, device=device)
    seed = (
        context_hashes.view(batch_size, 1, 1) * _C4
        + (keys_t + 1).view(1, -1, 1) * _BASE_MUL
        + (layer_idx + 7).view(1, -1, 1) * _C2
    )
    mixed = _mix64_tensor(seed + tok * _C3)
    # Extract a well-mixed middle bit (bit 17) as Bernoulli(0.5) in {0.0, 1.0}
    g_bits = torch.bitwise_and(torch.bitwise_right_shift(mixed, 17), 1)
    return g_bits.to(torch.float32)


def compute_g_values_for_tokens(
    token_ids: torch.Tensor,
    keys: Sequence[int],
    ngram_len: int = 5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute g-values for an observed token sequence during detection.

    Args:
        token_ids: 1D LongTensor of shape (seq_len,) representing generated token IDs.
        keys: Sequence of m layer keys.
        ngram_len: Total n-gram length H + 1 (context uses H = ngram_len - 1 previous tokens).

    Returns:
        g_values: FloatTensor of shape (num_scored, num_layers) in {0.0, 1.0}.
        context_hashes: Int64Tensor of shape (num_scored,) for context-repetition deduplication.
    """
    context_len = max(1, ngram_len - 1)
    seq_len = int(token_ids.shape[0])
    if seq_len <= context_len:
        empty_g = torch.empty((0, len(keys)), dtype=torch.float32, device=token_ids.device)
        empty_h = torch.empty((0,), dtype=torch.int64, device=token_ids.device)
        return empty_g, empty_h

    # Build sliding windows: context[i] predicts target[i]
    # shape: (seq_len - context_len, context_len)
    windows = token_ids.unfold(0, context_len, 1)[:-1]
    targets = token_ids[context_len:]  # shape: (seq_len - context_len,)

    ctx_hashes = compute_context_hashes(windows)  # (T',)
    # Vectorized over all positions at once: treat T' as batch with 1 candidate token each
    g = compute_g_values_for_vocab(
        context_hashes=ctx_hashes,
        vocab_size=0,
        keys=keys,
        token_ids=targets.unsqueeze(1),  # (T', 1)
    ).squeeze(-1)  # (T', m)
    return g, ctx_hashes


def tournament_update_probs(
    probs: torch.Tensor,
    g_values: torch.Tensor,
    num_leaves: int = 2,
) -> torch.Tensor:
    """
    Exact closed-form vectorized Tournament Sampling probability transition across m layers.

    Args:
        probs: Tensor of shape (batch_size, k) forming valid probability distributions (sum=1).
        g_values: Tensor of shape (batch_size, m, k) with binary values in {0.0, 1.0}.
        num_leaves: Number of competitors per match N >= 2.
                    N=2 is strictly non-distortionary in expectation over random g.

    Returns:
        Watermarked probability distribution p_m of shape (batch_size, k).
    """
    if num_leaves < 2:
        raise ValueError(f"num_leaves must be >= 2, got {num_leaves}")

    p = probs.to(torch.float64)
    g = g_values.to(torch.float64)
    num_layers = g.shape[1]

    for layer in range(num_layers):
        g_l = g[:, layer, :]                          # (B, k)
        G_l = (p * g_l).sum(dim=-1, keepdim=True)     # Mass with g=1, shape (B, 1)

        if num_leaves == 2:
            # Closed-form Theorem 1: p_l(v) = p_{l-1}(v) * (1 + g_l(v) - G_l)
            p = p * (1.0 + g_l - G_l)
        else:
            # General N-way tournament:
            # q_0 = 1 - G_l; for g=1: factor = (1 - q_0^N) / G_l; for g=0: factor = q_0^(N-1)
            q0 = torch.clamp(1.0 - G_l, min=0.0, max=1.0)
            # Numerically stable ratio (1 - q0^N) / (1 - q0) = sum_{j=0}^{N-1} q0^j
            factor_one = sum(q0.pow(j) for j in range(num_leaves))
            factor_zero = q0.pow(num_leaves - 1)
            factor = torch.where(g_l > 0.5, factor_one, factor_zero)
            p = p * factor

        # Renormalize to guard against floating-point drift
        p = torch.clamp(p, min=0.0)
        p_sum = p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        p = p / p_sum

    return p.to(probs.dtype)


class SynthIDLogitsProcessor(LogitsProcessor):
    """
    Hugging Face compatible LogitsProcessor implementing SynthID-Text Tournament Sampling.

    Important engineering note:
    When calling `model.generate(...)`, set `do_sample=True, temperature=1.0, top_k=0, top_p=1.0`
    and configure `temperature`, `top_k`, and `top_p` inside `SynthIDConfig`. This guarantees
    truncation/scaling happens BEFORE tournament sampling so `generate()` draws directly from p_m.
    """

    def __init__(self, config: SynthIDConfig):
        self.config = config
        self._seen_hashes: List[Set[int]] = []
        self.stats = {"watermarked_steps": 0, "skipped_repeated_context": 0, "skipped_short_context": 0}

    def reset(self) -> None:
        """Reset per-generation context repetition cache before each new generate() call."""
        self._seen_hashes = []
        self.stats = {"watermarked_steps": 0, "skipped_repeated_context": 0, "skipped_short_context": 0}

    def _apply_temperature_and_filtering(self, scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply temperature, top-k, and top-p filtering before tournament sampling.
        Returns candidate token indices (B, k) and their normalized probabilities (B, k).
        """
        scaled = scores.to(torch.float32) / max(self.config.temperature, 1e-5)
        vocab_size = scaled.shape[-1]

        if self.config.top_k and 0 < self.config.top_k < vocab_size:
            top_vals, top_idx = torch.topk(scaled, k=self.config.top_k, dim=-1)
        else:
            top_vals = scaled
            top_idx = torch.arange(vocab_size, device=scaled.device).unsqueeze(0).expand(scaled.shape[0], -1)

        probs = torch.softmax(top_vals, dim=-1)

        if self.config.top_p < 1.0:
            sorted_probs, sorted_order = torch.sort(probs, descending=True, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove_mask = cum_probs > self.config.top_p
            # Always keep the top-1 token
            remove_mask[..., 1:] = remove_mask[..., :-1].clone()
            remove_mask[..., 0] = False
            sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            # Scatter back to top_idx ordering
            probs = torch.zeros_like(probs).scatter(-1, sorted_order, sorted_probs)

        return top_idx, probs

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size, seq_len = input_ids.shape
        context_len = self.config.context_len

        if len(self._seen_hashes) != batch_size:
            self._seen_hashes = [set() for _ in range(batch_size)]

        # Always apply consistent temperature/top-k/top-p so skipped steps match unwatermarked baseline
        cand_idx, cand_probs = self._apply_temperature_and_filtering(scores)

        if seq_len < context_len:
            self.stats["skipped_short_context"] += batch_size
            out = torch.full_like(scores, float("-inf"))
            return out.scatter(-1, cand_idx, torch.log(cand_probs.clamp(min=1e-30)).to(scores.dtype))

        contexts = input_ids[:, -context_len:]
        ctx_hashes = compute_context_hashes(contexts)  # (B,)

        # Check context repetition mask per batch item
        apply_mask = torch.ones(batch_size, dtype=torch.bool, device=scores.device)
        if self.config.apply_context_mask:
            hashes_cpu = ctx_hashes.detach().cpu().tolist()
            for b, h_val in enumerate(hashes_cpu):
                if h_val in self._seen_hashes[b]:
                    apply_mask[b] = False
                    self.stats["skipped_repeated_context"] += 1
                else:
                    self._seen_hashes[b].add(h_val)
                    self.stats["watermarked_steps"] += 1
        else:
            self.stats["watermarked_steps"] += batch_size

        # Compute g-values ONLY on the candidate set (B, m, k) -> O(m * k) speed!
        g_vals = compute_g_values_for_vocab(
            context_hashes=ctx_hashes,
            vocab_size=scores.shape[-1],
            keys=self.config.keys,
            token_ids=cand_idx,
        )
        wm_probs = tournament_update_probs(cand_probs, g_vals, num_leaves=self.config.num_leaves)

        # Keep original filtered probabilities for masked (repeated context) items
        final_probs = torch.where(apply_mask.unsqueeze(-1), wm_probs, cand_probs)

        out_scores = torch.full_like(scores, float("-inf"))
        log_probs = torch.log(final_probs.clamp(min=1e-30)).to(scores.dtype)
        out_scores.scatter_(-1, cand_idx, log_probs)
        return out_scores
