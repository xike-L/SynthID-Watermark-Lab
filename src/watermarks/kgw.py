"""
KGW Red-Green List Watermark Baseline (Kirchenbauer et al., ICML 2023).

Implemented as the classic distortionary baseline to compare against SynthID-Text:
- At each step, hashes the previous token(s) with a secret key to partition the
  vocabulary into a Green List (fraction gamma) and Red List (fraction 1 - gamma).
- Adds a fixed logit bias +delta to all Green List tokens before sampling.
- Detection counts green tokens and computes a one-sided z-score & p-value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Set

import torch
from transformers import LogitsProcessor

from .synthid import _C1, _C2, _C3, _mix64_tensor


@dataclass
class KGWConfig:
    """Configuration for KGW Red-Green List watermarking."""

    secret_key: int = 15485863
    gamma: float = 0.25         # Fraction of vocabulary in the green list
    delta: float = 2.0          # Logit bias added to green-list tokens
    temperature: float = 1.0
    top_k: int = 40
    ignore_repeated_bigrams: bool = True


def _kgw_green_mask_for_tokens(
    prev_tokens: torch.Tensor,
    candidate_tokens: torch.Tensor,
    secret_key: int,
    gamma: float,
) -> torch.Tensor:
    """
    Determine whether each candidate token belongs to the green list given prev_token.
    Deterministic hash-based partition (avoids slow per-step CPU RNG permutation).

    Args:
        prev_tokens: Int64Tensor of shape (batch_size,)
        candidate_tokens: Int64Tensor of shape (batch_size, k)

    Returns:
        BoolTensor of shape (batch_size, k), True if green.
    """
    prev = prev_tokens.to(torch.int64).unsqueeze(-1)
    cand = candidate_tokens.to(torch.int64)
    key_term = torch.tensor(secret_key, dtype=torch.int64, device=prev.device) * _C2
    mixed = _mix64_tensor(prev * _C1 + cand * _C3 + key_term)
    # Map 31-bit non-negative integer uniformly to [0, 1)
    u31 = torch.bitwise_and(torch.bitwise_right_shift(mixed, 16), 0x7FFFFFFF).to(torch.float64)
    u = u31 / float(0x80000000)
    return u < gamma


class KGWLogitsProcessor(LogitsProcessor):
    """Hugging Face LogitsProcessor for KGW Red-Green List watermarking."""

    def __init__(self, config: KGWConfig):
        self.config = config

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[1] < 1:
            return scores

        scaled = scores.to(torch.float32) / max(self.config.temperature, 1e-5)
        vocab_size = scaled.shape[-1]

        if self.config.top_k and 0 < self.config.top_k < vocab_size:
            top_vals, top_idx = torch.topk(scaled, k=self.config.top_k, dim=-1)
        else:
            top_vals = scaled
            top_idx = torch.arange(vocab_size, device=scaled.device).unsqueeze(0).expand(scaled.shape[0], -1)

        prev_toks = input_ids[:, -1]
        is_green = _kgw_green_mask_for_tokens(
            prev_toks, top_idx, self.config.secret_key, self.config.gamma
        )
        biased = top_vals + is_green.to(top_vals.dtype) * self.config.delta

        out_scores = torch.full_like(scores, float("-inf"))
        out_scores.scatter_(-1, top_idx, biased.to(scores.dtype))
        return out_scores


class KGWDetector:
    """Statistical z-test detector for KGW Red-Green List watermarks."""

    def __init__(self, config: KGWConfig):
        self.config = config

    def score_tokens(self, token_ids: torch.Tensor) -> Dict[str, object]:
        """Compute KGW green fraction, z-score, one-sided p-value, and per-token flags."""
        if token_ids.ndim != 1:
            token_ids = token_ids.view(-1)

        seq_len = int(token_ids.shape[0])
        if seq_len < 2:
            return {
                "score": 0.0,
                "z_score": 0.0,
                "p_value": 1.0,
                "green_fraction": 0.0,
                "num_scored_tokens": 0,
                "token_flags": [],
            }

        prev = token_ids[:-1]
        curr = token_ids[1:]
        is_green = _kgw_green_mask_for_tokens(
            prev, curr.unsqueeze(-1), self.config.secret_key, self.config.gamma
        ).squeeze(-1).detach().cpu().tolist()

        seen_bigrams: Set[tuple] = set()
        prev_list = prev.detach().cpu().tolist()
        curr_list = curr.detach().cpu().tolist()

        num_green = 0
        num_scored = 0
        token_flags: List[float] = [0.5]  # First token has no predecessor

        for p_tok, c_tok, green in zip(prev_list, curr_list, is_green):
            token_flags.append(1.0 if green else 0.0)
            bigram = (p_tok, c_tok)
            if self.config.ignore_repeated_bigrams and bigram in seen_bigrams:
                continue
            seen_bigrams.add(bigram)
            num_scored += 1
            if green:
                num_green += 1

        if num_scored == 0:
            return {
                "score": 0.0,
                "z_score": 0.0,
                "p_value": 1.0,
                "green_fraction": 0.0,
                "num_scored_tokens": 0,
                "token_flags": token_flags,
            }

        gamma = self.config.gamma
        z_score = (num_green - gamma * num_scored) / math.sqrt(num_scored * gamma * (1.0 - gamma))
        p_value = 0.5 * math.erfc(z_score / math.sqrt(2.0))
        return {
            "score": float(z_score),
            "z_score": float(z_score),
            "p_value": float(p_value),
            "green_fraction": float(num_green / num_scored),
            "num_scored_tokens": int(num_scored),
            "token_flags": token_flags,
        }
