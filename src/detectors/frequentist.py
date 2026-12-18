"""
Frequentist Detectors for SynthID-Text (Dathathri et al., Nature 2024).

Implements:
1. Mean Score (MS): uniform average across all scored tokens and tournament layers.
2. Weighted Mean Score (WMS): linearly decaying layer weights favoring earlier
   tournament layers (which carry higher mutual information / stronger watermark lift).
3. Context-repetition deduplication mask matching generation-time non-distortionary masking,
   preventing repeated n-grams from inflating false positives.
4. Exact Gaussian null-hypothesis z-score and one-sided p-value + token-level scores
   for heatmap visualization.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

import torch

from ..watermarks.synthid import SynthIDConfig, compute_g_values_for_tokens


def compute_dedup_mask(context_hashes: torch.Tensor, deduplicate: bool = True) -> torch.Tensor:
    """
    Build boolean mask keeping only the first occurrence of each n-gram context hash.

    Args:
        context_hashes: Int64Tensor of shape (T',).
        deduplicate: If False, keeps all positions.

    Returns:
        BoolTensor of shape (T',).
    """
    n = int(context_hashes.shape[0])
    if not deduplicate or n == 0:
        return torch.ones(n, dtype=torch.bool, device=context_hashes.device)

    seen: Set[int] = set()
    mask_list: List[bool] = []
    for h in context_hashes.detach().cpu().tolist():
        if h in seen:
            mask_list.append(False)
        else:
            seen.add(h)
            mask_list.append(True)
    return torch.tensor(mask_list, dtype=torch.bool, device=context_hashes.device)


def build_layer_weights(num_layers: int, mode: str = "weighted") -> torch.Tensor:
    """
    Build normalized layer weights summing to 1.0.

    - 'mean': uniform weights w_l = 1 / m.
    - 'weighted': linearly decaying weights w_l proportional to (m - l + 1),
                  giving higher weight to earlier tournament layers (Nature 2024).
    """
    if mode == "mean":
        w = torch.ones(num_layers, dtype=torch.float64)
    elif mode == "weighted":
        w = torch.arange(num_layers, 0, -1, dtype=torch.float64)
    else:
        raise ValueError(f"Unknown weighting mode: {mode}")
    return w / w.sum()


class FrequentistDetector:
    """Training-free statistical hypothesis test detector for SynthID-Text."""

    def __init__(self, config: SynthIDConfig, deduplicate: bool = True):
        self.config = config
        self.deduplicate = deduplicate
        self.weights_mean = build_layer_weights(config.num_layers, mode="mean")
        self.weights_weighted = build_layer_weights(config.num_layers, mode="weighted")

    def extract_features(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract g-value matrix (T', m) and deduplication mask (T',) for a token sequence.
        Used by both FrequentistDetector and BayesianDetector.
        """
        if token_ids.ndim != 1:
            token_ids = token_ids.view(-1)
        g_vals, ctx_hashes = compute_g_values_for_tokens(
            token_ids=token_ids,
            keys=self.config.keys,
            ngram_len=self.config.ngram_len,
        )
        mask = compute_dedup_mask(ctx_hashes, deduplicate=self.deduplicate)
        return g_vals, mask

    def _aggregate(self, g_vals: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor) -> Tuple[float, float, float]:
        """
        Compute aggregated score, z-score, and one-sided p-value under H0: g_{t,l} ~ i.i.d. Bernoulli(0.5).

        Under H0:
            E[S] = 0.5
            Var(S) = (1 / T_eff) * sum_l (w_l^2 * 0.25)
        """
        valid_g = g_vals[mask].to(torch.float64)  # (T_eff, m)
        t_eff = int(valid_g.shape[0])
        if t_eff == 0:
            return 0.5, 0.0, 1.0

        w = weights.to(valid_g.device)  # (m,)
        token_scores = (valid_g * w.unsqueeze(0)).sum(dim=-1)  # (T_eff,)
        score = float(token_scores.mean().item())

        # Exact null variance of weighted average of i.i.d. Bernoulli(0.5) variables
        var_per_token = 0.25 * float((w ** 2).sum().item())
        std_null = math.sqrt(var_per_token / t_eff)
        z_score = (score - 0.5) / max(std_null, 1e-12)
        p_value = 0.5 * math.erfc(z_score / math.sqrt(2.0))
        return score, float(z_score), float(p_value)

    def score_tokens(self, token_ids: torch.Tensor) -> Dict[str, object]:
        """
        Score a 1D token ID sequence and return Mean Score, Weighted Mean Score,
        z-scores, p-values, and per-token watermark scores for visualization.
        """
        g_vals, mask = self.extract_features(token_ids)
        t_eff = int(mask.sum().item())

        mean_score, mean_z, mean_p = self._aggregate(g_vals, mask, self.weights_mean)
        wmean_score, wmean_z, wmean_p = self._aggregate(g_vals, mask, self.weights_weighted)

        # Build aligned per-token scores matching full token_ids length (pad context prefix with 0.5)
        ctx_len = self.config.context_len
        seq_len = int(token_ids.shape[0])
        per_token: List[float] = [0.5] * min(ctx_len, seq_len)
        if g_vals.shape[0] > 0:
            w = self.weights_weighted.to(g_vals.device, dtype=g_vals.dtype)
            ts = (g_vals * w.unsqueeze(0)).sum(dim=-1).detach().cpu().tolist()
            per_token.extend(ts)

        return {
            "mean_score": mean_score,
            "mean_z": mean_z,
            "mean_p_value": mean_p,
            "weighted_mean_score": wmean_score,
            "weighted_z": wmean_z,
            "weighted_p_value": wmean_p,
            "num_scored_tokens": t_eff,
            "total_tokens": seq_len,
            "token_scores": per_token,
            "per_layer_means": g_vals[mask].mean(dim=0).detach().cpu().tolist() if t_eff > 0 else [],
        }

    def score_text(self, text: str, tokenizer) -> Dict[str, object]:
        """Convenience wrapper taking raw text and a Hugging Face tokenizer."""
        token_ids = tokenizer.encode(text, add_special_tokens=False, return_tensors="pt").squeeze(0)
        return self.score_tokens(token_ids)
