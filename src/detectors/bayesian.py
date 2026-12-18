"""
Trainable Bayesian Detector for SynthID-Text (Dathathri et al., Nature 2024).

Following Section "Bayesian detector" of Nature 2024:
- Under H0 (unwatermarked), g_{t, l} ~ i.i.d. Bernoulli(0.5), so log P(g_t | H0) = -m * log(2).
- Under H1 (watermarked), g_{t, l} follows a layer-dependent and inter-layer correlated
  distribution because earlier layers shift the token distribution and later layers see
  progressively lower entropy.
- We model the token-level log-likelihood ratio LLR(g_t) with a compact neural network
  operating on each token's m-dimensional g-vector (plus a calibrated linear prior over
  layer means), summed over all deduplicated tokens and passed through a sigmoid to yield
  the calibrated posterior probability P(watermarked | g_{1:T}).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..watermarks.synthid import SynthIDConfig
from .frequentist import FrequentistDetector


class BayesianWatermarkNet(nn.Module):
    """
    Compact Bayesian token-level log-likelihood ratio network (Nature 2024 style).

    Given a batch of g-value sequences G in {0, 1}^{B x T x m} and validity mask M in {0, 1}^{B x T}:
    1. Learns per-layer positive log-odds weights (capturing exact first-order Bernoulli likelihoods
       p_l = P(g_{t,l} = 1 | watermarked) vs 0.5).
    2. Adds a lightweight residual MLP over g_t in R^m to capture cross-layer dependencies
       (e.g., joint survival across consecutive tournament rounds).
    3. Aggregates token-level LLRs over valid tokens with length-aware scaling and prior log-odds.
    """

    def __init__(self, num_layers: int = 30, hidden_dim: int = 32):
        super().__init__()
        self.num_layers = num_layers
        # First-order Bayesian log-odds per layer: initialized near linearly decaying prior
        init_w = torch.linspace(0.35, 0.08, steps=num_layers)
        self.layer_log_odds = nn.Parameter(init_w)

        # Second-order cross-layer interaction MLP (zero-centered residual)
        self.interaction = nn.Sequential(
            nn.Linear(num_layers, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )
        # Initialize final residual layer small so training starts from clean Bayesian prior
        nn.init.zeros_(self.interaction[-1].weight)
        nn.init.zeros_(self.interaction[-1].bias)

        self.prior_bias = nn.Parameter(torch.tensor(0.0))
        self.llr_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, g_values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            g_values: FloatTensor of shape (B, T, m) in {0.0, 1.0}.
            mask: FloatTensor/BoolTensor of shape (B, T), 1 for valid deduplicated tokens.

        Returns:
            logits: FloatTensor of shape (B,) representing posterior log-odds log P(w|G)/P(~w|G).
        """
        centered = g_values - 0.5  # (B, T, m), zero mean under H0
        # Enforce non-negative layer weights via softplus (watermark always elevates g-values)
        pos_w = nn.functional.softplus(self.layer_log_odds)  # (m,)
        first_order_llr = (centered * pos_w.view(1, 1, -1)).sum(dim=-1)  # (B, T)
        residual_llr = self.interaction(centered).squeeze(-1)            # (B, T)

        token_llr = first_order_llr + 0.25 * residual_llr                # (B, T)
        m_f = mask.to(token_llr.dtype)
        lengths = m_f.sum(dim=-1).clamp(min=1.0)                         # (B,)

        # Normalize by sqrt(T_eff) so logits remain well-calibrated across variable text lengths
        seq_llr = (token_llr * m_f).sum(dim=-1) / torch.sqrt(lengths)
        return self.llr_scale * seq_llr + self.prior_bias


class BayesianDetector:
    """High-level trainer and inference wrapper for the SynthID Bayesian Detector."""

    def __init__(self, config: SynthIDConfig, hidden_dim: int = 32, device: Optional[str] = None):
        self.config = config
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.freq_extractor = FrequentistDetector(config, deduplicate=True)
        self.model = BayesianWatermarkNet(num_layers=config.num_layers, hidden_dim=hidden_dim).to(self.device)
        self.is_trained = False

    def _collate_sequences(
        self, token_sequences: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert variable-length token ID lists into padded (B, T_max, m) tensors."""
        g_list: List[torch.Tensor] = []
        m_list: List[torch.Tensor] = []
        max_len = 1

        for seq in token_sequences:
            g, m = self.freq_extractor.extract_features(seq.to(self.device))
            g_list.append(g)
            m_list.append(m)
            if g.shape[0] > max_len:
                max_len = int(g.shape[0])

        bsz = len(token_sequences)
        num_layers = self.config.num_layers
        g_pad = torch.full((bsz, max_len, num_layers), 0.5, dtype=torch.float32, device=self.device)
        m_pad = torch.zeros((bsz, max_len), dtype=torch.bool, device=self.device)

        for i, (g, m) in enumerate(zip(g_list, m_list)):
            t = int(g.shape[0])
            if t > 0:
                g_pad[i, :t] = g
                m_pad[i, :t] = m
        return g_pad, m_pad

    def fit(
        self,
        watermarked_seqs: List[torch.Tensor],
        unwatermarked_seqs: List[torch.Tensor],
        epochs: int = 80,
        lr: float = 2e-2,
        weight_decay: float = 1e-3,
        batch_size: int = 64,
        verbose: bool = False,
    ) -> Dict[str, List[float]]:
        """Train the Bayesian detector on paired watermarked (y=1) and unwatermarked (y=0) sequences."""
        all_seqs = list(watermarked_seqs) + list(unwatermarked_seqs)
        labels = torch.tensor(
            [1.0] * len(watermarked_seqs) + [0.0] * len(unwatermarked_seqs),
            dtype=torch.float32,
            device=self.device,
        )
        g_all, m_all = self._collate_sequences(all_seqs)
        n = g_all.shape[0]

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.BCEWithLogitsLoss()

        history: Dict[str, List[float]] = {"loss": []}
        self.model.train()
        for epoch in range(epochs):
            perm = torch.randperm(n, device=self.device)
            epoch_loss = 0.0
            num_batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad()
                logits = self.model(g_all[idx], m_all[idx])
                loss = criterion(logits, labels[idx])
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                num_batches += 1
            avg_loss = epoch_loss / max(1, num_batches)
            history["loss"].append(avg_loss)
            if verbose and (epoch + 1) % 20 == 0:
                print(f"[BayesianDetector] Epoch {epoch + 1}/{epochs} | BCE Loss: {avg_loss:.4f}")

        self.model.eval()
        self.is_trained = True
        return history

    @torch.no_grad()
    def predict_proba(self, token_sequences: List[torch.Tensor]) -> List[float]:
        """Return posterior watermark probabilities P(watermarked | x) for a list of sequences."""
        self.model.eval()
        g_pad, m_pad = self._collate_sequences(token_sequences)
        logits = self.model(g_pad, m_pad)
        probs = torch.sigmoid(logits).detach().cpu().tolist()
        return [float(p) for p in probs]

    @torch.no_grad()
    def score_tokens(self, token_ids: torch.Tensor) -> Dict[str, float]:
        """Score a single token sequence and return logit + posterior probability."""
        self.model.eval()
        g_pad, m_pad = self._collate_sequences([token_ids])
        logit = float(self.model(g_pad, m_pad)[0].item())
        prob = 1.0 / (1.0 + math.exp(-max(min(logit, 40.0), -40.0)))
        return {"bayesian_logit": logit, "bayesian_prob": prob}

    def save(self, path: str) -> None:
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "num_layers": self.config.num_layers,
                "keys": list(self.config.keys),
                "ngram_len": self.config.ngram_len,
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.is_trained = True
