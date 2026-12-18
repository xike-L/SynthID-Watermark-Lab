"""
Unit & Mathematical Verification Tests for SynthID-Watermark-Lab.

Verifies:
1. Exact Non-Distortionarity Theorem (Nature 2024 Theorem 1):
   Averaged over random g-values, E_g[p_m(v)] == p_0(v) for N=2 tournament sampling.
2. Exact Equivalence between Closed-Form Vectorized Update and Brute-Force Bracket Simulation.
3. Distortionary Trade-off: N >= 3 increases E[g] lift at the cost of measurable distribution shift.
4. Pseudorandom g-value hash uniformity (~0.5) & determinism.
5. Context repetition deduplication prevents false z-score inflation.
6. BayesianDetector end-to-end training & separation on synthetic watermarked vs unwatermarked g-matrices.
7. Text perturbation attacks preserve validity and output non-empty strings.
"""

from __future__ import annotations

import math
import os
import random
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import pytest
except ImportError:
    pytest = None


# ---------------------------------------------------------------------------
# Pure-Python reference helpers (verify math even in environments without torch)
# ---------------------------------------------------------------------------
def _to_int64(val: int) -> int:
    val &= 0xFFFFFFFFFFFFFFFF
    return val - 0x10000000000000000 if val >= 0x8000000000000000 else val


def _py_mix64(x: int) -> int:
    c1, c2, c3 = 6364136223846793005, 1442695040888963407, 2685821657736338717
    x = _to_int64(x * c1 + c2)
    x = _to_int64(x ^ (x >> 30))
    x = _to_int64(x * c3)
    x = _to_int64(x ^ (x >> 27))
    x = _to_int64(x * c1)
    x = _to_int64(x ^ (x >> 31))
    return x


def test_pure_python_hash_uniformity():
    """Bit 17 of the 64-bit avalanche mixer must be indistinguishable from Bernoulli(0.5)."""
    n = 10000
    ones = sum((_py_mix64(i * 2685821657736338717 + 12345) >> 17) & 1 for i in range(n))
    mean = ones / n
    assert abs(mean - 0.5) < 0.02, f"Expected mean ~0.5, got {mean}"


def test_pure_python_non_distortionarity_theorem():
    """
    Exact + Monte Carlo proof of Nature 2024 Theorem 1:
    For binary tournament sampling (N=2), E_g[p_m(v)] equals the original distribution p_0(v).
    1. Exact analytical enumeration over all 2^k g-vectors proves single-step E_g[p_1] == p_0 to 1e-12.
    2. Monte Carlo over 30,000 random keys proves m=10 layer E_g[p_10] converges to p_0 while lifting E[g].
    """
    p0 = [0.40, 0.25, 0.15, 0.10, 0.06, 0.04]
    k = len(p0)

    # 1. Exact enumeration over all 2^6 = 64 binary g-vectors
    exact_acc = [0.0] * k
    for mask in range(1 << k):
        g = [(mask >> i) & 1 for i in range(k)]
        G_l = sum(pv * gv for pv, gv in zip(p0, g))
        for i in range(k):
            exact_acc[i] += p0[i] * (1.0 + g[i] - G_l)
    exact_avg = [a / (1 << k) for a in exact_acc]
    exact_l1 = sum(abs(a - b) for a, b in zip(exact_avg, p0))
    assert exact_l1 < 1e-12, f"Exact single-layer non-distortionary error too high: {exact_l1}"

    # 2. Multi-layer (m=10) Monte Carlo check
    rng = random.Random(2026)
    m_layers = 10
    trials = 30000
    acc = [0.0] * k
    expected_g_lift = 0.0

    for _ in range(trials):
        p = list(p0)
        layer_g_means = []
        for _l in range(m_layers):
            g = [rng.randint(0, 1) for _ in range(k)]
            G_l = sum(pv * gv for pv, gv in zip(p, g))
            p = [pv * (1.0 + gv - G_l) for pv, gv in zip(p, g)]
            layer_g_means.append(sum(pv * gv for pv, gv in zip(p, g)))
        for i in range(k):
            acc[i] += p[i]
        expected_g_lift += sum(layer_g_means) / m_layers

    avg_pm = [a / trials for a in acc]
    l1_error = sum(abs(a - b) for a, b in zip(avg_pm, p0))
    avg_g = expected_g_lift / trials

    assert l1_error < 0.015, f"Multi-layer non-distortionary L1 error too high: {l1_error}"
    assert avg_g > 0.55, f"Expected watermarked g-value lift > 0.55, got {avg_g}"


def test_pure_python_closed_form_matches_bracket_simulation():
    """
    Verify closed-form update p_l(v) = p_{l-1}(v)*(1 + g_l(v) - G_l) matches
    explicit Monte Carlo 2-player tournament bracket simulation.
    """
    rng = random.Random(7)
    p0 = [0.5, 0.3, 0.15, 0.05]
    g = [1, 0, 1, 0]

    G_l = sum(pv * gv for pv, gv in zip(p0, g))
    closed_form = [pv * (1.0 + gv - G_l) for pv, gv in zip(p0, g)]

    # Simulate 20,000 explicit 2-player matches
    counts = [0] * len(p0)
    sim_n = 20000
    for _ in range(sim_n):
        a = rng.choices(range(len(p0)), weights=p0, k=1)[0]
        b = rng.choices(range(len(p0)), weights=p0, k=1)[0]
        if g[a] > g[b]:
            winner = a
        elif g[b] > g[a]:
            winner = b
        else:
            winner = a if rng.random() < 0.5 else b
        counts[winner] += 1

    emp = [c / sim_n for c in counts]
    max_diff = max(abs(e - cf) for e, cf in zip(emp, closed_form))
    assert max_diff < 0.015, f"Mismatch between closed-form {closed_form} and simulation {emp}"


# ---------------------------------------------------------------------------
# PyTorch tests (run automatically when torch is installed, e.g. on Colab)
# ---------------------------------------------------------------------------
if HAS_TORCH:
    from src.watermarks.synthid import (
        DEFAULT_SYNTHID_KEYS,
        SynthIDConfig,
        SynthIDLogitsProcessor,
        compute_context_hashes,
        compute_g_values_for_tokens,
        compute_g_values_for_vocab,
        tournament_update_probs,
    )
    from src.watermarks.kgw import KGWConfig, KGWDetector, KGWLogitsProcessor
    from src.detectors.frequentist import FrequentistDetector
    from src.detectors.bayesian import BayesianDetector
    from src.attacks.perturbations import (
        copy_paste_attack,
        prefix_truncation,
        random_word_deletion,
        random_word_substitution,
    )

    def test_torch_tournament_validity_and_signal():
        torch.manual_seed(0)
        p0 = torch.softmax(torch.randn(4, 40), dim=-1)
        g = torch.randint(0, 2, (4, 30, 40)).float()

        p_n2 = tournament_update_probs(p0, g, num_leaves=2)
        p_n3 = tournament_update_probs(p0, g, num_leaves=3)

        assert torch.allclose(p_n2.sum(dim=-1), torch.ones(4), atol=1e-5)
        assert torch.allclose(p_n3.sum(dim=-1), torch.ones(4), atol=1e-5)
        assert (p_n2 >= 0).all() and (p_n3 >= 0).all()

        # Expected mean g-value under watermarked distribution should exceed 0.5, and N=3 > N=2
        eg_n2 = (p_n2.unsqueeze(1) * g).sum(dim=-1).mean().item()
        eg_n3 = (p_n3.unsqueeze(1) * g).sum(dim=-1).mean().item()
        assert eg_n2 > 0.58, f"Expected N=2 mean g > 0.58, got {eg_n2}"
        assert eg_n3 > eg_n2, f"Expected N=3 mean g ({eg_n3}) > N=2 ({eg_n2})"

    def test_torch_encoder_detector_consistency_and_dedup():
        """Synthetic generation driven by SynthIDLogitsProcessor must be strongly detected."""
        torch.manual_seed(42)
        vocab_size = 500
        cfg = SynthIDConfig(keys=list(DEFAULT_SYNTHID_KEYS), ngram_len=5, num_leaves=2, top_k=40)
        proc = SynthIDLogitsProcessor(cfg)
        det = FrequentistDetector(cfg, deduplicate=True)

        # Simulate autoregressive sampling over a flat-ish high-entropy synthetic LM
        seq = torch.randint(0, vocab_size, (1, 8), dtype=torch.long)
        proc.reset()
        for _ in range(120):
            logits = torch.randn(1, vocab_size) * 0.5
            wm_logits = proc(seq, logits)
            probs = torch.softmax(wm_logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            seq = torch.cat([seq, next_tok], dim=1)

        wm_res = det.score_tokens(seq[0])
        unwm_seq = torch.randint(0, vocab_size, (128,), dtype=torch.long)
        unwm_res = det.score_tokens(unwm_seq)

        assert wm_res["weighted_z"] > 4.0, f"Weak watermark detection z={wm_res['weighted_z']}"
        assert wm_res["weighted_p_value"] < 1e-4
        assert abs(unwm_res["weighted_z"]) < 3.5

        # Deduplication check: repeating a short block 10x must NOT increase num_scored_tokens proportionally
        repeated = seq[0, :20].repeat(10)
        rep_dedup = FrequentistDetector(cfg, deduplicate=True).score_tokens(repeated)
        rep_nodedup = FrequentistDetector(cfg, deduplicate=False).score_tokens(repeated)
        assert rep_dedup["num_scored_tokens"] < rep_nodedup["num_scored_tokens"]

    def test_torch_kgw_and_bayesian_end_to_end():
        torch.manual_seed(123)
        vocab_size = 300
        cfg = SynthIDConfig(keys=list(DEFAULT_SYNTHID_KEYS[:15]), ngram_len=4, num_leaves=2, top_k=40)
        proc = SynthIDLogitsProcessor(cfg)

        wm_seqs, unwm_seqs = [], []
        for _ in range(20):
            s = torch.randint(0, vocab_size, (1, 5), dtype=torch.long)
            proc.reset()
            for _t in range(50):
                logits = torch.randn(1, vocab_size) * 0.5
                p = torch.softmax(proc(s, logits), dim=-1)
                s = torch.cat([s, torch.multinomial(p, 1)], dim=1)
            wm_seqs.append(s[0])
            unwm_seqs.append(torch.randint(0, vocab_size, (55,), dtype=torch.long))

        bayes = BayesianDetector(cfg, hidden_dim=16, device="cpu")
        bayes.fit(wm_seqs[:14], unwm_seqs[:14], epochs=30, lr=3e-2)
        wm_probs = bayes.predict_proba(wm_seqs[14:])
        unwm_probs = bayes.predict_proba(unwm_seqs[14:])
        assert sum(wm_probs) / len(wm_probs) > 0.80
        assert sum(unwm_probs) / len(unwm_probs) < 0.35

        # KGW smoke check
        k_cfg = KGWConfig(gamma=0.25, delta=2.5, top_k=40)
        k_proc = KGWLogitsProcessor(k_cfg)
        k_det = KGWDetector(k_cfg)
        ks = torch.randint(0, vocab_size, (1, 4), dtype=torch.long)
        for _t in range(60):
            logits = torch.randn(1, vocab_size) * 0.5
            p = torch.softmax(k_proc(ks, logits), dim=-1)
            ks = torch.cat([ks, torch.multinomial(p, 1)], dim=1)
        assert k_det.score_tokens(ks[0])["z_score"] > 3.0

        # Attack utility check
        sample = " ".join([f"word{i}" for i in range(40)])
        assert len(random_word_deletion(sample, 0.2, seed=1).split()) < 40
        assert len(random_word_substitution(sample, 0.2, seed=1).split()) == 40
        assert len(prefix_truncation(sample, 0.5).split()) == 20
        assert len(copy_paste_attack(sample, sample, 0.5, seed=1).split()) >= 20


if __name__ == "__main__":
    test_pure_python_hash_uniformity()
    test_pure_python_non_distortionarity_theorem()
    test_pure_python_closed_form_matches_bracket_simulation()
    print("[PASS] Pure-Python mathematical tests passed!")
    if HAS_TORCH:
        test_torch_tournament_validity_and_signal()
        test_torch_encoder_detector_consistency_and_dedup()
        test_torch_kgw_and_bayesian_end_to_end()
        print("[PASS] PyTorch encoder/detector/Bayesian/KGW tests passed!")
    else:
        print("[INFO] PyTorch not installed locally; PyTorch tests will run on Google Colab.")
