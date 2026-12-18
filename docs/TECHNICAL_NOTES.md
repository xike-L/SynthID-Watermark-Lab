# Technical Notes: SynthID-Watermark-Lab

This document summarizes the mathematical derivations and engineering design decisions behind `SynthID-Watermark-Lab`.

---

## 1. Closed-Form Tournament Sampling & Non-Distortionarity Proof

Let $p_{\ell-1} \in \Delta(V)$ denote the token probability distribution entering tournament layer $\ell \in \{1, \dots, m\}$, and let $g_\ell(v) \in \{0, 1\} \stackrel{\text{i.i.d.}}{\sim} \text{Bernoulli}(0.5)$ denote the layer-$\ell$ pseudorandom watermarking score for token $v$. Define $G_\ell = \sum_{u \in V} p_{\ell-1}(u)\,g_\ell(u)$.

In a binary tournament ($N=2$) where two candidates are drawn independently from $p_{\ell-1}$ and the higher $g_\ell$ wins (with ties broken uniformly at random):
- If $g_\ell(v) = 1$, token $v$ wins with probability $p_{\ell-1}(v)\big(2(1 - G_\ell) + G_\ell\big) = p_{\ell-1}(v)(2 - G_\ell)$.
- If $g_\ell(v) = 0$, token $v$ wins with probability $p_{\ell-1}(v)(1 - G_\ell)$.

Both cases unify into the exact closed-form vectorized update implemented in `src/watermarks/synthid.py`:
$$p_\ell(v) = p_{\ell-1}(v)\big(1 + g_\ell(v) - G_\ell\big)$$

Taking expectation over $g_\ell \sim \text{Bernoulli}(0.5)$ yields single-token non-distortionarity:
$$\mathbb{E}_{g_\ell}[p_\ell(v)] = p_{\ell-1}(v)\Big(1 + \frac{1}{2} - \frac{1}{2}\sum_{u \in V} p_{\ell-1}(u)\Big) = p_{\ell-1}(v)$$

By induction over $\ell = 1, \dots, m$, $\mathbb{E}[p_m(v)] = p_0(v)$. For general $N \ge 2$ competitors per match, letting $q_0 = 1 - G_\ell$:
$$p_\ell(v) = \begin{cases} p_{\ell-1}(v)\,\sum_{j=0}^{N-1} q_0^j, & g_\ell(v) = 1 \\ p_{\ell-1}(v)\,q_0^{N-1}, & g_\ell(v) = 0 \end{cases}$$
where $N \ge 3$ trades distribution fidelity for stronger statistical watermark lift (verified empirically in `results/full/figures/fig4_ablation.png`, where Oracle PPL rises from `20.83` at $N=2$ to `42.46` at $N=3$ and `65.91` at $N=4$).

---

## 2. Key Engineering Decisions

### 2.1 Pre-Tournament Temperature & Top-$k$/Top-$p$ Filtering
In Hugging Face `model.generate()`, external warpers (temperature scaling, top-$k$, top-$p$) run *after* custom `LogitsProcessor` instances and would distort $p_m$. `SynthIDLogitsProcessor` applies temperature scaling and top-$k$/top-$p$ truncation *before* tournament sampling, while `generate()` is called with `temperature=1.0, top_k=0, top_p=1.0`. Evaluating $g$-values exclusively on the active top-$k$ candidate set also reduces per-step complexity from $O(m \cdot |V|)$ to $O(m \cdot k)$ (>3,000× speedup on Qwen's 150k vocabulary).

### 2.2 Cross-Device Deterministic 64-Bit Hashing
Because Python's built-in `hash()` is randomized per process and `torch.Generator` streams diverge between CPU and CUDA backends, `src/watermarks/synthid.py` implements an explicit 64-bit integer avalanche mixer (`_mix64_tensor`) using signed `int64`-safe odd multipliers. Scalar keys are cast to `torch.int64` tensors prior to multiplication to guarantee identical bit-exact $g$-value matrices across GPU generation and CPU offline detection.

### 2.3 Sequence-Level Context Repetition Masking
When an $n$-gram context recurs within a sequence, reusing the same seed repeatedly biases the same token and breaks sequence-level unbiasedness. Both generation (`_seen_hashes`) and detection (`compute_dedup_mask`) skip repeated context hashes, preserving i.i.d. null variance for analytical $z$-scores and $p$-values.

### 2.4 Layer-Wise Signal Decay & Bayesian Scoring
Each tournament layer consumes part of the token distribution's remaining entropy; empirically, $\mathbb{E}[g_\ell]$ decays monotonically from `0.657` (Layer 2) to `0.529` (Layer 29). Consequently, both linearly decaying **Weighted Mean** scoring and the trainable **Bayesian Neural Detector** (`src/detectors/bayesian.py`) consistently outperform unweighted Mean scoring on short texts, heavy word deletion/substitution, and LLM paraphrase attacks.
