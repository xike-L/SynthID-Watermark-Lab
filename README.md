# SynthID-Watermark-Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Nature 2024](https://img.shields.io/badge/Paper-Nature%202024%20SynthID--Text-green.svg)](https://www.nature.com/articles/s41586-024-08025-4)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xike-L/SynthID-Watermark-Lab/blob/main/notebooks/colab_quickstart.ipynb)

> A from-scratch PyTorch reproduction, 4-pillar empirical benchmark, and interactive forensics studio for **SynthID-Text** (*"Scalable watermarking for identifying large language model outputs"*, Dathathri et al., *Nature* 2024), systematically benchmarked against **KGW Red-Green List** (*ICML* 2023) on `Qwen2.5-1.5B-Instruct` and `GPT-2-Medium`.

---

## Highlights

- **From-Scratch Mathematical Implementation** (no black-box wrapper):
  - Exact closed-form vectorized **Tournament Sampling** (`src/watermarks/synthid.py`):
    $$p_\ell(v) = p_{\ell-1}(v)\Big(1 + g_\ell(v) - \sum_{u \in V} p_{\ell-1}(u) g_\ell(u)\Big)$$
    supporting both **strictly non-distortionary** binary tournaments ($N=2$, verified by exact $2^k$ analytical enumeration to $L_1 < 10^{-12}$) and **distortionary** $N$-way tournaments ($N \ge 3$).
  - **Top-$k$ Candidate Complexity Optimization**: evaluates deterministic 64-bit hashes only over active top-$k$ candidates, reducing per-step overhead from $O(m \cdot |V|)$ to $O(m \cdot k)$ (>3,000× speedup on Qwen's 150k vocab).
  - **Context Repetition Masking** ($n$-gram deduplication) at both generation and detection time to preserve sequence-level unbiasedness and prevent false-positive inflation.
- **Dual Detection Paradigm**:
  - **Training-Free Frequentist Detector** (`Mean Score` & linearly decaying `Weighted Mean Score` with exact analytical $z$-score / $p$-value).
  - **Trainable Bayesian Neural Detector** (`src/detectors/bayesian.py`) modeling layer-wise log-odds and cross-layer interactions to output calibrated posterior probabilities $P(\mathcal{w} \mid x)$.
- **4-Pillar Reproducible Benchmark (`scripts/run_benchmark.py`)**: In-Domain Quality vs. Detectability, Length/Domain/Cross-Model Generalization, Adversarial Robustness (incl. **LLM Paraphrase**), and 4 Ablation Studies.
- **Interactive Gradio Forensics Studio (`app/demo.py`)**: Real-time generation, attack simulator, statistical verdict dashboard, and **Token-Level Watermark Heatmap**.

---

## Architecture

```mermaid
flowchart LR
    P["Prompt"] --> LM["LLM Logits"]
    LM --> F["Temp / Top-k Filter -> p_0"]
    F --> C{"Repeated n-gram?"}
    C -- "Yes (Non-distortionary Mask)" --> S["Sample Token x_t"]
    C -- "No" --> T["m-Layer Closed-Form Tournament Sampling"]
    K["Secret Keys + Context Hash"] --> T
    T --> S
    S --> ATK["Optional Attacks (Del / Sub / Copy-Paste / LLM Paraphrase)"]
    ATK --> DET["Detectors: Frequentist (Mean / Weighted) & Bayesian Net"]
    DET --> OUT["AUROC / TPR@1%FPR / p-value / Token Heatmap"]
```

---

## Benchmark Results (NVIDIA L4 GPU, `Qwen/Qwen2.5-1.5B-Instruct` & `gpt2-medium`)

### 1. In-Domain Quality vs. Detectability
Evaluated on 45 multi-domain prompts (`Science & Tech`, `Open Q&A`, `Creative & Narrative`); Oracle Perplexity scored independently by `gpt2-medium`.

| Method | AUROC ↑ | TPR@1%FPR ↑ | TPR@5%FPR ↑ | Mean $z$ / Prob (WM vs UnWM) | Oracle PPL ↓ | Distinct-2 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Unwatermarked (Baseline) | 0.5000 | 0.0100 | 0.0500 | — | 24.38 | 0.9243 |
| KGW ($\gamma=0.25, \delta=2.0$) | 1.0000 | 1.0000 | 1.0000 | $z$: `8.42` vs `0.05` | **28.31** (+16.1%) | 0.9236 |
| SynthID-Text (Mean) | 1.0000 | 1.0000 | 1.0000 | $z$: `12.07` vs `-0.22` | **22.74** (Lossless) | 0.9145 |
| SynthID-Text (Weighted Mean) | 1.0000 | 1.0000 | 1.0000 | $z$: **`13.03`** vs `-0.18` | **22.74** (Lossless) | 0.9145 |
| **SynthID-Text (Bayesian)** | **1.0000** | **1.0000** | **1.0000** | $P$: **`0.9999`** vs `0.0005` | **22.74** (Lossless) | **0.9145** |

> **Key Takeaway**: While KGW degrades independent Oracle PPL by **+16.1%** (`24.38 → 28.31`), non-distortionary **SynthID-Text ($N=2$)** preserves full fluency (`22.74`) while achieving higher statistical separation ($z = 13.03$ vs. $8.42$).

![In-Domain ROC and Quality Preservation](results/full/figures/fig1_roc_and_tradeoff.png)

---

### 2. Generalization (Sequence Length, Multi-Domain & Zero-Shot Cross-Model)
- **Short-Text Scaling**: At just **30 tokens**, SynthID Weighted reaches **0.9641 AUROC** (vs. Mean 0.9546); at **60 tokens**, Weighted & Bayesian reach **0.9981 AUROC**; at **≥100 tokens**, all achieve **1.0000 AUROC**.
- **Zero-Shot Cross-Model Transfer**: The Bayesian detector trained exclusively on `Qwen2.5-1.5B-Instruct` transfers zero-shot to `gpt2-medium` with **1.0000 AUROC** and **1.0000 TPR@1%FPR**.

![Generalization Results](results/full/figures/fig2_generalization.png)

---

### 3. Adversarial Robustness (Deletion, Substitution, Copy-Paste & LLM Paraphrase)

| Attack Scenario | KGW ($\delta=2.0$) | SynthID (Mean) | SynthID (Weighted) | SynthID (Bayesian) |
| :--- | :---: | :---: | :---: | :---: |
| Random Deletion (30%) | 0.9962 | 0.9716 | **0.9943** | 0.9830 |
| Random Deletion (40%) | 0.9924 | 0.8526 | 0.8544 | **0.9395** (+8.7 pts vs Mean) |
| Random Substitution (30%) | 0.9924 | 0.9887 | **0.9924** | **0.9924** |
| Random Substitution (40%) | 0.9887 | 0.8261 | **0.8771** (+5.1 pts vs Mean) | 0.8412 |
| Copy-Paste Mixing (50% WM) — TPR@1% | 0.9000 | **0.9500** | **0.9500** | 0.9000 (AUROC **0.9775**) |
| **LLM Paraphrase Attack** (AUROC) | 0.5800 | 0.6625 | 0.6300 | **0.7125** (**+13.3 pts vs KGW**) |

![Adversarial Robustness Results](results/full/figures/fig3_robustness.png)

---

### 4. Ablation Studies (Depth $m$, Width $N$, $n$-gram $H$, & Layer-wise Decay)
- **Non-distortionary ($N=2$) vs. Distortionary ($N=3, 4$)**: Increasing tournament width causes Oracle PPL to jump sharply (`20.83 → 42.46 → 65.91`), empirically confirming *Nature* 2024's non-distortion theorem.
- **Empirical Layer-wise Signal Decay (`fig4d`)**: Observed $\mathbb{E}[g_\ell]$ decays monotonically from **0.657** (Layer 2) down to **0.529** (Layer 29) as remaining token entropy is consumed—directly explaining why Weighted Mean and Bayesian detectors outperform unweighted Mean Score.

![Ablation Studies](results/full/figures/fig4_ablation.png)

---

## Interactive Forensics Studio (Gradio Demo)

### Clean SynthID-Text ($z=10.38, p=1.59\times10^{-25}$) & Cross-Lingual Chinese ($z=9.90, p=2.15\times10^{-23}$)
| English Clean Watermark | Cross-Lingual Chinese Watermark |
| :---: | :---: |
| ![English Clean Demo](results/demo/demo_1_synthid_clean.png) | ![Chinese Demo](results/demo/demo_3_synthid_chinese.png) |

### 20% Word Substitution Survival ($p=4.07\times10^{-6}$) vs. Low-Entropy Boundary (`UNDETECTED`)
| 20% Substitution Attack (Survives!) | Low-Entropy Counting Boundary (`1,2,...,50`) |
| :---: | :---: |
| ![Attack Demo](results/demo/demo_2_synthid_attack20.png) | ![Low Entropy Limit](results/demo/demo_4_low_entropy_limit.png) |

---

## Repository Structure

```text
SynthID-Watermark-Lab/
├── README.md
├── requirements.txt
├── src/
│   ├── watermarks/
│   │   ├── synthid.py            # Vectorized Tournament Sampling + Context Masking
│   │   └── kgw.py                # KGW Red-Green List baseline (ICML 2023)
│   ├── detectors/
│   │   ├── frequentist.py        # Mean & Weighted Mean detectors + p-value + token scores
│   │   └── bayesian.py           # PyTorch Bayesian watermark classifier
│   ├── attacks/
│   │   └── perturbations.py      # Deletion, Substitution, Truncation, Copy-Paste, LLM Paraphrase
│   └── eval/
│       ├── metrics.py            # AUROC, TPR@1%FPR, Best F1, Oracle PPL, Distinct-N
│       └── plots.py              # 300-DPI publication figures
├── scripts/
│   └── run_benchmark.py          # End-to-end 4-pillar benchmark runner
├── app/
│   └── demo.py                   # Gradio interactive studio with token-level heatmap
├── notebooks/
│   └── colab_quickstart.ipynb    # One-click Google Colab GPU notebook
├── results/
│   ├── full/                     # Saved benchmark JSON, summary CSV & 4 publication PNGs
│   └── demo/                     # Interactive Gradio forensics screenshots
├── tests/
│   └── test_math_and_core.py     # Exact Theorem 1 unbiasedness & PyTorch unit tests
└── docs/
    └── TECHNICAL_NOTES.md        # Mathematical derivations & engineering design notes
```

---

## Quick Start

### 1. One-Click Google Colab (T4 / L4 GPU)
Click the **Open in Colab** badge at the top (or open [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb)), select a **T4** or **L4** GPU runtime, and run all cells.

### 2. Run Locally
```bash
git clone https://github.com/xike-L/SynthID-Watermark-Lab.git
cd SynthID-Watermark-Lab
pip install -r requirements.txt

# 1) Verify mathematical unbiasedness & PyTorch unit tests (6/6 pass)
pytest -v tests/test_math_and_core.py

# 2) Full 4-pillar benchmark (~10-14 min on L4/T4 GPU)
python scripts/run_benchmark.py --mode full --output_dir results/full

# 3) Launch interactive Gradio forensics demo
python app/demo.py --model Qwen/Qwen2.5-1.5B-Instruct --share
```

---

## References
1. Dathathri et al., *"Scalable watermarking for identifying large language model outputs"*, **Nature** 634, 818–823 (2024).
2. Kirchenbauer et al., *"A Watermark for Large Language Models"*, **ICML** (2023).
3. Gloaguen et al., *"Watermarking Diffusion Language Models"*, **ICLR** (2026).
