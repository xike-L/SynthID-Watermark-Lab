"""
End-to-End Reproducible Benchmark Suite for SynthID-Text (Nature 2024).

Runs all 4 empirical evaluation pillars:
  1. In-Domain Evaluation (Quality vs Detectability: No-WM vs KGW vs SynthID Mean/Weighted/Bayesian)
  2. Generalization Evaluation (Sequence length scaling + Cross-model GPT-2 vs Qwen2.5 + Cross-domain)
  3. Robustness Evaluation (Random Deletion, Substitution, Copy-Paste Mixing, LLM Paraphrase)
  4. Ablation Study (Tournament depth m, Width N=2 vs 3/4, Context n-gram H, Per-layer signal decay)

Usage:
  # Fast sanity check (~1-2 min on T4/L4 GPU)
  python scripts/run_benchmark.py --mode smoke --output_dir results/smoke

  # Full 4-pillar benchmark (~10-15 min on T4/L4 GPU)
  python scripts/run_benchmark.py --mode full --output_dir results/full
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

# Ensure repo root is importable when invoked as `python scripts/run_benchmark.py`
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.attacks import (
    copy_paste_attack,
    llm_paraphrase_attack,
    random_word_deletion,
    random_word_substitution,
)
from src.detectors import BayesianDetector, FrequentistDetector
from src.eval import (
    compute_detection_metrics,
    compute_distinct_n,
    compute_perplexity,
    plot_ablation,
    plot_generalization,
    plot_robustness,
    plot_roc_and_tradeoff,
)
from src.watermarks import (
    KGWConfig,
    KGWDetector,
    KGWLogitsProcessor,
    SynthIDConfig,
    SynthIDLogitsProcessor,
)
from src.watermarks.synthid import DEFAULT_SYNTHID_KEYS


# Curated multi-domain prompt bank (QA / Science / Essay / Creative) for 100% deterministic offline/online runs
PROMPT_BANK: Dict[str, List[str]] = {
    "Science & Tech": [
        "Explain how public-key cryptography enables secure communication over an untrusted internet.",
        "Describe the key architectural differences between recurrent neural networks and transformers.",
        "How do quantum computers leverage superposition and entanglement to solve specific problems faster?",
        "Explain how lithium-ion batteries store energy and why their capacity degrades over charging cycles.",
        "Describe the physical principles behind how fiber-optic cables transmit data across oceans.",
        "Explain how CRISPR-Cas9 gene editing works and discuss its major medical applications.",
        "How does a modern CPU use branch prediction and out-of-order execution to improve performance?",
        "Explain why deep learning models generalize well despite being heavily over-parameterized.",
        "Describe how GPS satellites calculate a receiver's precise location on Earth.",
        "Explain how convolutional neural networks extract hierarchical features from digital images.",
        "What causes antibiotic resistance in bacteria, and how can hospitals mitigate it?",
        "Describe how consensus algorithms like Raft maintain consistency across distributed servers.",
        "Explain the greenhouse effect and the role of ocean currents in regulating global climate.",
        "How do modern video codecs like H.265 achieve high compression ratios without severe artifacts?",
        "Describe how mRNA vaccines train the human immune system to recognize viral pathogens.",
    ],
    "Open Q&A": [
        "What are the most effective strategies for urban planners to reduce traffic congestion sustainably?",
        "Discuss the pros and cons of remote work for both engineering teams and local economies.",
        "Why did ancient civilizations frequently develop along major river valleys like the Nile and Tigris?",
        "How can universities balance foundational theoretical courses with fast-moving industry skills?",
        "What economic factors influence central banks when deciding whether to raise or lower interest rates?",
        "Explain why sleep deprivation impairs memory consolidation and decision-making abilities.",
        "How has the rise of open-source software transformed enterprise technology development?",
        "What are the main ethical considerations when deploying AI systems in medical diagnostics?",
        "Discuss how supply chain diversification helps companies manage geopolitical disruptions.",
        "Why is biodiversity important for maintaining the stability of agricultural ecosystems?",
        "How do museums preserve ancient textiles and manuscripts against humidity and light damage?",
        "What role do public libraries play in digital literacy and community resilience today?",
        "Discuss the trade-offs between privacy preservation and personalized recommendation systems.",
        "How do renewable microgrids improve energy reliability in remote rural communities?",
        "What lessons can modern project managers learn from large historical infrastructure projects?",
    ],
    "Creative & Narrative": [
        "Write a vivid short story about a lighthouse keeper who discovers an encrypted message washed ashore.",
        "Describe a bustling night market in a futuristic coastal city where robots and artisans trade side by side.",
        "Write an atmospheric opening scene of a detective investigating a vanished painting in a snowy alpine village.",
        "Tell a reflective story about two old friends reuniting on an overnight sleeper train across the mountains.",
        "Describe the first morning of a botanist waking up inside a glass greenhouse on Mars.",
        "Write a gripping scene about an archaeologist unlocking a subterranean library sealed for a thousand years.",
        "Describe a rainy autumn evening inside an antique bookshop where a mysterious diary changes hands.",
        "Write a story about a young violinist preparing for a rooftop concert during a city-wide power outage.",
        "Describe an expedition crossing a frozen archipelago in search of a forgotten meteorological station.",
        "Write a dialogue between a seasoned cartographer and an apprentice mapping an uncharted island.",
        "Tell a story about a clockmaker repairing a centuries-old astronomical timepiece before midnight.",
        "Describe a quiet harbor at dawn as fishing boats depart through thick silver fog.",
        "Write a sci-fi vignette about a deep-space relay operator receiving an unexpected echo from Earth.",
        "Describe an abandoned train station gradually reclaimed by wildflowers and migrating birds.",
        "Write a dramatic scene of a chess grandmaster facing an unconventional opponent in the final round.",
    ],
}


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_lm(model_name: str, device: str):
    """Load causal LM in FP16 on CUDA (or FP32 on CPU) cleanly."""
    print(f"\n[Model] Loading {model_name} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate_texts(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int = 160,
    min_new_tokens: int = 80,
    processor=None,
    temperature: float = 1.0,
    top_k: int = 40,
    batch_size: int = 8,
    desc: str = "Generating",
) -> Tuple[List[str], List[torch.Tensor]]:
    """
    Generate texts and return BOTH decoded continuations and exact generated token IDs.
    When a watermark processor is supplied, temperature/top_k are handled inside the processor.
    """
    device = next(model.parameters()).device
    all_texts: List[str] = []
    all_token_ids: List[torch.Tensor] = []

    use_chat = hasattr(tokenizer, "apply_chat_template") and bool(tokenizer.chat_template)

    for i in tqdm(range(0, len(prompts), batch_size), desc=desc, leave=False):
        batch_prompts = prompts[i : i + batch_size]
        if use_chat:
            formatted = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for p in batch_prompts
            ]
        else:
            formatted = batch_prompts

        enc = tokenizer(formatted, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        prompt_len = enc["input_ids"].shape[1]

        gen_kwargs = dict(
            **enc,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        if processor is not None:
            if hasattr(processor, "reset"):
                processor.reset()
            gen_kwargs["logits_processor"] = LogitsProcessorList([processor])
            gen_kwargs["temperature"] = 1.0
            gen_kwargs["top_k"] = 0
            gen_kwargs["top_p"] = 1.0
        else:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_k"] = top_k
            gen_kwargs["top_p"] = 1.0

        out_ids = model.generate(**gen_kwargs)
        for row in out_ids:
            gen_toks = row[prompt_len:].detach().cpu()
            # Strip trailing pad/eos tokens cleanly
            valid_mask = (gen_toks != tokenizer.pad_token_id) & (gen_toks != tokenizer.eos_token_id)
            if valid_mask.any():
                last_valid = int(torch.where(valid_mask)[0][-1].item()) + 1
                gen_toks = gen_toks[:last_valid]
            text = tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
            all_texts.append(text)
            all_token_ids.append(gen_toks)

    return all_texts, all_token_ids


def encode_texts(texts: List[str], tokenizer) -> List[torch.Tensor]:
    """Re-tokenize texts (used after text-level adversarial attacks)."""
    return [
        tokenizer.encode(t, add_special_tokens=False, return_tensors="pt").squeeze(0)
        for t in texts
    ]


def collect_prompts(n_per_domain: int) -> Tuple[List[str], Dict[str, List[str]]]:
    all_p: List[str] = []
    by_domain: Dict[str, List[str]] = {}
    for dom, plist in PROMPT_BANK.items():
        subset = plist[:n_per_domain]
        by_domain[dom] = subset
        all_p.extend(subset)
    return all_p, by_domain


def main() -> None:
    parser = argparse.ArgumentParser(description="SynthID-Text Full Reproducible Benchmark")
    parser.add_argument("--mode", choices=["smoke", "full"], default="full", help="smoke (~2 min) or full (~12 min)")
    parser.add_argument("--main_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="Primary LLM")
    parser.add_argument("--cross_model", type=str, default="gpt2-medium", help="Cross-model & Oracle PPL LLM")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to save JSON/CSV/PNGs")
    parser.add_argument("--batch_size", type=int, default=6, help="Generation batch size")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    t_start = time.time()
    os.makedirs(args.output_dir, exist_ok=True)
    fig_dir = os.path.join(args.output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== SynthID-Watermark-Lab Benchmark | mode={args.mode} | device={device} ===")

    if args.mode == "smoke":
        n_per_domain = 4      # 12 prompts total
        n_ablation = 8
        n_paraphrase = 6
        max_new = 100
        min_new = 60
        length_grid = [30, 60, 90]
    else:
        n_per_domain = 15     # 45 prompts total (x2 = 90 samples for train/test + cross-domain)
        n_ablation = 24
        n_paraphrase = 20
        max_new = 180
        min_new = 100
        length_grid = [30, 60, 100, 140, 180]

    prompts, prompts_by_domain = collect_prompts(n_per_domain)
    print(f"Loaded {len(prompts)} prompts across {len(prompts_by_domain)} domains.")

    # Standard configs
    synth_cfg = SynthIDConfig(keys=list(DEFAULT_SYNTHID_KEYS), ngram_len=5, num_leaves=2, temperature=1.0, top_k=40)
    kgw_cfg = KGWConfig(gamma=0.25, delta=2.0, temperature=1.0, top_k=40)

    synth_freq = FrequentistDetector(synth_cfg, deduplicate=True)
    kgw_det = KGWDetector(kgw_cfg)

    # =========================================================================
    # Load Primary Model (Qwen2.5-1.5B-Instruct)
    # =========================================================================
    main_model, main_tok = load_lm(args.main_model, device)

    print("\n--- [Exp 1] In-Domain Generation (Unwatermarked / KGW / SynthID-Text) ---")
    unwm_texts, unwm_ids = generate_texts(
        main_model, main_tok, prompts, max_new_tokens=max_new, min_new_tokens=min_new,
        processor=None, temperature=1.0, top_k=40, batch_size=args.batch_size, desc="Unwatermarked"
    )
    kgw_texts, kgw_ids = generate_texts(
        main_model, main_tok, prompts, max_new_tokens=max_new, min_new_tokens=min_new,
        processor=KGWLogitsProcessor(kgw_cfg), batch_size=args.batch_size, desc="KGW (delta=2.0)"
    )
    synth_texts, synth_ids = generate_texts(
        main_model, main_tok, prompts, max_new_tokens=max_new, min_new_tokens=min_new,
        processor=SynthIDLogitsProcessor(synth_cfg), batch_size=args.batch_size, desc="SynthID-Text"
    )

    # Train/Test split (50/50) for Bayesian Detector so evaluation is strictly out-of-sample
    split = len(prompts) // 2
    bayesian_det = BayesianDetector(synth_cfg, hidden_dim=32, device=device)
    print(f"Training Bayesian Detector on {split} watermarked + {split} unwatermarked pairs...")
    bayesian_det.fit(
        watermarked_seqs=synth_ids[:split],
        unwatermarked_seqs=unwm_ids[:split],
        epochs=100,
        lr=2e-2,
        verbose=True,
    )
    bayesian_det.save(os.path.join(args.output_dir, "bayesian_detector.pt"))

    # Score held-out test set for fair comparison across all detectors
    test_synth_ids = synth_ids[split:]
    test_kgw_ids = kgw_ids[split:]
    test_unwm_ids = unwm_ids[split:]

    def eval_synth_all(wm_seq_list, unwm_seq_list):
        wm_res = [synth_freq.score_tokens(s) for s in wm_seq_list]
        unwm_res = [synth_freq.score_tokens(s) for s in unwm_seq_list]
        mean_m = compute_detection_metrics([r["mean_z"] for r in wm_res], [r["mean_z"] for r in unwm_res])
        wmean_m = compute_detection_metrics([r["weighted_z"] for r in wm_res], [r["weighted_z"] for r in unwm_res])
        bayes_wm = bayesian_det.predict_proba(wm_seq_list)
        bayes_unwm = bayesian_det.predict_proba(unwm_seq_list)
        bayes_m = compute_detection_metrics(bayes_wm, bayes_unwm)
        return mean_m, wmean_m, bayes_m, wm_res, unwm_res

    synth_mean_m, synth_wmean_m, synth_bayes_m, wm_freq_raw, unwm_freq_raw = eval_synth_all(
        test_synth_ids, test_unwm_ids
    )
    kgw_m = compute_detection_metrics(
        [kgw_det.score_tokens(s)["z_score"] for s in test_kgw_ids],
        [kgw_det.score_tokens(s)["z_score"] for s in test_unwm_ids],
    )

    # =========================================================================
    # Exp 3 (Part 1): LLM Paraphrase Attack while Main Model is loaded in VRAM
    # =========================================================================
    print("\n--- [Exp 3] Running Robustness Attacks (incl. LLM Paraphrase) ---")
    sub_texts_synth = synth_texts[split : split + n_paraphrase]
    sub_texts_kgw = kgw_texts[split : split + n_paraphrase]
    sub_texts_unwm = unwm_texts[split : split + n_paraphrase]

    para_synth = llm_paraphrase_attack(sub_texts_synth, main_model, main_tok, max_new_tokens=max_new)
    para_kgw = llm_paraphrase_attack(sub_texts_kgw, main_model, main_tok, max_new_tokens=max_new)

    rob_results: Dict = {
        "deletion": {"ratios": [0.0, 0.1, 0.2, 0.3, 0.4], "auroc": {}},
        "substitution": {"ratios": [0.0, 0.1, 0.2, 0.3, 0.4], "auroc": {}},
        "semantic_attacks": {},
    }

    for atk_name, atk_fn in [("deletion", random_word_deletion), ("substitution", random_word_substitution)]:
        ratios = rob_results[atk_name]["ratios"]
        for m_name in ["KGW (delta=2.0)", "SynthID (Mean)", "SynthID (Weighted)", "SynthID (Bayesian)"]:
            rob_results[atk_name]["auroc"][m_name] = []

        unwm_retok = encode_texts(unwm_texts[split:], main_tok)
        for r in ratios:
            atk_s_ids = encode_texts([atk_fn(t, ratio=r, seed=args.seed + j) for j, t in enumerate(synth_texts[split:])], main_tok)
            atk_k_ids = encode_texts([atk_fn(t, ratio=r, seed=args.seed + j) for j, t in enumerate(kgw_texts[split:])], main_tok)
            sm, sw, sb, _, _ = eval_synth_all(atk_s_ids, unwm_retok)
            km = compute_detection_metrics(
                [kgw_det.score_tokens(s)["z_score"] for s in atk_k_ids],
                [kgw_det.score_tokens(s)["z_score"] for s in unwm_retok],
            )
            rob_results[atk_name]["auroc"]["KGW (delta=2.0)"].append(km["auroc"])
            rob_results[atk_name]["auroc"]["SynthID (Mean)"].append(sm["auroc"])
            rob_results[atk_name]["auroc"]["SynthID (Weighted)"].append(sw["auroc"])
            rob_results[atk_name]["auroc"]["SynthID (Bayesian)"].append(sb["auroc"])

    # Copy-Paste (50% & 30% watermark) + LLM Paraphrase
    unwm_sub_ids = encode_texts(sub_texts_unwm, main_tok)
    for cp_ratio, label in [(0.5, "Copy-Paste (50%)"), (0.3, "Copy-Paste (30%)")]:
        cp_s_ids = encode_texts(
            [copy_paste_attack(w, h, watermark_ratio=cp_ratio, seed=args.seed + j)
             for j, (w, h) in enumerate(zip(sub_texts_synth, sub_texts_unwm))],
            main_tok,
        )
        cp_k_ids = encode_texts(
            [copy_paste_attack(w, h, watermark_ratio=cp_ratio, seed=args.seed + j)
             for j, (w, h) in enumerate(zip(sub_texts_kgw, sub_texts_unwm))],
            main_tok,
        )
        sm, sw, sb, _, _ = eval_synth_all(cp_s_ids, unwm_sub_ids)
        km = compute_detection_metrics(
            [kgw_det.score_tokens(s)["z_score"] for s in cp_k_ids],
            [kgw_det.score_tokens(s)["z_score"] for s in unwm_sub_ids],
        )
        rob_results["semantic_attacks"][label] = {
            "KGW (delta=2.0)": {"auroc": km["auroc"], "tpr_at_1fpr": km["tpr_at_1fpr"]},
            "SynthID (Mean)": {"auroc": sm["auroc"], "tpr_at_1fpr": sm["tpr_at_1fpr"]},
            "SynthID (Weighted)": {"auroc": sw["auroc"], "tpr_at_1fpr": sw["tpr_at_1fpr"]},
            "SynthID (Bayesian)": {"auroc": sb["auroc"], "tpr_at_1fpr": sb["tpr_at_1fpr"]},
        }

    # Paraphrase scores
    para_s_ids = encode_texts(para_synth, main_tok)
    para_k_ids = encode_texts(para_kgw, main_tok)
    sm_p, sw_p, sb_p, _, _ = eval_synth_all(para_s_ids, unwm_sub_ids)
    km_p = compute_detection_metrics(
        [kgw_det.score_tokens(s)["z_score"] for s in para_k_ids],
        [kgw_det.score_tokens(s)["z_score"] for s in unwm_sub_ids],
    )
    rob_results["semantic_attacks"]["LLM Paraphrase"] = {
        "KGW (delta=2.0)": {"auroc": km_p["auroc"], "tpr_at_1fpr": km_p["tpr_at_1fpr"]},
        "SynthID (Mean)": {"auroc": sm_p["auroc"], "tpr_at_1fpr": sm_p["tpr_at_1fpr"]},
        "SynthID (Weighted)": {"auroc": sw_p["auroc"], "tpr_at_1fpr": sw_p["tpr_at_1fpr"]},
        "SynthID (Bayesian)": {"auroc": sb_p["auroc"], "tpr_at_1fpr": sb_p["tpr_at_1fpr"]},
    }

    # =========================================================================
    # Exp 4: Ablation Studies (Depth m, Width N, n-gram H, Context Masking)
    # =========================================================================
    print("\n--- [Exp 4] Running Ablation Studies ---")
    abl_prompts = prompts[:n_ablation]
    abl_unwm_ids = unwm_ids[:n_ablation]
    abl_unwm_texts = unwm_texts[:n_ablation]

    # 4a. Depth m
    depth_values = [1, 5, 10, 20, 30]
    depth_auroc, depth_tpr1 = [], []
    for m_val in depth_values:
        cfg_m = SynthIDConfig(keys=list(DEFAULT_SYNTHID_KEYS[:m_val]), ngram_len=5, num_leaves=2)
        det_m = FrequentistDetector(cfg_m, deduplicate=True)
        _, ids_m = generate_texts(
            main_model, main_tok, abl_prompts, max_new_tokens=max_new, min_new_tokens=min_new,
            processor=SynthIDLogitsProcessor(cfg_m), batch_size=args.batch_size, desc=f"Ablation m={m_val}"
        )
        res = compute_detection_metrics(
            [det_m.score_tokens(s)["weighted_z"] for s in ids_m],
            [det_m.score_tokens(s)["weighted_z"] for s in abl_unwm_ids],
        )
        depth_auroc.append(res["auroc"])
        depth_tpr1.append(res["tpr_at_1fpr"])

    # 4b. Width N (Non-distortionary N=2 vs Distortionary N=3, 4) -> store texts to compute Oracle PPL next
    width_values = [2, 3, 4]
    width_auroc = []
    width_texts_map: Dict[int, List[str]] = {}
    for n_val in width_values:
        cfg_n = SynthIDConfig(keys=list(DEFAULT_SYNTHID_KEYS), ngram_len=5, num_leaves=n_val)
        det_n = FrequentistDetector(cfg_n, deduplicate=True)
        txt_n, ids_n = generate_texts(
            main_model, main_tok, abl_prompts, max_new_tokens=max_new, min_new_tokens=min_new,
            processor=SynthIDLogitsProcessor(cfg_n), batch_size=args.batch_size, desc=f"Ablation N={n_val}"
        )
        width_texts_map[n_val] = txt_n
        res = compute_detection_metrics(
            [det_n.score_tokens(s)["weighted_z"] for s in ids_n],
            [det_n.score_tokens(s)["weighted_z"] for s in abl_unwm_ids],
        )
        width_auroc.append(res["auroc"])

    # 4c. Context n-gram length H in {2, 3, 5}
    ngram_values = [2, 3, 5]
    ngram_clean, ngram_sub20 = [], []
    abl_unwm_retok = encode_texts(abl_unwm_texts, main_tok)
    for ng in ngram_values:
        cfg_ng = SynthIDConfig(keys=list(DEFAULT_SYNTHID_KEYS), ngram_len=ng, num_leaves=2)
        det_ng = FrequentistDetector(cfg_ng, deduplicate=True)
        txt_ng, ids_ng = generate_texts(
            main_model, main_tok, abl_prompts, max_new_tokens=max_new, min_new_tokens=min_new,
            processor=SynthIDLogitsProcessor(cfg_ng), batch_size=args.batch_size, desc=f"Ablation ngram={ng}"
        )
        clean_res = compute_detection_metrics(
            [det_ng.score_tokens(s)["weighted_z"] for s in ids_ng],
            [det_ng.score_tokens(s)["weighted_z"] for s in abl_unwm_ids],
        )
        sub_ids_ng = encode_texts(
            [random_word_substitution(t, ratio=0.2, seed=args.seed + j) for j, t in enumerate(txt_ng)],
            main_tok,
        )
        sub_res = compute_detection_metrics(
            [det_ng.score_tokens(s)["weighted_z"] for s in sub_ids_ng],
            [det_ng.score_tokens(s)["weighted_z"] for s in abl_unwm_retok],
        )
        ngram_clean.append(clean_res["auroc"])
        ngram_sub20.append(sub_res["auroc"])

    # 4d. Per-layer empirical g-value decay
    wm_layer_mat = np.array([r["per_layer_means"] for r in wm_freq_raw if len(r["per_layer_means"]) == synth_cfg.num_layers])
    unwm_layer_mat = np.array([r["per_layer_means"] for r in unwm_freq_raw if len(r["per_layer_means"]) == synth_cfg.num_layers])
    per_layer_g = {
        "watermarked": wm_layer_mat.mean(axis=0).tolist() if len(wm_layer_mat) else [0.5] * synth_cfg.num_layers,
        "unwatermarked": unwm_layer_mat.mean(axis=0).tolist() if len(unwm_layer_mat) else [0.5] * synth_cfg.num_layers,
    }

    # Free Primary Model VRAM before loading Cross/Oracle Model
    del main_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # =========================================================================
    # Load Cross-Model / Independent Oracle LM (GPT-2-Medium)
    # =========================================================================
    cross_model, cross_tok = load_lm(args.cross_model, device)

    print("\n--- Computing Independent Oracle Perplexity & Distinct-N ---")
    quality_results = {
        "Unwatermarked": {
            **compute_perplexity(unwm_texts, cross_model, cross_tok),
            "distinct_2": compute_distinct_n(unwm_texts, n=2),
            "distinct_3": compute_distinct_n(unwm_texts, n=3),
        },
        "KGW (delta=2.0)": {
            **compute_perplexity(kgw_texts, cross_model, cross_tok),
            "distinct_2": compute_distinct_n(kgw_texts, n=2),
            "distinct_3": compute_distinct_n(kgw_texts, n=3),
        },
        "SynthID-Text": {
            **compute_perplexity(synth_texts, cross_model, cross_tok),
            "distinct_2": compute_distinct_n(synth_texts, n=2),
            "distinct_3": compute_distinct_n(synth_texts, n=3),
        },
    }
    width_ppls = [compute_perplexity(width_texts_map[n], cross_model, cross_tok)["mean_ppl"] for n in width_values]

    # =========================================================================
    # Exp 2: Generalization (Length Scaling + Cross-Domain + Cross-Model GPT-2)
    # =========================================================================
    print("\n--- [Exp 2] Running Generalization Experiments ---")
    length_scaling = {"lengths": length_grid, "auroc": {
        "KGW (delta=2.0)": [],
        "SynthID (Mean)": [],
        "SynthID (Weighted)": [],
        "SynthID (Bayesian)": [],
    }}
    for L in length_grid:
        s_trunc = [s[:L] for s in test_synth_ids]
        k_trunc = [s[:L] for s in test_kgw_ids]
        u_trunc = [s[:L] for s in test_unwm_ids]
        sm, sw, sb, _, _ = eval_synth_all(s_trunc, u_trunc)
        km = compute_detection_metrics(
            [kgw_det.score_tokens(s)["z_score"] for s in k_trunc],
            [kgw_det.score_tokens(s)["z_score"] for s in u_trunc],
        )
        length_scaling["auroc"]["KGW (delta=2.0)"].append(km["auroc"])
        length_scaling["auroc"]["SynthID (Mean)"].append(sm["auroc"])
        length_scaling["auroc"]["SynthID (Weighted)"].append(sw["auroc"])
        length_scaling["auroc"]["SynthID (Bayesian)"].append(sb["auroc"])

    # Cross-domain breakdown on Primary Model
    cross_eval: Dict[str, Dict] = {}
    cursor = 0
    for dom, d_prompts in prompts_by_domain.items():
        cnt = len(d_prompts)
        d_s = synth_ids[cursor : cursor + cnt]
        d_k = kgw_ids[cursor : cursor + cnt]
        d_u = unwm_ids[cursor : cursor + cnt]
        cursor += cnt
        sm, sw, sb, _, _ = eval_synth_all(d_s, d_u)
        km = compute_detection_metrics(
            [kgw_det.score_tokens(s)["z_score"] for s in d_k],
            [kgw_det.score_tokens(s)["z_score"] for s in d_u],
        )
        cross_eval[dom] = {
            "KGW (delta=2.0)": {"auroc": km["auroc"], "tpr_at_1fpr": km["tpr_at_1fpr"]},
            "SynthID (Mean)": {"auroc": sm["auroc"], "tpr_at_1fpr": sm["tpr_at_1fpr"]},
            "SynthID (Weighted)": {"auroc": sw["auroc"], "tpr_at_1fpr": sw["tpr_at_1fpr"]},
            "SynthID (Bayesian)": {"auroc": sb["auroc"], "tpr_at_1fpr": sb["tpr_at_1fpr"]},
        }

    # Cross-Model Generation on GPT-2-Medium (zero-shot transfer of Bayesian detector trained on Qwen2.5!)
    cm_prompts = prompts[:n_ablation]
    _, cm_unwm_ids = generate_texts(
        cross_model, cross_tok, cm_prompts, max_new_tokens=max_new, min_new_tokens=min_new,
        processor=None, temperature=1.0, top_k=40, batch_size=args.batch_size, desc="GPT2 Unwatermarked"
    )
    _, cm_kgw_ids = generate_texts(
        cross_model, cross_tok, cm_prompts, max_new_tokens=max_new, min_new_tokens=min_new,
        processor=KGWLogitsProcessor(kgw_cfg), batch_size=args.batch_size, desc="GPT2 KGW"
    )
    _, cm_synth_ids = generate_texts(
        cross_model, cross_tok, cm_prompts, max_new_tokens=max_new, min_new_tokens=min_new,
        processor=SynthIDLogitsProcessor(synth_cfg), batch_size=args.batch_size, desc="GPT2 SynthID"
    )
    cm_sm, cm_sw, cm_sb, _, _ = eval_synth_all(cm_synth_ids, cm_unwm_ids)
    cm_km = compute_detection_metrics(
        [kgw_det.score_tokens(s)["z_score"] for s in cm_kgw_ids],
        [kgw_det.score_tokens(s)["z_score"] for s in cm_unwm_ids],
    )
    cross_eval[f"Cross-Model\n({args.cross_model})"] = {
        "KGW (delta=2.0)": {"auroc": cm_km["auroc"], "tpr_at_1fpr": cm_km["tpr_at_1fpr"]},
        "SynthID (Mean)": {"auroc": cm_sm["auroc"], "tpr_at_1fpr": cm_sm["tpr_at_1fpr"]},
        "SynthID (Weighted)": {"auroc": cm_sw["auroc"], "tpr_at_1fpr": cm_sw["tpr_at_1fpr"]},
        "SynthID (Bayesian)": {"auroc": cm_sb["auroc"], "tpr_at_1fpr": cm_sb["tpr_at_1fpr"]},
    }

    # =========================================================================
    # Aggregate, Save JSON / Summary CSV / Publication Plots
    # =========================================================================
    full_results = {
        "meta": {
            "mode": args.mode,
            "main_model": args.main_model,
            "cross_model": args.cross_model,
            "device": device,
            "num_prompts": len(prompts),
            "elapsed_sec": round(time.time() - t_start, 2),
        },
        "in_domain": {
            "detectors": {
                "KGW (delta=2.0)": kgw_m,
                "SynthID (Mean)": synth_mean_m,
                "SynthID (Weighted)": synth_wmean_m,
                "SynthID (Bayesian)": synth_bayes_m,
            },
            "quality": quality_results,
        },
        "generalization": {
            "length_scaling": length_scaling,
            "cross_eval": cross_eval,
        },
        "robustness": rob_results,
        "ablation": {
            "depth_m": {"values": depth_values, "weighted_auroc": depth_auroc, "weighted_tpr1": depth_tpr1},
            "num_leaves": {"values": width_values, "auroc": width_auroc, "ppl": width_ppls},
            "ngram_len": {"values": ngram_values, "clean_auroc": ngram_clean, "sub20_auroc": ngram_sub20},
            "per_layer_g_means": per_layer_g,
        },
        "sample_outputs": [
            {
                "prompt": prompts[0],
                "unwatermarked": unwm_texts[0],
                "kgw": kgw_texts[0],
                "synthid": synth_texts[0],
            }
        ],
    }

    json_path = os.path.join(args.output_dir, "benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)

    # Export clean summary table CSV for Report & README
    rows = []
    for method, m_res in full_results["in_domain"]["detectors"].items():
        q_key = "KGW (delta=2.0)" if "KGW" in method else "SynthID-Text"
        rows.append({
            "Method": method,
            "AUROC": round(m_res["auroc"], 4),
            "TPR@1%FPR": round(m_res["tpr_at_1fpr"], 4),
            "TPR@5%FPR": round(m_res["tpr_at_5fpr"], 4),
            "Best_F1": round(m_res["best_f1"], 4),
            "Oracle_PPL": round(quality_results[q_key]["mean_ppl"], 2),
            "Distinct_2": round(quality_results[q_key]["distinct_2"], 4),
        })
    rows.insert(0, {
        "Method": "Unwatermarked (Baseline)",
        "AUROC": 0.5000,
        "TPR@1%FPR": 0.0100,
        "TPR@5%FPR": 0.0500,
        "Best_F1": 0.0000,
        "Oracle_PPL": round(quality_results["Unwatermarked"]["mean_ppl"], 2),
        "Distinct_2": round(quality_results["Unwatermarked"]["distinct_2"], 4),
    })
    df_summary = pd.DataFrame(rows)
    csv_path = os.path.join(args.output_dir, "in_domain_summary.csv")
    df_summary.to_csv(csv_path, index=False)

    # Render all 4 publication-grade PNG figures
    plot_roc_and_tradeoff(full_results["in_domain"], os.path.join(fig_dir, "fig1_roc_and_tradeoff.png"))
    plot_generalization(full_results["generalization"], os.path.join(fig_dir, "fig2_generalization.png"))
    plot_robustness(full_results["robustness"], os.path.join(fig_dir, "fig3_robustness.png"))
    plot_ablation(full_results["ablation"], os.path.join(fig_dir, "fig4_ablation.png"))

    print("\n================ IN-DOMAIN SUMMARY ================")
    print(df_summary.to_string(index=False))
    print(f"\nAll results & 4 figures saved to: {os.path.abspath(args.output_dir)}")
    print(f"Total elapsed time: {full_results['meta']['elapsed_sec']}s")


if __name__ == "__main__":
    main()
