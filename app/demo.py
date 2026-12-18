"""
Interactive Gradio Web Demo for SynthID-Watermark-Lab.

Features:
1. Side-by-side LLM generation: Unwatermarked vs KGW Baseline vs SynthID-Text (Tournament Sampling)
2. Interactive Adversarial Attack Simulator (Word Deletion / Substitution / Truncation)
3. Real-time Statistical Detection Dashboard (Mean Score, Weighted Mean, z-score, p-value, KGW z-score)
4. Token-Level Watermark Heatmap Visualization (makes the invisible watermark visually inspectable!)

Run locally or on Google Colab (with --share for a public demo URL):
  python app/demo.py --model Qwen/Qwen2.5-1.5B-Instruct --share
"""

from __future__ import annotations

import argparse
import html
import os
import sys
from typing import List, Tuple

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.attacks import prefix_truncation, random_word_deletion, random_word_substitution
from src.detectors import FrequentistDetector
from src.watermarks import (
    KGWConfig,
    KGWDetector,
    KGWLogitsProcessor,
    SynthIDConfig,
    SynthIDLogitsProcessor,
)
from src.watermarks.synthid import DEFAULT_SYNTHID_KEYS


def render_token_heatmap(token_ids: List[int], token_scores: List[float], tokenizer) -> str:
    """Render HTML token-level heatmap (green = high watermark signal, neutral = 0.5, red = low)."""
    spans = []
    for tid, sc in zip(token_ids, token_scores):
        tok_str = tokenizer.decode([tid], skip_special_tokens=False)
        safe = html.escape(tok_str).replace("\n", "<br>")
        # Map score in [0.0, 1.0] around neutral 0.5
        delta = max(-0.5, min(0.5, sc - 0.5)) * 2.0  # [-1, 1]
        if delta >= 0:
            alpha = min(0.75, 0.12 + 0.63 * delta)
            bg = f"rgba(46, 204, 113, {alpha:.2f})"
        else:
            alpha = min(0.65, 0.10 + 0.55 * (-delta))
            bg = f"rgba(231, 76, 60, {alpha:.2f})"
        spans.append(
            f'<span title="g-score={sc:.3f}" style="background:{bg};padding:1px 3px;'
            f'margin:1px;border-radius:3px;display:inline-block;font-family:monospace;">{safe}</span>'
        )
    legend = (
        '<div style="margin-bottom:8px;font-size:12px;color:#555;">'
        '<b>Token-Level SynthID g-Score Heatmap:</b> '
        '<span style="background:rgba(46,204,113,0.65);padding:2px 6px;border-radius:3px;">High g-value (Watermark Signal)</span> '
        '<span style="background:rgba(200,200,200,0.25);padding:2px 6px;border-radius:3px;">Neutral (~0.5)</span> '
        '<span style="background:rgba(231,76,60,0.50);padding:2px 6px;border-radius:3px;">Low g-value</span>'
        "</div>"
    )
    return legend + '<div style="line-height:1.9;padding:10px;border:1px solid #ddd;border-radius:8px;">' + "".join(spans) + "</div>"


def build_demo(model_name: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Demo] Loading {model_name} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()

    @torch.no_grad()
    def generate_and_detect(prompt: str, method: str, num_layers: int, num_leaves: int, max_tokens: int, attack: str, attack_ratio: float):
        synth_cfg = SynthIDConfig(
            keys=list(DEFAULT_SYNTHID_KEYS[: int(num_layers)]),
            ngram_len=5,
            num_leaves=int(num_leaves),
            temperature=1.0,
            top_k=40,
        )
        kgw_cfg = KGWConfig(gamma=0.25, delta=2.0, temperature=1.0, top_k=40)

        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        else:
            formatted = prompt

        enc = tokenizer(formatted, return_tensors="pt").to(device)
        prompt_len = enc["input_ids"].shape[1]

        gen_kwargs = dict(
            **enc,
            max_new_tokens=int(max_tokens),
            min_new_tokens=min(60, int(max_tokens)),
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        if method == "SynthID-Text (Nature 2024)":
            proc = SynthIDLogitsProcessor(synth_cfg)
            gen_kwargs["logits_processor"] = LogitsProcessorList([proc])
            gen_kwargs["temperature"] = 1.0
            gen_kwargs["top_k"] = 0
        elif method == "KGW Baseline (ICML 2023)":
            proc = KGWLogitsProcessor(kgw_cfg)
            gen_kwargs["logits_processor"] = LogitsProcessorList([proc])
            gen_kwargs["temperature"] = 1.0
            gen_kwargs["top_k"] = 0
        else:
            gen_kwargs["temperature"] = 1.0
            gen_kwargs["top_k"] = 40

        out = model.generate(**gen_kwargs)
        gen_ids = out[0, prompt_len:].detach().cpu()
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # Apply optional attack
        attacked_text = raw_text
        if attack == "Random Word Deletion":
            attacked_text = random_word_deletion(raw_text, ratio=attack_ratio, seed=42)
        elif attack == "Random Word Substitution":
            attacked_text = random_word_substitution(raw_text, ratio=attack_ratio, seed=42)
        elif attack == "Prefix Truncation":
            attacked_text = prefix_truncation(raw_text, keep_ratio=max(0.2, 1.0 - attack_ratio))

        eval_ids = tokenizer.encode(attacked_text, add_special_tokens=False, return_tensors="pt").squeeze(0)
        synth_res = FrequentistDetector(synth_cfg).score_tokens(eval_ids)
        kgw_res = KGWDetector(kgw_cfg).score_tokens(eval_ids)

        verdict = "WATERMARKED (SynthID)" if synth_res["weighted_p_value"] < 0.01 else (
            "WATERMARKED (KGW)" if kgw_res["p_value"] < 0.01 else "UNWATERMARKED / UNDETECTED"
        )
        report = (
            f"### Detection Verdict: `{verdict}`\n\n"
            f"| Detector | Score | z-score | p-value | Scored Tokens |\n"
            f"| :--- | :---: | :---: | :---: | :---: |\n"
            f"| **SynthID (Weighted Mean)** | `{synth_res['weighted_mean_score']:.4f}` | `{synth_res['weighted_z']:.2f}` | `{synth_res['weighted_p_value']:.2e}` | {synth_res['num_scored_tokens']} |\n"
            f"| **SynthID (Unweighted Mean)** | `{synth_res['mean_score']:.4f}` | `{synth_res['mean_z']:.2f}` | `{synth_res['mean_p_value']:.2e}` | {synth_res['num_scored_tokens']} |\n"
            f"| **KGW Red-Green Baseline** | `{kgw_res['green_fraction']:.4f}` | `{kgw_res['z_score']:.2f}` | `{kgw_res['p_value']:.2e}` | {kgw_res['num_scored_tokens']} |\n"
        )
        heatmap_html = render_token_heatmap(eval_ids.tolist(), synth_res["token_scores"], tokenizer)
        return raw_text, attacked_text, report, heatmap_html

    with gr.Blocks(title="SynthID-Watermark-Lab Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# SynthID-Watermark-Lab: Interactive LLM Watermarking & Forensics Studio\n"
            f"Faithful PyTorch reproduction of **SynthID-Text (*Nature* 2024)** vs **KGW (*ICML* 2023)** running on `{model_name}`."
        )
        with gr.Row():
            with gr.Column(scale=1):
                prompt_in = gr.Textbox(
                    label="Prompt",
                    value="Explain how public-key cryptography secures internet communication.",
                    lines=3,
                )
                method_in = gr.Radio(
                    ["SynthID-Text (Nature 2024)", "KGW Baseline (ICML 2023)", "Unwatermarked"],
                    value="SynthID-Text (Nature 2024)",
                    label="Watermarking Scheme",
                )
                with gr.Row():
                    layers_in = gr.Slider(1, 30, value=30, step=1, label="Tournament Layers (m)")
                    leaves_in = gr.Slider(2, 4, value=2, step=1, label="Competitors (N=2 Unbiased)")
                max_tok_in = gr.Slider(60, 240, value=140, step=20, label="Max New Tokens")
                attack_in = gr.Dropdown(
                    ["None", "Random Word Deletion", "Random Word Substitution", "Prefix Truncation"],
                    value="None",
                    label="Simulate Adversarial Attack",
                )
                ratio_in = gr.Slider(0.0, 0.5, value=0.2, step=0.05, label="Attack Intensity")
                run_btn = gr.Button("Generate & Inspect Watermark", variant="primary")

            with gr.Column(scale=2):
                raw_out = gr.Textbox(label="Generated Text (Original)", lines=5)
                atk_out = gr.Textbox(label="Evaluated Text (After Attack)", lines=5)
                metrics_out = gr.Markdown(label="Detection Report")
                heatmap_out = gr.HTML(label="Token-Level Watermark Heatmap")

        run_btn.click(
            fn=generate_and_detect,
            inputs=[prompt_in, method_in, layers_in, leaves_in, max_tok_in, attack_in, ratio_in],
            outputs=[raw_out, atk_out, metrics_out, heatmap_out],
        )
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    demo = build_demo(args.model)
    demo.launch(share=args.share)
