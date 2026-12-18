"""
Adversarial Text Perturbation & Watermark Removal Attacks.

Implements 5 adversarial text perturbations for watermark robustness evaluation:
1. Random Word Deletion (simulates editing / shortening)
2. Random Word Substitution (simulates synonym/lexical replacement)
3. Prefix Truncation (simulates partial excerpting)
4. Copy-Paste Mixing Attack (embeds watermarked passage inside unwatermarked human text)
5. LLM Paraphrase Attack (uses an instruction-tuned LLM to rewrite watermarked text)
"""

from __future__ import annotations

import random
from typing import List, Optional

import torch


# Common English filler/replacement vocabulary for lightweight substitution attacks
_SUBSTITUTION_POOL = [
    "actually", "basically", "clearly", "certainly", "effectively", "essentially",
    "generally", "largely", "mainly", "notably", "often", "particularly",
    "primarily", "quickly", "rapidly", "simply", "strongly", "typically",
    "usually", "widely", "concept", "method", "system", "process", "approach",
    "model", "result", "factor", "aspect", "detail", "value", "pattern",
]


def random_word_deletion(text: str, ratio: float = 0.2, seed: Optional[int] = None) -> str:
    """Randomly delete a fraction `ratio` of whitespace-delimited words."""
    if ratio <= 0.0:
        return text
    rng = random.Random(seed)
    words = text.split()
    if len(words) <= 5:
        return text
    kept = [w for w in words if rng.random() >= ratio]
    if len(kept) < 5:
        kept = words[:5]
    return " ".join(kept)


def random_word_substitution(text: str, ratio: float = 0.2, seed: Optional[int] = None) -> str:
    """Randomly substitute a fraction `ratio` of words to disrupt n-gram contexts."""
    if ratio <= 0.0:
        return text
    rng = random.Random(seed)
    words = text.split()
    if len(words) <= 5:
        return text
    out: List[str] = []
    for w in words:
        if rng.random() < ratio:
            out.append(rng.choice(_SUBSTITUTION_POOL))
        else:
            out.append(w)
    return " ".join(out)


def prefix_truncation(text: str, keep_ratio: float = 0.5) -> str:
    """Keep only the first `keep_ratio` fraction of words."""
    words = text.split()
    k = max(5, int(len(words) * keep_ratio))
    return " ".join(words[:k])


def copy_paste_attack(
    watermarked_text: str,
    human_text: str,
    watermark_ratio: float = 0.5,
    seed: Optional[int] = None,
) -> str:
    """
    Insert a slice of watermarked text into unwatermarked text such that approximately
    `watermark_ratio` of the resulting passage is watermarked.
    """
    rng = random.Random(seed)
    wm_words = watermarked_text.split()
    hu_words = human_text.split()
    if not wm_words or not hu_words:
        return watermarked_text

    target_total = max(20, len(wm_words))
    n_wm = max(5, int(target_total * watermark_ratio))
    n_hu = max(0, target_total - n_wm)

    wm_slice = wm_words[:n_wm]
    # Repeat human text if shorter than needed
    hu_pool = (hu_words * ((n_hu // max(1, len(hu_words))) + 2))[:n_hu]
    insert_pos = rng.randint(0, len(hu_pool))
    combined = hu_pool[:insert_pos] + wm_slice + hu_pool[insert_pos:]
    return " ".join(combined)


@torch.no_grad()
def llm_paraphrase_attack(
    texts: List[str],
    model,
    tokenizer,
    max_new_tokens: int = 160,
    temperature: float = 0.7,
) -> List[str]:
    """
    Strong semantic-preserving Paraphrase Attack using an instruction-tuned LLM
    (e.g., Qwen2.5-1.5B-Instruct / Qwen2.5-3B-Instruct on Colab T4).
    """
    paraphrased: List[str] = []
    device = next(model.parameters()).device

    for text in texts:
        prompt = (
            "Rewrite the following passage in your own words while preserving its core meaning. "
            "Use different sentence structures and vocabulary. Output only the rewritten passage.\n\n"
            f"Passage:\n{text}\n\nRewritten passage:\n"
        )
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            messages = [{"role": "user", "content": prompt}]
            formatted = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=1024).to(device)
        else:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)

        prompt_len = inputs["input_ids"].shape[1]
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen_ids = outputs[0, prompt_len:]
        rewritten = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        paraphrased.append(rewritten if len(rewritten.split()) >= 5 else text)

    return paraphrased
