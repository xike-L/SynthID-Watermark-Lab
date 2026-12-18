"""
Evaluation Metrics for LLM Watermarking:
- Detection power: AUROC, TPR@1%FPR, TPR@5%FPR, Best F1, ROC curve coordinates.
- Text quality: Oracle/Self Perplexity (PPL) and Distinct-N lexical diversity.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score, roc_curve


def compute_detection_metrics(
    watermarked_scores: Sequence[float],
    unwatermarked_scores: Sequence[float],
) -> Dict[str, object]:
    """
    Compute standard security-grade detection metrics (matching Nature 2024):
    AUROC, TPR@1%FPR, TPR@5%FPR, Best F1, mean scores, and ROC curve arrays.
    """
    y_true = np.array([1] * len(watermarked_scores) + [0] * len(unwatermarked_scores), dtype=np.int32)
    y_scores = np.array(list(watermarked_scores) + list(unwatermarked_scores), dtype=np.float64)

    # Guard against NaN/Inf
    y_scores = np.nan_to_num(y_scores, nan=0.0, posinf=1e6, neginf=-1e6)

    auroc = float(roc_auc_score(y_true, y_scores))
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)

    def _tpr_at_fpr(target_fpr: float) -> float:
        valid = np.where(fpr <= target_fpr)[0]
        if len(valid) == 0:
            return 0.0
        return float(tpr[valid[-1]])

    tpr_at_1fpr = _tpr_at_fpr(0.01)
    tpr_at_5fpr = _tpr_at_fpr(0.05)

    # Best F1 across candidate thresholds
    best_f1 = 0.0
    best_th = float(thresholds[0]) if len(thresholds) > 0 else 0.5
    for th in thresholds:
        preds = (y_scores >= th).astype(np.int32)
        f1 = float(f1_score(y_true, preds, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)

    return {
        "auroc": auroc,
        "tpr_at_1fpr": tpr_at_1fpr,
        "tpr_at_5fpr": tpr_at_5fpr,
        "best_f1": best_f1,
        "best_threshold": best_th,
        "wm_mean": float(np.mean(watermarked_scores)) if len(watermarked_scores) else 0.0,
        "unwm_mean": float(np.mean(unwatermarked_scores)) if len(unwatermarked_scores) else 0.0,
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
    }


@torch.no_grad()
def compute_perplexity(
    texts: Sequence[str],
    model,
    tokenizer,
    max_length: int = 512,
) -> Dict[str, float]:
    """
    Compute mean & median token-level Perplexity (PPL) using an evaluation LLM.
    Lower PPL indicates higher fluency / less quality distortion.
    """
    device = next(model.parameters()).device
    ppls: List[float] = []

    for text in texts:
        if not text or len(text.strip()) == 0:
            continue
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(device)
        input_ids = enc["input_ids"]
        if input_ids.shape[1] < 2:
            continue
        outputs = model(input_ids=input_ids, labels=input_ids)
        loss = float(outputs.loss.item())
        if math.isfinite(loss) and loss < 20.0:
            ppls.append(math.exp(loss))

    if not ppls:
        return {"mean_ppl": float("nan"), "median_ppl": float("nan")}

    return {
        "mean_ppl": float(np.mean(ppls)),
        "median_ppl": float(np.median(ppls)),
    }


def compute_distinct_n(texts: Sequence[str], n: int = 2) -> float:
    """
    Compute Distinct-N lexical diversity (unique n-grams / total n-grams).
    Non-distortionary watermarks should preserve Distinct-N close to unwatermarked text.
    """
    total_ngrams = 0
    unique_ngrams = set()
    for text in texts:
        tokens = text.lower().split()
        if len(tokens) < n:
            continue
        for i in range(len(tokens) - n + 1):
            ng = tuple(tokens[i : i + n])
            unique_ngrams.add(ng)
            total_ngrams += 1
    if total_ngrams == 0:
        return 0.0
    return float(len(unique_ngrams) / total_ngrams)
