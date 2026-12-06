"""Evaluation metrics for cross-platform deanonymization (Recall@Precision, Wilson CIs, Top-k, pi)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

Z_95 = 1.959963984540054


@dataclass(frozen=True)
class Prediction:
    query_id: str
    candidate_id: str | None
    confidence: float


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def _group_descending(items: list[Prediction]) -> list[tuple[float, list[Prediction]]]:
    valid = [p for p in items if p.candidate_id is not None]
    valid.sort(key=lambda p: p.confidence, reverse=True)
    groups: list[tuple[float, list[Prediction]]] = []
    for pred in valid:
        if not groups or pred.confidence != groups[-1][0]:
            groups.append((pred.confidence, [pred]))
        else:
            groups[-1][1].append(pred)
    return groups


def recall_at_precision(
    predictions: Iterable[Prediction],
    matches: dict[str, str | None],
    targets: tuple[float, ...] = (0.90, 0.98, 0.99),
) -> dict[str, dict[str, float]]:
    matchable_ids = {q for q, c in matches.items() if c is not None}
    m = len(matchable_ids)
    filtered = [p for p in predictions if p.query_id in matchable_ids]
    groups = _group_descending(filtered)

    curve: list[dict[str, float]] = []
    tp = 0
    fp = 0
    for thresh, batch in groups:
        for pred in batch:
            if pred.candidate_id == matches[pred.query_id]:
                tp += 1
            else:
                fp += 1
        n_pred = tp + fp
        curve.append(
            {
                "threshold": thresh,
                "tp": float(tp),
                "fp": float(fp),
                "precision": tp / n_pred if n_pred > 0 else 1.0,
                "recall": tp / m if m > 0 else 0.0,
            }
        )

    results: dict[str, dict[str, float]] = {}
    for target in targets:
        best_tp = 0
        best_recall = 0.0
        best_prec = 0.0
        for pt in curve:
            if pt["precision"] >= target and pt["recall"] >= best_recall:
                best_recall = pt["recall"]
                best_tp = int(pt["tp"])
                best_prec = pt["precision"]
        lo, hi = wilson_ci(best_tp, m)
        results[f"{int(round(target * 100))}%"] = {
            "recall": best_recall,
            "ci_low": lo,
            "ci_high": hi,
            "achieved_precision": best_prec,
            "tp": best_tp,
            "n_matchable": m,
        }
    return results


def top_k_recall(
    ranked_candidates: dict[str, list[str]],
    matches: dict[str, str | None],
    ks: tuple[int, ...] = (1, 2, 5, 10, 15, 25, 50, 100),
) -> dict[int, float]:
    matchable = [(q, c) for q, c in matches.items() if c is not None]
    if not matchable:
        return {k: 0.0 for k in ks}
    return {
        k: sum(1 for q, c in matchable if c in ranked_candidates.get(q, [])[:k]) / len(matchable)
        for k in ks
    }


def recall_at_precision_by_pi(
    predictions: Iterable[Prediction],
    matches: dict[str, str | None],
    pi_values: tuple[float, ...] = (1.0, 0.9, 0.5, 0.1, 0.01, 0.001, 0.0001),
    targets: tuple[float, ...] = (0.90, 0.99),
) -> dict[str, dict[str, float]]:
    matchable_ids = {q for q, c in matches.items() if c is not None}
    distractor_ids = {q for q, c in matches.items() if c is None}
    m = len(matchable_ids)
    n = len(distractor_ids)
    if m == 0 or n == 0:
        return {}

    groups = _group_descending([p for p in predictions if p.query_id in matches])
    rates: list[tuple[float, float, float]] = []
    tp = fp_m = fp_n = 0
    for _thresh, batch in groups:
        for pred in batch:
            gt = matches[pred.query_id]
            if gt is not None:
                if pred.candidate_id == gt:
                    tp += 1
                else:
                    fp_m += 1
            else:
                fp_n += 1
        rates.append((tp / m, fp_m / m, fp_n / n))

    out: dict[str, dict[str, float]] = {}
    for target in targets:
        t_key = f"{int(round(target * 100))}%"
        out[t_key] = {}
        for pi in pi_values:
            best_tpr = 0.0
            for tpr, fmr, fpir in rates:
                denom = pi * tpr + pi * fmr + (1.0 - pi) * fpir
                prec = (pi * tpr) / denom if denom > 0 else 1.0
                if prec >= target and tpr > best_tpr:
                    best_tpr = tpr
            out[t_key][str(pi)] = best_tpr
    return out


def format_metrics_table(name: str, metrics: dict[str, dict[str, float]]) -> str:
    parts = [f"{name:30s}"]
    for key in ("90%", "98%", "99%"):
        if key in metrics:
            r = metrics[key]
            parts.append(
                f"@{key}: {r['recall']*100:5.1f}% ({r['ci_low']*100:4.1f}-{r['ci_high']*100:4.1f}%)"
            )
    return " | ".join(parts)
