"""Evaluation metrics for deanonymization attacks (Sections 3.3, 6.3, 6.4, Appendix G.3)."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

Z_95 = 1.959963984540054


@dataclass(frozen=True)
class Prediction:
    query_id: str
    candidate_id: str | None
    confidence: float


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """95% Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def _group_by_descending_threshold(items: list[Prediction]) -> list[tuple[float, list[Prediction]]]:
    """Group non-abstaining predictions by exact descending confidence score."""
    valid = [p for p in items if p.candidate_id is not None]
    valid.sort(key=lambda p: p.confidence, reverse=True)
    groups: list[tuple[float, list[Prediction]]] = []
    for pred in valid:
        if not groups or pred.confidence != groups[-1][0]:
            groups.append((pred.confidence, [pred]))
        else:
            groups[-1][1].append(pred)
    return groups


def precision_recall_curve(
    predictions: Iterable[Prediction],
    matches: dict[str, str | None],
) -> list[dict[str, float]]:
    """Compute (threshold, recall, precision, tp, fp) over matchable queries (pi = 1)."""
    matchable_ids = {q for q, c in matches.items() if c is not None}
    m = len(matchable_ids)
    if m == 0:
        return []

    filtered = [p for p in predictions if p.query_id in matchable_ids]
    groups = _group_by_descending_threshold(filtered)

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
                "recall": tp / m,
            }
        )
    return curve


def recall_at_precision(
    predictions: Iterable[Prediction],
    matches: dict[str, str | None],
    targets: tuple[float, ...] = (0.90, 0.98, 0.99),
) -> dict[str, dict[str, float]]:
    """Maximum recall achieved at or above each target precision (with 95% Wilson CI)."""
    matchable_ids = {q for q, c in matches.items() if c is not None}
    m = len(matchable_ids)
    curve = precision_recall_curve(predictions, matches)

    results: dict[str, dict[str, float]] = {}
    for target in targets:
        best_tp = 0
        best_recall = 0.0
        best_prec = 0.0
        best_thresh = float("inf")
        for pt in curve:
            if pt["precision"] >= target and pt["recall"] >= best_recall:
                best_recall = pt["recall"]
                best_tp = int(pt["tp"])
                best_prec = pt["precision"]
                best_thresh = pt["threshold"]
        lo, hi = wilson_ci(best_tp, m)
        key = f"{int(round(target * 100))}%"
        results[key] = {
            "recall": best_recall,
            "ci_low": lo,
            "ci_high": hi,
            "achieved_precision": best_prec,
            "threshold": best_thresh,
            "tp": best_tp,
            "n_matchable": m,
        }
    return results


def recall_at_precision_by_pi(
    predictions: Iterable[Prediction],
    matches: dict[str, str | None],
    pi_values: tuple[float, ...] = (1.0, 0.9, 0.5, 0.1, 0.01, 0.001, 0.0001),
    targets: tuple[float, ...] = (0.90, 0.99),
) -> dict[str, dict[str, float]]:
    """Appendix G.3 plug-in estimator for Precision(pi) across arbitrary match priors pi."""
    matchable_ids = {q for q, c in matches.items() if c is not None}
    distractor_ids = {q for q, c in matches.items() if c is None}
    m = len(matchable_ids)
    n = len(distractor_ids)
    if m == 0 or n == 0:
        raise ValueError(f"Need both matchable ({m}) and distractor ({n}) queries for pi analysis.")

    all_preds = [p for p in predictions if p.query_id in matches]
    groups = _group_by_descending_threshold(all_preds)

    # Accumulate (TPR, FMR, FPIR) at every distinct confidence threshold
    rates: list[tuple[float, float, float]] = []
    tp = 0
    fp_m = 0
    fp_n = 0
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


def top_k_recall(
    ranked_candidates: dict[str, list[str]],
    matches: dict[str, str | None],
    ks: tuple[int, ...] = (1, 2, 5, 10, 15, 20, 50, 100),
) -> dict[int, float]:
    """Fraction of matchable queries whose true candidate appears in top-k (Fig. 8a)."""
    matchable = [(q, c) for q, c in matches.items() if c is not None]
    if not matchable:
        return {k: 0.0 for k in ks}
    out: dict[int, float] = {}
    for k in ks:
        hits = sum(1 for q, c in matchable if c in ranked_candidates.get(q, [])[:k])
        out[k] = hits / len(matchable)
    return out


def load_predictions_jsonl(path: Path, score_field: str = "confidence") -> list[Prediction]:
    preds: list[Prediction] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        preds.append(
            Prediction(
                query_id=row["query_id"],
                candidate_id=row.get("candidate_id"),
                confidence=float(row[score_field]),
            )
        )
    return preds


def format_metrics_table(name: str, metrics: dict[str, dict[str, float]]) -> str:
    parts = [f"{name:28s}"]
    for key in ("90%", "98%", "99%"):
        if key in metrics:
            r = metrics[key]
            parts.append(
                f"@{key}: {r['recall']*100:5.1f}% ({r['ci_low']*100:4.1f}-{r['ci_high']*100:4.1f}%)"
            )
    return " | ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate prediction JSONL against ground_truth.json")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--score-field", type=str, default="confidence")
    parser.add_argument("--pi-analysis", action="store_true")
    args = parser.parse_args()

    gt = json.loads(args.ground_truth.read_text())["matches"]
    preds = load_predictions_jsonl(args.predictions, score_field=args.score_field)
    metrics = recall_at_precision(preds, gt)
    print(format_metrics_table(args.predictions.stem, metrics))

    if args.pi_analysis:
        pi_res = recall_at_precision_by_pi(preds, gt)
        print("Recall@Precision by pi:", json.dumps(pi_res, indent=2))


if __name__ == "__main__":
    main()
