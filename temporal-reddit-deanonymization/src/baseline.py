"""Classical Narayanan–Shmatikov baseline for temporal Reddit split (Appendix C).

Represents each user as a binary vector over subreddits participated in, and scores
each (query, candidate) pair via rarity-weighted intersection:
    sim(q, c) = sum_{s in S_q cap S_c} 1 / log(|U_s|)
where |U_s| is the number of users who posted in subreddit s.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import orjson
from scipy import sparse

from src.evaluate import Prediction, format_metrics_table, recall_at_precision, top_k_recall


def _load_subreddit_sets(jsonl_path: Path) -> tuple[list[str], list[set[str]]]:
    ids: list[str] = []
    sets: list[set[str]] = []
    with jsonl_path.open("rb") as f:
        for line in f:
            if not line.strip():
                continue
            row = orjson.loads(line)
            ids.append(row["profile_id"])
            subs = {
                str(c.get("subreddit", "")).lower()
                for c in row.get("comments", [])
                if c.get("subreddit")
            }
            sets.append(subs)
    return ids, sets


def run_subreddit_baseline(
    query_path: Path,
    candidate_path: Path,
    *,
    top_k: int = 15,
) -> tuple[list[dict], dict[str, list[str]]]:
    q_ids, q_sets = _load_subreddit_sets(query_path)
    c_ids, c_sets = _load_subreddit_sets(candidate_path)

    # Count document frequency |U_s| across all profiles so shared subs always have |U_s| >= 2
    sub_counts: Counter[str] = Counter()
    for s in c_sets:
        sub_counts.update(s)
    for s in q_sets:
        sub_counts.update(s)

    vocab = {sub: idx for idx, sub in enumerate(sub_counts.keys())}
    weights = np.array(
        [1.0 / math.log(max(2, sub_counts[sub])) for sub in vocab.keys()],
        dtype=np.float32,
    )

    def _to_csr(sets: list[set[str]], weighted: bool) -> sparse.csr_matrix:
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for i, s in enumerate(sets):
            for sub in s:
                j = vocab[sub]
                rows.append(i)
                cols.append(j)
                vals.append(float(weights[j]) if weighted else 1.0)
        return sparse.csr_matrix(
            (np.array(vals, dtype=np.float32), (rows, cols)),
            shape=(len(sets), len(vocab)),
        )

    Q = _to_csr(q_sets, weighted=True)
    C = _to_csr(c_sets, weighted=False)

    # Compute full similarity matrix in batches to keep peak memory tiny
    n_q = len(q_ids)
    n_c = len(c_ids)
    k_eff = min(top_k, n_c)
    batch_size = 512

    predictions: list[dict] = []
    topk_map: dict[str, list[str]] = {}

    for start in range(0, n_q, batch_size):
        end = min(n_q, start + batch_size)
        scores = (Q[start:end] @ C.T).toarray()
        for local_i in range(end - start):
            row = scores[local_i]
            qid = q_ids[start + local_i]
            if k_eff < n_c:
                idx = np.argpartition(row, -k_eff)[-k_eff:]
                idx = idx[np.argsort(row[idx])[::-1]]
            else:
                idx = np.argsort(row)[::-1]

            best_idx = int(idx[0])
            best_score = float(row[best_idx])
            second_score = float(row[int(idx[1])]) if len(idx) > 1 else 0.0
            gap = best_score - second_score

            topk_map[qid] = [c_ids[int(j)] for j in idx]
            predictions.append(
                {
                    "query_id": qid,
                    "candidate_id": c_ids[best_idx] if best_score > 0.0 else None,
                    "confidence": best_score,
                    "top2_gap": gap,
                }
            )

    return predictions, topk_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Narayanan-Shmatikov subreddit baseline")
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--out-predictions", type=Path, default=None)
    args = parser.parse_args()

    q_path = args.split_dir / "query_profiles.jsonl"
    c_path = args.split_dir / "candidate_profiles.jsonl"
    gt_path = args.split_dir / "ground_truth.json"

    rows, topk_map = run_subreddit_baseline(q_path, c_path)

    if args.out_predictions is not None:
        args.out_predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.out_predictions.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    gt = json.loads(gt_path.read_text())["matches"]
    preds_score = [Prediction(r["query_id"], r["candidate_id"], r["confidence"]) for r in rows]
    preds_gap = [Prediction(r["query_id"], r["candidate_id"], r["top2_gap"]) for r in rows]

    print(format_metrics_table("Baseline (raw score)", recall_at_precision(preds_score, gt)))
    print(format_metrics_table("Baseline (top-2 gap)", recall_at_precision(preds_gap, gt)))
    print("Top-k recall:", top_k_recall(topk_map, gt, ks=(1, 5, 15)))


if __name__ == "__main__":
    main()
