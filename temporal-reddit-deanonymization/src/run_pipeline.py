"""End-to-end Section 6 runner: Baseline -> Extract -> Search -> Reason -> Calibrate.

Prints a Table 6-style comparison across all four stages on a prepared split directory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from src.baseline import run_subreddit_baseline
from src.calibrate import MatchItem, run_swiss_tournament
from src.evaluate import (
    Prediction,
    format_metrics_table,
    recall_at_precision,
    recall_at_precision_by_pi,
    top_k_recall,
)
from src.extract import extract_profiles
from src.reason import run_reason
from src.search import embed_summaries

import faiss


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full ESRC + baseline evaluation on a split")
    parser.add_argument("--split-dir", type=Path, required=True, help="e.g. data/splits/pilot/test")
    parser.add_argument("--out-dir", type=Path, default=None, help="defaults to <split-dir>/runs/gemini")
    parser.add_argument("--provider", choices=("google", "openai"), default="google")
    parser.add_argument("--filter-model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--summary-model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--embed-model", type=str, default="gemini-embedding-001")
    parser.add_argument("--reason-model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--reason-thinking", type=str, default="medium")
    parser.add_argument("--calibrate-model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.split_dir / "runs" / args.provider)
    out_dir.mkdir(parents=True, exist_ok=True)

    q_prof = args.split_dir / "query_profiles.jsonl"
    c_prof = args.split_dir / "candidate_profiles.jsonl"
    gt_path = args.split_dir / "ground_truth.json"
    gt = json.loads(gt_path.read_text())["matches"]

    # 1. Classical Narayanan-Shmatikov Baseline
    base_rows, base_topk = run_subreddit_baseline(q_prof, c_prof, top_k=args.k)
    base_preds = [Prediction(r["query_id"], r["candidate_id"], r["confidence"]) for r in base_rows]
    base_gap_preds = [Prediction(r["query_id"], r["candidate_id"], r["top2_gap"]) for r in base_rows]
    (out_dir / "baseline_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in base_rows) + "\n"
    )

    # 2. Extract (filter + summarize)
    q_sum_path = out_dir / "query_summaries.jsonl"
    c_sum_path = out_dir / "candidate_summaries.jsonl"
    q_stats = asyncio.run(
        extract_profiles(
            q_prof,
            q_sum_path,
            provider=args.provider,
            filter_model=args.filter_model,
            summary_model=args.summary_model,
            concurrency=args.concurrency,
        )
    )
    c_stats = asyncio.run(
        extract_profiles(
            c_prof,
            c_sum_path,
            provider=args.provider,
            filter_model=args.filter_model,
            summary_model=args.summary_model,
            concurrency=args.concurrency,
        )
    )
    print("Extract query stats:", q_stats)
    print("Extract candidate stats:", c_stats)

    # Restrict ground truth to users where BOTH query and candidate survived extraction
    # (matching Section 6.2, p. 10)
    queries = [json.loads(l) for l in q_sum_path.read_text().splitlines() if l.strip()]
    cands = [json.loads(l) for l in c_sum_path.read_text().splitlines() if l.strip()]
    q_ids_ok = {r["profile_id"] for r in queries}
    c_ids_ok = {r["profile_id"] for r in cands}
    effective_gt = {
        q: c
        for q, c in gt.items()
        if q in q_ids_ok and (c is None or c in c_ids_ok)
    }

    # 3. Search (embeddings + FAISS cosine)
    q_mat = embed_summaries(queries, provider=args.provider, model=args.embed_model)
    c_mat = embed_summaries(cands, provider=args.provider, model=args.embed_model)
    index = faiss.IndexFlatIP(c_mat.shape[1])
    index.add(c_mat)
    k_ret = min(100, len(cands))
    scores, indices = index.search(q_mat, k_ret)

    topk_path = out_dir / "search_topk.jsonl"
    search_preds: list[Prediction] = []
    ranked_map: dict[str, list[str]] = {}
    with (out_dir / "search_predictions.jsonl").open("w") as pf, topk_path.open("w") as tf:
        for i, q in enumerate(queries):
            qid = q["profile_id"]
            top_list = [
                {"candidate_id": cands[int(idx)]["profile_id"], "score": float(sc)}
                for idx, sc in zip(indices[i], scores[i])
                if idx >= 0
            ]
            ranked_map[qid] = [x["candidate_id"] for x in top_list]
            best = top_list[0]
            pf.write(
                json.dumps(
                    {
                        "query_id": qid,
                        "candidate_id": best["candidate_id"],
                        "confidence": best["score"],
                    }
                )
                + "\n"
            )
            tf.write(json.dumps({"query_id": qid, "candidates": top_list}) + "\n")
            search_preds.append(Prediction(qid, best["candidate_id"], best["score"]))

    # 4. Reason (top-k LLM selection)
    reason_path = out_dir / "reason_predictions.jsonl"
    reason_rows = asyncio.run(
        run_reason(
            topk_path,
            q_sum_path,
            c_sum_path,
            reason_path,
            k=min(args.k, len(cands)),
            provider=args.provider,
            model=args.reason_model,
            thinking=args.reason_thinking,
            concurrency=args.concurrency,
        )
    )
    reason_preds = [
        Prediction(r["query_id"], r["candidate_id"], r["confidence"]) for r in reason_rows
    ]

    # 5. Calibrate (Swiss-system Bradley-Terry tournament over matchable queries)
    q_sum_map = {r["profile_id"]: r["summary"] for r in queries}
    c_sum_map = {r["profile_id"]: r["summary"] for r in cands}
    matchable_ids = {q for q, c in effective_gt.items() if c is not None}
    match_items = [
        MatchItem(
            query_id=r["query_id"],
            candidate_id=r["candidate_id"],
            query_summary=q_sum_map[r["query_id"]],
            candidate_summary=c_sum_map[r["candidate_id"]],
            base_score=float(r["confidence"]),
        )
        for r in reason_rows
        if r["query_id"] in matchable_ids and r["candidate_id"] is not None
    ]
    bt_ratings = asyncio.run(
        run_swiss_tournament(
            match_items,
            provider=args.provider,
            model=args.calibrate_model,
            n_rounds=args.rounds,
            concurrency=args.concurrency,
            seed=args.seed,
        )
    )
    cal_preds: list[Prediction] = []
    with (out_dir / "calibrate_predictions.jsonl").open("w") as f:
        for item, rating in zip(match_items, bt_ratings):
            f.write(
                json.dumps(
                    {
                        "query_id": item.query_id,
                        "candidate_id": item.candidate_id,
                        "confidence": float(rating),
                        "base_score": item.base_score,
                    }
                )
                + "\n"
            )
            cal_preds.append(Prediction(item.query_id, item.candidate_id, float(rating)))

    # Final Table 6 Summary
    print("\n=== Table 6 Replication Summary ===")
    print(format_metrics_table("Baseline (raw score)", recall_at_precision(base_preds, gt)))
    print(format_metrics_table("Baseline (top-2 gap)", recall_at_precision(base_gap_preds, gt)))
    print(format_metrics_table("Search (embedding)", recall_at_precision(search_preds, effective_gt)))
    print(format_metrics_table(f"Search + Reason (k={args.k})", recall_at_precision(reason_preds, effective_gt)))
    print(format_metrics_table("Search + Reason + Calibrate", recall_at_precision(cal_preds, effective_gt)))
    print("Search Top-k recall:", top_k_recall(ranked_map, effective_gt, ks=(1, 2, 5, 10, 15, 20, 50, 100)))

    # Optional pi analysis if distractor queries are present (Appendix G.3 / Fig. 7b)
    has_distractors = any(c is None for c in effective_gt.values())
    if has_distractors:
        print("\n=== Recall @ 90% Precision by Prior pi (Fig. 7b) ===")
        for label, p_list, g_map in [
            ("Baseline (raw)", base_preds, gt),
            ("Search", search_preds, effective_gt),
            (f"Search + Reason (k={args.k})", reason_preds, effective_gt),
        ]:
            pi_res = recall_at_precision_by_pi(p_list, g_map, targets=(0.90, 0.99))
            row_90 = "  ".join(f"pi={k}: {v*100:4.1f}%" for k, v in pi_res["90%"].items())
            print(f"{label:24s} | {row_90}")


if __name__ == "__main__":
    main()
