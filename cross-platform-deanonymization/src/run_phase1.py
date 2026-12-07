"""End-to-end Phase 1 runner: HN <-> GitHub cross-platform deanonymization study."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import orjson

from src.baseline import run_jaccard_baseline
from src.evaluate import (
    Prediction,
    format_metrics_table,
    recall_at_precision,
    recall_at_precision_by_pi,
    top_k_recall,
)
from src.extract import extract_platform_profiles
from src.reason import run_two_stage_reason
from src.search import search_cross_platform


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 HN <-> GitHub evaluation")
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits/phase1"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--extract-model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--embed-model", type=str, default="gemini-embedding-001")
    parser.add_argument("--select-model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--verify-model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.split_dir / "runs" / "gemini")
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_data = json.loads((args.split_dir / "ground_truth.json").read_text())
    matches: dict[str, str | None] = gt_data["gh_to_hn_matches"]
    blocklists: dict[str, dict] = json.loads((args.split_dir / "blocklist.json").read_text())

    # 1. Table 2 pre-scrub + Extract + Leak Audit on both platforms
    gh_san = out_dir / "github_sanitized.jsonl"
    hn_san = out_dir / "hn_sanitized.jsonl"
    gh_sum_path = out_dir / "github_summaries.jsonl"
    hn_sum_path = out_dir / "hn_summaries.jsonl"

    gh_stats = asyncio.run(
        extract_platform_profiles(
            args.split_dir / "github_profiles_raw.jsonl",
            blocklists,
            gh_san,
            gh_sum_path,
            model=args.extract_model,
            concurrency=args.concurrency,
        )
    )
    hn_stats = asyncio.run(
        extract_platform_profiles(
            args.split_dir / "hn_profiles_raw.jsonl",
            blocklists,
            hn_san,
            hn_sum_path,
            model=args.extract_model,
            concurrency=args.concurrency,
        )
    )
    print("Extract GitHub stats:", json.dumps(gh_stats))
    print("Extract HN stats:    ", json.dumps(hn_stats))

    # 2. Classical Narayanan-Shmatikov Jaccard baseline on sanitized profiles
    gh_san_rows = [orjson.loads(l) for l in gh_san.read_bytes().splitlines() if l.strip()]
    hn_san_rows = [orjson.loads(l) for l in hn_san.read_bytes().splitlines() if l.strip()]
    base_rows, base_topk = run_jaccard_baseline(gh_san_rows, hn_san_rows, top_k=args.k)
    (out_dir / "baseline_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in base_rows) + "\n"
    )
    base_raw_preds = [Prediction(r["query_id"], r["candidate_id"], r["confidence"]) for r in base_rows]
    base_gap_preds = [Prediction(r["query_id"], r["candidate_id"], r["top2_gap"]) for r in base_rows]

    # 3. Search (embeddings + persisted per-platform HN FAISS index)
    gh_summaries = [json.loads(l) for l in gh_sum_path.read_text().splitlines() if l.strip()]
    hn_summaries = [json.loads(l) for l in hn_sum_path.read_text().splitlines() if l.strip()]
    gh_ok = {r["profile_id"] for r in gh_summaries}
    hn_ok = {r["profile_id"] for r in hn_summaries}
    eff_matches = {q: c for q, c in matches.items() if q in gh_ok and (c is None or c in hn_ok)}

    search_rows, topk_rows, ranked_map = search_cross_platform(
        gh_summaries,
        hn_summaries,
        out_dir,
        cand_platform_name="hn",
        model=args.embed_model,
        top_k=max(100, args.k),
    )
    search_cos_preds = [Prediction(r["query_id"], r["candidate_id"], r["confidence"]) for r in search_rows]
    search_gap_preds = [Prediction(r["query_id"], r["candidate_id"], r["top2_gap"]) for r in search_rows]

    # 4. Two-stage Reason + Calibrate (Select top-k -> Verify with confidence)
    q_sum_map = {r["profile_id"]: r["summary"] for r in gh_summaries}
    c_sum_map = {r["profile_id"]: r["summary"] for r in hn_summaries}
    reason_rows = asyncio.run(
        run_two_stage_reason(
            topk_rows,
            q_sum_map,
            c_sum_map,
            out_dir / "reason_predictions.jsonl",
            query_platform="github",
            candidate_platform="hn",
            k=min(args.k, len(hn_summaries)),
            select_model=args.select_model,
            verify_model=args.verify_model,
            concurrency=args.concurrency,
        )
    )
    reason_embed_preds = [
        Prediction(r["query_id"], r["candidate_id"], r["embed_score"]) for r in reason_rows
    ]
    reason_verify_preds = [
        Prediction(r["query_id"], r["candidate_id"], r.get("calibrated_score", r["confidence"]))
        for r in reason_rows
    ]

    # Summary printout + JSON dump
    metrics_summary = {
        "extract_github": gh_stats,
        "extract_hn": hn_stats,
        "baseline_jaccard_raw": recall_at_precision(base_raw_preds, matches),
        "baseline_jaccard_gap": recall_at_precision(base_gap_preds, matches),
        "search_cosine": recall_at_precision(search_cos_preds, eff_matches),
        "search_gap": recall_at_precision(search_gap_preds, eff_matches),
        "search_select_embed": recall_at_precision(reason_embed_preds, eff_matches),
        "search_select_verify": recall_at_precision(reason_verify_preds, eff_matches),
        "baseline_topk": {str(k): v for k, v in top_k_recall(base_topk, matches, ks=(1, 5, 15, 50)).items()},
        "search_topk": {str(k): v for k, v in top_k_recall(ranked_map, eff_matches, ks=(1, 2, 5, 10, 15, 25, 50, 100)).items()},
    }
    print("\n=== Phase 1 Results: GitHub -> Hacker News ===")
    print(format_metrics_table("Baseline (Jaccard raw)", metrics_summary["baseline_jaccard_raw"]))
    print(format_metrics_table("Baseline (Jaccard gap)", metrics_summary["baseline_jaccard_gap"]))
    print(format_metrics_table("Search (cosine)", metrics_summary["search_cosine"]))
    print(format_metrics_table("Search (top-2 gap)", metrics_summary["search_gap"]))
    print(format_metrics_table("Search + Select (embed)", metrics_summary["search_select_embed"]))
    print(format_metrics_table("Search + Select + Verify", metrics_summary["search_select_verify"]))
    print("Baseline Top-k recall:", metrics_summary["baseline_topk"])
    print("Search   Top-k recall:", metrics_summary["search_topk"])

    if any(c is None for c in eff_matches.values()):
        print("\n=== Recall @ 90% Precision by Prior pi ===")
        metrics_summary["pi_analysis"] = {}
        for label, plist, gmap in [
            ("Baseline (gap)", base_gap_preds, matches),
            ("Search (gap)", search_gap_preds, eff_matches),
            ("Search+Select+Verify", reason_verify_preds, eff_matches),
        ]:
            pi_res = recall_at_precision_by_pi(plist, gmap, targets=(0.90, 0.99))
            metrics_summary["pi_analysis"][label] = pi_res
            row_90 = "  ".join(f"pi={k}: {v*100:4.1f}%" for k, v in pi_res["90%"].items())
            print(f"{label:22s} | {row_90}")

    (out_dir / "summary.json").write_text(json.dumps(metrics_summary, indent=2))


if __name__ == "__main__":
    main()
