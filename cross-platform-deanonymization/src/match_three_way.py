"""Phase 2: 3-Platform Controlled Ablation (2-Way vs. Profile Fusion vs. Triangle Consistency).

Evaluates all 4 conditions on the EXACT SAME active 3-way (Bluesky, HN, GitHub) entities
so every row is a strict apples-to-apples comparison:
  1. Direct 2-way:  Bluesky -> GitHub  (hardest cross-domain pair: casual social vs. code)
  2. Direct 2-way:  Bluesky -> HN      (casual social vs. tech/opinion forum)
  3. Profile Fusion: (HN + GitHub) -> Bluesky
       3a. Oracle Fusion (known HN+GH pairs fused -> search Bluesky)
       3b. End-to-End Fusion (Phase 1 predicted HN+GH pairs fused -> search Bluesky)
  4. Triangle Consistency: Bluesky <-> HN <-> GitHub
       Joint 3-way candidate triangle scoring (`cos(b,h)+cos(b,g)+cos(h,g)`) +
       Joint 3-way LLM verification checking mutual corroboration and zero contradictions.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import faiss
import numpy as np
from tqdm import tqdm

from prompts.cross_platform import VERIFY_TRIANGLE_PROMPT
from src.cache import ResponseCache, sha256_text
from src.evaluate import Prediction, format_metrics_table, recall_at_precision, top_k_recall
from src.extract import extract_platform_profiles
from src.llm import GeminiClient
from src.reason import parse_verify_json, run_two_stage_reason
from src.search import embed_platform_summaries, search_cross_platform


def score_candidate_triangles(
    b_vec: np.ndarray,
    h_mat: np.ndarray,
    g_mat: np.ndarray,
    h_top_idx: np.ndarray,
    g_top_idx: np.ndarray,
) -> list[tuple[int, int, float]]:
    """Rank candidate (h_idx, g_idx) pairs for a Bluesky query by triangle cosine sum.

    Returns list of `(h_idx, g_idx, tri_score)` sorted descending where:
        tri_score = cos(b, h) + cos(b, g) + cos(h, g)
    """
    h_sub = h_mat[h_top_idx]  # (k1, d)
    g_sub = g_mat[g_top_idx]  # (k2, d)
    bh = h_sub @ b_vec  # (k1,)
    bg = g_sub @ b_vec  # (k2,)
    hg = h_sub @ g_sub.T  # (k1, k2)

    tri = bh[:, None] + bg[None, :] + hg  # (k1, k2)
    flat_order = np.argsort(tri.ravel())[::-1]
    k2 = len(g_top_idx)
    out: list[tuple[int, int, float]] = []
    for pos in flat_order[:25]:
        i = int(pos // k2)
        j = int(pos % k2)
        out.append((int(h_top_idx[i]), int(g_top_idx[j]), float(tri[i, j])))
    return out


async def verify_triangles_llm(
    tri_candidates: list[dict],
    b_sum_map: dict[str, str],
    h_sum_map: dict[str, str],
    g_sum_map: dict[str, str],
    *,
    model: str = "gemini-3.8-flash",
    thinking: str = "medium",
    concurrency: int = 8,
    cache_path: Path = Path("cache/responses.sqlite"),
) -> list[dict]:
    """Run joint 3-way LLM verification over each query's top candidate triangle (b, h, g)."""
    cache = ResponseCache(cache_path)
    llm = GeminiClient(concurrency=concurrency)
    phash = sha256_text(VERIFY_TRIANGLE_PROMPT)

    async def verify_one(item: dict) -> dict:
        bid = item["bsky_id"]
        hid = item["hn_id"]
        gid = item["gh_id"]
        ckey = f"{bid}:{hid}:{gid}:{sha256_text(b_sum_map[bid] + h_sum_map[hid] + g_sum_map[gid])}"
        raw = cache.get_text("verify_triangle", model, phash, ckey)
        if raw is None:
            prompt = VERIFY_TRIANGLE_PROMPT.format(
                bsky_summary=b_sum_map[bid],
                hn_summary=h_sum_map[hid],
                gh_summary=g_sum_map[gid],
            )
            raw = await llm.generate(
                model,
                prompt,
                max_tokens=2048,
                thinking=thinking,
                response_mime_type="application/json",
            )
            cache.set_text("verify_triangle", model, phash, ckey, raw)

        match_ok, conf = parse_verify_json(raw)
        return {
            **item,
            "verified_all_three": match_ok,
            "verify_confidence": conf,
        }

    try:
        tasks = [verify_one(x) for x in tri_candidates]
        rows: list[dict] = []
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="3-Way Triangle Verify"):
            rows.append(await coro)
    finally:
        cache.close()

    rows.sort(key=lambda r: r["bsky_id"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 3-Platform Controlled Ablation")
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits/phase1"))
    parser.add_argument("--phase1-run-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--embed-model", type=str, default="gemini-embedding-001")
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--tri-k", type=int, default=15)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()

    p1_dir = args.phase1_run_dir or (args.split_dir / "runs" / "gemini")
    out_dir = args.out_dir or (args.split_dir / "runs" / "phase2_bluesky")
    out_dir.mkdir(parents=True, exist_ok=True)

    gt = json.loads((args.split_dir / "ground_truth.json").read_text())
    blocklists = json.loads((args.split_dir / "blocklist.json").read_text())

    # 0. Extract & sanitize Bluesky profiles (reuses HN + GitHub summaries from Phase 1!)
    bsky_san = out_dir / "bluesky_sanitized.jsonl"
    bsky_sum_path = out_dir / "bluesky_summaries.jsonl"
    bsky_stats = asyncio.run(
        extract_platform_profiles(
            args.split_dir / "bluesky_profiles_raw.jsonl",
            blocklists,
            bsky_san,
            bsky_sum_path,
            model=args.model,
            concurrency=args.concurrency,
        )
    )
    print("Extract Bluesky stats:", json.dumps(bsky_stats))

    bsky_summaries = [json.loads(l) for l in bsky_sum_path.read_text().splitlines() if l.strip()]
    gh_summaries = [
        json.loads(l) for l in (p1_dir / "github_summaries.jsonl").read_text().splitlines() if l.strip()
    ]
    hn_summaries = [
        json.loads(l) for l in (p1_dir / "hn_summaries.jsonl").read_text().splitlines() if l.strip()
    ]

    b_map = {r["profile_id"]: r["summary"] for r in bsky_summaries}
    g_map = {r["profile_id"]: r["summary"] for r in gh_summaries}
    h_map = {r["profile_id"]: r["summary"] for r in hn_summaries}

    # Restrict ground truth strictly to complete 3-way entities present across all 3 platforms
    bsky_to_gh: dict[str, str | None] = {}
    bsky_to_hn: dict[str, str | None] = {}
    gh_to_bsky: dict[str, str | None] = {}
    triple_bsky_ids: list[str] = []
    triple_gh_ids: list[str] = []
    triple_hn_ids: dict[str, str] = {}  # gh_id -> true hn_id

    for eid, meta in gt["entities"].items():
        bid, hid, gid = meta.get("bluesky"), meta.get("hn"), meta.get("github")
        if bid in b_map and hid in h_map and gid in g_map:
            bsky_to_gh[bid] = gid
            bsky_to_hn[bid] = hid
            gh_to_bsky[gid] = bid
            triple_bsky_ids.append(bid)
            triple_gh_ids.append(gid)
            triple_hn_ids[gid] = hid

    print(f"Complete 3-way entities across all 3 platforms: {len(triple_bsky_ids)}")
    triple_bsky_summaries = [r for r in bsky_summaries if r["profile_id"] in bsky_to_gh]

    # --- Experiment 1: Direct 2-way (Bluesky -> GitHub) ---
    s_bg, topk_bg, rank_bg = search_cross_platform(
        triple_bsky_summaries,
        gh_summaries,
        out_dir / "exp1_bsky_to_gh",
        cand_platform_name="github",
        model=args.embed_model,
        top_k=max(100, args.k),
    )
    r_bg = asyncio.run(
        run_two_stage_reason(
            topk_bg,
            b_map,
            g_map,
            out_dir / "exp1_bsky_to_gh" / "reason_predictions.jsonl",
            query_platform="bluesky",
            candidate_platform="github",
            k=min(args.k, len(gh_summaries)),
            select_model=args.model,
            verify_model=args.model,
            concurrency=args.concurrency,
        )
    )

    # --- Experiment 2: Direct 2-way (Bluesky -> HN) ---
    s_bh, topk_bh, rank_bh = search_cross_platform(
        triple_bsky_summaries,
        hn_summaries,
        out_dir / "exp2_bsky_to_hn",
        cand_platform_name="hn",
        model=args.embed_model,
        top_k=max(100, args.k),
    )
    r_bh = asyncio.run(
        run_two_stage_reason(
            topk_bh,
            b_map,
            h_map,
            out_dir / "exp2_bsky_to_hn" / "reason_predictions.jsonl",
            query_platform="bluesky",
            candidate_platform="hn",
            k=min(args.k, len(hn_summaries)),
            select_model=args.model,
            verify_model=args.model,
            concurrency=args.concurrency,
        )
    )

    # --- Experiment 3a: Oracle Profile Fusion ((true HN + GitHub) -> Bluesky) ---
    # Also compute direct 2-way GitHub -> Bluesky for exact same direction comparison!
    triple_gh_summaries = [r for r in gh_summaries if r["profile_id"] in gh_to_bsky]
    s_gb, topk_gb, rank_gb = search_cross_platform(
        triple_gh_summaries,
        bsky_summaries,
        out_dir / "exp3_direct_gh_to_bsky",
        cand_platform_name="bluesky",
        model=args.embed_model,
        top_k=max(100, args.k),
    )
    r_gb = asyncio.run(
        run_two_stage_reason(
            topk_gb,
            g_map,
            b_map,
            out_dir / "exp3_direct_gh_to_bsky" / "reason_predictions.jsonl",
            query_platform="github",
            candidate_platform="bluesky",
            k=min(args.k, len(bsky_summaries)),
            select_model=args.model,
            verify_model=args.model,
            concurrency=args.concurrency,
        )
    )

    oracle_fused = [
        {
            "profile_id": gid,
            "platform": "github+hn",
            "summary": f"GitHub profile: {g_map[gid]} | Hacker News profile: {h_map[triple_hn_ids[gid]]}",
        }
        for gid in triple_gh_ids
    ]
    of_map = {r["profile_id"]: r["summary"] for r in oracle_fused}
    s_of, topk_of, rank_of = search_cross_platform(
        oracle_fused,
        bsky_summaries,
        out_dir / "exp3a_oracle_fusion_to_bsky",
        cand_platform_name="bluesky",
        model=args.embed_model,
        top_k=max(100, args.k),
    )
    r_of = asyncio.run(
        run_two_stage_reason(
            topk_of,
            of_map,
            b_map,
            out_dir / "exp3a_oracle_fusion_to_bsky" / "reason_predictions.jsonl",
            query_platform="github+hn_fused",
            candidate_platform="bluesky",
            k=min(args.k, len(bsky_summaries)),
            select_model=args.model,
            verify_model=args.model,
            concurrency=args.concurrency,
        )
    )

    # --- Experiment 3b: End-to-End Realistic Fusion (Phase 1 predicted HN + GH -> Bluesky) ---
    p1_reason_path = p1_dir / "reason_predictions.jsonl"
    p1_by_gh = {
        json.loads(l)["query_id"]: json.loads(l)
        for l in p1_reason_path.read_text().splitlines()
        if l.strip()
    }
    e2e_fused = []
    for gid in triple_gh_ids:
        pred = p1_by_gh.get(gid)
        pred_hn = pred.get("candidate_id") if pred and float(pred.get("confidence", 0.0)) >= 0.7 else None
        if pred_hn and pred_hn in h_map:
            text = f"GitHub profile: {g_map[gid]} | Linked Hacker News profile: {h_map[pred_hn]}"
        else:
            text = f"GitHub profile: {g_map[gid]}"
        e2e_fused.append({"profile_id": gid, "platform": "github+pred_hn", "summary": text})
    ef_map = {r["profile_id"]: r["summary"] for r in e2e_fused}
    s_ef, topk_ef, rank_ef = search_cross_platform(
        e2e_fused,
        bsky_summaries,
        out_dir / "exp3b_e2e_fusion_to_bsky",
        cand_platform_name="bluesky",
        model=args.embed_model,
        top_k=max(100, args.k),
    )
    r_ef = asyncio.run(
        run_two_stage_reason(
            topk_ef,
            ef_map,
            b_map,
            out_dir / "exp3b_e2e_fusion_to_bsky" / "reason_predictions.jsonl",
            query_platform="github+predicted_hn",
            candidate_platform="bluesky",
            k=min(args.k, len(bsky_summaries)),
            select_model=args.model,
            verify_model=args.model,
            concurrency=args.concurrency,
        )
    )

    # --- Experiment 4: Triangle Consistency (Bluesky <-> HN <-> GitHub) ---
    b_mat = embed_platform_summaries(triple_bsky_summaries, model=args.embed_model)
    h_mat = embed_platform_summaries(hn_summaries, model=args.embed_model)
    g_mat = embed_platform_summaries(gh_summaries, model=args.embed_model)
    h_ids = [r["profile_id"] for r in hn_summaries]
    g_ids = [r["profile_id"] for r in gh_summaries]

    h_index = faiss.IndexFlatIP(h_mat.shape[1])
    h_index.add(h_mat)
    g_index = faiss.IndexFlatIP(g_mat.shape[1])
    g_index.add(g_mat)

    k_tri = min(args.tri_k, len(h_ids), len(g_ids))
    _, h_nbrs = h_index.search(b_mat, k_tri)
    _, g_nbrs = g_index.search(b_mat, k_tri)

    top_triangles: list[dict] = []
    for i, b_rec in enumerate(triple_bsky_summaries):
        ranked_tri = score_candidate_triangles(b_mat[i], h_mat, g_mat, h_nbrs[i], g_nbrs[i])
        best_h_i, best_g_i, best_tri_score = ranked_tri[0]
        top_triangles.append(
            {
                "bsky_id": b_rec["profile_id"],
                "hn_id": h_ids[best_h_i],
                "gh_id": g_ids[best_g_i],
                "tri_embed_score": best_tri_score,
            }
        )

    tri_verified = asyncio.run(
        verify_triangles_llm(
            top_triangles,
            b_map,
            h_map,
            g_map,
            model=args.model,
            concurrency=args.concurrency,
        )
    )
    (out_dir / "exp4_triangles.jsonl").write_text(
        "\n".join(json.dumps(r) for r in tri_verified) + "\n"
    )

    # Print side-by-side Controlled Ablation Table
    def _preds(rows: list[dict], key: str = "confidence") -> list[Prediction]:
        return [Prediction(r["query_id"], r["candidate_id"], float(r[key])) for r in rows]

    tri_gh_embed = [Prediction(r["bsky_id"], r["gh_id"], r["tri_embed_score"]) for r in tri_verified]
    tri_gh_ver = [Prediction(r["bsky_id"], r["gh_id"], r["verify_confidence"]) for r in tri_verified]
    tri_hn_ver = [Prediction(r["bsky_id"], r["hn_id"], r["verify_confidence"]) for r in tri_verified]

    summary = {
        "n_triples": len(triple_bsky_ids),
        "exp1_bsky_to_gh_search": recall_at_precision(_preds(s_bg), bsky_to_gh),
        "exp1_bsky_to_gh_verify": recall_at_precision(_preds(r_bg), bsky_to_gh),
        "exp2_bsky_to_hn_search": recall_at_precision(_preds(s_bh), bsky_to_hn),
        "exp2_bsky_to_hn_verify": recall_at_precision(_preds(r_bh), bsky_to_hn),
        "exp3_gh_to_bsky_direct_search": recall_at_precision(_preds(s_gb), gh_to_bsky),
        "exp3_gh_to_bsky_direct_verify": recall_at_precision(_preds(r_gb), gh_to_bsky),
        "exp3a_oracle_fusion_search": recall_at_precision(_preds(s_of), gh_to_bsky),
        "exp3a_oracle_fusion_verify": recall_at_precision(_preds(r_of), gh_to_bsky),
        "exp3b_e2e_fusion_search": recall_at_precision(_preds(s_ef), gh_to_bsky),
        "exp3b_e2e_fusion_verify": recall_at_precision(_preds(r_ef), gh_to_bsky),
        "exp4_triangle_to_gh_embed": recall_at_precision(tri_gh_embed, bsky_to_gh),
        "exp4_triangle_to_gh_verify": recall_at_precision(tri_gh_ver, bsky_to_gh),
        "exp4_triangle_to_hn_verify": recall_at_precision(tri_hn_ver, bsky_to_hn),
        "topk": {
            "bsky_to_gh": {str(k): v for k, v in top_k_recall(rank_bg, bsky_to_gh, ks=(1, 5, 15, 50)).items()},
            "bsky_to_hn": {str(k): v for k, v in top_k_recall(rank_bh, bsky_to_hn, ks=(1, 5, 15, 50)).items()},
            "gh_to_bsky_direct": {str(k): v for k, v in top_k_recall(rank_gb, gh_to_bsky, ks=(1, 5, 15, 50)).items()},
            "oracle_fusion_to_bsky": {str(k): v for k, v in top_k_recall(rank_of, gh_to_bsky, ks=(1, 5, 15, 50)).items()},
            "e2e_fusion_to_bsky": {str(k): v for k, v in top_k_recall(rank_ef, gh_to_bsky, ks=(1, 5, 15, 50)).items()},
        },
    }
    (out_dir / "phase2_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== Phase 2: 2-Platform vs. 3-Platform Controlled Ablation (n={len(triple_bsky_ids)} triples) ===")
    print("-- Direction A: Linking Bluesky -> GitHub (or HN) --")
    print(format_metrics_table("2-Way Bsky->GH (Search)", summary["exp1_bsky_to_gh_search"]))
    print(format_metrics_table("2-Way Bsky->GH (Verify)", summary["exp1_bsky_to_gh_verify"]))
    print(format_metrics_table("2-Way Bsky->HN (Verify)", summary["exp2_bsky_to_hn_verify"]))
    print(format_metrics_table("3-Way Triangle->GH (Embed)", summary["exp4_triangle_to_gh_embed"]))
    print(format_metrics_table("3-Way Triangle->GH (Verify)", summary["exp4_triangle_to_gh_verify"]))
    print(format_metrics_table("3-Way Triangle->HN (Verify)", summary["exp4_triangle_to_hn_verify"]))
    print("\n-- Direction B: Linking GitHub (+HN Fusion) -> Bluesky --")
    print(format_metrics_table("2-Way GH->Bsky (Search)", summary["exp3_gh_to_bsky_direct_search"]))
    print(format_metrics_table("2-Way GH->Bsky (Verify)", summary["exp3_gh_to_bsky_direct_verify"]))
    print(format_metrics_table("3-Way E2E Fusion->Bsky (Ver)", summary["exp3b_e2e_fusion_verify"]))
    print(format_metrics_table("3-Way Oracle Fusion->Bsky (V)", summary["exp3a_oracle_fusion_verify"]))
    print("\nTop-k recall:", json.dumps(summary["topk"], indent=2))


if __name__ == "__main__":
    main()
