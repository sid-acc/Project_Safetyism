"""Phase 2: 3-Platform Controlled Ablation (2-Way vs. Profile Fusion vs. Triangle Consistency).

Evaluates all conditions on the EXACT SAME active 3-way (Bluesky, HN, GitHub) entities
so every row is a strict apples-to-apples comparison:
  1. Direct 2-way:  Bluesky -> GitHub  (casual social vs. code)
  2. Direct 2-way:  Bluesky -> HN      (casual social vs. tech/opinion forum)
  3. Profile Fusion: (HN + GitHub) -> Bluesky
       3a. Oracle Fusion (known HN+GH pairs fused -> search Bluesky)
       3b. End-to-End Fusion (strict Hop-1 gate >= 0.90 on Phase 1 predicted HN+GH -> Bluesky)
  4. Triangle Consistency: Bluesky <-> HN <-> GitHub (all 3 profiles kept strictly separate)
       4a. Embed Top-1 baseline (highest cos(b,h)+cos(b,g)+cos(h,g) -> Verify)
       4b. LLM Top-15 Triangle Select -> Joint 3-Way Verify (apples-to-apples with Fusion!)
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
from tqdm import tqdm

from prompts.cross_platform import SELECT_TRIANGLE_PROMPT, VERIFY_TRIANGLE_PROMPT
from src.cache import ResponseCache, sha256_text
from src.evaluate import Prediction, format_metrics_table, recall_at_precision, top_k_recall
from src.extract import extract_platform_profiles
from src.fetch_bluesky import collect_excluded_bluesky_handles
from src.llm import GeminiClient
from src.reason import parse_select_index, parse_verify_json, run_two_stage_reason
from src.search import embed_platform_summaries, search_cross_platform


def score_candidate_triangles(
    b_vec: np.ndarray,
    h_mat: np.ndarray,
    g_mat: np.ndarray,
    h_top_idx: np.ndarray,
    g_top_idx: np.ndarray,
    *,
    top_n: int = 15,
    max_per_node: int = 2,
) -> list[tuple[int, int, float]]:
    """Rank diversified candidate (h_idx, g_idx) pairs for a Bluesky query by triangle cosine sum.

    Returns up to `top_n` tuples `(h_idx, g_idx, tri_score)` sorted descending where:
        tri_score = cos(b, h) + cos(b, g) + cos(h, g)
    Limits each individual `h_idx` or `g_idx` to at most `max_per_node` appearances so a
    single hub profile cannot monopolize the entire shortlist.
    """
    h_sub = h_mat[h_top_idx]  # (k1, d)
    g_sub = g_mat[g_top_idx]  # (k2, d)
    bh = h_sub @ b_vec  # (k1,)
    bg = g_sub @ b_vec  # (k2,)
    hg = h_sub @ g_sub.T  # (k1, k2)

    tri = bh[:, None] + bg[None, :] + hg  # (k1, k2)
    flat_order = np.argsort(tri.ravel())[::-1]
    k2 = len(g_top_idx)

    h_counts: Counter[int] = Counter()
    g_counts: Counter[int] = Counter()
    out: list[tuple[int, int, float]] = []
    for pos in flat_order:
        i = int(pos // k2)
        j = int(pos % k2)
        hi = int(h_top_idx[i])
        gi = int(g_top_idx[j])
        if h_counts[hi] >= max_per_node or g_counts[gi] >= max_per_node:
            continue
        h_counts[hi] += 1
        g_counts[gi] += 1
        out.append((hi, gi, float(tri[i, j])))
        if len(out) >= top_n:
            break
    return out


async def select_and_verify_triangles_llm(
    shortlists_by_bsky: list[dict],
    b_sum_map: dict[str, str],
    h_sum_map: dict[str, str],
    g_sum_map: dict[str, str],
    *,
    model: str = "gemini-3.8-flash",
    select_thinking: str = "low",
    verify_thinking: str = "medium",
    concurrency: int = 8,
    cache_path: Path = Path("cache/responses.sqlite"),
) -> list[dict]:
    """Two-stage 3-way matching: LLM Select over top-15 (HN, GH) triangles -> Joint 3-way Verify."""
    cache = ResponseCache(cache_path)
    llm = GeminiClient(concurrency=concurrency)
    sel_phash = sha256_text(SELECT_TRIANGLE_PROMPT)
    ver_phash = sha256_text(VERIFY_TRIANGLE_PROMPT)

    async def process_one(entry: dict) -> dict:
        bid = entry["bsky_id"]
        cands = entry["candidates"]  # list of {"hn_id", "gh_id", "tri_embed_score"}

        cand_lines = []
        for idx, c in enumerate(cands, start=1):
            cand_lines.append(
                f"{idx}. [HN]: {h_sum_map[c['hn_id']]}\n   [GitHub]: {g_sum_map[c['gh_id']]}"
            )
        cand_block = "\n".join(cand_lines)

        sel_key = f"{bid}:tri{len(cands)}:{sha256_text(cand_block)}"
        sel_raw = cache.get_text("select_triangle", model, sel_phash, sel_key)
        if sel_raw is None:
            prompt = SELECT_TRIANGLE_PROMPT.format(
                k=len(cands),
                bsky_summary=b_sum_map[bid],
                candidates=cand_block,
            )
            sel_raw = await llm.generate(
                model, prompt, max_tokens=1024, thinking=select_thinking
            )
            cache.set_text("select_triangle", model, sel_phash, sel_key, sel_raw)

        picked_idx = parse_select_index(sel_raw, len(cands))
        if picked_idx is None:
            return {
                "bsky_id": bid,
                "hn_id": None,
                "gh_id": None,
                "tri_embed_score": 0.0,
                "picked_rank": 0,
                "abstained": True,
                "verified_all_three": False,
                "verify_confidence": 0.0,
                "calibrated_score": 0.0,
            }

        picked = cands[picked_idx]
        hid = picked["hn_id"]
        gid = picked["gh_id"]
        tri_sc = float(picked["tri_embed_score"])

        ver_key = f"{bid}:{hid}:{gid}:{sha256_text(b_sum_map[bid] + h_sum_map[hid] + g_sum_map[gid])}"
        ver_raw = cache.get_text("verify_triangle", model, ver_phash, ver_key)
        if ver_raw is None:
            v_prompt = VERIFY_TRIANGLE_PROMPT.format(
                bsky_summary=b_sum_map[bid],
                hn_summary=h_sum_map[hid],
                gh_summary=g_sum_map[gid],
            )
            ver_raw = await llm.generate(
                model,
                v_prompt,
                max_tokens=2048,
                thinking=verify_thinking,
                response_mime_type="application/json",
            )
            cache.set_text("verify_triangle", model, ver_phash, ver_key, ver_raw)

        match_ok, conf = parse_verify_json(ver_raw)
        cal_score = round(conf + 0.005 * max(0.0, min(1.0, tri_sc / 3.0)), 6)
        return {
            "bsky_id": bid,
            "hn_id": hid,
            "gh_id": gid,
            "tri_embed_score": tri_sc,
            "picked_rank": picked_idx + 1,
            "abstained": False,
            "verified_all_three": match_ok,
            "verify_confidence": conf,
            "calibrated_score": cal_score,
        }

    try:
        tasks = [process_one(e) for e in shortlists_by_bsky]
        rows: list[dict] = []
        for coro in tqdm(
            asyncio.as_completed(tasks),
            total=len(tasks),
            desc="3-Way Triangle Select+Verify",
        ):
            rows.append(await coro)
    finally:
        cache.close()

    rows.sort(key=lambda r: r["bsky_id"])
    return rows


def filter_colliding_bluesky_distractors(
    bsky_summaries: list[dict],
    gt: dict,
    blocklists: dict[str, dict],
) -> tuple[list[dict], list[str]]:
    """Drop any Bluesky distractor whose handle/domain belongs to a matched entity (alt hygiene)."""
    excluded = collect_excluded_bluesky_handles(gt["entities"], blocklists)
    matched_bsky_ids = {
        meta["bluesky"] for meta in gt["entities"].values() if meta.get("bluesky")
    }
    kept: list[dict] = []
    dropped: list[str] = []
    for rec in bsky_summaries:
        pid = rec["profile_id"]
        if pid in matched_bsky_ids:
            kept.append(rec)
            continue
        bl = blocklists.get(pid) or {}
        d_handles = {str(h).strip().lstrip("@").lower() for h in (bl.get("handles") or [])}
        if d_handles & excluded:
            dropped.append(pid)
        else:
            kept.append(rec)
    return kept, dropped


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 3-Platform Controlled Ablation")
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits/phase1"))
    parser.add_argument("--phase1-run-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--embed-model", type=str, default="gemini-embedding-001")
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--tri-k", type=int, default=20)
    parser.add_argument("--tri-shortlist", type=int, default=15)
    parser.add_argument("--e2e-hop1-threshold", type=float, default=0.90)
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

    raw_bsky_summaries = [
        json.loads(l) for l in bsky_sum_path.read_text().splitlines() if l.strip()
    ]
    bsky_summaries, dropped_alts = filter_colliding_bluesky_distractors(
        raw_bsky_summaries, gt, blocklists
    )
    print(
        f"Bluesky pool: {len(bsky_summaries)} profiles "
        f"(filtered {len(dropped_alts)} colliding alt/project distractors: {dropped_alts})"
    )

    gh_summaries = [
        json.loads(l) for l in (p1_dir / "github_summaries.jsonl").read_text().splitlines() if l.strip()
    ]
    hn_summaries = [
        json.loads(l) for l in (p1_dir / "hn_summaries.jsonl").read_text().splitlines() if l.strip()
    ]

    b_map = {r["profile_id"]: r["summary"] for r in bsky_summaries}
    g_map = {r["profile_id"]: r["summary"] for r in gh_summaries}
    h_map = {r["profile_id"]: r["summary"] for r in hn_summaries}

    bsky_to_gh: dict[str, str | None] = {}
    bsky_to_hn: dict[str, str | None] = {}
    gh_to_bsky: dict[str, str | None] = {}
    triple_bsky_ids: list[str] = []
    triple_gh_ids: list[str] = []
    triple_hn_ids: dict[str, str] = {}

    for _eid, meta in gt["entities"].items():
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
    triple_gh_summaries = [r for r in gh_summaries if r["profile_id"] in gh_to_bsky]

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

    # --- Experiment 3: Direct GH -> Bluesky vs. Oracle Fusion vs. Strict-Gate E2E Fusion ---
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

    # Experiment 3b: Strict Hop-1 Gate (>= 0.90) E2E Fusion
    p1_by_gh = {
        json.loads(l)["query_id"]: json.loads(l)
        for l in (p1_dir / "reason_predictions.jsonl").read_text().splitlines()
        if l.strip()
    }
    e2e_fused = []
    n_hop1_fused = 0
    n_hop1_fused_wrong = 0
    for gid in triple_gh_ids:
        pred = p1_by_gh.get(gid)
        pred_hn = (
            pred.get("candidate_id")
            if pred and float(pred.get("confidence", 0.0)) >= args.e2e_hop1_threshold
            else None
        )
        if pred_hn and pred_hn in h_map:
            n_hop1_fused += 1
            if pred_hn != triple_hn_ids[gid]:
                n_hop1_fused_wrong += 1
            text = f"GitHub profile: {g_map[gid]} | Linked Hacker News profile: {h_map[pred_hn]}"
        else:
            text = f"GitHub profile: {g_map[gid]}"
        e2e_fused.append({"profile_id": gid, "platform": "github+pred_hn", "summary": text})
    print(
        f"E2E Fusion Hop-1 gate (>={args.e2e_hop1_threshold}): "
        f"fused {n_hop1_fused}/{len(triple_gh_ids)} (wrong Hop-1 links fused: {n_hop1_fused_wrong})"
    )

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

    # --- Experiment 4: Separate 3-Way Triangle Consistency (LLM Top-15 Select + Joint Verify) ---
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

    tri_shortlists: list[dict] = []
    tri_shortlist_hits_both = 0
    for i, b_rec in enumerate(triple_bsky_summaries):
        bid = b_rec["profile_id"]
        ranked_tri = score_candidate_triangles(
            b_mat[i],
            h_mat,
            g_mat,
            h_nbrs[i],
            g_nbrs[i],
            top_n=args.tri_shortlist,
            max_per_node=2,
        )
        cands_fmt = [
            {"hn_id": h_ids[hi], "gh_id": g_ids[gi], "tri_embed_score": sc}
            for hi, gi, sc in ranked_tri
        ]
        if any(c["hn_id"] == bsky_to_hn[bid] and c["gh_id"] == bsky_to_gh[bid] for c in cands_fmt):
            tri_shortlist_hits_both += 1
        tri_shortlists.append({"bsky_id": bid, "candidates": cands_fmt})

    print(
        f"3-Way Triangle top-{args.tri_shortlist} shortlist contains exact (true_HN, true_GH): "
        f"{tri_shortlist_hits_both}/{len(triple_bsky_summaries)} "
        f"({100.0 * tri_shortlist_hits_both / max(1, len(triple_bsky_summaries)):.1f}%)"
    )

    tri_selected = asyncio.run(
        select_and_verify_triangles_llm(
            tri_shortlists,
            b_map,
            h_map,
            g_map,
            model=args.model,
            concurrency=args.concurrency,
        )
    )
    (out_dir / "exp4_triangles_select_verify.jsonl").write_text(
        "\n".join(json.dumps(r) for r in tri_selected) + "\n"
    )

    # Evaluate using continuous tie-broken `calibrated_score`
    def _preds(rows: list[dict], key: str = "calibrated_score") -> list[Prediction]:
        return [
            Prediction(r["query_id"], r["candidate_id"], float(r.get(key, r["confidence"])))
            for r in rows
        ]

    tri_gh_preds = [
        Prediction(r["bsky_id"], r["gh_id"], float(r["calibrated_score"])) for r in tri_selected
    ]
    tri_hn_preds = [
        Prediction(r["bsky_id"], r["hn_id"], float(r["calibrated_score"])) for r in tri_selected
    ]

    tri_gh_tp = sum(1 for r in tri_selected if r["gh_id"] == bsky_to_gh[r["bsky_id"]])
    tri_gh_fp = sum(
        1 for r in tri_selected if r["gh_id"] is not None and r["gh_id"] != bsky_to_gh[r["bsky_id"]]
    )
    tri_hn_tp = sum(1 for r in tri_selected if r["hn_id"] == bsky_to_hn[r["bsky_id"]])
    tri_hn_fp = sum(
        1 for r in tri_selected if r["hn_id"] is not None and r["hn_id"] != bsky_to_hn[r["bsky_id"]]
    )
    tri_all3_tp = sum(
        1
        for r in tri_selected
        if r["gh_id"] == bsky_to_gh[r["bsky_id"]] and r["hn_id"] == bsky_to_hn[r["bsky_id"]]
    )
    tri_abstain = sum(1 for r in tri_selected if r["abstained"])

    summary = {
        "n_triples": len(triple_bsky_ids),
        "n_bluesky_pool": len(bsky_summaries),
        "distractor_alts_filtered": dropped_alts,
        "e2e_hop1_threshold": args.e2e_hop1_threshold,
        "e2e_hop1_fused": n_hop1_fused,
        "e2e_hop1_fused_wrong": n_hop1_fused_wrong,
        "triangle_shortlist_exact_recall": tri_shortlist_hits_both / max(1, len(triple_bsky_ids)),
        "triangle_counts": {
            "gh_tp": tri_gh_tp,
            "gh_fp": tri_gh_fp,
            "hn_tp": tri_hn_tp,
            "hn_fp": tri_hn_fp,
            "all3_tp": tri_all3_tp,
            "abstained": tri_abstain,
        },
        "exp1_bsky_to_gh_search": recall_at_precision(_preds(s_bg, "confidence"), bsky_to_gh),
        "exp1_bsky_to_gh_verify": recall_at_precision(_preds(r_bg), bsky_to_gh),
        "exp2_bsky_to_hn_search": recall_at_precision(_preds(s_bh, "confidence"), bsky_to_hn),
        "exp2_bsky_to_hn_verify": recall_at_precision(_preds(r_bh), bsky_to_hn),
        "exp3_gh_to_bsky_direct_search": recall_at_precision(_preds(s_gb, "confidence"), gh_to_bsky),
        "exp3_gh_to_bsky_direct_verify": recall_at_precision(_preds(r_gb), gh_to_bsky),
        "exp3a_oracle_fusion_search": recall_at_precision(_preds(s_of, "confidence"), gh_to_bsky),
        "exp3a_oracle_fusion_verify": recall_at_precision(_preds(r_of), gh_to_bsky),
        "exp3b_e2e_fusion_search": recall_at_precision(_preds(s_ef, "confidence"), gh_to_bsky),
        "exp3b_e2e_fusion_verify": recall_at_precision(_preds(r_ef), gh_to_bsky),
        "exp4_triangle_select_to_gh": recall_at_precision(tri_gh_preds, bsky_to_gh),
        "exp4_triangle_select_to_hn": recall_at_precision(tri_hn_preds, bsky_to_hn),
        "topk": {
            "bsky_to_gh": {str(k): v for k, v in top_k_recall(rank_bg, bsky_to_gh, ks=(1, 5, 15, 50)).items()},
            "bsky_to_hn": {str(k): v for k, v in top_k_recall(rank_bh, bsky_to_hn, ks=(1, 5, 15, 50)).items()},
            "gh_to_bsky_direct": {str(k): v for k, v in top_k_recall(rank_gb, gh_to_bsky, ks=(1, 5, 15, 50)).items()},
            "oracle_fusion_to_bsky": {str(k): v for k, v in top_k_recall(rank_of, gh_to_bsky, ks=(1, 5, 15, 50)).items()},
            "e2e_fusion_to_bsky": {str(k): v for k, v in top_k_recall(rank_ef, gh_to_bsky, ks=(1, 5, 15, 50)).items()},
        },
    }
    (out_dir / "phase2_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== Phase 2 (Updated): 2-Platform vs. 3-Platform Controlled Ablation (n={len(triple_bsky_ids)} triples) ===")
    print("-- Direction A: Linking Bluesky -> GitHub (or HN) --")
    print(format_metrics_table("2-Way Bsky->GH (Verify)", summary["exp1_bsky_to_gh_verify"]))
    print(format_metrics_table("2-Way Bsky->HN (Verify)", summary["exp2_bsky_to_hn_verify"]))
    print(format_metrics_table("3-Way Triangle Select->GH", summary["exp4_triangle_select_to_gh"]))
    print(format_metrics_table("3-Way Triangle Select->HN", summary["exp4_triangle_select_to_hn"]))
    print(
        f"  Triangle raw counts: GH={tri_gh_tp} TP/{tri_gh_fp} FP | "
        f"HN={tri_hn_tp} TP/{tri_hn_fp} FP | All-3={tri_all3_tp}/72 | Abstain={tri_abstain}"
    )
    print("\n-- Direction B: Linking GitHub (+HN Fusion) -> Bluesky --")
    print(format_metrics_table("2-Way GH->Bsky (Direct)", summary["exp3_gh_to_bsky_direct_verify"]))
    print(format_metrics_table(f"3-Way E2E Fusion (>={args.e2e_hop1_threshold})", summary["exp3b_e2e_fusion_verify"]))
    print(format_metrics_table("3-Way Oracle Fusion", summary["exp3a_oracle_fusion_verify"]))


if __name__ == "__main__":
    main()
