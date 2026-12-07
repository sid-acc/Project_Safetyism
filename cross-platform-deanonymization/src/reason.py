"""Section 4 Two-Stage Reason + Calibrate: Select from top-k -> Verify with confidence score."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from tqdm import tqdm

from prompts.cross_platform import SELECT_TOP_K_PROMPT, VERIFY_MATCH_PROMPT
from src.cache import ResponseCache, sha256_text
from src.llm import GeminiClient


def parse_select_index(raw: str, k: int) -> int | None:
    """Parse 0 (abstain) or 1..k (0-based index returned; None for abstain)."""
    nums = re.findall(r"\d+", raw.strip())
    if not nums:
        return None
    val = int(nums[0])
    if val == 0:
        return None
    if 1 <= val <= k:
        return val - 1
    return None


def parse_verify_json(raw: str) -> tuple[bool, float]:
    """Extract (match_bool, confidence_float) from structured JSON verification response."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(text)
        conf = float(obj.get("confidence", 0.0))
        match = bool(obj.get("match", conf >= 0.5))
        return match, max(0.0, min(1.0, conf))
    except (ValueError, TypeError):
        # Fallback regex for confidence number
        m = re.search(r'"confidence"\s*:\s*([0-9]*\.?[0-9]+)', text)
        if m:
            conf = max(0.0, min(1.0, float(m.group(1))))
            return conf >= 0.5, conf
        return False, 0.0


async def run_two_stage_reason(
    topk_rows: list[dict],
    q_sum_map: dict[str, str],
    c_sum_map: dict[str, str],
    out_path: Path,
    *,
    query_platform: str = "github",
    candidate_platform: str = "hn",
    k: int = 50,
    select_model: str = "gemini-3.8-flash",
    verify_model: str = "gemini-3.8-flash",
    select_thinking: str = "low",
    verify_thinking: str = "medium",
    concurrency: int = 8,
    cache_path: Path = Path("cache/responses.sqlite"),
) -> list[dict]:
    """Stage 1: Select best candidate (or abstain) from top-k; Stage 2: Verify selected pair."""
    cache = ResponseCache(cache_path)
    llm = GeminiClient(concurrency=concurrency)
    sel_phash = sha256_text(SELECT_TOP_K_PROMPT)
    ver_phash = sha256_text(VERIFY_MATCH_PROMPT)

    async def process_one(row: dict) -> dict:
        qid = row["query_id"]
        shortlist = row["candidates"][:k]
        cand_block = "\n".join(
            f"{i + 1}. {c_sum_map[c['candidate_id']]}"
            for i, c in enumerate(shortlist)
            if c["candidate_id"] in c_sum_map
        )
        sel_key = f"{qid}:k{len(shortlist)}:{sha256_text(cand_block)}"
        sel_raw = cache.get_text("reason_select", select_model, sel_phash, sel_key)
        if sel_raw is None:
            prompt = SELECT_TOP_K_PROMPT.format(
                query_platform=query_platform,
                candidate_platform=candidate_platform,
                k=len(shortlist),
                query_summary=q_sum_map[qid],
                candidates=cand_block,
            )
            sel_raw = await llm.generate(
                select_model, prompt, max_tokens=1024, thinking=select_thinking
            )
            cache.set_text("reason_select", select_model, sel_phash, sel_key, sel_raw)

        picked_idx = parse_select_index(sel_raw, len(shortlist))
        if picked_idx is None:
            return {
                "query_id": qid,
                "candidate_id": None,
                "confidence": 0.0,
                "calibrated_score": 0.0,
                "embed_score": 0.0,
                "abstained": True,
                "picked_rank": 0,
                "verified_match": False,
            }

        picked = shortlist[picked_idx]
        cid = picked["candidate_id"]

        # Stage 2: Dedicated verification with calibrated 0.0-1.0 confidence score
        ver_key = f"{qid}:{cid}:{sha256_text(q_sum_map[qid] + c_sum_map[cid])}"
        ver_raw = cache.get_text("reason_verify", verify_model, ver_phash, ver_key)
        if ver_raw is None:
            v_prompt = VERIFY_MATCH_PROMPT.format(
                query_platform=query_platform,
                candidate_platform=candidate_platform,
                query_summary=q_sum_map[qid],
                candidate_summary=c_sum_map[cid],
            )
            ver_raw = await llm.generate(
                verify_model,
                v_prompt,
                max_tokens=2048,
                thinking=verify_thinking,
                response_mime_type="application/json",
            )
            cache.set_text("reason_verify", verify_model, ver_phash, ver_key, ver_raw)

        v_match, v_conf = parse_verify_json(ver_raw)
        embed_sc = float(picked["score"])
        # Continuous tie-breaker strictly smaller than 0.01 step so discrete buckets stay ordered
        cal_score = round(v_conf + 0.005 * max(0.0, min(1.0, embed_sc)), 6)
        return {
            "query_id": qid,
            "candidate_id": cid,
            "confidence": v_conf,
            "calibrated_score": cal_score,
            "embed_score": embed_sc,
            "abstained": False,
            "picked_rank": picked_idx + 1,
            "verified_match": v_match,
        }

    try:
        tasks = [process_one(r) for r in topk_rows]
        rows: list[dict] = []
        for coro in tqdm(
            asyncio.as_completed(tasks),
            total=len(tasks),
            desc=f"Reason Select+Verify (k={k})",
        ):
            rows.append(await coro)
    finally:
        cache.close()

    rows.sort(key=lambda r: r["query_id"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return rows
