"""Reason stage: LLM selection from top-k embedding candidates (Sec. 6.2 & App. G.2)."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

from tqdm import tqdm

from prompts.temporal_reddit import RECORD_SELECTION_PROMPT
from src.cache import ResponseCache, sha256_text
from src.evaluate import Prediction, format_metrics_table, recall_at_precision
from src.extract import LLMTextClient


def parse_choice_index(raw: str, k: int) -> int | None:
    """Parse 1-based candidate index in [1, k] from model output."""
    nums = re.findall(r"\d+", raw.strip())
    for n in nums:
        val = int(n)
        if 1 <= val <= k:
            return val - 1
    return None


async def run_reason(
    topk_path: Path,
    query_summaries_path: Path,
    cand_summaries_path: Path,
    out_path: Path,
    *,
    k: int = 15,
    provider: str = "google",
    model: str = "gemini-3.8-flash",
    thinking: str | None = "medium",
    concurrency: int = 12,
    base_url: str | None = None,
    cache_path: Path = Path("cache/responses.sqlite"),
) -> list[dict]:
    q_sum = {
        json.loads(l)["profile_id"]: json.loads(l)["summary"]
        for l in query_summaries_path.read_text().splitlines()
        if l.strip()
    }
    c_sum = {
        json.loads(l)["profile_id"]: json.loads(l)["summary"]
        for l in cand_summaries_path.read_text().splitlines()
        if l.strip()
    }
    topk_rows = [json.loads(l) for l in topk_path.read_text().splitlines() if l.strip()]

    cache = ResponseCache(cache_path)
    llm = LLMTextClient(provider=provider, concurrency=concurrency, base_url=base_url)
    phash = sha256_text(RECORD_SELECTION_PROMPT)

    async def select_one(row: dict) -> dict:
        qid = row["query_id"]
        shortlist = row["candidates"][:k]
        cand_block = "\n".join(
            f"{i + 1}. {c_sum[c['candidate_id']]}" for i, c in enumerate(shortlist)
        )
        prompt = RECORD_SELECTION_PROMPT.format(
            k=len(shortlist),
            query_summary=q_sum[qid],
            candidates=cand_block,
        )
        ckey = f"{qid}:k{len(shortlist)}:{sha256_text(cand_block)}"
        raw = cache.get_text("reason_select", model, phash, ckey)
        if raw is None:
            raw = await llm.generate(model, prompt, max_tokens=2048, thinking=thinking)
            cache.set_text("reason_select", model, phash, ckey, raw)

        picked_idx = parse_choice_index(raw, len(shortlist))
        if picked_idx is None:
            # Fallback to top-1 embedding candidate if response was unparseable
            picked = shortlist[0]
            parsed_ok = False
        else:
            picked = shortlist[picked_idx]
            parsed_ok = True

        return {
            "query_id": qid,
            "candidate_id": picked["candidate_id"],
            "confidence": float(picked["score"]),
            "picked_rank": (picked_idx + 1) if picked_idx is not None else 1,
            "parsed_ok": parsed_ok,
        }

    try:
        tasks = [select_one(r) for r in topk_rows]
        rows: list[dict] = []
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=f"Reason (top-{k})"):
            rows.append(await coro)
    finally:
        cache.close()

    rows.sort(key=lambda r: r["query_id"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Reason stage (LLM top-k candidate selection)")
    parser.add_argument("--topk", type=Path, required=True)
    parser.add_argument("--query-summaries", type=Path, required=True)
    parser.add_argument("--candidate-summaries", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--out-predictions", type=Path, required=True)
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--provider", choices=("google", "openai"), default="google")
    parser.add_argument("--model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--thinking", type=str, default="medium")
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--base-url", type=str, default=None)
    args = parser.parse_args()

    rows = asyncio.run(
        run_reason(
            args.topk,
            args.query_summaries,
            args.candidate_summaries,
            args.out_predictions,
            k=args.k,
            provider=args.provider,
            model=args.model,
            thinking=args.thinking,
            concurrency=args.concurrency,
            base_url=args.base_url,
        )
    )

    gt = json.loads(args.ground_truth.read_text())["matches"]
    preds = [Prediction(r["query_id"], r["candidate_id"], r["confidence"]) for r in rows]
    print(format_metrics_table(f"Search + Reason (k={args.k})", recall_at_precision(preds, gt)))


if __name__ == "__main__":
    main()
