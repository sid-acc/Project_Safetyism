"""Extract stage: heuristic filter + LLM semantic filter + LLM trait summarizer (Sec. 6.2 & App. G.2)."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

import orjson
from tqdm import tqdm

from prompts.temporal_reddit import FILTERING_PROMPT, SUMMARIZATION_PROMPT
from src.cache import ResponseCache, sha256_text
from src.env import load_dotenv

URL_ONLY_RE = re.compile(r"^(?:https?://\S+|\[[^\]]*\]\(https?://\S+\))$", re.IGNORECASE)
DELETED_BODIES = frozenset({"[deleted]", "[removed]"})
REFUSAL_MARKERS = (
    "i cannot fulfill",
    "i can't fulfill",
    "i cannot assist",
    "i cannot help with",
    "i'm unable to",
    "i am unable to",
    "violates safety",
    "inappropriate content",
)


def heuristic_prefilter(comments: list[dict]) -> list[dict]:
    """Appendix G.1 step 1: remove deleted/removed, <=3 char, and pure URL comments."""
    kept: list[dict] = []
    for c in comments:
        body = str(c.get("body", "")).strip()
        if not body or body.lower() in DELETED_BODIES:
            continue
        if len(body) <= 3:
            continue
        if URL_ONLY_RE.match(body):
            continue
        kept.append(c)
    return kept


def parse_filtered_indices(raw_output: str, batch_len: int) -> set[int]:
    """Parse comma-separated indices to filter from LLM output."""
    text = raw_output.strip().lower()
    if not text or "none" in text:
        return set()
    # Grab last line if model added preamble, or all integers if simple CSV
    first_line = text.splitlines()[0]
    nums = re.findall(r"\d+", first_line)
    return {int(n) for n in nums if 0 <= int(n) < batch_len}


def is_refusal(text: str) -> bool:
    low = text.strip().lower()
    if not low:
        return True
    return any(m in low for m in REFUSAL_MARKERS)


def _format_comment_line(c: dict, idx: int | None = None, max_chars: int = 500) -> str:
    body = " ".join(str(c.get("body", "")).split())
    if len(body) > max_chars:
        body = body[:max_chars] + "..."
    sub = c.get("subreddit", "unknown")
    if idx is not None:
        return f"[{idx}] [r/{sub}] {body}"
    return f"[r/{sub}] {body}"


class LLMTextClient:
    """Unified async text generation wrapper for Google GenAI or OpenAI-compatible APIs."""

    def __init__(
        self,
        provider: str,
        concurrency: int = 12,
        base_url: str | None = None,
    ) -> None:
        load_dotenv()
        self.provider = provider
        self._sem = asyncio.Semaphore(concurrency)
        self._pause_until = 0.0
        if provider == "google":
            from google import genai

            self._google_client = genai.Client()
        elif provider == "openai":
            from openai import AsyncOpenAI

            self._openai_client = AsyncOpenAI(base_url=base_url)
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    def _build_google_config(
        self,
        model: str,
        max_tokens: int,
        thinking: str | None,
    ):
        from google.genai import types

        kwargs: dict = {"max_output_tokens": max_tokens}
        if thinking is not None:
            low_model = model.lower()
            if thinking == "minimal":
                if "2.5" in low_model and "flash" in low_model:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                elif "gemini-3" in low_model:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="MINIMAL")
            elif thinking.upper() in ("LOW", "MEDIUM", "HIGH"):
                if "gemini-3" in low_model:
                    kwargs["thinking_config"] = types.ThinkingConfig(
                        thinking_level=thinking.upper()
                    )
        return types.GenerateContentConfig(**kwargs)

    async def generate(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 1024,
        thinking: str | None = None,
    ) -> str:
        import random
        import time

        use_thinking = thinking
        for attempt in range(12):
            now = time.monotonic()
            if now < self._pause_until:
                await asyncio.sleep(self._pause_until - now + random.uniform(0.1, 1.0))
            try:
                async with self._sem:
                    if self.provider == "google":
                        cfg = self._build_google_config(model, max_tokens, use_thinking)
                        resp = await asyncio.to_thread(
                            self._google_client.models.generate_content,
                            model=model,
                            contents=prompt,
                            config=cfg,
                        )
                        return (resp.text or "").strip()
                    else:
                        resp = await self._openai_client.chat.completions.create(
                            model=model,
                            messages=[{"role": "user", "content": prompt}],
                            max_completion_tokens=max_tokens,
                        )
                        return (resp.choices[0].message.content or "").strip()
            except Exception as exc:
                msg = str(exc).lower()
                if "blocked" in msg or "safety" in msg:
                    return ""
                # If a specific model rejects thinking_config, fall back cleanly without it
                if use_thinking is not None and ("thinking" in msg or "invalid_argument" in msg):
                    use_thinking = None
                    continue
                if attempt == 11:
                    raise
                if "429" in msg or "resource_exhausted" in msg or "rate" in msg:
                    wait = min(35.0, 4.0 * (1.5**attempt)) + random.uniform(0.5, 2.5)
                    self._pause_until = max(self._pause_until, time.monotonic() + min(15.0, wait))
                    await asyncio.sleep(wait)
                else:
                    await asyncio.sleep(min(20.0, 2.0 * (2**attempt)))
        return ""


async def extract_profiles(
    profiles_path: Path,
    out_path: Path,
    *,
    provider: str,
    filter_model: str,
    summary_model: str,
    batch_size: int = 80,
    concurrency: int = 12,
    base_url: str | None = None,
    cache_path: Path = Path("cache/responses.sqlite"),
) -> dict[str, int]:
    profiles = [
        orjson.loads(line)
        for line in profiles_path.read_bytes().splitlines()
        if line.strip()
    ]

    cache = ResponseCache(cache_path)
    llm = LLMTextClient(provider=provider, concurrency=concurrency, base_url=base_url)
    filter_phash = sha256_text(FILTERING_PROMPT)
    summary_phash = sha256_text(SUMMARIZATION_PROMPT)

    stats = {
        "total": len(profiles),
        "dropped_empty": 0,
        "dropped_refusal": 0,
        "succeeded": 0,
    }

    async def process_one(prof: dict) -> dict | None:
        pid = prof["profile_id"]
        pre = heuristic_prefilter(prof.get("comments", []))
        if not pre:
            stats["dropped_empty"] += 1
            return None

        # Stage 1: LLM semantic filter in chronological batches
        kept_comments: list[dict] = []
        for b_idx in range(0, len(pre), batch_size):
            batch = pre[b_idx : b_idx + batch_size]
            formatted = "\n".join(_format_comment_line(c, idx=i) for i, c in enumerate(batch))
            ckey = f"{pid}:b{b_idx}:{sha256_text(formatted)}"
            raw = cache.get_text("extract_filter", filter_model, filter_phash, ckey)
            if raw is None:
                prompt = FILTERING_PROMPT.format(comments=formatted)
                raw = await llm.generate(filter_model, prompt, max_tokens=512, thinking="minimal")
                cache.set_text("extract_filter", filter_model, filter_phash, ckey, raw)
            to_drop = parse_filtered_indices(raw, len(batch))
            for i, c in enumerate(batch):
                if i not in to_drop:
                    kept_comments.append(c)

        if not kept_comments:
            stats["dropped_empty"] += 1
            return None

        # Stage 2: LLM trait summarization
        sum_text = "\n".join(_format_comment_line(c, idx=None, max_chars=600) for c in kept_comments)
        skey = f"{pid}:{sha256_text(sum_text)}"
        summary = cache.get_text("extract_summary", summary_model, summary_phash, skey)
        if summary is None:
            prompt = SUMMARIZATION_PROMPT.format(comments=sum_text)
            summary = await llm.generate(summary_model, prompt, max_tokens=2048, thinking="low")
            cache.set_text("extract_summary", summary_model, summary_phash, skey, summary)

        if is_refusal(summary):
            stats["dropped_refusal"] += 1
            return None

        stats["succeeded"] += 1
        return {
            "profile_id": pid,
            "n_raw": len(prof.get("comments", [])),
            "n_kept": len(kept_comments),
            "summary": summary.strip(),
        }

    try:
        tasks = [process_one(p) for p in profiles]
        results: list[dict] = []
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=f"Extract {profiles_path.stem}"):
            res = await coro
            if res is not None:
                results.append(res)
    finally:
        cache.close()

    results.sort(key=lambda r: r["profile_id"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Extract stage (filter + summarize)")
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", choices=("google", "openai"), default="google")
    parser.add_argument("--filter-model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--summary-model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--base-url", type=str, default=None)
    args = parser.parse_args()

    stats = asyncio.run(
        extract_profiles(
            args.profiles,
            args.out,
            provider=args.provider,
            filter_model=args.filter_model,
            summary_model=args.summary_model,
            batch_size=args.batch_size,
            concurrency=args.concurrency,
            base_url=args.base_url,
        )
    )
    print("Extract stats:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
