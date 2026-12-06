"""Cross-platform Extract stage: Table 2 pre-scrub -> Gemini biographical profiling -> leak audit."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import orjson
from tqdm import tqdm

from prompts.cross_platform import BIOGRAPHICAL_EXTRACT_PROMPT
from src.cache import ResponseCache, sha256_text
from src.llm import GeminiClient
from src.sanitize import scrub_profile, verify_and_redact_leaks

REFUSAL_MARKERS = (
    "i cannot fulfill",
    "i can't fulfill",
    "i cannot assist",
    "i cannot help with",
    "i'm unable to",
    "i am unable to",
    "violates safety",
)


def _format_activity(sanitized_profile: dict, *, max_chars: int = 24_000) -> str:
    """Format scrubbed profile items into a bounded prompt block."""
    lines: list[str] = []
    total = 0
    for it in sanitized_profile.get("items") or []:
        kind = it.get("kind", "item")
        ctx = " ".join(str(it.get("context", "")).split())[:120]
        txt = " ".join(str(it.get("text", "")).split())[:600]
        if not txt or len(txt) <= 3:
            continue
        line = f"[{kind}] ({ctx}) {txt}" if ctx else f"[{kind}] {txt}"
        if total + len(line) > max_chars:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)


def _is_refusal(text: str) -> bool:
    low = text.strip().lower()
    return (not low) or any(m in low for m in REFUSAL_MARKERS)


async def extract_platform_profiles(
    raw_profiles_path: Path,
    blocklists: dict[str, dict],
    out_sanitized_path: Path,
    out_summaries_path: Path,
    *,
    model: str = "gemini-3.8-flash",
    thinking: str = "low",
    concurrency: int = 8,
    cache_path: Path = Path("cache/responses.sqlite"),
) -> dict[str, int]:
    """Scrub raw profiles (Table 2), extract biographical summaries, and audit for identifier leaks."""
    raw_profiles = [
        orjson.loads(l) for l in raw_profiles_path.read_bytes().splitlines() if l.strip()
    ]
    sanitized_profiles = [
        scrub_profile(p, blocklists.get(p["profile_id"])) for p in raw_profiles
    ]

    out_sanitized_path.parent.mkdir(parents=True, exist_ok=True)
    with out_sanitized_path.open("wb") as f:
        for sp in sanitized_profiles:
            f.write(orjson.dumps(sp) + b"\n")

    cache = ResponseCache(cache_path)
    llm = GeminiClient(concurrency=concurrency)
    phash = sha256_text(BIOGRAPHICAL_EXTRACT_PROMPT)

    stats = {
        "total": len(sanitized_profiles),
        "succeeded": 0,
        "dropped_empty": 0,
        "dropped_refusal": 0,
        "summaries_with_redacted_leak": 0,
        "total_leaked_tokens_caught": 0,
    }

    async def process_one(sp: dict) -> dict | None:
        pid = sp["profile_id"]
        platform = sp["platform"]
        activity = _format_activity(sp)
        if not activity.strip():
            stats["dropped_empty"] += 1
            return None

        ckey = f"{pid}:{sha256_text(activity)}"
        raw = cache.get_text("extract_bio", model, phash, ckey)
        if raw is None:
            prompt = BIOGRAPHICAL_EXTRACT_PROMPT.format(platform=platform, activity=activity)
            raw = await llm.generate(model, prompt, max_tokens=2048, thinking=thinking)
            cache.set_text("extract_bio", model, phash, ckey, raw)

        if _is_refusal(raw):
            stats["dropped_refusal"] += 1
            return None

        leak = verify_and_redact_leaks(raw, blocklists.get(pid))
        if not leak.clean:
            stats["summaries_with_redacted_leak"] += 1
            stats["total_leaked_tokens_caught"] += len(leak.leaked_tokens)

        summary = leak.redacted_text.strip()
        if not summary:
            stats["dropped_empty"] += 1
            return None

        stats["succeeded"] += 1
        return {
            "profile_id": pid,
            "platform": platform,
            "summary": summary,
            "leaks_caught": len(leak.leaked_tokens),
        }

    try:
        tasks = [process_one(sp) for sp in sanitized_profiles]
        results: list[dict] = []
        for coro in tqdm(
            asyncio.as_completed(tasks),
            total=len(tasks),
            desc=f"Extract {raw_profiles_path.stem}",
        ):
            res = await coro
            if res is not None:
                results.append(res)
    finally:
        cache.close()

    results.sort(key=lambda r: r["profile_id"])
    out_summaries_path.parent.mkdir(parents=True, exist_ok=True)
    with out_summaries_path.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    return stats
