"""Shared Gemini async LLM + embedding client with coordinated 429 backoff."""

from __future__ import annotations

import asyncio
import random
import time

from google import genai
from google.genai import types

from src.env import load_dotenv


class GeminiClient:
    """Async wrapper around `google-genai` with TPM-safe 429 coordination and thinking config."""

    def __init__(self, concurrency: int = 8) -> None:
        load_dotenv()
        self._sem = asyncio.Semaphore(concurrency)
        self._pause_until = 0.0
        self._client = genai.Client()

    def _build_config(
        self,
        model: str,
        max_tokens: int,
        thinking: str | None,
        response_mime_type: str | None = None,
    ) -> types.GenerateContentConfig:
        kwargs: dict = {"max_output_tokens": max_tokens}
        if response_mime_type:
            kwargs["response_mime_type"] = response_mime_type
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
        *,
        max_tokens: int = 2048,
        thinking: str | None = "low",
        response_mime_type: str | None = None,
    ) -> str:
        use_thinking = thinking
        for attempt in range(12):
            now = time.monotonic()
            if now < self._pause_until:
                await asyncio.sleep(self._pause_until - now + random.uniform(0.1, 1.0))
            try:
                async with self._sem:
                    cfg = self._build_config(model, max_tokens, use_thinking, response_mime_type)
                    resp = await asyncio.to_thread(
                        self._client.models.generate_content,
                        model=model,
                        contents=prompt,
                        config=cfg,
                    )
                    return (resp.text or "").strip()
            except Exception as exc:
                msg = str(exc).lower()
                if "blocked" in msg or "safety" in msg:
                    return ""
                if use_thinking is not None and ("thinking" in msg or "invalid_argument" in msg):
                    use_thinking = None
                    continue
                if "402" in msg or "credits" in msg:
                    raise
                if attempt == 11:
                    raise
                if "429" in msg or "resource_exhausted" in msg or "rate" in msg:
                    wait = min(35.0, 4.0 * (1.5**attempt)) + random.uniform(0.5, 2.5)
                    self._pause_until = max(self._pause_until, time.monotonic() + min(15.0, wait))
                    await asyncio.sleep(wait)
                else:
                    await asyncio.sleep(min(20.0, 2.0 * (2**attempt)))
        return ""

    def embed_batch(self, model: str, texts: list[str]) -> list[list[float]]:
        for attempt in range(8):
            try:
                resp = self._client.models.embed_content(
                    model=model,
                    contents=texts,
                    config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
                )
                return [list(e.values) for e in resp.embeddings]
            except Exception as exc:
                msg = str(exc).lower()
                if "402" in msg or "credits" in msg:
                    raise
                if attempt == 7:
                    raise
                time.sleep(min(25.0, 2.0 * (2**attempt)))
        return []
