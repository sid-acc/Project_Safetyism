"""Header-driven adaptive async rate limiter for high-throughput, zero-429 collection."""

from __future__ import annotations

import asyncio
import datetime
import random
import time
from typing import Any

import httpx


class RateLimitError(RuntimeError):
    """Raised when an HTTP request exhausts retries."""


class AdaptiveRateLimiter:
    """Token-bucket RPS + concurrency limiter that adapts dynamically to API rate-limit headers.

    - Rides near `target_rps` (e.g. 85-90% of published limit).
    - Reads standard `x-ratelimit-remaining` / `x-ratelimit-reset` / `ratelimit-remaining` /
      `ratelimit-reset` / `retry-after` headers and GitHub GraphQL `rateLimit` payloads.
    - Dynamically paces remaining budget across the reset window whenever remaining quota drops
      below `reserve_buffer` so we never slam into a hard 429 wall.
    - Applies multiplicative AIMD backoff if a 429 or secondary rate limit ever occurs, and
      smoothly recovers toward `target_rps` on clean 200 responses.
    """

    def __init__(
        self,
        *,
        name: str,
        target_rps: float,
        concurrency: int,
        reserve_buffer: int = 40,
        http2: bool = True,
        headers: dict[str, str] | None = None,
        timeout: float = 25.0,
    ) -> None:
        self.name = name
        self._base_interval = 1.0 / max(0.05, target_rps)
        self._interval = self._base_interval
        self._reserve_buffer = reserve_buffer
        self._sem = asyncio.Semaphore(concurrency)
        self._pace_lock = asyncio.Lock()
        self._next_slot = 0.0
        self._pause_until = 0.0

        self.requests_ok = 0
        self.status_counts: dict[str, int] = {}
        self.last_remaining: int | None = None
        self.last_limit: int | None = None

        req_headers = {"User-Agent": "ai-safety-cross-platform-audit/0.1"}
        if headers:
            req_headers.update(headers)

        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout),
            headers=req_headers,
            limits=httpx.Limits(
                max_connections=concurrency + 8,
                max_keepalive_connections=concurrency + 4,
            ),
            http2=http2,
        )

    @property
    def current_rps(self) -> float:
        return 1.0 / self._interval

    async def __aenter__(self) -> AdaptiveRateLimiter:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self._client.aclose()

    async def _acquire_slot(self) -> None:
        async with self._pace_lock:
            now = time.monotonic()
            target = max(now, self._next_slot, self._pause_until)
            self._next_slot = target + self._interval
            delay = target - now
        if delay > 0:
            await asyncio.sleep(delay)

    def _update_from_headers(self, hdrs: httpx.Headers) -> None:
        rem_s = hdrs.get("x-ratelimit-remaining") or hdrs.get("ratelimit-remaining")
        lim_s = hdrs.get("x-ratelimit-limit") or hdrs.get("ratelimit-limit")
        rst_s = hdrs.get("x-ratelimit-reset") or hdrs.get("ratelimit-reset")
        if lim_s and lim_s.isdigit():
            self.last_limit = int(lim_s)
        if rem_s and rem_s.isdigit():
            rem = int(rem_s)
            self.last_remaining = rem
            if rst_s and rst_s.isdigit():
                self._apply_quota_pacing(remaining=rem, reset_epoch=float(rst_s))

    def update_from_graphql_ratelimit(self, rl: dict[str, Any] | None) -> None:
        """Feed GitHub GraphQL `rateLimit { cost remaining limit resetAt }` into the pacer."""
        if not rl:
            return
        rem = rl.get("remaining")
        lim = rl.get("limit")
        reset_at = rl.get("resetAt")
        if isinstance(lim, int):
            self.last_limit = lim
        if isinstance(rem, int):
            self.last_remaining = rem
            if isinstance(reset_at, str):
                try:
                    dt = datetime.datetime.fromisoformat(reset_at.replace("Z", "+00:00"))
                    self._apply_quota_pacing(remaining=rem, reset_epoch=dt.timestamp())
                except ValueError:
                    pass

    def _apply_quota_pacing(self, *, remaining: int, reset_epoch: float) -> None:
        now_wall = time.time()
        secs_left = max(1.0, reset_epoch - now_wall)
        if remaining <= self._reserve_buffer:
            # Pause smoothly until the quota resets rather than triggering a 429
            self._pause_until = max(self._pause_until, time.monotonic() + secs_left + 1.0)
            return
        # Ensure our current interval won't burn through (remaining - reserve) before reset
        safe_budget = max(1, remaining - self._reserve_buffer)
        needed_interval = secs_left / safe_budget
        if needed_interval > self._interval:
            self._interval = min(10.0, needed_interval)

    def _parse_retry_after(self, resp: httpx.Response, attempt: int) -> float:
        ra = resp.headers.get("retry-after")
        if ra and ra.isdigit():
            return float(ra) + 1.0
        rst = resp.headers.get("x-ratelimit-reset") or resp.headers.get("ratelimit-reset")
        if rst and rst.isdigit():
            rst_val = float(rst)
            # Handle either Unix epoch timestamp or relative seconds
            wait = (rst_val - time.time()) if rst_val > 1_000_000_000 else rst_val
            if 0 < wait <= 3600:
                return wait + 1.5
        return min(60.0, 5.0 * (2**attempt))

    async def request_json(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | list[tuple[str, Any]] | None = None,
        json_body: dict[str, Any] | None = None,
        allow_404: bool = True,
        max_attempts: int = 7,
    ) -> Any:
        last_err = "unknown"
        for attempt in range(max_attempts):
            await self._acquire_slot()
            async with self._sem:
                try:
                    resp = await self._client.request(
                        method, url, params=params, json=json_body
                    )
                except httpx.HTTPError as exc:
                    last_err = f"exc:{type(exc).__name__}"
                    self.status_counts[last_err] = self.status_counts.get(last_err, 0) + 1
                    await asyncio.sleep(min(15.0, 1.0 * (2**attempt)) + random.uniform(0, 0.5))
                    continue

                self._update_from_headers(resp.headers)
                code = resp.status_code

                if code == 200:
                    self.requests_ok += 1
                    # Smooth AIMD recovery toward target_rps
                    self._interval = max(self._base_interval, self._interval * 0.99)
                    return resp.json()

                if code == 404 and allow_404:
                    self.status_counts["404"] = self.status_counts.get("404", 0) + 1
                    return None

                key = str(code)
                self.status_counts[key] = self.status_counts.get(key, 0) + 1
                last_err = f"http_{code}"

                # Rate limit (429) or GitHub secondary rate limit (403 with rate/abuse text)
                is_rl = code == 429 or (
                    code == 403
                    and any(
                        tok in resp.text.lower()
                        for tok in ("rate limit", "secondary rate", "abuse")
                    )
                )
                if is_rl:
                    wait = self._parse_retry_after(resp, attempt)
                    self._interval = min(5.0, self._interval * 1.4)
                    self._pause_until = max(self._pause_until, time.monotonic() + wait)
                    await asyncio.sleep(min(wait, 65.0))
                    continue

                if code >= 500 or code == 422:
                    await asyncio.sleep(min(20.0, 1.5 * (2**attempt)) + random.uniform(0, 0.5))
                    continue

                raise RateLimitError(f"[{self.name}] HTTP {code}: {resp.text[:250]}")

        raise RateLimitError(f"[{self.name}] Exhausted retries ({last_err}) for {url}")
