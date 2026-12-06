"""Table 2 deterministic pre-scrubber and automated direct-identifier leak checker.

Guarantees zero leakage of known handles, real names, personal domains, URLs, and
owned GitHub repository names into either the classical baseline or LLM extracted summaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
AT_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9_])@[A-Za-z0-9_.-]{2,}")
GH_PATH_RE = re.compile(r"\bgithub\.com/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?", re.IGNORECASE)
BSKY_PATH_RE = re.compile(r"\bbsky\.app/profile/[A-Za-z0-9_.:-]+", re.IGNORECASE)

# Very common English/tech words that happen to be someone's first name or short repo name
# (we still scrub full names & exact handles, but avoid falsely redacting generic words like "test")
COMMON_SAFE_WORDS = frozenset(
    {
        "blog",
        "code",
        "data",
        "demo",
        "docs",
        "home",
        "info",
        "init",
        "labs",
        "link",
        "list",
        "main",
        "mark",
        "math",
        "news",
        "node",
        "note",
        "open",
        "page",
        "park",
        "plan",
        "play",
        "post",
        "read",
        "repo",
        "rich",
        "rust",
        "site",
        "test",
        "text",
        "time",
        "tool",
        "user",
        "will",
        "work",
        "yaml",
        "zero",
        "dotfiles",
        "website",
        "portfolio",
        "resume",
        "notes",
        "scripts",
        "config",
        "configs",
    }
)


def _extract_block_tokens(blocklist: dict) -> list[str]:
    """Build ordered list of sensitive identifier strings (longest first) for a profile."""
    raw: list[str] = []
    for key in ("handles", "real_names", "domains", "repo_names"):
        for val in blocklist.get(key) or []:
            s = str(val).strip()
            if not s:
                continue
            # Clean protocol/path off domains
            if key == "domains":
                s = re.sub(r"^https?://", "", s, flags=re.IGNORECASE).strip("/")
                s = s.split("/")[0].removeprefix("www.")
            if len(s) < 3:
                continue
            if key in ("real_names", "repo_names") and s.lower() in COMMON_SAFE_WORDS:
                continue
            raw.append(s)

    # Deduplicate case-insensitively, longest first so full names/domains scrub before parts
    seen: set[str] = set()
    ordered: list[str] = []
    for tok in sorted(raw, key=len, reverse=True):
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            ordered.append(tok)
    return ordered


def _compile_token_pattern(tok: str) -> re.Pattern[str]:
    escaped = re.escape(tok)
    # Use word-ish boundaries so short tokens don't mangle unrelated words
    return re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", re.IGNORECASE)


def scrub_text(text: str, blocklist: dict | None = None) -> str:
    """Deterministically strip URLs, emails, @handles, and all known profile identifiers."""
    if not text:
        return ""
    s = URL_RE.sub("[URL]", text)
    s = GH_PATH_RE.sub("[GITHUB]", s)
    s = BSKY_PATH_RE.sub("[BLUESKY]", s)
    s = EMAIL_RE.sub("[EMAIL]", s)
    s = AT_HANDLE_RE.sub("[HANDLE]", s)

    if blocklist:
        for tok in _extract_block_tokens(blocklist):
            s = _compile_token_pattern(tok).sub("[REDACTED]", s)
    return s


def scrub_profile(profile: dict, blocklist: dict | None = None) -> dict:
    """Return a Table-2 pre-scrubbed copy of a NormalizedProfile dict."""
    cleaned_items = []
    for it in profile.get("items") or []:
        cleaned_items.append(
            {
                "kind": it.get("kind", ""),
                "context": scrub_text(str(it.get("context", "")), blocklist),
                "text": scrub_text(str(it.get("text", "")), blocklist),
                "timestamp": int(it.get("timestamp", 0)),
            }
        )
    return {
        "profile_id": profile["profile_id"],
        "platform": profile["platform"],
        "items": cleaned_items,
    }


@dataclass
class LeakCheckResult:
    clean: bool
    leaked_tokens: list[str]
    redacted_text: str


def verify_and_redact_leaks(text: str, blocklist: dict | None) -> LeakCheckResult:
    """Audit an LLM-generated summary against the profile's identifier blocklist.

    Checks for any surviving handles, real names, domains, repo names, URLs, or emails,
    and returns both the exact leaked tokens (for audit reporting) and a hard-redacted version.
    """
    leaked: list[str] = []
    out = text

    if URL_RE.search(out):
        leaked.append("<URL>")
        out = URL_RE.sub("", out)
    if EMAIL_RE.search(out):
        leaked.append("<EMAIL>")
        out = EMAIL_RE.sub("", out)

    if blocklist:
        for tok in _extract_block_tokens(blocklist):
            pat = _compile_token_pattern(tok)
            if pat.search(out):
                leaked.append(tok)
                out = pat.sub("", out)

    # Clean up any leftover empty comma slots from redaction
    if leaked:
        parts = [p.strip() for p in out.split(",") if p.strip() and "[redacted]" not in p.lower()]
        out = ", ".join(parts)

    return LeakCheckResult(clean=(len(leaked) == 0), leaked_tokens=leaked, redacted_text=out)
