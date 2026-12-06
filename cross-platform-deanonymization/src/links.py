"""Cross-platform profile link & handle extraction (HN, GitHub, Bluesky, Mastodon, X)."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

# GitHub reserved top-level routes that are NOT user accounts
GITHUB_RESERVED = frozenset(
    {
        "about",
        "account",
        "apps",
        "blog",
        "collections",
        "contact",
        "customer-stories",
        "enterprise",
        "events",
        "explore",
        "features",
        "gist",
        "issues",
        "join",
        "login",
        "marketplace",
        "new",
        "notifications",
        "orgs",
        "organizations",
        "packages",
        "pricing",
        "pulls",
        "readme",
        "releases",
        "search",
        "security",
        "settings",
        "site",
        "sponsors",
        "stars",
        "team",
        "topics",
        "trending",
        "users",
        "wiki",
    }
)

MASTODON_KNOWN_HOSTS = frozenset(
    {
        "mastodon.social",
        "mastodon.online",
        "mastodon.world",
        "hachyderm.io",
        "fosstodon.org",
        "infosec.exchange",
        "mathstodon.xyz",
        "tech.lgbt",
        "mas.to",
        "mstdn.social",
        "ioc.exchange",
        "types.pl",
        "discuss.systems",
        "fediscience.org",
        "sigmoid.social",
        "social.coop",
        "indieweb.social",
        "chaos.social",
    }
)

URL_RE = re.compile(r"https?://[^\s<>\"')\]}]+", re.IGNORECASE)
BARE_GITHUB_RE = re.compile(
    r"(?:^|[\s(>:,])(?:www\.)?github\.com/([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)(?:/|$|[\s)<.,;!?])",
    re.IGNORECASE,
)
BARE_BSKY_URL_RE = re.compile(
    r"(?:^|[\s(>:,])(?:www\.)?bsky\.app/profile/([A-Za-z0-9._:-]+)",
    re.IGNORECASE,
)
BARE_BSKY_HANDLE_RE = re.compile(
    r"(?:^|[\s(>:])@?([A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.bsky\.social)\b",
    re.IGNORECASE,
)
BARE_X_RE = re.compile(
    r"(?:^|[\s(>:,])(?:www\.)?(?:twitter\.com|x\.com)/([A-Za-z0-9_]{1,15})(?:/|$|[\s)<.,;!?])",
    re.IGNORECASE,
)
MASTODON_AT_RE = re.compile(
    r"(?:^|[\s(>:,])@([A-Za-z0-9_.-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"
)
MASTODON_URL_RE = re.compile(
    r"https?://([A-Za-z0-9.-]+\.[A-Za-z]{2,})/@([A-Za-z0-9_.-]+)",
    re.IGNORECASE,
)

X_RESERVED = frozenset({"home", "explore", "search", "intent", "share", "i", "hashtag", "status"})


def clean_html_text(raw: str | None) -> str:
    """Convert HN HTML `about` snippets into plain text preserving href URLs."""
    if not raw:
        return ""
    # Replace <a href="URL">...</a> with the full URL so truncated link text isn't lost
    text = re.sub(
        r'<a\s+[^>]*href=["\']([^"\']+)["\'][^>]*>.*?</a>',
        r" \1 ",
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(r"<p\s*/?>|<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    return html.unescape(text)


def _strip_punct(s: str) -> str:
    return s.rstrip(".,;:!?)\"'`]>")


def _normalize_bsky_handle(handle: str) -> str | None:
    h = _strip_punct(handle.strip().lstrip("@").lower())
    if not h or "/" in h:
        return None
    # Accept DID or domain-like handle (e.g. alice.bsky.social or simonwillison.net)
    if h.startswith("did:plc:") or h.startswith("did:web:"):
        return h
    if "." in h and len(h) >= 4 and not h.startswith(".") and not h.endswith("."):
        return h
    return None


def _normalize_github_login(login: str) -> str | None:
    u = _strip_punct(login.strip().lstrip("@"))
    if not u or u.lower() in GITHUB_RESERVED:
        return None
    if re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?", u):
        return u
    return None


@dataclass
class ExtractedLinks:
    github: list[str] = field(default_factory=list)
    bluesky: list[str] = field(default_factory=list)
    mastodon: list[str] = field(default_factory=list)
    twitter: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)


def extract_links_from_text(raw_text: str | None, *, is_html: bool = False) -> ExtractedLinks:
    """Extract normalized social handles/URLs from bio text (HN HTML or plain text)."""
    text = clean_html_text(raw_text) if is_html else (raw_text or "")
    out = ExtractedLinks()
    if not text.strip():
        return out

    gh_seen: set[str] = set()
    bsky_seen: set[str] = set()
    masto_seen: set[str] = set()
    x_seen: set[str] = set()
    dom_seen: set[str] = set()

    def add_gh(val: str) -> None:
        u = _normalize_github_login(val)
        if u and u.lower() not in gh_seen:
            gh_seen.add(u.lower())
            out.github.append(u)

    def add_bsky(val: str) -> None:
        h = _normalize_bsky_handle(val)
        if h and h not in bsky_seen:
            bsky_seen.add(h)
            out.bluesky.append(h)

    def add_masto(user: str, host: str) -> None:
        u = _strip_punct(user.strip().lstrip("@").lower())
        h = _strip_punct(host.strip().lower())
        if u and h:
            canon = f"@{u}@{h}"
            if canon not in masto_seen:
                masto_seen.add(canon)
                out.mastodon.append(canon)

    def add_x(val: str) -> None:
        u = _strip_punct(val.strip().lstrip("@").lower())
        if u and u not in X_RESERVED and u not in x_seen:
            x_seen.add(u)
            out.twitter.append(u)

    # 1. Inspect explicit URLs
    for m in URL_RE.finditer(text):
        url = _strip_punct(m.group(0))
        try:
            parsed = urlparse(url)
        except ValueError:
            continue
        host = parsed.netloc.lower().removeprefix("www.")
        path_parts = [p for p in parsed.path.split("/") if p]

        if host == "github.com" and path_parts:
            # Prefer user root or user/repo (first segment is owner login)
            add_gh(path_parts[0])
        elif host.endswith(".github.io"):
            add_gh(host.removesuffix(".github.io"))
        elif host == "bsky.app" and len(path_parts) >= 2 and path_parts[0].lower() == "profile":
            add_bsky(path_parts[1])
        elif host in ("twitter.com", "x.com") and path_parts:
            add_x(path_parts[0])
        elif path_parts and path_parts[0].startswith("@") and (
            host in MASTODON_KNOWN_HOSTS or "masto" in host or "fedi" in host or "social" in host
        ):
            add_masto(path_parts[0][1:], host)
        elif host and "." in host and host not in ("news.ycombinator.com", "linkedin.com", "youtube.com"):
            if host not in dom_seen:
                dom_seen.add(host)
                out.domains.append(host)

    # 2. Catch bare references without https://
    for m in BARE_GITHUB_RE.finditer(text):
        add_gh(m.group(1))
    for m in BARE_BSKY_URL_RE.finditer(text):
        add_bsky(m.group(1))
    for m in BARE_BSKY_HANDLE_RE.finditer(text):
        add_bsky(m.group(1))
    for m in BARE_X_RE.finditer(text):
        add_x(m.group(1))
    for m in MASTODON_URL_RE.finditer(text):
        host, user = m.group(1).lower(), m.group(2)
        if host not in ("youtube.com", "medium.com", "tiktok.com", "threads.net", "substack.com"):
            add_masto(user, host)
    for m in MASTODON_AT_RE.finditer(text):
        user, host = m.group(1), m.group(2).lower()
        # Exclude plain email addresses by requiring known Mastodon/Fediverse host cues
        if host in MASTODON_KNOWN_HOSTS or any(k in host for k in ("masto", "fedi", "social", "hachy", "infosec")):
            add_masto(user, host)

    return out


def extract_links_from_github_profile(gh_user: dict) -> ExtractedLinks:
    """Combine GitHub structured `socialAccounts`, `bio`, and `websiteUrl` into ExtractedLinks."""
    parts = [gh_user.get("bio") or "", gh_user.get("websiteUrl") or ""]
    out = extract_links_from_text("\n".join(parts), is_html=False)

    # Merge structured socialAccounts (e.g. provider == "BLUESKY" / "MASTODON" / "TWITTER")
    for acct in gh_user.get("socialAccounts", []):
        provider = str(acct.get("provider", "")).upper()
        url = str(acct.get("url", ""))
        sub = extract_links_from_text(url, is_html=False)
        for h in sub.bluesky:
            if h not in out.bluesky:
                out.bluesky.append(h)
        for h in sub.mastodon:
            if h not in out.mastodon:
                out.mastodon.append(h)
        for h in sub.twitter:
            if h not in out.twitter:
                out.twitter.append(h)
        # Fallback if provider is explicitly MASTODON on a custom instance host
        if provider == "MASTODON" and not sub.mastodon:
            m = MASTODON_URL_RE.search(url)
            if m:
                canon = f"@{m.group(2).lower()}@{m.group(1).lower()}"
                if canon not in out.mastodon:
                    out.mastodon.append(canon)
        if provider == "BLUESKY" and not sub.bluesky:
            parsed = urlparse(url)
            parts_p = [p for p in parsed.path.split("/") if p]
            if len(parts_p) >= 2 and parts_p[0] == "profile":
                h = _normalize_bsky_handle(parts_p[1])
                if h and h not in out.bluesky:
                    out.bluesky.append(h)

    return out
