"""Platform-agnostic entity and profile schemas for cross-platform deanonymization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class ProfileItem:
    kind: str  # "bio" | "comment" | "repo" | "issue_comment" | "post"
    context: str
    text: str
    timestamp: int = 0


@dataclass
class NormalizedProfile:
    profile_id: str  # opaque ID e.g. "hn_00421", "gh_00108", "bsky_00093"
    platform: str  # "hn" | "github" | "bluesky"
    items: list[ProfileItem] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "profile_id": self.profile_id,
            "platform": self.platform,
            "items": [asdict(it) for it in self.items],
        }


@dataclass
class EntityLinks:
    entity_id: str
    hn_username: str
    github_login: str | None = None
    bluesky_handle: str | None = None
    mastodon_handle: str | None = None
    twitter_handle: str | None = None
    discovery_source: str = "hn"

    def to_dict(self) -> dict:
        return asdict(self)
