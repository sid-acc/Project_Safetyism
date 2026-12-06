"""Minimal zero-dependency .env loader checking local .env and parent ../.env."""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(paths: tuple[Path, ...] = (Path(".env"), Path("../.env"))) -> None:
    """Populate os.environ from .env files without overriding already-set variables."""
    for path in paths:
        if not path.exists():
            continue
        for raw_line in path.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def get_github_token() -> str | None:
    load_dotenv()
    return (
        os.environ.get("GITHUB_TOKEN")
        or os.environ.get("GH_TOKEN")
        or os.environ.get("GITHUB_PAT")
    )
