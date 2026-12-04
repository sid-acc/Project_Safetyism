"""Quick check of active Gemini models available to your GEMINI_API_KEY."""

from __future__ import annotations

from google import genai

from src.env import load_dotenv


def main() -> None:
    load_dotenv()
    client = genai.Client()
    models = sorted(
        (m.name for m in client.models.list() if m.name),
    )
    print("Available Gemini Flash / Pro / Embedding models:")
    for name in models:
        low = name.lower()
        if any(tok in low for tok in ("gemini-3", "gemini-2.5", "embedding")):
            print(" ", name.removeprefix("models/"))


if __name__ == "__main__":
    main()
