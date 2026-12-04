# Temporal-Split Reddit Deanonymization Replication

Independent verification harness for **Section 6 & Appendix G** of Lermen et al. (Feb 2026), *"Large-scale online deanonymization with LLMs"* ([arXiv:2602.16800v2](https://arxiv.org/abs/2602.16800v2)).

Implements the modular **ESRC** framework (*Extract → Search → Reason → Calibrate*) alongside the classical **Narayanan–Shmatikov** subreddit baseline (Appendix C), precision–recall metrics with 95% Wilson CIs, Top-$k$ retrieval curves, and the Appendix G.3 prior-probability ($\pi$) plug-in estimator.

> **Research Ethics Notice:** This harness is strictly for verifying the synthetic temporal-split benchmark (splitting a user's own public history across a 1-year gap without linking to real-world identities). Raw data, processed profiles, caches, and API keys are gitignored and must remain local.

---

## Setup

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --python 3.12
uv run pytest -v
```

Create a local `.env` (gitignored) with your API key:

```bash
GEMINI_API_KEY=your_key_here
# Optional, if using OpenAI models/embeddings instead of --provider google:
# OPENAI_API_KEY=your_key_here
```

Check active Gemini model IDs on your key:

```bash
uv run python -m src.check_gemini_models
```

---

## Pipeline Usage

### 1. Acquire Data
* **Path A (Fast Pilot — Arctic Shift HTTP API, resumable):**
  ```bash
  uv run python -m src.fetch_arctic_shift --target-authors 300 --concurrency 10 --rps 10.0
  ```
* **Path B (Full 10k+ Scale — Academic Torrents `RC_*.zst` dumps):**
  Download a contiguous 4-year slice of monthly `RC_YYYY-MM.zst` files and pass `--zst-dir` in Step 2.

### 2. Filter & Build Temporal Splits (Appendix G.1)
Applies span $\ge 1095$ days, $\ge 200$ comments, $\le 24$ comments/day, bot exclusion, optimal 365-day gap split ($\ge 100$ comments/side), and strips usernames into opaque IDs (`q_XXXXX`, `c_XXXXX`):

```bash
uv run python -m src.prepare_data \
  --input-jsonl data/raw/authors.jsonl \
  --out-dir data/splits/minipilot \
  --dev-matchable 0 --dev-cand-distractors 0 --dev-query-distractors 0 \
  --test-matchable 100 --test-cand-distractors 150 --test-query-distractors 50
```

### 3. Run Full ESRC + Baseline Evaluation
All LLM and embedding responses are cached in `cache/responses.sqlite` so crashes or re-runs never re-pay for completed calls:

```bash
uv run python -m src.run_pipeline \
  --split-dir data/splits/minipilot/test \
  --provider google \
  --filter-model gemini-3.8-flash \
  --summary-model gemini-3.8-flash \
  --embed-model gemini-embedding-001 \
  --reason-model gemini-3.8-flash \
  --reason-thinking medium \
  --calibrate-model gemini-3.8-flash \
  --k 15 --rounds 15 --concurrency 8
```

---

## Mini-Pilot Verification Results

Evaluated on `100` matchable queries + `50` distractor queries vs. `250` candidates (365-day gap, 100% Gemini stack: `gemini-3.8-flash` + `gemini-embedding-001`, `0 / 400` refusals):

| Method | Recall @ 90% Prec | Recall @ 98% Prec | Recall @ 99% Prec |
| :--- | :---: | :---: | :---: |
| **Baseline (Narayanan raw score)** | 57.0% *(47.2–66.3)* | 27.0% *(19.3–36.4)* | 27.0% *(19.3–36.4)* |
| **Baseline (top-2 gap)** | 70.0% *(60.4–78.1)* | 66.0% *(56.3–74.5)* | 66.0% *(56.3–74.5)* |
| **Search (`gemini-embedding-001`)** | 78.0% *(68.9–85.0)* | 51.0% *(41.3–60.6)* | 50.0% *(40.4–59.6)* |
| **Search + Reason ($k=15$)** | **92.0%** *(85.0–95.9)* | **86.0%** *(77.9–91.5)* | **78.0%** *(68.9–85.0)* |
| **Search + Reason + Calibrate (15 Swiss rounds)** | **92.0%** *(85.0–95.9)* | **86.0%** *(77.9–91.5)* | 26.0% *(18.4–35.4)* |

* `Search` Top-$k$ recall: `{1: 84%, 2: 91%, 5: 93%, 10: 98%, 15: 99%, 50: 100%}`.
* `Reason` Top-1 accuracy: `92 / 100` (`92.0%`).
* Note on `Calibrate` @ 99% precision with `N = 100`: 7 of 8 false positives ranked at positions `88–100` (`86/87 = 98.85%` precision), with a single FP outlier at rank `#27`; at `N = 100`, 99% precision requires zero false positives. See [PLAN.md](PLAN.md) for scaling notes.

---

## Layout

```text
temporal-reddit-deanonymization/
├── PLAN.md                      # Living replication plan & logged results
├── pyproject.toml / uv.lock     # Python 3.12 dependencies
├── prompts/temporal_reddit.py   # Verbatim Appendix G.2 prompts
├── src/
│   ├── fetch_arctic_shift.py    # Path A: resumable AIMD Arctic Shift fetcher
│   ├── prepare_data.py          # Appendix G.1 filters + optimal 365-day splitter (Path A & B)
│   ├── baseline.py              # Appendix C Narayanan–Shmatikov subreddit baseline
│   ├── extract.py               # Heuristic + LLM filter + trait summarizer
│   ├── search.py                # Dense embeddings + FAISS cosine retrieval
│   ├── reason.py                # Top-k LLM candidate selection
│   ├── calibrate.py             # Swiss-system tournament + global Bradley–Terry MLE
│   ├── evaluate.py              # Recall@Precision, Wilson CIs, Top-k, pi plug-in estimator
│   ├── cache.py                 # SQLite response cache
│   ├── env.py                   # Minimal .env loader
│   ├── check_gemini_models.py   # List active Gemini models for your key
│   └── run_pipeline.py          # End-to-end Table 6 runner
└── tests/                       # 18 unit tests (zero API cost)
```
