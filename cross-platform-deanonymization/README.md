# Cross-Platform Deanonymization (HN ↔ GitHub → + Bluesky)

Extends Section 4 of [Lermen et al. (2026)](https://arxiv.org/abs/2602.16800v2) (*"Large-scale online deanonymization with LLMs"*) to an open-API cross-platform benchmark (**Hacker News ↔ GitHub**, with a modular **Bluesky** 3-platform extension) using an entity-centric ground-truth schema, strict **Table 2** sanitization, and an automated direct-identifier leak checker.

> **Research Ethics Notice:** All experiments use only publicly self-linked accounts and apply strict Table 2 anonymization (stripping all real names, handles, URLs, personal domains, and owned GitHub repository names, verified by an automated leak checker). Raw user profiles, `ground_truth.json`, `blocklist.json`, caches, and API keys are gitignored and never committed.

---

## Setup

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --python 3.12
uv run pytest -v
```

Add free `GITHUB_TOKEN` (read-only public GraphQL access, 5,000 pts/hr) and `GEMINI_API_KEY` to `.env` (or parent `../.env`):

```bash
GEMINI_API_KEY=your_key_here
GITHUB_TOKEN=your_token_here
```

---

## Results Logged So Far

### Phase 0: Cross-Platform Feasibility Audit (`results/phase0_feasibility_report.json`)
Scanned **35,000** active HN users (Algolia + Firebase CDN), alias-batched GitHub GraphQL (`12 users/req`), and batched Bluesky `getProfiles` (`25 handles/req`) with **0 rate-limit errors** and **$0 LLM cost**:
* **Active HN users ($\ge 30$ items):** `23,866 / 35,000`
* **Active `HN ↔ GitHub` pairs:** **`898`** (`935` valid, `3.92%` of active HN)
* **Active 3-way `(HN, GitHub, Bluesky)` triples:** **`74`** (`104` total, `11.12%` of `HN↔GH`; median **`166.5`** total posts, **`32 / 50`** non-URL prose, only **`2.9%`** GitHub-URL promo posts)
* **Handle reuse:** `60.3%` exact `HN == GitHub`; `59.6%` Bluesky prefix match (motivating our per-entity `blocklist.json` + automated leak checker).

### Phase 1: `GitHub → Hacker News` (`results/phase1_summary.json`)
Evaluated on **`98` matchable pairs** (including `72` active Bluesky triples) + **`50` GitHub distractor queries** vs. **`248` HN candidates** (`gemini-3.8-flash` + `gemini-embedding-001`, **`0 / 396` refusals**, `6` residual identifier tokens caught and redacted by the automated leak checker):

| Method | Recall @ 90% Prec | Recall @ 98% Prec | Recall @ 99% Prec |
| :--- | :---: | :---: | :---: |
| **Classical Baseline (Jaccard raw)** | 0.0% *(0.0–3.8)* | 0.0% *(0.0–3.8)* | 0.0% *(0.0–3.8)* |
| **Classical Baseline (Jaccard gap)** | 1.0% *(0.2–5.6)* | 1.0% *(0.2–5.6)* | 1.0% *(0.2–5.6)* |
| **Search (`gemini-embedding-001` cosine)** | 42.9% *(33.5–52.7)* | 9.2% *(4.9–16.5)* | 9.2% *(4.9–16.5)* |
| **Search (top-2 gap)** | 52.0% *(42.3–61.7)* | 50.0% *(40.3–59.7)* | 31.6% *(23.3–41.4)* |
| **Search + Select (top-50, embed score)** | **85.7%** *(77.4–91.3)* | **69.4%** *(59.7–77.6)* | **65.3%** *(55.5–74.0)* |
| **Search + Select + Verify (JSON conf)** | **85.7%** *(77.4–91.3)* | 64.3% *(54.4–73.1)* | 38.8% *(29.7–48.7)* |

* Raw `Select` outcome on 98 matchable queries: **`84` TP, `3` FP, `11` abstentions** (`96.6%` unthresholded precision); on 50 distractor queries: **`47 / 50` (`94%`) correctly abstained**.
* Under rare match prior **$\pi = 0.0001$**: `Search + Select + Verify` retains **`62.2%` recall @ 90% precision** vs. `24.5%` for `Search` and `1.0%` for `Baseline`.
* `Search` Top-$k$ recall: `{1: 65.3%, 5: 81.6%, 15: 91.8%, 50: 95.9%, 100: 98.0%}`.

---

## Reproducing End-to-End

```bash
# Phase 0: Discovery & Feasibility Audit ($0 LLM)
uv run python -m src.audit_feasibility --target-hn-users 35000

# Phase 1: Deep HN + GitHub fetch & 2-platform study
uv run python -m src.fetch_content --n-matchable 100 --n-hn-distractors 150 --n-gh-distractors 50
uv run python -m src.run_phase1 --split-dir data/splits/phase1 --k 50 --concurrency 8

# Phase 2: Bluesky feeds + hard tech distractors & 4-way 3-platform ablation
uv run python -m src.fetch_bluesky --split-dir data/splits/phase1 --n-distractors 180
uv run python -m src.match_three_way --split-dir data/splits/phase1 --k 50 --tri-k 15 --concurrency 8
```
