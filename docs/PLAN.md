# VisionDiff — Architecture & Delivery Plan

> **Tagline:** *Compare Vision AI Models.* Local, reproducible, side-by-side regression testing for vision-language models via LM Studio.

**Status:** M0–M6 built · `2026-08-06`

> This document is the *plan*, kept as written so the deviations stay visible.
> Where the build diverged, the divergence is recorded inline rather than by
> editing the plan into agreement with the code — a plan silently rewritten to
> match what shipped teaches nobody anything. The README describes what exists;
> this describes what was intended and what happened to it.

---

## 0. Why this project

Comparing two vision-language models locally is mostly done by impression: load
one, ask it a few questions, form a view. That view is unrepeatable and
unfalsifiable, and it gets less reliable the closer the two models are.

VisionDiff answers a narrower, answerable question instead. Given a fixed dataset
with ground truth, fixed decoding parameters and byte-identical inputs, **which
samples did the Candidate get right that the Baseline got wrong — and which did
it break?** Everything runs on one local machine through LM Studio, strictly
sequentially, so a latency number measures the model rather than the scheduler.

That framing turns "is this model better" into a regression test, which is a
question that has an answer.

---

## 1. Canonical terminology (single source of truth)

Every layer — DB columns, API fields, TypeScript types, UI labels, README — uses **these words and only these words**. This is enforced by a glossary test in CI.

| Term | Meaning |
|---|---|
| **Model** | A vision-capable model in LM Studio. Identity = `model_key` + `variant` (quant). e.g. `google/gemma-4-26b-a4b-qat@q4_0` |
| **Baseline** | The reference model in a comparison (usually older / smaller / more quantized) |
| **Candidate** | The model being evaluated *against* the Baseline |
| **Dataset** | A versioned collection of Samples with Ground Truth |
| **Sample** | One unit of work: image(s) + prompt + **Ground Truth** + metadata |
| **Ground Truth** | The verified expected answer for a Sample |
| **Task Type** | `ocr_text` · `doc_vqa` · `chart_qa` · `counting` · `vqa_mcq` · `vqa_open` · `caption` · `json_extract` · `grounding_bbox` |
| **Scorer** | Deterministic metric function bound to a Task Type |
| **Prediction** | One Model's raw output for one Sample (+ latency, tokens, TTFT) |
| **Score** | A Prediction evaluated against Ground Truth → `0.0–1.0` + pass/fail |
| **Run** | One Model × one Dataset execution → Predictions + **Scorecard** |
| **Scorecard** | Aggregated metrics for a single Run |
| **Comparison** | Baseline Run vs Candidate Run over the **same** Dataset + params |
| **Verdict** | Comparison outcome: **IMPROVEMENT** · **REGRESSION** · **NO CHANGE** |
| **Transition** | Per-Sample outcome: `both_pass` · `both_fail` · **`fixed`** · **`broke`** |
| **Regression Matrix** | The 2×2 of Transitions — the hero visual of the report |
| **Fingerprint** | SHA-256 identity of a Run for caching (see §6) |
| **Fit Estimate** | Predicted hardware feasibility: `GREEN` / `AMBER` / `RED` |

> **Design note.** *Baseline vs Candidate* is deliberate — it is the vocabulary of ML regression testing, and it is the only framing under which "regression vs improvement" (requirement #4) is a well-defined question.

---

## 2. System architecture

```mermaid
flowchart TB
    subgraph FE["Frontend · React 19 + TS + Vite"]
        UI1[Models Catalog]
        UI2[Datasets Gallery]
        UI3[New Comparison]
        UI4[Run Console · SSE]
        UI5[Comparison Report]
        UI6[History]
    end

    subgraph BE["Backend · FastAPI (Python 3.12)"]
        API[REST + SSE API]
        ORCH[Run Orchestrator<br/>GLOBAL SEQUENTIAL LOCK]
        LMS[LM Studio Client]
        HW[Hardware Probe + Fit Estimator]
        DS[Dataset Registry + Loader]
        SC[Scorer Registry]
        JD[Judge · optional]
        RPT[Report Builder]
        CLD[Cloud Upload · simulated]
    end

    subgraph EXT["Local machine"]
        LMSTUDIO[(LM Studio<br/>:1234 · v1 REST)]
        GPU[(CUDA · RTX 4080)]
        FFM[ffmpeg]
        DB[(SQLite / Postgres)]
        FS[(artifacts/ + datasets/)]
    end

    FE <--> API
    API --> ORCH --> LMS --> LMSTUDIO --> GPU
    ORCH --> DS --> FFM
    ORCH --> SC --> JD
    HW --> GPU
    API --> RPT --> CLD --> FS
    BE --> DB
```

### 2.1 Backend stack

| Concern | Choice | Rationale |
|---|---|---|
| Framework | **FastAPI** + Uvicorn | Async-native, typed request models, OpenAPI schema for free |
| ORM | **SQLAlchemy 2.0 async** + Alembic | Async ORM over SQLite or Postgres; Alembic versions the schema |
| DB | **SQLite** default, `DATABASE_URL` swaps to **Postgres** | Zero-setup demo, production-shaped |
| Validation | **Pydantic v2** | Shared schema → auto-generated TS types |
| Live progress | **SSE** (`text/event-stream`) | Simpler + more robust than WS for one-way progress |
| GPU telemetry | **pynvml** + `nvidia-smi` fallback | CUDA requirement |
| Media prep | **ffmpeg** subprocess | Canonical image normalization + video frame extraction |
| Tests | **pytest** + `pytest-asyncio` + `respx` | Mock LM Studio; CI runs without a GPU |
| Lint | **ruff** + **mypy --strict** | Signals engineering discipline |

### 2.2 Frontend stack

React 19 · TypeScript (strict) · Vite · **Tailwind v4 + shadcn/ui** · **TanStack Query** (server state) · **Zustand** (UI state) · **Recharts** (charts) · **framer-motion** (transitions) · `openapi-typescript` for auto-generated API types.

> **Built with four of those, not eight.** React, TypeScript, Vite, Tailwind and
> TanStack Query are in. shadcn/ui, Zustand, Recharts, framer-motion and
> `openapi-typescript` are not, and each was dropped for a reason rather than
> forgotten:
>
> *No shadcn/ui.* It is a generator that copies component source into the repo.
> The components this app actually needs are a row, a card, a dialog and a
> picker; vendoring a library's worth of Radix primitives to get four of them
> would add more code to read than it saved.
>
> *No Zustand.* There is no UI state that outlives a component and is not already
> in the URL. The page, tab, dataset, filter, results page and open sample all
> live in the address bar deliberately, so a refresh returns you to the same
> screen — a store would be a second, quieter copy of that.
>
> *No Recharts.* The visuals are a 2×2 matrix, a set of score bars and a
> confidence interval. All three are CSS. A charting runtime is 100 kB to draw
> rectangles that already line up on their own.
>
> *No framer-motion.* Nothing here animates that a CSS transition cannot.
>
> *No `openapi-typescript` yet.* The API types are hand-written and the drift
> risk is real. What makes it tolerable is the glossary: the same words are
> enforced across DB columns, API fields and TS types by a test, so a rename
> cannot pass silently. Generating them is the right end state and the hand-off
> is noted at the top of `frontend/src/lib/api.ts`.

Dark-first, high-contrast, generous whitespace, monospace for model keys and metrics. No emoji-as-icon; Lucide only.

---

## 3. Module design

```
backend/app/
├─ main.py
├─ core/            config.py · logging.py · errors.py · glossary.py
├─ db/              models.py · session.py · migrations/
├─ lmstudio/        client.py · catalog.py · downloads.py · lifecycle.py · cli.py
├─ hardware/        probe.py · fit_estimator.py
├─ datasets/        registry.py · loader.py · media.py(ffmpeg) · importer.py · builtin/
├─ scoring/         base.py · exact_match.py · anls.py · relaxed_acc.py ·
│                   numeric.py · json_f1.py · iou.py · judge.py · registry.py
├─ runs/            orchestrator.py · executor.py · fingerprint.py · events.py
├─ comparison/      differ.py · verdict.py · stats.py
├─ reporting/       html_builder.py · templates/ · cloud_sim.py
└─ api/v1/          models.py · datasets.py · runs.py · comparisons.py ·
                    hardware.py · reports.py · events.py
```

### 3.1 LM Studio client — the integration core

Primary surface is the **v1 REST API** (verified live against a local instance):

| Need | Call |
|---|---|
| List models + **vision flag** | `GET /api/v1/models` → `capabilities.vision === true` |
| Load exactly one model | `POST /api/v1/models/load` |
| Unload before next model | `POST /api/v1/models/unload` |
| Download a model | `POST /api/v1/models/download` |
| Download progress | `GET /api/v1/models/download/status` (polled → re-broadcast over SSE) |
| Inference | `POST /api/v1/chat` (or OpenAI-compatible `/v1/chat/completions` with `image_url` data-URI) |
| VRAM estimate | `lms load --estimate-only <key>` (CLI, 0.3.27+) |
| Delete model | `lms` CLI / filesystem removal under `~/.lmstudio/models/` — **requires confirm dialog**, and the model stays in the catalog as re-downloadable |

**Server bootstrap:** if `:1234` is unreachable, backend runs `lms server start` and retries with backoff. If LM Studio isn't installed at all, the UI shows an actionable setup card rather than a stack trace.

**Fallback ladder:** v1 REST → v0 REST (`type === "vlm"`) → `lms` CLI. Recorded per-request so the report can state which path produced the data.

### 3.2 Hardware probe & Fit Estimator (requirement #12)

Probe: GPU name, total/free VRAM, driver, compute capability, CUDA runtime in LM Studio, system RAM, free disk, ffmpeg presence.

Estimate for a given `model × quant × context`:
```
required_vram ≈ weights_bytes
              + kv_cache(ctx_len, n_layers, n_kv_heads, head_dim, kv_bits)
              + vision_encoder_overhead
              + runtime_overhead (~800 MB)
```
Cross-checked against `lms load --estimate-only`. Verdict:

- **GREEN** — fits in free VRAM with ≥10% headroom → full GPU offload
- **AMBER** — needs partial CPU offload → runs, but flagged *"est. 6–20× slower"*
- **RED** — exceeds VRAM + RAM → blocked with an explanation and a suggested smaller quant

Shown **before download** (with disk-space check) and **before every run**. On a 16 GB card with 96 GB of system RAM, ≤14 B at Q4 is comfortably GREEN — the plan targets that band.

### 3.3 Run Orchestrator — strict sequencing (requirement #12)

A **single process-wide async lock**. Two models are never resident simultaneously.

```
QUEUED → PREFLIGHT(fit check, dataset hash, LM Studio health)
       → LOAD(baseline) → WARMUP(1 discarded sample)
       → INFER(N samples) → UNLOAD(baseline) → verify VRAM released
       → LOAD(candidate) → WARMUP → INFER(N) → UNLOAD
       → SCORE → DIFF → REPORT → DONE
```

- **Warm-up sample** is discarded so first-token latency doesn't poison timing metrics.
- **Identical inputs**: images normalized once by ffmpeg to a canonical resolution/format and cached by content hash, so both models receive byte-identical bytes. Fairness is a first-class feature.
- **Fixed conditions**: `temperature=0`, fixed `seed`, fixed `max_tokens`, identical prompt template. All recorded in the Fingerprint. *Not* determinism, which the original plan assumed and measurement disproved: the identical request sent twice in a row to Gemma 4 26B A4B at temperature 0 looped through a 4096-token budget without answering, then answered correctly in 846 tokens. llama.cpp's slot and batch state moves the arithmetic enough to change the argmax. The Fingerprint therefore identifies an experiment's conditions rather than promising its result, and §3.5's bootstrap CI stops being a nicety.
- **The whole sampler is sent, not just temperature.** Built in M3, then corrected: sending only `temperature` and `seed` left `top_k`, `top_p`, `min_p` and `repeat_penalty` at the local LM Studio's defaults, so a Fingerprint could be identical on two machines that decoded differently. `repeat_penalty` defaults to **1.1**, because greedy decoding with no penalty makes a reasoning Model loop until its budget is exhausted — measured on Gemma 4 26B A4B, which burned 4000 tokens on one `count-mini` Sample and answered nothing, and answered `count-0002` wrongly (6) unpenalised and correctly (7) with the penalty.
- **Reasoning is a Run condition.** LM Studio's `reasoning_effort` ladder is exposed per Run and fingerprinted, defaulting to `default` (send nothing). It is not defaulted to `none` despite being drastically cheaper, because the accuracy effect goes both ways per Sample — which is a measurement this tool should take, not a decision it should make.
- **Resilience**: per-sample timeout, bounded retries, partial-run recovery, `POST /runs/{id}/cancel` that always unloads.
- **Telemetry per sample**: TTFT, total latency, tokens in/out, tok/s, peak VRAM.

### 3.4 Scorers (requirement #4)

| Task Type | Scorer | Notes |
|---|---|---|
| `ocr_text` | Normalized exact match + CER | case/punct/whitespace normalization |
| `doc_vqa` | **ANLS** (τ=0.5) | the DocVQA standard |
| `chart_qa` | **Relaxed accuracy** (±5% numeric) | the ChartQA standard |
| `counting` | Exact numeric + off-by-one diagnostic | |
| `vqa_mcq` | Choice-letter accuracy | robust option extraction |
| `vqa_open` | Normalized EM → **Judge** fallback | judge usage flagged in report |
| `json_extract` | Field-level precision/recall/**F1** | schema-validated |
| `caption` | CIDEr-lite + Judge | |
| `grounding_bbox` | **IoU@0.5** | |

Every Scorer is versioned (`scorer_version`) and feeds the Fingerprint, so changing a metric correctly invalidates cache.

**Judge fairness rules:** one fixed judge model for both sides, order-randomized, never one of the two contenders, and every judged sample is visibly badged in the report.

> **Built in M3, with two deviations from the table above.**
>
> *No judge.* `vqa_open` falls back to token F1 for partial credit rather than to a
> Judge, and `caption` is scored deterministically. A third Model whose behaviour
> drifts between Runs would undercut the claim that a Verdict is reproducible from
> stored data alone, and neither Task Type has a bundled Dataset to justify taking
> that on yet. Predictions still carry a `judged` flag so the badge has somewhere
> to come from when this is revisited.
>
> *CIDEr-lite is named `ngram_f1`.* CIDEr weights n-grams by inverse document
> frequency over the reference corpus; a per-Sample Scorer cannot see the corpus,
> so what is implemented is mean 1–4-gram F1. Naming it after CIDEr would imply a
> comparability with published numbers that it does not have.

### 3.5 Comparison & Verdict ✅ **built**

Per Sample → **Transition**: `both_pass` / `both_fail` / `fixed` / `broke`.

Overall Verdict uses a **bootstrap confidence interval on the score delta** (not a naive mean), so small datasets don't produce fake certainty:

- `REGRESSION` — CI upper bound < 0
- `IMPROVEMENT` — CI lower bound > 0
- `NO CHANGE` — CI straddles 0 → reported as *"no statistically significant difference (n=120, 95% CI [-0.03, +0.05])"*

That statistical honesty is the point: a benchmark that cannot report *no difference* will always find one.

> **Three decisions taken while building it.**
>
> *The bootstrap is paired and seeded.* Both Runs answer the same Samples, so what
> is resampled is the per-Sample difference rather than two independent means —
> pairing removes each Sample's own difficulty from the estimate. The seed is a
> fixed constant, so re-deriving a Report from the same stored Predictions gives
> identical bounds; an interval that moved on each recomputation would undermine
> the precision it is quoted at.
>
> *The Regression Matrix carries a second test.* A two-sided **exact McNemar** over
> the discordant cells, which asks a different question from the CI: whether the
> `fixed`/`broke` split is more lopsided than a coin. Exact rather than
> chi-square, because 120 Samples routinely yield three or four disagreements and
> the approximation breaks down there.
>
> *A side may be a Run that already finished.* Runs are first-class: one is a
> measurement costing minutes of GPU time, it can serve any number of
> Comparisons, and re-taking it to answer a question already on disk is waste.
> With both sides reused no GPU is taken at all. The cost is adjacency — outputs
> are not deterministic at temperature 0, so two Runs recorded weeks apart carry
> different machine states — which the Report discloses rather than assumes away.
> The same reasoning makes ownership inexpressible, so deleting a Comparison
> keeps its Runs and deleting a Run keeps the Verdicts it contributed to.
>
> *Conditions are shared by default, overridable per side.* Forcing them equal is
> not automatically fairer: a reasoning Model held to a terse Model's budget is
> cut off before answering and scores zero, which measures the budget. Any
> divergence is computed from the two stored Runs and named on the Verdict.

---

## 4. Model Registry — good *and* bad models (requirement #2)

`data/model_registry.yaml`, curated, each entry tagged with `era`, `family`, `publisher`, `quants[]`, `expected_vram`, `published_scores`, `license`, `notes`.

**Three built-in comparison "storylines" one click away:**

1. **Generational** — same family across versions
   `Qwen2-VL-2B → Qwen2.5-VL-3B → Qwen3-VL-4B/8B` · expect **IMPROVEMENT**
2. **Quantization degradation** — same weights, different precision
   `Qwen3-VL-8B @ Q8_0 → Q4_K_M → IQ2_XXS` · expect **REGRESSION**
   *(Research backing: the vision encoder is markedly more quantization-sensitive than the projector — this reliably produces real, explainable regressions on a 16 GB card.)*
3. **Cross-vendor** — Google Gemma · Alibaba Qwen-VL · HF SmolVLM · Moondream · Mistral Pixtral · InternVL

**Deliberately weak entries** (so regressions are demonstrable, not hypothetical): `LLaVA-1.5-7B` (2023-era), `SmolVLM-256M`, `bakLLaVA`. The UI labels them honestly — *"2023 baseline · included to demonstrate regression"* — never as recommendations.

> **Not built, and the label is now forbidden.** *"Included to demonstrate
> regression"* is a quality claim, and the working rules for this repository
> settled on facts only in the registry, the API and the UI: parameters, size,
> publisher, release year, licence, measured results. Which model is worse on a
> given Dataset is the question this tool exists to answer, so asserting it in a
> config file both prejudges the result and goes stale.
>
> The underlying goal survives without the label. A regression is demonstrable
> by *measuring* one — `Gemma 4 26B A4B QAT → Qwen3 VL 8B` over `count-mini`
> returns `REGRESSION −0.325` on real data — and the catalog carries sixteen
> entries across six families from four publishers precisely so two families
> that disagree are one click apart.
>
> The **quantization storyline** turns out not to be buildable, and the reason is
> external. LM Studio cannot be asked to load a *particular* quantisation.
> Verified against the shipping build: `POST /api/v1/models/load` answers a
> `key@variant` with `model_not_found`, rejects a separate `variant` field with
> `unrecognized_keys`, `POST /api/v1/models/download` rejects the `@` as an
> invalid artifact name, and `lms load key@quant` says the model does not exist.
> Only `lms get key@quant` accepts one, for downloading. Exactly one variant per
> key is loadable — whichever LM Studio has selected — and only its GUI changes
> which.
>
> So a picker offering `Q8_0 → Q4_K_M → IQ2_XXS` would be a control that silently
> did nothing, which is worse than its absence. What was built instead is the
> honest half: the quantisation is *recorded* in the Fingerprint, and the
> executor **reads back what LM Studio actually loaded and fails the Run if it is
> not the variant that was fingerprinted**. That closes a real hole — a
> Comparison holds the card across two Runs, and a selection changed in the GUI
> between them would have produced a measurement filed under an identity it does
> not have.
>
> `era`, `expected_vram`, `published_scores` and `notes` were dropped — the first
> three are derivable or vary per machine, and `notes` is where opinions
> reappear.

---

## 5. Datasets (requirements #3, #10) ✅ **built**

Four bundled mini-datasets, 460 Samples in total — small enough that a full comparison finishes in minutes on a 4080, large enough for meaningful confidence intervals.

| Dataset | Task Type | Samples | Scorer (M3) |
|---|---|---|---|
| `ocr-mini` | `ocr_text` | 120 | EM + CER |
| `count-mini` | `counting` | 120 | numeric EM |
| `chart-read-mini` | `chart_qa` | 120 | relaxed accuracy |
| `invoice-extract-mini` | `json_extract` | 100 | field F1 |

**All four are generated in-repo from a fixed seed, and none is redistributed.** The plan originally called for subsets of DocVQA, ChartQA and RealWorldQA alongside one synthetic set. Building it made the case for generating all of them:

- **Ground Truth is exact by construction** — decided before the image is drawn, so no annotation noise to argue about when a Model is marked wrong.
- **No licensing friction at all** — nothing to attribute, nothing to redistribute, MIT throughout.
- **Reproducible across machines** — generation depends only on the seed and the font bundled with Pillow, never a system font or a locale-dependent format, so two people get the same content hash and their Comparisons are directly comparable.

The trade-off, stated in the README rather than hidden: synthetic documents are cleaner than photographed ones, so absolute scores run higher than on a real benchmark. VisionDiff measures the *difference* between two Models on identical inputs, which is unaffected.

Two task types from §1 therefore have no bundled Dataset yet — `doc_vqa` and `vqa_mcq`. Both are supported end to end by the schema, the importer and the Scorer registry; they simply need data, and a user's own import is the intended path.

Every Dataset ships a `manifest.yaml` (slug, version, licence, attribution, content hash) and a `samples.jsonl`. The content hash covers the manifest identity and every Sample record, image SHA-256s included; it is verified on load and feeds every Run Fingerprint, so an edited answer key invalidates cached Runs rather than silently making two Runs incomparable. Licences are surfaced in the UI.

**Custom import:** a directory of `images/` + `ground_truth.jsonl` → validated against the Sample schema, with *every* bad row reported by line number before anything is written. Images are copied in, so an imported Dataset cannot change underneath a recorded Run.

**ffmpeg role:** canonical normalization (resize/re-encode to a 1024 px longest edge, metadata stripped, cached by source content hash) so both Models receive byte-identical input; frame extraction for an optional `video-frames-mini` remains post-v1.

---

## 6. Caching & re-runs (requirement #8)

```
fingerprint = sha256(
    baseline_key@variant | candidate_key@variant |
    dataset_id@version | prompt_template_version |
    decode_params(temp, seed, max_tokens, ctx) |
    scorer_version | image_normalization_version
)
```

Flow: on the New Comparison screen, the fingerprint is computed **live as you pick options**. If a match exists, an inline banner appears *before* you press anything:

> ⚡ **Cached result available** — run #2, 2026-07-28, Verdict: REGRESSION (−7.2 pts)
> **[ View instantly ]**  ·  **[ Re-run anyway ]**

Re-runs never overwrite: each gets `run_seq`, and the report offers a **run-to-run diff** — which doubles as a non-determinism check (re-run the *same* model against itself to measure baseline flakiness before trusting any small delta).

---

## 7. Report, export & simulated cloud upload (requirement #7)

The **Comparison Report** is generated as a **single self-contained `.html`** — inlined CSS/JS, base64 thumbnails, zero network calls — so it opens anywhere, forever. Also exported as JSON, CSV, and (optional) PDF.

Contents:
1. **Verdict header** — IMPROVEMENT / REGRESSION / NO CHANGE + delta + confidence interval
2. **Regression Matrix** — the 2×2 of Transitions
3. **Scorecards** — side-by-side per metric, with delta bars
4. **Performance** — TTFT, tok/s, total wall-clock, peak VRAM
5. **Sample Explorer** — image · Ground Truth · Baseline answer · Candidate answer · both scores · Transition badge; filterable to **regressions only**
6. **Provenance** — full Fingerprint, model versions/quants, dataset version + license, decode params, hardware, LM Studio + runtime versions, timestamps

**Simulated cloud upload:** a prominent **"Upload to Cloud"** button writes to `artifacts/cloud/` using a realistic versioned object key —
`s3://visiondiff-reports/{comparison_id}/v{n}/report.html` — with a staged progress bar, simulated latency, generated ETag, and a copyable "presigned URL" that opens the local file. Clearly labeled **SIMULATED** in the UI. The key layout, ETag and expiry follow S3's own conventions, and the code is structured so a real `boto3` backend is a ~30-line adapter swap.

---

## 8. Setup & DX (requirement #11)

- **`setup.bat`** — verifies Python 3.12 / Node 20 / LM Studio / CUDA / ffmpeg, creates the venv with `uv`, installs backend + frontend deps, runs migrations, fetches mini-datasets, writes `.env`, prints a readiness table with ✅/❌ per dependency.
- **`start.bat`** — ensures `lms server start`, launches uvicorn + vite, waits for health, opens the browser.
- **`stop.bat`** — clean shutdown, unloads any resident model.
- **`README.md`** — hero GIF, mermaid architecture diagram, the glossary from §1, one-click quickstart, hardware guidance table, troubleshooting, and an honest limitations section.
- **CI** (GitHub Actions) — ruff + mypy + pytest with LM Studio mocked, so the badge is green on a GPU-less runner.

---

## 9. Milestones

| # | Milestone | Deliverable | Est. |
|---|---|---|---|
| **M0** | Foundation ✅ **done** | Backend skeleton, glossary locked, 7-table schema, LM Studio client + CLI adapter, health/ready, 36 tests, ruff + mypy strict clean | 1 |
| **M1** | Model Catalog ✅ **done** | Vision filtering, NVML probe, Fit Estimator, guarded delete, React shell + Models page, setup/start/stop scripts | 2–3 |
| **M2** | Datasets ✅ **done** | Content-hashed registry + loader, ffmpeg normalization, 4 generated mini-datasets (460 samples), gallery + sample browser, validating import | 2 |
| **M3** | Runner ✅ **done** | Sequential orchestrator, SSE Run Console, all Scorers, cancel/resume, full per-Run sampler | 3 |
| **M4** | Comparison ✅ **done** | Two-Run executor under one lock, differ, paired bootstrap CI + exact McNemar, Verdict, Regression Matrix, side-by-side scorecards, Transition explorer | 2–3 |
| **M5** | Reporting ✅ **done** | Self-contained HTML, JSON/CSV export, simulated cloud upload, History + cache banner | 2 |
| **M6** | Polish ✅ **done** | CI on a GPU-less runner, mermaid architecture diagram, troubleshooting + limitations sections, seeded demo data, accessibility pass, per-Sample timeout and retries, measured peak VRAM, post-unload VRAM verification | 2 |

*(Units are working sessions, not calendar days.)* **M1 + M3 are the load-bearing ones** — build them properly even if M6 gets trimmed.

---

## 10. Risks & mitigations

| Risk | Mitigation |
|---|---|
| LM Studio API drift | Version-pinned client + v0/CLI fallback ladder + contract tests |
| VRAM leak between models | Explicit unload + post-unload VRAM verification + retry-with-backoff |
| Dataset licensing | Resolved: every bundled Dataset is generated in-repo and MIT. Nothing is redistributed. |
| Small-n false verdicts | Bootstrap CI + explicit NO CHANGE verdict + self-consistency check |
| Judge bias | Fixed judge, order randomization, judged samples badged |
| Scope creep | M1/M3 protected; grounding/video/multi-model are explicitly post-v1 |

---

## 11. Explicitly out of scope for v1

Multi-model (>2) tournaments · cloud/hosted inference providers · fine-tuning · true S3 upload · auth/multi-user · Linux/macOS setup scripts (documented manually) · public leaderboard.

---

## Sources consulted

- LM Studio REST API — <https://lmstudio.ai/docs/api/endpoints/rest>, <https://lmstudio.ai/docs/developer/rest/endpoints>
- LM Studio API changelog — <https://lmstudio.ai/docs/app/api-changelog>
- VLMEvalKit (terminology/architecture reference) — <https://github.com/open-compass/VLMEvalKit>
- VLM evaluation metrics — <https://learnopencv.com/vlm-evaluation-metrics/>
- Quantized VLM degradation study — <https://arxiv.org/html/2603.26770v1>
- Qwen3-VL technical report — <https://arxiv.org/pdf/2511.21631>
- SmolVLM — <https://arxiv.org/html/2504.05299v1>
- MLLM-as-a-Judge — <https://arxiv.org/pdf/2402.04788>
- Live probe of `GET /api/v1/models` on this machine (2026-08-03)
