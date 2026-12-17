<div align="center">

<img src="docs/media/logo.svg" alt="VisionDiff" width="120">

# VisionDiff

### Did the new vision model actually get better? Get an answer, not an impression.

**Local, reproducible regression testing for vision-language models, on your own machine.**

[![CI](https://github.com/mashrakiwork/VisionDiff/actions/workflows/ci.yml/badge.svg)](https://github.com/mashrakiwork/VisionDiff/actions/workflows/ci.yml)
![Runs locally](https://img.shields.io/badge/runs-100%25%20local-2ea44f?style=for-the-badge)
![LM Studio](https://img.shields.io/badge/inference-LM%20Studio-7c5cff?style=for-the-badge)
![95% CI](https://img.shields.io/badge/verdicts-95%25%20confidence%20interval-e5484d?style=for-the-badge)
![License](https://img.shields.io/badge/license-all%20rights%20reserved-555?style=for-the-badge)

[**See it in action**](#see-it-in-action) &nbsp;·&nbsp; [**Features**](#features) &nbsp;·&nbsp; [**Quick start**](#quick-start) &nbsp;·&nbsp; [**Architecture**](#architecture)

</div>

<br>

https://github.com/user-attachments/assets/b7f5cb41-8c8d-4ffb-b9ca-19bf44d57e49

<sub align="center">The real app against a real backend, LM Studio and an RTX 4080. The inference is real and the numbers are whatever the models actually scored. Long waits are skipped or time-lapsed, and every cut says so on screen.</sub>

<br>

## Why VisionDiff

Most model comparisons are impressions: load two models, ask a few questions, form a view. VisionDiff answers a narrower question that has an answer. Given a fixed dataset, fixed decoding parameters and byte-identical inputs, **which samples did the Candidate get right that the Baseline got wrong, and which did it break?**

|  |  |
|---|---|
| ⚖️ **A verdict you can defend** | Improved, regressed or no change, with a 95% confidence interval and an exact McNemar test. |
| 🔁 **Same conditions, every time** | Both models run back to back under one lock, and every run records a fingerprint of its conditions. |
| 🏠 **Entirely on your machine** | Inference goes through LM Studio on your own GPU. Reports open offline, with no network calls of any kind. |
| 🧾 **Every sample on show** | Each image with both answers against the same ground truth, never just a final number. |

<br>

## See it in action

### 1 · Find a model that fits

Browse what's on disk or download from a curated catalog. The **Fit Estimate** scores each model against your machine first: fits, tight, CPU offload or too big.

https://github.com/user-attachments/assets/1ac7469e-a33c-4b31-a86a-78ddbc75dfa2

<br>

### 2 · Pick a dataset

Four datasets and 460 samples, generated from a fixed seed so ground truth is exact by construction. Every image sits beside its answer. You can import your own too, and any invalid row is reported by line number before anything is written.

https://github.com/user-attachments/assets/e3f663f7-9840-4317-b55f-6343febea333

<br>

### 3 · Watch a run

One model over one dataset, streaming live: a phase stepper, a pass/fail tally, and one line per sample with the answer and its latency. The scorecard appears when it finishes.

https://github.com/user-attachments/assets/45747c95-3fcd-48ef-b350-9fbf99eee237

<br>

### 4 · Get the verdict

The **Regression Matrix** shows what was fixed against what broke, and its cells work as filters. Both scorecards sit side by side, with the difference in its own column. The video at the top of this page shows all of it.

<br>

### 5 · Keep the evidence

The report carries every sample above a full provenance block. It's a self-contained HTML file, so it still opens offline years from now, and it prints to PDF from its own toolbar. **[See an example PDF](docs/media/sample-report.pdf)**.

https://github.com/user-attachments/assets/374c10b6-186f-43aa-8dfe-e077284d8633

<br>

---

## Features

- **Model catalog** — every vision-capable model LM Studio has on disk, plus a curated download list of sixteen models across six families from four publishers. Text-only models are hidden behind a filter; only vision models are eligible for a comparison.
- **Hardware strip and Fit Estimate** — live GPU VRAM, RAM and disk, plus a per-model verdict of whether it will fit this machine: fits, tight, CPU offload, or too big.
- **Download and guarded delete** — one-click download with progress; deletion shows the exact path and byte count first, requires an explicit confirm, and refuses anything outside LM Studio's own models directory.
- **Datasets** — four generated datasets, 460 samples, with a sample browser that shows every image beside its ground truth. Import your own directory; every invalid row is reported by line number before anything is written.
- **Runs** — pick a model and a dataset and watch it work. The console streams over SSE: phase stepper, live pass/fail tally, and one line per sample with the model's answer and its latency. Cancel stops at the next sample and always unloads.
- **Run conditions** — temperature, seed, token budget, context length, the full sampler and reasoning effort are set per run, recorded in the run's fingerprint, and shown in the report's provenance.
- **Scorecards** — mean score with its denominator, latency, time to first token, decode rate, tokens per answer and score per 1000 tokens, broken down by task type and difficulty band.
- **Comparisons** — a Verdict with a confidence interval, a Regression Matrix whose cells are clickable filters, both scorecards side by side with the delta in its own column, and every sample with both answers against the same ground truth. Either side can be a run you already have, in which case it is not re-measured.
- **Cache banner** — the fingerprint of the comparison you are configuring is computed as you pick options; if that exact experiment already exists, a banner offers it before any GPU time is spent.
- **History** — every comparison and run in one timeline, searchable by model, dataset, verdict or run id.
- **Export** — self-contained HTML (no network calls of any kind), JSON, and CSV, all rendered from one assembled document. Plus a simulated cloud publish with a versioned object key, a real ETag and an expiring URL.
- **URL-backed navigation** — page, tab, dataset, filter, results page and open sample all live in the address bar, so a refresh returns you to the same screen and a single sample is linkable.

---

## Requirements

**`setup.bat` installs everything in this table except the GPU**, using winget, and only when it is missing — it never upgrades a version the machine already has. The table is here so you know what ends up on your machine, and what to install by hand if winget is unavailable.

| | | |
|---|---|---|
| **LM Studio** | required | The inference engine. Installed as `ElementLabs.LMStudio`, followed by `lms bootstrap` to put the `lms` CLI on your `PATH` — the backend talks to that CLI. By hand: [lmstudio.ai/download](https://lmstudio.ai/download), the **Download LM Studio** button, *not* **Bionic**, which is a separate agent app and is not what VisionDiff talks to. |
| **Python 3.12** | required | Installed automatically by `uv`; nothing to do. |
| **Node.js 20+** | required | For the frontend. Installed as `OpenJS.NodeJS.LTS`. |
| **uv** | required | Python dependency management. Installed as `astral-sh.uv`. |
| **ffmpeg** | recommended | Image normalisation. Installed as `Gyan.FFmpeg`. Without it the app still runs, with normalisation unavailable. |
| **NVIDIA GPU** | recommended | CPU-only inference works but is impractically slow for a sweep. Never installed, obviously — setup just reports what it finds. |

Developed against an RTX 4080 (16 GB VRAM). Models up to roughly 14B at Q4 fit comfortably.

---

## Quick start

```bash
setup.bat
```

**Run this once after cloning.** It takes a fresh clone to a runnable app: installs any missing tool listed under [Requirements](#requirements), prints a readiness table, installs the backend and frontend packages, creates `.env`, initialises the database, and generates the bundled datasets. It needs an internet connection the first time and takes a few minutes.

It is safe to run again, and worth running after a pull that adds a dependency or a migration — it keeps the `.env` and any dataset that still verifies. It also checks that the virtualenv's console scripts actually run, and rebuilds it if they do not: an environment can be importable while the `uv` shim `start.bat` launches the backend through is broken, and a plain `uv sync` will not repair that. Every path it uses comes from the folder the script itself sits in, so the repository can be cloned anywhere.

```bash
start.bat
```

Starts the LM Studio server, the backend on `:8000`, the frontend on `:5173`, and opens your browser.

```bash
stop.bat
```

Unloads any resident model — freeing GPU memory — and closes both servers.

### Looking around without a GPU

**Load demo data** on the History page writes two runs and the comparison between them over `count-mini`; the same button removes it again. Only the model answers are synthetic — the real scorers, differ and statistics run over them exactly as they would over a real run. Both models are named `DEMO …` and each run's provenance carries `demo: true`, so the label survives export.

The command-line equivalent:

```bash
cd backend && uv run python -m app.scripts.seed_demo
```

---

## Using it

1. **Models** — check the Fit Estimate, download anything missing.
2. **Datasets** — browse the four bundled sets, or import your own.
3. **Runs** — pick one model and one dataset, set the run conditions, press Run. Watch the console; the scorecard appears when it finishes.
4. **Compare** — pick a Baseline and a Candidate. They run back to back under a single lock, or reuse runs you already have. The result is a Verdict, a Regression Matrix and a sample-by-sample diff.
5. **Report** — export as HTML, JSON or CSV, or publish it to the simulated object store.

---

## Datasets

Four datasets ship, 460 samples in total, all **generated in-repo from a fixed seed** rather than bundled as data.

| Dataset | Task type | Samples | What it asks |
|---|---|---|---|
| `ocr-mini` | `ocr_text` | 120 | Transcribe a plate, label, price tag or sign |
| `count-mini` | `counting` | 120 | Count one shape-and-colour among distractors |
| `chart-read-mini` | `chart_qa` | 120 | Read a bar chart: lookup, argmax, difference, threshold |
| `invoice-extract-mini` | `json_extract` | 100 | Pull five fields out of a rendered invoice as JSON |

Generating them rather than redistributing a subset of DocVQA or ChartQA keeps ground truth exact by construction, avoids any licensing or attribution, and makes the datasets reproducible: generation depends only on the seed and the font bundled with Pillow, so the same content hash comes out on any machine. Each set mixes three difficulty bands so a comparison can be broken down by how hard the sample was.

Every dataset carries a SHA-256 over its manifest and every sample. It is verified on load and mixed into every run fingerprint, so an edited answer key invalidates cached runs instead of silently making two runs incomparable.

Regenerate them directly with:

```bash
cd backend && uv run python -m app.scripts.generate_datasets
```

**Importing your own** takes a directory holding `images/` and `ground_truth.jsonl`, one JSON object per line. Ground truth is validated against its task type — a `counting` answer must be an integer, a `json_extract` answer an object — and every invalid row is reported with its line number before anything is written. Images are copied in, so an imported dataset cannot change underneath a run recorded against it. Details in [`data/datasets/README.md`](data/datasets/README.md).

An import's name, description, licence and attribution can be edited, and it can be deleted permanently; its data cannot be edited. Neither operation applies to the four bundled sets (labelled `Default`) or to any dataset a run or comparison has already measured.

```
PATCH  /api/v1/datasets/{slug}                # name, description, licence, attribution
DELETE /api/v1/datasets/{slug}?confirm=true   # the directory and the index row
```

---

## Scoring

One scorer per task type, resolved in `backend/app/scoring/registry.py`. Each is deterministic and offline: the same output and ground truth produce the same score on any machine.

| Task Type | Scorer | Score | Passes when |
|---|---|---|---|
| `ocr_text` | normalised exact match | binary, CER reported alongside | exact after normalisation |
| `doc_vqa` | ANLS (τ=0.5) | `0`, or `1−NL` above τ | within τ of an accepted answer |
| `chart_qa` | relaxed accuracy | binary | numeric within ±5%, or text exact |
| `counting` | numeric exact | binary, off-by-one flagged | the count is right |
| `vqa_mcq` | choice accuracy | binary | the resolved option is the right one |
| `vqa_open` | exact match, token F1 as partial credit | continuous | exact match on some accepted answer |
| `caption` | 1–4-gram F1 | continuous | ≥ 0.5 |
| `json_extract` | field-level F1 | continuous | every field correct |
| `grounding_bbox` | IoU | continuous | IoU ≥ 0.5 |

The answer is extracted from the model's raw output before scoring — code fences, wrapping quotes and a leading `Answer:` are stripped, surrounding prose is not. Extraction rules are versioned into the run fingerprint and applied identically to both sides; a value that cannot be parsed is recorded as a parse failure and shown in the report. The continuous score feeds the confidence interval; the pass/fail column drives the Regression Matrix.

---

## Verdicts

A comparison produces two mean scores and a gap between them, and reports a **Verdict** on that gap:

- **IMPROVEMENT** — the whole 95% confidence interval sits above zero.
- **REGRESSION** — the interval sits entirely below zero.
- **NO CHANGE** — the interval straddles zero. On 120 samples a two-point gap usually lands here.

The interval is a paired, seeded bootstrap on the per-sample score difference, so it is identical every time it is re-derived from the same stored predictions. The **Regression Matrix** adds an exact McNemar test over the samples the two models disagreed on.

Both models run back to back under a single process-wide lock, so nothing changes the machine between them; if the baseline does not finish, no verdict is produced. Either side can instead reuse a run that already exists, and the report names any reused side and any condition that differed between the two. Run conditions are shared by default and may be set per side.

Deleting a comparison keeps its runs; deleting a run removes the comparisons built on it and keeps each one's other side.

---

## Reports

A finished comparison exports three ways, all rendered from one assembled document.

```
GET /api/v1/comparisons/{id}/report.html   # self-contained, ?download=true to save
GET /api/v1/comparisons/{id}/report.json   # the whole document, schema-versioned
GET /api/v1/comparisons/{id}/report.csv    # one row per sample, both sides
```

**The HTML file reaches nothing over the network** — no stylesheet, font, script or remote image. The CSS and JavaScript are inline and every sample image is a `data:` URI, so it renders anywhere, offline. *Save as PDF* from the report's own toolbar prints it.

Thumbnails are 320 px on the longest edge, re-encoded as WebP, so a 120-sample comparison is around half a megabyte. If that budget runs out, the samples the models disagreed on are embedded first and the report notes how many are missing; if the dataset on disk no longer matches the hash the comparison recorded, thumbnails are dropped and the report says so.

Everything that qualifies the verdict is printed above the evidence: a reused side, differing conditions, truncated samples, a deleted run. A comparison that did not finish cannot be exported.

### Publishing

**Upload to cloud** is simulated, labelled `SIMULATED` everywhere it appears, and returns `simulated: true` on every response. It writes to `artifacts/cloud/`, with each field computed the way S3 computes it:

| | |
|---|---|
| **Key** | `visiondiff-reports/{comparison_id}/v{n}/report.html`. The version is in the path, so an object is immutable at its address and a prefix listing reads as a history. |
| **ETag** | The MD5 of the body, in quotes, exactly as S3 returns for a single-part upload. |
| **URL** | Signed over an HMAC of the key and an expiry, and it stops working after fifteen minutes. Not a security boundary — this app is local and unauthenticated. |

Each upload takes the next version rather than overwriting. The storage surface is a single `Protocol` method, so a real `boto3` backend is an adapter swap.

---

## Vocabulary

VisionDiff uses one set of terms everywhere: database columns, API fields, TypeScript types, UI labels and this README. The canonical definitions live in [`backend/app/core/glossary.py`](backend/app/core/glossary.py), and a test fails the build if a term drifts or goes undocumented.

| Term | Meaning |
|---|---|
| **Model** | A vision-capable model in LM Studio, identified by `key@variant`. |
| **Baseline** | The reference model in a Comparison. |
| **Candidate** | The model being evaluated against the Baseline. |
| **Dataset** | A versioned collection of Samples with Ground Truth. |
| **Sample** | One image (or several) + prompt + Ground Truth. |
| **Ground Truth** | The verified expected answer for a Sample. |
| **Scorer** | A deterministic metric bound to a Task Type (ANLS, relaxed accuracy, field F1, IoU…). |
| **Run** | One Model executed over one Dataset. Produces Predictions and a Scorecard. |
| **Comparison** | Baseline Run vs Candidate Run, same Dataset, same parameters. |
| **Transition** | Per-Sample outcome: `both_pass`, `both_fail`, **`fixed`**, **`broke`**. |
| **Regression Matrix** | The 2×2 of Transitions. The hero visual of the report. |
| **Verdict** | `IMPROVEMENT`, `REGRESSION` or `NO CHANGE`, from a bootstrap CI. |
| **Report** | One Comparison exported as a file: self-contained HTML, JSON or CSV. |
| **Publication** | A Report written to the simulated object store, with a versioned key and an ETag. |
| **Reasoning Effort** | Whether and how hard a Model thinks before answering. A Run condition, in LM Studio's own values. |
| **Fingerprint** | SHA-256 run identity used for caching. |
| **Fit Estimate** | Hardware feasibility: `GREEN` / `AMBER` / `RED`. |

---

## Architecture

```mermaid
flowchart LR
    subgraph FE["Frontend · React 19 · TypeScript · Vite"]
        MODELS[Models]
        DATA[Datasets]
        RUNS[Runs · SSE console]
        CMP[Compare · Verdict]
        HIST[History]
    end

    subgraph BE["Backend · FastAPI · Python 3.12"]
        API[REST + SSE]
        ORCH["Orchestrator<br/><b>one process-wide lock</b>"]
        EXEC[Run executor]
        LMS[LM Studio client<br/>v1 → v0 → CLI]
        HW[NVML probe · Fit Estimator]
        DS[Dataset registry<br/>content hash verified]
        SC[Scorers · one per Task Type]
        DIFF[Differ · bootstrap CI · McNemar]
        RPT[Report builder]
    end

    subgraph LOCAL["This machine"]
        LMSTUDIO[("LM Studio :1234")]
        GPU[("CUDA GPU")]
        FFM[ffmpeg]
        DB[("SQLite")]
        FS[("data/datasets/<br/>artifacts/")]
    end

    FE <--> API
    API --> ORCH --> EXEC
    EXEC --> LMS --> LMSTUDIO --> GPU
    EXEC --> DS --> FFM
    EXEC --> SC --> DIFF --> RPT --> FS
    HW --> GPU
    API --> HW
    BE --> DB
    DS --> FS
```

```
frontend/          React 19 · TypeScript · Vite · Tailwind v4 · TanStack Query
backend/app/
  core/            settings, structured logging, typed errors, the glossary
  db/              SQLAlchemy 2.0 async models (SQLite, or Postgres via env var)
  lmstudio/        REST v1 client, v0 + CLI fallback ladder, safe deletion
  hardware/        NVML probe, Fit Estimator
  datasets/        schema, content-hashed registry, loader, ffmpeg media, importer
  datasets/builtin/ deterministic generators for the four bundled Datasets
  scoring/         one deterministic Scorer per Task Type, plus answer extraction
  runs/            sequential orchestrator, executor, fingerprint, SSE event bus
  comparison/      differ, paired bootstrap + McNemar, Verdict, two-Run executor
  reporting/       one assembled document -> self-contained HTML, JSON, CSV,
                   plus the simulated object store behind "Upload to cloud"
  api/v1/          FastAPI routes
```

**Execution is strictly sequential.** A run walks `PREFLIGHT → LOADING → WARMING_UP → INFERRING → UNLOADING → SCORING` under a process-wide lock; a comparison holds that lock across both of its runs. Only one model is ever resident, so a latency figure measures the model rather than GPU contention. The first sample of each run is a discarded warm-up.

**Inputs are byte-identical.** Images are normalised once by ffmpeg and cached by content hash, so both models receive the same bytes. Preflight re-verifies the dataset hash before any GPU time is spent.

**Run conditions are explicit and fingerprinted.** Temperature, seed, max tokens, context length, the full sampler and reasoning effort are all set per run and sent in full, so a machine-local default cannot silently change the result. `repeat_penalty` defaults to `1.1` (set it to `1.0` to disable); reasoning effort defaults to LM Studio's own `default`. The scorecard reports tokens, reasoning tokens, seconds per sample and score per 1000 tokens; a sample that exhausts its budget before answering is flagged `truncated` and counted separately.

**Inference** uses the OpenAI-compatible `POST /v1/chat/completions` with a base64 `image_url`, streamed so time-to-first-token is measured separately from decoding. The LM Studio client falls back REST v1 → REST v0 → `lms` CLI and records which surface answered. Vision capability is read from `capabilities.vision` per model.

---

## Development

Format first — `ruff format` for Python, Prettier for the frontend, both at 100 columns:

```bash
cd backend && uv run ruff format app tests
```

```bash
cd frontend && npm run format
```

Then the gate — lint, format check, types and tests on the backend; types, lint and format check on the frontend:

```bash
cd backend && uv run ruff check app tests && uv run ruff format --check app tests && uv run mypy app && uv run pytest -q
```

```bash
cd frontend && npm run check
```

The database migrates itself at startup via Alembic (`app/db/migrate.py`), so a `git pull` never needs a migration command. Add a revision after changing a model:

```bash
cd backend && uv run alembic revision --autogenerate -m "what changed"
```

CI runs the same gate on a GPU-less runner, plus a production frontend build and a job that regenerates all four datasets on Linux and checks they still load and hash. The test suite runs without LM Studio, a GPU or network access; the LM Studio fixtures are captured from a live instance, so an upstream API change fails the build rather than passing silently.

Design notes and the deviations between plan and build are in [`docs/PLAN.md`](docs/PLAN.md).

---

## Troubleshooting

**"LM Studio is unavailable."** The backend tries `lms server start` and retries with backoff first, so this usually means LM Studio is not installed. Install the **LM Studio** build from [lmstudio.ai/download](https://lmstudio.ai/download) — not Bionic — run `lms bootstrap` once, and confirm with `curl http://127.0.0.1:1234/api/v1/models`.

**The catalog says `degraded`.** The v1 REST API did not answer and the client fell back to v0 or the CLI. A degraded catalog reports less: v0 has no reasoning capabilities and the CLI has no context lengths.

**A model I have on disk is not offered for a run.** Only vision-capable models are eligible. The Models page hides text-only models behind a filter that defaults to on — turn it off and the model appears, marked *Text only*.

**A run fails in preflight with a dataset error.** The dataset on disk no longer matches the hash the database recorded. Open the Datasets page, which re-syncs on load. If the directory was edited by hand: `cd backend && uv run python -m app.scripts.generate_datasets --force`.

**"ffmpeg is required."** Images are normalised by ffmpeg so both models receive identical bytes. `winget install Gyan.FFmpeg`, or point `VD_FFMPEG_PATH` at a binary you already have.

**Every sample scores zero and the scorecard says truncated.** The model spent its whole token budget thinking and never reached an answer. Raise `Max tokens`, or set `Reasoning effort` to `none`, and re-run.

**The next run is slow for no reason.** Check whether the previous run reported `vram_not_released` — LM Studio's unload occasionally returns before the driver frees. Use *Unload all* on the Models page.

**"Another comparison holds the runner."** Only one comparison runs at a time. Open its console from the banner, or cancel it.

**A port is already in use.** The backend takes `:8000` and the frontend `:5173`. `stop.bat` closes both; if another program holds the port, `start.bat` names it.

---

## Limitations

**Synthetic datasets are cleaner than photographs.** All four bundled datasets are generated, so absolute scores run higher here than on a real-world benchmark. VisionDiff measures the *difference* between two models on identical inputs, which is unaffected — but do not quote an `ocr-mini` score as though it were DocVQA.

**Temperature 0 is not determinism.** The same request can produce different output across runs, because the inference engine's internal state can change which token wins at the margin. A fingerprint captures an experiment's *conditions*, not a guaranteed result — which is why the confidence interval matters, and why measuring a model against itself is worthwhile before trusting a small delta.

**A quantisation cannot be chosen for a run.** LM Studio loads whichever variant of a model it has selected, and its API offers no way to request a specific one. VisionDiff records the loaded quantisation in the fingerprint and refuses a run if the loaded variant is not the one it recorded, but it cannot switch between, say, Q8 and Q4 for you.

**Two task types ship without data.** `doc_vqa` and `vqa_mcq` are supported end to end by the schema, importer and scorer registry, but no bundled dataset exercises them. Import your own.

**There is no judge model.** `vqa_open` falls back to token F1 and `caption` to n-gram F1, both deterministic, so a verdict stays reproducible from stored data alone.

**Peak VRAM is whole-card, not per-model.** NVML reports the whole device, not one process. The scorecard shows the pre-load level alongside so the model's share can be read as a difference, and omits the tile where there is no NVIDIA driver.

**One GPU, one model, sequentially.** No multi-GPU scheduling, no concurrent runs, no tournaments across more than two models.

**Cloud upload is simulated.** It writes to `artifacts/cloud/` and is labelled `SIMULATED` everywhere it appears. Nothing leaves this machine.

**Windows-first.** `setup.bat`, `start.bat` and `stop.bat` are Windows scripts. The backend and frontend are platform-neutral and the test suite runs on Linux in CI; the convenience scripts have no macOS or Linux equivalent.

---

## License

Source available, all rights reserved. See [LICENSE](LICENSE). The bundled datasets are generated in-repo rather than redistributed; every dataset's licence is recorded in its manifest and shown in the UI, so an imported one carries its own terms.
