# VisionDiff

**Compare Vision AI Models.** Local, reproducible, side-by-side regression testing for vision-language models, running entirely on your own machine through [LM Studio](https://lmstudio.ai/download).

Pick a **Baseline** model and a **Candidate** model, run them both over the same **Dataset** with known **Ground Truth**, and get a verdict: did the Candidate *improve*, *regress*, or *not change*?

Most model comparisons are impressions — load two models, ask a few questions, form a view. VisionDiff answers a narrower question that has an answer: given a fixed dataset, fixed decoding parameters and byte-identical inputs, **which samples did the Candidate get right that the Baseline got wrong, and which did it break?**

---

## Features

- **Model catalog** — every vision-capable model LM Studio has on disk, plus a curated download list of sixteen models across six families from four publishers. Text-only models are hidden behind a filter; only vision models are eligible for a comparison, enforced in the backend.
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

| | | |
|---|---|---|
| **LM Studio** | required | The inference engine. Get it from [lmstudio.ai/download](https://lmstudio.ai/download) — the **Download LM Studio** button, *not* **Bionic**, which is a separate agent app and is not what VisionDiff talks to. Run `lms bootstrap` once after installing to put the `lms` CLI on your `PATH`. |
| **Python 3.12** | required | Installed automatically by `uv`. |
| **Node.js 20+** | required | For the frontend. |
| **uv** | required | Python dependency management. |
| **ffmpeg** | recommended | Image normalisation. `winget install Gyan.FFmpeg` |
| **NVIDIA GPU** | recommended | CPU-only inference works but is impractically slow for a sweep. |

Developed against an RTX 4080 (16 GB VRAM). Models up to roughly 14B at Q4 fit comfortably.

---

## Quick start

```bash
setup.bat
```

Checks every dependency and prints a readiness table, installs backend and frontend packages, creates `.env`, initialises the database, and generates the bundled datasets.

```bash
start.bat
```

Starts the LM Studio server, the backend on `:8000`, the frontend on `:5173`, and opens your browser.

```bash
stop.bat
```

Unloads any resident model — freeing GPU memory — and closes both servers.

### Looking around without a GPU

**Load demo data** on the History page writes two runs and the comparison between them over `count-mini`; the same button removes it again. Only the model answers are synthetic — they are drawn per sample from a fixed seed against the real ground truth, and everything after that is the production code: the real scorers, the real differ, the real bootstrap and McNemar. Both models are named `DEMO …` and each run's provenance carries `demo: true`, so the label survives export.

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

Generating rather than redistributing a subset of DocVQA or ChartQA is deliberate:

- **Ground truth is exact by construction.** The value is decided before the image is drawn, so there is no annotation noise to argue about when a model is marked wrong.
- **Nothing is redistributed.** No licence to honour, no attribution to get wrong — the generator is MIT and so is its output.
- **Reproducible anywhere.** Generation depends only on the seed and the font bundled with Pillow, never a system font or a locale-dependent date format, so the same content hash comes out on any machine.

Each set mixes three difficulty bands — grain, rotation, uneven exposure, missing axis labels, more distractors — so a comparison can be broken down by how hard the sample was. Every dataset carries a SHA-256 over its manifest and every sample, image hashes included; it is verified on load and mixed into every run fingerprint, so an edited answer key invalidates cached runs rather than quietly making two runs incomparable.

Regenerate them directly with:

```bash
cd backend && uv run python -m app.scripts.generate_datasets
```

**Importing your own** takes a directory holding `images/` and `ground_truth.jsonl`, one JSON object per line. Ground truth is validated against its task type — a `counting` answer must be an integer, a `json_extract` answer must be an object — and every invalid row is reported with its line number before anything is written. Images are copied in, so an imported dataset cannot change underneath a run recorded against it. Details in [`data/datasets/README.md`](data/datasets/README.md).

An import's name, description, licence and attribution can be edited afterwards, and it can be deleted permanently. Its data cannot be edited: ground truth is what a run measured. Neither operation is offered for the four bundled sets, which are labelled `Default`, or for any dataset a run or comparison has already measured.

```
PATCH  /api/v1/datasets/{slug}                # name, description, licence, attribution
DELETE /api/v1/datasets/{slug}?confirm=true   # the directory and the index row
```

---

## Scoring

One scorer per task type, resolved in `backend/app/scoring/registry.py`. Each is deterministic and offline: the same output and ground truth produce the same score on any machine, which is what lets a cached comparison be trusted.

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

Answer extraction is narrow and versioned into the fingerprint, and applied identically to both sides. Formatting is stripped — code fences, wrapping quotes, a leading `Answer:` — but prose is not: a model asked for the text alone that replied with a sentence answered less well, which is a real difference rather than a parsing problem. Where a heuristic would have to guess, the scorer records a parse failure, which the report shows.

Scores are continuous and outcomes are thresholded. The continuous score feeds the confidence interval, where partial credit carries information; pass/fail is a projection over it, because a transition needs a crisp notion of "right".

---

## Verdicts

A comparison produces two mean scores and a gap between them. The gap on its own is not a finding.

**The verdict comes from an interval, never the point estimate.** `IMPROVEMENT` means the whole 95% confidence interval sits above zero, `REGRESSION` entirely below, and anything straddling zero is `NO CHANGE` — including a candidate two points ahead with an interval of `[-0.03, +0.05]`. On 120 samples a two-point gap is inside the noise.

**The bootstrap is paired and seeded.** Both runs answer the same samples, so what is resampled is the per-sample difference rather than two independent means. The seed is a fixed constant, so re-deriving a report from the same stored predictions gives identical bounds.

**The Regression Matrix carries its own test** — a two-sided exact McNemar over the discordant cells, which asks whether the `fixed`/`broke` split leans further than a coin would. Exact rather than chi-square, because 120 samples routinely produce three or four disagreements.

**Both sides run back to back under one lock.** The GPU is held across both, so nothing can change the machine in between, and if the baseline does not finish, no candidate is loaded and no verdict is computed. Either side may instead be a run that already finished; the report states which sides were reused.

**Conditions are shared by default and may be set per side.** Forcing them equal is not automatically fairer — a reasoning model held to a terse model's token budget is cut off before answering and scores zero, which measures the budget. Any divergence is named on the verdict.

**Deletion runs one way.** Deleting a comparison keeps both runs; deleting a run takes every comparison built on it and keeps each one's other side. A run is a measurement that cost GPU time; a comparison is a statement about two of them.

---

## Reports

A finished comparison exports three ways, all rendered from one assembled document, so they cannot disagree.

```
GET /api/v1/comparisons/{id}/report.html   # self-contained, ?download=true to save
GET /api/v1/comparisons/{id}/report.json   # the whole document, schema-versioned
GET /api/v1/comparisons/{id}/report.csv    # one row per sample, both sides
```

**The HTML file reaches nothing over the network** — no stylesheet, font, script or remote image. The CSS and the twenty lines of JavaScript are inline and every sample picture is a `data:` URI, so it opens the same way from a USB stick in five years. *Save as PDF* in the report's masthead prints it; a second rendering path would be a second place for the numbers to disagree.

Thumbnails are 320 px on the longest edge and re-encoded as WebP, so a 120-sample comparison lands around half a megabyte. Where the budget runs out, the samples embedded first are the ones the models disagreed on, and the report says how many are missing. If the dataset on disk no longer hashes to what the comparison recorded, every thumbnail is dropped and the report says why.

Everything that qualifies the verdict is printed above the evidence: a reused side, differing conditions, samples cut off at the token budget, a run since deleted. Exporting a comparison that did not finish is refused.

### Publishing

**Upload to cloud** is simulated, labelled `SIMULATED` everywhere it appears, and returns `simulated: true` on every response. It writes to `artifacts/cloud/`, but each field is computed the way S3 computes it:

| | |
|---|---|
| **Key** | `visiondiff-reports/{comparison_id}/v{n}/report.html`. The version is in the path, so an object is immutable at its address and a prefix listing reads as a history. |
| **ETag** | The MD5 of the body, in quotes, exactly as S3 returns for a single-part upload — a client could verify a download against it. |
| **URL** | Signed over a real HMAC of the key and an expiry, and it genuinely stops working after fifteen minutes. Not a security boundary; this app is local and unauthenticated. |

Each upload takes the next version rather than overwriting. The whole storage surface is one method on a `Protocol`, which is what makes swapping in `boto3` an adapter rather than a redesign.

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
  core/            settings, structured logging, typed errors, THE GLOSSARY
  db/              SQLAlchemy 2.0 async models (SQLite, or Postgres via env var)
  lmstudio/        REST v1 client, v0 + CLI fallback ladder, safe deletion
  hardware/        NVML probe, Fit Estimator
  datasets/        schema, content-hashed registry, loader, ffmpeg media, importer
  datasets/builtin/ deterministic generators for the four bundled Datasets
  scoring/         one deterministic Scorer per Task Type, plus answer extraction
  runs/            sequential orchestrator, executor, fingerprint, SSE event bus
  comparison/      differ, paired bootstrap + McNemar, Verdict, two-Run executor
  reporting/       one assembled document → self-contained HTML, JSON, CSV,
                   plus the simulated object store behind "Upload to cloud"
  api/v1/          FastAPI routes
```

**Sequential execution, always.** A run walks `PREFLIGHT → LOADING → WARMING_UP → INFERRING → UNLOADING → SCORING` holding a process-wide lock throughout; a comparison walks `RUNNING_BASELINE → RUNNING_CANDIDATE → DIFFING` and takes that same lock once, for both runs. Only one model is ever resident: two models sharing a GPU contend for VRAM, force partial CPU offload, and turn every latency measurement into a statement about scheduling. Unloading is per instance, since LM Studio will load the same model several times over as `key`, `key:2`, `key:3`.

**Identical inputs.** Images are normalised once by ffmpeg to a canonical form and cached by content hash, so both models receive exactly the same bytes. Preflight re-reads the dataset from disk and re-checks its content hash before any GPU time is spent. The first sample of every run is a discarded warm-up, using a prompt unlike any sample's so it cannot prime LM Studio's prompt cache.

**Every decode parameter is sent explicitly**, including the ones set to do nothing. An omitted parameter is not a neutral one — it is a local LM Studio setting impersonating a constant, and two machines could otherwise compute the same fingerprint and decode differently. `repeat_penalty` defaults to `1.1` rather than `1.0`: greedy decoding with no penalty lets a reasoning model repeat itself until its token budget is gone. Set it to `1.0` to turn it off.

**Reasoning effort is a run condition.** Models that support it report `capabilities.reasoning.allowed_options`, and VisionDiff exposes LM Studio's own ladder — `none` through `xhigh`, plus a `default` that sends nothing. It stays on `default`, because whether thinking buys accuracy differs per sample and is exactly what this tool exists to measure.

**Cost is measured, not capped away.** A reasoning model streams its working on `reasoning_content` and its answer on `content`. The scorecard reports tokens per answer, reasoning tokens, seconds per sample and score per 1000 tokens alongside accuracy. A sample that runs out of budget before answering is flagged `truncated` and counted separately, because it is not a wrong answer.

**Inference** goes through the OpenAI-compatible `POST /v1/chat/completions` with a base64 `image_url`, streamed — which is what makes time to first token measurable separately from decoding. The LM Studio integration walks a fallback ladder of REST v1 → REST v0 → the `lms` CLI, and every model record carries the surface that produced it, so a degraded catalog is visible rather than silent. Vision capability comes from `capabilities.vision`; registry entries must declare it for themselves, because a family-level claim does not reliably hold per size.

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

**The database migrates itself at startup**, via Alembic driven from `app/db/migrate.py`, so a `git pull` never needs a migration command. A test compares the migrated schema against the SQLAlchemy models, so a column added without a revision fails CI rather than one user's next start:

```bash
cd backend && uv run alembic revision --autogenerate -m "what changed"
```

**CI runs those same commands on a GPU-less runner**, plus a production frontend build and a job that regenerates all four datasets on Linux and checks they still load and hash — which is what turns "generated from a fixed seed, therefore reproducible" into something checked.

The test suite runs without LM Studio, without a GPU and without network access. The LM Studio fixtures are verbatim captures from a live instance, so a breaking API change fails the build loudly instead of quietly deciding nothing supports vision.

Design notes and the deviations between plan and build are in [`docs/PLAN.md`](docs/PLAN.md). Working rules for contributors, including AI assistants, are in [`CLAUDE.md`](CLAUDE.md).

---

## Troubleshooting

**"LM Studio is unavailable."** The backend tries `lms server start` and retries with backoff first, so this usually means LM Studio is not installed. Install the **LM Studio** build from [lmstudio.ai/download](https://lmstudio.ai/download) — not Bionic — run `lms bootstrap` once, and confirm with `curl http://127.0.0.1:1234/api/v1/models`.

**The catalog says `degraded`.** The v1 REST API did not answer and the client fell back to v0 or the CLI. A degraded catalog reports less: v0 has no reasoning capabilities and the CLI has no context lengths.

**A model I have on disk is not offered for a run.** Only vision-capable models are eligible. The Models page hides text-only models behind a filter that defaults to on — turn it off and the model appears, marked *Text only*.

**A run fails in preflight with a dataset error.** The dataset on disk no longer hashes to what the database recorded. Open the Datasets page, which re-syncs on load. If the directory was edited by hand: `cd backend && uv run python -m app.scripts.generate_datasets --force`.

**"ffmpeg is required."** Images are normalised by ffmpeg so both models receive identical bytes. `winget install Gyan.FFmpeg`, or point `VD_FFMPEG_PATH` at a binary you already have.

**Every sample scores zero and the scorecard says truncated.** The model spent its whole token budget thinking and never reached an answer. Raise `Max tokens`, or set `Reasoning effort` to `none`, and re-run.

**The next run is slow for no reason.** Check whether the previous run published `vram_not_released` — LM Studio's unload occasionally returns before the driver frees. Use *Unload all* on the Models page.

**"Another comparison holds the runner."** Deliberate: only one comparison runs at a time. Open its console from the banner, or cancel it.

**The port is already in use.** The backend takes `:8000` and the frontend `:5173`. `stop.bat` closes both and unloads any resident model.

---

## Limitations

**Synthetic datasets are cleaner than photographs.** All four bundled datasets are generated, so absolute scores run higher here than on a real-world benchmark. VisionDiff measures the *difference* between two models on identical inputs, which is unaffected — but do not quote an `ocr-mini` score as though it were DocVQA.

**Temperature 0 is not determinism.** Measured, not assumed: the identical request sent twice to the same model produced no answer at all the first time and the correct one the second. llama.cpp's slot and batch state shifts the arithmetic enough to change which token wins the argmax. A fingerprint identifies an experiment's *conditions*, never promises its result — which is why the confidence interval is load-bearing, and why measuring a model's own run-to-run variance is worth doing before trusting a small delta.

**A quantisation cannot be chosen for a run.** This is an LM Studio constraint. `POST /api/v1/models/load` answers a `key@variant` with `model_not_found`, rejects a separate `variant` field, `POST /api/v1/models/download` rejects the `@` as an invalid artifact name, and `lms load key@quant` says the model does not exist; only `lms get key@quant` accepts one. Exactly one variant per key is loadable — whichever LM Studio has selected. VisionDiff therefore *records* the quantisation rather than choosing it, and refuses a run whose loaded variant is not the one it fingerprinted.

**Two task types ship without data.** `doc_vqa` and `vqa_mcq` are supported end to end by the schema, the importer and the scorer registry, but no bundled dataset exercises them. Import your own.

**There is no judge model, and two metrics are weaker for it.** `vqa_open` falls back to token F1 and `caption` to n-gram F1. A third model whose behaviour drifts would undercut the claim that a verdict is reproducible from stored data alone. The caption metric is named `ngram_f1` rather than CIDEr-lite, because true CIDEr weights n-grams by corpus inverse document frequency, which a per-sample scorer cannot see.

**Peak VRAM is whole-card, not per-model.** NVML reports the device; nothing separates LM Studio's bytes from the desktop compositor's. The scorecard shows the pre-load level alongside so the model's share can be read as a difference, and omits the tile where there is no NVIDIA driver to ask.

**One GPU, one model, sequentially.** No multi-GPU scheduling, no concurrent runs, no tournaments across more than two models.

**Cloud upload is simulated.** It writes to `artifacts/cloud/` and is labelled `SIMULATED` everywhere it appears. Nothing leaves this machine.

**Windows-first.** `setup.bat`, `start.bat` and `stop.bat` are Windows scripts. The backend and frontend are platform-neutral and the test suite runs on Linux in CI; the convenience scripts have no macOS or Linux equivalent.

---

## License

MIT — including the bundled datasets, which are generated in-repo rather than redistributed. Every dataset's licence is recorded in its manifest and shown in the UI, so an imported one carries its own terms.
