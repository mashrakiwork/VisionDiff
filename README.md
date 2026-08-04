# VisionDiff

**Compare Vision AI Models.** Local, reproducible, side-by-side regression testing for vision-language models, running entirely on your own machine through [LM Studio](https://lmstudio.ai).

> Pick a **Baseline** model and a **Candidate** model, run them both over the same **Dataset** with known **Ground Truth**, and get a verdict: did the Candidate *improve*, *regress*, or *not change*?

---

## Why this exists

Most model comparisons are vibes. You load two models, ask them a few questions, and form an impression. That impression is unfalsifiable and unrepeatable.

VisionDiff answers a narrower, answerable question. Given a fixed dataset with ground truth, fixed decoding parameters, and byte-identical inputs, **which samples did the Candidate get right that the Baseline got wrong — and which did it break?**

That framing turns "is this model better" into a regression test.

---

## What makes it trustworthy

Benchmarks are easy to write and easy to get wrong. These are the decisions that matter:

**Sequential execution, always.** Only one model is ever resident in memory. Two models sharing a GPU contend for VRAM, force partial CPU offload, and turn every latency measurement into a statement about scheduling rather than about the models. A process-wide lock and an explicit unload between runs enforce this.

**Byte-identical inputs.** Images are normalised once by ffmpeg and cached by content hash, so both models receive exactly the same bytes. Temperature is 0, the seed is fixed, and the prompt template is versioned.

**A discarded warm-up sample.** First-token latency on a freshly loaded model is not representative. The first sample of every run is thrown away so it cannot contaminate the timing averages.

**Statistical honesty.** Verdicts come from a bootstrap confidence interval on the score delta, not a raw mean. On a 120-sample dataset a two-point difference is noise, and VisionDiff says so — `NO CHANGE (95% CI [-0.03, +0.05])` — rather than crowning a winner.

**Ground truth that cannot drift.** Every dataset carries a SHA-256 over its manifest and every sample, image hashes included. It is verified on load and mixed into every run fingerprint, so editing an answer in place invalidates cached runs instead of quietly making two runs incomparable.

**No opinions in the catalog.** The model registry carries facts only — parameters, download size, publisher, release year, licence. No tiers, rankings or quality labels. Which model is better on a given dataset is the question this tool exists to answer, so asserting it in a config file would both prejudge the result and go stale as models improve.

**Vision only.** Accepting images is the entry criterion for the registry, so everything offered for download is eligible for a comparison. The installed list filters to vision by default, since a machine may hold models downloaded for unrelated work.

---

## Status

| Milestone | Scope | State |
|---|---|---|
| **M0** | Foundation, glossary, schema, LM Studio client | ✅ done |
| **M1** | Model catalog, hardware probe, Fit Estimator, download, guarded delete | ✅ done |
| **M2** | Datasets: registry, loader, generators, gallery, custom import | ✅ done |
| **M3** | Run orchestrator, SSE console, scorers | planned |
| **M4** | Comparison, Verdict, Regression Matrix | planned |
| **M5** | Report export, simulated cloud upload | planned |
| **M6** | Polish, CI, documentation | planned |

Full design in [`docs/PLAN.md`](docs/PLAN.md). Working rules for contributors — including AI assistants — in [`CLAUDE.md`](CLAUDE.md).

### What works today

- **Model catalog** — every vision-capable model LM Studio has on disk, plus a curated list of vision models available to download. Embedding models are excluded; text-only models are hidden behind a filter that defaults to on.
- **Live hardware strip** — GPU VRAM, RAM and disk, each as `used / total (percent)` with free alongside, refreshed every four seconds.
- **Fit Estimate** — a per-model verdict of whether it will fit this machine: fits, tight, CPU offload, or too big.
- **Download** — one click, locks while in progress, and flips to "on disk" when the model appears.
- **Guarded delete** — shows the exact path and size first, and refuses models bundled with LM Studio.
- **Dataset gallery** — four generated datasets, 460 samples. The sample browser shows every image next to its ground truth, in a grid whose columns and rows you set; clicking a sample opens it full size with arrow-key navigation, because checking an answer key means reading the small print on a rendered invoice.
- **Custom import** — point at a directory of your own; every bad row is reported with its line number before anything is written.
- **URL-backed navigation** — the page, tab, dataset, filter, results page and open sample all live in the address bar (`#/datasets/ocr-mini?difficulty=hard&page=2&sample=ocr-0044`), so a refresh returns you to the same screen, the back button closes what it opened, and a single sample is linkable. Layout preferences deliberately stay out of it: a link should carry where you are, not impose how you like it arranged.

Comparisons themselves arrive in M3–M4.

---

## Datasets

Four datasets ship, 460 samples in total, and all four are **generated in-repo from a fixed seed** rather than bundled as data.

| Dataset | Task type | Samples | What it asks |
|---|---|---|---|
| `ocr-mini` | `ocr_text` | 120 | Transcribe a plate, label, price tag or sign |
| `count-mini` | `counting` | 120 | Count one shape-and-colour among distractors |
| `chart-read-mini` | `chart_qa` | 120 | Read a bar chart: lookup, argmax, difference, threshold |
| `invoice-extract-mini` | `json_extract` | 100 | Pull five fields out of a rendered invoice as JSON |

Generating rather than redistributing a subset of DocVQA or ChartQA is a deliberate choice:

- **Ground truth is exact by construction.** The value is decided before the image is drawn, so there is no annotation noise to argue about when a model is marked wrong.
- **Nothing is redistributed.** No licence to honour, no attribution to get wrong — the generator is MIT and so is its output.
- **Reproducible anywhere.** Generation depends only on the seed and the font bundled with Pillow, never a system font and never a locale-dependent date format, so the same Python and Pillow versions produce the same content hash on any machine.

The honest trade-off: synthetic documents are cleaner than photographed ones, so absolute scores here run higher than on a real-world benchmark. VisionDiff measures the *difference* between two models on identical inputs, and that is what these datasets are built to expose. Each one also mixes three difficulty bands — grain, rotation, uneven exposure, missing axis labels, more distractors — so a comparison can be broken down by how hard the sample was.

`setup.bat` generates them. Directly:

```bash
cd backend && uv run python -m app.scripts.generate_datasets
```

**Importing your own** takes a directory holding `images/` and `ground_truth.jsonl`, one JSON object per line. Ground truth is validated against its task type — a `counting` answer must be an integer, a `json_extract` answer must be an object — and every invalid row is reported with its line number *before* anything is written. Images are copied in, so an imported dataset cannot change underneath a run recorded against it. Details in [`data/datasets/README.md`](data/datasets/README.md).

---

## Requirements

| | | |
|---|---|---|
| **LM Studio** | required | The inference engine. Run `lms bootstrap` after installing. |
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
| **Fingerprint** | SHA-256 run identity used for caching. |
| **Fit Estimate** | Hardware feasibility: `GREEN` / `AMBER` / `RED`. |

---

## Architecture

```
frontend/          React 19 · TypeScript · Vite · Tailwind v4 · TanStack Query
backend/app/
  core/            settings, structured logging, typed errors, THE GLOSSARY
  db/              SQLAlchemy 2.0 async models (SQLite, or Postgres via env var)
  lmstudio/        REST v1 client, v0 + CLI fallback ladder, safe deletion
  hardware/        NVML probe, Fit Estimator
  datasets/        schema, content-hashed registry, loader, ffmpeg media, importer
  datasets/builtin/ deterministic generators for the four bundled Datasets
  runs/            sequential orchestrator (one model resident, ever)
  api/v1/          FastAPI routes
```

The LM Studio integration walks a **fallback ladder**: REST v1 → REST v0 → the `lms` CLI. Every model record carries the surface that produced it, so a degraded catalog is visible in the UI rather than silent.

Vision capability comes from `capabilities.vision` on `GET /api/v1/models`. Only vision-capable models are eligible for a Comparison, and that filter is enforced in the backend so no UI path can bypass it. Registry entries must declare `vision: true` for themselves; the loader discards any that do not, because a family-level capability claim does not reliably hold per size.

The `lms` CLI is invoked through `subprocess.run` in a worker thread, not `asyncio.create_subprocess_exec` — on Windows, uvicorn installs a `SelectorEventLoop`, which has no subprocess support at all.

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

The test suite runs without LM Studio, without a GPU and without network access. The LM Studio fixtures are verbatim captures from a live instance, so a breaking API change fails the build loudly instead of quietly deciding nothing supports vision. The subprocess layer is exercised for real — using the Python interpreter rather than `lms` — because mocking above it once let a completely broken implementation pass the entire suite.

Dataset tests write real directories and real images to a temporary path, then tamper with them: the point of that layer is noticing that what is on disk is not what the manifest says, and a mocked filesystem cannot be tampered with. Where ffmpeg is installed, image normalisation is invoked for real and skipped otherwise — a mocked ffmpeg would have asserted that a command we believed in was correct, and the first real invocation failed because the staging filename gave it no extension to choose a muxer from.

---

## A note on deletion

Deleting a model removes real files, and it is the only destructive operation in the app. It is guarded four ways:

1. The path comes from LM Studio, never from user input.
2. It must resolve **strictly inside** a known LM Studio models directory.
3. Containment is re-checked immediately before removal, not trusted from the caller.
4. The API requires `?confirm=true`, and the UI shows the exact path and byte count first.

A model reported as a bare file directly in a models root has that root as its parent — resolving "its repo" naively would target `~/.lmstudio/models` itself. That case is pinned by a test.

---

## License

MIT — including the bundled datasets, which are generated in-repo rather than redistributed. Every dataset's licence is recorded in its manifest and shown in the UI, so an imported one carries its own terms.
