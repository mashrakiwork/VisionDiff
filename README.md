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

**Sequential execution, always.** Only one model is ever resident in memory. Two models sharing a GPU contend for VRAM, force partial CPU offload, and turn every latency measurement into a statement about scheduling rather than about the models. A process-wide lock and an explicit unload between runs enforce this. Unloading is per *instance*: LM Studio will happily load the same model several times over, naming the copies `key`, `key:2`, `key:3`, and freeing only the first leaves the rest holding VRAM.

**Byte-identical inputs.** Images are normalised once by ffmpeg and cached by content hash, so both models receive exactly the same bytes. The decode parameters are fixed, the seed is fixed, and the prompt template is versioned.

**Identical settings do not guarantee an identical answer, and this is stated rather than assumed.** Measured on Gemma 4 26B A4B: the same request — same image, same prompt, `temperature: 0`, `seed: 1234` — sent twice in a row produced no answer at all the first time, looping until it exhausted a 4096-token budget, and the correct answer in 846 tokens the second. Nothing about the request changed. llama.cpp's slot and batch state shifts the floating-point arithmetic enough to change which token wins the argmax, and on a reasoning model that is the difference between a chain that converges and one that does not.

So temperature 0 buys *greedy* decoding, not determinism, and a fingerprint identifies the conditions of an experiment rather than promising a repeat of its result. Two consequences are load-bearing: the bootstrap confidence interval on the score delta is not statistical decoration but the only defensible way to read a small difference, and re-running a model against itself to measure its own run-to-run variance is worth doing before trusting any verdict. Both are why the fingerprint permits re-runs at a higher `run_seq` instead of treating a cached result as final.

**A discarded warm-up sample.** First-token latency on a freshly loaded model is not representative. The first sample of every run is thrown away so it cannot contaminate the timing averages.

**Statistical honesty.** Verdicts come from a bootstrap confidence interval on the score delta, not a raw mean. On a 120-sample dataset a two-point difference is noise, and VisionDiff says so — `NO CHANGE (95% CI [-0.03, +0.05])` — rather than crowning a winner.

**Ground truth that cannot drift.** Every dataset carries a SHA-256 over its manifest and every sample, image hashes included. It is verified on load and mixed into every run fingerprint, so editing an answer in place invalidates cached runs instead of quietly making two runs incomparable.

**No opinions in the catalog.** The model registry carries facts only — parameters, download size, publisher, release year, licence. No tiers, rankings or quality labels. Which model is better on a given dataset is the question this tool exists to answer, so asserting it in a config file would both prejudge the result and go stale as models improve.

**Vision only, and checked per size rather than per family.** Accepting images is the entry criterion for the registry, so everything offered for download is eligible for a comparison. The installed list filters to vision by default, since a machine may hold models downloaded for unrelated work.

LM Studio's catalog is not enumerable — there is no API for it, and `lms get` is an interactive search that downloads — so an entry is verified by hand and the file records how. The key and the download size come from that model's own page at `lmstudio.ai/models/<slug>`, which states capabilities *for the family*; the vision claim itself is then taken from the publisher's model card one size at a time. That distinction is the whole reason the rule exists: Gemma 3's catalog page advertises vision as a family feature, and its 270M and 1B carry no encoder. Once a model is downloaded, `capabilities.vision` from LM Studio's own API is the last word, and the loader discards any entry that does not declare `vision: true` for itself.

---

## Status

| Milestone | Scope | State |
|---|---|---|
| **M0** | Foundation, glossary, schema, LM Studio client | ✅ done |
| **M1** | Model catalog, hardware probe, Fit Estimator, download, guarded delete | ✅ done |
| **M2** | Datasets: registry, loader, generators, gallery, custom import | ✅ done |
| **M3** | Run orchestrator, SSE console, scorers | ✅ done |
| **M4** | Comparison, Verdict, Regression Matrix | ✅ done |
| **M5** | Reports, History, simulated cloud upload, cache banner | ✅ done |
| **M6** | Polish, CI, documentation | ✅ done |

Full design in [`docs/PLAN.md`](docs/PLAN.md). Working rules for contributors — including AI assistants — in [`CLAUDE.md`](CLAUDE.md).

### What works today

- **Model catalog** — every vision-capable model LM Studio has on disk, plus a curated list of vision models available to download — sixteen entries across six families from four publishers, eleven of them under 8 GB. Breadth is the point: a catalog of one publisher's model at five sizes measures scaling, where the question this tool exists for needs two families that disagree. Embedding models are excluded; text-only models are hidden behind a filter that defaults to on.
- **Live hardware strip** — GPU VRAM, RAM and disk, each as `used / total (percent)` with free alongside, refreshed every four seconds.
- **Fit Estimate** — a per-model verdict of whether it will fit this machine: fits, tight, CPU offload, or too big.
- **Download** — one click, locks while in progress, and flips to "on disk" when the model appears.
- **Guarded delete** — shows the exact path and size first, and refuses models bundled with LM Studio.
- **Dataset gallery** — four generated datasets, 460 samples. The sample browser shows every image next to its ground truth, in a grid whose columns and rows you set; clicking a sample opens it full size with arrow-key navigation, because checking an answer key means reading the small print on a rendered invoice.
- **Custom import** — point at a directory of your own; every bad row is reported with its line number before anything is written. An import can be **edited or deleted forever** afterwards; the four bundled datasets are labelled `Default` and can be neither. Both restrictions are properties of the data rather than missing features, and the card says which applies. See *Editing an import* below.
- **URL-backed navigation** — the page, tab, dataset, filter, results page and open sample all live in the address bar (`#/datasets/ocr-mini?difficulty=hard&page=2&sample=ocr-0044`), so a refresh returns you to the same screen, the back button closes what it opened, and a single sample is linkable. Layout preferences deliberately stay out of it: a link should carry where you are, not impose how you like it arranged.
- **Runs** — pick a vision Model and a Dataset, press Run, and watch it work. The console streams over SSE: a phase stepper, a live pass/fail tally, and one line per Sample with the Model's actual answer and its latency. Cancelling stops at the next Sample and always unloads.
- **Run conditions** — temperature, seed, token budget, context, the whole sampler and the reasoning effort, all set per run, all fingerprinted, all shown in the report's provenance. See *Architecture* below for why every one of them is sent explicitly and why the repetition penalty defaults on.
- **Scorecard and sample explorer** — mean Score with its denominator, latency, time to first token, decode rate, and breakdowns by Task Type and by difficulty band. A run where the model was cut off before answering says so at the top, because that score is not a measurement.
- **Real deletion** — a run can be deleted from the list or its own page, and it is a real `DELETE`: the row goes, its Predictions cascade with it, and so does every Comparison built on it — a Comparison with one side missing cannot show its samples or export a report. Each of those Comparisons' *other* run is kept. Nothing is hidden behind a flag. The Dataset it measured is left alone, and a run still executing must be cancelled first. Comparisons delete the same way, individually or with a "clear all" — and clearing Comparisons has nothing to take with it, because nothing depends on a Comparison and nothing it removes is a measurement. Below it, every Sample in evaluation order — filterable to passes or failures — each expanding to show the image, the Ground Truth, the raw output and *what the Scorer parsed out of it*, because the first question about a wrong answer is always whether the Model was wrong or the parser was.
- **Comparisons** — pick a Baseline and a Candidate and they run back to back over the same Dataset, on a card neither has to share. Either side can instead be a Run you already have, in which case it is not re-measured; with both reused, no GPU is touched and the Verdict is immediate. Runs are picked by a short id shown on every Run row and carried into the Report, because four re-runs of one Model over one Dataset in an afternoon are otherwise identical in a dropdown. The result is a **Verdict** with a confidence interval, a **Regression Matrix** whose cells are clickable filters, both scorecards side by side with the difference in its own column, and every Sample with both answers against the same Ground Truth. Choosing the same Model on both sides is allowed and explained rather than blocked: it is the only way to measure a Model's own run-to-run variance, and a Verdict resting on a delta smaller than that is not a finding.

- **History** — every Comparison and every Run in one timeline, newest first, searchable by model, dataset, verdict or a Run's short id, and filterable to either kind. It is the *only* screen that browses: the Runs and Compare pages keep a five-row tail and hand off to it, because two lists over the same rows is how they end up disagreeing about what exists. Opening something from here returns to here — with the filter and the search still applied — rather than dumping you on the tab that owns it. The filter, the search and the page all live in the address bar, so a filtered archive is linkable. A row opens what it is about — Compare for a Comparison, Runs for a Run — and a finished Comparison additionally carries **Open report** at its end, going straight to the self-contained file that is what the archive is most often opened to fetch. Every row also deletes, exactly as it does on the list it came from and with the same inline confirmation naming what it costs: this is the only screen that browses everything, so it is where you find the thing you want gone, and sending you to another tab to remove what you are already looking at is worse than the accident that withholding the control was meant to prevent. The safeguard is the confirmation, not the absence of the button.
- **Cached results, offered before the GPU is spent** — the Fingerprint of the Comparison you are setting up is computed live as you pick options, and if that exact experiment has already been run, a banner says so with its Verdict and a link to it. It offers rather than refuses: re-running the same pair is the only way to measure a Model's own run-to-run variance, so the re-run is a first-class choice that takes the next `run_seq` and overwrites nothing.
- **Export** — a finished Comparison leaves the app three ways. **HTML** is one self-contained file: inlined styles, embedded thumbnails, no network call of any kind, and print-to-PDF from the browser. **JSON** is the whole document as structured data, raw outputs in full. **CSV** is one row per Sample with both answers side by side, for the pivot table that answers *"what did it break, and what did it say instead"*. All three are rendered from the same assembled document, so they cannot disagree.

The pieces that make a Verdict honest are described under *Statistics* below.

---

## Scoring

One Scorer per Task Type, resolved in `backend/app/scoring/registry.py`. Each is
deterministic and offline: the same output and Ground Truth produce the same
Score on any machine, which is what lets a cached Comparison be trusted.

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

Three decisions here are worth stating plainly, because they are judgement calls
rather than standards:

**Parsing is strict, and that is a fairness mechanism.** Something has to turn
*"There are 4 red circles."* into `4`. A parser that grew a special case for every
phrasing would end up advantaging whichever Models use the phrasings we happened
to think of, so the rules are narrow, fixed, versioned into the Fingerprint, and
applied identically to Baseline and Candidate. Formatting is stripped — code
fences, wrapping quotes, a leading `Answer:` — but prose is not: a Model told to
"reply with the text only" that replied with a sentence answered the question less
well, and that is a real difference rather than a parsing problem. Where a
heuristic would have to guess, the Scorer records a parse failure instead, which
is visible in the Report; a wrong guess would not be.

**Continuous Scores, thresholded outcomes.** The Score feeds the confidence
interval, where partial credit carries information. Pass/fail is a projection over
it, because a Transition needs a crisp notion of "right". `json_extract` passes
only at every field correct — a four-of-five extraction still needs a human to
find the fifth, so it is not a usable record — while its continuous Score still
records the difference between four-of-five and none.

**There is no judge model, and two metrics are weaker for it.** `docs/PLAN.md`
describes an optional LLM judge for `vqa_open` and `caption`. It is not built: a
third Model whose behaviour drifts would undercut the claim that a Verdict is
reproducible from stored data alone. Both Task Types fall back to deterministic
overlap metrics, neither has a bundled Dataset, and the caption metric is named
`ngram_f1` rather than "CIDEr-lite" because true CIDEr weights n-grams by corpus
inverse document frequency, which a per-Sample Scorer cannot see. Calling it CIDEr
would imply a comparability with published numbers that it does not have.

---

## Statistics

A Comparison produces two mean Scores and a gap between them. **The gap on its
own is not a finding**, and everything here exists to stop it being reported as
one.

**The Verdict comes from an interval, never from the point estimate.**
`IMPROVEMENT` means the whole 95% confidence interval sits above zero;
`REGRESSION`, entirely below; anything straddling zero is `NO CHANGE`, and a
Candidate two points ahead with an interval of `[-0.03, +0.05]` is a `NO CHANGE`.
That case is common rather than exotic — on 120 Samples a two-point gap is inside
the noise, and a benchmark that crowns a winner there will name a different one
next week from the same two Models.

**The bootstrap is paired, because both Runs answer the same Samples.** The
quantity resampled is the per-Sample difference `candidate − baseline`, so a
Sample both Models get right contributes zero and therefore no uncertainty, where
treating the two means as independent would carry that Sample's difficulty twice.
Continuous Scores feed it rather than pass/fail, so a partial-credit move that
changes no Transition still reaches the interval.

**The resample is seeded from a fixed constant**, so re-deriving a Report from the
same stored Predictions gives identical bounds on any machine. An interval that
moved in the third decimal on each recomputation would undermine exactly the
precision it is quoted at. What it does *not* cover is a Model's run-to-run
variance on a fixed Sample; that is real, and it is measured by running a Model
against itself, which the Compare screen permits and explains.

**The Regression Matrix carries its own test.** The confidence interval asks how
far the mean *Score* could have moved; whether the split between what the
Candidate `fixed` and what it `broke` leans one way more than a coin would is a
different question, answered by a two-sided **exact McNemar** over the discordant
pairs. Exact rather than the usual chi-square approximation, because a
120-Sample Dataset routinely produces three or four disagreements and the
approximation is simply wrong there. Samples both Models handled the same way are
excluded, however many there are — they carry no information about which is
better.

**Every side that has to run is executed under one lock, back to back.** The GPU
is held across both rather than released between them, so nothing can change the
machine in between. If the Baseline does not finish, no Candidate is loaded and
no Verdict is computed — a Verdict over a partial Run would be a confident claim
about a Dataset that was never finished.

**A side can instead be a Run that already finished.** A Run *is* the
measurement; it cost minutes of GPU time, and re-taking it to answer a question
already on disk is waste. Either side, or both, can be selected from earlier
work, and when both are, no GPU is taken at all and the Verdict lands in
milliseconds. What that gives up is *adjacency* — two Runs recorded weeks apart
saw whatever the machine was doing then, and outputs are not deterministic at
temperature 0 even under an identical Fingerprint. So the Report states which
sides were reused instead of the tool pretending the question does not arise.
Pairing is refused where it would be meaningless: an unfinished Run, two Runs
over different Datasets, or one Run against itself.

**Conditions are shared by default and may be set per side.** Holding everything
but the Model constant is the cleanest comparison, and it is what happens unless
you say otherwise. But forcing the conditions equal is not automatically the
fairer test: a reasoning Model held to a terse Model's token budget is cut off
before it answers and scores zero, which measures the budget rather than the
Model. Both directions are a kind of unfairness, so VisionDiff records what each
side actually got and names the differing parameters on the Verdict rather than
choosing for you.

**Deletion runs one way: conclusions are disposable, evidence is not.** A Run is
a measurement that cost GPU time; a Comparison is a statement *about* two of
them, cheap to recompute and worth nothing without both.

So deleting a Comparison **keeps both Runs** — they may already be serving other
Comparisons — while deleting a Run **takes every Comparison built on it** and
keeps each one's other side. That direction is the whole rule. A Comparison
missing a side cannot show its Sample Explorer, re-derive its interval or export
a Report, which is everything anyone opens one for; keeping just the Verdict, as
this used to, left rows that looked like findings and behaved like stubs. The
confirmation says how many will go before anything happens, and "clear all runs"
follows the same rule rather than holding back the Runs a Comparison uses.

---

## Reports

A Verdict that only exists inside a running server is not something anyone can
act on. A finished Comparison exports as **HTML**, **JSON** and **CSV**, all
three rendered from one assembled document — a fix to one is a fix to all three,
and a reader checking the HTML against the CSV is looking at the same numbers
rather than at two independent assemblies of them.

**The HTML file reaches nothing over the network.** No stylesheet, no font, no
script, no image: the CSS and the twenty lines of JavaScript are inline, and
every Sample picture is a `data:` URI. Evidence that stops rendering when a CDN
is retired or a laptop is offline is not evidence, so the file has to show the
same thing opened from a USB stick in five years as it does today.

**PDF is a button, not a bundled engine.** *Save as PDF* sits in the report's
own masthead and prints it; a second rendering path would be a second place for
the numbers to disagree. `@page { margin: 0 }` suppresses the browser's own
header and footer, so no page is stamped with a `localhost` URL and the timestamp
of whenever it happened to be printed. Chrome and Edge honour that; Firefox and
Safari keep headers behind a print-dialog setting no stylesheet can reach.

**A Sample card may split across a page; the parts inside it may not.** This is
the decision that governs how much paper a Report costs, and it was measured
rather than guessed. Keeping every card whole fitted one 690-pixel
`invoice-extract-mini` card onto each 1017-pixel page and left a third of the
document blank. Letting a card break — between its image, its header and its two
answer blocks, never mid-sentence — plus a smaller print thumbnail that lets the
two answers sit side by side instead of stacking:

| Dataset | Pages before | Pages after | Blank space before | after |
|---|---|---|---|---|
| `invoice-extract-mini` | 103 | **53** | 32.9% | **0.9%** |
| `count-mini` | 33 | **24** | 15.3% | **2.9%** |
| `ocr-mini` | 33 | **23** | 15.2% | **2.4%** |
| `chart-read-mini` | 33 | **22** | 15.3% | **3.1%** |

An occasional card spanning a page boundary is a far smaller cost than a third of
a 100-page appendix being empty. The short panels — Verdict, Matrix, scorecards —
are still kept whole, because those *are* the figures someone reads as a unit.

**Images are thumbnails, and the budget is spent on the Samples that carry the
finding.** 320 px on the longest edge, re-encoded as WebP, so a 120-Sample
Comparison lands around half a megabyte rather than forty. Where the budget does
run out, the Samples embedded first are the ones the two Models *disagreed* on —
what the Candidate `fixed` and what it `broke` — and the Report says how many
thumbnails are missing rather than showing gaps.

**The Dataset is checked before a single pixel is embedded.** If the directory on
disk no longer hashes to what the Comparison recorded, its images are not the
images that were measured. Illustrating a Verdict with the wrong pictures would
be worse than showing none, so that case drops every thumbnail and states why.

**Exporting a Comparison that did not finish is refused.** A Report leads with a
Verdict, and a cancelled Comparison has none — its Baseline may have answered
sixty Samples of a hundred and twenty. A file headed `NO CHANGE` over that would
be a confident claim about a measurement nobody took.

Everything that qualifies the Verdict is printed *above* the evidence rather than
below it: a reused side, differing conditions, Samples cut off at the token
budget, Samples only one side answered, a Run since deleted. A caveat placed
after the reader has already drawn a conclusion is decoration.

```
GET /api/v1/comparisons/{id}/report.html   # self-contained, ?download=true to save
GET /api/v1/comparisons/{id}/report.json   # the whole document, schema-versioned
GET /api/v1/comparisons/{id}/report.csv    # one row per sample, both sides
```

None of them writes anything. A download is not a durable artefact and does not
deserve a database row.

### Publishing

**Upload to cloud** is simulated, labelled `SIMULATED` in the UI, and returns
`simulated: true` on every response. It writes to `artifacts/cloud/` because
VisionDiff has no cloud account — but the *shape* is real, and each field is
computed the way S3 computes it rather than made up:

| | |
|---|---|
| **Key** | `visiondiff-reports/{comparison_id}/v{n}/report.html`. The version is in the path, so an object is immutable at its address and a prefix listing reads as a history. Deliberately *not* S3 bucket versioning, which keeps one key and returns an opaque `VersionId` — the two behave differently under deletion, so the distinction is stated rather than blurred. |
| **ETag** | The MD5 of the body, in quotes, which is exactly what S3 returns for a single-part upload — so a client really could verify a download against it. A test asserts it against the bytes the presigned URL serves. |
| **URL** | Signed over a real HMAC of the key and an expiry, and it genuinely stops working after fifteen minutes. Editing the key or extending the deadline invalidates it. It is **not** a security boundary — this app is local and unauthenticated — but expiry is the property that matters when a link is pasted somewhere and read a week later. |

Each upload takes the next version rather than overwriting, so a link already
shared keeps pointing at the bytes it pointed at. The whole storage surface is
one method on a `Protocol`, which is what makes swapping in `boto3` an adapter
rather than a redesign.

**No fake progress bar and no simulated latency**, which is a deliberate
departure from the original plan. The work is a render plus a local write, and
both finish when they finish; a percentage nobody measured would be theatre in a
tool whose entire argument is that it does not manufacture numbers. The button
says what it is doing instead.

The **History** page is the archive those exports are fetched from — one
timeline of every Comparison and Run rather than two lists, because a Comparison
and the two Runs it created happened seconds apart and splitting them makes the
reader rebuild that ordering across two scrollbars. The union is paged in SQL,
not merged client-side: fetching fifty of each and interleaving them in the
browser gives a page 2 that silently skips rows, since the two lists interleave
differently at every offset.

```
GET /api/v1/history?kind=comparison&q=gemma&offset=40&limit=40
```

Searching for a model name finds Comparisons too, by joining both of their sides
— a Comparison carries no Model name of its own. The joins are outer, so a
Comparison whose Run has since been deleted stays in the archive: its Verdict is
still true of the measurements that were taken.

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

**`ocr-mini` was widened to 2.0.0, because 1.0.0 could not do its job.** Qwen3-VL-2B scored 1.000 on it — 120 of 120, every hard-band sample included — so it could not tell any two modern models apart, which is the one thing a comparison dataset has to do. Its strings were short single lines, cleanly rendered, and the difficulty bands did not bite.

2.0.0 adds two kinds the old set had none of: **three-line delivery labels** and **two-line batch stamps** carrying a sixteen-character unbroken run of confusable alphanumerics. Both render small and dense, because reading eight large characters and reading three cramped lines are different tasks and only the first was being asked. Grain, rotation, blur and uneven exposure are all heavier at every band. A third of the samples are now multi-line, and ground truth runs to 42 characters where it used to stop at 13.

The version moved rather than the content changing underneath the slug: runs recorded against 1.0.0 measured a different dataset and keep saying so, and the gallery shows one card per dataset at the version on disk. Re-run anything you want to compare against the new set — a 1.0.0 score and a 2.0.0 score are not comparable, which is exactly what the content hash is for.

On `count-mini`, Gemma 4 26B A4B at `reasoning_effort: none` scores **0.533** against Qwen3-VL-2B's 0.250, and the difficulty bands bite the way they were built to — 0.65 easy, 0.55 medium, 0.40 hard. It answers in two tokens a sample and finishes the whole 120-sample dataset in 81 seconds. With reasoning left on, the same model spends hundreds to thousands of tokens per sample thinking, which is a real and enormous cost difference on the same hardware and the same images. Whether the thinking buys accuracy is per-sample and genuinely mixed, which is why it is a setting rather than a default.

`setup.bat` generates them. Directly:

```bash
cd backend && uv run python -m app.scripts.generate_datasets
```

**Importing your own** takes a directory holding `images/` and `ground_truth.jsonl`, one JSON object per line. Ground truth is validated against its task type — a `counting` answer must be an integer, a `json_extract` answer must be an object — and every invalid row is reported with its line number *before* anything is written. Images are copied in, so an imported dataset cannot change underneath a run recorded against it. Details in [`data/datasets/README.md`](data/datasets/README.md).

**Browse** opens a folder picker rather than leaving you to type a path, and it is served by the backend rather than by the browser — deliberately, because the browser cannot do it. Both `<input type="file" webkitdirectory>` and the File System Access API hand back file handles and a bare folder name, never an absolute path, since a web page has no business learning where things live on the machine viewing it. The import API takes a path on disk, so neither can fill the field. VisionDiff already reads and deletes model files on this machine; listing folder *names* for a picker is strictly less capability than that, and the endpoint returns names only — no files, no contents, no sizes, and nothing written. CORS is pinned to the local frontend rather than opened with a wildcard, so no other site can read it.

The picker marks folders that hold `images/` and a ground-truth file, which is a hint for the eye and not a gate: any folder can be chosen, because a directory the picker refused to offer would be one nobody could get an error message about. Choosing fills the path and suggests a slug from the folder's name, never overwriting one already typed. **Check** still reads every row.

### Editing an import

An import is somebody else's data taken on trust, and it can be wrong. Two operations exist for that, and both are narrow on purpose.

**Only the description changes, never the data.** Name, description, licence and attribution are editable; ground truth, samples and images are not. Those are what a run measured, and the whole argument for a verdict is that the inputs cannot move underneath it. A dataset whose *answers* are wrong is not edited — it is deleted and re-imported from a corrected source, which is honestly a different dataset because it produces different scores. Even the editable fields are inside the content hash, so a rename genuinely changes the dataset's identity and a run cached under the old one is not reused; the dialog says so rather than letting that be discovered later.

**Neither operation touches a built-in.** The bundled four are generated from a fixed seed, so they are byte-identical on every machine and a run over one is comparable with a run someone else took. Editing one in place would break that silently, and deleting one is undone by re-running the generator, so there is nothing to offer. They carry a `Default` label for exactly this reason: an absent control reads as a missing feature unless something says what it is.

**Neither is offered once anything has been measured.** A run or a comparison against a dataset carries its content hash inside their fingerprint. Changing the dataset then would leave a stored measurement describing something that no longer exists, which is the precise drift the hash was introduced to make impossible. The card says how many measurements hold the lock, and deleting those releases it.

Deletion removes real files, so it is guarded like model deletion: an explicit `confirm`, containment inside the datasets root re-checked immediately before the removal rather than trusted from the caller, and a flat refusal for anything the app did not import.

```
PATCH  /api/v1/datasets/{slug}                # name, description, licence, attribution
DELETE /api/v1/datasets/{slug}?confirm=true   # the directory and the index row
```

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

### Looking around without a GPU

A reviewer should not have to download eight gigabytes of weights to see what a Verdict looks like. **Load demo data** on the History page writes two runs and the comparison between them over `count-mini`, and the same button removes it again. It is in the app rather than only in a terminal because a script somebody has to find in a repository is a script most people never run.

The command-line equivalent, for a machine being prepared before anything is launched:

```bash
cd backend && uv run python -m app.scripts.seed_demo
```

**Only the model answers are synthetic.** They are drawn per sample from a fixed seed against the real ground truth; everything after that is the production code — the real scorers score them, the real differ pairs them, the real paired bootstrap and exact McNemar produce the interval and the verdict. So the arithmetic on screen is the arithmetic that ships. What it is arithmetic *about* is invented, and every row says so: both models are named `DEMO …`, which is what the run list, the scorecard and every exported report display, and each run's provenance carries `demo: true` so the label survives export. Remove it with `--clear`, which is keyed to the `demo/` model prefix and cannot touch a real measurement.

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

A Run walks `PREFLIGHT → LOADING → WARMING_UP → INFERRING → UNLOADING → SCORING`,
holding a process-wide lock throughout. A Comparison walks
`RUNNING_BASELINE → RUNNING_CANDIDATE → DIFFING` and takes that same lock **once,
for both Runs** — the lock is keyed by an owner id rather than by a Run id
precisely so a Comparison can be the owner. A Run is driven by an in-process task, so
one interrupted by a crash or a restart has no owner left to finish it; startup
closes any Run still in a non-terminal state, keeping the Samples it did measure
rather than deleting them. Preflight re-reads the Dataset from disk
and re-checks its content hash before any GPU time is spent. The warm-up
inference is discarded, and it uses a prompt unlike any Sample's so it cannot
prime LM Studio's prompt cache and make Sample 0 look artificially fast.
Cancellation is cooperative — LM Studio cannot abort a generation in flight, so
the current Sample finishes and the unload runs regardless.

Inference goes through the OpenAI-compatible `POST /v1/chat/completions` with a
base64 `image_url`, streamed. Streaming is what makes time to first token
measurable separately from decoding, which on a vision model is most of what
distinguishes a heavy image tower from a slow decoder. Token counts come from the
final `usage` chunk, which requires `stream_options.include_usage`; if a future
build stops sending it, throughput is reported as unknown rather than as zero.

**The run's conditions are yours to set, and they are recorded, not hidden.**
Max tokens, context length, temperature, seed, the full sampler and the reasoning
effort are chosen per run in the UI. VisionDiff compares models; it has no
business quietly deciding how much room they get to answer in. What it does
insist on is that the conditions are fixed and stated: they feed the run
Fingerprint, so a run at a different budget is a different experiment rather than
a contradictory result, and both sides of a Comparison run under identical
settings — a candidate given a bigger budget than the baseline would not be a
comparison at all.

**Every decode parameter is sent explicitly, including the ones set to do
nothing.** This began as a bug. Only `temperature` and `seed` were sent, which
left `top_k`, `top_p`, `min_p` and `repeat_penalty` at whatever the local
LM Studio defaulted to — values that are per-installation, are never reported
back, and change the answer. Two machines could compute the same Fingerprint,
decode differently, and treat the results as interchangeable, which is the exact
failure a Fingerprint exists to prevent. An omitted parameter is not a neutral
one; it is a local setting impersonating a constant.

`repeat_penalty` therefore defaults to **1.1 rather than 1.0**, and that default
is measured rather than conventional. Greedy decoding with no penalty lets a
reasoning model repeat itself until its budget is gone. On `count-0017`, Gemma 4
26B A4B at temperature 0 spent 4000 tokens cycling *"Wait, let me look at the
bottom left again"* and produced no answer at all; the identical request with a
1.1 penalty answered in 239. On `count-0002` it answered 6 without the penalty
and **7 — the correct count — with it.** A penalty is a deterministic function of
the tokens already emitted, so a greedy run stays a greedy run; it just
terminates. Set it to 1.0 to turn it off.

**Reasoning is a run condition, not a default.** Models that support it report
`capabilities.reasoning.allowed_options`, and VisionDiff exposes LM Studio's own
`reasoning_effort` ladder — `none`, `minimal`, `low`, `medium`, `high`, `xhigh`,
plus a `default` that sends nothing and lets the model decide. Most models honour
only off/on, so everything above `none` means "think first"; the model's real
granularity and its default are both recorded in the run's provenance.

The setting stays on `default` because turning it off would be a strong claim
about what a fair test of *vision* is, and the evidence cuts both ways. On
`count-0017` turning reasoning off took Gemma 4 26B A4B from no answer to the
correct one in two tokens and one second; on `count-0002` it took the same model
from the correct answer to 0. That is a real trade-off between accuracy and
cost, it differs per sample, and it is exactly the kind of thing this tool exists
to let you measure rather than something for it to decide on your behalf.

**A budget the context cannot grant is rejected, not clamped.** Generation stops
when the whole conversation fills the window, prompt and image included, so
`max_tokens` equal to `context_length` is not the budget it looks like: a run
configured with 16384 of a 16384-token context reported samples cut off at 16224,
a number nobody chose. Clamping would run the comparison under conditions the
user did not pick and then fingerprint them as though they had, so the run is
refused with the context that *would* work.

**Cost is measured, not capped away.** A reasoning model streams its working on
`reasoning_content` and its answer on `content`. Gemma 4 26B A4B spends hundreds
of tokens thinking before answering a counting question — occasionally four
thousand — while Qwen3-VL answers in two. That is a real difference between them,
so the Scorecard reports tokens per answer, reasoning tokens, seconds per sample
and score per 1000 tokens alongside accuracy. A model that matches another's
score for a tenth of the spend is better on a dimension the mean score cannot
show. Reasoning traces are captured rather than discarded, and a sample that runs
out of budget before answering is flagged `truncated` and counted separately,
because it is not a wrong answer and averaging it in as one would be dishonest.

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

**The database migrates itself at startup.** Alembic, driven from `app/db/migrate.py`, so a `git pull` never needs a migration command — a local tool that demanded one would mostly produce confused bug reports. A database from before Alembic existed is *stamped* rather than migrated, because its schema already matches the initial revision and running that revision against it would try to create tables it already has. A test compares the migrated schema against the SQLAlchemy models, so a column added without a revision fails CI rather than one user's next start:

```bash
cd backend && uv run alembic revision --autogenerate -m "what changed"
```

**CI runs the same two commands on a GPU-less runner**, plus a production build and a job that regenerates all four datasets on Linux and checks they still load and hash. That last one is what turns "generated from a fixed seed, therefore reproducible" from a claim into something checked: a system font or a locale creeping into a generator fails there.

The test suite runs without LM Studio, without a GPU and without network access. The LM Studio fixtures are verbatim captures from a live instance, so a breaking API change fails the build loudly instead of quietly deciding nothing supports vision. The subprocess layer is exercised for real — using the Python interpreter rather than `lms` — because mocking above it once let a completely broken implementation pass the entire suite.

The report tests assert two properties rather than markup: that the HTML fetches nothing, and that model output containing `</script><img onerror=…>` arrives escaped. Neither is visible by looking at the rendered page, and both are the difference between an artefact and a liability.

Dataset tests write real directories and real images to a temporary path, then tamper with them: the point of that layer is noticing that what is on disk is not what the manifest says, and a mocked filesystem cannot be tampered with. Where ffmpeg is installed, image normalisation is invoked for real and skipped otherwise — a mocked ffmpeg would have asserted that a command we believed in was correct, and the first real invocation failed because the staging filename gave it no extension to choose a muxer from.

---

## A note on deletion

Deleting a model removes real files, and it is the only operation in the app that touches the disk rather than the database. It is guarded four ways:

1. The path comes from LM Studio, never from user input.
2. It must resolve **strictly inside** a known LM Studio models directory.
3. Containment is re-checked immediately before removal, not trusted from the caller.
4. The API requires `?confirm=true`, and the UI shows the exact path and byte count first.

A model reported as a bare file directly in a models root has that root as its parent — resolving "its repo" naively would target `~/.lmstudio/models` itself. That case is pinned by a test.

Deleting an **imported dataset** is the only other operation that removes files, and it is guarded the same way — see *Editing an import*.

---

## Troubleshooting

**"LM Studio is unavailable."** The backend tries `lms server start` and retries with backoff before saying this, so it usually means LM Studio is not installed rather than not running. Install it, then run `lms bootstrap` once to put the CLI on your `PATH`. Confirm with `curl http://127.0.0.1:1234/api/v1/models`.

**The catalog says `degraded`.** The v1 REST API did not answer and the client fell back down its ladder — v0, then the `lms` CLI. Every model record carries the surface that produced it, so this is visible rather than silent. A degraded catalog reports less: v0 has no reasoning capabilities and the CLI has no context lengths.

**A model I have on disk is not offered for a run.** Only vision-capable models are eligible, enforced in the backend so no UI path can bypass it. The Models page hides text-only models behind a filter that defaults to on — turn it off and the model will be there, marked *Text only*, with the reason it cannot be compared.

**A run fails in preflight with a dataset error.** The dataset on disk no longer hashes to what the database recorded. Open the Datasets page, which re-syncs on load, and start the run again. If the directory was edited by hand, regenerate it: `cd backend && uv run python -m app.scripts.generate_datasets --force`.

**"ffmpeg is required."** Images are normalised once by ffmpeg so both models receive byte-identical bytes; without it there is no fair comparison to run. `winget install Gyan.FFmpeg`, or point `VD_FFMPEG_PATH` at a binary you already have.

**Every sample scores zero and the scorecard says samples were truncated.** The model spent its whole token budget thinking and never reached an answer. That is a real property of reasoning models, not a bug — raise `Max tokens`, or set `Reasoning effort` to `none`, and re-run. The scorecard says so at the top rather than letting the mean stand unexplained.

**A run is stuck at "loading model".** Loading a 26B model takes far longer than answering any one sample, so the console names the phase instead of showing a count. If it genuinely hangs, each sample has a ten-minute ceiling and Cancel always unloads.

**The next run is slow for no reason.** Check whether the previous run published `vram_not_released`. LM Studio's unload occasionally returns before the driver frees, and a card still holding the last model forces the next one to offload to CPU. Unload all from the Models page.

**A comparison refuses to start: "another comparison holds the runner".** Deliberate. Two models sharing a GPU contend for VRAM and turn every latency figure into a statement about scheduling. Open its console from the banner, or cancel it.

**The port is already in use.** The backend takes `:8000` and the frontend `:5173`. `stop.bat` closes both and unloads any resident model.

---

## Limitations

Stated here rather than discovered, because a benchmark that hides what it cannot do is the thing this project exists to argue against.

**Synthetic datasets are cleaner than photographs.** All four bundled datasets are generated, so absolute scores run higher here than on a real-world benchmark. VisionDiff measures the *difference* between two models on identical inputs, which is unaffected — but do not quote an `ocr-mini` score as though it were DocVQA.

**A quantisation cannot be chosen for a run.** This is LM Studio's constraint, not a missing feature, and it is worth stating precisely because the obvious comparison — the same weights at Q8_0 against Q4_K_M — is the one it blocks. Verified against the shipping build: `POST /api/v1/models/load` answers a `key@variant` with `model_not_found`, rejects a separate `variant` field, `POST /api/v1/models/download` rejects the `@` as an invalid artifact name, and `lms load key@quant` says the model does not exist. Only `lms get key@quant` accepts one. So exactly one variant per key is loadable — whichever LM Studio has selected — and only its own GUI changes which. VisionDiff therefore *records* the quantisation rather than choosing it, and **refuses a run whose loaded variant is not the one it fingerprinted**, so a selection changed mid-comparison fails loudly instead of mislabelling a measurement.

**Two task types ship without data.** `doc_vqa` and `vqa_mcq` are supported end to end by the schema, the importer and the scorer registry, but no bundled dataset exercises them. Import your own.

**There is no judge model, and two metrics are weaker for it.** `vqa_open` falls back to token F1 and `caption` to n-gram F1. A third model whose behaviour drifts would undercut the claim that a verdict is reproducible from stored data alone.

**Temperature 0 is not determinism.** Measured, not assumed: the identical request sent twice to Gemma 4 26B A4B produced no answer at all the first time and the correct one the second. A fingerprint identifies an experiment's *conditions*, never promises its result. Read the confidence interval, and measure a model's own run-to-run variance before trusting a small delta.

**Peak VRAM is whole-card, not per-model.** NVML reports the device; nothing separates LM Studio's bytes from the desktop compositor's. The scorecard shows the pre-load level alongside so the model's share can be read as a difference, and the tile is omitted entirely where there is no NVIDIA driver to ask.

**One GPU, one model, sequentially.** No multi-GPU scheduling, no concurrent runs, no tournaments across more than two models. All three are deliberate: the moment two models share a card, latency stops measuring the model.

**Cloud upload is simulated.** It writes to `artifacts/cloud/` and is labelled `SIMULATED` everywhere it appears. The key, ETag and presigned-URL expiry are computed the way S3 computes them, so a real `boto3` backend is an adapter swap — but nothing leaves this machine.

**Windows-first.** `setup.bat`, `start.bat` and `stop.bat` are Windows scripts. The backend and frontend are platform-neutral and the test suite runs on Linux in CI; the convenience scripts have no macOS or Linux equivalent.

---

## License

MIT — including the bundled datasets, which are generated in-repo rather than redistributed. Every dataset's licence is recorded in its manifest and shown in the UI, so an imported one carries its own terms.
