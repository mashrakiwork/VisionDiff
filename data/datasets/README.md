# Datasets

This directory is where Datasets live. It is empty in a fresh clone — the bundled
ones are **generated**, not committed.

```bash
cd backend && uv run python -m app.scripts.generate_datasets
```

`setup.bat` runs this for you. It is idempotent: a Dataset already on disk from
the same generator configuration, still matching its own content hash, is left
alone. Pass `--force` after editing a generator, because the signature covers the
declared configuration (seed, sample count, version) and not the drawing code.

## Why generated rather than committed

The images are a deterministic function of a seed. Checking in four hundred PNGs
would put a cache in version control: every clone pays for it, the diffs are
unreadable, and they would have to be regenerated whenever a generator changed
anyway. The generator is the artifact worth reviewing; the pixels are its output.

## Why synthetic rather than a subset of DocVQA or ChartQA

- **Ground Truth is exact by construction.** The value is decided before the image
  is drawn, so there is no annotation noise to argue about when a Model is marked
  wrong.
- **Nothing is redistributed.** No licence to honour, no attribution to get wrong.
  The generator is MIT and so is everything it produces.
- **Reproducible.** Generation depends only on the seed and the font bundled with
  Pillow — never a system font, never a locale-dependent date format — so the same
  Python and Pillow versions produce the same content hash anywhere.

The honest trade-off: synthetic documents are cleaner than photographed ones, so
absolute scores here run higher than on a real-world benchmark. VisionDiff
measures the *difference* between two Models on identical inputs, and that is what
these Datasets are built to expose.

## What a Dataset directory looks like

```
ocr-mini/
  manifest.yaml     identity, version, licence, content hash
  samples.jsonl     one Sample per line, in evaluation order
  images/           every image a Sample refers to
```

`manifest.yaml` carries a SHA-256 over its own identity fields and every Sample
record, image hashes included. It is checked on every load, and it is part of
every Run Fingerprint — so editing Ground Truth in place invalidates cached Runs
instead of quietly making two Runs incomparable.

## Importing your own

Use the **Import** button on the Datasets screen, or `POST /api/v1/datasets/import`.
Point it at a directory containing:

```
my-benchmark/
  ground_truth.jsonl
  images/
```

Each line of `ground_truth.jsonl` is one JSON object:

```json
{"id": "s-001", "task_type": "ocr_text", "prompt": "Transcribe the text.", "image": "images/s-001.png", "ground_truth": "KJ-4821-Z"}
```

`id`/`sample_id`, `image`/`images` and `ground_truth`/`answer` are all accepted.
Ground Truth is validated against its Task Type — a `counting` answer must be an
integer, a `json_extract` answer must be an object — and every bad row is reported
with its line number before anything is written. Images are copied in, so an
imported Dataset cannot change underneath a Run that was recorded against it.
