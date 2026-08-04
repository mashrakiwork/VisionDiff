"""Generate the bundled Datasets.

Run as ``uv run python -m app.scripts.generate_datasets``.

Idempotent: a Dataset already on disk from the same generator configuration, and
still matching its own content hash, is left alone. Pass ``--force`` after
editing a generator — the signature covers the declared configuration (seed,
sample count, version), not the drawing code, so a changed rendering routine is
not detected automatically.
"""

from __future__ import annotations

import argparse

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.datasets.builtin.writer import write_all

log = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the bundled VisionDiff datasets.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate even when a dataset is already present and verifies.",
    )
    args = parser.parse_args()

    configure_logging("INFO")
    settings = get_settings()
    settings.ensure_directories()

    results = write_all(force=args.force)

    print(f"Datasets in {settings.datasets_dir}\n")
    for result in results:
        state = "up to date" if result.skipped else "generated"
        print(
            f"  {result.slug:<24} {result.sample_count:>4} samples  "
            f"{state:<11} {result.content_hash[:12]}"
        )

    total = sum(r.sample_count for r in results)
    print(f"\n{len(results)} datasets, {total} samples.")


if __name__ == "__main__":
    main()
