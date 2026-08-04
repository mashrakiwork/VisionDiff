"""The Datasets VisionDiff generates for itself.

Every bundled Dataset is synthetic and generated in-repo. That is a deliberate
choice over shipping subsets of DocVQA, ChartQA or RealWorldQA:

* **Ground Truth is exact by construction.** The value was decided before the
  image was drawn, so there is no annotation noise to argue about when a Model
  gets it "wrong".
* **No licensing friction.** Nothing is redistributed. The generator is MIT, and
  so is everything it produces.
* **Reproducible.** Generation depends only on a fixed seed and the font bundled
  with Pillow — never on system fonts, and never on a locale-dependent format —
  so the same Python and Pillow versions produce the same content hash on any
  machine, and two people's Comparisons are directly comparable.

The trade-off is honest and worth stating: synthetic documents are cleaner than
photographed ones, so absolute scores here are higher than they would be on a
real-world benchmark. VisionDiff measures the *difference* between two Models on
identical inputs, and that difference is what these Datasets are built to expose.
"""

from __future__ import annotations

from app.datasets.builtin import chart_read_mini, count_mini, invoice_extract_mini, ocr_mini
from app.datasets.builtin.spec import DatasetSpec

#: Every built-in Dataset, in the order the generator writes them.
SPECS: tuple[DatasetSpec, ...] = (
    ocr_mini.SPEC,
    count_mini.SPEC,
    chart_read_mini.SPEC,
    invoice_extract_mini.SPEC,
)

SPECS_BY_SLUG: dict[str, DatasetSpec] = {spec.slug: spec for spec in SPECS}

__all__ = ["SPECS", "SPECS_BY_SLUG", "DatasetSpec"]
