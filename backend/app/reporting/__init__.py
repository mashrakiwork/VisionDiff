"""Exporting a Comparison as a file that outlives this machine.

A Verdict that only exists inside a running server is not evidence anyone can
act on. This package turns a finished Comparison into three artefacts, all built
from the same assembled :class:`~app.reporting.document.ReportDocument`:

* **HTML** — one self-contained file, no network calls, opens anywhere, forever.
* **JSON** — the same document, machine-readable, for a pipeline or a diff.
* **CSV** — one row per Sample, for a pivot table.

Nothing here recomputes a measurement. Every number comes from a stored row, so
the file states what was recorded rather than what a second evaluation happens to
produce today.
"""

from __future__ import annotations

from app.reporting.builder import build_report
from app.reporting.csv_export import render_csv
from app.reporting.document import ReportDocument
from app.reporting.html import render_html

__all__ = ["ReportDocument", "build_report", "render_csv", "render_html"]
