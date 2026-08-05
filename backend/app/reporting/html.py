"""The Comparison Report as one self-contained HTML file.

**No network calls, of any kind.** No stylesheet, no font, no script, no image is
fetched: the CSS and the twenty lines of JavaScript are inline, and every Sample
picture is a ``data:`` URI. A Report is evidence, and evidence that stops
rendering when a CDN is retired or a laptop is offline is not evidence. Opening
the file from a USB stick in five years has to show exactly what it shows today.

**Everything interpolated is escaped.** Half the text on this page is Model
output — arbitrary bytes chosen by something that was asked to describe an image
— and the other half includes user-authored Dataset names and file paths. Every
value goes through :func:`_e`, without exception, because the one that does not
is the one that closes a tag.

**The interactivity is one function.** Filtering the Sample list to what the
Candidate broke is the first thing anyone does with a regression report, so it
works offline in the file itself. It toggles a class on rows that are already in
the DOM; nothing is fetched, nothing is templated at runtime, and with
JavaScript disabled the page is the full list rather than an empty one.

**PDF is the browser's Print.** No PDF engine is bundled. A self-contained file
with print styles produces a better PDF through Ctrl-P than a second rendering
path would, and a second rendering path is a second place for the numbers to
disagree.
"""

from __future__ import annotations

from collections.abc import Callable
from html import escape
from typing import NamedTuple

from app.core.config import Settings, get_settings
from app.reporting.document import (
    ReportAnswer,
    ReportDocument,
    ReportSample,
    ReportSide,
    render_value,
)
from app.reporting.images import ThumbnailSet, build_thumbnails

#: Longest raw Model output rendered inline before it is clipped. A reasoning
#: Model can emit four thousand tokens on one Sample, and a hundred and twenty of
#: those would make the file unreadable as well as enormous. The JSON export
#: carries the whole thing, and the clip says so.
MAX_OUTPUT_CHARS = 1200

_VERDICT_TONE = {
    "improvement": "improve",
    "regression": "regress",
    "no_change": "neutral",
}

#: What the word means, in the same terms the app uses. Reproduced rather than
#: generalised into one sentence: a reader who has the file and not the app has
#: to be able to tell "these are alike" from "this dataset cannot tell".
_VERDICT_MEANING = {
    "improvement": (
        "The whole confidence interval sits above zero, so the candidate scored higher than the "
        "baseline by more than resampling these samples can explain."
    ),
    "regression": (
        "The whole confidence interval sits below zero, so the candidate scored lower than the "
        "baseline by more than resampling these samples can explain."
    ),
    "no_change": (
        "The confidence interval straddles zero. The point estimate may lean one way, and that is "
        "not enough: on a dataset this size a difference this small is what two equivalent models "
        "look like. It is not a claim that the models are equivalent — it says these samples do "
        "not resolve the difference."
    ),
}

#: Said instead of the above when every resample agreed, which happens only when
#: the two Models scored identically on every Sample. Calling a zero-width
#: interval "no statistically significant difference" would dress up "there was
#: no difference at all" as a finding.
_DEGENERATE_MEANING = (
    "The two models scored identically on all {n} samples, so every resample gives the same answer "
    "and the interval has no width. That is not a statistical finding about a small difference — "
    "there was no difference in score at all."
)

_TRANSITION_LABELS = {
    "both_pass": "both passed",
    "both_fail": "both failed",
    "fixed": "fixed",
    "broke": "broke",
}

_TRANSITION_TONE = {
    "both_pass": "muted",
    "both_fail": "muted",
    "fixed": "improve",
    "broke": "regress",
}


def render_html(
    document: ReportDocument,
    thumbnails: ThumbnailSet | None = None,
    settings: Settings | None = None,
) -> str:
    """Render one Report. Returns the whole file as a string."""
    settings = settings or get_settings()
    images = thumbnails if thumbnails is not None else build_thumbnails(document, settings)

    title = f"VisionDiff — {document.title()}"
    body = "\n".join(
        part
        for part in (
            _masthead(document),
            _verdict(document),
            _caveats(document, images),
            _matrix(document),
            _scorecards(document),
            _breakdowns(document),
            _samples(document, images),
            _provenance(document),
            _footnote(),
        )
        if part
    )

    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_e(title)}</title>\n"
        f"<style>{_CSS}</style>\n"
        "</head>\n"
        f'<body>\n<main class="page">\n{body}\n</main>\n<script>{_JS}</script>\n'
        "</body>\n</html>\n"
    )


# --- sections -----------------------------------------------------------------


def _masthead(document: ReportDocument) -> str:
    baseline = document.baseline.model_display_name if document.baseline else "deleted run"
    candidate = document.candidate.model_display_name if document.candidate else "deleted run"
    # The PDF route, made visible. No PDF engine is bundled: a self-contained
    # file with print styles produces a better one through the browser than a
    # second rendering path would, and a second rendering path is a second place
    # for the numbers to disagree. What was missing was the affordance — nobody
    # should have to guess that Ctrl-P is the answer.
    return f"""
<header class="masthead">
  <div class="brand">Vision<span>Diff</span> <span class="brand-sub">comparison report</span>
    <button type="button" class="print" onclick="window.print()">Save as PDF</button>
  </div>
  <h1 class="pair">
    <span class="pair-side"><span class="role">Baseline</span>{_e(baseline)}</span>
    <span class="arrow" aria-hidden="true">&rarr;</span>
    <span class="pair-side"><span class="role">Candidate</span>{_e(candidate)}</span>
  </h1>
  <p class="dek">
    over <code>{_e(document.dataset.slug)}@{_e(document.dataset.version)}</code>
    &middot; {document.dataset.sample_count} samples
    {f"&middot; re-run #{document.run_seq}" if document.run_seq > 1 else ""}
  </p>
</header>
"""


def _verdict(document: ReportDocument) -> str:
    stats = document.statistics
    tone = _VERDICT_TONE.get(document.verdict, "muted")
    word = document.verdict.replace("_", " ").upper()

    facts = _facts(
        ("Score delta", f"{stats.score_delta:+.3f}"),
        (
            f"{round(stats.ci_confidence * 100)}% interval",
            f"[{stats.ci_low:+.3f}, {stats.ci_high:+.3f}]",
        ),
        ("Paired samples", str(stats.n)),
        ("Resamples", f"{stats.bootstrap_iterations:,}"),
    )
    degenerate = stats.n > 0 and stats.ci_low == stats.ci_high
    meaning = (
        _DEGENERATE_MEANING.format(n=stats.n)
        if degenerate and document.verdict == "no_change"
        else _VERDICT_MEANING.get(document.verdict, "")
    )
    return f"""
<section class="verdict tone-{tone}">
  <p class="verdict-word">{_e(word)}</p>
  <p class="verdict-summary">{_e(document.verdict_summary)}</p>
  {facts}
  <p class="fine">{_e(meaning)}</p>
</section>
"""


def _caveats(document: ReportDocument, images: ThumbnailSet) -> str:
    """Everything that qualifies the verdict, above the numbers rather than below.

    A caveat printed after the evidence has already been read is decoration. Each
    of these changes how the interval should be interpreted, so they sit between
    the verdict and the matrix.
    """
    items: list[tuple[str, str]] = []

    reused = [
        side.role
        for side in (document.baseline, document.candidate)
        if side is not None and side.reused
    ]
    if reused:
        which = " and ".join(reused)
        items.append(
            (
                "Reused measurement",
                f"The {which} side was a run that had already finished, so the two sides were not "
                f"measured back to back. Whatever the machine was doing when each ran is baked "
                f"into its numbers.",
            )
        )

    if document.condition_differences:
        items.append(
            (
                "Conditions differ",
                "The two sides did not decode identically. These parameters differ: "
                + ", ".join(document.condition_differences)
                + ". That is a real confound — read the verdict against it.",
            )
        )

    truncated = [
        (side.role, int(side.scorecard.get("truncated_count", 0) or 0))
        for side in (document.baseline, document.candidate)
        if side is not None
    ]
    if any(count for _, count in truncated):
        detail = ", ".join(f"{role} {count}" for role, count in truncated)
        items.append(
            (
                "Cut off before answering",
                f"Samples that hit the token budget before the model produced an answer "
                f"({detail}). They score zero without being wrong answers, so a lopsided count "
                f"here measures the budget rather than the model.",
            )
        )

    if document.unpaired_sample_ids:
        items.append(
            (
                "Unpaired samples",
                f"{len(document.unpaired_sample_ids)} samples were answered by only one side and "
                f"are excluded from the matrix and the interval. The denominator above is "
                f"{document.statistics.n}, not {document.dataset.sample_count}.",
            )
        )

    for side in (document.baseline, document.candidate):
        if side is None:
            continue
        if side.status != "completed":
            items.append(
                (
                    f"{side.role.title()} run status",
                    f"That run ended as '{side.status}'.",
                )
            )

    if document.baseline is None or document.candidate is None:
        items.append(
            (
                "Deleted run",
                "One side's run has been deleted. The verdict and the transitions survive — they "
                "stay true of the measurements that were taken — but that side's raw answers are "
                "gone and are shown as missing below.",
            )
        )

    if images.blocked_reason:
        items.append(("Sample images", images.blocked_reason))
    elif images.missing:
        items.append(
            (
                "Sample images",
                f"{images.embedded} of {images.embedded + images.missing} thumbnails are embedded "
                f"({round(images.bytes_used / 1024**2, 1)} MB). The samples the two models "
                f"disagreed on are embedded first, so what is missing is always samples they "
                f"handled the same way.",
            )
        )

    if not items:
        return ""

    rows = "\n".join(
        f'<li><span class="caveat-label">{_e(label)}</span>'
        f'<span class="caveat-body">{_e(body)}</span></li>'
        for label, body in items
    )
    return f'<section class="caveats"><h2>Read this first</h2><ul>{rows}</ul></section>'


def _matrix(document: ReportDocument) -> str:
    matrix = document.matrix
    baseline = document.baseline.model_display_name if document.baseline else "deleted run"
    candidate = document.candidate.model_display_name if document.candidate else "deleted run"

    def cell(transition: str, label: str, count: int) -> str:
        share = (count / matrix.paired * 100) if matrix.paired else 0.0
        tone = _TRANSITION_TONE[transition]
        return (
            f'<div class="cell tone-{tone}">'
            f'<span class="cell-count">{count}</span>'
            f'<span class="cell-label">{_e(label)}</span>'
            f'<span class="cell-share">{share:.1f}% of {matrix.paired}</span>'
            f"</div>"
        )

    noun = "sample" if matrix.paired == 1 else "samples"
    counted = f"{matrix.paired} {noun} answered by both models"
    discordance = _discordance(
        matrix.fixed, matrix.broke, matrix.discordant, matrix.paired, matrix.discordant_p_value
    )
    return f"""
<section class="panel">
  <div class="panel-head">
    <h2>Regression matrix</h2>
    <p class="muted">{_e(counted)}</p>
  </div>
  <p class="axes">
    <code>{_e(baseline)}</code> &rarr; <code>{_e(candidate)}</code>
    &middot; baseline down the rows, candidate across the columns
  </p>
  <div class="matrix">
    <div></div>
    <div class="axis">Candidate passed</div>
    <div class="axis">Candidate failed</div>
    <div class="axis axis-row">Baseline passed</div>
    {cell("both_pass", "Both passed", matrix.both_pass)}
    {cell("broke", "Broke", matrix.broke)}
    <div class="axis axis-row">Baseline failed</div>
    {cell("fixed", "Fixed", matrix.fixed)}
    {cell("both_fail", "Both failed", matrix.both_fail)}
  </div>
  {discordance}
</section>
"""


def _discordance(fixed: int, broke: int, discordant: int, paired: int, p: float) -> str:
    """The matrix's own significance test, phrased as a frequency.

    A different question from the confidence interval — that one asks how far the
    mean score could have moved, this asks whether the split between what the
    candidate fixed and what it broke leans one way more than a coin would — so
    it is stated separately rather than folded into the verdict.
    """
    if paired == 0:
        return ""
    if discordant == 0:
        return (
            '<p class="note">The two models agreed on every one of the '
            f"{paired} samples — same passes, same failures. There are no disagreements to weigh, "
            "so the matrix has nothing to say about which is better. That is not the same as the "
            "models being identical: they can still differ on partial credit, cost and latency, "
            "which the scorecards below do show.</p>"
        )

    reading = (
        f"A split that lopsided arises by chance {_chance(p)}, so the direction is unlikely to be "
        "noise."
        if p < 0.05
        else (
            f"A coin produces a split at least this lopsided {_chance(p)}, so this is not evidence "
            "of a difference on its own. Only disagreements count here — samples both models "
            "handled the same way say nothing about which is better, however many there are."
        )
    )
    # Never "p = 0.0000": the test cannot produce a zero, and printing one claims
    # an impossibility rather than a very small number.
    quoted = "p &lt; 0.0001" if p < 0.0001 else f"p = {p:.4f}"
    plural = "disagreement" if discordant == 1 else "disagreements"
    return (
        f'<p class="note"><strong>{fixed} fixed against {broke} broke</strong>, out of '
        f"{discordant} {plural}. {reading} "
        f'<span class="muted">(exact McNemar, {quoted})</span></p>'
    )


def _chance(p: float) -> str:
    """A p-value as a frequency, which is what it actually means."""
    if p < 0.001:
        return "less than once in a thousand times"
    if p >= 0.995:
        return "essentially always"
    return f"about {max(round(p * 100), 1)}% of the time"


def _scorecards(document: ReportDocument) -> str:
    """The two scorecards beside each other, with the difference in its own column.

    The delta column is the reason this is not two tables: reading 3.4 s against
    0.9 s and doing the subtraction by eye is exactly the work a comparison has
    already done. Accuracy is not the only axis — a model that matches another's
    score for a tenth of the tokens is better on a dimension the mean cannot show.
    """
    baseline, candidate = document.baseline, document.candidate
    if baseline is None or candidate is None:
        return (
            '<section class="panel"><h2>Side by side</h2>'
            '<p class="note">One side\'s run has been deleted, so there is no scorecard to place '
            "beside the other.</p></section>"
        )

    denominator = baseline.pass_count + baseline.fail_count
    rows = [
        _Metric("Mean score", baseline.mean_score, candidate.mean_score, _f3, True),
        _Metric(
            "Passed",
            float(baseline.pass_count),
            float(candidate.pass_count),
            lambda value: f"{value:.0f} / {denominator}",
            True,
            # "+18 / 120" would read wrongly: the denominator is not what changed.
            format_delta=lambda value: f"{value:.0f} samples",
        ),
        _Metric("Mean latency", baseline.mean_latency_ms, candidate.mean_latency_ms, _ms, False),
        _Metric("Time to first token", baseline.mean_ttft_ms, candidate.mean_ttft_ms, _ms, False),
        _Metric(
            "Decode rate",
            baseline.mean_tokens_per_second,
            candidate.mean_tokens_per_second,
            _rate,
            True,
        ),
        _Metric(
            "Tokens per answer",
            _card(baseline, "mean_tokens_out"),
            _card(candidate, "mean_tokens_out"),
            _int,
            False,
        ),
        _Metric(
            "Reasoning tokens",
            _card(baseline, "mean_reasoning_tokens"),
            _card(candidate, "mean_reasoning_tokens"),
            _int,
            False,
        ),
        _Metric(
            "Cut off",
            _card(baseline, "truncated_count"),
            _card(candidate, "truncated_count"),
            _int,
            False,
        ),
        _Metric("Errored", float(baseline.error_count), float(candidate.error_count), _int, False),
        _Metric(
            "Wall clock",
            baseline.total_wall_clock_ms,
            candidate.total_wall_clock_ms,
            _duration,
            False,
        ),
    ]

    body = "\n".join(_metric_row(row) for row in rows)
    return f"""
<section class="panel">
  <h2>Side by side</h2>
  <table class="grid">
    <thead><tr>
      <th>Metric</th>
      <th>{_side_heading(baseline)}</th>
      <th>{_side_heading(candidate)}</th>
      <th class="right">Difference</th>
    </tr></thead>
    <tbody>{body}</tbody>
  </table>
</section>
"""


def _side_heading(side: ReportSide) -> str:
    quant = f" · {side.model_quantization}" if side.model_quantization else ""
    reused = ' <span class="chip">reused</span>' if side.reused else ""
    return (
        f'<span class="col-role">{_e(side.role.title())}{reused}</span>'
        f'<span class="col-model">{_e(side.model_display_name)}{_e(quant)}</span>'
        f'<span class="col-id">{_e(side.short_id)}</span>'
    )


class _Metric(NamedTuple):
    """One row of the side-by-side table."""

    label: str
    baseline: float
    candidate: float
    #: How a cell prints.
    fmt: Callable[[float], str]
    #: Whether a larger number is the better one, for the delta's colour. ``None``
    #: for a metric with no preferred direction, which then stays uncoloured.
    higher_is_better: bool | None
    #: How the *difference* prints, where the cell format would read wrongly for
    #: it. Defaults to ``fmt``, which is right for almost every metric.
    format_delta: Callable[[float], str] | None = None


def _card(side: ReportSide, key: str) -> float:
    """One Scorecard number, zero if that Run predates the field."""
    return float(side.scorecard.get(key, 0) or 0)


def _metric_row(row: _Metric) -> str:
    delta = row.candidate - row.baseline
    # Compared as *rendered*, not as stored: two values that print identically
    # have no difference worth showing, and a raw comparison produces "+0" — a
    # difference the reader can see is not there, in the colour of a regression.
    identical = row.fmt(row.baseline) == row.fmt(row.candidate)
    tone = (
        "muted"
        if identical or row.higher_is_better is None
        else ("improve" if (delta > 0) == row.higher_is_better else "regress")
    )
    # A true minus sign rather than a hyphen, so it sits level with the plus at
    # the same optical weight in a column of numbers.
    sign = "+" if delta > 0 else "\N{MINUS SIGN}"
    shown = "—" if identical else f"{sign}{(row.format_delta or row.fmt)(abs(delta))}"
    return (
        f"<tr><td>{_e(row.label)}</td>"
        f'<td class="num">{_e(row.fmt(row.baseline))}</td>'
        f'<td class="num">{_e(row.fmt(row.candidate))}</td>'
        f'<td class="num right tone-{tone}">{_e(shown)}</td></tr>'
    )


def _breakdowns(document: ReportDocument) -> str:
    """Mean score split by task type and by difficulty band, both sides at once.

    A single mean can hide the shape of a difference entirely: a candidate that
    is better on easy samples and worse on hard ones averages to no change, and
    that is a finding rather than a null result.
    """
    baseline, candidate = document.baseline, document.candidate
    if baseline is None or candidate is None:
        return ""

    blocks = [
        _breakdown_table("By task type", "by_task_type", baseline, candidate),
        _breakdown_table("By difficulty", "by_difficulty", baseline, candidate),
    ]
    present = [block for block in blocks if block]
    if not present:
        return ""
    return f'<section class="panel split">{"".join(present)}</section>'


def _breakdown_table(heading: str, key: str, baseline: ReportSide, candidate: ReportSide) -> str:
    base = baseline.scorecard.get(key) or {}
    cand = candidate.scorecard.get(key) or {}
    if not isinstance(base, dict) or not isinstance(cand, dict):  # pragma: no cover - stored JSON
        return ""
    keys = sorted(set(base) | set(cand))
    if not keys:
        return ""

    rows = []
    for name in keys:
        b = float(base.get(name, 0.0) or 0.0)
        c = float(cand.get(name, 0.0) or 0.0)
        delta = c - b
        tone = "muted" if abs(delta) < 0.0005 else ("improve" if delta > 0 else "regress")
        shown = "—" if tone == "muted" else f"{delta:+.3f}"
        rows.append(
            f"<tr><td>{_e(name.replace('_', ' '))}</td>"
            f'<td class="num">{b:.3f}</td><td class="num">{c:.3f}</td>'
            f'<td class="num right tone-{tone}">{_e(shown)}</td></tr>'
        )

    return (
        f'<div><h2>{_e(heading)}</h2><table class="grid">'
        '<thead><tr><th></th><th>Baseline</th><th>Candidate</th><th class="right">Δ</th></tr>'
        f"</thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _samples(document: ReportDocument, images: ThumbnailSet) -> str:
    """Every sample, with both answers against the same ground truth.

    Filterable in the file itself. The counts on the filter buttons come from the
    matrix rather than from counting the rendered rows, so a truncated list can
    never quietly disagree with the matrix above it.
    """
    if not document.samples:
        return ""

    matrix = document.matrix
    filters = [
        ("all", "All", matrix.paired),
        ("broke", "Broke", matrix.broke),
        ("fixed", "Fixed", matrix.fixed),
        ("both_fail", "Both failed", matrix.both_fail),
        ("both_pass", "Both passed", matrix.both_pass),
    ]
    buttons = "".join(
        f'<button type="button" class="filter{" is-active" if key == "all" else ""}" '
        f'data-filter="{_e(key)}">{_e(label)} <span class="filter-count">{count}</span></button>'
        for key, label, count in filters
    )
    cards = "\n".join(_sample_card(sample, images, document) for sample in document.samples)

    return f"""
<section class="panel" id="samples">
  <div class="panel-head">
    <h2>Samples</h2>
    <p class="muted">in evaluation order</p>
  </div>
  <div class="filters" role="group" aria-label="Filter samples by transition">{buttons}</div>
  <p class="empty" id="no-matches" hidden>No samples in that cell.</p>
  <div class="samples">{cards}</div>
</section>
"""


def _sample_card(sample: ReportSample, images: ThumbnailSet, document: ReportDocument) -> str:
    tone = _TRANSITION_TONE.get(sample.transition, "muted")
    label = _TRANSITION_LABELS.get(sample.transition, sample.transition)

    thumbnail = images.by_sample.get(sample.sample_id)
    absent = sample.images[0] if sample.images else "no image"
    figure = (
        f'<img class="thumb" src="{thumbnail}" alt="Sample {_e(sample.sample_id)}" loading="lazy">'
        if thumbnail
        else f'<div class="thumb thumb-missing">{_e(absent)}</div>'
    )

    baseline_name = document.baseline.model_display_name if document.baseline else "Baseline"
    candidate_name = document.candidate.model_display_name if document.candidate else "Candidate"

    meta = " · ".join(
        part
        for part in (
            sample.task_type.replace("_", " "),
            sample.difficulty,
            f"Δ {sample.score_delta:+.3f}" if sample.score_delta else "",
        )
        if part
    )

    return f"""
<article class="sample" data-transition="{_e(sample.transition)}">
  <div class="sample-media">{figure}</div>
  <div class="sample-body">
    <div class="sample-head">
      <span class="badge tone-{tone}">{_e(label)}</span>
      <span class="sample-id">{_e(sample.sample_id)}</span>
      <span class="muted">{_e(meta)}</span>
    </div>
    <p class="prompt">{_e(sample.prompt)}</p>
    <div class="truth">
      <span class="k">Ground truth</span>
      <code>{_e(render_value(sample.ground_truth))}</code>
    </div>
    <div class="answers">
      {_answer_block(baseline_name, sample.baseline)}
      {_answer_block(candidate_name, sample.candidate)}
    </div>
  </div>
</article>
"""


def _answer_block(name: str, answer: ReportAnswer | None) -> str:
    if answer is None:
        return (
            f'<div class="answer"><div class="answer-head"><span class="who">{_e(name)}</span>'
            '</div><p class="missing">This run has been deleted, so its answer is gone. The '
            "transition above still stands: it was recorded when the answer existed.</p></div>"
        )

    raw = answer.raw_output or ""
    clipped = len(raw) > MAX_OUTPUT_CHARS
    shown = raw[:MAX_OUTPUT_CHARS] if clipped else raw
    outcome_tone = "improve" if answer.outcome == "pass" else "regress"

    parsed = render_value(answer.parsed_output)
    parsed_block = (
        f'<div class="parsed"><span class="k">Parsed</span><code>{_e(parsed)}</code></div>'
        if parsed != shown.strip()
        else ""
    )
    error = f'<p class="error">{_e(answer.error_message)}</p>' if answer.error_message else ""
    cost = f"{answer.score:.3f} · {answer.latency_ms:.0f} ms · {answer.tokens_out} tok"
    clip_note = (
        f'<p class="muted clip">Clipped at {MAX_OUTPUT_CHARS} characters '
        f"({len(raw):,} in total). The JSON export carries the whole output.</p>"
        if clipped
        else ""
    )

    return f"""
<div class="answer">
  <div class="answer-head">
    <span class="who">{_e(name)}</span>
    <span class="badge tone-{outcome_tone}">{_e(answer.outcome)}</span>
    <span class="muted">{_e(cost)}</span>
  </div>
  <pre class="raw">{_e(shown) or "<em>empty</em>"}</pre>
  {clip_note}
  {parsed_block}
  {error}
</div>
"""


def _provenance(document: ReportDocument) -> str:
    """Everything needed to say what this measured, and under what conditions."""
    entries: list[tuple[str, str]] = [
        ("Comparison", f"{document.comparison_short_id} · {document.comparison_id}"),
        ("Comparison fingerprint", document.fingerprint),
        (
            "Dataset",
            f"{document.dataset.slug}@{document.dataset.version} · "
            f"{document.dataset.sample_count} samples",
        ),
        ("Dataset content hash", document.dataset.content_hash),
        (
            "Dataset licence",
            " · ".join(
                part
                for part in (
                    document.dataset.license_name,
                    document.dataset.attribution,
                    document.dataset.source_url,
                )
                if part
            )
            or "unknown",
        ),
        ("Interval", document.statistics.method),
        ("Started", document.started_at or "—"),
        ("Completed", document.completed_at or "—"),
        ("Report generated", document.generated_at),
        ("Generator", document.generator),
    ]

    sides = "".join(
        _side_provenance(side) for side in (document.baseline, document.candidate) if side
    )
    return f"""
<section class="panel">
  <h2>Provenance</h2>
  {_facts(*entries)}
  {sides}
  <p class="fine">
    Every decode parameter is listed, including the ones set to do nothing. An omitted parameter
    is not a neutral one — it is whatever the local LM Studio defaulted to, which is
    per-installation and never reported back, so two machines could compute the same fingerprint
    and decode differently. The bootstrap is seeded from a fixed constant, so re-deriving this
    interval from the stored predictions gives identical bounds on any machine.
  </p>
</section>
"""


def _side_provenance(side: ReportSide) -> str:
    conditions = side.conditions
    environment = side.environment
    entries: list[tuple[str, str]] = [
        ("Run", f"{side.short_id}{' · reused' if side.reused else ''}"),
        ("Run fingerprint", side.fingerprint),
        ("Model", side.model_key),
        (
            "Build",
            " · ".join(
                part
                for part in (
                    side.model_params,
                    side.model_quantization,
                    side.model_architecture,
                    side.model_publisher,
                )
                if part
            )
            or "—",
        ),
        (
            "Decode",
            f"temp {conditions.get('temperature')} · seed {conditions.get('seed')} · "
            f"max {conditions.get('max_tokens')} · ctx {conditions.get('context_length')}",
        ),
        (
            "Sampler",
            f"top-k {conditions.get('top_k')} · top-p {conditions.get('top_p')} · "
            f"min-p {conditions.get('min_p')} · repeat penalty {conditions.get('repeat_penalty')}",
        ),
        (
            "Reasoning",
            f"{conditions.get('reasoning_effort')}"
            + (
                f" (model default: {environment.get('model_reasoning_default')})"
                if environment.get("model_reasoning_default")
                else ""
            ),
        ),
        (
            "Versions",
            f"prompt v{conditions.get('prompt_template_version')} · "
            f"scorers v{conditions.get('scorer_registry_version')} · "
            f"images v{conditions.get('image_normalization_version')}",
        ),
        (
            "Hardware",
            " · ".join(
                str(part)
                for part in (
                    environment.get("gpu") or "no GPU",
                    f"{environment.get('gpu_vram_gb')} GB VRAM"
                    if environment.get("gpu_vram_gb")
                    else "",
                    environment.get("cpu") or "",
                    f"{environment.get('ram_gb')} GB RAM" if environment.get("ram_gb") else "",
                    environment.get("platform") or "",
                )
                if part
            ),
        ),
        ("Driver", str(environment.get("driver_version") or "—")),
        ("LM Studio", str(environment.get("lmstudio_url") or "—")),
        ("Catalog surface", str(environment.get("model_source") or "—")),
    ]
    return (
        f'<h3 class="side-heading">{_e(side.role.title())} — {_e(side.model_display_name)}</h3>'
        f"{_facts(*entries)}"
    )


def _footnote() -> str:
    """How to read the verdict. Deliberately not a colophon.

    What the file is and what generated it belong in Provenance, which already
    carries them; repeating them here made the last thing on every printed page a
    restatement of the first, and the instruction for making a PDF was being read
    inside the PDF it described.
    """
    return """
<footer class="footnote">
  <p>
    <strong>How to read this.</strong> The verdict comes from a paired bootstrap confidence
    interval on the per-sample score difference, not from the gap between two means. Samples both
    models answered the same way contribute nothing to it, which is the point of pairing. The
    matrix carries its own test — an exact McNemar over the disagreements — because "how far could
    the mean have moved" and "is this split more lopsided than a coin" are different questions.
  </p>
  <p>
    Identical settings do not guarantee identical answers. Temperature 0 buys greedy decoding, not
    determinism, so a fingerprint identifies the conditions of an experiment rather than promising
    a repeat of its result. A verdict resting on a delta smaller than a model's own run-to-run
    variance is not a finding — measure that variance by comparing a model against itself.
  </p>
</footer>
"""


# --- formatting ---------------------------------------------------------------


def _e(value: object) -> str:
    """Escape anything on its way into the document. No exceptions."""
    return escape(str(value), quote=True)


def _facts(*entries: tuple[str, str]) -> str:
    """A definition list of label/value pairs, the Report's one layout primitive."""
    rows = "".join(
        f"<div><dt>{_e(label)}</dt><dd>{_e(value)}</dd></div>" for label, value in entries
    )
    return f'<dl class="facts">{rows}</dl>'


def _f3(value: float) -> str:
    return f"{value:.3f}"


def _int(value: float) -> str:
    return f"{value:.0f}"


def _ms(value: float) -> str:
    return f"{value:.0f} ms"


def _rate(value: float) -> str:
    return f"{value:.1f} tok/s"


def _duration(ms: float) -> str:
    seconds = ms / 1000
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}m {rest:.0f}s"


# --- assets -------------------------------------------------------------------

#: Hex rather than the app's oklch tokens, on purpose. A report is meant to open
#: on any machine years from now, and a colour function a browser does not
#: understand renders as no colour at all.
_CSS = """
:root{
  --s0:#14161c;--s1:#1b1e27;--s2:#242835;--s3:#323848;
  --i0:#f3f5fa;--i1:#c6cddc;--i2:#93a0b6;--i3:#6c778c;
  --accent:#5b9dfb;
  --improve:#3fd18b;--improve-bg:#12331f;
  --regress:#ff7059;--regress-bg:#3a1a15;
  --neutral:#e6b45c;--neutral-bg:#332612;
  --mono:"JetBrains Mono","Cascadia Code",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
*{box-sizing:border-box}
body{margin:0;background:var(--s0);color:var(--i1);
  font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  -webkit-font-smoothing:antialiased}
.page{max-width:60rem;margin:0 auto;padding:2rem 1.25rem 4rem;
  display:flex;flex-direction:column;gap:1.25rem}
h1,h2,h3{margin:0;font-weight:600;color:var(--i0)}
h2{font-size:.9375rem}
h3{font-size:.8125rem}
code,pre,.num,.cell-count,.filter-count{font-family:var(--mono);font-variant-numeric:tabular-nums}
.muted{color:var(--i3)}
.right{text-align:right}
.tone-improve{color:var(--improve)}
.tone-regress{color:var(--regress)}
.tone-neutral{color:var(--neutral)}
.tone-muted{color:var(--i2)}

.masthead{border-bottom:1px solid var(--s2);padding-bottom:1rem}
.brand{font-size:.8125rem;letter-spacing:.02em;color:var(--i0);font-weight:600;
  display:flex;align-items:center;gap:.4rem}
.brand span{color:var(--accent)}
.brand-sub{font-weight:400;color:var(--i3)}
.print{font:inherit;font-size:.6875rem;font-weight:400;cursor:pointer;margin-left:auto;
  border:1px solid var(--s3);background:var(--s2);color:var(--i1);border-radius:.35rem;
  padding:.25rem .6rem}
.print:hover{background:var(--s3);color:var(--i0)}
.pair{margin-top:.6rem;display:flex;flex-wrap:wrap;align-items:flex-end;gap:.75rem;font-size:1.25rem}
.pair-side{display:flex;flex-direction:column}
.role{font-size:.625rem;text-transform:uppercase;letter-spacing:.08em;color:var(--i3);font-weight:500}
.arrow{color:var(--i3);font-size:1rem;padding-bottom:.15rem}
.dek{margin:.4rem 0 0;font-size:.8125rem;color:var(--i2)}
.dek code{font-size:.75rem;color:var(--i1)}

.verdict{border:1px solid var(--s2);border-radius:.75rem;padding:1.15rem 1.25rem;
  background:var(--s1)}
.verdict.tone-improve{border-color:var(--improve);background:var(--improve-bg)}
.verdict.tone-regress{border-color:var(--regress);background:var(--regress-bg)}
.verdict.tone-neutral{border-color:var(--neutral);background:var(--neutral-bg)}
.verdict-word{margin:0;font-size:1.75rem;font-weight:700;letter-spacing:.03em}
.verdict.tone-improve .verdict-word{color:var(--improve)}
.verdict.tone-regress .verdict-word{color:var(--regress)}
.verdict.tone-neutral .verdict-word{color:var(--neutral)}
.verdict-summary{margin:.35rem 0 0;color:var(--i0);font-size:.9375rem}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(9rem,1fr));
  gap:.75rem;margin:1rem 0 0}
.facts div{min-width:0}
.facts dt{font-size:.625rem;text-transform:uppercase;letter-spacing:.06em;color:var(--i3)}
.facts dd{margin:.15rem 0 0;font-family:var(--mono);font-size:.8125rem;color:var(--i1);
  overflow-wrap:anywhere}
.fine{margin:1rem 0 0;font-size:.75rem;line-height:1.6;color:var(--i2)}

.caveats{border:1px solid var(--s2);border-radius:.75rem;background:var(--s1);padding:1rem 1.25rem}
.caveats ul{list-style:none;margin:.6rem 0 0;padding:0;display:flex;flex-direction:column;gap:.6rem}
.caveats li{display:grid;grid-template-columns:10rem 1fr;gap:.75rem;font-size:.8125rem}
.caveat-label{color:var(--neutral);font-weight:500}
.caveat-body{color:var(--i2);line-height:1.55}

.panel{border:1px solid var(--s2);border-radius:.75rem;background:var(--s1);padding:1rem 1.25rem}
.panel-head{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:.5rem}
.panel-head p{margin:0;font-size:.75rem}
.split{display:grid;grid-template-columns:repeat(auto-fit,minmax(17rem,1fr));gap:1.5rem}
.axes{margin:.5rem 0 .75rem;font-size:.75rem;color:var(--i3)}
.axes code{color:var(--i2);font-size:.75rem}

.matrix{display:grid;grid-template-columns:auto 1fr 1fr;gap:.4rem}
.axis{font-size:.6875rem;color:var(--i3);padding:0 .25rem;display:flex;align-items:center}
.axis-row{white-space:nowrap;padding-right:.6rem}
.cell{border:1px solid var(--s2);border-radius:.5rem;padding:.7rem .8rem;background:#00000022}
.cell.tone-improve{border-color:var(--improve);background:var(--improve-bg)}
.cell.tone-regress{border-color:var(--regress);background:var(--regress-bg)}
.cell-count{display:block;font-size:1.5rem;font-weight:600}
.cell-label{display:block;font-size:.6875rem;font-weight:500}
.cell-share{display:block;font-size:.625rem;opacity:.7}
.note{margin:.85rem 0 0;background:#00000033;border-radius:.5rem;padding:.6rem .75rem;
  font-size:.75rem;line-height:1.6;color:var(--i2)}
.note strong{color:var(--i1);font-weight:600}

table.grid{width:100%;border-collapse:collapse;margin-top:.75rem;font-size:.8125rem}
table.grid th{text-align:left;font-weight:400;font-size:.6875rem;color:var(--i3);
  padding-bottom:.5rem;vertical-align:bottom}
table.grid td{border-top:1px solid var(--s2);padding:.45rem 0;color:var(--i1)}
table.grid td:first-child{color:var(--i2)}
.col-role{display:block;color:var(--i1)}
.col-model{display:block;font-family:var(--mono);font-size:.625rem}
.col-id{display:block;font-family:var(--mono);font-size:.625rem;color:var(--i3)}
.chip{font-size:.5625rem;text-transform:uppercase;letter-spacing:.05em;color:var(--neutral);
  border:1px solid var(--neutral);border-radius:.25rem;padding:0 .25rem;margin-left:.3rem}

.filters{display:flex;flex-wrap:wrap;gap:.4rem;margin:.85rem 0}
.filter{font:inherit;font-size:.75rem;cursor:pointer;border:1px solid var(--s2);
  background:var(--s2);color:var(--i2);border-radius:.4rem;padding:.3rem .6rem}
.filter:hover{background:var(--s3)}
.filter.is-active{border-color:var(--accent);color:var(--accent);background:#00000044}
.filter-count{opacity:.7;margin-left:.25rem}
.empty{font-size:.8125rem;color:var(--i3);padding:1.5rem 0;text-align:center}

.samples{display:flex;flex-direction:column;gap:.75rem}
.sample{display:grid;grid-template-columns:auto 1fr;gap:1rem;border:1px solid var(--s2);
  border-radius:.6rem;padding:.85rem;background:#00000022}
.sample[hidden]{display:none}
.sample-media{width:11rem}
.thumb{width:100%;border-radius:.4rem;display:block;background:var(--s2)}
.thumb-missing{aspect-ratio:4/3;display:flex;align-items:center;justify-content:center;
  font-size:.625rem;color:var(--i3);text-align:center;padding:.5rem;overflow-wrap:anywhere;
  border:1px dashed var(--s3)}
.sample-body{min-width:0}
.sample-head{display:flex;flex-wrap:wrap;align-items:center;gap:.5rem;font-size:.75rem}
.sample-id{font-family:var(--mono);font-size:.6875rem;color:var(--i1)}
.badge{font-size:.625rem;text-transform:uppercase;letter-spacing:.05em;font-weight:600;
  border:1px solid currentColor;border-radius:.25rem;padding:.05rem .35rem}
.prompt{margin:.5rem 0 .4rem;font-size:.8125rem;color:var(--i2)}
.truth,.parsed{font-size:.75rem;display:flex;gap:.5rem;align-items:baseline;margin-bottom:.4rem}
.k{font-size:.625rem;text-transform:uppercase;letter-spacing:.06em;color:var(--i3);
  white-space:nowrap}
.truth code,.parsed code{color:var(--i0);overflow-wrap:anywhere;font-size:.75rem}
.answers{display:grid;grid-template-columns:repeat(auto-fit,minmax(14rem,1fr));gap:.6rem}
.answer{border:1px solid var(--s2);border-radius:.45rem;padding:.5rem .6rem;background:#0000002e}
.answer-head{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem;font-size:.6875rem}
.who{font-size:.6875rem;color:var(--i1);font-weight:500}
.raw{margin:.4rem 0 0;font-size:.75rem;color:var(--i0);white-space:pre-wrap;overflow-wrap:anywhere;
  max-height:14rem;overflow:auto}
.clip{margin:.2rem 0 0;font-size:.625rem}
.missing{margin:.3rem 0 0;font-size:.6875rem;color:var(--i3);line-height:1.5}
.error{margin:.3rem 0 0;font-size:.6875rem;color:var(--regress)}

.side-heading{margin-top:1.1rem;color:var(--i2)}
.footnote{border-top:1px solid var(--s2);padding-top:1rem;font-size:.75rem;line-height:1.65;
  color:var(--i2);display:flex;flex-direction:column;gap:.6rem}
.footnote strong{color:var(--i1)}

@media (max-width:40rem){
  .sample{grid-template-columns:1fr}
  .sample-media{width:min(11rem,60%)}
  .caveats li{grid-template-columns:1fr;gap:.15rem}
}

/* Zero page margins so the browser drops its own header and footer — the date
   in the top corner and the `http://localhost:5173/api/...` along the bottom of
   every sheet. Those are the printing machine's, not the report's, and a
   provenance line naming a dev server that was running for ten minutes is worse
   than no line at all. The margin the page actually needs is put back on the
   content below, where it is ours to control.

   Chrome and Edge honour this. Firefox and Safari expose headers and footers as
   a print-dialog setting that no stylesheet can reach, so there they stay until
   switched off by hand. */
@page{margin:0}

@media print{
  body{background:#fff;color:#111}
  .page{max-width:none;padding:14mm 12mm}
  .panel,.verdict,.caveats,.sample,.answer{background:#fff;border-color:#ccc}
  .filters,.empty,.print{display:none}
  /* Print the whole list regardless of which cell is filtered on screen. */
  .sample[hidden]{display:grid}
  h1,h2,h3,.verdict-summary,.truth code,.raw,.who{color:#111}
  .muted,.caveat-body,.note,.fine,.footnote{color:#444}
  .note{background:#f4f4f4}
  a{color:#111}

  /* Keep a short panel whole. Not the sample list: it is 120 cards and far
     taller than any page, so asking to keep it intact only forces a break
     before it and leaves the preceding page half empty. */
  .panel:not(#samples),.verdict,.caveats{break-inside:avoid;page-break-inside:avoid}

  /* A sample card MAY split across a page; the parts inside it may not.
     Measured on `invoice-extract-mini`, whose cards run to 520px against 1017px
     of usable page: keeping each card whole fitted one per page and left 33% of
     the document blank — 103 pages, 34 of them whitespace. Letting a card break
     between its answer blocks took the same report to 53 pages and 0.9% waste.
     An occasional card spanning a page boundary is a far smaller cost than a
     third of the document being empty, and the rules below mean the break lands
     between an image, a header and an answer rather than mid-sentence. */
  .sample{break-inside:auto;page-break-inside:auto;padding:.5rem;gap:.65rem}
  .sample-media,.answer,.truth,.parsed{break-inside:avoid;page-break-inside:avoid}
  .sample-head{break-after:avoid;page-break-after:avoid}

  /* A smaller thumbnail buys the body enough width for the two answers to sit
     side by side instead of stacking, which is most of the height saved. Still
     large enough to tell a chart from an invoice, which is all it is for. */
  .sample-media{width:6.5rem}
  .answers{grid-template-columns:repeat(auto-fit,minmax(11rem,1fr));gap:.5rem}
  .answer{padding:.35rem .45rem}
  .prompt{margin:.3rem 0 .25rem}
  .truth,.parsed{margin-bottom:.25rem}
  /* On screen a long output scrolls inside its box. On paper there is nothing to
     scroll, so the cap has to come off or the answer is silently truncated. */
  .raw{max-height:none;overflow:visible;margin-top:.25rem}
}
"""

#: The whole of the report's behaviour. Filtering only — nothing is fetched,
#: nothing is templated at runtime, and with scripting off the page shows every
#: sample rather than none.
_JS = """
(function(){
  var buttons=document.querySelectorAll('.filter');
  var samples=document.querySelectorAll('.sample');
  var empty=document.getElementById('no-matches');
  if(!buttons.length){return;}
  function apply(want){
    var shown=0;
    for(var i=0;i<samples.length;i++){
      var match=(want==='all'||samples[i].getAttribute('data-transition')===want);
      samples[i].hidden=!match;
      if(match){shown++;}
    }
    if(empty){empty.hidden=shown!==0;}
  }
  for(var i=0;i<buttons.length;i++){
    buttons[i].addEventListener('click',function(event){
      var target=event.currentTarget;
      for(var j=0;j<buttons.length;j++){buttons[j].classList.remove('is-active');}
      target.classList.add('is-active');
      apply(target.getAttribute('data-filter'));
    });
  }
})();
"""
