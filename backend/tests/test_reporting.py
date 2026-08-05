"""Exporting a Comparison: the document, the HTML, the CSV.

Written against a real database with the application's own pragmas, because the
interesting cases are the ones where a row is missing — a deleted Run, a Sample
only one side answered — and those are exactly what a mocked session cannot
produce.

The HTML assertions are about two properties rather than about markup: the file
must reach nothing over the network, and every value that came from a Model or a
user must arrive escaped. Both are the difference between an artefact and a
liability, and neither is visible by looking at the rendered page.
"""

from __future__ import annotations

import csv
import io
from collections.abc import AsyncGenerator
from pathlib import Path

import httpx
import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings
from app.core.errors import ComparisonNotFoundError, ReportNotAvailableError
from app.core.glossary import (
    ComparisonStatus,
    ReasoningEffort,
    Role,
    RunStatus,
    ScoreOutcome,
    TaskType,
    Transition,
    Verdict,
)
from app.datasets.registry import read_package
from app.db import Base
from app.db.models import Comparison, Dataset, Prediction, Run, Sample, SampleDiff
from app.db.session import get_db
from app.main import create_app
from app.reporting import build_report, render_csv, render_html
from app.reporting.csv_export import BOM
from app.reporting.document import (
    SCHEMA_VERSION,
    ReportDataset,
    ReportDocument,
    ReportMatrix,
    ReportSample,
    ReportStatistics,
)
from app.reporting.images import build_thumbnails
from app.runs.fingerprint import compute_comparison_fingerprint
from tests.test_dataset_registry import build_dataset

#: Model output built to break a naive CSV writer: a separator, a quote and a
#: line break, all in one cell.
HOSTILE_CSV = 'one, two\n"three"'

#: One row per Sample: the Baseline's outcome, the Candidate's, and the
#: Transition they must produce. All four cells, so every branch of the matrix
#: and of the report is exercised by the default fixture.
_OUTCOMES = (
    (ScoreOutcome.PASS, ScoreOutcome.PASS, Transition.BOTH_PASS),
    (ScoreOutcome.PASS, ScoreOutcome.FAIL, Transition.BROKE),
    (ScoreOutcome.FAIL, ScoreOutcome.PASS, Transition.FIXED),
    (ScoreOutcome.FAIL, ScoreOutcome.FAIL, Transition.BOTH_FAIL),
)


@pytest.fixture
async def session() -> AsyncSession:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _pragmas(dbapi_connection: object, _record: object) -> None:
        cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as opened:
        yield opened
    await engine.dispose()


async def seed(
    session: AsyncSession,
    *,
    status: ComparisonStatus = ComparisonStatus.COMPLETED,
    verdict: Verdict | None = Verdict.NO_CHANGE,
    candidate_output: str = "CODE-x",
    reuse_candidate: bool = False,
    candidate_max_tokens: int = 512,
) -> Comparison:
    """A finished Comparison over four Samples, one per Transition cell."""
    dataset = Dataset(
        slug="demo-mini",
        version="1.0.0",
        name="Demo Mini",
        description="Four samples.",
        task_types=[TaskType.OCR_TEXT],
        sample_count=len(_OUTCOMES),
        content_hash="a" * 64,
        license_name="MIT",
    )
    dataset.samples = [
        Sample(
            external_id=f"s-{index}",
            ordinal=index,
            task_type=TaskType.OCR_TEXT,
            prompt="Transcribe the text.",
            image_paths=[f"images/s-{index}.png"],
            ground_truth=f"CODE-{index}",
            difficulty="easy" if index < 2 else "hard",
        )
        for index in range(len(_OUTCOMES))
    ]
    session.add(dataset)
    await session.flush()

    comparison = Comparison(
        fingerprint="c" * 64,
        dataset_id=dataset.id,
        status=status,
        verdict=verdict,
        score_delta=0.0,
        ci_low=-0.5,
        ci_high=0.5,
        both_pass_count=1,
        both_fail_count=1,
        fixed_count=1,
        broke_count=1,
    )
    session.add(comparison)
    await session.flush()

    runs = {}
    for role, letter in ((Role.BASELINE, "b"), (Role.CANDIDATE, "d")):
        # A reused Candidate carries no `comparison_id` for *this* Comparison,
        # which is exactly how the Report derives that it was not re-measured.
        owned = not (reuse_candidate and role is Role.CANDIDATE)
        runs[role] = Run(
            fingerprint=letter * 64,
            dataset_id=dataset.id,
            comparison_id=comparison.id if owned else None,
            role=role if owned else None,
            model_key=f"vendor/{role.value}-vl",
            model_display_name=f"{role.value.title()} VL",
            model_quantization="Q4_K_M",
            status=RunStatus.COMPLETED,
            mean_score=0.5,
            pass_count=2,
            fail_count=2,
            max_tokens=512 if role is Role.BASELINE else candidate_max_tokens,
            reasoning_effort=ReasoningEffort.NONE,
            scorecard={"truncated_count": 0, "by_difficulty": {"easy": 1.0, "hard": 0.0}},
            environment={"gpu": "RTX 4080", "platform": "Windows"},
        )
        session.add(runs[role])
    await session.flush()

    comparison.baseline_run_id = runs[Role.BASELINE].id
    comparison.candidate_run_id = runs[Role.CANDIDATE].id
    # Derived the way the executor derives it, rather than invented. The cached
    # lookup recomputes this from the two sides, so a made-up value here would
    # make that test pass or fail for reasons unrelated to the code.
    comparison.fingerprint = compute_comparison_fingerprint(
        runs[Role.BASELINE].fingerprint, runs[Role.CANDIDATE].fingerprint
    )

    for index, (base_outcome, cand_outcome, transition) in enumerate(_OUTCOMES):
        sample = dataset.samples[index]
        for role, outcome, text in (
            (Role.BASELINE, base_outcome, f"CODE-{index}"),
            (Role.CANDIDATE, cand_outcome, candidate_output),
        ):
            session.add(
                Prediction(
                    run_id=runs[role].id,
                    sample_id=sample.id,
                    raw_output=text,
                    parsed_output=text,
                    score=1.0 if outcome is ScoreOutcome.PASS else 0.0,
                    outcome=outcome,
                    scorer_name="normalized_exact_match",
                    latency_ms=100.0 + index,
                )
            )
        session.add(
            SampleDiff(
                comparison_id=comparison.id,
                sample_id=sample.id,
                transition=transition,
                baseline_score=1.0 if base_outcome is ScoreOutcome.PASS else 0.0,
                candidate_score=1.0 if cand_outcome is ScoreOutcome.PASS else 0.0,
            )
        )

    await session.commit()
    return comparison


def offline_settings(tmp_path: Path) -> Settings:
    """Settings whose datasets root is a directory under the test's control."""
    return Settings(datasets_dir=tmp_path, artifacts_dir=tmp_path / "artifacts")


def bare_document(
    *, content_hash: str, samples: list[ReportSample], sample_count: int = 0
) -> ReportDocument:
    """A minimal document, for the image tests that never touch the database.

    Thumbnail selection reads only the dataset identity and the samples' cells,
    so building a full Comparison to exercise it would test the seeding rather
    than the budget.
    """
    return ReportDocument(
        generator="test",
        generated_at="",
        comparison_id="x",
        comparison_short_id="x",
        fingerprint="f",
        run_seq=1,
        status="completed",
        created_at="",
        started_at=None,
        completed_at=None,
        verdict="no_change",
        verdict_summary="",
        statistics=ReportStatistics(
            score_delta=0.0,
            ci_low=0.0,
            ci_high=0.0,
            ci_confidence=0.95,
            bootstrap_iterations=0,
            n=len(samples),
            method="",
        ),
        matrix=ReportMatrix(
            both_pass=0,
            both_fail=0,
            fixed=0,
            broke=0,
            paired=len(samples),
            discordant=0,
            discordant_p_value=1.0,
        ),
        dataset=ReportDataset(
            slug="demo-mini",
            version="1.0.0",
            name="Demo Mini",
            description="",
            sample_count=sample_count or len(samples),
            content_hash=content_hash,
            license_name="MIT",
            license_url="",
            attribution="",
            source_url="",
        ),
        baseline=None,
        candidate=None,
        conditions_match=True,
        condition_differences=[],
        samples=samples,
        unpaired_sample_ids=[],
    )


def report_sample(ordinal: int, sample_id: str, images: list[str], transition: str) -> ReportSample:
    return ReportSample(
        sample_id=sample_id,
        ordinal=ordinal,
        task_type="ocr_text",
        difficulty="",
        prompt="Transcribe the text.",
        ground_truth="CODE",
        images=list(images),
        transition=transition,
        baseline_score=0.0,
        candidate_score=0.0,
        score_delta=0.0,
        latency_delta_ms=0.0,
        baseline=None,
        candidate=None,
    )


# --- the document -------------------------------------------------------------


async def test_the_document_is_read_back_off_the_stored_rows(session: AsyncSession) -> None:
    comparison = await seed(session)

    document = await build_report(session, comparison.id)

    assert document.verdict == "no_change"
    assert document.statistics.n == 4
    assert (document.matrix.fixed, document.matrix.broke) == (1, 1)
    assert document.dataset.slug == "demo-mini"
    assert [sample.sample_id for sample in document.samples] == ["s-0", "s-1", "s-2", "s-3"]
    assert [sample.transition for sample in document.samples] == [
        "both_pass",
        "broke",
        "fixed",
        "both_fail",
    ]


async def test_the_verdict_sentence_travels_with_the_word(session: AsyncSession) -> None:
    """A verdict quoted alone is the unfalsifiable claim this tool replaces."""
    comparison = await seed(session)

    document = await build_report(session, comparison.id)

    assert "NO CHANGE" in document.verdict_summary
    assert "n=4" in document.verdict_summary
    assert "95% CI" in document.verdict_summary


async def test_an_unfinished_comparison_has_no_report(session: AsyncSession) -> None:
    """The refusal that keeps a partial measurement from being published.

    A cancelled Comparison's baseline may have answered half the dataset. A file
    headed with a verdict over that would be a confident claim about samples
    nobody measured.
    """
    comparison = await seed(session, status=ComparisonStatus.CANCELLED, verdict=None)

    with pytest.raises(ReportNotAvailableError, match="cancelled"):
        await build_report(session, comparison.id)


async def test_a_missing_comparison_is_a_not_found(session: AsyncSession) -> None:
    with pytest.raises(ComparisonNotFoundError):
        await build_report(session, "nope")


async def test_a_reused_side_is_marked_as_one(session: AsyncSession) -> None:
    comparison = await seed(session, reuse_candidate=True)

    document = await build_report(session, comparison.id)

    assert document.baseline is not None and not document.baseline.reused
    assert document.candidate is not None and document.candidate.reused


async def test_differing_conditions_are_named(session: AsyncSession) -> None:
    comparison = await seed(session, candidate_max_tokens=4096)

    document = await build_report(session, comparison.id)

    assert not document.conditions_match
    assert document.condition_differences == ["max_tokens"]


async def test_a_deleted_run_leaves_the_transitions_standing(session: AsyncSession) -> None:
    """Deleting a run is allowed, and costs exactly one thing: its raw answers."""
    comparison = await seed(session)
    baseline = await session.get(Run, comparison.baseline_run_id or "")
    assert baseline is not None
    await session.delete(baseline)
    await session.commit()

    document = await build_report(session, comparison.id)

    assert document.baseline is None
    assert document.candidate is not None
    assert len(document.samples) == 4
    assert all(sample.baseline is None for sample in document.samples)
    assert all(sample.candidate is not None for sample in document.samples)
    # The verdict and the matrix survive: they stay true of what was measured.
    assert document.verdict == "no_change"
    assert document.matrix.paired == 4


async def test_a_sample_only_one_side_answered_is_reported_as_unpaired(
    session: AsyncSession,
) -> None:
    """The denominator has to be visible, not merely correct."""
    comparison = await seed(session)
    orphan = (
        await session.execute(
            Prediction.__table__.select().where(
                Prediction.run_id == comparison.candidate_run_id,
            )
        )
    ).first()
    assert orphan is not None
    await session.execute(
        Prediction.__table__.delete().where(Prediction.id == orphan.id)  # type: ignore[attr-defined]
    )
    await session.commit()

    document = await build_report(session, comparison.id)

    assert len(document.unpaired_sample_ids) == 1


async def test_the_filename_carries_both_run_handles(session: AsyncSession) -> None:
    """A downloaded file six months old must be traceable to its runs."""
    comparison = await seed(session)
    document = await build_report(session, comparison.id)

    stem = document.filename_stem()

    assert stem.startswith("visiondiff-demo-mini-")
    assert document.baseline is not None and document.baseline.short_id in stem
    assert document.candidate is not None and document.candidate.short_id in stem
    assert "/" not in stem and ":" not in stem


# --- HTML ---------------------------------------------------------------------


async def test_the_html_report_fetches_nothing(session: AsyncSession, tmp_path: Path) -> None:
    """The whole point of the format. A report that needs a CDN is not evidence."""
    comparison = await seed(session)
    document = await build_report(session, comparison.id)

    page = render_html(document, settings=offline_settings(tmp_path))

    for forbidden in ("<link", "<script src", 'src="http', "src='http", "@import", "url(http"):
        assert forbidden not in page
    # `http` may legitimately appear as text — an LM Studio base URL in the
    # provenance — but never as something the document loads.
    assert "https://" not in page.replace("http://127.0.0.1:1234", "")


async def test_model_output_cannot_break_out_of_the_page(
    session: AsyncSession, tmp_path: Path
) -> None:
    """Half this document is arbitrary text a model chose. All of it is escaped."""
    hostile = '</pre></script><img src=x onerror="alert(1)">'
    comparison = await seed(session, candidate_output=hostile)
    document = await build_report(session, comparison.id)

    page = render_html(document, settings=offline_settings(tmp_path))

    assert hostile not in page
    assert "&lt;img src=x onerror=" in page
    assert "onerror=&quot;alert(1)&quot;" in page


async def test_the_html_filters_carry_the_matrix_counts(
    session: AsyncSession, tmp_path: Path
) -> None:
    """The filter counts come from the matrix, so the two can never disagree."""
    comparison = await seed(session)
    document = await build_report(session, comparison.id)

    page = render_html(document, settings=offline_settings(tmp_path))

    assert 'data-filter="broke"' in page
    assert 'data-filter="fixed"' in page
    assert 'data-transition="broke"' in page
    assert page.count('class="sample"') == 4


async def test_the_verdict_and_its_evidence_are_both_on_the_page(
    session: AsyncSession, tmp_path: Path
) -> None:
    comparison = await seed(session)
    document = await build_report(session, comparison.id)

    page = render_html(document, settings=offline_settings(tmp_path))

    assert "NO CHANGE" in page
    assert "exact McNemar" in page
    assert "Regression matrix" in page
    assert "Provenance" in page
    assert document.fingerprint in page


async def test_a_missing_dataset_directory_says_so_rather_than_failing(
    session: AsyncSession, tmp_path: Path
) -> None:
    """A dataset can be deleted after a comparison ran. The verdict is unaffected."""
    comparison = await seed(session)
    document = await build_report(session, comparison.id)

    thumbnails = build_thumbnails(document, offline_settings(tmp_path))
    page = render_html(document, thumbnails, offline_settings(tmp_path))

    assert thumbnails.embedded == 0
    assert "not on disk" in thumbnails.blocked_reason
    assert "Sample images are unavailable" in page


# --- CSV ----------------------------------------------------------------------


async def test_the_csv_has_one_row_per_sample(session: AsyncSession) -> None:
    comparison = await seed(session)
    document = await build_report(session, comparison.id)

    text = render_csv(document)

    lines = [line for line in text.splitlines() if line]
    assert lines[0].lstrip(BOM).startswith("sample_id,ordinal,task_type")
    assert len(lines) == 1 + 4
    assert "both_pass" in text and "broke" in text and "fixed" in text


async def test_the_csv_quotes_output_containing_commas_and_newlines(session: AsyncSession) -> None:
    """The column most likely to break a naive export is the one that matters most."""
    comparison = await seed(session, candidate_output=HOSTILE_CSV)
    document = await build_report(session, comparison.id)

    rows = _rows(render_csv(document))

    assert len(rows) == 4
    assert rows[0]["candidate_output"] == HOSTILE_CSV
    assert rows[1]["transition"] == "broke"


async def test_a_deleted_side_leaves_empty_cells_rather_than_zeros(session: AsyncSession) -> None:
    """A spreadsheet averages a zero and ignores a blank. Only one of those is honest."""
    comparison = await seed(session)
    baseline = await session.get(Run, comparison.baseline_run_id or "")
    assert baseline is not None
    await session.delete(baseline)
    await session.commit()
    document = await build_report(session, comparison.id)

    rows = _rows(render_csv(document))

    assert all(row["baseline_latency_ms"] == "" for row in rows)
    assert all(row["baseline_output"] == "" for row in rows)
    assert all(row["candidate_output"] != "" for row in rows)


def _rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text.lstrip(BOM))))


# --- images -------------------------------------------------------------------


def test_thumbnails_are_refused_when_the_dataset_no_longer_matches(tmp_path: Path) -> None:
    """The check that stops a verdict being illustrated with the wrong pictures.

    A dataset regenerated at a different seed has the same slug and different
    pixels. Embedding those beside answers they did not produce would be worse
    than embedding nothing at all.
    """
    build_dataset(tmp_path, "demo-mini")
    document = bare_document(content_hash="not-the-hash-on-disk", samples=[], sample_count=3)

    thumbnails = build_thumbnails(document, offline_settings(tmp_path))

    assert thumbnails.embedded == 0
    assert "no longer matches the content hash" in thumbnails.blocked_reason


def test_switching_image_embedding_off_is_stated_rather_than_silent(tmp_path: Path) -> None:
    document = bare_document(content_hash="h", samples=[], sample_count=3)

    result = build_thumbnails(document, Settings(datasets_dir=tmp_path, report_image_budget_mb=0.0))

    assert result.by_sample == {}
    assert result.blocked_reason


def test_thumbnails_are_embedded_most_informative_first(tmp_path: Path) -> None:
    """The budget is spent on the samples that carry the finding.

    When it runs out, what is lost is samples both models handled the same way —
    never the ones the candidate broke.
    """
    package = read_package(build_dataset(tmp_path, "demo-mini"))
    samples = [
        report_sample(index, record.sample_id, record.images, transition)
        for index, (record, transition) in enumerate(
            zip(package.samples, ("both_pass", "broke", "fixed"), strict=True)
        )
    ]
    document = bare_document(content_hash=package.manifest.content_hash, samples=samples)

    generous = build_thumbnails(document, offline_settings(tmp_path))

    assert generous.embedded == 3
    assert generous.missing == 0
    assert all(uri.startswith("data:image/webp;base64,") for uri in generous.by_sample.values())

    # A budget with room for roughly one thumbnail keeps the `broke` sample.
    one_thumbnail_mb = (max(len(uri) for uri in generous.by_sample.values()) + 1) / 1024**2
    lean = build_thumbnails(
        document, Settings(datasets_dir=tmp_path, report_image_budget_mb=one_thumbnail_mb)
    )

    assert list(lean.by_sample) == ["s-1"]
    assert lean.over_budget == 2


# --- the API ------------------------------------------------------------------


@pytest.fixture
def client(session: AsyncSession) -> AsyncGenerator[httpx.AsyncClient]:
    """The real app, with the test's session substituted for the dependency.

    Built without the lifespan: it syncs datasets from disk, reconciles
    interrupted runs and shuts the runner down, none of which an export test has
    any business doing.
    """
    app = create_app()

    async def _session() -> AsyncGenerator[AsyncSession]:
        yield session

    app.dependency_overrides[get_db] = _session
    yield httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://visiondiff.test"
    )
    app.dependency_overrides.clear()


async def test_the_html_endpoint_returns_a_named_file(
    session: AsyncSession, client: httpx.AsyncClient, tmp_path: Path
) -> None:
    comparison = await seed(session)

    response = await client.get(
        f"/api/v1/comparisons/{comparison.id}/report.html", params={"download": "true"}
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "attachment; filename=" in response.headers["content-disposition"]
    assert "visiondiff-demo-mini-" in response.headers["content-disposition"]
    assert response.text.startswith("<!doctype html>")


async def test_the_html_endpoint_renders_inline_by_default(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    """Pressing "Open report" should open it, not drop it in Downloads."""
    comparison = await seed(session)

    response = await client.get(f"/api/v1/comparisons/{comparison.id}/report.html")

    assert response.headers["content-disposition"].startswith("inline;")


async def test_the_json_endpoint_returns_the_document(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    comparison = await seed(session)

    body = (await client.get(f"/api/v1/comparisons/{comparison.id}/report.json")).json()

    assert body["schema_version"] == SCHEMA_VERSION
    assert body["verdict"] == "no_change"
    assert len(body["samples"]) == 4
    assert body["matrix"]["fixed"] == 1


async def test_the_csv_endpoint_is_always_an_attachment(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    """A browser asked to render CSV inline shows a wall of commas."""
    comparison = await seed(session)

    response = await client.get(f"/api/v1/comparisons/{comparison.id}/report.csv")

    assert response.headers["content-type"].startswith("text/csv")
    assert response.headers["content-disposition"].startswith("attachment;")


async def test_exporting_an_unfinished_comparison_is_refused_with_a_remedy(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    comparison = await seed(session, status=ComparisonStatus.FAILED, verdict=None)

    response = await client.get(f"/api/v1/comparisons/{comparison.id}/report.html")

    assert response.status_code == 409
    body = response.json()
    assert body["code"] == "report_not_available"
    assert body["remedy"]


async def test_exporting_a_comparison_that_does_not_exist_is_a_404(
    client: httpx.AsyncClient,
) -> None:
    response = await client.get("/api/v1/comparisons/nope/report.json")

    assert response.status_code == 404
    assert response.json()["code"] == "comparison_not_found"
