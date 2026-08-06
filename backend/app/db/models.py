"""Persistence model.

Table and column names use the canonical vocabulary from ``app.core.glossary``
without exception. Enum values are stored as their string form (not as native DB
enums) so SQLite and Postgres behave identically and adding a variant does not
require a migration on both.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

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
from app.db.base import Base, TimestampMixin, UuidPkMixin


class Dataset(UuidPkMixin, TimestampMixin, Base):
    """A versioned collection of Samples with Ground Truth."""

    __tablename__ = "datasets"
    __table_args__ = (UniqueConstraint("slug", "version", name="uq_datasets_slug_version"),)

    slug: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="")

    #: Task Types present in this Dataset. A Dataset may be mixed; each Sample
    #: carries its own authoritative Task Type.
    task_types: Mapped[list[str]] = mapped_column(JSON, default=list)

    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    license_name: Mapped[str] = mapped_column(String(128), default="unknown")
    license_url: Mapped[str] = mapped_column(String(512), default="")
    attribution: Mapped[str] = mapped_column(Text, default="")
    source_url: Mapped[str] = mapped_column(String(512), default="")

    #: SHA-256 over the manifest and all Sample records. Part of every Fingerprint,
    #: so silently editing Ground Truth invalidates cached Runs instead of
    #: producing an incomparable result.
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)

    is_builtin: Mapped[bool] = mapped_column(default=True)
    thumbnail_path: Mapped[str] = mapped_column(String(512), default="")

    #: Whether this is the version of the slug currently on disk.
    #:
    #: A Dataset row is never deleted, because Runs hold a foreign key to it and
    #: a Report must still describe what it measured. So bumping a version leaves
    #: the previous one in the index, and a lookup by slug alone stops having one
    #: answer — which is exactly how ``ocr-mini`` going to 2.0.0 broke every such
    #: lookup at once. Maintained by :func:`app.datasets.loader.sync_datasets`,
    #: which is the only thing that knows what disk holds.
    is_current: Mapped[bool] = mapped_column(default=True, index=True)

    samples: Mapped[list[Sample]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", lazy="selectin"
    )


class Sample(UuidPkMixin, Base):
    """One unit of work: image(s) + prompt + Ground Truth."""

    __tablename__ = "samples"
    __table_args__ = (
        UniqueConstraint("dataset_id", "external_id", name="uq_samples_dataset_id_external_id"),
    )

    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    #: Stable id within the Dataset, as authored in ``samples.jsonl``.
    external_id: Mapped[str] = mapped_column(String(128), nullable=False)
    ordinal: Mapped[int] = mapped_column(Integer, default=0)

    task_type: Mapped[TaskType] = mapped_column(String(32), nullable=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)

    #: Relative to the Dataset directory. A list because some Task Types compare
    #: several images at once.
    image_paths: Mapped[list[str]] = mapped_column(JSON, default=list)

    #: Shape depends on Task Type: a string for ocr_text, a number for counting,
    #: an object for json_extract, a list of accepted strings for vqa_open.
    ground_truth: Mapped[Any] = mapped_column(JSON, nullable=False)

    #: Choice list for vqa_mcq, ignored otherwise.
    choices: Mapped[list[str] | None] = mapped_column(JSON, default=None)

    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    difficulty: Mapped[str] = mapped_column(String(16), default="")

    dataset: Mapped[Dataset] = relationship(back_populates="samples")
    predictions: Mapped[list[Prediction]] = relationship(
        back_populates="sample", cascade="all, delete-orphan"
    )


class Run(UuidPkMixin, TimestampMixin, Base):
    """One Model executed once over one Dataset."""

    __tablename__ = "runs"
    __table_args__ = (Index("ix_runs_fingerprint_seq", "fingerprint", "run_seq"),)

    #: SHA-256 identity used for caching. Not unique: a forced re-run intentionally
    #: creates another Run with the same Fingerprint and a higher ``run_seq``,
    #: which is what makes run-to-run non-determinism measurable.
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    run_seq: Mapped[int] = mapped_column(Integer, default=1)

    #: The Comparison that *created* this Run, if any. Provenance, not ownership.
    #:
    #: A Run outlives the Comparison it was created for, and can be reused as
    #: either side of any number of later Comparisons — so this cannot be the
    #: link a Comparison reads to find its sides. That link is
    #: ``Comparison.baseline_run_id`` / ``candidate_run_id``, which is why this is
    #: SET NULL rather than CASCADE: deleting a Comparison must leave its
    #: measurements standing.
    comparison_id: Mapped[str | None] = mapped_column(
        ForeignKey("comparisons.id", ondelete="SET NULL"), default=None, index=True
    )
    #: Which side this Run was created as. Also provenance: a Run created
    #: standalone and later reused as a Candidate still has no role here.
    role: Mapped[Role | None] = mapped_column(String(16), default=None)

    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="RESTRICT"), nullable=False, index=True
    )

    # --- Model identity, snapshotted -----------------------------------------
    # Denormalised on purpose: a Model can be deleted from disk and re-downloaded
    # at a different quantisation, and a historical Report must still say exactly
    # what it measured.
    model_key: Mapped[str] = mapped_column(String(256), nullable=False, index=True)
    model_variant: Mapped[str] = mapped_column(String(128), default="")
    model_display_name: Mapped[str] = mapped_column(String(256), default="")
    model_publisher: Mapped[str] = mapped_column(String(128), default="")
    model_architecture: Mapped[str] = mapped_column(String(128), default="")
    model_quantization: Mapped[str] = mapped_column(String(64), default="")
    model_params: Mapped[str] = mapped_column(String(64), default="")
    model_size_bytes: Mapped[int] = mapped_column(Integer, default=0)

    # --- Decode parameters, part of the Fingerprint --------------------------
    temperature: Mapped[float] = mapped_column(Float, default=0.0)
    seed: Mapped[int] = mapped_column(Integer, default=0)
    max_tokens: Mapped[int] = mapped_column(Integer, default=512)
    context_length: Mapped[int] = mapped_column(Integer, default=8192)
    #: The rest of the sampler, stored because it is sent. Omitting these from the
    #: request left them at whatever the local LM Studio defaulted to, which made a
    #: Run unreproducible on another machine and left no record of why.
    top_k: Mapped[int] = mapped_column(Integer, default=0)
    top_p: Mapped[float] = mapped_column(Float, default=1.0)
    min_p: Mapped[float] = mapped_column(Float, default=0.0)
    repeat_penalty: Mapped[float] = mapped_column(Float, default=1.1)
    reasoning_effort: Mapped[ReasoningEffort] = mapped_column(
        String(16), default=ReasoningEffort.DEFAULT
    )
    prompt_template_version: Mapped[int] = mapped_column(Integer, default=1)
    scorer_registry_version: Mapped[int] = mapped_column(Integer, default=1)
    image_normalization_version: Mapped[int] = mapped_column(Integer, default=1)

    status: Mapped[RunStatus] = mapped_column(String(32), default=RunStatus.QUEUED, index=True)
    error_message: Mapped[str] = mapped_column(Text, default="")

    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)

    # --- Scorecard -----------------------------------------------------------
    #: Aggregated metrics, keyed by metric name. Written once at SCORING.
    scorecard: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    mean_score: Mapped[float] = mapped_column(Float, default=0.0)
    pass_count: Mapped[int] = mapped_column(Integer, default=0)
    fail_count: Mapped[int] = mapped_column(Integer, default=0)
    error_count: Mapped[int] = mapped_column(Integer, default=0)

    # --- Performance telemetry ----------------------------------------------
    #: Excludes the discarded warm-up Sample, so first-token cost does not
    #: contaminate the averages.
    total_wall_clock_ms: Mapped[float] = mapped_column(Float, default=0.0)
    mean_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    mean_ttft_ms: Mapped[float] = mapped_column(Float, default=0.0)
    mean_tokens_per_second: Mapped[float] = mapped_column(Float, default=0.0)

    #: Highest VRAM in use on the primary GPU, sampled once per Sample.
    #:
    #: Whole-card usage, not this Model's own allocation — NVML reports the
    #: device, and nothing distinguishes LM Studio's bytes from the desktop
    #: compositor's. Read against ``baseline_vram_bytes`` for the Model's share.
    #: Zero means *not measured*: no NVIDIA driver, or a Run recorded before this
    #: was sampled at all.
    peak_vram_bytes: Mapped[int] = mapped_column(Integer, default=0)
    #: VRAM in use immediately before the Model was loaded, with the card already
    #: cleared. The floor the peak is meaningful against, and what the post-unload
    #: check compares back to.
    baseline_vram_bytes: Mapped[int] = mapped_column(Integer, default=0)

    #: Hardware and software provenance captured at execution time.
    environment: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    dataset: Mapped[Dataset] = relationship()
    predictions: Mapped[list[Prediction]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    comparison: Mapped[Comparison | None] = relationship(
        back_populates="runs", foreign_keys=[comparison_id]
    )


class Prediction(UuidPkMixin, Base):
    """One Model's output for one Sample, plus its Score."""

    __tablename__ = "predictions"
    __table_args__ = (
        UniqueConstraint("run_id", "sample_id", name="uq_predictions_run_id_sample_id"),
    )

    run_id: Mapped[str] = mapped_column(
        ForeignKey("runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sample_id: Mapped[str] = mapped_column(
        ForeignKey("samples.id", ondelete="CASCADE"), nullable=False, index=True
    )

    raw_output: Mapped[str] = mapped_column(Text, default="")
    #: Task-Type-specific extraction from ``raw_output`` (a number, a choice
    #: letter, a parsed JSON object). Kept beside the raw text so the Report can
    #: show both and a disagreement is auditable.
    #:
    #: Explicitly nullable. ``Mapped[Any]`` would infer NOT NULL — ``Any`` is not
    #: ``Optional`` — and a Prediction that could not be parsed at all, or that
    #: failed before inference returned, has nothing to put here.
    parsed_output: Mapped[Any | None] = mapped_column(JSON, default=None, nullable=True)

    score: Mapped[float] = mapped_column(Float, default=0.0)
    outcome: Mapped[ScoreOutcome] = mapped_column(String(8), default=ScoreOutcome.FAIL)
    scorer_name: Mapped[str] = mapped_column(String(64), default="")
    #: Scorer-specific detail, e.g. edit distance for ANLS or per-field hits for F1.
    score_detail: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    judged: Mapped[bool] = mapped_column(default=False)

    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    ttft_ms: Mapped[float] = mapped_column(Float, default=0.0)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    tokens_per_second: Mapped[float] = mapped_column(Float, default=0.0)

    error_message: Mapped[str] = mapped_column(Text, default="")

    run: Mapped[Run] = relationship(back_populates="predictions")
    sample: Mapped[Sample] = relationship(back_populates="predictions")


class Comparison(UuidPkMixin, TimestampMixin, Base):
    """Baseline Run versus Candidate Run over the same Dataset and parameters."""

    __tablename__ = "comparisons"
    __table_args__ = (Index("ix_comparisons_fingerprint_seq", "fingerprint", "run_seq"),)

    #: Combined Fingerprint of both sides. The cache lookup on the New Comparison
    #: screen matches on this.
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    run_seq: Mapped[int] = mapped_column(Integer, default=1)

    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="RESTRICT"), nullable=False, index=True
    )

    #: The two Runs being compared. Either may be a Run this Comparison executed
    #: or one selected from earlier work, and either may be shared with other
    #: Comparisons — so these are references, never ownership.
    #:
    #: SET NULL rather than CASCADE in the other direction too: deleting a Run
    #: leaves the Verdict and the Transitions it produced, which stay true of the
    #: measurements that were taken. The Report then shows the Transition without
    #: the raw answer behind it and says why.
    baseline_run_id: Mapped[str | None] = mapped_column(
        ForeignKey("runs.id", ondelete="SET NULL"), default=None
    )
    candidate_run_id: Mapped[str | None] = mapped_column(
        ForeignKey("runs.id", ondelete="SET NULL"), default=None
    )

    status: Mapped[ComparisonStatus] = mapped_column(
        String(32), default=ComparisonStatus.QUEUED, index=True
    )
    error_message: Mapped[str] = mapped_column(Text, default="")

    # --- Verdict -------------------------------------------------------------
    verdict: Mapped[Verdict | None] = mapped_column(String(16), default=None, index=True)
    #: Candidate mean score minus Baseline mean score.
    score_delta: Mapped[float] = mapped_column(Float, default=0.0)
    #: Bootstrap 95% confidence interval on ``score_delta``. The Verdict is derived
    #: from whether this interval excludes zero, never from the point estimate.
    ci_low: Mapped[float] = mapped_column(Float, default=0.0)
    ci_high: Mapped[float] = mapped_column(Float, default=0.0)
    ci_confidence: Mapped[float] = mapped_column(Float, default=0.95)
    bootstrap_iterations: Mapped[int] = mapped_column(Integer, default=10_000)

    # --- Regression Matrix ---------------------------------------------------
    both_pass_count: Mapped[int] = mapped_column(Integer, default=0)
    both_fail_count: Mapped[int] = mapped_column(Integer, default=0)
    fixed_count: Mapped[int] = mapped_column(Integer, default=0)
    broke_count: Mapped[int] = mapped_column(Integer, default=0)

    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)

    dataset: Mapped[Dataset] = relationship()

    #: Runs this Comparison created. Deliberately *not* cascaded: a measurement
    #: costs minutes of GPU time and is reusable by later Comparisons, so
    #: deleting the Comparison detaches them rather than destroying them.
    runs: Mapped[list[Run]] = relationship(
        back_populates="comparison",
        foreign_keys=[Run.comparison_id],
    )
    sample_diffs: Mapped[list[SampleDiff]] = relationship(
        back_populates="comparison", cascade="all, delete-orphan"
    )
    reports: Mapped[list[Report]] = relationship(
        back_populates="comparison", cascade="all, delete-orphan"
    )


class SampleDiff(UuidPkMixin, Base):
    """Per-Sample Transition between Baseline and Candidate.

    Materialised rather than computed on read, because the Sample Explorer filters
    and sorts on it and the Report must be reproducible from stored data alone.
    """

    __tablename__ = "sample_diffs"
    __table_args__ = (
        UniqueConstraint("comparison_id", "sample_id", name="uq_sample_diffs_comparison_sample"),
        Index("ix_sample_diffs_transition", "comparison_id", "transition"),
    )

    comparison_id: Mapped[str] = mapped_column(
        ForeignKey("comparisons.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sample_id: Mapped[str] = mapped_column(
        ForeignKey("samples.id", ondelete="CASCADE"), nullable=False
    )

    transition: Mapped[Transition] = mapped_column(String(16), nullable=False)
    baseline_score: Mapped[float] = mapped_column(Float, default=0.0)
    candidate_score: Mapped[float] = mapped_column(Float, default=0.0)
    score_delta: Mapped[float] = mapped_column(Float, default=0.0)
    latency_delta_ms: Mapped[float] = mapped_column(Float, default=0.0)

    comparison: Mapped[Comparison] = relationship(back_populates="sample_diffs")
    sample: Mapped[Sample] = relationship()


class Report(UuidPkMixin, TimestampMixin, Base):
    """An exported Comparison Report and its simulated cloud upload state."""

    __tablename__ = "reports"

    comparison_id: Mapped[str] = mapped_column(
        ForeignKey("comparisons.id", ondelete="CASCADE"), nullable=False, index=True
    )
    #: ``html`` | ``json`` | ``csv``
    export_format: Mapped[str] = mapped_column(String(16), default="html")
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    version: Mapped[int] = mapped_column(Integer, default=1)

    # --- Simulated cloud upload ----------------------------------------------
    # Mirrors the shape of a real S3 put so swapping in boto3 is an adapter change
    # rather than a redesign. Always surfaced as SIMULATED in the UI.
    cloud_key: Mapped[str] = mapped_column(String(512), default="")
    cloud_etag: Mapped[str] = mapped_column(String(64), default="")
    cloud_url: Mapped[str] = mapped_column(String(1024), default="")
    uploaded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)

    comparison: Mapped[Comparison] = relationship(back_populates="reports")
