"""dataset is_current

Marks which version of a slug is the one on disk.

A Dataset row is never deleted — Runs hold a foreign key to it, and a Report has
to keep describing what it measured — so bumping a version leaves the previous
one in the index. Every lookup by slug alone then has two answers, which is how
widening ``ocr-mini`` to 2.0.0 turned the Compare screen into a 500 with
``MultipleResultsFound`` behind it.

``server_default`` is not decoration here. The column is ``NOT NULL`` and this
runs against tables that already have rows; without a default the ``ALTER`` has
nothing to write into them and fails. True is the right value to backfill,
because before this column existed there was exactly one row per slug and it was
by definition the current one. The first sync after start-up then corrects any
slug that really does have two, which is the only place that knows what disk
holds.

Revision ID: 57f158e7ea05
Revises: 265b8f98bd8f
Created: 2026-08-06 14:33:50.673700
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "57f158e7ea05"
down_revision: str | None = "265b8f98bd8f"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("datasets", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("is_current", sa.Boolean(), nullable=False, server_default=sa.true())
        )
        batch_op.create_index(batch_op.f("ix_datasets_is_current"), ["is_current"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("datasets", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_datasets_is_current"))
        batch_op.drop_column("is_current")
