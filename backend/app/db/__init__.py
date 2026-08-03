"""Database package.

Importing :mod:`app.db.models` here is load-bearing, not cosmetic: SQLAlchemy only
knows about a table once its class body has executed. Without this import,
``Base.metadata`` is empty and ``create_all`` / Alembic autogenerate silently do
nothing at all.
"""

from __future__ import annotations

from app.db import models as models
from app.db.base import Base

__all__ = ["Base"]
