"""Prediction history storage, used by both the API and the web page.

Set ``DATABASE_URL`` to change the database. The default is a SQLite file in
the project folder.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from ml.predict import PROJECT_ROOT

DEFAULT_URL = f"sqlite:///{(PROJECT_ROOT / 'churn_predictions.db').as_posix()}"
DATABASE_URL = os.getenv("DATABASE_URL") or DEFAULT_URL

# FastAPI and Streamlit serve requests from several threads.
_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=_connect_args)


class Base(DeclarativeBase):
    pass


class PredictionLog(Base):
    """One saved prediction."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None)
    )
    churn_probability: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String(10))
    will_churn: Mapped[bool] = mapped_column(Boolean)
    reasons: Mapped[list] = mapped_column(JSON)
    customer: Mapped[dict] = mapped_column(JSON)


def init_db() -> None:
    """Create the table if it does not exist."""
    Base.metadata.create_all(engine)


def save_prediction(customer: dict[str, Any], result: dict[str, Any]) -> int:
    """Save one prediction and return its ID."""
    with Session(engine) as session:
        row = PredictionLog(customer=customer, **result)
        session.add(row)
        session.commit()
        return row.id


def recent_predictions(limit: int = 20) -> list[dict[str, Any]]:
    """Return saved predictions, newest first."""
    with Session(engine) as session:
        rows = session.scalars(select(PredictionLog).order_by(PredictionLog.id.desc()).limit(limit))
        return [
            {
                "id": row.id,
                "created_at": row.created_at.replace(tzinfo=timezone.utc),
                "churn_probability": row.churn_probability,
                "risk_level": row.risk_level,
                "will_churn": row.will_churn,
                "reasons": row.reasons,
                "customer": row.customer,
            }
            for row in rows
        ]


def database_is_ready() -> bool:
    """Return whether the prediction table can be read."""
    try:
        recent_predictions(limit=1)
    except Exception:  # Any failure means the service is not healthy.
        return False
    return True
