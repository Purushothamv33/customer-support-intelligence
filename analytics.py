"""Core analytics for the Customer Support Intelligence project.

All KPI and aggregation logic lives here so it can be unit-tested without Streamlit.
"""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent / "data" / "support_tickets.csv"

PRIORITY_ORDER = ["Urgent", "High", "Medium", "Low"]

# Contractual resolution targets (hours) by priority.
SLA_HOURS = {"Urgent": 4, "High": 8, "Medium": 24, "Low": 72}

REQUIRED_COLUMNS = [
    "ticket_id",
    "created_at",
    "channel",
    "category",
    "priority",
    "customer_tier",
    "agent_team",
    "first_response_hours",
    "resolution_hours",
    "sla_hours",
    "sla_breached",
    "reopened",
    "csat_score",
]


def prepare_tickets(df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns, parse types and add derived columns."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    out["created_at"] = pd.to_datetime(out["created_at"])
    out["sla_breached"] = out["sla_breached"].astype(bool)
    out["reopened"] = out["reopened"].astype(bool)
    out["csat_score"] = pd.to_numeric(out["csat_score"], errors="coerce")
    out["month"] = out["created_at"].dt.to_period("M").dt.to_timestamp()
    out["sla_met"] = ~out["sla_breached"]
    return out


def load_tickets(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the ticket CSV and prepare it for analysis."""
    return prepare_tickets(pd.read_csv(path))


def filter_tickets(
    df: pd.DataFrame,
    start=None,
    end=None,
    priorities=None,
    channels=None,
    categories=None,
    teams=None,
) -> pd.DataFrame:
    """Return the subset of tickets matching every supplied filter.

    A filter left as None (or an empty list) is not applied.
    """
    mask = pd.Series(True, index=df.index)
    if start is not None:
        mask &= df["created_at"] >= pd.Timestamp(start)
    if end is not None:
        # Include the whole end day.
        mask &= df["created_at"] < pd.Timestamp(end) + pd.Timedelta(days=1)
    if priorities:
        mask &= df["priority"].isin(priorities)
    if channels:
        mask &= df["channel"].isin(channels)
    if categories:
        mask &= df["category"].isin(categories)
    if teams:
        mask &= df["agent_team"].isin(teams)
    return df[mask].copy()


def compute_kpis(df: pd.DataFrame) -> dict:
    """Headline metrics for a set of tickets."""
    if df.empty:
        return {
            "tickets": 0,
            "avg_first_response_hours": 0.0,
            "avg_resolution_hours": 0.0,
            "sla_compliance_pct": 0.0,
            "avg_csat": None,
        }
    rated = df["csat_score"].dropna()
    return {
        "tickets": int(len(df)),
        "avg_first_response_hours": round(float(df["first_response_hours"].mean()), 2),
        "avg_resolution_hours": round(float(df["resolution_hours"].mean()), 2),
        "sla_compliance_pct": round(float(df["sla_met"].mean()) * 100, 1),
        "avg_csat": round(float(rated.mean()), 2) if not rated.empty else None,
    }


def monthly_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Ticket count per calendar month."""
    return (
        df.groupby("month")
        .size()
        .rename("tickets")
        .reset_index()
        .sort_values("month")
    )


def sla_summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """SLA compliance and resolution time grouped by a column."""
    summary = df.groupby(by).agg(
        tickets=("ticket_id", "count"),
        sla_compliance_pct=("sla_met", lambda s: round(float(s.mean()) * 100, 1)),
        avg_resolution_hours=("resolution_hours", "mean"),
        avg_first_response_hours=("first_response_hours", "mean"),
    )
    return summary.round(2).reset_index()


def csat_summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Average CSAT and survey response count grouped by a column."""
    summary = df.groupby(by).agg(
        avg_csat=("csat_score", "mean"),
        rated_tickets=("csat_score", "count"),
        tickets=("ticket_id", "count"),
    )
    summary["response_rate_pct"] = (summary["rated_tickets"] / summary["tickets"] * 100).round(1)
    return summary.round(2).reset_index()
