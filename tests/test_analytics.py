import pandas as pd
import pytest

from analytics import (
    compute_kpis,
    csat_summary,
    filter_tickets,
    monthly_volume,
    prepare_tickets,
    sla_summary,
)
from generate_data import generate_tickets


@pytest.fixture
def tickets():
    return prepare_tickets(generate_tickets(n=120, seed=1))


def test_prepare_adds_derived_columns(tickets):
    assert {"month", "sla_met"}.issubset(tickets.columns)
    assert pd.api.types.is_datetime64_any_dtype(tickets["created_at"])
    assert (tickets["sla_met"] == ~tickets["sla_breached"]).all()


def test_prepare_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        prepare_tickets(pd.DataFrame({"ticket_id": [1]}))


def test_kpis_match_manual_calculation(tickets):
    kpis = compute_kpis(tickets)
    assert kpis["tickets"] == len(tickets)
    assert kpis["sla_compliance_pct"] == round((~tickets["sla_breached"]).mean() * 100, 1)
    assert kpis["avg_resolution_hours"] == round(tickets["resolution_hours"].mean(), 2)


def test_kpis_empty_frame(tickets):
    kpis = compute_kpis(tickets.iloc[0:0])
    assert kpis["tickets"] == 0
    assert kpis["avg_csat"] is None


def test_filter_by_priority_and_date(tickets):
    urgent = filter_tickets(tickets, priorities=["Urgent"])
    assert (urgent["priority"] == "Urgent").all()

    first_month = tickets["created_at"].min().to_period("M").to_timestamp()
    last_day = first_month + pd.offsets.MonthEnd(0)
    in_month = filter_tickets(tickets, start=first_month, end=last_day)
    assert in_month["created_at"].between(first_month, last_day + pd.Timedelta(days=1)).all()


def test_monthly_volume_sums_to_total(tickets):
    volume = monthly_volume(tickets)
    assert volume["tickets"].sum() == len(tickets)


def test_sla_summary_covers_all_priorities(tickets):
    summary = sla_summary(tickets, "priority")
    assert summary["tickets"].sum() == len(tickets)
    assert summary["sla_compliance_pct"].between(0, 100).all()


def test_csat_response_rate_bounds(tickets):
    summary = csat_summary(tickets, "agent_team")
    assert summary["response_rate_pct"].between(0, 100).all()
