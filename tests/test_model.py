import pandas as pd

from analytics import prepare_tickets
from generate_data import generate_tickets
from model import build_features, predict_breach_probability, train_model


def _tickets(n=400, seed=3):
    return prepare_tickets(generate_tickets(n=n, seed=seed))


def test_features_exclude_target_and_resolution():
    features = build_features(_tickets(n=50))
    assert "sla_breached" not in features.columns
    assert "resolution_hours" not in features.columns
    assert "csat_score" not in features.columns


def test_model_trains_and_beats_chance():
    _, metrics = train_model(_tickets())
    assert metrics["roc_auc"] > 0.6
    assert 0 <= metrics["accuracy"] <= 1
    assert "report" in metrics


def test_single_prediction_is_probability():
    df = _tickets()
    pipeline, _ = train_model(df)
    ticket = {
        "channel": "Email",
        "category": "Technical",
        "priority": "Urgent",
        "customer_tier": "Enterprise",
        "agent_team": "Tech Specialists",
        "sla_hours": 4,
        "created_at": pd.Timestamp("2026-06-15 09:00"),
    }
    prob = predict_breach_probability(pipeline, ticket)
    assert 0.0 <= prob <= 1.0
