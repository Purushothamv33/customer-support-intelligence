"""Machine learning: predict whether a ticket will breach its SLA. 

Only features known at ticket creation are used, so the model can be applied
to new tickets before they are resolved (no target leakage).
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL = ["channel", "category", "priority", "customer_tier", "agent_team"]
TARGET = "sla_breached"
RANDOM_STATE = 42


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw ticket columns into model features."""
    return pd.DataFrame(
        {
            "channel": df["channel"].astype(str),
            "category": df["category"].astype(str),
            "priority": df["priority"].astype(str),
            "customer_tier": df["customer_tier"].astype(str),
            "agent_team": df["agent_team"].astype(str),
            "sla_hours": df["sla_hours"].astype(float),
            "created_hour": pd.to_datetime(df["created_at"]).dt.hour,
            "created_weekday": pd.to_datetime(df["created_at"]).dt.dayofweek,
        },
        index=df.index,
    )


def build_pipeline() -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough",
    )
    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def train_model(df: pd.DataFrame, test_size: float = 0.25):
    """Fit the pipeline on a stratified split and return (pipeline, metrics)."""
    X = build_features(df)
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    pipeline = build_pipeline().fit(X_train, y_train)

    proba = pipeline.predict_proba(X_test)[:, 1]
    predicted = (proba >= 0.5).astype(int)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predicted)), 3),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 3),
        "test_size": int(len(y_test)),
        "baseline_breach_rate": round(float(y.mean()), 3),
        "report": classification_report(
            y_test, predicted, output_dict=True, zero_division=0
        ),
    }
    return pipeline, metrics


def predict_breach_probability(pipeline: Pipeline, ticket: dict) -> float:
    """Probability (0-1) that a single new ticket breaches its SLA."""
    frame = pd.DataFrame([ticket])
    return float(pipeline.predict_proba(build_features(frame))[:, 1][0])
