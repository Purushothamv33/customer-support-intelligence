"""Generate the 500-record synthetic customer support dataset. 

Usage:
    python generate_data.py                 # writes data/support_tickets.csv
    python generate_data.py --rows 1000 --seed 7 --out my.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analytics import SLA_HOURS

DEFAULT_OUT = Path(__file__).resolve().parent / "data" / "support_tickets.csv"

CHANNELS = ["Email", "Chat", "Phone", "Social Media", "Web Form"]
CHANNEL_P = [0.35, 0.30, 0.15, 0.08, 0.12]

CATEGORIES = ["Billing", "Technical", "Account Access", "Shipping", "Product Question", "Refund"]
CATEGORY_P = [0.22, 0.25, 0.15, 0.13, 0.15, 0.10]
CATEGORY_FACTOR = {
    "Billing": 1.0,
    "Technical": 1.5,
    "Account Access": 0.7,
    "Shipping": 1.1,
    "Product Question": 0.6,
    "Refund": 1.3,
}

PRIORITIES = ["Urgent", "High", "Medium", "Low"]
PRIORITY_P = [0.08, 0.22, 0.45, 0.25]
BASE_RESOLUTION_HOURS = {"Urgent": 3, "High": 6, "Medium": 14, "Low": 36}
FIRST_RESPONSE_SCALE = {"Urgent": 0.5, "High": 1.0, "Medium": 2.0, "Low": 4.0}

TEAMS = ["Tier 1 Support", "Tier 2 Support", "Billing Desk", "Tech Specialists"]
TEAM_P = [0.40, 0.25, 0.20, 0.15]
TEAM_FACTOR = {"Tier 1 Support": 1.2, "Tier 2 Support": 0.9, "Billing Desk": 1.0, "Tech Specialists": 0.8}

TIERS = ["Standard", "Premium", "Enterprise"]
TIER_P = [0.60, 0.30, 0.10]

START = pd.Timestamp("2026-01-01")
DAYS_SPAN = 333  # through late November 2026


def generate_tickets(n: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    offsets = pd.to_timedelta(
        rng.integers(0, DAYS_SPAN * 24 * 60, size=n), unit="m"
    )
    created_at = pd.Series(START + offsets).sort_values().reset_index(drop=True)

    channel = rng.choice(CHANNELS, size=n, p=CHANNEL_P)
    category = rng.choice(CATEGORIES, size=n, p=CATEGORY_P)
    priority = rng.choice(PRIORITIES, size=n, p=PRIORITY_P)
    tier = rng.choice(TIERS, size=n, p=TIER_P)
    team = rng.choice(TEAMS, size=n, p=TEAM_P)

    noise = rng.lognormal(mean=0.0, sigma=0.45, size=n)
    tier_factor = np.where(tier == "Enterprise", 0.85, 1.0)
    resolution = (
        np.array([BASE_RESOLUTION_HOURS[p] for p in priority])
        * np.array([CATEGORY_FACTOR[c] for c in category])
        * np.array([TEAM_FACTOR[t] for t in team])
        * tier_factor
        * noise
    )
    resolution = np.round(resolution, 2)

    first_response = rng.exponential(
        scale=np.array([FIRST_RESPONSE_SCALE[p] for p in priority])
    )
    first_response = np.round(np.minimum(np.maximum(first_response, 0.1), resolution), 2)

    sla_hours = np.array([SLA_HOURS[p] for p in priority])
    breached = resolution > sla_hours

    reopen_prob = np.where(breached, 0.08, 0.03)
    reopened = rng.random(n) < reopen_prob

    # Roughly 60% of customers answer the survey. Breaches and reopens lower the score.
    rated = rng.random(n) < 0.60
    csat_mean = np.where(breached, 2.8, 4.2) - np.where(reopened, 0.5, 0.0)
    csat = np.clip(np.round(rng.normal(csat_mean, 0.9)), 1, 5)
    csat = pd.Series(np.where(rated, csat, np.nan)).astype("Int64")

    return pd.DataFrame(
        {
            "ticket_id": [f"TCK-{1000 + i}" for i in range(n)],
            "created_at": created_at.dt.strftime("%Y-%m-%d %H:%M"),
            "channel": channel,
            "category": category,
            "priority": priority,
            "customer_tier": tier,
            "agent_team": team,
            "first_response_hours": first_response,
            "resolution_hours": resolution,
            "sla_hours": sla_hours,
            "sla_breached": breached,
            "reopened": reopened,
            "csat_score": csat,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    df = generate_tickets(args.rows, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} tickets to {args.out}")


if __name__ == "__main__":
    main()
