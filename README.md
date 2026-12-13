# 007 — Customer Support Intelligence 

An interactive Python-based customer support analytics platform that tracks ticket performance, SLA compliance, customer satisfaction, resolution times, and predicts SLA breaches using Machine Learning.

## Overview

Customer Support Intelligence is a data analytics and machine learning project designed to help organizations understand and improve their customer support operations.

The platform analyzes customer support tickets, monitors service-level agreements (SLAs), evaluates team performance, tracks customer satisfaction, and identifies potential service issues.

## Key Features

- Customer support ticket analysis
- SLA breach monitoring
- Customer satisfaction analysis
- Average resolution time tracking
- Interactive analytics dashboard
- Monthly ticket volume analysis
- Machine learning-based SLA breach classification
- Interactive filtering and reporting

## Technologies

Python, Pandas, Streamlit, Plotly, Scikit-learn and Machine Learning.

## Objective

Transform customer support data into actionable business insights to improve service quality, operational efficiency, and customer experience.

## Project structure

```
007-customer-support-intelligence/
├── app.py                 # Streamlit dashboard (entry point)
├── analytics.py           # KPIs, filters and aggregations (no UI code)
├── model.py               # SLA breach classifier: features, training, prediction
├── generate_data.py       # Builds the synthetic 500-ticket dataset
├── data/
│   └── support_tickets.csv
├── tests/
│   ├── test_analytics.py
│   └── test_model.py
├── requirements.txt
└── pytest.ini
```

## Dataset

The project ships with **500 synthetic customer support tickets** in `data/support_tickets.csv`. Each row is one ticket:

| Column | Description |
|---|---|
| `ticket_id` | Unique ID (`TCK-1000` …) |
| `created_at` | Ticket creation timestamp |
| `channel` | Email, Chat, Phone, Social Media, Web Form |
| `category` | Billing, Technical, Account Access, Shipping, Product Question, Refund |
| `priority` | Urgent, High, Medium, Low |
| `customer_tier` | Standard, Premium, Enterprise |
| `agent_team` | Tier 1 Support, Tier 2 Support, Billing Desk, Tech Specialists |
| `first_response_hours` | Time to first agent reply |
| `resolution_hours` | Time to resolve the ticket |
| `sla_hours` | SLA target for the ticket's priority (Urgent 4h, High 8h, Medium 24h, Low 72h) |
| `sla_breached` | `True` when `resolution_hours > sla_hours` |
| `reopened` | Whether the ticket was reopened |
| `csat_score` | Customer satisfaction, 1–5 (blank if the customer did not respond) |

To regenerate the data (reproducible with the default seed):

```bash
python generate_data.py                       # 500 rows, seed 42
python generate_data.py --rows 2000 --seed 7  # custom size
```

## Machine learning

The SLA breach classifier is a scikit-learn pipeline: one-hot encoded categorical features plus a Random Forest with balanced class weights.

- **Inputs** are only known at ticket creation (channel, category, priority, customer tier, agent team, SLA target, creation hour and weekday). Resolution data is excluded to avoid leakage.
- **Evaluation** uses a stratified 75/25 train/test split and reports ROC-AUC, accuracy and a per-class classification report.
- **Use** the "SLA breach prediction" tab in the app to score a new ticket and see its breach risk.

## Getting started

Requires Python 3.9+.

```bash
git clone https://github.com/Purushothamv33/007-customer-support-intelligence.git
cd 007-customer-support-intelligence
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

The dashboard opens at `http://localhost:8501`.

## Running the tests

```bash
pytest
```

## Dashboard

- **Sidebar filters:** created date range, priority, channel, category and agent team.
- **KPI row:** ticket count, SLA compliance, average resolution and first-response times, average CSAT.
- **Charts:** monthly volume, SLA compliance by priority, resolution time by category and priority, CSAT distribution.
- **Team performance table** with SLA compliance, resolution time, CSAT and survey response rate.
- **Raw data viewer** with a CSV download of the filtered tickets.

## Author

Purushotham — freelance web developer and AI automation specialist.
