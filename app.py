"""007 — Customer Support Intelligence: Streamlit dashboard.

Run with:  streamlit run app.py
"""

import datetime as dt

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics import (
    PRIORITY_ORDER,
    SLA_HOURS,
    compute_kpis,
    csat_summary,
    filter_tickets,
    load_tickets,
    monthly_volume,
    sla_summary,
)
from model import predict_breach_probability, train_model

st.set_page_config(page_title="007 — Customer Support Intelligence", layout="wide")


@st.cache_data
def get_tickets() -> pd.DataFrame:
    return load_tickets()


@st.cache_resource
def get_model():
    return train_model(get_tickets())


def sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")
    min_date, max_date = df["created_at"].min().date(), df["created_at"].max().date()
    date_range = st.sidebar.date_input(
        "Created between", value=(min_date, max_date), min_value=min_date, max_value=max_date
    )
    start, end = (date_range if isinstance(date_range, tuple) and len(date_range) == 2
                  else (min_date, max_date))

    priorities = st.sidebar.multiselect("Priority", PRIORITY_ORDER, default=PRIORITY_ORDER)
    channels = st.sidebar.multiselect("Channel", sorted(df["channel"].unique()))
    categories = st.sidebar.multiselect("Category", sorted(df["category"].unique()))
    teams = st.sidebar.multiselect("Agent team", sorted(df["agent_team"].unique()))

    return filter_tickets(
        df,
        start=start,
        end=end,
        priorities=priorities,
        channels=channels,
        categories=categories,
        teams=teams,
    )


def render_dashboard(data: pd.DataFrame) -> None:
    kpis = compute_kpis(data)
    cols = st.columns(5)
    cols[0].metric("Tickets", f"{kpis['tickets']:,}")
    cols[1].metric("SLA compliance", f"{kpis['sla_compliance_pct']}%")
    cols[2].metric("Avg resolution (h)", kpis["avg_resolution_hours"])
    cols[3].metric("Avg first response (h)", kpis["avg_first_response_hours"])
    cols[4].metric("Avg CSAT (1–5)", kpis["avg_csat"] if kpis["avg_csat"] is not None else "n/a")

    left, right = st.columns(2)

    with left:
        st.subheader("Monthly ticket volume")
        volume = monthly_volume(data)
        st.plotly_chart(
            px.bar(volume, x="month", y="tickets", labels={"month": "Month", "tickets": "Tickets"}),
            
        )

    with right:
        st.subheader("SLA compliance by priority")
        sla_pri = sla_summary(data, "priority")
        sla_pri["priority"] = pd.Categorical(sla_pri["priority"], PRIORITY_ORDER, ordered=True)
        sla_pri = sla_pri.sort_values("priority")
        fig = px.bar(
            sla_pri,
            x="priority",
            y="sla_compliance_pct",
            text="sla_compliance_pct",
            labels={"priority": "Priority", "sla_compliance_pct": "SLA compliance (%)"},
        )
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(fig)

    left, right = st.columns(2)

    with left:
        st.subheader("Resolution time by category")
        if not data.empty:
            st.plotly_chart(
                px.box(
                    data,
                    x="category",
                    y="resolution_hours",
                    color="priority",
                    category_orders={"priority": PRIORITY_ORDER},
                    labels={"resolution_hours": "Resolution (h)", "category": "Category"},
                ),
                
            )

    with right:
        st.subheader("CSAT distribution")
        rated = data.dropna(subset=["csat_score"])
        if rated.empty:
            st.info("No CSAT responses in the current selection.")
        else:
            st.plotly_chart(
                px.histogram(
                    rated,
                    x="csat_score",
                    nbins=5,
                    labels={"csat_score": "CSAT score", "count": "Responses"},
                ),
                
            )

    st.subheader("Team performance")
    team_table = sla_summary(data, "agent_team").merge(
        csat_summary(data, "agent_team")[["agent_team", "avg_csat", "response_rate_pct"]],
        on="agent_team",
        how="left",
    )
    st.dataframe(team_table, hide_index=True)

    with st.expander("Raw ticket data"):
        st.dataframe(data.drop(columns=["month", "sla_met"]), hide_index=True)
        st.download_button(
            "Download filtered CSV",
            data.drop(columns=["month", "sla_met"]).to_csv(index=False).encode("utf-8"),
            file_name="filtered_tickets.csv",
            mime="text/csv",
        )


def render_predictor(df: pd.DataFrame) -> None:
    pipeline, metrics = get_model()

    st.subheader("Model performance (held-out 25%)")
    a, b, c = st.columns(3)
    a.metric("ROC-AUC", metrics["roc_auc"])
    b.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    c.metric("Historical breach rate", f"{metrics['baseline_breach_rate']:.1%}")

    st.subheader("Predict SLA breach for a new ticket")
    with st.form("predict"):
        col1, col2, col3 = st.columns(3)
        priority = col1.selectbox("Priority", PRIORITY_ORDER, index=2)
        channel = col2.selectbox("Channel", sorted(df["channel"].unique()))
        category = col3.selectbox("Category", sorted(df["category"].unique()))
        col4, col5, col6 = st.columns(3)
        tier = col4.selectbox("Customer tier", sorted(df["customer_tier"].unique()))
        team = col5.selectbox("Agent team", sorted(df["agent_team"].unique()))
        created = col6.date_input("Created on", value=dt.date.today())
        submitted = st.form_submit_button("Predict")

    if submitted:
        ticket = {
            "channel": channel,
            "category": category,
            "priority": priority,
            "customer_tier": tier,
            "agent_team": team,
            "sla_hours": SLA_HOURS[priority],
            "created_at": pd.Timestamp(created) + pd.Timedelta(hours=9),
        }
        prob = predict_breach_probability(pipeline, ticket)
        risk = "High" if prob >= 0.6 else "Medium" if prob >= 0.3 else "Low"
        st.metric(f"Breach probability ({risk} risk)", f"{prob:.1%}")
        st.caption(f"SLA target for {priority} priority: {SLA_HOURS[priority]} hours.")


def main() -> None:
    st.title("007 — Customer Support Intelligence")
    st.caption("Ticket performance, SLA compliance, customer satisfaction, and ML-based breach prediction.")

    data = get_tickets()
    filtered = sidebar_filters(data)

    if filtered.empty:
        st.warning("No tickets match the selected filters.")
        return

    dashboard_tab, ml_tab = st.tabs(["Dashboard", "SLA breach prediction"])
    with dashboard_tab:
        render_dashboard(filtered)
    with ml_tab:
        render_predictor(data)


main()
