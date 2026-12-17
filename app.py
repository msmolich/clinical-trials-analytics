"""Clinical Trials Intelligence & Termination Risk Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics import (
    get_overview_kpis,
    load_named_queries,
    run_query,
    search_trials,
)
from src.etl import DEFAULT_DB_PATH, THERAPEUTIC_AREAS, ingest
from src.model import (
    build_inference_record,
    predict_termination_risk,
    train_and_benchmark,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DB_PATH = (
    DEFAULT_DB_PATH
    if Path(DEFAULT_DB_PATH).is_absolute()
    else PROJECT_ROOT / DEFAULT_DB_PATH
)
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "termination_risk_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"

PHASE_ORDER = [
    "PHASE1",
    "PHASE1/PHASE2",
    "PHASE2",
    "PHASE2/PHASE3",
    "PHASE3",
    "PHASE4",
    "NOT_APPLICABLE",
]

st.set_page_config(
    page_title="Clinical Trials Intelligence Platform",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def ensure_database(db_path: Path) -> None:
    """Auto-ingest the SQLite database on first launch if missing."""
    if not db_path.exists():
        with st.spinner(
            "Database not found. Ingesting ClinicalTrials.gov v2 data on first launch..."
        ):
            ingest(db_path)


def load_metrics(metrics_path: Path) -> Dict[str, Any] | None:
    """Load saved ML benchmark metrics JSON if available."""
    if not metrics_path.exists():
        return None
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _sort_phases(phases: List[str]) -> List[str]:
    order_map = {phase: idx for idx, phase in enumerate(PHASE_ORDER)}
    return sorted(phases, key=lambda p: (order_map.get(p, 99), p))


def render_overview_tab(db_path: Path) -> None:
    """Tab 1: Overview KPIs, Phase Funnel, and Industry vs. Academic attrition."""
    kpis = get_overview_kpis(db_path)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Trials", f"{kpis['total_trials']:,}")
    c2.metric("Actively Recruiting", f"{kpis['recruiting_trials']:,}")
    c3.metric(
        "Resolved Termination Rate",
        f"{kpis['overall_termination_rate_pct']:.1f}%",
        help="Percentage of resolved trials (COMPLETED, TERMINATED, WITHDRAWN) that terminated or withdrew.",
    )
    c4.metric("NC / RTP Trials", f"{kpis['nc_trials']:,}")
    c5.metric(
        "Total Enrollment",
        f"{kpis['total_enrollment']:,}",
        delta=f"Avg {kpis['avg_enrollment']:.1f}/trial",
    )

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("Trial Volume by Phase")
        phase_rows = kpis.get("phase_breakdown") or []
        if phase_rows:
            phase_df = pd.DataFrame(phase_rows)
            ordered = _sort_phases(phase_df["phase"].tolist())
            phase_df["phase"] = pd.Categorical(
                phase_df["phase"], categories=ordered, ordered=True
            )
            phase_df = phase_df.sort_values("phase")
            fig_funnel = px.funnel(
                phase_df,
                x="trial_count",
                y="phase",
                color="phase",
                title="Clinical Trial Pipeline Funnel",
                labels={"trial_count": "Trial Count", "phase": "Phase"},
            )
            fig_funnel.update_layout(showlegend=False, height=420)
            st.plotly_chart(fig_funnel, use_container_width=True)
        else:
            st.info("No phase breakdown records available.")

    with right:
        st.subheader("Industry vs. Academic Termination Rate by Phase")
        attrition_rows = run_query(db_path, "phase_attrition_by_sponsor")
        if attrition_rows:
            attr_df = pd.DataFrame(attrition_rows)
            attr_df["sponsor_group"] = attr_df["sponsor_class"].apply(
                lambda s: "Industry" if s == "INDUSTRY" else "Academic / Non-Industry"
            )
            grouped = (
                attr_df.groupby(["phase", "sponsor_group"], as_index=False)
                .agg(
                    terminated_count=("terminated_count", "sum"),
                    total_resolved=("total_resolved", "sum"),
                )
            )
            grouped["termination_rate_pct"] = (
                100.0
                * grouped["terminated_count"]
                / grouped["total_resolved"].replace(0, pd.NA)
            ).fillna(0.0).round(2)
            ordered = _sort_phases(grouped["phase"].unique().tolist())
            fig_attr = px.bar(
                grouped,
                x="phase",
                y="termination_rate_pct",
                color="sponsor_group",
                barmode="group",
                category_orders={"phase": ordered},
                hover_data=["terminated_count", "total_resolved"],
                title="Termination / Withdrawal Rate (%) on Resolved Studies",
                labels={
                    "phase": "Trial Phase",
                    "termination_rate_pct": "Termination Rate (%)",
                    "sponsor_group": "Sponsor Type",
                },
            )
            fig_attr.update_layout(height=420, legend_title_text="Sponsor Group")
            st.plotly_chart(fig_attr, use_container_width=True)
        else:
            st.info("No resolved trial attrition data available.")


def render_explorer_tab(db_path: Path) -> None:
    """Tab 2: Trial Explorer with multi-facet filters, geographic map, and NCT links."""
    st.subheader("Filter Clinical Trials & Research Sites")

    all_rows = search_trials(db_path, limit=1000)
    all_df = pd.DataFrame(all_rows) if all_rows else pd.DataFrame()

    area_options = ["All"] + sorted(
        all_df["therapeutic_area"].dropna().unique().tolist()
        if not all_df.empty
        else list(THERAPEUTIC_AREAS.keys())
    )
    phase_options = ["All"] + _sort_phases(
        all_df["phase"].dropna().unique().tolist()
        if not all_df.empty
        else PHASE_ORDER
    )
    status_options = ["All"] + sorted(
        all_df["overall_status"].dropna().unique().tolist()
        if not all_df.empty
        else ["RECRUITING", "COMPLETED", "TERMINATED", "WITHDRAWN"]
    )
    sponsor_options = ["All"] + sorted(
        all_df["sponsor_class"].dropna().unique().tolist()
        if not all_df.empty
        else ["INDUSTRY", "NIH", "OTHER"]
    )

    f1, f2, f3, f4 = st.columns(4)
    selected_area = f1.selectbox("Therapeutic Area", area_options)
    selected_phase = f2.selectbox("Phase", phase_options)
    selected_status = f3.selectbox("Overall Status", status_options)
    selected_sponsor = f4.selectbox("Sponsor Class", sponsor_options)

    s1, s2 = st.columns([3, 1])
    search_text = s1.text_input(
        "Search NCT ID, Title, Sponsor, or Condition",
        placeholder="e.g., Duke, Pembrolizumab, NSCLC, NCT...",
    )
    nc_only = s2.toggle("NC / RTP Only", value=False)

    filtered = search_trials(
        db_path,
        therapeutic_area=None if selected_area == "All" else selected_area,
        phase=None if selected_phase == "All" else selected_phase,
        status=None if selected_status == "All" else selected_status,
        sponsor_class=None if selected_sponsor == "All" else selected_sponsor,
        nc_only=nc_only,
        search=search_text,
        limit=250,
    )

    st.caption(f"Showing {len(filtered)} matching trials (max 250).")

    if not filtered:
        st.warning("No trials matched the selected filters.")
        return

    df = pd.DataFrame(filtered)
    df["study_url"] = df["nct_id"].map(
        lambda nct: f"https://clinicaltrials.gov/study/{nct}"
    )

    map_df = df.dropna(subset=["latitude", "longitude"]).copy()
    if not map_df.empty:
        center = (
            {"lat": 35.85, "lon": -78.90}
            if nc_only
            else {"lat": float(map_df["latitude"].mean()), "lon": float(map_df["longitude"].mean())}
        )
        zoom = 6.5 if nc_only else 3.0
        map_kwargs = dict(
            lat="latitude",
            lon="longitude",
            color="overall_status",
            hover_name="nct_id",
            hover_data={
                "brief_title": True,
                "facility": True,
                "city": True,
                "state": True,
                "therapeutic_area": True,
                "phase": True,
                "sponsor_name": True,
                "latitude": False,
                "longitude": False,
            },
            zoom=zoom,
            center=center,
            title="Primary Trial Site Geographic Distribution",
            height=460,
        )
        if hasattr(px, "scatter_map"):
            fig_map = px.scatter_map(map_df, map_style="open-street-map", **map_kwargs)
        else:
            fig_map = px.scatter_mapbox(map_df, mapbox_style="open-street-map", **map_kwargs)
        fig_map.update_traces(marker={"size": 10, "opacity": 0.85})
        fig_map.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.info("No geocoded site coordinates available for the current filter selection.")

    display_cols = [
        "study_url",
        "brief_title",
        "therapeutic_area",
        "phase",
        "overall_status",
        "sponsor_name",
        "sponsor_class",
        "enrollment_count",
        "facility",
        "city",
        "state",
    ]
    available_cols = [c for c in display_cols if c in df.columns]
    st.dataframe(
        df[available_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "study_url": st.column_config.LinkColumn(
                "NCT Study Link",
                display_text=r"https://clinicaltrials\.gov/study/([A-Za-z0-9]+)",
            ),
            "enrollment_count": st.column_config.NumberColumn(
                "Enrollment", format="%d"
            ),
        },
    )


def render_sql_lab_tab(db_path: Path) -> None:
    """Tab 3: SQL Analytics Lab displaying the 4 analytical queries and charts."""
    st.subheader("SQL Analytics Lab")
    st.caption(
        "Live query execution against SQLite using CTEs, conditional aggregation, DENSE_RANK(), and 3-year rolling window functions."
    )

    queries = load_named_queries()

    # 1. Phase Attrition by Sponsor
    st.markdown("### 1. Phase Attrition by Sponsor Class")
    df_attr = pd.DataFrame(run_query(db_path, "phase_attrition_by_sponsor"))
    if not df_attr.empty:
        fig1 = px.bar(
            df_attr,
            x="phase",
            y="termination_rate_pct",
            color="sponsor_class",
            barmode="group",
            category_orders={"phase": _sort_phases(df_attr["phase"].unique().tolist())},
            hover_data=["total_resolved", "completed_count", "terminated_count"],
            title="Termination Rate (%) by Phase & Sponsor Class",
        )
        st.plotly_chart(fig1, use_container_width=True)
        st.dataframe(df_attr, use_container_width=True, hide_index=True)
    with st.expander("View SQL Query"):
        st.code(queries.get("phase_attrition_by_sponsor", ""), language="sql")

    st.divider()

    # 2. Top Sponsors by Therapeutic Area
    st.markdown("### 2. Top Sponsors by Therapeutic Area (`DENSE_RANK`)")
    df_sponsors = pd.DataFrame(run_query(db_path, "top_sponsors_by_area"))
    if not df_sponsors.empty:
        fig2 = px.bar(
            df_sponsors,
            x="trial_count",
            y="sponsor_name",
            color="therapeutic_area",
            orientation="h",
            hover_data=["area_rank", "sponsor_class", "total_enrollment"],
            title="Top 5 Sponsors per Therapeutic Area",
        )
        fig2.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig2, use_container_width=True)
        st.dataframe(df_sponsors, use_container_width=True, hide_index=True)
    with st.expander("View SQL Query"):
        st.code(queries.get("top_sponsors_by_area", ""), language="sql")

    st.divider()

    # 3. Enrollment Trends Rolling
    st.markdown("### 3. Enrollment Trends & 3-Year Rolling Average")
    df_trends = pd.DataFrame(run_query(db_path, "enrollment_trends_rolling"))
    if not df_trends.empty:
        fig3 = go.Figure()
        fig3.add_trace(
            go.Bar(
                x=df_trends["start_year"],
                y=df_trends["avg_enrollment"],
                name="Annual Avg Enrollment",
                opacity=0.65,
            )
        )
        fig3.add_trace(
            go.Scatter(
                x=df_trends["start_year"],
                y=df_trends["rolling_3yr_avg_enrollment"],
                name="3-Year Rolling Avg",
                mode="lines+markers",
                line={"width": 3},
            )
        )
        fig3.update_layout(
            title="Mean Enrollment vs. 3-Year Rolling Average (2015–2026)",
            xaxis_title="Start Year",
            yaxis_title="Mean Enrollment",
        )
        st.plotly_chart(fig3, use_container_width=True)
        st.dataframe(df_trends, use_container_width=True, hide_index=True)
    with st.expander("View SQL Query"):
        st.code(queries.get("enrollment_trends_rolling", ""), language="sql")

    st.divider()

    # 4. NC/RTP Site Leaderboard
    st.markdown("### 4. NC / Research Triangle Park (RTP) Site Leaderboard")
    df_nc = pd.DataFrame(run_query(db_path, "nc_rtp_site_leaderboard"))
    if not df_nc.empty:
        top_nc = df_nc.head(15).copy()
        top_nc["facility_label"] = top_nc["facility"].apply(
            lambda s: (s[:44] + "...") if isinstance(s, str) and len(s) > 47 else s
        )
        fig4 = px.bar(
            top_nc,
            x="total_trials",
            y="facility_label",
            color="city",
            orientation="h",
            hover_data=["facility", "recruiting_trials", "total_enrollment", "state"],
            labels={"facility_label": "Facility", "total_trials": "Total Trials"},
            title="Top North Carolina / RTP Research Facilities",
        )
        fig4.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig4, use_container_width=True)
        st.dataframe(df_nc, use_container_width=True, hide_index=True)
    with st.expander("View SQL Query"):
        st.code(queries.get("nc_rtp_site_leaderboard", ""), language="sql")


def render_ml_tab(db_path: Path) -> None:
    """Tab 4: Leak-Free Termination Risk Simulator and Model Benchmarks."""
    st.subheader("Pre-Launch Termination Risk Simulator")
    st.caption(
        "Trained strictly on pre-launch protocol attributes (`completion_date`, `has_results`, `overall_status`, and `why_stopped` are excluded to prevent target leakage)."
    )

    model_exists = MODEL_PATH.exists()
    if not model_exists:
        st.warning(
            "No trained model artifact found at `artifacts/termination_risk_model.joblib`."
        )
        if st.button("Train Model Now", type="primary"):
            with st.spinner("Training & benchmarking 3 classifiers with 5-fold Stratified CV..."):
                train_and_benchmark(db_path, ARTIFACTS_DIR)
            st.success("Model trained and saved successfully!")
            st.rerun()
    else:
        col_status, col_btn = st.columns([4, 1])
        col_status.success("Trained model artifact loaded (`artifacts/termination_risk_model.joblib`).")
        if col_btn.button("Retrain Model"):
            with st.spinner("Retraining & benchmarking models..."):
                train_and_benchmark(db_path, ARTIFACTS_DIR)
            st.rerun()

    left, right = st.columns([1.2, 1])

    with left:
        with st.form("risk_simulator_form"):
            st.markdown("#### Protocol Design Parameters")
            r1c1, r1c2 = st.columns(2)
            therapeutic_area = r1c1.selectbox(
                "Therapeutic Area", list(THERAPEUTIC_AREAS.keys())
            )
            phase = r1c2.selectbox("Trial Phase", PHASE_ORDER, index=2)

            r2c1, r2c2 = st.columns(2)
            study_type = r2c1.selectbox(
                "Study Type", ["INTERVENTIONAL", "OBSERVATIONAL"]
            )
            sponsor_class = r2c2.selectbox(
                "Sponsor Class", ["INDUSTRY", "NIH", "OTHER", "NETWORK", "FED"]
            )

            r3c1, r3c2, r3c3 = st.columns(3)
            enrollment_count = r3c1.number_input(
                "Target Enrollment", min_value=1, max_value=20000, value=120
            )
            start_year = r3c2.number_input(
                "Start Year", min_value=2015, max_value=2026, value=2024
            )
            num_sites = r3c3.number_input(
                "Number of Sites", min_value=0, max_value=500, value=5
            )

            r4c1, r4c2, r4c3 = st.columns(3)
            num_interventions = r4c1.number_input(
                "Interventions", min_value=0, max_value=30, value=2
            )
            num_conditions = r4c2.number_input(
                "Conditions", min_value=1, max_value=30, value=1
            )
            has_nc_site = r4c3.checkbox("Includes NC / RTP Site", value=False)

            submitted = st.form_submit_button(
                "Predict Termination Risk",
                type="primary",
                disabled=not model_exists,
            )

    with right:
        st.markdown("#### Predicted Risk Assessment")
        if not model_exists:
            st.info("Click **Train Model Now** above to enable live risk simulation.")
        elif submitted:
            record = build_inference_record(
                therapeutic_area=therapeutic_area,
                phase=phase,
                study_type=study_type,
                sponsor_class=sponsor_class,
                enrollment_count=int(enrollment_count),
                start_year=int(start_year),
                num_sites=int(num_sites),
                has_nc_site=1 if has_nc_site else 0,
                num_interventions=int(num_interventions),
                num_conditions=int(num_conditions),
            )
            prob = predict_termination_risk(MODEL_PATH, record)
            pct = prob * 100.0
            if pct < 25.0:
                tier = "Low Risk"
                bar_color = "#2e7d32"
            elif pct < 50.0:
                tier = "Moderate Risk"
                bar_color = "#ed6c02"
            else:
                tier = "High Risk"
                bar_color = "#d32f2f"

            st.metric("Termination / Withdrawal Probability", f"{pct:.1f}%", delta=tier)
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=pct,
                    number={"suffix": "%"},
                    title={"text": f"Risk Tier: {tier}"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": bar_color},
                        "steps": [
                            {"range": [0, 25], "color": "#e8f5e9"},
                            {"range": [25, 50], "color": "#fff3e0"},
                            {"range": [50, 100], "color": "#ffebee"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(height=300, margin={"t": 50, "b": 10, "l": 20, "r": 20})
            st.plotly_chart(fig_gauge, use_container_width=True)
        else:
            st.info("Adjust protocol parameters and click **Predict Termination Risk**.")

    st.divider()
    st.markdown("### Model Benchmark Comparison (5-Fold Stratified CV)")
    metrics = load_metrics(METRICS_PATH)
    if metrics and metrics.get("models"):
        ds_info = metrics.get("dataset", {})
        st.caption(
            f"Best Model: **{metrics.get('best_model')}** | "
            f"Resolved Rows: **{ds_info.get('total_rows', 'N/A')}** | "
            f"CV Folds: **{ds_info.get('cv_folds', 5)}** | "
            f"Excluded Leakage Columns: `{', '.join(metrics.get('excluded_leakage_columns', []))}`"
        )
        bench_df = pd.DataFrame(metrics["models"])
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

        melted = bench_df.melt(
            id_vars=["model"],
            value_vars=["cv_roc_auc_mean", "roc_auc", "pr_auc", "f1"],
            var_name="metric",
            value_name="score",
        )
        fig_bench = px.bar(
            melted,
            x="model",
            y="score",
            color="metric",
            barmode="group",
            title="Classifier Benchmark Across Holdout & Cross-Validation Metrics",
            range_y=[0, 1.05],
        )
        st.plotly_chart(fig_bench, use_container_width=True)
    else:
        st.info("Train the model to generate `artifacts/model_metrics.json` benchmark metrics.")


def main() -> None:
    st.title("Clinical Trials Intelligence & Termination Risk Platform")
    st.markdown(
        "SQL-driven portfolio analytics, Research Triangle Park (NC/RTP) site mapping, and leak-free ML termination risk prediction powered by **ClinicalTrials.gov v2**."
    )

    ensure_database(DB_PATH)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Overview & Phase Funnel",
            "Trial Explorer & NC/RTP Map",
            "SQL Analytics Lab",
            "Termination Risk Simulator (ML)",
        ]
    )

    with tab1:
        render_overview_tab(DB_PATH)
    with tab2:
        render_explorer_tab(DB_PATH)
    with tab3:
        render_sql_lab_tab(DB_PATH)
    with tab4:
        render_ml_tab(DB_PATH)


if __name__ == "__main__":
    main()
