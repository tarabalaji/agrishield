from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="AgriShield | Research Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent / "independent_test_v6"
RESULTS = ROOT / "results"

V6 = "AgriShield V6"

GREEN = "#245747"
DARK = "#172E26"
SAGE = "#A8B9A2"
GOLD = "#C49B61"
MUTED = "#78847C"
BACKGROUND = "#F8F9F5"
BORDER = "#DFE4DC"

PALETTE = [GREEN, GOLD, "#829AAB", "#A8B9A2", "#897F9D", "#B78B7C"]


# --------------------------------------------------
# Styling
# --------------------------------------------------

st.markdown(
    """
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F8F9F5;
    color: #172E26;
}

[data-testid="stHeader"] {
    background: #F8F9F5;
}

.block-container {
    max-width: 1450px;
    padding: 3rem 3.5rem 4rem;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: #172E26 !important;
    letter-spacing: -1.2px;
}

h1 {
    font-weight: 800 !important;
}

h2 {
    font-weight: 700 !important;
}

p, label {
    color: #45574D;
}

[data-testid="stSidebar"] {
    background: #EDF0E9;
    border-right: 1px solid #DFE4DC;
}

[data-testid="stSidebar"] > div:first-child {
    padding: 2rem 1.3rem;
}

[data-testid="stSidebar"] p {
    color: #45574D;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 6px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 10px 12px;
    border-radius: 5px;
    font-size: 14px;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #DFE6DB;
}

[data-testid="stMetric"] {
    background: transparent;
    border: none;
    border-top: 2px solid #245747;
    border-radius: 0;
    padding: 18px 0 10px;
}

[data-testid="stMetricLabel"] {
    font-size: 12px;
    font-weight: 600;
    color: #78847C;
}

[data-testid="stMetricValue"] {
    font-family: 'Manrope', sans-serif;
    font-weight: 700;
    font-size: 36px;
    color: #172E26;
}

[data-testid="stDataFrame"] {
    border: 1px solid #DFE4DC;
    border-radius: 5px;
}

[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: #FFFFFF;
    border-color: #DFE4DC;
    border-radius: 5px;
}

.stButton button, .stDownloadButton button {
    background: #245747;
    color: white;
    border: none;
    border-radius: 5px;
    font-weight: 500;
    padding: 0.6rem 1.2rem;
}

.stButton button:hover, .stDownloadButton button:hover {
    background: #172E26;
    color: white;
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -1.6px;
    color: #172E26;
}

.brand-subtitle {
    font-size: 10px;
    letter-spacing: 2px;
    color: #78847C;
    margin-top: 3px;
    margin-bottom: 36px;
}

.eyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    color: #78847C;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.page-title {
    font-family: 'Manrope', sans-serif;
    font-size: 44px;
    font-weight: 800;
    letter-spacing: -2px;
    line-height: 1.15;
    color: #172E26;
    margin-bottom: 14px;
}

.page-description {
    font-size: 15px;
    line-height: 1.7;
    color: #64736A;
    max-width: 800px;
    margin-bottom: 30px;
}

.section-label {
    font-size: 11px;
    letter-spacing: 1.6px;
    font-weight: 700;
    color: #78847C;
    margin-top: 25px;
    margin-bottom: 15px;
}

.insight {
    background: #E8EEE5;
    border-left: 3px solid #245747;
    padding: 22px 25px;
    margin: 15px 0 25px;
}

.insight-title {
    font-size: 15px;
    font-weight: 700;
    color: #245747;
    margin-bottom: 8px;
}

.insight-body {
    font-size: 14px;
    line-height: 1.7;
    color: #45574D;
}

.recommendation {
    background: #172E26;
    padding: 30px 32px;
    border-radius: 6px;
    margin-bottom: 20px;
}

.recommendation-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1.8px;
    color: #A8B9A2;
}

.recommendation-value {
    font-family: 'Manrope', sans-serif;
    font-size: 72px;
    font-weight: 700;
    letter-spacing: -4px;
    color: #F8F9F5;
    line-height: 1.3;
}

.recommendation-description {
    color: #C3D0C2;
    font-size: 14px;
    line-height: 1.6;
}

.pipeline-step {
    border-top: 1px solid #A8B9A2;
    padding-top: 16px;
    min-height: 145px;
}

.pipeline-number {
    color: #78847C;
    font-size: 11px;
    letter-spacing: 1px;
}

.pipeline-title {
    font-family: 'Manrope', sans-serif;
    font-size: 18px;
    font-weight: 700;
    color: #172E26;
    margin: 12px 0 8px;
}

.pipeline-text {
    color: #64736A;
    font-size: 13px;
    line-height: 1.6;
}

.footer {
    border-top: 1px solid #DFE4DC;
    margin-top: 40px;
    padding-top: 18px;
    font-size: 11px;
    color: #78847C;
    line-height: 1.7;
}

hr {
    border-color: #DFE4DC;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Data
# --------------------------------------------------


@st.cache_data
def load_data():

    decisions = pd.read_csv(RESULTS / "independent_decisions.csv")

    scores = pd.read_csv(RESULTS / "blind_candidate_scores.csv")

    outcomes = pd.read_csv(ROOT / "independent_outcomes.csv")

    return decisions, scores, outcomes


try:
    decisions, scores, outcomes = load_data()

except FileNotFoundError as error:
    st.error(f"Missing data file: {error.filename}")
    st.stop()


shifted = decisions[decisions["Condition"] == "Climate Shift"]

historical = decisions[decisions["Condition"] == "Historical"]

static = shifted[shifted["Method"] == "Static"]

candidate = shifted[shifted["Method"] == V6]

reduction = 100 * (1 - candidate.Regret.mean() / static.Regret.mean())

historical_reduction = 100 * (
    1
    - historical[historical.Method == V6].Regret.mean()
    / historical[historical.Method == "Static"].Regret.mean()
)

max_reduction = 100 * (1 - candidate.Regret.max() / static.Regret.max())


# --------------------------------------------------
# Helpers
# --------------------------------------------------


def heading(section, title, description):

    st.markdown(
        f"""
    <div class="eyebrow">{section}</div>
    <div class="page-title">{title}</div>
    <div class="page-description">{description}</div>
    """,
        unsafe_allow_html=True,
    )


def section(text):

    st.markdown(
        f'<div class="section-label">{text.upper()}</div>', unsafe_allow_html=True
    )


def insight(title, body):

    st.markdown(
        f"""
    <div class="insight">
        <div class="insight-title">{title}</div>
        <div class="insight-body">{body}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )


def style_chart(fig, height=380):

    fig.update_layout(
        height=height,
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font=dict(family="DM Sans, Arial", size=12, color="#45574D"),
        margin=dict(l=10, r=25, t=25, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="#172E26", font_color="white", font_size=12),
    )

    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=BORDER)

    fig.update_yaxes(gridcolor="#E4E8E1", zeroline=False)

    return fig


def performance_chart(data, metric="Regret", maximum=False):

    grouped = data.groupby("Method")[metric]

    summary = (grouped.max() if maximum else grouped.mean()).reset_index()

    summary = summary.sort_values(metric, ascending=(metric != "SelectedYield"))

    colors = [
        GREEN if name == V6 else GOLD if name == "Static" else "#BAC5B8"
        for name in summary["Method"]
    ]

    decimals = 6 if metric == "Regret" else 2

    fig = go.Figure(
        go.Bar(
            x=summary[metric],
            y=summary["Method"],
            orientation="h",
            marker=dict(color=colors, line_width=0),
            text=[f"{value:.{decimals}f}" for value in summary[metric]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:.6f}<extra></extra>",
        )
    )

    fig.update_yaxes(autorange="reversed", showgrid=False)

    fig.update_xaxes(range=[0, summary[metric].max() * 1.23])

    fig.update_layout(bargap=0.48)

    return style_chart(fig, 440)


def show_chart(fig):

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False, "responsive": True},
    )


def pretty_scenario(value):

    return value.replace("_", " ").title()


# --------------------------------------------------
# Navigation
# --------------------------------------------------

with st.sidebar:
    st.markdown(
        """
    <div class="brand">agrishield.</div>
    <div class="brand-subtitle">
        AGRICULTURAL INTELLIGENCE
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.caption("WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Decision explorer",
            "Model performance",
            "Climate analysis",
            "Methodology",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.caption("RESEARCH DATASET")

    st.markdown("""
    **AgriShield V6**

    Geographic holdout evaluation

    2022–2025
    """)

    st.caption("6 held-out locations · 9 scenarios")

    st.divider()

    st.caption("Research prototype / Simulation-based analysis")


# --------------------------------------------------
# Overview
# --------------------------------------------------

if page == "Overview":
    heading(
        "Research overview / V6",
        "Agriculture, adapted.",
        "A decision-focused intelligence framework for "
        "evaluating irrigation strategies under changing "
        "climatic conditions.",
    )

    a, b, c, d = st.columns(4)

    a.metric("Climate-shift regret reduction", f"{reduction:.1f}%")

    b.metric("Historical regret reduction", f"{historical_reduction:.1f}%")

    c.metric("Seasonal simulations", "8,250")

    d.metric("Research locations", "15")

    st.caption("Regret reductions are relative to the frozen static model.")

    st.divider()

    left, right = st.columns([1.7, 1], gap="large")

    with left:
        section("Independent evaluation")

        st.subheader("Decision performance")

        st.caption(
            "Mean regret across 192 climate-shift contexts. "
            "Lower values indicate better decisions."
        )

        show_chart(performance_chart(shifted))

    with right:
        section("Key findings")

        st.subheader("Performance under shift")

        st.metric("Maximum regret reduction", f"{max_reduction:.1f}%")

        st.metric(
            "Mean simulated crop yield", f"{candidate.SelectedYield.mean():.3f} t/ha"
        )

        st.metric(
            "Mean seasonal irrigation", f"{candidate.SelectedWater.mean():.1f} mm"
        )

        insight(
            "Improved decision quality",
            "AgriShield achieves lower mean regret than "
            "the static model and both full-retraining "
            "baselines. Two direct utility methods achieve "
            "slightly lower climate-shift regret.",
        )

    st.divider()

    section("System architecture")

    st.subheader("From climate data to decisions")

    pipeline = [
        (
            "01",
            "Climate inputs",
            "Seasonal weather and temporal indicators "
            "describe agricultural conditions.",
        ),
        (
            "02",
            "Physical modeling",
            "Frozen agricultural models estimate crop "
            "and water-response characteristics.",
        ),
        (
            "03",
            "Decision repair",
            "Residual learning corrects predicted pairwise utility differences.",
        ),
        (
            "04",
            "Optimization",
            "A fixed hybrid ensemble ranks eleven candidate irrigation thresholds.",
        ),
    ]

    for col, step in zip(st.columns(4), pipeline):
        number, title, description = step

        with col:
            st.markdown(
                f"""
            <div class="pipeline-step">
                <div class="pipeline-number">{number}</div>
                <div class="pipeline-title">{title}</div>
                <div class="pipeline-text">
                    {description}
                </div>
            </div>
            """,
                unsafe_allow_html=True,
            )


# --------------------------------------------------
# Decision explorer
# --------------------------------------------------

elif page == "Decision explorer":
    heading(
        "Decision intelligence",
        "Explore an irrigation strategy.",
        "Investigate AgriShield's recommendations across "
        "held-out agricultural locations and simulated "
        "climate conditions.",
    )

    a, b, c = st.columns([1, 0.7, 1.5])

    location = a.selectbox(
        "Agricultural location",
        sorted(decisions.Region.unique()),
        format_func=str.title,
    )

    year = b.selectbox("Growing season", sorted(decisions.Year.unique(), reverse=True))

    scenario = c.selectbox(
        "Climate scenario",
        sorted(decisions.Scenario.unique()),
        format_func=pretty_scenario,
    )

    def filter_context(data):

        return data[
            (data.Region == location)
            & (data.Year == year)
            & (data.Scenario == scenario)
        ]

    context = filter_context(decisions)

    selected = context[context.Method == V6].iloc[0]

    baseline = context[context.Method == "Static"].iloc[0]

    st.divider()

    left, right = st.columns([1, 1.7], gap="large")

    with left:
        st.markdown(
            f"""
        <div class="recommendation">
            <div class="recommendation-label">
                RECOMMENDED IRRIGATION THRESHOLD
            </div>
            <div class="recommendation-value">
                {selected.SelectedTarget:.0f}%
            </div>
            <div class="recommendation-description">
                Available soil-water threshold selected
                by the AgriShield V6 decision ensemble.
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        x, y = st.columns(2)

        x.metric("Static recommendation", f"{baseline.SelectedTarget:.0f}%")

        y.metric("Decision regret", f"{selected.Regret:.5f}")

        st.caption(
            "The threshold is a soil-water management "
            "parameter, not a percentage of irrigation volume."
        )

    with right:
        section("Predicted decision landscape")

        pair_data = filter_context(scores)

        fig = go.Figure()

        methods = [
            (V6, GREEN, "solid", 3.5),
            ("Direct Climate Only", GOLD, "dash", 2),
            ("V5.2 Residual Repair", "#829AAB", "dot", 2),
        ]

        for name, color, dash, width in methods:
            subset = pair_data[pair_data.Method == name].sort_values("IrrigationTarget")

            fig.add_trace(
                go.Scatter(
                    x=subset.IrrigationTarget,
                    y=subset.PredictedScore,
                    name=name,
                    mode="lines+markers",
                    line=dict(color=color, width=width, dash=dash),
                    marker=dict(size=5),
                )
            )

        fig.add_vline(
            x=selected.SelectedTarget, line_color=GREEN, line_dash="dot", opacity=0.5
        )

        fig.update_xaxes(title="Irrigation threshold (%)", dtick=10)

        fig.update_yaxes(title="Relative utility score")

        show_chart(style_chart(fig, 350))

        st.caption(
            "Higher scores indicate preferred candidates. "
            "These are relative model scores, not measured outcomes."
        )

    st.divider()

    section("Retrospective simulation outcomes")

    a, b, c, d = st.columns(4)

    a.metric("Simulated yield", f"{selected.SelectedYield:.3f} t/ha")

    b.metric("Seasonal irrigation", f"{selected.SelectedWater:.1f} mm")

    c.metric("Simulator-optimal threshold", f"{selected.OptimalTarget:.0f}%")

    d.metric("Regret vs. Static", f"{baseline.Regret - selected.Regret:+.5f}")

    actual = filter_context(outcomes).copy()

    actual = actual.sort_values("IrrigationTarget")

    actual["Utility"] = (
        actual["Dry yield (tonne/ha)"] / 15
        - 0.5 * actual["Seasonal irrigation (mm)"] / 1000
    )

    fig = go.Figure(
        go.Scatter(
            x=actual.IrrigationTarget,
            y=actual.Utility,
            mode="lines+markers",
            line=dict(color=GREEN, width=3),
            marker=dict(size=7),
            fill="tozeroy",
            fillcolor="rgba(36,87,71,0.06)",
        )
    )

    fig.add_vline(
        x=selected.SelectedTarget,
        line_color=GREEN,
        line_dash="dash",
        annotation_text="AgriShield",
    )

    fig.update_xaxes(title="Irrigation threshold (%)", dtick=10)

    fig.update_yaxes(
        title="Simulated utility",
        range=[actual.Utility.min() - 0.02, actual.Utility.max() + 0.02],
    )

    show_chart(style_chart(fig, 320))

    section("Alternative model recommendations")

    table = context[
        ["Method", "SelectedTarget", "SelectedYield", "SelectedWater", "Regret"]
    ].sort_values("Regret")

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Method": "Model",
            "SelectedTarget": st.column_config.NumberColumn("Threshold", format="%d%%"),
            "SelectedYield": st.column_config.NumberColumn(
                "Yield (t/ha)", format="%.3f"
            ),
            "SelectedWater": st.column_config.NumberColumn(
                "Irrigation (mm)", format="%.1f"
            ),
            "Regret": st.column_config.NumberColumn("Regret", format="%.6f"),
        },
    )


# --------------------------------------------------
# Model performance
# --------------------------------------------------

elif page == "Model performance":
    heading(
        "Benchmarking",
        "Evidence behind the decisions.",
        "Compare eleven frozen decision-making architectures "
        "using geographically held-out agricultural simulations.",
    )

    a, b = st.columns(2)

    condition = a.selectbox("Evaluation condition", ["Climate Shift", "Historical"])

    metric = b.selectbox(
        "Performance metric",
        [
            "Mean decision regret",
            "Maximum decision regret",
            "Mean crop yield",
            "Mean irrigation consumption",
        ],
    )

    data = decisions[decisions.Condition == condition]

    metric_mapping = {
        "Mean decision regret": "Regret",
        "Maximum decision regret": "Regret",
        "Mean crop yield": "SelectedYield",
        "Mean irrigation consumption": "SelectedWater",
    }

    st.subheader(metric)

    show_chart(
        performance_chart(
            data, metric_mapping[metric], maximum=metric == "Maximum decision regret"
        )
    )

    summary = (
        data.groupby("Method")
        .agg(
            MeanRegret=("Regret", "mean"),
            MaxRegret=("Regret", "max"),
            MeanYield=("SelectedYield", "mean"),
            MeanWater=("SelectedWater", "mean"),
        )
        .reset_index()
    )

    summary = summary.sort_values("MeanRegret")

    base_regret = summary[summary.Method == "Static"].MeanRegret.iloc[0]

    summary["Improvement"] = (
        100 * (base_regret - summary.MeanRegret) / base_regret
        if base_regret > 0
        else np.nan
    )

    section("Detailed benchmark results")

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Method": "Architecture",
            "MeanRegret": st.column_config.NumberColumn("Mean regret", format="%.6f"),
            "MaxRegret": st.column_config.NumberColumn("Maximum regret", format="%.6f"),
            "MeanYield": st.column_config.NumberColumn("Yield (t/ha)", format="%.3f"),
            "MeanWater": st.column_config.NumberColumn(
                "Irrigation (mm)", format="%.2f"
            ),
            "Improvement": st.column_config.NumberColumn(
                "Reduction vs. Static", format="%.2f%%"
            ),
        },
    )

    st.download_button(
        "Export benchmark data",
        summary.to_csv(index=False),
        file_name="agrishield_benchmarks.csv",
        mime="text/csv",
    )

    st.divider()

    section("Agricultural trade-offs")

    fig = px.scatter(
        summary,
        x="MeanWater",
        y="MeanYield",
        hover_name="Method",
        color="Method",
        color_discrete_map={V6: GREEN, "Static": GOLD},
        labels={
            "MeanWater": "Seasonal irrigation (mm)",
            "MeanYield": "Crop yield (t/ha)",
        },
    )

    fig.update_traces(marker=dict(size=12))

    show_chart(style_chart(fig, 400))


# --------------------------------------------------
# Climate analysis
# --------------------------------------------------

elif page == "Climate analysis":
    heading(
        "Climate resilience",
        "Performance across environments.",
        "Examine how decision quality changes across "
        "warming, drought, extreme weather and "
        "geographic conditions.",
    )

    methods = st.multiselect(
        "Comparison architectures",
        sorted(decisions.Method.unique()),
        default=[V6, "Static", "Standard Full Retraining", "Direct Utility Ensemble"],
    )

    if not methods:
        st.info("Select at least one architecture.")
        st.stop()

    data = shifted[shifted.Method.isin(methods)].copy()

    data["Climate scenario"] = data.Scenario.map(pretty_scenario)

    section("Scenario-level performance")

    scenario_summary = data.groupby(
        ["Climate scenario", "Method"], as_index=False
    ).Regret.mean()

    fig = px.bar(
        scenario_summary,
        x="Regret",
        y="Climate scenario",
        color="Method",
        orientation="h",
        barmode="group",
        color_discrete_sequence=PALETTE,
        color_discrete_map={V6: GREEN, "Static": GOLD},
        labels={"Regret": "Mean decision regret"},
    )

    show_chart(style_chart(fig, 530))

    st.divider()

    section("Geographic performance")

    heatmap = data.pivot_table(
        index="Region", columns="Climate scenario", values="Regret", aggfunc="mean"
    )

    heatmap.index = heatmap.index.str.title()

    fig = go.Figure(
        go.Heatmap(
            z=heatmap.values,
            x=heatmap.columns,
            y=heatmap.index,
            colorscale=[[0, "#F0F3ED"], [0.5, "#A8B9A2"], [1, "#245747"]],
            hovertemplate=("%{y}<br>%{x}<br>Mean regret: %{z:.6f}<extra></extra>"),
            colorbar=dict(title="Regret"),
            xgap=3,
            ygap=3,
        )
    )

    fig.update_xaxes(tickangle=-30)

    show_chart(style_chart(fig, 390))

    st.caption(
        "Heatmap values are averaged across the selected "
        "architectures and evaluation years."
    )

    section("Performance by year")

    yearly = data.groupby(["Year", "Method"], as_index=False).Regret.mean()

    fig = px.line(
        yearly,
        x="Year",
        y="Regret",
        color="Method",
        markers=True,
        color_discrete_sequence=PALETTE,
        color_discrete_map={V6: GREEN, "Static": GOLD},
        labels={"Regret": "Mean decision regret"},
    )

    fig.update_xaxes(dtick=1)

    show_chart(style_chart(fig, 350))


# --------------------------------------------------
# Methodology
# --------------------------------------------------

elif page == "Methodology":
    heading(
        "Research methodology",
        "Designed around decision quality.",
        "AgriShield evaluates agricultural decisions rather "
        "than relying exclusively on predictive accuracy.",
    )

    section("Experimental scope")

    a, b, c, d = st.columns(4)

    a.metric("Development simulations", "5,874")
    b.metric("Holdout simulations", "2,376")
    c.metric("Validation folds", "19")
    d.metric("Evaluation methods", "11")

    st.divider()

    st.subheader("Hybrid pairwise decision repair")

    st.write(
        "AgriShield combines a frozen agricultural prediction "
        "pipeline with a learned residual correction model and "
        "a direct pairwise utility model. The two decision "
        "estimates receive equal weight."
    )

    st.latex(
        r"\Delta \hat{U}_{hybrid}"
        r"=0.5\Delta \hat{U}_{repair}"
        r"+0.5\Delta \hat{U}_{direct}"
    )

    st.subheader("Agricultural utility")

    st.write(
        "The utility function balances simulated crop yield "
        "against seasonal irrigation consumption."
    )

    st.latex(
        r"U(a)=\frac{Y(a)}{15}"
        r"-0.5\frac{W(a)}{1000}"
    )

    st.subheader("Decision regret")

    st.latex(r"R=U(a^*)-U(\hat{a})")

    st.write(
        "Decision regret measures the difference between the "
        "simulator-optimal irrigation candidate and the "
        "candidate selected by the model."
    )

    st.divider()

    st.subheader("Evaluation integrity")

    integrity = pd.DataFrame(
        {
            "Verification": [
                "Frozen AgriShield artifacts",
                "Frozen baseline artifacts",
                "Geographically held-out locations",
                "Outcome-free inference",
                "Model retraining during evaluation",
                "Hyperparameter changes during evaluation",
            ],
            "Result": [
                "101 verified",
                "8 verified",
                "6 locations",
                "Verified",
                "None",
                "None",
            ],
        }
    )

    st.dataframe(integrity, hide_index=True, use_container_width=True)

    insight(
        "Research limitations",
        "Results are based on AquaCrop simulations rather than "
        "field trials. The evaluation assumes full-season "
        "weather information. Geographic holdout locations "
        "may share regional weather patterns, and statistical "
        "confidence intervals have not yet been established. "
        "The platform is a research prototype, not an "
        "operational irrigation controller.",
    )


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown(
    """
<div class="footer">
    AGRISHIELD &nbsp; / &nbsp; RESEARCH PLATFORM V6
    <br>
    Climate-resilient agricultural decision intelligence.
    NASA POWER weather data and AquaCrop simulation outcomes.
</div>
""",
    unsafe_allow_html=True,
)
