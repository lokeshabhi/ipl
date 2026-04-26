"""
IPL Player Performance Analytics Dashboard
============================================
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import LabelEncoder

from data import load_data
from ml_model import (
    train_batting_model, train_bowling_model,
    predict_batting, predict_bowling,
    compute_batting_score, compute_bowling_score, mvp_score,
)
from pdf_export import generate_player_report

# ─── Page Config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="IPL Analytics Dashboard",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Theme / CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@300;400;600;700&display=swap');

/* Global */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0d1b3e 0%, #1a3a6b 60%, #0d1b3e 100%);
    border-right: 3px solid #e8871a;
}
section[data-testid="stSidebar"] * { color: #f0f4ff !important; }
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stRadio label { color: #e8871a !important; font-weight: 600; }

/* Main background */
.main { background: #f5f8ff; }

/* KPI cards */
.kpi-card {
    background: white;
    border-radius: 12px;
    padding: 20px 16px;
    border-top: 4px solid #e8871a;
    box-shadow: 0 2px 12px rgba(26,58,107,0.10);
    text-align: center;
}
.kpi-value { font-family: 'Bebas Neue', sans-serif; font-size: 2.2rem; color: #1a3a6b; }
.kpi-label { font-size: 0.78rem; color: #6b7a99; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 4px; }

/* Section headers */
.section-hdr {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.6rem;
    color: #1a3a6b;
    border-left: 5px solid #e8871a;
    padding-left: 12px;
    margin: 24px 0 12px 0;
}

/* Rank badge */
.rank-badge {
    display:inline-block;
    background:#1a3a6b;
    color:#e8871a;
    border-radius:50%;
    width:32px; height:32px;
    line-height:32px;
    text-align:center;
    font-weight:700;
    font-size:0.9rem;
    margin-right:8px;
}

/* Tabs */
.stTabs [data-baseweb="tab"] { font-weight: 600; color: #1a3a6b; }
.stTabs [aria-selected="true"] { border-bottom: 3px solid #e8871a !important; }

/* Metric delta */
[data-testid="stMetricDelta"] svg { display:none; }

/* DataFrame */
.dataframe thead th { background: #1a3a6b !important; color: white !important; }

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg, #1a3a6b, #e8871a);
    color: white; border: none; border-radius: 8px;
    font-weight: 600; font-size: 0.9rem; padding: 10px 22px;
}
.stButton>button:hover { opacity: 0.88; }
</style>
""", unsafe_allow_html=True)

# ─── Load Data ─────────────────────────────────────────────────────
@st.cache_data
def get_data():
    return load_data()

bat, bowl, matches, bat_career, bowl_career = get_data()

# Label encoders (for ML features)
@st.cache_resource
def get_encoders():
    le_team = LabelEncoder().fit(bat["Team"])
    le_role = LabelEncoder().fit(bat["Role"])
    return le_team, le_role

le_team, le_role = get_encoders()

# Train models (cached)
@st.cache_resource
def get_models():
    bm, bm_metrics, _ = train_batting_model(bat)
    wm, wm_metrics, _ = train_bowling_model(bowl)
    return bm, bm_metrics, wm, wm_metrics

bat_model, bat_metrics, bowl_model, bowl_metrics = get_models()

# Computed scores
@st.cache_data
def get_scores():
    bs = compute_batting_score(bat_career)
    bws = compute_bowling_score(bowl_career)
    mvp = mvp_score(bat_career, bowl_career)
    return bs, bws, mvp

bat_scores, bowl_scores, mvp_df = get_scores()

ALL_PLAYERS = sorted(bat["Player"].unique().tolist())
BOWLERS = sorted(bowl["Player"].unique().tolist())
SEASONS = sorted(bat["Season"].unique().tolist())

# ─── Plotly theme ─────────────────────────────────────────────────
COLORS = ["#1a3a6b", "#e8871a", "#2ecc71", "#e74c3c", "#9b59b6",
          "#3498db", "#f39c12", "#1abc9c", "#d35400", "#2c3e50"]


def ipl_fig(fig):
    fig.update_layout(
        font_family="Inter",
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=16, r=16, t=40, b=16),
        legend=dict(bgcolor="rgba(255,255,255,0.8)", bordercolor="#e8871a", borderwidth=1),
        title_font=dict(color="#1a3a6b", size=15),
    )
    fig.update_xaxes(gridcolor="#e8eaf0", linecolor="#1a3a6b")
    fig.update_yaxes(gridcolor="#e8eaf0", linecolor="#1a3a6b")
    return fig


def kpi(col, label, value, suffix=""):
    col.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-value">{value}{suffix}</div>
        <div class="kpi-label">{label}</div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:12px 0 6px 0;'>
        <span style='font-size:3rem;'>🏏</span><br>
        <span style='font-family:Bebas Neue,sans-serif;font-size:1.6rem;
                     color:#e8871a;letter-spacing:.08em;'>IPL Analytics</span><br>
        <span style='font-size:0.72rem;color:#8899bb;'>BCA-VI · Uttaranchal University</span>
    </div>
    <hr style='border-color:#e8871a33;margin:8px 0;'>
    """, unsafe_allow_html=True)

    page = st.radio("Navigation", [
        "🏠  Home & Overview",
        "📊  EDA & Visualisations",
        "⚔️  Player Comparison",
        "🤖  ML Prediction",
        "🏆  Rankings & MVP",
        "📄  PDF Report Export",
    ], label_visibility="collapsed")

    st.markdown("<hr style='border-color:#e8871a33;'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.7rem;color:#8899bb;text-align:center;padding-top:4px;'>
        Dataset · Kaggle IPL Player Performance<br>
        iamsouravbanerjee · Seasons 2008–2023
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# PAGE 1 – HOME & OVERVIEW
# ══════════════════════════════════════════════════════════════════
if page == "🏠  Home & Overview":
    st.markdown("""
    <div style='background:linear-gradient(135deg,#1a3a6b,#0d1b3e);
                border-radius:16px;padding:32px 36px;margin-bottom:24px;
                border-left:6px solid #e8871a;'>
        <span style='font-family:Bebas Neue,sans-serif;font-size:2.8rem;
                     color:#e8871a;letter-spacing:.06em;'>IPL Player Performance</span><br>
        <span style='font-family:Bebas Neue,sans-serif;font-size:2.2rem;
                     color:white;letter-spacing:.04em;'>Analytics Dashboard</span>
        <p style='color:#aabbd4;margin-top:10px;font-size:0.95rem;line-height:1.6;'>
        A comprehensive data analytics platform covering 35 iconic IPL players across
        16 seasons (2008–2023). Explore EDA, compare players, generate ML-powered predictions,
        rank stars, and export detailed PDF reports.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Top KPIs ──
    c1, c2, c3, c4, c5 = st.columns(5)
    kpi(c1, "Players Analysed", len(ALL_PLAYERS))
    kpi(c2, "Seasons Covered", len(SEASONS))
    kpi(c3, "Total Batting Records", len(bat))
    kpi(c4, "Total Bowling Records", len(bowl))
    kpi(c5, "Matches Simulated", len(matches))

    st.markdown("<div class='section-hdr'>Top Run Scorers – Career</div>", unsafe_allow_html=True)
    top_bat = bat_career.nlargest(10, "Runs")[["Player", "Team", "Runs", "Average", "StrikeRate", "Hundreds", "Sixes"]]
    fig1 = px.bar(top_bat, x="Player", y="Runs", color="Team",
                  color_discrete_sequence=COLORS, title="Top 10 IPL Run Scorers (Career)",
                  text="Runs")
    fig1.update_traces(textposition="outside")
    st.plotly_chart(ipl_fig(fig1), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("<div class='section-hdr'>Top Wicket Takers</div>", unsafe_allow_html=True)
        top_bowl = bowl_career.nlargest(8, "Wickets")[["Player", "Team", "Wickets", "Economy"]]
        fig2 = px.bar(top_bowl, x="Player", y="Wickets", color="Team",
                      color_discrete_sequence=COLORS, title="Top 8 Wicket Takers (Career)")
        st.plotly_chart(ipl_fig(fig2), use_container_width=True)

    with col_b:
        st.markdown("<div class='section-hdr'>Season-wise Total Runs</div>", unsafe_allow_html=True)
        season_runs = bat.groupby("Season")["Runs"].sum().reset_index()
        fig3 = px.line(season_runs, x="Season", y="Runs", markers=True,
                       title="Total IPL Runs by Season",
                       color_discrete_sequence=["#e8871a"])
        fig3.update_traces(line_width=3)
        st.plotly_chart(ipl_fig(fig3), use_container_width=True)

    st.markdown("<div class='section-hdr'>Feature Guide</div>", unsafe_allow_html=True)
    fc1, fc2, fc3 = st.columns(3)
    for col, icon, title, desc in [
        (fc1, "📊", "EDA & Visualisations", "Distribution plots, correlation heatmaps, phase analysis, venue stats."),
        (fc2, "⚔️", "Player Comparison", "Side-by-side stat comparison with radar charts and trend lines."),
        (fc3, "🤖", "ML Prediction", "GBR/RF models predict next-season runs & wickets with confidence intervals."),
    ]:
        col.markdown(f"""
        <div class='kpi-card' style='text-align:left;padding:18px;'>
            <span style='font-size:1.8rem;'>{icon}</span>
            <div style='font-weight:700;color:#1a3a6b;margin:6px 0 4px;'>{title}</div>
            <div style='font-size:0.82rem;color:#6b7a99;'>{desc}</div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# PAGE 2 – EDA & VISUALISATIONS
# ══════════════════════════════════════════════════════════════════
elif page == "📊  EDA & Visualisations":
    st.markdown("<div class='section-hdr'>📊 Exploratory Data Analysis</div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Distributions", "Correlation", "Season Trends", "Venue Analysis", "Phase Analysis"
    ])

    with tab1:
        col_sel = st.selectbox("Select metric to visualise", ["Runs", "Average", "StrikeRate", "6s", "4s"])
        fig = px.histogram(bat, x=col_sel, nbins=30, color="Role",
                           color_discrete_sequence=COLORS,
                           title=f"Distribution of {col_sel} per Season-Player",
                           marginal="violin")
        st.plotly_chart(ipl_fig(fig), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig2 = px.box(bat, x="Role", y="Runs", color="Role",
                          color_discrete_sequence=COLORS, title="Runs by Player Role")
            st.plotly_chart(ipl_fig(fig2), use_container_width=True)
        with c2:
            fig3 = px.scatter(bat, x="StrikeRate", y="Runs", color="Role",
                              size="6s", hover_name="Player",
                              color_discrete_sequence=COLORS,
                              title="Strike Rate vs Runs (bubble = 6s)")
            st.plotly_chart(ipl_fig(fig3), use_container_width=True)

    with tab2:
        num_cols = ["Runs", "Average", "StrikeRate", "50s", "100s", "4s", "6s",
                    "Matches", "Innings"]
        corr = bat[num_cols].corr().round(2)
        fig_heat = px.imshow(corr, text_auto=True, color_continuous_scale="Blues",
                             title="Batting Statistics Correlation Heatmap",
                             aspect="auto")
        fig_heat.update_layout(coloraxis_colorbar=dict(title="r"))
        st.plotly_chart(ipl_fig(fig_heat), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig5 = px.scatter(bat, x="Average", y="StrikeRate", color="Role",
                              hover_name="Player", size="Runs",
                              color_discrete_sequence=COLORS,
                              title="Average vs Strike Rate (bubble = Runs)")
            st.plotly_chart(ipl_fig(fig5), use_container_width=True)
        with c2:
            fig6 = px.scatter(bat, x="4s", y="6s", color="Role",
                              hover_name="Player",
                              color_discrete_sequence=COLORS,
                              title="4s vs 6s Scatter")
            st.plotly_chart(ipl_fig(fig6), use_container_width=True)

    with tab3:
        player_sel = st.selectbox("Player", ALL_PLAYERS, key="eda_player")
        pdf = bat[bat["Player"] == player_sel].sort_values("Season")
        if pdf.empty:
            st.info("No data for selected player.")
        else:
            fig7 = make_subplots(rows=2, cols=2,
                                 subplot_titles=["Runs per Season", "Batting Average",
                                                 "Strike Rate", "6s per Season"])
            for col, row, c in [("Runs", 1, 1), ("Average", 1, 2),
                                 ("StrikeRate", 2, 1), ("6s", 2, 2)]:
                fig7.add_trace(go.Scatter(x=pdf["Season"], y=pdf[col], mode="lines+markers",
                                          line=dict(color=COLORS[0 if row == 1 else 1], width=2),
                                          name=col), row=row, col=c)
            fig7.update_layout(title=f"{player_sel} – Season Trends", showlegend=False,
                                height=500, plot_bgcolor="white", paper_bgcolor="white")
            st.plotly_chart(ipl_fig(fig7), use_container_width=True)

        # Bowling trend
        if player_sel in BOWLERS:
            bdf = bowl[bowl["Player"] == player_sel].sort_values("Season")
            if not bdf.empty:
                fig8 = px.line(bdf, x="Season", y=["Wickets", "Economy"],
                               markers=True, title=f"{player_sel} – Bowling Trends",
                               color_discrete_sequence=COLORS)
                st.plotly_chart(ipl_fig(fig8), use_container_width=True)

    with tab4:
        venue_avg = matches.groupby("Venue").agg(
            AvgScore=("Score1", "mean"),
            Matches=("Score1", "count")
        ).reset_index().sort_values("AvgScore", ascending=True)
        venue_avg["VenueShort"] = venue_avg["Venue"].str.split(",").str[0]
        fig9 = px.bar(venue_avg, x="AvgScore", y="VenueShort", orientation="h",
                      color="AvgScore", color_continuous_scale=["#1a3a6b", "#e8871a"],
                      title="Average First-Innings Score by Venue",
                      text=venue_avg["AvgScore"].round(0))
        fig9.update_traces(textposition="outside")
        st.plotly_chart(ipl_fig(fig9), use_container_width=True)

        team_wins = matches.groupby("Winner").size().reset_index(name="Wins").sort_values("Wins")
        fig10 = px.pie(team_wins, names="Winner", values="Wins",
                       color_discrete_sequence=COLORS, title="Win Distribution by Team",
                       hole=0.4)
        st.plotly_chart(ipl_fig(fig10), use_container_width=True)

    with tab5:
        phase_data = matches[["Season", "PowerplayRuns", "MiddleRuns", "DeathRuns"]].melt(
            id_vars="Season", var_name="Phase", value_name="Runs")
        fig11 = px.box(phase_data, x="Phase", y="Runs", color="Phase",
                       color_discrete_sequence=COLORS,
                       title="Run Distribution by Match Phase (Powerplay / Middle / Death Overs)")
        st.plotly_chart(ipl_fig(fig11), use_container_width=True)

        phase_season = matches.groupby("Season")[["PowerplayRuns", "MiddleRuns", "DeathRuns"]].mean().reset_index()
        fig12 = px.area(phase_season, x="Season",
                        y=["PowerplayRuns", "MiddleRuns", "DeathRuns"],
                        color_discrete_sequence=COLORS,
                        title="Average Phase Runs Trend by Season")
        st.plotly_chart(ipl_fig(fig12), use_container_width=True)


# ══════════════════════════════════════════════════════════════════
# PAGE 3 – PLAYER COMPARISON
# ══════════════════════════════════════════════════════════════════
elif page == "⚔️  Player Comparison":
    st.markdown("<div class='section-hdr'>⚔️ Head-to-Head Player Comparison</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        p1 = st.selectbox("Player 1", ALL_PLAYERS, index=0)
    with c2:
        p2 = st.selectbox("Player 2", ALL_PLAYERS, index=2)

    if p1 == p2:
        st.warning("Please select two different players.")
        st.stop()

    # Career stats side-by-side
    def get_bat_row(p):
        r = bat_career[bat_career["Player"] == p]
        return r.iloc[0] if not r.empty else None

    r1, r2 = get_bat_row(p1), get_bat_row(p2)

    if r1 is not None and r2 is not None:
        st.markdown("<div class='section-hdr'>Career Batting Comparison</div>", unsafe_allow_html=True)
        metrics = [
            ("Total Runs", "Runs", ""),
            ("Batting Average", "Average", ""),
            ("Strike Rate", "StrikeRate", ""),
            ("50s", "Fifties", ""),
            ("100s", "Hundreds", ""),
            ("Sixes", "Sixes", ""),
        ]
        cols = st.columns(len(metrics))
        for col, (label, field, _) in zip(cols, metrics):
            v1, v2 = r1.get(field, 0), r2.get(field, 0)
            col.markdown(f"""
            <div class='kpi-card'>
                <div style='font-size:0.7rem;color:#e8871a;font-weight:700;'>{label}</div>
                <div style='color:#1a3a6b;font-weight:700;font-size:1.1rem;margin:4px 0;'>{p1}</div>
                <div style='font-size:1.6rem;font-weight:700;color:#{"e8871a" if v1 > v2 else "1a3a6b"}'>{round(v1,1)}</div>
                <hr style='margin:4px 0;border-color:#e8eaf0;'>
                <div style='color:#1a3a6b;font-weight:700;font-size:1.1rem;margin:4px 0;'>{p2}</div>
                <div style='font-size:1.6rem;font-weight:700;color:#{"e8871a" if v2 > v1 else "1a3a6b"}'>{round(v2,1)}</div>
            </div>""", unsafe_allow_html=True)

        # Radar chart
        st.markdown("<div class='section-hdr'>Radar Chart</div>", unsafe_allow_html=True)
        radar_fields = ["Runs", "Average", "StrikeRate", "Fifties", "Hundreds", "Sixes"]
        # Normalise 0-1
        max_vals = {f: max(r1.get(f, 0), r2.get(f, 0), 1) for f in radar_fields}
        v1_norm = [round(r1.get(f, 0) / max_vals[f], 3) for f in radar_fields]
        v2_norm = [round(r2.get(f, 0) / max_vals[f], 3) for f in radar_fields]
        fig_radar = go.Figure()
        for player, vals, colour in [(p1, v1_norm, "#1a3a6b"), (p2, v2_norm, "#e8871a")]:
            fig_radar.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=radar_fields + [radar_fields[0]],
                fill="toself", name=player,
                line_color=colour, fillcolor=colour.replace(")", ",0.15)").replace("rgb(", "rgba("),
                opacity=0.85
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=True, title="Normalised Batting Radar",
            paper_bgcolor="white", plot_bgcolor="white",
        )
        st.plotly_chart(ipl_fig(fig_radar), use_container_width=True)

    # Season trend overlay
    st.markdown("<div class='section-hdr'>Season-wise Runs Trend</div>", unsafe_allow_html=True)
    stat_choice = st.selectbox("Metric", ["Runs", "Average", "StrikeRate", "6s"], key="cmp_stat")
    d1 = bat[bat["Player"] == p1][["Season", stat_choice]].rename(columns={stat_choice: p1})
    d2 = bat[bat["Player"] == p2][["Season", stat_choice]].rename(columns={stat_choice: p2})
    merged = d1.merge(d2, on="Season", how="outer").sort_values("Season")
    fig_trend = px.line(merged, x="Season", y=[p1, p2],
                        markers=True, color_discrete_sequence=["#1a3a6b", "#e8871a"],
                        title=f"{stat_choice} Comparison – {p1} vs {p2}")
    fig_trend.update_traces(line_width=2.5)
    st.plotly_chart(ipl_fig(fig_trend), use_container_width=True)

    # Bowling comparison (if applicable)
    b1 = bowl_career[bowl_career["Player"] == p1]
    b2 = bowl_career[bowl_career["Player"] == p2]
    if not b1.empty and not b2.empty:
        st.markdown("<div class='section-hdr'>Career Bowling Comparison</div>", unsafe_allow_html=True)
        for label, field in [("Wickets", "Wickets"), ("Economy", "Economy"), ("Bowling Avg", "BowlingAvg")]:
            v1 = b1.iloc[0].get(field, 0)
            v2 = b2.iloc[0].get(field, 0)
            st.write(f"**{label}** → {p1}: `{round(v1,2)}`  |  {p2}: `{round(v2,2)}`")


# ══════════════════════════════════════════════════════════════════
# PAGE 4 – ML PREDICTION
# ══════════════════════════════════════════════════════════════════
elif page == "🤖  ML Prediction":
    st.markdown("<div class='section-hdr'>🤖 Machine Learning Performance Prediction</div>", unsafe_allow_html=True)
    st.caption("Models: Gradient Boosting Regressor (batting) | Random Forest Regressor (bowling)")

    # Model metrics
    col1, col2, col3, col4 = st.columns(4)
    kpi(col1, "Batting MAE (runs)", bat_metrics["MAE"])
    kpi(col2, "Batting R² Score", bat_metrics["R2"])
    kpi(col3, "Bowling MAE (wkts)", bowl_metrics["MAE"])
    kpi(col4, "Bowling R² Score", bowl_metrics["R2"])

    st.markdown("---")

    tab_bat, tab_bowl = st.tabs(["🏏 Batting Prediction", "🎳 Bowling Prediction"])

    with tab_bat:
        st.markdown("#### Configure Player & Season Parameters")
        c1, c2, c3 = st.columns(3)
        with c1:
            sel_player = st.selectbox("Select Batsman", ALL_PLAYERS, key="ml_bat_p")
            sel_season = st.selectbox("Predict For Season", list(range(2024, 2027)), key="ml_bat_s")
        with c2:
            sel_matches = st.slider("Expected Matches", 5, 16, 14, key="ml_bat_m")
            sel_innings = st.slider("Expected Innings", 4, 16, 13, key="ml_bat_i")
        with c3:
            # Pre-fill from historical average
            hist = bat[bat["Player"] == sel_player]
            def_avg = float(hist["Average"].mean()) if not hist.empty else 35.0
            def_sr = float(hist["StrikeRate"].mean()) if not hist.empty else 130.0
            sel_avg = st.number_input("Historical Average", value=round(def_avg, 1), step=0.5)
            sel_sr = st.number_input("Historical Strike Rate", value=round(def_sr, 1), step=0.5)

        if st.button("🔮 Predict Batting Performance"):
            row = bat[bat["Player"] == sel_player]
            team_val = row["Team"].iloc[0] if not row.empty else "MI"
            role_val = row["Role"].iloc[0] if not row.empty else "Batsman"
            hist_50s = int(row["50s"].mean()) if not row.empty else 3
            hist_100s = int(row["100s"].mean()) if not row.empty else 0
            hist_4s = int(row["4s"].mean()) if not row.empty else 35
            hist_6s = int(row["6s"].mean()) if not row.empty else 15

            inp = {
                "Team_enc": int(le_team.transform([team_val])[0]),
                "Role_enc": int(le_role.transform([role_val])[0]),
                "Season": sel_season, "Matches": sel_matches,
                "Innings": sel_innings, "Average": sel_avg,
                "StrikeRate": sel_sr, "50s": hist_50s,
                "100s": hist_100s, "4s": hist_4s, "6s": hist_6s,
            }
            result = predict_batting(bat_model, inp)

            st.markdown("---")
            cr1, cr2, cr3 = st.columns(3)
            kpi(cr1, "Predicted Runs", int(result["predicted_runs"]))
            kpi(cr2, "Lower Bound (85%)", int(result["lower"]))
            kpi(cr3, "Upper Bound (115%)", int(result["upper"]))

            # CI chart
            fig_ci = go.Figure()
            fig_ci.add_trace(go.Bar(x=["Lower", "Predicted", "Upper"],
                                     y=[result["lower"], result["predicted_runs"], result["upper"]],
                                     marker_color=["#8baad4", "#e8871a", "#8baad4"],
                                     text=[int(result["lower"]), int(result["predicted_runs"]), int(result["upper"])],
                                     textposition="outside"))
            fig_ci.update_layout(title=f"{sel_player} – Predicted Runs for {sel_season}",
                                   yaxis_title="Runs", showlegend=False)
            st.plotly_chart(ipl_fig(fig_ci), use_container_width=True)

            # Historical vs predicted
            hist_runs = bat[bat["Player"] == sel_player].sort_values("Season")[["Season", "Runs"]]
            hist_runs = pd.concat([hist_runs,
                pd.DataFrame({"Season": [sel_season], "Runs": [result["predicted_runs"]]})],
                ignore_index=True)
            fig_trend = px.line(hist_runs, x="Season", y="Runs", markers=True,
                                title=f"{sel_player} – Historical + Predicted Runs",
                                color_discrete_sequence=["#1a3a6b"])
            fig_trend.add_vline(x=sel_season - 0.5, line_dash="dash", line_color="#e8871a",
                                annotation_text="Prediction →", annotation_position="top left")
            st.plotly_chart(ipl_fig(fig_trend), use_container_width=True)

    with tab_bowl:
        st.markdown("#### Configure Bowler & Season Parameters")
        c1, c2, c3 = st.columns(3)
        with c1:
            sel_bowler = st.selectbox("Select Bowler", BOWLERS, key="ml_bowl_p")
            sel_season_b = st.selectbox("Predict For Season", list(range(2024, 2027)), key="ml_bowl_s")
        with c2:
            sel_matches_b = st.slider("Expected Matches", 5, 16, 14, key="ml_bowl_m")
            hist_b = bowl[bowl["Player"] == sel_bowler]
            def_overs = float(hist_b["Overs"].mean()) if not hist_b.empty else 48.0
            sel_overs = st.number_input("Expected Overs Bowled", value=round(def_overs, 1), step=0.5)
        with c3:
            def_eco = float(hist_b["Economy"].mean()) if not hist_b.empty else 8.0
            sel_eco = st.number_input("Historical Economy Rate", value=round(def_eco, 2), step=0.1)

        if st.button("🔮 Predict Bowling Performance"):
            brow = bowl[bowl["Player"] == sel_bowler]
            team_val = brow["Team"].iloc[0] if not brow.empty else "MI"
            role_val = brow["Role"].iloc[0] if not brow.empty else "Bowler"

            inp = {
                "Team_enc": int(le_team.transform([team_val])[0]) if team_val in le_team.classes_ else 0,
                "Role_enc": int(le_role.transform([role_val])[0]) if role_val in le_role.classes_ else 0,
                "Season": sel_season_b, "Matches": sel_matches_b,
                "Overs": sel_overs, "Economy": sel_eco,
            }
            result = predict_bowling(bowl_model, inp)

            cr1, cr2, cr3 = st.columns(3)
            kpi(cr1, "Predicted Wickets", int(result["predicted_wickets"]))
            kpi(cr2, "Lower Bound", int(result["lower"]))
            kpi(cr3, "Upper Bound", int(result["upper"]))

            # Historical vs predicted
            hist_wkts = bowl[bowl["Player"] == sel_bowler].sort_values("Season")[["Season", "Wickets"]]
            hist_wkts = pd.concat([hist_wkts,
                pd.DataFrame({"Season": [sel_season_b], "Wickets": [result["predicted_wickets"]]})],
                ignore_index=True)
            fig_wt = px.line(hist_wkts, x="Season", y="Wickets", markers=True,
                             title=f"{sel_bowler} – Historical + Predicted Wickets",
                             color_discrete_sequence=["#e8871a"])
            fig_wt.add_vline(x=sel_season_b - 0.5, line_dash="dash", line_color="#1a3a6b")
            st.plotly_chart(ipl_fig(fig_wt), use_container_width=True)

    # Feature importances
    st.markdown("<div class='section-hdr'>Model Feature Importances</div>", unsafe_allow_html=True)
    bat_fi = bat_model.named_steps["gbr"].feature_importances_
    bat_feats = ["Team", "Role", "Season", "Matches", "Innings", "Average",
                 "StrikeRate", "50s", "100s", "4s", "6s"]
    fi_df = pd.DataFrame({"Feature": bat_feats, "Importance": bat_fi}).sort_values("Importance")
    fig_fi = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                    color="Importance", color_continuous_scale=["#1a3a6b", "#e8871a"],
                    title="Batting Model – Feature Importances (GBR)")
    st.plotly_chart(ipl_fig(fig_fi), use_container_width=True)


# ══════════════════════════════════════════════════════════════════
# PAGE 5 – RANKINGS & MVP
# ══════════════════════════════════════════════════════════════════
elif page == "🏆  Rankings & MVP":
    st.markdown("<div class='section-hdr'>🏆 Player Rankings & MVP Leaderboard</div>", unsafe_allow_html=True)

    tab_bat, tab_bowl, tab_mvp = st.tabs(["🏏 Batting Rankings", "🎳 Bowling Rankings", "⭐ MVP All-Time"])

    with tab_bat:
        top_n = st.slider("Show Top N batsmen", 5, 25, 15, key="rank_bat")
        top_bat = bat_scores.head(top_n)[["Player", "Team", "Role", "Runs",
                                          "Average", "StrikeRate", "Hundreds", "Sixes", "score"]]
        top_bat.index = top_bat.index + 1
        top_bat.index.name = "Rank"
        top_bat = top_bat.rename(columns={"score": "Batting Score"})

        # Highlight #1
        def color_rank(row):
            if row.name == 1:
                return ["background-color: #fff3cd"] * len(row)
            elif row.name <= 3:
                return ["background-color: #e8f4f8"] * len(row)
            return [""] * len(row)

        st.dataframe(top_bat.style.apply(color_rank, axis=1).format(
            {"Batting Score": "{:.1f}", "Average": "{:.2f}", "StrikeRate": "{:.2f}"}),
            use_container_width=True)

        fig_rank = px.bar(top_bat.reset_index(), x="Player", y="Batting Score",
                          color="Team", text="Batting Score",
                          color_discrete_sequence=COLORS,
                          title=f"Top {top_n} IPL Batsmen – Composite Score")
        fig_rank.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        st.plotly_chart(ipl_fig(fig_rank), use_container_width=True)

    with tab_bowl:
        top_n_b = st.slider("Show Top N bowlers", 5, 20, 12, key="rank_bowl")
        top_bw = bowl_scores.head(top_n_b)[["Player", "Team", "Role", "Wickets",
                                             "Economy", "BowlingAvg", "score"]]
        top_bw.index = top_bw.index + 1
        top_bw.index.name = "Rank"
        top_bw = top_bw.rename(columns={"score": "Bowling Score"})
        st.dataframe(top_bw.style.format({"Bowling Score": "{:.1f}", "Economy": "{:.2f}",
                                           "BowlingAvg": "{:.2f}"}), use_container_width=True)

        fig_rbw = px.bar(top_bw.reset_index(), x="Player", y="Bowling Score",
                         color="Team", text="Bowling Score",
                         color_discrete_sequence=COLORS,
                         title=f"Top {top_n_b} IPL Bowlers – Composite Score")
        fig_rbw.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        st.plotly_chart(ipl_fig(fig_rbw), use_container_width=True)

    with tab_mvp:
        st.markdown("#### Overall MVP Score (Batting 55% + Bowling 45%)")
        top_mvp = mvp_df.head(20).copy()
        top_mvp.index = top_mvp.index + 1
        top_mvp.index.name = "MVP Rank"
        st.dataframe(top_mvp.style.format({"bat_score": "{:.1f}", "bowl_score": "{:.1f}",
                                            "mvp_score": "{:.1f}"}), use_container_width=True)

        fig_mvp = px.treemap(mvp_df.head(15),
                              path=["Team", "Player"], values="mvp_score",
                              color="mvp_score",
                              color_continuous_scale=["#1a3a6b", "#e8871a"],
                              title="MVP Score Treemap – Top 15 Players")
        st.plotly_chart(ipl_fig(fig_mvp), use_container_width=True)

        fig_bubble = px.scatter(mvp_df.head(20), x="bat_score", y="bowl_score",
                                size="mvp_score", hover_name="Player", color="Team",
                                color_discrete_sequence=COLORS,
                                title="MVP Scatter – Batting Score vs Bowling Score")
        st.plotly_chart(ipl_fig(fig_bubble), use_container_width=True)


# ══════════════════════════════════════════════════════════════════
# PAGE 6 – PDF REPORT EXPORT
# ══════════════════════════════════════════════════════════════════
elif page == "📄  PDF Report Export":
    st.markdown("<div class='section-hdr'>📄 Generate & Download PDF Report</div>", unsafe_allow_html=True)
    st.markdown("Select any player to generate a comprehensive performance PDF report.")

    sel = st.selectbox("Choose Player", ALL_PLAYERS)

    # Preview KPIs
    r = bat_career[bat_career["Player"] == sel]
    if not r.empty:
        r = r.iloc[0]
        c1, c2, c3, c4, c5 = st.columns(5)
        kpi(c1, "Runs", int(r.get("Runs", 0)))
        kpi(c2, "Average", round(r.get("Average", 0), 2))
        kpi(c3, "Strike Rate", round(r.get("StrikeRate", 0), 2))
        kpi(c4, "Centuries", int(r.get("Hundreds", 0)))
        kpi(c5, "Sixes", int(r.get("Sixes", 0)))

    # Get rank info
    mvp_row = mvp_df[mvp_df["Player"] == sel]
    mvp_rank = int(mvp_row.index[0]) + 1 if not mvp_row.empty else None
    bs_row = bat_scores[bat_scores["Player"] == sel]
    bw_row = bowl_scores[bowl_scores["Player"] == sel]
    bat_sc = float(bs_row.iloc[0]["score"]) if not bs_row.empty else None
    bowl_sc = float(bw_row.iloc[0]["score"]) if not bw_row.empty else None

    st.markdown("---")
    st.markdown("**Report will include:**")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        - ✅ Player banner with team & role
        - ✅ Career KPI highlight boxes
        - ✅ Season-by-season batting table
        """)
    with col2:
        st.markdown("""
        - ✅ Season-by-season bowling table (if applicable)
        - ✅ Analytics composite scores
        - ✅ MVP rank & university branding
        """)

    if st.button(f"📥 Generate PDF Report for {sel}"):
        bowl_season_sel = bowl[bowl["Player"] == sel] if sel in BOWLERS else None
        pdf_bytes = generate_player_report(
            player=sel,
            bat_season=bat,
            bowl_season=bowl_season_sel,
            bat_career=bat_career,
            bowl_career=bowl_career if sel in BOWLERS else None,
            mvp_rank=mvp_rank,
            bat_score=bat_sc,
            bowl_score=bowl_sc,
        )
        st.success(f"✅ Report generated for **{sel}**! Click below to download.")
        st.download_button(
            label="⬇️ Download PDF Report",
            data=pdf_bytes,
            file_name=f"IPL_Report_{sel.replace(' ', '_')}.pdf",
            mime="application/pdf",
        )

    st.markdown("---")
    st.markdown("#### Batch Export – All Players")
    if st.button("📦 Generate All Reports (ZIP)"):
        import zipfile, io as _io
        zip_buf = _io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            for player in ALL_PLAYERS:
                mvp_row = mvp_df[mvp_df["Player"] == player]
                mvp_rank_ = int(mvp_row.index[0]) + 1 if not mvp_row.empty else None
                bs_row_ = bat_scores[bat_scores["Player"] == player]
                bw_row_ = bowl_scores[bowl_scores["Player"] == player]
                bat_sc_ = float(bs_row_.iloc[0]["score"]) if not bs_row_.empty else None
                bowl_sc_ = float(bw_row_.iloc[0]["score"]) if not bw_row_.empty else None
                bowl_sel = bowl if player in BOWLERS else None
                pdf_ = generate_player_report(
                    player=player,
                    bat_season=bat, bowl_season=bowl_sel,
                    bat_career=bat_career,
                    bowl_career=bowl_career if player in BOWLERS else None,
                    mvp_rank=mvp_rank_, bat_score=bat_sc_, bowl_score=bowl_sc_,
                )
                zf.writestr(f"IPL_Report_{player.replace(' ', '_')}.pdf", pdf_)
        st.download_button(
            label="⬇️ Download All Reports (ZIP)",
            data=zip_buf.getvalue(),
            file_name="IPL_All_Player_Reports.zip",
            mime="application/zip",
        )
