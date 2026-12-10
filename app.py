"""
Patterns of Insecurity Incidents in Nigeria: Interactive Plotly Dash Dashboard.
SEN 381 Data Science Project - Group 22 (Veritas University, Abuja).

Answers Research Questions RQ1 to RQ4 using pre-aggregated transformative
summary tables derived from ACLED weekly Admin-1 data for Nigeria (2018-2026).

Run locally:   python app.py          then open http://127.0.0.1:8050
Run on Render: gunicorn app:server    (see render.yaml)
"""
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, Input, Output, dcc, html

# ---------------------------------------------------------------------------
# 1. Load pre-aggregated summary data and build fixed EDA tables
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

df = pd.read_csv(os.path.join(DATA_DIR, "monthly_state_subevent.csv"))
month_weeks = pd.read_csv(os.path.join(DATA_DIR, "month_weeks.csv"))
season = pd.read_csv(os.path.join(DATA_DIR, "seasonality_monthly.csv"))
buckets = pd.read_csv(os.path.join(DATA_DIR, "event_count_buckets.csv"))
meta = pd.read_csv(os.path.join(DATA_DIR, "summary_meta.csv")).iloc[0]

df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
pv = df[df["political_violence"] == 1].copy()

EVENT_TYPES = [
    "Battles",
    "Explosions/Remote violence",
    "Violence against civilians",
    "Riots",
    "Protests",
    "Strategic developments",
]
STATES = sorted(df["admin1"].unique())
YEARS = sorted(df["year"].unique())
N26 = int(meta["n_weeks_2026"])

# Consistent Group 22 palette (matches M3 notebook)
DARK = "#2F4B52"
ACCENT = "#C4501B"
MUTED = "#7A8F94"
LIGHT_BG = "#F3F5F6"
EVENT_COLOURS = {
    "Battles": "#C4501B",
    "Explosions/Remote violence": "#D9822B",
    "Violence against civilians": "#2F4B52",
    "Riots": "#5E8B7E",
    "Protests": "#7A8F94",
    "Strategic developments": "#A8B5B8",
}

# Headline KPIs (political violence scope, matching M3)
TOTAL_CLEAN_RECORDS = int(df["records"].sum())
PV_RECORDS = int(pv["records"].sum())
PV_EVENTS = int(pv["events"].sum())
PV_FATALITIES = int(pv["fatalities"].sum())
ALL_FATALITIES = int(df["fatalities"].sum())
PV_FATAL_PCT = pv["fatal_records"].sum() / PV_RECORDS * 100
ALL_FATAL_PCT = df["fatal_records"].sum() / TOTAL_CLEAN_RECORDS * 100
PV_FATAL_SHARE = PV_FATALITIES / ALL_FATALITIES * 100

yearly_pv = pv.groupby("year", as_index=True).agg(
    records=("records", "sum"),
    events=("events", "sum"),
    fatalities=("fatalities", "sum"),
)
yearly_pv["fpe"] = (yearly_pv["fatalities"] / yearly_pv["events"]).round(2)
EV_GROWTH = yearly_pv.loc[2025, "events"] / yearly_pv.loc[2018, "events"]

states_pv = pv.groupby("admin1", as_index=True).agg(
    events=("events", "sum"),
    fatalities=("fatalities", "sum"),
    records=("records", "sum"),
    fatal_records=("fatal_records", "sum"),
)
states_pv["share_pct"] = states_pv["fatalities"] / PV_FATALITIES * 100
states_pv["fpe"] = states_pv["fatalities"] / states_pv["events"]
TOP10_STATES = states_pv.sort_values("fatalities", ascending=False).head(10)
TOP5_SHARE = TOP10_STATES["share_pct"].round(1).head(5).sum()
BORNO_SHARE = states_pv.loc["Borno", "share_pct"]
BORNO_FAT = int(states_pv.loc["Borno", "fatalities"])

by_state_year = pv.pivot_table(
    index="year", columns="admin1", values="fatalities", aggfunc="sum", fill_value=0
)
share_by_year = by_state_year.div(by_state_year.sum(axis=1), axis=0) * 100


# ---------------------------------------------------------------------------
# 2. Small helpers for a consistent look
# ---------------------------------------------------------------------------
def style(fig, height=390):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=45, r=20, t=48, b=42),
        font=dict(family="Segoe UI, Arial, sans-serif", size=13, color="#1E2B2E"),
        legend=dict(orientation="h", y=-0.22, x=0),
    )
    return fig


def kpi(value, label, sub=""):
    children = [
        html.Div(value, className="kpi-value"),
        html.Div(label, className="kpi-label"),
    ]
    if sub:
        children.append(html.Div(sub, className="kpi-sub"))
    return html.Div(children, className="kpi")


def section(code, question, finding, graph_id):
    return html.Div(
        [
            html.Div(code, className="q-code"),
            html.H3(question),
            html.P(finding, className="finding"),
            dcc.Graph(
                id=graph_id,
                config={"displaylogo": False, "topojsonURL": "/assets/"},
            ),
        ],
        className="card",
    )


def empty_figure(message="No records match the current filters."):
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color=MUTED),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, 340)


# ---------------------------------------------------------------------------
# 3. Page layout
# ---------------------------------------------------------------------------
app = Dash(__name__, title="Nigeria Insecurity Patterns · SEN 381 Group 22")
server = app.server  # Render (gunicorn) looks for this object

app.index_string = """<!DOCTYPE html>
<html>
<head>
{%metas%}
<title>{%title%}</title>
{%favicon%}
{%css%}
<style>
  body { margin: 0; background: #f3f5f6; font-family: 'Segoe UI', Arial, sans-serif; color: #1e2b2e; }
  .header { background: #2f4b52; color: #fff; padding: 22px 32px; border-bottom: 4px solid #c4501b; }
  .header h1 { margin: 0; font-size: 27px; letter-spacing: -0.2px; }
  .header p { margin: 6px 0 0; opacity: 0.88; font-size: 14px; line-height: 1.45; }
  .wrap { max-width: 1260px; margin: 0 auto; padding: 20px; }
  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 18px; }
  .kpi { background: #fff; border-radius: 10px; padding: 16px 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.08);
         border-top: 3px solid #2f4b52; }
  .kpi:nth-child(2) { border-top-color: #c4501b; }
  .kpi-value { font-size: 28px; font-weight: 700; color: #2f4b52; }
  .kpi:nth-child(2) .kpi-value { color: #c4501b; }
  .kpi-label { font-size: 13px; color: #475a5e; margin-top: 2px; font-weight: 600; }
  .kpi-sub { font-size: 12px; color: #6d7f84; margin-top: 2px; }
  .filters { background: #fff; border-radius: 10px; padding: 16px 22px; margin-bottom: 18px;
             box-shadow: 0 1px 3px rgba(0,0,0,0.08);
             display: grid; grid-template-columns: 1fr 1fr; gap: 16px 28px; align-items: start; }
  .filters > div > label { font-weight: 600; font-size: 13px; display: block; margin-bottom: 8px; color: #2f4b52; }
  .scope-radio { display: flex; gap: 20px; align-items: center; padding-top: 4px; }
  .scope-radio label { display: inline-flex; align-items: center; gap: 6px; font-size: 13.5px; cursor: pointer; margin: 0; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  .card { background: #fff; border-radius: 10px; padding: 16px 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
  .card h3 { margin: 2px 0 8px; font-size: 17px; color: #1e2b2e; }
  .q-code { font-size: 12px; font-weight: 700; color: #c4501b; letter-spacing: 0.4px; }
  .finding { margin: 0 0 8px; font-size: 13.5px; color: #223539; background: #edf3f4;
             border-left: 3px solid #2f4b52; padding: 8px 11px; border-radius: 0 6px 6px 0; line-height: 1.4; }
  .full { grid-column: 1 / -1; }
  .foot { font-size: 12px; color: #5f7074; margin-top: 20px; line-height: 1.55;
          background: #fff; padding: 14px 18px; border-radius: 10px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }
  @media (max-width: 960px) { .grid, .kpis, .filters { grid-template-columns: 1fr; } }
</style>
</head>
<body>
{%app_entry%}
<footer>{%config%}{%scripts%}{%renderer%}</footer>
</body>
</html>"""

app.layout = html.Div(
    [
        html.Div(
            [
                html.H1("Patterns of Insecurity Incidents in Nigeria (2018 – 2026)"),
                html.P(
                    "SEN 381 Data Science Project · Group 22 (Veritas University, Abuja) · "
                    "Transformative summaries of ACLED weekly Admin-1 data (accessed 13 November 2026). "
                    "Patterns are reported factually and respectfully without assigning blame."
                ),
            ],
            className="header",
        ),
        html.Div(
            [
                # Headline KPI row
                html.Div(
                    [
                        kpi(
                            f"{PV_RECORDS:,}",
                            "political violence records",
                            f"of {TOTAL_CLEAN_RECORDS:,} cleaned rows (99.7% of deaths)",
                        ),
                        kpi(
                            f"{PV_FATALITIES:,}",
                            "reported fatalities",
                            f"across {PV_EVENTS:,} events (4.9x rise, 2018–2025)",
                        ),
                        kpi(
                            f"{PV_FATAL_PCT:.1f}%",
                            "records with >= 1 fatality",
                            f"{ALL_FATAL_PCT:.1f}% across all event types",
                        ),
                        kpi(
                            f"Borno ({BORNO_SHARE:.1f}%)",
                            "top hotspot state",
                            f"{BORNO_FAT:,} deaths; top 5 states = {TOP5_SHARE:.1f}%",
                        ),
                    ],
                    className="kpis",
                ),
                # Filter bar (2x2 layout so the Years slider has plenty of room)
                html.Div(
                    [
                        html.Div(
                            [
                                html.Label("Analysis Scope"),
                                dcc.RadioItems(
                                    options=[
                                        {"label": "Political violence", "value": "pv"},
                                        {"label": "All event types", "value": "all"},
                                    ],
                                    value="pv",
                                    id="scope",
                                    inline=True,
                                    className="scope-radio",
                                ),
                            ]
                        ),
                        html.Div(
                            [
                                html.Label("Years"),
                                dcc.RangeSlider(
                                    min=int(min(YEARS)),
                                    max=int(max(YEARS)),
                                    step=1,
                                    value=[int(min(YEARS)), int(max(YEARS))],
                                    id="years",
                                    marks={int(y): str(y) for y in YEARS},
                                ),
                            ]
                        ),
                        html.Div(
                            [
                                html.Label("Event Types (filtered charts)"),
                                dcc.Dropdown(
                                    options=[{"label": e, "value": e} for e in EVENT_TYPES],
                                    value=[],
                                    multi=True,
                                    id="event_types",
                                    placeholder="All event types in scope...",
                                ),
                            ]
                        ),
                        html.Div(
                            [
                                html.Label("States (leave empty for all 37)"),
                                dcc.Dropdown(
                                    options=[{"label": s, "value": s} for s in STATES],
                                    value=[],
                                    multi=True,
                                    id="states",
                                    placeholder="All 36 states + FCT",
                                ),
                            ]
                        ),
                    ],
                    className="filters",
                ),
                # Cards grid
                html.Div(
                    [
                        html.Div(
                            section(
                                "RQ1 · TIME TRENDS (FILTERED)",
                                "How do recorded events and reported fatalities vary by month?",
                                "Events rose sharply after 2019, peaking at 844 in June 2026, while monthly "
                                "reported fatalities peaked at 1,858 in April 2026 (full months with >= 4 weeks; "
                                "partial November 2026 excluded).",
                                "monthly_trend",
                            ),
                            className="full",
                        ),
                        section(
                            "RQ1 · YEARLY TRAJECTORY",
                            "Events grew 4.9x (2018–2025) while fatalities per event fell by half",
                            f"Annual events grew from {int(yearly_pv.loc[2018, 'events']):,} (2018) to "
                            f"{int(yearly_pv.loc[2025, 'events']):,} (2025). Fatalities per event dropped from "
                            f"{yearly_pv.loc[2018, 'fpe']:.2f} to {yearly_pv.loc[2026, 'fpe']:.2f}. In the first "
                            f"{N26} weeks of 2026, events rose {meta['events_2026_pct_chg']:+.1f}% and fatalities "
                            f"changed {meta['fatalities_2026_pct_chg']:+.1f}% vs. the same weeks of 2025.",
                            "yearly_bar",
                        ),
                        section(
                            "RQ2 · HOTSPOTS (FILTERED)",
                            "Which states record the most reported fatalities?",
                            f"Five northern states account for {TOP5_SHARE:.1f}% of all political violence fatalities: "
                            f"Borno ({BORNO_SHARE:.1f}%, 5.22 deaths/event), Zamfara (13.4%), Katsina (8.0%), "
                            f"Niger (7.4%), and Kaduna (6.8%).",
                            "top_states",
                        ),
                        section(
                            "RQ2 · GEOGRAPHIC MAP (FILTERED)",
                            "State-level hotspot map across Nigeria (state centroids)",
                            "Larger, darker circles show states with higher reported fatalities for the chosen "
                            "filters. Hover over any state for exact events, fatalities, and fatality rate.",
                            "nigeria_map",
                        ),
                        section(
                            "RQ3 · EVENT LETHALITY (FILTERED)",
                            "What share of weekly records include a fatality, by sub-event type?",
                            "Sub-event type separates fatal records sharply: Suicide bomb (100%), Air/drone strike "
                            "(87.3%, 10.3 deaths/event), Attack (81.2%), and Armed clash (80.0%) vs. Mob violence "
                            "(46.4%) and Abduction/forced disappearance (0.0% across 3,184 records).",
                            "subevent_rate",
                        ),
                        html.Div(
                            section(
                                "RQ2 · SHIFTING HOTSPOTS (2018–2026)",
                                "Have Nigeria's main fatality hotspots shifted since 2018?",
                                f"Yes. Borno's share of annual national fatalities fell from "
                                f"{share_by_year.loc[2018, 'Borno']:.1f}% in 2018 to "
                                f"{share_by_year.loc[2025, 'Borno']:.1f}% in 2025, while Katsina climbed from "
                                f"{share_by_year.loc[2018, 'Katsina']:.1f}% to "
                                f"{share_by_year.loc[2025, 'Katsina']:.1f}% and Niger from "
                                f"{share_by_year.loc[2018, 'Niger']:.1f}% to "
                                f"{share_by_year.loc[2025, 'Niger']:.1f}%.",
                                "hotspot_heatmap",
                            ),
                            className="full",
                        ),
                        section(
                            "RQ3 · SEASONALITY (FULL YEARS 2018–2025)",
                            "Is there a seasonal pattern across calendar months?",
                            f"Weekly reported fatalities average {meta['mar_jun_avg_weekly_fatalities']:.0f} in "
                            f"March–June (+37%) vs. {meta['jul_dec_avg_weekly_fatalities']:.0f} in July–December, "
                            "even though weekly event counts remain steady (61 to 72 per week year-round).",
                            "seasonality",
                        ),
                        section(
                            "RQ4 · FATALITY DRIVERS & SCOPE",
                            "Do busier weekly records more often involve at least one fatality?",
                            "Records with 10+ events are fatal 95.7% of the time vs. 52.0% for single-event records. "
                            "Part of this link is mechanical (more events = more chances of a death), which informs "
                            "feature selection for M4/M5 modelling.",
                            "event_buckets",
                        ),
                    ],
                    className="grid",
                ),
                html.Div(
                    [
                        html.Strong("Data & Attribution: "),
                        "Derived from ACLED (Armed Conflict Location & Event Data) aggregated weekly Admin-1 data "
                        "for Nigeria (weeks starting 30 Dec 2017 to 31 Oct 2026), accessed 13 November 2026 "
                        "(https://acleddata.com). To comply with ACLED's Content Usage Terms, this dashboard uses "
                        "pre-aggregated transformative summary tables rather than raw weekly files. ",
                        html.Strong("Notes: "),
                        "All figures represent reported incidents and fatalities. Filtered charts respond to the "
                        "controls above; fixed EDA charts show the full political violence benchmark from M3.",
                    ],
                    className="foot",
                ),
            ],
            className="wrap",
        ),
    ]
)


# ---------------------------------------------------------------------------
# 4. Callbacks: filtered charts + fixed benchmark charts
# ---------------------------------------------------------------------------
@app.callback(
    Output("monthly_trend", "figure"),
    Output("top_states", "figure"),
    Output("nigeria_map", "figure"),
    Output("subevent_rate", "figure"),
    Input("scope", "value"),
    Input("event_types", "value"),
    Input("states", "value"),
    Input("years", "value"),
)
def update_filtered(scope, event_types, states, years):
    sel = df[df["year"].between(years[0], years[1])].copy()
    if scope == "pv":
        sel = sel[sel["political_violence"] == 1]
    if event_types:
        sel = sel[sel["event_type"].isin(event_types)]
    if states:
        sel = sel[sel["admin1"].isin(states)]

    if sel.empty:
        ef = empty_figure()
        return ef, ef, ef, ef

    # 1. RQ1 Monthly trend (exclude partial months with < 4 weeks, i.e., Nov 2026)
    mon = (
        sel.groupby(["year", "month", "date"], as_index=False)
        .agg(events=("events", "sum"), fatalities=("fatalities", "sum"))
        .merge(month_weeks, on=["year", "month"], how="left")
    )
    mon = mon[mon["weeks"] >= 4].sort_values("date")

    fig_trend = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=("Events per month", "Reported fatalities per month"),
    )
    fig_trend.add_trace(
        go.Scatter(
            x=mon["date"],
            y=mon["events"],
            name="Events",
            mode="lines",
            line=dict(color=DARK, width=2.3),
            hovertemplate="%{x|%b %Y}: %{y:,} events<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig_trend.add_trace(
        go.Scatter(
            x=mon["date"],
            y=mon["fatalities"],
            name="Reported fatalities",
            mode="lines",
            line=dict(color=ACCENT, width=2.3),
            hovertemplate="%{x|%b %Y}: %{y:,} fatalities<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig_trend.update_yaxes(title_text="Events", row=1, col=1)
    fig_trend.update_yaxes(title_text="Fatalities", row=2, col=1)
    fig_trend.update_xaxes(title_text="Month", row=2, col=1)
    style(fig_trend, 450)
    fig_trend.update_layout(showlegend=False, margin=dict(l=55, r=20, t=40, b=40))

    # 2. RQ2 Top 10 states horizontal bar
    st = (
        sel.groupby(["admin1", "centroid_latitude", "centroid_longitude"], as_index=False)
        .agg(
            records=("records", "sum"),
            fatal_records=("fatal_records", "sum"),
            events=("events", "sum"),
            fatalities=("fatalities", "sum"),
        )
    )
    st["fatal_rate"] = (st["fatal_records"] / st["records"] * 100).round(1)
    st["fpe"] = (st["fatalities"] / st["events"]).round(2)

    top_st = st.sort_values("fatalities", ascending=False).head(10).iloc[::-1]
    fig_states = go.Figure(
        go.Bar(
            x=top_st["fatalities"],
            y=top_st["admin1"],
            orientation="h",
            marker_color=ACCENT,
            text=[f"{int(v):,}" for v in top_st["fatalities"]],
            textposition="outside",
            customdata=np.stack(
                [top_st["events"], top_st["fpe"], top_st["fatal_rate"]], axis=-1
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Fatalities: %{x:,}<br>"
                "Events: %{customdata[0]:,}<br>"
                "Fatalities/event: %{customdata[1]:.2f}<br>"
                "Fatal records: %{customdata[2]:.1f}%<extra></extra>"
            ),
        )
    )
    xmax = max(top_st["fatalities"].max(), 1)
    fig_states.update_xaxes(title="Reported fatalities", range=[0, xmax * 1.18])
    fig_states.update_yaxes(title="")
    style(fig_states, 400)
    fig_states.update_layout(margin=dict(l=90, r=25, t=25, b=45))

    # 3. RQ2 Nigeria state hotspot map (offline TopoJSON via /assets/)
    st_map = st.copy()
    st_map["size_metric"] = st_map["fatalities"].clip(lower=1)
    fig_map = px.scatter_geo(
        st_map,
        lat="centroid_latitude",
        lon="centroid_longitude",
        size="size_metric",
        color="fatalities",
        hover_name="admin1",
        hover_data={
            "fatalities": ":,",
            "events": ":,",
            "fatal_rate": ":.1f",
            "fpe": ":.2f",
            "centroid_latitude": False,
            "centroid_longitude": False,
            "size_metric": False,
        },
        color_continuous_scale="OrRd",
        size_max=28,
        labels={
            "fatalities": "Fatalities",
            "events": "Events",
            "fatal_rate": "Fatal records (%)",
            "fpe": "Fatalities / event",
        },
    )
    fig_map.update_geos(
        scope="africa",
        lataxis_range=[3.8, 14.3],
        lonaxis_range=[2.3, 15.1],
        showcountries=True,
        countrycolor="#666",
        showland=True,
        landcolor="#f4f1ea",
        showlakes=True,
        lakecolor="#cfe3f2",
        showocean=True,
        oceancolor="#e6f1f8",
        resolution=50,
    )
    style(fig_map, 400)
    fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0))

    # 4. RQ3 Sub-event fatality rate
    sub = (
        sel.groupby("sub_event_type", as_index=False)
        .agg(
            records=("records", "sum"),
            fatal_records=("fatal_records", "sum"),
            events=("events", "sum"),
            fatalities=("fatalities", "sum"),
        )
    )
    sub["pct_fatal"] = (sub["fatal_records"] / sub["records"] * 100).round(1)
    sub["fpe"] = (sub["fatalities"] / sub["events"]).round(2)
    sub = sub.sort_values("pct_fatal", ascending=True)

    fig_sub = go.Figure(
        go.Bar(
            x=sub["pct_fatal"],
            y=sub["sub_event_type"],
            orientation="h",
            marker_color=DARK,
            text=[f"{p:.1f}% (n={int(n):,})" for p, n in zip(sub["pct_fatal"], sub["records"])],
            textposition="outside",
            customdata=np.stack([sub["events"], sub["fatalities"], sub["fpe"]], axis=-1),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Fatal records: %{x:.1f}%<br>"
                "Events: %{customdata[0]:,}<br>"
                "Fatalities: %{customdata[1]:,}<br>"
                "Fatalities/event: %{customdata[2]:.2f}<extra></extra>"
            ),
        )
    )
    fig_sub.update_xaxes(title="% of weekly records with >= 1 fatality", range=[0, 128])
    fig_sub.update_yaxes(title="")
    style(fig_sub, 420)
    fig_sub.update_layout(margin=dict(l=185, r=20, t=20, b=45))

    return fig_trend, fig_states, fig_map, fig_sub


def build_fixed_figures():
    """Charts answering fixed benchmark questions on the full political violence scope."""
    # 1. Yearly events vs fatalities + fatalities per event line
    yr_labels = [str(y) if y != 2026 else f"2026<br>({N26} wks)" for y in yearly_pv.index]
    fig_yearly = make_subplots(specs=[[{"secondary_y": True}]])
    fig_yearly.add_trace(
        go.Bar(
            x=yr_labels,
            y=yearly_pv["events"],
            name="Events",
            marker_color=DARK,
            hovertemplate="%{x}: %{y:,} events<extra></extra>",
        ),
        secondary_y=False,
    )
    fig_yearly.add_trace(
        go.Bar(
            x=yr_labels,
            y=yearly_pv["fatalities"],
            name="Reported fatalities",
            marker_color=ACCENT,
            hovertemplate="%{x}: %{y:,} fatalities<extra></extra>",
        ),
        secondary_y=False,
    )
    fig_yearly.add_trace(
        go.Scatter(
            x=yr_labels,
            y=yearly_pv["fpe"],
            name="Fatalities / event",
            mode="lines+markers+text",
            text=[f"{v:.2f}" for v in yearly_pv["fpe"]],
            textposition="top center",
            line=dict(color="#111", width=2.2, dash="dot"),
            marker=dict(size=7),
            hovertemplate="%{x}: %{y:.2f} fatalities/event<extra></extra>",
        ),
        secondary_y=True,
    )
    fig_yearly.update_layout(barmode="group")
    fig_yearly.update_yaxes(title_text="Count per year", secondary_y=False)
    fig_yearly.update_yaxes(title_text="Fatalities / event", range=[0, 5.5], secondary_y=True)
    style(fig_yearly, 400)

    # 2. State x Year fatality heatmap (Top 10 states)
    top10_names = list(TOP10_STATES.index)
    heat = (
        pv[pv["admin1"].isin(top10_names)]
        .pivot_table(index="admin1", columns="year", values="fatalities", aggfunc="sum", fill_value=0)
        .loc[top10_names]
    )
    heat_cols = [str(c) if c != 2026 else f"2026 ({N26}w)" for c in heat.columns]
    fig_heat = go.Figure(
        go.Heatmap(
            z=heat.values,
            x=heat_cols,
            y=heat.index,
            colorscale="Oranges",
            text=[[f"{int(v):,}" for v in row] for row in heat.values],
            texttemplate="%{text}",
            textfont=dict(size=11),
            hovertemplate="<b>%{y} (%{x})</b><br>Reported fatalities: %{z:,}<extra></extra>",
            colorbar=dict(title="Fatalities"),
        )
    )
    fig_heat.update_yaxes(autorange="reversed")
    style(fig_heat, 430)
    fig_heat.update_layout(margin=dict(l=90, r=20, t=20, b=40))

    # 3. Seasonality (full years 2018-2025)
    fig_season = make_subplots(specs=[[{"secondary_y": True}]])
    bar_colors = [ACCENT if m in (3, 4, 5, 6) else "#E0A890" for m in season["month"]]
    fig_season.add_trace(
        go.Bar(
            x=season["month_name"],
            y=season["avg_weekly_fatalities"],
            name="Avg weekly fatalities",
            marker_color=bar_colors,
            text=[f"{v:.0f}" for v in season["avg_weekly_fatalities"]],
            textposition="outside",
            hovertemplate="%{x}: %{y:.1f} avg weekly fatalities<extra></extra>",
        ),
        secondary_y=False,
    )
    fig_season.add_trace(
        go.Scatter(
            x=season["month_name"],
            y=season["avg_weekly_events"],
            name="Avg weekly events",
            mode="lines+markers",
            line=dict(color=DARK, width=2.8),
            marker=dict(size=7),
            hovertemplate="%{x}: %{y:.1f} avg weekly events<extra></extra>",
        ),
        secondary_y=True,
    )
    fig_season.update_yaxes(
        title_text="Avg weekly fatalities", range=[0, 265], secondary_y=False
    )
    fig_season.update_yaxes(
        title_text="Avg weekly events", range=[40, 85], secondary_y=True
    )
    style(fig_season, 390)

    # 4. Event-count buckets vs fatality share (RQ4)
    bucket_colors = ["#7A8F94", "#557177", "#2F4B52", "#C4501B"]
    fig_buckets = go.Figure(
        go.Bar(
            x=buckets["bucket"],
            y=buckets["pct_with_fatality"],
            marker_color=bucket_colors,
            text=[
                f"{p:.1f}%<br>(n={int(n):,})"
                for p, n in zip(buckets["pct_with_fatality"], buckets["records"])
            ],
            textposition="outside",
            customdata=np.stack(
                [buckets["records"], buckets["total_events"], buckets["total_fatalities"]],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Fatal records: %{y:.1f}%<br>"
                "Records: %{customdata[0]:,}<br>"
                "Total events: %{customdata[1]:,}<br>"
                "Total fatalities: %{customdata[2]:,}<extra></extra>"
            ),
        )
    )
    fig_buckets.update_yaxes(
        title="% of weekly records with >= 1 fatality", range=[0, 114]
    )
    fig_buckets.update_xaxes(title="Events combined in a weekly state × sub-event record")
    style(fig_buckets, 390)

    return fig_yearly, fig_heat, fig_season, fig_buckets


@app.callback(
    Output("yearly_bar", "figure"),
    Output("hotspot_heatmap", "figure"),
    Output("seasonality", "figure"),
    Output("event_buckets", "figure"),
    Input("scope", "id"),
)
def draw_fixed(_):
    return build_fixed_figures()


if __name__ == "__main__":
    # Render sets the PORT environment variable; locally default to 8050
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8050)), debug=False)
