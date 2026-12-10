"""
Prepare ACLED-compliant, pre-aggregated summary CSVs for the Group 22 dashboard.

Why this script exists:
ACLED's Content Usage Terms restrict republishing row-level licensed data in a
public repository and require external publications to be transformative so the
original dataset cannot be recreated. This script transforms the cleaned weekly
M2 file into monthly/summary aggregate tables in data/ while keeping every
metric identical to Group22_M3_EDA_Notebook.ipynb.

Usage (local only, when updating from M2 cleaned data):
    python prepare_dashboard_data.py [path/to/Group22_M2_Cleaned_Data.csv]
"""
import os
import sys
import pandas as pd
import numpy as np

DEFAULT_SOURCE = (
    "/mnt/c/Users/justi/Documents/"
    "insecurity_patterns_in_nigeria_data_science_and_classification/"
    "M2/Group22_M2_Cleaned_Data.csv"
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
os.makedirs(DATA_DIR, exist_ok=True)


def main():
    src_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SOURCE
    if not os.path.exists(src_path):
        raise FileNotFoundError(
            f"Cleaned M2 CSV not found at {src_path}. "
            "Pass its path as an argument: python prepare_dashboard_data.py <path>"
        )

    df = pd.read_csv(src_path, parse_dates=["week"])
    pv = df[df["political_violence"] == 1].copy()

    # 1. Monthly state x sub-event summary (supports all interactive filters)
    monthly_state_sub = (
        df.groupby(
            [
                "year",
                "month",
                "admin1",
                "centroid_latitude",
                "centroid_longitude",
                "event_type",
                "sub_event_type",
                "political_violence",
            ],
            as_index=False,
        )
        .agg(
            records=("events", "size"),
            fatal_records=("has_fatality", "sum"),
            events=("events", "sum"),
            fatalities=("fatalities", "sum"),
        )
        .sort_values(["year", "month", "admin1", "event_type", "sub_event_type"])
        .reset_index(drop=True)
    )
    monthly_state_sub.to_csv(
        os.path.join(DATA_DIR, "monthly_state_subevent.csv"), index=False
    )

    # 2. Distinct weeks per (year, month) so partial months (Nov 2026 = 1 week)
    #    can be excluded from monthly trend charts, matching M3 Section 2.2
    month_weeks = (
        pv.groupby(["year", "month"], as_index=False)["week"]
        .nunique()
        .rename(columns={"week": "weeks"})
        .sort_values(["year", "month"])
        .reset_index(drop=True)
    )
    month_weeks.to_csv(os.path.join(DATA_DIR, "month_weeks.csv"), index=False)

    # 3. Calendar-month seasonality (full years 2018-2025, average per week)
    #    Matches M3 Section 5 exactly
    weekly = (
        pv[pv["year"] <= 2025]
        .groupby(["week", "month"], as_index=False)
        .agg(events=("events", "sum"), fatalities=("fatalities", "sum"))
    )
    month_names = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    season = (
        weekly.groupby("month", as_index=False)
        .agg(
            weeks=("week", "nunique"),
            avg_weekly_events=("events", "mean"),
            avg_weekly_fatalities=("fatalities", "mean"),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
    season["month_name"] = [month_names[m - 1] for m in season["month"]]
    season["avg_weekly_events"] = season["avg_weekly_events"].round(1)
    season["avg_weekly_fatalities"] = season["avg_weekly_fatalities"].round(1)
    season.to_csv(os.path.join(DATA_DIR, "seasonality_monthly.csv"), index=False)

    # 4. Event-count buckets vs fatality share (political violence)
    #    Matches M3 Section 6.2 exactly
    groups = pd.cut(
        pv["events"],
        [0, 1, 3, 9, np.inf],
        labels=["1 event", "2 to 3 events", "4 to 9 events", "10 or more events"],
    )
    buckets = (
        pv.groupby(groups, observed=True)
        .agg(
            records=("has_fatality", "size"),
            fatal_records=("has_fatality", "sum"),
            pct_with_fatality=("has_fatality", lambda s: round(s.mean() * 100, 1)),
            total_events=("events", "sum"),
            total_fatalities=("fatalities", "sum"),
        )
        .reset_index()
        .rename(columns={"events": "bucket"})
    )
    buckets.to_csv(os.path.join(DATA_DIR, "event_count_buckets.csv"), index=False)

    # 5. Exact metadata / partial-year 2026 vs 2025 comparison (44 weeks)
    n26 = int(pv.loc[pv["year"] == 2026, "week"].nunique())
    wk25 = sorted(pv.loc[pv["year"] == 2025, "week"].unique())[:n26]
    same25 = pv[pv["week"].isin(wk25)]
    ev_26 = int(pv.loc[pv["year"] == 2026, "events"].sum())
    fat_26 = int(pv.loc[pv["year"] == 2026, "fatalities"].sum())
    ev_25s = int(same25["events"].sum())
    fat_25s = int(same25["fatalities"].sum())
    mar_jun = round(float(weekly.loc[weekly["month"].between(3, 6), "fatalities"].mean()), 1)
    jul_dec = round(float(weekly.loc[weekly["month"].between(7, 12), "fatalities"].mean()), 1)

    meta = pd.DataFrame(
        [
            {
                "n_weeks_total": int(df["week"].nunique()),
                "n_weeks_2026": n26,
                "events_2026_ytd": ev_26,
                "events_2025_same_weeks": ev_25s,
                "events_2026_pct_chg": round((ev_26 / ev_25s - 1) * 100, 1),
                "fatalities_2026_ytd": fat_26,
                "fatalities_2025_same_weeks": fat_25s,
                "fatalities_2026_pct_chg": round((fat_26 / fat_25s - 1) * 100, 1),
                "mar_jun_avg_weekly_fatalities": mar_jun,
                "jul_dec_avg_weekly_fatalities": jul_dec,
            }
        ]
    )
    meta.to_csv(os.path.join(DATA_DIR, "summary_meta.csv"), index=False)

    print("Saved transformative summary tables to:", DATA_DIR)
    for fname in sorted(os.listdir(DATA_DIR)):
        fpath = os.path.join(DATA_DIR, fname)
        print(f"  {fname:30s} {os.path.getsize(fpath):>8,} bytes")


if __name__ == "__main__":
    main()
