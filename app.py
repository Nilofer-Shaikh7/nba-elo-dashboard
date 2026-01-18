# streamlit_app.py

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="NBA Elo Dashboard",
    layout="wide",
)

plt.style.use("seaborn-v0_8")
sns.set_theme()

@st.cache_data
def load_data(path: str = "nbaallelo.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    if "_iscopy" in df.columns:
        df = df.loc[df["_iscopy"] == 0].copy()
    df["date_game"] = pd.to_datetime(df["date_game"])
    df = df.sort_values(["date_game", "gameorder"])

    df["is_home"] = (df["game_location"] == "H").astype(int)
    df["is_playoffs"] = df["is_playoffs"].astype(int)
    df["elo_diff"] = df["elo_i"] - df["opp_elo_i"]
    df["win"] = (df["game_result"] == "W").astype(int)
    df["is_upset"] = ((df["forecast"] > 0.6) & (df["win"] == 0)).astype(int)

    return df


nba = load_data()

st.sidebar.title("Filters")

# Team selection
teams = sorted(nba["fran_id"].dropna().unique())
default_team = "Lakers" if "Lakers" in teams else teams[0]
selected_team = st.sidebar.selectbox("Select franchise", teams, index=teams.index(default_team))

# Season range
min_year = int(nba["year_id"].min())
max_year = int(nba["year_id"].max())
season_range = st.sidebar.slider(
    "Season range (year_id)",
    min_year,
    max_year,
    (1980, max_year),
)

# Playoff toggle
phase = st.sidebar.selectbox(
    "Game type",
    options=["All", "Regular season only", "Playoffs only"],
)

# Filter data according to sidebar
df = nba.copy()
df = df[(df["year_id"] >= season_range[0]) & (df["year_id"] <= season_range[1])]

if phase == "Regular season only":
    df = df[df["is_playoffs"] == 0]
elif phase == "Playoffs only":
    df = df[df["is_playoffs"] == 1]

st.title("NBA Elo Predictions vs Outcomes Dashboard")

st.markdown(
    """
This dashboard uses FiveThirtyEight's NBA Elo dataset (`nbaallelo.csv`) to explore team performance, Elo ratings, and prediction quality over time.[web:17][web:23][web:31][web:53]
"""
)

# High-level KPIs
total_games = len(df)
overall_win_rate = df["win"].mean() if total_games > 0 else np.nan
overall_upset_rate = df.loc[df["forecast"] > 0.6, "is_upset"].mean()

col1, col2, col3 = st.columns(3)
col1.metric("Games in selection", f"{total_games:,}")
col2.metric("Win rate (row team)", f"{overall_win_rate:.3f}" if not np.isnan(overall_win_rate) else "N/A")
col3.metric(
    "Upset rate (forecast > 0.6 & lost)",
    f"{overall_upset_rate:.3f}" if overall_upset_rate == overall_upset_rate else "N/A",
)

st.header("Team Elo over time")

team_df = df[df["fran_id"] == selected_team].copy()

if team_df.empty:
    st.warning("No games for this team in the selected filters.")
else:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(team_df["date_game"], team_df["elo_n"], color="tab:blue")
    ax.set_title(f"{selected_team} Elo rating over time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Elo (post-game)")
    st.pyplot(fig)

st.header("Home vs away win rates")

if df.empty:
    st.warning("No data in current filter selection.")
else:
    loc_stats = (
        df.groupby("game_location")["win"]
        .mean()
        .rename("win_rate")
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=loc_stats, x="game_location", y="win_rate", ax=ax)
    ax.set_title("Win rate by game location (selected filters)")
    ax.set_xlabel("Location (H/A/N)")
    ax.set_ylabel("Win rate")
    ax.set_ylim(0, 1)
    st.pyplot(fig)

st.header("Calibration of Elo win probabilities")

if df.empty:
    st.warning("No data in current filter selection.")
else:
    bins = np.linspace(0, 1, 11)
    df["forecast_bin"] = pd.cut(df["forecast"], bins=bins, include_lowest=True)

    calib = (
        df.dropna(subset=["forecast_bin"])
        .groupby("forecast_bin")
        .agg(
            predicted_prob=("forecast", "mean"),
            actual_win_rate=("win", "mean"),
            n=("win", "size"),
        )
        .reset_index()
    )

    col_left, col_right = st.columns([2, 1])

    with col_left:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot(calib["predicted_prob"], calib["actual_win_rate"], marker="o", label="Observed")
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
        ax.set_title("Calibration curve")
        ax.set_xlabel("Predicted win probability")
        ax.set_ylabel("Actual win rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend()
        st.pyplot(fig)

    with col_right:
        st.subheader("Calibration table")
        st.dataframe(
            calib[["forecast_bin", "predicted_prob", "actual_win_rate", "n"]]
            .sort_values("predicted_prob")
            .reset_index(drop=True)
        )

st.header("Upset rate by season")

favorites = df[df["forecast"] > 0.6].copy()

if favorites.empty:
    st.warning("No favorite games (forecast > 0.6) in current selection.")
else:
    season_upset = (
        favorites.groupby("year_id")["is_upset"]
        .mean()
        .rename("upset_rate")
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.lineplot(data=season_upset, x="year_id", y="upset_rate", marker="o", ax=ax)
    ax.set_title("Upset rate (favorites losing) by season")
    ax.set_xlabel("Season (year_id)")
    ax.set_ylabel("Upset rate")
    st.pyplot(fig)

st.header("Team over- vs underperformance (selected seasons)")

if df.empty:
    st.warning("No data in current filter selection.")
else:
    team_perf = (
        df.groupby("fran_id")
        .agg(
            games=("win", "size"),
            expected_wins=("forecast", "sum"),
            actual_wins=("win", "sum"),
        )
        .assign(
            overperformance=lambda x: x["actual_wins"] - x["expected_wins"]
        )
        .query("games >= 200")  # avoid small samples
        .sort_values("overperformance", ascending=False)
    )

    st.subheader("Top overperforming teams")
    st.dataframe(team_perf.head(10).round(2))

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=team_perf.head(15).reset_index(),
        x="overperformance",
        y="fran_id",
        ax=ax,
    )
    ax.set_title("Top 15 overperforming franchises (Actual - Expected wins)")
    ax.set_xlabel("Wins above expectation")
    ax.set_ylabel("Franchise")
    st.pyplot(fig)


