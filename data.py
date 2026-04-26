"""
IPL Player Performance Dataset
Synthetic data modelled on the Kaggle dataset by iamsouravbanerjee.
Replace load_data() with real CSV paths to use actual Kaggle data.
"""

import pandas as pd
import numpy as np

TEAMS = ["MI", "CSK", "RCB", "KKR", "SRH", "DC", "PBKS", "RR", "GT", "LSG"]
SEASONS = list(range(2008, 2024))
VENUES = [
    "Wankhede Stadium, Mumbai",
    "M. A. Chidambaram Stadium, Chennai",
    "Eden Gardens, Kolkata",
    "M. Chinnaswamy Stadium, Bengaluru",
    "Rajiv Gandhi International Stadium, Hyderabad",
    "Arun Jaitley Stadium, Delhi",
    "Punjab Cricket Association Stadium, Mohali",
    "Sawai Mansingh Stadium, Jaipur",
    "Narendra Modi Stadium, Ahmedabad",
]

PLAYERS = [
    # Name, Team, Role, Career Start, Career End
    ("Virat Kohli",      "RCB",  "Batsman",      2008, 2023),
    ("Rohit Sharma",     "MI",   "Batsman",      2008, 2023),
    ("MS Dhoni",         "CSK",  "WK-Batsman",   2008, 2023),
    ("David Warner",     "SRH",  "Batsman",      2014, 2023),
    ("Shikhar Dhawan",   "DC",   "Batsman",      2008, 2023),
    ("KL Rahul",         "LSG",  "WK-Batsman",   2014, 2023),
    ("Suresh Raina",     "CSK",  "Batsman",      2008, 2019),
    ("AB de Villiers",   "RCB",  "Batsman",      2011, 2021),
    ("Chris Gayle",      "PBKS", "Batsman",      2009, 2021),
    ("Rishabh Pant",     "DC",   "WK-Batsman",   2017, 2023),
    ("Hardik Pandya",    "MI",   "All-rounder",  2015, 2023),
    ("Andre Russell",    "KKR",  "All-rounder",  2014, 2023),
    ("Glenn Maxwell",    "RCB",  "All-rounder",  2012, 2023),
    ("Ishan Kishan",     "MI",   "WK-Batsman",   2019, 2023),
    ("Ruturaj Gaikwad",  "CSK",  "Batsman",      2019, 2023),
    ("Faf du Plessis",   "RCB",  "Batsman",      2011, 2023),
    ("Devdutt Padikkal", "RCB",  "Batsman",      2020, 2023),
    ("Sanju Samson",     "RR",   "WK-Batsman",   2013, 2023),
    ("Quinton de Kock",  "MI",   "WK-Batsman",   2019, 2023),
    ("Jos Buttler",      "RR",   "WK-Batsman",   2016, 2023),
    # Bowlers
    ("Lasith Malinga",   "MI",   "Bowler",       2009, 2019),
    ("Jasprit Bumrah",   "MI",   "Bowler",       2013, 2023),
    ("Yuzvendra Chahal", "RR",   "Bowler",       2013, 2023),
    ("Ravindra Jadeja",  "CSK",  "All-rounder",  2012, 2023),
    ("Dwayne Bravo",     "CSK",  "All-rounder",  2011, 2022),
    ("Harbhajan Singh",  "CSK",  "Bowler",       2008, 2021),
    ("Bhuvneshwar Kumar","SRH",  "Bowler",       2014, 2023),
    ("Kagiso Rabada",    "DC",   "Bowler",       2019, 2023),
    ("Rashid Khan",      "GT",   "All-rounder",  2017, 2023),
    ("Mohammed Shami",   "GT",   "Bowler",       2013, 2023),
    ("Sunil Narine",     "KKR",  "All-rounder",  2012, 2023),
    ("Amit Mishra",      "DC",   "Bowler",       2008, 2021),
    ("Trent Boult",      "MI",   "Bowler",       2019, 2023),
    ("Pat Cummins",      "KKR",  "All-rounder",  2014, 2023),
    ("Sam Curran",       "CSK",  "All-rounder",  2019, 2023),
]

# Baseline stats per player (peak season averages)
PLAYER_BASELINES = {
    "Virat Kohli":       {"runs_base": 530, "sr_base": 132, "avg_base": 45, "wkts_base": 0,  "eco_base": 8.5},
    "Rohit Sharma":      {"runs_base": 420, "sr_base": 135, "avg_base": 36, "wkts_base": 0,  "eco_base": 8.0},
    "MS Dhoni":          {"runs_base": 350, "sr_base": 140, "avg_base": 45, "wkts_base": 0,  "eco_base": 0},
    "David Warner":      {"runs_base": 540, "sr_base": 140, "avg_base": 45, "wkts_base": 0,  "eco_base": 0},
    "Shikhar Dhawan":    {"runs_base": 450, "sr_base": 128, "avg_base": 38, "wkts_base": 0,  "eco_base": 0},
    "KL Rahul":          {"runs_base": 520, "sr_base": 138, "avg_base": 47, "wkts_base": 0,  "eco_base": 0},
    "Suresh Raina":      {"runs_base": 420, "sr_base": 138, "avg_base": 34, "wkts_base": 5,  "eco_base": 7.8},
    "AB de Villiers":    {"runs_base": 490, "sr_base": 165, "avg_base": 45, "wkts_base": 0,  "eco_base": 0},
    "Chris Gayle":       {"runs_base": 430, "sr_base": 148, "avg_base": 42, "wkts_base": 3,  "eco_base": 7.2},
    "Rishabh Pant":      {"runs_base": 380, "sr_base": 148, "avg_base": 35, "wkts_base": 0,  "eco_base": 0},
    "Hardik Pandya":     {"runs_base": 300, "sr_base": 155, "avg_base": 30, "wkts_base": 12, "eco_base": 8.8},
    "Andre Russell":     {"runs_base": 340, "sr_base": 175, "avg_base": 38, "wkts_base": 14, "eco_base": 9.2},
    "Glenn Maxwell":     {"runs_base": 320, "sr_base": 165, "avg_base": 28, "wkts_base": 8,  "eco_base": 7.8},
    "Ishan Kishan":      {"runs_base": 380, "sr_base": 140, "avg_base": 33, "wkts_base": 0,  "eco_base": 0},
    "Ruturaj Gaikwad":   {"runs_base": 500, "sr_base": 135, "avg_base": 48, "wkts_base": 0,  "eco_base": 0},
    "Faf du Plessis":    {"runs_base": 420, "sr_base": 135, "avg_base": 38, "wkts_base": 0,  "eco_base": 0},
    "Devdutt Padikkal":  {"runs_base": 380, "sr_base": 128, "avg_base": 35, "wkts_base": 0,  "eco_base": 0},
    "Sanju Samson":      {"runs_base": 380, "sr_base": 138, "avg_base": 35, "wkts_base": 0,  "eco_base": 0},
    "Quinton de Kock":   {"runs_base": 410, "sr_base": 135, "avg_base": 36, "wkts_base": 0,  "eco_base": 0},
    "Jos Buttler":       {"runs_base": 480, "sr_base": 148, "avg_base": 48, "wkts_base": 0,  "eco_base": 0},
    "Lasith Malinga":    {"runs_base": 20,  "sr_base": 110, "avg_base": 10, "wkts_base": 22, "eco_base": 6.8},
    "Jasprit Bumrah":    {"runs_base": 15,  "sr_base": 90,  "avg_base": 8,  "wkts_base": 20, "eco_base": 7.0},
    "Yuzvendra Chahal":  {"runs_base": 10,  "sr_base": 75,  "avg_base": 5,  "wkts_base": 18, "eco_base": 7.6},
    "Ravindra Jadeja":   {"runs_base": 180, "sr_base": 130, "avg_base": 26, "wkts_base": 12, "eco_base": 7.4},
    "Dwayne Bravo":      {"runs_base": 140, "sr_base": 140, "avg_base": 22, "wkts_base": 18, "eco_base": 8.6},
    "Harbhajan Singh":   {"runs_base": 60,  "sr_base": 110, "avg_base": 14, "wkts_base": 14, "eco_base": 6.8},
    "Bhuvneshwar Kumar": {"runs_base": 30,  "sr_base": 100, "avg_base": 10, "wkts_base": 18, "eco_base": 7.4},
    "Kagiso Rabada":     {"runs_base": 20,  "sr_base": 95,  "avg_base": 8,  "wkts_base": 20, "eco_base": 8.2},
    "Rashid Khan":       {"runs_base": 100, "sr_base": 145, "avg_base": 20, "wkts_base": 18, "eco_base": 6.4},
    "Mohammed Shami":    {"runs_base": 15,  "sr_base": 85,  "avg_base": 6,  "wkts_base": 16, "eco_base": 8.4},
    "Sunil Narine":      {"runs_base": 200, "sr_base": 165, "avg_base": 22, "wkts_base": 15, "eco_base": 6.6},
    "Amit Mishra":       {"runs_base": 20,  "sr_base": 90,  "avg_base": 7,  "wkts_base": 15, "eco_base": 7.2},
    "Trent Boult":       {"runs_base": 10,  "sr_base": 80,  "avg_base": 5,  "wkts_base": 18, "eco_base": 8.0},
    "Pat Cummins":       {"runs_base": 80,  "sr_base": 140, "avg_base": 18, "wkts_base": 14, "eco_base": 8.8},
    "Sam Curran":        {"runs_base": 140, "sr_base": 142, "avg_base": 22, "wkts_base": 13, "eco_base": 9.0},
}


def _career_factor(season, start, end):
    """Returns a performance factor based on career stage (0.6 → 1.0 → 0.7)."""
    career_len = max(end - start, 1)
    peak_season = start + career_len * 0.4
    dist = abs(season - peak_season)
    factor = max(0.55, 1.0 - dist / (career_len * 0.8))
    return factor


def generate_batting_df():
    rng = np.random.default_rng(42)
    rows = []
    for (name, team, role, cs, ce) in PLAYERS:
        base = PLAYER_BASELINES.get(name, {"runs_base": 200, "sr_base": 125, "avg_base": 25,
                                           "wkts_base": 0, "eco_base": 8.5})
        for season in SEASONS:
            if season < cs or season > ce:
                continue
            cf = _career_factor(season, cs, ce)
            noise = rng.uniform(0.80, 1.20)
            matches = int(rng.integers(8, 16))
            innings = max(1, matches - rng.integers(0, 2))
            runs = max(0, int(base["runs_base"] * cf * noise))
            avg = round(base["avg_base"] * cf * rng.uniform(0.85, 1.15), 2)
            sr = round(base["sr_base"] * rng.uniform(0.90, 1.10), 2)
            hs = int(min(runs, rng.integers(int(runs * 0.25), int(runs * 0.5) + 20)))
            fifties = int(rng.integers(0, max(1, int(runs / 120))))
            hundreds = int(rng.integers(0, max(1, int(runs / 400) + 1)))
            fours = int(runs * rng.uniform(0.08, 0.13))
            sixes = int(runs * rng.uniform(0.04, 0.10))
            rows.append({
                "Player": name, "Team": team, "Role": role,
                "Season": season, "Matches": matches, "Innings": innings,
                "Runs": runs, "HS": hs, "Average": avg, "StrikeRate": sr,
                "50s": fifties, "100s": hundreds, "4s": fours, "6s": sixes,
            })
    df = pd.DataFrame(rows)
    return df


def generate_bowling_df():
    rng = np.random.default_rng(99)
    rows = []
    for (name, team, role, cs, ce) in PLAYERS:
        if role == "Batsman" or role == "WK-Batsman":
            continue
        base = PLAYER_BASELINES.get(name, {"wkts_base": 10, "eco_base": 8.5})
        for season in SEASONS:
            if season < cs or season > ce:
                continue
            cf = _career_factor(season, cs, ce)
            noise = rng.uniform(0.80, 1.20)
            matches = int(rng.integers(8, 16))
            overs = round(matches * rng.uniform(3.5, 4.0), 1)
            wickets = max(0, int(base["wkts_base"] * cf * noise))
            economy = round(base["eco_base"] * rng.uniform(0.90, 1.10), 2)
            b_avg = round((economy * overs / max(wickets, 1)) * rng.uniform(0.95, 1.05), 2) if wickets > 0 else None
            b_sr = round((overs * 6 / max(wickets, 1)) * rng.uniform(0.95, 1.05), 2) if wickets > 0 else None
            bbi_w = int(min(5, rng.integers(2, max(3, wickets // 3) + 1)))
            bbi_r = int(rng.integers(bbi_w * 12, bbi_w * 22))
            rows.append({
                "Player": name, "Team": team, "Role": role,
                "Season": season, "Matches": matches, "Overs": overs,
                "Wickets": wickets, "Economy": economy,
                "BowlingAvg": b_avg, "BowlingSR": b_sr,
                "BBI": f"{bbi_w}/{bbi_r}",
            })
    df = pd.DataFrame(rows)
    return df


def generate_match_df():
    """Match-level data for venue & phase analysis."""
    rng = np.random.default_rng(7)
    rows = []
    for season in SEASONS:
        num_matches = rng.integers(55, 74)
        for _ in range(num_matches):
            venue = rng.choice(VENUES)
            t1, t2 = rng.choice(TEAMS, 2, replace=False)
            score1 = int(rng.integers(120, 210))
            score2 = int(rng.integers(100, score1 + 10))
            rows.append({
                "Season": season, "Venue": venue,
                "Team1": t1, "Team2": t2,
                "Score1": score1, "Score2": score2,
                "Winner": t1 if score1 > score2 else t2,
                "PowerplayRuns": int(score1 * rng.uniform(0.28, 0.36)),
                "MiddleRuns": int(score1 * rng.uniform(0.35, 0.42)),
                "DeathRuns": int(score1 * rng.uniform(0.25, 0.35)),
            })
    return pd.DataFrame(rows)


@st_cache
def load_data():
    bat = generate_batting_df()
    bowl = generate_bowling_df()
    matches = generate_match_df()
    # Career totals
    bat_career = bat.groupby(["Player", "Team", "Role"]).agg(
        Seasons=("Season", "nunique"),
        Matches=("Matches", "sum"),
        Innings=("Innings", "sum"),
        Runs=("Runs", "sum"),
        HS=("HS", "max"),
        Average=("Average", "mean"),
        StrikeRate=("StrikeRate", "mean"),
        Fifties=("50s", "sum"),
        Hundreds=("100s", "sum"),
        Fours=("4s", "sum"),
        Sixes=("6s", "sum"),
    ).reset_index()
    bat_career["Average"] = bat_career["Average"].round(2)
    bat_career["StrikeRate"] = bat_career["StrikeRate"].round(2)

    bowl_career = bowl.groupby(["Player", "Team", "Role"]).agg(
        Seasons=("Season", "nunique"),
        Matches=("Matches", "sum"),
        Overs=("Overs", "sum"),
        Wickets=("Wickets", "sum"),
        Economy=("Economy", "mean"),
        BowlingAvg=("BowlingAvg", "mean"),
    ).reset_index()
    bowl_career["Economy"] = bowl_career["Economy"].round(2)
    bowl_career["BowlingAvg"] = bowl_career["BowlingAvg"].round(2)

    return bat, bowl, matches, bat_career, bowl_career


# Tiny shim so data.py can be imported without streamlit installed
try:
    import streamlit as st
    st_cache = st.cache_data
except ImportError:
    def st_cache(fn):
        return fn
