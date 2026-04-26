"""ml_model.py – Train lightweight regression models for IPL performance prediction."""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")


# ── Feature engineering ────────────────────────────────────────────

def _bat_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build feature matrix for batting run prediction."""
    data = df.copy()
    le = LabelEncoder()
    data["Team_enc"] = le.fit_transform(data["Team"])
    data["Role_enc"] = le.fit_transform(data["Role"])
    feat_cols = ["Team_enc", "Role_enc", "Season", "Matches", "Innings",
                 "Average", "StrikeRate", "50s", "100s", "4s", "6s"]
    target = "Runs"
    valid = data[feat_cols + [target]].dropna()
    X = valid[feat_cols].values
    y = valid[target].values
    return X, y, feat_cols


def _bowl_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build feature matrix for bowling wicket prediction."""
    data = df.copy()
    le = LabelEncoder()
    data["Team_enc"] = le.fit_transform(data["Team"])
    data["Role_enc"] = le.fit_transform(data["Role"])
    feat_cols = ["Team_enc", "Role_enc", "Season", "Matches", "Overs", "Economy"]
    target = "Wickets"
    valid = data[feat_cols + [target]].dropna()
    X = valid[feat_cols].values
    y = valid[target].values
    return X, y, feat_cols


# ── Model training ─────────────────────────────────────────────────

def train_batting_model(bat_df: pd.DataFrame):
    X, y, feat_cols = _bat_features(bat_df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("gbr", GradientBoostingRegressor(n_estimators=200, max_depth=4,
                                          learning_rate=0.08, random_state=42))
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    cv = cross_val_score(model, X, y, cv=5, scoring="r2")
    metrics = {"MAE": round(mae, 2), "R2": round(r2, 4),
               "CV_R2_mean": round(cv.mean(), 4), "CV_R2_std": round(cv.std(), 4)}
    return model, metrics, feat_cols


def train_bowling_model(bowl_df: pd.DataFrame):
    X, y, feat_cols = _bowl_features(bowl_df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42))
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    cv = cross_val_score(model, X, y, cv=5, scoring="r2")
    metrics = {"MAE": round(mae, 2), "R2": round(r2, 4),
               "CV_R2_mean": round(cv.mean(), 4), "CV_R2_std": round(cv.std(), 4)}
    return model, metrics, feat_cols


# ── Prediction ─────────────────────────────────────────────────────

def predict_batting(model, player_row: dict) -> dict:
    """
    player_row keys: Team_enc, Role_enc, Season, Matches, Innings,
                     Average, StrikeRate, 50s, 100s, 4s, 6s
    """
    feat = np.array([[
        player_row["Team_enc"], player_row["Role_enc"], player_row["Season"],
        player_row["Matches"], player_row["Innings"], player_row["Average"],
        player_row["StrikeRate"], player_row["50s"], player_row["100s"],
        player_row["4s"], player_row["6s"]
    ]])
    pred = model.predict(feat)[0]
    return {"predicted_runs": max(0, round(pred, 0)),
            "lower": max(0, round(pred * 0.85, 0)),
            "upper": round(pred * 1.15, 0)}


def predict_bowling(model, player_row: dict) -> dict:
    """
    player_row keys: Team_enc, Role_enc, Season, Matches, Overs, Economy
    """
    feat = np.array([[
        player_row["Team_enc"], player_row["Role_enc"], player_row["Season"],
        player_row["Matches"], player_row["Overs"], player_row["Economy"]
    ]])
    pred = model.predict(feat)[0]
    return {"predicted_wickets": max(0, round(pred, 0)),
            "lower": max(0, round(pred * 0.85, 0)),
            "upper": round(pred * 1.15, 0)}


# ── Player ranking ─────────────────────────────────────────────────

def compute_batting_score(df: pd.DataFrame) -> pd.DataFrame:
    """Composite batting score (0-100)."""
    d = df.copy()
    def norm(col, lo=None, hi=None):
        lo = lo or d[col].min()
        hi = hi or d[col].max()
        return (d[col] - lo) / (hi - lo + 1e-9)

    d["score"] = (
        norm("Runs")       * 0.35 +
        norm("Average")    * 0.25 +
        norm("StrikeRate") * 0.20 +
        norm("Sixes")      * 0.10 +
        norm("Hundreds")   * 0.10
    ) * 100
    d["score"] = d["score"].round(2)
    return d.sort_values("score", ascending=False).reset_index(drop=True)


def compute_bowling_score(df: pd.DataFrame) -> pd.DataFrame:
    """Composite bowling score (0-100)."""
    d = df.copy()
    def norm_inv(col):
        lo, hi = d[col].min(), d[col].max()
        return 1 - (d[col] - lo) / (hi - lo + 1e-9)

    def norm(col):
        lo, hi = d[col].min(), d[col].max()
        return (d[col] - lo) / (hi - lo + 1e-9)

    d["score"] = (
        norm("Wickets")       * 0.40 +
        norm_inv("Economy")   * 0.35 +
        norm_inv("BowlingAvg")* 0.25
    ) * 100
    d["score"] = d["score"].round(2)
    return d.sort_values("score", ascending=False).reset_index(drop=True)


def mvp_score(bat_career: pd.DataFrame, bowl_career: pd.DataFrame) -> pd.DataFrame:
    """Combined MVP score for all-rounders and players in both datasets."""
    b = compute_batting_score(bat_career)[["Player", "Team", "Role", "score"]].rename(
        columns={"score": "bat_score"})
    bw = compute_bowling_score(bowl_career)[["Player", "score"]].rename(
        columns={"score": "bowl_score"})
    merged = b.merge(bw, on="Player", how="outer").fillna(0)
    merged["mvp_score"] = (merged["bat_score"] * 0.55 + merged["bowl_score"] * 0.45).round(2)
    return merged.sort_values("mvp_score", ascending=False).reset_index(drop=True)
