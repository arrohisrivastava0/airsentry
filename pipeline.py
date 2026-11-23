"""Hourly early-warning pipeline for the MetroPT-3 air compressor."""
import argparse
import sqlite3
from pathlib import Path

import pandas as pd
from sklearn.ensemble import IsolationForest

from explain import explain

SENSORS = ["tp2", "tp3", "h1", "dv_pressure", "reservoirs",
           "oil_temperature", "motor_current", "comp"]
# Company failure reports, as listed on the UCI dataset page
FAILURES = [
    ("2020-04-18 00:00", "2020-04-18 23:59"),
    ("2020-05-29 23:30", "2020-05-30 06:00"),
    ("2020-06-05 10:00", "2020-06-07 14:30"),
    ("2020-07-15 14:30", "2020-07-15 19:00"),
]


def load(csv_path, db):
    """Stream the CSV into SQLite and report data quality."""
    db.execute("DROP TABLE IF EXISTS readings")
    quality = {"rows_read": 0, "rows_missing_values": 0}
    for chunk in pd.read_csv(csv_path, chunksize=200_000):
        chunk.columns = [c.strip().lower() for c in chunk.columns]
        missing = {"timestamp", *SENSORS} - set(chunk.columns)
        if missing:
            raise ValueError(f"CSV is missing columns: {sorted(missing)}")
        chunk = chunk[["timestamp", *SENSORS]].copy()
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], errors="coerce")
        quality["rows_read"] += len(chunk)
        clean = chunk.dropna()
        quality["rows_missing_values"] += len(chunk) - len(clean)
        clean.to_sql("readings", db, if_exists="append", index=False)
    before = db.execute("SELECT COUNT(*) FROM readings").fetchone()[0]
    db.execute("DELETE FROM readings WHERE rowid NOT IN "
               "(SELECT MIN(rowid) FROM readings GROUP BY timestamp)")
    after = db.execute("SELECT COUNT(*) FROM readings").fetchone()[0]
    quality.update(duplicate_timestamps=before - after, rows_kept=after)
    db.commit()
    return quality


def hourly_features(db):
    sql = (Path(__file__).parent / "features.sql").read_text()
    df = pd.read_sql(sql, db, parse_dates=["hour"])
    # Drop poorly covered hours, judged against the first 30 days only
    first_month = df.hour < df.hour.min() + pd.Timedelta(days=30)
    df = df[df.n_samples >= 0.5 * df.loc[first_month, "n_samples"].median()]
    # An hour's values are only known once it has ended
    df = df.assign(available_at=df.hour + pd.Timedelta(hours=1))
    return df.reset_index(drop=True)


def score(df, train_days=30, quantile=0.995, persist=6, lstm=False):
    """Fit on the first month only, then flag sustained high scores."""
    train = df.hour < df.hour.min() + pd.Timedelta(days=train_days)
    X = df.drop(columns=["hour", "available_at", "n_samples"])
    mean, std = X[train].mean(), X[train].std().replace(0, 1)

    forest = IsolationForest(n_estimators=300, random_state=42).fit(X[train])
    scores = {
        "threshold": ((X - mean) / std).abs().max(axis=1),
        "iforest": pd.Series(-forest.score_samples(X), index=df.index),
    }
    if lstm:  # imported here so TensorFlow stays optional
        from autoencoder import lstm_scores
        scores["lstm"] = lstm_scores(X, df.hour, train)
    out = df.assign(is_train=train)
    # A data gap breaks a run of consecutive hours
    run_id = (df.hour.diff() != pd.Timedelta(hours=1)).cumsum()
    for name, s in scores.items():
        high = (s > s[train].quantile(quantile)).astype(int)
        sustained = high.groupby(run_id).transform(
            lambda x: x.rolling(persist).sum()) == persist
        out[f"{name}_score"] = s
        out[f"{name}_alert"] = sustained & ~train
    return out


def evaluate(out, name, failures=FAILURES, horizon_hours=24):
    """Score by failure event, not by row."""
    horizon = pd.Timedelta(hours=horizon_hours)
    alerts = out.loc[out[f"{name}_alert"], "available_at"]
    test = out[~out.is_train]
    events, useful = [], pd.Series(False, index=alerts.index)
    for start, end in failures:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        hit = (alerts >= start - horizon) & (alerts <= end)
        useful |= hit
        first = alerts[hit].min() if hit.any() else None
        events.append({
            "model": name, "failure_start": start,
            "monitored": bool(test.available_at.between(start - horizon, end).any()),
            "detected": bool(hit.any()), "first_alert": first,
            # positive = warned before the failure began
            "lead_hours": (start - first).total_seconds() / 3600 if first is not None else None,
        })
    false = alerts[~useful]
    episodes = int((false.diff() != pd.Timedelta(hours=1)).sum())
    weeks = len(test) / 168
    summary = {
        "model": name,
        "failures_detected": sum(e["detected"] for e in events),
        "failures_monitored": sum(e["monitored"] for e in events),
        "warned_in_advance": sum(e["detected"] and e["lead_hours"] > 0 for e in events),
        "false_alarms": episodes,
        "false_alarms_per_week": round(episodes / weeks, 2) if weeks else None,
    }
    return summary, events


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--out", default="results")
    p.add_argument("--lstm", action="store_true")
    args = p.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    db = sqlite3.connect(out_dir / "compressor.db")
    print("Data quality:", load(args.csv, db))
    features = hourly_features(db)
    scored = score(features, lstm=args.lstm)
    models = ["threshold", "iforest"] + (["lstm"] if args.lstm else [])
    results = [evaluate(scored, m) for m in models]
    summary = pd.DataFrame([r[0] for r in results])
    events = pd.DataFrame([e for r in results for e in r[1]])

    # These four files are the Power BI inputs
    scored.to_csv(out_dir / "hourly_scores.csv", index=False)
    summary.to_csv(out_dir / "model_summary.csv", index=False)
    events.to_csv(out_dir / "failure_events.csv", index=False)
    columns = [c for c in features.columns
               if c not in ("hour", "available_at", "n_samples")]
    explain(scored, models, columns).to_csv(out_dir / "alert_drivers.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
