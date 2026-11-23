"""Writes FAKE data to check that the code runs. Never report results from it."""
import numpy as np
import pandas as pd
from pipeline import FAILURES, SENSORS

rng = np.random.default_rng(0)
t = pd.date_range("2020-02-01", "2020-09-01", freq="1min")
df = pd.DataFrame({c: rng.normal(8, 0.3, len(t)) for c in SENSORS})
df["comp"] = (rng.random(len(t)) > 0.2).astype(int)
df.insert(0, "timestamp", t)
for start, end in FAILURES:
    m = (t >= pd.Timestamp(start) - pd.Timedelta(hours=6)) & (t <= pd.Timestamp(end))
    df.loc[m, "oil_temperature"] += 4
    df.loc[m, "tp3"] -= 2
df.to_csv("sample.csv", index=False)
