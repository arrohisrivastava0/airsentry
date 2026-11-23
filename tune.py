import sqlite3
import pandas as pd
from pipeline import hourly_features, score

f = hourly_features(sqlite3.connect("results/compressor.db"))
cols = [c for c in f.columns if c not in ("hour", "available_at", "n_samples")]

for window in (1, 6, 24):
    s = f.copy()
    s[cols] = f.set_index("hour")[cols].rolling(f"{window}h").mean().values
    for q in (0.99, 0.995):
        for persist in (3, 6):
            out = score(s, quantile=q, persist=persist)
            march = out[~out.is_train & (out.hour.dt.month == 3)]
            for m in ("threshold", "iforest"):
                a = march.loc[march[f"{m}_alert"], "available_at"]
                episodes = (a.diff() != pd.Timedelta(hours=1)).sum()
                print(f"window={window:>2}h q={q} persist={persist} {m:<9} "
                      f"alarms/week={episodes / (len(march) / 168):.2f}")
