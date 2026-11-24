import sqlite3
from pipeline import hourly_features, score, evaluate

f = hourly_features(sqlite3.connect("results/compressor.db"))
out = score(f, quantile=0.995, persist=6)
summary, events = evaluate(out[out.hour >= "2020-04-01"], "threshold")
print(summary)
for e in events:
    print(e["failure_start"], e["detected"], e["lead_hours"])

import pandas as pd
pd.DataFrame([summary]).to_csv("results/final_summary.csv", index=False)
pd.DataFrame(events).to_csv("results/final_events.csv", index=False)
