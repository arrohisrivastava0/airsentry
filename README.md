# Compressor early-warning system (MetroPT-3)

Flags unusual behaviour in a metro train's air compressor and checks alerts against reported failures.

## Run
1. `pip install -r requirements.txt`
2. Download MetroPT-3 from https://archive.ics.uci.edu/dataset/791/metropt+3+dataset and unzip it here.
3. `python pipeline.py "MetroPT3(AirCompressor).csv"`
4. `pytest`

To check the code without the real data: `python make_sample.py && python pipeline.py sample.csv`.

## Method
- SQL (SQLite) builds hourly features.
- Both detectors are fitted on the first 30 days, assumed healthy.
- An alert needs 6 consecutive hours above the 99.5th percentile of training scores.
- A failure counts as detected if an alert falls between 24 h before its start and its end.
  Only a positive lead time is an early warning.

## LSTM autoencoder (optional)
`pip install tensorflow`, then add `--lstm`. It reads 24-hour windows. Its alert level comes from
errors on its own training data, which may be optimistic and raise false alarms.

`results/alert_drivers.csv` lists the most unusual features in each alert hour. These are clues,
not proven causes, especially for the Isolation Forest and LSTM.

## Limits
Very few reported failures, so results are indicative only. If you tune settings after
seeing the failures, say so, because the test is then no longer unseen.

## Next
Power BI dashboard.

## Results (threshold detector, April 2020 onwards)
- Flagged 4 of 4 reported failures, 2 in advance (9 and 9.5 hours) and 2 after onset.
- 12 false alarms (0.68 per week).
- Alert settings were chosen on March false alarms, after an earlier setting had already
  been checked against the failures, so this is not a fully unseen test.

## Dashboard
![AirSentry Power BI dashboard](dashboard.png)

Data: MetroPT-3 dataset, UCI Machine Learning Repository
https://archive.ics.uci.edu/dataset/791/metropt+3+dataset
