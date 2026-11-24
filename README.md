# AirSentry: Early Failure Warning for Metro Air Compressors

Flags unusual behaviour in a metro train’s air compressor and checks the alerts against reported failures, using 1.5 million sensor readings from the MetroPT-3 dataset.

![AirSentry Power BI dashboard](dashboard.png)

## Results
Threshold detector, April to August 2020:

- Flagged **4 of 4** reported failures.
- **2 were flagged in advance** (9 and 9.5 hours), and 2 about 5 hours after they began.
- **12 false alarms** (0.68 per week).

### Model comparison
First run, with the earlier alert rule (3 hours above the 99th percentile), March to August:

| Detector | Failures flagged | Flagged in advance | False alarms per week |
|---|---|---|---|
| Threshold | 4 of 4 | 3 | 2.33 |
| Isolation Forest | 4 of 4 | 3 | 5.50 |
| LSTM autoencoder | 3 of 4 | 2 | 3.31 |

The threshold detector was then tuned on March false alarms. The other two were not taken further.

## Method
- SQL (SQLite) turns the raw readings into hourly features.
- Detectors are fitted on the first 30 days, which are assumed healthy.
- An alert needs 6 consecutive hours above the 99.5th percentile of training scores.
- A failure counts as detected if an alert falls between 24 hours before its start and its end.

## Run
1. `pip install -r requirements.txt`
2. Download [MetroPT-3](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset) and put the CSV in this folder.
3. `python pipeline.py "MetroPT3(AirCompressor).csv"` builds the features and scores.
4. `python final_eval.py` produces the April to August results above.
5. `pytest` runs the tests.

`python tune.py` repeats the March tuning (after step 3).

For the LSTM autoencoder, run `pip install tensorflow` and add `--lstm` to step 3.

Step 3 prints figures that include March, so they differ from the results above.

## Limits
- Only four reported failures from one compressor, so the results are indicative only.
- The test is not fully unseen: an earlier setting had been checked against the failures before tuning.
- Alert drivers (`results/alert_drivers.csv`) are clues, not proven causes.
- The LSTM’s alert level comes from its own training errors, which may be optimistic.

## Next steps
- Use a longer healthy training period.
- Investigate the two late alerts.

## Data
MetroPT-3 dataset, UCI Machine Learning Repository.