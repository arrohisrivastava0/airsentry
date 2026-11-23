import pandas as pd
from pipeline import evaluate


def frame(alert_hours):
    hours = pd.date_range("2020-01-01", periods=240, freq="h")
    return pd.DataFrame({"available_at": hours, "is_train": False,
                         "m_alert": [i in alert_hours for i in range(240)]})


def test_early_warning_and_false_alarm():
    fail = [("2020-01-05 00:00", "2020-01-05 05:00")]  # hour 96
    summary, events = evaluate(frame({10, 11, 90}), "m", fail)
    assert events[0]["lead_hours"] == 6
    assert summary["false_alarms"] == 1


def test_missed_failure():
    fail = [("2020-01-05 00:00", "2020-01-05 05:00")]
    summary, _ = evaluate(frame(set()), "m", fail)
    assert summary["failures_detected"] == 0
