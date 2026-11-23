"""LSTM autoencoder: a high reconstruction error means unfamiliar behaviour."""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers


def lstm_scores(X, hours, train, window=24, epochs=40):
    """X: hourly features. Each hour is scored using only it and earlier hours."""
    tf.keras.utils.set_random_seed(42)
    Z = ((X - X[train].mean()) / X[train].std().replace(0, 1)).to_numpy("float32")
    # Keep only windows with no gap in time
    span = pd.Timedelta(hours=window - 1)
    ends = [i for i in range(window - 1, len(X))
            if hours.iloc[i] - hours.iloc[i - window + 1] == span]
    seqs = np.stack([Z[i - window + 1:i + 1] for i in ends])
    fit = seqs[train.to_numpy()[ends]]

    model = tf.keras.Sequential([
        layers.Input((window, Z.shape[1])),
        layers.LSTM(16),
        layers.RepeatVector(window),
        layers.LSTM(16, return_sequences=True),
        layers.TimeDistributed(layers.Dense(Z.shape[1])),
    ])
    model.compile("adam", "mse")
    model.fit(fit, fit, epochs=epochs, batch_size=32, verbose=0)

    error = ((model.predict(seqs, verbose=0) - seqs) ** 2)[:, -1, :].mean(axis=1)
    scores = pd.Series(np.nan, index=X.index)
    scores.iloc[ends] = error
    return scores
