import unittest

import numpy as np
import pandas as pd

from model import features, predict


class ForecastTest(unittest.TestCase):
    def test_future_labels_and_quotes_do_not_affect_forecast(self):
        train = pd.DataFrame(
            {
                "date": pd.date_range("2025-01-01", periods=60),
                "pickup": "A",
                "delivery": "B",
                "equipment": "Dry Van",
                "weight": 32000,
                "distance": np.arange(100, 160),
                "market_index": 1.0,
                "posted_rate": np.arange(100, 160) * 2.0,
            }
        )
        future = train.tail(2).copy()
        future["date"] = pd.date_range("2025-04-01", periods=2)
        future["pickup"] = "unseen"
        future["weight"] = [-32000, np.nan]
        chart = future.drop(columns=["market_index", "posted_rate"])
        np.testing.assert_allclose(predict(train, chart), [316.0, 318.0])
        altered = future.assign(quote_signal=999, posted_rate=-1)
        np.testing.assert_allclose(predict(train, altered), predict(train, chart))

    def test_training_defaults_and_sign_correction(self):
        history = pd.DataFrame(
            {
                "date": pd.date_range("2025-01-01", periods=30),
                "weight": [31000] * 30,
                "market_index": np.arange(30),
            }
        )
        rows = history.tail(2).assign(weight=[-22000, np.nan])
        x = features(rows.drop(columns="market_index"), history)
        np.testing.assert_allclose(x.weight, [2.2, 3.1])
        np.testing.assert_allclose(x.market, [15.5, 15.5])
