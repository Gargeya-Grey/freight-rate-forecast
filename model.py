import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, SplineTransformer


def features(rows, history, trend=True):
    date = rows.date.dt
    market = rows.get("market_index", pd.Series(np.nan, index=rows.index))
    recent = (history.date.max() - history.date).dt.days < 28
    typical = history.loc[recent, "market_index"].median()
    weight = rows.weight.abs().fillna(history.weight.abs().median())
    x = pd.DataFrame(
        {
            "weight": weight / 10000,
            "market": market.fillna(typical),
            "quarter_peak": np.exp(
                -0.5 * ((date.days_in_month - date.day - 10) / 9) ** 2
            )
            * (date.month % 3 == 0),
            "month_close": (date.days_in_month - date.day < 4).astype(int),
        }
    )
    if trend:
        x["time"] = (rows.date - history.date.min()).dt.days / 100
    return x


def predict(history, future, trend=True):
    rpm = history.posted_rate / history.distance
    keep = rpm.between(0.8, 4)
    train = history.loc[keep]
    cities = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    curve = SplineTransformer(n_knots=9, knots="quantile", include_bias=False)

    def encode(rows, fit):
        categories = rows[["equipment", "pickup", "delivery"]].assign(
            weekday=rows.date.dt.dayofweek
        )
        miles = np.log(rows[["distance"]])
        if fit:
            cities.fit(categories)
            curve.fit(miles)
        basis = curve.transform(miles)
        return np.column_stack(
            [
                features(rows, train, trend),
                cities.transform(categories),
                basis,
                basis * rows.equipment.eq("Reefer").to_numpy()[:, None],
                basis * rows.equipment.eq("Flatbed").to_numpy()[:, None],
            ]
        )

    model = Ridge(alpha=0.1).fit(encode(train, True), rpm.loc[keep])
    return model.predict(encode(future, False)) * future.distance.to_numpy()


def evaluate(data):
    rpm = data.posted_rate / data.distance
    print("Training exclusions at refit:", (~rpm.between(0.8, 4)).sum())
    for start in [5, 7, 9]:
        train = data[data.date.dt.month < start]
        test = data[data.date.dt.month.between(start, start + 1)]
        base = (train.posted_rate / train.distance).groupby(train.equipment).median()
        predictions = {
            "equipment": test.equipment.map(base) * test.distance,
            "quote": test.quote_signal * test.distance,
            "no trend": predict(train, test, False),
            "ridge": predict(train, test),
            "chart inputs": predict(train, test.drop(columns="market_index")),
        }
        print(f"Months {start}-{start + 1}, history {len(train)}, held out {len(test)}")
        for name, pred in predictions.items():
            err = pred - test.posted_rate
            print(
                f"{name:14} MAE {err.abs().mean():.2f}  MedAE {err.abs().median():.2f}  RMSE {np.sqrt((err**2).mean()):.2f}  bias {err.mean():.2f}"
            )


def read(folder, name):
    path = folder / name
    if not path.exists():
        path = folder / name.replace("_", "-")
    return pd.read_csv(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    folder = parser.parse_args().data
    train = read(folder, "train_test.csv")
    final = read(folder, "validation.csv")
    template = read(folder, "validation_predictions_template.csv")
    chart = read(folder, "december_chart_inputs.csv")
    for frame in [train, final, chart]:
        frame["date"] = pd.to_datetime(frame.date)
        if not frame.distance.gt(0).all() or frame.date.isna().any():
            raise ValueError("Invalid date or mileage")
    if train.date.max() >= min(final.date.min(), chart.date.min()):
        raise ValueError("Overlapping dates")
    if any(
        x.load_id.isna().any() or not x.load_id.is_unique
        for x in [train, final, template]
    ):
        raise ValueError("Missing or duplicate ID")
    if set(template.load_id) != set(final.load_id) or len(template) != 12000:
        raise ValueError("Unexpected template coverage")
    for frame in [train, final]:
        print(
            len(frame),
            "loads, missing weights",
            frame.weight.isna().sum(),
            "negative weights",
            (frame.weight < 0).sum(),
            "missing market",
            frame.market_index.isna().sum(),
        )
    print(
        "New endpoints",
        (~final.pickup.isin(train.pickup) | ~final.delivery.isin(train.delivery)).sum(),
    )
    rpm = train.posted_rate / train.distance
    for month, group in train.groupby(train.date.dt.month):
        print(
            "Month",
            month,
            "quote vs rate/mile",
            round(group.quote_signal.corr(rpm.loc[group.index]), 3),
        )
    evaluate(train)
    rates = pd.Series(predict(train, final), index=final.load_id)
    template["predicted_rate"] = rates.loc[template.load_id].to_numpy()
    chart["predicted_rate"] = predict(train, chart)
    for frame, path in [
        (template, "validation_predictions.csv"),
        (chart, "december_predictions.csv"),
    ]:
        if not (np.isfinite(frame.predicted_rate) & frame.predicted_rate.gt(0)).all():
            raise ValueError("Invalid prediction")
        frame.to_csv(path, index=False, float_format="%.2f")


if __name__ == "__main__":
    main()
