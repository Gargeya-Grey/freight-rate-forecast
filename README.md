# Freight rate forecasts

[Download the 12,000 predictions](validation_predictions.csv). Each amount is the predicted total dollars for one load.

## Reproduce

Use Python 3.12 in a fresh virtual environment. From this directory run the following commands. Point --data at the original assessment folder with train_test.csv, validation.csv, validation_predictions_template.csv and december_chart_inputs.csv. Hyphenated download names also work. Keep the supplied score.py in the project root or replace score.py below with its actual path. The input files and scorer are intentionally excluded.

```sh
python -m pip install -r requirements.txt
python -m unittest
python model.py --data data
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

The last two commands regenerate the submission, a separate December file and scorer_results/candidate_december.png. Inputs stay unchanged. The scorer checks structure and plots the forecast. Only the evaluator has the November and December targets.

## Decisions

The model fits dollars per mile with ridge regression. Spline terms capture the drop in unit cost as distance grows. Separate effects for origin and destination let a new route borrow information from familiar endpoints. An unknown city adds no city adjustment. The market index is assumed available at quote time when supplied. The fixed chart uses the median index over the last 28 training days.

The quote signal changes direction across months. It appears only as a diagnostic baseline. Weight magnitudes assume sign errors. Missing weights use the training median magnitude. Training excludes extreme rates outside $0.80 to $4.00 per mile. Some may be real loads, so every held-out row counts toward error.

Each split trains from January through the month before the two-month test window. MAE in dollars per load follows. The equipment baseline multiplies mileage by the historical median rate per mile for that equipment.

| Test window | Equipment | Quote × miles | Ridge without trend | Ridge | Ridge without supplied market |
|---|---:|---:|---:|---:|---:|
| May–Jun | 206.18 | 245.27 | 98.40 | 95.15 | 104.84 |
| Jul–Aug | 222.73 | 367.29 | 116.44 | 124.25 | 163.27 |
| Sep–Oct | 229.10 | 246.02 | 151.81 | 98.32 | 105.82 |

The windows informed model design. These are development estimates. The trend helped in two windows but overshot in summer. A production rollout should monitor drift and errors on new cities separately.

Codex provided AI assistance with the analysis, implementation, testing and report.

