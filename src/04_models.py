"""Train on data before 2019, test on 2019. No shuffling."""
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

X = pd.read_csv("data/features.csv", index_col="utc_timestamp")
# Timestamps are local with mixed offsets, so parse as UTC and convert back
X.index = pd.to_datetime(X.index, utc=True).tz_convert("Europe/Amsterdam")
y = X.pop("load")

train = X.index.year < 2019
test = X.index.year == 2019

# Linear regression needs calendar numbers as categories
linear = make_pipeline(
    make_column_transformer(
        (OneHotEncoder(), ["hour", "dayofweek", "month"]),
        remainder="passthrough"),
    LinearRegression())
# early_stopping=False: the automatic version holds out random rows
boost = HistGradientBoostingRegressor(early_stopping=False, random_state=0)

preds = {"baseline": X.loc[test, "lag_168"]}
for name, model in [("linear", linear), ("boosting", boost)]:
    model.fit(X[train], y[train])
    preds[name] = pd.Series(model.predict(X[test]), index=X[test].index)

# The suspect 14 Dec, plus the days whose lags copy it
suspect = ["2019-12-14", "2019-12-16", "2019-12-21", "2019-12-28"]
clean = ~y[test].index.strftime("%Y-%m-%d").isin(suspect)

for label, keep in [("All of 2019", slice(None)),
                    ("Without suspect days", clean)]:
    print(f"\n{label}")
    for name, p in preds.items():
        actual = y[test][keep]
        err = (actual - p[keep]).abs()
        print(f"  {name:9s} MAE {err.mean():5.0f} MW   "
              f"MAPE {(err / actual).mean() * 100:.2f} %")
