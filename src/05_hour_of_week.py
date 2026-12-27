"""Does an hour-of-week category help linear regression? Compared on 2018."""
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

X = pd.read_csv("data/features.csv", index_col="utc_timestamp")
X.index = pd.to_datetime(X.index, utc=True).tz_convert("Europe/Amsterdam")
y = X.pop("load")
X["hour_of_week"] = X["dayofweek"] * 24 + X["hour"]

train = X.index.year < 2018
test = X.index.year == 2018  # 2019 stays untouched


def linear(categories):
    return make_pipeline(
        make_column_transformer((OneHotEncoder(), categories),
                                remainder="passthrough"),
        LinearRegression())


base = X.drop(columns="hour_of_week")
runs = {
    "linear, separate": (linear(["hour", "dayofweek", "month"]), base),
    "linear, hour of week": (linear(["hour_of_week", "month"]),
                             X.drop(columns=["hour", "dayofweek"])),
    "boosting": (HistGradientBoostingRegressor(early_stopping=False,
                                               random_state=0), base),
}

print("Test year 2018")
for name, (model, data) in runs.items():
    model.fit(data[train], y[train])
    mae = (y[test] - model.predict(data[test])).abs().mean()
    print(f"  {name:21s} MAE {mae:.0f} MW")
