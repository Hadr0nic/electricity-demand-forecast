"""Build features for day-ahead forecasting and save them to data/features.csv."""
import holidays
import pandas as pd

COL = "NL_load_actual_entsoe_transparency"

df = pd.read_csv("data/time_series_60min_singleindex.csv",
                 usecols=["utc_timestamp", COL],
                 parse_dates=["utc_timestamp"], index_col="utc_timestamp")
load = df[COL].tz_convert("Europe/Amsterdam").dropna()

X = pd.DataFrame({"load": load})

# Calendar: known arbitrarily far ahead
X["hour"] = load.index.hour
X["dayofweek"] = load.index.day_of_week
X["month"] = load.index.month

nl = holidays.country_holidays("NL", years=range(2014, 2021))
for name, days_back in [("holiday", 0), ("holiday_2d_ago", 2),
                        ("holiday_7d_ago", 7)]:
    X[name] = [int((t.date() - pd.Timedelta(days=days_back)) in nl)
               for t in load.index]

# Lags: nothing newer than 48 h, so the forecast can be made during the
# previous day, before that day's data is complete
for hours in (48, 168, 336):
    X[f"lag_{hours}"] = load.shift(hours)
X["mean_week"] = load.shift(48).rolling(168).mean()

X = X.dropna()
X.to_csv("data/features.csv")

print(X.shape)
print("Holiday dates found in 2019:",
      sorted(set(X.loc["2019"].query("holiday == 1").index.strftime("%m-%d"))))
