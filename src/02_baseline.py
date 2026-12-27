"""Baseline: forecast each hour with the load 168 hours (one week) earlier."""
import pandas as pd

COL = "NL_load_actual_entsoe_transparency"

df = pd.read_csv("data/time_series_60min_singleindex.csv",
                 usecols=["utc_timestamp", COL],
                 parse_dates=["utc_timestamp"], index_col="utc_timestamp")
load = df[COL].tz_convert("Europe/Amsterdam")

# 168 rows = 168 real hours. In the week after a clock change this is
# one local hour off; acceptable for a baseline.
pred = load.shift(168)

test = pd.DataFrame({"actual": load, "pred": pred}).loc["2019"].dropna()
error = test["actual"] - test["pred"]

print("Hours scored:", len(test))
print(f"MAE:  {error.abs().mean():.0f} MW")
print(f"MAPE: {(error.abs() / test['actual']).mean() * 100:.2f} %")

print("\nWorst 10 days (mean absolute error, MW):")
print(error.abs().resample("D").mean().nlargest(10).round())

# 14 Dec looks faulty; 21 Dec is forecast from it
bad = error.index.strftime("%Y-%m-%d").isin(["2019-12-14", "2019-12-21"])
ok = error[~bad]
print(f"\nWithout those days: MAE {ok.abs().mean():.0f} MW, "
      f"MAPE {(ok.abs() / test.loc[~bad, 'actual']).mean() * 100:.2f} %")