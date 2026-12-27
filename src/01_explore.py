"""Day 1: load Dutch hourly load, check it, plot one week and one year."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA = Path("data/time_series_60min_singleindex.csv")
COL = "NL_load_actual_entsoe_transparency"
FIGS = Path("figures")

df = pd.read_csv(DATA, usecols=["utc_timestamp", COL],
                 parse_dates=["utc_timestamp"], index_col="utc_timestamp")

# Local time, so daily and weekly patterns line up with how people live
load = df[COL].tz_convert("Europe/Amsterdam").rename("load_MW")
load = load.loc[load.first_valid_index():load.last_valid_index()]

print("Range:", load.index.min(), "to", load.index.max())
print("Missing hours:", load.isna().sum())
print(load.describe())

FIGS.mkdir(exist_ok=True)
for name, part in [("week", load.loc["2019-03-04":"2019-03-10"]),
                   ("year", load.loc["2019"])]:
    ax = part.plot(figsize=(12, 4), title=f"NL electricity load, one {name}")
    ax.set_xlabel("")
    ax.set_ylabel("MW")
    plt.tight_layout()
    plt.savefig(FIGS / f"{name}.png", dpi=150)
    plt.close()
