# Day-ahead electricity load forecasting, Netherlands

## Question
Can hourly electricity demand for the next day be forecast better than by repeating the previous week? All features are at least 48 hours old, so the forecast could be made during the previous day.

## Data
Hourly Dutch load from [Open Power System Data](https://data.open-power-system-data.org), time series package 2020-10-06 (original source: ENTSO-E), 2015 to September 2020.

14 December 2019 looks faulty: the load drops sharply at midnight, stays low all day and recovers at the next midnight. The data was not altered. Scores are reported with and without the affected days.

## Method
- **Baseline:** load in the same hour 168 hours earlier.
- **Features:** hour, day of week, month, public holiday flags, load lagged 48, 168 and 336 hours, and a one-week rolling mean ending 48 hours earlier.
- **Models:** linear regression and histogram gradient boosting (scikit-learn, default settings).
- **Split:** by time, never shuffled. The main test trains on years before 2019 and tests on 2019.

## Results
Test year 2019:

| Model | MAE (MW) | MAPE | MAE without suspect days (MW) |
|---|---|---|---|
| Baseline | 510 | 3.90 % | 500 |
| Linear regression | 458 | 3.55 % | 447 |
| Gradient boosting | 408 | 3.11 % | 398 |

Suspect days are 14, 16, 21 and 28 December (the faulty day and days whose lags copy it).

Follow-up, trained on years before 2018 and tested on 2018:

| Model | MAE (MW) |
|---|---|
| Linear, separate hour and weekday | 430 |
| Linear, hour-of-week category | 363 |
| Gradient boosting | 357 |

Giving linear regression one category per hour of the week closed most of the gap to boosting. This suggests that the main advantage of boosting here was capturing a different daily shape for each weekday. The hour-of-week model has not been tested on 2019.

## Limitations
- No weather data. Temperature is a likely missing driver, but this was not tested.
- One country, one test year per comparison, and data ending in 2020.
- No hyperparameter tuning.
- Only one data fault was investigated; there was no systematic check for others.

## Run
Put `time_series_60min_singleindex.csv` in `data/`, then from the project root:

```bash
pip install -r requirements.txt
python src/01_explore.py
python src/02_baseline.py
python src/03_features.py
python src/04_models.py
python src/05_hour_of_week.py
```
