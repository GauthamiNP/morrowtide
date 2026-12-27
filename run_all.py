"""Run the 12-month backtest, the holdout and the final forecast (about 5 minutes on 4 cores).

Writes backtest_results.csv, holdout_results.csv and future_results.csv, which the notebook reads.
"""
import pandas as pd
import forecasting as F

UNITS, _ = F.load()
LAST = UNITS.index[-1]  # the last day with sales
FUTURE = LAST + pd.Timedelta(days=1)
HOLDOUT = FUTURE - pd.Timedelta(days=F.HORIZON)  # final 30 days; not used to choose a model
ORIGINS = [HOLDOUT - pd.Timedelta(days=30 * k) for k in range(12, 0, -1)]
MODELS = ["Last week repeated", "4-week weekday average", "ARIMA", "Prophet", "LSTM"]

if __name__ == "__main__":
    r = F.add_average(F.run(UNITS, ORIGINS + [HOLDOUT, FUTURE], MODELS))
    r = r.sort_values(["model", "origin", "step"])
    r[r["origin"] < HOLDOUT].to_csv("backtest_results.csv", index=False)
    r[r["origin"] == HOLDOUT].to_csv("holdout_results.csv", index=False)
    r[r["origin"] == FUTURE].to_csv("future_results.csv", index=False)
