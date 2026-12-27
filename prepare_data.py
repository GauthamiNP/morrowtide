"""Download the M5 (Walmart) files and reduce them to one daily food-demand series.

Usage: python prepare_data.py [folder with the M5 csv files]
Writes foods_daily.csv: total units of FOODS items sold per day in all 10 stores, plus the
calendar facts that are known in advance (events, SNAP food-benefit days). Rows after the last
day of sales have an empty `units`.
"""
import sys
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://huggingface.co/datasets/kashif/M5/resolve/main/"
folder = Path(sys.argv[1] if len(sys.argv) > 1 else "m5_raw")
folder.mkdir(exist_ok=True)
for name in ["calendar.csv", "sales_train_evaluation.csv"]:
    if not (folder / name).exists():
        print("downloading", name)
        urllib.request.urlretrieve(BASE + name, folder / name)

cal = pd.read_csv(folder / "calendar.csv", parse_dates=["date"]).set_index("d")
sales = pd.read_csv(folder / "sales_train_evaluation.csv")
days = [c for c in sales.columns if c.startswith("d_")]
cal["units"] = sales.loc[sales["cat_id"] == "FOODS", days].sum()
out = cal[["date", "units", "event_name_1", "event_name_2", "snap_CA", "snap_TX", "snap_WI"]]
out.to_csv("foods_daily.csv", index=False)
print(out.tail(30).to_string())
