"""SQLite storage for sales, forecasts and test results.

The database is one file, morrowtide.db, made from the csv files the first time it is needed.

    python database.py           create it if it does not exist, and show what it holds
    python database.py --reset   rebuild it from the csv files (uploads, added sales and runs are lost)
"""
import os
import shutil
import sqlite3
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import forecasting as F

HERE = Path(__file__).parent
DB_PATH = Path(os.environ.get("MORROWTIDE_DB", HERE / "morrowtide.db"))
VISITOR = ContextVar("visitor", default=None)  # the database of the visitor being served, if online
MAX_VISITORS = 200
SAMPLE, SAMPLE_NAME = 1, "Walmart food sales (sample)"
VERSION = 2
ONLINE = os.environ.get("MORROWTIDE_ONLINE") == "1"  # on a public web address; see README
SCHEMA = """
CREATE TABLE datasets (                     -- 1 is the Walmart sample; uploads follow
    id   INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    us   INTEGER NOT NULL                   -- 1: use US holidays and SNAP benefit days
);
CREATE TABLE sales (
    dataset_id INTEGER NOT NULL REFERENCES datasets (id) ON DELETE CASCADE,
    date       TEXT NOT NULL,               -- YYYY-MM-DD
    units      REAL NOT NULL CHECK (units >= 0),
    PRIMARY KEY (dataset_id, date)
);
CREATE TABLE runs (                         -- one row per saved forecast
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id    INTEGER NOT NULL REFERENCES datasets (id) ON DELETE CASCADE,
    created_at    TEXT NOT NULL,            -- UTC
    model         TEXT NOT NULL,
    sales_through TEXT NOT NULL             -- last day of sales the forecast had seen
);
CREATE TABLE forecasts (
    run_id   INTEGER NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    date     TEXT NOT NULL,
    forecast REAL NOT NULL,
    low      REAL NOT NULL,              -- 80% range
    high     REAL NOT NULL,
    PRIMARY KEY (run_id, date)
);
CREATE TABLE tests (                        -- forecasts of past days, next to what really sold
    dataset_id INTEGER NOT NULL REFERENCES datasets (id) ON DELETE CASCADE,
    period   TEXT NOT NULL,                 -- 'check' is the latest 30 days, 'backtest' the rest
    model    TEXT NOT NULL,
    origin   TEXT NOT NULL,                 -- first day of the tested 30 days
    date     TEXT NOT NULL,
    forecast REAL NOT NULL,
    actual   REAL NOT NULL,
    PRIMARY KEY (dataset_id, model, origin, date)
);
"""


@contextmanager
def connect(path=None):
    """A connection that saves on success, undoes everything on an error, and always closes."""
    con = sqlite3.connect(path or VISITOR.get() or DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        with con:
            yield con
    finally:
        con.close()


def visitor_path(visitor, make):
    """The database one visitor should use when the app is online.

    Everyone reads the same one until they change something (make=True). Then they get a copy that
    nobody else can see. Only the newest copies are kept, so the disk cannot fill up.
    """
    folder = Path(DB_PATH).parent / "visitors"
    path = folder / f"{visitor}.db"
    if not path.exists():
        if not make:
            return Path(DB_PATH)
        folder.mkdir(exist_ok=True)
        for old in sorted(folder.glob("*.db"), key=lambda p: p.stat().st_mtime)[:-(MAX_VISITORS - 1)]:
            old.unlink(missing_ok=True)
        shutil.copyfile(DB_PATH, path)
    return path


def create(path=None, folder=HERE):
    """Build the database from the csv files. It appears under its name only once complete."""
    path, folder = Path(path or DB_PATH), Path(folder)
    units, _ = F.load(folder / "foods_daily.csv")
    part = path.with_name(path.name + ".part")
    part.unlink(missing_ok=True)
    with connect(part) as con:
        con.executescript(SCHEMA)
        con.execute(f"PRAGMA user_version = {VERSION}")
        add_dataset(con, SAMPLE_NAME, units, us=True)
        tests = [pd.read_csv(folder / f) for f in ["backtest_results.csv", "holdout_results.csv"]]
        save_tests(con, SAMPLE, pd.concat(tests))
        future = pd.read_csv(folder / "future_results.csv", parse_dates=["date"])
        # Online, the slow models cannot be run, so their published forecasts are saved as well.
        for model in ([*F.MEMBERS] if ONLINE else []) + [F.AVERAGE]:
            save_run(con, SAMPLE, model, future[future["model"] == model].set_index("date")["forecast"])
    part.replace(path)


def upgrade(path):
    """Move a database from the first release to the current layout. The old file is kept."""
    old = path.with_name(path.name + ".bak")
    path.replace(old)
    create(path)
    con = sqlite3.connect(path)
    con.execute("ATTACH ? AS old", (str(old),))
    with con:
        con.execute("INSERT OR REPLACE INTO sales SELECT ?, date, units FROM old.sales", (SAMPLE,))
        # Forecast 1 is the published one, which create() has just made again.
        con.execute("INSERT INTO runs (id, dataset_id, created_at, model, sales_through) "
                    "SELECT id, ?, created_at, model, sales_through FROM old.runs WHERE id > 1", (SAMPLE,))
        con.execute("INSERT INTO forecasts SELECT * FROM old.forecasts WHERE run_id > 1")
    con.close()


def ensure(path=None):
    path = Path(path or DB_PATH)
    if not path.exists():
        return create(path)
    with connect(path) as con:
        version = con.execute("PRAGMA user_version").fetchone()[0]
    if version < VERSION:
        upgrade(path)


def add_dataset(con, name, units, us):
    new = con.execute("INSERT INTO datasets (name, us) VALUES (?, ?)", (name, int(us))).lastrowid
    con.executemany("INSERT INTO sales VALUES (?, ?, ?)",
                    [(new, f"{d:%Y-%m-%d}", float(v)) for d, v in units.items()])
    return new


def get_datasets(con):
    return [{**dict(r), "us": bool(r["us"])} for r in con.execute(
        "SELECT datasets.*, min(date) AS first_day, max(date) AS last_day, count(*) AS days "
        "FROM datasets JOIN sales ON dataset_id = id GROUP BY id ORDER BY id")]


def delete_dataset(con, dataset):
    con.execute("DELETE FROM datasets WHERE id = ?", (dataset,))


def get_units(con, dataset=SAMPLE):
    """All sales as a daily Series, ready for forecasting.forecast()."""
    rows = con.execute("SELECT date, units FROM sales WHERE dataset_id = ? ORDER BY date",
                       (dataset,)).fetchall()
    return pd.Series([r["units"] for r in rows], name="units",
                     index=pd.DatetimeIndex([r["date"] for r in rows], name="date")).asfreq("D")


def save_sales(con, dataset, rows):
    """Add or correct (date, units) pairs. Raises ValueError if that would leave a missing day."""
    con.executemany("INSERT INTO sales VALUES (?, ?, ?) ON CONFLICT (dataset_id, date) DO UPDATE "
                    "SET units = excluded.units", [(dataset, str(d), float(u)) for d, u in rows])
    first, last, n = con.execute("SELECT min(date), max(date), count(*) FROM sales "
                                 "WHERE dataset_id = ?", (dataset,)).fetchone()
    if (pd.Timestamp(last) - pd.Timestamp(first)).days + 1 != n:
        raise ValueError("Sales must not skip a day. Add the days in between as well.")


def save_tests(con, dataset, results):
    """Store forecasts of past days. New tests of a model replace its old ones."""
    t = results.assign(origin=pd.to_datetime(results["origin"]), date=pd.to_datetime(results["date"]))
    t["period"] = (t["origin"] == t["origin"].max()).map({True: "check", False: "backtest"})
    for c in ["origin", "date"]:
        t[c] = t[c].dt.strftime("%Y-%m-%d")
    con.executemany("DELETE FROM tests WHERE dataset_id = ? AND model = ?",
                    [(dataset, m) for m in t["model"].unique()])
    con.executemany("INSERT INTO tests VALUES (?, ?, ?, ?, ?, ?, ?)", [
        (dataset, *row) for row in
        t[["period", "model", "origin", "date", "forecast", "actual"]].values.tolist()])


def get_tests(con, dataset=SAMPLE):
    return pd.read_sql_query("SELECT * FROM tests WHERE dataset_id = ? ORDER BY date",
                             con, params=(dataset,))


def save_run(con, dataset, model, forecast):
    """Store a forecast (a Series by date) with its 80% range, and return the new run's id."""
    low, high = F.error_band(get_tests(con, dataset), model)
    through = con.execute("SELECT max(date) FROM sales WHERE dataset_id = ? AND date < ?",
                          (dataset, f"{forecast.index[0]:%Y-%m-%d}")).fetchone()[0]
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    run_id = con.execute("INSERT INTO runs (dataset_id, created_at, model, sales_through) "
                         "VALUES (?, ?, ?, ?)", (dataset, now, model, through)).lastrowid
    digits = 0 if forecast.max() >= 100 else 1  # a small shop sells 3.4 a day, not 3
    con.executemany("INSERT INTO forecasts VALUES (?, ?, ?, ?, ?)", [
        (run_id, f"{d:%Y-%m-%d}", round(v, digits), round(v * low, digits), round(v * high, digits))
        for d, v in forecast.items()])
    return run_id


def get_runs(con, dataset=SAMPLE):
    return [dict(r) for r in con.execute(
        "SELECT runs.*, min(date) AS first_day, max(date) AS last_day, sum(forecast) AS total "
        "FROM runs JOIN forecasts ON run_id = id WHERE dataset_id = ? GROUP BY id ORDER BY id DESC",
        (dataset,))]


def get_run(con, run_id):
    """One run with its days, or None if it does not exist."""
    run = con.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if run is None:
        return None
    days = con.execute("SELECT date, forecast, low, high FROM forecasts WHERE run_id = ? "
                       "ORDER BY date", (run_id,)).fetchall()
    return {**dict(run), "total": round(sum(d["forecast"] for d in days), 1),
            "days": [dict(d) for d in days]}


if __name__ == "__main__":
    if "--reset" in sys.argv:
        create()
    ensure()
    with connect() as db:
        print(DB_PATH)
        for t in ["datasets", "sales", "runs", "forecasts", "tests"]:
            print(f"  {t:10s}{db.execute(f'SELECT count(*) FROM {t}').fetchone()[0]:>7,} rows")
