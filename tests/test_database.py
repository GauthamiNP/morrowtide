import sqlite3

import pandas as pd
import pytest

import forecasting as F


def test_sales_survive_the_round_trip(fresh_db, units):
    with fresh_db.connect() as con:
        pd.testing.assert_series_equal(fresh_db.get_units(con), units)


def test_first_run_is_the_published_forecast(fresh_db):
    published = pd.read_csv(fresh_db.HERE / "morrowtide_forecast.csv")
    with fresh_db.connect() as con:
        run = fresh_db.get_run(con, 1)
    days = pd.DataFrame(run["days"])
    assert run["sales_through"] == "2016-05-22"
    assert list(days["date"]) == list(published["date"])
    assert days[["forecast", "low", "high"]].values.tolist() == \
        published[["forecast_units", "low_80", "high_80"]].values.tolist()


def test_add_and_correct_a_day(fresh_db):
    with fresh_db.connect() as con:
        fresh_db.save_sales(con, 1, [("2016-05-23", 100)])
        fresh_db.save_sales(con, 1, [("2016-05-23", 200)])
    with fresh_db.connect() as con:
        units = fresh_db.get_units(con)
    assert units.iloc[-1] == 200 and len(units) == 1942


def test_a_skipped_day_is_refused_and_nothing_is_saved(fresh_db):
    with pytest.raises(ValueError, match="skip"):
        with fresh_db.connect() as con:
            fresh_db.save_sales(con, 1, [("2016-05-23", 100), ("2016-05-25", 100)])
    with fresh_db.connect() as con:
        assert len(fresh_db.get_units(con)) == 1941


def test_runs_are_kept_and_listed_newest_first(fresh_db):
    days = pd.Series([10.0, 20.0], index=pd.date_range("2016-05-23", periods=2))
    with fresh_db.connect() as con:
        new = fresh_db.save_run(con, 1, "Prophet", days)
        runs = fresh_db.get_runs(con)
    assert [r["id"] for r in runs] == [new, 1]
    assert runs[0]["total"] == 30 and runs[1]["model"] == F.AVERAGE


def test_deleting_a_dataset_takes_its_rows_and_leaves_the_sample(fresh_db, units):
    with fresh_db.connect() as con:
        new = fresh_db.add_dataset(con, "Mine", units[:500], us=False)
        assert [d["name"] for d in fresh_db.get_datasets(con)] == [fresh_db.SAMPLE_NAME, "Mine"]
        fresh_db.delete_dataset(con, new)
    with fresh_db.connect() as con:
        assert con.execute("SELECT count(*) FROM sales").fetchone()[0] == 1941
        assert len(fresh_db.get_runs(con)) == 1


def test_a_database_from_the_first_release_is_upgraded(tmp_path):
    import database
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE sales (date TEXT PRIMARY KEY, units INTEGER NOT NULL);
        CREATE TABLE runs (id INTEGER PRIMARY KEY, created_at TEXT, model TEXT, sales_through TEXT);
        CREATE TABLE forecasts (run_id INTEGER, date TEXT, forecast INTEGER, low INTEGER, high INTEGER);
        INSERT INTO sales VALUES ('2016-05-22', 7), ('2016-05-23', 555);
        INSERT INTO runs VALUES (1, 'x', 'Average of the three', '2016-05-22'), (2, 'y', 'Prophet', '2016-05-23');
        INSERT INTO forecasts VALUES (1, '2016-05-23', 1, 1, 1), (2, '2016-05-24', 20, 10, 30);""")
    con.close()
    database.ensure(path)
    with database.connect(path) as con:
        units = database.get_units(con)
        assert units.iloc[-2:].tolist() == [7, 555] and len(units) == 1942
        assert [r["id"] for r in database.get_runs(con)] == [2, 1]
        assert len(database.get_run(con, 1)["days"]) == 30
        assert database.get_run(con, 2)["days"][0]["high"] == 30
    assert (tmp_path / "old.db.bak").exists()
