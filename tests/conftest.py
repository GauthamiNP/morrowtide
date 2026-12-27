import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import database  # noqa: E402
import forecasting as F  # noqa: E402


@pytest.fixture(scope="session")
def units():
    return F.load(ROOT / "foods_daily.csv")[0]


@pytest.fixture(scope="session")
def raw():
    return pd.read_csv(ROOT / "foods_daily.csv", parse_dates=["date"]).set_index("date")


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    """A new database in a temporary folder, so tests never touch the real one."""
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    database.create()
    return database
