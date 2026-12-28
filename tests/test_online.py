"""The online version: private data for each visitor, and only models that fit a free server."""
import os
import subprocess
import sys

from fastapi.testclient import TestClient

from conftest import ROOT

CHECKS = """
from fastapi.testclient import TestClient
import app, database
from test_app import as_csv, send
from test_forecasting import shop

def visitor():
    return TestClient(app.app, base_url="https://testserver")

with visitor() as a:
    b, stranger = visitor(), visitor()
    copies = lambda: len(list(database.DB_PATH.parent.glob("visitors/*.db")))
    assert a.get("/api/health").json()["online"] and b.get("/api/health").status_code == 200
    cookie = a.cookies["visitor"]
    assert cookie != b.cookies["visitor"] and copies() == 0       # looking around stores nothing

    mine = send(a, as_csv(shop(500)), us=False).json()["id"]
    run = a.post("/api/forecasts", json={"dataset": mine, "model": "last-week"}).json()
    a.post("/api/sales", json=[{"date": "2016-05-23", "units": 1}])
    assert a.cookies["visitor"] == cookie and copies() == 1
    for other in (b, stranger):                                   # nobody else sees any of it
        assert [d["id"] for d in other.get("/api/datasets").json()] == [1]
        assert other.get(f"/api/sales?dataset={mine}").status_code == 404
        assert other.get(f"/api/forecasts/{run['id']}").status_code == 404
        assert other.get("/api/datasets").json()[0]["last_day"] == "2016-05-22"
    assert a.get(f"/api/forecasts/{run['id']}").json() == run

    odd = visitor()                                               # a made-up cookie is replaced
    r = odd.get("/api/health", headers={"Cookie": "visitor=../../etc/passwd"})
    assert len(r.cookies["visitor"]) == 32

    saved = a.get("/api/forecasts").json()
    assert {r["model"] for r in saved} == {"ARIMA", "Prophet", "LSTM", "Average of the three"}
    assert b.get("/api/forecasts/latest").json()["model"] == "Average of the three"
    for model in ("average", "arima", "lstm"):
        for call in ("forecasts", "tests"):
            assert a.post(f"/api/{call}", json={"model": model}).status_code == 503

    for _ in range(4):
        assert send(a, as_csv(shop(500))).status_code == 201
    assert send(a, as_csv(shop(500))).status_code == 409
    assert send(a, b"x" * 2_000_001).status_code == 413

    database.MAX_VISITORS = 3                                     # old copies make room for new ones
    for _ in range(5):
        visitor().post("/api/forecasts", json={"model": "last-week"})
    assert copies() == 3
"""


def test_online_version(tmp_path):
    """In its own process, because the online setting is read when the app starts."""
    env = {**os.environ, "MORROWTIDE_ONLINE": "1", "MORROWTIDE_WORKERS": "1",
           "MORROWTIDE_DB": str(tmp_path / "online.db"), "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / 'tests'}"}
    r = subprocess.run([sys.executable, "-c", CHECKS], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_local_version_has_no_cookies_or_copies(fresh_db):
    import app
    with TestClient(app.app) as c:
        r = c.get("/api/health")
        assert r.json()["online"] is False and not r.cookies
        c.post("/api/forecasts", json={"model": "last-week"})
    assert not (fresh_db.DB_PATH.parent / "visitors").exists()
