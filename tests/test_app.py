import pytest
from fastapi.testclient import TestClient

import app as application
from test_forecasting import shop


@pytest.fixture
def client(fresh_db):
    with TestClient(application.app) as c:
        yield c


def test_health_and_sales(client):
    assert client.get("/api/health").json() == {"status": "ok", "datasets": 1, "online": False}
    sales = client.get("/api/sales?days=3").json()
    assert [s["date"] for s in sales] == ["2016-05-20", "2016-05-21", "2016-05-22"]


def test_new_sales_change_the_next_forecast(client):
    """The whole loop: add a day, forecast again, and read the saved result back."""
    r = client.post("/api/sales", json=[{"date": "2016-05-23", "units": 12345}])
    assert r.status_code == 200 and r.json()["last_day"] == "2016-05-23"
    r = client.post("/api/forecasts", json={"model": "last-week", "days": 7})
    assert r.status_code == 201
    run = r.json()
    assert run["sales_through"] == "2016-05-23"
    assert run["days"][0]["date"] == "2016-05-24"
    assert run["days"][-1]["forecast"] == 12345
    assert client.get("/api/forecasts/latest").json() == run
    assert client.get(f"/api/forecasts/{run['id']}").json() == run
    assert len(client.get("/api/forecasts").json()) == 2


def test_real_model_through_the_api(client):
    run = client.post("/api/forecasts", json={"model": "prophet"}).json()
    assert len(run["days"]) == 30
    assert all(0 < d["low"] < d["forecast"] < d["high"] for d in run["days"])


@pytest.mark.parametrize("body", [{"model": "crystal-ball"}, {"days": 0}, {"days": 31}])
def test_bad_forecast_requests(client, body):
    assert client.post("/api/forecasts", json=body).status_code == 422


@pytest.mark.parametrize("rows", [
    [], [{"date": "2016-05-23", "units": -1}], [{"date": "tomorrow", "units": 5}],
    [{"date": "2016-06-23", "units": 5}]])
def test_bad_sales_are_refused(client, rows):
    assert client.post("/api/sales", json=rows).status_code == 422
    assert client.get("/api/datasets").json()[0]["days"] == 1941


def test_missing_tensorflow_is_explained(client, monkeypatch):
    def no_tensorflow(*_):
        raise ModuleNotFoundError("No module named 'keras'", name="keras")
    monkeypatch.setattr(application.F, "forecast", no_tensorflow)
    r = client.post("/api/forecasts", json={"model": "lstm"})
    assert r.status_code == 503 and "TensorFlow" in r.json()["detail"]


def test_unknown_forecast(client):
    assert client.get("/api/forecasts/999").status_code == 404


def test_scores_put_the_chosen_model_first(client):
    best = client.get("/api/scores").json()
    best = [r for r in best if r["period"] == "backtest"][0]
    assert best["model"] == "Average of the three"
    assert best["wape_percent"] == pytest.approx(4.64, abs=0.01)
    assert len(client.get("/api/check").json()) == 30


def test_dashboard_is_served(client):
    assert "<title>Morrowtide</title>" in client.get("/").text
    for f in ["d3.min.js", "dashboard.js", "style.css"]:
        assert client.get("/" + f).status_code == 200


def as_csv(units):
    return units.reset_index().to_csv(index=False).encode()


def send(client, data, **params):
    return client.post("/api/datasets", params={"name": "My shop", **params}, content=data,
                       headers={"Content-Type": "text/csv"})


def test_upload_then_forecast_then_download(client):
    """What a visitor does: upload, forecast (which tests the model first), download, delete."""
    r = send(client, as_csv(shop(500)), us=False)
    assert r.status_code == 201 and r.json()["days"] == 500 and r.json()["us"] is False
    mine = r.json()["id"]
    assert client.get(f"/api/scores?dataset={mine}").json() == []
    assert client.get(f"/api/forecasts/latest?dataset={mine}").status_code == 404

    run = client.post("/api/forecasts", json={"dataset": mine, "model": "prophet"}).json()
    assert run["days"][0]["date"] == "2023-05-18" and len(run["days"]) == 30
    tested = {s["model"] for s in client.get(f"/api/scores?dataset={mine}").json()}
    assert tested == {"Prophet", "4-week weekday average", "Last week repeated"}
    assert len(client.get(f"/api/check?dataset={mine}&model=prophet").json()) == 30

    r = client.get(f"/api/forecasts/{run['id']}/csv?days=7")
    lines = r.text.splitlines()
    assert "attachment" in r.headers["content-disposition"]
    assert lines[0] == "date,weekday,forecast,low_80,high_80"
    assert len(lines) == 8 and lines[1].startswith("2023-05-18,Thursday,")

    assert len(client.get("/api/forecasts").json()) == 1  # the sample is untouched
    assert client.delete(f"/api/datasets/{mine}").status_code == 204
    assert client.get(f"/api/sales?dataset={mine}").status_code == 404


def test_uploads_that_cannot_work_are_explained(client):
    short = send(client, as_csv(shop(200)))
    assert short.status_code == 422 and "455" in short.json()["detail"]
    sparse = shop(500)
    sparse[::3] = 0
    r = send(client, as_csv(sparse))
    assert r.status_code == 422 and "almost every day" in r.json()["detail"]
    assert client.post("/api/datasets?name=x", content=b"date,units").status_code == 415
    assert len(client.get("/api/datasets").json()) == 1


def test_the_sample_cannot_be_deleted(client):
    assert client.delete("/api/datasets/1").status_code == 409
