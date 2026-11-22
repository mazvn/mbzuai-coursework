"""The HTTP service and the batch command, with the small model trained on synthetic data."""
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from rental.step0_setup import io
from rental.step6_serving.api import create_app
from rental.step6_serving.predictor import load_server
from tests.fixtures_model import trained  # noqa: F401  (a pytest fixture)


@pytest.fixture(scope="module")
def client(trained):  # noqa: F811
    cfg, summary = trained
    app = create_app(server=load_server(cfg, cfg.models_dir / summary["version"]))
    with TestClient(app) as c:                       # `with` runs the startup and shutdown steps
        yield c, cfg, summary


def an_open_night(cfg):
    day = cfg.last_day
    snap = io.read_partition(cfg, "snapshots", day)
    r = snap[(snap["available"] == True) & snap["rate"].notna() & (snap["lead"] == 5)].iloc[0]  # noqa: E712
    return day, r


def body(day, r, **change):
    b = {"listing_id": r["listing_id"], "night": r["night"].date().isoformat(), "snapshot_date": day.isoformat(),
         "price": float(r["rate"]), "currency": r["currency"]}
    b.update(change)
    return b


def test_estimate_answers_with_its_model_version(client):
    c, cfg, summary = client
    day, r = an_open_night(cfg)
    a, b = c.post("/v1/estimate", json=body(day, r)).json(), c.post("/v1/estimate", json=body(day, r)).json()
    assert 0 < a["probability"] < 1 and a["model_version"] == summary["version"]
    assert a["probability"] == b["probability"] and a["prediction_id"] != b["prediction_id"]


@pytest.mark.parametrize("change", [
    {"price": -5}, {"currency": "EURO"}, {"night": "not-a-date"}, {"currency": "XYZ"}, "lead0", "lead90"])
def test_bad_requests_get_422(client, change):
    c, cfg, _ = client
    day, r = an_open_night(cfg)
    if change == "lead0":
        change = {"night": day.isoformat()}
    elif change == "lead90":
        change = {"night": (day + timedelta(days=90)).isoformat()}
    resp = c.post("/v1/estimate", json=body(day, r, **change))
    assert resp.status_code == 422, resp.text
