import pytest
from src.server import app

@pytest.fixture
def client():
    with app.test_client() as client:
        yield client

def test_manifest_when_no_query(client):
    r = client.get("/reconcile")
    assert r.status_code == 200
    manifest = r.get_json()
    assert manifest["name"] == "NHLE Reconciliation Service"
    assert "defaultTypes" in manifest
    assert "view" in manifest

def test_single_reconcile_query_shape(client):
    r = client.get("/reconcile", query_string={"query": "PENLEIGH HOUSE"})
    assert r.status_code == 200
    data = r.get_json()
    key = next(iter(data.keys()))
    assert "result" in data[key]
    assert isinstance(data[key]["result"], list)

def test_batch_reconcile_query_shape(client):
    payload = {
        "queries": {
            "q1": {"query": "CHALCOT HOUSE"},
            "q2": {"query": "20, High Street"},
        }
    }
    r = client.post("/reconcile", json=payload)
    assert r.status_code == 200
    data = r.get_json()
    assert "q1" in data and "q2" in data
    assert isinstance(data["q1"]["result"], list)
    assert isinstance(data["q2"]["result"], list)

def test_suggest_entity(client):
    r = client.get("/suggest/entity", query_string={"prefix": "chalc"})
    assert r.status_code == 200
    out = r.get_json()
    assert "result" in out
    assert isinstance(out["result"], list)

def test_suggest_property(client):
    r = client.get("/suggest/property", query_string={"prefix": "grade"})
    assert r.status_code == 200
    out = r.get_json()
    assert "result" in out
    ids = [p["id"] for p in out["result"]]
    assert "grade" in ids
