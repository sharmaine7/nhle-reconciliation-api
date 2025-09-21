import pytest
from src.server import app

@pytest.fixture
def client():
    with app.test_client() as client:
        yield client

def test_acceptance_full_flow(client):
    r = client.get("/reconcile", query_string={"query": "CHALCOT HOUSE"})
    assert r.status_code == 200
    data = r.get_json()
    key = next(iter(data.keys()))
    results = data[key]["result"]
    assert isinstance(results, list)
    assert len(results) > 0
    assert any(item["score"] >= 0.8 for item in results)

def test_acceptance_schema_compliance(client):
    r = client.get("/reconcile", query_string={"query": "The Old Vicarage"})
    assert r.status_code == 200
    data = r.get_json()
    key = next(iter(data.keys()))
    results = data[key]["result"]
    for item in results:
        assert all(k in item for k in ["id", "name", "score", "match"])

def test_acceptance_batch_queries(client):
    payload = {
        "queries": {
            "a": {"query": "CHURCH OF ST MARY"},
            "b": {"query": "20, High Street"},
        }
    }
    r = client.post("/reconcile", json=payload)
    assert r.status_code == 200
    data = r.get_json()
    assert "a" in data and "b" in data
    assert isinstance(data["a"]["result"], list)
    assert isinstance(data["b"]["result"], list)

