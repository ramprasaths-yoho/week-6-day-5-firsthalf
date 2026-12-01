import os

os.environ["QDRANT_URL"] = ":memory:"   # no Docker needed for tests
os.environ["API_KEY"] = "test-key"

import pytest
from fastapi.testclient import TestClient

from app.main import app

H = {"X-API-Key": "test-key"}

LEAVE = (
    "Employees receive 24 days of paid annual leave per year. Leave must be requested at least "
    "two weeks in advance through the HR portal. Unused leave can be carried over up to 5 days. "
    "Sick leave requires a medical certificate after three consecutive days of absence."
)
SECURITY = (
    "All laptops must use full disk encryption. Passwords must be at least 12 characters long "
    "and rotated every 90 days. Report phishing emails to the security team immediately."
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs lifespan: loads model once
        yield c


@pytest.fixture(scope="module")
def indexed(client):
    r1 = client.post("/documents", headers=H, files={"file": ("leave_policy.txt", LEAVE.encode(), "text/plain")})
    r2 = client.post("/documents", headers=H, files={"file": ("it_security.txt", SECURITY.encode(), "text/plain")})
    assert r1.status_code == 201 and r2.status_code == 201
    return r1.json(), r2.json()


# 1. health is open, protected routes need the API key
def test_health_and_api_key(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/search", json={"query": "leave"}).status_code == 401
    assert client.post("/search", headers={"X-API-Key": "wrong"}, json={"query": "leave"}).status_code == 401


# 2. upload returns chunk count and shows up in /documents
def test_upload_and_list(client, indexed):
    assert indexed[0]["chunks_indexed"] >= 1
    docs = client.get("/documents", headers=H).json()["documents"]
    assert {d["source"] for d in docs} >= {"leave_policy.txt", "it_security.txt"}


# 3. search returns ranked results, and filters/min_score work
def test_search_ranking_and_filters(client, indexed):
    body = {"query": "How many days of annual leave do I get?", "top_k": 5}
    res = client.post("/search", headers=H, json=body).json()["results"]
    assert res and res[0]["source"] == "leave_policy.txt"
    assert {"source", "page", "section", "score", "text"} <= res[0].keys()
    scores = [r["score"] for r in res]
    assert scores == sorted(scores, reverse=True)

    only_sec = client.post("/search", headers=H, json={**body, "source": "it_security.txt"}).json()["results"]
    assert all(r["source"] == "it_security.txt" for r in only_sec)
    assert client.post("/search", headers=H, json={**body, "min_score": 0.99}).json()["results"] == []


# 4. Pydantic validation
@pytest.mark.parametrize("payload", [{"query": "x", "top_k": 0}, {"query": "x", "top_k": 21}, {"query": ""}])
def test_validation_errors(client, payload):
    assert client.post("/search", headers=H, json=payload).status_code == 422


# 5. upload error codes: 415, 400, 503
def test_upload_errors(client, monkeypatch):
    r = client.post("/documents", headers=H, files={"file": ("virus.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415
    r = client.post("/documents", headers=H, files={"file": ("empty.txt", b"", "text/plain")})
    assert r.status_code == 400

    async def boom(*a, **k):
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(app.state.client, "upsert", boom)
    r = client.post("/documents", headers=H, files={"file": ("x.txt", b"some text here", "text/plain")})
    assert r.status_code == 503


# 6. delete removes all chunks; deleting again gives 404
def test_delete_document(client, indexed):
    r = client.delete("/documents/it_security.txt", headers=H)
    assert r.status_code == 200 and r.json()["chunks_deleted"] >= 1
    assert client.delete("/documents/it_security.txt", headers=H).status_code == 404
    res = client.post("/search", headers=H, json={"query": "password", "source": "it_security.txt"}).json()
    assert res["results"] == []
