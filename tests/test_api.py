"""API 冒烟测试。"""

import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def test_root(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["service"] == "campus-policy-rag"


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_ask_returns_placeholder(client):
    resp = client.post(
        "/api/ask", json={"question": "研究生如何申请宿舍？", "top_k": 5}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "尚未实现" in body["answer"]
    assert body["sources"] == []


def test_ask_rejects_empty_question(client):
    resp = client.post("/api/ask", json={"question": ""})
    assert resp.status_code == 422
