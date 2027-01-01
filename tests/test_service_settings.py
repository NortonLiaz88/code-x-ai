import os

os.environ.setdefault("MONGO_URL", "mongodb://localhost:27017/")
os.environ.setdefault("API_KEY", "test")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402

client = TestClient(main.app)


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_docs_are_off(path):
    assert client.get(path).status_code == 404


def test_answers_carry_no_cors_headers():
    response = client.post("/response", json={}, headers={"Origin": "https://example.com"})

    assert "access-control-allow-origin" not in response.headers


@pytest.mark.parametrize("route", ["/response", "/response/stream"])
@pytest.mark.parametrize("session_id", ["", "a" * 65])
def test_a_session_id_has_a_size(route, session_id):
    response = client.post(route, json={"session_id": session_id, "message": "Oi"})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "session_id"]
