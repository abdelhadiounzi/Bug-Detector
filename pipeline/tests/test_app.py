"""API and endpoint tests for FastAPI Bug Detector."""
import pytest
from fastapi import HTTPException
from app.main import (
    BatchCodeInput,
    CodeInput,
    app,
    health_check,
    healthz,
    load_models,
    predict_batch,
    predict_bug,
    root,
    version,
)


def _run_sync(coro):
    """Drive an async endpoint coroutine without spawning an event loop socketpair."""
    try:
        coro.send(None)
    except StopIteration as exc:
        return exc.value
    raise RuntimeError("Unexpected await inside synchronous test runner")


@pytest.fixture(scope="module", autouse=True)
def init_models():
    load_models()


def test_routes_registered():
    paths = {route.path for route in app.routes}
    assert "/" in paths
    assert "/health" in paths
    assert "/healthz" in paths
    assert "/version" in paths
    assert "/predict" in paths
    assert "/predict_batch" in paths


def test_root_returns_html():
    response = _run_sync(root())
    assert response.status_code == 200
    body = response.body.decode("utf-8")
    assert "Bug Detector AI" in body
    assert "Accueil" in body
    assert "Place de Test" in body


def test_health_endpoints():
    h = _run_sync(health_check())
    hz = _run_sync(healthz())
    v = _run_sync(version())
    assert h["status"] in ("healthy", "degraded")
    assert hz["status"] == h["status"]
    assert v["app_version"] == app.version


def test_predict_empty_code_returns_400():
    with pytest.raises(HTTPException) as exc_info:
        _run_sync(predict_bug(CodeInput(code="   ")))
    assert exc_info.value.status_code == 400


def test_predict_and_batch_when_model_loaded():
    health = _run_sync(health_check())
    if health["status"] != "healthy":
        pytest.skip("No trained model loaded in current environment")

    buggy_code = """
    void copy_data(char *src) {
        char *buf = malloc(32);
        strcpy(buf, src);
    }
    """
    res = _run_sync(predict_bug(CodeInput(code=buggy_code)))
    assert res["prediction"]["label"] in ("BUGGY", "SECURE")
    assert res["prediction"]["backend"] == "codebert"
    assert res["statistics"]["lines_of_code"] >= 1
    assert any("strcpy" in w or "malloc" in w for w in res["warnings"])

    batch = _run_sync(predict_batch(BatchCodeInput(codes=[buggy_code, "int ok(int a){ return a; }"])))
    assert len(batch["predictions"]) == 2
