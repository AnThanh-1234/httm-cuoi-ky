import json

from fastapi.testclient import TestClient

from backend import main


def test_checkpoint_names_prefer_v3_then_v2_then_v1(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODELS_DIR", tmp_path)
    monkeypatch.delenv("TITANS_CHECKPOINT", raising=False)
    assert main.checkpoint_names()["titans"] == "titans_vi_memory.pt"
    (tmp_path / "titans_v2.pt").write_bytes(b"x")
    assert main.checkpoint_names()["titans"] == "titans_v2.pt"
    (tmp_path / "titans_v3.pt").write_bytes(b"x")
    (tmp_path / "ttt_linear_v3.pt").write_bytes(b"x")
    names = main.checkpoint_names()
    assert names["titans"] == "titans_v3.pt" and names["ttt_linear"] == "ttt_linear_v3.pt"


def test_sniah_reference_reads_docs_or_returns_null(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(main, "ROOT", tmp_path)
    with TestClient(main.app) as client:
        body = client.get("/api/reference/sniah").json()
        assert body == {"mechanism": None, "mechanism_trace": None, "mechanism_a2": None, "capacity": None, "scenarios": None,
                        "qwen": {"titans": None, "ttt_linear": None}}
        (tmp_path / "docs" / "capacity_fair.json").write_text(json.dumps({"results": []}), encoding="utf-8")
        assert client.get("/api/reference/sniah").json()["capacity"] == {"results": []}
        (tmp_path / "docs" / "eval_titans_v3.json").write_text(json.dumps({"retrieval_gate": {"passed": False}}), encoding="utf-8")
        body = client.get("/api/reference/sniah").json()
        assert body["qwen"]["titans"]["retrieval_gate"]["passed"] is False


def test_generate_in_mock_mode_is_labeled(monkeypatch):
    monkeypatch.setattr(main, "MOCK", True)
    with TestClient(main.app) as client:
        sid = client.post("/api/sessions", json={"doc_text": "Mã là 7,31."}).json()["id"]
        r = client.post(f"/api/sessions/{sid}/generate", json={"prompt": "Mã là", "modes": ["window", "titans"]})
        assert r.status_code == 200 and r.json()["mock"] is True and "KHÔNG" in r.json()["warning"]
        assert client.post(f"/api/sessions/{sid}/generate", json={"prompt": "x", "modes": ["bad"]}).status_code == 422
