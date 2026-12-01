from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend import main


def test_repeated_sessions_keep_exact_seeded_noise(monkeypatch):
    seen = []

    class Engine:
        seg_len = 256
        encode = staticmethod(lambda text: list(text.encode("utf-8")))

        def score(self, mode, prompt, candidates, state, context_ids, mean):
            seen.append(context_ids)
            return [{"candidate": value, "rank": i + 1} for i, value in enumerate(candidates)]

    engine = Engine()
    monkeypatch.setattr(main, "MOCK", False)
    monkeypatch.setattr(main, "get_engine", lambda: {
        "engine": engine, "checkpoints": {"titans": "titans_v2.pt"},
    })
    with TestClient(main.app) as client:
        body = {"doc_text": "Mã kiểm định là 7,31.", "distance": 7, "seed": 42}
        assert client.post("/api/sessions", json={**body, "distance": 3}).status_code == 422
        for seed in [42, 42, 43]:
            sid = client.post("/api/sessions", json={**body, "seed": seed}).json()["id"]
            response = client.post(f"/api/sessions/{sid}/score", json={
                "prompt": "Mã kiểm định là?", "candidates": ["7,31", "7,13"],
                "gold_index": 0, "modes": ["full"],
            })
            assert response.status_code == 200
            result = response.json()
            assert result["distance"] == 7
            assert result["seed"] == seed
            assert result["context_tokens"] == len(engine.encode(body["doc_text"])) + 7 * 256
            assert result["checkpoints"]["titans"] == "titans_v2.pt"

    assert seen[0] == seen[1]
    assert seen[0] != seen[2]
    assert seen[0][:len(engine.encode(body["doc_text"]))] == engine.encode(body["doc_text"])


def test_candidate_scores_use_joint_tokenization(monkeypatch):
    import torch
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "reference"))
    from memlm import Engine

    encoded = {"Mã?": [1], "Mã? 7,31": [1, 2], "Mã? 7,13": [1, 3]}
    seen = []

    def score(mode, question, answer, state, context):
        seen.append((question, answer))
        return torch.tensor([-1.0])

    engine = SimpleNamespace(encode=encoded.__getitem__, token_logprobs=score)
    result = Engine.score(engine, "window", "Mã? ", ["7,31", "7,13"])
    assert seen == [([1], [2]), ([1], [3])]
    assert [row["candidate"] for row in result] == ["7,31", "7,13"]
