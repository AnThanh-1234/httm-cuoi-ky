"""Kiểm tra lệnh Modal bằng hàm local, giả lập volume và các job từ xa."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("modal")
from roadmap import modal_app as app


MODELS = ["mamba2", "deltanet", "gated_deltanet"]


@pytest.fixture
def local_volume(monkeypatch, tmp_path):
    for name in ("DATA", "RUNS", "RES", "LOGS"):
        monkeypatch.setattr(app, name, str(tmp_path / name))
    monkeypatch.setattr(app, "vol", Mock())
    monkeypatch.setattr(app, "sh", Mock())
    return tmp_path


@pytest.mark.parametrize("selection", [MODELS, ["mamba2"]])
def test_detach_explicit_probe_and_train(monkeypatch, selection):
    context = SimpleNamespace(parent=SimpleNamespace(params={"detach": True}))
    monkeypatch.setattr("click.get_current_context", lambda **kwargs: context)
    monkeypatch.setattr(app, "app", Mock())
    monkeypatch.setattr(app, "probe", Mock())
    monkeypatch.setattr(app, "run_model_stage", Mock())
    app.main(stage="probe", models=",".join(selection), preset="tiny")
    app.probe.spawn.assert_called_once_with(selection, preset="tiny")
    app.main(stage="train", models="mamba2", preset="tiny", steps=3050)
    args = app.run_model_stage.spawn.call_args.args
    assert args[0:2] == ("train", ["mamba2"]) and args[3] == 199_884_800
    app.run_model_stage.remote.assert_not_called()


def test_probe_keeps_other_models(local_volume, monkeypatch):
    monkeypatch.setattr(app, "gettempdir", lambda: str(local_volume))
    with pytest.raises(RuntimeError, match="--models mamba2,deltanet,gated_deltanet"):
        app.run_model_stage.get_raw_f()("train", MODELS, 20., 65536, None, 100, "tiny")
    path = local_volume / "RES" / "tiny" / f"probe_{app.GPU}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"transformer": {"tok_per_s": 100}}))

    def bench(args, log):
        assert args[0].endswith("throughput_bench")
        assert args[args.index("--n_persist") + 1] == "0"
        batch = int(args[args.index("--tokens") + 1]) // 4096
        Path(args[-1]).write_text(json.dumps({"results": [{"tok_per_s": 1000 * batch, "status": "ok"}]}))

    app.sh.side_effect = bench
    rows = app.probe.get_raw_f()(MODELS, preset="tiny")
    assert list(rows) == MODELS
    assert all(r["micro_bsz"] == 16 for r in rows.values())
    saved = app.read_probe("tiny")
    assert saved == {"transformer": {"tok_per_s": 100}, **rows}
    app.sh.reset_mock()
    app.probe.get_raw_f()(["mamba2"], micro_list=(8,), preset="tiny")
    app.sh.assert_called_once()
    updated = app.read_probe("tiny")
    assert updated["mamba2"]["micro_bsz"] == 8
    assert all(updated[m] == saved[m] for m in ("deltanet", "gated_deltanet", "transformer"))
    with pytest.raises(RuntimeError, match="--models mal"):
        app.run_model_stage.get_raw_f()("train", ["mamba2", "mal"], 20., 65536, None, 100, "tiny")


def test_throughput_only_requested_models(local_volume):
    app.throughput.get_raw_f()(preset="tiny", models=MODELS)
    commands = [c.args[0] for c in app.sh.call_args_list]
    assert [args[args.index("--models") + 1] for args in commands] == MODELS
    assert all(args[args.index("--n_persist") + 1] == "0" for args in commands)


@pytest.mark.parametrize("name", MODELS)
def test_train_resume_and_table1(local_volume, name):
    out = local_volume / "RUNS" / "tiny" / "fineweb_100m" / name
    out.mkdir(parents=True)
    (out / "ckpt.pt").touch()
    (out / "log.json").write_text(json.dumps(dict(step=3050, steps=3050, done=True, log={})))
    app.train.get_raw_f()(name, 199_884_800, 90, preset="tiny")
    args = app.sh.call_args.args[0]
    assert args[args.index("--resume") + 1] == str(out / "ckpt.pt")
    assert args[args.index("--n_persist") + 1] == "0"
    app.sh.reset_mock()
    app.evaluate.get_raw_f()(name, preset="tiny", table1_only=True)
    app.sh.assert_called_once()
    args = app.sh.call_args.args[0]
    assert args[0] == "roadmap.paper_eval.lm_harness"
    assert args[args.index("--ckpt") + 1] == str(out / "ckpt_best.pt")
    assert args[-1].endswith(f"table1_{name}.json")
    app.sh.reset_mock()
    app.evaluate.get_raw_f()(name, preset="tiny")
    assert [c.args[0][0].split(".")[-1] for c in app.sh.call_args_list] == [
        "eval_ppl_length", "lm_harness", "ruler_sniah",
    ]
