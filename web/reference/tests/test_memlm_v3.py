"""Adapter v3: nạp/lưu checkpoint, trần quên, bất biến truy vấn, sinh tham lam. Backbone Qwen2 ngẫu nhiên nhỏ, không cần mạng."""
import os, sys
import pytest, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("titans_pytorch")
from transformers import Qwen2Config, Qwen2ForCausalLM
from memlm import Engine, MemAdapter, AdapterCfg
from memlm_v3 import AdapterCfgV3, MemAdapterV3, load_any, greedy, exact_match, is_v3

enc = lambda t: [b % 500 for b in t.encode("utf-8")]
dec = lambda ids: "".join(chr(32 + (int(i) % 90)) for i in ids)
DOC = "Con so dac biet cua tram Quaxen la: 4829173. " + "Co xanh. Troi xanh. " * 20


def tiny_lm():
    torch.manual_seed(1234)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)).eval()


def cfg(kind):
    return AdapterCfgV3(kind=kind, seg_len=64, mem_chunk=8, mem_heads=2, mem_dim_head=16, titans_inner_lr_cap=0.1,
                        titans_kwargs=dict(init_decay_bias=-2.0, qk_rmsnorm=True, max_grad_norm=1.0) if kind == "titans" else {},
                        decay_cap=0.002)


@pytest.fixture(scope="module", params=["titans", "ttt_linear"])
def setup(request, tmp_path_factory):
    kind = request.param
    lm = tiny_lm()
    torch.manual_seed(0)
    a = MemAdapterV3(lm, cfg(kind))
    torch.nn.init.normal_(a.out.weight, std=0.2)
    torch.nn.init.normal_(a.gate_proj.weight, std=0.2)
    path = tmp_path_factory.mktemp("ck") / f"{kind}_v3.pt"
    torch.save(a.blob(), path)
    lm2 = tiny_lm()
    b, c = load_any(lm2, str(path))
    return kind, Engine(lm, enc, dec, {kind: a}), Engine(lm2, enc, dec, {kind: b}), c


def test_checkpoint_roundtrip_gives_identical_scores(setup):
    kind, e1, e2, c = setup
    assert isinstance(c, AdapterCfgV3) and c.decay_cap == 0.002
    s1, s2 = e1.ingest(kind, DOC), e2.ingest(kind, DOC)
    r1 = e1.score(kind, "Con so dac biet cua tram Quaxen la:", ["4829173", "1111111"], s1)
    r2 = e2.score(kind, "Con so dac biet cua tram Quaxen la:", ["4829173", "1111111"], s2)
    assert [x["logp"] for x in r1] == pytest.approx([x["logp"] for x in r2], abs=1e-5)


def test_query_is_pure_and_repeatable(setup):
    kind, e1, _, _ = setup
    st = e1.ingest(kind, DOC)
    a = e1.score(kind, "tram Quaxen la:", ["4829173", "1111111"], st)
    b = e1.score(kind, "tram Quaxen la:", ["4829173", "1111111"], st)
    assert [x["logp"] for x in a] == [x["logp"] for x in b]
    g1, g2 = greedy(e1, kind, "tram Quaxen la:", st, max_new_tokens=5), greedy(e1, kind, "tram Quaxen la:", st, max_new_tokens=5)
    assert g1 == g2 and isinstance(g1, str)
    assert e1.backbone_unchanged()


def test_ingest_in_two_halves_equals_one_shot(setup):
    kind, e1, _, _ = setup
    ids = torch.tensor(enc(DOC))
    cut = (len(ids) // 2 // e1.seg_len) * e1.seg_len or e1.seg_len
    one = e1.ingest(kind, ids)
    two = e1.ingest(kind, ids[cut:], e1.ingest(kind, ids[:cut]))
    a = e1.score(kind, "tram Quaxen la:", ["4829173"], one)
    b = e1.score(kind, "tram Quaxen la:", ["4829173"], two)
    assert a[0]["logp"] == pytest.approx(b[0]["logp"], abs=1e-5)


def test_decay_cap_bounds_forgetting():
    lm = tiny_lm()
    a = MemAdapterV3(lm, cfg("titans"))
    seen = []
    a.mem.to_decay_factor.register_forward_hook(lambda m, i, o: seen.append(o.sigmoid()))
    with torch.no_grad():
        torch.nn.init.normal_(a.mem.to_decay_factor[0].weight, std=5.0)   # đẩy α tự do lên gần 1
        a.mem(torch.randn(1, 32, 64))
    assert seen and float(torch.cat([s.flatten() for s in seen]).max()) <= 0.002 + 1e-6


def test_load_any_still_reads_v1_checkpoints(tmp_path):
    lm = tiny_lm()
    v1 = MemAdapter(lm, AdapterCfg(kind="ttt_linear", seg_len=64, mem_chunk=8, mem_heads=2, mem_dim_head=16))
    blob = {"mem": v1.mem.state_dict(), "out": v1.out.state_dict(), "gate": v1.gate.data, "cfg": dict(v1.cfg.__dict__)}
    assert not is_v3(blob)
    torch.save(blob, tmp_path / "ttt_linear_vi_memory.pt")
    a, c = load_any(tiny_lm(), str(tmp_path / "ttt_linear_vi_memory.pt"))
    assert type(a) is MemAdapter and type(c) is AdapterCfg


@pytest.mark.parametrize("gen,gold,ok", [(" 4829173.", "4829173", True), (" 4829173\n", "4829173", True),
                                          (" 482917", "4829173", False), (" a3f97c2e là", "a3f97c2e", True), ("", "1", False)])
def test_exact_match(gen, gold, ok):
    assert exact_match(gen, gold) is ok
