"""FastAPI service for the retrieval verification app.

Real adapter loading is intentionally isolated behind Engine; MOCK mode is an
explicit deterministic UI/API simulator and must never be read as model output.
"""
from __future__ import annotations
import asyncio, csv, hashlib, io, json, os, random, time, uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MOCK = os.getenv("MOCK", "0").lower() in {"1", "true", "yes"}
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(ROOT / "models")))
app = FastAPI(title="Kiểm tra truy xuất memory test-time", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_methods=["*"], allow_headers=["*"])
SESSIONS: dict[str, dict[str, Any]] = {}
JOBS: dict[str, dict[str, Any]] = {}
GPU_LOCK = asyncio.Lock()
_ENGINE = None
PASSED_RETRIEVAL_GATE = False
KINDS = ["titans", "ttt_linear", "ttt_mlp"]
MODES = ["window", "full", "titans", "ttt_linear", "ttt_mlp"]
DISTANCES = (0, 1, 2, 4, 5)
FILLER_PARAGRAPHS = (
    "Mây trôi qua đồi và gió nhẹ thổi qua hàng cây ven đường.",
    "Trên bờ biển, sóng nhỏ đều đặn vỗ vào bãi cát.",
    "Con đường lát đá quanh co qua một khu vườn yên tĩnh.",
    "Lá rụng phủ trên lối đi và chim đậu trên cành cây.",
)

class SessionIn(BaseModel):
    doc_text: str
    distance: int = 0
    seed: int = 42
class IngestIn(BaseModel): kinds: list[str] = Field(default_factory=lambda: ["titans", "ttt_linear"]); trace: bool = True
class ScoreIn(BaseModel): prompt: str; candidates: list[str]; gold_index: int | None = None; modes: list[str] = Field(default_factory=lambda: MODES[:4]); mean: bool = True
class GenerateIn(BaseModel): prompt: str; modes: list[str] = MODES[:4]; max_new_tokens: int = 32
class BenchmarkIn(BaseModel): items: list[dict] = Field(default_factory=list); distances: list[int] = Field(default_factory=lambda: [0,1,2,4,5]); modes: list[str] = MODES[:4]; seeds: list[int] = Field(default_factory=lambda: [1,2])

def tokens(text: str) -> list[str]: return text.split()

def context_ids(encode, text, distance, seed, segment_length):
    ids = encode(text)
    if not distance:
        return ids
    rng = random.Random(seed)
    paragraphs = [encode("\n" + text) for text in FILLER_PARAGRAPHS]
    filler = []
    target = distance * segment_length
    while len(filler) < target:
        filler.extend(rng.choice(paragraphs))
    return ids + filler[:target]

def session_context(session, loaded):
    if "input_ids" not in session:
        engine = loaded["engine"]
        session["input_ids"] = context_ids(
            engine.encode, session["doc_text"], session["distance"], session["seed"], engine.seg_len,
        )
    return session["input_ids"]

def checkpoint_names():
    """Prefer the newest adapter generation on disk: v3 (S-NIAH, notebook B) > v2 > v1."""
    names = {}
    for kind in KINDS:
        names[kind] = next((f"{kind}_{tag}.pt" for tag in ("v3", "v2") if (MODELS_DIR / f"{kind}_{tag}.pt").is_file()),
                           f"{kind}_vi_memory.pt")
    if override := os.getenv("TITANS_CHECKPOINT"):
        names["titans"] = override
    return names

def get_engine():
    global _ENGINE
    if _ENGINE is not None: return _ENGINE
    if MOCK: return None
    try:
        import sys, torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        sys.path.insert(0, str(ROOT / "reference"))
        from memlm import Engine
        from memlm_v3 import load_any
        device=os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        name=os.getenv("BACKBONE", "Qwen/Qwen2.5-0.5B")
        tok=AutoTokenizer.from_pretrained(name, local_files_only=os.getenv("OFFLINE", "0")=="1")
        lm=AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32, local_files_only=os.getenv("OFFLINE", "0")=="1").to(device).eval()
        adapters={}
        ckpt_names = checkpoint_names()
        if os.getenv("TITANS_CHECKPOINT") and not (MODELS_DIR / ckpt_names["titans"]).is_file():
            raise FileNotFoundError(ckpt_names["titans"])
        for kind,file in ckpt_names.items():
            p=MODELS_DIR/file
            if p.exists(): adapters[kind]=load_any(lm,str(p),device)[0]
        _ENGINE={"engine":Engine(lm,lambda t:tok.encode(t,add_special_tokens=False),lambda ids:tok.decode(ids),adapters,device),"tokenizer":tok,"torch":torch,"device":device,"name":name,"checkpoints":{kind:ckpt_names[kind] for kind in adapters}}
        return _ENGINE
    except Exception as e:
        raise HTTPException(503,f"Không khởi tạo được Qwen/checkpoint: {type(e).__name__}: {e}") from e
def _mock_rows(sid: str, prompt: str, candidates: list[str], mode: str, mean: bool) -> list[dict]:
    # Stable random scores keep the mock repeatable without implying model quality.
    rows=[]
    for idx,c in enumerate(candidates):
        digest=hashlib.sha256(f"{sid}|{prompt}|{c}|{mode}".encode()).digest()
        score=-0.25-(int.from_bytes(digest[:4],"big")/0xffffffff)*8
        n=max(1,len(tokens(c)))
        rows.append({"candidate":c,"logp":score*n,"logp_mean":score,"n_tokens":n})
    rows.sort(key=lambda r: -(r["logp_mean"] if mean else r["logp"]))
    for i,row in enumerate(rows): row["rank"]=i+1
    return rows

@app.get("/api/health")
def health():
    ckpts=[p.name for p in MODELS_DIR.glob("*.pt")] if MODELS_DIR.exists() else []
    checksum=_ENGINE["engine"].checksum() if _ENGINE else None
    return {"device":_ENGINE["device"] if _ENGINE else os.getenv("DEVICE","cpu"),"backbone":_ENGINE["name"] if _ENGINE else os.getenv("BACKBONE","Qwen/Qwen2.5-0.5B"),"checksum":checksum,"checkpoints":ckpts,"mock":MOCK}

@app.get("/api/models")
def models():
    names = _ENGINE["checkpoints"] if _ENGINE else checkpoint_names()
    mode_rows = []
    for mode in MODES:
        if mode in {"window", "full"}:
            available, label = True, "backbone"
        else:
            name = names.get(mode)
            available = MOCK or bool(name and (_ENGINE or (MODELS_DIR / name).is_file()))
            label = "MOCK" if MOCK else (name if available else "không có checkpoint")
        mode_rows.append({"id": mode, "available": available, "label": label, "cfg": None})
    return {"modes": mode_rows, "passed_retrieval_gate": PASSED_RETRIEVAL_GATE, "mock": MOCK}

@app.post("/api/sessions")
def create_session(body: SessionIn):
    if not body.doc_text.strip(): raise HTTPException(422,"Tài liệu không được để trống.")
    if body.distance not in DISTANCES: raise HTTPException(422,"Khoảng cách hợp lệ: 0, 1, 2, 4, 5.")
    sid=str(uuid.uuid4()); SESSIONS[sid]={"id":sid,"created":time.time(),"doc_text":body.doc_text,"doc_tokens":tokens(body.doc_text),"distance":body.distance,"seed":body.seed,"states":{},"trace":[]}
    return {"id":sid,"n_tokens":len(SESSIONS[sid]["doc_tokens"])}

@app.post("/api/sessions/{sid}/ingest")
async def ingest(sid: str, body: IngestIn):
    s=SESSIONS.get(sid)
    if not s: raise HTTPException(404,"Không tìm thấy phiên.")
    if any(k not in KINDS for k in body.kinds): raise HTTPException(422,"Mode ingest không hợp lệ.")
    async def events():
        total=max(1,(len(s['doc_tokens'])+255)//256 + s["distance"])
        async with GPU_LOCK:
            if not MOCK:
                loaded=get_engine(); eng=loaded['engine']; ids=session_context(s, loaded)
                total=max(1,(len(ids)+eng.seg_len-1)//eng.seg_len)
                for kind in body.kinds:
                    if kind not in eng.adapters: raise HTTPException(409,f"Thiếu checkpoint cho {kind} trong {MODELS_DIR}.")
                    state=None
                    for i in range(total):
                        state=eng.ingest(kind,loaded['torch'].as_tensor(ids[i*eng.seg_len:(i+1)*eng.seg_len],dtype=loaded['torch'].long),state,trace=body.trace)
                        yield f"data: {json.dumps({'progress':(i+1)/total,'segment':i+1,'total':total,'mode':kind},ensure_ascii=False)}\n\n"
                    s['states'][kind]=state
                    s['trace']=state.trace
                    s.setdefault('traces',{})[kind]=state.trace
            else:
                for i in range(total):
                    await asyncio.sleep(0)
                    yield f"data: {json.dumps({'progress':(i+1)/total,'segment':i+1,'total':total},ensure_ascii=False)}\n\n"
                    for kind in body.kinds: s['states'][kind]={"n_tokens":len(s['doc_tokens']),"seed":1234}
                s['trace']=[]
            yield f"data: {json.dumps({'done':True,'kinds':body.kinds,'mock':MOCK},ensure_ascii=False)}\n\n"
    return StreamingResponse(events(),media_type="text/event-stream")

@app.post("/api/sessions/{sid}/score")
async def score(sid: str, body: ScoreIn):
    s=SESSIONS.get(sid)
    if not s: raise HTTPException(404,"Không tìm thấy phiên.")
    if not 2 <= len(body.candidates) <= 6: raise HTTPException(422,"Cần từ 2 đến 6 đáp án ứng viên.")
    if any(not c.strip() for c in body.candidates): raise HTTPException(422,"Đáp án ứng viên không được để trống.")
    if body.gold_index is not None and not 0 <= body.gold_index < len(body.candidates): raise HTTPException(422,"Đáp án đúng không hợp lệ.")
    if any(m not in MODES for m in body.modes): raise HTTPException(422,"Mode không hợp lệ.")
    loaded=get_engine() if not MOCK else None
    if MOCK:
        qlen=len(tokens(body.prompt))+max(map(lambda c:len(tokens(c)),body.candidates))
        if qlen>256: raise HTTPException(422,f"Truy vấn vượt 256 token (prompt: {len(tokens(body.prompt))}).")
    else:
        eng=loaded["engine"]; prompt=body.prompt.rstrip()
        prompt_ids=eng.encode(prompt)
        pairs=[eng.encode(prompt+" "+candidate.lstrip()) for candidate in body.candidates]
        if any(ids[:len(prompt_ids)] != prompt_ids or len(ids) <= len(prompt_ids) for ids in pairs):
            raise HTTPException(422,"Không xác định được ranh giới token giữa câu hỏi và đáp án.")
        qlen=max(map(len,pairs))
        if qlen>loaded['engine'].seg_len: raise HTTPException(422,f"Truy vấn vượt {loaded['engine'].seg_len} token (tổng prompt và đáp án dài nhất: {qlen}).")
    result={}
    async with GPU_LOCK:
        context=session_context(s, loaded) if loaded else None
        for mode in body.modes:
            if mode not in {"window","full"} and mode not in s["states"] and not MOCK:
                raise HTTPException(409,f"Hãy ingest tài liệu cho mode {mode} trước.")
            started=time.perf_counter()
            if MOCK:
                ranking=_mock_rows(sid,body.prompt,body.candidates,mode,body.mean)
            else:
                ranking=loaded['engine'].score(mode,body.prompt,body.candidates,s['states'].get(mode),context_ids=context,mean=body.mean)
            result[mode]={"ranking":ranking,"gold_rank":next((r['rank'] for i,r in enumerate(ranking) if r['candidate']==body.candidates[body.gold_index]),None) if body.gold_index is not None else None,"top1_correct":bool(body.gold_index is not None and ranking[0]['candidate']==body.candidates[body.gold_index]),"latency_ms":(time.perf_counter()-started)*1000,"mock":MOCK}
    return {"session_id":sid,"results":result,"gold_index":body.gold_index,"mean_ranked":body.mean,"mock":MOCK,
            "distance":s["distance"],"seed":s["seed"],"checkpoints":loaded["checkpoints"] if loaded else {},
            "context_tokens":len(context) if context is not None else None,
            "full_context_truncated":bool(loaded and len(context) > loaded["engine"].seg_len * 8)}

@app.post("/api/sessions/{sid}/generate")
async def generate(sid: str, body: GenerateIn):
    s=SESSIONS.get(sid)
    if not s: raise HTTPException(404,"Không tìm thấy phiên.")
    if any(m not in MODES for m in body.modes): raise HTTPException(422,"Mode không hợp lệ.")
    if not 1 <= body.max_new_tokens <= 64: raise HTTPException(422,"max_new_tokens phải trong khoảng 1–64.")
    warning="Sinh tự do chỉ để minh họa, KHÔNG dùng để chấm."
    if MOCK:
        return {"warning":warning,"mock":True,"results":{m:"(mô phỏng)" for m in body.modes}}
    loaded=get_engine(); eng=loaded["engine"]
    import sys; sys.path.insert(0, str(ROOT / "reference"))
    from memlm_v3 import greedy
    results={}
    async with GPU_LOCK:
        context=session_context(s, loaded)
        for mode in body.modes:
            if mode not in {"window","full"} and mode not in s["states"]:
                raise HTTPException(409,f"Hãy ingest tài liệu cho mode {mode} trước.")
            results[mode]=greedy(eng,mode,body.prompt,s["states"].get(mode),context,body.max_new_tokens)
    return {"warning":warning,"mock":False,"results":results}

@app.get("/api/sessions/{sid}/diagnostics")
def diagnostics(sid: str):
    if sid not in SESSIONS: raise HTTPException(404,"Không tìm thấy phiên.")
    return {"trace":SESSIONS[sid]["trace"],"traces":SESSIONS[sid].get("traces",{}),"mock":MOCK}

def _ci_mean(values: list[float], seed: int) -> list[float]:
    if not values: return [0.0,0.0]
    rng=random.Random(seed); means=[]
    for _ in range(1000): means.append(sum(rng.choices(values,k=len(values)))/len(values))
    means.sort(); return [means[24],means[974]]

async def _run_benchmark(jid: str, body: BenchmarkIn):
    global PASSED_RETRIEVAL_GATE
    job=JOBS[jid]; observations=[]
    try:
        loaded=get_engine() if not MOCK else None
        async with GPU_LOCK:
            for item_i,item in enumerate(body.items):
                doc=str(item.get("doc", "")); prompt=str(item.get("prompt", "")); candidates=item.get("candidates",[]); gold=item.get("gold")
                if not doc.strip() or not prompt or len(candidates)<2 or gold not in candidates: raise ValueError("Mỗi benchmark item cần doc, prompt, candidates và gold.")
                for distance in body.distances:
                    for seed in body.seeds:
                        states={}
                        if not MOCK:
                            eng=loaded['engine']; ids=context_ids(eng.encode,doc,distance,seed,eng.seg_len)
                            for mode in body.modes:
                                if mode in eng.adapters: states[mode]=eng.ingest(mode,loaded['torch'].as_tensor(ids,dtype=loaded['torch'].long),trace=False)
                        sid=f"bench-{jid}-{item_i}-{distance}-{seed}"
                        for mode in body.modes:
                            if MOCK: rank=_mock_rows(sid,prompt,candidates,mode,True)
                            else: rank=eng.score(mode,prompt,candidates,states.get(mode),context_ids=ids,mean=True)
                            gr=next(r['rank'] for r in rank if r['candidate']==gold)
                            observations.append({"item":item_i,"distance":distance,"seed":seed,"mode":mode,"gold_rank":gr,"top1":float(gr==1),"mrr":1/gr,"logp":next(r['logp'] for r in rank if r['candidate']==gold)})
            grouped=[]
            for distance in body.distances:
                for mode in body.modes:
                    subset=[r for r in observations if r['distance']==distance and r['mode']==mode]
                    if not subset: continue
                    accuracy=[r['top1'] for r in subset]; mrr=[r['mrr'] for r in subset]; lp=[r['logp'] for r in subset]
                    grouped.append({"mode":mode,"distance":distance,"n":len(subset),"top1_accuracy":sum(accuracy)/len(accuracy),"top1_ci95":_ci_mean(accuracy,101+distance),"mrr":sum(mrr)/len(mrr),"mrr_ci95":_ci_mean(mrr,203+distance),"mean_gold_logp":sum(lp)/len(lp),"logp_ci95":_ci_mean(lp,307+distance)})
            # Gate is backend-computed only from an explicitly designated held-out v2 evaluation.
            if not MOCK and body.items[0].get("gate_evaluation") and any("v2" in p.name for p in MODELS_DIR.glob("*.pt")) and len(body.seeds)>=2 and "window" in body.modes:
                passed=True
                for mode in ("titans","ttt_linear"):
                    if mode not in body.modes: passed=False; break
                    diffs=[]
                    for d in body.distances:
                        if d<2: continue
                        for idx in range(len(body.items)):
                            for seed in body.seeds:
                                m=next((o['top1'] for o in observations if o['item']==idx and o['distance']==d and o['seed']==seed and o['mode']==mode),None)
                                w=next((o['top1'] for o in observations if o['item']==idx and o['distance']==d and o['seed']==seed and o['mode']=='window'),None)
                                if m is not None and w is not None: diffs.append(m-w)
                    if not diffs or _ci_mean(diffs,900+len(diffs))[0] <= 0: passed=False
                PASSED_RETRIEVAL_GATE=passed
            job.update({"status":"completed","results":grouped,"observations":observations,"mock":MOCK,"created":job['created']})
    except Exception as e: job.update({"status":"failed","error":str(e),"mock":MOCK})

@app.post("/api/benchmark")
async def benchmark(body: BenchmarkIn):
    if not body.items: raise HTTPException(422,"Hãy cung cấp ít nhất một mục benchmark.")
    if any(d not in DISTANCES for d in body.distances): raise HTTPException(422,"Khoảng cách hợp lệ: 0, 1, 2, 4, 5.")
    jid=str(uuid.uuid4()); JOBS[jid]={"job_id":jid,"status":"running","mock":MOCK,"results":[],"created":time.time()}
    asyncio.create_task(_run_benchmark(jid,body))
    return {"job_id":jid,"status":"running","mock":MOCK}
@app.get("/api/benchmark/{job}")
def get_benchmark(job: str, format: str="json"):
    j=JOBS.get(job)
    if not j: raise HTTPException(404,"Không tìm thấy benchmark.")
    if format=="csv":
        out=io.StringIO(); fields=["mode","distance","n","top1_accuracy","top1_ci95","mrr","mrr_ci95","mean_gold_logp","logp_ci95"]; w=csv.DictWriter(out,fieldnames=fields); w.writeheader(); w.writerows(j.get("results",[]))
        return StreamingResponse(iter([out.getvalue()]),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=benchmark.csv"})
    return j
@app.get("/api/reference/kaggle")
def kaggle():
    results = json.loads((ROOT/"docs"/"kaggle_results.json").read_text(encoding="utf-8"))
    v2_path = ROOT / "docs" / "eval_v2.json"
    if v2_path.exists():
        results["titans_v2_factmix"] = json.loads(v2_path.read_text(encoding="utf-8"))
    return results

def _read_json(name: str):
    p = ROOT / "docs" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

@app.get("/api/reference/sniah")
def sniah():
    """Kết quả Bước A (cơ chế, không Qwen), A2, bài dung lượng công bằng (capacity), ba kịch bản Titans nên thắng (scenarios) và Bước B (adapter v3 trên Qwen). Thiếu file → null."""
    return {"mechanism": _read_json("sniah_results.json"), "mechanism_trace": _read_json("mech_trace.json"),
            "mechanism_a2": _read_json("sniah_a2_results.json"), "capacity": _read_json("capacity_fair.json"),
            "scenarios": _read_json("scenarios_fair.json"),
            "qwen": {k: _read_json(f"eval_{k}_v3.json") for k in ("titans", "ttt_linear")}}

STATIC=ROOT/"backend"/"static"
if STATIC.exists():
    from fastapi.staticfiles import StaticFiles
    app.mount("/assets",StaticFiles(directory=STATIC/"assets"),name="assets")
    @app.get("/{path:path}")
    def frontend(path: str):
        target=STATIC/path
        return FileResponse(target if target.is_file() else STATIC/"index.html")

