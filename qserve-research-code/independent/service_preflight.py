"""Exercise the traffic loop on a deterministic scheduler stand-in with real open-loop arrivals."""
import gzip
import importlib.util
import json
import sys
import tempfile
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS

ROOT=Path(sys.argv[1]).resolve() if len(sys.argv)==2 else Path(__file__).resolve().parents[1]/"study03"
sys.path.insert(0,str(ROOT/"service"))
sys.modules.setdefault("torch",NS())
sys.modules["omniserve"]=NS(SamplingParams=lambda **kwargs:NS(**kwargs))
spec=importlib.util.spec_from_file_location("service_driver",ROOT/"service/replay.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class Timer:
    def __init__(self):self.ns=0
    def monotonic_ns(self):self.ns+=100;return self.ns
    def sleep(self,t):self.ns+=int(t*1e9)
    def advance(self,ms):self.ns+=ms*1_000_000

class Engine:
    def __init__(self,timer):
        self.t=timer;self.tokenizer=NS(encode=lambda *a,**kw:[1,2,3]);self.all={}
        self.scheduler=NS(waiting=deque(),running=deque(),swapped=deque(),scheduler_config=NS(max_num_seqs=64))
        self.scheduler.block_manager=NS(get_retrieval_num_free_gpu_blocks=lambda:12000-sum(len(g.pages) for g in self.all.values() if g.started))
    def add_request(self,rid,p,params,prompt_token_ids,arrival_time):
        n=len(prompt_token_ids);g=NS(request_id=rid,created=arrival_time,n=n,ids=[],started=False)
        pages=(n+63)//64;g.pages=list(range(100*len(self.all),100*len(self.all)+pages))
        g.get_seqs=lambda:[NS(get_prompt_len=lambda:n,get_last_token_id=lambda:g.ids[-1])]
        self.all[rid]=g;self.scheduler.waiting.append(g);return True
    def has_unfinished_requests(self):return bool(self.scheduler.running or self.scheduler.waiting)
    def step(self):
        s=self.scheduler;pre=bool(s.waiting)
        if pre:
            groups=list(s.waiting);s.waiting.clear();s.running.extend(groups)
            for g in groups:g.started=True
        else:groups=list(s.running)
        self.t.advance(11 if not pre else max(10, max(g.n for g in groups)//16))
        for g in groups:g.ids.append(len(g.ids)+10)
        self.scheduler_outputs=NS(prompt_run=pre,ignored_seq_groups=[],scheduled_seq_groups=groups)
    def abort_request(self,rid):
        g=self.all.pop(rid)
        if g in self.scheduler.running:self.scheduler.running.remove(g)

class Partial:
    def __init__(self,e,wanted):
        self.e=e;g=e.scheduler.waiting.popleft();assert wanted==g.request_id
        self.group=g;g.started=True;self.pages=g.pages;self.layer=0;self.scratch_bytes=1000;self.hidden_bytes=100
    def advance(self,n):
        a=self.layer;self.layer+=n;self.e.t.advance(35)
        if self.layer==32:
            self.e.scheduler.running.append(self.group);self.group.ids.append(10)
            return (a,self.layer),10
        return (a,self.layer),None

plan=json.loads((ROOT/"service/calendar.json").read_text())
trace=json.loads((ROOT/"service/traces/smoke.json").read_text())
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp);m.LayerPrompt=Partial
    for c in plan["smoke"]:
        timer=Timer();m.time=timer
        m.run(Engine(timer),trace,c,{},d)
        with gzip.open(d/(c["id"]+".json.gz"),"rt") as f:v=json.load(f)
        assert list(map(lambda r:len(r["tokens"]),v["offers"]))==[30,8,4]
        cuts=[s for s in v["steps"] if s["kind"]=="partial"]
        inter=[s for s in v["steps"] if s["action"]=="decode" and s["held"]]
        assert len(cuts)==(3 if c["arm"] in ("consecutive","interleaved") else 0)
        assert len(inter)==(3 if c["arm"]=="interleaved" else 0)
        if cuts:
            spans=[s for s in v["steps"] if s["span"]]
            assert spans[0]["start"]<trace[2]["arrival_ms"]*1e6<spans[-1]["end"]
            assert any(s["head"]=="Q" for s in spans[1:])
print("Four open-loop schedules passed, including arrival during a suspended prompt.")
