"""Registered dense KV4 layer checkpoints. Native whole controls share the same clock."""
import argparse
import gzip
import hashlib
import json
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from replay import setup, digest
from continue_prompt import LayerPrompt


def state(engine):
    s=engine.scheduler
    return dict(wait=[g.request_id for g in s.waiting],run=[g.request_id for g in s.running],
                swap=[g.request_id for g in s.swapped],free=s.block_manager.get_retrieval_num_free_gpu_blocks())


def pages_of(engine, group):
    return list(engine.scheduler.block_manager.get_retrieval_block_table(group.get_seqs()[0]))


def cache_digest(engine, pages, capacity):
    h=hashlib.sha256()
    for layer in engine.driver_worker.cache_engine.layer_cache_engines:
        for pool in layer:
            for t in pool.gpu_cache:
                if t.size(0)==capacity:
                    h.update(t[pages].contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def measure(e, case, out, receipt):
    import torch
    from omniserve import SamplingParams
    cap=receipt["pages"]; empty=dict(wait=[],run=[],swap=[],free=cap)
    assert state(e)==empty and not e.has_unfinished_requests()
    phrase=e.tokenizer.encode(" A conversation about mathematics and computing.",add_special_tokens=False)
    n=case["n"];limits={"I":4+case["residual"],"N":8}
    prompts={r:(phrase*((size+len(phrase)-1)//len(phrase)))[:size] for r,size in [("I",128),("N",n)]}
    if case["fixture"]=="varied":
        prompts["N"]=random.Random(291).sample(range(500,60000),n)
    params=SamplingParams(temperature=0,max_tokens=512,ignore_eos=True,stop_token_ids=[])
    seen={"I":[],"N":[]};arrived={"I":0};steps=[];logits=[];saved=[]
    diag=case["phase"]=="numerics"
    def capture(module,args,result):
        saved[:] = [result.detach()]
    hook=e.driver_worker.model_runner.model.lm_head.register_forward_hook(capture) if diag else None
    clock=time.monotonic_ns
    torch.cuda.reset_peak_memory_stats()
    base_alloc=torch.cuda.memory_allocated()
    origin=clock()
    def submit(r):
        assert e.add_request(r,None,params,prompt_token_ids=prompts[r],arrival_time=(origin+arrived[r])/1e9)
    started_epoch=time.time_ns()
    submit("I")
    layer=None;intervene=False;held=None;retained={};valid=False
    try:
        while e.has_unfinished_requests() or layer:
            before=state(e);start=clock()-origin
            assert start<90_000_000_000
            span=None;owners={};emitted={};source=None;digest_pair=None
            waiting=before["wait"]==["N"]
            ready=waiting and (not before["run"] or len(seen["I"])-4>=case["k"])
            if case["mode"]!="whole" and (ready or (layer and not intervene)):
                if not layer:
                    layer=LayerPrompt(e)
                    retained=dict(activation_storage=layer.scratch_bytes,hidden_storage=layer.hidden_bytes)
                owners["N"]=layer.pages
                for g in e.scheduler.running:
                    owners[g.request_id]=pages_of(e,g)
                    assert set(owners["N"]).isdisjoint(owners[g.request_id])
                assert len(owners["N"])==(n+63)//64
                span,token=layer.advance(32 if case["mode"]=="one" else 8)
                end=clock()-origin
                if token is None:
                    kind="partial"
                    assert state(e)["wait"]==[] and "N" not in state(e)["run"]
                    intervene=case["mode"]=="interleaved" and bool(before["run"])
                    if diag and intervene:held=cache_digest(e,layer.pages,cap)
                else:
                    kind="prefill_end";emitted={"N":token};source=0;layer=None
            else:
                hide=waiting and not ready
                original=e.scheduler.waiting
                if hide:e.scheduler.waiting=deque()
                try:
                    e.step();end=clock()-origin
                finally:
                    if hide:
                        assert not e.scheduler.waiting
                        e.scheduler.waiting=original
                batch=e.scheduler_outputs
                assert not batch.ignored_seq_groups
                kind="prefill" if batch.prompt_run else "decode"
                order=[g.request_id for g in batch.scheduled_seq_groups]
                assert order and set(order)==set(before["wait"] if batch.prompt_run else before["run"])
                emitted={g.request_id:g.get_seqs()[0].get_last_token_id() for g in batch.scheduled_seq_groups}
                if "N" in order:source=order.index("N")
                if intervene:
                    assert kind=="decode" and order==["I"] and layer is not None
                    if diag:
                        after=cache_digest(e,layer.pages,cap)
                        assert held==after
                        digest_pair=[held,after]
                    intervene=False
            if diag and source is not None and len(seen["N"])<4:
                z=saved[0][source].contiguous().cpu()
                assert z.ndim==1 and z.numel()==128256 and bool(torch.isfinite(z).all())
                logits.append(hashlib.sha256(z.numpy().tobytes()).hexdigest())
            saved.clear()
            for rid,tok in emitted.items():
                seen[rid].append([end,int(tok)])
                if len(seen[rid])==limits[rid]:e.abort_request(rid)
            if "N" not in arrived and len(seen["I"])==4:
                arrived["N"]=end;submit("N")
            after=state(e)
            assert not after["swap"] and after["free"]>0
            steps.append(dict(start=start,end=end,before=before,after=after,kind=kind,span=span,emitted=emitted,
                              owners=owners,unchanged_suspended_cache=digest_pair))
        assert state(e)==empty and all(len(seen[r])==limits[r] for r in seen)
        assert not diag or len(logits)==4
        valid=True
    finally:
        if hook:hook.remove()
        data=dict(case=case,receipt=receipt,started_epoch_ns=started_epoch,ended_epoch_ns=time.time_ns(),valid=valid,
            input_sha={r:hashlib.sha256(json.dumps(t).encode()).hexdigest() for r,t in prompts.items()},
            arrivals=arrived,events=seen,steps=steps,initial=empty,final=state(e),next_logit_digests=logits,
            retained=retained,peak_extra_torch_allocated=torch.cuda.max_memory_allocated()-base_alloc)
        with gzip.open(out/(case["id"]+".json.gz"),"xt") as f:json.dump(data,f,separators=(",",":"))
    return data


def main(model):
    import torch
    from analyze import gate, margins
    reg=ROOT/"layers/plan.json";plan=json.loads(reg.read_text())
    assert all(digest(ROOT/n)==h for n,h in plan["sources"].items())
    out=ROOT/"layer-raw";out.mkdir(exist_ok=True)
    e,meta=setup(model,"kv4",plan["pages"])
    rec=dict(**meta,pages=plan["pages"],source_hashes=plan["sources"],plan_sha=digest(reg),
             job=os.environ["SLURM_JOB_ID"],node=os.uname().nodename)
    stages=["warm","numerics","pilot","placements"]
    with torch.inference_mode():
        for stage in stages:
            runs=[]
            for c in plan[stage]:
                runs.append(measure(e,c,out,rec))
            if stage=="numerics":
                summary=gate(runs)
                (out/"numerical-gate.json").write_text(json.dumps(summary,indent=2)+"\n")
                if not summary["passed"]:
                    print("numerical gate failed; performance stages withheld",flush=True)
                    return
            if stage=="pilot":
                ok=all(min(margins(d))>=0 for d in runs if d["case"]["mode"]=="interleaved")
                (out/"pilot-gate.json").write_text(json.dumps(dict(interleaved_all_qualified=ok))+"\n")
                if not ok:
                    print("pilot did not consistently jointly qualify; placement replication withheld",flush=True)
                    return
            print("completed",stage,len(runs),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
