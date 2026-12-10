"""Open-loop replay with observed host returns, private lifetimes and one suspended prompt."""
import gzip
import hashlib
import json
import os
import sys
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import replay as base
sys.path.insert(0,str(ROOT/"writer"))
from probe import variants
from service_prompt import LayerPrompt


@contextmanager
def show_waiting(scheduler, count):
    original=scheduler.waiting
    visible=list(original)[:count];tail=list(original)[count:]
    scheduler.waiting=deque(visible)
    try:
        yield
    finally:
        scheduler.waiting.extend(tail)


def next_action(arm, suspended, owed, running, head_length, room):
    if arm=="native":
        return "native"
    if owed and running:
        return "decode"
    if suspended:
        return "resume"
    if head_length is not None and room and running and head_length>=1536 and arm in ("consecutive","interleaved"):
        return "begin"
    return "head"


def run(engine, trace, case, receipt, dest):
    from omniserve import SamplingParams
    clock=time.monotonic_ns
    phrase=engine.tokenizer.encode(" A conversation about mathematics and computing.",add_special_tokens=False)
    offers={r["id"]:dict(r,tokens=[],status="pending") for r in trace}
    tokens={r["id"]:(phrase*((r["prompt_tokens"]+len(phrase)-1)//len(phrase)))[:r["prompt_tokens"]]
            for r in trace if r["eligible"]}
    params=SamplingParams(temperature=0,ignore_eos=True,max_tokens=8192,stop_token_ids=[])
    sched=engine.scheduler;free=sched.block_manager.get_retrieval_num_free_gpu_blocks
    assert free()==12000 and not engine.has_unfinished_requests()
    pending=deque(trace);suspended=None;owed=False;steps=[];origin=clock()
    while pending or suspended or engine.has_unfinished_requests():
        now=clock()-origin
        assert now < (300_000+trace[-1]["arrival_ms"])*1e6
        while pending and pending[0]["arrival_ms"]*1_000_000<=now:
            r=pending.popleft();rid=r["id"]
            if not r["eligible"]:
                offers[rid]["status"]="rejected"
                continue
            assert engine.add_request(rid,None,params,prompt_token_ids=tokens[rid],arrival_time=origin/1e9+r["arrival_ms"]/1000)
            offers[rid]["status"]="accepted"
        if not suspended and not engine.has_unfinished_requests():
            if pending:time.sleep(max(0,(pending[0]["arrival_ms"]*1e6-(clock()-origin))/1e9))
            continue
        begin=clock()-origin
        incumbents=[g.request_id for g in sched.running]
        head=sched.waiting[0] if sched.waiting else None
        n=head.get_seqs()[0].get_prompt_len() if head else None
        head_id=head.request_id if head else None
        capacity=sched.scheduler_config.max_num_seqs
        action=next_action(case["arm"],suspended is not None,owed,bool(incumbents),n,len(incumbents)<capacity)
        span=None;held=None;members=[];emitted={};pages=None;retained=0
        if action in ("begin","resume"):
            if action=="begin":
                with show_waiting(sched,1):suspended=LayerPrompt(engine,head_id)
            g=suspended.group;held=g.request_id
            assert held not in incumbents
            pages=suspended.pages
            retained=suspended.scratch_bytes+suspended.hidden_bytes
            assert len(pages)==(offers[held]["prompt_tokens"]+63)//64
            span,token=suspended.advance(8)
            end=clock()-origin
            members=[held]
            if token is None:
                kind="partial";owed=bool(incumbents) and case["arm"]=="interleaved"
            else:
                kind="prefill_end";emitted[held]=int(token);suspended=None;owed=True
        else:
            if suspended:
                held=suspended.group.request_id
                assert held not in incumbents
            if action=="native":engine.step()
            else:
                with show_waiting(sched,0 if action=="decode" else 1):engine.step()
            end=clock()-origin
            b=engine.scheduler_outputs
            assert not b.ignored_seq_groups
            kind="prefill" if b.prompt_run else "decode"
            members=[g.request_id for g in b.scheduled_seq_groups]
            assert members and (kind!="decode" or set(members)==set(incumbents))
            if action=="decode":
                assert kind=="decode" and held not in members
            emitted={g.request_id:int(g.get_seqs()[0].get_last_token_id()) for g in b.scheduled_seq_groups}
            owed=(kind=="prefill")
        for rid,token in emitted.items():
            r=offers[rid];assert r["status"]=="accepted"
            if kind in ("prefill","prefill_end"):assert not r["tokens"]
            r["tokens"].append([end,token])
            if len(r["tokens"])==r["output_tokens"]:
                engine.abort_request(rid);r["status"]="complete"
        assert not sched.swapped and free()>0
        steps.append(dict(start=begin,end=end,action=action,kind=kind,head=head_id,before=incumbents,
                          held=held,span=span,members=members,emitted=emitted,free=free(),pages=pages,retained=retained))
    elapsed=clock()-origin
    assert not (sched.waiting or sched.running or sched.swapped or suspended) and free()==12000
    assert all(r["status"]==("complete" if r["eligible"] else "rejected") for r in offers.values())
    data=dict(case=case,receipt=receipt,phrase=phrase,elapsed_ns=elapsed,offers=list(offers.values()),steps=steps,final_free=free())
    with gzip.open(dest/(case["id"]+".json.gz"),"xt",compresslevel=4) as f:json.dump(data,f,separators=(",",":"))
    print("complete",case["id"],round(elapsed/1e9,3),flush=True)


def main(model, stage, choice=None):
    import torch
    planfile=ROOT/"service/calendar.json";plan=json.loads(planfile.read_text())
    ctx,mods=variants();ctx.fused_attention_fine_grained_dense=mods["owner"]
    out=ROOT/"layer-service-raw";out.mkdir(exist_ok=True)
    engine,meta=base.setup(model,"kv4",12000)
    receipt=dict(meta,job=os.environ["SLURM_JOB_ID"],node=os.uname().nodename,
                 calendar=base.digest(planfile),writer=base.digest(Path(mods["owner"].__file__)))
    with torch.inference_mode():
        warm_id="service-warm-"+stage+("-"+choice if choice else "")
        warm=dict(id=warm_id,arm="whole",stage="warm",block="warm",repeat=1)
        run(engine,[dict(id="warm",prompt_tokens=128,output_tokens=4,arrival_ms=0,eligible=True,scored=False)],warm,receipt,out)
        for c in plan[stage]:
            if choice and c["block"]!=choice:continue
            path=ROOT/c["trace"];assert base.digest(path)==c["trace_sha"]
            run(engine,json.loads(path.read_text()),c,receipt,out)

if __name__=="__main__":main(*sys.argv[1:])
