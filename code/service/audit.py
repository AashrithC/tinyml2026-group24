"""Reconstruct open-loop deadlines and interventions from returned emissions."""
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def table(path, rows):
    if rows:
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def inspect(root, stages, out):
    calendar=root/"service/calendar.json"; plan=json.loads(calendar.read_text())
    rows=[];users=[]
    for stage in stages:
        for c in plan[stage]:
            p=root/"layer-service-raw"/(c["id"]+".json.gz")
            with gzip.open(p,"rt") as f:d=json.load(f)
            trace=root/c["trace"];src=json.loads(trace.read_text())
            assert d["case"]==c and sha(trace)==c["trace_sha"] and sha(calendar)==d["receipt"]["calendar"]
            assert d["final_free"]==12000 and d["receipt"]["kv_config"]["INT4_ENABLED"] and d["receipt"]["cache_bytes"]==26738688000
            assert [r["id"] for r in src]==[r["id"] for r in d["offers"]]
            offered={r["id"]:r for r in src}
            events=defaultdict(list);tails={};turns=0;max_storage=0;last_end=0
            intervened=set();active=None;prev_kind=None
            for s in d["steps"]:
                assert last_end<=s["start"]<=s["end"] and 0<s["free"]<=12000
                last_end=s["end"]
                if s["span"]:
                    key=s["held"];assert key not in s["before"] and s["members"]==[key]
                    assert offered[key]["prompt_tokens"]>=1536 and c["arm"] in ("consecutive","interleaved")
                    if s["span"][0]==0:
                        assert active is None and s["before"] and key not in tails
                        active=key;tails[key]=[]
                    assert active==key
                    tails[key].append(s["span"])
                    assert len(set(s["pages"]))==(offered[key]["prompt_tokens"]+63)//64
                    max_storage=max(max_storage,s["retained"])
                    if s["kind"]=="partial":assert not s["emitted"]
                    else:
                        assert s["kind"]=="prefill_end" and list(s["emitted"])==[key]
                        assert tails[key]==[[0,8],[8,16],[16,24],[24,32]]
                        active=None
                if active is not None and s["kind"]=="decode":
                    assert c["arm"]=="interleaved" and s["held"]==active and active not in s["emitted"]
                    assert set(s["members"])==set(s["before"]) and prev_kind=="partial"
                    turns+=1;intervened.add(active)
                if c["arm"]=="consecutive" and active:assert s["span"]
                if prev_kind=="partial" and c["arm"]=="interleaved" and s["before"]:
                    assert s["action"]=="decode" and s["kind"]=="decode"
                for rid,tok in s["emitted"].items():
                    assert s["end"]>=offered[rid]["arrival_ms"]*1e6
                    if s["kind"] in ("prefill","prefill_end"):assert not events[rid]
                    events[rid].append([s["end"],tok])
                prev_kind=s["kind"]
            assert active is None and d["elapsed_ns"]>=last_end
            scores=[];all_complete=0
            for orig,r in zip(src,d["offers"]):
                assert all(r[k]==v for k,v in orig.items()) and r["tokens"]==events[r["id"]]
                if r["eligible"]:
                    assert r["status"]=="complete" and len(r["tokens"])==r["output_tokens"]
                    all_complete+=1
                    ts=[x[0] for x in r["tokens"]]
                    first=(ts[0]-r["arrival_ms"]*1e6)/1e6
                    gap=max((b-a for a,b in zip(ts,ts[1:])),default=0)/1e6
                    fail="both" if first>1000 and gap>100 else ("first" if first>1000 else ("gap" if gap>100 else "met"))
                else:
                    assert not r["tokens"] and r["status"]=="rejected"
                    first=gap=None;fail="rejected"
                if r["scored"]:
                    score=dict(run=c["id"],block=c["block"],arm=c["arm"],repeat=c["repeat"],rid=r["id"],first_ms=first,
                               gap_ms=gap,qual=fail=="met",failure=fail,
                               output_sha=hashlib.sha256(json.dumps([x[1] for x in r["tokens"]]).encode()).hexdigest())
                    scores.append(score);users.append(score)
            assert len(scores)==(3 if stage=="smoke" else 48)
            q=sum(r["qual"] for r in scores);elapsed=d["elapsed_ns"]/1e9
            rows.append(dict(stage=stage,run=c["id"],block=c["block"],arm=c["arm"],repeat=c["repeat"],
                offers=len(scores),qualified=q,fraction=q/len(scores),goodput=q/elapsed,completion_rate=all_complete/elapsed,
                first_only=sum(r["failure"]=="first" for r in scores),gap_only=sum(r["failure"]=="gap" for r in scores),
                both=sum(r["failure"]=="both" for r in scores),rejected=sum(r["failure"]=="rejected" for r in scores),
                cut_prompts=len(tails),interposed_decodes=turns,interposed_prompt_count=len(intervened),
                retained_peak=max_storage,elapsed_s=elapsed,raw_sha=sha(p),trace_sha=c["trace_sha"],
                schedule_sha=hashlib.sha256(json.dumps(d["steps"],sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                job=d["receipt"]["job"]))
    out.mkdir(parents=True,exist_ok=True)
    table(out/"runs.csv",rows);table(out/"scored-offers.csv",users)
    return rows,users

if __name__=="__main__":
    import sys
    inspect(Path(sys.argv[1]),sys.argv[3:],Path(sys.argv[2]))
