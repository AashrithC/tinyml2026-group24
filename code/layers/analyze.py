"""Independently derive the numerical progression decision and each delivered deadline."""
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def margins(d):
    result=[]
    for r in ("I","N"):
        t=[a for a,_ in d["events"][r]]
        result.extend((1000-(t[0]-d["arrivals"][r])/1e6,100-max(b-a for a,b in zip(t,t[1:]))/1e6))
    return result


def gate(runs):
    groups=defaultdict(dict)
    for run in runs:
        c=run["case"];groups[c["n"]][c["arm"]]=run
    comparisons=[]
    for n,m in sorted(groups.items()):
        for left,right in (("stock0a","stock0b"),("stock3a","stock3b"),("stock0a","one"),
                           ("stock0a","consecutive"),("stock3a","interleaved")):
            a,b=m[left],m[right]
            ids=lambda d,r:[token for _,token in d["events"][r]]
            assert a["input_sha"]==b["input_sha"]
            comparisons.append(dict(n=n,left=left,right=right,
                both_id_sequences_equal=all(ids(a,r)==ids(b,r) for r in ("I","N")),
                logit_vectors_equal=[x==y for x,y in zip(a["next_logit_digests"],b["next_logit_digests"])]))
    assert len(comparisons)==15 and all(len(r["logit_vectors_equal"])==4 for r in comparisons)
    return dict(passed=all(r["both_id_sequences_equal"] and all(r["logit_vectors_equal"]) for r in comparisons),
                comparisons=comparisons)


def audit(root,output):
    reg=root/"layers/plan.json";plan=json.loads(reg.read_text());raw=root/"layer-raw"
    rows=[];diagnostics=[];pilot=[]
    expected=plan["warm"]+plan["numerics"]
    def read(c):
        p=raw/(c["id"]+".json.gz")
        with gzip.open(p,"rt") as f:d=json.load(f)
        assert d["case"]==c and d["valid"]
        assert d["receipt"]["plan_sha"]==hashlib.sha256(reg.read_bytes()).hexdigest()
        assert d["receipt"]["source_hashes"]==plan["sources"]
        assert d["receipt"]["cache_bytes"]==12000*2228224
        assert d["initial"]==d["final"]==dict(wait=[],run=[],swap=[],free=12000)
        seen={"I":[],"N":[]};spans=[];gap_steps=[];last=0
        admit=None
        for k,s in enumerate(d["steps"]):
            assert last<=s["start"]<=s["end"] and s["after"]["free"]>0
            last=s["end"]
            if s["span"] is not None:
                if not spans:admit=len(seen["I"])-4
                spans.append(s["span"])
                assert len(s["owners"]["N"])==(c["n"]+63)//64
                assert not set(s["owners"]["N"])&set(s["owners"].get("I",[]))
                if s["kind"]=="partial":
                    assert not s["emitted"] and "N" not in s["after"]["run"] and not s["after"]["wait"]
                    if c["mode"]=="interleaved":
                        nxt=d["steps"][k+1]
                        assert nxt["kind"]=="decode" and set(nxt["emitted"])=={"I"}
                        if c["phase"]=="numerics":
                            a,b=nxt["unchanged_suspended_cache"];assert len(a)==64 and a==b
                        gap_steps.append(k+1)
                else:assert s["kind"]=="prefill_end" and s["span"][1]==32 and set(s["emitted"])=={"N"}
            if s["kind"]=="prefill" and "N" in s["emitted"]:admit=len(seen["I"])-4
            for r,tok in s["emitted"].items():seen[r].append([s["end"],tok])
        assert seen==d["events"] and d["arrivals"]["N"]==seen["I"][3][0]
        assert len(seen["N"])==8 and len(seen["I"])==4+c["residual"]
        assert admit==c["k"]
        if c["mode"]=="whole":assert not spans
        elif c["mode"]=="one":assert spans==[[0,32]]
        else:assert spans==[[0,8],[8,16],[16,24],[24,32]]
        if c["mode"]=="interleaved":assert len(gap_steps)==3
        elif c["mode"]=="consecutive":
            indices=[k for k,s in enumerate(d["steps"]) if s["span"]]
            assert indices==list(range(indices[0],indices[0]+4))
        m=margins(d)
        rows.append(dict(run=c["id"],phase=c["phase"],mode=c["mode"],position=admit,n=c["n"],residual=c["residual"],
            i_first_margin=m[0],i_gap_margin=m[1],n_first_margin=m[2],n_gap_margin=m[3],joint=all(v>=0 for v in m),
            interleaved_incumbent_turns=len(gap_steps),scratch_storage=d["retained"].get("activation_storage",0),
            hidden_storage=d["retained"].get("hidden_storage",0),torch_peak_extra=d["peak_extra_torch_allocated"],
            input_sha=hashlib.sha256(json.dumps(d["input_sha"],sort_keys=True).encode()).hexdigest(),
            schedule_sha=hashlib.sha256(json.dumps(d["steps"],sort_keys=True,separators=(",",":")).encode()).hexdigest(),
            raw_sha=hashlib.sha256(p.read_bytes()).hexdigest()))
        return d
    for c in expected:
        d=read(c)
        if c["phase"]=="numerics":diagnostics.append(d)
    g=gate(diagnostics);assert g==json.loads((raw/"numerical-gate.json").read_text())
    if g["passed"]:
        for c in plan["pilot"]:pilot.append(read(c))
        ok=all(min(margins(d))>=0 for d in pilot if d["case"]["mode"]=="interleaved")
        assert ok==json.loads((raw/"pilot-gate.json").read_text())["interleaved_all_qualified"]
        if ok:
            for c in plan["placements"]:read(c)
    assert {r["run"] for r in rows}=={p.name[:-8] for p in raw.glob("*.json.gz")}
    output.mkdir(exist_ok=True,parents=True)
    with (output/"runs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (output/"numerics.json").write_text(json.dumps(g,indent=2)+"\n")
    return g,rows


if __name__=="__main__":
    import sys
    g,r=audit(Path(sys.argv[1]),Path(sys.argv[2]))
    print("numerical gate:",g["passed"],"executed:",len(r))
