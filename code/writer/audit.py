"""Compute numerical reference fields from raw post-RoPE FP16 vectors on the CPU."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def table(path, rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def reference(vectors):
    x=vectors.astype(np.float32)
    low=x.min(axis=-1);high=x.max(axis=-1)
    assert np.all(high>low)
    return np.stack(((high-low)/15,(-15*low)/(high-low)),axis=1).astype(np.float16)

def audit(root, out):
    registry=root/"writer/plan.json"; plan=json.loads(registry.read_text())
    raw=root/"writer-raw"
    runtime=json.loads((raw/"runtime.json").read_text())
    assert runtime["plan_sha"]==sha(registry)
    assert runtime["meta"]["cache_bytes"]==26738688000
    assert runtime["meta"]["kv_config"]==dict(INT4_ENABLED=True,ZEROS_ENABLED=True)
    fields=[];runs=[];ids_by_fixture={}
    for case in plan:
        fixture,arm,rep=case["fixture"],case["arm"],case["repeat"]
        run=f"{fixture}-{arm}-r{rep}";p=raw/(run+".json.gz");payload=raw/(run+".npz")
        with gzip.open(p,"rt") as f:d=json.load(f)
        assert d["data_sha"]==sha(payload) and d["run"]==run and d["final_free"]==12000
        assert len(d["ids"])==8 and len(d["logits"])==4
        assert [s["kind"] for s in d["steps"]]==["prefill"]+["decode"]*7
        assert all(s["members"]==["N"] and 0<s["free"]<12000 for s in d["steps"])
        assert [s["token"] for s in d["steps"]]==d["ids"]
        ids_by_fixture.setdefault(fixture,d["input_ids"])
        assert ids_by_fixture[fixture]==d["input_ids"]
        gross={"K":0,"V":0}; exact_bad={"K":0,"V":0}; vectors=hashlib.sha256()
        with np.load(payload,allow_pickle=False) as z:
            pos=z["positions"]
            assert pos.tolist()==[0,1,7,31,63,64,127,255,len(d["input_ids"])-2,len(d["input_ids"])-1]
            for layer in (0,15,31):
                for which in ("K","V"):
                    val=z[f"{which}{layer}_vectors"]
                    vectors.update(val.tobytes())
                    stored=z[f"{which}{layer}_metadata"]
                    expect=reference(val)
                    assert val.shape==(10,8,128) and stored.shape==expect.shape==(10,2,8)
                    assert np.isfinite(expect).all()
                    lo=np.nextafter(expect,np.float16(-np.inf))
                    hi=np.nextafter(expect,np.float16(np.inf))
                    large=(stored<lo)|(stored>hi)|~np.isfinite(stored)
                    bad=stored!=expect
                    for k,name in enumerate(("scale","zero")):
                        fields.append(dict(run=run,fixture=fixture,arm=arm,repeat=rep,layer=layer,kind=which,
                            field=name,tested=80,exact_mismatch=int(bad[:,k].sum()),above_one_ulp=int(large[:,k].sum()),
                            position_zero_above_one=int(large[0,k].sum())))
                    gross[which]+=int(large.sum());exact_bad[which]+=int(bad.sum())
        runs.append(dict(run=run,fixture=fixture,arm=arm,repeat=rep,K_above_one=gross["K"],V_above_one=gross["V"],
            K_exact_mismatch=exact_bad["K"],V_exact_mismatch=exact_bad["V"],fields_each=480,
            prefill_vectors=vectors.hexdigest(),ids=" ".join(map(str,d["ids"])),logits=" ".join(d["logits"]),
            ledger_sha=sha(p),sample_sha=sha(payload)))
    groups=[]
    for fixture in ("varied","license","periodic"):
        for arm in ("installed","rebuilt","owner"):
            group=[r for r in runs if (r["fixture"],r["arm"])==(fixture,arm)]
            assert len(group)==3
            groups.append(dict(fixture=fixture,arm=arm,repeats=3,fields_per_kind=sum(r["fields_each"] for r in group),
                K_above_one=sum(r["K_above_one"] for r in group),V_above_one=sum(r["V_above_one"] for r in group),
                K_any_blocks=sum(r["K_above_one"]>0 for r in group),id_sequences=len({r["ids"] for r in group}),
                first_logits=len({r["logits"].split()[0] for r in group}),
                first_four_logits=len({r["logits"] for r in group}),prefill_samples=len({r["prefill_vectors"] for r in group})))
    owners=[g for g in groups if g["arm"]=="owner"]
    baseline=lambda f,a:next(g for g in groups if (g["fixture"],g["arm"])==(f,a))
    parent_reproduced=any(min(baseline(f,"installed")["K_any_blocks"],baseline(f,"rebuilt")["K_any_blocks"])>=2
                          for f in ("varied","license","periodic"))
    owner_ok=all(g["K_above_one"]==g["V_above_one"]==0 and g["id_sequences"]==g["first_four_logits"]==1 for g in owners)
    decision=dict(proceed_to_new_numerical_gate=parent_reproduced and owner_ok,
                  original_and_rebuilt_show_key_discrepancy=parent_reproduced,owner_met_reference_and_repeat_checks=owner_ok)
    assert len(runs)==27 and len(fields)==324
    out.mkdir(parents=True,exist_ok=True)
    table(out/"writer-fields.csv",fields);table(out/"writer-runs.csv",runs);table(out/"writer-summary.csv",groups)
    (out/"writer-gate.json").write_text(json.dumps(decision,indent=2)+"\n")
    return decision

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();print(json.dumps(audit(a.root,a.out)))
