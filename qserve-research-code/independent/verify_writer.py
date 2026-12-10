"""Independent scalar reconstruction of FP16 quantizer fields from the archived vectors."""
import csv
import gzip
import hashlib
import json
import struct
import sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

def ordered(x):
    u=int.from_bytes(struct.pack(">e",float(x)),"big")
    return 0x8000-(u&0x7fff) if u&0x8000 else 0x8000+u

def verify(root,out):
    raw=root/"writer-raw";rates=Counter();zero_negative=Counter();seen=defaultdict(set)
    for file in sorted(raw.glob("*.npz")):
        with gzip.open(raw/(file.stem+".json.gz"),"rt") as f: d=json.load(f)
        assert hashlib.sha256(file.read_bytes()).hexdigest()==d["data_sha"]
        arm=d["arm"]
        with np.load(file,allow_pickle=False) as z:
            for l in (0,15,31):
                for t in ("K","V"):
                    vectors=z[f"{t}{l}_vectors"];meta=z[f"{t}{l}_metadata"]
                    seen[d["fixture"],l,t].add(hashlib.sha256(vectors.tobytes()).digest())
                    for ip,pos in enumerate(z["positions"]):
                        for h,vector in enumerate(vectors[ip]):
                            vals=[float(x) for x in vector]
                            lo,hi=min(vals),max(vals)
                            for j,ref in enumerate(((hi-lo)/15.,(-15.*lo)/(hi-lo))):
                                a=ordered(meta[ip,j,h]);b=ordered(ref)
                                rates[arm,t,"tested"]+=1
                                rates[arm,t,"gross"]+=int(abs(a-b)>1)
                                if pos==0:zero_negative[arm,t]+=int(abs(a-b)>1)
    assert len(seen)==18 and all(len(v)==1 for v in seen.values())
    results={}
    for arm in ("installed","rebuilt","owner"):
        results[arm]={}
        for t in ("K","V"):
            assert rates[arm,t,"tested"]==4320
            results[arm][t]={"tested":4320,"above_one":rates[arm,t,"gross"],"position_zero_above_one":zero_negative[arm,t]}
    with (raw/"audit/writer-summary.csv").open(newline="") as f:stats=list(csv.DictReader(f))
    for arm,v in results.items():
        for t,r in v.items():
            assert sum(int(s[t+"_above_one"]) for s in stats if s["arm"]==arm)==r["above_one"]
    out.mkdir(exist_ok=True,parents=True)
    (out/"scalar-check.json").write_text(json.dumps(results,indent=2)+"\n")
    return results
if __name__=="__main__":print(json.dumps(verify(Path(sys.argv[1]),Path(sys.argv[2]))))
