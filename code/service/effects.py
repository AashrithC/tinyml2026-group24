"""Paired user changes and workload-block uncertainty for the fixed service contrast."""
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean
from audit import inspect, table

def analyze(root,out):
    runs,users=inspect(root,["smoke","development","confirmation","transfer"],out)
    lookup={(r["block"],r["arm"],r["repeat"]):r for r in runs}
    scores=defaultdict(dict)
    for u in users:scores[u["run"]][u["rid"]]=u
    pairs=[]
    def pair(stage,block,a,b,label):
        x=scores[a["run"]];y=scores[b["run"]];assert x.keys()==y.keys() and a["trace_sha"]==b["trace_sha"]
        rescue=sum(not u["qual"] and y[k]["qual"] for k,u in x.items())
        loss=sum(u["qual"] and not y[k]["qual"] for k,u in x.items())
        assert rescue-loss==b["qualified"]-a["qualified"]
        pairs.append(dict(stage=stage,block=block,contrast=label,old=a["run"],new=b["run"],
            old_qualified=a["qualified"],new_qualified=b["qualified"],offered=len(x),rescues=rescue,losses=loss,
            delta_fraction=(rescue-loss)/len(x),delta_goodput=b["goodput"]-a["goodput"],
            old_rate=a["completion_rate"],new_rate=b["completion_rate"],ids_differ=sum(u["output_sha"]!=y[k]["output_sha"] for k,u in x.items())))
    for stage in ("development","confirmation","transfer"):
        blocks=sorted({r["block"] for r in runs if r["stage"]==stage})
        for block in blocks:
            for rep in ((1,2) if stage=="confirmation" else (1,)):
                pair(stage,block,lookup[block,"whole",rep],lookup[block,"interleaved",rep],"interleaved versus whole")
            if stage!="transfer":
                for arm in ("native","consecutive"):
                    pair(stage,block,lookup[block,arm,1],lookup[block,"interleaved",1],"interleaved versus "+arm)
            if stage=="confirmation":
                for arm in ("whole","interleaved"):
                    pair(stage,block,lookup[block,arm,1],lookup[block,arm,2],arm+" repeated")
    primary=[r for r in pairs if r["stage"]=="confirmation" and r["contrast"]=="interleaved versus whole"]
    assert len(primary)==24 and sum(r["offered"] for r in primary)==1152
    grouped=defaultdict(list)
    for r in primary:grouped[r["block"]].append(r)
    delta=[mean(v["delta_fraction"] for v in rows) for rows in grouped.values()]
    assert len(delta)==12
    rng=random.Random(594041)
    draws=sorted(mean(rng.choices(delta,k=12)) for _ in range(10000))
    result=dict(paired_blocks=12,unique_scored_offers=576,mean_difference=mean(delta),
                bootstrap_95=[draws[249],draws[9749]],omit_best=(sum(delta)-max(delta))/11,
                completion_rate_ratio=mean(r["new_rate"] for r in primary)/mean(r["old_rate"] for r in primary),
                rescues_per_repeat=[sum(r["rescues"] for r in primary[i::2]) for i in range(2)],
                losses_per_repeat=[sum(r["losses"] for r in primary[i::2]) for i in range(2)])
    result["practical"]=result["mean_difference"]>=.05 and result["completion_rate_ratio"]>=.95
    table(out/"pairs.csv",pairs);(out/"effect.json").write_text(json.dumps(result,indent=2)+"\n")
    return result

if __name__=="__main__":
    import sys
    print(json.dumps(analyze(Path(sys.argv[1]),Path(sys.argv[2]))))
