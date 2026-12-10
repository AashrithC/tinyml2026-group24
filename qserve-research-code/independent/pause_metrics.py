"""Reconstruct the frozen excess-pause endpoint on CPU from service host returns."""
import argparse
import csv
import gzip
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

PLAN_SHA = "eb986dd980091794396067c0bcb810d493e1fd70176453826aec76abe503e30c"
CALENDAR_SHA = 'a49a7b75fb19236c48e1673887db19196b1b95ab8f43c47daa6ce02c6eb83250'
GAP_NS = 100_000_000
MS = 1_000_000
ARMS = ("whole", "interleaved")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measured_arm(root, case, registered):
    path = root/"layer-service-raw"/(case["id"]+".json.gz")
    with gzip.open(path, "rt") as stream:
        raw = json.load(stream)
    trace_path = root/case["trace"]
    trace = json.loads(trace_path.read_text())
    assert sha(trace_path) == case["trace_sha"] and raw["receipt"]["calendar"] == CALENDAR_SHA
    assert raw["case"] == case and raw["final_free"] == 12000
    expected_ids = [r["id"] for r in trace]
    assert len(expected_ids) == len(set(expected_ids)) == 112
    assert expected_ids == [r["id"] for r in raw["offers"]]
    assert [r["scored"] for r in trace] == [False]*32 + [True]*48 + [False]*32
    event_log = {rid: [] for rid in expected_ids}
    end = 0
    for step in raw["steps"]:
        assert end <= step["start"] <= step["end"]
        end = step["end"]
        for rid, tok in step["emitted"].items():
            event_log[rid].append([end,tok])
    assert end <= raw["elapsed_ns"]
    result = {}
    for source, offer in zip(trace,raw["offers"]):
        assert all(offer[key]==value for key,value in source.items())
        rid = source["id"]
        events = event_log[rid]
        assert events == offer["tokens"]
        if source["eligible"]:
            assert offer["status"]=="complete" and len(events)==source["output_tokens"]>0
        else:
            assert offer["status"]=="rejected" and not events
        if not source["scored"]:
            continue
        ref = registered[case["id"],rid]
        assert (ref["arm"],ref["block"],int(ref["repeat"])) == (case["arm"],case["block"],case["repeat"])
        assert ref["output_sha"]==hashlib.sha256(json.dumps([e[1] for e in events]).encode()).hexdigest()
        n = len(events)
        first = worst = excess = breaches = None
        if n:
            times = [e[0] for e in events]
            gaps = [b-a for a,b in zip(times,times[1:])]
            assert all(gap>=0 for gap in gaps) and times[0]>=round(source["arrival_ms"]*MS)
            first = times[0]-round(source["arrival_ms"]*MS)
            worst = max(gaps, default=0)
            excess = sum(max(gap-GAP_NS,0) for gap in gaps)
            breaches = sum(gap>GAP_NS for gap in gaps)
            assert (breaches==0)==(excess==0)==(worst<=GAP_NS)
            assert abs(float(ref["first_ms"])-first/MS)<1e-6 and float(ref["gap_ms"])==worst/MS
            first_fail, gap_fail = first>1000*MS, worst>GAP_NS
            label = "both" if first_fail and gap_fail else ("first" if first_fail else ("gap" if gap_fail else "met"))
        else:
            label = "rejected"
            assert not ref["first_ms"] and not ref["gap_ms"]
        assert ref["failure"]==label and ref["qual"]==str(label=="met")
        result[rid] = dict(outputs=n,first=first,worst=worst,excess=excess,breaches=breaches)
    assert len(result)==48
    return result, sha(path)


def paired(stage, block, rep, arms):
    a,b = (arms[arm] for arm in ARMS)
    assert a.keys()==b.keys()
    rows=[]
    for rid in a:
        x,y = a[rid],b[rid]
        assert x["outputs"]==y["outputs"]
        row=dict(stage=stage,block=block,repeat=rep,rid=rid,output_count=x["outputs"])
        for k in ("first","worst","excess","breaches"):
            scale = 1 if k=="breaches" else MS
            for arm,record in zip(ARMS,(x,y)):
                row[f"{arm}_{k}"] = record[k]/scale if record[k] is not None else None
            if k in ("first","excess"):
                row[f"delta_{k}"] = (y[k]-x[k])/scale if x[k] is not None else None
        rows.append(row)
    supported = [row for row in rows if row["output_count"]]
    stats=dict(stage=stage,block=block,repeat=rep,supported=len(supported),undefined=48-len(supported))
    for k in ("whole_excess","interleaved_excess","delta_excess","whole_first","interleaved_first","delta_first"):
        stats[k]=mean(row[k] for row in supported)
    for label,rule in [
        ("less_pause",lambda r:r["delta_excess"]<0),("same_pause",lambda r:r["delta_excess"]==0),
        ("more_pause",lambda r:r["delta_excess"]>0),("whole_zero",lambda r:r["whole_excess"]==0),
        ("interleaved_zero",lambda r:r["interleaved_excess"]==0),
        ("less_pause_slower_first",lambda r:r["delta_excess"]<0 and r["delta_first"]>0),
    ]:
        stats[label]=sum(rule(r) for r in supported)
    assert stats["less_pause"]+stats["same_pause"]+stats["more_pause"]==len(supported)
    return rows,stats


def summarize(stage, stats):
    grouped=defaultdict(list)
    for r in stats:
        grouped[r["block"]].append(r)
    means={key:[mean(row[key] for row in grouped[b]) for b in sorted(grouped)]
           for key in ("whole_excess","interleaved_excess","delta_excess","whole_first","interleaved_first","delta_first")}
    result={key+"_ms":mean(values) for key,values in means.items()}
    result["blocks"]=len(grouped)
    result["counts_by_repeat"]={}
    for rep in sorted({r["repeat"] for r in stats}):
        result["counts_by_repeat"][rep]={k:sum(r[k] for r in stats if r["repeat"]==rep)
            for k in ("supported","undefined","less_pause","same_pause","more_pause","whole_zero","interleaved_zero","less_pause_slower_first")}
    if stage=="confirmation":
        v=means["delta_excess"]
        assert len(v)==12
        rng=random.Random(594041)
        draws=sorted(mean(rng.choices(v,k=12)) for _ in range(10_000))
        result["delta_excess_bootstrap_95_ms"]=[draws[249],draws[9749]]
        result["delta_excess_omit_lowest_ms"]=(sum(v)-min(v))/(len(v)-1)
        result["omitted_block"]=min(grouped,key=lambda b:mean(r["delta_excess"] for r in grouped[b]))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,help="root with service/ and layer-service-raw/")
    parser.add_argument("registered_offers",type=Path,help="scored-offers.csv produced by service audit for the specified stages")
    parser.add_argument("output",type=Path,help="new directory")
    parser.add_argument("--mode",choices=("calibration","full"),default="full")
    parser.add_argument("--plan",type=Path,default=Path(__file__).with_name("pause-plan.md"))
    a=parser.parse_args()
    assert __debug__ and sha(a.plan)==PLAN_SHA
    cal=a.root/"service/calendar.json"
    assert sha(cal)==CALENDAR_SHA
    plan=json.loads(cal.read_text())
    with a.registered_offers.open(newline="") as stream:
        regs=list(csv.DictReader(stream))
    ref={(r["run"],r["rid"]):r for r in regs}
    assert len(ref)==len(regs)
    stages=["development"] if a.mode=="calibration" else ["development","confirmation","transfer"]
    rows, pairs, coverage, effects=[],[],[],{}
    seen=set()
    for stage in stages:
        cases=[c for c in plan[stage] if c["arm"] in ARMS]
        groups=defaultdict(dict)
        for c in cases:
            key=(c["block"],c["repeat"])
            assert c["arm"] not in groups[key]
            arm,raw_hash=measured_arm(a.root,c,ref)
            assert {rid for run,rid in ref if run==c["id"]}==set(arm)
            groups[key][c["arm"]]=arm
            coverage.append(dict(stage=stage,run=c["id"],raw_sha=raw_hash,trace_sha=c["trace_sha"]))
        expected_blocks={"development":4,"confirmation":12,"transfer":3}[stage]
        blocks=sorted({b for b,rep in groups})
        reps=(1,2) if stage=="confirmation" else (1,)
        assert len(blocks)==expected_blocks and set(groups)=={(b,r) for b in blocks for r in reps}
        for block in blocks:
            first_ids=None
            for rep in reps:
                arms=groups[block,rep]
                assert set(arms)==set(ARMS)
                ids=set(arms["whole"])
                if first_ids is None:
                    assert not seen.intersection(ids)
                    seen.update(ids)
                    first_ids=ids
                assert ids==first_ids
                us,stats=paired(stage,block,rep,arms)
                rows.extend(us)
                pairs.append(stats)
        effects[stage]=summarize(stage,[r for r in pairs if r["stage"]==stage])
    a.output.mkdir(parents=True,exist_ok=False)
    write_csv(a.output/"offers.csv",rows)
    write_csv(a.output/"pairs.csv",pairs)
    write_csv(a.output/"sources.csv",coverage)
    (a.output/"summary.json").write_text(json.dumps(effects,indent=2)+"\n")
    print(json.dumps(effects,indent=2))


if __name__=="__main__":
    main()
