"""Audit first-repeat confirmation arm means and over-budget transfer segments."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

MS = 1_000_000
BUDGET = 100 * MS
ARMS = ("native", "whole", "consecutive", "interleaved")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(root, case, calendar_sha):
    path = root / "layer-service-raw" / (case["id"] + ".json.gz")
    with gzip.open(path, "rt") as stream:
        raw = json.load(stream)
    assert raw["case"] == case and raw["receipt"]["calendar"] == calendar_sha
    trace_path = root / case["trace"]
    assert sha(trace_path) == case["trace_sha"]
    trace = json.loads(trace_path.read_text())
    assert len(trace) == len(raw["offers"]) == 112
    assert [r["scored"] for r in trace] == [False]*32 + [True]*48 + [False]*32
    offers = {r["id"]: r for r in trace}
    assert len(offers) == 112
    events = {r: [] for r in offers}
    steps = raw["steps"]
    previous = 0
    for i, step in enumerate(steps):
        assert previous <= step["start"] <= step["end"]
        previous = step["end"]
        for rid, token in step["emitted"].items():
            events[rid].append((i, step["end"],token))
    assert previous <= raw["elapsed_ns"] and raw["final_free"] == 12000
    scored = {}
    for r, raw_offer in zip(trace,raw["offers"]):
        assert all(raw_offer[k] == v for k,v in r.items())
        ev = events[r["id"]]
        assert r["eligible"] and raw_offer["status"] == "complete"
        assert len(ev) == r["output_tokens"] and [[t,tok] for _,t,tok in ev] == raw_offer["tokens"]
        if r["scored"]:
            scored[r["id"]] = ev
    assert len(scored)==48
    return offers, scored, steps


def run(root):
    calendar = root / "service/calendar.json"
    plan = json.loads(calendar.read_text())
    cal_sha = sha(calendar)
    primary = [c for c in plan["confirmation"] if c["repeat"]==1]
    assert len(primary)==48 and len({c["block"] for c in primary})==12
    means = defaultdict(dict)
    registry = {}
    for c in primary:
        offers, scored, _ = replay(root,c,cal_sha)
        signature = (c["trace_sha"],frozenset(scored))
        assert registry.setdefault(c["block"],signature) == signature
        excess, first = [], []
        for rid, ev in scored.items():
            times = [t for _,t,_ in ev]
            excess.append(sum(max(0,b-a-BUDGET) for a,b in zip(times,times[1:]))/MS)
            first.append((times[0]-round(offers[rid]["arrival_ms"]*MS))/MS)
        assert c["block"] not in means[c["arm"]]
        means[c["arm"]][c["block"]] = (mean(excess),mean(first))
    assert set(means)==set(ARMS) and len(set.union(*(set(s[1]) for s in registry.values())))==576
    summary = {}
    for arm in ARMS:
        levels = means[arm]
        assert levels.keys()==registry.keys()
        summary[arm] = dict(blocks=len(levels),scored=576,
                            mean_excess_ms=mean(x[0] for x in levels.values()),
                            mean_first_ms=mean(x[1] for x in levels.values()))
        if arm!="interleaved":
            summary[arm]["blocks_interleaved_less_pause_and_later_first"] = sum(
                means["interleaved"][b][0]<value[0] and means["interleaved"][b][1]>value[1]
                for b,value in levels.items())

    transfer = [c for c in plan["transfer"] if c["repeat"]==1 and c["arm"]=="interleaved"]
    assert len(transfer)==3 and len({c["block"] for c in transfer})==3
    transfer_ids=set()
    gap_fails, affected, by_step = 0, set(), {}
    for c in transfer:
        offers,scored,steps = replay(root,c,cal_sha)
        assert not transfer_ids.intersection(scored)
        transfer_ids.update(scored)
        for rid, ev in scored.items():
            if len(ev)<2:
                continue
            left,right = max(zip(ev,ev[1:]),key=lambda pair:pair[1][1]-pair[0][1])
            if right[1]-left[1]<=BUDGET:
                continue
            gap_fails += 1
            for i in range(left[0]+1,right[0]+1):
                s = steps[i]
                if s["span"] and s["end"]-s["start"]>BUDGET:
                    affected.add(rid)
                    key = c["id"],i
                    row = by_step.setdefault(key,dict(run=c["id"],step_zero_based=i,
                        block=c["block"],held=s["held"],prompt_tokens=offers[s["held"]]["prompt_tokens"],
                        span=s["span"],kind=s["kind"],call_ms=(s["end"]-s["start"])/MS,
                        scored_streams=[]))
                    row["scored_streams"].append(rid)
    assert len(transfer_ids)==144
    records = [dict(r,affected_count=len(r["scored_streams"])) for _,r in sorted(by_step.items())]
    return dict(calendar_sha256=cal_sha,confirmation_repeat_1=summary,
                transfer_interleaved=dict(scored=144,over_budget_worst_gaps=gap_fails,
                    affected_by_over_budget_segment_in_worst_gap=len(affected),distinct_segment_calls=len(records),
                    shared_steps=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,help="extracted artifact root")
    parser.add_argument("output",type=Path,help="new output JSON file")
    args=parser.parse_args()
    assert __debug__
    result=run(args.root)
    with args.output.open("x") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
