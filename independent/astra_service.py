"""Independent workload and mechanism audit. Run with --help. Standard library only."""
import argparse
import csv
import gzip
import hashlib
import json
import statistics
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def describe(rows):
    p = [r["prompt_tokens"] for r in rows]
    o = [r["output_tokens"] for r in rows]
    return dict(offers=len(p), eligible=sum(r["eligible"] for r in rows),
                long=sum(n >= 1536 for n in p), long_input_share=sum(n for n in p if n >= 1536)/sum(p),
                median_prompt=statistics.median(p), median_output=statistics.median(o),
                prompt_tokens=sum(p), output_tokens=sum(o))


def trace_summary(root, plan):
    source = root/"inputs/azure-conversation.csv"
    assert digest(source) == "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8"
    with source.open(newline="") as stream:
        original = list(csv.DictReader(stream))
    source_rows = []
    for r in original:
        p, o = int(r["ContextTokens"]), int(r["GeneratedTokens"])
        source_rows.append(dict(prompt_tokens=p, output_tokens=o, eligible=p+o <= 8192 and p < 8192,
                                t=datetime.fromisoformat(r["TIMESTAMP"][:-1])))
    summaries = [dict(stage="original", subset="all", **describe(source_rows))]
    windows, seen, traces = [], set(), {}
    for stage in ("development", "confirmation", "transfer"):
        stage_rows = []
        for case in plan[stage]:
            name = case["block"]
            if name in traces:
                continue
            p = root/case["trace"]
            assert digest(p) == case["trace_sha"]
            rows = json.loads(p.read_text())
            ids = [int(r["id"].removeprefix("azure-")) for r in rows]
            assert len(rows) == 112 and ids == list(range(ids[0],ids[0]+112))
            assert not seen.intersection(ids)
            seen.update(ids)
            traces[name] = rows
            origin = source_rows[ids[0]-1]["t"]
            for i, (r, number) in enumerate(zip(rows,ids)):
                s = source_rows[number-1]
                assert all(r[k] == s[k] for k in ("eligible","prompt_tokens","output_tokens"))
                assert r["scored"] == (32 <= i < 80)
                source_us = (s["t"]-origin)//timedelta(microseconds=1)
                expected = source_us/1000 if stage=="transfer" else (source_us+500)//1000
                assert r["arrival_ms"] == expected
            stage_rows.extend(rows)
            cap = sorted(((r["prompt_tokens"]+r["output_tokens"]-1+63)//64 for r in rows if r["eligible"]), reverse=True)
            scored = [r for r in rows if r["scored"]]
            windows.append(dict(stage=stage,block=name,first_row=ids[0],last_row=ids[-1],
                arrival_span_s=rows[-1]["arrival_ms"]/1000, interval_rate=111000/rows[-1]["arrival_ms"],
                top64_live_page_bound=sum(cap[:64]), **describe(scored)))
        for subset, rs in [("all",stage_rows),("scored",[r for r in stage_rows if r["scored"]])]:
            summaries.append(dict(stage=stage,subset=subset,**describe(rs)))
    return summaries, windows, traces


def inspect_run(path, expected, rows, calendar_hash):
    with gzip.open(path,"rt") as stream:
        d = json.load(stream)
    assert d["case"] == expected and d["receipt"]["calendar"] == calendar_hash
    assert d["final_free"] == 12000 and d["receipt"]["page_size"] == 64
    offers = {r["id"]:r for r in d["offers"]}
    assert len(offers) == len(rows) == len(d["offers"])
    starts, events = {}, defaultdict(list)
    beneficiaries, eligible_beneficiaries, cut, active_long = set(), set(), set(), set()
    gap_breached = set()
    pending_prefills = defaultdict(set)
    gap_classes = defaultdict(list)
    min_free, peak_running, peak_queued, groups, delivered, interposed_widths = 12000,0,0,[],0,[]
    elapsed = d["elapsed_ns"]
    for s in d["steps"]:
        now, end = s["start"], s["end"]
        waiting = sum(r["eligible"] and r["arrival_ms"]*1e6 <= now and r["id"] not in starts for r in rows)
        peak_queued = max(peak_queued,waiting)
        peak_running = max(peak_running,len(s["before"]))
        min_free = min(min_free,s["free"])
        if s["kind"]=="prefill" or (s["span"] and s["span"][0]==0):
            for rid in s["members"]:
                assert rid not in starts
                starts[rid]=now
                if offers[rid]["prompt_tokens"]>=1536 and s["before"]:
                    active_long.add(rid)
            if s["kind"]=="prefill":
                groups.append(len(s["members"]))
            else:
                cut.add(s["held"])
        if s["kind"]=="prefill" or s["span"]:
            prompt_class = "layer" if s["span"] else ("long_whole" if any(
                offers[i]["prompt_tokens"]>=1536 for i in s["members"]) else "short_whole")
            for incumbent in s["before"]:
                pending_prefills[incumbent].add(prompt_class)
                if prompt_class=="long_whole" and end-now>100_000_000:
                    pending_prefills[incumbent].add("long_whole_over_budget")
        if s["held"] and s["kind"]=="decode":
            assert s["action"]=="decode" and set(s["emitted"])==set(s["before"]) and s["held"] not in s["emitted"]
            beneficiaries.update(s["emitted"])
            interposed_widths.append(len(s["emitted"]))
            for rid in s["emitted"]:
                first = events[rid][0][0]
                # Still feasible just before this decode starts, using its own actual history.
                if (first-offers[rid]["arrival_ms"]*1e6<=1e9 and rid not in gap_breached
                        and now-events[rid][-1][0]<=1e8):
                    eligible_beneficiaries.add(rid)
        for rid,tok in s["emitted"].items():
            if events[rid] and end-events[rid][-1][0]>1e8:
                gap_breached.add(rid)
                gap_classes[rid].append(pending_prefills[rid].copy())
            pending_prefills[rid].clear()
            events[rid].append([end,tok])
            delivered+=1
    assert elapsed >= d["steps"][-1]["end"] and min_free > 0
    if expected["arm"] in ("consecutive","interleaved"):
        assert cut == active_long
    stage, block, arm, rep = (expected[k] for k in ("stage","block","arm","repeat"))
    last_arrival = round(rows[-1]["arrival_ms"]*1e6)
    scored_start = round(rows[32]["arrival_ms"]*1e6)
    users = []
    for r in rows:
        rid = r["id"]
        assert all(offers[rid][k]==v for k,v in r.items())
        t = [pair[0] for pair in events[rid]]
        assert events[rid]==offers[rid]["tokens"] and len(t)==(r["output_tokens"] if r["eligible"] else 0)
        if not r["scored"]:
            continue
        ttft = (t[0]-r["arrival_ms"]*1e6)/1e6 if t else None
        gap = max((b-a for a,b in zip(t,t[1:])),default=0)/1e6 if t else None
        users.append(dict(stage=stage,block=block,arm=arm,repeat=rep,rid=rid,long=r["prompt_tokens"]>=1536,
            # Exactly 129 is included with short outputs (released trace median).
            long_output=r["output_tokens"]>129,cut=rid in cut,beneficiary=rid in beneficiaries,
            beneficiary_still_viable=rid in eligible_beneficiaries,first_ms=ttft,gap_ms=gap,
            start_wait_ms=(starts[rid]-r["arrival_ms"]*1e6)/1e6 if t else None,
            finishes_in_drain=bool(t and t[-1]>last_arrival),first_in_drain=bool(t and t[0]>last_arrival),
            missed_gaps=len(gap_classes[rid]),
            missed_gaps_with_long_whole=sum("long_whole" in causes for causes in gap_classes[rid]),
            missed_gaps_with_long_whole_over_budget=sum("long_whole_over_budget" in causes for causes in gap_classes[rid]),
            missed_gaps_with_short_whole=sum("short_whole" in causes for causes in gap_classes[rid]),
            missed_gaps_with_layer=sum("layer" in causes for causes in gap_classes[rid]),
            missed_gaps_without_concurrent_prefill=sum(not causes for causes in gap_classes[rid]),
            qualified=bool(t and ttft<=1000 and gap<=100)))
    gap_only = [u for u in users if u["first_ms"] is not None and u["first_ms"]<=1000 and u["missed_gaps"]]
    n_after = sum(e[0]>last_arrival for r in rows if r["scored"] for e in events[r["id"]])
    n_scored = sum(len(events[r["id"]]) for r in rows if r["scored"])
    streamed_at_start = sum(bool(v and v[0][0]<=scored_start<v[-1][0]) for v in events.values())
    return dict(stage=stage,block=block,arm=arm,repeat=rep,raw_sha=digest(path),scored=len(users),
        long_active_at_admission=len(active_long),cut=len(cut),cuts_scored=sum(u["cut"] for u in users),
        interposed_calls=len(interposed_widths),interposed_emissions=sum(interposed_widths),
        directly_served_scored=sum(u["beneficiary"] for u in users),
        directly_served_scored_viable=sum(u["beneficiary_still_viable"] for u in users),
        short_inputs_directly_served=sum(u["beneficiary"] and not u["long"] for u in users),
        gap_only=len(gap_only),
        gap_only_any_long_whole=sum(u["missed_gaps_with_long_whole"]>0 for u in gap_only),
        gap_only_all_long_whole=sum(u["missed_gaps_with_long_whole"]==u["missed_gaps"] for u in gap_only),
        gap_only_any_long_whole_over_budget=sum(u["missed_gaps_with_long_whole_over_budget"]>0 for u in gap_only),
        gap_only_any_without_concurrent_prefill=sum(u["missed_gaps_without_concurrent_prefill"]>0 for u in gap_only),
        peak_arrived_eligible_unstarted=peak_queued,peak_running_before=peak_running,min_free_after=min_free,
        max_native_prefill_width=max(groups,default=0),batched_prefill_calls=sum(n>1 for n in groups),
        streaming_at_first_scored_arrival=streamed_at_start,scored_finished_in_drain=sum(u["finishes_in_drain"] for u in users),
        scored_first_in_drain=sum(u["first_in_drain"] for u in users),scored_emissions_in_drain=n_after,scored_emissions=n_scored,
        arrival_span_s=last_arrival/1e9,drain_s=(elapsed-last_arrival)/1e9,
        completed_all=sum(r["eligible"] for r in rows),emissions_all=delivered,elapsed_s=elapsed/1e9),users


def matched(users):
    indexed = defaultdict(dict)
    for u in users:
        indexed[u["stage"],u["block"],u["repeat"],u["arm"]][u["rid"]] = u
    strata=[]
    for (stage,block,rep,arm), a in indexed.items():
        if arm!="whole":
            continue
        b=indexed.get((stage,block,rep,"interleaved"))
        if b is None:
            continue
        assert a.keys()==b.keys()
        for label, pred in [("all",lambda u:True),("short prompt",lambda u:not u["long"]),
                            ("long prompt",lambda u:u["long"]),("output <=129",lambda u:not u["long_output"]),
                            ("output >129",lambda u:u["long_output"])]:
            ids=[rid for rid,u in a.items() if pred(u)]
            strata.append(dict(stage=stage,block=block,repeat=rep,stratum=label,offered=len(ids),
                whole_qualified=sum(a[i]["qualified"] for i in ids),interleaved_qualified=sum(b[i]["qualified"] for i in ids),
                rescues=sum(not a[i]["qualified"] and b[i]["qualified"] for i in ids),
                losses=sum(a[i]["qualified"] and not b[i]["qualified"] for i in ids),
                directly_served=sum(b[i]["beneficiary"] for i in ids)))
    return strata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,help="study03 root containing service/ and inputs/")
    parser.add_argument("output",type=Path,help="new output directory; existing outputs are never overwritten")
    parser.add_argument("--raw",type=Path,help="alternate raw directory, default ROOT/layer-service-raw")
    args=parser.parse_args()
    planpath=args.root/"service/calendar.json"
    plan=json.loads(planpath.read_text())
    summaries, windows, traces=trace_summary(args.root,plan)
    runs,users,missing=[],[],[]
    raw=args.raw or args.root/"layer-service-raw"
    for stage in ("development","confirmation","transfer"):
        for case in plan[stage]:
            path=raw/(case["id"]+".json.gz")
            if not path.is_file():
                missing.append(case["id"])
                continue
            summary, us=inspect_run(path,case,traces[case["block"]],digest(planpath))
            runs.append(summary)
            users.extend(us)
    args.output.mkdir(parents=True,exist_ok=False)
    for name,data in [("workload",summaries),("windows",windows),("runs",runs),("offers",users),("matched",matched(users))]:
        write_csv(args.output/(name+".csv"),data)
    status=dict(calendar_sha=digest(planpath),completed=len(runs),missing=missing)
    (args.output/"coverage.json").write_text(json.dumps(status,indent=2)+"\n")
    print(f"{len(windows)} source windows verified; {len(runs)} raw service replays audited; {len(missing)} missing.")

if __name__=="__main__":
    main()
