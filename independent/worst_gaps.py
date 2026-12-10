"""Locate each scored request's worst gap in its executed service ledger."""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path


def classify(spans, whole_lengths):
    if spans and whole_lengths:
        return 'layer and whole'
    if spans:
        return 'layer group'
    if whole_lengths:
        return 'whole at or above threshold' if max(whole_lengths)>=1536 else 'whole below threshold'
    return 'decoding only'


def analyze(root, registered, out):
    with registered.open(newline='') as f:
        regs={(u['run'],u['rid']):u for u in csv.DictReader(f)}
    runids=sorted({k[0] for k in regs});results=[]
    for rid in runids:
        with gzip.open(root/'layer-service-raw'/(rid+'.json.gz'),'rt') as f:
            d=json.load(f)
        case=d['case']
        if case['stage']=='smoke':
            continue
        steps=d['steps'];offers={r['id']:r for r in d['offers']};events={r:[] for r in offers}
        for i,s in enumerate(steps):
            for who in s['emitted']:
                events[who].append(i)
        for who,off in offers.items():
            if not off['scored'] or not off['eligible']:
                continue
            r=regs[rid,who];idx=events[who]
            assert [steps[i]['end'] for i in idx]==[v[0] for v in off['tokens']]
            if len(idx)<2:
                assert float(r['gap_ms'])==0
                continue
            gaps=[steps[b]['end']-steps[a]['end'] for a,b in zip(idx,idx[1:])]
            worst=max(gaps)
            assert float(r['gap_ms'])==worst/1e6
            if worst<=100_000_000:
                continue
            j=gaps.index(worst);lo,hi=idx[j:j+2];inside=steps[lo+1:hi+1]
            whole=[s for s in inside if s['kind']=='prefill'];spans=[s for s in inside if s['span']]
            lengths=[offers[q]['prompt_tokens'] for s in whole for q in s['members']]
            work=sum(s['end']-s['start'] for s in inside)
            prompt_time=sum(s['end']-s['start'] for s in whole+spans)
            decode_time=sum(s['end']-s['start'] for s in inside if s['kind']=='decode')
            assert work==prompt_time+decode_time and 0<=work<=worst
            durations=[s['end']-s['start'] for s in whole+spans]
            prompt_execution=[q for s in whole+spans for q in s['members']]
            results.append(dict(stage=case['stage'],block=case['block'],arm=case['arm'],repeat=case['repeat'],run=rid,
                request=who,classification=classify(spans,lengths),failure=r['failure'],gap_ms=worst/1e6,
                previous_token=j+1,first_step=lo+1,last_step=hi,whole_steps=len(whole),layer_steps=len(spans),
                largest_incoming_prompt=max((offers[q]['prompt_tokens'] for q in prompt_execution),default=0),
                max_prompt_call_ms=max(durations,default=0)/1e6,prompt_ms=prompt_time/1e6,decode_ms=decode_time/1e6,
                between_calls_ms=(worst-work)/1e6))
    out.mkdir(parents=True,exist_ok=False)
    with (out/'requests.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    counts=Counter((r['stage'],r['arm'],r['repeat'],r['classification'],r['max_prompt_call_ms']>100) for r in results)
    with (out/'classes.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['stage','arm','repeat','worst_gap_contains','individual_prompt_call_over_100ms','scored_users']);w.writerows([*k,v] for k,v in sorted(counts.items()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('registered',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();analyze(a.root,a.registered,a.output)
