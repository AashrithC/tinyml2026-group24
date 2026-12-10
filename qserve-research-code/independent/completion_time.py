"""Retrospective arrival-to-last-host-emission analysis of the primary confirmation arms."""
import argparse
import gzip
import json
from pathlib import Path
from random import Random
from statistics import mean, median

ARMS = ("whole", "interleaved")
MS = 1_000_000


def measured_offers(path):
    with gzip.open(path, "rt") as stream:
        run = json.load(stream)
    result = {}
    for offer in run["offers"]:
        if not offer["scored"]:
            continue
        assert offer["status"] == "complete" and offer["eligible"] and offer["id"] not in result
        events = offer["tokens"]
        assert len(events) == offer["output_tokens"] and len(events) >= 1
        times = [time for time, token in events]
        arrival = round(offer["arrival_ms"] * MS)
        assert arrival <= times[0] and all(a < b for a,b in zip(times, times[1:]))
        gaps = [b-a for a,b in zip(times, times[1:])]
        # Dividing the sum of all gaps at the registered 100-ms boundary is an identity.
        first = times[0] - arrival
        excess = sum(max(0, gap-100*MS) for gap in gaps)
        within = sum(min(gap, 100*MS) for gap in gaps)
        completion = times[-1] - arrival
        assert completion == first + within + excess
        result[offer["id"]] = ((offer["prompt_tokens"], arrival, tuple(t for _,t in events)),
                              dict(completion_ms=completion/MS, first_ms=first/MS,
                                   within_budget_ms=within/MS, excess_ms=excess/MS))
    assert len(result) == 48
    return result


def reconstruct(root):
    raw=root/"layer-service-raw"
    whole=sorted(raw.glob("service-confirmation-*-whole-r1.json.gz"))
    assert len(whole)==12
    blocks={}; seen=set(); paired=[]
    for path in whole:
        code=path.name.split("-")[2]
        rows={arm:[] for arm in ARMS}; prior_ids=None
        for rep in (1,2):
            runs={arm:measured_offers(raw/f"service-confirmation-{code}-{arm}-r{rep}.json.gz") for arm in ARMS}
            ids=set(runs["whole"])
            assert ids==set(runs["interleaved"])
            if prior_ids is None:
                assert not seen.intersection(ids)
                prior_ids=ids; seen.update(ids)
            else:
                assert ids==prior_ids
            for rid in sorted(ids):
                assert runs["whole"][rid][0]==runs["interleaved"][rid][0]
                for arm in ARMS:
                    rows[arm].append(runs[arm][rid][1])
                paired.append(rows["interleaved"][-1]["completion_ms"] - rows["whole"][-1]["completion_ms"])
        blocks[code]={arm:{key:mean(r[key] for r in rows[arm]) for key in rows[arm][0]} for arm in ARMS}
    block_deltas=[v["interleaved"]["completion_ms"]-v["whole"]["completion_ms"] for v in blocks.values()]
    rng=Random(594041)
    draws=sorted(mean(rng.choices(block_deltas,k=12)) for _ in range(10000))
    means={arm:{key:mean(block[arm][key] for block in blocks.values()) for key in next(iter(blocks.values()))[arm]} for arm in ARMS}
    assert len(seen)==576 and len(paired)==1152
    return dict(offers=len(seen),offer_pairs=len(paired),windows=len(blocks),
                means=means,delta_ms=mean(block_deltas),bootstrap_95_ms=[draws[249],draws[9749]],
                pairs_finishing_sooner=sum(v<0 for v in paired),median_paired_delta_ms=median(paired),
                windows_finishing_later=sum(v>0 for v in block_deltas),blocks=blocks)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path); p.add_argument("output",type=Path)
    args=p.parse_args()
    with args.output.open("x") as stream:
        json.dump(reconstruct(args.root),stream,indent=2)
        stream.write("\n")
