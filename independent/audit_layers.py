"""Recompute the layer comparison from the recorded host steps using the standard library."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def table(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def first_diff(left, right):
    assert len(left) == len(right)
    return next((i for i, (a, b) in enumerate(zip(left, right), 1) if a != b), None)


def read_run(path, case, plan, plan_sha, identity):
    with gzip.open(path, "rt") as f:
        run = json.load(f)
    assert run["valid"] and run["case"] == case
    receipt = run["receipt"]
    assert (receipt["job"], receipt["node"]) == (identity["job"], identity["node"])
    assert receipt["plan_sha"] == plan_sha and receipt["source_hashes"] == plan["sources"]
    assert receipt["kv_config"]["INT4_ENABLED"] and receipt["page_size"] == 64
    assert receipt["pages"] == 12000 and receipt["cache_bytes"] == 2228224 * 12000
    empty = {"wait": [], "run": [], "swap": [], "free": 12000}
    assert run["initial"] == run["final"] == empty
    events = {"N": [], "I": []}
    turn_kinds, spans, held_checks = [], [], 0
    last_state = None
    admission = None
    owner_ids = None
    steps = run["steps"]
    for i, step in enumerate(steps):
        before, after = step["before"], step["after"]
        assert last_state is None or last_state == before
        assert not before["swap"] and not after["swap"] and 0 < after["free"] <= 12000
        assert set(before["run"] + before["wait"] + after["run"] + after["wait"]) <= {"I", "N"}
        start, end = step["start"], step["end"]
        assert 0 <= start <= end and (i == 0 or start >= steps[i-1]["end"])
        members = list(step["emitted"])
        kind = step["kind"]
        turn_kinds.append((kind, tuple(members)))
        if kind == "decode":
            assert before["run"] and set(members) == set(before["run"])
        elif kind == "prefill":
            assert members == before["wait"] and len(members) == 1
            if members == ["N"]:
                assert admission is None
                admission = len(events["I"]) - 4
        else:
            assert kind in ("partial", "prefill_end")
            lo, hi = step["span"]
            if not spans:
                assert admission is None and before["wait"] == ["N"]
                admission = len(events["I"]) - 4
                owner_ids = step["owners"]["N"]
            spans.append((i, lo, hi))
            assert step["owners"]["N"] == owner_ids
            assert len(set(owner_ids)) == len(owner_ids) == (case["n"] + 63) // 64
            assert set(owner_ids).isdisjoint(step["owners"].get("I", []))
            if kind == "partial":
                assert not members and "N" not in after["run"] + after["wait"] and hi < 32
            else:
                assert hi == 32 and members == ["N"]
        proof = step["unchanged_suspended_cache"]
        if proof is not None:
            left, right = proof
            assert left == right and len(bytes.fromhex(left)) == 32
            assert left != hashlib.sha256(b"").hexdigest() and members == ["I"]
            held_checks += 1
        for rid, token in step["emitted"].items():
            events[rid].append([end, token])
        last_state = after
    assert last_state == empty and run["events"] == events
    assert len(events["N"]) == 8 and len(events["I"]) == 4 + case["residual"]
    arrival = {"I": 0, "N": events["I"][3][0]}
    assert run["arrivals"] == arrival and admission == case["k"]
    mode = case["mode"]
    expected_spans = {"whole": [], "one": [(0, 32)], "consecutive": [(i, i+8) for i in range(0, 32, 8)],
                      "interleaved": [(i, i+8) for i in range(0, 32, 8)]}
    assert [(lo, hi) for _, lo, hi in spans] == expected_spans[mode]
    for (i, _, _), (j, _, _) in zip(spans, spans[1:]):
        assert turn_kinds[i+1:j] == ([("decode", ("I",))] if mode == "interleaved" else [])
    assert held_checks == (3 if mode == "interleaved" and case["phase"] == "numerics" else 0)
    row = dict(run=case["id"], phase=case["phase"], arm=case["arm"], n=case["n"], residual=case["residual"],
               position=admission, repeat=case["repeat"], job=identity["job"], sha256=sha(path))
    for rid in ("I", "N"):
        times = [t for t, _ in events[rid]]
        row[rid + "_first_ms"] = (times[0] - arrival[rid]) / 1e6
        row[rid + "_max_gap_ms"] = max(b-a for a, b in zip(times, times[1:])) / 1e6
    row["joint"] = all(row[rid+"_first_ms"] <= 1000 and row[rid+"_max_gap_ms"] <= 100 for rid in ("I", "N"))
    row["prearrival_I_qualified"] = (row["I_first_ms"] <= 1000 and
        max(b[0]-a[0] for a,b in zip(events["I"][:3],events["I"][1:4])) <= 100_000_000)
    row["retained_workspace_bytes"] = run["retained"].get("activation_storage", 0)
    row["retained_hidden_bytes"] = run["retained"].get("hidden_storage", 0)
    row["extra_peak_torch_bytes"] = run["peak_extra_torch_allocated"]
    row["max_segment_ms"] = max(((steps[i]["end"]-steps[i]["start"])/1e6 for i,_,_ in spans), default=None)
    row["verified_suspended_cache_checks"] = held_checks
    return row, run


def audit(root, out):
    reg = root/"layers/plan.json"
    plan = read_json(reg)
    for name, expected in plan["sources"].items():
        assert sha(root/name) == expected
    raw = root/"layer-raw"
    ident, = raw.glob("identity-*.json")
    identity = read_json(ident)
    assert identity["upstream"] == "02b2925aa6fa3b92b06316a1524b7f38922cd9c8"
    assert identity["model_revision"] == "2151d7eaf3be6d2a99677f1369b6a8ca503fa729"
    assert identity["model"]["pytorch_model.bin"] == "1807a58fdd1fdcf6525066fdf5dcc2a6bad88361d9e1ee9f9e15a4f2baaf4ca5"
    assert "NVIDIA L40S" in identity["device"]
    cases = {c["id"]: c for phase in ("warm","numerics","pilot","placements") for c in plan[phase]}
    rows, diag = [], {}
    for path in sorted(raw.glob("*.json.gz")):
        case = cases[path.name.removesuffix(".json.gz")]
        row, run = read_run(path, case, plan, sha(reg), identity)
        rows.append(row)
        if case["phase"] == "numerics":
            assert len(run["next_logit_digests"]) == 4
            diag[case["n"], case["arm"]] = run
    comparisons = []
    for n in (513, 2049, 2304):
        for a, b in (("stock0a","stock0b"), ("stock3a","stock3b"), ("stock0a","one"),
                     ("stock0a","consecutive"), ("stock3a","interleaved")):
            x,y = diag[n,a],diag[n,b]
            assert x["input_sha"] == y["input_sha"]
            first = {}
            matched = {}
            for rid in ("I","N"):
                ix = [v[1] for v in x["events"][rid]]
                iy = [v[1] for v in y["events"][rid]]
                first[rid] = first_diff(ix, iy)
                matched[rid] = sum(v == w for v,w in zip(ix,iy))
            z1,z2 = x["next_logit_digests"],y["next_logit_digests"]
            comparisons.append(dict(n=n,left=a,right=b,first_I_id_difference=first["I"],first_N_id_difference=first["N"],
                matched_I_ids=matched["I"],matched_N_ids=matched["N"],matched_logit_vectors=sum(u==v for u,v in zip(z1,z2)),
                first_logit_difference=first_diff(z1,z2),passed=first["I"] is None and first["N"] is None and z1==z2))
    numeric_pass = all(c["passed"] for c in comparisons)
    assert read_json(raw/"numerical-gate.json")["passed"] == numeric_pass
    expected = plan["warm"] + plan["numerics"]
    if numeric_pass:
        expected += plan["pilot"]
        pilots = [r for r in rows if r["phase"]=="pilot" and r["arm"]=="interleaved"]
        assert len(pilots)==3
        pilot_pass = all(r["joint"] for r in pilots)
        assert read_json(raw/"pilot-gate.json")["interleaved_all_qualified"] == pilot_pass
        if pilot_pass:
            expected += plan["placements"]
    assert {c["id"] for c in expected} == {r["run"] for r in rows}
    out.mkdir(parents=True,exist_ok=True)
    table(out/"numerical-comparisons.csv",comparisons)
    table(out/"layer-runs.csv",rows)
    print(json.dumps(dict(job=identity["job"],runs=len(rows),numerical_pass=numeric_pass,
                          comparisons_passed=sum(r["passed"] for r in comparisons))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    audit(args.root, args.out)
