"""Verify and compare QServe sweeps using the audited runs and their raw ledgers."""

import csv
import gzip
import hashlib
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

sys.path.append(str(Path(__file__).resolve().parents[1]))  # sweep.py imports ../extension.py
from sweep import RATES_BY_SUITE

CATEGORIES = {
    "met": "qualified",
    "gap": "gap_only",
    "first": "first_only",
    "both": "both",
    "rejected": "rejected",
}
METRICS = (
    "joint_pass_pct", "ttft_ms", "worst_gap_ms", "excess_gap_ms", "completion_ms",
    "goodput", "completion_rate", "cut_prompts", "interposed_decodes",
)
CONTRASTS = {
    suite: [((rate, 1024, width), (rate, 1024, 8)) for width in (16, 4)]
    for suite, rate in RATES_BY_SUITE.items()
}


def read_csv(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode())))


def verified_rows(archive, suite):
    prefix = f"{suite}/"
    calendar = json.loads(archive.read(prefix + "service/calendar.json"))[suite]
    runs = read_csv(archive, prefix + f"ledger-audit-{suite}/runs.csv")
    audited_offers = read_csv(archive, prefix + f"ledger-audit-{suite}/scored-offers.csv")
    audit_by_run = defaultdict(dict)
    for row in audited_offers:
        assert row["rid"] not in audit_by_run[row["run"]]
        audit_by_run[row["run"]][row["rid"]] = row
    run_for = {run["run"]: run for run in runs}
    assert len(runs) == len(calendar) == 48
    assert set(run_for) == set(audit_by_run) == {case["id"] for case in calendar}
    jobs = {run["job"] for run in runs}
    receipt = json.loads(archive.read(prefix + "provenance.json"))["receipt"]
    assert jobs == {receipt["job"]} and receipt["device"] == "NVIDIA L40S"

    conditions = defaultdict(dict)
    for case in calendar:
        case_id = case["id"]
        raw_bytes = archive.read(prefix + f"layer-service-raw/{case_id}.json.gz")
        trace_bytes = archive.read(prefix + case["trace"])
        run = run_for[case_id]
        assert hashlib.sha256(raw_bytes).hexdigest() == run["raw_sha"]
        assert hashlib.sha256(trace_bytes).hexdigest() == case["trace_sha"] == run["trace_sha"]
        raw = json.loads(gzip.decompress(raw_bytes))
        assert raw["case"] == case and raw["receipt"] == receipt
        audit = audit_by_run[case_id]
        raw_offers = [offer for offer in raw["offers"] if offer["scored"]]
        assert len(audit) == len(raw_offers) == int(run["offers"]) == 48
        metrics = defaultdict(list)
        outcomes = Counter()
        for offer in raw_offers:
            audited = audit[offer["id"]]
            if not offer["eligible"]:
                assert audited["failure"] == "rejected" and not offer["tokens"]
                outcomes["rejected"] += 1
                continue
            timestamps = [stamp for stamp, token in offer["tokens"]]
            first_ns = timestamps[0] - offer["arrival_ms"] * 1_000_000
            gaps_ns = [end - start for start, end in zip(timestamps, timestamps[1:])]
            worst_ns = max(gaps_ns, default=0)
            first_late = first_ns > 1_000_000_000
            gap_late = worst_ns > 100_000_000
            failure = {(False, False): "met", (True, False): "first",
                       (False, True): "gap", (True, True): "both"}[first_late, gap_late]
            assert audited["failure"] == failure
            assert float(audited["first_ms"]) == first_ns / 1e6
            assert float(audited["gap_ms"]) == worst_ns / 1e6
            outcomes[failure] += 1
            metrics["ttft_ms"].append(first_ns / 1e6)
            metrics["worst_gap_ms"].append(worst_ns / 1e6)
            metrics["excess_gap_ms"].append(sum(max(0, gap - 100_000_000) for gap in gaps_ns) / 1e6)
            metrics["completion_ms"].append((timestamps[-1] - offer["arrival_ms"] * 1_000_000) / 1e6)

        assert all(outcomes[key] == int(run[column]) for key, column in CATEGORIES.items())
        condition = case["arrival_rate"], case["cutoff"], case["piece_layers"]
        unit = case["block"], case["repeat"]
        assert unit not in conditions[condition]
        summary = {name: mean(values) for name, values in metrics.items()}
        for name in ("goodput", "completion_rate", "cut_prompts", "interposed_decodes"):
            summary[name] = float(run[name])
        summary["joint_pass_pct"] = outcomes["met"] * 100 / len(audit)
        conditions[condition][unit] = summary, outcomes, audit

    assert all(len(units) == 16 and len({block for block, _ in units}) == 8 for units in conditions.values())
    return conditions, receipt["job"]


def interval(window_effects):
    rng = random.Random(594041)
    samples = sorted(mean(rng.choices(window_effects, k=len(window_effects))) for _ in range(10_000))
    return [samples[249], samples[9749]]


def summarize(conditions, comparisons):
    arms = []
    for condition, units in conditions.items():
        outcome_counts = Counter()
        for _, outcomes, _ in units.values():
            outcome_counts.update(outcomes)
        arm_means = {name: mean(metrics[name] for metrics, _, _ in units.values()) for name in METRICS}
        arms.append({"condition": condition, "outcomes": outcome_counts, "means": arm_means})

    comparisons_summary = []
    for reference, candidate in comparisons:
        ref, alt = conditions[reference], conditions[candidate]
        assert set(ref) == set(alt)
        effects = defaultdict(lambda: defaultdict(list))
        transitions = Counter()
        mismatches = 0
        for unit in ref:
            baseline_metrics, _, baseline_offers = ref[unit]
            candidate_metrics, _, candidate_offers = alt[unit]
            assert baseline_offers.keys() == candidate_offers.keys()
            for name in METRICS:
                effects[name][unit[0]].append(candidate_metrics[name] - baseline_metrics[name])
            for rid in baseline_offers:
                old, new = baseline_offers[rid], candidate_offers[rid]
                transitions[f"{old['failure']} -> {new['failure']}"] += 1
                mismatches += old["output_sha"] != new["output_sha"]

        metrics = {}
        for name, effect in effects.items():
            window_effects = {window: mean(repeats) for window, repeats in effect.items()}
            metrics[name] = {"mean": mean(window_effects.values()), "ci95": interval(list(window_effects.values()))}
            if name == "joint_pass_pct":
                metrics[name]["per_window"] = window_effects
        comparisons_summary.append({
            "reference": reference,
            "candidate": candidate,
            "token_mismatches": mismatches,
            "failure_transitions": transitions,
            "differences": metrics,
        })
    return {"arms": arms, "paired_comparisons": comparisons_summary}


def analyze(path):
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        statuses = json.loads(archive.read("status.json"))
        results = {}
        for suite, comparisons in CONTRASTS.items():
            if statuses.get(suite, {}).get("exit_code") != 0:
                results[suite] = {"status": statuses.get(suite)}
                continue
            arms, job = verified_rows(archive, suite)
            results[suite] = {"job": job, **summarize(arms, comparisons)}
        return results


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
