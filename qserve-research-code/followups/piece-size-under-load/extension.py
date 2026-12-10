"""Prepare, run, and summarize the QServe cutoff and prefill timing experiments."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import shutil
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, median

PAGES = 12_000
CUTOFFS = (1536, 1024)
PROMPT_LENGTHS = (128, 512, 1024, 1536, 2304, 4096)
TIMING_BLOCKS = 12
TIMING_REPEATS = 5
WINDOW_SIZE = 112
TRACE_SHA = "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8"
SMALL_PROMPT = " A conversation about mathematics and computing."


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def archived_inputs(bundle):
    checksums = dict(line.split("  ", 1)[::-1]
                     for line in bundle.read("SHA256SUMS").decode().splitlines())

    def read(name):
        contents = bundle.read(name)
        require(digest(contents) == checksums[name], f"Archive checksum failed for {name}")
        return contents

    return read


def trace_rows(source, first):
    origin = source[first - 1][0]
    rows = []
    for index, (stamp, prompt, reply) in enumerate(source[first - 1:first - 1 + WINDOW_SIZE]):
        elapsed_us = (stamp - origin) // timedelta(microseconds=1)
        rows.append(dict(id=f"azure-{first + index}", arrival_ms=(elapsed_us + 500) // 1000,
                         prompt_tokens=prompt, output_tokens=reply, scored=32 <= index < 80,
                         eligible=prompt < 8192 and prompt + reply <= 8192))
    return rows


def fresh_windows(source, excluded):
    """Select 8 windows spread across the trace using source offsets only."""
    eligible_starts = []
    blocked_count = sum(rid in excluded for rid in range(1, WINDOW_SIZE + 1))
    final_start = len(source) - WINDOW_SIZE + 1
    for first in range(1, final_start + 1):
        if blocked_count == 0:
            eligible_starts.append(first)
        blocked_count -= first in excluded
        blocked_count += first + WINDOW_SIZE in excluded
    for stratum in range(8):
        lo = len(source) * stratum // 8 + 1
        hi = len(source) * (stratum + 1) // 8
        midpoint = (lo + hi - WINDOW_SIZE + 1) / 2
        choices = [n for n in eligible_starts if lo <= n <= hi - WINDOW_SIZE + 1]
        require(choices, f"No unexposed complete window in stratum {stratum + 1}")
        yield min(choices, key=lambda n: (abs(n - midpoint), n))


def prepare(archive, destination):
    # Reuse exactly the existing replay, layer adapter, and ledger auditor.
    with zipfile.ZipFile(archive) as bundle:
        read = archived_inputs(bundle)
        source_bytes = read("inputs/azure-conversation.csv")
        require(digest(source_bytes) == TRACE_SHA, "Unexpected Azure trace revision")
        source = [(datetime.fromisoformat(row["TIMESTAMP"][:-1]), int(row["ContextTokens"]),
                   int(row["GeneratedTokens"])) for row in csv.DictReader(source_bytes.decode().splitlines())]
        excluded = set()
        windows = {"calibration": {}, "fresh": {}}
        for name in sorted(bundle.namelist()):
            if not (name.startswith("service/traces/") and name.endswith(".json")):
                continue
            data = read(name)
            rows = json.loads(data)
            excluded.update(int(row["id"][6:]) for row in rows if row["id"].startswith("azure-"))
            if Path(name).stem.startswith("calibration-"):
                windows["calibration"][Path(name).stem] = data
        require(len(windows["calibration"]) == 4, "Missing the archived calibration windows")
        for index, first in enumerate(fresh_windows(source, excluded), 1):
            rows = trace_rows(source, first)
            require(len(rows) == WINDOW_SIZE and not excluded.intersection(range(first, first + WINDOW_SIZE)),
                    "Fresh selection overlaps prior windows")
            excluded.update(range(first, first + WINDOW_SIZE))
            windows["fresh"][f"fresh-{index:02d}"] = (json.dumps(rows, indent=2) + "\n").encode()

        staged_service = destination / "service"
        staged_service.mkdir(parents=True, exist_ok=True)
        replay = read("service/replay.py").decode()
        replay = change_once(replay, "head_length, room):", "head_length, room, cutoff=1536):")
        replay = change_once(replay, "head_length>=1536", "head_length>=cutoff")
        replay = change_once(replay, "n,len(incumbents)<capacity)",
                             'n,len(incumbents)<capacity,case.get("cutoff",1536))')
        (staged_service / "replay.py").write_text(replay)
        (staged_service / "service_prompt.py").write_bytes(read("service/service_prompt.py"))
        audit = change_once(read("service/audit.py").decode(), '["prompt_tokens"]>=1536',
                            '["prompt_tokens"]>=c.get("cutoff",1536)')
        (staged_service / "audit.py").write_text(audit)

    calendar = {}
    manifest = []
    rng = random.Random(5941024)
    for stage, named_traces in windows.items():
        calendar[stage] = []
        for block, data in named_traces.items():
            trace = Path("service/traces") / f"{block}.json"
            path = destination / trace
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            rows = json.loads(data)
            order = rng.sample(CUTOFFS, len(CUTOFFS))
            repeats = [order] if stage == "calibration" else [order, order[::-1]]
            for repeat, pair in enumerate(repeats, 1):
                for cutoff in pair:
                    calendar[stage].append(dict(id=f"{block}-r{repeat}-cutoff{cutoff}", stage=stage,
                                                block=block, repeat=repeat, arm="interleaved",
                                                cutoff=cutoff, trace=trace.as_posix(), trace_sha=digest(data)))
            manifest.append(dict(stage=stage, block=block, first=rows[0]["id"], last=rows[-1]["id"],
                                 scored=sum(r["scored"] for r in rows),
                                 eligible_in_new_band=sum(r["eligible"] and 1024 <= r["prompt_tokens"] < 1536
                                                          for r in rows),
                                 arrival_span_ms=rows[-1]["arrival_ms"]))
    write_json(staged_service / "calendar.json", calendar)
    write_json(destination / "window-manifest.json", manifest)
    return manifest


def change_once(source, old, new):
    require(source.count(old) == 1, f"Expected exactly one archived source anchor: {old}")
    return source.replace(old, new, 1)


def benchmark_prefill(engine, ctx, modules, torch, result):
    """Compare identically rebuilt stock and patched writers in one engine on one GPU."""
    import time
    from omniserve import SamplingParams

    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, stop_token_ids=[])
    phrase = engine.tokenizer.encode(SMALL_PROMPT, add_special_tokens=False)
    prompts = {length: (phrase * ((length + len(phrase) - 1) // len(phrase)))[:length]
               for length in PROMPT_LENGTHS}
    free = engine.scheduler.block_manager.get_retrieval_num_free_gpu_blocks
    start_event = torch.cuda.Event(enable_timing=True)
    stop_event = torch.cuda.Event(enable_timing=True)

    def one(length, request_id):
        require(free() == PAGES and not engine.has_unfinished_requests(), "Dirty engine before timing")
        require(engine.add_request(request_id, None, params, prompt_token_ids=prompts[length]),
                "Timing prompt rejected")
        torch.cuda.synchronize()
        start_event.record()
        start_ns = time.perf_counter_ns()
        engine.step()
        stop_event.record()
        stop_event.synchronize()
        end_ns = time.perf_counter_ns()
        batch = engine.scheduler_outputs
        require(batch.prompt_run and not batch.ignored_seq_groups and
                [g.request_id for g in batch.scheduled_seq_groups] == [request_id],
                "Timing step was not a single native prefill")
        group, = batch.scheduled_seq_groups
        seq, = group.get_seqs()
        token = int(seq.get_last_token_id())
        require(seq.get_output_len() == 1, "Timed pass did not produce exactly one token")
        engine.abort_request(request_id)
        require(free() == PAGES and not engine.has_unfinished_requests(), "Pages did not drain after timing")
        return dict(wall_ms=(end_ns - start_ns) / 1e6, cuda_ms=start_event.elapsed_time(stop_event),
                    first_token=token)

    rng = random.Random(5940003)
    initial_orders = {n: rng.sample(["rebuilt", "owner"], 2) for n in PROMPT_LENGTHS}
    for n in PROMPT_LENGTHS:
        for arm in initial_orders[n]:
            ctx.fused_attention_fine_grained_dense = modules[arm]
            for repeat in range(3):
                one(n, f"warm-timing-{n}-{arm}-{repeat}")
    observations = []
    for block in range(TIMING_BLOCKS):
        for n in rng.sample(PROMPT_LENGTHS, len(PROMPT_LENGTHS)):
            order = initial_orders[n][::(-1 if block % 2 else 1)]
            for arm in order:
                ctx.fused_attention_fine_grained_dense = modules[arm]
                for repeat in range(TIMING_REPEATS):
                    case_id = f"timing-{block}-{n}-{arm}-{repeat}"
                    observations.append(dict(block=block, prompt_tokens=n, arm=arm, repeat=repeat,
                                             **one(n, case_id)))
        print(f"Prefill timing block {block + 1}/{TIMING_BLOCKS}", flush=True)
        write_json(result / "prefill-raw.json", observations)


def bootstrap(values, statistic=mean):
    rng = random.Random(594041)
    samples = sorted(statistic(rng.choices(values, k=len(values))) for _ in range(10_000))
    return [samples[249], samples[9749]]


def summarize_prefill(observations):
    by_case = defaultdict(list)
    for sample in observations:
        by_case[sample["prompt_tokens"], sample["block"], sample["arm"]].append(sample)
    report = []
    for n in PROMPT_LENGTHS:
        rows = {arm: [by_case[n, i, arm] for i in range(TIMING_BLOCKS)]
                for arm in ("rebuilt", "owner")}
        require(all(len(samples) == TIMING_REPEATS for blocks in rows.values() for samples in blocks),
                "Missing prefill timing samples")
        token_choices = {x["first_token"] for blocks in rows.values() for block in blocks for x in block}
        summary = dict(prompt_tokens=n, observations_per_arm=TIMING_BLOCKS * TIMING_REPEATS,
                       first_token_agrees=len(token_choices) == 1)
        for unit in ("wall_ms", "cuda_ms"):
            baseline = [median(x[unit] for x in block) for block in rows["rebuilt"]]
            patched = [median(x[unit] for x in block) for block in rows["owner"]]
            effects = [100 * (b / a - 1) for a, b in zip(baseline, patched)]
            summary[unit] = dict(stock_median=median(baseline), patched_median=median(patched),
                                 patched_delta_percent=median(effects),
                                 paired_block_ci95=bootstrap(effects, median))
        report.append(summary)
    return report


def replay_results(result, calendar):
    def score(raw):
        rows = {}
        for row in raw["offers"]:
            if not row["scored"]:
                continue
            times = [t / 1e6 for t, _ in row["tokens"]]
            gaps = [b - a for a, b in zip(times, times[1:])]
            first = times[0] - row["arrival_ms"] if times else None
            worst = max(gaps, default=0) if times else None
            rows[row["id"]] = dict(qualified=first is not None and first <= 1000 and worst <= 100,
                                   ttft_ms=first, worst_gap_ms=worst,
                                   excess_gap_ms=sum(max(0, g - 100) for g in gaps) if times else None,
                                   completion_ms=times[-1] - row["arrival_ms"] if times else None,
                                   tokens=[t for _, t in row["tokens"]])
        return rows

    reports = {}
    for stage, plan in calendar.items():
        pairs = defaultdict(dict)
        for case in plan:
            with gzip.open(result / "layer-service-raw" / (case["id"] + ".json.gz"), "rt") as stream:
                raw = json.load(stream)
            pairs[case["block"], case["repeat"]][case["cutoff"]] = score(raw)
        by_block = defaultdict(list)
        by_pair = []
        for (block, repeat), pair in pairs.items():
            original, lowered = (pair[n] for n in CUTOFFS)
            require(original.keys() == lowered.keys() and len(original) == 48, "Mismatched replay offers")
            row = dict(block=block, repeat=repeat)
            row["qualified_1536"] = sum(o["qualified"] for o in original.values())
            row["qualified_1024"] = sum(o["qualified"] for o in lowered.values())
            row["qualified_pp"] = (row["qualified_1024"] - row["qualified_1536"]) * 100 / len(original)
            row["output_token_mismatches"] = sum(original[r]["tokens"] != lowered[r]["tokens"] for r in original)
            for key in ("ttft_ms", "worst_gap_ms", "excess_gap_ms", "completion_ms"):
                eligible = [r for r in original if original[r][key] is not None]
                require(all(lowered[r][key] is not None for r in eligible), "Replay eligibility changed")
                row[f"{key}_1536"] = mean(original[r][key] for r in eligible)
                row[f"{key}_1024"] = mean(lowered[r][key] for r in eligible)
                row[f"{key}_delta"] = mean(lowered[r][key] - original[r][key] for r in eligible)
            by_block[block].append(row)
            by_pair.append(row)
        report = {}
        for key in ("qualified_pp", "ttft_ms_delta", "worst_gap_ms_delta", "excess_gap_ms_delta",
                    "completion_ms_delta"):
            window_deltas = [mean(row[key] for row in rows) for rows in by_block.values()]
            report[key] = dict(mean=mean(window_deltas))
            if stage == "fresh":
                report[key]["paired_window_ci95"] = bootstrap(window_deltas)
        reports[stage] = dict(summary=report, pairs=by_pair)
    return reports


def run(model, inputs, working, result, *, sweep=None):
    import importlib.util
    import torch
    sys.path[:0] = [str(working / "src"), str(working / "writer"), str(working / "service")]
    from probe import variants
    from replay import setup

    def load_from(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    service = load_from("extension_service_replay", working / "service/replay.py")
    audit = load_from("extension_service_audit", working / "service/audit.py")
    result.mkdir(parents=True, exist_ok=True)
    shutil.copytree(inputs / "service", result / "service")
    shutil.copyfile(inputs / "window-manifest.json", result / "window-manifest.json")
    calendar_path = result / "service/calendar.json"
    calendar = json.loads(calendar_path.read_text())
    raw = result / "layer-service-raw"
    raw.mkdir()
    ctx, modules = variants()
    engine, meta = setup(str(model), "kv4", PAGES)
    require(torch.__version__ == "2.2.0+cu121" and torch.cuda.get_device_capability() == (8, 9),
            "Unexpected GPU software or architecture")
    require(meta["kv_config"] == {"INT4_ENABLED": True, "ZEROS_ENABLED": True}, "Wrong KV path")
    build_data = {arm: json.loads((working / "writer-build" / arm / "build.json").read_text())
                  for arm in ("rebuilt", "owner")}
    require(build_data["rebuilt"]["header"] != build_data["owner"]["header"],
            "The two CUDA builds have the same source header")
    require(all(build_data["rebuilt"][k] == build_data["owner"][k]
                for k in ("arch", "revision", "compiled_sources")), "The writer builds do not match")
    receipt = dict(meta, job=os.environ.get("MODAL_TASK_ID", result.name),
                   calendar=digest(calendar_path.read_bytes()),
                   writer=build_data["owner"]["binary"])
    write_json(result / "provenance.json", dict(receipt=receipt, builds=build_data))
    with torch.inference_mode():
        if sweep is None:
            benchmark_prefill(engine, ctx, modules, torch, result)
            write_json(result / "prefill-summary.json",
                       summarize_prefill(json.loads((result / "prefill-raw.json").read_text())))
        ctx.fused_attention_fine_grained_dense = modules["owner"]
        warm = dict(id="warm-replay", arm="whole", stage="warm")
        service.run(engine, [dict(id="warm", prompt_tokens=128, output_tokens=4, arrival_ms=0,
                                  eligible=True, scored=False)], warm, receipt, raw)
        stages = calendar if sweep is None else (sweep,)
        for stage in stages:
            cases = calendar[stage]
            for case in cases:
                data = (result / case["trace"]).read_bytes()
                require(digest(data) == case["trace_sha"], "Workload trace changed")
                service.run(engine, json.loads(data), case, receipt, raw)
            audit.inspect(result, [stage], result / f"ledger-audit-{stage}")
            if sweep is None:
                write_json(result / f"{stage}-summary.json", replay_results(result, {stage: cases})[stage])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("working", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    run(args.model, args.inputs, args.working, args.result)
