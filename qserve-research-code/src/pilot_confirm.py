"""Engine-boundary pilot for single-GPU QServe. Python 3.10+."""
import argparse
import hashlib
import json
import math
import os
import time
from collections import deque
from pathlib import Path

UPSTREAM = "02b2925aa6fa3b92b06316a1524b7f38922cd9c8"


def load_trace(path):
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("trace must contain a nonempty list")
    seen = set()
    for row in rows:
        rid = row["id"]
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ValueError("request IDs must be unique, nonempty strings")
        seen.add(rid)
        if row.get("collision_role") not in (None, "stream", "probe"):
            raise ValueError(f"invalid collision_role for {rid}")
        for key in ("arrival_ms", "prompt_tokens", "output_tokens"):
            if type(row[key]) is not int or row[key] < int(key != "arrival_ms"):
                raise ValueError(f"invalid {key} for {rid}")
    return sorted(rows, key=lambda row: row["arrival_ms"])


def run_trace(engine, trace, submit, clock=time.monotonic_ns, sleep=time.sleep, *, max_seconds=120, policy=None):
    pending = deque(trace)
    ledger = {r["id"]: dict(r, token_ns=[], status="pending") for r in trace}
    steps = []
    previous_kind = None
    started = clock()
    while pending or engine.has_unfinished_requests():
        elapsed = clock() - started
        if elapsed > max_seconds * 1e9:
            for row in ledger.values():
                if row["status"] in ("queued", "pending"):
                    row["status"] = "unfinished"
            break
        while pending and pending[0]["arrival_ms"] * 1_000_000 <= elapsed:
            row = pending.popleft()
            arrived = row["arrival_ms"] / 1000 + started / 1e9
            accepted = submit(row, arrived)
            ledger[row["id"]]["status"] = "queued" if accepted else "rejected"
        if not engine.has_unfinished_requests():
            if pending:
                sleep(min(1, max(0, (pending[0]["arrival_ms"] * 1_000_000 - (clock() - started)) / 1e9)))
            continue
        scheduler = engine.scheduler
        waiting_head = scheduler.waiting[0].request_id if scheduler.waiting else None
        running_count = len(scheduler.running)
        begin = clock() - started
        if policy is None:
            admission = {"reason": "stock"}
            engine_begin = begin
            engine.step()
            end = clock() - started
        else:
            with policy.step(scheduler, ledger, begin, previous_kind) as admission:
                engine_begin = clock() - started
                engine.step()
                end = clock() - started
        batch = engine.scheduler_outputs
        kind = "prefill" if batch.prompt_run else "decode"
        ids = []
        prefill_tokens = 0
        for group in batch.scheduled_seq_groups:
            row = ledger[group.request_id]
            seq, = group.get_seqs()
            if seq.get_output_len() != len(row["token_ns"]) + 1:
                raise RuntimeError(f"missing or duplicate output at {group.request_id}")
            if batch.prompt_run:
                # A recomputed prompt also contains its previously emitted tokens.
                prefill_tokens += row["prompt_tokens"] + len(row["token_ns"])
            row["token_ns"].append(end)
            ids.append(group.request_id)
            if group.is_finished():
                row["output_ids"] = list(seq.get_output_token_ids())
                row["status"] = "complete" if seq.get_output_len() == row["output_tokens"] else "short"
        for group in batch.ignored_seq_groups:
            ledger[group.request_id]["status"] = "ignored"
        if ids:
            previous_kind = kind
        steps.append(dict(start_ns=begin, engine_start_ns=engine_begin, end_ns=end, kind=kind,
                          admission=admission, running_count_before=running_count,
                          waiting_head_before=waiting_head, prefill_tokens=prefill_tokens,
                          request_ids=ids, free_pages=engine.scheduler.block_manager.get_retrieval_num_free_gpu_blocks(),
                          waiting=[g.request_id for g in engine.scheduler.waiting]))
    elapsed = clock() - started
    if any(row["status"] in ("queued", "pending") for row in ledger.values()):
        raise RuntimeError("engine drained with unaccounted requests")
    return list(ledger.values()), steps, elapsed


def warm_up(engine, trace, submit, **replay_options):
    free_pages = engine.scheduler.block_manager.get_retrieval_num_free_gpu_blocks
    before = free_pages()
    rows, _, _ = run_trace(engine, trace, submit, **replay_options)
    if any(row["status"] == "unfinished" for row in rows) or engine.has_unfinished_requests():
        raise RuntimeError("warmup trace did not drain")
    if free_pages() != before:
        raise RuntimeError("warmup trace did not release all its pages")


def probe_collision(rows, steps):
    streams = [row for row in rows if row.get("collision_role") == "stream"]
    probes = {row["id"] for row in rows if row.get("collision_role") == "probe"}
    if not streams or not probes:
        return {"status": "not_configured"}
    for step in steps:
        admitted = [rid for rid in step["request_ids"] if rid in probes]
        if step["kind"] == "prefill" and admitted:
            break
    else:
        return {"status": "inconclusive", "reason": "no probe prefill"}

    gaps = {}
    for row in streams:
        before = next((t for t in reversed(row["token_ns"]) if t <= step["start_ns"]), None)
        after = next((t for t in row["token_ns"] if t >= step["end_ns"]), None)
        # A stream admitted in the probe batch has no preceding emitted token for this collision.
        gap_ms = (after - before) / 1e6 if before is not None and after is not None else None
        gaps[row["id"]] = dict(before_ns=before, after_ns=after, gap_ms=gap_ms)
    bracketed = all(gap["gap_ms"] is not None for gap in gaps.values())
    return dict(status="observed" if bracketed else "inconclusive", probe_ids=admitted,
                prefill_start_ns=step["start_ns"], prefill_end_ns=step["end_ns"], streams=gaps)


def metrics(rows, elapsed_ns):
    passed = 0
    for row in rows:
        times = row["token_ns"]
        row["ttft_ms"] = (times[0] - row["arrival_ms"] * 1_000_000) / 1e6 if times else None
        row["max_gap_ms"] = max((b-a for a, b in zip(times, times[1:])), default=0) / 1e6 if times else None
        row["met_targets"] = (row["status"] == "complete" and row["ttft_ms"] <= 1000
                              and row["max_gap_ms"] <= 100)
        passed += int(row["met_targets"])
    return dict(offered=len(rows), qualified=passed, joint_fraction=passed / len(rows),
                engine_goodput_rps=passed / (elapsed_ns / 1e9) if elapsed_ns else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--model", required=True, help="Local QServe checkpoint directory")
    p.add_argument("--precision", choices=["w4a8kv4", "w4a8kv8"], required=True)
    p.add_argument("--pages", type=int, required=True)
    p.add_argument("--group-size", choices=[-1, 128], type=int, required=True)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--policy", choices=["stock", "fixed", "alternate", "singleton", "slack"], default="stock")
    p.add_argument("--active-cap", type=int, help="Active sequence cap for the fixed policy")
    p.add_argument("--prefill-ms", type=float, help="Calibrated singleton prefill estimate for slack")
    p.add_argument("--decode-ms", type=float, help="Calibrated decode step estimate for slack")
    p.add_argument("--max-seconds", type=int, default=120, help="Stop between steps at this trace deadline")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    trace = load_trace(args.trace)
    if min(args.pages, args.max_num_seqs, args.max_seconds) < 1:
        p.error("pages, max-num-seqs and max-seconds must be positive")
    policy_config = dict(active_cap=args.active_cap, prefill_ms=args.prefill_ms, decode_ms=args.decode_ms,
                         ttft_ms=1000, gap_ms=100)
    policy = None
    if args.policy == "stock":
        if any(value is not None for value in (args.active_cap, args.prefill_ms, args.decode_ms)):
            p.error("stock uses no policy parameters")
    else:
        from policies import AdmissionPolicy
        try:
            policy = AdmissionPolicy(args.policy, **policy_config)
        except ValueError as exc:
            p.error(str(exc))
        if args.active_cap is not None and args.active_cap > args.max_num_seqs:
            p.error("active-cap exceeds max-num-seqs")
    if args.output.exists():
        p.error("output already exists")
    max_prompt = max(row["prompt_tokens"] for row in trace)
    os.environ.update(NUM_RETRIEVAL_GPU_PAGE_BLOCKS=str(args.pages), NUM_STREAMING_GPU_PAGE_BLOCKS="0",
                      DECODING_SIMULATION_LENGTH="0", CHUNK_PREFILL_SIZE=str(max(8192, max_prompt)))
    from omniserve import EngineArgs, LLMEngine, SamplingParams
    import torch
    if not torch.cuda.is_available():
        p.error("requires CUDA for engine measurements")
    engine = LLMEngine.from_engine_args(EngineArgs(
        model=args.model, quant_path=args.model, precision=args.precision, group_size=args.group_size,
        ifb_mode=True, kv_quant_granularity="fine_grained", sparse_decode_mode=0,
        chunk_prefill_size=max(8192, max_prompt), max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=max(262144, sum(r["prompt_tokens"] for r in trace))))
    # Synthetic token IDs keep tokenization and sampling of workloads outside the timed loop.
    phrase = engine.tokenizer.encode(" A conversation about mathematics and computing.", add_special_tokens=False)
    prompts = {}
    params = {}
    for row in trace:
        n = row["prompt_tokens"]
        if n + row["output_tokens"] > engine.model_config.max_model_len:
            p.error(f"{row['id']} exceeds the engine context window")
        prompts[row["id"]] = (phrase * math.ceil(n / len(phrase)))[:n]
        params[row["id"]] = SamplingParams(temperature=0, max_tokens=row["output_tokens"],
                                           ignore_eos=True, stop_token_ids=[])

    def submit(row, arrived):
        rid = row["id"]
        return engine.add_request(rid, None, params[rid], prompt_token_ids=prompts[rid], arrival_time=arrived)

    cache = engine.driver_worker.cache_engine
    cache_bytes = sum(t.numel() * t.element_size() for layer in cache.layer_cache_engines
                      for part in layer for t in part.gpu_cache)
    blocks = engine.scheduler.block_manager
    free_before = blocks.get_retrieval_num_free_gpu_blocks()
    if free_before != args.pages or cache_bytes <= 0:
        raise RuntimeError("actual cache allocation differs from requested configuration")
    warm_up(engine, trace, submit, max_seconds=args.max_seconds, policy=policy)

    # Observe the decision the stock allocator actually made, including head-of-line blocking.
    allocation = blocks.can_allocate
    decisions = []

    def observe(group, *values):
        status = allocation(group, *values)
        if status.name != "OK":
            decisions.append(dict(id=group.request_id, decision=status.name,
                                  at_free_pages=blocks.get_retrieval_num_free_gpu_blocks()))
        return status
    blocks.can_allocate = observe
    rows, steps, duration = run_trace(engine, trace, submit, max_seconds=args.max_seconds, policy=policy)
    report = dict(boundary="engine_step_return", upstream_target=UPSTREAM, gpu=torch.cuda.get_device_name(0),
                  torch_version=torch.__version__, cuda_version=torch.version.cuda,
                  model=args.model, precision=args.precision, group_size=args.group_size,
                  max_num_seqs=args.max_num_seqs, pages=args.pages, cache_bytes=cache_bytes,
                  policy=args.policy, policy_config=policy_config,
                  page_tokens=engine.cache_config.block_size, trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),
                  duration_ns=duration, max_seconds=args.max_seconds, summary=metrics(rows, duration),
                  requests=rows, steps=steps, allocation_decisions=decisions,
                  first_probe_collision=probe_collision(rows, steps))
    with args.output.open("x") as out:
        json.dump(report, out)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
