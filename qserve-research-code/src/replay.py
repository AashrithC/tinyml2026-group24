"""One initialized QServe worker used only for specified studies with fixed precision and pages."""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from guard import on_native_refusal
from pilot_confirm import metrics, run_trace

PAGE_BYTES = {"kv4": 2228224, "kv8": 4325376}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class StepObserver:
    def __init__(self, engine, guard, detailed):
        from omniserve.sequence import SequenceStatus
        self.running_status = SequenceStatus.RUNNING
        self.scheduler = engine.scheduler
        self.manager = self.scheduler.block_manager
        self.pool = self.manager.retrieval_blockspace_manager
        assert self.scheduler.ifb_mode and not self.manager.sparse_kv_cache_enabled
        assert not self.pool.streaming_enabled and self.pool.block_size == 64
        self.exact = guard == "exact"
        self.detailed = detailed

    def __enter__(self):
        self.original_check = self.pool.can_append_slot
        self.original_append = self.pool.append_slot
        self.original_preempt = self.scheduler._preempt_by_recompute
        self.pool.can_append_slot = self.check
        if self.detailed:
            self.pool.append_slot = self.append
        self.scheduler._preempt_by_recompute = self.preempt
        return self

    def __exit__(self, *exc):
        self.pool.can_append_slot = self.original_check
        if self.detailed:
            self.pool.append_slot = self.original_append
        self.scheduler._preempt_by_recompute = self.original_preempt

    @contextmanager
    def step(self, scheduler, ledger, elapsed_ns, previous_kind):
        self.record = {"refusals": [], "preemptions": []}
        self.allowed = {}
        if self.detailed:
            self.record["private_state"] = [
                [g.request_id, list(g.get_seqs()[0].get_output_token_ids()),
                 [b.block_number for b in self.pool.block_tables[g.get_seqs()[0].seq_id]]]
                for g in scheduler.running]
        assert not scheduler.swapped
        yield self.record
        assert not self.allowed

    def check(self, group):
        if self.original_check(group):
            return True
        fits, seq, table = on_native_refusal(group, self.pool, self.running_status)
        assert seq is not None and table, "unsupported group in measured experiment"
        free = self.pool.gpu_allocator.get_num_free_blocks()
        assert free == 0
        row = [group.request_id, free, len(seq.logical_token_blocks), len(table), table[-1].ref_count, fits]
        self.record["refusals"].append(row)
        if self.exact and fits and self.detailed:
            self.allowed[seq.seq_id] = (row, table[-1].block_number)
        return self.exact and fits

    def append(self, seq):
        result = self.original_append(seq)
        witness = self.allowed.pop(seq.seq_id, None)
        if witness:
            row, last_block = witness
            table = self.pool.block_tables[seq.seq_id]
            assert result is None and len(table) == row[3] and table[-1].block_number == last_block
            assert self.pool.gpu_allocator.get_num_free_blocks() == row[1]
            row.append("zero allocations; same private tail")
        return result

    def preempt(self, group):
        seq, = group.get_seqs(status=self.running_status)
        self.record["preemptions"].append([group.request_id, seq.get_output_len(),
                                          len(self.pool.block_tables[seq.seq_id])])
        return self.original_preempt(group)


def setup(model, precision, pages):
    os.environ.update(NUM_RETRIEVAL_GPU_PAGE_BLOCKS=str(pages), NUM_STREAMING_GPU_PAGE_BLOCKS="0",
                      DECODING_SIMULATION_LENGTH="0", CHUNK_PREFILL_SIZE="8192")
    from omniserve import EngineArgs, LLMEngine
    import torch
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S"
    e = LLMEngine.from_engine_args(EngineArgs(model=model, quant_path=model, precision="w4a8"+precision,
        group_size=128, ifb_mode=True, kv_quant_granularity="fine_grained", sparse_decode_mode=0,
        chunk_prefill_size=8192, max_num_seqs=64, max_num_batched_tokens=262144))
    tensors = sum(t.numel()*t.element_size() for layer in e.driver_worker.cache_engine.layer_cache_engines
                  for pool in layer for t in pool.gpu_cache)
    kv = e.driver_worker.model_runner.kv_cache_config
    assert tensors == pages*PAGE_BYTES[precision] and kv["INT4_ENABLED"] == (precision=="kv4")
    assert e.cache_config.block_size == 64 and e.scheduler.block_manager.get_retrieval_num_free_gpu_blocks() == pages
    return e, dict(cache_bytes=tensors, page_bytes=PAGE_BYTES[precision], kv_config=kv,
                   device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                   page_size=e.cache_config.block_size, watermark=e.scheduler.block_manager.retrieval_blockspace_manager.watermark_blocks)


def replay(e, case, rows, pages, out_dir, receipt):
    from omniserve import SamplingParams
    phrase = e.tokenizer.encode(" A conversation about mathematics and computing.", add_special_tokens=False)
    props = {}
    for r in rows:
        if r["eligible"]:
            n = r["prompt_tokens"]
            token_ids = (phrase*math.ceil(n/len(phrase)))[:n]
            params = SamplingParams(temperature=0, max_tokens=r["output_tokens"], ignore_eos=True, stop_token_ids=[])
            assert n + r["output_tokens"] <= e.model_config.max_model_len
            assert not params.decoding_sim_token_ids
            props[r["id"]] = (params, token_ids)
    def submit(r, arrival):
        if not r["eligible"]:
            return False
        params, ids = props[r["id"]]
        return e.add_request(r["id"], None, params, prompt_token_ids=ids, arrival_time=arrival)
    free = e.scheduler.block_manager.get_retrieval_num_free_gpu_blocks
    assert free() == pages and not e.has_unfinished_requests()
    origin = time.time_ns()
    with StepObserver(e, case["guard"], case["phase"] in ("controls","warm")) as obs:
        requests, steps, elapsed = run_trace(e, rows, submit, policy=obs, max_seconds=600+rows[-1]["arrival_ms"]/1000)
    d = dict(case=case, started_epoch_ns=origin, ended_epoch_ns=time.time_ns(), receipt=receipt,
        pages=pages, phrase_ids=phrase, elapsed=elapsed, requests=requests, steps=steps,
        summary=metrics(requests,elapsed), free_after=free(), drained=not e.has_unfinished_requests())
    dest = out_dir/(case["id"]+".json.gz")
    tmp = out_dir/(case["id"]+".pending.gz")
    if dest.exists():
        raise FileExistsError(dest)
    with gzip.open(tmp, "xt", compresslevel=4) as f:
        json.dump(d, f, separators=(",",":"))
    tmp.rename(dest)
    assert d["drained"] and free() == pages
    assert all(r["status"] == ("complete" if r["eligible"] else "rejected") for r in requests)
    print("completed",case["id"],digest(dest),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("task",type=Path);p.add_argument("model");p.add_argument("out",type=Path)
    a=p.parse_args()
    task=json.loads(a.task.read_text());src=Path(__file__).resolve().parent
    for name,h in task["sources"].items():
        assert digest(src/name)==h, name
    plan=json.loads(Path("plan.json").read_text())
    assert task["plan_sha"]==digest("plan.json")
    cells={c["id"]:c for c in plan["cells"]}
    cases=[cells[i] for i in task["ids"]]
    pages=cases[0]["pages"];precision=cases[0]["precision"]
    assert all(c["pages"]==pages and c["precision"]==precision for c in cases)
    e,meta=setup(a.model,precision,pages)
    a.out.mkdir(exist_ok=True)
    receipt=dict(**meta,source_hashes=task["sources"],plan_sha=task["plan_sha"],task_sha=digest(a.task),
                 node=os.uname().nodename,job=os.environ.get("SLURM_JOB_ID"))
    warm=dict(id="warm-"+task["name"],phase="warm",precision=precision,pages=pages,guard="stock")
    replay(e,warm,[dict(id="warm",prompt_tokens=64,output_tokens=4,arrival_ms=0,eligible=True,scored=False)],pages,a.out,receipt)
    for c in cases:
        trace=Path(c["trace"])
        assert digest(trace)==c["trace_sha"]
        rows=json.loads(trace.read_text())
        for r in rows:r["arrival_ms"]=r["arrival_us"]*c["spacing"]/1000
        replay(e,c,rows,pages,a.out,receipt)

if __name__=="__main__":main()
