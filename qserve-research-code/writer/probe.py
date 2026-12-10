"""Trace real prefill metadata and greedy outputs while changing only the selected writer."""
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def variants():
    from omniserve.modeling.layers import ctx_update_kv
    modules = {"installed": ctx_update_kv.fused_attention_fine_grained_dense}
    for arm in ("rebuilt","owner"):
        name = "qserve_writer_" + arm
        folder = ROOT/"writer-build"/arm
        path = folder/"obj"/(name+".so")
        assert digest(path.read_bytes()) == json.loads((folder/"build.json").read_text())["binary"]
        spec = importlib.util.spec_from_file_location(name,path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        modules[arm] = mod
    return ctx_update_kv, modules


def fixtures(tokenizer):
    phrase = tokenizer.encode(" A conversation about mathematics and computing.",add_special_tokens=False)
    text = "Summarize the licensing terms in this excerpt for a software engineer.\n\n"
    lic = (ROOT/"writer/license.txt").read_text()
    natural = tokenizer.encode(text+lic,add_special_tokens=False)[:513]
    assert len(natural)==513
    return {"varied":random.Random(291).sample(range(500,60000),513), "license":natural,
            "periodic":(phrase*((2304+len(phrase)-1)//len(phrase)))[:2304]}


def run_case(engine, tokens, arm, fixture, rep, outdir):
    import numpy as np
    import torch
    from omniserve import SamplingParams
    from collections import Counter
    model = engine.driver_worker.model_runner.model
    n = len(tokens)
    pos = [0,1,7,31,63,64,127,255,n-2,n-1]
    records = {}
    steps = []
    cache = engine.driver_worker.cache_engine
    manager = engine.scheduler.block_manager
    free = manager.get_retrieval_num_free_gpu_blocks
    assert not engine.has_unfinished_requests() and free()==12000
    def capture(layer):
        def observe(module,args,ret):
            qkv, meta, flags, ranks = args[:4]
            assert meta.is_prompt and qkv.shape==(n, 6144)
            assert flags.tolist()==[1]*8 and ranks.tolist()==list(range(8))
            group, = engine.scheduler.running
            seq, = group.get_seqs()
            pages = manager.get_retrieval_block_table(seq)
            assert len(pages)==(n+63)//64 and group.request_id=="N"
            blocks = [pages[i//64] for i in pos]
            records["positions"] = np.asarray(pos,dtype=np.int32)
            records["physical_pages"] = np.asarray(blocks,dtype=np.int32)
            pool = cache.layer_cache_engines[layer][0]
            for i,which in enumerate(("K","V")):
                full = qkv[:,4096+i*1024:4096+(i+1)*1024].reshape(n,8,128)
                selected = full[pos].contiguous().detach().cpu().numpy()
                assert selected.dtype==np.float16 and np.isfinite(selected).all()
                raw = pool.gpu_cache[i]
                assert raw.element_size()==1 and raw.shape==(12000,34816)
                layout = raw[blocks,32768:].contiguous().view(torch.float16).reshape(len(pos),2,8,64)
                stored = torch.stack([layout[j,:,:,t%64] for j,t in enumerate(pos)]).contiguous().cpu().numpy()
                records[f"{which}{layer}_vectors"] = selected
                records[f"{which}{layer}_metadata"] = stored
        return observe
    handles = [model.model.layers[layer].self_attn.apply_bias_rope_update_kv_cache_wrapper.register_forward_hook(capture(layer))
               for layer in (0,15,31)]
    logits=[]
    def save_logits(module,args,value):
        if len(logits)<4:
            z = value.detach().contiguous().cpu().numpy()
            assert z.shape==(1,128256) and np.isfinite(z).all()
            logits.append(digest(z.tobytes()))
    handles.append(model.lm_head.register_forward_hook(save_logits))
    before=time.time_ns()
    ids=[]
    try:
        assert engine.add_request("N",None,SamplingParams(temperature=0,ignore_eos=True,max_tokens=512),
                                  prompt_token_ids=tokens)
        while len(ids)<8:
            t=time.monotonic_ns()
            engine.step()
            batch=engine.scheduler_outputs
            assert [g.request_id for g in batch.scheduled_seq_groups]==["N"]
            assert not batch.ignored_seq_groups and not engine.scheduler.swapped and not engine.scheduler.waiting
            token=int(batch.scheduled_seq_groups[0].get_seqs()[0].get_last_token_id())
            ids.append(token)
            steps.append(dict(begin=t,end=time.monotonic_ns(),kind="prefill" if batch.prompt_run else "decode",
                              members=["N"],token=token,free=free()))
        engine.abort_request("N")
    finally:
        for handle in handles: handle.remove()
    assert free()==12000 and not engine.has_unfinished_requests()
    assert Counter(s["kind"] for s in steps)=={"prefill":1,"decode":7}
    run=f"{fixture}-{arm}-r{rep}"
    data_file=outdir/(run+".npz")
    assert not data_file.exists()
    np.savez_compressed(data_file,**records)
    return dict(run=run,fixture=fixture,arm=arm,repeat=rep,started_ns=before,ended_ns=time.time_ns(),
                input_ids=tokens,ids=ids,logits=logits,steps=steps,final_free=free(),data_sha=digest(data_file.read_bytes()))


def main(model_path):
    import torch
    from replay import setup
    from omniserve.modeling.layers import decoding_attention
    outdir=ROOT/"writer-raw";outdir.mkdir(exist_ok=True)
    verify,mods=variants()
    e,meta=setup(model_path,"kv4",12000)
    assert meta["kv_config"]=={"INT4_ENABLED":True,"ZEROS_ENABLED":True}
    paths={v:digest(Path(m.__file__).read_bytes()) for v,m in mods.items()}
    for name in ("omniserve_backend.qgemm_w4a8_per_group","omniserve_backend.fused_kernels"):
        paths[name]=digest(Path(sys.modules[name].__file__).read_bytes())
    paths["decode"]=digest(Path(decoding_attention.fused_attention_pure_dense.__file__).read_bytes())
    inputs=fixtures(e.tokenizer)
    plan=json.loads((ROOT/"writer/plan.json").read_text())
    with (outdir/"runtime.json").open("x") as f:
        json.dump(dict(job=os.environ["SLURM_JOB_ID"],node=os.uname().nodename,modules=paths,meta=meta,
                       plan_sha=digest((ROOT/"writer/plan.json").read_bytes())),f)
    with torch.inference_mode():
        for case in plan:
            arm=case["arm"];verify.fused_attention_fine_grained_dense=mods[arm]
            result=run_case(e,inputs[case["fixture"]],arm,case["fixture"],case["repeat"],outdir)
            with gzip.open(outdir/(result["run"]+".json.gz"),"xt") as f:json.dump(result,f,separators=(",",":"))
            print("completed",result["run"],flush=True)

if __name__=="__main__":main(sys.argv[1])
