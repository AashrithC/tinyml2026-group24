"""Run one registered repetition in a fresh native QServe process."""
import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path
from common import ARMS, BINARIES, CAP, PAGES, STOPS, answer, prompt, schedule, sha, to_json, visible_ids

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"writer"))

def run_case(engine, item, arm, rep, order, writer_sha):
    from omniserve import SamplingParams
    rid=f"{item['id']}-{arm}-r{rep}"
    ids=item["ids"]
    free=engine.scheduler.block_manager.get_retrieval_num_free_gpu_blocks
    assert free()==PAGES and not engine.has_unfinished_requests()
    assert len(ids)+CAP < engine.scheduler_config.max_model_len
    par=SamplingParams(temperature=0,ignore_eos=False,max_tokens=CAP,stop_token_ids=list(STOPS))
    start=time.monotonic_ns()
    assert engine.add_request(rid,None,par,prompt_token_ids=ids)
    assert not par.decoding_sim_token_ids
    steps=[]; raw=[]
    while engine.has_unfinished_requests():
        assert len(raw)<CAP
        before=time.monotonic_ns()
        returned,=engine.step()
        after=time.monotonic_ns()
        batch=engine.scheduler_outputs
        group,=batch.scheduled_seq_groups
        seq,=group.get_seqs()
        assert group.request_id==rid and seq.data.prompt_token_ids==ids
        used=group.sampling_params
        assert not used.decoding_sim_token_ids and used.temperature==0 and used.max_tokens==CAP
        assert not used.ignore_eos and set(used.stop_token_ids)==set(STOPS)
        assert not batch.ignored_seq_groups and not engine.scheduler.swapped and not engine.scheduler.waiting
        assert not any(v for k,v in vars(batch).items() if "_blocks_to_" in k)
        tok=int(seq.get_last_token_id())
        raw.append(tok)
        assert seq.get_output_token_ids()==raw and bool(batch.prompt_run)==(len(raw)==1)
        assert returned["id"]==seq.seq_id and bool(returned["finished"])==seq.is_finished()
        if not seq.is_finished():assert returned["tokens"]==ids+raw
        steps.append([before-start,after-start,"prefill" if batch.prompt_run else "decode",
                      group.request_id,tok,free(),seq.status.name])
    assert free()==PAGES and not engine.scheduler.running
    status=seq.status.name
    stopped=raw[-1] in STOPS
    assert status==("FINISHED_STOPPED" if stopped else "FINISHED_LENGTH_CAPPED")
    assert not any(t in STOPS for t in raw[:-1]) and (stopped or len(raw)==CAP)
    # Native omit_prompt=False returns a decoded prompt + raw tokens, including terminal marker.
    assert returned["text"]==engine.tokenizer.decode(ids+raw)
    vis=visible_ids(raw)
    tokenizer=engine.tokenizer.backend_tokenizer
    text=tokenizer.decode(raw,skip_special_tokens=True)
    assert tokenizer.decode(vis,skip_special_tokens=False)==text
    return dict(id=rid,item=item["id"],arm=arm,repeat=rep,order=order,pid=os.getpid(),
                job=os.environ["SLURM_JOB_ID"],input_sha=sha(to_json(ids).encode()),writer_sha=writer_sha,
                seq_id=seq.seq_id,origin_ns=start,steps=steps,raw_ids=raw,visible_ids=vis,text=text,
                native_text_sha=sha(returned["text"].encode()),status=status,final_free=free(),
                empty_queues=not any((engine.scheduler.waiting,engine.scheduler.running,engine.scheduler.swapped)),
                answer=answer(text))

def main(model,rep,out):
    import torch
    from replay import setup, digest
    from probe import variants
    from omniserve.modeling.layers import decoding_attention
    ctx,modules=variants()
    engine,meta=setup(str(model),"kv4",PAGES)
    assert engine.ifb_mode and not engine.profiling_mode and not engine.benchmarking_mode and not engine.omit_prompt
    assert engine.tokenizer.eos_token_id==STOPS[0] and engine.tokenizer.convert_tokens_to_ids("<|eot_id|>")==STOPS[1]
    paths={arm:Path(modules[arm].__file__) for arm in ARMS}
    paths["decode"]=Path(decoding_attention.fused_attention_pure_dense.__file__)
    paths["gemm"]=Path(sys.modules["omniserve_backend.qgemm_w4a8_per_group"].__file__)
    binaries={key:digest(path) for key,path in paths.items()}
    assert binaries==BINARIES and meta["kv_config"]=={"INT4_ENABLED":True,"ZEROS_ENABLED":True}
    doc=json.loads((ROOT/"freegen/items.json").read_text())
    assert digest(model/"tokenizer.json")==doc["tokenizer_sha"]
    assert digest(model/"tokenizer_config.json")==doc["config_sha"]
    for item in doc["items"]:
        message,rendered=prompt(item["question"])
        assert engine.tokenizer.encode(rendered,add_special_tokens=False)==item["ids"]
        assert engine.tokenizer.apply_chat_template([{"role":"user","content":message}],tokenize=True,
                                                   add_generation_prompt=True)==item["ids"]
    with (out/f"x-runtime-r{rep}.json").open("x") as f:
        f.write(to_json(dict(pid=os.getpid(),repeat=rep,binaries=binaries,meta=meta,source_sha=digest(ROOT/"freegen/inputs.sha256"),
                             inputs_sha=digest(ROOT/"freegen/items.json"),node=os.uname().nodename,job=os.environ["SLURM_JOB_ID"],
                             start_ns=time.monotonic_ns(),greedy=True,stop_ids=STOPS,max_tokens=CAP,
                             benchmarking=engine.benchmarking_mode,profiling=engine.profiling_mode)))
    with torch.inference_mode():
        for order,(item,arm) in enumerate(schedule(doc["items"],rep)):
            ctx.fused_attention_fine_grained_dense=modules[arm]
            data=run_case(engine,item,arm,rep,order,binaries[arm])
            with gzip.open(out/(data["id"]+".json.gz"),"xt",encoding="utf-8") as f:f.write(to_json(data))
            if order%12==11:print("finished",rep,order+1,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",type=Path);p.add_argument("repeat",type=int,choices=[1,2])
    p.add_argument("out",type=Path);a=p.parse_args();main(a.model,a.repeat,a.out)
