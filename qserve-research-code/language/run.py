"""Measure teacher-forced next-token probabilities on actual QServe logits."""
import gzip
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from replay import setup, digest
sys.path.insert(0,str(ROOT/"writer"))
from probe import variants
from omniserve import SamplingParams

def measure(e,article,arm,rep,out):
    mid=e.driver_worker.model_runner.model
    original=mid.sample
    rows=[];steps=[]
    targets=article["observed"];prefix=article["prefix"]
    assert len(targets)==33 and len(prefix)==512
    par=SamplingParams(temperature=0,ignore_eos=True,max_tokens=256)
    rid="text";clock=time.monotonic_ns;free=e.scheduler.block_manager.get_retrieval_num_free_gpu_blocks
    assert free()==12000 and not e.has_unfinished_requests()
    def score(ids,logits,metadata,params):
        j=len(rows);target=targets[j]
        top=original(ids,logits,metadata,params)
        array=logits.detach().contiguous().cpu().numpy()
        assert array.shape==(1,128256) and array.dtype==np.float16 and np.isfinite(array).all()
        z=array[0].astype(np.float64);maximum=z.max()
        assert int(top.item())==int(z.argmax())
        if article["id"]=="a00" and j==1:
            np.save(out/(f"vector-{arm}-{rep}.npy"),array[0],allow_pickle=False)
        rows.append(dict(j=j,target=target,target_logit=float(z[target]),log_normalizer=float(maximum+np.log(np.exp(z-maximum).sum())),
                         top_id=int(top.item()),logits_sha=hashlib.sha256(array.tobytes()).hexdigest()))
        return torch.full_like(top,target)
    mid.sample=score
    try:
        for j,target in enumerate(targets):
            if arm=="direct" or j==0:
                prompt=prefix+targets[:j] if arm=="direct" else prefix
                assert e.add_request(rid,None,par,prompt_token_ids=prompt)
            begin=clock();e.step();end=clock()
            batch=e.scheduler_outputs
            assert batch.prompt_run==(arm=="direct" or j==0) and not batch.ignored_seq_groups
            group,=batch.scheduled_seq_groups;seq,=group.get_seqs()
            assert group.request_id==rid and seq.get_last_token_id()==target and not e.scheduler.swapped
            steps.append(dict(j=j,begin=begin,end=end,kind="prefill" if batch.prompt_run else "decode",members=[rid],forced=target,free=free()))
            if arm=="direct" or j==32:e.abort_request(rid)
    finally:mid.sample=original
    assert len(rows)==33 and free()==12000 and not e.has_unfinished_requests()
    return dict(article=article["id"],arm=arm,repeat=rep,rows=rows,steps=steps,final_free=free(),job=os.environ["SLURM_JOB_ID"])

def main(model):
    root=ROOT/"language";out=ROOT/"language-raw";out.mkdir(exist_ok=True)
    ctx,mods=variants();e,meta=setup(model,"kv4",12000)
    rng=random.Random(594042);doc=json.loads((root/"articles.json").read_text())
    with (out/"runtime.json").open("x") as f:
        json.dump(dict(meta=meta,articles_sha=digest(root/"articles.json"),job=os.environ["SLURM_JOB_ID"],
                       writer={a:digest(Path(m.__file__)) for a,m in mods.items()}),f)
    with torch.inference_mode():
        for article in doc["articles"]:
            sequence=[("installed",1),("installed",2),("owner",1),("owner",2),("direct",1)];rng.shuffle(sequence)
            for arm,rep in sequence:
                ctx.fused_attention_fine_grained_dense=mods["installed" if arm=="direct" else arm]
                d=measure(e,article,arm,rep,out)
                with gzip.open(out/(f"{article['id']}-{arm}-r{rep}.json.gz"),"xt") as f:json.dump(d,f,separators=(",",":"))
            print("complete",article["id"],flush=True)

if __name__=="__main__":main(sys.argv[1])
