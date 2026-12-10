"""Exercise the pinned native append/stop/finalize path on scripted CPU emissions."""
import ast
from collections import deque
import enum
import gzip
import json
from pathlib import Path
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
from typing import Dict,List,Union

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from common import *
from prepare import prepare
from audit import audit
from run import run_case

def native_class(src,cls,methods,ns):
    tree=ast.parse(src.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
    if methods is not None:node.body=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name in methods]
    mod=ast.Module([ast.ImportFrom("__future__",[ast.alias("annotations")],0),node],[])
    exec(compile(ast.fix_missing_locations(mod),str(src),"exec"),ns)
    return ns[cls]

def preflight(upstream,test,tokfile,config):
    root=Path(__file__).resolve().parent
    doc=json.loads((root/"items.json").read_text());items=doc["items"]
    assert prepare(test,tokfile,config)==doc
    template=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True).from_string(doc["chat_template"])
    tok=Tokenizer.from_file(str(tokfile))
    for item in items:
        msg,render=prompt(item["question"])
        assert template.render(messages=[{"role":"user","content":msg}],bos_token="<|begin_of_text|>")==render
        assert tok.encode(render,add_special_tokens=False).ids==item["ids"]
    for case,want in [("work 7\n#### 1,200","1200"),("#### 1.200","1.2"),("#### 0","0"),
                      ("#### -4.0.","-4"),("**#### +0.5**","0.5"),("#### 4,00",None),
                      ("#### 3/4",None),("#### 4\nlater 5",None),("no marker 2",None),("",None),
                      ("#### 4\n#### 5","5"),("#### 4 or 5",None)]:
        assert answer(case)==want,(case,answer(case))
    order1=list(schedule(items,1));order2=list(schedule(items,2))
    for item in items:
        assert [a for i,a in order1 if i==item]==list(reversed([a for i,a in order2 if i==item]))
    assert [i["id"] for i,a in order1[::2]]!=[i["id"] for i,a in order2[::2]]

    seqsrc=upstream/"omniserve/sequence.py";engine_src=upstream/"omniserve/engine/llm_engine.py"
    assert sha(engine_src.read_bytes())=="97586e0321b3f5d898dc51bdf39fbab8e3a121cfc1cfb70e0bda25f87c95dae8"
    ns={"enum":enum,"Dict":Dict,"List":List,"Union":Union}
    Status=native_class(seqsrc,"SequenceStatus",None,ns)
    Data=native_class(seqsrc,"SequenceData",None,ns)
    Seq=native_class(seqsrc,"Sequence",{"get_last_token_id","get_len","get_output_len","get_output_token_ids",
                                      "get_token_ids","is_finished","append_token_id"},ns)
    Engine=native_class(engine_src,"LLMEngine",{"_check_stop","_finalize_sequence","_process_model_outputs",
                                                "_process_sequence_group_outputs","get_tokenizer_for_seq"},ns)
    class Params:
        def __init__(self,**kw):self.__dict__.update(kw);self.decoding_sim_token_ids=[]
    dummy=ModuleType("omniserve");dummy.SamplingParams=Params;sys.modules["omniserve"]=dummy
    class Host(Engine):
        def __init__(self):
            self.ifb_mode=True;self.omit_prompt=False;self.profiling_mode=False
            self.scheduler_config=SimpleNamespace(max_model_len=8192)
            self.tokenizer=SimpleNamespace(backend_tokenizer=tok,decode=lambda ids:tok.decode(ids,skip_special_tokens=False),
                                           convert_ids_to_tokens=tok.id_to_token,eos_token_id=STOPS[0])
            s=self.scheduler=SimpleNamespace(waiting=[],running=[],swapped=[])
            s.block_manager=SimpleNamespace(get_retrieval_num_free_gpu_blocks=lambda:PAGES-int(bool(s.running)))
            s.free_seq=lambda seq:None
            s.free_finished_seq_groups=lambda:setattr(s,"running",[g for g in s.running if not g.is_finished()])
            self.count=0
        def has_unfinished_requests(self):return bool(self.scheduler.running)
        def add_request(self,rid,_,params,prompt_token_ids):
            seq=Seq();seq.seq_id=self.count;self.count+=1
            seq.data=Data(prompt_token_ids);seq.status=Status.RUNNING;seq.output_logprobs=[]
            seq._append_tokens_to_blocks=lambda v:None
            g=SimpleNamespace(request_id=rid,is_finished=seq.is_finished,sampling_params=params,
                              get_seqs=lambda status=None:[seq])
            self.scheduler.running=[g]
            return True
        def step(self):
            seq=self.scheduler.running[0].get_seqs()[0]
            batch=self.scheduler_outputs=SimpleNamespace(scheduled_seq_groups=self.scheduler.running,
                    prompt_run=seq.get_output_len()==0,ignored_seq_groups=[])
            return self._process_model_outputs([self.script.pop(0)],batch)
    import os
    os.environ["SLURM_JOB_ID"]="cpu-fixture"
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)
        (dest/"x-identity.json").write_text(to_json(dict(upstream=ENGINE,model_revision=MODEL,
             model={"pytorch_model.bin":WEIGHT_SHA,"tokenizer.json":TOKENIZER_SHA},
             modules={"omniserve_backend.fused_attention_fine_grained_dense":{"sha256":BINARIES["installed"]}},
             job="cpu-fixture",node="cpu")))
        for rep in (1,2):
            host=Host();runtime=dict(repeat=rep,inputs_sha=sha((root/"items.json").read_bytes()),
                source_sha=sha((root/"inputs.sha256").read_bytes()),job="cpu-fixture",node="cpu",pid=100+rep,
                start_ns=time.monotonic_ns(),binaries=BINARIES,greedy=True,profiling=False,benchmarking=False,
                stop_ids=STOPS,max_tokens=CAP,meta=dict(device="NVIDIA L40S",cache_bytes=PAGES*2228224,
                page_size=64,kv_config={"INT4_ENABLED":True,"ZEROS_ENABLED":True}))
            (dest/f"x-runtime-r{rep}.json").write_text(to_json(runtime))
            for order,(item,arm) in enumerate(schedule(items,rep)):
                text="Answer\n#### "+("2" if arm=="installed" and rep==2 else "1")
                host.script=tok.encode(text,add_special_tokens=False).ids+[STOPS[rep-1]]
                if item["id"]=="x00":host.script=[123]*CAP
                if item["id"]=="x01":host.script=[STOPS[rep-1]]
                if item["id"]=="x02":host.script=[123]*(CAP-1)+[STOPS[rep-1]]
                d=run_case(host,item,arm,rep,order,BINARIES[arm]);d["pid"]=100+rep
                with gzip.open(dest/(d["id"]+".json.gz"),"xt") as f:f.write(to_json(d))
        result=audit(root/"items.json",dest,tokfile)
        assert result["runs"]==192 and result["summary"]["counts"]["owner"]["same_text"]==48
        assert result["summary"]["counts"]["installed"]["changed_numeric_answer"]==45
        assert result["summary"]["counts"]["owner"]["cap"]==2
        bad=next(dest.glob("x00-*.json.gz"))
        with gzip.open(bad,"rt") as f:d=json.load(f)
        d["steps"][-1][5]=1
        with gzip.open(bad,"wt") as f:f.write(to_json(d))
        try:audit(root/"items.json",dest,tokfile)
        except AssertionError:pass
        else:raise ValueError("auditor accepted incomplete page release")
    return dict(native_stop_and_finalize=True,synthetic_runs=192,questions=48,seeded_groups=2,
                mutated_trace_rejected=True,inputs_verified=True,min_prompt=min(len(i["ids"]) for i in items),
                max_prompt=max(len(i["ids"]) for i in items))

if __name__=="__main__":print(to_json(preflight(*map(Path,sys.argv[1:]))))
