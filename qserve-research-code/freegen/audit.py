"""Audit all raw singleton step traces and recompute paired GSM8K endpoints on CPU."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
from tokenizers import Tokenizer
from common import (ARMS, BINARIES, CAP, ENGINE, MODEL, PAGES, STOPS, TOKENIZER_SHA, WEIGHT_SHA,
                    answer, common_prefix, prompt, schedule, sha, to_json, visible_ids)

def check_run(d,item,arm,rep,order,runtime,tok):
    key=f"{item['id']}-{arm}-r{rep}"
    assert (d["id"],d["item"],d["arm"],d["repeat"],d["order"])==(key,item["id"],arm,rep,order)
    assert d["job"]==runtime["job"] and d["pid"]==runtime["pid"] and d["writer_sha"]==BINARIES[arm]
    assert d["input_sha"]==sha(to_json(item["ids"]).encode())
    assert d["final_free"]==PAGES and d["empty_queues"] is True
    z=d["steps"];raw=d["raw_ids"]
    assert len(z)==len(raw) and 1<=len(z)<=CAP and all(type(t) is int and 0<=t<128256 for t in raw)
    last=0
    for i,(before,after,kind,member,token,free,status) in enumerate(z):
        assert last<=before<=after and member==key and raw[i]==token
        assert kind==("prefill" if i==0 else "decode")
        if i+1<len(z):
            assert status=="RUNNING" and 0<free<PAGES and token not in STOPS
        else:
            assert free==PAGES and status==d["status"]
        last=after
    assert d["origin_ns"]>=runtime["start_ns"]
    if raw[-1] in STOPS: assert d["status"]=="FINISHED_STOPPED"
    else: assert d["status"]=="FINISHED_LENGTH_CAPPED" and len(raw)==CAP
    assert d["visible_ids"]==visible_ids(raw) and d["text"]==tok.decode(raw,skip_special_tokens=True)
    assert d["answer"]==answer(d["text"])
    return d["origin_ns"]+last

def pair(a,b):
    a_id,b_id=a["visible_ids"],b["visible_ids"]
    av,bv=answer(a["text"]),answer(b["text"])
    return dict(same_text=a["text"]==b["text"],same_ids=a_id==b_id,same_raw=a["raw_ids"]==b["raw_ids"],
                prefix_tokens=common_prefix(a_id,b_id),lengths=[len(a_id),len(b_id)],
                answers=[av,bv],both_parsed=av is not None and bv is not None,
                statuses=[a["status"],b["status"]],first=[a["raw_ids"][0],b["raw_ids"][0]])

def interval(values):
    rng=random.Random(594049)
    n=len(values)
    samples=sorted(sum(values[rng.randrange(n)] for _ in values)/n for _ in range(10000))
    def quantile(p):
        h=(len(samples)-1)*p
        low=int(h)
        return samples[low]+(h-low)*(samples[low+1]-samples[low])
    return dict(estimate=sum(values)/n,paired_question_bootstrap_95=[quantile(.025),quantile(.975)])

def analyze(rows):
    counts={a:Counter() for a in ARMS}
    for row in rows:
        for arm in ARMS:
            p=row[arm];c=counts[arm];answers=p["answers"]
            c["same_text"]+=p["same_text"];c["same_visible_ids"]+=p["same_ids"];c["same_raw_ids"]+=p["same_raw"]
            c["changed_numeric_answer"]+=p["both_parsed"] and answers[0]!=answers[1]
            c["changed_text_same_numeric"]+=not p["same_text"] and p["both_parsed"] and answers[0]==answers[1]
            c["pairs_with_missing_answer"]+=not p["both_parsed"]
            c["correct"]+=sum(v==row["gold"] for v in answers)
            c["unparsed"]+=sum(v is None for v in answers)
            c["cap"]+=p["statuses"].count("FINISHED_LENGTH_CAPPED")
            c["eos"]+=p["ends"].count(STOPS[0]);c["eot"]+=p["ends"].count(STOPS[1])
    delta=[]
    correct=[]
    for row in rows:
        delta.append(int(row["installed"]["same_text"])-int(row["owner"]["same_text"]))
        correct.append(sum(v==row["gold"] for v in row["owner"]["answers"])/2 -
                       sum(v==row["gold"] for v in row["installed"]["answers"])/2)
    return dict(counts=counts,first_token_agreement=sum(r["same_first_token"] for r in rows),
                owner_minus_installed_text_disagreement=interval(delta),owner_minus_installed_accuracy=interval(correct))

def audit(inputs,rawdir,tokfile):
    doc=json.loads(inputs.read_text());items=doc["items"]
    assert sha(tokfile.read_bytes())==doc["tokenizer_sha"]==TOKENIZER_SHA
    tok=Tokenizer.from_file(str(tokfile));seen=set();data={};index={}
    assert len(items)==48 and len({i["row"] for i in items})==48 and len({i["id"] for i in items})==48
    assert [i["selection_sha"] for i in items]==sorted(i["selection_sha"] for i in items)
    for item in items:
        assert sha(("qserve-freegen-v1"+item["question"]).encode())==item["selection_sha"]
        assert item["ids"]==tok.encode(prompt(item["question"])[1],add_special_tokens=False).ids
    identity=json.loads((rawdir/"x-identity.json").read_text())
    assert identity["upstream"]==ENGINE and identity["model_revision"]==MODEL
    assert identity["model"]["pytorch_model.bin"]==WEIGHT_SHA and identity["model"]["tokenizer.json"]==TOKENIZER_SHA
    assert identity["modules"]["omniserve_backend.fused_attention_fine_grained_dense"]["sha256"]==BINARIES["installed"]
    pids=[];prior=0
    for rep in (1,2):
        runtime=json.loads((rawdir/f"x-runtime-r{rep}.json").read_text());pids.append(runtime["pid"])
        assert runtime["repeat"]==rep and runtime["inputs_sha"]==sha(inputs.read_bytes())
        assert runtime["job"]==identity["job"] and runtime["node"]==identity["node"]
        assert runtime["start_ns"]>=prior and runtime["stop_ids"]==list(STOPS) and runtime["max_tokens"]==CAP
        assert runtime["greedy"] and not runtime["profiling"] and not runtime["benchmarking"]
        assert runtime["binaries"]==BINARIES and runtime["meta"]["device"]=="NVIDIA L40S"
        assert runtime["meta"]["cache_bytes"]==PAGES*2228224 and runtime["meta"]["page_size"]==64
        assert runtime["meta"]["kv_config"]=={"INT4_ENABLED":True,"ZEROS_ENABLED":True}
        source_manifest=inputs.parent/"inputs.sha256"
        assert runtime["source_sha"]==sha(source_manifest.read_bytes())
        seqs=set()
        for order,(item,arm) in enumerate(schedule(items,rep)):
            k=(item["id"],arm,rep)
            path=rawdir/f"{k[0]}-{arm}-r{rep}.json.gz";seen.add(path.name)
            with gzip.open(path,"rt",encoding="utf-8") as f:d=json.load(f)
            assert d["origin_ns"]>=prior and d["seq_id"] not in seqs;seqs.add(d["seq_id"])
            prior=check_run(d,item,arm,rep,order,runtime,tok)
            data[k]=d;index[path.name]=sha(path.read_bytes())
    assert len(set(pids))==2 and {p.name for p in rawdir.glob("*.json.gz")}==seen
    rows=[]
    for item in items:
        r=dict(item=item["id"],gold=item["gold"])
        for arm in ARMS:
            a,b=(data[item["id"],arm,j] for j in (1,2))
            r[arm]=pair(a,b)
            r[arm]["ends"]=[a["raw_ids"][-1],b["raw_ids"][-1]]
        r["same_first_token"]=len(set(r["installed"]["first"]+r["owner"]["first"]))==1
        rows.append(r)
    return dict(questions=len(rows),runs=len(index),summary=analyze(rows),paired_questions=rows,index=index)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("inputs","rawdir","tokenizer","output"): parser.add_argument(arg,type=Path)
    args=parser.parse_args();result=audit(args.inputs,args.rawdir,args.tokenizer)
    with args.output.open("x") as f:f.write(to_json(result)+"\n")
    print(to_json(result["summary"]))
