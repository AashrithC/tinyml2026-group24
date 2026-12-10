"""Reconstruct the GSM8K outcomes from original questions, tokenizer and sampled IDs."""
import argparse
from collections import Counter
from decimal import Decimal
import gzip
from hashlib import sha256
from itertools import takewhile
import json
from pathlib import Path
import random
import re

from tokenizers import Tokenizer


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as file:
        return json.load(file)


def parse(text):
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if not lines:
        return None
    line = lines[-1]
    if len(line) >= 4 and line[:2] == line[-2:] == "**":
        line = line[2:-2].strip()
    if len(line) >= 2 and line[0] == line[-1] == chr(96):
        line = line[1:-1].strip()
    prefix = re.match(r"^####[ \t]+", line)
    if not prefix:
        return None
    number = line[prefix.end():].removesuffix(".")
    integer = r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)"
    if not re.fullmatch(rf"[+-]?(?:{integer}(?:\.[0-9]+)?|\.[0-9]+)", number):
        return None
    n = Decimal(number.replace(",", ""))
    return str(int(n)) if n == n.to_integral_value() else format(n.normalize(),"f")


def interval(values):
    rng = random.Random(594049)
    n = len(values)
    boot = sorted(sum(values[rng.randrange(n)] for _ in range(n))/n for _ in range(10000))
    def pct(p):
        i = (len(boot)-1)*p
        return boot[int(i)] + (i-int(i))*(boot[int(i)+1]-boot[int(i)])
    return {"estimate":sum(values)/n, "article_or_question_resampling_unit":"question",
            "interval_95":[pct(0.025),pct(0.975)]}


def reconstruct(root, tokenizer_file, corpus):
    raw = root/"freegen-raw"
    manifest_file = root/"freegen/items.json"
    manifest = read(manifest_file)
    assert digest(corpus.read_bytes()) == manifest["data_sha"] == "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
    assert digest(tokenizer_file.read_bytes()) == manifest["tokenizer_sha"] == "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    special = {t["id"] for t in read(tokenizer_file)["added_tokens"] if t["special"]}
    questions = [json.loads(line) for line in corpus.read_text().splitlines()]
    key = lambda q:digest(("qserve-freegen-v1"+q["question"]).encode())
    selected = sorted(enumerate(questions), key=lambda entry:key(entry[1]))[:48]
    assert len(questions) == len({q["question"] for q in questions}) == 1319
    assert len(manifest["items"]) == 48
    arms = ("installed","owner")
    runtimes = {rep:read(raw/f"x-runtime-r{rep}.json") for rep in (1,2)}
    identities = read(raw/"x-identity.json")
    run_order = {1:[], 2:[]}
    for rep,rt in runtimes.items():
        assert rt["repeat"] == rep and rt["greedy"] and not(rt["benchmarking"] or rt["profiling"])
        assert rt["stop_ids"] == [128001,128009] and rt["max_tokens"] == 256
        assert rt["job"] == identities["job"] and rt["node"] == identities["node"]
        assert rt["inputs_sha"] == digest(manifest_file.read_bytes())
        assert rt["binaries"] == runtimes[1]["binaries"]
    assert runtimes[1]["pid"] != runtimes[2]["pid"]
    counts = {arm:Counter() for arm in arms}
    first = 0
    rows = []
    disagreement = []
    accuracy = []
    seen = set()
    for item,(source_row,source) in zip(manifest["items"],selected):
        name=item["id"]
        assert item["row"]==source_row and item["question"]==source["question"] and item["selection_sha"]==key(source)
        gold=parse(source["answer"]); assert gold is not None and gold==item["gold"]
        body=(source["question"]+"\n\nSolve this problem. Show your reasoning briefly. On the last line, write #### followed by just the numerical answer.").strip()
        rendered="<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"+body+"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        ids=tokenizer.encode(rendered,add_special_tokens=False).ids
        assert ids == item["ids"]
        row={"id":name,"source_row":source_row,"gold":gold}; initial=[]
        for arm in arms:
            texts=[];streams=[];visible=[];answers=[]
            c=counts[arm]
            for rep in (1,2):
                p=raw/f"{name}-{arm}-r{rep}.json.gz"
                d=read(p);rt=runtimes[rep];seen.add(p.name)
                assert (d["item"],d["arm"],d["repeat"],d["id"])==(name,arm,rep,p.name.removesuffix(".json.gz"))
                assert d["pid"]==rt["pid"] and d["job"]==rt["job"] and d["writer_sha"]==rt["binaries"][arm]
                assert d["input_sha"]==digest(json.dumps(ids,separators=(",",":")).encode())
                assert d["empty_queues"] and d["final_free"]==12000
                stream=d["raw_ids"]
                assert 1<=len(stream)<=256 and [step[4] for step in d["steps"]]==stream
                assert not {128001,128009}.intersection(stream[:-1])
                end=stream[-1]; finish="FINISHED_STOPPED" if end in (128001,128009) else "FINISHED_LENGTH_CAPPED"
                assert end in (128001,128009) or len(stream)==256
                assert d["status"]==finish and d["steps"][-1][-1]==finish and d["steps"][-1][-2]==12000
                last=0
                for i,(start,stop,kind,which,_,free,status) in enumerate(d["steps"]):
                    assert 0<=last<=start<=stop and which==d["id"] and kind==("prefill" if i==0 else "decode")
                    if i+1<len(stream):
                        assert status=="RUNNING" and 0<free<12000
                    last=stop
                run_order[rep].append((d["origin_ns"],d["origin_ns"]+last,d["order"],d["seq_id"],name,arm))
                initial.append(stream[0])
                clean=[t for t in stream if t not in special];text=tokenizer.decode(clean,skip_special_tokens=False)
                assert text==tokenizer.decode(stream,skip_special_tokens=True)==d["text"] and clean==d["visible_ids"]
                a=parse(text)
                assert a==d["answer"]
                texts.append(text);streams.append(stream);visible.append(clean);answers.append(a)
                c["eot" if end==128009 else "eos" if end==128001 else "cap"]+=1
                c["unparsed"]+=a is None
                c["correct"]+=a==gold
                c[f"r{rep}_correct"]+=a==gold
            same_text=texts[0]==texts[1];parsed=all(a is not None for a in answers)
            c["equal_text"]+=same_text;c["equal_visible_ids"]+=visible[0]==visible[1];c["equal_raw_ids"]+=streams[0]==streams[1]
            c["different_text_same_answer"]+=(not same_text and parsed and answers[0]==answers[1])
            c["both_parse_different_answers"]+=(parsed and answers[0]!=answers[1])
            c["any_missing_pair"]+=not parsed
            c["different_text_any_missing"]+=(not same_text and not parsed)
            c["equal_text_and_missing"]+=(same_text and not parsed)
            prefix=len(list(takewhile(lambda pair:pair[0]==pair[1],zip(*visible))))
            row[arm]=dict(same_text=same_text,answers=answers,common_prefix=prefix,lengths=list(map(len,visible)),
                          correct=sum(a==gold for a in answers))
        first+=len(set(initial))==1
        rows.append(row)
        disagreement.append(int(row["installed"]["same_text"])-int(row["owner"]["same_text"]))
        accuracy.append((row["owner"]["correct"]-row["installed"]["correct"])/2)
    assert len(seen)==192 and seen=={p.name for p in raw.glob("*.json.gz")}
    orders={}; prior=0
    for rep,runs in run_order.items():
        assert len(runs)==len({r[3] for r in runs})==96 and prior<=runtimes[rep]["start_ns"]
        prior=runtimes[rep]["start_ns"]
        groups={}
        order=list(manifest["items"]);random.Random(594046+rep).shuffle(order)
        for i,(start,end,ordinal,seq,name,arm) in enumerate(sorted(runs)):
            assert i==ordinal and prior<=start<=end and name==order[i//2]["id"]
            prior=end;groups.setdefault(name,[]).append(arm)
        orders[rep]=groups
    assert all(orders[1][name]==list(reversed(orders[2][name])) for name in orders[1])
    return {"questions":48,"runs":len(seen),"job":identities["job"],"node":identities["node"],
            "pids":[runtimes[rep]["pid"] for rep in (1,2)],"same_first_token_quartets":first,
            "counts":counts,"owner_minus_installed_text_disagreement":interval(disagreement),
            "owner_minus_installed_accuracy":interval(accuracy),"rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("tokenizer",type=Path);p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--corpus",type=Path,help="Original GSM8K test.jsonl")
    a=p.parse_args(); corpus=a.corpus or a.root.parent/"freegen-data/test.jsonl"
    result=reconstruct(a.root,a.tokenizer,corpus); rendered=json.dumps(result,indent=2)+"\n"
    if a.output:
        with a.output.open("x") as handle:handle.write(rendered)
    else:print(rendered,end="")
