"""Rebuild the selected items from the official test JSONL and pinned tokenizer."""
import json
import sys
from pathlib import Path
from common import *
from tokenizers import Tokenizer

def prepare(data, tokfile, cfgfile):
    assert sha(data.read_bytes()) == DATA_SHA and sha(tokfile.read_bytes()) == TOKENIZER_SHA
    assert sha(cfgfile.read_bytes()) == CONFIG_SHA
    config=json.loads(cfgfile.read_text())
    tok=Tokenizer.from_file(str(tokfile))
    rows=[json.loads(line) for line in data.read_text().splitlines()]
    assert len(rows)==1319 and len({r["question"] for r in rows})==len(rows)
    key=lambda q: sha(("qserve-freegen-v1"+q).encode("utf-8"))
    selected=sorted(enumerate(rows),key=lambda r:key(r[1]["question"]))[:48]
    items=[]
    for rank,(offset,row) in enumerate(selected):
        q=row["question"]; message, rendered=prompt(q)
        gold=answer(row["answer"]); assert gold is not None
        ids=tok.encode(rendered,add_special_tokens=False).ids
        assert ids[:4]==[128000,128006,882,128007] and ids[-5:]==[128009,128006,78191,128007,271]
        items.append(dict(id=f"x{rank:02d}",row=offset,question=q,selection_sha=key(q),gold=gold,ids=ids))
    return dict(corpus=CORPUS,data_sha=DATA_SHA,tokenizer_sha=TOKENIZER_SHA,config_sha=CONFIG_SHA,
                model=MODEL,source_count=len(rows),chat_template=config["chat_template"],items=items)

if __name__=="__main__":
    source,tok,config,dest=map(Path,sys.argv[1:])
    with dest.open("x") as f:f.write(to_json(prepare(source,tok,config))+"\n")
