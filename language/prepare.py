"""Select natural continuations without model scores, using the published WikiText-2 test split."""
import hashlib
import json
import re
import sys
from pathlib import Path
import pyarrow.parquet as pq
from tokenizers import Tokenizer

def sha(data):return hashlib.sha256(data).hexdigest()
def prepare(parquet, tokenizer):
    assert sha(parquet.read_bytes())=="5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
    assert sha(tokenizer.read_bytes())=="c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
    docs=[];tok=Tokenizer.from_file(str(tokenizer))
    for text in pq.read_table(parquet,columns=["text"]).column(0).to_pylist():
        t=text.strip()
        if re.fullmatch(r"= [^=].*? =",t):
            docs.append((t[2:-2],[]))
        elif docs and t and not t.startswith("= ="):
            docs[-1][1].append(t)
    assert len(docs)==62
    eligible=[]
    for title,paras in docs:
        body="\n\n".join(paras)
        ids=tok.encode(body,add_special_tokens=False).ids
        if len(ids)<545:continue
        key=sha(("594042/doc/"+title).encode())
        start=int(sha(("594042/offset/"+title).encode()),16)%(len(ids)-545+1)
        eligible.append((key,dict(title=title,article_sha=sha(body.encode()),article_tokens=len(ids),
                                  offset=start,prefix=ids[start:start+512],observed=ids[start+512:start+545])))
    selected=[data for _,data in sorted(eligible)[:32]]
    assert len(selected)==32
    for i,d in enumerate(selected):d["id"]=f"a{i:02d}"
    return dict(revision="b08601e04326c79dfdd32d625aee71d232d685c3",source_articles=62,eligible_articles=len(eligible),articles=selected)

if __name__=="__main__":
    p=Path(sys.argv[3]);p.write_text(json.dumps(prepare(Path(sys.argv[1]),Path(sys.argv[2])),separators=(",",":"))+"\n")
