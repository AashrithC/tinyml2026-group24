"""Audit teacher forcing and estimate probability changes over paired articles."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

def audit(root,out):
    raw=root/"language-raw";reg=root/"language/articles.json";articles=json.loads(reg.read_text())["articles"]
    rt=json.loads((raw/"runtime.json").read_text());assert rt["articles_sha"]==hashlib.sha256(reg.read_bytes()).hexdigest()
    rows=[];by_doc=[]
    for a in articles:
        records={}
        for arm,rep in (("direct",1),("installed",1),("installed",2),("owner",1),("owner",2)):
            p=raw/(f"{a['id']}-{arm}-r{rep}.json.gz")
            with gzip.open(p,"rt") as f:d=json.load(f)
            assert (d["article"],d["arm"],d["repeat"],d["job"])==(a["id"],arm,rep,rt["job"])
            assert d["final_free"]==12000 and [r["target"] for r in d["rows"]]==a["observed"] and len(d["steps"])==33
            assert [s["forced"] for s in d["steps"]]==a["observed"]
            assert [s["kind"] for s in d["steps"]]==(["prefill"]*33 if arm=="direct" else ["prefill"]+["decode"]*32)
            for j,(s,r) in enumerate(zip(d["steps"],d["rows"])):
                assert s["members"]==["text"] and s["j"]==r["j"]==j and s["begin"]<=s["end"]
                if j:assert s["begin"]>=d["steps"][j-1]["end"]
                if a["id"]=="a00" and j==1:
                    z=np.load(raw/(f"vector-{arm}-{rep}.npy"),allow_pickle=False)
                    assert z.shape==(128256,) and hashlib.sha256(z.tobytes()).hexdigest()==r["logits_sha"]
                    z=z.astype(float);target=r["target"]; peak=z.max()
                    assert z[target]==r["target_logit"] and int(z.argmax())==r["top_id"]
                    assert abs(r["log_normalizer"]-float(peak+np.log(np.exp(z-peak).sum())))<1e-10
            records[arm,rep]=d["rows"]
        first={r[0]["logits_sha"] for r in records.values()};assert len(first)==1
        doc={"article":a["id"],"title":a["title"]}
        for arm in ("direct","installed","owner"):
            losses=[];same=[];absdiff=[]
            reps=(1,) if arm=="direct" else (1,2)
            for rep in reps:
                for j in range(1,33):
                    u=records[arm,rep][j];v=records["direct",1][j]
                    loss=u["log_normalizer"]-u["target_logit"];ref=v["log_normalizer"]-v["target_logit"]
                    assert np.isfinite(loss) and loss>=0
                    losses.append(loss);same.append(u["top_id"]==v["top_id"]);absdiff.append(abs(loss-ref))
                    rows.append(dict(article=a["id"],position=j,arm=arm,repeat=rep,target=u["target"],loss_nats=loss,
                                     direct_loss_nats=ref,top_id=u["top_id"],direct_top_id=v["top_id"],logits_sha=u["logits_sha"]))
            doc[arm+"_nll"]=float(np.mean(losses));doc[arm+"_top_agreement"]=float(np.mean(same))
            doc[arm+"_absolute_loss_discrepancy"]=float(np.mean(absdiff))
            if len(reps)==2:doc[arm+"_identical_repeated_logits"]=sum(x["logits_sha"]==y["logits_sha"] for x,y in zip(records[arm,1][1:],records[arm,2][1:]))
        by_doc.append(doc)
    assert len(by_doc)==32 and len(rows)==32*32*5
    result=dict(articles=len(by_doc),scored_targets=1024,arm_metrics={})
    for arm in ("direct","installed","owner"):
        summary={s:float(np.mean([r[arm+"_"+s] for r in by_doc])) for s in ("nll","top_agreement","absolute_loss_discrepancy")}
        summary["sample_perplexity"]=float(np.exp(summary["nll"]))
        if arm!="direct":summary["identical_repeated_logits"]=sum(r[arm+"_identical_repeated_logits"] for r in by_doc)
        result["arm_metrics"][arm]=summary
    delta=np.array([r["owner_nll"]-r["installed_nll"] for r in by_doc])
    boot=np.random.default_rng(594042).choice(delta,size=(10000,32),replace=True).mean(axis=1)
    result.update(owner_minus_installed_nats=float(delta.mean()),bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
                  articles_lower_loss=int((delta<0).sum()),omit_most_favorable=float((delta.sum()-delta.min())/31))
    out.mkdir(exist_ok=True,parents=True)
    for name,records in (("article-effects.csv",by_doc),("target-scores.csv",rows)):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    (out/"language-summary.json").write_text(json.dumps(result,indent=2)+"\n")
    return result
if __name__=="__main__":
    import sys
    print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2]))))
