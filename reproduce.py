"""Rebuild the registered inputs, reported tables and content-addressed GPU run index on CPU."""
import argparse
import csv
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checksum_list(root, path):
    for line in path.read_text().splitlines():
        h,name=line.split("  ",1)
        assert sha(root/name)==h,name


def run(root,out):
    if not __debug__:
        raise RuntimeError("Run without -O so the registered validation checks are active.")
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.mkdir(parents=True)
    checksum_list(root, root/"SHA256SUMS")
    assert sha(root/"writer-build/owner/obj/qserve_writer_owner.so")==json.loads(
        (root/"writer-build/owner/build.json").read_text())["binary"]
    assert (root/"writer-build/owner/build.json").read_bytes()==(root/"writer-raw/build-owner.json").read_bytes()
    for sub in ("writer","language","service","freegen"):checksum_list(root,root/sub/"inputs.sha256")
    def execute(script,*args):
        subprocess.run([sys.executable,str(root/script),*(str(a) for a in args)],check=True)
    def json_output(path,script,*args):
        raw=subprocess.check_output([sys.executable,str(root/script),*(str(a) for a in args)])
        parsed=json.loads(raw)
        path.write_text(json.dumps(parsed,indent=2,sort_keys=True)+"\n")
    execute("independent/verify_registration.py",root)
    execute("independent/service_preflight.py",root)
    corpus=root/"corpus-source"
    with tempfile.TemporaryDirectory() as temp:
        t=Path(temp)
        execute("language/prepare.py",corpus/"wikitext-test.parquet",corpus/"tokenizer.json",t/"articles.json")
        execute("freegen/prepare.py",corpus/"gsm8k-test.jsonl",corpus/"tokenizer.json",corpus/"tokenizer_config.json",t/"items.json")
        assert (root/"language/articles.json").read_bytes()==(t/"articles.json").read_bytes()
        assert (root/"freegen/items.json").read_bytes()==(t/"items.json").read_bytes()
    execute("independent/audit_layers.py",root,out/"stock")
    execute("writer/audit.py",root,out/"writer")
    execute("independent/verify_writer.py",root,out/"writer")
    with tempfile.TemporaryDirectory() as temp:
        t=Path(temp)
        for name,source in (("src",root/"src"),("layers",root/"layers"),("layer-raw",root/"writer-collision/layer-raw")):
            (t/name).symlink_to(source.resolve(),target_is_directory=True)
        execute("independent/audit_layers.py",t,out/"corrected")
        execute("layers/analyze.py",t,out/"corrected-registered")
    execute("language/audit.py",root,out/"language")
    execute("independent/rotation_test.py",root,out/"rotation")
    json_output(out/"independent-numerics.json","independent/astra_numerics.py",root)
    execute("freegen/audit.py",root/"freegen/items.json",root/"freegen-raw",corpus/"tokenizer.json",out/"free-generation.json")
    execute("independent/freegen_independent.py",root,corpus/"tokenizer.json",out/"independent-free-generation.json",
            "--corpus",corpus/"gsm8k-test.jsonl")
    native=json.loads((out/"free-generation.json").read_text())["summary"]
    independent=json.loads((out/"independent-free-generation.json").read_text())
    for metric in ("owner_minus_installed_text_disagreement","owner_minus_installed_accuracy"):
        assert native[metric]["estimate"]==independent[metric]["estimate"]
        assert native[metric]["paired_question_bootstrap_95"]==independent[metric]["interval_95"]
    selection=json.loads((root/"service-evidence/confirmation-decision.json").read_text())
    if selection["eligible"]:
        execute("service/effects.py",root,out/"service")
        execute("independent/pause_metrics.py",root,out/"service/scored-offers.csv",out/"pause",
                "--plan",root/"independent/pause-plan.md","--mode","full")
    else:execute("service/audit.py",root,out/"service","smoke","development")
    execute("independent/astra_service.py",root,out/"service-exposure")
    execute("independent/worst_gaps.py",root,out/"service/scored-offers.csv",out/"worst-gaps")
    if (out/"service/effect.json").exists():
        execute("independent/service_summary.py",out/"service",out/"pause",out/"service-exposure",out/"service-publication")
        execute("independent/report_tables.py",out,out/"report-data")
    execute("independent/completion_time.py",root,out/"completion-time.json")
    execute("independent/service_controls.py",root,out/"service-controls.json")
    index=[]
    def result_hash(path):
        with gzip.open(path,"rt") as stream:
            data=json.load(stream)
        if "events" in data:
            value={k:[t for _,t in v] for k,v in data["events"].items()}
        elif "requests" in data:
            value={r["id"]:r["output_ids"] for r in data["requests"]}
        elif "offers" in data:
            value={r["id"]:[t for _,t in r["tokens"]] for r in data["offers"]}
        elif "raw_ids" in data:
            value=data["raw_ids"]
        elif "ids" in data:
            value=data["ids"]
        else:
            value=[[r["top_id"],r["logits_sha"]] for r in data["rows"]]
        return payload_hash(value)
    def record(stage,path,job,phase,inputs,steps,plan,side=""):
        index.append(dict(stage=stage,run=path.name.removesuffix(".json.gz"),job=job,phase=phase,
                          path=str(path.relative_to(root)),raw_sha=sha(path),input_sha=inputs,result_sha=result_hash(path),schedule_sha=steps,
                          source_plan_sha=plan,sidecar_sha=side))
    def payload_hash(obj):
        return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    # The original ledger classifies the failed stock gate as stage "original".
    # Preserve its identifiers and the original JSON serialization for all retained rows.
    for path in sorted((root/"layer-raw").glob("*.json.gz")):
        with gzip.open(path,"rt") as stream:
            data=json.load(stream)
        case=data["case"]
        input_sha=hashlib.sha256(json.dumps(data["input_sha"],sort_keys=True).encode()).hexdigest()
        receipt=data["receipt"]
        record("original",path,receipt["job"],"layer-"+case["phase"],input_sha,
               payload_hash(data["steps"]),receipt["plan_sha"])
    articles=json.loads((root/"language/articles.json").read_text())["articles"]
    articles={a["id"]:a for a in articles}
    for which,folder in (("owner_collision","writer-collision/layer-raw"),("writer","writer-raw"),
                         ("language","language-raw"),("free_generation","freegen-raw"),("service","layer-service-raw")):
        for p in sorted((root/folder).glob("*.json.gz")):
            with gzip.open(p,"rt") as f:d=json.load(f)
            side=""
            if which=="owner_collision":
                c=d["case"];k=c["phase"];job=d["receipt"]["job"];plan=d["receipt"]["plan_sha"]
                # Use the same serialization as the original registered per-position table.
                inp=hashlib.sha256(json.dumps(d["input_sha"],sort_keys=True).encode()).hexdigest()
                assert d["receipt"]["writer_sha256"]==json.loads((root/"writer-raw/runtime.json").read_text())["modules"]["owner"]
            elif which=="writer":
                k=d["arm"];job=json.loads((root/"writer-raw/runtime.json").read_text())["job"]
                inp=d["input_ids"];plan=sha(root/"writer/plan.json");side=d["data_sha"]
                assert side==sha(p.with_name(d["run"]+".npz"))
            elif which=="language":
                k=d["arm"];job=d["job"];inp=articles[d["article"]];plan=sha(root/"language/articles.json")
            elif which=="free_generation":
                k=d["arm"];job=d["job"];inp=d["input_sha"];plan=sha(root/"freegen/inputs.sha256")
            else:
                k=d["case"]["stage"];job=d["receipt"]["job"];plan=d["receipt"]["calendar"]
                inp=[d["phrase"],[{a:r[a] for a in ("id","arrival_ms","prompt_tokens","output_tokens","eligible","scored")} for r in d["offers"]]]
            input_digest=inp if which in ("owner_collision","free_generation") else payload_hash(inp)
            record(which,p,job,k,input_digest,payload_hash(d["steps"]),plan,side)
    index.sort(key=lambda x:(x["stage"],x["run"]))
    assert len({r["path"] for r in index})==len(index)
    for row in index:
        for key in ("raw_sha","input_sha","result_sha","schedule_sha","source_plan_sha"):
            assert len(row[key])==64 and len(bytes.fromhex(row[key]))==32,(row["run"],key)
    by_position={r["run"]:r for r in index if r["stage"]=="owner_collision"}
    with (out/"corrected-registered/runs.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            assert all(row[k]==by_position[row["run"]][k] for k in ("raw_sha","input_sha","schedule_sha"))
    assert len({r["result_sha"] for r in index if r["stage"]=="owner_collision" and r["phase"] in ("pilot","placements")})==1
    folders=("layer-raw","writer-raw","writer-collision/layer-raw",
             "language-raw","layer-service-raw","freegen-raw")
    assert {r["path"] for r in index}=={
        str(p.relative_to(root)) for folder in folders for p in (root/folder).glob("*.json.gz")
    }
    with (out/"run-index.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=index[0]);w.writeheader();w.writerows(index)
    assert len(index)==768
    assert sha(out/"run-index.csv")==json.loads((root/"receipts/scope.json").read_text())["retained_index_sha256"]
    expected=root/"tables"
    expected_paths={p.relative_to(expected) for p in expected.rglob("*") if p.is_file()}
    generated_paths={p.relative_to(out) for p in out.rglob("*") if p.is_file()}
    if expected_paths != generated_paths:
        raise ValueError(f"Table inventory differs: {sorted(expected_paths ^ generated_paths)}")
    differing=[p for p in sorted(expected_paths) if sha(expected/p)!=sha(out/p)]
    if differing:
        raise ValueError(f"Reproduced tables differ: {differing}")
    print(f"Verified {len(expected_paths)} expected tables byte for byte.")
    print("Reconstructed",len(index),"run ledgers. Index SHA-256",sha(out/"run-index.csv"))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args();run(args.root.resolve(),args.output.resolve())
