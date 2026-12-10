"""Resolve the exact loaded engine/extension locations against the checkout and model manifest."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("project",type=Path);p.add_argument("out",type=Path)
    args=p.parse_args();top=args.project.resolve();checkout=top/"omniserve"
    modules={}
    for name in ["omniserve.engine.llm_engine","omniserve.core.scheduler","omniserve.core.block_manager",
            "omniserve.worker.model_runner","omniserve.modeling.models.llama_w4a8_unpad",
            "omniserve_backend.fused_kernels","omniserve_backend.fused_attention_fine_grained_dense","flash_attn","block_sparse_attn"]:
        mod=importlib.import_module(name);path=Path(mod.__file__).resolve()
        modules[name]=dict(path=str(path),sha256=digest(path))
        if name.startswith("omniserve."):
            rel=name.replace(".","/")+".py"
            tag=subprocess.check_output(["git","-C",str(checkout),"show","HEAD:"+rel])
            assert hashlib.sha256(tag).hexdigest()==modules[name]["sha256"]
    files=json.loads((top/"model-blobs.json").read_text())
    files=files["siblings"] if isinstance(files,dict) else files
    model={}
    for r in files:
        filename=r.get("rfilename",r.get("path"))
        if filename:
            path=top/"checkpoint"/filename
            if path.is_file():
                h=digest(path)
                if "lfs" in r and r["lfs"]:assert h==r["lfs"].get("sha256",r["lfs"].get("oid"))
                model[filename]=h
    assert model["pytorch_model.bin"]=="1807a58fdd1fdcf6525066fdf5dcc2a6bad88361d9e1ee9f9e15a4f2baaf4ca5"
    revision=json.loads((top/"model-revision.json").read_text())["sha"]
    assert revision=="2151d7eaf3be6d2a99677f1369b6a8ca503fa729"
    cmd=["nvidia-smi","--query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem,memory.total","--format=csv"]
    data=dict(modules=modules,model=model,model_revision=revision,python=platform.python_version(),
              upstream=subprocess.check_output(["git","-C",str(checkout),"rev-parse","HEAD"],text=True).strip(),
              device=subprocess.check_output(cmd,text=True).strip(),job=os.getenv("SLURM_JOB_ID"),node=platform.node())
    with args.out.open("x") as f:json.dump(data,f,indent=2)
if __name__=="__main__":main()
