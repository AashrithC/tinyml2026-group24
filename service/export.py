"""Export the completed raw blocks in bounded, individually checksummed archives."""
import base64
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

stage=sys.argv[1]
phases=("smoke","development") if stage=="development" else ("confirmation","transfer")
plan=json.loads(Path("service/calendar.json").read_text())
files=[p for p in sorted(Path("service-evidence").rglob("*")) if p.is_file()]
raw=Path("layer-service-raw")
for phase in phases:
    files.extend([raw/("service-warm-"+phase+".json.gz")]+[raw/(c["id"]+".json.gz") for c in plan[phase]])
groups=[[]];size=0
for p in files:
    if groups[-1] and size+p.stat().st_size>1_500_000:
        groups.append([]);size=0
    groups[-1].append(p);size+=p.stat().st_size
for i,part in enumerate(groups,1):
    prefix=f"service-{stage}-part-{i:02d}"
    path=Path(prefix+".zip")
    with ZipFile(path,"x",ZIP_DEFLATED) as z:
        for p in part:z.write(p)
    data=path.read_bytes();h=hashlib.sha256(data).hexdigest()
    with Path(prefix+"-transfer.txt").open("x") as f:f.write(h+"\n"+base64.b64encode(data).decode())
print(stage,len(files),"members in",len(groups),"verified parts")
