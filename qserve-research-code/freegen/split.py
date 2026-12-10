"""Provide small independently addressed transfer parts when the complete transfer exceeds 1.5 MB."""
import base64
import json
from pathlib import Path
from common import sha
path=Path("freegen-output.zip")
data=path.read_bytes()
if (Path("freegen-output-transfer.txt").stat().st_size>1_500_000):
    names=[]
    for i,start in enumerate(range(0,len(data),750_000)):
        part=data[start:start+750_000]
        name=f"freegen-output-part{i:02d}.txt"
        with Path(name).open("x") as f:f.write(sha(part)+"\n"+base64.b64encode(part).decode())
        names.append([name,len(part),sha(part)])
    with Path("freegen-output-parts.json").open("x") as f:
        json.dump(dict(archive_sha=sha(data),parts=names),f)
