"""Export selected experiment products through the authorized Open OnDemand file browser."""
import argparse,base64,hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

def main():
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("paths",nargs="+",type=Path);a=p.parse_args()
    target=Path(a.name+".zip")
    with ZipFile(target,"x",ZIP_DEFLATED) as out:
        for path in a.paths:
            if not path.exists():continue
            for f in (sorted(path.rglob("*")) if path.is_dir() else [path]):
                if f.is_file():out.write(f)
    data=target.read_bytes()
    with Path(a.name+"-transfer.txt").open("x") as f:
        f.write(hashlib.sha256(data).hexdigest()+"\n"+base64.b64encode(data).decode())
if __name__=="__main__":main()
