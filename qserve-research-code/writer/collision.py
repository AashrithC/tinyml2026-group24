"""Replicate the unchanged layer plan with the verified writer in every comparator."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"layers"))
import run as original
from probe import variants

def main(model):
    decision=json.loads((ROOT/"writer-raw/audit/writer-gate.json").read_text())
    if not decision["proceed_to_new_numerical_gate"]:
        print("metadata or repeat criterion failed; corrected comparison withheld",flush=True)
        return
    ctx, mods=variants()
    ctx.fused_attention_fine_grained_dense=mods["owner"]
    replacement=ROOT/"writer-collision"
    replacement.mkdir(exist_ok=True)
    for name in ("layers","src"):
        path=replacement/name
        if not path.exists():path.symlink_to(ROOT/name,target_is_directory=True)
    original.ROOT=replacement
    parent=original.setup
    def corrected_setup(*args):
        engine,receipt=parent(*args)
        receipt["writer_sha256"]=original.digest(Path(mods["owner"].__file__))
        return engine,receipt
    original.setup=corrected_setup
    original.main(model)

if __name__=="__main__":main(sys.argv[1])
