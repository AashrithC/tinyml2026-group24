"""Decide whether a traffic stage is warranted from audited predecessors."""
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean
from audit import inspect

def decision(root, stage):
    spec=importlib.util.spec_from_file_location("original_layer_audit",root/"layers/analyze.py")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    result,rows=m.audit(root/"writer-collision",root/"service-evidence/collision")
    assert result["passed"]
    pilot=[r for r in rows if r["phase"]=="pilot" and r["mode"]=="interleaved"]
    whole=[r for r in rows if r["phase"]=="placements"]
    allowed=len(pilot)==3 and all(r["joint"] for r in pilot) and len(whole)==228 and not any(r["joint"] for r in whole)
    if not allowed:return dict(eligible=False,reason="controlled collision criterion")
    if stage=="development":return dict(eligible=True,reason="complete whole comparison and joint pilots")
    runs,_=inspect(root,["smoke","development"],root/"service-evidence/development")
    actual=[r for r in runs if r["stage"]=="development"]
    smoke=[r for r in runs if r["stage"]=="smoke" and r["arm"]=="interleaved"]
    active=sum(r["interposed_decodes"]>0 for r in actual if r["arm"]=="interleaved")
    plan=json.loads((root/"service/calendar.json").read_text())
    times={a:[r["elapsed_s"] for r in actual if r["arm"]==a] for a in ("whole","consecutive","interleaved","native")}
    forecast=sum(mean(times[c["arm"]]) for c in plan["confirmation"]+plan["transfer"])
    upper=sum(max(times[c["arm"]]) for c in plan["confirmation"]+plan["transfer"])
    return dict(eligible=active>=2 and len(smoke)==1 and smoke[0]["interposed_decodes"]>0,
                active_calibration_windows=active,estimated_seconds=forecast,wall_minutes=math.ceil((upper*1.25+180)/60),
                measured_block_seconds={w:round(sum(r["elapsed_s"] for r in actual if r["block"]==w),3) for w in sorted({r["block"] for r in actual})})

if __name__=="__main__":
    import sys
    d=decision(Path(sys.argv[1]),sys.argv[2]);print(json.dumps(d))
    sys.exit(0 if d["eligible"] else 3)
