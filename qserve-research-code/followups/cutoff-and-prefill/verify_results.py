import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

result = Path(sys.argv[1])
original = Path(__file__).resolve().parent
with ZipFile(result) as archive:
    assert archive.testzip() is None, "ZIP CRC validation failed"
    print(f"ZIP verified ({result.stat().st_size:,} bytes, {len(archive.namelist())} entries)")

    def read_json(name):
        return json.loads(archive.read(name))

    status = read_json("status.json")
    print("status", status)
    if status["exit_code"]:
        print("Available summaries", [name for name in archive.namelist() if name.endswith("-summary.json")])
        raise SystemExit(1)

    manifest = read_json("window-manifest.json")
    calendar = read_json("service/calendar.json")
    assert manifest == json.loads((original / "window-manifest.json").read_text())
    assert calendar == json.loads((original / "run-calendar.json").read_text())
    assert Counter(win["stage"] for win in manifest) == {"calibration": 4, "fresh": 8}

    prefill = read_json("prefill-summary.json")
    expected_lengths = [128, 512, 1024, 1536, 2304, 4096]
    assert [row["prompt_tokens"] for row in prefill] == expected_lengths
    timings = read_json("prefill-raw.json")
    counts = Counter((row["prompt_tokens"], row["arm"]) for row in timings)
    assert counts == {(length, arm): 60 for length in expected_lengths for arm in ("rebuilt", "owner")}
    print("Prefill", json.dumps(prefill))

    for stage, total_cases in (("calibration", 8), ("fresh", 32)):
        cases = calendar[stage]
        assert len(cases) == total_cases
        with archive.open(f"ledger-audit-{stage}/runs.csv") as stream:
            runs = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8")))
        assert {row["run"] for row in runs} == {case["id"] for case in cases}
        assert len(runs) == total_cases and all(int(row["offers"]) == 48 for row in runs)
        assert all(f'layer-service-raw/{case["id"]}.json.gz' in archive.namelist() for case in cases)
        report = read_json(f"{stage}-summary.json")
        pairs = report["pairs"]
        assert len(pairs) == total_cases // 2
        print(stage, json.dumps({
            "cases": total_cases,
            "offers_per_cutoff": len(pairs) * 48,
            "qualified_1536": sum(row["qualified_1536"] for row in pairs),
            "qualified_1024": sum(row["qualified_1024"] for row in pairs),
            "token_mismatches": sum(row["output_token_mismatches"] for row in pairs),
            **report["summary"],
        }))
    receipt = read_json("provenance.json")["receipt"]
    print("Hardware and run", {key: value for key, value in receipt.items() if key in {"gpu", "device", "job"}})
