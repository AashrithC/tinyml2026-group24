"""Plan two paired QServe scheduling sweeps and run one suite on the GPU."""

import argparse
import json
import random
from pathlib import Path

import extension

RATES_BY_SUITE = {"pieces-1p5x": "1p5x", "pieces-2x": "2x"}
SUITES = tuple(RATES_BY_SUITE)
RATES = {"1x": (1, 1), "1p5x": (3, 2), "2x": (2, 1)}


def scale_arrivals(rows, numerator, denominator):
    # Round to the nearest millisecond, preserving row order for tied arrivals.
    return [
        dict(row, arrival_ms=(2 * row["arrival_ms"] * denominator + numerator) // (2 * numerator))
        for row in rows
    ]


def prepare(archive, destination):
    manifest = extension.prepare(archive, destination)
    fresh = [window for window in manifest if window["stage"] == "fresh"]
    service = destination / "service"
    replay_path = service / "replay.py"
    replay = extension.change_once(
        replay_path.read_text(), "suspended.advance(8)", 'suspended.advance(case.get("piece_layers", 8))'
    )
    replay_path.write_text(replay)
    audit_path = service / "audit.py"
    audit = extension.change_once(
        audit_path.read_text(),
        "assert tails[key]==[[0,8],[8,16],[16,24],[24,32]]",
        'width=c.get("piece_layers", 8)\n'
        '                        assert width in (4,8,16)\n'
        '                        assert tails[key]==[[lo,lo+width] for lo in range(0,32,width)]',
    )
    audit_path.write_text(audit)

    conditions = {
        suite: [(rate, 1024, width) for width in (16, 8, 4)]
        for suite, rate in RATES_BY_SUITE.items()
    }
    calendar = {suite: [] for suite in SUITES}
    rng = random.Random(594161024)
    for window in fresh:
        block = window["block"]
        base_trace = Path("service/traces") / f"{block}.json"
        rows = json.loads((destination / base_trace).read_text())
        traces = {"1x": base_trace}
        for rate, (numerator, denominator) in RATES.items():
            if rate == "1x":
                continue
            path = base_trace.with_name(f"{block}-{rate}.json")
            extension.write_json(destination / path, scale_arrivals(rows, numerator, denominator))
            traces[rate] = path

        for suite, configs in conditions.items():
            order = rng.sample(configs, len(configs))
            for repeat, sequence in enumerate((order, order[::-1]), 1):
                for rate, cutoff, width in sequence:
                    path = traces[rate]
                    calendar[suite].append({
                        "id": f"{suite}-{block}-r{repeat}-{rate}-cutoff{cutoff}-layers{width}",
                        "stage": suite,
                        "block": block,
                        "repeat": repeat,
                        "arm": "interleaved",
                        "cutoff": cutoff,
                        "piece_layers": width,
                        "arrival_rate": rate,
                        "trace": path.as_posix(),
                        "trace_sha": extension.digest((destination / path).read_bytes()),
                    })
    extension.write_json(service / "calendar.json", calendar)
    extension.write_json(destination / "window-manifest.json", fresh)
    return fresh, calendar


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("working", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("suite", choices=SUITES)
    args = parser.parse_args()
    extension.run(args.model, args.inputs, args.working, args.result, sweep=args.suite)
