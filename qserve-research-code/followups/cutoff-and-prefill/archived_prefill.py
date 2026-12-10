"""Recover the short-prompt prefill timing pilot from the archived reply ledgers."""

import argparse
import gzip
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import median

from extension import archived_inputs, require


def paired_summary(pairs):
    stock, patched = zip(*pairs)
    return dict(pairs=len(pairs), installed_ms=median(stock), patched_ms=median(patched),
                paired_delta_ms=median(b - a for a, b in pairs),
                paired_delta_pct=median(100 * (b / a - 1) for a, b in pairs))


def recover(archive):
    cases = defaultdict(dict)
    with zipfile.ZipFile(archive) as bundle:
        read = archived_inputs(bundle)
        items = {r["id"]: len(r["ids"]) for r in json.loads(read("freegen/items.json"))["items"]}
        for name in bundle.namelist():
            if not (name.startswith("freegen-raw/") and name.endswith(".json.gz")):
                continue
            row = json.loads(gzip.decompress(read(name)))
            before, after, kind, *_ = row["steps"][0]
            require(kind == "prefill" and after > before, f"Invalid timing in {name}")
            key = (row["item"], row["repeat"])
            require(row["arm"] not in cases[key], f"Duplicate timing in {name}")
            cases[key][row["arm"]] = (row["order"], (after - before) / 1e6, row["input_sha"])
    require(set(cases) == {(item, rep) for item in items for rep in (1, 2)}, "Missing GSM8K timing pair")
    rows = []
    for (item, rep), writers in sorted(cases.items()):
        stock_order, stock_ms, stock_input = writers["installed"]
        patched_order, patched_ms, patched_input = writers["owner"]
        require(stock_input == patched_input and abs(stock_order - patched_order) == 1,
                f"Unmatched case {item}, repeat {rep}")
        rows.append(dict(item=item, repeat=rep, prompt_tokens=items[item],
                         first_pair=min(stock_order, patched_order) == 0,
                         patched_ran_first=patched_order < stock_order,
                         installed_ms=stock_ms, patched_ms=patched_ms))

    def values(predicate):
        return [(row["installed_ms"], row["patched_ms"]) for row in rows if predicate(row)]

    return dict(prompt_tokens=[min(items.values()), max(items.values())], unique_prompts=len(items),
                all_pairs=paired_summary(values(lambda row: True)),
                omit_first_pair_per_process=paired_summary(values(lambda row: not row["first_pair"])),
                by_repeat={rep: paired_summary(values(lambda row: row["repeat"] == rep)) for rep in (1, 2)},
                observations=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(recover(args.archive), indent=2))
