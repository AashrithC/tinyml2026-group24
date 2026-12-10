"""Test a second RoPE rotation against captured QServe KV4 fields (CPU, NumPy)."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fields(vectors):
    """FP32 extrema and division, then the actual FP16 storage boundary."""
    vectors = vectors.astype(np.float32)
    low, high = vectors.min(axis=-1), vectors.max(axis=-1)
    span = high - low
    assert np.all(span > 0)
    return np.stack([span / np.float32(15), np.float32(-15) * low / span], axis=-1).astype(np.float16)


def extra_rotation(vectors, positions, theta):
    """GPT-NeoX split halves, no scaling. Shape is position x KV head x coordinate."""
    width = vectors.shape[-1]
    indices = np.arange(0, width, 2, dtype=np.float32)
    angles = positions.astype(np.float32)[:, None] / np.power(theta, indices / np.float32(width))
    cosines = np.cos(angles)[:, None, :]
    sines = np.sin(angles)[:, None, :]
    x, y = np.split(vectors.astype(np.float32), 2, axis=-1)
    rotated = np.concatenate([cosines * x - sines * y, cosines * y + sines * x], axis=-1)
    return rotated.astype(np.float16)


def fp16_rank(values):
    """Monotone integer rank, collapsing signed zero."""
    assert np.isfinite(values).all() and values.dtype == np.float16
    bits = values.view(np.uint16).astype(np.int32)
    magnitude = bits & 0x7fff
    return np.where(bits & 0x8000, -magnitude, magnitude)


def measure(vectors, actual, positions, theta):
    wrong = positions.copy()
    wrong[1:] = np.roll(positions[1:], -1)
    refs = {"baseline": fields(vectors)}
    for name, angles in (("forward", positions), ("reverse", -positions), ("wrong", wrong)):
        refs[name] = fields(extra_rotation(vectors, angles, theta))
    actual_rank = fp16_rank(actual)
    ranks = {k: fp16_rank(v) for k, v in refs.items()}
    dist = {k: np.abs(v - actual_rank) for k, v in ranks.items()}
    hits = {k: v <= 1 for k, v in dist.items()}
    failed = ~hits["baseline"]
    sep = np.abs(ranks["baseline"] - ranks["forward"]) > 2
    unique = sep.copy()
    for k in ("reverse", "wrong"):
        unique &= np.abs(ranks[k] - ranks["forward"]) > 2
    both = hits["baseline"] & hits["forward"]
    neither = ~hits["baseline"] & ~hits["forward"]
    stats = {
        "fields": actual.size,
        "zero_fields": actual[0].size, "zero_failed": failed[0].sum(),
        "baseline_failed": failed.sum(), "failed_nonseparable": (failed & ~sep).sum(),
        "separable": sep.sum(), "sep_baseline": (sep & hits["baseline"] & ~both).sum(),
        "sep_forward": (sep & hits["forward"] & ~both).sum(), "sep_both": (sep & both).sum(),
        "sep_neither": (sep & neither).sum(), "failed_distinct_from_all": (failed & unique).sum(),
        "failed_distinct_from_all_forward": (failed & unique & hits["forward"]).sum(),
        "vectors": failed.shape[0] * failed.shape[1], "failed_vectors": failed.any(axis=-1).sum(),
        "failed_vectors_forward_pair": (failed.any(axis=-1) & hits["forward"].all(axis=-1)).sum(),
    }
    for k in ("forward", "reverse", "wrong"):
        stats["failed_hit_" + k] = (failed & hits[k]).sum()
    return refs, dist, wrong, sep, unique, {k: int(v) for k, v in stats.items()}


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root, output):
    raw = root / "writer-raw"
    plan = root / "writer/plan.json"
    config_path = root / "receipts/checkpoint-config.json"
    config = json.loads(config_path.read_text())
    assert sha(config_path) == "2430cee764b6530ff8673cf9ba8561e1d5a33152d503cd0de909ff5718261441"
    assert (config["hidden_size"], config["num_attention_heads"], config["num_key_value_heads"]) == (4096,32,8)
    assert config["rope_theta"] == 500000 and config["rope_scaling"] is None
    theta = np.float32(config["rope_theta"])
    runtime = json.loads((raw / "runtime.json").read_text())
    assert sha(plan) == runtime["plan_sha"]
    runs = {(row["fixture"], row["arm"], row["repeat"]) for row in json.loads(plan.read_text())}
    expected = {(f,a,r) for f in ("license","varied","periodic") for a in ("installed","rebuilt","owner") for r in (1,2,3)}
    assert runs == expected
    stems = {f"{f}-{a}-r{r}" for f,a,r in runs}
    assert {p.stem for p in raw.glob("*.npz")} == stems
    for arm in ("rebuilt","owner"):
        assert runtime["modules"][arm] == json.loads((raw / f"build-{arm}.json").read_text())["binary"]
    output.mkdir(exist_ok=True, parents=True)
    summaries = defaultdict(Counter)
    run_list, header = [], ["run","fixture","arm","repeat","layer","kind","position","wrong_position","head","field","stored"]
    names = ("baseline","forward","reverse","wrong")
    header += [f"{name}_ref" for name in names] + [f"{name}_distance" for name in names] + ["separable","forward_distinct_from_all"]
    with (output / "rotation-fields.csv.gz").open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as compressed, io.TextIOWrapper(compressed, newline="") as table:
        writer = csv.writer(table)
        writer.writerow(header)
        for fixture, arm, repeat in sorted(runs):
            name = f"{fixture}-{arm}-r{repeat}"
            path = raw / (name + ".npz")
            run_path = raw / (name + ".json.gz")
            with gzip.open(run_path, "rt") as handle:
                record = json.load(handle)
            assert (record["fixture"],record["arm"],record["repeat"],record["run"]) == (fixture,arm,repeat,name)
            assert sha(path) == record["data_sha"]
            run_list.append(dict(run=name, vectors_sha256=record["data_sha"], log_sha256=sha(run_path)))
            n = len(record["input_ids"])
            assert n == (2304 if fixture == "periodic" else 513)
            with np.load(path, allow_pickle=False) as z:
                positions = z["positions"]
                assert positions.tolist() == [0,1,7,31,63,64,127,255,n-2,n-1]
                for layer in (0,15,31):
                    for kind in ("K","V"):
                        vectors = z[f"{kind}{layer}_vectors"]
                        stored = z[f"{kind}{layer}_metadata"].transpose(0,2,1)
                        assert vectors.dtype == np.float16 and vectors.shape == (10,8,128)
                        assert np.isfinite(vectors).all() and stored.shape == (10,8,2)
                        refs, dist, wrong, sep, unique, stats = measure(vectors, stored, positions, theta)
                        assert np.array_equal(refs["forward"][0], refs["baseline"][0])
                        summaries[fixture,arm,kind].update(stats)
                        for idx in np.ndindex(stored.shape):
                            p,h,f = idx
                            writer.writerow([name,fixture,arm,repeat,layer,kind,int(positions[p]),int(wrong[p]),h,("scale","zero")[f],float(stored[idx]),
                                             *(float(refs[k][idx]) for k in names), *(int(dist[k][idx]) for k in names),
                                             int(sep[idx]),int(unique[idx])])
    rows = [dict(fixture=f,arm=a,kind=k,**stats) for (f,a,k),stats in sorted(summaries.items())]
    assert len(rows) == 18 and all(row["fields"] == 1440 and row["vectors"] == 720 for row in rows)
    write_csv(output / "rotation-summary.csv", rows)
    write_csv(output / "rotation-inputs.csv", run_list)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("artifact_root", type=Path, help="Directory containing writer-raw/, writer/, receipts/")
    args.add_argument("output_dir", type=Path)
    parsed = args.parse_args()
    run(parsed.artifact_root, parsed.output_dir)
