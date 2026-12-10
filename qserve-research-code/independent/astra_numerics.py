"""Retrospective CPU checks of archived QServe fields and teacher-forced predictions.

Run with Python and NumPy: python astra_numerics.py <study03>.
Writes JSON to stdout; reads the raw captures, plans and one model config.
"""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
import zipfile

import numpy as np


def read(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as handle:
        return json.load(handle)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(root):
    # The release may include extracted raw files instead of the original transfer ZIPs.
    checked = {}
    archives = ("2340f7700af030b28d54b2189b6f3452a5fb70cb92305347450e8679f0d89cb2",
                "52beae5c9463c180ebd85c3af6298cd10110d9541c5438d3ede6e847ccc809f5")
    for digest in archives:
        path = root/f"mit-export-{digest}.zip"
        if path.is_file():
            assert sha(path) == digest
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    assert archive.read(name) == (root/name).read_bytes()
                checked[digest] = len(archive.namelist())
    return checked


def quantizer_fields(key):
    key = key.astype(np.float64)
    low, high = key.min(axis=-1), key.max(axis=-1)
    assert np.all(low < high)
    return np.stack(((high-low)/15, -15*low/(high-low)), axis=1).astype(np.float16)


def rotate_again(key, position, base):
    # NeoX pairs component j with j + d/2. The kernel stores the result in FP16.
    first, second = np.split(key.astype(np.float64), 2, axis=-1)
    half = first.shape[-1]
    angle = position[:, None, None] * np.power(base, -np.arange(half)/half)
    c, s = np.cos(angle), np.sin(angle)
    return np.concatenate((c*first-s*second, s*first+c*second), axis=-1).astype(np.float16)


def close(actual, prediction):
    lo = np.nextafter(prediction, np.float16(-np.inf))
    hi = np.nextafter(prediction, np.float16(np.inf))
    return (lo <= actual) & (actual <= hi)


def writer(root):
    registry = root/"writer/plan.json"
    plan = read(registry)
    raw = root/"writer-raw"
    runtime = read(raw/"runtime.json")
    config_path = root/"receipts/checkpoint-config.json"
    config = read(config_path)
    identity = read(raw/f"identity-{runtime['job']}.json")
    assert sha(config_path) == identity["model"]["config.json"]
    assert config["rope_scaling"] is None and config["rope_theta"] == 500000
    assert (config["hidden_size"], config["num_attention_heads"], config["num_key_value_heads"]) == (4096, 32, 8)
    assert runtime["plan_sha"] == sha(registry)
    assert len(plan) == 27 and len(list(raw.glob("*.npz"))) == 27
    counts = defaultdict(Counter)
    observed = defaultdict(set)
    gross_fields = defaultdict(set)
    previous_end = -1
    for case in plan:
        fixture, arm, repeat = (case[k] for k in ("fixture", "arm", "repeat"))
        name = f"{fixture}-{arm}-r{repeat}"
        trace = read(raw/f"{name}.json.gz")
        assert trace["run"] == name and trace["data_sha"] == sha(raw/f"{name}.npz")
        assert previous_end < trace["started_ns"] < trace["ended_ns"]
        previous_end = trace["ended_ns"]
        assert trace["final_free"] == 12000
        assert [s["token"] for s in trace["steps"]] == trace["ids"]
        assert [s["kind"] for s in trace["steps"]] == ["prefill"] + ["decode"]*7
        counter = counts[arm]
        with np.load(raw/f"{name}.npz", allow_pickle=False) as data:
            pos = data["positions"]
            length = len(trace["input_ids"])
            assert list(pos) == [0, 1, 7, 31, 63, 64, 127, 255, length-2, length-1]
            for layer in (0, 15, 31):
                for kind in ("K", "V"):
                    key = data[f"{kind}{layer}_vectors"]
                    actual = data[f"{kind}{layer}_metadata"]
                    assert key.shape == (10, 8, 128) and actual.shape == (10, 2, 8)
                    assert key.dtype == actual.dtype == np.float16
                    assert np.isfinite(key).all() and np.isfinite(actual).all()
                    observed[fixture, layer, kind].add(hashlib.sha256(key.tobytes()).digest())
                    intended = quantizer_fields(key)
                    bad = ~close(actual, intended)
                    counter[f"{kind}_tested"] += actual.size
                    counter[f"{kind}_wrong"] += int(bad.sum())
                    counter[f"{kind}_any_exact_difference"] += int((actual!=intended).sum())
                    counter[f"{kind}_position_zero_wrong"] += int(bad[0].sum())
                    if kind == "V":
                        continue
                    second = quantizer_fields(rotate_again(key, pos, config["rope_theta"]))
                    reverse = quantizer_fields(rotate_again(key, -pos, config["rope_theta"]))
                    exact_second = actual.view(np.uint16) == second.view(np.uint16)
                    exact_first = actual.view(np.uint16) == intended.view(np.uint16)
                    counter["neither_exact_K_reference"] += int((~exact_first & ~exact_second).sum())
                    counter["bad_exact_second_rotation"] += int((bad & exact_second).sum())
                    counter["bad_close_reverse_rotation"] += int((bad & close(actual, reverse)).sum())
                    counter["heads_with_any_bad_field"] += int(bad.any(axis=1).sum())
                    counter["both_close_second_given_any_bad"] += int((bad.any(axis=1) & close(actual, second).all(axis=1)).sum())
                    for i,j,h in zip(*np.nonzero(bad)):
                        gross_fields[arm].add((fixture, layer, int(pos[i]), int(j), int(h)))
    assert len(observed) == 18 and all(len(values) == 1 for values in observed.values())
    for arm, c in counts.items():
        c["distinct_K_fields_with_any_wrong_across_repeats"] = len(gross_fields[arm])
    return {"per_writer": counts,
            "distinct_affected_across_writers_and_repeats": len(set.union(*gross_fields.values()))}


def language(root):
    raw = root/"language-raw"
    plan = root/"language/articles.json"
    runtime = read(raw/"runtime.json")
    assert runtime["articles_sha"] == sha(plan)
    articles = read(plan)["articles"]
    assert len(articles) == 32 and len({x["title"] for x in articles}) == 32
    arm_names = ("installed-1", "installed-2", "owner-1", "owner-2", "direct-1")
    order_rng = random.Random(594042)
    doc_values = []
    doc_counts = []
    greedy_witnesses = {}
    shared_off_target = []
    previous_end = -1
    for article in articles:
        actual_order = []
        rows = {}
        for name in arm_names:
            arm, rep = name.split("-")
            run = read(raw/f"{article['id']}-{arm}-r{rep}.json.gz")
            assert (run["article"], run["job"], run["repeat"], run["arm"]) == (article["id"], runtime["job"], int(rep), arm)
            actual_order.append((run["steps"][0]["begin"], run["steps"][-1]["end"], name))
            assert run["final_free"] == 12000 and len(run["steps"]) == len(run["rows"]) == 33
            rows[name] = run["rows"]
            last_end = -1
            for j, (step, row) in enumerate(zip(run["steps"], run["rows"])):
                assert row["target"] == step["forced"] == article["observed"][j]
                assert step["j"] == row["j"] == j and step["members"] == ["text"]
                assert step["kind"] == ("prefill" if j==0 or arm=="direct" else "decode")
                assert step["free"] == (11992 if j==0 else 11991)
                assert last_end < step["begin"] < step["end"]
                last_end = step["end"]
                if article["id"] == "a00" and j==1:
                    vector = np.load(raw/f"vector-{name}.npy", allow_pickle=False)
                    assert vector.shape == (128256,) and vector.dtype == np.float16
                    assert hashlib.sha256(vector.tobytes()).hexdigest() == row["logits_sha"]
                    z = vector.astype(np.float64)
                    assert int(z.argmax()) == row["top_id"] and z[row["target"]] == row["target_logit"]
                    assert abs(np.logaddexp.reduce(z) - row["log_normalizer"]) < 1e-9
        expected_order = list(arm_names)
        order_rng.shuffle(expected_order)
        ordered_runs = sorted(actual_order)
        assert expected_order == [name for _, _, name in ordered_runs]
        for begin,end,_ in ordered_runs:
            assert previous_end < begin < end
            previous_end = end
        assert len({r[0]["logits_sha"] for r in rows.values()}) == 1
        # At the start all runs have the original registered article prompt. Trace only
        # until the first observed-token intervention or until the greedy choices differ.
        for j, (s1,s2) in enumerate(zip(rows["installed-1"],rows["installed-2"])):
            if s1["top_id"] != s2["top_id"]:
                greedy_witnesses[article["id"]] = {"j":j,"stock_ids":[s1["top_id"],s2["top_id"]]}
                break
            if s1["top_id"] != s1["target"]:
                shared_off_target.append(article["id"])
                break
        metrics = defaultdict(list)
        for j in range(1, 33):
            a,b,p,q,d = [rows[name][j] for name in arm_names]
            assert a["logits_sha"] != b["logits_sha"] and p["logits_sha"] == q["logits_sha"]
            assert p == q
            ids = [row["top_id"] for row in (a,b,p,q,d)]
            s1,s2,owner,_,direct = ids
            target = p["target"]
            loss1,loss2,lossp,_,lossd = [r["log_normalizer"]-r["target_logit"] for r in (a,b,p,q,d)]
            assert min(loss1,loss2,lossp,lossd) >= 0
            values = {
                "stock_repeat_changed_top": s1!=s2, "owner_repeat_changed_top": owner!=q["top_id"],
                "each_stock_vs_owner": ((s1!=owner)+(s2!=owner))/2,
                "both_stock_agree_but_differ_from_owner": s1==s2 and s1!=owner,
                "owner_differs_from_both": owner not in (s1,s2),
                "at_least_one_stock_differs_owner": owner!=s1 or owner!=s2,
                "stock_r1_vs_owner": owner!=s1, "stock_r2_vs_owner": owner!=s2,
                "installed_top_hits_target": ((s1==target)+(s2==target))/2,
                "owner_top_hits_target": owner==target, "direct_top_hits_target": direct==target,
                "delta_top_hits_target": (owner==target)-((s1==target)+(s2==target))/2,
                "delta_top_agrees_direct": (owner==direct)-((s1==direct)+(s2==direct))/2,
                "stock_nll": (loss1+loss2)/2, "owner_nll": lossp, "direct_nll": lossd,
                "delta_nll": lossp-(loss1+loss2)/2,
                "delta_absolute_nll_discrepancy": abs(lossp-lossd)-(abs(loss1-lossd)+abs(loss2-lossd))/2,
            }
            for key,value in values.items():
                metrics[key].append(value)
        doc_values.append({key:np.mean(vals) for key,vals in metrics.items()})
        doc_counts.append({key:np.sum(vals) for key,vals in metrics.items()})
    # Resample intact articles. Both repeats stay with their 32 targets in every draw.
    boot = np.random.default_rng(594042).integers(0,32,size=(10000,32))
    result = {}
    for key in doc_values[0]:
        per_doc = np.array([row[key] for row in doc_values])
        ci = np.quantile(per_doc[boot].mean(axis=1), [.025,.975])
        result[key] = {"mean":float(per_doc.mean())}
        if per_doc.std() > 0:
            result[key]["percentile_95"] = ci.tolist()
        if "nll" not in key:
            result[key]["count_or_repeat_averaged_count"] = float(sum(row[key] for row in doc_counts))
            result[key]["articles_with_positive_count"] = int((per_doc>0).sum())
    return {"paired_article_metrics":result, "stock_diverged_on_greedy_prefix":greedy_witnesses,
            "articles_first_censored_by_shared_off_target":len(shared_off_target)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps({"verified_exports":provenance(args.root), "writer":writer(args.root),
                      "language":language(args.root)}, indent=2))
