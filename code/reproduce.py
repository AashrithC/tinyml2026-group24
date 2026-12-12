"""Regenerate every committed table and both figures on CPU from the raw GPU outputs.

Usage: python code/reproduce.py OUTDIR   (./run.sh installs the pinned packages and calls this)

1. Unpack the raw ledgers in results/*/*-raw.zip into a temporary study root that links the study
   inputs in code/, then run the analysis scripts in code/.
2. Write the tables to OUTDIR/cache-fix and OUTDIR/scheduling, mirroring results/, and compare
   them byte for byte with the committed tables.
3. Redraw Figures 1 and 2 into OUTDIR. PNG bytes vary across platforms, so they are not compared.
4. Recompute the follow-up summaries from results/scheduling/followups/*/results.zip and compare
   them with the committed summaries. Re-derive the follow-up replay plans from code/ and compare
   them with the plans recorded in the result ZIPs.
5. Print a checklist of headline numbers read from the regenerated tables.

Exits with status 1 if any output differs.
"""
import argparse
import csv
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True

CODE = Path(__file__).resolve().parent
RESULTS = CODE.parent / "results"
FOLLOWUPS = RESULTS / "scheduling/followups"
RAW = (RESULTS / "cache-fix/cache-fix-raw.zip", RESULTS / "scheduling/scheduling-raw.zip")
MARKER = ".reproduce-output"
# The analysis scripts write one flat layout; results/ groups it by experiment.
CACHE_FIX = {"writer", "rotation", "language", "free-generation.json", "independent-numerics.json"}
RENAMED = {
    "report-data/quantizer-errors.csv": "cache-fix/quantizer-errors.csv",
    "report-data/free-reply-pairs.csv": "cache-fix/free-reply-pairs.csv",
    "report-data/collision-positions.csv": "scheduling/collision-positions.csv",
}
# Paths in the result ZIPs where each follow-up recorded its replay plan.
PLAN_PREFIXES = {
    "cutoff-and-prefill": ("",),
    "load-and-piece-size": ("load/", "pieces/"),
    "piece-size-under-load": ("pieces-1p5x/", "pieces-2x/"),
}


class Run:
    def __init__(self, out, temp):
        self.out, self.temp = out, temp
        self.logs = out / "logs"
        self.logs.mkdir()
        self.failures = []
        self.env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
        self.env.pop("PYTHONOPTIMIZE", None)

    def python(self, script, *args, log=None):
        """Run a script from code/ and return its standard output."""
        name = log or Path(script).stem
        command = [sys.executable, str(CODE / script), *map(str, args)]
        done = subprocess.run(command, cwd=self.temp, env=self.env, capture_output=True)
        with (self.logs / f"{name}.log").open("ab") as stream:
            stream.write(b"$ " + " ".join(command).encode() + b"\n" + done.stdout + done.stderr)
        if done.returncode:
            sys.stderr.buffer.write(done.stderr[-4000:])
            raise SystemExit(f"FAILED: {script} (exit {done.returncode}). Log: {self.logs / name}.log")
        return done.stdout

    def compare(self, produced, expected, label):
        if not expected.is_file():
            self.failures.append(f"{label}: missing committed file {expected}")
        elif produced.read_bytes() != expected.read_bytes():
            self.failures.append(f"{label}: {produced} differs from {expected}")
        else:
            return True
        return False


def destination(name):
    if name in RENAMED:
        return RENAMED[name]
    return ("cache-fix/" if name.split("/")[0] in CACHE_FIX else "scheduling/") + name


def study_root(temp):
    """Raw ledgers plus links to the inputs they were measured with, in the original layout."""
    root = temp / "study"
    root.mkdir()
    for archive in RAW:
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(root)
    for name in ("writer", "layers", "language", "freegen", "service"):
        (root / name).symlink_to(CODE / name, target_is_directory=True)
    (root / "receipts").mkdir()
    (root / "receipts/checkpoint-config.json").symlink_to(CODE / "environment/checkpoint-config.json")
    (root / "inputs").mkdir()
    (root / "inputs/azure-conversation.csv").symlink_to(CODE / "inputs/azure-conversation.csv")
    # The single-writer collision runs reuse the layer plan with their own ledgers.
    collision = temp / "collision"
    collision.mkdir()
    (collision / "layers").symlink_to(CODE / "layers", target_is_directory=True)
    (collision / "layer-raw").symlink_to(root / "writer-collision/layer-raw", target_is_directory=True)
    return root, collision


def tables(run, root, collision):
    work = run.temp / "tables"
    run.python("independent/audit_layers.py", root, work / "stock", log="stock-layers")
    run.python("writer/audit.py", root, work / "writer", log="writer")
    run.python("independent/verify_writer.py", root, work / "writer")
    run.python("independent/audit_layers.py", collision, work / "corrected", log="corrected-layers")
    run.python("layers/analyze.py", collision, work / "corrected-registered")
    run.python("language/audit.py", root, work / "language", log="language")
    run.python("independent/rotation_test.py", root, work / "rotation")
    numerics = json.loads(run.python("independent/astra_numerics.py", root))
    (work / "independent-numerics.json").write_text(json.dumps(numerics, indent=2, sort_keys=True) + "\n")
    run.python("freegen/audit.py", root / "freegen/items.json", root / "freegen-raw",
               CODE / "environment/tokenizer.json", work / "free-generation.json", log="free-generation")
    run.python("service/effects.py", root, work / "service", log="service")
    offers = work / "service/scored-offers.csv"
    run.python("independent/pause_metrics.py", root, offers, work / "pause", "--mode", "full")
    run.python("independent/astra_service.py", root, work / "service-exposure")
    run.python("independent/worst_gaps.py", root, offers, work / "worst-gaps")
    run.python("independent/service_summary.py", work / "service", work / "pause", work / "service-exposure",
               work / "service-publication")
    run.python("independent/report_tables.py", work, work / "report-data")
    run.python("independent/completion_time.py", root, work / "completion-time.json")
    run.python("independent/service_controls.py", root, work / "service-controls.json")

    produced = set()
    for path in sorted(p for p in work.rglob("*") if p.is_file()):
        target = destination(path.relative_to(work).as_posix())
        (run.out / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, run.out / target)
        produced.add(target)
    committed = {p.relative_to(RESULTS).as_posix() for p in RESULTS.rglob("*")
                 if p.is_file() and not p.name.startswith(".") and p.suffix not in (".zip", ".png")
                 and FOLLOWUPS not in p.parents}
    for name in sorted(committed - produced):
        run.failures.append(f"table not regenerated: results/{name}")
    for name in sorted(produced - committed):
        run.failures.append(f"regenerated table has no committed copy: {name}")
    same = sum(run.compare(run.out / name, RESULTS / name, "table") for name in sorted(produced & committed))
    return same, len(committed)


def figures(run):
    cache_fix, scheduling = run.out / "cache-fix", run.out / "scheduling"
    run.python("independent/plot_scales.py", cache_fix / "rotation/rotation-fields.csv.gz",
               cache_fix / "key-scales.png")
    run.python("independent/plot_collision.py", scheduling / "corrected/layer-runs.csv",
               scheduling / "collision.png")
    return [cache_fix / "key-scales.png", scheduling / "collision.png"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def followups(run):
    sys.path.insert(0, str(CODE / "followups"))
    import extension

    out = run.out / "scheduling/followups"
    produced = []

    def write(name, data):
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        produced.append(name)

    # Cutoff and prefill: the per-stage and prefill summaries were written on the GPU by extension.py.
    name = "cutoff-and-prefill"
    archive = FOLLOWUPS / name / "results.zip"
    extracted = run.temp / name
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(extracted)
    calendar = json.loads((extracted / "service/calendar.json").read_text())
    for stage, cases in calendar.items():
        summary = extension.replay_results(extracted, {stage: cases})[stage]
        write(f"{name}/{stage}-summary.json", (json.dumps(summary, indent=2) + "\n").encode())
    prefill = extension.summarize_prefill(json.loads((extracted / "prefill-raw.json").read_text()))
    write(f"{name}/prefill-summary.json", (json.dumps(prefill, indent=2) + "\n").encode())
    write(f"{name}/archived-prefill-pilot.json",
          run.python(f"followups/{name}/archived_prefill.py", CODE / "freegen/items.json", RAW[0]))
    run.python(f"followups/{name}/verify_results.py", archive, log="verify-cutoff-and-prefill")

    # Load and piece-size sweeps: summarize.py reads the result ZIP directly.
    name = "load-and-piece-size"
    write(f"{name}/summary.json", run.python(f"followups/{name}/summarize.py", FOLLOWUPS / name / "results.zip",
                                            log=f"summarize-{name}"))
    name = "piece-size-under-load"
    archive = FOLLOWUPS / name / "results.zip"
    summary = run.python(f"followups/{name}/summarize.py", archive, log=f"summarize-{name}")
    write(f"{name}/summary.json", summary.removesuffix(b"\n"))  # The launcher stored it without a newline.
    with zipfile.ZipFile(archive) as bundle:
        if bundle.read("summary.json") != summary.removesuffix(b"\n"):
            run.failures.append(f"follow-up: summary.json inside {archive} differs from the recomputed one")

    same = sum(run.compare(out / item, FOLLOWUPS / item, "follow-up summary") for item in produced)
    committed = sorted(p.relative_to(FOLLOWUPS).as_posix() for p in FOLLOWUPS.rglob("*.json"))
    for item in sorted(set(committed) - set(produced)):
        run.failures.append(f"follow-up summary not regenerated: {item}")

    # Replay plans: re-derive them from code/ and compare with the copies the GPU jobs recorded.
    plans = run.temp / "plans"
    extension.prepare(CODE, plans / "cutoff-and-prefill")
    for name in ("load-and-piece-size", "piece-size-under-load"):
        sweep = load_module(f"sweep_{name.replace('-', '_')}", CODE / "followups" / name / "sweep.py")
        sweep.prepare(CODE, plans / name)
    plan_files = 0
    for name, prefixes in PLAN_PREFIXES.items():
        files = sorted(p for p in (plans / name).rglob("*") if p.is_file())
        with zipfile.ZipFile(FOLLOWUPS / name / "results.zip") as bundle:
            members = set(bundle.namelist())
            for prefix in prefixes:
                for path in files:
                    member = prefix + path.relative_to(plans / name).as_posix()
                    if member not in members or bundle.read(member) != path.read_bytes():
                        run.failures.append(f"follow-up plan: {name} {member} differs from the plan derived from code/")
                    plan_files += 1
    recorded = CODE / "followups/cutoff-and-prefill"
    run.compare(plans / "cutoff-and-prefill/service/calendar.json", recorded / "run-calendar.json", "follow-up plan")
    run.compare(plans / "cutoff-and-prefill/window-manifest.json", recorded / "window-manifest.json", "follow-up plan")
    return same, len(committed), plan_files


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def checklist(out):
    cache_fix, scheduling = out / "cache-fix", out / "scheduling"
    scalar = json.loads((cache_fix / "writer/scalar-check.json").read_text())
    tested = {scalar[arm]["K"]["tested"] for arm in ("installed", "rebuilt", "owner")}
    stock = [r for r in rows(cache_fix / "rotation/rotation-summary.csv")
             if r["kind"] == "K" and r["arm"] in ("installed", "rebuilt")]
    replies = json.loads((cache_fix / "free-generation.json").read_text())
    questions = len(replies["paired_questions"])
    changed = {arm: questions - replies["summary"]["counts"][arm]["same_text"] for arm in ("installed", "owner")}
    language = json.loads((cache_fix / "language/language-summary.json").read_text())
    identical = {arm: language["arm_metrics"][arm]["identical_repeated_logits"] for arm in ("installed", "owner")}
    layer_runs = rows(scheduling / "corrected/layer-runs.csv")
    whole = [r["joint"] == "True" for r in layer_runs if r["phase"] == "placements"]
    split = [r["joint"] == "True" for r in layer_runs if r["phase"] == "pilot" and r["arm"] == "interleaved"]
    pause = json.loads((scheduling / "pause/summary.json").read_text())["confirmation"]
    effect = json.loads((scheduling / "service/effect.json").read_text())
    fresh = json.loads((scheduling / "followups/cutoff-and-prefill/fresh-summary.json").read_text())["pairs"]
    offers = 48 * len(fresh)
    return [
        ("Key scales off by >1 half-precision step, installed / rebuilt / single writer (of 4,320)",
         f'{scalar["installed"]["K"]["above_one"]} / {scalar["rebuilt"]["K"]["above_one"]} / '
         f'{scalar["owner"]["K"]["above_one"]} of {"/".join(map(str, sorted(tested)))}', "764 / 788 / 0 of 4320"),
        ("Stock-build errors matched by a second rotation",
         f'{sum(int(r["failed_hit_forward"]) for r in stock)}/{sum(int(r["baseline_failed"]) for r in stock)}',
         "1552/1552"),
        ("GSM8K replies that changed between processes, installed vs single writer",
         f'{changed["installed"]}/{questions} vs {changed["owner"]}/{questions}', "44/48 vs 0/48"),
        ("WikiText targets with identical repeated logits, single writer vs installed",
         f'{identical["owner"]}/{language["scored_targets"]} vs {identical["installed"]}', "1024/1024 vs 0"),
        ("Selected collision, both deadlines met: whole-prompt placements vs interleaved repeats",
         f"{sum(whole)}/{len(whole)} vs {sum(split)}/{len(split)}", "0/228 vs 3/3"),
        ("Trace replay, change in time above the 100 ms gap budget per request (ms)",
         f'{pause["delta_excess_ms"]:+.0f}', "-733"),
        ("Trace replay, change in first-token time (ms)", f'{pause["delta_first_ms"]:+.0f}', "+122"),
        ("Trace replay, change in joint deadline attainment (percentage points)",
         f'{100 * effect["mean_difference"]:+.2f}', "+0.26"),
        ("Follow-up, requests meeting both deadlines with a 1,024- vs 1,536-token cutoff",
         f'{sum(p["qualified_1024"] for p in fresh)}/{offers} vs {sum(p["qualified_1536"] for p in fresh)}/{offers}',
         "386/768 vs 5/768"),
    ]


def prepare_output(out):
    if out.exists() and any(out.iterdir()):
        if not (out / MARKER).is_file():
            raise SystemExit(f"{out} is not empty and was not written by this script. Choose a new directory.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("Written by code/reproduce.py; replaced on the next run.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="directory for the regenerated tables, figures and logs")
    out = parser.parse_args().output.resolve()
    if not __debug__:
        raise SystemExit("Run without -O: the analysis scripts check their inputs with assert statements.")
    prepare_output(out)
    if sys.version_info < (3, 12):
        print("Warning: Python 3.12 changed how sum() rounds floats and the committed tables follow 3.12, "
              "so expect last-digit differences with this Python.", flush=True)
    versions = {"python": platform.python_version()}
    for module in ("numpy", "tokenizers", "matplotlib"):
        versions[module] = __import__(module).__version__
    print("Versions:", ", ".join(f"{k} {v}" for k, v in versions.items()), flush=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="qserve-reproduce-") as directory:
        run = Run(out, Path(directory))
        print("Running the analysis scripts on the raw ledgers ...", flush=True)
        root, collision = study_root(run.temp)
        same, total = tables(run, root, collision)
        drawn = figures(run)
        print("Recomputing the follow-up summaries and replay plans ...", flush=True)
        same_followups, total_followups, plan_files = followups(run)
    lines = [
        f"Tables identical to results/: {same}/{total}",
        f"Follow-up summaries identical to results/scheduling/followups/: {same_followups}/{total_followups}",
        f"Follow-up replay plans re-derived from code/: {plan_files} recorded files checked",
        "Figures redrawn (not byte-compared): " + ", ".join(str(p.relative_to(out)) for p in drawn),
        "",
        "Headline numbers (from the regenerated tables):",
    ]
    numbers = checklist(out)
    for label, value, expected in numbers:
        ok = value == expected
        if not ok:
            run.failures.append(f"headline number: {label}: got {value}, expected {expected}")
        lines.append(f"  {'ok  ' if ok else 'FAIL'}  {value:<24} {label}")
    lines += ["", *[f"FAIL  {failure}" for failure in run.failures]]
    lines.append(f"{'PASS' if not run.failures else 'FAIL'}: {len(run.failures)} problem(s); "
                 f"outputs in {out} ({time.monotonic() - start:.0f} s)")
    text = "\n".join(lines) + "\n"
    (out / "checklist.txt").write_text(text)
    print(text, end="")
    return 1 if run.failures else 0


if __name__ == "__main__":
    sys.exit(main())
