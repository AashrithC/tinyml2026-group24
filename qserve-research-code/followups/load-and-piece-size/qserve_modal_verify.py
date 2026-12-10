"""Repeat the QServe prefill and singleton generation checks on one Modal L40S.

Run with Python 3.10–3.13 and the Modal SDK, using your configured Modal profile.
The default input is ~/Downloads/qserve-artifact.zip. Use --check for a local preflight.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/opt/qserve-study")
PROJECT = Path("/opt/qserve-project")
PYTHON = "/opt/qserve-env/bin/python"
REVISION = "02b2925aa6fa3b92b06316a1524b7f38922cd9c8"
CHECKPOINT = "2151d7eaf3be6d2a99677f1369b6a8ca503fa729"
MANIFEST_SHA = "cdd34ff427b63e678b48d2f85671c7fe269ac2ae118480884a1f12c3f772dfc7"
FIRST_LAUNCHER_SHA = "3b35cbd87707832f01833d137e1d7a7371c3d362724ebca5350775230cf5ed21"
CUDA_IMAGE = "nvidia/cuda:12.9.1-devel-ubuntu22.04"
INPUTS = (
    "src/replay.py", "src/identity.py", "src/pilot_confirm.py", "src/guard.py",
    "writer/probe.py", "writer/build.py", "writer/audit.py", "writer/plan.json", "writer/license.txt",
    "independent/verify_writer.py", "independent/rotation_test.py",
    "freegen/common.py", "freegen/run.py", "freegen/items.json", "freegen/GSM8K-LICENSE.txt",
    "environment/model-revision.json", "environment/model-blobs.json", "receipts/checkpoint-config.json",
    "licenses/Meta-Llama-3-LICENSE.txt", "licenses/Notice.txt", "licenses/OmniServe-Apache-2.0.txt",
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def build_launcher_source():
    # Modal keys the expensive build on the uploaded bytes. Recover only the original,
    # hash-pinned build script; no measurements or compiled binaries come from these ZIPs.
    here = Path(__file__).resolve()
    for prior in sorted(here.parent.glob("qserve-l40s-*.zip")):
        try:
            with zipfile.ZipFile(prior) as bundle:
                source = bundle.read("launcher.py")
        except (zipfile.BadZipFile, KeyError):
            continue
        if hashlib.sha256(source).hexdigest() == FIRST_LAUNCHER_SHA:
            return source
    return here.read_bytes()


def stage_inputs(archive, stage):
    with zipfile.ZipFile(archive) as bundle:
        manifest = bundle.read("SHA256SUMS")
        require(hashlib.sha256(manifest).hexdigest() == MANIFEST_SHA, "Unrecognized artifact manifest")
        sums = dict(line.split("  ", 1)[::-1] for line in manifest.decode().splitlines())

        def verified(name):
            data = bundle.read(name)
            require(hashlib.sha256(data).hexdigest() == sums[name], f"Checksum failed for {name}")
            return data

        for name in INPUTS:
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(verified(name))
        with zipfile.ZipFile(io.BytesIO(verified("environment/first-study-build.zip"))) as build:
            (stage / "build-parallelism.patch").write_bytes(build.read("build-parallelism.patch"))
            lines = build.read("pip-freeze.txt").decode().splitlines()
            wheels = [s for s in lines if s.startswith(("flash-attn @ ", "block-sparse-attn @ "))]
            require(len(wheels) == 2 and all("#sha256=" in s for s in wheels), "Missing wheel pins")
            (stage / "attention-wheels.txt").write_text("\n".join(wheels) + "\n")
    (stage / "launcher.py").write_bytes(build_launcher_source())
    dump(stage / "input-digests.json", {p: sums[p] for p in INPUTS + ("environment/first-study-build.zip",)})


def build_experiment():
    """Build the image on CPU. The GPU is allocated only for the measurements."""
    from huggingface_hub import snapshot_download

    repo = PROJECT / "omniserve"
    PROJECT.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()

    git("fetch", "--depth=1", "https://github.com/mit-han-lab/omniserve.git", REVISION)
    git("checkout", "--quiet", "--detach", "FETCH_HEAD")
    require(git("rev-parse", "HEAD") == REVISION, "OmniServe source revision mismatch")
    git("apply", str(ROOT / "build-parallelism.patch"))
    require(git("diff", "--name-only") == "kernels/setup.py", "Unexpected change in the stock checkout")
    subprocess.run([PYTHON, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", repo], check=True)
    subprocess.run([PYTHON, "setup.py", "install"], cwd=repo / "kernels", check=True)
    subprocess.run([PYTHON, ROOT / "writer/build.py", repo, ROOT / "writer-build"], check=True)
    for name in ("model-revision.json", "model-blobs.json"):
        shutil.copyfile(ROOT / "environment" / name, PROJECT / name)
    manifest = json.loads((PROJECT / "model-revision.json").read_text())
    require(manifest["sha"] == CHECKPOINT, "Checkpoint revision mismatch")
    snapshot_download("mit-han-lab/Llama-3-8B-Instruct-QServe-g128", revision=CHECKPOINT,
                      local_dir=str(PROJECT / "checkpoint"))
    require((PROJECT / "checkpoint/config.json").read_bytes() == (ROOT / "receipts/checkpoint-config.json").read_bytes(),
            "Checkpoint config does not match the capture protocol")


def cpu_image_step():
    import subprocess
    subprocess.run(["/opt/qserve-env/bin/python", "-u", "/opt/qserve-study/launcher.py", "_build"], check=True)


def install_built_backend():
    """Expose the pinned checkout's existing build_ext products to the experiment venv."""
    import importlib
    import site
    import sysconfig

    repo = PROJECT / "omniserve"
    version = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    require(version == REVISION, "Refusing to install extensions from a different checkout")
    required = {
        "fused_attention_fine_grained_dense", "fused_attention_fine_grained_sparse",
        "fused_attention_per_tensor_dense", "fused_attention_per_tensor_sparse", "fused_attention_pure_dense",
        "fused_attention_ctx_pool", "fused_attention_selector", "qgemm_w8a8", "qgemm_w4a8_per_chn",
        "qgemm_w4a8_per_group", "fused_kernels", "layernorm_ops", "activation_ops",
    }
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    build = repo / "kernels/build"
    candidates = sorted(p for p in build.glob("lib.*/omniserve_backend")
                        if all((p / (name + suffix)).is_file() for name in required))
    if candidates:
        require(len(candidates) == 1, f"Ambiguous native builds for {suffix}: {candidates}")
        package = candidates[0]
    else:
        # setup.py install can also leave its compiled distribution as a zipped egg.
        # Use only the binaries from the pinned repository's own build products.
        eggs = [p for p in (repo / "kernels/dist").glob("omniserve_backend-*.egg") if zipfile.is_zipfile(p)]
        require(len(eggs) == 1, f"No complete native build under {build}. Expected one compiled egg, found {eggs}")
        package = ROOT / "native-lib/omniserve_backend"
        package.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(eggs[0]) as egg:
            for name in sorted(required):
                filename = name + suffix
                (package / filename).write_bytes(egg.read("omniserve_backend/" + filename))
    site_dir = Path(sysconfig.get_path("purelib"))
    (site_dir / "qserve-native-build.pth").write_text(str(package.parent) + "\n")
    # This process started before the .pth was written. Every subsequent venv interpreter
    # processes it at startup, including identity.py and the unmodified stock generation runs.
    site.addsitedir(str(site_dir))
    import torch
    require(torch.__version__ == "2.2.0+cu121", "Unexpected Torch build in the backend import check")
    receipts = {}
    for name in sorted(required):
        origin = Path(importlib.import_module("omniserve_backend." + name).__file__).resolve()
        expected = package / (name + suffix)
        require(origin == expected.resolve(), f"{name} loaded from {origin}, expected {expected}")
        digest = hashlib.sha256()
        with origin.open("rb") as native_file:
            for block in iter(lambda: native_file.read(1 << 20), b""):
                digest.update(block)
        receipts[name] = {"path": str(origin), "sha256": digest.hexdigest()}
    dump(ROOT / "backend-layout.json", {"revision": version, "build_directory": str(package), "modules": receipts})
    print(f"CPU preflight imported {len(receipts)} compiled QServe modules from {package}.", flush=True)


def make_modal_app(stage):
    import modal

    pip = PYTHON + " -m pip "
    image = (
        modal.Image.from_registry(CUDA_IMAGE, add_python=f"{sys.version_info.major}.{sys.version_info.minor}")
        .apt_install("git", "ca-certificates", "build-essential", "gcc-12", "g++-12",
                     "python3.10-dev", "python3.10-venv", "ninja-build")
        .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "8.9", "CC": "gcc-12",
              "CXX": "g++-12", "MAX_JOBS": "2", "OMP_NUM_THREADS": "4", "PYTHONNOUSERSITE": "1",
              "PIP_DISABLE_PIP_VERSION_CHECK": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
        .run_commands("/usr/bin/python3.10 -m venv /opt/qserve-env",
                      pip + "install pip==24.3.1 setuptools==69.5.1 wheel==0.45.1 packaging==24.2",
                      pip + "install numpy==1.26.0",
                      pip + "install torch==2.2.0+cu121 --index-url https://download.pytorch.org/whl/cu121",
                      pip + "install transformers==4.37.2 tokenizers==0.15.2 huggingface_hub==0.36.2 "
                            "sentencepiece einops pillow psutil ninja")
        .add_local_dir(stage, str(ROOT), copy=True)
        .run_commands(pip + "install --no-deps -r /opt/qserve-study/attention-wheels.txt")
        .run_function(cpu_image_step, cpu=4, memory=32768, timeout=3600)
    )
    # Add the corrected import path as a new CPU layer on top of the already-compiled image.
    image = (image.add_local_file(Path(__file__).resolve(), "/opt/qserve-runtime.py", copy=True)
             .run_commands("cp /opt/qserve-runtime.py /opt/qserve-study/launcher.py",
                           PYTHON + " /opt/qserve-study/launcher.py _install_backend",
                           PYTHON + " -c 'import torch, omniserve_backend.fused_attention_fine_grained_dense, "
                                    "omniserve_backend.qgemm_w4a8_per_group'"))
    app = modal.App("qserve-prefill-l40s")
    task = app.function(image=image, gpu="L40S", cpu=4, memory=49152, max_containers=1,
                        single_use_containers=True, timeout=1200, retries=0)(collect_gpu)
    return app, task


def generation_trial(arm, rep):
    import torch

    sys.path[:0] = [str(ROOT / s) for s in ("src", "freegen", "writer")]
    from common import CAP, PAGES, STOPS, prompt
    from omniserve.modeling.layers import ctx_update_kv
    from replay import digest, setup
    from run import run_case

    # The stock process takes the default import path and never imports a replacement.
    if arm == "owner":
        from probe import variants
        wrapper, modules = variants()
        wrapper.fused_attention_fine_grained_dense = modules[arm]
    else:
        require(arm == "installed", "Unexpected writer")
    model = PROJECT / "checkpoint"
    engine, meta = setup(str(model), "kv4", PAGES)
    writer = Path(ctx_update_kv.fused_attention_fine_grained_dense.__file__)
    writer_sha = digest(writer)
    if arm == "installed":
        identity = json.loads((ROOT / "writer-raw/identity.json").read_text())
        expected_writer = identity["modules"]["omniserve_backend.fused_attention_fine_grained_dense"]["sha256"]
    else:
        expected_writer = json.loads((ROOT / "writer-build/owner/build.json").read_text())["binary"]
    require(writer_sha == expected_writer, "Loaded prefill writer disagrees with the fresh build receipt")
    doc = json.loads((ROOT / "freegen/items.json").read_text())
    require(digest(model / "tokenizer.json") == doc["tokenizer_sha"] and
            digest(model / "tokenizer_config.json") == doc["config_sha"], "Tokenizer mismatch")
    require(engine.ifb_mode and not any((engine.benchmarking_mode, engine.profiling_mode, engine.omit_prompt)),
            "Unexpected serving mode")
    require(meta["kv_config"] == {"INT4_ENABLED": True, "ZEROS_ENABLED": True}, "Expected KV4 with zero points")
    require((engine.tokenizer.eos_token_id, engine.tokenizer.convert_tokens_to_ids("<|eot_id|>")) == STOPS,
            "Stop IDs differ")
    require(torch.__version__ == "2.2.0+cu121" and torch.cuda.get_device_capability() == (8, 9),
            "Unexpected runtime or device")
    out = ROOT / "fresh-replies"
    out.mkdir(exist_ok=True)
    dump(out / f"runtime-{arm}-{rep}.json",
         dict(arm=arm, repeat=rep, pid=os.getpid(), writer=str(writer), sha256=writer_sha,
              configuration=meta, max_tokens=CAP, stop_ids=STOPS, temperature=0))
    with torch.inference_mode():
        for i, item in enumerate(doc["items"]):
            message, rendered = prompt(item["question"])
            ids = engine.tokenizer.apply_chat_template([{"role": "user", "content": message}],
                                                       add_generation_prompt=True, tokenize=True)
            require(ids == item["ids"] == engine.tokenizer.encode(rendered, add_special_tokens=False),
                    f"Prompt mismatch for {item['id']}")
            row = run_case(engine, item, arm, rep, i, writer_sha)
            with gzip.open(out / (row["id"] + ".json.gz"), "xt", encoding="utf-8") as f:
                json.dump(row, f, ensure_ascii=False)
    print(f"Completed {arm} pass {rep} on {len(doc['items'])} singleton requests.", flush=True)


def compare_replies(items, out):
    comparisons = {}
    for arm in ("installed", "owner"):
        samples = []
        for item in items:
            pair = []
            for rep in (1, 2):
                with gzip.open(out / f"{item['id']}-{arm}-r{rep}.json.gz", "rt") as f:
                    pair.append(json.load(f))
            a, b = pair
            require(a["input_sha"] == b["input_sha"] and a["writer_sha"] == b["writer_sha"],
                    "Trial inputs or writer changed")
            samples.append({"id": item["id"], "text_changed": a["text"] != b["text"],
                            "raw_tokens_changed": a["raw_ids"] != b["raw_ids"],
                            "parsed_answer_changed": a["answer"] != b["answer"]})
        comparisons[arm] = {"questions": len(samples), "text_changed": sum(s["text_changed"] for s in samples),
                            "raw_tokens_changed": sum(s["raw_tokens_changed"] for s in samples),
                            "parsed_answer_changed": sum(s["parsed_answer_changed"] for s in samples)}
        dump(out / f"comparison-{arm}.json", samples)
    return comparisons


def measure():
    import torch

    os.chdir(ROOT)
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S" and
            torch.cuda.get_device_capability() == (8, 9), "Expected one NVIDIA L40S (SM 8.9)")
    require(torch.__version__ == "2.2.0+cu121", "Unexpected Torch build")
    raw = ROOT / "writer-raw"
    raw.mkdir()
    # The original recorder uses this key for a job label. These runs execute on Modal.
    os.environ["SLURM_JOB_ID"] = "modal-" + os.environ.get("MODAL_TASK_ID", str(os.getpid()))
    provenance = {"provider": "Modal", "compatibility_job_label": os.environ["SLURM_JOB_ID"],
                  "gpu": torch.cuda.get_device_name(), "gpu_bytes": torch.cuda.get_device_properties(0).total_memory,
                  "cuda_image": CUDA_IMAGE, "torch": str(torch.__version__), "wheel_cuda": torch.version.cuda,
                  "python": sys.version, "study_manifest_sha256": MANIFEST_SHA}
    for name, cmd in {"driver": ["nvidia-smi", "-L"], "compiler": ["nvcc", "--version"],
                      "gcc": ["gcc-12", "--version"], "packages": [PYTHON, "-m", "pip", "freeze"]}.items():
        provenance[name] = subprocess.check_output(cmd, text=True).strip()
    dump(ROOT / "provenance.json", provenance)

    def run(*args):
        subprocess.run([PYTHON, "-u", *map(str, args)], check=True, cwd=ROOT)

    run("src/identity.py", PROJECT, raw / "identity.json")
    original_writer = json.loads((ROOT / "backend-layout.json").read_text())["modules"]["fused_attention_fine_grained_dense"]
    identified_writer = json.loads((raw / "identity.json").read_text())["modules"]["omniserve_backend.fused_attention_fine_grained_dense"]
    require(identified_writer["sha256"] == original_writer["sha256"], "The GPU loaded a different stock writer")
    for arm in ("owner", "rebuilt"):
        shutil.copyfile(ROOT / "writer-build" / arm / "build.json", raw / f"build-{arm}.json")
    summary = {"errors": {}, "reply_protocol": "48 fixed singleton prompts in the same order, a new process per writer/pass"}
    try:
        run("writer/probe.py", PROJECT / "checkpoint")
        run("writer/audit.py", ROOT, raw / "audit")
        summary["field_gate"] = json.loads((raw / "audit/writer-gate.json").read_text())
        run("independent/verify_writer.py", ROOT, raw / "scalar")
        fields = json.loads((raw / "scalar/scalar-check.json").read_text())
        summary["fields"] = fields
        controls_pass = all(arm["V"]["above_one"] == 0 and arm["K"]["position_zero_above_one"] == 0
                            for arm in fields.values())
        summary["field_signature_reproduced"] = controls_pass and summary["field_gate"]["proceed_to_new_numerical_gate"]
        run("independent/rotation_test.py", ROOT, raw / "rotation")
    except Exception:
        summary["errors"]["field_checks"] = traceback.format_exc()
    dump(ROOT / "summary.json", summary)
    for rep, arm in ((1, "installed"), (1, "owner"), (2, "owner"), (2, "installed")):
        try:
            run("launcher.py", "_generation", arm, rep)
        except subprocess.CalledProcessError as error:
            summary["errors"][f"{arm}_pass_{rep}"] = str(error)
    if not any("_pass_" in name for name in summary["errors"]):
        items = json.loads((ROOT / "freegen/items.json").read_text())["items"]
        summary["greedy_repeats"] = compare_replies(items, ROOT / "fresh-replies")
    dump(ROOT / "summary.json", summary)
    require(not summary["errors"], "A check did not complete. See summary.json and the Modal job log.")


def collect_gpu():
    # Run the experiment in its own pinned CPython 3.10 environment.
    import io
    import subprocess
    import zipfile
    from pathlib import Path
    import json
    import os
    import signal

    study = Path("/opt/qserve-study")
    proc = subprocess.Popen(["/opt/qserve-env/bin/python", "-u", str(study / "launcher.py"), "_measure"],
                            start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tee = subprocess.Popen(["tee", str(study / "measurement.log")], stdin=proc.stdout)
    proc.stdout.close()
    try:
        proc.wait(timeout=1125)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        (study / "failure.txt").write_text("Measurements exceeded 18m45s. This archive contains the captures written so far.\n")
    tee.wait(timeout=20)
    data = io.BytesIO()
    paths = [study / n for n in ("launcher.py", "input-digests.json", "provenance.json", "backend-layout.json",
                                 "summary.json", "failure.txt", "measurement.log", "writer-raw", "fresh-replies")]
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
        for path in paths:
            files = path.rglob("*") if path.is_dir() else [path]
            for file in files:
                if file.is_file():
                    bundle.write(file, file.relative_to(study))
        bundle.writestr("status.json", json.dumps({"measurement_process_exit_code": proc.returncode}))
    return data.getvalue()


def launch():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path.home() / "Downloads/qserve-artifact.zip")
    parser.add_argument("--check", action="store_true", help="Validate inputs and the Modal request locally")
    parser.add_argument("--output", type=Path, help="New path for the result ZIP (defaults to the launcher's directory)")
    args = parser.parse_args()
    filename = "qserve-l40s-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".zip"
    destination = args.output or Path(__file__).resolve().with_name(filename)
    with tempfile.TemporaryDirectory(prefix="qserve-modal-") as staging:
        stage_inputs(args.archive.expanduser(), Path(staging))
        if hashlib.sha256((Path(staging) / "launcher.py").read_bytes()).hexdigest() == FIRST_LAUNCHER_SHA:
            print("Using the original compilation inputs for Modal's image cache.", flush=True)
        app, task = make_modal_app(Path(staging))
        if args.check:
            print("Input checksums matched. Modal request constructed: 1 L40S, 27 field captures, 192 singleton replies.")
            return
        require(not destination.exists() and destination.parent.is_dir(), f"Choose a new writable result path: {destination}")
        import modal
        print("Submitting the CPU image build and one L40S measurement job to Modal.", flush=True)
        with modal.enable_output(), app.run():
            result = task.remote()
        with destination.open("xb") as f:
            f.write(result)
        print(f"Results: {destination.resolve()}")
        with zipfile.ZipFile(io.BytesIO(result)) as bundle:
            if "summary.json" in bundle.namelist():
                print(bundle.read("summary.json").decode())
            if json.loads(bundle.read("status.json"))["measurement_process_exit_code"]:
                detail = bundle.read("failure.txt").decode() if "failure.txt" in bundle.namelist() else "See the Modal job log."
                raise SystemExit("Measurement incomplete. " + detail)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else None
    if mode == "_build":
        build_experiment()
    elif mode == "_install_backend":
        install_built_backend()
    elif mode == "_measure":
        try:
            measure()
        except Exception:
            (ROOT / "failure.txt").write_text(traceback.format_exc())
            raise
    elif mode == "_generation":
        generation_trial(sys.argv[2], int(sys.argv[3]))
    else:
        launch()
