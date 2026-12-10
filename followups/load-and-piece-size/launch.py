"""Run the load and prefill piece-size sweeps on Modal L40S GPUs."""

import argparse
import io
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REMOTE = "/opt/qserve-extension"


def run_gpu(suite):
    import subprocess
    import tempfile
    import zipfile
    from pathlib import Path

    study = Path("/opt/qserve-study")
    extension_dir = Path("/opt/qserve-extension")
    model = Path("/opt/qserve-project/checkpoint")
    with tempfile.TemporaryDirectory(prefix="qserve-results-") as tmp_dir:
        output = Path(tmp_dir) / "results"
        command = ["/opt/qserve-env/bin/python", "-u", str(extension_dir / "sweep.py"),
                   str(model), str(extension_dir / "inputs"), str(study), str(output), suite]
        try:
            complete = subprocess.run(command, check=False, timeout=3250)
            code = complete.returncode
        except subprocess.TimeoutExpired:
            code = 124
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
            for item in sorted(output.rglob("*")):
                if item.is_file():
                    bundle.write(item, item.relative_to(output))
            bundle.writestr("status.json", json.dumps({"suite": suite, "exit_code": code}))
        return data.getvalue()


def modal_task(build, inputs, baseline):
    import modal

    pip = baseline.PYTHON + " -m pip "
    # Same CPU build and import fix as the verified launcher. Extension files are added last.
    image = (
        modal.Image.from_registry(baseline.CUDA_IMAGE,
                                  add_python=f"{sys.version_info.major}.{sys.version_info.minor}")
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
        .add_local_dir(build, str(baseline.ROOT), copy=True)
        .run_commands(pip + "install --no-deps -r /opt/qserve-study/attention-wheels.txt")
        .run_function(baseline.cpu_image_step, cpu=4, memory=32768, timeout=3600)
        .add_local_file(HERE / "qserve_modal_verify.py", "/opt/qserve-runtime.py", copy=True)
        .run_commands("cp /opt/qserve-runtime.py /opt/qserve-study/launcher.py",
                      baseline.PYTHON + " /opt/qserve-study/launcher.py _install_backend",
                      baseline.PYTHON + " -c 'import torch, omniserve_backend.fused_attention_fine_grained_dense, "
                      "omniserve_backend.qgemm_w4a8_per_group'")
        .add_local_file(HERE / "extension.py", f"{REMOTE}/extension.py", copy=True)
        .add_local_file(HERE / "sweep.py", f"{REMOTE}/sweep.py", copy=True)
        .add_local_dir(inputs, f"{REMOTE}/inputs", copy=True)
        .run_commands("mkdir -p /opt/qserve-study/service",
                      f"cp {REMOTE}/inputs/service/*.py /opt/qserve-study/service/")
    )
    app = modal.App("qserve-load-pieces")
    function = app.function(image=image, gpu="L40S", cpu=4, memory=49152, max_containers=2,
                            single_use_containers=True, timeout=3400, retries=0)(run_gpu)
    return app, function


def main():
    import extension
    import sweep
    import qserve_modal_verify as baseline

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original qserve-artifact.zip")
    parser.add_argument("--check", action="store_true", help="Validate inputs without connecting to Modal")
    parser.add_argument("--output", type=Path, default=Path("qserve-load-pieces-results.zip"))
    args = parser.parse_args()
    if not args.check and (args.output.exists() or not args.output.parent.is_dir()):
        parser.error("Choose a new result file in an existing directory")

    with tempfile.TemporaryDirectory(prefix="qserve-followup-") as directory:
        stage = Path(directory)
        build = stage / "build"
        build.mkdir()
        baseline.stage_inputs(args.archive, build)
        pinned = HERE / "first-build-launcher.py"
        extension.require(extension.digest(pinned.read_bytes()) == baseline.FIRST_LAUNCHER_SHA,
                          "First build launcher digest mismatch")
        shutil.copyfile(pinned, build / "launcher.py")
        inputs = stage / "inputs"
        windows, calendar = sweep.prepare(args.archive, inputs)
        app, function = modal_task(build, inputs, baseline)
        counts = {suite: len(calendar[suite]) for suite in sweep.SUITES}
        print(f"Prepared {len(windows)} windows with replay counts {counts}.", flush=True)
        if args.check:
            return
        import modal

        with modal.enable_output(), app.run():
            results = list(function.map(sweep.SUITES, return_exceptions=True))
        statuses = {}
        with zipfile.ZipFile(args.output, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as output:
            for suite, result in zip(sweep.SUITES, results, strict=True):
                if isinstance(result, BaseException):
                    statuses[suite] = {"error": str(result)}
                    continue
                with zipfile.ZipFile(io.BytesIO(result)) as bundle:
                    if bundle.testzip() is not None:
                        statuses[suite] = {"error": "Result archive checksum failed"}
                        continue
                    statuses[suite] = json.loads(bundle.read("status.json"))
                    for name in bundle.namelist():
                        output.writestr(f"{suite}/{name}", bundle.read(name))
            for name in ("launch.py", "sweep.py", "extension.py", "qserve_modal_verify.py", "first-build-launcher.py"):
                output.write(HERE / name, f"reproduction/{name}")
            output.writestr("status.json", json.dumps(statuses, indent=2))
        print(f"Saved results to {args.output.resolve()}", flush=True)
        if any(status.get("exit_code") != 0 for status in statuses.values()):
            raise SystemExit("Measurements were incomplete. See status.json and completed results.")


if __name__ == "__main__":
    main()
