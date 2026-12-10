"""Run the QServe piece-size sweep at 1.5x and 2x load on Modal L40S GPUs."""

import argparse
import io
import json
import shutil
import sys
import tempfile
import time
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
    app = modal.App("qserve-loaded-piece-size")
    function = app.function(image=image, gpu="L40S", cpu=4, memory=49152, max_containers=2,
                            single_use_containers=True, timeout=3400, retries=0)(run_gpu)
    return app, function


def prepare_and_submit(archive, check, state_path, output_path):
    import extension
    import modal
    import qserve_modal_verify as baseline
    import sweep

    with tempfile.TemporaryDirectory(prefix="qserve-followup-") as directory:
        stage = Path(directory)
        build = stage / "build"
        build.mkdir()
        baseline.stage_inputs(archive, build)
        pinned = HERE / "first-build-launcher.py"
        extension.require(extension.digest(pinned.read_bytes()) == baseline.FIRST_LAUNCHER_SHA,
                          "First build launcher digest mismatch")
        shutil.copyfile(pinned, build / "launcher.py")
        inputs = stage / "inputs"
        windows, calendar = sweep.prepare(archive, inputs)
        app, function = modal_task(build, inputs, baseline)
        counts = {suite: len(calendar[suite]) for suite in sweep.SUITES}
        print(f"Prepared {len(windows)} windows with replay counts {counts}.", flush=True)
        if check:
            return
        calls = {}
        with modal.enable_output(), app.run(detach=True):
            for suite in sweep.SUITES:
                call = function.spawn(suite)
                calls[suite] = call.object_id
                temporary = state_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(calls, indent=2))
                temporary.replace(state_path)
                print(f"Submitted {suite}: {call.object_id}", flush=True)
            save_results(state_path, output_path)


def get_results(state_path):
    from grpclib.exceptions import StreamTerminatedError

    import modal
    import sweep

    calls = json.loads(state_path.read_text())
    if set(calls) != set(sweep.SUITES):
        raise RuntimeError(f"Call state is missing scheduled suites: {state_path}")
    pending = {suite: modal.FunctionCall.from_id(calls[suite]) for suite in sweep.SUITES}
    results = {}
    deadline = time.monotonic() + 5400
    while pending and time.monotonic() < deadline:
        for suite, call in list(pending.items()):
            try:
                results[suite] = call.get(timeout=10)
            except TimeoutError:
                continue
            except (modal.exception.ConnectionError, StreamTerminatedError):
                time.sleep(5)
                continue
            except (modal.exception.OutputExpiredError, modal.exception.NotFoundError,
                    modal.exception.RemoteError, modal.exception.FunctionTimeoutError) as error:
                results[suite] = error
            del pending[suite]
            print(f"Retrieved {suite}", flush=True)
    if pending:
        raise TimeoutError(f"Results are still pending for {', '.join(pending)}. Resume with {state_path}.")
    return results


def save_results(state_path, output_path):
    import summarize

    results = get_results(state_path)
    statuses = {}
    with zipfile.ZipFile(output_path, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as output:
        for suite, result in results.items():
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
        for name in ("launch.py", "sweep.py", "extension.py", "qserve_modal_verify.py",
                     "first-build-launcher.py", "summarize.py"):
            output.write(HERE / name, f"reproduction/{name}")
        output.writestr("status.json", json.dumps(statuses, indent=2))
    print(f"Saved results to {output_path.resolve()}", flush=True)
    analysis = summarize.analyze(output_path)
    with zipfile.ZipFile(output_path, "a", zipfile.ZIP_DEFLATED) as output:
        output.writestr("summary.json", json.dumps(analysis, indent=2))
    if any(status.get("exit_code") != 0 for status in statuses.values()):
        raise SystemExit("Measurements were incomplete. See status.json and completed results.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original qserve-artifact.zip")
    parser.add_argument("--check", action="store_true", help="Validate inputs without connecting to Modal")
    parser.add_argument("--call-state", type=Path, help="Record or resume submitted Modal call IDs")
    parser.add_argument("--output", type=Path, default=Path("qserve-loaded-piece-size-results.zip"))
    args = parser.parse_args()
    if args.check:
        prepare_and_submit(args.archive, True, None, None)
        return
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose a new result file in an existing directory")
    state_path = args.call_state or args.output.with_suffix(".calls.json")
    if state_path.exists():
        save_results(state_path, args.output)
    else:
        prepare_and_submit(args.archive, False, state_path, args.output)


if __name__ == "__main__":
    main()
