"""Run the recorded SGLang A/A and A-B-B-A image cohorts on one allocated GPU."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen


def wait_ready(process, endpoint):
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited with status {process.returncode}")
        try:
            with urlopen(endpoint + "/v1/models", timeout=3) as response:
                if json.load(response).get("data"):
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.5)
    raise TimeoutError("Server startup exceeded 900 seconds")


def stop_server(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run(args):
    assets = Path(__file__).resolve().parent
    data = json.loads((assets / "results.json").read_bytes())
    args.out.mkdir(parents=True, exist_ok=False)
    baseline = None
    for tag in "aa1 aa2 aa3 a1 b1 b2 a2 a3 b3 b4 a4".split():
        leaf = args.out / tag
        leaf.mkdir()
        arm = "head" if tag.startswith("b") else "main"
        repo = (args.head_repo if arm == "head" else args.main_repo).resolve()
        revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
        if revision != data[arm]:
            raise ValueError(f"{repo} is at {revision}, expected {data[arm]}")
        subprocess.run(["git", "-C", repo, "diff", "--quiet", "HEAD", "--", "python"], check=True)
        output = (leaf / "outputs").resolve()
        output.mkdir()
        replacements = {"MODEL_DIR": str(args.model_dir.resolve()), "OUTPUT_DIR": str(output)}
        command = [replacements.get(value, value) for value in data["server_argv"]]
        port = command[command.index("--port") + 1]
        endpoint = f"http://127.0.0.1:{port}"
        env = dict(os.environ, OMP_NUM_THREADS=str(data["environment"]["omp_threads"]),
                   FLASHINFER_DISABLE_VERSION_CHECK="1", SGLANG_PROFILE_WITH_STACK="false")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(repo / "python"), env.get("PYTHONPATH")]))
        env.pop("SGLANG_GIT_COMMIT", None)
        env.pop("SGLANG_DIFFUSION_SYNC_STAGE_PROFILING", None)
        with (leaf / "server.log").open("w") as log:
            start = time.monotonic()
            process = subprocess.Popen(command, cwd=repo, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                wait_ready(process, endpoint)
                (leaf / "ready.json").write_text(json.dumps({"seconds": time.monotonic()-start}))
                subprocess.run([sys.executable, assets / "cohort.py", "--endpoint", endpoint,
                                "--workload", assets / "workload.json", "--output", leaf / "cohort",
                                "--server-output", output], check=True)
            finally:
                stop_server(process)
        result = json.loads((leaf / "cohort/result.json").read_bytes())
        if any(row["commit"] != revision for row in result["requests"]):
            raise ValueError(f"Service loaded a different checkout in {tag}")
        hashes = [row["sha256"] for row in result["requests"]]
        if baseline is None:
            baseline = hashes
        if hashes != baseline:
            raise ValueError(f"Corresponding PNGs differ in {tag}")
        print(tag, result["metrics_ms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main-repo", "head-repo", "model-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
