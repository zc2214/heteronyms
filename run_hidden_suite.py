#!/usr/bin/env python3
"""Sequential local GPU queue: corrected human-conditioned models, then full OG.

Downloads may run concurrently elsewhere; this queue waits for complete pinned
local checkpoints. It never downloads data or changes collection parameters.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from hidden_backend import MODEL_SPECS, checkpoint_identity, model_dir
from human_conditioned import stamp, write_json

ROOT = Path("local file path removed for patient privacy")


def jobs_for(tag):
    prepared = Path("local file path removed for patient privacy")
    jobs = []
    for key in ("gemma3_12b", "qwen3_8b", "gemma3_27b", "qwen3_32b"):
        out = Path("local file path removed for patient privacy") / (f"{key}_full" + (f"_{tag}" if tag else ""))
        command = [sys.executable, "-u", str(Path("local file path removed for patient privacy")), "collect",
                   "--prepared", str(prepared), "--model-key", key, "--device", "cuda",
                   "--dtype", "bfloat16", "--sample-runs", "1", "--output-dir", str(out), "--resume"]
        jobs.append((f"human_{key}", key, out, command))
    for key in MODEL_SPECS:
        out = Path("local file path removed for patient privacy") / (f"{key}_full" + (f"_{tag}" if tag else ""))
        command = [sys.executable, "-u", str(Path("local file path removed for patient privacy")),
                   "--model-key", key, "--runs", "100", "--temperature", "0.7",
                   "--batch-size", "20", "--output-dir", str(out), "--resume"]
        jobs.append((f"original_{key}", key, out, command))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--wait-models-minutes", type=float, default=90)
    args = parser.parse_args()
    if args.tag and not args.tag.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Tag must be alphanumeric, underscore or hyphen")
    folder = Path("local file path removed for patient privacy") / args.tag
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (folder / "cache_guard.log").open("a") as cache_log:
            guard = subprocess.Popen(
                [sys.executable, "-u", str(Path("local file path removed for patient privacy")), "--parent-pid", str(os.getpid())],
                cwd=ROOT, stdout=cache_log, stderr=subprocess.STDOUT,
            )
        status = {"started_utc": stamp(), "pid": os.getpid(), "state": "running", "jobs": []}
        status["cache_guard_pid"] = guard.pid
        write_json(folder / "status.json", status)
        for name, key, out, command in jobs_for(args.tag):
            job = {"name": name, "output_dir": str(out), "command": command, "state": "waiting_for_checkpoint"}
            status["jobs"].append(job)
            write_json(folder / "status.json", status)
            deadline = time.monotonic() + args.wait_models_minutes * 60
            while True:
                try:
                    checkpoint_identity(model_dir(key), MODEL_SPECS[key][1])
                    break
                except (FileNotFoundError, ValueError) as e:
                    if isinstance(e, ValueError) and not str(e).startswith("Missing checkpoint shard:"):
                        job.update(state="failed", error=f"{type(e).__name__}: {e}")
                        break
                    if time.monotonic() >= deadline:
                        job.update(state="failed", error="Checkpoint download not complete before timeout")
                        break
                    time.sleep(30)
                except Exception as e:
                    job.update(state="failed", error=f"{type(e).__name__}: {e}")
                    break
            if job["state"] == "failed":
                write_json(folder / "status.json", status)
                continue
            job.update(state="running", started_utc=stamp())
            write_json(folder / "status.json", status)
            print(f"START {name}", flush=True)
            env = {**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
            with (folder / f"{name}.log").open("a", buffering=1) as log:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            job.update(state="complete" if result.returncode == 0 else "failed",
                       returncode=result.returncode, finished_utc=stamp())
            if result.returncode == 0:
                job["completion"] = json.loads((out / "completion.json").read_text())
            write_json(folder / "status.json", status)
            print(f"{job['state'].upper()} {name}", flush=True)
        status.update(state="complete" if all(j["state"] == "complete" for j in status["jobs"]) else "failed",
                      finished_utc=stamp())
        write_json(folder / "status.json", status)
        if status["state"] != "complete":
            sys.exit(1)


if __name__ == "__main__":
    main()
