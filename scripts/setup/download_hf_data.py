#!/usr/bin/env python3
"""Fetch RoboCasa assets and the GR00T N1.5 checkpoint from the HuggingFace mirror.

Why this exists
---------------
`huggingface.co` is unreachable from the rented GPU regions, only
`hf-mirror.com` answers. The mirror does not honour tokens, it rate-limits per
exit IP, and IPv6 is blocked (requests over IPv6 die with 429 naming an IPv6
address). `snapshot_download` also rescans metadata for every file on every
retry, so the 86 small nvidia packages never converge.

This script instead:

  * pins the process to IPv4 by filtering `socket.getaddrinfo`,
  * lists a repo through `/api/{datasets,models}/{repo}` and then pulls each
    file individually with `curl -L -f -4 -C -` (resumable),
  * skips files whose local size already matches the remote content length,
  * repeats the whole pass until nothing is missing.

Usage
-----
    python download_hf_data.py            # full pass, retries until done
    python download_hf_data.py --once     # single pass, exit 1 on failure

Override the destinations with HF_MIRROR, ASSETS_DIR, WEIGHTS_DIR.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

_orig_getaddrinfo = socket.getaddrinfo
socket.getaddrinfo = lambda *a, **k: [
    x for x in _orig_getaddrinfo(*a, **k) if x[0] == socket.AF_INET
]

BASE = os.environ.get("HF_MIRROR", "https://hf-mirror.com").rstrip("/")
ASSETS = os.environ.get(
    "ASSETS_DIR", "/root/robocasa/robocasa/models/assets/_downloads"
)
WEIGHTS = os.environ.get(
    "WEIGHTS_DIR", "/root/weights/gr00t_n15_atomic"
)

ASSET_REPO = "robocasa/robocasa-assets"
OBJECT_REPO = "nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF"
CHECKPOINT_REPO = "robocasa/robocasa365_checkpoints"
CHECKPOINT_PREFIX = (
    "gr00t_n1-5/foundation_model_learning/target_posttraining/"
    "atomic_seen/checkpoint-60000/"
)

REQUEST_TIMEOUT = 60
RETRIES_PER_FILE = 20
SLEEP_BETWEEN_RETRIES = 20
SLEEP_BETWEEN_PASSES = 90


def list_repo(repo, repo_type):
    """Return every file path in the repo, retrying the API call."""
    seg = "datasets" if repo_type == "dataset" else "models"
    url = f"{BASE}/api/{seg}/{repo}"
    for attempt in range(10):
        try:
            with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT) as resp:
                data = json.load(resp)
            return [entry["rfilename"] for entry in data.get("siblings", [])]
        except Exception as exc:
            print(f"list_retry {attempt} {type(exc).__name__} {str(exc)[:80]}",
                  flush=True)
            time.sleep(SLEEP_BETWEEN_RETRIES)
    return []


def remote_size(url):
    """Content length reported by the mirror, or None."""
    out = subprocess.run(["curl", "-sIL", "-4", url],
                         capture_output=True, text=True)
    size = None
    for line in out.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            size = int(line.split(":")[1].strip())
    return size


def fetch(repo, repo_type, path, dest):
    """Download one file, resuming and retrying. True when the file is complete."""
    seg = "datasets/" if repo_type == "dataset" else ""
    url = f"{BASE}/{seg}{repo}/resolve/main/{path}"
    out = os.path.join(dest, path)
    os.makedirs(os.path.dirname(out) or dest, exist_ok=True)

    expected = remote_size(url)
    if os.path.exists(out) and expected and os.path.getsize(out) == expected:
        print("skip", path, flush=True)
        return True

    for attempt in range(RETRIES_PER_FILE):
        cmd = ["curl", "-sSLf", "-4", "--retry", "3", "--retry-delay", "5",
               "-o", out]
        if os.path.exists(out):
            cmd += ["-C", "-"]
        cmd.append(url)
        if subprocess.run(cmd).returncode == 0:
            print("ok", path, os.path.getsize(out), flush=True)
            return True
        print(f"dl_retry {attempt} {path} rc!=0", flush=True)
        time.sleep(SLEEP_BETWEEN_RETRIES)
    print("GAVE_UP", path, flush=True)
    return False


def pull_repo(repo, repo_type, dest, accept):
    """Download every accepted file of a repo. True when all are complete."""
    files = [f for f in list_repo(repo, repo_type) if accept(f)]
    print(f"{repo}: {len(files)} files wanted", flush=True)
    if not files:
        return False
    ok = True
    for path in files:
        if not fetch(repo, repo_type, path, dest):
            ok = False
    return ok


def run_pass():
    ok = True

    # five big asset zips, textures and object meshes, ~9.9 GB compressed
    ok &= pull_repo(ASSET_REPO, "dataset", ASSETS,
                    lambda f: f.endswith(".zip"))

    # 86 per-category zips for fixtures and lightwheel objects
    ok &= pull_repo(OBJECT_REPO, "dataset", ASSETS,
                    lambda f: f.startswith(("fixtures_lightwheel/",
                                            "objects_lightwheel/"))
                    and f.endswith(".zip"))

    # the frozen GR00T N1.5 atomic-seen checkpoint, 8 files, ~7.6 GB
    ok &= pull_repo(CHECKPOINT_REPO, "model", WEIGHTS,
                    lambda f: f.startswith(CHECKPOINT_PREFIX)
                    and not f.endswith("optimizer.pt"))

    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true",
                        help="single pass, fail fast instead of looping")
    args = parser.parse_args()

    print(f"mirror={BASE}\nassets={ASSETS}\nweights={WEIGHTS}", flush=True)
    os.makedirs(ASSETS, exist_ok=True)
    os.makedirs(WEIGHTS, exist_ok=True)

    if args.once:
        sys.exit(0 if run_pass() else 1)

    for attempt in range(50):
        if run_pass():
            print("all done", flush=True)
            return
        print(f"pass {attempt} incomplete, retry in {SLEEP_BETWEEN_PASSES}s",
              flush=True)
        time.sleep(SLEEP_BETWEEN_PASSES)
    sys.exit("gave up after 50 passes")


if __name__ == "__main__":
    main()
