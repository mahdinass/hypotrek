"""Run validate_gpu.py and the PyTorch tests on a rented RunPod GPU, then delete the pod.

    RUNPOD_API_KEY=... python run_on_runpod.py --commit <git sha> [--max-dollars 3]

HypoTrek does not depend on RunPod; this is just how its GPU support was validated. The key needs
the pods (read, write), catalog (read) and billing (read) permissions. The script picks the cheapest
available GPU with at least 16 GB, runs everything through RunPod's exec API (no SSH), copies the
results back, and deletes the pod in every case, including errors and Ctrl-C. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

API = "https://api.runpod.io/v2"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
REPO = "https://github.com/mahdinass/hypotrek"


def call(method: str, path: str, body: dict | None = None, timeout: float = 60) -> Any:
    req = urllib.request.Request(
        API + path,
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}",
            "Content-Type": "application/json",
            "User-Agent": "hypotrek-gpu-validation",
        },
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            if e.code in (409, 429, 503) and attempt < 5:
                time.sleep(int(e.headers.get("Retry-After", "10")))
                continue
            raise SystemExit(f"{method} {path}: {e.code} {e.read()[:500]!r}") from None
    raise SystemExit(f"{method} {path}: gave up")


def sh(pod: str, command: str, timeout: int = 25) -> dict:
    return call(
        "POST", f"/pods/{pod}/exec", {"command": ["sh", "-c", command], "timeoutSeconds": timeout}, 90
    )


def background(pod: str, command: str, log: str, limit_s: float) -> dict:
    """Start a long command, then poll until its exit-code file appears."""
    sh(pod, f"nohup sh -c {shlex.quote(command + f' > {log} 2>&1; echo $? > {log}.exit')} >/dev/null 2>&1 &")
    t0 = time.time()
    while time.time() - t0 < limit_s:
        time.sleep(20)
        r = sh(pod, f"cat {log}.exit 2>/dev/null; tail -n 3 {log}")
        lines = r["stdout"].strip().splitlines()
        if lines and lines[0].strip().isdigit():
            return {"exit": int(lines[0]), "log": sh(pod, f"tail -c 20000 {log}")["stdout"]}
        print(f"  ... {int(time.time() - t0)} s: {lines[-1][:120] if lines else ''}", flush=True)
    raise TimeoutError(command)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", required=True, help="HypoTrek commit to test")
    ap.add_argument("--max-dollars", type=float, default=3.0, help="stop before the pod could cost more")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    gpus = call("GET", "/catalog/gpus")
    gpus = gpus.get("data", gpus) if isinstance(gpus, dict) else gpus
    candidates = sorted(
        (
            g
            for g in gpus
            if g.get("community") and g["memory"] >= 16 and (g.get("price") or {}).get("community")
        ),
        key=lambda g: g["price"]["community"],
    )
    pod = None
    started = None
    price = None
    try:
        for g in candidates[:8]:
            body = {
                "name": "hypotrek-gpu-validation",
                "image": IMAGE,
                "cloud": "COMMUNITY",
                "gpu": {"id": g["id"], "count": 1},
                "disk": 30,
            }
            try:
                pod = call("POST", "/pods", body)["id"]
            except SystemExit as e:
                print(f"{g['id']}: not available ({str(e)[:120]})")
                continue
            price = g["price"]["community"]
            print(f"pod {pod} on {g['name']} at ${price}/h", flush=True)
            break
        if pod is None:
            raise SystemExit("no GPU available")
        started = time.time()
        limit_s = args.max_dollars / price * 3600
        while True:
            p = call("GET", f"/pods/{pod}")
            if str(p.get("desiredStatus", p.get("status", ""))).upper() == "RUNNING":
                try:
                    if sh(pod, "nvidia-smi --query-gpu=name,memory.total --format=csv")["exitCode"] == 0:
                        break
                except SystemExit:
                    pass
            if time.time() - started > 900:
                raise SystemExit("pod did not start within 15 minutes")
            time.sleep(15)
        print(sh(pod, "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")["stdout"])
        setup = (
            f"cd /root && git clone -q {REPO} hypotrek && cd hypotrek && git checkout -q {args.commit} && "
            "pip install -q . pytest pytest-timeout && python -c 'import hypotrek,torch;print(hypotrek.__version__, torch.__version__)'"
        )
        r = background(pod, setup, "/root/setup.log", limit_s - (time.time() - started))
        print("setup exit", r["exit"], r["log"][-500:])
        if r["exit"] != 0:
            raise SystemExit("setup failed")
        tests = background(
            pod,
            "cd /root/hypotrek && python -m pytest -q tests/test_torch.py -p no:cacheprovider",
            "/root/tests.log",
            limit_s - (time.time() - started),
        )
        (out / "pytest_torch_gpu.log").write_text(tests["log"], encoding="utf-8")
        print("tests exit", tests["exit"], tests["log"][-400:])
        val = background(
            pod,
            "cd /root/hypotrek && python benchmarks/gpu_validation/validate_gpu.py --out /root/gpu_results.json",
            "/root/validate.log",
            limit_s - (time.time() - started),
        )
        (out / "validate_gpu.log").write_text(val["log"], encoding="utf-8")
        res = sh(pod, "cat /root/gpu_results.json")["stdout"]
        if res.strip():
            (out / "gpu_results.json").write_text(res, encoding="utf-8")
        print("validation exit", val["exit"])
        print(res)
    finally:
        if pod:
            call("DELETE", f"/pods/{pod}")
            hours = (time.time() - (started or time.time())) / 3600
            print(
                f"deleted pod {pod}; ran {hours * 60:.1f} min, about ${hours * (price or 0):.2f}", flush=True
            )
            summary = {
                "pod_minutes": round(hours * 60, 1),
                "price_per_hour": price,
                "estimated_cost": hours * (price or 0),
            }
            (out / "runpod_cost.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
