"""Run validate_gpu.py and the PyTorch tests on a rented RunPod GPU, then delete the pod.

    RUNPOD_API_KEY=... python run_on_runpod.py --inspect          # prices, balance, estimate; rents nothing
    RUNPOD_API_KEY=... python run_on_runpod.py --commit <git sha> [--max-dollars 3] [--budget 5]

HypoTrek does not depend on RunPod; this is just how its GPU support was validated. The key needs
the pods (read, write), catalog (read) and billing (read) permissions. The script picks the cheapest
available GPU with at least 16 GB, runs everything through RunPod's exec API (no SSH), copies the
results back, and deletes the pod in every case, including errors and Ctrl-C. Standard library only.

Budget guards: before renting, it reads the account balance and refuses if the run's cap
(--max-dollars) is more than the balance or would take the spend recorded in a local ledger
(~/.hypotrek-runpod-spend.json, never committed) past --budget. The cap is turned into a hard time
limit at the pod's hourly rate, and each phase has its own timeout. The key is read from the
environment and never printed or written anywhere.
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
LEDGER = Path.home() / ".hypotrek-runpod-spend.json"
MIN_GPU_GB = 16
MIN_CUDA = "12.8"  # the image is built for CUDA 12.8


def spent() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(r.get("estimated_cost", 0.0) for r in json.loads(LEDGER.read_text(encoding="utf-8")))


def record(entry: dict) -> None:
    rows = json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.exists() else []
    rows.append(entry)
    LEDGER.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def balance() -> float | None:
    b = call("GET", "/billing/balance")
    for k in ("balanceAmount", "balance", "clientBalance"):
        if isinstance(b, dict) and isinstance(b.get(k), (int, float)):
            return float(b[k])
    return None


def gpu_candidates() -> list[dict]:
    """NVIDIA GPUs with enough memory that RunPod says are available for pods, cheapest first.

    Availability is asked for per cloud, scoped to drivers that support the image's CUDA 12.8.
    """
    rows = []
    for cloud in ("COMMUNITY", "SECURE"):
        gpus = call(
            "GET",
            f"/catalog/gpus?include=AVAILABILITY&product=POD&cloud={cloud}&minCudaVersion={MIN_CUDA}",
        )["gpus"]
        for g in gpus:
            rate = (g.get("price") or {}).get(cloud.lower())
            if (
                g.get("manufacturer") == "NVIDIA"
                and g.get("memory", 0) >= MIN_GPU_GB
                and rate
                and g.get("availability") not in (None, "NONE")
                and "MIG" not in g["id"]  # partitions of a GPU, not a whole one
            ):
                rows.append({**g, "cloud": cloud, "rate": rate})
    return sorted(rows, key=lambda g: g["rate"])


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
    sh(
        pod,
        f"nohup sh -c {shlex.quote(f'( {command} ) > {log} 2>&1; echo $? > {log}.exit')} >/dev/null 2>&1 &",
    )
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
    ap.add_argument("--commit", help="HypoTrek commit to test")
    ap.add_argument("--inspect", action="store_true", help="show prices, balance and estimate, rent nothing")
    ap.add_argument("--max-dollars", type=float, default=3.0, help="hard cap for this run")
    ap.add_argument("--max-minutes", type=float, default=60.0, help="hard time cap for this run")
    ap.add_argument("--budget", type=float, default=5.0, help="total cap across runs (local ledger)")
    ap.add_argument("--expected-minutes", type=float, default=30.0, help="for the cost estimate")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    # Pod logs are UTF-8; a Windows console may not be.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "RUNPOD_API_KEY" not in os.environ:
        raise SystemExit("set RUNPOD_API_KEY")

    candidates = gpu_candidates()
    bal = balance()
    done = spent()
    print(f"balance ${bal}; spent so far (ledger) ${done:.2f} of ${args.budget:.2f}")
    if not candidates:
        print("  no suitable GPU is available right now")
    for g in candidates[:10]:
        rate = g["rate"]
        print(
            f"  {g['id']:<32} {g['memory']:>3} GB  {g['cloud']:<9} {g['availability']:<6} ${rate:.2f}/h  "
            f"~${rate * args.expected_minutes / 60:.2f} for {args.expected_minutes:.0f} min"
        )
    if args.inspect:
        return
    if not args.commit:
        raise SystemExit("--commit is required")
    if bal is not None and args.max_dollars > bal:
        raise SystemExit(f"cap ${args.max_dollars} is more than the balance ${bal}")
    if done + args.max_dollars > args.budget:
        raise SystemExit(f"cap ${args.max_dollars} would exceed the budget (${done:.2f} already spent)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pod = None
    started = None
    price = None
    gpu_name = None
    try:
        for g in candidates[:8]:
            body = {
                "name": "hypotrek-gpu-validation",
                "image": IMAGE,
                "cloud": g["cloud"],
                "gpu": {"id": g["id"], "count": 1, "minCudaVersion": MIN_CUDA},
                "disk": 30,
            }
            try:
                pod = call("POST", "/pods", body)["id"]
            except SystemExit as e:
                print(f"{g['id']}: not available ({str(e)[:120]})")
                continue
            price = g["rate"]
            gpu_name = g.get("name", g["id"])
            started = time.time()
            print(f"pod {pod} on {g['name']} ({g['cloud']}) at ${price}/h", flush=True)
            break
        if pod is None:
            raise SystemExit("no GPU available")
        limit_s = min(args.max_dollars / price * 3600, args.max_minutes * 60)
        while True:
            p = call("GET", f"/pods/{pod}")
            if str(p.get("desiredStatus", p.get("status", ""))).upper() == "RUNNING":
                try:
                    if sh(pod, "nvidia-smi --query-gpu=name,memory.total --format=csv")["exitCode"] == 0:
                        break
                except SystemExit:
                    pass
            if time.time() - started > min(900, limit_s):
                raise SystemExit("pod did not start within 15 minutes")
            time.sleep(15)
        print(sh(pod, "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")["stdout"])
        setup = (
            # A tarball through Python, so the image needs neither git nor curl.
            'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python; '
            # A venv that still sees the image's torch, so pip never touches Debian's packages.
            "(python -m venv --system-site-packages /root/venv || (apt-get update -qq && "
            "apt-get install -y -qq python3-venv && python -m venv --system-site-packages /root/venv)) && PY=/root/venv/bin/python && $PY --version && "
            'cd /root && python -c "import urllib.request as u; '
            f"u.urlretrieve('{REPO.replace('github.com', 'codeload.github.com')}/tar.gz/{args.commit}', 'src.tgz')\" && "
            "mkdir hypotrek && tar xzf src.tgz -C hypotrek --strip-components 1 && cd hypotrek && "
            "$PY -m pip install -q . pytest pytest-timeout && $PY -c 'import hypotrek,torch;print(hypotrek.__version__, torch.__version__)'"
        )
        r = background(pod, setup, "/root/setup.log", limit_s - (time.time() - started))
        (out / "setup.log").write_text(r["log"], encoding="utf-8")
        print("setup exit", r["exit"], r["log"][-1500:])
        if r["exit"] != 0:
            raise SystemExit("setup failed")
        tests = background(
            pod,
            "cd /root/hypotrek && /root/venv/bin/python -m pytest -q tests/test_torch.py -p no:cacheprovider",
            "/root/tests.log",
            limit_s - (time.time() - started),
        )
        (out / "pytest_torch_gpu.log").write_text(tests["log"], encoding="utf-8")
        print("tests exit", tests["exit"], tests["log"][-400:])
        val = background(
            pod,
            "cd /root/hypotrek && /root/venv/bin/python -u benchmarks/gpu_validation/validate_gpu.py --out /root/gpu_results.json",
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
            deleted = False
            for attempt in range(5):
                try:
                    call("DELETE", f"/pods/{pod}")
                    deleted = True
                    break
                except (SystemExit, OSError) as e:
                    print(f"delete attempt {attempt + 1} failed: {str(e)[:200]}", flush=True)
                    time.sleep(10)
            if not deleted:
                print(f"!!! COULD NOT DELETE POD {pod}: delete it in the RunPod console now", flush=True)
            hours = (time.time() - (started or time.time())) / 3600
            # Billing starts at creation; add a minute for the time before it reported RUNNING.
            cost = (hours + 1 / 60) * (price or 0)
            print(f"pod {pod} {'deleted' if deleted else 'NOT deleted'}; {hours * 60:.1f} min, ~${cost:.2f}")
            summary = {
                "commit": args.commit,
                "gpu": gpu_name,
                "pod_minutes": round(hours * 60, 1),
                "price_per_hour": price,
                "estimated_cost": round(cost, 4),
                "deleted": deleted,
                "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            record(summary)
            (out / "runpod_cost.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
