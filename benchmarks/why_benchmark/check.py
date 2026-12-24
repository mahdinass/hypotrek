"""Measure the true reasons. usage: check.py [SEEDS] [ROUNDS] [TASKS]   (python with PyTorch)"""

from __future__ import annotations

import statistics as st
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tasks import PROJECT, TASKS, TRUTH, build, recipes

sys.path.insert(0, str(PROJECT))


def one(job: tuple) -> float:
    import train

    folder, recipe, seed = job
    train.HERE = Path(folder)
    return train.fit(recipe, seed)[-1]["val_score"]


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rounds = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "0,1,2").split(",")]
    chosen = sys.argv[3].split(",") if len(sys.argv) > 3 else list(TASKS)
    good = True
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(4) as pool:
        for v in rounds:
            jobs, keys = [], []
            for t in chosen:
                build(t, v, Path(tmp) / f"{t}-{v}")
                for name, recipe in recipes(t).items():
                    if TRUTH[t] is None and name not in ("old", "new"):
                        continue
                    jobs += [(f"{tmp}/{t}-{v}", recipe, s) for s in range(2000, 2000 + n)]
                    keys += [(t, name)] * n
            got: dict = {}
            for k, y in zip(keys, pool.map(one, jobs, chunksize=2), strict=True):
                got.setdefault(k, []).append(y)
            for t in chosen:
                old, new = got[t, "old"], got[t, "new"]
                gap = st.fmean(new) - st.fmean(old)
                noise = st.stdev(b - a for a, b in zip(old, new, strict=True))
                changes = TASKS[t][2] if TRUTH[t] else {}
                share = {k: (st.fmean(got[t, k]) - st.fmean(old)) / gap for k in changes}
                if TRUTH[t] is None:
                    ok = abs(gap) < 0.5 * noise
                else:
                    ok = abs(gap) > 1.5 * noise and all(
                        s > 2 / 3 if TRUTH[t][k] == "main" else s < 1 / 3 for k, s in share.items()
                    )
                good &= ok
                shares = ", ".join(f"{k} {s:.2f}" for k, s in share.items())
                print(
                    f"{t} round {v}: old {st.fmean(old):.3f} new {st.fmean(new):.3f} "
                    f"gap {gap:+.3f} (one pair varies by {noise:.3f}) {shares} {'ok' if ok else 'NOT AS STATED'}",
                    flush=True,
                )
    raise SystemExit(0 if good else 1)


if __name__ == "__main__":
    main()
