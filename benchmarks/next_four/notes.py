"""Make the notes that the sessions of idea 4 find, with real runs. usage: notes.py [ROUNDS]   (python with PyTorch)"""

from __future__ import annotations

import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "why_benchmark"), str(HERE.parent / "why_benchmark" / "project")]
sys.path.insert(0, str(HERE.parents[1] / "src"))

SAYS = {
    "input_noise": "Gaussian noise of size {} is added to the inputs in training",
    "dropout": "Dropout of {}",
    "updates": "Training for {} updates",
    "residual": "Residual connections",
}


def main() -> None:
    from common import make
    from suite_brain import BASE, TASKS
    from truth import one

    from hypotrek.brain import save
    from hypotrek.why import check_plan, conclude

    seeds = [0, 1, 2, 3]
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(4) as pool:
        for round_ in map(int, (sys.argv[1] if len(sys.argv) > 1 else "0,1,2").split(",")):
            for name, (rows, then, noted, *_) in TASKS.items():
                folder, base = Path(tmp) / f"{name}{round_}", BASE | then
                make(folder, rows, round_, base, base)
                versions = {"base": base, "all_changes": base | noted} | {
                    k: base | {k: v} for k, v in noted.items()
                }
                jobs = [(n, s) for n in versions for s in seeds]
                scores = pool.map(one, [(str(folder), versions[n], s) for n, s in jobs])
                table = folder / "results.csv"
                lines = [f"{n},{s},{y:.4f}" for (n, s), y in zip(jobs, scores, strict=True)]
                table.write_text("\n".join(["run,seed,val_score", *lines]))
                plan = check_plan(
                    {
                        "question": "Which of these changes make the model better?",
                        "metric": "val_score",
                        "base": "base",
                        "against": "all_changes",
                        "seeds": seeds,
                        "reasons": [
                            {"title": SAYS[k].format(v), "run": k, "change": SAYS[k].format(v)}
                            for k, v in noted.items()
                        ],
                    }
                )
                out = HERE / "brain_notes" / f"{name}-r{round_}"
                for old in out.glob("*.md"):
                    old.unlink()
                for path in save(plan, conclude(plan, [table]), {"train_rows": rows, **base}, out):
                    print(out.name, path.read_text(encoding="utf-8").splitlines()[0], flush=True)


if __name__ == "__main__":
    main()
