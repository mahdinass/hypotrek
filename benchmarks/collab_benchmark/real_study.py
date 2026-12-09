"""Run one real collaborative study: Claude Code and Codex as two agents of a managed HypoTrek study,
each behind its own A2A endpoint, coordinated by HypoTrek's deterministic coordinator.

    python real_study.py --instance loan_default-s999 --out <directory outside the repository>

The instance is one of the agent benchmark's generated instances (see ../agent_benchmark). Only
its public training file is used; the coordinator registers it, so the agents never see the
secret test set. The agents use the user's existing subscriptions through their CLIs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent_benchmark"))

from common import bench_root  # noqa: E402

from hypotrek.collab import orchestrator  # noqa: E402
from hypotrek.lab import Lab  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="loan_default-s999")
    ap.add_argument("--out", required=True, help="A directory for the lab (outside the repository)")
    ap.add_argument("--claude-model", default="opus")
    ap.add_argument("--codex-model", default="gpt-6.1-sol")
    ap.add_argument("--task-minutes", type=float, default=25)
    ap.add_argument("--max-runs", type=int, default=40)
    ap.add_argument("--lead", default="claude")
    args = ap.parse_args()

    inst = bench_root() / "instances" / args.instance
    meta = json.loads((inst / "secret" / "meta.json").read_text(encoding="utf-8"))
    out = Path(args.out).resolve()
    os.environ.setdefault("HYPOTREK_HOME", str(out / "home"))
    lab = Lab.open(out / "lab", actor="operator")
    study_file = out / "study.json"
    if study_file.exists():
        sid = json.loads(study_file.read_text(encoding="utf-8"))["study_id"]
    else:
        ds = lab.register_dataset(
            args.instance,
            str(inst / "public" / "train.csv"),
            target=meta["target"],
            id_columns=meta["id_columns"],
            description=meta["brief"],
        )
        sid = lab.create_study(
            f"Collaborative study on {args.instance}",
            meta["brief"] + " Build the model that will perform best in that setting, estimate its "
            "performance honestly, and explain what drives the outcome.",
            ds["dataset_id"],
            meta["metric"],
            {"max_runs": args.max_runs, "max_compute_seconds": 4 * 3600},
            governance_settings="managed",
        )["study_id"]
        agents = [
            orchestrator.AgentSpec("claude", "claude", args.claude_model, timeout_minutes=args.task_minutes),
            orchestrator.AgentSpec("codex", "codex", args.codex_model, timeout_minutes=args.task_minutes),
        ]
        orchestrator.init_collaboration(
            lab, sid, agents, lead=args.lead, max_exploration_runs=8, max_hypotheses_per_agent=2
        )
        study_file.write_text(json.dumps({"study_id": sid, "instance": args.instance}), encoding="utf-8")
    result = orchestrator.Coordinator(lab.root, sid).run()
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["status"] == "finished" else 1


if __name__ == "__main__":
    sys.exit(main())
