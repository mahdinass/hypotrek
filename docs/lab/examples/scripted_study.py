"""A complete HypoTrek study driven through MCP, with no LLM involved.

This script plays the role of an agent: it starts ``hypotrek serve`` over stdio,
exactly as Claude Code or Codex would, and walks the research protocol on the
synthetic churn dataset, whose ground truth is known:

* ``retention_offer_accepted`` is a target leak (recorded after churn);
* support calls matter mainly for month-to-month contracts (an interaction);
* churn risk falls sharply over the first months of tenure (non-linear).

Run it from the repository root:

    uv run python docs/lab/examples/scripted_study.py

It writes its lab to ``docs/lab/examples/output/lab`` and prints the final report.
"""

from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters

LAB = Path(__file__).parent / "output" / "lab"
LEAK = "retention_offer_accepted"


async def call(client: Client, tool: str, **args: Any) -> Any:
    res = await client.call_tool(tool, args)
    if res.is_error:
        raise RuntimeError(f"{tool} failed: {res.content[0].text}")
    sc = res.structured_content
    return sc["result"] if isinstance(sc, dict) and set(sc) == {"result"} else sc


async def finish(client: Client, run_id: str) -> dict[str, Any]:
    while True:
        out = await call(client, "run_status", run_id=run_id, wait_seconds=50)
        if out["status"] not in ("queued", "running"):
            if out["status"] != "succeeded":
                raise RuntimeError(f"{run_id} {out['status']}: {out.get('error')}")
            return out


def auc(out: dict[str, Any]) -> str:
    m = out["metrics"]["roc_auc"]
    return f"{m['mean']:.4f} +/- {m['std']:.4f}"


async def main() -> None:
    if LAB.exists():
        shutil.rmtree(LAB)
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hypotrek", "--lab", str(LAB), "serve", "--actor", "scripted-example"],
    )
    async with Client(server) as c:
        print("1. Register and profile the data")
        reg = await call(c, "dataset_register", name="churn", source="synthetic:churn")
        for w in reg["warnings"]:
            print(f"   warning [{w['severity']}] {w['type']}: {w.get('column') or w['detail']}")
        prof = await call(c, "dataset_profile", dataset="churn", columns=["tenure_months", "contract"])
        tenure = prof["column_analysis"][0]["groups"]
        print("   churn rate by tenure bin:", [g.get("rate_1") for g in tenure])

        study = await call(
            c,
            "study_create",
            title="What drives churn?",
            objective="Identify drivers of churn and build the most accurate leakage-free churn model.",
            dataset="churn",
            metric="roc_auc",
            max_compute_seconds=3600,
        )
        sid = study["study_id"]
        await call(
            c,
            "note_add",
            study_id=sid,
            kind="decision",
            text=f"Excluding '{LEAK}': flagged as possible leakage and plausibly recorded after the churn event.",
        )

        print("2. Baselines (leak excluded)")
        leak_free = {"exclude_features": [LEAK]}
        dummy = await call(
            c, "experiment_run", study_id=sid, name="prior", model="dummy", role="baseline", **leak_free
        )
        linear = await call(
            c, "experiment_run", study_id=sid, name="logistic", model="linear", role="baseline", **leak_free
        )
        leaky = await call(
            c, "experiment_run", study_id=sid, name="logistic WITH leak", model="linear", role="exploration"
        )
        dummy_o, linear_o, leaky_o = [await finish(c, r["run_id"]) for r in (dummy, linear, leaky)]
        print(f"   dummy {auc(dummy_o)} | logistic {auc(linear_o)} | logistic with leak {auc(leaky_o)}")

        print("3. Hypotheses, registered before their experiments")
        h_interact = await call(
            c,
            "hypothesis_propose",
            study_id=sid,
            statement="Adding a support_calls x month-to-month interaction improves the logistic model's ROC AUC",
            rationale="Support calls should matter more when customers can leave without penalty.",
            min_effect=0.002,
        )
        h_tenure = await call(
            c,
            "hypothesis_propose",
            study_id=sid,
            statement="A log transform of tenure improves the logistic model, because early tenure dominates risk",
            rationale="Churn rate drops steeply over the first tenure bins and flattens later.",
            min_effect=0.002,
        )
        h_trees = await call(
            c,
            "hypothesis_propose",
            study_id=sid,
            statement="Histogram gradient boosting beats the logistic baseline without manual feature engineering",
            rationale="Trees can find interactions and non-linear effects automatically.",
            min_effect=0.0,
        )
        code = (Path(__file__).parent / "custom_model.py").read_text(encoding="utf-8")
        interact = await call(
            c,
            "experiment_run",
            study_id=sid,
            name="logistic + calls x month-to-month (code mode)",
            code=code,
            role="candidate",
            hypothesis_id=h_interact["hypothesis_id"],
            **leak_free,
        )
        tenure_run = await call(
            c,
            "experiment_run",
            study_id=sid,
            name="logistic + log tenure",
            model="linear",
            role="candidate",
            hypothesis_id=h_tenure["hypothesis_id"],
            derived_features={"log_tenure": "log1p(tenure_months)"},
            **leak_free,
        )
        hgb = await call(
            c,
            "experiment_run",
            study_id=sid,
            name="hist gradient boosting",
            model="hist_gradient_boosting",
            params={"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 15},
            role="candidate",
            hypothesis_id=h_trees["hypothesis_id"],
            **leak_free,
        )
        interact_o, tenure_o, hgb_o = [await finish(c, r["run_id"]) for r in (interact, tenure_run, hgb)]
        print(f"   interaction {auc(interact_o)} | log tenure {auc(tenure_o)} | boosting {auc(hgb_o)}")

        print("4. Conclusions from paired tests over identical folds")
        for h, cand in ((h_interact, interact_o), (h_tenure, tenure_o), (h_trees, hgb_o)):
            v = await call(
                c,
                "hypothesis_conclude",
                hypothesis_id=h["hypothesis_id"],
                candidate_run=cand["run_id"],
                reference_run=linear_o["run_id"],
                reasoning="Paired comparison against the leak-free logistic baseline.",
            )
            t = v["test"]
            print(f"   {h['hypothesis_id']}: {v['verdict']:<12} CI [{t['ci_low']:+.4f}, {t['ci_high']:+.4f}]")

        status = await call(c, "study_status", study_id=sid)
        best_clean = status["leaderboard"][0]
        flagged = [r["name"] for r in status["leaderboard"] if "warning" in r]
        print(f"   leaderboard top: {best_clean['name']} ({auc(await finish(c, best_clean['run_id']))})")
        print(f"   ranked last because they use flagged columns: {flagged}")

        print("5. Diagnose the best leak-free model")
        slices = await call(c, "run_diagnose", run_id=best_clean["run_id"], analysis="slices")
        worst = slices["worst_slices"][0]
        print(f"   weakest slice: {worst['column']} = {worst['value']} (accuracy {worst['accuracy']:.3f})")
        await call(
            c,
            "finding_record",
            study_id=sid,
            statement=f"'{LEAK}' inflates ROC AUC by about "
            f"{leaky_o['metrics']['roc_auc']['mean'] - linear_o['metrics']['roc_auc']['mean']:.2f}; "
            "it must be excluded.",
            evidence_runs=[leaky_o["run_id"], linear_o["run_id"]],
            confidence="high",
            tags=["leakage"],
        )

        print("6. Confirm once on the sealed holdout")
        he = await call(
            c,
            "holdout_evaluate",
            run_id=best_clean["run_id"],
            justification="Best leak-free model by cross-validation; selected before any holdout access.",
        )
        while he["status"] in ("queued", "running"):
            he = await call(c, "run_status", run_id=he["holdout_eval_id"], wait_seconds=50)
        print(
            f"   holdout ROC AUC {he['holdout_metrics']['roc_auc']:.4f} vs CV {he['cv_estimate']['mean']:.4f}"
        )

        verify = await call(c, "ledger_verify")
        print(f"7. Ledger verified: {verify['ok']} ({verify['events_checked']} events)")
        report = await call(c, "study_report", study_id=sid)
        print(f"   report saved to {report['path']}")


if __name__ == "__main__":
    asyncio.run(main())
