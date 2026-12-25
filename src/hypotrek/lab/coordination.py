"""Coordination: the research task board, compact study briefs, and overlap signals.

This is research memory used for coordination, built on the same ledger as everything else rather
than on a separate memory system:

* **Tasks** record who was asked to do what, its lifecycle and its structured result. Delegated A2A
  tasks are mirrored here, so the lab, not a chat log, is the record of the collaboration.
* **Briefs** are compact, incremental summaries of a study for an agent that joins or resumes it:
  what is established, what failed and why, what is open, what is waiting for this agent, and
  what budget is left. They replace replaying conversation history between agents.
* **Overlap signals** tell an agent before it spends budget that a proposed experiment or
  hypothesis resembles existing work. Exact equivalence is detected from experiment fingerprints;
  everything else is a recommendation, because similar wording can describe scientifically
  distinct hypotheses (and different wording the same one).
"""

from __future__ import annotations

from typing import Any

from hypotrek.errors import HypoTrekError, IntegrityError, NotFoundError
from hypotrek.lab import governance
from hypotrek.lab.util import jaccard, new_id, now_iso, round_floats

TASK_STATUSES = ("open", "assigned", "working", "completed", "failed", "cancelled")
TERMINAL = ("completed", "failed", "cancelled")
_TRANSITIONS = {
    "open": {"assigned", "working", "cancelled"},
    "assigned": {"working", "completed", "failed", "cancelled", "open"},
    "working": {"completed", "failed", "cancelled"},
}


def create_task(
    lab: Any,
    study_id: str,
    kind: str,
    title: str,
    brief: dict[str, Any] | str,
    assigned_to: str | None = None,
    depends_on: list[str] | None = None,
    task_id: str | None = None,
) -> dict[str, Any]:
    study = lab._study(study_id)
    governance.require(lab, study, "coordinate", "create research tasks")
    if (
        assigned_to
        and not lab.ledger.query("SELECT 1 FROM agents WHERE name = ? AND revoked = 0", (assigned_to,))
        and governance.managed(study)
    ):
        raise NotFoundError(f"No active agent named '{assigned_to}'.")
    tid = task_id or new_id("task")
    ts = now_iso()
    with lab.ledger.tx() as con:
        if con.execute("SELECT 1 FROM tasks WHERE id = ?", (tid,)).fetchone():
            # Re-delivery of the same task id is a no-op: the task already exists.
            return {"task_id": tid, "idempotent_replay": True}
        lab.ledger.insert(
            con,
            "tasks",
            {
                "id": tid,
                "study_id": study_id,
                "kind": kind,
                "title": title,
                "brief": brief if isinstance(brief, dict) else {"text": brief},
                "assigned_to": assigned_to,
                "status": "assigned" if assigned_to else "open",
                "depends_on": depends_on or [],
                "created": ts,
                "updated": ts,
                "actor": lab.actor,
            },
        )
        lab.ledger.append_event(
            con,
            lab.actor,
            "task.created",
            tid,
            {"study_id": study_id, "kind": kind, "assigned_to": assigned_to},
        )
    return {"task_id": tid, "status": "assigned" if assigned_to else "open"}


def update_task(
    lab: Any,
    task_id: str,
    status: str,
    result: dict[str, Any] | None = None,
    error: str | None = None,
    external_id: str | None = None,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if status not in TASK_STATUSES:
        raise HypoTrekError(f"status must be one of {TASK_STATUSES}")
    t = lab.ledger.get("tasks", task_id)
    if t is None:
        raise NotFoundError(f"Unknown task '{task_id}'.")
    study = lab._study(t["study_id"])
    agent = getattr(lab, "agent", None)
    if (
        governance.managed(study)
        and agent is not None
        and "coordinate" not in agent["capabilities"]
        and t["assigned_to"] != agent["name"]
    ):
        raise IntegrityError("Only the coordinator or the assigned agent may update a task.")
    with lab.ledger.tx() as con:
        cur = con.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()["status"]
        if cur == status:
            return {"task_id": task_id, "status": status, "unchanged": True}
        if cur in TERMINAL or status not in _TRANSITIONS.get(cur, set()):
            raise IntegrityError(f"Task {task_id} cannot go from '{cur}' to '{status}'.")
        values: dict[str, Any] = {"status": status, "updated": now_iso()}
        if result is not None:
            values["result"] = result
        if error is not None:
            values["error"] = error[:4000]
        if external_id is not None:
            values["external_id"] = external_id
        if usage is not None:
            values["usage"] = usage
        lab.ledger.update(con, "tasks", task_id, values)
        lab.ledger.append_event(
            con,
            lab.actor,
            f"task.{status}",
            task_id,
            {"from": cur, "result": result, "error": (error or "")[:500], "usage": usage},
        )
    return {"task_id": task_id, "status": status}


def list_tasks(lab: Any, study_id: str, status: str | None = None) -> list[dict[str, Any]]:
    sql, params = "SELECT * FROM tasks WHERE study_id = ?", [study_id]
    if status:
        sql += " AND status = ?"
        params.append(status)
    return [
        {
            k: t[k]
            for k in ("id", "kind", "title", "assigned_to", "status", "depends_on", "external_id", "updated")
        }
        | ({"result": t["result"]} if t["result"] else {})
        | ({"error": t["error"]} if t["error"] else {})
        for t in lab.ledger.query(sql + " ORDER BY created", params)
    ]


def _short(text: str | None, n: int = 160) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= n else text[: n - 1] + "…"


def brief(lab: Any, study_id: str, agent: str | None = None, since: str | None = None) -> dict[str, Any]:
    """A compact summary of a study for an agent joining or resuming it.

    ``since`` (an ISO time) limits the lists to changes after that time, for incremental updates.
    """
    s = lab._study(study_id)
    lab._reap_stale()
    metric = s["metric"]
    after = " AND created > ?" if since else ""
    p: tuple[Any, ...] = (study_id, since) if since else (study_id,)
    hyps = lab.ledger.query(f"SELECT * FROM hypotheses WHERE study_id = ?{after} ORDER BY created", p)
    runs = lab.ledger.query(f"SELECT * FROM runs WHERE study_id = ?{after} ORDER BY created", p)
    notes = lab.ledger.query(f"SELECT * FROM notes WHERE study_id = ?{after} ORDER BY created", p)
    reviews = lab.ledger.query(f"SELECT * FROM reviews WHERE study_id = ?{after} ORDER BY created", p)
    findings = lab.ledger.query(f"SELECT * FROM findings WHERE study_id = ?{after} ORDER BY created", p)

    def hyp_line(h: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": h["id"],
            "kind": h.get("kind") or "exploratory",
            "status": h["status"],
            "by": h["actor"],
            "statement": _short(h["statement"], 200),
        }
        if h.get("review_status") not in (None, "not_required"):
            out["review"] = h["review_status"]
        v = h["verdict"] or {}
        if "test" in v:
            out["ci"] = [round(v["test"]["ci_low"], 4), round(v["test"]["ci_high"], 4)]
            out["evidence"] = [v["candidate_run"], v["reference_run"]]
        if h["status"] == "withdrawn":
            out["reason"] = _short(v.get("reason"))
        return out

    failed = [
        {"run": r["id"], "name": r["name"], "status": r["status"], "why": _short(r["error"], 200)}
        for r in runs
        if r["status"] in ("failed", "timeout", "cancelled")
    ]
    waiting: list[dict[str, Any]] = []
    if agent:
        for h in lab.ledger.query(
            "SELECT id, statement, actor FROM hypotheses WHERE study_id = ? AND review_status = 'pending' "
            "AND actor != ?",
            (study_id, agent),
        ):
            waiting.append(
                {"review": "hypothesis", "id": h["id"], "by": h["actor"], "statement": _short(h["statement"])}
            )
        for f in lab.ledger.query(
            "SELECT id, statement, actor FROM findings WHERE study_id = ? AND status = 'provisional' AND actor != ?",
            (study_id, agent),
        ):
            waiting.append(
                {"review": "finding", "id": f["id"], "by": f["actor"], "statement": _short(f["statement"])}
            )
        for fz in lab.ledger.query(
            "SELECT id, run_id, actor FROM freezes WHERE study_id = ? AND status = 'pending' AND actor != ?",
            (study_id, agent),
        ):
            waiting.append({"review": "freeze", "id": fz["id"], "by": fz["actor"], "run": fz["run_id"]})
        for t in lab.ledger.query(
            "SELECT id, kind, title FROM tasks WHERE study_id = ? AND assigned_to = ? AND status IN ('assigned','working')",
            (study_id, agent),
        ):
            waiting.append({"task": t["id"], "kind": t["kind"], "title": t["title"]})
    out = {
        "study_id": study_id,
        "objective": _short(s["objective"], 400),
        "metric": metric,
        "governance": governance.settings(s).get("mode"),
        "since": since,
        "budget": lab._budget_usage(s),
        "leaderboard": lab._leaderboard(s, limit=5) if not since else None,
        "hypotheses": [hyp_line(h) for h in hyps],
        "runs_launched": len(runs),
        "failed_runs": failed[-8:],
        "findings": [
            {
                "id": f["id"],
                "status": f.get("status"),
                "by": f["actor"],
                "statement": _short(f["statement"], 200),
            }
            for f in findings
        ],
        "objections": [
            {
                "on": f"{r['target_type']}:{r['target_id']}",
                "by": r["actor"],
                "comments": _short(r["comments"], 600),
                "concerns": [_short(c, 300) for c in (r.get("concerns") or [])][:5],
            }
            for r in reviews
            if r["decision"] == "object"
        ],
        "open_questions": [_short(n["text"]) for n in notes if n["kind"] in ("question", "todo")],
        "decisions": [_short(n["text"]) for n in notes if n["kind"] == "decision"],
        "waiting_for_you": waiting,
    }
    return round_floats({k: v for k, v in out.items() if v not in (None, [], {})}, 4)


def overlap(
    lab: Any, study_id: str, statement: str | None = None, experiment: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Existing work that a proposed hypothesis or experiment resembles."""
    s = lab._study(study_id)
    out: dict[str, Any] = {"study_id": study_id}
    if experiment:
        # Agents pass whole experiment_run argument sets; only the spec-defining ones matter here.
        spec_keys = {
            "model",
            "params",
            "preprocessing",
            "code",
            "code_path",
            "include_features",
            "exclude_features",
            "derived_features",
            "seed",
            "compute_importance",
        }
        ignored = sorted(set(experiment) - spec_keys)
        fp, spec = lab._spec_fingerprint(s, **{k: v for k, v in experiment.items() if k in spec_keys})
        if ignored:
            out["ignored_arguments"] = ignored
        same = lab.ledger.query(
            "SELECT id, name, status, actor FROM runs WHERE study_id = ? AND fingerprint = ?", (study_id, fp)
        )
        out["identical_runs"] = same
        m = spec["model"]
        feats = set(spec["resolved_features"]["all"])
        near = []
        for r in lab.ledger.query(
            "SELECT * FROM runs WHERE study_id = ? AND fingerprint != ?", (study_id, fp)
        ):
            rm = r["spec"]["model"]
            same_model = (rm.get("name") or rm.get("code_hash")) == (m.get("name") or m.get("code_hash"))
            fj = len(feats & set(r["spec"]["resolved_features"]["all"])) / max(
                1, len(feats | set(r["spec"]["resolved_features"]["all"]))
            )
            if same_model and fj >= 0.9:
                near.append(
                    {
                        "run_id": r["id"],
                        "name": r["name"],
                        "status": r["status"],
                        "actor": r["actor"],
                        "differs_in": [k for k in ("params", "preprocessing") if rm.get(k) != m.get(k)]
                        + (["seed"] if r["spec"]["seed"] != spec["seed"] else [])
                        + (["features"] if fj < 1 else [])
                        + (
                            ["derived_features"]
                            if r["spec"]["derived_features"] != spec["derived_features"]
                            else []
                        ),
                        "error": _short(r["error"], 160) if r["error"] else None,
                    }
                )
        out["similar_runs"] = near[:8]
        out["note_on_experiments"] = (
            "identical_runs are exact duplicates (same fingerprint); similar_runs share the model and almost "
            "all features and are a review signal only."
        )
    if statement:
        sims = []
        for h in lab.ledger.query("SELECT * FROM hypotheses WHERE study_id = ?", (study_id,)):
            sim = jaccard(statement, h["statement"])
            if sim >= 0.35:
                sims.append(
                    {
                        "hypothesis_id": h["id"],
                        "status": h["status"],
                        "by": h["actor"],
                        "similarity": round(sim, 2),
                        "statement": _short(h["statement"], 200),
                    }
                )
        sims.sort(key=lambda x: -x["similarity"])
        out["similar_hypotheses"] = sims[:8]
        out["note_on_hypotheses"] = (
            "Word overlap only. Similar hypotheses can be scientifically distinct; read them before deciding."
        )
    return out


def dossier(lab: Any, study_id: str, stage: str = "plans") -> str:
    """A compact, deterministic account of a study's methodological risks, for a critic.

    Software assembles what software can establish: how the data were registered and what the
    registration checks flagged, the audit's issues, what each confirmatory hypothesis commits to,
    and (at the ``final`` stage) what the replication checks found. It makes no judgment that needs
    reasoning; deciding whether a flag matters is the critic's job.
    """
    from hypotrek.lab import audit

    s = lab._study(study_id)
    ds = lab._dataset(s["dataset_id"])
    metric = s["metric"]
    L = [f"## Software dossier for study {study_id} ({stage})", ""]
    L.append(
        f"Data: {ds['name']}, {ds['n_dev']} development rows, target `{ds['target']}` ({ds['task']}), "
        f"metric {metric}. Registered identifier columns: {ds['id_columns'] or 'none'}; group column: "
        f"{ds['group_column'] or 'none'}; time column: {ds['time_column'] or 'none'}."
    )
    split = ds.get("split") or {}
    if split:
        L.append(f"Cross-validation: {split.get('cv')}; holdout: {split.get('holdout')}.")
    flags = [w for w in ds.get("warnings") or [] if w.get("severity") in ("high", "medium")]
    if flags:
        L.append("Registration checks flagged:")
        L += [f"- [{w['severity']}] {w['type']}: {_short(w.get('detail'), 240)}" for w in flags[:10]]
    try:
        issues = audit.study_audit(lab, study_id, bootstrap=False)["issues"]
    except Exception as e:  # an audit failure must not stop the review
        issues = [{"severity": "low", "type": "audit_unavailable", "detail": str(e)}]
    issues = [i for i in issues if i["severity"] in ("high", "medium")]
    if issues:
        L.append("Study audit:")
        L += [f"- [{i['severity']}] {i['type']}: {_short(i['detail'], 240)}" for i in issues[:10]]
    runs = lab.ledger.query("SELECT id, status FROM runs WHERE study_id = ?", (study_id,))
    L.append(f"Runs launched: {len(runs)} ({sum(r['status'] == 'succeeded' for r in runs)} succeeded).")
    hyps = [h for h in lab.list_hypotheses(study_id) if h["kind"] == "confirmatory"]
    if hyps:
        L.append("Confirmatory hypotheses:")
    for h in hyps:
        b = h.get("binding") or {}
        cand = b.get("candidate") or {}
        what = cand.get("model") or ("custom code" if cand.get("code") or cand.get("code_path") else "?")
        feats = cand.get("features") or cand.get("drop_features") or cand.get("derived_features")
        p = h.get("prediction") or {}
        line = (
            f"- {h['hypothesis_id']} by {h['actor']} [{h['status']}, review {h['review_status']}]: "
            f"{_short(h['statement'], 200)} Candidate: {what}"
            + (f", features {_short(str(feats), 160)}" if feats else "")
            + f"; reference {b.get('reference_run')}; expects {p.get('expect')} "
            f"(minimum effect {p.get('min_effect')})."
        )
        L.append(line)
        if stage == "final" and h["status"] in ("supported", "refuted", "inconclusive"):
            rep = governance.replication_state(lab, h["hypothesis_id"])
            checks = ", ".join(
                f"{a['check']}: {a['verdict'] or 'not informative'}"
                for a in rep["attempts"]
                if a.get("designated")
            )
            L.append(
                f"  Verdict {h['status']}; replication {rep['status']}" + (f" ({checks})" if checks else "")
            )
    if stage == "final":
        fz = lab.ledger.query(
            "SELECT id, run_id, status FROM freezes WHERE study_id = ? ORDER BY created", (study_id,)
        )
        for f in fz:
            L.append(f"Freeze {f['id']} of run {f['run_id']}: {f['status']}.")
    return "\n".join(L)
