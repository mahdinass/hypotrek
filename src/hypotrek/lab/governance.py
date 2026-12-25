"""Agent identities, capabilities and the research gates of managed studies.

A study is either ``open`` (the default, and HypoTrek 0.2's behaviour: any caller may do anything
the integrity rules allow, and identities are attribution only) or ``managed``. In a managed study,
every state change needs an authenticated agent identity with the capability for it, and the
critical transitions of a confirmatory investigation are enforced here, in software:

* a confirmatory hypothesis is bound, when it is registered, to the exact candidate experiment and
  the reference run it will be judged against, and it cannot be registered if that experiment has
  already been run;
* it needs an approving review by an agent other than its author before its candidate may run;
* its candidate run must be exactly the bound experiment, and its verdict cannot be overridden;
* a finding becomes ``confirmed`` only after an independent review and, where required, an
  independent replication;
* the holdout can only score a final candidate that one agent froze and a different agent approved,
  and once a holdout result has been revealed it is never again counted as independent confirmation.

The functions that take ``con`` run inside the caller's write transaction, so their checks and the
state change they guard are atomic. Nothing here establishes scientific truth: an approving review
is a record that an independent agent looked and did not object, not proof.
"""

from __future__ import annotations

import secrets
from typing import Any

import numpy as np

from hypotrek.errors import HypoTrekError, IntegrityError, NotFoundError
from hypotrek.lab.util import new_id, now_iso

CAPABILITIES = ("coordinate", "hypothesize", "experiment", "review", "replicate")
MODES = ("open", "managed")
DEFAULT_MANAGED = {
    "mode": "managed",
    "independent_review": True,
    "replication_required": True,
    "holdout_requires_freeze": True,
}
REVIEW_TARGETS = ("hypothesis", "finding", "freeze", "run")
DECISIONS = ("approve", "object")


# ---------------------------------------------------------------------------------------------
# Identities
# ---------------------------------------------------------------------------------------------


def token_hash(lab: Any, token: str) -> str:
    return lab.keys.sign(f"hypotrek-agent-token:{token}")


def create_agent(
    lab: Any, name: str, capabilities: list[str], provider: str | None = None, description: str | None = None
) -> dict[str, Any]:
    """Register an agent identity and return its token. The token is not stored and is shown once."""
    bad = sorted(set(capabilities) - set(CAPABILITIES))
    if bad or not capabilities:
        raise HypoTrekError(f"capabilities must be a non-empty subset of {list(CAPABILITIES)}; got {bad}")
    if not name or not name.replace("-", "").replace("_", "").isalnum() or len(name) > 40:
        raise HypoTrekError("Agent names are 1-40 letters, digits, '-' or '_'.")
    token = "htk_" + secrets.token_urlsafe(32)
    aid = new_id("agent")
    with lab.ledger.tx() as con:
        if con.execute("SELECT 1 FROM agents WHERE name = ?", (name,)).fetchone():
            raise HypoTrekError(f"An agent named '{name}' already exists.")
        lab.ledger.insert(
            con,
            "agents",
            {
                "id": aid,
                "name": name,
                "token_hash": token_hash(lab, token),
                "capabilities": sorted(set(capabilities)),
                "provider": provider,
                "description": description,
                "created": now_iso(),
                "created_by": lab.actor,
                "revoked": 0,
            },
        )
        lab.ledger.append_event(
            con,
            lab.actor,
            "agent.registered",
            aid,
            {"name": name, "capabilities": sorted(set(capabilities)), "provider": provider},
        )
    return {"agent_id": aid, "name": name, "capabilities": sorted(set(capabilities)), "token": token}


def revoke_agent(lab: Any, name: str) -> dict[str, Any]:
    with lab.ledger.tx() as con:
        cur = con.execute("UPDATE agents SET revoked = 1 WHERE name = ? AND revoked = 0", (name,))
        if cur.rowcount != 1:
            raise NotFoundError(f"No active agent named '{name}'.")
        lab.ledger.append_event(con, lab.actor, "agent.revoked", None, {"name": name})
    return {"name": name, "revoked": True}


def authenticate(lab: Any, token: str) -> dict[str, Any]:
    rows = lab.ledger.query(
        "SELECT * FROM agents WHERE token_hash = ? AND revoked = 0", (token_hash(lab, token),)
    )
    if not rows:
        raise IntegrityError("The agent token is not valid for this lab (unknown or revoked).")
    return rows[0]


def list_agents(lab: Any) -> list[dict[str, Any]]:
    return [
        {k: a[k] for k in ("id", "name", "capabilities", "provider", "description", "created", "revoked")}
        for a in lab.ledger.query("SELECT * FROM agents ORDER BY created")
    ]


# ---------------------------------------------------------------------------------------------
# Study configuration and authorization
# ---------------------------------------------------------------------------------------------


def normalize(governance: dict[str, Any] | str | None) -> dict[str, Any]:
    if governance is None or governance == "open":
        return {"mode": "open"}
    if governance == "managed":
        return dict(DEFAULT_MANAGED)
    if not isinstance(governance, dict):
        raise HypoTrekError("governance must be 'open', 'managed' or a settings object")
    mode = governance.get("mode", "managed")
    if mode not in MODES:
        raise HypoTrekError(f"governance mode must be one of {MODES}")
    if mode == "open":
        return {"mode": "open"}
    unknown = set(governance) - set(DEFAULT_MANAGED)
    if unknown:
        raise HypoTrekError(
            f"Unknown governance settings {sorted(unknown)}; valid: {sorted(DEFAULT_MANAGED)}"
        )
    return {**DEFAULT_MANAGED, **governance}


def settings(study: dict[str, Any]) -> dict[str, Any]:
    return study.get("governance") or {"mode": "open"}


def managed(study: dict[str, Any]) -> bool:
    return settings(study).get("mode") == "managed"


def require(lab: Any, study: dict[str, Any], capability: str | tuple[str, ...], action: str) -> None:
    """In a managed study, the caller must be an authenticated agent with one of the capabilities."""
    if not managed(study):
        return
    agent = getattr(lab, "agent", None)
    if agent is None:
        raise IntegrityError(
            f"Study {study['id']} is managed: {action} needs an authenticated agent identity. Start the "
            "MCP server with HYPOTREK_AGENT_TOKEN set to a token from 'hypotrek agents add'."
        )
    caps = (capability,) if isinstance(capability, str) else capability
    if not set(caps) & set(agent["capabilities"]):
        raise IntegrityError(
            f"Agent '{agent['name']}' may not {action} in managed study {study['id']}: it needs one of the "
            f"capabilities {list(caps)} and has {agent['capabilities']}."
        )


# ---------------------------------------------------------------------------------------------
# Gates called inside the Lab's write transactions
# ---------------------------------------------------------------------------------------------


def admit_run(
    lab: Any,
    con: Any,
    study: dict[str, Any],
    hypothesis_id: str | None,
    role: str,
    fingerprint: str,
    replicate_of: str | None,
) -> None:
    if not managed(study):
        return
    require(lab, study, ("replicate", "experiment") if role == "replication" else "experiment", "launch runs")
    if role == "candidate" and not hypothesis_id:
        raise IntegrityError(
            "In a managed study a candidate run must test a registered hypothesis (pass hypothesis_id). "
            "Use role='exploration' for exploratory runs."
        )
    if not hypothesis_id:
        return
    h = con.execute(
        "SELECT kind, binding, review_status, actor FROM hypotheses WHERE id = ?", (hypothesis_id,)
    ).fetchone()
    if h["kind"] != "confirmatory":
        return
    from hypotrek.lab.util import loads

    binding = loads(h["binding"]) or {}
    if h["review_status"] != "approved" and settings(study).get("independent_review"):
        raise IntegrityError(
            f"Confirmatory hypothesis {hypothesis_id} has not been approved by an independent reviewer "
            f"(review status: {h['review_status']}). Its candidate cannot run until it is."
        )
    if role == "candidate" and fingerprint != binding.get("candidate_fingerprint"):
        raise IntegrityError(
            f"This run is not the experiment registered for confirmatory hypothesis {hypothesis_id}. "
            "A confirmatory test runs exactly the pre-registered candidate; register a new hypothesis "
            "(or use role='exploration') for anything else."
        )


def evidence_class(
    lab: Any,
    con: Any,
    study: dict[str, Any],
    role: str,
    hypothesis_id: str | None,
    replicate_of: str | None,
    spec: dict[str, Any],
) -> str:
    """What kind of evidence a run is, fixed when it is launched.

    ``exact_rerun`` (same spec and seed), ``seed_robustness`` (same spec, another seed),
    ``resample_robustness`` (same spec on a fresh cross-validation partition); each is
    ``independent_`` when launched by an agent other than the original run's. ``confirmatory`` is the
    pre-registered, reviewed candidate of a confirmatory hypothesis; everything else is ``exploratory``.
    External replication (new data) is not a run property: it is a study on another dataset.
    """
    if replicate_of:
        orig = con.execute("SELECT spec, actor FROM runs WHERE id = ?", (replicate_of,)).fetchone()
        from hypotrek.lab.util import loads

        ospec = loads(orig["spec"]) if orig else {}
        if spec.get("resample_seed") is not None and spec.get("resample_seed") != ospec.get("resample_seed"):
            kind = "resample_robustness"
        else:
            kind = "exact_rerun" if ospec.get("seed") == spec.get("seed") else "seed_robustness"
        if orig is not None and orig["actor"] != lab.actor:
            kind = "independent_" + kind
        return kind
    if role == "candidate" and hypothesis_id:
        h = con.execute(
            "SELECT kind, review_status FROM hypotheses WHERE id = ?", (hypothesis_id,)
        ).fetchone()
        if h and h["kind"] == "confirmatory" and h["review_status"] in ("approved", "not_required"):
            return "confirmatory"
    return "exploratory"


def check_conclusion(
    lab: Any, h: dict[str, Any], cand: dict[str, Any], ref: dict[str, Any], overridden: bool
) -> None:
    study = lab._study(h["study_id"])
    if not managed(study):
        return
    require(lab, study, ("experiment", "coordinate"), "conclude hypotheses")
    if h.get("kind") != "confirmatory":
        return
    b = h.get("binding") or {}
    if cand["fingerprint"] != b.get("candidate_fingerprint") or ref["id"] != b.get("reference_run"):
        raise IntegrityError(
            f"Confirmatory hypothesis {h['id']} is judged on its registered candidate and reference run "
            f"({b.get('reference_run')}); other runs cannot be substituted after the fact."
        )
    if cand.get("evidence_class") != "confirmatory":
        raise IntegrityError("The candidate run was not launched as the approved confirmatory experiment.")
    if overridden:
        raise IntegrityError(
            "In a managed study the verdict of a confirmatory hypothesis is the statistical verdict. "
            "Record your disagreement as a note or a review instead of overriding it."
        )


def admit_holdout(
    lab: Any, con: Any, study: dict[str, Any], run_id: str
) -> tuple[str | None, bool, list[str]]:
    """Returns (freeze id, whether this is an independent confirmation, notes)."""
    notes: list[str] = []
    ds = con.execute("SELECT id, lineage FROM datasets WHERE id = ?", (study["dataset_id"],)).fetchone()
    key = ds["lineage"] or ds["id"]
    revealed = con.execute(
        "SELECT h.id, h.run_id FROM holdout_evals h JOIN studies s ON s.id = h.study_id "
        "JOIN datasets d ON d.id = s.dataset_id WHERE (d.id = ? OR d.lineage = ?) AND h.status != 'failed' "
        "ORDER BY h.created LIMIT 1",
        (key, key),
    ).fetchone()
    independent = revealed is None
    if not independent:
        notes.append(
            f"The holdout of this data was already used (evaluation {revealed['id']} of run "
            f"{revealed['run_id']}). This result is not an independent confirmation: earlier holdout "
            "results may have influenced the choice of this candidate."
        )
    if not managed(study):
        return None, independent, notes
    require(lab, study, "coordinate", "request the holdout evaluation")
    if not independent:
        raise IntegrityError(
            "In a managed study the holdout gives one independent confirmatory result, and it has already "
            "been revealed. Report that result; new candidates need new data for confirmation."
        )
    freeze_id = None
    if settings(study).get("holdout_requires_freeze"):
        fz = con.execute(
            "SELECT id FROM freezes WHERE study_id = ? AND run_id = ? AND status = 'approved'",
            (study["id"], run_id),
        ).fetchone()
        if fz is None:
            raise IntegrityError(
                f"Run {run_id} is not an approved, frozen final candidate. Freeze it with candidate_freeze "
                "and have a different agent approve the freeze with review_submit first."
            )
        freeze_id = fz["id"]
    return freeze_id, independent, notes


def admit_export(lab: Any, con: Any, study: dict[str, Any], run_id: str, include_holdout: bool) -> None:
    if managed(study):
        require(lab, study, "coordinate", "export final models")


# ---------------------------------------------------------------------------------------------
# Hypothesis registration, reviews and freezes (called by Lab methods)
# ---------------------------------------------------------------------------------------------


def bind_confirmatory(lab: Any, study: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """Resolve a confirmatory plan into the exact candidate fingerprint and the reference run."""
    if not isinstance(plan, dict) or "candidate" not in plan or "reference_run" not in plan:
        raise HypoTrekError(
            "A confirmatory hypothesis needs plan={'candidate': {...experiment_run arguments...}, "
            "'reference_run': '<succeeded run id>'}."
        )
    ref = lab._run(plan["reference_run"])
    if ref["study_id"] != study["id"] or ref["status"] != "succeeded":
        raise HypoTrekError("The reference run must be a succeeded run of this study.")
    cand = dict(plan["candidate"])
    allowed = {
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
    unknown = set(cand) - allowed
    if unknown:
        raise HypoTrekError(f"Unknown candidate arguments {sorted(unknown)}; allowed: {sorted(allowed)}")
    fingerprint, spec = lab._spec_fingerprint(study, **cand)
    return {
        "candidate": cand,
        "candidate_fingerprint": fingerprint,
        "candidate_model": spec["model"].get("name") or f"code:{spec['model'].get('code_hash', '')[:10]}",
        "reference_run": ref["id"],
    }


def submit_review(
    lab: Any,
    target_type: str,
    target_id: str,
    decision: str,
    comments: str,
    concerns: list[str] | None = None,
) -> dict[str, Any]:
    if target_type not in REVIEW_TARGETS:
        raise HypoTrekError(f"target_type must be one of {REVIEW_TARGETS}")
    if decision not in DECISIONS:
        raise HypoTrekError(f"decision must be one of {DECISIONS}")
    if len(comments.strip()) < 20:
        raise HypoTrekError(
            "Explain the review (at least 20 characters): what you checked and what you found."
        )
    table = {"hypothesis": "hypotheses", "finding": "findings", "freeze": "freezes", "run": "runs"}[
        target_type
    ]
    target = lab.ledger.get(table, target_id)
    if target is None:
        raise NotFoundError(f"Unknown {target_type} '{target_id}'.")
    study = lab._study(target["study_id"])
    require(lab, study, ("review", "replicate"), "review")
    if managed(study) and target["actor"] == lab.actor:
        raise IntegrityError("Reviewers cannot review their own work in a managed study.")
    rid = new_id("review")
    with lab.ledger.tx() as con:
        lab.ledger.insert(
            con,
            "reviews",
            {
                "id": rid,
                "study_id": study["id"],
                "target_type": target_type,
                "target_id": target_id,
                "decision": decision,
                "comments": comments.strip(),
                "concerns": concerns or [],
                "created": now_iso(),
                "actor": lab.actor,
            },
        )
        effect = None
        if target_type == "hypothesis":
            # Reviews only gate confirmatory hypotheses that have not started testing.
            new = "approved" if decision == "approve" else "rejected"
            cur = con.execute(
                "UPDATE hypotheses SET review_status = ?, updated = ? WHERE id = ? AND review_status IN "
                "('pending', 'rejected', 'approved') AND status = 'proposed'",
                (new, now_iso(), target_id),
            )
            effect = new if cur.rowcount else None
        elif target_type == "finding":
            new = "reviewed" if decision == "approve" else "disputed"
            cur = con.execute(
                "UPDATE findings SET status = ? WHERE id = ? AND status IN ('provisional', 'reviewed', 'recorded')",
                (new, target_id),
            )
            effect = new if cur.rowcount else None
        elif target_type == "freeze":
            new = "approved" if decision == "approve" else "rejected"
            cur = con.execute(
                "UPDATE freezes SET status = ? WHERE id = ? AND status = 'pending'", (new, target_id)
            )
            effect = new if cur.rowcount else None
        lab.ledger.append_event(
            con,
            lab.actor,
            "review.submitted",
            rid,
            {"target_type": target_type, "target_id": target_id, "decision": decision, "effect": effect},
        )
    out: dict[str, Any] = {"review_id": rid, "target": f"{target_type}:{target_id}", "decision": decision}
    if effect:
        out["new_status"] = effect
    return out


def freeze_candidate(lab: Any, run_id: str, justification: str) -> dict[str, Any]:
    r = lab._run(run_id)
    study = lab._study(r["study_id"])
    require(lab, study, "coordinate", "freeze the final candidate")
    if r["status"] != "succeeded":
        raise HypoTrekError("Only a succeeded run can be frozen as the final candidate.")
    if len(justification.strip()) < 30:
        raise HypoTrekError("Justify the choice of final candidate (at least 30 characters).")
    fid = new_id("freeze")
    status = "pending" if managed(study) and settings(study).get("independent_review") else "approved"
    with lab.ledger.tx() as con:
        active = con.execute(
            "SELECT id, run_id, status FROM freezes WHERE study_id = ? AND status IN ('pending', 'approved')",
            (study["id"],),
        ).fetchone()
        if active is not None:
            raise IntegrityError(
                f"Study {study['id']} already has a final candidate ({active['run_id']}, freeze "
                f"{active['id']}, {active['status']}). A frozen candidate is not replaced; a rejected one can be."
            )
        lab.ledger.insert(
            con,
            "freezes",
            {
                "id": fid,
                "study_id": study["id"],
                "run_id": run_id,
                "justification": justification.strip(),
                "status": status,
                "created": now_iso(),
                "actor": lab.actor,
            },
        )
        lab.ledger.append_event(con, lab.actor, "candidate.frozen", fid, {"run_id": run_id, "status": status})
    out = {"freeze_id": fid, "run_id": run_id, "status": status}
    if status == "pending":
        out["next"] = "A different agent with the review capability must approve it with review_submit."
    return out


def finding_state(lab: Any, finding: dict[str, Any]) -> dict[str, Any]:
    """Review and replication state of a finding, derived from the records."""
    reviews = lab.ledger.query(
        "SELECT actor, decision FROM reviews WHERE target_type = 'finding' AND target_id = ?",
        (finding["id"],),
    )
    independent = [r for r in reviews if r["actor"] != finding["actor"]]
    approved = any(r["decision"] == "approve" for r in independent)
    disputed = any(r["decision"] == "object" for r in independent)
    replications = []
    for hid in finding["evidence"].get("hypotheses", []):
        replications.append(replication_state(lab, hid))
    replicated = bool(replications) and all(x["replicated"] for x in replications)
    contradicted = any(x.get("status") == "contradicted" for x in replications)
    study = lab._study(finding["study_id"])
    needs_rep = managed(study) and settings(study).get("replication_required")
    if disputed:
        state = "disputed"
    elif contradicted:
        state = "contradicted by replication"
    elif approved and (replicated or not needs_rep):
        state = "confirmed"
    elif approved:
        state = "reviewed, awaiting replication"
    else:
        state = "provisional"
    return {"state": state, "independent_reviews": len(independent), "replications": replications}


# Catalogue models whose fit depends on the training seed with default settings. Boosting models are
# stochastic only with row or column subsampling; code-mode models are unknown, so they are checked.
STOCHASTIC_MODELS = {"random_forest", "extra_trees", "mlp", "torch_mlp"}
_SUBSAMPLING = ("subsample", "colsample_bytree", "colsample_bylevel", "feature_fraction", "bagging_fraction")


def seed_dependent(spec: dict[str, Any]) -> bool:
    """Whether a run's scores can change with the training seed (deterministic models cannot)."""
    m = spec.get("model") or {}
    if m.get("kind") == "code":
        return True
    name, params = m.get("name"), m.get("params") or {}
    if name in STOCHASTIC_MODELS:
        return True
    if name == "hist_gradient_boosting" and params.get("early_stopping") is True:
        return True
    if name == "gradient_boosting" and isinstance(params.get("max_features"), (int, float, str)):
        return True
    return any(isinstance(params.get(k), (int, float)) and float(params[k]) < 1 for k in _SUBSAMPLING)


def replication_plan(lab: Any, hypothesis_id: str) -> dict[str, Any]:
    """Which checks can contradict this hypothesis's verdict, chosen from what it rests on.

    * ``resample_robustness``: the candidate and its reference re-evaluated on a fresh
      cross-validation partition. Applies to every claim judged by cross-validation, except on
      time-ordered data, where random partitions would break the temporal split.
    * ``seed_robustness``: the candidate refitted with another training seed on the same folds.
      Only for models whose fit depends on the seed; for a deterministic model it cannot fail.
    * ``reimplementation`` (recommended, not run by software): another agent rebuilds a code-mode
      candidate from its description, which checks the code and not only the numbers.

    Exact reruns (same spec, seed and folds) are reproducibility checks and never count here, and
    the sealed holdout is external validation of the final candidate only.
    """
    h = lab._hypothesis(hypothesis_id)
    v = h.get("verdict") or {}
    out: dict[str, Any] = {
        "hypothesis_id": hypothesis_id,
        "checks": [],
        "not_available": [],
        "recommended": [],
    }
    if "candidate_run" not in v:
        out["note"] = "not concluded"
        return out
    cand = lab._run(v["candidate_run"])
    ds = lab._dataset(lab._study(h["study_id"])["dataset_id"])
    if not ds.get("time_column"):
        out["checks"].append("resample_robustness")
    else:
        out["not_available"].append(
            {
                "check": "resample_robustness",
                "reason": "Time-ordered data: a random partition would let models train on the future.",
            }
        )
    if seed_dependent(cand["spec"]):
        out["checks"].append("seed_robustness")
    else:
        out["not_available"].append(
            {
                "check": "seed_robustness",
                "reason": "The candidate model is deterministic: another training seed cannot change it.",
            }
        )
    if (cand["spec"].get("model") or {}).get("kind") == "code":
        out["recommended"].append("reimplementation")
    return out


def _check_of(run: dict[str, Any], orig: dict[str, Any]) -> str:
    if run["spec"].get("resample_seed") is not None and run["spec"].get("resample_seed") != orig["spec"].get(
        "resample_seed"
    ):
        return "resample_robustness"
    if run["spec"].get("seed") != orig["spec"].get("seed"):
        return "seed_robustness"
    return "exact_rerun"


def replication_state(lab: Any, hypothesis_id: str) -> dict[str, Any]:
    """Whether a concluded hypothesis's verdict survived the checks that could contradict it.

    Each check in :func:`replication_plan` needs one informative attempt by someone other than the
    hypothesis's author: the coordinator's, or the first by another agent. The paired test of that
    attempt against a reference on the same folds must give the same verdict; a different verdict
    contradicts the hypothesis. An attempt that cannot differ (a deterministic model refitted with
    another seed) is listed as uninformative and counts for nothing. Exact reruns are reported
    separately as reproducibility. Later attempts do not replace the designated one, so re-running
    until a favourable result appears changes nothing; disagreeing later attempts are reported.
    """
    from hypotrek.lab import stats

    h = lab._hypothesis(hypothesis_id)
    v = h.get("verdict") or {}
    if h["status"] not in ("supported", "refuted", "inconclusive") or "candidate_run" not in v:
        return {
            "hypothesis_id": hypothesis_id,
            "status": "not_concluded",
            "replicated": False,
            "attempts": [],
            "reproducibility": [],
            "note": "not concluded",
        }
    plan = replication_plan(lab, hypothesis_id)
    cand = lab._run(v["candidate_run"])
    ref = lab._run(v["reference_run"])
    author = h["actor"]
    ref_reruns = lab.ledger.query(
        "SELECT * FROM runs WHERE replicate_of = ? AND status = 'succeeded' ORDER BY created", (ref["id"],)
    )
    rows = list(
        lab.ledger.query(
            "SELECT * FROM runs WHERE replicate_of = ? AND status = 'succeeded' ORDER BY created",
            (cand["id"],),
        )
    )
    # Reimplementations: runs registered against the hypothesis as replications, with their own spec.
    rows += [
        r
        for r in lab.ledger.query(
            "SELECT * FROM runs WHERE hypothesis_id = ? AND role = 'replication' AND replicate_of IS NULL "
            "AND status = 'succeeded' ORDER BY created",
            (hypothesis_id,),
        )
    ]
    attempts: list[dict[str, Any]] = []
    reproducibility: list[dict[str, Any]] = []
    metric = v["metric"]
    for r in rows:
        check = "reimplementation" if not r["replicate_of"] else _check_of(r, cand)
        a: dict[str, Any] = {
            "run_id": r["id"],
            "actor": r["actor"],
            "check": check,
            "evidence_class": r.get("evidence_class"),
            "independent": r["actor"] != author,
        }
        if check == "exact_rerun":
            fa = np.asarray(cand["fold_scores"][metric], dtype=float)
            fb = np.asarray(r["fold_scores"][metric], dtype=float)
            diff = float(np.nanmax(np.abs(fa - fb))) if fa.shape == fb.shape else float("inf")
            reproducibility.append({**a, "reproduced": diff <= 1e-9, "max_fold_difference": diff})
            continue
        base = ref
        if check == "resample_robustness":
            same = [x for x in ref_reruns if x["provenance"]["splits_hash"] == r["provenance"]["splits_hash"]]
            if not same:
                attempts.append(
                    {
                        **a,
                        "informative": False,
                        "verdict": None,
                        "note": "Pending: the reference has not been re-run on the same resampled folds.",
                    }
                )
                continue
            base = same[0]
        elif r["provenance"].get("splits_hash") != ref["provenance"].get("splits_hash"):
            attempts.append(
                {**a, "informative": False, "verdict": None, "note": "Not on the reference's folds."}
            )
            continue
        if check == "seed_robustness":
            fa = np.asarray(cand["fold_scores"][metric], dtype=float)
            fb = np.asarray(r["fold_scores"][metric], dtype=float)
            if fa.shape == fb.shape and float(np.nanmax(np.abs(fa - fb))) <= 1e-12:
                attempts.append(
                    {
                        **a,
                        "informative": False,
                        "verdict": None,
                        "note": "Identical fold scores with another seed: the model is deterministic, so "
                        "this re-run could not have contradicted the verdict.",
                    }
                )
                continue
        test = lab._paired_test(r, base, metric)
        pred = h["prediction"]
        verdict = stats.decide(pred["expect"], test["ci_low"], test["ci_high"], pred["min_effect"])
        attempts.append(
            {
                **a,
                "informative": True,
                "resampled": check == "resample_robustness",
                "reference_run": base["id"],
                "verdict": verdict,
                "agrees": verdict == h["status"],
                "ci": [round(test["ci_low"], 6), round(test["ci_high"], 6)],
            }
        )
    designated: dict[str, dict[str, Any]] = {}
    for a in attempts:
        if a["informative"] and a["independent"] and a["check"] not in designated:
            designated[a["check"]] = a
    for a in attempts:
        a["designated"] = designated.get(a["check"]) is a
    extra_disagreements = [
        a["run_id"] for a in attempts if a["informative"] and not a["designated"] and not a["agrees"]
    ]
    required = list(plan["checks"])
    not_available = list(plan["not_available"])
    if "seed_robustness" in required and "seed_robustness" not in designated:
        # The seed was varied and the scores did not move: on this data the check cannot fail.
        moot = [a for a in attempts if a["check"] == "seed_robustness" and a["independent"]]
        if moot:
            required.remove("seed_robustness")
            not_available.append(
                {
                    "check": "seed_robustness",
                    "reason": "Another training seed left every fold score unchanged on this data.",
                    "run_id": moot[0]["run_id"],
                }
            )
    missing = [c for c in required if c not in designated]
    if not required:
        status = "not_replicable"
    elif any(not designated[c]["agrees"] for c in required if c in designated):
        status = "contradicted"
    elif missing:
        status = "pending"
    else:
        status = "replicated"
    out = {
        "hypothesis_id": hypothesis_id,
        "status": status,
        "replicated": status == "replicated",
        "required_checks": required,
        "missing_checks": missing,
        "not_available": not_available,
        "recommended": plan["recommended"],
        "attempts": attempts,
        "reproducibility": reproducibility,
    }
    if extra_disagreements:
        out["additional_disagreements"] = extra_disagreements
    if status == "not_replicable":
        out["note"] = "No check that could contradict this verdict is available for this data and model."
    return out
