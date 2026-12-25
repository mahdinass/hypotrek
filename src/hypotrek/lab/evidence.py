"""Evidence bundles: a study's results in a form that people outside the lab can check.

The ledger's own signatures use a secret HMAC key, so only the lab owner can verify them. An
evidence bundle is a zip file that anyone can verify with ``hypotrek evidence verify``:

* ``manifest.json`` lists every file with its SHA-256 and is signed with the lab's Ed25519 key.
  The public key and its fingerprint are in the manifest; publish the fingerprint separately
  (``hypotrek evidence key``) so readers know which lab produced the bundle.
* ``events.jsonl`` is the whole event chain. Events about the study carry their full content;
  others (and any event whose content contains a local file path) carry only their hashes, which
  is enough to check that the chain is unbroken.
* ``records/`` holds the study, its dataset's metadata (no data rows), runs, hypotheses and
  verdicts, holdout evaluations, findings, notes and exported models; ``code/`` holds code-mode
  model files; ``report.md`` is the study report.

Verification checks the signature, the file hashes and the chain, then checks the records
against the chain (every run's metrics must equal the metrics logged when the run finished) and
recomputes every hypothesis test from the fold scores. A bundle proves that the lab key holder
exported these records and that they are internally consistent. It cannot prove that the lab
software was not modified before the results were produced; see docs/scientific-integrity.md.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path
from typing import Any

from hypotrek import __version__
from hypotrek.lab.util import canonical_json, now_iso, sha256_bytes, sha256_text

FORMAT = "hypotrek-evidence/1"
_ABS_PATH = re.compile(r'"(?:[A-Za-z]:[\\/]|/(?:home|Users|tmp|var|mnt|root|opt|private)/|~[\\/])')


def fingerprint(public_key: bytes) -> str:
    return "ed25519:" + hashlib.sha256(public_key).hexdigest()[:32]


def _strip_paths(record: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    out = dict(record)
    for k in keys:
        if k in out and isinstance(out[k], str) and _ABS_PATH.search(json.dumps(out[k])):
            out[k] = "<local path removed>"
    return out


def export_bundle(lab: Any, study_id: str, out_path: str | Path) -> dict[str, Any]:
    """Write a signed evidence bundle for one study. Refuses if the ledger does not verify."""
    from hypotrek.errors import IntegrityError

    check = lab.verify()
    if not check["ok"]:
        raise IntegrityError(f"The ledger does not verify, so no evidence can be exported: {check}")
    s = lab._study(study_id)
    ds = lab._dataset(s["dataset_id"])
    q = lab.ledger.query
    tables = {
        "hypotheses": q("SELECT * FROM hypotheses WHERE study_id = ? ORDER BY created", (study_id,)),
        "runs": q("SELECT * FROM runs WHERE study_id = ? ORDER BY created", (study_id,)),
        "holdout_evals": q("SELECT * FROM holdout_evals WHERE study_id = ? ORDER BY created", (study_id,)),
        "models": q("SELECT * FROM models WHERE study_id = ? ORDER BY created", (study_id,)),
        "findings": q("SELECT * FROM findings WHERE study_id = ? ORDER BY created", (study_id,)),
        "notes": q("SELECT * FROM notes WHERE study_id = ? ORDER BY created", (study_id,)),
        "reviews": q("SELECT * FROM reviews WHERE study_id = ? ORDER BY created", (study_id,)),
        "freezes": q("SELECT * FROM freezes WHERE study_id = ? ORDER BY created", (study_id,)),
        "tasks": [
            {k: v for k, v in t.items() if k != "brief"}
            for t in q("SELECT * FROM tasks WHERE study_id = ? ORDER BY created", (study_id,))
        ],
    }
    ids = {study_id, ds["id"]} | {r["id"] for rows in tables.values() for r in rows}
    dataset = {
        k: ds.get(k)
        for k in (
            "id",
            "name",
            "target",
            "task",
            "classes",
            "id_columns",
            "group_column",
            "time_column",
            "columns",
            "n_dev",
            "n_holdout",
            "split",
            "dev_hash",
            "holdout_hash",
            "splits_hash",
            "warnings",
        )
    }
    dataset["source"] = _strip_paths({"source": ds["source"]}, ("source",))["source"]

    files: dict[str, bytes] = {}
    events = []
    with lab.ledger.read() as con:
        for row in con.execute("SELECT * FROM events ORDER BY seq"):
            e: dict[str, Any] = {"seq": row["seq"], "prev_hash": row["prev_hash"], "hash": row["hash"]}
            payload = json.loads(row["payload"])
            related = row["entity_id"] in ids or (
                isinstance(payload, dict) and payload.get("study_id") == study_id
            )
            if related and not _ABS_PATH.search(row["payload"]):
                e.update(
                    {
                        "ts": row["ts"],
                        "actor": row["actor"],
                        "kind": row["kind"],
                        "entity_id": row["entity_id"],
                        "payload": payload,
                    }
                )
            elif related:
                e.update(
                    {"kind": row["kind"], "entity_id": row["entity_id"], "redacted": "contains a local path"}
                )
            events.append(e)
    files["events.jsonl"] = "\n".join(canonical_json(e) for e in events).encode("utf-8")
    files["records/study.json"] = _json(s)
    # Identities only: names, capabilities and providers, never token hashes.
    files["records/agents.json"] = _json(
        [
            {k: a[k] for k in ("name", "capabilities", "provider", "created", "revoked")}
            for a in lab.list_agents()
        ]
    )
    files["records/dataset.json"] = _json(dataset)
    for name, rows in tables.items():
        files[f"records/{name}.json"] = _json(rows)
    for r in tables["runs"]:
        model = r["spec"]["model"]
        if model.get("kind") == "code":
            path = lab.paths.code_file(model["code_hash"])
            if path.exists():
                files[f"code/{model['code_hash']}.py"] = path.read_bytes()
    files["report.md"] = lab.report(study_id)["markdown"].encode("utf-8")

    public = lab.keys.public_key()
    manifest = {
        "format": FORMAT,
        "created": now_iso(),
        "hypotrek": __version__,
        "lab_id": lab.config["lab_id"],
        "study_id": study_id,
        "chain_head": events[-1]["hash"] if events else None,
        "public_key": base64.b64encode(public).decode("ascii"),
        "key_fingerprint": fingerprint(public),
        "files": {name: sha256_bytes(data) for name, data in sorted(files.items())},
    }
    manifest["signature"] = base64.b64encode(
        lab.keys.sign_public(canonical_json(manifest).encode("utf-8"))
    ).decode("ascii")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
        for name, data in sorted(files.items()):
            z.writestr(name, data)
    return {
        "bundle": str(out),
        "study_id": study_id,
        "key_fingerprint": manifest["key_fingerprint"],
        "chain_head": manifest["chain_head"],
        "files": len(files) + 1,
    }


def _json(obj: Any) -> bytes:
    return json.dumps(obj, indent=2, sort_keys=True, default=str).encode("utf-8")


def _close(a: float | None, b: float | None, tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return a is b
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def verify_bundle(path: str | Path, expect_fingerprint: str | None = None) -> dict[str, Any]:
    """Check a bundle without access to the lab. Returns ``ok`` and the list of problems."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from hypotrek.lab import metrics, stats

    problems: list[str] = []
    checks: dict[str, Any] = {}
    with zipfile.ZipFile(path) as z:
        contents = {n: z.read(n) for n in z.namelist()}
    if "manifest.json" not in contents:
        return {"ok": False, "problems": ["manifest.json is missing"]}
    manifest = json.loads(contents.pop("manifest.json"))
    if manifest.get("format") != FORMAT:
        problems.append(f"unknown bundle format {manifest.get('format')!r}")

    # 1. Signature and key.
    public = base64.b64decode(manifest["public_key"])
    fp = fingerprint(public)
    if fp != manifest.get("key_fingerprint"):
        problems.append("the key fingerprint does not match the public key")
    if expect_fingerprint and fp != expect_fingerprint:
        problems.append(f"signed by {fp}, not by the expected key {expect_fingerprint}")
    unsigned = {k: v for k, v in manifest.items() if k != "signature"}
    try:
        Ed25519PublicKey.from_public_bytes(public).verify(
            base64.b64decode(manifest["signature"]), canonical_json(unsigned).encode("utf-8")
        )
        checks["signature"] = "valid"
    except (InvalidSignature, ValueError):
        problems.append("the manifest signature is invalid")
        checks["signature"] = "INVALID"

    # 2. File hashes: nothing added, removed or changed.
    listed = manifest.get("files", {})
    for name in sorted(set(listed) | set(contents)):
        if name not in contents:
            problems.append(f"{name} is listed in the manifest but missing")
        elif name not in listed:
            problems.append(f"{name} is not listed in the manifest")
        elif sha256_bytes(contents[name]) != listed[name]:
            problems.append(f"{name} was modified after signing")
    checks["files"] = len(listed)

    def load(name: str) -> Any:
        return json.loads(contents[name]) if name in contents else []

    # 3. The event chain.
    events = [
        json.loads(line) for line in contents.get("events.jsonl", b"").decode("utf-8").splitlines() if line
    ]
    prev = "0" * 64
    full = {}
    for e in events:
        if e["prev_hash"] != prev:
            problems.append(f"event {e['seq']}: chain broken")
        if "payload" in e:
            body = canonical_json(
                {
                    "ts": e["ts"],
                    "actor": e["actor"],
                    "kind": e["kind"],
                    "entity_id": e["entity_id"],
                    "payload": e["payload"],
                    "prev": e["prev_hash"],
                }
            )
            if sha256_text(body) != e["hash"]:
                problems.append(f"event {e['seq']}: content does not match its hash")
            full.setdefault(e["entity_id"], []).append(e)
        prev = e["hash"]
    if events and manifest.get("chain_head") != events[-1]["hash"]:
        problems.append("the chain head in the manifest does not match the last event")
    checks["events"] = len(events)
    checks["events_with_content"] = sum("payload" in e for e in events)

    # 4. Records against the chain.
    runs = {r["id"]: r for r in load("records/runs.json")}
    for rid, r in runs.items():
        if r["status"] != "succeeded":
            continue
        logged = [e for e in full.get(rid, []) if e["kind"] == "run.succeeded"]
        if not logged:
            problems.append(f"run {rid}: no run.succeeded event in the chain")
        elif canonical_json(logged[-1]["payload"]["metrics"]) != canonical_json(r["metrics"]):
            problems.append(f"run {rid}: metrics differ from those logged when the run finished")
        for m, folds in (r.get("fold_scores") or {}).items():
            vals = [x for x in folds if x is not None and not math.isnan(x)]
            logged_mean = (r["metrics"].get(m) or {}).get("mean")
            if vals and logged_mean is not None and not _close(sum(vals) / len(vals), logged_mean, 1e-5):
                problems.append(f"run {rid}: fold scores for {m} do not average to the logged mean")
        model = r["spec"]["model"]
        if model.get("kind") == "code":
            code = contents.get(f"code/{model['code_hash']}.py")
            if code is None:
                problems.append(f"run {rid}: model code is missing")
            elif hashlib.sha256(code).hexdigest() != model["code_hash"]:
                problems.append(f"run {rid}: model code does not match its hash")
    for h in load("records/holdout_evals.json"):
        if h["status"] != "succeeded":
            continue
        logged = [e for e in full.get(h["id"], []) if e["kind"] == "holdout.succeeded"]
        if not logged or canonical_json(logged[-1]["payload"]["metrics"]) != canonical_json(h["metrics"]):
            problems.append(f"holdout evaluation {h['id']}: metrics do not match the chain")
    checks["runs"] = len(runs)

    # 5. Recompute every hypothesis test from the fold scores.
    ds = load("records/dataset.json")
    recomputed = 0
    for h in load("records/hypotheses.json"):
        v = h.get("verdict") or {}
        if "test" not in v:
            continue
        cand, ref = runs.get(v["candidate_run"]), runs.get(v["reference_run"])
        if cand is None or ref is None:
            problems.append(f"hypothesis {h['id']}: its runs are not in the bundle")
            continue
        metric = v["metric"]
        fa, fb = cand["fold_scores"].get(metric), ref["fold_scores"].get(metric)
        alpha = h["prediction"].get("alpha", 0.05)
        t = stats.corrected_paired_test(
            [x if x is not None else math.nan for x in fa],
            [x if x is not None else math.nan for x in fb],
            ds["split"]["mean_train_rows"],
            ds["split"]["mean_val_rows"],
            metrics.higher_is_better(metric),
            alpha,
        )
        for k in ("improvement_mean", "ci_low", "ci_high", "p_value"):
            if not _close(t[k], v["test"][k]):
                problems.append(
                    f"hypothesis {h['id']}: recomputed {k} {t[k]:.6g} differs from {v['test'][k]}"
                )
        statistical = stats.decide(
            h["prediction"]["expect"], t["ci_low"], t["ci_high"], h["prediction"]["min_effect"]
        )
        if statistical != v["statistical_verdict"]:
            problems.append(
                f"hypothesis {h['id']}: the test gives '{statistical}', not '{v['statistical_verdict']}'"
            )
        if v["verdict"] != statistical and not (v.get("overridden") and v.get("override_reason")):
            problems.append(
                f"hypothesis {h['id']}: verdict differs from the test without a recorded override"
            )
        recomputed += 1
    checks["hypothesis_tests_recomputed"] = recomputed
    return {
        "ok": not problems,
        "study_id": manifest.get("study_id"),
        "key_fingerprint": fp,
        "created": manifest.get("created"),
        "checks": checks,
        "problems": problems,
    }


def read_report(path: str | Path) -> str:
    with zipfile.ZipFile(path) as z:
        return z.read("report.md").decode("utf-8")


__all__ = ["export_bundle", "fingerprint", "read_report", "verify_bundle"]
