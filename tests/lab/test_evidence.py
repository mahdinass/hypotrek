"""Signed evidence bundles: export, independent verification, and tamper detection."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from conftest import succeeded, wait_done

from hypotrek.cli import main as cli_main
from hypotrek.lab import Lab
from hypotrek.lab.evidence import export_bundle, fingerprint, verify_bundle


def _rewrite(src: Path, dst: Path, edit) -> None:
    with zipfile.ZipFile(src) as z:
        files = {n: z.read(n) for n in z.namelist()}
    edit(files)
    with zipfile.ZipFile(dst, "w") as z:
        for n, data in files.items():
            z.writestr(n, data)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    from conftest import make_lab

    root = tmp_path_factory.mktemp("ev")
    lab = make_lab(root / "lab")
    reg = lab.register_dataset("bc", "sklearn:breast_cancer", folds=3, repeats=1)
    sid = lab.create_study("bc", "Classify tumours", reg["dataset_id"])["study_id"]
    base = lab.run_experiment(sid, "dummy", model="dummy", role="baseline")["run_id"]
    hyp = lab.propose_hypothesis(
        sid,
        "Logistic regression beats the prior-only baseline",
        "Features separate the classes",
        min_effect=0.05,
    )["hypothesis_id"]
    cand = lab.run_experiment(sid, "linear", model="linear", hypothesis_id=hyp)["run_id"]
    for r in (base, cand):
        assert wait_done(lab, r)["status"] == "succeeded"
    lab.conclude_hypothesis(hyp, cand, base, reasoning="paired test over identical folds")
    he = lab.holdout_evaluate(cand, justification="Supported over the baseline; confirm it once")
    succeeded(lab, he["holdout_eval_id"])
    out = export_bundle(lab, sid, root / "bundle.zip")
    assert out["key_fingerprint"] == fingerprint(lab.keys.public_key())
    return root / "bundle.zip", out["key_fingerprint"]


@pytest.mark.slow
def test_valid_bundle_verifies(bundle: tuple[Path, str]) -> None:
    path, fp = bundle
    res = verify_bundle(path, fp)
    assert res["ok"], res["problems"]
    assert res["checks"]["hypothesis_tests_recomputed"] == 1
    assert res["checks"]["signature"] == "valid"
    with zipfile.ZipFile(path) as z:
        text = "\n".join(z.read(n).decode("utf-8", "replace") for n in z.namelist())
    assert str(Path.home()) not in text  # no local paths leak into the bundle
    assert cli_main(["evidence", "verify", str(path), "--key", fp]) == 0


@pytest.mark.slow
def test_tampering_is_detected(bundle: tuple[Path, str], tmp_path: Path) -> None:
    path, _ = bundle

    def better_metric(files: dict) -> None:
        runs = json.loads(files["records/runs.json"])
        for r in runs:
            for m in r["metrics"].values():
                m["mean"] = min(1.0, m["mean"] + 0.05)
        files["records/runs.json"] = json.dumps(runs).encode()

    _rewrite(path, tmp_path / "a.zip", better_metric)
    res = verify_bundle(tmp_path / "a.zip")
    assert not res["ok"] and any("modified after signing" in p for p in res["problems"])

    def drop_event(files: dict) -> None:
        lines = files["events.jsonl"].decode().splitlines()
        files["events.jsonl"] = "\n".join(lines[:3] + lines[4:]).encode()

    _rewrite(path, tmp_path / "b.zip", drop_event)
    assert not verify_bundle(tmp_path / "b.zip")["ok"]
    assert not verify_bundle(path, "ed25519:" + "0" * 32)["ok"]


@pytest.mark.slow
def test_resigned_forgery_still_fails_consistency_checks(bundle: tuple[Path, str], tmp_path: Path) -> None:
    """Someone with a key of their own can re-sign edited records, but the records then disagree with
    the event chain and with the recomputed test, and the fingerprint is not the lab's."""
    import base64

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    from hypotrek.lab.util import canonical_json, sha256_bytes

    path, fp = bundle
    key = Ed25519PrivateKey.generate()

    def forge(files: dict) -> None:
        runs = json.loads(files["records/runs.json"])
        runs[1]["metrics"]["roc_auc"]["mean"] = 0.999
        files["records/runs.json"] = json.dumps(runs).encode()
        manifest = json.loads(files["manifest.json"])
        manifest.pop("signature")
        manifest["files"]["records/runs.json"] = sha256_bytes(files["records/runs.json"])
        pub = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        manifest["public_key"] = base64.b64encode(pub).decode()
        manifest["key_fingerprint"] = fingerprint(pub)
        manifest["signature"] = base64.b64encode(key.sign(canonical_json(manifest).encode())).decode()
        files["manifest.json"] = json.dumps(manifest).encode()

    _rewrite(path, tmp_path / "f.zip", forge)
    res = verify_bundle(tmp_path / "f.zip", fp)
    assert not res["ok"]
    assert any("not by the expected key" in p for p in res["problems"])
    assert any("metrics differ" in p for p in res["problems"])
    assert isinstance(Lab, type)
