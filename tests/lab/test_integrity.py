"""Tamper evidence, sealed holdout, sandbox environment, and dataset guards."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from hypotrek.errors import HypoTrekError
from hypotrek.lab import Lab
from hypotrek.lab.security import LabKeys, sandbox_env


def test_keys_live_outside_the_lab(lab: Lab) -> None:
    key = LabKeys.key_path(lab.config["lab_id"])
    assert key.exists()
    assert lab.root not in key.parents


def test_sign_and_encrypt_roundtrip() -> None:
    keys = LabKeys(b"k" * 32)
    sig = keys.sign("hello")
    assert keys.verify("hello", sig)
    assert not keys.verify("hellO", sig)
    token = keys.encrypt(b"secret rows")
    assert b"secret rows" not in token
    assert keys.decrypt(token) == b"secret rows"


def test_sandbox_env_drops_secrets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "y")
    env = sandbox_env(tmp_path, threads=2, seed=3)
    assert not any("KEY" in k for k in env)
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["PYTHONHASHSEED"] == "3"


def test_holdout_is_encrypted_and_not_profiled(lab: Lab) -> None:
    reg = lab.register_dataset("churn", "synthetic:churn")
    ds_id = reg["dataset_id"]
    blob = lab.paths.holdout(ds_id).read_bytes()
    assert b"PAR1" not in blob[:16]  # not a readable parquet file
    hold = lab.load_holdout(ds_id)
    dev = lab.load_dev(ds_id)
    assert len(hold) == reg["rows"]["sealed_holdout"]
    assert set(hold["customer_id"]).isdisjoint(set(dev["customer_id"]))
    prof = lab.dataset_profile(ds_id)
    assert prof["n_rows"] == len(dev)


def test_leakage_and_identifier_detection(lab: Lab) -> None:
    reg = lab.register_dataset("churn", "synthetic:churn")
    leak = [w for w in reg["warnings"] if w["type"] == "possible_target_leakage"]
    assert [w["column"] for w in leak] == ["retention_offer_accepted"]
    ids = [w for w in reg["warnings"] if w["type"] == "identifier_columns"]
    assert ids and "customer_id" in ids[0]["detail"]


def test_ledger_detects_tampering(lab: Lab) -> None:
    reg = lab.register_dataset("iris", "sklearn:iris")
    lab.create_study("s", "objective", reg["dataset_id"])
    assert lab.verify()["ok"]
    con = sqlite3.connect(lab.paths.db)
    con.execute(
        "UPDATE events SET payload = replace(payload, 'objective', 'other') WHERE kind = 'study.created'"
    )
    con.commit()
    con.close()
    result = lab.verify()
    assert not result["ok"]
    assert any("does not match its hash" in p for p in result["problems"])


def test_ledger_detects_deleted_history(lab: Lab) -> None:
    reg = lab.register_dataset("iris", "sklearn:iris")
    lab.create_study("s1", "o", reg["dataset_id"])
    lab.create_study("s2", "o", reg["dataset_id"])
    con = sqlite3.connect(lab.paths.db)
    con.execute("DELETE FROM events WHERE seq = 2")
    con.commit()
    con.close()
    assert any("chain broken" in p for p in lab.verify()["problems"])


def test_dev_data_change_detected(lab: Lab) -> None:
    reg = lab.register_dataset("iris", "sklearn:iris")
    path = lab.paths.dev_data(reg["dataset_id"])
    df = pd.read_parquet(path)
    df.loc[0, "sepal length (cm)"] = 99.0
    df.to_parquet(path, index=False)
    assert any("development data changed" in p for p in lab.verify()["problems"])


def test_split_strategies(lab: Lab, tmp_path: Path) -> None:
    import numpy as np

    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame(
        {
            "patient": np.repeat(np.arange(60), 5),
            "day": np.tile(np.arange(5), 60) + np.repeat(np.arange(60), 5) * 5,
            "x": rng.normal(size=n),
        }
    )
    df["y"] = df["x"] * 2 + rng.normal(size=n)
    path = tmp_path / "grouped.csv"
    df.to_csv(path, index=False)
    g = lab.register_dataset("grouped", str(path), target="y", group_column="patient", folds=3)
    dev, hold = lab.load_dev(g["dataset_id"]), lab.load_holdout(g["dataset_id"])
    assert set(dev["patient"]).isdisjoint(set(hold["patient"]))
    assert g["split"]["holdout"].startswith("grouped")

    t = lab.register_dataset("timed", str(path), target="y", time_column="day", folds=3)
    dev, hold = lab.load_dev(t["dataset_id"]), lab.load_holdout(t["dataset_id"])
    assert dev["day"].max() <= hold["day"].min()


def test_dataset_names_are_immutable(lab: Lab) -> None:
    lab.register_dataset("iris", "sklearn:iris")
    with pytest.raises(HypoTrekError, match="already exists"):
        lab.register_dataset("iris", "sklearn:iris")


def test_file_source_requires_target(lab: Lab, tmp_path: Path) -> None:
    p = tmp_path / "d.csv"
    pd.DataFrame({"a": range(100), "b": [0, 1] * 50}).to_csv(p, index=False)
    with pytest.raises(HypoTrekError, match="target"):
        lab.register_dataset("d", str(p))
