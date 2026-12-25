"""Filesystem layout of a lab directory."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_LAB_DIRNAME = ".hypotrek"


def resolve_lab_root(path: str | os.PathLike[str] | None = None) -> Path:
    """Lab location: explicit argument, then ``$HYPOTREK_LAB``, then ``./.hypotrek``."""
    if path:
        return Path(path).expanduser().resolve()
    env = os.environ.get("HYPOTREK_LAB")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.cwd() / DEFAULT_LAB_DIRNAME).resolve()


class LabPaths:
    def __init__(self, root: Path):
        self.root = root

    @property
    def config(self) -> Path:
        return self.root / "lab.json"

    @property
    def db(self) -> Path:
        return self.root / "ledger.sqlite"

    def dataset_dir(self, dataset_id: str) -> Path:
        return self.root / "datasets" / dataset_id

    def dev_data(self, dataset_id: str) -> Path:
        return self.dataset_dir(dataset_id) / "dev.parquet"

    def splits(self, dataset_id: str) -> Path:
        return self.dataset_dir(dataset_id) / "cv_splits.npz"

    def row_hashes(self, dataset_id: str) -> Path:
        return self.dataset_dir(dataset_id) / "row_hashes.npz"

    def model_dir(self, model_id: str) -> Path:
        return self.root / "models" / model_id

    def holdout(self, dataset_id: str) -> Path:
        return self.root / "vault" / f"{dataset_id}.holdout.enc"

    def run_dir(self, run_id: str) -> Path:
        return self.root / "runs" / run_id

    def code_file(self, code_hash: str) -> Path:
        return self.root / "code" / f"{code_hash}.py"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    def ensure(self) -> None:
        for sub in ("datasets", "vault", "runs", "code", "reports", "models"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        gitignore = self.root / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(
                "# HypoTrek lab data: datasets, holdout vault, and run artifacts stay local.\n*\n",
                encoding="utf-8",
            )
