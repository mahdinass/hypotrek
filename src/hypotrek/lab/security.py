"""Lab keys, ledger signatures, the encrypted holdout vault, and sandbox environments.

Each lab has a random 256-bit secret stored *outside* the lab directory, in
``$HYPOTREK_HOME/keys/<lab_id>.key`` (default ``~/.hypotrek``). Two keys are
derived from it:

* an HMAC key that signs every ledger event and every result record, so edits
  to the SQLite file made outside HypoTrek are detected by ``ledger_verify``;
* a Fernet key that encrypts the sealed holdout split at rest, so the holdout
  cannot be read by casually opening files in the lab directory;
* an Ed25519 key pair that signs exported evidence bundles, so anyone with the
  public key can check a bundle without the lab's secret.

This is tamper-evidence and accident-prevention, not a defense against a
determined local adversary who can read your home directory. See
``docs/scientific-integrity.md`` for the full threat model.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import sys
from pathlib import Path

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from hypotrek.errors import HypoTrekError


def hypotrek_home() -> Path:
    env = os.environ.get("HYPOTREK_HOME")
    return Path(env).expanduser() if env else Path.home() / ".hypotrek"


class LabKeys:
    """Key material for one lab."""

    def __init__(self, secret: bytes):
        if len(secret) != 32:
            raise HypoTrekError("Invalid lab key length")
        self._hmac_key = hashlib.sha256(b"hypotrek-hmac-v1" + secret).digest()
        fernet_key = hashlib.sha256(b"hypotrek-vault-v1" + secret).digest()
        self._fernet = Fernet(base64.urlsafe_b64encode(fernet_key))
        self._signing = Ed25519PrivateKey.from_private_bytes(
            hashlib.sha256(b"hypotrek-ed25519-v1" + secret).digest()
        )

    @staticmethod
    def key_path(lab_id: str) -> Path:
        return hypotrek_home() / "keys" / f"{lab_id}.key"

    @classmethod
    def create(cls, lab_id: str) -> LabKeys:
        path = cls.key_path(lab_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            return cls.load(lab_id)
        secret = secrets.token_bytes(32)
        path.write_text(base64.b64encode(secret).decode("ascii"), encoding="ascii")
        if sys.platform != "win32":
            os.chmod(path, 0o600)
        return cls(secret)

    @classmethod
    def load(cls, lab_id: str) -> LabKeys:
        path = cls.key_path(lab_id)
        if not path.exists():
            raise HypoTrekError(
                f"Lab key not found at {path}. The lab was created on another machine or "
                "HYPOTREK_HOME changed. Copy the key file there to open this lab."
            )
        return cls(base64.b64decode(path.read_text(encoding="ascii").strip()))

    def sign(self, message: str) -> str:
        return hmac.new(self._hmac_key, message.encode("utf-8"), hashlib.sha256).hexdigest()

    def verify(self, message: str, signature: str) -> bool:
        return hmac.compare_digest(self.sign(message), signature or "")

    def public_key(self) -> bytes:
        """The lab's Ed25519 public key (32 raw bytes)."""
        return self._signing.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)

    def sign_public(self, data: bytes) -> bytes:
        """Ed25519 signature that anyone with :meth:`public_key` can verify."""
        return self._signing.sign(data)

    def encrypt(self, data: bytes) -> bytes:
        return self._fernet.encrypt(data)

    def decrypt(self, token: bytes) -> bytes:
        return self._fernet.decrypt(token)


# Environment variables passed through to untrusted experiment code. Everything
# else (API keys, cloud credentials, tokens) is dropped.
_PASSTHROUGH_ENV = {
    "PATH",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "CUDA_VISIBLE_DEVICES",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
}


def sandbox_env(home: Path, threads: int, seed: int) -> dict[str, str]:
    """Minimal environment for experiment subprocesses."""
    env = {k: v for k, v in os.environ.items() if k.upper() in _PASSTHROUGH_ENV}
    threads_s = str(max(1, threads))
    env.update(
        {
            "HOME": str(home),
            "USERPROFILE": str(home),
            "PYTHONHASHSEED": str(seed),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": threads_s,
            "OPENBLAS_NUM_THREADS": threads_s,
            "MKL_NUM_THREADS": threads_s,
            "LOKY_MAX_CPU_COUNT": threads_s,
            "HYPOTREK_SANDBOX": "1",
        }
    )
    return env
