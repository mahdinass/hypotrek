"""PyTorch models with a scikit-learn interface.

These estimators let HypoTrek treat a neural network like any other model: the sandbox fits a
fresh copy on each training fold, so validation rows never influence training, early stopping
included (it uses a split of the training fold only). Install with ``pip install hypotrek[torch]``.

* ``TorchMLPClassifier`` / ``TorchMLPRegressor``: a feed-forward network for tabular data, in the
  model catalog as ``torch_mlp``.
* ``TorchClassifier`` / ``TorchRegressor``: wrap any network. ``module`` is a function
  ``module(n_inputs, n_outputs) -> torch.nn.Module``; in code mode define it at the top level of
  your file (not as a lambda) so that the fitted model can be exported.

``device="auto"`` uses a CUDA GPU when one is visible, then Apple's MPS, otherwise the CPU. Fits on
the CPU are deterministic for a given ``random_state``; GPU kernels may not be.
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.preprocessing import LabelEncoder


def _torch() -> Any:
    try:
        import torch
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError("PyTorch models need the optional extra: pip install 'hypotrek[torch]'") from e
    return torch


def resolve_device(device: str = "auto") -> str:
    torch = _torch()
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def device_available(device: str) -> bool:
    torch = _torch()
    kind = device.split(":")[0]
    if kind == "cuda":
        return torch.cuda.is_available()
    if kind == "mps":
        mps = getattr(torch.backends, "mps", None)
        return mps is not None and mps.is_available()
    return True


@functools.lru_cache(maxsize=1)
def device_report() -> dict[str, Any]:
    """What compute PyTorch can see; ``{"torch": None}`` if PyTorch is not installed."""
    try:
        import torch
    except ImportError:
        return {"torch": None}
    out: dict[str, Any] = {"torch": torch.__version__, "cuda": torch.cuda.is_available(), "gpus": []}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            out["gpus"].append({"index": i, "name": p.name, "memory_gb": round(p.total_memory / 1e9, 1)})
    mps = getattr(torch.backends, "mps", None)
    out["mps"] = bool(mps is not None and mps.is_available())
    out["default_device"] = resolve_device("auto")
    return out


def mlp_module(
    n_inputs: int, n_outputs: int, hidden_sizes: tuple[int, ...] = (128, 64), dropout: float = 0.1
) -> Any:
    nn = _torch().nn
    layers: list[Any] = []
    prev = n_inputs
    for h in hidden_sizes:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, n_outputs))
    return nn.Sequential(*layers)


class _TorchBase(BaseEstimator):
    _classifier = False

    def _build(self, n_inputs: int, n_outputs: int) -> Any:
        raise NotImplementedError

    def _as_array(self, X: Any) -> np.ndarray:
        X = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError("Expected a 2-D array of features")
        if not np.isfinite(X).all():
            raise ValueError("Neural networks need finite inputs: impute missing values first")
        return X

    def fit(self, X: Any, y: Any) -> _TorchBase:
        torch = _torch()
        Xa = self._as_array(X)
        y = np.asarray(y)
        seed = 0 if self.random_state is None else int(self.random_state)
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        if self._classifier:
            self.label_encoder_ = LabelEncoder().fit(y)
            self.classes_ = self.label_encoder_.classes_
            ya = self.label_encoder_.transform(y).astype(np.int64)
            n_out = len(self.classes_)
            if n_out < 2:
                raise ValueError("Need at least two classes")
            loss_fn = torch.nn.CrossEntropyLoss()
        else:
            ya = y.astype(np.float32)
            self.y_mean_, self.y_std_ = float(ya.mean()), float(ya.std() or 1.0)
            ya = (ya - self.y_mean_) / self.y_std_
            n_out = 1
            loss_fn = torch.nn.MSELoss()
        self.n_features_in_ = Xa.shape[1]
        self.device_ = resolve_device(self.device)

        # Early stopping uses a split of the training rows only.
        idx = rng.permutation(len(Xa))
        n_val = int(len(Xa) * self.validation_fraction) if self.validation_fraction else 0
        val_idx, tr_idx = idx[:n_val], idx[n_val:]

        def tensors(rows: np.ndarray) -> tuple[Any, Any]:
            return (
                torch.from_numpy(Xa[rows]).to(self.device_),
                torch.from_numpy(ya[rows]).to(self.device_),
            )

        Xt, yt = tensors(tr_idx)
        Xv, yv = tensors(val_idx) if n_val else (None, None)
        net = self._build(Xa.shape[1], n_out).to(self.device_)
        opt = torch.optim.AdamW(net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        best, best_state, stale = np.inf, None, 0
        self.n_epochs_ = 0
        for epoch in range(int(self.max_epochs)):
            net.train()
            order = torch.randperm(len(Xt), generator=gen).to(self.device_)
            for start in range(0, len(Xt), int(self.batch_size)):
                b = order[start : start + int(self.batch_size)]
                opt.zero_grad()
                out = net(Xt[b])
                loss = loss_fn(out if self._classifier else out.squeeze(-1), yt[b])
                loss.backward()
                opt.step()
            self.n_epochs_ = epoch + 1
            if Xv is None:
                continue
            net.eval()
            with torch.no_grad():
                out = net(Xv)
                v = float(loss_fn(out if self._classifier else out.squeeze(-1), yv))
            if v < best - 1e-6:
                best, best_state, stale = v, copy.deepcopy(net.state_dict()), 0
            else:
                stale += 1
                if stale >= int(self.patience):
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        self.best_validation_loss_ = None if best_state is None else best
        net.eval()
        self.module_ = net.to("cpu")
        return self

    def _forward(self, X: Any) -> np.ndarray:
        torch = _torch()
        Xa = self._as_array(X)
        net = self.module_.to(self.device_)
        dev = next(net.parameters()).device
        outs = []
        with torch.no_grad():
            for start in range(0, len(Xa), 8192):
                outs.append(net(torch.from_numpy(Xa[start : start + 8192]).to(dev)).cpu().numpy())
        self.module_ = net.to("cpu")
        return np.concatenate(outs) if outs else np.zeros((0, 1), dtype=np.float32)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if "module_" in state:
            state["module_"] = state["module_"].to("cpu")
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        # A model fitted on a GPU must still load and predict on a machine without one, even if
        # the GPU was asked for by name: use the best device here when the saved one is missing.
        if "device_" in state:
            try:
                if state.get("device") == "auto" or not device_available(str(state["device_"])):
                    self.device_ = resolve_device("auto")
            except ImportError:
                self.device_ = "cpu"


class _ClassifierPredict(ClassifierMixin):
    def predict_proba(self, X: Any) -> np.ndarray:
        torch = _torch()
        logits = torch.from_numpy(self._forward(X))
        return torch.softmax(logits, dim=1).numpy().astype(np.float64)

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class _RegressorPredict(RegressorMixin):
    def predict(self, X: Any) -> np.ndarray:
        return self._forward(X)[:, 0].astype(np.float64) * self.y_std_ + self.y_mean_


_COMMON_DOC = """
    learning_rate, weight_decay: AdamW settings.
    batch_size, max_epochs: training loop.
    validation_fraction, patience: early stopping on a split of the training rows (0 disables it).
    device: "auto", "cpu", "cuda", "cuda:1", "mps".
    random_state: seed for weights, batching and the early-stopping split.
"""


class TorchMLPClassifier(_ClassifierPredict, _TorchBase):
    __doc__ = "Feed-forward network classifier.\n    hidden_sizes, dropout: architecture." + _COMMON_DOC
    _classifier = True

    def __init__(
        self,
        hidden_sizes: tuple[int, ...] | list[int] = (128, 64),
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        max_epochs: int = 200,
        validation_fraction: float = 0.1,
        patience: int = 10,
        device: str = "auto",
        random_state: int | None = None,
    ) -> None:
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.device = device
        self.random_state = random_state

    def _build(self, n_inputs: int, n_outputs: int) -> Any:
        return mlp_module(n_inputs, n_outputs, tuple(self.hidden_sizes), self.dropout)


class TorchMLPRegressor(_RegressorPredict, _TorchBase):
    __doc__ = (
        "Feed-forward network regressor (targets are standardised internally).\n    hidden_sizes, dropout: architecture."
        + _COMMON_DOC
    )

    def __init__(
        self,
        hidden_sizes: tuple[int, ...] | list[int] = (128, 64),
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        max_epochs: int = 200,
        validation_fraction: float = 0.1,
        patience: int = 10,
        device: str = "auto",
        random_state: int | None = None,
    ) -> None:
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.device = device
        self.random_state = random_state

    def _build(self, n_inputs: int, n_outputs: int) -> Any:
        return mlp_module(n_inputs, n_outputs, tuple(self.hidden_sizes), self.dropout)


class TorchClassifier(_ClassifierPredict, _TorchBase):
    __doc__ = (
        "Classifier around any network: module(n_inputs, n_classes) -> nn.Module returning logits."
        + _COMMON_DOC
    )
    _classifier = True

    def __init__(
        self,
        module: Callable[[int, int], Any] | None = None,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        max_epochs: int = 200,
        validation_fraction: float = 0.1,
        patience: int = 10,
        device: str = "auto",
        random_state: int | None = None,
    ) -> None:
        self.module = module
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.device = device
        self.random_state = random_state

    def _build(self, n_inputs: int, n_outputs: int) -> Any:
        if self.module is None:
            raise ValueError("TorchClassifier needs module=function(n_inputs, n_outputs) -> nn.Module")
        return self.module(n_inputs, n_outputs)


class TorchRegressor(_RegressorPredict, _TorchBase):
    __doc__ = "Regressor around any network: module(n_inputs, 1) -> nn.Module." + _COMMON_DOC

    def __init__(
        self,
        module: Callable[[int, int], Any] | None = None,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        max_epochs: int = 200,
        validation_fraction: float = 0.1,
        patience: int = 10,
        device: str = "auto",
        random_state: int | None = None,
    ) -> None:
        self.module = module
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.device = device
        self.random_state = random_state

    def _build(self, n_inputs: int, n_outputs: int) -> Any:
        if self.module is None:
            raise ValueError("TorchRegressor needs module=function(n_inputs, n_outputs) -> nn.Module")
        return self.module(n_inputs, n_outputs)
