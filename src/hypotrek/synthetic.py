"""Synthetic benchmark datasets with known ground truth.

They exist so that the research loop can be tested end to end without
downloads, and so that an agent's conclusions can be checked against the
mechanism that generated the data. The descriptions returned to the lab do not
reveal the mechanism, so agents work blind. Each generator is deterministic for a seed.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def churn(n: int = 5000, seed: int = 7) -> tuple[pd.DataFrame, str, str]:
    """Customer churn with a planted leak, an interaction, and a non-linear effect.

    Ground truth:
    * ``support_calls`` matters mostly for month-to-month contracts (interaction).
    * churn risk is U-shaped in ``tenure_months``: high for new customers,
      lower in the middle, slightly higher again for very long tenure.
    * ``retention_offer_accepted`` is recorded *after* the churn decision and
      is a target leak; a careful researcher should exclude it.
    * ``customer_id`` is an identifier with no signal.
    * ``total_charges`` is almost collinear with tenure x monthly charges.
    """
    rng = np.random.default_rng(seed)
    contract = rng.choice(["month-to-month", "one-year", "two-year"], size=n, p=[0.55, 0.25, 0.20])
    tenure = np.clip(rng.gamma(2.0, 14.0, size=n), 1, 72).round()
    monthly = np.clip(rng.normal(70, 25, size=n), 18, 140).round(2)
    support_calls = rng.poisson(1.6, size=n)
    region = rng.choice(["north", "south", "east", "west"], size=n)
    age = np.clip(rng.normal(45, 14, size=n), 18, 90).round()
    paperless = rng.random(n) < 0.6
    total = (tenure * monthly * rng.normal(1.0, 0.03, size=n)).round(2)

    m2m = contract == "month-to-month"
    logit = (
        -1.6
        + 1.2 * m2m
        - 0.6 * (contract == "two-year")
        + 0.9 * support_calls * m2m
        + 0.05 * support_calls * (~m2m)
        + 2.0 * np.exp(-tenure / 6.0)
        + 0.25 * (tenure > 60)
        + 0.012 * (monthly - 70)
        + 0.15 * paperless
        + 0.10 * (region == "south")
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    churned = rng.random(n) < p

    # Post-outcome leak: offers are mostly logged for churners during exit calls.
    leak = np.where(churned, rng.random(n) < 0.93, rng.random(n) < 0.04)

    df = pd.DataFrame(
        {
            "customer_id": [f"C{100000 + i}" for i in range(n)],
            "tenure_months": tenure.astype(int),
            "monthly_charges": monthly,
            "total_charges": total,
            "contract": contract,
            "support_calls": support_calls.astype(int),
            "region": region,
            "age": age.astype(int),
            "paperless_billing": paperless,
            "retention_offer_accepted": leak,
            "churned": churned.astype(int),
        }
    )
    # Realistic missingness.
    miss = rng.random(n) < 0.04
    df.loc[miss, "monthly_charges"] = np.nan
    return (
        df,
        "churned",
        "Synthetic telecom customer churn (binary target 'churned'). The generating mechanism is "
        "documented in hypotrek/synthetic.py and deliberately not shown here, so that conclusions "
        "can be checked against it.",
    )


def friedman(n: int = 2000, seed: int = 11) -> tuple[pd.DataFrame, str, str]:
    """Friedman #1 regression with 5 informative and 5 pure-noise features.

    y = 10 sin(pi x0 x1) + 20 (x2 - 0.5)^2 + 10 x3 + 5 x4 + noise
    """
    rng = np.random.default_rng(seed)
    x = rng.random((n, 10))
    y = 10 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - 0.5) ** 2 + 10 * x[:, 3] + 5 * x[:, 4]
    y = y + rng.normal(0, 1.0, size=n)
    df = pd.DataFrame(x, columns=[f"x{i}" for i in range(10)])
    df["y"] = y
    return (
        df,
        "y",
        "Synthetic regression with ten uniform features x0..x9 and target y. The generating "
        "function is documented in hypotrek/synthetic.py and deliberately not shown here, so that "
        "conclusions can be checked against it.",
    )


GENERATORS: dict[str, Callable[..., tuple[pd.DataFrame, str, str]]] = {
    "churn": churn,
    "friedman": friedman,
}
