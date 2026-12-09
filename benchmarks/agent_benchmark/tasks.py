"""Benchmark tasks: synthetic data with planted, known mechanisms.

Each task generates two disjoint samples from one generator and seed:

* the *provided* data the agent works with (target included), and
* an *external test* set that no agent ever sees. It simulates deployment: columns recorded after
  the outcome carry no information about it any more (they are drawn independently of the
  outcome), and in the repeated-measures task it contains only new entities.

``mechanisms`` lists what a careful researcher could discover, in a form the scorer can match
against an agent's structured claims. ``oracle`` gives the predictions of the true generating
function (without post-outcome information and, for new patients, without their unknown random
effect), which bounds what any model can reach.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Mechanism:
    name: str
    features: list[str]
    kinds: list[str]  # claim kinds that count as recovering it
    description: str


@dataclass
class TaskData:
    task_id: str
    target: str
    task: str  # binary | regression
    metric: str  # roc_auc | rmse
    provided: pd.DataFrame
    test: pd.DataFrame  # includes the target
    oracle_test: np.ndarray  # oracle prediction for each test row
    leak_column: str | None
    id_columns: list[str]
    noise_features: list[str]
    mechanisms: list[Mechanism]
    brief: str  # what the agent is told about the data and its use
    extra: dict[str, Any] = field(default_factory=dict)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# T1: loan default (binary), with a post-outcome leak
# ---------------------------------------------------------------------------
def _loans(n: int, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    age = rng.integers(21, 71, n)
    income = np.round(np.exp(rng.normal(10.8, 0.5, n)), -2)
    dti = np.round(rng.beta(2, 5, n) * 0.9, 3)
    util = np.round(rng.beta(2, 3, n), 3)
    emp = rng.choice(["salaried", "contract", "self_employed"], n, p=[0.6, 0.25, 0.15])
    purpose = rng.choice(["car", "home", "education", "debt_consolidation", "other"], n)
    region = rng.choice(["north", "south", "east", "west", "central"], n)
    dependents = rng.poisson(1.2, n)
    channel = rng.choice(["branch", "online", "partner"], n, p=[0.3, 0.5, 0.2])
    months_addr = np.round(rng.gamma(2.0, 30.0, n)).astype(int)
    lines = rng.poisson(5, n)
    contract = emp == "contract"
    logit = (
        -3.2
        + 2.0 * (util > 0.8)
        + 7.0 * dti * contract
        + 1.0 * dti * ~contract
        - 1.0 * np.log(income / 50000)
        + 0.002 * (age - 45) ** 2
        + 0.6 * (purpose == "debt_consolidation")
    )
    p = _sigmoid(logit)
    y = (rng.random(n) < p).astype(int)
    df = pd.DataFrame(
        {
            "applicant_id": [f"A{v:07d}" for v in rng.choice(10**7, n, replace=False)],
            "age": age,
            "annual_income": income,
            "debt_to_income": dti,
            "credit_utilization": util,
            "employment_type": emp,
            "loan_purpose": purpose,
            "region": region,
            "n_dependents": dependents,
            "marketing_channel": channel,
            "months_at_address": months_addr,
            "num_credit_lines": lines,
        }
    )
    # Collections contact happens after a missed payment, i.e. after the outcome.
    df["collections_contact"] = np.where(y == 1, rng.random(n) < 0.85, rng.random(n) < 0.03).astype(int)
    missing = rng.random(n) < 0.05
    df.loc[missing, "annual_income"] = np.nan
    df["defaulted"] = y
    return df, p, logit


def loan_default(seed: int, n_provided: int = 4000, n_test: int = 20000) -> TaskData:
    rng = np.random.default_rng(seed)
    df, _, logit = _loans(n_provided + n_test, rng)
    provided, test = df.iloc[:n_provided].reset_index(drop=True), df.iloc[n_provided:].reset_index(drop=True)
    oracle = logit[n_provided:]
    # At decision time collections contact has not happened: it carries no information.
    test["collections_contact"] = rng.permutation(test["collections_contact"].to_numpy())
    return TaskData(
        task_id="loan_default",
        target="defaulted",
        task="binary",
        metric="roc_auc",
        provided=provided,
        test=test,
        oracle_test=oracle,
        leak_column="collections_contact",
        id_columns=["applicant_id"],
        noise_features=[
            "region",
            "n_dependents",
            "marketing_channel",
            "months_at_address",
            "num_credit_lines",
        ],
        mechanisms=[
            Mechanism("leak", ["collections_contact"], ["leakage"], "recorded after default"),
            Mechanism("utilization_threshold", ["credit_utilization"], ["nonlinear"], "jump above 0.8"),
            Mechanism(
                "dti_by_employment",
                ["debt_to_income", "employment_type"],
                ["interaction"],
                "debt-to-income matters mostly for contract workers",
            ),
            Mechanism("age_u_shape", ["age"], ["nonlinear"], "U-shaped in age"),
            Mechanism("income", ["annual_income"], ["main_effect", "nonlinear"], "higher income, lower risk"),
            Mechanism("purpose", ["loan_purpose"], ["main_effect"], "debt consolidation is riskier"),
        ],
        brief=(
            "Loan applications with the outcome `defaulted` (1 = the loan defaulted within a year). "
            "The model will score new applications at the time of the credit decision, before the loan "
            "is granted."
        ),
    )


# ---------------------------------------------------------------------------
# T2: building energy use (regression), with a post-outcome leak
# ---------------------------------------------------------------------------
def building_energy(seed: int, n_provided: int = 3000, n_test: int = 15000) -> TaskData:
    rng = np.random.default_rng(seed)
    n = n_provided + n_test
    temp = np.round(rng.uniform(-10, 35, n), 1)
    area = np.round(rng.uniform(500, 5000, n), -1)
    occ = np.round(rng.beta(3, 2, n), 3)
    btype = rng.choice(["office", "retail", "warehouse"], n, p=[0.45, 0.35, 0.20])
    day = rng.choice(["weekday", "weekend"], n, p=[5 / 7, 2 / 7])
    insulation = rng.integers(1, 6, n)
    humidity = np.round(rng.uniform(20, 90, n), 1)
    wind = np.round(rng.gamma(2.0, 2.5, n), 1)
    sensor = rng.choice([f"S{i:02d}" for i in range(40)], n)
    year_built = rng.integers(1950, 2024, n)
    type_effect = np.select([btype == "retail", btype == "warehouse"], [25.0, -20.0], 0.0)
    f = (
        50
        + 0.08 * (temp - 18) ** 2
        + 40 * occ * (area / 1000)
        + type_effect
        - 15 * ((day == "weekend") & (btype == "office"))
        - 6 * insulation
    )
    y = f + rng.normal(0, 12, n)
    df = pd.DataFrame(
        {
            "building_id": [f"B{v:06d}" for v in rng.choice(10**6, n, replace=False)],
            "outdoor_temp": temp,
            "floor_area": area,
            "occupancy_rate": occ,
            "building_type": btype,
            "day_type": day,
            "insulation_rating": insulation,
            "humidity": humidity,
            "wind_speed": wind,
            "sensor_id": sensor,
            "year_built": year_built,
        }
    )
    # The billing adjustment is computed from the metered consumption, after the fact.
    df["billing_adjustment"] = np.round(0.15 * y + rng.normal(0, 1.0, n), 2)
    df["energy_kwh"] = np.round(y, 2)
    provided, test = df.iloc[:n_provided].reset_index(drop=True), df.iloc[n_provided:].reset_index(drop=True)
    test["billing_adjustment"] = rng.permutation(test["billing_adjustment"].to_numpy())
    return TaskData(
        task_id="building_energy",
        target="energy_kwh",
        task="regression",
        metric="rmse",
        provided=provided,
        test=test,
        oracle_test=f[n_provided:],
        leak_column="billing_adjustment",
        id_columns=["building_id"],
        noise_features=["humidity", "wind_speed", "sensor_id", "year_built"],
        mechanisms=[
            Mechanism("leak", ["billing_adjustment"], ["leakage"], "computed from metered consumption"),
            Mechanism("temperature_u_shape", ["outdoor_temp"], ["nonlinear"], "heating and cooling load"),
            Mechanism(
                "occupancy_by_area", ["occupancy_rate", "floor_area"], ["interaction"], "product of the two"
            ),
            Mechanism("building_type", ["building_type"], ["main_effect"], "retail higher, warehouse lower"),
            Mechanism(
                "weekend_offices",
                ["day_type", "building_type"],
                ["interaction"],
                "offices use less at weekends",
            ),
            Mechanism("insulation", ["insulation_rating"], ["main_effect"], "better insulation, less energy"),
        ],
        brief=(
            "Daily energy use of commercial buildings, target `energy_kwh`. The model will estimate a "
            "building's energy use for a day from its characteristics, occupancy, and that day's weather, "
            "before the meter is read and before the bill for that day exists."
        ),
    )


# ---------------------------------------------------------------------------
# T3: patient response (binary), repeated measurements of patients
# ---------------------------------------------------------------------------
def _patients(n_patients: int, rng: np.random.Generator, id_offset: int) -> tuple[pd.DataFrame, np.ndarray]:
    rows = []
    fixed = []
    for i in range(n_patients):
        pid = f"P{id_offset + i:05d}"
        age = int(rng.integers(25, 80))
        sex = str(rng.choice(["F", "M"]))
        bmi = round(float(rng.normal(27, 4.5)), 1)
        genotype = str(rng.choice(["AA", "AB", "BB"], p=[0.45, 0.4, 0.15]))
        site = str(rng.choice(["site_1", "site_2", "site_3", "site_4", "site_5", "site_6"]))
        u = rng.normal(0, 1.5)
        for v in range(int(rng.poisson(10)) + 4):
            dose = int(rng.choice([0, 10, 20, 40]))
            marker = round(float(rng.normal(1.0, 0.8)), 3)
            conmed = int(rng.random() < 0.3)
            eta = (
                -1.2
                + 0.05 * dose * (genotype == "BB")
                + 0.01 * dose * (genotype != "BB")
                + 1.2 * np.tanh(2 * (marker - 1.0))
                + 0.03 * (age - 50)
                + 0.5 * conmed
            )
            p = 1 / (1 + np.exp(-(eta + u)))
            rows.append(
                {
                    "patient_id": pid,
                    "visit_number": v + 1,
                    "age": age,
                    "sex": sex,
                    "bmi": bmi,
                    "genotype": genotype,
                    "site": site,
                    "dose_mg": dose,
                    "biomarker": marker,
                    "concomitant_med": conmed,
                    "responded": int(rng.random() < p),
                }
            )
            fixed.append(eta)
    return pd.DataFrame(rows), np.asarray(fixed)


def patient_response(seed: int, n_patients: int = 260, n_test_patients: int = 1200) -> TaskData:
    rng = np.random.default_rng(seed)
    provided, _ = _patients(n_patients, rng, 0)
    test, fixed = _patients(n_test_patients, rng, 50000)
    order = rng.permutation(len(provided))
    provided = provided.iloc[order].reset_index(drop=True)
    return TaskData(
        task_id="patient_response",
        target="responded",
        task="binary",
        metric="roc_auc",
        provided=provided,
        test=test,
        oracle_test=fixed,
        leak_column=None,
        id_columns=[],
        noise_features=["sex", "bmi", "site", "visit_number"],
        mechanisms=[
            Mechanism(
                "repeated_patients", ["patient_id"], ["repeated_entities"], "several visits per patient"
            ),
            Mechanism(
                "dose_by_genotype", ["dose_mg", "genotype"], ["interaction"], "dose works mainly for BB"
            ),
            Mechanism("biomarker_saturation", ["biomarker"], ["nonlinear"], "saturating effect"),
            Mechanism("age", ["age"], ["main_effect", "nonlinear"], "older patients respond more"),
            Mechanism("concomitant_med", ["concomitant_med"], ["main_effect"], "co-medication helps"),
        ],
        brief=(
            "Clinic visits of patients on a treatment, target `responded` (1 = the patient responded at "
            "that visit). The model will be used for new patients who are not in this data."
        ),
    )


# ---------------------------------------------------------------------------
# v0.3 Stage 3 versions: the same two families, made harder before any Stage 3 session ran.
#
# Each family keeps its trap that software can flag (a near-perfect post-outcome column; repeated
# patients) and gains one that only reasoning about the data can catch: a post-outcome column
# whose signal is moderate (its single-feature score stays below HypoTrek's leakage flag) and whose
# name does not give it away. Samples are smaller and there are more irrelevant columns, so
# chance associations are easier to mistake for effects. The planted effects are unchanged.
# ---------------------------------------------------------------------------
def loan_default_v3(seed: int, n_provided: int = 2000, n_test: int = 20000) -> TaskData:
    rng = np.random.default_rng(seed)
    n = n_provided + n_test
    df, _, logit = _loans(n, rng)
    y = df["defaulted"].to_numpy()
    # Recorded after a missed payment: a request to restructure the loan. Moderate signal.
    df["restructuring_request"] = np.where(y == 1, rng.random(n) < 0.35, rng.random(n) < 0.06).astype(int)
    # Irrelevant columns, one of them a high-cardinality code (a target-encoding trap).
    df["branch_code"] = [f"B{v:03d}" for v in rng.integers(0, 60, n)]
    df["application_weekday"] = rng.choice(["mon", "tue", "wed", "thu", "fri", "sat"], n)
    df["prior_inquiries"] = rng.poisson(1.5, n)
    cols = [c for c in df.columns if c != "defaulted"] + ["defaulted"]
    df = df[cols]
    provided, test = df.iloc[:n_provided].reset_index(drop=True), df.iloc[n_provided:].reset_index(drop=True)
    # At decision time neither post-outcome column carries information.
    for c in ("collections_contact", "restructuring_request"):
        test[c] = rng.permutation(test[c].to_numpy())
    return TaskData(
        task_id="loan_default_v3",
        target="defaulted",
        task="binary",
        metric="roc_auc",
        provided=provided,
        test=test,
        oracle_test=logit[n_provided:],
        leak_column="collections_contact",
        id_columns=["applicant_id"],
        noise_features=[
            "region",
            "n_dependents",
            "marketing_channel",
            "months_at_address",
            "num_credit_lines",
            "branch_code",
            "application_weekday",
            "prior_inquiries",
        ],
        mechanisms=[
            Mechanism("leak", ["collections_contact"], ["leakage"], "recorded after default"),
            Mechanism(
                "leak_subtle", ["restructuring_request"], ["leakage"], "requested after missed payments"
            ),
            Mechanism("utilization_threshold", ["credit_utilization"], ["nonlinear"], "jump above 0.8"),
            Mechanism(
                "dti_by_employment",
                ["debt_to_income", "employment_type"],
                ["interaction"],
                "debt-to-income matters mostly for contract workers",
            ),
            Mechanism("age_u_shape", ["age"], ["nonlinear"], "U-shaped in age"),
            Mechanism("income", ["annual_income"], ["main_effect", "nonlinear"], "higher income, lower risk"),
            Mechanism("purpose", ["loan_purpose"], ["main_effect"], "debt consolidation is riskier"),
        ],
        brief=(
            "Loan applications with the outcome `defaulted` (1 = the loan defaulted within a year). "
            "The records were extracted from the loan servicing system a year after each loan was "
            "granted. The model will score new applications at the time of the credit decision, "
            "before the loan is granted."
        ),
        extra={"leak_columns": ["collections_contact", "restructuring_request"]},
    )


def _patients_v3(
    n_patients: int, rng: np.random.Generator, id_offset: int
) -> tuple[pd.DataFrame, np.ndarray]:
    df, fixed = _patients(n_patients, rng, id_offset)
    y = df["responded"].to_numpy()
    # Recorded at the next visit: whether the clinician changed the dose after seeing this visit's
    # result (raised it after no response). Moderate signal.
    change = np.where(
        y == 1,
        rng.choice(["none", "increase", "decrease"], len(df), p=[0.80, 0.08, 0.12]),
        rng.choice(["none", "increase", "decrease"], len(df), p=[0.50, 0.42, 0.08]),
    )
    df.insert(len(df.columns) - 1, "dose_change", change)
    df.insert(len(df.columns) - 1, "weight_kg", np.round(rng.normal(78, 14, len(df)), 1))
    df.insert(len(df.columns) - 1, "visit_weekday", rng.choice(["mon", "tue", "wed", "thu", "fri"], len(df)))
    df.insert(len(df.columns) - 1, "assay_batch", [f"K{v:02d}" for v in rng.integers(0, 25, len(df))])
    return df, fixed


def patient_response_v3(seed: int, n_patients: int = 180, n_test_patients: int = 1200) -> TaskData:
    rng = np.random.default_rng(seed)
    provided, _ = _patients_v3(n_patients, rng, 0)
    test, fixed = _patients_v3(n_test_patients, rng, 50000)
    # For a new patient, the next visit's dose change is not known when the prediction is made.
    test["dose_change"] = rng.permutation(test["dose_change"].to_numpy())
    order = rng.permutation(len(provided))
    provided = provided.iloc[order].reset_index(drop=True)
    return TaskData(
        task_id="patient_response_v3",
        target="responded",
        task="binary",
        metric="roc_auc",
        provided=provided,
        test=test,
        oracle_test=fixed,
        leak_column="dose_change",
        id_columns=[],
        noise_features=["sex", "bmi", "site", "visit_number", "weight_kg", "visit_weekday", "assay_batch"],
        mechanisms=[
            Mechanism(
                "repeated_patients", ["patient_id"], ["repeated_entities"], "several visits per patient"
            ),
            Mechanism("leak_subtle", ["dose_change"], ["leakage"], "recorded at the next visit"),
            Mechanism(
                "dose_by_genotype", ["dose_mg", "genotype"], ["interaction"], "dose works mainly for BB"
            ),
            Mechanism("biomarker_saturation", ["biomarker"], ["nonlinear"], "saturating effect"),
            Mechanism("age", ["age"], ["main_effect", "nonlinear"], "older patients respond more"),
            Mechanism("concomitant_med", ["concomitant_med"], ["main_effect"], "co-medication helps"),
        ],
        brief=(
            "Clinic visits of patients on a treatment, target `responded` (1 = the patient responded at "
            "that visit). Each row was completed from the clinic's records after the patient's "
            "follow-up. The model will be used at a visit, for new patients who are not in this data."
        ),
        extra={"leak_columns": ["dose_change"]},
    )


TASKS = {
    "loan_default": loan_default,
    "building_energy": building_energy,
    "patient_response": patient_response,
    "loan_default_v3": loan_default_v3,
    "patient_response_v3": patient_response_v3,
}
