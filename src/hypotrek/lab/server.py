"""HypoTrek MCP server: the research lab exposed as tools any MCP agent can use."""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from typing import Annotated, Any, Literal, TypeVar

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from hypotrek import __version__
from hypotrek import explain as explain_runs
from hypotrek.errors import HypoTrekError
from hypotrek.lab import models
from hypotrek.lab.core import Lab
from hypotrek.lab.protocol import PROTOCOL, SERVER_INSTRUCTIONS, session_prompt
from hypotrek.lab.util import round_floats

F = TypeVar("F", bound=Callable[..., Any])

READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)


class _Server(MCPServer):
    """Checks argument names before the SDK does, so that a misspelt optional argument is an
    error rather than silently ignored, and the error lists what the tool accepts."""

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        tool = self._tool_manager.get_tool(name)
        if tool is not None:
            props = tool.parameters.get("properties", {})
            required = [k for k in tool.parameters.get("required", []) if k != "ctx"]
            missing = [k for k in required if k not in arguments]
            unknown = [k for k in arguments if k not in props]
            if missing or unknown:
                parts = []
                if missing:
                    parts.append(f"missing required argument(s) {missing}")
                if unknown:
                    parts.append(f"unknown argument(s) {unknown}")
                optional = [k for k in props if k not in required and k != "ctx"]
                raise ToolError(
                    f"{name}: {'; '.join(parts)}. It takes required {required} and optional {optional}."
                )
        return await super().call_tool(name, arguments, context)


IdemKey = Annotated[
    str | None,
    Field(
        description="Optional client-chosen key; a retried call with the same key returns the original result"
    ),
]


def build_server(
    lab_root: str | None = None, actor: str | None = None, agent_token: str | None = None
) -> MCPServer:
    """Create the MCP server bound to one lab directory.

    With an agent token (argument or ``HYPOTREK_AGENT_TOKEN``) the server acts as that registered
    agent: its name is the recorded actor and its capabilities are enforced in managed studies. The
    client cannot change the identity.
    """
    mcp = _Server(
        name="hypotrek",
        title="HypoTrek research lab",
        description="Hypothesis-driven, reproducible machine learning research for AI agents.",
        instructions=SERVER_INSTRUCTIONS,
        version=__version__,
    )
    state: dict[str, Lab] = {}
    configured_actor = actor or os.environ.get("HYPOTREK_ACTOR")
    token = agent_token or os.environ.get("HYPOTREK_AGENT_TOKEN")

    def lab_for(ctx: Context | None) -> Lab:
        if "lab" not in state:
            lab = Lab.open(lab_root, create=True)
            if token:
                lab.authenticate(token)
            state["lab"] = lab
        lab = state["lab"]
        if lab.agent is not None:
            return lab
        name = configured_actor
        if not name and ctx is not None:
            try:
                params = ctx.session.client_params
                if params is not None and params.client_info is not None:
                    name = params.client_info.name
            except Exception:
                name = None
        lab.actor = name or "agent"
        return lab

    def tool(annotations: ToolAnnotations) -> Callable[[F], F]:
        def deco(fn: F) -> F:
            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                try:
                    return fn(*args, **kwargs)
                except HypoTrekError as e:
                    raise ToolError(str(e)) from e
                except FileNotFoundError as e:
                    raise ToolError(f"File not found: {e.filename}") from e

            mcp.tool(annotations=annotations)(wrapper)
            return fn

        return deco

    # ------------------------------------------------------------------ orientation
    @tool(READ)
    def lab_overview(ctx: Context) -> dict[str, Any]:
        """Start here. Lists datasets, studies (with best run and budget use), and active runs.

        Call this at the start of every session to resume previous work: everything a past session
        (or another agent) did is in the lab.
        """
        return lab_for(ctx).overview()

    @tool(READ)
    def models_catalog(
        ctx: Context,
        task: Annotated[
            Literal["binary", "multiclass", "regression"] | None, Field(description="Filter by task")
        ] = None,
    ) -> dict[str, Any]:
        """List built-in model families, their key parameters, and preprocessing options.

        For anything not in the catalog (custom estimators, feature pipelines, or any scikit-learn
        compatible model installed in the lab's Python environment), use code mode in experiment_run.
        """
        return {
            "models": models.catalog_view(task),
            "preprocessing_options": models.PREPROCESSING_DEFAULTS,
            "preprocessing_notes": "scale='auto' standardizes only for scale-sensitive models. "
            "polynomial_degree=2 adds pairwise interactions of numeric features.",
            "code_mode": (
                "Pass code='...' defining build_model(params: dict, schema: dict) that returns an unfitted "
                "scikit-learn compatible estimator (fit/predict, plus predict_proba for classification). "
                "schema has task, classes, numeric, categorical, features, seed. Include your own "
                "preprocessing in the estimator (e.g. a Pipeline) so it is fitted inside each fold."
            ),
        }

    # ------------------------------------------------------------------ data
    @tool(WRITE)
    def dataset_register(
        ctx: Context,
        name: Annotated[str, Field(description="Unique short name, e.g. 'churn'")],
        source: Annotated[
            str,
            Field(
                description="Absolute path to .csv/.tsv/.parquet, or 'sklearn:<name>' (breast_cancer, iris, "
                "wine, diabetes, digits, california_housing), 'openml:<id>', or 'synthetic:<churn|friedman>'"
            ),
        ],
        target: Annotated[str | None, Field(description="Target column (required for files)")] = None,
        task: Annotated[
            Literal["binary", "multiclass", "regression"] | None, Field(description="Inferred if omitted")
        ] = None,
        holdout_fraction: Annotated[
            float, Field(description="Fraction sealed as confirmatory holdout")
        ] = 0.2,
        folds: Annotated[int, Field(description="CV folds on the development split")] = 5,
        repeats: Annotated[int, Field(description="CV repeats (ignored for group/time splits)")] = 2,
        group_column: Annotated[
            str | None, Field(description="Keep rows of one entity together in splits")
        ] = None,
        time_column: Annotated[
            str | None, Field(description="Split by time: hold out the latest rows")
        ] = None,
        id_columns: Annotated[list[str] | None, Field(description="Identifier columns to exclude")] = None,
        drop_columns: Annotated[list[str] | None, Field(description="Columns to remove entirely")] = None,
        seed: int = 42,
        description: str | None = None,
    ) -> dict[str, Any]:
        """Register a dataset: seal a holdout split, freeze CV folds, and scan for leakage.

        The holdout is encrypted and only usable through holdout_evaluate. Every experiment on this
        dataset is scored on the same frozen folds, which makes run comparisons paired and fair.
        Datasets are immutable; register a new name for a different split or cleaning.
        """
        return lab_for(ctx).register_dataset(
            name,
            source,
            target,
            task,
            holdout_fraction,
            folds,
            repeats,
            group_column,
            time_column,
            id_columns,
            drop_columns,
            seed,
            description,
        )

    @tool(READ)
    def dataset_list(ctx: Context) -> list[dict[str, Any]]:
        """List registered datasets with task, size, CV protocol, and warning count."""
        return lab_for(ctx).list_datasets()

    @tool(READ)
    def dataset_profile(
        ctx: Context,
        dataset: Annotated[str, Field(description="Dataset id or name")],
        columns: Annotated[
            list[str] | None,
            Field(description="Up to 10 columns for a detailed target breakdown (binned rates or means)"),
        ] = None,
    ) -> dict[str, Any]:
        """Profile the development split: column types, missingness, target balance, per-feature
        univariate signal, leakage warnings. Pass columns=[...] to see how the target varies across
        a column's values, which is how you find non-linear effects and interactions worth testing.
        """
        return lab_for(ctx).dataset_profile(dataset, columns)

    # ------------------------------------------------------------------ studies
    @tool(WRITE)
    def study_create(
        ctx: Context,
        title: str,
        objective: Annotated[str, Field(description="The research question in plain language")],
        dataset: Annotated[str, Field(description="Dataset id or name")],
        metric: Annotated[
            str | None,
            Field(
                description="Primary metric, fixed for the study. Default: roc_auc (binary), log_loss "
                "(multiclass), rmse (regression). Others: accuracy, balanced_accuracy, f1_macro, brier, mae, r2"
            ),
        ] = None,
        max_runs: int | None = None,
        max_compute_seconds: int | None = None,
        run_timeout_seconds: int | None = None,
        max_holdout_evaluations: int | None = None,
        max_replication_runs: Annotated[
            int | None,
            Field(
                description="Separate limit for replication runs, so they do not use max_runs. "
                "Default: none for open studies, 20 for managed ones"
            ),
        ] = None,
        governance: Annotated[
            Literal["open", "managed"] | None,
            Field(
                description="open (default): single-agent rules. managed: registered agent identities, "
                "independent review of confirmatory hypotheses, findings and the final-candidate freeze, "
                "and replication before a finding counts as confirmed"
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Open a study: a research question on one dataset with a pre-declared primary metric and a
        compute budget (defaults: 200 runs, 7200 s compute, 900 s per run, 2 holdout evaluations).
        """
        budget = {
            k: v
            for k, v in {
                "max_runs": max_runs,
                "max_compute_seconds": max_compute_seconds,
                "run_timeout_seconds": run_timeout_seconds,
                "max_holdout_evaluations": max_holdout_evaluations,
                "max_replication_runs": max_replication_runs,
            }.items()
            if v is not None
        }
        return lab_for(ctx).create_study(title, objective, dataset, metric, budget, governance)

    @tool(READ)
    def study_status(ctx: Context, study_id: str) -> dict[str, Any]:
        """Full state of a study: budget, leaderboard, hypotheses and verdicts, findings, recent notes,
        holdout use, and hints about what is missing (e.g. no baseline yet).
        """
        return lab_for(ctx).study_status(study_id)

    # ------------------------------------------------------------------ hypotheses
    @tool(WRITE)
    def hypothesis_propose(
        ctx: Context,
        study_id: str,
        statement: Annotated[
            str,
            Field(
                description="Specific, falsifiable claim, e.g. 'Adding an interaction "
                "between contract type and support calls improves ROC AUC'"
            ),
        ],
        rationale: Annotated[str, Field(description="Evidence or reasoning that motivates it")],
        expect: Annotated[
            Literal["improvement", "degradation", "no_improvement"],
            Field(description="Predicted direction of the candidate vs its reference run"),
        ] = "improvement",
        min_effect: Annotated[
            float, Field(description="Smallest effect that matters, in metric units")
        ] = 0.0,
        metric: Annotated[str | None, Field(description="Defaults to the study's primary metric")] = None,
        parent_id: Annotated[str | None, Field(description="Hypothesis this one refines")] = None,
        kind: Annotated[
            Literal["exploratory", "confirmatory"],
            Field(
                description="confirmatory: binds the exact candidate and reference now (plan is required); "
                "only that candidate can test it, and in managed studies only after independent approval"
            ),
        ] = "exploratory",
        plan: Annotated[
            dict[str, Any] | None,
            Field(
                description="For confirmatory hypotheses: {'candidate': {experiment_run arguments such as "
                "model, params, preprocessing, features, seed}, 'reference_run': '<succeeded run id>'}"
            ),
        ] = None,
        idempotency_key: IdemKey = None,
    ) -> dict[str, Any]:
        """Pre-register a hypothesis BEFORE running the experiments that test it. The prediction is
        stored with a timestamp; conclusions drawn from runs launched earlier are flagged as post-hoc.
        Warns about similar hypotheses tested before, including refuted ones.
        """
        return lab_for(ctx).propose_hypothesis(
            study_id, statement, rationale, expect, min_effect, metric, parent_id, kind, plan, idempotency_key
        )

    @tool(READ)
    def hypothesis_list(
        ctx: Context,
        study_id: str,
        status: Annotated[
            Literal["proposed", "testing", "supported", "refuted", "inconclusive", "withdrawn"] | None,
            Field(),
        ] = None,
    ) -> list[dict[str, Any]]:
        """List a study's hypotheses with predictions, linked runs, and verdicts."""
        return lab_for(ctx).list_hypotheses(study_id, status)

    @tool(WRITE)
    def hypothesis_conclude(
        ctx: Context,
        hypothesis_id: str,
        candidate_run: Annotated[str, Field(description="Run that embodies the hypothesis")],
        reference_run: Annotated[str, Field(description="Run it is compared against (e.g. best baseline)")],
        reasoning: Annotated[str, Field(description="Your interpretation of the evidence")],
        verdict: Annotated[
            Literal["supported", "refuted", "inconclusive"] | None,
            Field(description="Omit to accept the statistical verdict"),
        ] = None,
        override_reason: Annotated[
            str | None, Field(description="Required if verdict differs from statistics")
        ] = None,
    ) -> dict[str, Any]:
        """Conclude a hypothesis from evidence. HypoTrek runs a corrected paired t-test over the
        identical CV folds of both runs and derives the verdict from the confidence interval versus
        the pre-registered min_effect. A concluded hypothesis is final; refine it with a new one.
        """
        return lab_for(ctx).conclude_hypothesis(
            hypothesis_id, candidate_run, reference_run, reasoning, verdict, override_reason
        )

    @tool(WRITE)
    def hypothesis_withdraw(
        ctx: Context,
        hypothesis_id: str,
        reason: Annotated[str, Field(description="Why it is withdrawn, e.g. the experiment cannot run")],
    ) -> dict[str, Any]:
        """Close an open hypothesis without a verdict, for example when its experiment could not be
        run. Refused once a run under the hypothesis has succeeded (conclude it instead). Withdrawals
        are recorded and shown in the report.
        """
        return lab_for(ctx).withdraw_hypothesis(hypothesis_id, reason)

    # ------------------------------------------------------------------ experiments
    @tool(WRITE)
    def experiment_run(
        ctx: Context,
        study_id: str,
        name: Annotated[str, Field(description="Short descriptive name")],
        model: Annotated[str | None, Field(description="Catalog model name (see models_catalog)")] = None,
        params: Annotated[dict[str, Any] | None, Field(description="Estimator parameters")] = None,
        preprocessing: Annotated[
            dict[str, Any] | None,
            Field(
                description="Catalog models only: numeric_impute, scale, categorical, missing_indicators, "
                "polynomial_degree, min_category_frequency"
            ),
        ] = None,
        code: Annotated[
            str | None,
            Field(description="Code mode: Python source defining build_model(params, schema) -> estimator"),
        ] = None,
        code_path: Annotated[str | None, Field(description="Code mode: absolute path to such a file")] = None,
        include_features: Annotated[list[str] | None, Field(description="Use only these columns")] = None,
        exclude_features: Annotated[list[str] | None, Field(description="Drop these columns")] = None,
        derived_features: Annotated[
            dict[str, str] | None,
            Field(
                description="New numeric columns from row-wise expressions over numeric columns, e.g. "
                "{'charge_per_month': 'total_charges / (tenure_months + 1)'}. Functions: log, log1p, exp, "
                "sqrt, abs"
            ),
        ] = None,
        hypothesis_id: Annotated[str | None, Field(description="Hypothesis this run tests")] = None,
        role: Annotated[Literal["baseline", "candidate", "ablation", "exploration"], Field()] = "exploration",
        seed: int = 0,
        compute_importance: Annotated[bool, Field(description="Permutation importance on split 0")] = True,
        allow_duplicate: bool = False,
        timeout_seconds: Annotated[
            int | None, Field(description="Per-run timeout (capped by budget)")
        ] = None,
        idempotency_key: IdemKey = None,
    ) -> dict[str, Any]:
        """Launch an experiment asynchronously and return its run_id immediately.

        The model is fitted on every frozen training fold inside an isolated subprocess that never
        sees validation labels; HypoTrek computes all metrics itself. Identical specs are detected
        and the existing run is returned instead of spending budget. Poll with run_status.
        """
        return lab_for(ctx).run_experiment(
            study_id,
            name,
            model,
            params,
            preprocessing,
            code,
            code_path,
            include_features,
            exclude_features,
            derived_features,
            hypothesis_id,
            role,
            seed,
            compute_importance,
            allow_duplicate,
            timeout_seconds,
            idempotency_key=idempotency_key,
        )

    @tool(READ)
    def run_status(
        ctx: Context,
        run_id: Annotated[str, Field(description="A run id (run_...) or holdout evaluation id (he_...)")],
        wait_seconds: Annotated[
            float, Field(description="Block up to this long (max 55) for completion")
        ] = 0,
    ) -> dict[str, Any]:
        """Status, metrics (mean ± std over folds), per-fold scores, permutation importance, and errors
        for a run. Use wait_seconds to wait for completion instead of polling rapidly.
        """
        return lab_for(ctx).run_status(run_id, wait_seconds)

    @tool(READ)
    def run_list(
        ctx: Context,
        study_id: str,
        status: Annotated[
            Literal["queued", "running", "succeeded", "failed", "timeout", "cancelled"] | None, Field()
        ] = None,
        hypothesis_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List runs of a study, newest first, with their primary metric."""
        return lab_for(ctx).list_runs(study_id, status, hypothesis_id, limit)

    @tool(WRITE)
    def run_cancel(ctx: Context, run_id: str) -> dict[str, Any]:
        """Stop a queued or running experiment."""
        return lab_for(ctx).cancel_run(run_id)

    @tool(WRITE)
    def run_reproduce(
        ctx: Context,
        run_id: str,
        seed: Annotated[
            int | None,
            Field(description="Omit for an exact rerun; give another seed to test robustness to the seed"),
        ] = None,
        idempotency_key: IdemKey = None,
        resample_seed: Annotated[
            int | None,
            Field(
                description="Evaluate on a fresh cross-validation partition drawn with this seed. "
                "A deterministic model re-run on the same folds always reproduces its scores; re-run "
                "the reference with the same resample_seed to compare them"
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Re-execute a run's exact spec. With the same seed run_status on the replica reports whether
        the fold scores were reproduced exactly; with another seed it is a robustness replication; with
        resample_seed it is evaluated on new folds. A replication by another agent than the original's
        counts as independent.
        """
        return lab_for(ctx).reproduce_run(run_id, seed, idempotency_key, resample_seed)

    @tool(READ)
    def runs_compare(
        ctx: Context,
        candidate_run: str,
        reference_run: str,
        metric: Annotated[str | None, Field(description="Defaults to the study's primary metric")] = None,
    ) -> dict[str, Any]:
        """Paired comparison of two runs over identical folds (Nadeau-Bengio corrected t-test):
        mean improvement, 95% CI, p-value, folds won. Use this rather than eyeballing means.
        """
        return lab_for(ctx).compare_runs(candidate_run, reference_run, metric)

    @tool(READ)
    def run_diagnose(
        ctx: Context,
        run_id: str,
        analysis: Annotated[
            Literal["errors", "slices", "calibration", "importance", "uncertainty", "folds"],
            Field(
                description="errors: confusion/largest errors; slices: metric by feature bins; calibration: "
                "reliability and ECE; importance: permutation importance; uncertainty: confidence vs "
                "accuracy and instability across CV repeats; folds: per-fold variance"
            ),
        ] = "errors",
        columns: Annotated[list[str] | None, Field(description="Columns for slice analysis")] = None,
    ) -> dict[str, Any]:
        """Investigate where and why a model fails, using its out-of-fold predictions on the
        development split. Use the results to form the next hypothesis.
        """
        return lab_for(ctx).diagnose(run_id, analysis, columns)

    # ------------------------------------------------------------------ holdout
    @tool(WRITE)
    def holdout_evaluate(
        ctx: Context,
        run_id: str,
        justification: Annotated[
            str, Field(description="Why this run is the final candidate (pre-registers the choice)")
        ],
        idempotency_key: IdemKey = None,
    ) -> dict[str, Any]:
        """Confirmatory evaluation on the sealed holdout. Refits the run's exact spec on the whole
        development split and scores it on the holdout. Strictly budgeted (default 2), and the
        budget is shared by every study on the same data: use it once at the end, not to choose
        between models.
        """
        return lab_for(ctx).holdout_evaluate(run_id, justification, idempotency_key=idempotency_key)

    # ------------------------------------------------------------------ final models
    @tool(WRITE)
    def model_export(
        ctx: Context,
        run_id: Annotated[str, Field(description="The run whose exact spec becomes the final model")],
        include_holdout: Annotated[
            bool, Field(description="Also train on the holdout rows (usual after confirmation)")
        ] = True,
    ) -> dict[str, Any]:
        """Turn a run into a deployable model: fit its exact spec once on all registered rows
        (development split, plus the holdout unless include_holdout=false) and save it in the lab.
        Fitting is asynchronous; poll with run_status(model_id). Then use model_predict.
        """
        return lab_for(ctx).export_model(run_id, include_holdout, wait_seconds=45)

    @tool(WRITE)
    def model_predict(
        ctx: Context,
        model_id: str,
        input_path: Annotated[str, Field(description="Absolute path to a CSV or Parquet file of new rows")],
        output_path: Annotated[
            str | None, Field(description="Absolute path for a CSV of predictions; omit for a preview")
        ] = None,
    ) -> dict[str, Any]:
        """Predict new rows with an exported model. The input needs the model's feature columns
        (extra columns are ignored, the target is not needed). The output has the identifier columns
        found in the input, `prediction`, and `proba_<class>` columns for classification.
        """
        return lab_for(ctx).predict(model_id, input_path, output_path, timeout=50)

    @tool(READ)
    def model_list(ctx: Context) -> list[dict[str, Any]]:
        """List exported models with the run each one comes from."""
        return lab_for(ctx).list_models()

    # ------------------------------------------------------------------ memory
    @tool(WRITE)
    def finding_record(
        ctx: Context,
        study_id: str,
        statement: Annotated[str, Field(description="A conclusion worth remembering in future sessions")],
        evidence_runs: list[str] | None = None,
        evidence_hypotheses: list[str] | None = None,
        confidence: Literal["low", "medium", "high"] = "medium",
        tags: list[str] | None = None,
        idempotency_key: IdemKey = None,
    ) -> dict[str, Any]:
        """Record a finding backed by evidence (succeeded runs and/or concluded hypotheses). Findings
        persist across sessions and agents and are searchable with knowledge_search. In managed
        studies a finding stays provisional until another agent reviews it (and, if required, its
        hypotheses are independently replicated).
        """
        return lab_for(ctx).record_finding(
            study_id, statement, evidence_runs, evidence_hypotheses, confidence, tags, idempotency_key
        )

    @tool(WRITE)
    def note_add(
        ctx: Context,
        study_id: str,
        text: str,
        kind: Literal["observation", "idea", "question", "decision", "todo"] = "observation",
    ) -> dict[str, Any]:
        """Add to the study's research journal: observations, ideas to try, open questions,
        decisions and their reasons. Leave todos so the next session can pick up where you stopped.
        """
        return lab_for(ctx).add_note(study_id, text, kind)

    @tool(READ)
    def knowledge_search(
        ctx: Context,
        query: str,
        study_id: Annotated[str | None, Field(description="Limit to one study; default searches all")] = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Search everything the lab has learned: hypotheses (with verdicts), findings, notes, and runs
        (including failed approaches) across all studies. Check before proposing something new.
        """
        return lab_for(ctx).knowledge_search(query, study_id, limit)

    # ------------------------------------------------------------------ collaboration
    @tool(READ)
    def study_brief(
        ctx: Context,
        study_id: str,
        since: Annotated[str | None, Field(description="ISO time; only changes after it")] = None,
    ) -> dict[str, Any]:
        """A compact summary of a study for an agent joining or resuming it: best runs, open and
        concluded hypotheses, findings and their review state, the final candidate, the task board,
        and what is waiting for you (reviews you can give, tasks assigned to you).
        """
        return lab_for(ctx).study_brief(study_id, since)

    @tool(READ)
    def overlap_check(
        ctx: Context,
        study_id: str,
        statement: Annotated[str | None, Field(description="A hypothesis you are about to register")] = None,
        experiment: Annotated[
            dict[str, Any] | None, Field(description="experiment_run arguments you are about to launch")
        ] = None,
    ) -> dict[str, Any]:
        """Check whether an experiment or hypothesis repeats work already in the study (by any agent).
        Reports an identical experiment, similar runs and similar hypotheses. Overlap is a signal to
        consider, not a refusal; an exact duplicate run is deduplicated anyway.
        """
        return lab_for(ctx).overlap_check(study_id, statement, experiment)

    @tool(WRITE)
    def review_submit(
        ctx: Context,
        target_type: Annotated[Literal["hypothesis", "finding", "freeze", "run"], Field()],
        target_id: str,
        decision: Annotated[Literal["approve", "object"], Field()],
        comments: Annotated[str, Field(description="Specific reasons; what you checked")],
        concerns: Annotated[
            list[str] | None, Field(description="Methodological problems, one per item")
        ] = None,
    ) -> dict[str, Any]:
        """Review another agent's confirmatory hypothesis, finding, final-candidate freeze or run.
        Approving a confirmatory hypothesis lets its candidate run; approving a freeze lets the
        coordinator evaluate it on the holdout. You cannot review your own work.
        """
        return lab_for(ctx).review_submit(target_type, target_id, decision, comments, concerns)

    @tool(WRITE)
    def candidate_freeze(
        ctx: Context,
        run_id: str,
        justification: Annotated[str, Field(description="Why this run is the final candidate")],
    ) -> dict[str, Any]:
        """Freeze the study's final candidate before any holdout evaluation (needs the coordinate
        capability). A frozen candidate is not replaced; in managed studies another agent must
        approve the freeze before the holdout can be used.
        """
        return lab_for(ctx).candidate_freeze(run_id, justification)

    @tool(READ)
    def replication_status(ctx: Context, hypothesis_id: str) -> dict[str, Any]:
        """Whether a concluded hypothesis held up when other agents re-ran its candidate: each
        replication attempt with its verdict, and whether any independent one agrees.
        """
        return lab_for(ctx).replication_status(hypothesis_id)

    @tool(READ)
    def task_list(
        ctx: Context,
        study_id: str,
        status: Annotated[
            Literal["open", "assigned", "working", "completed", "failed", "cancelled"] | None, Field()
        ] = None,
    ) -> list[dict[str, Any]]:
        """The study's task board: research tasks the coordinator delegated, to whom, and their state."""
        return lab_for(ctx).task_list(study_id, status)

    @tool(READ)
    def agents_list(ctx: Context) -> dict[str, Any]:
        """The registered agent identities and their capabilities, and who you are."""
        lab = lab_for(ctx)
        me = lab.agent
        return {
            "you": {"name": me["name"], "capabilities": me["capabilities"]} if me else {"name": lab.actor},
            "agents": lab.list_agents(),
        }

    # ------------------------------------------------------------------ explaining training runs
    @tool(READ)
    def training_preflight(
        run_path: Annotated[
            str | None, Field(description="Folder of a short trial run made with hypotrek.recorder")
        ] = None,
        recorded: Annotated[
            list[str] | None,
            Field(
                description="Instead of a trial run: the signals the script records. An empty list returns all"
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Call this before any training run that takes more than a few minutes. It says which causes
        of failure could not be told apart afterwards, and the exact lines to add to the script, so
        that a poor result does not have to be repeated to be understood. Works on PyTorch scripts
        outside the lab: add `from hypotrek.recorder import Recorder`, `rec = Recorder(folder,
        goal=...)`, `rec.watch(model, optimizer)`, `rec.log(step, train_loss=...)`, `rec.finish()`.
        """
        return explain_runs.preflight(run_path, recorded)

    @tool(WRITE)
    def training_explain(
        run_path: Annotated[str, Field(description="Folder of a finished run made with hypotrek.recorder")],
    ) -> dict[str, Any]:
        """Call this after a training run, before proposing the next one. Returns the most likely
        cause with its evidence, what is still possible, what could not be checked, and the cheapest
        next test. Saves the same as verdict.md in the run's folder. Report "open" and "unknown" as
        they are: do not name a cause that the evidence does not support.
        """
        result, note = explain_runs.write_note(run_path)
        return round_floats({**result, "note_path": str(note)})

    @tool(READ)
    def training_compare(
        weak: Annotated[list[str], Field(description="Folders of the runs that did poorly")],
        good: Annotated[list[str], Field(description="Folders of comparable runs that did well")],
    ) -> dict[str, Any]:
        """Find the recorded signals that separate weak runs from good ones, and since when. Use it
        when seeds or settings that should behave alike do not. The result is a list of leads to
        test, with the number that would separate by luck.
        """
        return round_floats(explain_runs.compare(weak, good))

    # ------------------------------------------------------------------ reporting
    @tool(WRITE)
    def study_report(ctx: Context, study_id: str) -> dict[str, Any]:
        """Generate a Markdown report from the ledger (every number comes from signed records) and
        save it in the lab's reports folder.
        """
        return lab_for(ctx).report(study_id)

    @tool(READ)
    def study_audit(ctx: Context, study_id: str) -> dict[str, Any]:
        """Check whether a study's conclusions are proportional to its evidence before reporting:
        supported hypotheses that lose significance after Holm correction, overridden or post-hoc
        verdicts, findings more confident than their evidence, use of leaky columns, repeated or
        exposed holdout use, unaddressed repeated-entity structure, and flagged experiment code.
        Also estimates how optimistic the best CV score is after picking it among many runs
        (bootstrap bias-corrected CV). Takes a few seconds on large studies.
        """
        return round_floats(lab_for(ctx).audit(study_id))

    @tool(READ)
    def ledger_verify(ctx: Context) -> dict[str, Any]:
        """Verify the signed, hash-chained ledger, all result signatures, and dataset/split hashes."""
        return lab_for(ctx).verify()

    # ------------------------------------------------------------------ prompts / resources
    @mcp.prompt(name="research_session", title="Start an autonomous research session")
    def research_session(objective: str, data: str = "") -> str:
        """Instructions for running a hypothesis-driven study with HypoTrek."""
        return session_prompt(objective, data)

    @mcp.resource("hypotrek://protocol", name="protocol", mime_type="text/markdown")
    def protocol() -> str:
        """The HypoTrek research protocol."""
        return PROTOCOL

    return mcp


def serve(
    lab_root: str | None = None,
    actor: str | None = None,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8765,
    agent_token: str | None = None,
) -> None:
    server = build_server(lab_root, actor, agent_token)
    if transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=host, port=port)
