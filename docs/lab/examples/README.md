# Examples for the frozen lab

| File | What it shows |
|---|---|
| [`scripted_study.py`](scripted_study.py) | A complete study driven through MCP over stdio with no LLM: leakage handling, baselines, three pre-registered hypotheses, paired verdicts, diagnostics, a finding, a holdout confirmation, and a report. |
| [`custom_model.py`](custom_model.py) | A code-mode model: a scikit-learn pipeline that adds an interaction feature. Used by the scripted study; not run on its own. |
| [`prompts/`](prompts/) | Research objectives that were given to agents. |

Run the scripted study from the repository root:

```bash
uv run python docs/lab/examples/scripted_study.py
```

It creates a lab in `docs/lab/examples/output/lab` (ignored by git) and prints each step. The synthetic churn
data has a known mechanism (a planted leak, a contract by support-calls interaction, and a steep early
tenure effect), so you can check whether the conclusions match the truth.
