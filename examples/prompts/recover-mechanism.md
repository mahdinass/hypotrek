Using the HypoTrek MCP tools, register `synthetic:friedman` as "friedman" and work out, as precisely
as the evidence allows, how the target depends on each of the ten features: which features matter,
which are noise, and which effects are non-linear or interactions.

Use linear models with derived features as your instrument: each hypothesis should be one specific
functional form (for example "y depends quadratically on x2"), tested against the best model so far.
Use flexible models (gradient boosting) only as a reference for how much signal remains unexplained.
Record each confirmed effect as a finding. Stop when additional hypotheses no longer improve RMSE
meaningfully, then confirm on the holdout and write the report.
