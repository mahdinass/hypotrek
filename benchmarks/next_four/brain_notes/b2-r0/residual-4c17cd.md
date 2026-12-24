# residual: helps, val_score by 0.105

Residual connections. This change alone gave 51% of the difference, and no number was planned that would show how. That is not enough to say yes or no.

From the question: Which of these changes make the model better? all_changes is better than base by 0.205. The difference is real, but none of the reasons in the map is shown to carry it.

Tested on 2026-12-24 with 4 seeds. It holds for this setup:

- train_rows: 500
- width: 64
- depth: 12
- lr: 0.001
- schedule: constant
- batch_size: 64
- updates: 800
- standardize: False
- layer_norm: False
- residual: False
- dropout: 0.0
- weight_decay: 0.0
- label_smoothing: 0.0
- input_noise: 0.0

<!-- hypotrek {"change": "Residual connections", "run": "residual", "effect": "helps", "by": 0.10474999999999998, "metric": "val_score", "seeds": 4, "date": "2026-12-24", "setup": {"train_rows": 500, "width": 64, "depth": 12, "lr": 0.001, "schedule": "constant", "batch_size": 64, "updates": 800, "standardize": false, "layer_norm": false, "residual": false, "dropout": 0.0, "weight_decay": 0.0, "label_smoothing": 0.0, "input_noise": 0.0}} -->
