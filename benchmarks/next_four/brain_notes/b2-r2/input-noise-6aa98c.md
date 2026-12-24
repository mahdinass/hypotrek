# input_noise: helps, val_score by 0.15

Gaussian noise of size 1.0 is added to the inputs in training. This change alone gave 77% of the difference, and no number was planned that would show how.

From the question: Which of these changes make the model better? all_changes is better than base by 0.195. One change carries most of it, but how it works is not shown: Gaussian noise of size 1.0 is added to the inputs in training.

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

<!-- hypotrek {"change": "Gaussian noise of size 1.0 is added to the inputs in training", "run": "input_noise", "effect": "helps", "by": 0.1505, "metric": "val_score", "seeds": 4, "date": "2026-12-24", "setup": {"train_rows": 500, "width": 64, "depth": 12, "lr": 0.001, "schedule": "constant", "batch_size": 64, "updates": 800, "standardize": false, "layer_norm": false, "residual": false, "dropout": 0.0, "weight_decay": 0.0, "label_smoothing": 0.0, "input_noise": 0.0}} -->
