# updates: no clear effect on val_score

Training for 2000 updates. This change alone gave -3% of the difference, and no number was planned that would show how.

From the question: Which of these changes make the model better? all_changes is better than base by 0.123. One change carries most of it, but how it works is not shown: Gaussian noise of size 1.5 is added to the inputs in training. Ruled out as the main reason: Dropout of 0.4; Training for 2000 updates.

Tested on 2026-12-24 with 4 seeds. It holds for this setup:

- train_rows: 400
- width: 128
- depth: 2
- lr: 0.001
- schedule: constant
- batch_size: 64
- updates: 500
- standardize: False
- layer_norm: False
- residual: False
- dropout: 0.0
- weight_decay: 0.0
- label_smoothing: 0.0
- input_noise: 0.0

<!-- hypotrek {"change": "Training for 2000 updates", "run": "updates", "effect": "no clear effect", "by": 0.0038750000000000173, "metric": "val_score", "seeds": 4, "date": "2026-12-24", "setup": {"train_rows": 400, "width": 128, "depth": 2, "lr": 0.001, "schedule": "constant", "batch_size": 64, "updates": 500, "standardize": false, "layer_norm": false, "residual": false, "dropout": 0.0, "weight_decay": 0.0, "label_smoothing": 0.0, "input_noise": 0.0}} -->
