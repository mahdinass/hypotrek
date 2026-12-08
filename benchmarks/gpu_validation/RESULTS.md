# GPU validation results

These results come from one run on 2026-12-08 on a rented GPU. The run used
[`run_on_runpod.py`](run_on_runpod.py) to execute [`validate_gpu.py`](validate_gpu.py) and
`tests/test_torch.py` at commit `0f7703c`. The raw output is in [`results/`](results/).

| | |
|---|---|
| GPU | NVIDIA RTX 2000 Ada Generation, 16 GB (RunPod secure cloud) |
| Software | Python 3.12.3, PyTorch 2.8.0+cu128, driver 595.112.07, HypoTrek 0.2.0.dev0 |
| Pod time | 4.4 minutes at $0.24/h (about $0.02) |

## What was checked

| Check | Result |
|---|---|
| PyTorch tests (`tests/test_torch.py`) on the GPU machine | 6 passed |
| `overview()` reports the GPU and chooses `cuda` as the default device | yes |
| `torch_mlp` on 40,000 rows, same study and folds, CPU vs GPU | AUC 0.9936 (CPU) vs 0.9937 (GPU); compute time 46.2 s vs 16.1 s, 2.9× faster |
| `reproduce_run` of the GPU run | reproduced exactly (largest fold difference 0.0) |
| A small CNN written by the agent in code mode (`TorchClassifier`) vs a linear model, on the digits data | accuracy 0.990 vs 0.967; `conclude` verdict: supported (p = 0.005) |
| Model exported after GPU training, then used for prediction with no GPU visible | same predicted classes; largest probability difference 2.6e-9 |
| Ledger verification at the end | ok |

## A bug this found

The first full run failed at the last step. A model fitted with `device="cuda"`, once exported,
could not predict in a process that had no GPU visible. Commit `0f7703c` fixes this: loading now
falls back to the best device available. A regression test,
`test_model_fitted_on_a_missing_device_still_predicts`, covers it.

## Caveats

- This is one GPU type and one run. The 2.9× speed-up applies to this model size
  (`[512, 512, 256]`, 15 epochs) on this machine. It is not a general claim.
- The GPU run is not bit-identical to the CPU run. Their AUCs agree to three decimal places.
  `reproduce_run` on the same device was exact.
- HypoTrek does not depend on RunPod. Any machine with a CUDA build of PyTorch works.

## Cost

| Item | Amount |
|---|---|
| Spend for all of the attempts, including four failed setup attempts and the bug-finding run, by the runner's own (deliberately high) estimate | $0.07 |
| Change in the account balance | $0.04 |
| Pods left running afterwards | none |
| Budget | $5 |
