"""Check: arms naive/both give the same evaluations as the project's untouched code."""
import dataclasses, json, sys
repo, steps = sys.argv[1], int(sys.argv[2]); sys.path.insert(0, repo)
import torch; torch.set_num_threads(1)
from src import train as T
for arm, c in (("naive", "depth_8x256"), ("both", "ablation_inputnorm_8x256")):
    cfg = dataclasses.replace(T.load_config(f"{repo}/configs/{c}.json"), seed=9, device="cpu", total_steps=steps, eval_interval=2500,
        eval_episodes=5, final_eval_episodes=0, tensorboard=False, checkpoint_interval=0, buffer_size=steps, output_dir="/tmp/rl/why/same", run_id=f"o_{arm}")
    got = [(s, e.mean_return) for s, e in T.run_experiment(cfg).eval_results]
    want = [tuple(x) for x in json.load(open(f"/tmp/rl/why/check/{arm}_s9.done.json"))["evals"]]
    print(arm, "identical" if got == want else ("DIFFERENT", got, want), got[-1])
