"""One arm of the InputNorm experiment. usage: arms.py REPO OUT ARM SEED STEPS
ARM: naive | both | critic | actor | action. The project's training loop is unchanged."""
import dataclasses, json, sys, time
from pathlib import Path
repo, out, arm, seed, steps = sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, repo)
import torch
torch.set_num_threads(1)
from src import train as T
from src.sac_update import SACAgent
out.mkdir(parents=True, exist_ok=True)
name = f"{arm}_s{seed}"
log = open(out / f"{name}.jsonl", "w")
NORM_ACTOR, NORM_CRITIC = arm in ("both", "actor"), arm in ("both", "critic")

init = SACAgent.__init__
def patched(self, *a, **k):
    init(self, *a, **k)
    n = self.observation_normalizer
    def size():  # overall size of a raw state coordinate, from the same running statistics
        return float(((n.m2 / max(n.count, 1) + n.mean ** 2).mean()) ** 0.5) if n.count else 1.0
    self.actor_in = lambda o: n.transform(o) if NORM_ACTOR else o
    def critic_in(o, act):
        if NORM_CRITIC: return n.transform(o), act
        return (o, act * size()) if arm == "action" else (o, act)
    self.critic_in, self.size = critic_in, size
    self.actor.register_forward_pre_hook(lambda m, x: (self.actor_in(x[0]),))
    for q in (self.qf1, self.qf2, self.qf1_target, self.qf2_target):
        q.register_forward_pre_hook(lambda m, x: self.critic_in(*x))
SACAgent.__init__ = patched
SACAgent.normalize_observation = lambda self, o: o   # the hooks above decide who sees what
ev = T.evaluate
T.evaluate = lambda *a, observation_transform=None, **k: ev(*a, **k)

def probe(self, b, step):
    rng = torch.get_rng_state()
    with torch.no_grad():
        q = self.qf1(b.obs, b.actions)
        swapped = self.qf1(b.obs, b.actions[torch.randperm(len(q))])
        na, lp = self.actor.get_action(b.next_obs)
        tq = torch.min(self.qf1_target(b.next_obs, na), self.qf2_target(b.next_obs, na))
        target = b.rewards + self.gamma * (1 - b.terminations) * (tq - self.alpha * lp)
        mean, _ = self.actor(b.obs); a = torch.tanh(mean)
        r = dict(step=step, action_effect=((q - swapped).abs().mean() / q.std().clamp_min(1e-9)).item(),
                 critic_fit=1 - ((target - q).var() / target.var().clamp_min(1e-9)).item(),
                 action_spread=a.std(0).mean().item(), saturated=(a.abs() > .97).float().mean().item(),
                 q_mean=q.mean().item(), alpha=self.alpha.item(), state_size=self.size(), reward=b.rewards.mean().item())
    torch.set_rng_state(rng)
    log.write(json.dumps(r) + "\n"); log.flush()
count = 0
upd = SACAgent.update_critic
def update_critic(self, batch, diagnostics=False):
    global count
    if count % 500 == 0: probe(self, batch, count + 5001)
    count += 1
    return upd(self, batch, diagnostics)
SACAgent.update_critic = update_critic

cfg = dataclasses.replace(T.load_config(f"{repo}/configs/ablation_inputnorm_8x256.json"), seed=seed, device="cpu", total_steps=steps,
    eval_interval=2500, eval_episodes=5, final_eval_episodes=0, tensorboard=False, checkpoint_interval=0,
    buffer_size=max(steps, 1000), output_dir=str(out / "runs"), run_id=f"{name}_{int(time.time())}")
t = time.time(); res = T.run_experiment(cfg)
json.dump(dict(arm=arm, seed=seed, evals=[(s, e.mean_return) for s, e in res.eval_results], seconds=time.time() - t),
          open(out / f"{name}.done.json", "w"))
