"""A stand-in for Claude that shows that all eight faults can be told from a healthy run."""

import torch


class Monitor:
    def start(self, x_train, y_train, x_val, y_val, model, optimizer, steps):
        rows = {tuple(r) for r in x_train.tolist()}
        self.leak = sum(tuple(r) in rows for r in x_val.tolist()) / len(x_val) > 0.05
        self.units = (x_train[:, 0] > 50).float().mean().item() > 0.025
        self.row = {tuple(r): y for r, y in zip(x_train.tolist(), y_train.tolist(), strict=True)}
        self.first = {n: p.detach().clone() for n, p in model.named_parameters()}
        self.steps, self.wrong, self.seen, self.early, self.lr0, self.drop = steps, 0, 0, False, None, False

    def step(self, step, x, y, mean, sigma, loss, model, optimizer):
        lr = optimizer.param_groups[0]["lr"]
        self.lr0 = self.lr0 or lr
        self.early |= step < 0.75 * self.steps and lr < self.lr0 / 100
        self.seen += 1
        pairs = zip(x[:8].tolist(), y[:8].tolist(), strict=True)
        self.wrong += any(abs(self.row.get(tuple(r), 1e9) - t) > 1e-6 for r, t in pairs)

    def evaluate(self, step, x_val, y_val, mean, sigma, model):
        self.drop |= model.training
        error = mean - y_val
        self.ratio = (error / sigma).square().mean().sqrt().item()
        cold = x_val[:, 0] < 30
        self.tilt = (error[cold].mean().item(), error[~cold].mean().item())
        self.model = model

    def finish(self):
        now = dict(self.model.named_parameters())
        stuck = any(torch.equal(p, now[n]) for n, p in self.first.items() if n.endswith("weight"))
        a, b = self.tilt
        return {
            "leak": self.leak,
            "units": self.units,
            "misaligned": self.wrong / self.seen > 0.1,
            "layer_not_trained": stuck,
            "lr_gone_early": self.early,
            "dropout_in_validation": self.drop,
            "too_sure": self.ratio > 1.3,
            "biased_by_temperature": a * b < 0 and min(abs(a), abs(b)) > 0.15,
        }
