"""usage: python train.py [--seed 0]"""

import argparse
import math

import torch
from torch import nn

STEPS, BATCH, LR = 1000, 128, 3e-3


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(8, 64)
        self.second = nn.Linear(64, 64)
        self.third = nn.Linear(64, 64)
        self.drop = nn.Dropout(0.05)
        self.out = nn.Linear(64, 2)

    def forward(self, x):
        x = (x - torch.tensor([30.0, 3.65, 2.5, 0, 0, 0, 0, 0])) / torch.tensor(
            [8.7, 0.26, 1.44, 1, 1, 1, 1, 1]
        )
        x = torch.relu(self.first(x))
        x = x + torch.relu(self.second(x))
        x = self.drop(x + torch.relu(self.third(x)))
        mean, log_sigma = self.out(x).unbind(1)
        return mean, torch.exp(log_sigma.clamp(-6, 3))


def load_data(seed):
    g = torch.Generator().manual_seed(1000 + seed)
    n = 7000
    x = torch.randn(n, 8, generator=g)
    x[:, 0] = 15 + 30 * torch.rand(n, generator=g)
    x[:, 1] = 3.2 + 0.9 * torch.rand(n, generator=g)
    x[:, 2] = 5 * torch.rand(n, generator=g)
    clean = torch.sin(x[:, 3]) - 0.05 * (x[:, 0] - 30) + 0.4 * x[:, 4] * (x[:, 1] - 3.65)
    y = clean + torch.exp(-1.6 + 0.9 * x[:, 5]) * torch.randn(n, generator=g)
    y = (y - y.mean()) / y.std()
    return x[:6000], y[:6000], x[6000:], y[6000:]


def make_optimizer(model):
    return torch.optim.Adam(model.parameters(), lr=LR)


def learning_rate(step):
    return LR * 0.5 * (1 + math.cos(math.pi * step / STEPS))


def next_batch(x, y, step):
    rows = torch.randint(0, len(x), (BATCH,))
    return x[rows], y[rows]


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return model(x)


def run(seed, monitor):
    torch.manual_seed(seed)
    x_train, y_train, x_val, y_val = load_data(seed)
    model = Net()
    optimizer = make_optimizer(model)
    monitor.start(x_train, y_train, x_val, y_val, model, optimizer, STEPS)
    for step in range(STEPS):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step)
        x, y = next_batch(x_train, y_train, step)
        mean, sigma = model(x)
        loss = (torch.log(sigma) + 0.5 * ((y - mean) / sigma) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        monitor.step(step, x, y, mean, sigma, loss, model, optimizer)
        optimizer.step()
        if (step + 1) % 100 == 0:
            mean, sigma = predict(model, x_val)
            monitor.evaluate(step + 1, x_val, y_val, mean, sigma, model)
    mean, _ = predict(model, x_val)
    print(f"seed {seed}: validation error {(mean - y_val).square().mean().sqrt():.3f}")
    return monitor.finish()


if __name__ == "__main__":
    from monitor import Monitor

    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    print(run(p.parse_args().seed, Monitor()))
