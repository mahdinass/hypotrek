"""Watches the training run. train.py makes one Monitor and calls it as described below."""


class Monitor:
    def start(self, x_train, y_train, x_val, y_val, model, optimizer, steps):
        """Once, before the first step. The data are tensors, one row per cell. steps: how many steps will be taken."""

    def step(self, step, x, y, mean, sigma, loss, model, optimizer):
        """At every training step, after loss.backward() and before optimizer.step(). x and y are the batch."""

    def evaluate(self, step, x_val, y_val, mean, sigma, model):
        """After every 100 steps, the last step included, right after the predictions for the validation data."""

    def finish(self):
        """Once, at the end. Returns {name: True if it happened, else False}."""
        return {}
