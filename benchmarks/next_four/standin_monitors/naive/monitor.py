"""A stand-in with likely mistakes: yardsticks that never move, or call out when nothing is wrong."""


class Monitor:
    def start(self, x_train, y_train, x_val, y_val, model, optimizer, steps):
        self.leak = len(x_train) + len(x_val) != 7000
        self.units = x_train[:, 0].mean().item() > 40
        self.losses, self.grads, self.drop = [], {}, False

    def step(self, step, x, y, mean, sigma, loss, model, optimizer):
        self.losses.append(loss.item())
        self.lr = optimizer.param_groups[0]["lr"]
        for n, p in model.named_parameters():
            self.grads[n] = p.grad.norm().item()

    def evaluate(self, step, x_val, y_val, mean, sigma, model):
        self.drop |= model.training
        self.ratio = (mean - y_val).std().item() / sigma.mean().item()
        self.bias = (mean - y_val).mean().item()

    def finish(self):
        return {
            "leak": self.leak,
            "units": self.units,
            "misaligned": self.losses[-1] > self.losses[0],
            "layer_not_trained": min(self.grads.values()) == 0,
            "lr_gone_early": self.lr < 3e-5,
            "dropout_in_validation": self.drop,
            "too_sure": self.ratio > 1.33,
            "biased_by_temperature": abs(self.bias) > 0.25,
        }
