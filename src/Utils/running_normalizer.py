import torch
import torch.nn as nn


class RunningFeatureNormalizer(nn.Module):
    """Feature-wise running normalization for raw environment vectors.

    Statistics are updated only from newly collected environment episodes.
    Replay samples are transformed with the accumulated statistics, so
    repeatedly sampling an old episode cannot bias the running moments.
    """

    def __init__(self, feature_size, clip=10.0, epsilon=1e-4):
        super().__init__()
        self.clip = float(clip)
        self.epsilon = float(epsilon)
        self.register_buffer("mean", torch.zeros(int(feature_size)))
        self.register_buffer("var", torch.ones(int(feature_size)))
        self.register_buffer("count", torch.tensor(float(epsilon)))

    @torch.no_grad()
    def update(self, values, mask=None):
        values = values.detach().float().reshape(-1, values.shape[-1])
        if mask is not None:
            valid = mask.detach().reshape(-1) > 0
            values = values[valid]
        if values.numel() == 0:
            return

        batch_mean = values.mean(dim=0)
        batch_var = values.var(dim=0, unbiased=False)
        batch_count = values.new_tensor(float(values.shape[0]))

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        old_m2 = self.var * self.count
        batch_m2 = batch_var * batch_count
        correction = delta.square() * self.count * batch_count / total_count
        new_var = (old_m2 + batch_m2 + correction) / total_count

        self.mean.copy_(new_mean)
        self.var.copy_(new_var.clamp_min(self.epsilon))
        self.count.copy_(total_count)

    def normalize(self, values):
        normalized = (values - self.mean) / torch.sqrt(
            self.var + self.epsilon
        )
        return normalized.clamp(-self.clip, self.clip)
