from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class DeepAR(nn.Module):
    """Gaussian DeepAR: an LSTM maps lagged values, calendar features, and series embeddings to mean and standard deviation."""
    def __init__(self, series, hidden=40, layers=3, embedding=20, dropout=0., feature=False,
                 covariates=3):
        super().__init__()
        self.feature = feature
        self.embedding = nn.Embedding(series, embedding)
        self.lstm = nn.LSTM(1+covariates+embedding+int(feature), hidden, layers,
                            dropout=dropout if layers > 1 else 0., batch_first=True)
        # Salinas et al. use a forget-gate bias of one. PyTorch adds bias_ih
        # and bias_hh, so only the former's forget block is set to one.
        with torch.no_grad():
            for layer in range(layers):
                getattr(self.lstm, f"bias_ih_l{layer}")[hidden:2*hidden].fill_(1.)
                getattr(self.lstm, f"bias_hh_l{layer}")[hidden:2*hidden].zero_()
        self.mu = nn.Linear(hidden, 1)
        self.raw_sigma = nn.Linear(hidden, 1)

    def forward(self, lag, cov, ids, feature, state=None):
        # lag is [batch, time], cov is [batch, time, 3], and outputs remain on the scaled scale.
        # softplus ensures a positive standard deviation; feature-only broadcasts static importance as an extra input.
        embed = self.embedding(ids)[:, None, :].expand(-1, lag.shape[1], -1)
        inputs = [lag[..., None], cov, embed]
        if self.feature:
            inputs.append(feature[:, None, None].expand(-1, lag.shape[1], -1))
        out, state = self.lstm(torch.cat(inputs, dim=-1), state)
        return self.mu(out).squeeze(-1), F.softplus(self.raw_sigma(out).squeeze(-1))+1e-5, state


class Windows:
    """Only start indices are materialized; values stay in the memory-mapped matrix."""
    # Cache window starts only; read values when sampled instead of copying overlapping windows.
    def __init__(self, data, cutoff, context, horizon, stride=24):
        self.data, self.context, self.horizon = data, context, horizon
        self.starts = []
        for i in range(data.values.shape[1]):
            history = np.asarray(data.values[:cutoff, i], float)
            nonzero = np.flatnonzero(np.isfinite(history) & (history > 0))
            if not len(nonzero):
                raise ValueError(f"Series {i} has no positive training history")
            begin = int(nonzero[0]) + context
            starts = np.arange(begin, cutoff-horizon+1, stride, dtype=np.int64)
            invalid = np.r_[0, np.cumsum(~np.isfinite(history))]
            # Prefix sums of missing values test context+horizon completeness; observed zeros are not missing.
            starts = starts[invalid[starts+horizon] == invalid[starts-context]]
            if not len(starts):
                raise ValueError(f"Series {i} has no complete training window before cutoff")
            self.starts.append(starts)
        self.counts = np.array([len(s) for s in self.starts])

    def batch(self, rng, q, batch_size, scales, features, device):
        """Sample series using q_i, then sample a start uniformly within each selected series."""
        ids = rng.choice(len(self.starts), size=batch_size, p=q)
        targets = np.array([self.starts[i][rng.integers(len(self.starts[i]))] for i in ids])
        positions = targets[:, None] + np.arange(-self.context, self.horizon)[None, :]
        values = np.asarray(self.data.values[positions, ids[:, None]], np.float32)
        lag = np.concatenate([np.zeros((batch_size, 1), np.float32), values[:, :-1]], axis=1)
        # Teacher forcing uses the observed previous value; initialize the first window step with zero.
        # Scale lag inputs by s_i; keep targets in original units for NLL after rescaling the distribution.
        cov = self.data.covariates(positions, ids[:, None])
        tensors = [torch.as_tensor(x, device=device) for x in
                   (lag/scales[ids, None], cov, ids, features[ids], values)]
        return tensors


@torch.no_grad()
def predict(model, data, origin, scales, features, context, horizon, draws, device,
            seed=0, series_batch=32):
    """Read only pre-origin context and recursively generate [draws, series, horizon] forecast paths."""
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    result = np.empty((draws, data.values.shape[1], horizon), np.float32)
    for first in range(0, data.values.shape[1], series_batch):
        indices = np.arange(first, min(first+series_batch, data.values.shape[1]))
        history = np.array(data.values[origin-context:origin, indices], np.float32).T
        if history.shape[1] != context or not np.isfinite(history).all():
            raise ValueError(f"Incomplete prediction context at origin={origin}")
        lag = np.concatenate([np.zeros((len(indices), 1), np.float32), history[:, :-1]], axis=1)
        ids = torch.as_tensor(indices, device=device)
        feat = torch.as_tensor(features[indices], device=device)
        scale = torch.as_tensor(scales[indices], device=device)
        positions = np.arange(origin-context, origin)[None, :]
        cov = torch.as_tensor(data.covariates(positions, indices[:, None]), device=device)
        _, _, state = model(torch.as_tensor(lag, device=device)/scale[:, None], cov, ids, feat)
        state = tuple(t.repeat(1, draws, 1) for t in state)
        # Encode each history once, then replicate the hidden state for multiple paths.
        prev = torch.as_tensor(history[:, -1], device=device).repeat(draws) / scale.repeat(draws)
        ids, feat = ids.repeat(draws), feat.repeat(draws)
        for h in range(horizon):
            # Feed the path's sampled value into the next step, not a future observation; calendar features are known.
            base_ids = np.tile(indices, draws)
            cov = torch.as_tensor(data.covariates(
                np.full((len(base_ids), 1), origin+h), base_ids[:, None]), device=device)
            mu, sigma, state = model(prev[:, None], cov, ids, feat, state)
            prev = mu[:, 0] + sigma[:, 0]*torch.randn(mu.shape[0], device=device, generator=generator)
            result[:, indices, h] = (prev*scale.repeat(draws)).reshape(draws, len(indices)).cpu().numpy()
    return result
