"""Fit the scale of novel updates without changing the generated directions."""

import torch
from torch.nn import functional as F


def products(x, layer):
    a, bt = x.double().split([layer.in_features, layer.out_features], -1)
    return bt.mT @ a


def statistics(prediction, reference, schema):
    """Dense float64 products avoid cancellation near exact reconstruction."""
    values = []
    for x, y, layer in zip(prediction, reference, schema.layers, strict=True):
        p, t = products(x, layer), products(y, layer)
        energy = t.square().sum((-1, -2)).clamp_min(1e-20)
        norm = p.norm(dim=(-1, -2)).clamp_min(1e-20)
        cosine = (p * t).sum((-1, -2)) / (norm * energy.sqrt())
        error = (p - t).square().sum((-1, -2)) / energy
        values.append(torch.stack([error, norm.expand_as(energy), energy.sqrt(), cosine], dim=-1))
    return torch.stack(values, dim=1)


def fit_gain(stats, mode):
    """Optimize relative squared B@A error at fixed generated direction."""
    _, pred, target, cosine = stats.unbind(-1)
    ratio = (torch.ones_like(pred) if mode == "norm" else pred) / target
    axes = (0, 1) if mode == "global" else 0
    return ((cosine * ratio).sum(axes) / ratio.square().sum(axes)).clamp_min(0)


def calibrated_error(stats, mode, gain):
    _, pred, target, cosine = stats.unbind(-1)
    size = gain * (1 if mode == "norm" else pred) / target
    return (1 + size.square() - 2 * size * cosine).mean(1)


def cross_validate(stats, mode):
    errors = []
    for i in range(len(stats)):
        fit = stats[torch.arange(len(stats)) != i]
        errors.append(calibrated_error(stats[i:i+1], mode, fit_gain(fit, mode)).item())
    return errors


def apply_gain(layers, schema, gain, mode):
    result = []
    for x, layer, scale in zip(layers, schema.layers, gain.expand(len(layers)), strict=True):
        if mode == "norm":
            scale = scale / products(x, layer).norm(dim=(-1, -2)).clamp_min(1e-20)[:, None, None]
        result.append(x * scale.sqrt().float())
    return result


def calibrate_output(decoded, vector, saved, schema):
    setting = saved.get("calibration")
    if setting is None:
        return decoded
    # Exact source descriptions already have a supervised scale. A unit-vector
    # dot product within roundoff of one preserves the learned reconstruction.
    similarity = (F.normalize(vector, dim=-1) @ setting["train_text"].T).max()
    if similarity >= .99999:
        return decoded
    if "prior" in setting:
        return mix_prior(decoded, schema, setting["prior"], setting["gain"])
    return apply_gain(decoded, schema, setting["gain"], setting["mode"])


def mix_prior(generated, schema, prior, gains):
    """Project the sum of two scaled matrix products back to the saved rank."""
    result = []
    for x, layer, mean, weights in zip(generated, schema.layers, prior, gains, strict=True):
        combined = torch.cat([x * weights[0].sqrt(), mean.expand_as(x) * weights[1].sqrt()], dim=1)
        a, bt = combined.split((layer.in_features, layer.out_features), dim=2)
        left, lcore = torch.linalg.qr(bt.mT)
        right, rcore = torch.linalg.qr(a.mT)
        u, s, vh = torch.linalg.svd(lcore @ rcore.mT, full_matrices=False)
        factors = torch.cat(((right @ vh.mT).mT, (left @ u).mT), dim=-1)
        result.append((factors * s.sqrt().unsqueeze(-1))[:, :layer.rank])
    return result


def fit_prior(generated, prior, target, schema):
    """Solve two-variable nonnegative least squares per projection."""
    gains = []
    for x, m, y, layer in zip(generated, prior, target, schema.layers, strict=True):
        p, q, t = (products(v, layer).flatten(1) for v in (x, m, y))
        norm = t.norm(dim=1, keepdim=True).clamp_min(1e-10)
        p, q, t = p / norm, q / norm, t / norm
        gram = torch.stack([p.square().sum(), (p*q).sum(), (p*q).sum(), q.square().sum()]).reshape(2, 2)
        rhs = torch.stack([(p*t).sum(), (q*t).sum()])
        options = torch.cat([torch.linalg.pinv(gram) @ rhs[:, None],
                             torch.diag(rhs / gram.diag().clamp_min(1e-12))], dim=1).clamp_min(0)
        errors = (options * (gram @ options)).sum(0) - 2 * rhs @ options
        gains.append(options[:, errors.argmin()])
    return torch.stack(gains).float()
