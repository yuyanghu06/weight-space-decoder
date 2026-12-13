"""Express the new skill policies in comparable coordinates without refitting them."""

import torch

from .generated_movement import flat_size, unpack


@torch.no_grad()
def align(weights, y):
    """Align the new movement weights using only their training demonstrations.

    Each policy keeps its own motion subspace. A common reference guides how
    we rotate its 16 axes, so arbitrary PCA sign and axis choices do not
    become targets for the text model.
    """
    n = len(weights)
    if (weights.shape != (n, flat_size()) or y.shape != (n, 50, 150, 6)
            or not weights.isfinite().all() or not y.isfinite().all()):
        raise ValueError("Expected one finite policy and 50 demonstrations per movement")
    result = weights.clone()
    d = unpack(result)

    # In skill_train.learn, a scale of 1e20 disabled a constant camera input.
    # Zero its contribution on both branches before replacing the sentinel.
    scale = d["pickup.x_scale"]
    mute = scale >= 1e19
    median = scale.masked_fill(mute, torch.nan).nanmedian(0).values.nan_to_num(nan=1.)
    scale.copy_(torch.where(mute, median, scale))
    for name in ("pickup.linear.weight", "pickup.residual.0.weight"):
        d[name].masked_fill_(mute[:, None], 0.)

    # Recenter the tail on the same ten pickup angles used by predict().
    # The bias and coefficient updates preserve the original affine map.
    mean = d["pickup.y_mean"]
    center = torch.cat((mean[:, 32, :4], mean[:, 61]), dim=1)
    offset = (center - d["transfer.center"]) / d["transfer.scale"]
    coefficients = d["transfer.coefficients"]
    d["transfer.mean"].add_((offset[:, None] @ coefficients).squeeze(1))
    coefficients.mul_(.01 / d["transfer.scale"][:, :, None])
    d["transfer.scale"].fill_(.01)
    d["transfer.center"].copy_(center)

    # Compare variations around each task's mean in actual joint angles.
    pickup = y[:, :, :62]
    rows = (pickup - pickup.mean(1, keepdim=True)).flatten(2).flatten(0, 1).double()
    _, vectors = torch.linalg.eigh(rows.T @ rows)
    reference = vectors[:, -16:].flip(1).T
    reference *= reference.gather(1, reference.abs().argmax(1, keepdim=True)).sign()

    # Orthogonal Procrustes. Rotate both score heads and counter-rotate
    # the movement basis. Projecting onto the reference would lose motion.
    curves = d["pickup.basis"].double() * (d["pickup.y_scale"].flatten(1)[:, None] / .01).double()
    u, _, vh = torch.linalg.svd(curves @ reference.T)
    rotation = (u @ vh).mT
    d["pickup.basis"].copy_(rotation @ curves)
    d["pickup.y_scale"].fill_(.01)
    for head in ("pickup.linear", "pickup.residual.6"):
        for kind in ("weight", "bias"):
            tensor = d[f"{head}.{kind}"]
            tensor.copy_((rotation @ tensor.reshape(n, 16, -1).double()).reshape_as(tensor))
    return result
