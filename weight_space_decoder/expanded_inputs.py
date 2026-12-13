"""Prepare all 592 policies for the shared diffusion and weight prediction losses."""

from pathlib import Path

import torch
from torch.nn.functional import pad

from .expanded_align import align
from .expanded_generator import coordinates
from .expanded_prompts import variations
from .generated_movement import flat_size, unpack
from .hybrid_inputs import _load, inputs, _project

ROOT = Path('.runs/expanded592')


def normalized_weights(raw, mean, units):
    values = coordinates(raw)
    mean.copy_(values.double().mean(0).float())
    units.copy_(values.std(0))
    units.masked_fill_(units < 1.e-7, 0.)
    return (values - mean) / units.clamp_min(1.e-7)


def motion_code(weights):
    w = unpack(weights)
    return torch.cat([_project(w[k].flatten(1), width) for k, width in (
        ('pickup.y_mean', 10), ('transfer.mean', 12), ('transfer.coefficients', 5),
        ('pickup.linear.weight', 3))], 1)


@torch.no_grad()
def prepare(model, root=ROOT):
    old, validation = inputs()
    skills, starts, cache = [_load(root / p) for p in ('skills.pt', 'tune.pt', 'prompts.pt')]
    if (len(set(skills['ids'])) != 448 or skills['ids'] != starts['ids']
            or len(set(skills['ids'] + old['ids'] + validation['ids'])) != 616
            or set(starts['seeds'].flatten().tolist()) & set(skills['seeds'].flatten().tolist())):
        raise ValueError('Inconsistent or overlapping task data')
    indices, second, continuation = [], [], []
    for i, task in enumerate(skills['tasks']):
        pair = task['behavior'] == 'sort'
        for j in range(1 + pair):
            indices.append(i)
            second.append(float(j))
            continuation.append(1. if pair and j == 0 else -1.)
    if len(indices) != 512:
        raise ValueError('Missing movement segments')
    texts = torch.stack([torch.stack([cache[p] for p in variations(t['capability_description'])])
                         for t in skills['tasks']])
    new_text = texts[indices]
    vectors = torch.cat((old['variations'].flatten(0, 1), texts.flatten(0, 1)))
    model.text_mean.copy_(vectors.mean(0))
    model.text_scale.copy_(vectors.std(0).square().mean().rsqrt())

    # The old files include a second camera correction. A zero correction is
    # exactly the supervised target for a new one-view movement.
    new = align(skills['weights'], skills['y'])
    new = pad(new, (0, flat_size(True) - flat_size()))
    labels = torch.cat((normalized_weights(old['weights'], model.feedback_mean, model.feedback_units),
                        normalized_weights(new, model.decoder.mean, model.decoder.units)))
    plan = torch.cat((old['plan'][:, :30], motion_code(new)))
    flag = torch.cat((torch.ones(144), -torch.ones(512)))
    more = torch.cat((-torch.ones(144), torch.tensor(continuation)))
    position = torch.cat((torch.zeros(144), torch.tensor(second)))
    plan = torch.cat((plan, .65 * flag[:, None], .65 * more[:, None]), dim=1)
    data = dict(weights=labels, plan=plan, position=position,
                x=torch.cat((old['x'], skills['x'])), y=torch.cat((old['y'], skills['y'])),
                old=old['variations'], new=new_text)
    check = dict(old=validation['variations'].flatten(0, 1),
                 x=validation['x'].repeat_interleave(2, 0), y=validation['y'].repeat_interleave(2, 0),
                 new=new_text[:, 0], new_x=starts['x'], new_y=starts['y'],
                 position=position[144:], more=more[144:])
    if not all(v.isfinite().all() for v in (*data.values(), *check.values())):
        raise ValueError('Non-finite training or validation tensor')
    return data, check
