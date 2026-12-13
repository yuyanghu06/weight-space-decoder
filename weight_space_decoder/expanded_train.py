"""Train a fresh 100M model on every original and new movement."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from .expanded_generator import ExpandedGenerator, save_generator
from .expanded_inputs import prepare, ROOT
from .generated_movement import predict, unpack
from .hybrid_generator import PARAMETERS
from .hybrid_text import PARAMETERS as FROZEN
from .hybrid_train import weight_loss
from .movement_train import Plateau, motion_loss


def reconstruction(values, target):
    loss = weight_loss(values, target, 1.)
    fields = unpack(values - target)
    return loss + fields['pickup.y_mean'].square().mean() + .05 * fields['pickup.x_mean'].square().mean()


def batch_loss(model, data, ids, vectors, weight, noise):
    text = model.condition_text(vectors, data['position'][ids])
    text = text + torch.randn_like(text) * noise
    clean = data['plan'][ids]
    plan = model.planner.sample(text, model.initial_noise.expand(len(ids), -1), model.config['steps'])
    planning = (model.planner.objective(clean, text) + F.mse_loss(plan, clean))
    reference = data['weights'][ids]
    values = model.decoder.normalized(plan)
    loss = reconstruction(values, reference)
    if weight:
        teacher = reconstruction(model.decoder.normalized(clean), reference)
        return loss + .4 * teacher + 2. * planning
    output = model.denormalize(plan, values)
    samples = torch.randint(50, (len(ids), 6), device=ids.device)
    x, y = (data[k][ids[:, None], samples] for k in ('x', 'y'))
    return motion_loss(predict(output, x), y) + .004 * loss + .01 * planning


@torch.no_grad()
def validate(model, val):
    model.eval()
    old = model.encode(val['old'])
    new = model.segment_plan(val['new'], val['position'])
    old_err = motion_loss(predict(model.decode(old), val['x']), val['y'])
    new_err = motion_loss(predict(model.decode(new), val['new_x']), val['new_y'])
    wrong = (new[:, -1] * val['more'] <= 0).sum() + (old[:, -1] > 0).sum()
    score = .4 * old_err + .6 * new_err + wrong.float() / (len(old) + len(new))
    return dict(score=float(score), original=float(old_err), expanded=float(new_err),
                wrong_lengths=int(wrong))


def epoch_examples(data, epoch):
    # Every epoch covers every movement. Cycle through every phrasing, keeping
    # the original description present even on epochs with alternative prompts.
    device = data['weights'].device
    indices = torch.arange(len(data['weights']), device=device)
    a, b = data['old'], data['new']
    vectors = torch.cat((a[:, 0], b[:, 0], a[:, 1 + (epoch - 1) % 9], b[:, 1 + (epoch - 1) % 3]))
    order = torch.randperm(len(vectors)).to(device)
    return indices.repeat(2)[order], vectors[order]


def stage(model, data, val, output, name, batch, patience):
    weight = name == 'weight'
    optimizer = torch.optim.AdamW([
        {'params': model.planner.text.parameters(), 'lr': .000095 if weight else .000012},
        {'params': model.planner.noisy.parameters(), 'lr': .00045 if weight else .000055},
        {'params': model.planner.out.parameters(), 'lr': .00045 if weight else .000055},
        {'params': model.decoder.parameters(), 'lr': .0015 if weight else .00014},
    ], foreach=False)
    stop = Plateau(patience, .00015 if weight else .00005)
    baseline = validate(model, val)
    stop.observe(baseline['score'], 0)
    best = deepcopy(model.state_dict())
    start = monotonic()
    epoch = 0
    with (output / (name + '.jsonl')).open('x') as log:
        while stop.stale < patience:
            epoch += 1
            model.train()
            total = 0.
            ids, text = epoch_examples(data, epoch)
            for idx, prompt in zip(ids.split(batch), text.split(batch), strict=True):
                optimizer.zero_grad(set_to_none=True)
                loss = batch_loss(model, data, idx, prompt, weight, .08 if weight else .03)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=False)
                optimizer.step()
                total += float(loss.detach()) * len(idx)
            metrics = validate(model, val)
            if stop.observe(metrics['score'], epoch):
                best = deepcopy(model.state_dict())
            if stop.stale in (patience // 3, 2 * patience // 3):
                for group in optimizer.param_groups:
                    group['lr'] = max(group['lr'] * .45, 1e-7)
            row = dict(epoch=epoch, **metrics, loss=total / len(ids),
                       seconds=round(monotonic() - start, 2), stale=stop.stale, best=stop.epoch)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if epoch <= 3 or epoch % 10 == 0:
                print(name, row, flush=True)
    model.load_state_dict(best)
    save_generator(model, output / (name + '.pt'))
    return dict(stage=name, best_epoch=stop.epoch, epochs=epoch, baseline=baseline, last=row,
                validation=validate(model, val), patience=patience, tolerance=stop.tolerance)


def train(output, device, root=ROOT, batch=328, seed=971, patience=18):
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    model = ExpandedGenerator()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable != PARAMETERS:
        raise ValueError('Unexpected parameter count')
    data, val = prepare(model, root)
    model.to(device)
    for mapping in (data, val):
        for key in mapping:
            mapping[key] = mapping[key].to(device)
    report = dict(trainable=trainable, frozen=FROZEN, device=device, seed=seed,
                  policies=592, segments=len(data['weights']), demonstrations=29600,
                  batch=batch, stages=[])
    print(report, flush=True)
    for name in ('weight', 'action'):
        row = stage(model, data, val, output, name, batch, patience)
        report['stages'].append(row)
        print(row, flush=True)
        (output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch', type=int, default=328)
    parser.add_argument('--patience', type=int, default=18)
    parser.add_argument('--seed', type=int, default=971)
    torch.set_num_threads(3)
    train(**vars(parser.parse_args()))
